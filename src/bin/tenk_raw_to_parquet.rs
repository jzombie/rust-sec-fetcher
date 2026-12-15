//! Convert raw 10-K audit files to ZSTD-compressed Parquet.
//!
//! Rust port of `scripts/tenk_raw_to_parquet.py`: walks the source tree
//! (`data/tenk_items/<TICKER>/*`), one row per filing with
//! `(ticker_symbol, cik, accession_number, raw_text)`. Rows accumulate into
//! 64 MiB row groups before flushing; when the current output exceeds
//! `--target-bytes` (default ~500 MB compressed, sized for the Hugging Face
//! Dataset Viewer), the writer is closed and a new `batch_NNNN.parquet`
//! is started under `hf_upload_folder/tenk_raw/`, leaving the staging root
//! free for other datasets. Shards are staged as `.tmp` files and
//! atomically renamed on close, and stale `batch_*.parquet` shards are
//! purged before writing.
//!
//! Output order is deterministic CIK-major `(cik, filed_date, accession,
//! ticker)` via [`sec_fetcher::utils::tenk_parquet::cik_ordering`] —
//! unknown CIKs/dates sort first. Only the key table (~one small entry per
//! filing) is sorted; file bytes stream in bounded single-row batches, so
//! peak RAM stays at the 64 MiB row-group buffer plus the largest single
//! file. Sorting changes row order only, never row contents.
//!
//! Peak RAM: row-group buffer (64 MiB of text) plus the largest single file.
//!
//! ```sh
//! cargo run --release --bin tenk-raw-to-parquet
//! ```

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::{RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use clap::{CommandFactory, FromArgMatches, Parser};
use sec_fetcher::utils::tenk_parquet::{
    DEFAULT_ROW_GROUP_TARGET_BYTES, DEFAULT_SHARD_TARGET_BYTES, ShardedParquetWriter, cik_ordering,
    collect_tenk_filing_files, human, purge_stale_shards,
};

#[derive(Parser)]
#[command(
    name = "tenk-raw-to-parquet",
    about = "Convert raw 10-K files to ZSTD Parquet"
)]
struct Args {
    /// Source tree. Defaults to `data/tenk_items`.
    #[arg(long, short = 's')]
    source: Option<PathBuf>,

    /// Destination directory for `batch_NNNN.parquet`. Defaults to `hf_upload_folder/tenk_raw`.
    #[arg(long, short = 'd')]
    dest: Option<PathBuf>,

    /// Start a new output file once the current one reaches this many bytes.
    #[arg(long, default_value_t = DEFAULT_SHARD_TARGET_BYTES)]
    target_bytes: u64,
}

/// Build a field carrying a `description` entry in its Arrow metadata.
/// The `parquet` crate's `ArrowWriter` persists the Arrow schema (metadata
/// included) in the file footer, so `pyarrow` / HF `datasets` surface these
/// as `field.metadata["description"]` (see
/// [`sec_fetcher_shared::PARQUET_FIELD_METADATA_DESCRIPTION`]).
fn doc_field(
    name: impl Into<String>,
    data_type: DataType,
    nullable: bool,
    description: &str,
) -> Field {
    Field::new(name.into(), data_type, nullable).with_metadata(HashMap::from([(
        sec_fetcher_shared::PARQUET_FIELD_METADATA_DESCRIPTION.to_string(),
        description.to_string(),
    )]))
}

fn schema() -> Arc<Schema> {
    use sec_fetcher_shared::{
        TENK_AUDIT_COL_ACCESSION, TENK_AUDIT_COL_CIK, TENK_PARQUET_COL_RAW_TEXT,
        TENK_PARQUET_COL_TICKER_SYMBOL,
    };
    Arc::new(Schema::new(vec![
        doc_field(
            TENK_PARQUET_COL_TICKER_SYMBOL,
            DataType::Utf8,
            false,
            "Directory ticker the filing was pulled under (sanitized on disk, e.g. BF_A for BF/A).",
        ),
        doc_field(
            TENK_AUDIT_COL_CIK,
            DataType::Utf8,
            true,
            "CIK of the issuer, zero-padded 10-digit SEC identifier.",
        ),
        doc_field(
            TENK_AUDIT_COL_ACCESSION,
            DataType::Utf8,
            false,
            "EDGAR accession of the filing, canonical dashed form.",
        ),
        doc_field(
            TENK_PARQUET_COL_RAW_TEXT,
            DataType::Utf8,
            false,
            "Full filing document text, lossy UTF-8 decoded.",
        ),
    ]))
}

/// `errors="replace"` equivalent: lossy UTF-8 decode, reusing the read
/// buffer when the file is already valid UTF-8.
fn decode_lossy(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    }
}

/// Manifest join value: `(cik, filed_date)`.
///
/// `cik` is `None` for blank manifest cells (NULL output, kept for
/// ordering); `filed_date` is the trimmed manifest date or `""` (sorts
/// first).
type ManifestJoinValue = (Option<String>, String);

/// Manifest join map: `(sanitized ticker, normalized accession)` →
/// [`ManifestJoinValue`].
type ManifestJoinMap = std::collections::HashMap<(String, String), ManifestJoinValue>;

/// CIK + filed-date lookup from the pull manifest, keyed by
/// `(sanitized ticker, normalized accession)`.
///
/// Delegates to the shared
/// [`sec_fetcher::utils::tenk_manifest::load_tenk_manifest`] parser so the
/// header and duplicate-conflict contract cannot drift from
/// `tenk-parser-audit`. A missing file yields an empty map with a warning
/// so the export still runs with NULL CIKs; every other failure aborts.
fn load_cik_map(path: &std::path::Path) -> Result<ManifestJoinMap, Box<dyn std::error::Error>> {
    let full = sec_fetcher::utils::tenk_manifest::load_tenk_manifest(path)?;
    if full.is_empty() && !path.is_file() {
        eprintln!(
            "WARN: manifest not found at {} — writing NULL CIKs",
            path.display()
        );
    }
    Ok(full
        .into_iter()
        .map(|(k, v)| (k, (v.cik, v.filed_date)))
        .collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::from_arg_matches(
        &Args::command()
            .mut_arg("source", |a| {
                a.help(format!(
                    "Source tree. Defaults to `{}`.",
                    sec_fetcher_shared::resolve_tenk_items_dir(None)
                ))
            })
            .mut_arg("dest", |a| {
                a.help(format!(
                    "Destination directory for `batch_NNNN.parquet`. Defaults to `{}`.",
                    sec_fetcher_shared::resolve_tenk_raw_parquet_dir(None)
                ))
            })
            .get_matches(),
    )?;
    let source = args
        .source
        .unwrap_or_else(|| PathBuf::from(sec_fetcher_shared::resolve_tenk_items_dir(None)));
    let dest = args
        .dest
        .unwrap_or_else(|| PathBuf::from(sec_fetcher_shared::resolve_tenk_raw_parquet_dir(None)));
    fs::create_dir_all(&dest)?;

    if !source.is_dir() {
        return Err(format!("Source directory not found: {}", source.display()).into());
    }

    purge_stale_shards(&dest)?;

    // Load CIKs from the pull manifest (missing file yields NULLs with a
    // warning; any other read/parse failure aborts).
    let manifest_path = source.join(sec_fetcher_shared::TENK_MANIFEST_FILE);
    let cik_map = load_cik_map(&manifest_path)?;

    print!("Counting files … ");
    use std::io::Write as _;
    std::io::stdout().flush()?;
    let files = collect_tenk_filing_files(&source)?;
    // CIK-major output order: sort the small key table (not file bytes) so
    // one issuer's filings cluster for compression + predicate pruning.
    // Streaming below stays single-row batches; accuracy unchanged.
    // Keys are precomputed once in O(N); sorting performs no allocations
    // or hash lookups per comparison.
    let order = cik_ordering(&files, |key: &(String, String)| match cik_map.get(key) {
        Some((cik, date)) => (cik.as_deref(), Some(date.as_str())),
        None => (None, None),
    });
    let total = files.len();
    println!("found {total} file(s)\n");

    let start = std::time::Instant::now();
    let schema = schema();
    let mut sharded = ShardedParquetWriter::new(
        dest.clone(),
        Arc::clone(&schema),
        args.target_bytes,
        DEFAULT_ROW_GROUP_TARGET_BYTES,
    );
    let mut done = 0usize;
    let mut missing_cik = 0usize;

    for &i in &order {
        let (ticker, accession, path) = &files[i];
        let bytes = fs::read(path)?;
        let text = decode_lossy(bytes);
        let (cik, _) = cik_map
            .get(&(
                sec_fetcher_shared::sanitize_path_component(ticker.trim()),
                sec_fetcher_shared::normalize_accession(accession),
            ))
            .cloned()
            .unwrap_or((None, String::new()));
        if cik.is_none() {
            missing_cik += 1;
        }

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(vec![ticker.as_str()])),
                Arc::new(StringArray::from(vec![cik.as_deref()])),
                Arc::new(StringArray::from(vec![accession.as_str()])),
                Arc::new(StringArray::from(vec![text.as_str()])),
            ],
        )?;
        sharded.write_batch(&batch, text.len())?;
        done += 1;

        let pct = done as f64 / total as f64 * 100.0;
        print!(
            "\r  [{done:>6}/{total}]  output {:>4}  ({pct:>5.1} %){}",
            sharded.shard_index(),
            " ".repeat(20)
        );
        std::io::stdout().flush()?;
    }
    let output_idx = sharded.finish()?;

    println!(
        "\n\nDone — {done} file(s) → {}  in {:.1} s",
        dest.display(),
        start.elapsed().as_secs_f64()
    );
    println!("       {output_idx} Parquet file(s) created");
    if missing_cik > 0 {
        println!("       {missing_cik} filing(s) missing CIK in manifest: NULL cik");
    }
    let mut total_bytes = 0u64;
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(&dest)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".parquet") {
            names.push(name);
        }
    }
    names.sort();
    for name in names {
        let size = fs::metadata(dest.join(&name))?.len();
        total_bytes += size;
        println!("         {name}:  {}", human(size));
    }
    println!("         total: {}", human(total_bytes));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_has_accession_and_non_null_text() {
        let schema = schema();
        assert_eq!(
            schema
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .collect::<Vec<_>>(),
            sec_fetcher_shared::TENK_RAW_PARQUET_COLUMNS
        );
        assert!(!schema.field(0).is_nullable());
        assert!(schema.field(1).is_nullable());
        assert!(!schema.field(2).is_nullable());
        assert!(!schema.field(3).is_nullable());
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["TICK"])),
                Arc::new(StringArray::from(vec![Some("0000320193")])),
                Arc::new(StringArray::from(vec!["0001-01-000001"])),
                Arc::new(StringArray::from(vec!["filing text"])),
            ],
        )
        .unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.column(3).null_count(), 0);
    }

    #[test]
    fn every_field_carries_a_description() {
        for f in schema().fields() {
            let desc = f
                .metadata()
                .get(sec_fetcher_shared::PARQUET_FIELD_METADATA_DESCRIPTION);
            assert!(
                desc.is_some_and(|d| !d.trim().is_empty()),
                "field `{}` is missing description metadata",
                f.name()
            );
        }
    }

    #[test]
    fn decode_lossy_replaces_invalid_bytes() {
        assert_eq!(decode_lossy(b"plain".to_vec()), "plain");
        let text = decode_lossy(vec![0x68, 0x69, 0xff, 0x21]);
        assert!(text.starts_with("hi"));
        assert!(text.contains('�'));
    }

    #[test]
    fn cik_map_normalizes_and_keeps_blanks_for_null_output() {
        let dir =
            std::env::temp_dir().join(format!("tenk_raw_cik_map_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             AAPL,320193,0001-01-000001,2024-02-02,10-K,doc.htm\n\
             IBM,,0002-02-000002,2024-02-02,10-K,doc.htm\n\
             BF/A,1090872,0003-03-000003,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        let map = load_cik_map(&path).unwrap();
        assert_eq!(map.len(), 3);
        let norm = sec_fetcher_shared::normalize_accession("0001-01-000001");
        assert_eq!(
            map.get(&("AAPL".to_string(), norm))
                .map(|(c, _)| c.as_deref()),
            Some(Some("0000320193"))
        );
        // Unsanitized manifest ticker (`BF/A`) joins the sanitized on-disk
        // directory name (`BF_A`) with unpadded CIK zero-padded.
        let norm3 = sec_fetcher_shared::normalize_accession("0003-03-000003");
        assert_eq!(
            map.get(&("BF_A".to_string(), norm3))
                .map(|(c, _)| c.as_deref()),
            Some(Some("0001090872"))
        );
        // Blank CIK rows are kept (NULL output) with their filed date, so
        // ordering still sees them.
        let norm2 = sec_fetcher_shared::normalize_accession("0002-02-000002");
        let (blank_cik, blank_date) = &map[&("IBM".to_string(), norm2)];
        assert!(blank_cik.is_none());
        assert_eq!(blank_date, "2024-02-02");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_missing_file_yields_empty_map() {
        let map =
            load_cik_map(std::path::Path::new("/nonexistent-xyz/.tenk_manifest.csv")).unwrap();
        assert!(map.is_empty());
    }

    #[test]
    fn cik_map_missing_column_is_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_raw_cik_map_no_col_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        fs::write(
            &path,
            "ticker,accession,filed_date,form,primary_document\nAAPL,0001,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_invalid_cik_is_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_raw_cik_map_bad_cik_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\nAAPL,12AB34,0001,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_malformed_row_is_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_raw_cik_map_malformed_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        let bytes = b"ticker,cik,accession,filed_date,form,primary_document\nAAPL,320193,0001,2024-02-02,10-K,doc.htm\nBBB,\xff\xfe,0002\n"
            .to_vec();
        fs::write(&path, &bytes).unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_ragged_arity_is_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_raw_cik_map_arity_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        // Valid UTF-8 but too few columns: strict arity must reject it.
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\nAAPL,320193\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        // Too many columns must also reject.
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\nAAPL,320193,0001,2024-02-02,10-K,doc.htm,EXTRA\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_empty_join_keys_are_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_raw_cik_map_empty_key_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\n,320193,0001,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\nAAPL,320193,,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_conflicting_duplicates_are_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_raw_cik_map_conflict_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             AAPL,320193,0001-01-000001,2024-02-02,10-K,doc.htm\n\
             AAPL,1090872,0001-01-000001,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        // Same CIK but different filed_date is also non-deterministic for
        // CIK-major ordering, so it must abort too.
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             AAPL,320193,0001-01-000001,2024-02-02,10-K,doc.htm\n\
             AAPL,320193,0001-01-000001,2024-03-03,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cik_map_zero_cik_is_an_error() {
        let dir =
            std::env::temp_dir().join(format!("tenk_raw_cik_map_zero_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".tenk_manifest.csv");
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\nAAPL,0,0001,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        fs::write(
            &path,
            "ticker,cik,accession,filed_date,form,primary_document\nAAPL,0000000000,0001,2024-02-02,10-K,doc.htm\n",
        )
        .unwrap();
        assert!(load_cik_map(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
