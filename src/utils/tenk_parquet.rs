//! Shared corpus discovery and sharded Parquet writer for 10-K exports.
//!
//! Used by `tenk-raw-to-parquet` (`ticker_symbol`, `cik`,
//! `accession_number`, `raw_text` per `TENK_RAW_PARQUET_COLUMNS`) and
//! `tenk-itemized-to-parquet` (12 columns per
//! `TENK_ITEMIZED_PARQUET_COLUMNS`) so shard naming, rotation thresholds,
//! file filtering, and atomic rename behavior stay identical across
//! datasets. Discovery, rotation, and shard naming are
//! schema-agnostic, but the writer is not: [`ShardedParquetWriter`]
//! owns the exporter's [`SealedSchema`] and enforces its spec on every
//! batch before writing (see [`crate::utils::tenk_schemas`]). Column
//! names come from `sec_fetcher_shared`; the locked
//! type/nullability/description definitions live in
//! [`crate::utils::tenk_schemas`] (`tenk_raw` / `tenk_itemized` specs).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use crate::utils::tenk_schemas::{
    META_SCHEMA_SEAL_FINGERPRINT, META_SCHEMA_SEAL_ID, META_SCHEMA_SEAL_VERSION, SealedSchema,
};

/// Target compressed size per output shard, sized for the Hugging Face
/// Dataset Viewer.
///
/// The viewer enforces a ~300 MB uncompressed scan limit
/// (`TooBigContentError`) and falls back to a partial 5 GB conversion when
/// row groups exceed ~100-300 MB uncompressed. Native Parquet shards over
/// ~5 GB are truncated by auto-conversion, and `push_to_hub()` shards at
/// 500 MB by default. Rolling at ~500 MB compressed (~200-500 MB usable
/// range) keeps every shard previewable and lets DuckDB/Polars prune via
/// footer statistics without downloading gigabytes. Row groups stay capped
/// separately at 64 MiB uncompressed, so a shard holds many row groups.
pub const DEFAULT_SHARD_TARGET_BYTES: u64 = 500 * 1024 * 1024;

/// Flush the writer once this many uncompressed bytes have buffered, so row
/// groups stay large enough for effective ZSTD compression.
pub const DEFAULT_ROW_GROUP_TARGET_BYTES: usize = 64 * 1024 * 1024;

/// Whether a file is a supported raw filing: `.htm`, `.html`, or `.txt`
/// in any letter case. Dotfiles (e.g. `.tenk_manifest.csv`) never match.
pub fn is_supported_filing_file(path: &Path) -> bool {
    if path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with('.'))
    {
        return false;
    }
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("htm")
                || ext.eq_ignore_ascii_case("html")
                || ext.eq_ignore_ascii_case("txt")
        })
}

/// Accession number from a filing path: the file stem, so `.htm`,
/// `.html`, `.txt`, and any letter case all resolve to the bare number.
pub fn accession_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_string()
}

/// Collect `(ticker, accession, path)` triples in sorted order for
/// deterministic output. Dot-prefixed directories are skipped.
pub fn collect_tenk_filing_files(
    source: &Path,
) -> Result<Vec<(String, String, PathBuf)>, std::io::Error> {
    let mut tickers: Vec<String> = Vec::new();
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type()?.is_dir() && !name.starts_with('.') {
            tickers.push(name);
        }
    }
    tickers.sort();

    let mut out = Vec::new();
    for ticker in tickers {
        let dir = source.join(&ticker);
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.is_file() && is_supported_filing_file(&path) {
                paths.push(path);
            }
        }
        paths.sort();
        for path in paths {
            out.push((ticker.clone(), accession_from_path(&path), path));
        }
    }
    Ok(out)
}

/// Deterministic CIK-major output order for Parquet shards.
///
/// Rows sort by `(cik, filed_date, accession, ticker)` with empty strings
/// sorting first (NULLS FIRST). `cik` is the zero-padded 10-digit SEC
/// identifier — stable across ticker renames, unlike `ticker_symbol` — so
/// one issuer's filings cluster together for Zstd compression and for
/// `cik` min/max pruning in DuckDB/Polars. `filed_date` (`YYYY-MM-DD`)
/// sorts lexicographically == chronologically and disperses bulky February
/// filers across row groups instead of clustering them. `accession`
/// (normalized: dashes stripped, uppercased) and `ticker` are pure
/// tiebreakers guaranteeing a total, reproducible order — including for
/// dual-class duplicates that share a CIK/accession across ticker
/// directories.
///
/// Memory note: callers sort a small key table (one entry per filing:
/// strings + path), not file contents. For ~100k filings this is tens of
/// MB. File bytes are still streamed in bounded chunks downstream, so
/// ordering costs O(N) key builds plus O(N log N) index comparisons — not
/// O(corpus) RAM.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct TenkRowOrder {
    /// Zero-padded CIK, or `""` when unknown (sorts first).
    pub cik: String,
    /// `YYYY-MM-DD` or `""` when unknown (sorts first).
    pub filed_date: String,
    /// Normalized accession (`normalize_accession` form).
    pub accession: String,
    /// Sanitized directory ticker (final tiebreaker).
    pub ticker: String,
}

impl TenkRowOrder {
    /// Build an order key from optional CIK/filed-date cells.
    ///
    /// `cik`/`filed_date` are trimmed; `None` maps to `""`. `accession`
    /// must already be normalized; `ticker` already sanitized.
    pub fn new(cik: Option<&str>, filed_date: Option<&str>, accession: &str, ticker: &str) -> Self {
        Self {
            cik: cik.unwrap_or_default().trim().to_string(),
            filed_date: filed_date.unwrap_or_default().trim().to_string(),
            accession: accession.to_string(),
            ticker: ticker.to_string(),
        }
    }

    /// Build an order key by moving the already-owned normalized key parts.
    ///
    /// Unlike [`TenkRowOrder::new`], `accession`/`ticker` are moved instead
    /// of re-allocated, so [`cik_ordering`] performs no extra copies per
    /// filing beyond the single sanitize/normalize pass.
    pub fn from_owned(
        cik: Option<&str>,
        filed_date: Option<&str>,
        accession: String,
        ticker: String,
    ) -> Self {
        Self {
            cik: cik.unwrap_or_default().trim().to_string(),
            filed_date: filed_date.unwrap_or_default().trim().to_string(),
            accession,
            ticker,
        }
    }
}

/// Sort `(ticker, accession, path)` filing triples into CIK-major order
/// without reading file contents.
///
/// `lookup` maps the owned `(sanitized ticker, normalized accession)` key to
/// `(cik, filed_date)` as borrowed cells, with missing entries treated as
/// `("", "")`. Taking the key by reference lets callers pass it straight
/// into `HashMap::get` with no `(String, String)` re-allocation; the owned
/// parts then move into [`TenkRowOrder::from_owned`] with no second copy.
/// Keys are precomputed once in O(N), then `idx` sorts against the key
/// table with zero allocations and zero hash lookups per comparison.
/// Returns indices into `files` in output order, so callers can reorder
/// lazily and keep the existing bounded-chunk streaming (accuracy
/// unchanged: only row order changes, never row contents).
pub fn cik_ordering<'m, F>(files: &[(String, String, PathBuf)], lookup: F) -> Vec<usize>
where
    F: Fn(&(String, String)) -> (Option<&'m str>, Option<&'m str>),
{
    use sec_fetcher_shared::{normalize_accession, sanitize_path_component};
    let mut keys: Vec<TenkRowOrder> = Vec::with_capacity(files.len());
    for (ticker, accession, _) in files {
        let key = (
            sanitize_path_component(ticker.trim()),
            normalize_accession(accession),
        );
        // One lookup per filing (O(N) total). Sorting below compares
        // precomputed keys only: zero allocations, zero hash lookups.
        let (cik, date) = lookup(&key);
        let (t, acc) = key;
        keys.push(TenkRowOrder::from_owned(cik, date, acc, t));
    }
    let mut idx: Vec<usize> = (0..files.len()).collect();
    idx.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    idx
}

/// Remove stale `batch_*.parquet` and `batch_*.parquet.tmp` shards from a
/// previous run so a smaller corpus never leaves orphaned outputs behind.
pub fn purge_stale_shards(dest: &Path) -> Result<(), std::io::Error> {
    for entry in fs::read_dir(dest)? {
        let path = entry?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        if (name.starts_with("batch_") && name.ends_with(".parquet"))
            || (name.starts_with("batch_") && name.ends_with(".parquet.tmp"))
        {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

/// Human-readable byte count for completion summaries.
pub fn human(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    for unit in UNITS {
        if value < 1024.0 || *unit == "TiB" {
            return format!("{value:.0} {unit}");
        }
        value /= 1024.0;
    }
    unreachable!()
}

/// Single-threaded sharded Parquet writer with `.tmp` staging and atomic
/// rename. File discovery stays sorted upstream; this writer preserves that
/// order. Parsing may run on worker threads, but all `write_batch` calls
/// must happen on one thread in sorted order.
///
/// The writer owns the exporter's [`SealedSchema`] (lockfile-verified
/// at construction) and enforces it on every `write_batch`. Each
/// shard's footer carries the seal as key-value metadata
/// (`schema_seal.id` / `.version` / `.fingerprint`).
pub struct ShardedParquetWriter {
    dest: PathBuf,
    sealed: SealedSchema,
    target_bytes: u64,
    row_group_target_bytes: usize,
    writer: Option<ArrowWriter<fs::File>>,
    cur_paths: Option<(PathBuf, PathBuf)>,
    output_idx: usize,
    row_group_bytes: usize,
}

impl ShardedParquetWriter {
    /// Create a writer for `batch_NNNN.parquet` shards under `dest`,
    /// governed by `sealed` (constructed via
    /// `tenk_raw_sealed_schema()` / `tenk_itemized_sealed_schema()`, which
    /// already verified the embedded lockfile at startup).
    pub fn new(
        dest: PathBuf,
        sealed: SealedSchema,
        target_bytes: u64,
        row_group_target_bytes: usize,
    ) -> Self {
        Self {
            dest,
            sealed,
            target_bytes,
            row_group_target_bytes,
            writer: None,
            cur_paths: None,
            output_idx: 0,
            row_group_bytes: 0,
        }
    }

    /// The sealed Arrow schema every shard is written with (seal-stamped
    /// top-level metadata included).
    pub fn arrow_schema(&self) -> Arc<Schema> {
        self.sealed.arrow_schema()
    }

    /// One-based index of the current shard (0 when nothing written yet).
    pub fn shard_index(&self) -> usize {
        self.output_idx
    }

    /// Append one batch, flushing a full row group and rotating shards as
    /// thresholds require. `uncompressed_bytes` tracks the buffered payload
    /// size driving row-group flushes.
    ///
    /// The batch is first enforced against the writer's sealed spec
    /// (field order/types, nullability and null counts, seal
    /// fingerprint); a violating batch errors before any shard file is
    /// touched.
    pub fn write_batch(
        &mut self,
        batch: &RecordBatch,
        uncompressed_bytes: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.sealed.enforce_batch(batch)?;

        if self.writer.is_none() {
            self.output_idx += 1;
            let final_path = self
                .dest
                .join(format!("batch_{:04}.parquet", self.output_idx));
            let tmp_path = self
                .dest
                .join(format!("batch_{:04}.parquet.tmp", self.output_idx));
            // Stamp the seal as plain Parquet key-value metadata too:
            // the Arrow schema's top-level metadata rides in the embedded
            // `ARROW:schema` hint, which not every reader surfaces, while
            // footer key-value pairs are visible to all of them.
            let props = WriterProperties::builder()
                .set_compression(Compression::ZSTD(Default::default()))
                .set_key_value_metadata(Some(vec![
                    KeyValue::new(
                        META_SCHEMA_SEAL_ID.to_string(),
                        self.sealed.id().to_string(),
                    ),
                    KeyValue::new(
                        META_SCHEMA_SEAL_VERSION.to_string(),
                        self.sealed.version().to_string(),
                    ),
                    KeyValue::new(
                        META_SCHEMA_SEAL_FINGERPRINT.to_string(),
                        self.sealed.fingerprint().to_string(),
                    ),
                ]))
                .build();
            let file = fs::File::create(&tmp_path)?;
            self.writer = Some(ArrowWriter::try_new(
                file,
                self.sealed.arrow_schema(),
                Some(props),
            )?);
            self.cur_paths = Some((tmp_path, final_path));
            self.row_group_bytes = 0;
        }

        let w = self.writer.as_mut().expect("writer open");
        w.write(batch)?;
        self.row_group_bytes += uncompressed_bytes;

        if self.row_group_bytes >= self.row_group_target_bytes {
            w.flush()?;
            self.row_group_bytes = 0;
            if u64::try_from(w.bytes_written()).unwrap_or(0) >= self.target_bytes {
                let w = self.writer.take().expect("writer open");
                w.close()?;
                let (tmp_path, final_path) = self.cur_paths.take().expect("shard paths set");
                fs::rename(&tmp_path, &final_path)?;
            }
        }
        Ok(())
    }

    /// Close the open shard (atomic rename) and return the shard count.
    pub fn finish(mut self) -> Result<usize, Box<dyn std::error::Error>> {
        if let Some(w) = self.writer.take() {
            w.close()?;
            let (tmp_path, final_path) = self.cur_paths.take().expect("shard paths set");
            fs::rename(&tmp_path, &final_path)?;
        }
        Ok(self.output_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accession_strips_known_suffixes_any_case() {
        let cases = [
            ("0001234567-23-000045.htm", "0001234567-23-000045"),
            ("0001234567-23-000045.HTM", "0001234567-23-000045"),
            ("0001234567-23-000045.html", "0001234567-23-000045"),
            ("0001234567-23-000045.HTML", "0001234567-23-000045"),
            ("0001234567-23-000045.txt", "0001234567-23-000045"),
            ("0001234567-23-000045.TXT", "0001234567-23-000045"),
        ];
        for (file, acc) in cases {
            assert_eq!(accession_from_path(Path::new(file)), acc);
        }
    }

    #[test]
    fn unsupported_files_are_skipped() {
        assert!(is_supported_filing_file(Path::new("a.htm")));
        assert!(is_supported_filing_file(Path::new("a.HTML")));
        assert!(is_supported_filing_file(Path::new("a.TXT")));
        assert!(!is_supported_filing_file(Path::new("a.csv")));
        assert!(!is_supported_filing_file(Path::new("a.pdf")));
        assert!(!is_supported_filing_file(Path::new(".tenk_manifest.csv")));
        assert!(!is_supported_filing_file(Path::new(".hidden.htm")));
    }

    #[test]
    fn collect_files_sorts_deterministically() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();
        fs::create_dir_all(dir.join("ZZZ")).unwrap();
        fs::create_dir_all(dir.join("AAA")).unwrap();
        fs::create_dir_all(dir.join(".hidden_dir")).unwrap();
        fs::write(dir.join("ZZZ").join("b.htm"), "b").unwrap();
        fs::write(dir.join("ZZZ").join("a.HTML"), "a").unwrap();
        fs::write(dir.join("ZZZ").join("u.TXT"), "u").unwrap();
        fs::write(dir.join("AAA").join("c.htm"), "c").unwrap();
        fs::write(dir.join("AAA").join("skip.csv"), "x").unwrap();
        fs::write(dir.join(".hidden_dir").join("h.htm"), "h").unwrap();
        let files = collect_tenk_filing_files(&dir).unwrap();
        let keys: Vec<(&str, &str)> = files
            .iter()
            .map(|(t, a, _)| (t.as_str(), a.as_str()))
            .collect();
        assert_eq!(
            keys,
            vec![("AAA", "c"), ("ZZZ", "a"), ("ZZZ", "b"), ("ZZZ", "u")]
        );
    }

    #[test]
    fn purge_removes_stale_shards_only() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();
        for name in [
            "batch_0001.parquet",
            "batch_0002.parquet.tmp",
            "keep.csv",
            "batch_notes.txt",
        ] {
            fs::write(dir.join(name), "x").unwrap();
        }
        purge_stale_shards(&dir).unwrap();
        let mut remaining: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        remaining.sort();
        assert_eq!(remaining, vec!["batch_notes.txt", "keep.csv"]);
    }

    fn raw_batch(schema: &Arc<Schema>) -> RecordBatch {
        use arrow_array::StringArray;
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(StringArray::from(vec!["AAPL"])),
                Arc::new(StringArray::from(vec![Some("0000320193")])),
                Arc::new(StringArray::from(vec!["0000320193-24-000001"])),
                Arc::new(StringArray::from(vec!["filing text"])),
            ],
        )
        .unwrap()
    }

    #[test]
    fn sharded_writer_rotates_and_renames_cleanly() {
        use crate::utils::tenk_schemas::tenk_raw_sealed_schema;

        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();

        let sealed = tenk_raw_sealed_schema();
        let schema = sealed.arrow_schema();
        let mut writer = ShardedParquetWriter::new(dir.clone(), sealed, 1, 1);

        for _ in 0..2 {
            let batch = raw_batch(&schema);
            writer.write_batch(&batch, 16).unwrap();
        }
        let shards = writer.finish().unwrap();
        assert_eq!(shards, 2);
        assert!(dir.join("batch_0001.parquet").is_file());
        assert!(dir.join("batch_0002.parquet").is_file());
        assert!(!dir.join("batch_0001.parquet.tmp").exists());
        assert!(!dir.join("batch_0002.parquet.tmp").exists());
    }

    #[test]
    fn sharded_writer_empty_input_produces_no_shards() {
        use crate::utils::tenk_schemas::tenk_raw_sealed_schema;

        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();

        let writer = ShardedParquetWriter::new(dir.clone(), tenk_raw_sealed_schema(), 1, 1);
        let shards = writer.finish().unwrap();
        assert_eq!(shards, 0);
        assert!(!dir.join("batch_0001.parquet").exists());
        assert!(!dir.join("batch_0001.parquet.tmp").exists());
    }

    #[test]
    fn sharded_writer_rejects_batches_that_violate_the_sealed_spec() {
        use crate::utils::tenk_schemas::tenk_raw_sealed_schema;
        use arrow_schema::Schema;

        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path().to_path_buf();

        let sealed = tenk_raw_sealed_schema();
        let schema = sealed.arrow_schema();
        let mut writer = ShardedParquetWriter::new(dir.clone(), sealed, 1, 1);

        // Same fields, no seal stamp (bare `Schema::new`): the writer
        // must refuse before creating any shard file (first seal key
        // checked is `schema_seal.id`).
        let bare = Arc::new(Schema::new(
            schema
                .fields()
                .iter()
                .map(|f| (**f).clone())
                .collect::<Vec<_>>(),
        ));
        let err = writer.write_batch(&raw_batch(&bare), 16).unwrap_err();
        assert!(
            err.to_string()
                .contains("missing or mismatched seal (expected tenk_raw)"),
            "{err}"
        );

        // Reordered fields (all Utf8, so `try_new` alone accepts the
        // arrays): positional order enforcement must refuse.
        let reversed_fields: Vec<_> = schema
            .fields()
            .iter()
            .rev()
            .map(|f| (**f).clone())
            .collect();
        let reversed_schema = Arc::new(Schema::new_with_metadata(
            reversed_fields,
            schema.metadata().clone(),
        ));
        let reversed_batch = raw_batch(&reversed_schema);
        let err = writer.write_batch(&reversed_batch, 16).unwrap_err();
        assert!(
            err.to_string()
                .contains("column 0 expected `ticker_symbol`, got `raw_text`"),
            "{err}"
        );

        // Nullable column (`cik`) made non-nullable, seal intact: exact
        // nullability enforcement must refuse (previously this passed
        // `enforce_batch` and failed inside `ArrowWriter::write`).
        use arrow_schema::Field;
        let mut nullability_fields: Vec<Field> =
            schema.fields().iter().map(|f| (**f).clone()).collect();
        let cik = &nullability_fields[1];
        nullability_fields[1] = Field::new(cik.name(), cik.data_type().clone(), false)
            .with_metadata(cik.metadata().clone());
        let nullability_schema = Arc::new(Schema::new_with_metadata(
            nullability_fields,
            schema.metadata().clone(),
        ));
        let err = writer
            .write_batch(&raw_batch(&nullability_schema), 16)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("column `cik` nullability mismatch"),
            "{err}"
        );

        // Wrong seal version, fields intact: the full stamp must match.
        use crate::utils::tenk_schemas::META_SCHEMA_SEAL_VERSION;
        let mut wrong_version_meta = schema.metadata().clone();
        wrong_version_meta.insert(META_SCHEMA_SEAL_VERSION, "999");
        let wrong_version_schema = Arc::new(Schema::new_with_metadata(
            schema
                .fields()
                .iter()
                .map(|f| (**f).clone())
                .collect::<Vec<_>>(),
            wrong_version_meta,
        ));
        let err = writer
            .write_batch(&raw_batch(&wrong_version_schema), 16)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("missing or mismatched seal (expected 1)"),
            "{err}"
        );

        // All rejections happened before any file was touched, and the
        // writer is still usable/empty.
        assert_eq!(writer.finish().unwrap(), 0);
        assert!(!dir.join("batch_0001.parquet").exists());
        assert!(!dir.join("batch_0001.parquet.tmp").exists());
    }

    #[test]
    fn row_order_is_cik_major_with_nulls_first() {
        // Empty CIK/date sorts before any real value; ties break by
        // accession then ticker for a total deterministic order.
        let a = TenkRowOrder::new(None, None, "B", "ZZZ");
        let b = TenkRowOrder::new(Some("0000320193"), Some("2024-02-02"), "A", "AAA");
        assert!(a < b);
        let c = TenkRowOrder::new(Some("0000320193"), Some("2024-02-02"), "A", "AAA");
        let d = TenkRowOrder::new(Some("0000320193"), Some("2024-03-01"), "A", "AAA");
        assert!(c < d);
    }

    #[test]
    fn cik_ordering_sorts_keys_not_bytes() {
        use std::collections::HashMap;
        let files = vec![
            (
                "ZZZ".to_string(),
                "0002".to_string(),
                PathBuf::from("/x/ZZZ/0002.htm"),
            ),
            (
                "AAA".to_string(),
                "0001".to_string(),
                PathBuf::from("/x/AAA/0001.htm"),
            ),
            (
                "MMM".to_string(),
                "0003".to_string(),
                PathBuf::from("/x/MMM/0003.htm"),
            ),
        ];
        let mut lookup: HashMap<(String, String), (Option<String>, String)> = HashMap::new();
        lookup.insert(
            ("ZZZ".to_string(), "0002".to_string()),
            (Some("0000000003".to_string()), "2024-03-01".to_string()),
        );
        lookup.insert(
            ("AAA".to_string(), "0001".to_string()),
            (Some("0000000001".to_string()), "2024-01-01".to_string()),
        );
        // MMM missing → ("", "") → sorts first.
        let order = cik_ordering(&files, |key: &(String, String)| match lookup.get(key) {
            Some((cik, date)) => (cik.as_deref(), Some(date.as_str())),
            None => (None, None),
        });
        let tickers: Vec<&str> = order.iter().map(|&i| files[i].0.as_str()).collect();
        assert_eq!(tickers, vec!["MMM", "AAA", "ZZZ"]);
    }
}
