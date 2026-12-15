//! Audit the 10-K section parser against a local directory of filing documents.
//!
//! Reads every file (or every `.htm`/`.html`/`.txt` file) under a given input
//! directory, runs [`extract_sections_from_document`] on each one, and writes
//! the results to a CSV.  There are **no network calls** — all documents are
//! assumed to already exist on disk.
//!
//! This is useful for:
//! - Testing parser changes against a known corpus without hitting EDGAR.
//! - Re-running the parser on filings previously saved by `pull-tenk-items`
//!   (one `<TICKER>/` subdir per ticker under the corpus directory).
//! - Bulk-evaluating parser quality or performance.
//!
//! # Usage
//!
//! ```sh
//! cargo run -p sec-fetcher-tenk-parser-audit --bin tenk-parser-audit --release
//! ```
//!
//! Defaults resolve from the shared data root; run with `--help` for paths.
//!
//! Operational notes: filings parse in parallel chunks with ordered CSV
//! writes, so output is identical to a single-threaded run. `html2text`
//! panics on some malformed EDGAR documents (known upstream byte-index
//! bug); these are caught and recovered via the tag-strip fallback, but
//! the default panic hook still prints
//! `thread '<unnamed>' panicked at html2text-…` lines to stderr —
//! alarming but harmless. Progress prints per chunk, so chunks holding
//! several 15–20 MB filings show no output for minutes at a time.
//!
//! # Output columns
//!
//! Same columns originally produced by the old combined `pull-tenk-audit`
//! binary, except that `cik`, `filed_date`, and `form_type` come from the
//! `.tenk_manifest.csv` written by `pull-tenk-items` (blank when the audit
//! runs against a directory with no manifest).
//!
//! | Column | Description |
//! |--------|-------------|
//! | `ticker` | Ticker symbol (from path when available) |
//! | `cik` | CIK from the pull manifest (blank when no manifest) |
//! | `accession_number` | Accession number (from filename when available) |
//! | `filed_date` | Filing date from the pull manifest (blank when no manifest) |
//! | `form_type` | Form from the pull manifest, e.g. `10-K` or `10-K/A` (blank when no manifest) |
//! | `is_adequate` | `true` when `item_1_chars >= 400 AND item_7_chars >= 2000` |
//! | `item_1_snippet` | First 150 chars of Item 1, whitespace-collapsed |
//! | `item_7_snippet` | First 150 chars of Item 7, whitespace-collapsed |
//! | `items_found` | Semicolon-separated list of item keys extracted |
//! | `item_1_chars` ... `item_16_chars` | Character count for every `TenKItem` |
//! | `error` | Non-empty when the parse step failed |

use clap::{CommandFactory, FromArgMatches, Parser};
use csv::WriterBuilder;
use rayon::prelude::*;
use sec_fetcher::{
    enums::TenKItem,
    parsers::{
        extract_sections_from_document, resolve_tenk_audit_csv, resolve_tenk_items_dir,
        resolve_tenk_manifest_csv,
    },
};
use sec_fetcher_tenk_parser_audit::{
    build_row, collect_files, guess_accession, guess_ticker, header_columns, load_manifest,
    normalize_accession,
};
use std::collections::HashMap;
use std::path::PathBuf;
use strum::IntoEnumIterator;
use tracing::{error, info, warn};

// ── CLI ───────────────────────────────────────────────────────────────────────

#[derive(Parser)]
#[command(
    name = "tenk-parser-audit",
    about = "Audit the 10-K section parser on a local directory of filing documents"
)]
struct Args {
    /// Directory containing filing documents to parse (searched recursively).
    #[arg(long, short = 'd')]
    dir: Option<PathBuf>,

    /// Path to the output CSV.
    #[arg(long, short = 'o')]
    output: Option<PathBuf>,

    /// Optional extension filter (e.g., "*.htm", "*.html").
    /// Default: process all files (skipping hidden files). Binary exhibits
    /// (PDFs, images, zips) are skipped by extension + size guard below, so a
    /// broad default won't load them into memory as strings.
    #[arg(long, short = 'p', default_value = "*")]
    pattern: String,
}

/// Filings parsed per parallel chunk: bounds peak RAM (raw text plus all
/// extracted sections for a few large filings) while keeping all cores
/// busy. Workers return finished CSV rows, so only one chunk of sections
/// is ever alive at once.
const PARSE_CHUNK_SIZE: usize = 16;

/// Worker thread stack for the dedicated parse pool.
/// `extract_sections_from_document` runs html5ever DOM construction plus
/// html2text layout recursion, which assumes a main-thread-sized stack
/// budget (see `LARGE_FILE_BYTES` in `parse_10k_sections`). Rayon worker
/// threads default to small OS stacks that overflow on deeply nested
/// filings, aborting the process, so parsing runs on this explicit budget
/// instead.
const WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Files larger than this are never read into memory as text.
///
/// Known-binary exhibits (PDFs, images, zips) are skipped by extension,
/// and this size guard catches accidentally matched large binaries. The
/// largest observed 10-K is ~89 MB, so 100 MB covers the full corpus.
const MAX_FILING_BYTES: u64 = 100 * 1024 * 1024;

/// One processed filing: the finished CSV row plus the metadata the
/// ordered write phase needs for logging and error counting.
///
/// Row assembly lives entirely in [`process_one_file`] — the exact
/// single-threaded logic, factored out — so parallel parsing cannot change
/// CSV output: workers are a pure function of (file bytes, manifest,
/// item keys), and rows are written in sorted-file order.
struct AuditedFiling {
    /// Finished CSV record, as written.
    row: Vec<String>,
    /// True when the filing counts toward the error summary (binary skip,
    /// unreadable file, or unparsable document).
    failed: bool,
    /// `relative` display path, for ordered progress logging.
    relative: String,
    /// Item count from a successful parse, for ordered logging.
    item_count: Option<usize>,
    /// `parse: ...` message from a failed parse, for ordered logging.
    parse_error: Option<String>,
}

/// Process one filing into its CSV row: manifest tagging, binary/read
/// guards, section extraction, and row assembly.
///
/// Pure function of its inputs (no shared mutable state), so it runs on
/// any thread with byte-identical results. Mirrors the historical
/// single-threaded loop step for step.
fn process_one_file(
    file_path: &std::path::Path,
    dir: &std::path::Path,
    manifest: &HashMap<(String, String), (String, String, String)>,
    item_keys: &[String],
) -> AuditedFiling {
    use sec_fetcher_tenk_parser_audit::ManifestEntry;

    let relative = file_path
        .strip_prefix(dir)
        .unwrap_or(file_path)
        .display()
        .to_string();

    let ticker = guess_ticker(file_path, dir);
    let accession = guess_accession(file_path);

    // Tag from the pull manifest when available; blanks otherwise.
    // Keys are normalized at the boundary (sanitized ticker, normalized
    // accession) to match `load_manifest`, so dash/padding/case variants
    // on either side still join.
    let (cik, filed_date, form_type): ManifestEntry = manifest
        .get(&(
            sec_fetcher_shared::sanitize_path_component(ticker.trim()),
            normalize_accession(&accession),
        ))
        .cloned()
        .unwrap_or_default();

    // Skip known-binary exhibits without reading them into memory (see
    // `MAX_FILING_BYTES` for the size guard rationale).
    if let Some(reason) = binary_skip_reason(file_path, MAX_FILING_BYTES) {
        let row = build_row(
            &ticker,
            &cik,
            &accession,
            &filed_date,
            &form_type,
            item_keys,
            "",
            None,
            false,
            &reason,
        );
        return AuditedFiling {
            row,
            failed: true,
            relative,
            item_count: None,
            parse_error: None,
        };
    }

    let raw = match std::fs::read_to_string(file_path) {
        Ok(text) => text,
        Err(e) => {
            let row = build_row(
                &ticker,
                &cik,
                &accession,
                &filed_date,
                &form_type,
                item_keys,
                "",
                None,
                false,
                &format!("read: {e}"),
            );
            return AuditedFiling {
                row,
                failed: true,
                relative,
                item_count: None,
                parse_error: None,
            };
        }
    };

    let (sections_map, err_msg, item_count) = match extract_sections_from_document(&raw) {
        Ok(sections) => {
            let n = sections.keys().count();

            // Convert TenKSections → HashMap<String, String> for the
            // generic audit library.
            let map: HashMap<String, String> = sections
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            (Some(map), String::new(), Some(n))
        }
        Err(e) => {
            let msg = format!("parse: {e}");
            (None, msg, None)
        }
    };

    let is_adequate = is_adequate_for(sections_map.as_ref());

    let items_found = items_found_str(sections_map.as_ref(), item_keys);

    let failed = sections_map.is_none();
    let parse_error = if failed { Some(err_msg.clone()) } else { None };

    let row = build_row(
        &ticker,
        &cik,
        &accession,
        &filed_date,
        &form_type,
        item_keys,
        &items_found,
        sections_map.as_ref(),
        is_adequate,
        &err_msg,
    );
    AuditedFiling {
        row,
        failed,
        relative,
        item_count,
        parse_error,
    }
}

// ── Entry point ───────────────────────────────────────────────────────────────

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::builder()
                .with_default_directive(tracing::Level::INFO.into())
                .from_env_lossy()
                .add_directive("html5ever=off".parse().unwrap())
                .add_directive("selectors=off".parse().unwrap()),
        )
        .init();

    let args = Args::from_arg_matches(
        &Args::command()
            .mut_arg("dir", |a| {
                a.help(format!(
                    "Directory containing filing documents to parse (searched recursively). Defaults to `{}`.",
                    resolve_tenk_items_dir(None)
                ))
            })
            .mut_arg("output", |a| {
                a.help(format!(
                    "Path to the output CSV. Defaults to `{}`.",
                    resolve_tenk_audit_csv(None)
                ))
            })
            .get_matches(),
    )?;
    let dir = PathBuf::from(resolve_tenk_items_dir(
        args.dir.as_ref().and_then(|p| p.to_str()),
    ));
    let output = PathBuf::from(resolve_tenk_audit_csv(
        args.output.as_ref().and_then(|p| p.to_str()),
    ));

    // Build the ordered item-key list once (used by both header and rows).
    let item_keys: Vec<String> = TenKItem::iter().map(|i| i.map_key()).collect();

    // ── Load the accession→form manifest (when present) ─────────────────────
    //
    // Written by `pull-tenk-items` into the corpus root. Absent for
    // hand-assembled directories — rows then keep blank cik/filed_date/
    // form_type, the old offline behavior.
    let dir_str = dir.to_string_lossy().into_owned();
    let manifest_path = resolve_tenk_manifest_csv(Some(&dir_str));
    // Strict manifest contract (shared with `tenk-raw-to-parquet`): a
    // missing file yields blank cik/filed_date/form_type, while corrupt
    // rows abort instead of silently degrading downstream joins.
    let manifest = load_manifest(std::path::Path::new(&manifest_path))?;
    info!(
        "Manifest: {} tagged filing(s) loaded from {:?}",
        manifest.len(),
        manifest_path
    );

    // ── Build header ──────────────────────────────────────────────────────────

    let header = header_columns(&item_keys);

    // ── Collect files ─────────────────────────────────────────────────────────

    let all_files = collect_files(&dir, &args.pattern)?;
    let total = all_files.len();
    info!(
        "Found {} files under {:?} (pattern: {})",
        total, dir, args.pattern
    );

    if total == 0 {
        warn!("No files matched — nothing to do.");
        return Ok(());
    }

    // ── Open output CSV ───────────────────────────────────────────────────────

    let mut writer = WriterBuilder::new().has_headers(true).from_path(&output)?;
    writer.write_record(&header)?;

    // ── Process each file ─────────────────────────────────────────────────────
    //
    // Parsing is CPU-bound (`html2text` rendering per filing), so filings
    // are parsed in bounded parallel chunks across all cores while writes
    // stay single-threaded in sorted-file order. `process_one_file` is a
    // pure function of (file bytes, manifest, item keys), so CSV output is
    // byte-identical to the historical single-threaded loop — only log
    // lines move from parse time to (ordered) write time.
    let pool = rayon::ThreadPoolBuilder::new()
        .stack_size(WORKER_STACK_BYTES)
        .build()?;

    let mut errors = 0usize;
    let mut done = 0usize;

    for chunk in all_files.chunks(PARSE_CHUNK_SIZE) {
        let processed: Vec<AuditedFiling> = pool.install(|| {
            chunk
                .par_iter()
                .map(|file_path| process_one_file(file_path, &dir, &manifest, &item_keys))
                .collect()
        });

        for filing in processed {
            info!("[{}/{}] {}", done + 1, total, filing.relative);
            if let Some(msg) = &filing.parse_error {
                error!("  {}: {}", filing.relative, msg);
            } else if let Some(n) = filing.item_count {
                info!("  {} — {} items", filing.relative, n);
            }
            writer.write_record(&filing.row)?;

            if filing.failed {
                errors += 1;
            }
            done += 1;
        }
    }

    writer.flush()?;

    if errors > 0 {
        warn!(
            "Completed with {} error(s) — see 'error' column in output.",
            errors
        );
    } else {
        info!("Completed successfully — {} files parsed.", total);
    }

    Ok(())
}

/// Returns a skip reason when `path` is a known-binary exhibit or exceeds
/// `max_bytes`; `None` means it is safe to `read_to_string`.
fn binary_skip_reason(path: &std::path::Path, max_bytes: u64) -> Option<String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    const BINARY_EXTS: &[&str] = &[
        "pdf", "png", "jpg", "jpeg", "gif", "xlsx", "zip", "js", "css",
    ];
    if BINARY_EXTS.contains(&ext.as_str()) {
        return Some(format!("skip: binary .{} exhibit", ext));
    }
    if let Ok(meta) = std::fs::metadata(path)
        && meta.len() > max_bytes
    {
        return Some(format!("skip: file too large ({} bytes)", meta.len()));
    }
    None
}

/// Filing is adequate when Item 1 has at least 400 chars and Item 7 has at
/// least 2000 chars. Missing sections count as zero length, so `None`
/// (unparsed document) is never adequate.
fn is_adequate_for(sections_map: Option<&HashMap<String, String>>) -> bool {
    sections_map
        .map(|m| {
            let item1_len = m.get("item_1").map(|s| s.len()).unwrap_or(0);
            let item7_len = m.get("item_7").map(|s| s.len()).unwrap_or(0);
            item1_len >= 400 && item7_len >= 2000
        })
        .unwrap_or(false)
}

/// Semicolon-joined list of `item_keys` present in `sections_map`, in key
/// order. Empty when the document failed to parse.
fn items_found_str(sections_map: Option<&HashMap<String, String>>, item_keys: &[String]) -> String {
    sections_map
        .map(|m| {
            item_keys
                .iter()
                .filter(|key| m.contains_key(key.as_str()))
                .cloned()
                .collect::<Vec<_>>()
                .join(";")
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_extensions_are_skipped_case_insensitively() {
        assert_eq!(
            binary_skip_reason(std::path::Path::new("exhibit.PDF"), u64::MAX),
            Some("skip: binary .pdf exhibit".to_string())
        );
        assert_eq!(
            binary_skip_reason(std::path::Path::new("image.GIF"), u64::MAX),
            Some("skip: binary .gif exhibit".to_string())
        );
        assert_eq!(
            binary_skip_reason(std::path::Path::new("doc.htm"), u64::MAX),
            None
        );
        assert_eq!(
            binary_skip_reason(std::path::Path::new("noext"), u64::MAX),
            None
        );
    }

    #[test]
    fn oversized_files_are_skipped() {
        let dir = std::env::temp_dir().join(format!("tenk_audit_skip_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("filing.htm");
        std::fs::write(&path, "0123456789").unwrap();
        assert_eq!(binary_skip_reason(&path, 100), None);
        let reason = binary_skip_reason(&path, 5).unwrap();
        assert!(reason.starts_with("skip: file too large (10 bytes)"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_is_not_skipped() {
        assert_eq!(
            binary_skip_reason(std::path::Path::new("/nonexistent-xyz/f.htm"), 10),
            None
        );
    }

    #[test]
    fn adequacy_requires_both_item_thresholds() {
        let mut full = HashMap::new();
        full.insert("item_1".to_string(), "x".repeat(400));
        full.insert("item_7".to_string(), "y".repeat(2000));
        assert!(is_adequate_for(Some(&full)));

        let mut short_item7 = HashMap::new();
        short_item7.insert("item_1".to_string(), "x".repeat(400));
        short_item7.insert("item_7".to_string(), "y".repeat(1999));
        assert!(!is_adequate_for(Some(&short_item7)));

        let mut short_item1 = HashMap::new();
        short_item1.insert("item_1".to_string(), "x".repeat(399));
        short_item1.insert("item_7".to_string(), "y".repeat(2000));
        assert!(!is_adequate_for(Some(&short_item1)));

        assert!(!is_adequate_for(None));
        assert!(!is_adequate_for(Some(&HashMap::new())));
    }

    #[test]
    fn items_found_lists_present_keys_in_order() {
        let keys = vec![
            "item_1".to_string(),
            "item_7".to_string(),
            "item_8".to_string(),
        ];
        let mut sections = HashMap::new();
        sections.insert("item_7".to_string(), "a".to_string());
        sections.insert("item_1".to_string(), "b".to_string());
        assert_eq!(items_found_str(Some(&sections), &keys), "item_1;item_7");
        assert_eq!(items_found_str(None, &keys), "");
    }

    #[test]
    fn process_one_file_is_deterministic_and_order_stable() {
        use strum::IntoEnumIterator;

        let dir =
            std::env::temp_dir().join(format!("tenk_audit_parallel_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("AAA")).unwrap();
        // Plain-text filing (SGML path): fast and fully deterministic.
        std::fs::write(dir.join("AAA").join("f1.txt"), "no items here").unwrap();
        std::fs::write(dir.join("AAA").join("f2.txt"), "no items here").unwrap();
        // Binary exhibit: exercises the skip path.
        std::fs::write(dir.join("AAA").join("exhibit.pdf"), "%PDF-1.4").unwrap();

        let item_keys: Vec<String> = TenKItem::iter().map(|i| i.map_key()).collect();
        let manifest: HashMap<(String, String), (String, String, String)> = HashMap::new();
        let files = [
            dir.join("AAA").join("f1.txt"),
            dir.join("AAA").join("f2.txt"),
            dir.join("AAA").join("exhibit.pdf"),
        ];

        // Same input twice → byte-identical rows (thread-safe purity).
        let first: Vec<Vec<String>> = files
            .iter()
            .map(|p| process_one_file(p, &dir, &manifest, &item_keys).row)
            .collect();
        let second: Vec<Vec<String>> = files
            .iter()
            .map(|p| process_one_file(p, &dir, &manifest, &item_keys).row)
            .collect();
        assert_eq!(first, second);
        // Every row has one cell per header column, in header order.
        let header = header_columns(&item_keys);
        for row in &first {
            assert_eq!(row.len(), header.len());
        }
        // The binary exhibit row carries its skip reason in `error`.
        assert!(first[2].last().unwrap().starts_with("skip: binary"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
