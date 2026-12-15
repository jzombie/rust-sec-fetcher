//! Strict `.tenk_manifest.csv` loader shared by the 10-K pipeline.
//!
//! Single source of truth for manifest parsing, used by
//! `tenk-parser-audit` (via `sec-fetcher-tenk-parser-audit`) and
//! `tenk-raw-to-parquet`. Both stages previously re-implemented this CSV
//! reader with divergent header and duplicate-conflict rules; any drift
//! silently splits the datasets (one stage aborts while the other ships
//! NULL CIKs). All validation lives here so the contract cannot drift:
//!
//! * Strict arity (`.flexible(false)`): ragged rows are errors.
//! * Header must contain every [`TENK_MANIFEST_HEADER`] column; anything
//!   missing is an error. Column order does not matter.
//! * Keys are `(sanitized ticker, normalized accession)` via
//!   [`sanitize_path_component`] and [`normalize_accession`], so `BF/A`
//!   matches the `BF_A` directory and dash/padding/case variants converge.
//! * Empty join keys are errors.
//! * CIKs normalize via [`normalize_cik`]: blank stays `None`, valid values
//!   zero-pad to 10 digits, zero/malformed values are errors.
//! * Duplicate `(ticker, accession)` rows must agree on every field;
//!   conflicting duplicates are errors, identical rows are idempotent.
//! * A missing file yields an empty map (hand-assembled directories keep
//!   blank annotations); every other I/O or parse failure propagates.
//!
//! [`TENK_MANIFEST_HEADER`]: sec_fetcher_shared::TENK_MANIFEST_HEADER
//! [`sanitize_path_component`]: sec_fetcher_shared::sanitize_path_component
//! [`normalize_accession`]: sec_fetcher_shared::normalize_accession
//! [`normalize_cik`]: sec_fetcher_shared::normalize_cik

use std::collections::HashMap;
use std::path::Path;

/// One manifest record: normalized CIK (`None` when the cell is blank),
/// trimmed filed date, form, and primary document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TenkManifestEntry {
    /// Zero-padded 10-digit CIK, or `None` when the manifest cell is blank
    /// (row kept for ordering with NULL output downstream).
    pub cik: Option<String>,
    /// Trimmed filed date (`YYYY-MM-DD`); `""` when blank (sorts first).
    pub filed_date: String,
    /// Trimmed form (`10-K`, `10-K/A`, ...).
    pub form: String,
    /// Trimmed primary document filename.
    pub primary_document: String,
}

/// Manifest join map: `(sanitized ticker, normalized accession)` →
/// [`TenkManifestEntry`].
pub type TenkManifestMap = HashMap<(String, String), TenkManifestEntry>;

/// Load `.tenk_manifest.csv` with the pipeline-wide strict contract.
///
/// See the module docs for the full rule list. Returns an empty map only
/// when the file is missing; all other failures propagate.
pub fn load_tenk_manifest(path: &Path) -> Result<TenkManifestMap, Box<dyn std::error::Error>> {
    use sec_fetcher_shared::{
        TENK_MANIFEST_COL_ACCESSION, TENK_MANIFEST_COL_CIK, TENK_MANIFEST_COL_FILED_DATE,
        TENK_MANIFEST_COL_FORM, TENK_MANIFEST_COL_PRIMARY_DOCUMENT, TENK_MANIFEST_COL_TICKER,
        normalize_accession, normalize_cik, sanitize_path_component,
    };
    let mut map = TenkManifestMap::new();
    let mut rdr = match csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_path(path)
    {
        Ok(rdr) => rdr,
        Err(e) => {
            if matches!(
                e.kind(),
                csv::ErrorKind::Io(io) if io.kind() == std::io::ErrorKind::NotFound
            ) {
                return Ok(map);
            }
            return Err(e.into());
        }
    };
    let headers = rdr.headers()?.clone();
    let find = |name: &str| {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("manifest CSV is missing column `{name}`"))
    };
    let (ticker_idx, cik_idx, acc_idx, filed_idx, form_idx, doc_idx) = (
        find(TENK_MANIFEST_COL_TICKER)?,
        find(TENK_MANIFEST_COL_CIK)?,
        find(TENK_MANIFEST_COL_ACCESSION)?,
        find(TENK_MANIFEST_COL_FILED_DATE)?,
        find(TENK_MANIFEST_COL_FORM)?,
        find(TENK_MANIFEST_COL_PRIMARY_DOCUMENT)?,
    );
    for result in rdr.records() {
        let record = result?;
        let get = |idx: usize| record.get(idx).unwrap_or_default();
        let ticker = sanitize_path_component(get(ticker_idx).trim());
        if ticker.is_empty() {
            return Err("manifest CSV row has empty ticker".into());
        }
        let acc = normalize_accession(get(acc_idx));
        if acc.is_empty() {
            return Err("manifest CSV row has empty accession".into());
        }
        let cik = normalize_cik(get(cik_idx)).map_err(|e| format!("manifest CSV row has {e}"))?;
        let entry = TenkManifestEntry {
            cik,
            filed_date: get(filed_idx).trim().to_string(),
            form: get(form_idx).trim().to_string(),
            primary_document: get(doc_idx).trim().to_string(),
        };
        let key = (ticker, acc);
        if let Some(existing) = map.get(&key)
            && existing != &entry
        {
            return Err(format!("manifest CSV has conflicting rows for {key:?}").into());
        }
        map.insert(key, entry);
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_manifest(dir: &std::path::Path, body: &str) -> std::path::PathBuf {
        let path = dir.join(".tenk_manifest.csv");
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn missing_file_yields_empty_map() {
        let map = load_tenk_manifest(std::path::Path::new("/nonexistent/manifest.csv")).unwrap();
        assert!(map.is_empty());
    }

    #[test]
    fn normalizes_keys_and_blank_cik() {
        let dir =
            std::env::temp_dir().join(format!("tenk_manifest_shared_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_manifest(
            &dir,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             BF/A,320193,0001-01-000001,2024-02-02,10-K,doc.htm\n\
             IBM,,0002-02-000002,2024-02-02,10-K,doc.htm\n",
        );
        let map = load_tenk_manifest(&path).unwrap();
        assert_eq!(map.len(), 2);
        let norm = sec_fetcher_shared::normalize_accession("0001-01-000001");
        let entry = &map[&("BF_A".to_string(), norm)];
        assert_eq!(entry.cik.as_deref(), Some("0000320193"));
        assert_eq!(entry.form, "10-K");
        let norm2 = sec_fetcher_shared::normalize_accession("0002-02-000002");
        assert!(map[&("IBM".to_string(), norm2)].cik.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_form_column_is_an_error() {
        let dir =
            std::env::temp_dir().join(format!("tenk_manifest_no_form_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_manifest(
            &dir,
            "ticker,cik,accession,filed_date,primary_document\n\
             AAPL,320193,0001,2024-02-02,doc.htm\n",
        );
        assert!(load_tenk_manifest(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn conflicting_form_is_an_error() {
        let dir = std::env::temp_dir().join(format!(
            "tenk_manifest_form_conflict_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_manifest(
            &dir,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             AAPL,320193,0001,2024-02-02,10-K,doc.htm\n\
             AAPL,320193,0001,2024-02-02,10-K/A,doc.htm\n",
        );
        assert!(load_tenk_manifest(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_cik_and_empty_keys_are_errors() {
        let dir =
            std::env::temp_dir().join(format!("tenk_manifest_bad_row_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = write_manifest(
            &dir,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             AAPL,0,0001,2024-02-02,10-K,doc.htm\n",
        );
        assert!(load_tenk_manifest(&path).is_err());
        let path = write_manifest(
            &dir,
            "ticker,cik,accession,filed_date,form,primary_document\n\
             ,320193,0001,2024-02-02,10-K,doc.htm\n",
        );
        assert!(load_tenk_manifest(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
