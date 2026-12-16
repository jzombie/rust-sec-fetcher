//! Locked Parquet contracts for the 10-K exports.
//!
//! [`schema-seal`](https://crates.io/crates/schema-seal) [`TableSchema`]s
//! committed as unsigned lockfiles (`schemas/<id>.v<version>.json`):
//! drift detection only, no keys, no signatures. `cargo test` fails if
//! code-derived canonical bytes differ from the file.
//!
//! Workflow:
//!
//! ```sh
//! # Dump code-derived specs after editing (writes schemas/*.json):
//! cargo run --example dump_tenk_schemas
//! # Review the git diff, bump `version` in this file for the change,
//! # then re-dump.
//! # Breaking changes (rename / type / tighten) start a new `id`
//! # (e.g. `tenk_raw_v2`), never an in-place edit.
//! ```
//!
//! Shapes covered:
//! - `tenk_raw` — `tenk-raw-to-parquet` shards (see
//!   [`crate::utils::tenk_parquet`]).
//! - `tenk_itemized` — `tenk-itemized-to-parquet` shards.
//!
//! Ownership is split deliberately, and reconciled by tests on every run:
//! column *names* stay single-sourced in `sec_fetcher_shared` (the
//! `TENK_*_PARQUET_COLUMNS` arrays), while these specs own each column's
//! logical type, nullability, and description, locked in `schemas/*.json`.
//! Each exporter's Arrow schema is derived from its spec via
//! [`schema_seal::to_sealed_arrow_schema`]: per-column descriptions ride
//! as field metadata and the seal stamps the top-level metadata, both
//! persisted in the Parquet footer (`field.metadata["description"]` in
//! pyarrow / HF `datasets`). `arrow_schemas_match_specs` asserts the derived schemas
//! agree with the shared name arrays, and a Parquet round-trip test
//! asserts the footer that actually ships.
//!
//! `order_significant` is `true`: Parquet column order is part of the
//! wire format and consumers may read shards by position.
//!
//! At startup each exporter constructs a [`SealedSchema`], which
//! verifies the embedded lockfile fingerprint against the compiled
//! spec. The derived Arrow schema stamps `schema_seal.id` /
//! `.version` / `.fingerprint` in its top-level metadata, and
//! `ShardedParquetWriter` writes the same seal as Parquet key-value
//! metadata. Batches are assembled via [`SealedSchema::build_batch`]
//! (named columns checked against the spec) and re-enforced by the
//! writer on every `write_batch`; both delegate to the upstream
//! `schema_seal::Validator` (`build_record_batch` /
//! `Validate<RecordBatch>`).
//!
//! Only the sealed-schema derivations are public API (none expose
//! `TableSchema` in their signatures); the spec constructors stay
//! crate-private so this crate's SemVer is not coupled to it.
//!
//! [`TableSchema`]: schema_seal::TableSchema

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::Schema;
use schema_seal::{ColumnSpec, LogicalType, TableSchema, Validate, Validator};

/// Committed `tenk_raw` lockfile, embedded at compile time so startup
/// verification needs no filesystem or repo checkout.
const TENK_RAW_LOCKFILE: &str = include_str!("../../schemas/tenk_raw.v1.json");
/// Committed `tenk_itemized` lockfile, embedded at compile time.
const TENK_ITEMIZED_LOCKFILE: &str = include_str!("../../schemas/tenk_itemized.v1.json");

/// Seal metadata keys (`schema_seal.id` / `.version` / `.fingerprint`),
/// owned upstream by `schema-seal` and re-exported here under the names
/// existing callers already use.
pub use schema_seal::{
    META_SCHEMA_SEAL_FINGERPRINT, META_SCHEMA_SEAL_ID, META_SCHEMA_SEAL_VERSION,
};

fn col(name: &str, logical_type: LogicalType, nullable: bool, description: &str) -> ColumnSpec {
    ColumnSpec {
        name: name.into(),
        logical_type,
        nullable,
        description: Some(description.into()),
        attrs: Default::default(),
    }
}

/// `tenk-raw-to-parquet` contract (one row per filing, full raw text).
/// Crate-private: `TableSchema` must not leak into the public API.
pub(crate) fn tenk_raw_spec() -> TableSchema {
    use sec_fetcher_shared::{
        TENK_AUDIT_COL_ACCESSION, TENK_AUDIT_COL_CIK, TENK_PARQUET_COL_RAW_TEXT,
        TENK_PARQUET_COL_TICKER_SYMBOL,
    };
    TableSchema {
        id: "tenk_raw".into(),
        version: "1".into(),
        description: Some("Raw 10-K filings: one row per filing with full document text.".into()),
        order_significant: true,
        columns: vec![
            col(
                TENK_PARQUET_COL_TICKER_SYMBOL,
                LogicalType::Utf8,
                false,
                "Directory ticker the filing was pulled under (sanitized on disk, e.g. BF_A for BF/A).",
            ),
            col(
                TENK_AUDIT_COL_CIK,
                LogicalType::Utf8,
                true,
                "CIK of the issuer, zero-padded 10-digit SEC identifier.",
            ),
            col(
                TENK_AUDIT_COL_ACCESSION,
                LogicalType::Utf8,
                false,
                "EDGAR accession of the filing, canonical dashed form.",
            ),
            col(
                TENK_PARQUET_COL_RAW_TEXT,
                LogicalType::Utf8,
                false,
                "Full filing document text, lossy UTF-8 decoded.",
            ),
        ],
    }
}

/// `tenk-itemized-to-parquet` contract (one row per filing, Item 1/7 text
/// plus audit annotations). All strings stay `Utf8` — notably `filed_date`
/// is a `YYYY-MM-DD` string, not a date type — and the two flags are
/// non-nullable `Boolean`, matching the writers' `StringArray` /
/// `BooleanArray` batches. Crate-private: see `tenk_raw_spec`.
pub(crate) fn tenk_itemized_spec() -> TableSchema {
    use sec_fetcher_shared::{
        TENK_AUDIT_COL_ACCESSION, TENK_AUDIT_COL_CIK, TENK_AUDIT_COL_FILED_DATE,
        TENK_AUDIT_COL_FORM_TYPE, TENK_AUDIT_COL_IS_ADEQUATE, TENK_PARQUET_COL_ITEM_1,
        TENK_PARQUET_COL_ITEM_7, TENK_PARQUET_COL_TICKER_SYMBOL,
        TENK_PERIOD_COL_CANONICAL_ACCESSION, TENK_PERIOD_COL_FP, TENK_PERIOD_COL_FY,
        TENK_PERIOD_COL_IS_CANONICAL,
    };
    TableSchema {
        id: "tenk_itemized".into(),
        version: "1".into(),
        description: Some(
            "Itemized 10-K filings: one row per filing with Item 1 / Item 7 text and audit annotations."
                .into(),
        ),
        order_significant: true,
        columns: vec![
            col(
                TENK_PARQUET_COL_TICKER_SYMBOL,
                LogicalType::Utf8,
                false,
                "Directory ticker the filing was pulled under (sanitized on disk, e.g. BF_A for BF/A).",
            ),
            col(
                TENK_AUDIT_COL_CIK,
                LogicalType::Utf8,
                true,
                "CIK of the issuer, zero-padded 10-digit SEC identifier.",
            ),
            col(
                TENK_AUDIT_COL_ACCESSION,
                LogicalType::Utf8,
                false,
                "EDGAR accession of the filing, canonical dashed form.",
            ),
            col(
                TENK_AUDIT_COL_FILED_DATE,
                LogicalType::Utf8,
                true,
                "Filing date from the audit manifest (YYYY-MM-DD); null when the periods CSV has no row.",
            ),
            col(
                TENK_AUDIT_COL_FORM_TYPE,
                LogicalType::Utf8,
                true,
                "SEC form of the filing (10-K, 10-K/A, ...); null when unannotated.",
            ),
            col(
                TENK_PERIOD_COL_FY,
                LogicalType::Utf8,
                true,
                "Fiscal year from the fundamentals join; null when unmatched (e.g. pre-XBRL).",
            ),
            col(
                TENK_PERIOD_COL_FP,
                LogicalType::Utf8,
                true,
                "Fiscal period slot (FY, Q1-Q3); year-end Q4 normalized to FY; null when unmatched.",
            ),
            col(
                TENK_AUDIT_COL_IS_ADEQUATE,
                LogicalType::Boolean,
                false,
                "True when item_1_chars >= 400 and item_7_chars >= 2000 on the extracted plain text.",
            ),
            col(
                TENK_PERIOD_COL_IS_CANONICAL,
                LogicalType::Boolean,
                false,
                "True for the latest adequate row per (company, fy) group; the scored representative.",
            ),
            col(
                TENK_PERIOD_COL_CANONICAL_ACCESSION,
                LogicalType::Utf8,
                true,
                "Accession of the canonical row for the period; equals own accession when canonical.",
            ),
            col(
                TENK_PARQUET_COL_ITEM_1,
                LogicalType::Utf8,
                true,
                "Full Item 1 (Business) extracted text; null when absent or unparsable.",
            ),
            col(
                TENK_PARQUET_COL_ITEM_7,
                LogicalType::Utf8,
                true,
                "Full Item 7 (MD&A) extracted text; null when absent or unparsable.",
            ),
        ],
    }
}

/// Derive the sealed Arrow schema for `spec` via the shared upstream
/// converter: descriptions as field metadata, seal in the top-level
/// metadata (see module docs). Panics only if the spec itself is invalid.
fn arrow_schema(spec: &TableSchema) -> Arc<Schema> {
    Arc::new(
        schema_seal::to_sealed_arrow_schema(spec)
            .unwrap_or_else(|e| panic!("spec `{}` does not convert to Arrow: {e}", spec.id)),
    )
}

/// Runtime-enforced contract pairing a lockfile-verified `TableSchema`
/// with its derived Arrow `Schema`.
///
/// Construction parses the embedded lockfile and panics on fingerprint
/// mismatch with the compiled spec. `Clone` shares the derived Arrow
/// schema (`Arc`) and clones the spec.
#[derive(Clone)]
pub struct SealedSchema {
    spec: TableSchema,
    arrow: Arc<Schema>,
    fingerprint: String,
}

impl SealedSchema {
    fn new(spec: TableSchema, lockfile_json: &str) -> Self {
        spec.verify_lockfile_json(lockfile_json)
            .unwrap_or_else(|e| panic!("{e}"));
        let fingerprint = spec.fingerprint_hex();

        let arrow = arrow_schema(&spec);
        Self {
            spec,
            arrow,
            fingerprint,
        }
    }

    /// The sealed Arrow schema (seal-stamped top-level metadata included).
    pub fn arrow_schema(&self) -> Arc<Schema> {
        Arc::clone(&self.arrow)
    }

    /// Locked schema id (`tenk_raw` / `tenk_itemized`).
    pub fn id(&self) -> &str {
        &self.spec.id
    }

    /// Locked schema version.
    pub fn version(&self) -> &str {
        &self.spec.version
    }

    /// SHA-256 fingerprint of the canonical spec bytes (computed once at
    /// construction; callers run this per batch/shard).
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Enforce the `TableSchema` contract on one batch before assembly:
    /// checks column count, exact name/position order
    /// (`order_significant`), Arrow `DataType` against `LogicalType`, and
    /// non-nullability. Callers pass `(column_name, array)` pairs in
    /// spec order, so a positional swap of same-type columns fails here
    /// even though `RecordBatch::try_new` alone would accept it.
    pub fn build_batch(&self, named_columns: Vec<(&str, ArrayRef)>) -> Result<RecordBatch, String> {
        self.validator()?
            .build_record_batch(Arc::clone(&self.arrow), named_columns)
            .map_err(|e| e.to_string())
    }

    /// Compile the upstream validator for this spec. `Validator` borrows
    /// the spec, so it cannot be stored alongside the owned `spec` field;
    /// compiling per call re-validates the (tiny) spec and re-hashes its
    /// canonical bytes, negligible next to a batch's Parquet I/O. Strict
    /// mode + required stamp match the closed-world write contract.
    fn validator(&self) -> Result<Validator<'_>, String> {
        Validator::strict(&self.spec).map_err(|e| e.to_string())
    }

    /// Enforce this spec against an already-assembled batch's schema and
    /// values: column count, positional name/order, exact Arrow data
    /// types, exact field nullability, actual null counts for
    /// non-nullable columns, and the `schema_seal.id` / `.version` /
    /// `.fingerprint` stamp in the batch schema's top-level metadata.
    ///
    /// Write-time counterpart to [`Self::build_batch`]: catches batches
    /// assembled any other way (e.g. a bare `RecordBatch::try_new`
    /// against a hand-built schema) before a single row group hits disk.
    pub(crate) fn enforce_batch(&self, batch: &RecordBatch) -> Result<(), String> {
        self.validator()?.validate(batch).map_err(|e| e.to_string())
    }
}

/// Sealed runtime contract for `tenk-raw-to-parquet` shards: verifies the
/// embedded `tenk_raw` lockfile against the compiled spec at startup.
pub fn tenk_raw_sealed_schema() -> SealedSchema {
    SealedSchema::new(tenk_raw_spec(), TENK_RAW_LOCKFILE)
}

/// Sealed runtime contract for `tenk-itemized-to-parquet` shards:
/// verifies the embedded `tenk_itemized` lockfile at startup.
pub fn tenk_itemized_sealed_schema() -> SealedSchema {
    SealedSchema::new(tenk_itemized_spec(), TENK_ITEMIZED_LOCKFILE)
}

/// Arrow schema for `tenk-raw-to-parquet` shards, derived from the
/// locked `tenk_raw` spec. Goes through [`tenk_raw_sealed_schema`], so
/// the lockfile check and seal stamp apply here too.
pub fn tenk_raw_arrow_schema() -> Arc<Schema> {
    tenk_raw_sealed_schema().arrow_schema()
}

/// Arrow schema for `tenk-itemized-to-parquet` shards, derived from the
/// locked `tenk_itemized` spec. Goes through
/// [`tenk_itemized_sealed_schema`].
pub fn tenk_itemized_arrow_schema() -> Arc<Schema> {
    tenk_itemized_sealed_schema().arrow_schema()
}

/// All locked specs, in commit order.
fn all_specs() -> Vec<TableSchema> {
    vec![tenk_raw_spec(), tenk_itemized_spec()]
}

/// Dump code-derived specs to `<out_dir>/<id>.v<version>.json`.
/// Backs `examples/dump_tenk_schemas.rs`, so lockfile generation runs
/// outside `cargo test`, where sibling tests read the same files.
pub fn dump_tenk_lockfiles(out_dir: &std::path::Path) -> Result<(), String> {
    schema_seal::testing::dump_specs_to_dir(&all_specs(), out_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_validate_and_fingerprint_stable() {
        // Pin the v1 fingerprints: any spec edit (including prose) changes
        // the digest and must update these constants together with the
        // lockfile dump — never silently. Column-name uniqueness mirrors
        // the seal-time validation upstream enforces on `seal()`.
        use std::collections::HashSet;
        for spec in all_specs() {
            assert!(!spec.id.is_empty(), "empty spec id");
            assert_eq!(
                spec.version, "1",
                "{}: v1 until a bumped lockfile lands",
                spec.id
            );
            assert!(!spec.columns.is_empty(), "empty columns for {}", spec.id);
            let names: HashSet<&str> = spec.columns.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(
                names.len(),
                spec.columns.len(),
                "{}: duplicate column names",
                spec.id
            );
        }
        assert_eq!(tenk_raw_spec().id, "tenk_raw");
        assert_eq!(
            tenk_raw_spec().fingerprint_hex(),
            "b99574b1a8cb363a5a63f557922dd88bd1898c484691bf752d95b080b689111d",
            "tenk_raw v1 fingerprint drifted — re-dump lockfile and re-pin"
        );
        assert_eq!(tenk_itemized_spec().id, "tenk_itemized");
        assert_eq!(
            tenk_itemized_spec().fingerprint_hex(),
            "d9d8e20b5c9b1696d4e9bce5361af639298acc90b6576bc3eaa9a74d0ac0a57b",
            "tenk_itemized v1 fingerprint drifted — re-dump lockfile and re-pin"
        );
    }

    /// Library-enforced, not copy-paste: `schema_seal::testing` owns the
    /// mechanics (match + append-only + chain). This test is three lines.
    #[test]
    fn locked_schemas_match_and_evolve_cleanly() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("schemas");
        schema_seal::testing::assert_lockfiles_match(&all_specs(), &dir);
        schema_seal::testing::assert_chain_compatible(&dir);
    }

    /// The Arrow schemas the writers emit are exactly the locked specs:
    /// shared column order, spec nullability/types, and per-column
    /// description metadata (the specs above use the same shared name
    /// constants, so this pins types/nullability/descriptions against the
    /// spec literals rather than re-deriving them from the constants).
    #[test]
    fn arrow_schemas_match_specs() {
        use arrow_schema::DataType;
        use sec_fetcher_shared::{TENK_ITEMIZED_PARQUET_COLUMNS, TENK_RAW_PARQUET_COLUMNS};
        for (spec, arrow, shared) in [
            (
                tenk_raw_spec(),
                tenk_raw_arrow_schema(),
                TENK_RAW_PARQUET_COLUMNS,
            ),
            (
                tenk_itemized_spec(),
                tenk_itemized_arrow_schema(),
                TENK_ITEMIZED_PARQUET_COLUMNS,
            ),
        ] {
            assert_eq!(arrow.fields().len(), spec.columns.len(), "{}", spec.id);
            let names: Vec<&str> = arrow.fields().iter().map(|f| f.name().as_str()).collect();
            assert_eq!(names.as_slice(), shared, "{}", spec.id);
            for (field, column) in arrow.fields().iter().zip(&spec.columns) {
                assert_eq!(field.name(), &column.name, "{}", spec.id);
                assert_eq!(field.is_nullable(), column.nullable, "{}", spec.id);
                let expected_type = match column.logical_type {
                    LogicalType::Utf8 => DataType::Utf8,
                    LogicalType::Boolean => DataType::Boolean,
                    ref other => panic!("{}: unexpected logical type {other:?}", spec.id),
                };
                assert_eq!(field.data_type(), &expected_type, "{}", spec.id);
                assert_eq!(
                    field
                        .metadata()
                        .get(sec_fetcher_shared::PARQUET_FIELD_METADATA_DESCRIPTION),
                    column.description.as_ref(),
                    "{}: description metadata for {}",
                    spec.id,
                    column.name
                );
            }
        }
    }

    /// Write real `RecordBatch`es through the production sharded writer
    /// and read the Parquet footer back: field order, types, nullability,
    /// and description metadata must match the locked specs exactly, and
    /// sentinel values must land in their named columns (positional swaps
    /// of same-type arrays, footer drift, and nullability regressions all
    /// fail here). This is the Parquet counterpart of a struct-conformance
    /// test — the exporters emit Arrow, not JSON, so no JSON fixture
    /// can stand in for it.
    #[test]
    fn arrow_schemas_round_trip_through_parquet_footer() {
        use arrow_array::{Array, BooleanArray, RecordBatch, StringArray};
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

        use crate::utils::tenk_parquet::{DEFAULT_ROW_GROUP_TARGET_BYTES, ShardedParquetWriter};

        let raw_batch = |sealed: &SealedSchema| {
            use arrow_array::ArrayRef;
            use sec_fetcher_shared::{
                TENK_AUDIT_COL_ACCESSION, TENK_AUDIT_COL_CIK, TENK_PARQUET_COL_RAW_TEXT,
                TENK_PARQUET_COL_TICKER_SYMBOL,
            };
            sealed
                .build_batch(vec![
                    (
                        TENK_PARQUET_COL_TICKER_SYMBOL,
                        Arc::new(StringArray::from(vec!["AAPL", "IBM"])) as ArrayRef,
                    ),
                    (
                        TENK_AUDIT_COL_CIK,
                        Arc::new(StringArray::from(vec![Some("0000320193"), None])) as ArrayRef,
                    ),
                    (
                        TENK_AUDIT_COL_ACCESSION,
                        Arc::new(StringArray::from(vec![
                            "0000320193-24-000001",
                            "0000000006-24-000002",
                        ])) as ArrayRef,
                    ),
                    (
                        TENK_PARQUET_COL_RAW_TEXT,
                        Arc::new(StringArray::from(vec!["filing text", ""])) as ArrayRef,
                    ),
                ])
                .unwrap()
        };
        let itemized_batch = |sealed: &SealedSchema| {
            use arrow_array::ArrayRef;
            use sec_fetcher_shared::{
                TENK_AUDIT_COL_ACCESSION, TENK_AUDIT_COL_CIK, TENK_AUDIT_COL_FILED_DATE,
                TENK_AUDIT_COL_FORM_TYPE, TENK_AUDIT_COL_IS_ADEQUATE, TENK_PARQUET_COL_ITEM_1,
                TENK_PARQUET_COL_ITEM_7, TENK_PARQUET_COL_TICKER_SYMBOL,
                TENK_PERIOD_COL_CANONICAL_ACCESSION, TENK_PERIOD_COL_FP, TENK_PERIOD_COL_FY,
                TENK_PERIOD_COL_IS_CANONICAL,
            };
            sealed
                .build_batch(vec![
                    (
                        TENK_PARQUET_COL_TICKER_SYMBOL,
                        Arc::new(StringArray::from(vec!["AAPL", "IBM"])) as ArrayRef,
                    ),
                    (
                        TENK_AUDIT_COL_CIK,
                        Arc::new(StringArray::from(vec![Some("0000320193"), None])) as ArrayRef,
                    ),
                    (
                        TENK_AUDIT_COL_ACCESSION,
                        Arc::new(StringArray::from(vec![
                            "0000320193-24-000001",
                            "0000000006-24-000002",
                        ])) as ArrayRef,
                    ),
                    (
                        TENK_AUDIT_COL_FILED_DATE,
                        Arc::new(StringArray::from(vec![Some("2024-02-02"), None])) as ArrayRef,
                    ),
                    (
                        TENK_AUDIT_COL_FORM_TYPE,
                        Arc::new(StringArray::from(vec![Some("10-K"), None])) as ArrayRef,
                    ),
                    (
                        TENK_PERIOD_COL_FY,
                        Arc::new(StringArray::from(vec![Some("2024"), None])) as ArrayRef,
                    ),
                    (
                        TENK_PERIOD_COL_FP,
                        Arc::new(StringArray::from(vec![Some("FY"), None])) as ArrayRef,
                    ),
                    // Opposite patterns: a positional array swap flips these.
                    (
                        TENK_AUDIT_COL_IS_ADEQUATE,
                        Arc::new(BooleanArray::from(vec![true, false])) as ArrayRef,
                    ),
                    (
                        TENK_PERIOD_COL_IS_CANONICAL,
                        Arc::new(BooleanArray::from(vec![false, true])) as ArrayRef,
                    ),
                    (
                        TENK_PERIOD_COL_CANONICAL_ACCESSION,
                        Arc::new(StringArray::from(vec![Some("0000320193-24-000001"), None]))
                            as ArrayRef,
                    ),
                    (
                        TENK_PARQUET_COL_ITEM_1,
                        Arc::new(StringArray::from(vec![Some("Business."), None])) as ArrayRef,
                    ),
                    (
                        TENK_PARQUET_COL_ITEM_7,
                        Arc::new(StringArray::from(vec![None, Some("MD&A.")])) as ArrayRef,
                    ),
                ])
                .unwrap()
        };

        for (spec, sealed) in [
            (tenk_raw_spec(), tenk_raw_sealed_schema()),
            (tenk_itemized_spec(), tenk_itemized_sealed_schema()),
        ] {
            let arrow = sealed.arrow_schema();
            let batch = if spec.id == "tenk_raw" {
                raw_batch(&sealed)
            } else {
                itemized_batch(&sealed)
            };
            let tmp = tempfile::TempDir::new().unwrap();
            let dir = tmp.path().to_path_buf();

            let mut writer = ShardedParquetWriter::new(
                dir.clone(),
                sealed,
                u64::MAX,
                DEFAULT_ROW_GROUP_TARGET_BYTES,
            );
            writer.write_batch(&batch, 1024).unwrap();
            assert_eq!(writer.finish().unwrap(), 1, "{}: one shard", spec.id);

            let file = std::fs::File::open(dir.join("batch_0001.parquet")).unwrap();
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
            // Assert against the builder's footer-derived schema and the
            // raw footer key-values: `build()` reconstructs the reader
            // schema from fields only and drops top-level metadata
            // (parquet-rs 60.2), so `reader.schema()` cannot see stamps
            // that are verifiably in the footer.
            let footer_schema = builder.schema().clone();
            let footer_kv: std::collections::HashMap<&str, &str> = builder
                .metadata()
                .file_metadata()
                .key_value_metadata()
                .map(|kvs| {
                    kvs.iter()
                        .filter_map(|kv| kv.value.as_deref().map(|v| (kv.key.as_str(), v)))
                        .collect()
                })
                .unwrap_or_default();
            let fingerprint = spec.fingerprint_hex();
            for (key, expected) in [
                (META_SCHEMA_SEAL_ID, spec.id.as_str()),
                (META_SCHEMA_SEAL_VERSION, spec.version.as_str()),
                (META_SCHEMA_SEAL_FINGERPRINT, fingerprint.as_str()),
            ] {
                assert_eq!(
                    footer_kv.get(key).copied(),
                    Some(expected),
                    "{}: footer key-value {key}",
                    spec.id
                );
            }
            let reader = builder.build().unwrap();
            assert_eq!(
                footer_schema.as_ref(),
                arrow.as_ref(),
                "{}: footer Arrow schema drifted from derived schema",
                spec.id
            );
            // The seal stamp must survive the Parquet footer round trip:
            // every shard carries its contract digest.
            for (label, schema) in [
                ("derived", arrow.as_ref()),
                ("footer", footer_schema.as_ref()),
            ] {
                assert_eq!(
                    schema
                        .metadata()
                        .get(META_SCHEMA_SEAL_ID)
                        .map(String::as_str),
                    Some(spec.id.as_str()),
                    "{}: {label} schema_seal.id",
                    spec.id
                );
                assert_eq!(
                    schema
                        .metadata()
                        .get(META_SCHEMA_SEAL_VERSION)
                        .map(String::as_str),
                    Some(spec.version.as_str()),
                    "{}: {label} schema_seal.version",
                    spec.id
                );
                assert_eq!(
                    schema
                        .metadata()
                        .get(META_SCHEMA_SEAL_FINGERPRINT)
                        .map(String::as_str),
                    Some(fingerprint.as_str()),
                    "{}: {label} schema_seal.fingerprint",
                    spec.id
                );
            }
            assert_eq!(
                footer_schema.fields().len(),
                spec.columns.len(),
                "{}: footer field count",
                spec.id
            );
            for (field, column) in footer_schema.fields().iter().zip(&spec.columns) {
                assert_eq!(field.name(), &column.name, "{}: footer order", spec.id);
                assert_eq!(
                    field.is_nullable(),
                    column.nullable,
                    "{}: footer nullability for {}",
                    spec.id,
                    column.name
                );
                assert_eq!(
                    field
                        .metadata()
                        .get(sec_fetcher_shared::PARQUET_FIELD_METADATA_DESCRIPTION),
                    column.description.as_ref(),
                    "{}: footer description for {}",
                    spec.id,
                    column.name
                );
            }

            let read: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
            let read_batch = &read[0];
            assert_eq!(read_batch.num_rows(), 2, "{}: row count", spec.id);
            let ticker = read_batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();
            assert_eq!(ticker.value(0), "AAPL", "{}: ticker row 0", spec.id);
            assert_eq!(ticker.value(1), "IBM", "{}: ticker row 1", spec.id);
            assert_eq!(
                read_batch.column(1).null_count(),
                1,
                "{}: cik nulls preserved",
                spec.id
            );
            if spec.id == "tenk_itemized" {
                let adequate = read_batch
                    .column(7)
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .unwrap();
                let canonical = read_batch
                    .column(8)
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .unwrap();
                assert!(
                    adequate.value(0) && !adequate.value(1),
                    "is_adequate values must not swap with is_canonical"
                );
                assert!(
                    !canonical.value(0) && canonical.value(1),
                    "is_canonical values must not swap with is_adequate"
                );
                assert_eq!(
                    read_batch.column(10).null_count(),
                    1,
                    "item_1 nulls preserved"
                );
                assert_eq!(
                    read_batch.column(11).null_count(),
                    1,
                    "item_7 nulls preserved"
                );
            }
        }
    }

    /// `build_batch` must reject, at runtime, the drifts `try_new` alone
    /// cannot see: name/order swaps between same-type columns, wrong
    /// logical types, nulls in non-nullable columns, and wrong arity.
    #[test]
    fn build_batch_enforces_contract_at_runtime() {
        use arrow_array::{ArrayRef, BooleanArray, StringArray};
        use sec_fetcher_shared::{
            TENK_AUDIT_COL_ACCESSION, TENK_AUDIT_COL_CIK, TENK_AUDIT_COL_FILED_DATE,
            TENK_AUDIT_COL_FORM_TYPE, TENK_AUDIT_COL_IS_ADEQUATE, TENK_PARQUET_COL_ITEM_1,
            TENK_PARQUET_COL_ITEM_7, TENK_PARQUET_COL_TICKER_SYMBOL,
            TENK_PERIOD_COL_CANONICAL_ACCESSION, TENK_PERIOD_COL_FP, TENK_PERIOD_COL_FY,
            TENK_PERIOD_COL_IS_CANONICAL,
        };

        fn valid_columns() -> Vec<(&'static str, ArrayRef)> {
            let s = |v: Option<&'static str>| Arc::new(StringArray::from(vec![v])) as ArrayRef;
            vec![
                (TENK_PARQUET_COL_TICKER_SYMBOL, s(Some("AAPL"))),
                (TENK_AUDIT_COL_CIK, s(Some("0000320193"))),
                (TENK_AUDIT_COL_ACCESSION, s(Some("0000320193-24-000001"))),
                (TENK_AUDIT_COL_FILED_DATE, s(Some("2024-02-02"))),
                (TENK_AUDIT_COL_FORM_TYPE, s(Some("10-K"))),
                (TENK_PERIOD_COL_FY, s(Some("2024"))),
                (TENK_PERIOD_COL_FP, s(Some("FY"))),
                (
                    TENK_AUDIT_COL_IS_ADEQUATE,
                    Arc::new(BooleanArray::from(vec![true])) as ArrayRef,
                ),
                (
                    TENK_PERIOD_COL_IS_CANONICAL,
                    Arc::new(BooleanArray::from(vec![false])) as ArrayRef,
                ),
                (TENK_PERIOD_COL_CANONICAL_ACCESSION, s(None)),
                (TENK_PARQUET_COL_ITEM_1, s(Some("Business."))),
                (TENK_PARQUET_COL_ITEM_7, s(None)),
            ]
        }

        let sealed = tenk_itemized_sealed_schema();
        // Happy path: correctly named columns assemble, and the batch
        // carries the sealed (stamped) schema.
        let batch = sealed.build_batch(valid_columns()).unwrap();
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(
            batch
                .schema()
                .metadata()
                .get(META_SCHEMA_SEAL_FINGERPRINT)
                .map(String::as_str),
            Some(sealed.fingerprint()),
        );

        // Boolean swap: names transposed, arrays untouched — `try_new`
        // would accept this; the name check must not.
        let mut swapped = valid_columns();
        swapped.swap(7, 8);
        let err = sealed.build_batch(swapped).unwrap_err();
        assert!(
            err.contains("column 7 expected `is_adequate`, got `is_canonical`"),
            "{err}"
        );

        // Same-type Utf8 swap: ticker and accession names transposed.
        let mut swapped = valid_columns();
        swapped.swap(0, 2);
        let err = sealed.build_batch(swapped).unwrap_err();
        assert!(
            err.contains("column 0 expected `ticker_symbol`, got `accession_number`"),
            "{err}"
        );

        // Wrong logical type under the right name.
        let mut wrong_type = valid_columns();
        wrong_type[1].1 = Arc::new(BooleanArray::from(vec![true]));
        let err = sealed.build_batch(wrong_type).unwrap_err();
        assert!(
            err.contains("column `cik` expected Utf8, got Boolean"),
            "{err}"
        );

        // Nulls in a non-nullable column.
        let mut nulled = valid_columns();
        nulled[0].1 = Arc::new(StringArray::from(vec![None::<&str>]));
        let err = sealed.build_batch(nulled).unwrap_err();
        assert!(
            err.contains("non-nullable column `ticker_symbol` contains 1 null(s)"),
            "{err}"
        );

        // Wrong column count.
        let mut short = valid_columns();
        short.pop();
        let err = sealed.build_batch(short).unwrap_err();
        assert!(err.contains("expected 12 columns, got 11"), "{err}");
    }

    /// Startup gate: a lockfile whose fingerprint diverges from the
    /// compiled spec (or that does not parse) must refuse to construct a
    /// `SealedSchema` — the exporters panic before writing anything.
    #[test]
    fn sealed_schema_rejects_tampered_or_corrupt_lockfile() {
        let tampered = TENK_RAW_LOCKFILE.replace("Directory ticker", "Tampered ticker");
        let drifted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = SealedSchema::new(tenk_raw_spec(), &tampered);
        }));
        assert!(drifted.is_err(), "drifted lockfile must panic at startup");

        let corrupt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = SealedSchema::new(tenk_raw_spec(), "{not json");
        }));
        assert!(corrupt.is_err(), "corrupt lockfile must panic at startup");

        // The embedded lockfiles themselves verify clean.
        let _ = tenk_raw_sealed_schema();
        let _ = tenk_itemized_sealed_schema();
    }

    /// Library-owned commit binding: fails on uncommitted lockfiles.
    /// `#[ignore]`d so the documented workflow (edit spec -> dump -> run
    /// `cargo test` -> commit) passes on a dirty tree pre-commit; CI runs
    /// it explicitly (see `.github/workflows/rust-tests.yml`). Upstream
    /// skips cleanly where there is no git worktree (tarball and
    /// `.git`-less container builds), so this stays a plain call.
    #[test]
    #[ignore = "pre-push/CI gate: requires committed lockfiles; run explicitly"]
    fn lockfiles_are_committed_to_git() {
        schema_seal::testing::assert_specs_committed(
            &all_specs(),
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")),
            "schemas",
        );
    }
}
