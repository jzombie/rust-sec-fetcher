# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Locked 10-K Parquet contracts via `schema-seal` 0.3.0 (keyless drift
  locking): `schemas/tenk_raw.v1.json` and `schemas/tenk_itemized.v1.json`.
  Code specs in `src/utils/tenk_schemas.rs` own each column's type,
  nullability, and description (column names remain the
  `sec_fetcher_shared` constants, reconciled by test), and both exporters
  derive their Arrow schemas from the specs (per-column descriptions
  re-attached as field metadata; shard footers also gain `schema_seal.*`
  metadata).
  Committed lockfiles fail `cargo test` on silent rewrites, breaking
  changes ship as a new id, and uncommitted lockfiles fail the CI commit
  gate (ignored in local `cargo test`, so the dump-before-commit workflow
  stays green). At runtime both exporters verify the embedded lockfile
  fingerprint at startup, stamp the seal into every shard footer, and
  enforce the spec on every batch.

## [0.8.0-alpha] - 2026-12-14

### Added

- Add nullable `cik` column to both 10-K Parquet datasets (second column in
  `tenk_raw` and `tenk_itemized`): zero-padded 10-digit SEC identifier via new
  `sec_fetcher_shared::normalize_cik` (blank → `NULL`; zero, non-numeric, or
  over-long input aborts the export instead of shipping malformed IDs).
- Add `sec_fetcher_shared::sanitize_path_component` as the single
  path-segment sanitizer shared by `pull-tenk-items`, the manifest keys, and
  both Parquet exporters, so tickers like `BF/A` join instead of silently
  producing NULLs.
- Add deterministic CIK-major output ordering for Parquet shards
  (`TenkRowOrder` / `cik_ordering` in `src/utils/tenk_parquet.rs`): rows sort
  by `(cik, filed_date, accession, ticker)` with NULLS FIRST, keys precomputed
  once in O(N) with zero per-comparison allocations or hash lookups. Ordering
  sorts a small key table only — file bytes are never held in RAM for the
  sort — so one issuer's filings cluster for Zstd compression and DuckDB/Polars
  `cik` min/max pruning.
- Add shared strict `.tenk_manifest.csv` loader
  (`src/utils/tenk_manifest.rs`, `load_tenk_manifest`): one parser used by
  `tenk-raw-to-parquet` and `tenk-parser-audit` so header and conflict rules
  cannot drift between pipeline stages.
- Document the offline 10-K corpus auditing pipeline (pull → audit → period
  join → Parquet export) in the top-level `README.md`.

### Changed

- **Breaking:** the `tenk_raw` Parquet schema becomes
  `(ticker_symbol, cik, accession_number, raw_text)` and `tenk_itemized`
  becomes `(ticker_symbol, cik, accession_number, filed_date, form_type, fy,
  fp, is_adequate, is_canonical, canonical_accession, item_1, item_7)`;
  consumers reading by column position or a frozen column list must update.
- Lower default Parquet shard target from 10 GiB to ~500 MB compressed for
  Hugging Face Dataset Viewer compatibility (viewer scan limits truncate
  larger shards); row groups stay capped at 64 MiB uncompressed so shards
  remain previewable while holding many row groups.
- Harden manifest and annotation CSV loading: strict record arity
  (`flexible(false)`), all six `TENK_MANIFEST_HEADER` columns required,
  empty join keys rejected, and duplicate keys with conflicting values error
  instead of degrading silently. The itemized exporter falls back to a
  missing periods CSV only on `NotFound` (stale/other I/O errors abort) and
  treats conflicting duplicate period rows as errors.
- Parallelize `tenk-parser-audit` with Rayon: filings parse in bounded
  chunks across a dedicated pool (8 MiB worker stacks to survive html2text
  DOM recursion) while CSV writes stay single-threaded in sorted-file order,
  so output is byte-identical to the single-threaded implementation.
- Extract the audit's oversized-file guard into a documented
  `MAX_FILING_BYTES` constant and document expected `html2text` panic stderr
  noise (caught via tag-strip fallback) plus per-chunk progress stalls on
  15–20 MB filings in the parser, exporter, and audit docs.

## [0.7.0-alpha] - 2026-11-30

### Changed

- **Breaking:** replace `chrono` with `jiff 1.0` across all public models,
  parsers, normalizers, and network APIs. `chrono::NaiveDate` becomes
  `jiff::civil::Date`; `chrono::DateTime<FixedOffset>` becomes
  `jiff::ZonedDateTime`; `THIRTEENF_THOUSANDS_ERA_CUTOFF` is now a
  `Date` constant instead of an `(i32, u32, u32)` tuple. Downstream code
  constructing or matching on these types must migrate.
- Fix delta-polling CLI round-trip: printed high-water marks use explicit
  offset-only RFC 3339 (`format_rfc3339_offset`) instead of `Display`,
  so `--since` values parse back cleanly.
- Anchor SEC calendar reads (`updated_as_dateb`, dataset year probing,
  quarter inference) to `America/New_York` instead of host-local time.
- Remove the `chrono` direct dependency; it remains only transitively via
  `polars`/`arrow`.
- Align workspace dependency floors with the resolved lockfile
  (`arrow`/`parquet` 60.2.0, `clap` 4.6.10,
  `reqwest-drive` 0.13.5-alpha.2, `simd-r-drive`/`simd-r-drive-extensions`
  0.17.7-alpha) and route the test-fixtures `reqwest`/`serde_json`
  through `[workspace.dependencies]` (no resolved-version change).

## [0.6.1-alpha] - 2026-11-30

### Changed

- No user-facing changes; maintenance dependency updates only.

## [0.6.0-alpha] - 2026-11-20

### Added

- Add `pull-tenk-items` bin: downloads all 10-K / 10-K405 filings (including `/A` amendments by default) with `--skip-amendments` / `--prune-amendments`, resumable output plus a merged `.tenk_manifest.csv`.
- Add `tenk-raw-to-parquet` and `tenk-itemized-to-parquet` bins backed by new `src/utils/tenk_parquet.rs`.
- Add `sec-fetcher-tenk-parser-audit` workspace crate with offline `tenk-parser-audit` (per-filing audit CSV, adequate when `item_1_chars >= 400 AND item_7_chars >= 2000`) and `tenk-period-join` (appends `fy`/`fp`/`period_key`/`is_canonical` via accession-normalized join to US GAAP fundamentals; canonical is latest-filed adequate row per `(cik_or_ticker, fy)`) bins.
- Expand `sec-fetcher-shared` as join-safe single source of truth: canonical `TENK_*` column constants, Parquet schemas, path resolvers, and accession/symbol normalization.

### Changed

- Improve 10-K item parsing (#60): rework `parse_10k_sections` / `fetch_10k_sections`, merge 10-K/A with 10-K and 10-K405/A with 10-K405, add merge + sort + dedup to 10-K submission fetch.

### Removed

- Remove `pull-tenk-audit` binary, superseded by the `sec-fetcher-tenk-parser-audit` crate.
- Remove `scripts/tenk_raw_to_parquet.py`, superseded by the Rust Parquet bins.
