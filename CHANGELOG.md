# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
