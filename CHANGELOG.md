# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.1-alpha] - 2026-11-30

### Changed

- Bump `simd-r-drive` and `simd-r-drive-extensions` from `0.17.3-alpha` to `0.17.7-alpha`.
- Bump `reqwest-drive` from `0.13.5-alpha.1` to `0.13.5-alpha.2`.
- Bump `arrow-array` / `arrow-schema` from `60.1.0` to `60.2.0` (#79, #78).
- Bump `clap` from `4.6.8` to `4.6.10` (#77).
- Bump workspace version (`sec-fetcher`, `sec-fetcher-shared`) from `0.6.0-alpha` to `0.6.1-alpha`.

## [0.6.0-alpha] - 2026-11-20

### Added

- Add `pull-tenk-items` bin: downloads all 10-K / 10-K405 filings (including `/A` amendments by default) with `--skip-amendments` / `--prune-amendments`, resumable output plus a merged `.tenk_manifest.csv`.
- Add `tenk-raw-to-parquet` and `tenk-itemized-to-parquet` bins backed by new `src/utils/tenk_parquet.rs`.
- Add `sec-fetcher-tenk-parser-audit` workspace crate with offline `tenk-parser-audit` (per-filing audit CSV, adequate when `item_1_chars >= 400 AND item_7_chars >= 2000`) and `tenk-period-join` (appends `fy`/`fp`/`period_key`/`is_canonical` via accession-normalized join to US GAAP fundamentals; canonical is latest-filed adequate row per `(cik_or_ticker, fy)`) bins.
- Expand `sec-fetcher-shared` as join-safe single source of truth: canonical `TENK_*` column constants, Parquet schemas, path resolvers, and accession/symbol normalization.

### Changed

- Improve 10-K item parsing (#60): rework `parse_10k_sections` / `fetch_10k_sections`, merge 10-K/A with 10-K and 10-K405/A with 10-K405, add merge + sort + dedup to 10-K submission fetch.
- Centralize dependencies under `[workspace.dependencies]`.
- Bump `html2text` from `0.16.7` to `0.17.4` (via `0.17.1` in #59).
- Major dependency bumps: `polars` `0.46.0` to `0.55.2`, `reqwest` `0.13.2` to `0.13.5` (plus `reqwest-drive` to `0.13.5-alpha.1`), `simd-r-drive` / `simd-r-drive-extensions` `0.16.0-alpha` to `0.17.3-alpha`, `tokio` `1.50.0` to `1.54.1`, `clap` `4.6.0` to `4.6.8`, `keyring` `3.6.3` to `4.2.0`, `rust_decimal` `1.41.0` to `1.43.0`.

### Removed

- Remove `src/bin/pulls/tenk_audit.rs`, superseded by the `sec-fetcher-tenk-parser-audit` crate.
- Remove `scripts/tenk_raw_to_parquet.py`, superseded by the Rust Parquet bins.
- Remove DeepWiki badges from `README.md`.
