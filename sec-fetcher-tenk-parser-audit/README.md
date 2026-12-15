# 10-K Parser Audit and Period Join

Two-stage offline pipeline. No network calls. Single on-disk tree under `data/`.

## Stage 1: `tenk-parser-audit`

Measures the 10-K section parser against local filings.

- Input: filings under `data/tenk_items/`, manifest at `data/tenk_items/.tenk_manifest.csv`
- Output: `data/tenk_audit.csv` (one row per filing)
- Columns: `ticker`, `cik`, `accession_number`, `filed_date`, `form_type`, `is_adequate`, `item_1_snippet`, `item_7_snippet`, `items_found`, per-item `*_chars`, `error`
- Adequacy: `item_1_chars >= 400 AND item_7_chars >= 2000`
- Amendments (`/A`) are included and tagged via `form_type` for scoring-time filtering, never deleted at collection
- Never reads the periods file

Run:

```sh
cargo run -p sec-fetcher-tenk-parser-audit --bin tenk-parser-audit --release
```

## Stage 2: `tenk-period-join`

Adds fiscal identity for scoring. Reads the audit file, never modifies it.

- Inputs: `data/tenk_audit.csv`, fundamentals at `data/latest-us-gaap/us-gaap-fundamentals/`
- Output: `data/tenk_audit_periods.csv` (same rows, same order, 8 columns appended)
- Appended: `fy`, `fp`, `period_key`, `is_canonical`, `canonical_accession`, `join_status`, `superseded_by`, `pairing_rule`

Rules:

- Join key is the EDGAR accession, normalized (trim, strip dashes, uppercase) at every comparison. Canonical dashed form is kept at rest.
- Group key is `(cik_or_ticker, fy)`. CIK preferred; ticker fallback; blank owner stays ungrouped.
- Canonical per group: latest `filed_date` among adequate rows wins; if none adequate, latest row overall wins.
- No heuristic pairing. Unmatched rows keep blank `fy`/`fp`/`period_key` and stand alone as their own canonical row. Wrong-period association is impossible by construction. `pairing_rule` is `fundamentals-join` or `none`; `superseded_by` is always empty (schema stability).

Run:

```sh
cargo run -p sec-fetcher-tenk-parser-audit --bin tenk-period-join --release
```

## Stage 3: Parquet exports (`tenk-raw-to-parquet`, `tenk-itemized-to-parquet`)

Exports raw documents and full Item 1 / Item 7 text plus frozen audit annotations to Parquet for upload.

- `tenk-raw-to-parquet`:
  - Inputs: filings under `data/tenk_items/` **and** `data/tenk_items/.tenk_manifest.csv` for CIKs (join key: `(sanitized ticker, normalized accession)`)
  - Output: `batch_NNNN.parquet` shards under `hf_upload_folder/tenk_raw/`
  - Columns (`TENK_RAW_PARQUET_COLUMNS`): `ticker_symbol`, `cik`, `accession_number`, `raw_text`
  - CIKs normalize to zero-padded 10 digits (`normalize_cik`; blank → NULL, zero/invalid → abort); missing manifest yields NULLs with a warning plus a missing-CIK summary count
- `tenk-itemized-to-parquet`:
  - Inputs: filings under `data/tenk_items/` **and** `data/tenk_audit_periods.csv` from Stage 2 (join key: `(sanitized ticker, normalized accession)` — the ticker component is required because duplicate accessions exist across ticker directories and keep independent flags)
  - Output: `batch_NNNN.parquet` shards under `hf_upload_folder/tenk_itemized/`
  - Columns (`TENK_ITEMIZED_PARQUET_COLUMNS`): `ticker_symbol`, `cik`, `accession_number`, `filed_date`, `form_type`, `fy`, `fp`, `is_adequate`, `is_canonical`, `canonical_accession`, `item_1`, `item_7`
  - Item columns are null when the section is absent or the document fails to parse (counted as parse errors, never fatal)
  - Filings missing from the periods CSV get blank annotations and `false` flags, counted as `unannotated` in the summary

Output order + sizing (both exporters): rows sort CIK-major
`(cik, filed_date, accession, ticker)` with unknown CIKs/dates first, so one
issuer clusters for Zstd + `cik` min/max pruning; only the key table is
sorted, file bytes stream in bounded chunks (peak RAM ≈ one 32-filing chunk
+ 64 MiB row group + largest file). Shards roll at ~500 MB compressed
(`--target-bytes`, default `500 * 1024 * 1024`) for Dataset Viewer
compatibility; row groups flush at 64 MiB uncompressed.

**Ordering: run Stage 2 before Stage 3.** The export embeds a frozen copy of the join; re-running the audit or join afterwards orphans the embedded flags. Full pipeline after any parser change:

```sh
cargo run -p sec-fetcher-tenk-parser-audit --bin tenk-parser-audit --release
cargo run -p sec-fetcher-tenk-parser-audit --bin tenk-period-join --release
cargo run --release --bin tenk-itemized-to-parquet
```

The exporter enforces this: it refuses to run when `data/tenk_audit_periods.csv` is missing or older than `data/tenk_audit.csv`, naming the join command to re-run. Column names on both sides of the join are shared constants in `sec-fetcher-shared` (`TENK_AUDIT_COL_*`, `TENK_PERIOD_COL_*`, `TENK_PERIOD_APPENDED_COLUMNS`, `TENK_MANIFEST_COL_*` / `TENK_MANIFEST_HEADER`, `TENK_RAW_PARQUET_COLUMNS` / `TENK_ITEMIZED_PARQUET_COLUMNS`, `PARQUET_FIELD_METADATA_DESCRIPTION`), so a rename breaks at compile time instead of silently misjoining. Note the two joins differ by design: Stage 2 matches fundamentals on normalized accession alone, while Stage 3 matches periods rows on `(ticker, normalized accession)`.

Run:

```sh
cargo run --release --bin tenk-itemized-to-parquet
```

## Scoring guidance

- Score canonical rows only (`is_canonical=true AND is_adequate=true`). The flags are embedded per row, so this is a plain `WHERE` clause — no sidecar CSV needed.
- Filter amendments at scoring time via `form_type`, not at collection.
- Pre-2010 and legacy rows are ungrouped by design (no fundamentals) and score standalone or out of scope.
