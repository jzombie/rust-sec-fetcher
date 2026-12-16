//! Dumps the code-derived `tenk_raw` / `tenk_itemized` specs to
//! `schemas/<id>.v<version>.json`, then review the git diff.
//!
//! # Usage
//!
//! ```text
//! cargo run --example dump_tenk_schemas
//! ```

use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("schemas");
    sec_fetcher::utils::tenk_schemas::dump_tenk_lockfiles(&dir).expect("dump tenk lockfiles");
    eprintln!("dumped tenk lockfiles to {}", dir.display());
}
