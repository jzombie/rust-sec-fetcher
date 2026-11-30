//! SEC EDGAR operates on US Eastern time. This module provides the
//! `America/New_York` zone from the bundled TZDB (see the `tzdb-bundle-always`
//! feature on `jiff` in the workspace `Cargo.toml`, which embeds the database
//! on every platform instead of relying on host zoneinfo).
//!
//! Resolve it once via [`eastern_time_zone`] rather than calling
//! [`jiff::tz::TimeZone::get`] per timestamp.

use jiff::tz::TimeZone;
use std::sync::LazyLock;

static EASTERN: LazyLock<TimeZone> = LazyLock::new(|| {
    TimeZone::get("America/New_York").expect("bundled TZDB includes America/New_York")
});

/// The `America/New_York` time zone, resolved once from the bundled TZDB.
pub fn eastern_time_zone() -> TimeZone {
    EASTERN.clone()
}
