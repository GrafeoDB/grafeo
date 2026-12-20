//! The plan cache's counts are read through the `grafeo` crate alone: `CacheStats`, the value
//! `GrafeoDB::plan_cache_stats` returns, comes from the facade. Without the re-export this file
//! does not compile.
//!
//! ```bash
//! cargo test -p grafeo --all-features --test main plan_cache_stats_from_the_facade::
//! ```

use grafeo::{CacheStats, GrafeoDB};

/// A database that ran nothing has no hits, no misses and no invalidations.
#[test]
fn plan_cache_stats_come_from_the_facade() {
    let db = GrafeoDB::new_in_memory();
    let stats: CacheStats = db.plan_cache_stats().unwrap();
    assert_eq!(
        (
            stats.optimized_hits,
            stats.optimized_misses,
            stats.invalidations
        ),
        (0, 0, 0)
    );
}
