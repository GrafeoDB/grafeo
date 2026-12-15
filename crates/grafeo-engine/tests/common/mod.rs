//! Helpers shared by integration tests: `tests/main.rs` declares this module,
//! and a test file takes it with `use crate::common;`.
//!
//! The separate test binaries (the `[[test]]` entries in `Cargo.toml`) do not
//! have `crate::common`: they include a helper with
//! `#[path = "common/<name>.rs"]`.

/// For `lazy_indexes`, `lazy_open` and the damage tests of `saved_vector_index_after_upgrade`, under
/// the features they all have: finding a column's chunk drops the parts, which `testing-residency`
/// gives.
#[cfg(all(
    feature = "grafeo-file",
    feature = "wal",
    feature = "gql",
    feature = "vector-index",
    feature = "testing-residency"
))]
pub mod chunks;
/// For `checkpoint_during_commit` and `lazy_open`, under the features they need.
#[cfg(all(
    feature = "gql",
    feature = "wal",
    feature = "grafeo-file",
    any(
        feature = "testing-statement-injection",
        all(
            feature = "cypher",
            feature = "sql-pgq",
            feature = "text-index",
            feature = "vector-index",
            feature = "testing-residency"
        )
    )
))]
pub mod image;
pub mod replay;
/// For `damaged_files_refused`, `lazy_parts` and `saved_vector_index_restored`, under the features
/// they need.
#[cfg(all(
    feature = "grafeo-file",
    feature = "gql",
    any(
        all(feature = "vector-index", feature = "wal"),
        all(
            feature = "vector-index",
            feature = "sparql",
            feature = "ring-index",
            feature = "text-index"
        ),
        all(feature = "testing-residency", feature = "cypher", feature = "sql-pgq")
    )
))]
pub mod rewrite;
#[cfg(all(feature = "testing-statement-injection", feature = "gql"))]
pub mod started;
