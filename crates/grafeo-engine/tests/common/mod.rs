//! Helpers shared by integration tests: `tests/main.rs` declares this module,
//! and a test file takes it with `use crate::common;`.
//!
//! The separate test binaries (the `[[test]]` entries in `Cargo.toml`) do not
//! have `crate::common`: they include a helper with
//! `#[path = "common/<name>.rs"]`.

pub mod replay;
/// For `damaged_files_refused` and `saved_vector_index_restored`, under the features they need.
#[cfg(all(
    feature = "grafeo-file",
    feature = "gql",
    feature = "vector-index",
    any(
        feature = "wal",
        all(feature = "sparql", feature = "ring-index", feature = "text-index")
    )
))]
pub mod rewrite;
#[cfg(all(feature = "testing-statement-injection", feature = "gql"))]
pub mod started;
