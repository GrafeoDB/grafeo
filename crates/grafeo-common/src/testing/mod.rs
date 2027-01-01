//! Testing utilities for Grafeo internals.
//!
//! `crash`, `pause`, `statement_failure`, `commit_hook` and `residency` are feature-gated
//! and compile to no-ops in production builds. `child_process` is always
//! compiled: the storage layer takes its database locks through it,
//! uncontended outside tests. `chunk_caps` is always compiled too: sections
//! read their chunk caps through it when they are built, unset outside tests.
//! So is `execution_chunk`, which operators read their chunk size through.
//! `lengths` makes damaged lengths for decode tests.

pub mod child_process;
pub mod chunk_caps;
pub mod commit_hook;
pub mod crash;
pub mod execution_chunk;
pub mod lengths;
pub mod pause;
pub mod residency;
pub mod statement_failure;

pub use execution_chunk::with_execution_chunk_size;
