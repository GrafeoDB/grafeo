//! Transaction management with MVCC and configurable isolation levels.
//!
//! # Isolation Levels
//!
//! Grafeo supports multiple isolation levels to balance consistency vs. performance:
//!
//! | Level | Anomalies Prevented | Use Case |
//! |-------|---------------------|----------|
//! | [`ReadCommitted`](IsolationLevel::ReadCommitted) | Dirty reads | High throughput, relaxed consistency |
//! | [`SnapshotIsolation`](IsolationLevel::SnapshotIsolation) | + Non-repeatable reads, phantom reads | Default - good balance |
//! | [`Serializable`](IsolationLevel::Serializable) | Refused for now | Needs the reads of queries recorded (#400) |
//!
//! The default is **Snapshot Isolation (SI)**, which offers strong consistency
//! guarantees while maintaining high concurrency. It is the strongest level
//! available: asking for `Serializable` fails with `GRAFEO-Q004` until queries
//! record their reads, as preventing write skew needs (#400). Each transaction sees a consistent
//! snapshot of the database as of its start time.
//!
//! ## Guarantees
//!
//! - **Read Consistency**: A transaction always reads the same values for the same
//!   entities throughout its lifetime (repeatable reads).
//! - **Write-Write Conflict Detection**: If two concurrent transactions write to the
//!   same entity, the second to commit will be aborted.
//! - **No Dirty Reads**: A transaction never sees uncommitted changes from other
//!   transactions.
//! - **No Lost Updates**: Write-write conflicts prevent the lost update anomaly.
//!
//! ## Limitations (Write Skew Anomaly)
//!
//! Snapshot Isolation does **not** provide full Serializable isolation. The "write skew"
//! anomaly is possible when two transactions read overlapping data but write to
//! disjoint sets:
//!
//! ```text
//! Initial state: A = 50, B = 50, constraint: A + B >= 0
//!
//! T1: Read A, B → both 50
//! T2: Read A, B → both 50
//! T1: Write A = A - 100 = -50 (valid: -50 + 50 = 0)
//! T2: Write B = B - 100 = -50 (valid: 50 + -50 = 0)
//! T1: Commit ✓
//! T2: Commit ✓ (no write-write conflict since T1 wrote A, T2 wrote B)
//!
//! Final state: A = -50, B = -50, constraint violated: A + B = -100 < 0
//! ```
//!
//! ## Workarounds for Write Skew
//!
//! If your application has invariants that span multiple entities, consider:
//!
//! 1. **Promote reads to writes**: Add a dummy write to entities you read if you
//!    need them to remain unchanged.
//! 2. **Application-level locking**: Use external locks for critical sections.
//! 3. **Constraint checking**: Validate invariants at commit time and retry if
//!    violated.
//!
//! ## Epoch-Based Versioning
//!
//! Grafeo uses epoch-based MVCC where:
//! - Each commit advances the global epoch
//! - Transactions read data visible at their start epoch
//! - Version chains store multiple versions for concurrent access
//! - Garbage collection removes versions no longer needed by active transactions
//!
//! # Implementation guide for contributors
//!
//! This section ties together the MVCC pieces split across
//! `grafeo-common` (metadata types) and `grafeo-engine` (lifecycle +
//! enforcement). It is intentionally prose, not API reference; use the
//! item links to jump into the code.
//!
//! ## Visibility invariants
//!
//! Every version carries a [`VersionInfo`] with two epoch slots:
//! `created_epoch` and `deleted_epoch`
//! (`Option<EpochId>`). Two free functions decide visibility, and they
//! have different callers for a reason:
//!
//! - **`VersionInfo::is_visible_at(viewing_epoch)`** is the *snapshot*
//!   check. It ignores transaction identity entirely: a version is
//!   visible if `created_epoch <= viewing_epoch` and it is not deleted
//!   at or before `viewing_epoch`. Callers: GC ("is any active
//!   transaction still able to see this?") and epoch-scoped scans.
//!
//! - **`VersionInfo::is_visible_to(viewing_epoch, viewing_tx)`** layers
//!   "read your own writes" on top. It first rules out versions the
//!   current transaction has deleted (even before commit), then treats
//!   own-writes as visible regardless of epoch, and otherwise falls
//!   through to `is_visible_at`. Callers: every read on the hot path
//!   inside an active transaction.
//!
//! The two functions share the epoch check to keep the semantics in
//! sync; when you need to change one, inspect both.
//!
//! ## Uncommitted writes
//!
//! An active transaction stamps the rows it creates or deletes with a
//! pending stamp: its transaction id with the pending bit set, which no
//! commit epoch has. This is the dirty-read guard: a reader sees a stamp
//! only when it is a commit epoch at or before its snapshot, or its own
//! transaction's pending stamp, so no other transaction and no committed
//! reader sees an open transaction's writes.
//!
//! Every write of a transaction is recorded in its change set (see
//! `TransactionChanges`): the op with its after-image, what it replaced,
//! and what it did to the transaction's pending version. On commit, each
//! graph's store stamps the entries recorded for it with the commit epoch;
//! a rollback, or a rollback to a savepoint, undoes the entries after its
//! position, last to first, through the same stores. Neither scans a
//! store: both cost what the transaction changed. So neither state leaks
//! into a concurrent reader's snapshot.
//!
//! ## Write-write conflict detection
//!
//! A [`GraphWriter`](grafeo_core::execution::operators::GraphWriter) claims
//! what each write changes through its change recorder *before* it touches
//! the store; the engine's recorder forwards to
//! [`TransactionManager::record_write`] (and `record_delete`,
//! `record_endpoints`), which enforces **first-writer-wins**: if another
//! active transaction already has the entity in its write set, the current
//! transaction fails with `OperatorError::WriteConflict` before the store
//! mutates. Direct calls of the database are private transactions of their
//! own (`TransactionManager::begin_private`), so they conflict with open
//! transactions, and the other way round. A node a write creates is not
//! claimed: no other transaction knows its id before the commit.
//!
//! This is a commit-time contract, not a best-effort check: the
//! mutation is refused synchronously, so the overlay store never
//! contains state from a doomed transaction. Snapshot isolation
//! (the default) validates only the write-set. The read-set check that
//! `Serializable` would add has no reads to check yet (no query records
//! them, #400), so a session refuses that level.
//!
//! ## Epoch lifecycle
//!
//! The manager owns a single `AtomicU64` current epoch, observed by
//! every reader via `TransactionManager::current_epoch()`. The
//! lifecycle for a transaction touching epoch `E`:
//!
//! 1. **Allocation**: `begin()` stamps the new transaction with the
//!    current epoch as its `start_epoch`. Reads during the transaction
//!    use this epoch for `is_visible_at`.
//! 2. **Write**: new rows and deletes get the transaction's pending stamp.
//!    Writes are recorded via `record_write` for conflict detection.
//! 3. **Commit**: a successful commit fetches a new epoch via
//!    `fetch_add(1)` and finalises every pending version to that epoch.
//!    At its publish the transaction leaves the manager; while a
//!    transaction that began before it is open, its claims stay in the
//!    committed-claims index (the newest commit epoch per entity, key,
//!    pattern and triple) for that transaction's commit check, one lookup
//!    per claim, and leave when the oldest such transaction ends.
//! 4. **GC**: after immediate calls and commits (every one: the row-group
//!    store collects when a collect is due for it; see `database::collect`),
//!    and
//!    in [`GrafeoDB::gc()`](crate::GrafeoDB::gc), the engine polls
//!    `collect_horizon()`: `read_horizon()`, the oldest epoch a reader may
//!    still read at (open and committing transactions' snapshots and reads
//!    outside a transaction pinned for their run, each counted by its epoch,
//!    or the published epoch), or the start of the history retention window
//!    when that is older (H2c), and prunes the versions no reader at it or
//!    later can see. The horizon becomes the history floor: a time-travel
//!    read before it is refused. The same epoch drives CDC
//!    retention (see [`crate::cdc`]) so both subsystems agree on
//!    "how old is safely-forgotten."
//!
//! A commit stamps its writes with its epoch, then publishes it: the
//! published epoch advances in epoch order, once every commit up to it is
//! complete, and readers read at the published epoch (a later one asked for
//! reads there too, see `TransactionManager::readable_epoch`), so no reader
//! sees part of a commit.
//!
//! ## Where to look next
//!
//! - `transaction::manager` (private module): public API, begin/commit
//!   paths, conflict detector. Re-exports: [`TransactionManager`],
//!   [`TransactionInfo`], [`TransactionState`], [`IsolationLevel`].
//! - `transaction::mvcc` (private module): `VersionChain` container,
//!   per-entity version history. Re-exports: [`VersionChain`],
//!   [`VersionInfo`].
//! - [`grafeo_common::mvcc`]: the visibility functions.
//! - [`grafeo_common::types::EpochId`]: `PENDING`, the sentinel that
//!   makes pending-epoch dirty reads impossible.
//! - [`crate::cdc`]: the commit path that emits change events at the
//!   finalised epoch.
//!
//! # Example
//!
//! ```no_run
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use grafeo_engine::GrafeoDB;
//!
//! let db = GrafeoDB::new_in_memory();
//! let mut session = db.session();
//!
//! session.begin_transaction()?;
//!
//! // All reads see a consistent snapshot
//! let result = session.execute("MATCH (n:Person) RETURN n")?;
//!
//! // Writes are isolated until commit
//! session.execute("INSERT (:Person {name: 'Alix'})")?;
//!
//! // Commit may fail if write-write conflict detected
//! session.commit()?;
//! # Ok(())
//! # }
//! ```

mod changes;
mod history;
mod manager;
mod mvcc;
mod prepared;
#[cfg(feature = "triple-store")]
mod rdf;

pub(crate) use changes::{BuiltIndex, QueuedSchemaOp, StandaloneChange};
pub(crate) use changes::{StreamingChanges, TransactionChanges};
pub(crate) use history::HistoryImage;
#[cfg(feature = "wal")]
pub(crate) use manager::CommitGuard;
#[cfg(feature = "grafeo-file")]
pub(crate) use manager::CommitRefusal;
pub(crate) use manager::WrittenCommit;
pub(crate) use manager::{ClaimMark, CommitsHeld};
pub use manager::{
    EntityId, GraphEntity, IsolationLevel, KeyClaim, TransactionInfo, TransactionManager,
    TransactionState,
};
pub(crate) use manager::{HeldPastLimit, ReadHold, ReadPin, SnapshotRead};
#[doc(hidden)]
pub use mvcc::{VersionChain, VersionInfo};
pub use prepared::{CommitInfo, PreparedCommit};
#[cfg(all(feature = "triple-store", feature = "cdc"))]
pub(crate) use rdf::ntriples_terms;
#[cfg(feature = "triple-store")]
pub(crate) use rdf::prune_rdf_overlay;
#[cfg(feature = "triple-store")]
#[cfg(any(rdf_language, all(test, feature = "triple-store")))]
pub(crate) use rdf::update_privately;
#[cfg(feature = "triple-store")]
pub(crate) use rdf::writes_of_entry;
#[cfg(feature = "triple-store")]
pub(crate) use rdf::{RdfWriter, holds_triple};
