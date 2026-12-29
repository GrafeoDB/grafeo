//! The direct write API: each call checked through a [`GraphWriter`] and
//! committed at an epoch of its own.
//!
//! While no transaction is open, a single call commits at once: it holds the
//! transaction manager's idle gate, so no transaction can begin meanwhile
//! and there is nothing it could conflict with, and its writes are applied
//! and stamped at its new epoch as they happen ([`Writer::Immediate`], the
//! path replay takes, lenient), which it publishes when done. Such a call
//! applies one write, and every check runs before it, so it applies or it
//! does not; should it ever fail after the write, what it wrote is committed
//! and logged, so the WAL matches memory. The one write it could not log is
//! one it could not record: it is not published, and the database is
//! poisoned. A call that fails still uses up its epoch.
//!
//! A call that applies more than one write (a detach delete, a map
//! assignment, a label whose node type converts the node's values) could
//! fail between them, so it runs as a private transaction, as a batch does.
//!
//! While a transaction is open, and for every batch, a call is a private
//! transaction: one without a session, registered with the transaction
//! manager like any other (see
//! [`TransactionManager::begin_private`](crate::transaction::TransactionManager)).
//! It writes through the graph's store, recording each write in its change
//! set (a batch as one bulk write: one entry for the ids it reserved per
//! table, see [`GraphWriter::create_nodes`]), and commits when the call
//! succeeds: its changes are stamped with the commit epoch, logged and
//! reported to change data capture as a transaction's are. A call that fails
//! or panics is rolled back through its change set, also a batch whose later
//! row fails: it leaves nothing, and its ids are not handed out again. Its
//! claims make it conflict with an open transaction that wrote the same
//! node or edge first, and an open transaction conflicts with it the same
//! way; such calls on different nodes and edges run side by side, from any
//! number of threads, beside open transactions. Like a session's
//! transaction, a call begins between commits, never in the middle of one.
//!
//! Both kinds log the same WAL records and report the same change events,
//! built from the entries their writes record.
//!
//! A database on a read-only or an external store runs each call as an
//! implicit transaction of a session instead.
//!
//! [`Writer::Immediate`]: grafeo_core::graph::apply::Writer::Immediate

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use grafeo_common::change::{
    Before, ChangeSet, DataModel, DataOp, GraphRef, GraphSlot, PendingVersion,
};
use grafeo_common::types::{
    ArcStr, EdgeId, EpochId, NodeId, PropertyKey, ReadView, TransactionId, Value,
};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_core::execution::operators::{
    ChangeRecorder, GraphWriter, MAP_ASSIGNMENT, NewEdge, OperatorError, Recording, WriteClaim,
    WriteClaims, WriteInProgress,
};
use grafeo_core::graph::apply::{GraphBackend, Writer};
use grafeo_core::graph::lpg::{Edge, Node};
use grafeo_core::graph::rowgroup::RowGroupStore;
use grafeo_core::graph::{Direction, GraphStore};

use super::Open;
use crate::catalog::CatalogConstraintValidator;
use crate::session::graph_storage_key;
use crate::transaction::{CommitsHeld, TransactionChanges, TransactionManager};

/// The recorder of the direct call that commits at once ([`Writer::Immediate`]):
/// one per database, used only by the call that holds the transaction
/// manager's idle gate. It claims nothing (no transaction is open), and keeps
/// the entries only when the WAL or change data capture reads them.
pub(crate) struct ImmediateRecorder {
    manager: Arc<TransactionManager>,
    /// The running call's epoch.
    epoch: AtomicU64,
    /// Whether the running call keeps its entries (and builds their
    /// before-images).
    keep: AtomicBool,
    /// The running call's entries and its graph's slot, while it keeps them.
    entries: parking_lot::Mutex<(ChangeSet, Option<GraphSlot>)>,
    /// Whether the running call applied a write it could not record.
    lost: AtomicBool,
    /// Whether the running call applied a write, kept or not: without the
    /// entries, the one sign that it changed something, which the interval
    /// checkpoint of a file database needs.
    #[cfg(feature = "grafeo-file")]
    applied: AtomicBool,
}

impl ImmediateRecorder {
    /// A recorder for the direct calls of the database `manager` runs.
    pub(crate) fn new(manager: Arc<TransactionManager>) -> Self {
        Self {
            manager,
            epoch: AtomicU64::new(0),
            keep: AtomicBool::new(false),
            entries: parking_lot::Mutex::new((ChangeSet::new(), None)),
            lost: AtomicBool::new(false),
            #[cfg(feature = "grafeo-file")]
            applied: AtomicBool::new(false),
        }
    }

    /// Starts a call that commits at `epoch` in the graph with storage key
    /// `graph`, keeping its entries when `keep`.
    fn start(&self, epoch: EpochId, graph: Option<&str>, keep: bool) -> Result<()> {
        self.epoch.store(epoch.as_u64(), Ordering::Release);
        self.keep.store(keep, Ordering::Release);
        #[cfg(feature = "grafeo-file")]
        self.applied.store(false, Ordering::Release);
        if keep {
            let mut entries = self.entries.lock();
            let mut set = ChangeSet::new();
            let slot = set.slot(GraphRef {
                model: DataModel::Lpg,
                key: graph.map(ArcStr::from),
            })?;
            *entries = (set, Some(slot));
        }
        Ok(())
    }

    /// The running call's entries, taken out (none when it kept none), or
    /// `None` when it applied a write it could not record: its log group
    /// would miss that write.
    /// Whether the running call applied a write since it started (kept or
    /// not), and starts over.
    #[cfg(feature = "grafeo-file")]
    fn take_applied(&self) -> bool {
        self.applied.swap(false, Ordering::AcqRel)
    }

    fn finish(&self) -> Option<ChangeSet> {
        let lost = self.lost.swap(false, Ordering::AcqRel);
        if !self.keep.swap(false, Ordering::AcqRel) {
            return (!lost).then(ChangeSet::new);
        }
        let mut entries = self.entries.lock();
        entries.1 = None;
        let changes = std::mem::take(&mut entries.0);
        (!lost).then_some(changes)
    }
}

impl WriteClaims for ImmediateRecorder {
    /// Nothing to claim: the idle gate keeps every transaction out.
    fn claim(&self, _claim: WriteClaim) -> std::result::Result<(), OperatorError> {
        Ok(())
    }

    /// None: the call holds commits off for its whole run, so no
    /// checkpoint runs meanwhile.
    fn write_in_progress(&self) -> Option<WriteInProgress<'_>> {
        None
    }
}

impl ChangeRecorder for ImmediateRecorder {
    /// A call that keeps no entries commits each write at once, with no entry
    /// to show it changed something: this notes it.
    fn committed(&self) {
        #[cfg(feature = "grafeo-file")]
        self.applied.store(true, Ordering::Release);
    }

    fn writer(&self) -> Writer {
        Writer::Immediate {
            epoch: EpochId::new(self.epoch.load(Ordering::Acquire)),
            before_images: self.keep.load(Ordering::Acquire),
        }
    }

    fn record(
        &self,
        op: DataOp,
        before: Before,
        version: PendingVersion,
    ) -> std::result::Result<(), OperatorError> {
        if !self.keep.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut entries = self.entries.lock();
        let (set, slot) = &mut *entries;
        let Some(slot) = *slot else {
            return Ok(());
        };
        // Tests make the record fail in place of the push, as a full change
        // set would.
        #[cfg(feature = "testing-statement-injection")]
        let pushed = if grafeo_common::testing::commit_hook::run_change_record() {
            Err(Error::Internal(
                "injected change record failure".to_string(),
            ))
        } else {
            set.push(slot, op, before, version)
        };
        #[cfg(not(feature = "testing-statement-injection"))]
        let pushed = set.push(slot, op, before, version);
        pushed.map_err(|error| {
            // Applied already, and the log would miss it: the call is not
            // published (see `finish_immediate`), and nothing commits after it.
            self.lost.store(true, Ordering::Release);
            self.manager.poison(&format!(
                "a direct write could not record a change it applied: {error}"
            ));
            OperatorError::Internal(error.to_string())
        })
    }
}

/// A direct call that commits at once, between its start and its finish.
struct ImmediateCall<'a> {
    /// Holds commits off until the call's epoch is published.
    commits: CommitsHeld<'a>,
    /// The database's root store, which follows the call's epoch.
    root: Arc<RowGroupStore>,
    /// The epoch the call commits at.
    epoch: EpochId,
    /// The call's writer.
    writer: GraphWriter,
}

/// The graph a direct call works in.
#[derive(Clone, Copy)]
pub(crate) enum DirectTarget<'a> {
    /// The graph `set_current_graph` and `set_current_schema` select, or the
    /// default graph when they select none. A selected graph that no longer
    /// exists is an error.
    Current,
    /// A named graph of `schema`, which must exist (a graph handle).
    Named {
        schema: Option<&'a str>,
        name: &'a str,
    },
}

/// An edge to create with [`GrafeoDB::batch_create_edges`](super::GrafeoDB::batch_create_edges): its endpoints,
/// type and properties.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchEdge {
    /// The source node.
    pub src: NodeId,
    /// The target node.
    pub dst: NodeId,
    /// The edge type.
    pub edge_type: String,
    /// The edge's properties.
    pub properties: HashMap<PropertyKey, Value>,
}

impl BatchEdge {
    /// An edge without properties.
    #[must_use]
    pub fn new(src: NodeId, dst: NodeId, edge_type: impl Into<String>) -> Self {
        Self {
            src,
            dst,
            edge_type: edge_type.into(),
            properties: HashMap::new(),
        }
    }

    /// The edge with `properties`.
    #[must_use]
    pub fn with_properties(
        mut self,
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Self {
        self.properties = properties
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect();
        self
    }
}

/// The direct API on one graph, shared by [`GrafeoDB`] (its current graph)
/// and [`GraphHandle`](super::GraphHandle) (the handle's graph).
pub(crate) struct DirectCalls<'a> {
    db: &'a Open,
    target: DirectTarget<'a>,
}

impl Open {
    /// The direct API on `target`.
    pub(crate) fn direct<'a>(&'a self, target: DirectTarget<'a>) -> DirectCalls<'a> {
        DirectCalls { db: self, target }
    }

    /// Whether direct calls run as private transactions on the built-in
    /// store: not on a read-only database, and not on an external store.
    fn writes_privately(&self) -> bool {
        !self.read_only && self.root_store().is_some() && self.external_read_store.is_none()
    }

    /// The built-in store of the graph `target` names and its storage key
    /// (`None`: the default graph), or `None` without a built-in store.
    ///
    /// # Errors
    ///
    /// Returns an error if `target` names a graph that does not exist.
    fn direct_store(
        &self,
        target: DirectTarget<'_>,
    ) -> Result<Option<(Arc<RowGroupStore>, Option<String>)>> {
        let Some(root) = self.root_store() else {
            return Ok(None);
        };
        let key = match target {
            DirectTarget::Current => graph_storage_key(
                self.current_schema.read().as_deref(),
                self.current_graph.read().as_deref(),
            ),
            DirectTarget::Named { schema, name } => graph_storage_key(schema, Some(name)),
        };
        let Some(key) = key else {
            return Ok(Some((root, None)));
        };
        if let Some(store) = root.graph(&key) {
            return Ok(Some((store, Some(key))));
        }
        // The graph was dropped, or its schema: never fall back to another.
        let name = match target {
            DirectTarget::Named { name, .. } => name.to_string(),
            DirectTarget::Current => self
                .current_graph
                .read()
                .clone()
                .unwrap_or_else(|| "default".to_string()),
        };
        Err(missing_graph(&name))
    }

    /// The store the direct API reads the graph `target` names from: its own
    /// store for a named graph; for the default graph the store queries read,
    /// which is the external store of a database built with `with_store` or
    /// `with_read_store`.
    ///
    /// # Errors
    ///
    /// Returns an error if `target` names a graph that does not exist.
    pub(crate) fn read_store(&self, target: DirectTarget<'_>) -> Result<Arc<dyn GraphStore>> {
        Ok(match self.direct_store(target)? {
            Some((store, Some(_))) => store,
            _ => self.graph_store(),
        })
    }

    /// Whether a uniqueness rule may look up an index of `store`, the graph with storage key
    /// `graph`, that waits for its first use: a write that checks the rule builds it, which takes
    /// as long as the nodes are many.
    fn rule_may_build_index(&self, store: &RowGroupStore, graph: Option<&str>) -> bool {
        let waiting = store.waiting_indexes();
        if waiting.is_empty() {
            return false;
        }
        let rules = CatalogConstraintValidator::of_graph(&self.catalog, graph);
        waiting
            .iter()
            .any(|(label, key)| rules.looks_up(label.as_deref(), key.as_str()))
    }

    /// Runs one direct call (a batch is one too) on `target`: a single call
    /// while no transaction is open commits at once; otherwise the call is a
    /// private transaction, and so is one that may build an index, which
    /// must not hold commits off meanwhile; on a read-only or external
    /// store, an implicit transaction of a session.
    fn write_direct<T: 'static>(
        &self,
        target: DirectTarget<'_>,
        batch: bool,
        write: impl FnOnce(&GraphWriter) -> std::result::Result<T, OperatorError>,
    ) -> Result<T> {
        if let Some((store, graph)) = self.direct_store(target)?
            && self.writes_privately()
        {
            if !batch
                && !self.rule_may_build_index(&store, graph.as_deref())
                && let Some(_gate) = self.transaction_manager.idle_gate()
            {
                return self.write_immediate(&store, graph.as_deref(), write);
            }
            return self.write_private(&store, graph.as_deref(), write);
        }
        let session = match target {
            DirectTarget::Current => self.session_unlisted(),
            DirectTarget::Named { schema, name } => self.graph_session(schema, name)?,
        };
        session.write(write)
    }

    /// Runs one direct call on `store` (the graph with storage key `graph`)
    /// that commits at once, at a new epoch, which it publishes when done.
    /// The caller holds the idle gate; this holds commits off (see
    /// [`TransactionManager::hold_commits_for_change`](crate::transaction::TransactionManager))
    /// from its epoch until it is published, so no checkpoint holds part of
    /// it (lock order: the idle gate, then the commit lock, as in `begin`).
    /// Fails, like a commit, once the database is closed.
    fn write_immediate<T>(
        &self,
        store: &Arc<RowGroupStore>,
        graph: Option<&str>,
        write: impl FnOnce(&GraphWriter) -> std::result::Result<T, OperatorError>,
    ) -> Result<T> {
        // Only this shell is generic: one copy per kind of call.
        let call = self.start_immediate(store, graph)?;
        // A panic in the call is handled like an error, then raised again:
        // what it wrote is committed and logged first.
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| write(&call.writer)));
        self.finish_immediate(call, store)?;
        match outcome {
            Ok(result) => result.map_err(crate::query::executor::convert_operator_error),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }

    /// Starts a direct call that commits at once (see
    /// [`write_immediate`](Self::write_immediate)): holds commits off, moves
    /// the stores to the call's epoch and builds its writer.
    fn start_immediate<'a>(
        &'a self,
        store: &Arc<RowGroupStore>,
        graph: Option<&str>,
    ) -> Result<ImmediateCall<'a>> {
        let commits = self.transaction_manager.hold_commits_for_change()?;
        let root = self.lpg_store()?;
        let epoch = EpochId::new(self.transaction_manager.current_epoch().as_u64() + 1);
        // The stores read at the new epoch from here: the call sees every
        // commit, and stamps its writes (and the store's history) at it.
        root.sync_epoch(epoch);
        store.sync_epoch(epoch);
        // Tests start a checkpoint or `close()` here (the call's epoch has
        // moved, nothing is published yet), which must wait.
        #[cfg(feature = "testing-statement-injection")]
        grafeo_common::testing::commit_hook::run_during_held_change();

        let recorder = self.immediate_recorder();
        // The before-images also measure what the call replaces, when a reader or the history
        // keeps it (see `finish_immediate`).
        recorder.start(
            epoch,
            graph,
            self.reads_committed_rows() || self.transaction_manager.counts_replaced(),
        )?;
        let writer = self.direct_writer(
            store,
            graph,
            (epoch, None),
            Recording {
                target: Arc::clone(store) as Arc<dyn GraphBackend>,
                recorder: Arc::clone(recorder) as Arc<dyn ChangeRecorder>,
            },
        );
        Ok(ImmediateCall {
            commits,
            root,
            epoch,
            writer,
        })
    }

    /// Finishes a direct call that commits at once: logs what it wrote,
    /// publishes its epoch, reports its changes to change data capture.
    ///
    /// # Errors
    ///
    /// [`TransactionError::CommitOutcomeUnknown`] when its WAL group is not
    /// written or not made durable: its writes are applied and stamped at an
    /// epoch nobody reads, and cannot be taken back, so the epoch is not
    /// published and the database is poisoned; a reopen decides from the log
    /// whether the call happened. An internal error when the call applied a
    /// write it could not record: the log would miss it, so the epoch is not
    /// published either, and the database is poisoned.
    ///
    /// [`TransactionError::CommitOutcomeUnknown`]: grafeo_common::utils::error::TransactionError::CommitOutcomeUnknown
    fn finish_immediate(&self, call: ImmediateCall<'_>, store: &Arc<RowGroupStore>) -> Result<()> {
        let ImmediateCall {
            commits,
            root,
            epoch,
            writer,
        } = call;
        drop(writer);
        #[cfg(feature = "grafeo-file")]
        let applied = self.immediate_recorder().take_applied();
        // A write the call could not record is applied at an epoch nobody
        // reads: published, a read would see what the log misses, so the
        // epoch is not published, as for a group the log did not take. The
        // database is poisoned already.
        let Some(changes) = self.immediate_recorder().finish() else {
            return Err(Error::Internal(format!(
                "a direct write at epoch {epoch:?} could not record a change it applied: it \
                 is not published"
            )));
        };
        // A call that changed nothing (a removal of what is not there) is no
        // committed change, as the WAL logs no group for it. A call that keeps
        // no entries (no WAL and no change data capture) has an empty change
        // set either way: what it applied tells, so the interval checkpoint,
        // the only way its writes reach the file, sees them.
        #[cfg(feature = "grafeo-file")]
        let commits = {
            let mut commits = commits;
            if applied || !changes.is_empty() {
                commits.changed(&self.transaction_manager);
            }
            commits
        };
        // While the database keeps history, the time of the call: its WAL
        // group carries it, and the time index records it once published.
        let at = self.transaction_manager.commit_time();
        // Whether the call reports to change data capture, read once: its
        // group carries the clock exactly when it reports events.
        #[cfg(feature = "cdc")]
        let capture = self.cdc_active();

        #[cfg(feature = "wal")]
        let first = match &self.wal {
            Some(wal) if !changes.is_empty() => {
                #[cfg(feature = "cdc")]
                let clock = capture.then(|| self.cdc_log.clock().as_ref());
                #[cfg(not(feature = "cdc"))]
                let clock = None;
                match Self::log_immediate(wal, &changes, epoch, at, clock) {
                    Ok(first) => first,
                    Err(error) => {
                        self.transaction_manager.poison(&format!(
                            "a direct write at epoch {epoch:?} is applied but not in the WAL: \
                             {error}"
                        ));
                        return Err(Error::Transaction(
                            grafeo_common::utils::error::TransactionError::CommitOutcomeUnknown(
                                error.to_string(),
                            ),
                        ));
                    }
                }
            }
            _ => None,
        };
        // Reported before the epoch is published, while commits are held
        // off: in epoch order, as a commit reports its changes.
        #[cfg(feature = "cdc")]
        if capture {
            #[cfg(not(feature = "wal"))]
            let first: Option<(
                grafeo_common::types::HlcTimestamp,
                Vec<(usize, grafeo_common::storage::log_record::ImageLogged)>,
            )> = None;
            let logged = first
                .as_ref()
                .map(|(first, refused)| (*first, refused.as_slice()));
            self.cdc_log.record_commit_at(&changes, epoch, logged);
        }
        #[cfg(all(feature = "wal", not(feature = "cdc")))]
        let _ = first;
        // What it replaced, in the ledger before its epoch is published, as a commit's is.
        let replaced = changes.superseded_bytes() as u64;
        self.transaction_manager.add_replaced(replaced);
        // A build without the log and change data capture keeps no entries.
        #[cfg(not(any(feature = "wal", feature = "cdc")))]
        drop(changes);
        self.transaction_manager.sync_epoch(epoch);
        if let Some(at) = at {
            self.transaction_manager
                .record_commit_time(epoch, at, replaced);
        }
        drop(commits);
        self.prune_versions(&root, store);
        Ok(())
    }

    /// Writes the WAL group of a direct call that committed at once at
    /// `epoch`, which wrote `changes`. With `clock` (the call reports to
    /// change data capture) it reserves the call's timestamps under its
    /// commit hold and writes a clocked group with before-images; the first
    /// timestamp it reserved.
    ///
    /// # Errors
    ///
    /// The group's error: it is cut back when it was not written.
    #[cfg(feature = "wal")]
    fn log_immediate(
        wal: &grafeo_storage::wal::Wal,
        changes: &grafeo_common::change::ChangeSet,
        epoch: EpochId,
        at: Option<u64>,
        clock: Option<&grafeo_common::types::HlcClock>,
    ) -> Result<
        Option<(
            grafeo_common::types::HlcTimestamp,
            Vec<(usize, grafeo_common::storage::log_record::ImageLogged)>,
        )>,
    > {
        let begun = if changes.holds_point() {
            wal.begin_point_group(TransactionId::SYSTEM)
        } else {
            wal.begin_group(TransactionId::SYSTEM)
        };
        let mut group = begun.map_err(crate::database::wal_log::commit_error)?;
        let first = crate::database::wal_log::reserve_clock(clock, changes);
        // The image rule's verdicts, once per write, for the log and the events.
        let refused = if first.is_some() {
            changes.refused_images()
        } else {
            Vec::new()
        };
        crate::database::wal_log::write_group_at(
            &mut group,
            changes,
            epoch,
            grafeo_common::storage::log_record::Origin::Direct,
            at,
            first.map(|first| (first, refused.as_slice())),
        )?;
        group
            .finish()
            .map(|_| first.map(|first| (first, refused)))
            .map_err(crate::database::wal_log::commit_error)
    }

    /// The writer of a direct call on `store` (the graph with storage key
    /// `graph`), reading at `context` (an epoch, and the transaction for a
    /// private one) and writing through `recording`, checked against the
    /// catalog.
    fn direct_writer(
        &self,
        store: &Arc<RowGroupStore>,
        graph: Option<&str>,
        context: (EpochId, Option<TransactionId>),
        recording: Recording,
    ) -> GraphWriter {
        // A graph of a schema has the storage key `schema/graph`: the types of
        // that schema check the call.
        let schema = graph
            .and_then(|key| key.split_once('/'))
            .map(|(schema, _)| schema);
        let mut validator = CatalogConstraintValidator::new(Arc::clone(&self.catalog))
            .with_store(Arc::clone(store) as Arc<dyn GraphStore>)
            .with_max_property_size(self.config.max_property_size())
            .with_transaction_context(context.0, context.1)
            .with_schema(schema)
            .with_key_claims(Arc::clone(&self.transaction_manager), graph);
        if let Some(graph) = graph {
            validator = validator.with_graph_name(graph);
        }
        GraphWriter::new(Arc::clone(store) as Arc<dyn GraphStore>, recording)
            .with_validator(Arc::new(validator))
    }

    /// Whether a commit of the direct API reads what its writes did after
    /// they are applied: when it logs them to the WAL or reports them to
    /// change data capture. Without, a call keeps no before-images (one that
    /// commits at once) and no rows of a batch.
    fn reads_committed_rows(&self) -> bool {
        #[cfg(feature = "wal")]
        let wal = self.wal.is_some();
        #[cfg(not(feature = "wal"))]
        let wal = false;
        #[cfg(feature = "cdc")]
        let cdc = self.cdc_active();
        #[cfg(not(feature = "cdc"))]
        let cdc = false;
        wal || cdc
    }

    /// The recorder of the direct calls that commit at once.
    fn immediate_recorder(&self) -> &Arc<ImmediateRecorder> {
        self.immediate_writes.get_or_init(|| {
            Arc::new(ImmediateRecorder::new(Arc::clone(
                &self.transaction_manager,
            )))
        })
    }

    /// After a direct call that wrote `store`, collects the versions no
    /// reader needs any more in the root store and `store`, at the read
    /// horizon, when a collect is due for them (see
    /// [`AfterWrite`](crate::database::collect::AfterWrite)).
    fn prune_versions(&self, root: &Arc<RowGroupStore>, store: &Arc<RowGroupStore>) {
        crate::database::collect::AfterWrite::next(&self.commit_counter, self.config.gc_interval())
            .run(
                &self.transaction_manager,
                &[&**root as &dyn GraphBackend, &**store],
            );
    }

    /// Runs one direct call on `store` (the graph with storage key `graph`)
    /// as a private transaction: commits it when `write` succeeds, rolls it
    /// back when it fails or panics (and raises the panic again). It begins
    /// once a commit or checkpoint in progress is done, and fails, like a
    /// commit, once the database is closed.
    fn write_private<T>(
        &self,
        store: &Arc<RowGroupStore>,
        graph: Option<&str>,
        write: impl FnOnce(&GraphWriter) -> std::result::Result<T, OperatorError>,
    ) -> Result<T> {
        // Only this shell is generic: one copy per kind of call. Read before it begins: a
        // rule that came between counts as changed.
        let rules = self.catalog.rules_generation();
        let (transaction, changes, writer) = self.start_private(store, graph)?;
        // A panic in the call is handled like an error, then raised again:
        // its writes are rolled back first.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| write(&writer)));
        drop(writer);
        match outcome {
            Ok(Ok(value)) => {
                self.commit_private(transaction, &changes, store, rules)?;
                // Committed: the set, emptied, is the next call's, with its
                // buffers (as a session's, see `TransactionManager::recycle`).
                self.transaction_manager.recycle(changes);
                Ok(value)
            }
            Ok(Err(error)) => Err(self.fail_private(transaction, changes, error)),
            Err(panic) => {
                let _ = self.rollback_private(transaction, &changes);
                std::panic::resume_unwind(panic)
            }
        }
    }

    /// Begins a direct call as a private transaction (see
    /// [`write_private`](Self::write_private)) and builds its writer.
    fn start_private(
        &self,
        store: &Arc<RowGroupStore>,
        graph: Option<&str>,
    ) -> Result<(TransactionId, Arc<TransactionChanges>, GraphWriter)> {
        let (transaction, changes) = self.transaction_manager.begin_private()?;
        // A batch's rows are kept for the commit only when it logs them or
        // reports them to change data capture.
        changes.set_keeps_bulk_rows(self.reads_committed_rows());
        let recording = match changes.recording(
            &self.transaction_manager,
            graph,
            Arc::clone(store) as Arc<dyn GraphBackend>,
        ) {
            Ok(recording) => recording,
            Err(error) => {
                let _ = self.transaction_manager.abort(transaction);
                return Err(error);
            }
        };
        let writer = self.direct_writer(
            store,
            graph,
            (changes.snapshot(), Some(transaction)),
            recording,
        );
        Ok((transaction, changes, writer))
    }

    /// Rolls back the private transaction `transaction` whose call failed
    /// with `error`; the error to return. Undone, its set is the next
    /// call's.
    fn fail_private(
        &self,
        transaction: TransactionId,
        changes: Arc<TransactionChanges>,
        error: OperatorError,
    ) -> Error {
        let error = crate::query::executor::convert_operator_error(error);
        match self.rollback_private(transaction, &changes) {
            Ok(()) => {
                self.transaction_manager.recycle(changes);
                error
            }
            Err(undo) => Error::Internal(format!("{error}; {undo}")),
        }
    }

    /// Commits the private transaction `transaction`, which wrote
    /// `changes` in `store`: stamps them with the commit epoch, logs them
    /// as one WAL group, reports them to change data capture, publishes the
    /// epoch. A rule that came since `rules`, the generation it began at, did
    /// not check its writes, so they are checked first.
    fn commit_private(
        &self,
        transaction: TransactionId,
        changes: &TransactionChanges,
        store: &Arc<RowGroupStore>,
        rules: u64,
    ) -> Result<()> {
        let commit = match self.transaction_manager.start_commit(transaction) {
            Ok(commit) => commit,
            Err(error) => {
                let _ = self.rollback_private(transaction, changes);
                return Err(error);
            }
        };
        let epoch = commit.epoch();
        if self.catalog.rules_generation() != rules
            && let Err(error) = crate::catalog::check_writes_against_rules(
                &self.catalog,
                transaction,
                changes,
                |_| Arc::clone(store) as Arc<dyn GraphStore>,
            )
        {
            commit.abort();
            let _ = self.rollback_private(transaction, changes);
            return Err(error);
        }
        // A call that changed nothing (a removal of what is not there) is no
        // committed change for the checkpointer, as the WAL records none.
        #[cfg(feature = "grafeo-file")]
        let commit = {
            let mut commit = commit;
            commit.set_changed(TransactionChanges::records_a_change(Some(changes), &[]));
            commit
        };
        // Tests start a checkpoint or `close()` here (the commit holds its
        // epoch, nothing is published yet), which must wait for it.
        #[cfg(feature = "testing-statement-injection")]
        grafeo_common::testing::commit_hook::run_during_held_change();

        // Whether the call reports to change data capture, read once, before
        // its group is written.
        #[cfg(feature = "cdc")]
        let capture = self.cdc_active();
        #[cfg(all(feature = "wal", feature = "cdc"))]
        let clock = capture.then(|| self.cdc_log.clock().as_ref());
        #[cfg(all(feature = "wal", not(feature = "cdc")))]
        let clock = None;
        // The group is in the log before anything of the commit is stamped
        // (#498): one that is not written takes the commit back, and the
        // call is rolled back.
        #[cfg(feature = "wal")]
        let (commit, logged) = match &self.wal {
            Some(wal) => match crate::database::wal_log::write_commit(
                wal,
                commit,
                transaction,
                changes,
                &[],
                grafeo_common::storage::log_record::Origin::Direct,
                clock,
            ) {
                Ok(written) => written,
                Err(error) => {
                    if self.transaction_manager.state(transaction)
                        == Some(crate::transaction::TransactionState::Active)
                    {
                        let _ = self.rollback_private(transaction, changes);
                    }
                    return Err(error);
                }
            },
            None => (commit, None),
        };

        // As a session's commit: the commit lock goes once the group is
        // written, the sync comes after it, then the ordered publish.
        let publish = commit.written();
        #[cfg(feature = "wal")]
        if let (Some(wal), Some(logged)) = (&self.wal, &logged) {
            crate::database::wal_log::sync_commit(wal, logged)?;
        }

        let root = self.lpg_store()?;
        let published = publish.complete_with(|| {
            // A store that fails to stamp leaves the commit half done: it is
            // not published, which poisons the database.
            changes.commit(epoch).map_err(|error| {
                Error::Internal(format!(
                    "the commit of a direct write could not stamp its changes: {error}"
                ))
            })?;

            // Reported in epoch order, before the epoch is published, with
            // the timestamps reserved with its group.
            #[cfg(feature = "cdc")]
            if capture {
                #[cfg(feature = "wal")]
                let logged = logged.as_ref().and_then(|logged| {
                    logged.clock.map(|first| (first, logged.refused.as_slice()))
                });
                #[cfg(not(feature = "wal"))]
                let logged = None;
                changes.read(|set| self.cdc_log.record_commit_at(set, epoch, logged));
            }

            // The database has one epoch: the root store follows every
            // commit (the stamp moved the written store's).
            root.sync_epoch(epoch);
            Ok(())
        });
        #[cfg(feature = "wal")]
        let published = published
            .map_err(|error| crate::database::wal_log::publish_error(error, logged.is_some()));
        published?;

        self.prune_versions(&root, store);
        Ok(())
    }

    /// Converts the lists of numbers that `property` holds on the nodes with
    /// `label` in `store` (the graph with storage key `graph`) to vectors,
    /// before a vector index of `dimensions` is built on them (see
    /// [`vector_index_lists`](crate::database::index::vector_index_lists)),
    /// as one private transaction: all or none, conflicting with an open
    /// transaction that wrote one of the nodes.
    ///
    /// # Errors
    ///
    /// The check that refuses the index, or the conversion's error.
    #[cfg(feature = "vector-index")]
    pub(crate) fn convert_vector_lists(
        &self,
        store: &Arc<RowGroupStore>,
        graph: Option<&str>,
        label: &str,
        property: &str,
        dimensions: Option<usize>,
    ) -> Result<()> {
        use crate::database::index::{convert_vector_lists, vector_index_lists};

        if !self.writes_privately() {
            return Ok(());
        }
        let lists = vector_index_lists(&**store, label, property, dimensions)?;
        if lists.is_empty() {
            return Ok(());
        }
        self.write_private(store, graph, |writer| {
            convert_vector_lists(writer, property, lists)
        })
    }

    /// Rolls the private transaction `transaction` back: undoes `changes`,
    /// last to first, and aborts it.
    ///
    /// # Errors
    ///
    /// When a store fails to undo, which poisons the database.
    fn rollback_private(
        &self,
        transaction: TransactionId,
        changes: &TransactionChanges,
    ) -> Result<()> {
        let undone = {
            let _writing = self.transaction_manager.write_in_progress();
            changes.rollback()
        };
        let _ = self.transaction_manager.abort(transaction);
        match undone {
            Ok(()) => Ok(()),
            Err(failure) => {
                let message =
                    format!("the rollback of a direct write could not undo its changes: {failure}");
                self.transaction_manager.poison(&message);
                Err(Error::Internal(message))
            }
        }
    }
}

impl DirectCalls<'_> {
    fn write<T: 'static>(
        &self,
        write: impl FnOnce(&GraphWriter) -> std::result::Result<T, OperatorError>,
    ) -> Result<T> {
        self.db.write_direct(self.target, false, write)
    }

    /// A batch, or a call that applies more than one write: all of them or
    /// none, so always a private transaction, which can undo the writes
    /// before a failing one. A call of one write commits at once (see
    /// [`write`](Self::write)): it either applies or does not.
    fn write_batch<T: 'static>(
        &self,
        write: impl FnOnce(&GraphWriter) -> std::result::Result<T, OperatorError>,
    ) -> Result<T> {
        self.db.write_direct(self.target, true, write)
    }

    /// The store of the graph, for reads (see [`GrafeoDB::read_store`]).
    fn store(&self) -> Result<Arc<dyn GraphStore>> {
        self.db.read_store(self.target)
    }

    pub(crate) fn create_node_with_props(
        &self,
        labels: &[&str],
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Result<NodeId> {
        let labels: Vec<String> = labels.iter().map(|label| (*label).to_string()).collect();
        let properties = direct_properties(properties);
        self.write(|writer| writer.create_node(&labels, properties))
    }

    pub(crate) fn create_edge_with_props(
        &self,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Result<EdgeId> {
        let properties = direct_properties(properties);
        self.write(|writer| create_edge(writer, src, dst, edge_type, properties))
    }

    pub(crate) fn set_node_property(&self, id: NodeId, key: &str, value: Value) -> Result<()> {
        // A map assignment sets every entry: one write each.
        let write = |writer: &GraphWriter| set_node_property(writer, id, key, value);
        if key == "*" {
            self.write_batch(write)
        } else {
            self.write(write)
        }
    }

    pub(crate) fn set_edge_property(&self, id: EdgeId, key: &str, value: Value) -> Result<()> {
        let write = |writer: &GraphWriter| set_edge_property(writer, id, key, value);
        if key == "*" {
            self.write_batch(write)
        } else {
            self.write(write)
        }
    }

    pub(crate) fn remove_node_property(&self, id: NodeId, key: &str) -> Result<bool> {
        self.write(
            // The direct API reports a missing node as `false`; a query that
            // writes to one fails (see `GraphWriter`).
            |writer| {
                if writer.has_node(id)? {
                    writer.remove_node_property(id, key)
                } else {
                    Ok(false)
                }
            },
        )
    }

    pub(crate) fn remove_edge_property(&self, id: EdgeId, key: &str) -> Result<bool> {
        self.write(|writer| {
            if writer.has_edge(id)? {
                writer.remove_edge_property(id, key)
            } else {
                Ok(false)
            }
        })
    }

    pub(crate) fn add_node_label(&self, id: NodeId, label: &str) -> Result<bool> {
        // A node type of the new label may convert the node's values (an
        // integer of a FLOAT64 property): one write each, besides the label.
        let write = |writer: &GraphWriter| add_node_label(writer, id, label);
        if self.db.catalog.has_node_types() {
            self.write_batch(write)
        } else {
            self.write(write)
        }
    }

    pub(crate) fn remove_node_label(&self, id: NodeId, label: &str) -> Result<bool> {
        self.write(|writer| remove_node_label(writer, id, label))
    }

    pub(crate) fn delete_node(&self, id: NodeId) -> Result<bool> {
        self.write(|writer| writer.delete_node(id, false))
    }

    /// Its edges, then the node: several writes, all or none.
    pub(crate) fn detach_delete_node(&self, id: NodeId) -> Result<bool> {
        self.write_batch(|writer| writer.delete_node(id, true))
    }

    pub(crate) fn delete_edge(&self, id: EdgeId) -> Result<bool> {
        self.write(|writer| writer.delete_edge(id))
    }

    pub(crate) fn batch_create_nodes(
        &self,
        label: &str,
        property: &str,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<NodeId>> {
        self.write_batch(|writer| create_vector_nodes(writer, label, property, vectors))
    }

    pub(crate) fn batch_create_nodes_with_labels(
        &self,
        labels: &[&str],
        properties_list: Vec<HashMap<PropertyKey, Value>>,
    ) -> Result<Vec<NodeId>> {
        self.write_batch(|writer| create_nodes(writer, labels, properties_list))
    }

    pub(crate) fn batch_create_edges(&self, edges: Vec<BatchEdge>) -> Result<Vec<EdgeId>> {
        self.write_batch(|writer| create_edges(writer, edges))
    }

    pub(crate) fn load_nodes_csv(
        &self,
        path: &std::path::Path,
        spec: &crate::loader::NodeLoad,
    ) -> Result<crate::loader::LoadReport> {
        self.write_batch(|writer| crate::loader::load_nodes(writer, path, spec))
    }

    pub(crate) fn load_edges_csv(
        &self,
        path: &std::path::Path,
        spec: &crate::loader::EdgeLoad,
    ) -> Result<crate::loader::LoadReport> {
        self.write_batch(|writer| crate::loader::load_edges(writer, path, spec))
    }

    pub(crate) fn get_node(&self, id: NodeId) -> Result<Option<Node>> {
        let view = ReadView::committed(self.db.read_epoch());
        self.store()?.node(id, view)
    }

    pub(crate) fn get_edge(&self, id: EdgeId) -> Result<Option<Edge>> {
        let view = ReadView::committed(self.db.read_epoch());
        self.store()?.edge(id, view)
    }

    pub(crate) fn get_node_edges(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: &[&str],
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        let view = ReadView::committed(self.db.read_epoch());
        node_edges(&*self.store()?, node, direction, edge_types, view)
    }
}

/// The edges of `node` in `direction` that `view` sees, as `(neighbor,
/// edge)` pairs, only those whose type is one of `edge_types` (as stored)
/// unless it is empty; none when the view does not see the node.
/// `Direction::Both` lists a self-loop once (see [`GraphStore::edges`]).
pub(crate) fn node_edges(
    store: &dyn GraphStore,
    node: NodeId,
    direction: Direction,
    edge_types: &[&str],
    view: ReadView,
) -> Result<Vec<(NodeId, EdgeId)>> {
    let types: Vec<ArcStr> = edge_types.iter().map(|name| ArcStr::from(*name)).collect();
    store.edges(node, direction, &types, view)
}

// === The writes of the direct API, shared with `Session` ===

/// Creates an edge between two nodes the writer sees.
pub(crate) fn create_edge(
    writer: &GraphWriter,
    src: NodeId,
    dst: NodeId,
    edge_type: &str,
    properties: Vec<(String, Value)>,
) -> std::result::Result<EdgeId, OperatorError> {
    for endpoint in [src, dst] {
        if !writer.has_node(endpoint)? {
            return Err(missing_node(endpoint));
        }
    }
    writer.create_edge(src, dst, edge_type, properties)
}

/// Sets a property of a node the writer sees.
pub(crate) fn set_node_property(
    writer: &GraphWriter,
    id: NodeId,
    key: &str,
    value: Value,
) -> std::result::Result<(), OperatorError> {
    if !writer.has_node(id)? {
        return Err(missing_node(id));
    }
    let key = if key == "*" { MAP_ASSIGNMENT } else { key };
    writer.set_node_properties(id, &[(key.to_string(), value)], false)
}

/// Sets a property of an edge the writer sees.
pub(crate) fn set_edge_property(
    writer: &GraphWriter,
    id: EdgeId,
    key: &str,
    value: Value,
) -> std::result::Result<(), OperatorError> {
    if !writer.has_edge(id)? {
        return Err(OperatorError::from(Error::EdgeNotFound(id)));
    }
    let key = if key == "*" { MAP_ASSIGNMENT } else { key };
    writer.set_edge_properties(id, &[(key.to_string(), value)], false)
}

/// Adds a label; whether the node exists and lacked it.
pub(crate) fn add_node_label(
    writer: &GraphWriter,
    id: NodeId,
    label: &str,
) -> std::result::Result<bool, OperatorError> {
    if !writer.has_node(id)? {
        return Ok(false);
    }
    Ok(writer.add_labels(id, &[label.to_string()])? == 1)
}

/// Removes a label; whether the node exists and had it.
pub(crate) fn remove_node_label(
    writer: &GraphWriter,
    id: NodeId,
    label: &str,
) -> std::result::Result<bool, OperatorError> {
    if !writer.has_node(id)? {
        return Ok(false);
    }
    Ok(writer.remove_labels(id, &[label.to_string()])? == 1)
}

/// Creates one node with `label` per vector, the vector as `property`, as
/// one bulk write (see [`GraphWriter::create_nodes`]).
pub(crate) fn create_vector_nodes(
    writer: &GraphWriter,
    label: &str,
    property: &str,
    vectors: Vec<Vec<f32>>,
) -> std::result::Result<Vec<NodeId>, OperatorError> {
    let rows = vectors
        .into_iter()
        .map(|vector| vec![(property.to_string(), Value::Vector(vector.into()))])
        .collect();
    writer.create_nodes(&[label.to_string()], rows)
}

/// Creates one node with all of `labels` per property map, as one bulk
/// write (see [`GraphWriter::create_nodes`]).
pub(crate) fn create_nodes(
    writer: &GraphWriter,
    labels: &[&str],
    properties_list: Vec<HashMap<PropertyKey, Value>>,
) -> std::result::Result<Vec<NodeId>, OperatorError> {
    let labels: Vec<String> = labels.iter().map(|label| (*label).to_string()).collect();
    let rows = properties_list.into_iter().map(direct_properties).collect();
    writer.create_nodes(&labels, rows)
}

/// Creates the edges, each between two nodes the writer sees, as one bulk
/// write (see [`GraphWriter::create_edges`]).
pub(crate) fn create_edges(
    writer: &GraphWriter,
    edges: Vec<BatchEdge>,
) -> std::result::Result<Vec<EdgeId>, OperatorError> {
    let edges = edges
        .into_iter()
        .map(|edge| NewEdge {
            src: edge.src,
            dst: edge.dst,
            edge_type: edge.edge_type,
            properties: direct_properties(edge.properties),
        })
        .collect();
    writer.create_edges(edges)
}

/// The properties of a direct write as `(key, value)` pairs.
pub(crate) fn direct_properties(
    properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
) -> Vec<(String, Value)> {
    properties
        .into_iter()
        .map(|(key, value)| {
            let key: PropertyKey = key.into();
            (key.as_str().to_string(), value.into())
        })
        .collect()
}

/// The error for a direct write to a node that does not exist.
fn missing_node(id: NodeId) -> OperatorError {
    OperatorError::from(Error::NodeNotFound(id))
}

/// The error for a graph handle whose graph does not exist.
pub(crate) fn missing_graph(name: &str) -> Error {
    Error::from(QueryError::new(
        QueryErrorKind::InvalidReference,
        format!("Graph '{name}' does not exist"),
    ))
}

#[cfg(all(
    test,
    feature = "wal",
    feature = "grafeo-file",
    feature = "cdc",
    feature = "gql"
))]
mod tests {
    use crate::GrafeoDB;
    use grafeo_common::types::EpochId;

    use super::*;
    use crate::cdc::EntityId;
    use crate::config::{Config, StorageFormat};

    /// Runs a direct call on `db` that creates a `label` node and panics.
    fn panicking_call(db: &GrafeoDB, batch: bool, label: &str) -> NodeId {
        let created = parking_lot::Mutex::new(None);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            db.live()
                .unwrap()
                .write_direct::<()>(DirectTarget::Current, batch, |writer| {
                    *created.lock() = Some(writer.create_node(&[label.to_string()], Vec::new())?);
                    panic!("the call fails halfway");
                })
        }));
        assert!(outcome.is_err(), "the panic comes through");
        created.into_inner().unwrap()
    }

    /// Tells [`a_panicking_call_leaves_nothing_for_the_next`], run in a child
    /// process, where its database is.
    const CHILD_PATH_VAR: &str = "GRAFEO_DIRECT_PANICKING_CALL_PATH";

    /// A batch that panics leaves nothing: its versions are gone, and the
    /// next call writes none of its WAL records or change events. A single
    /// call writes in place, so what it wrote before the panic is committed,
    /// as after an error: the WAL matches memory. The calls run in a child
    /// process that exits without `close()`, so the reopen replays the WAL.
    #[test]
    fn a_panicking_call_leaves_nothing_for_the_next() {
        let config = |path: &std::path::Path| {
            Config::persistent(path)
                .with_storage_format(StorageFormat::Auto)
                .with_cdc()
        };
        if let Some(path) = std::env::var_os(CHILD_PATH_VAR) {
            let db = GrafeoDB::with_config(config(std::path::Path::new(&path))).unwrap();
            writes_and_panics(&db);
            // Crash: no close(), no checkpoint, no destructors.
            std::process::exit(0);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        let status = grafeo_common::testing::child_process::run(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "database::direct::tests::a_panicking_call_leaves_nothing_for_the_next",
                    "--nocapture",
                ])
                .env(CHILD_PATH_VAR, &path),
        )
        .unwrap();
        assert!(status.success(), "the child process failed");
        assert!(path.exists(), "the child process created no database");

        let db = GrafeoDB::with_config(config(&path)).unwrap();
        let labels = db
            .execute("MATCH (n) RETURN labels(n)[0] AS label ORDER BY label")
            .unwrap();
        assert_eq!(
            labels.rows(),
            [[Value::from("Person")], [Value::from("Single")]]
        );
        db.close().unwrap();
    }

    /// The calls of [`a_panicking_call_leaves_nothing_for_the_next`], with
    /// what memory holds after them.
    fn writes_and_panics(db: &GrafeoDB) {
        let batch = panicking_call(db, true, "Batch");
        let single = panicking_call(db, false, "Single");
        let alix = db
            .create_node_with_props(&["Person"], [("name", Value::from("Alix"))])
            .unwrap();

        assert!(
            db.get_node(batch).unwrap().is_none(),
            "the batch's node is discarded"
        );
        assert!(db.get_node(single).unwrap().is_some());
        let events: Vec<EntityId> = db
            .changes_between(EpochId::new(0), db.current_epoch())
            .unwrap()
            .into_iter()
            .map(|event| event.entity_id)
            .collect();
        assert_eq!(events, [EntityId::Node(single), EntityId::Node(alix)]);
    }
}
