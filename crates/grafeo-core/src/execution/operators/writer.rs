//! One validated write path for graph mutations.
//!
//! [`GraphWriter`] is what every mutation goes through: the CREATE, SET,
//! REMOVE, DELETE and MERGE operators, and the direct API through the
//! session. For each write it records the entity for write-conflict
//! detection, checks the schema and constraints, and writes with the
//! transaction's versioning, so the rules for a valid write live in one place.
//! A transaction's store changes run as a write in progress (see
//! [`WriteClaims::write_in_progress`]), which a checkpoint waits for and
//! which waits for a checkpoint.
//!
//! A writer given a [`Recording`] writes through the graph's change target
//! ([`GraphBackend::apply`]) instead of the store's versioned methods, and
//! records each write that changed something in the transaction's change
//! set ([`ChangeRecorder::record`]): the op with its after-image, what it
//! replaced, and what it did to the transaction's pending version. A write
//! that changes nothing, or that a check or the store refuses, records
//! nothing. The claim of what a write changes comes before the store
//! changes, except for a node it creates: no other transaction knows the
//! new id, so it claims nothing. A writer without a recording and without a
//! transaction writes through the store's immediate methods: each write
//! commits on its own, as a write outside a transaction does.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use grafeo_common::change::{
    Before, ChangeMark, DataOp, Labels, PendingVersion, Properties, Table,
};
use grafeo_common::storage::value_codec::{MAX_PROPERTY_VALUE_DEPTH, nests_too_deep};
use grafeo_common::types::{
    ArcStr, EdgeId, EpochId, NodeId, PropertyKey, PropertyMap, ReadView, TransactionId, Value,
    map_of_entries,
};
use grafeo_common::utils::hash::FxHashSet;

use super::{
    BulkRows, ChangeRecorder, ConstraintValidator, OperatorError, WriteClaim, WriteClaims,
    WriteInProgress,
};
use crate::graph::apply::{Applied, ApplyError, CHUNK_ROWS, GraphBackend, Writer};
use crate::graph::lpg::{Edge, Node};
use crate::graph::rowgroup::RowGroupStore;
use crate::graph::{Direction, GraphStore};

/// The property name of a map assignment: `SET n = {...}` or `SET n += {...}`
/// arrive as one `(MAP_ASSIGNMENT, map)` pair.
pub const MAP_ASSIGNMENT: &str = grafeo_common::types::STAR;

/// A node or an edge, for the writes both have.
#[derive(Clone, Copy)]
enum Entity {
    Node(NodeId),
    Edge(EdgeId),
}

/// What the writes of one statement changed, as counts: the summary a query
/// result reports.
///
/// Read, not built, outside this crate: later releases may add counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct WriteCounters {
    /// Nodes created, by `INSERT`, `CREATE` or `MERGE`.
    pub nodes_created: u64,
    /// Nodes deleted.
    pub nodes_deleted: u64,
    /// Edges created.
    pub edges_created: u64,
    /// Edges deleted, also those `DETACH DELETE` removes.
    pub edges_deleted: u64,
    /// Property values written or removed, also those of created entities.
    pub properties_set: u64,
    /// Labels added, also those of created nodes.
    pub labels_added: u64,
    /// Labels removed.
    pub labels_removed: u64,
}

impl WriteCounters {
    /// Whether the writes changed anything.
    #[must_use]
    pub fn contains_updates(&self) -> bool {
        *self != Self::default()
    }
}

/// Counts writes as they happen, shared by every writer of one statement;
/// [`counters`](Self::counters) reads the totals.
#[derive(Debug, Default)]
pub struct WriteCounter {
    nodes_created: AtomicU64,
    nodes_deleted: AtomicU64,
    edges_created: AtomicU64,
    edges_deleted: AtomicU64,
    properties_set: AtomicU64,
    labels_added: AtomicU64,
    labels_removed: AtomicU64,
}

impl WriteCounter {
    /// The counts so far.
    #[must_use]
    pub fn counters(&self) -> WriteCounters {
        let read = |count: &AtomicU64| count.load(Ordering::Relaxed);
        WriteCounters {
            nodes_created: read(&self.nodes_created),
            nodes_deleted: read(&self.nodes_deleted),
            edges_created: read(&self.edges_created),
            edges_deleted: read(&self.edges_deleted),
            properties_set: read(&self.properties_set),
            labels_added: read(&self.labels_added),
            labels_removed: read(&self.labels_removed),
        }
    }
}

impl Recording {
    /// The recording of writes that each commit at once on `store`, at the
    /// store's next epoch, as its raw writes do: it claims nothing and
    /// keeps no changes. For tests, loaders and seeding (see
    /// [`GraphWriter::immediate`]).
    #[must_use]
    pub fn immediate(store: Arc<RowGroupStore>) -> Self {
        Self {
            target: Arc::clone(&store) as Arc<dyn GraphBackend>,
            recorder: Arc::new(ImmediateWrites { store }),
        }
    }
}

/// An edge for [`GraphWriter::create_edges`] to create.
#[derive(Debug, Clone, PartialEq)]
pub struct NewEdge {
    /// The node it leaves.
    pub src: NodeId,
    /// The node it enters.
    pub dst: NodeId,
    /// Its type.
    pub edge_type: String,
    /// Its properties; a null value is no property.
    pub properties: Vec<(String, Value)>,
}

/// A bulk create's number of rows, as ids to reserve.
fn row_count(rows: usize) -> Result<u64, OperatorError> {
    u64::try_from(rows)
        .map_err(|_| OperatorError::Execution(format!("{rows} rows: more ids than a store has")))
}

/// The values a create op writes.
fn op_values(op: &DataOp) -> usize {
    match op {
        DataOp::CreateNode { properties, .. } | DataOp::CreateEdge { properties, .. } => {
            properties.len()
        }
        _ => 0,
    }
}

/// What a writer writes through and records in (see [`GraphWriter::new`]):
/// one graph's backend and one transaction's changes in that graph.
#[derive(Clone)]
pub struct Recording {
    /// The graph's backend.
    pub target: Arc<dyn GraphBackend>,
    /// The transaction's changes in the graph, with its claims and the write
    /// freeze.
    pub recorder: Arc<dyn ChangeRecorder>,
}

/// Writes to a graph store for one statement or direct call: validated,
/// tracked for write conflicts, applied through the graph's backend and
/// recorded in the transaction's changes.
#[derive(Clone)]
pub struct GraphWriter {
    /// The store the writer reads: the graph as its writes see it.
    store: Arc<dyn GraphStore>,
    /// Who the writer reads as: its transaction at its snapshot, or a
    /// committed reader at the epoch of an immediate write.
    view: ReadView,
    validator: Option<Arc<dyn ConstraintValidator>>,
    counter: Option<Arc<WriteCounter>>,
    /// Where the writes go and are recorded.
    recording: Recording,
}

impl From<Arc<RowGroupStore>> for GraphWriter {
    /// [`GraphWriter::immediate`]: a writer whose writes commit at once.
    fn from(store: Arc<RowGroupStore>) -> Self {
        Self::immediate(store)
    }
}

impl GraphWriter {
    /// A writer that reads `store` and writes through `recording`'s backend,
    /// recording each write that changed something in its recorder, which
    /// also takes the claims and holds the write freeze, as the recorder's
    /// writer: a transaction reads at its snapshot, its own writes included;
    /// an immediate write reads at its epoch, as the system.
    #[must_use]
    pub fn new(store: Arc<dyn GraphStore>, recording: Recording) -> Self {
        let view = match recording.recorder.writer() {
            Writer::Transaction { id, snapshot } => ReadView::transaction(id, snapshot),
            Writer::Immediate { epoch, .. } => ReadView::committed(epoch),
            Writer::Replay { epoch } => ReadView::committed(epoch),
        };
        Self {
            store,
            view,
            validator: None,
            counter: None,
            recording,
        }
    }

    /// A writer whose writes each commit at once on `store`, at the store's
    /// next epoch, as its raw writes do, and that reads the newest committed
    /// state: for tests, loaders and seeding. It claims nothing and keeps no
    /// changes.
    #[must_use]
    pub fn immediate(store: Arc<RowGroupStore>) -> Self {
        let recording = Recording::immediate(Arc::clone(&store));
        let mut writer = Self::new(store, recording);
        writer.view = ReadView::latest();
        writer
    }

    /// Checks every write against the schema and constraints.
    #[must_use]
    pub fn with_validator(mut self, validator: Arc<dyn ConstraintValidator>) -> Self {
        self.validator = Some(validator);
        self
    }

    /// Counts every write in `counter`.
    #[must_use]
    pub fn with_counter(mut self, counter: Arc<WriteCounter>) -> Self {
        self.counter = Some(counter);
        self
    }

    /// Replaces each list that a new node with `labels` stores as a vector, because one of them has
    /// a vector index on the property, by that vector: a MERGE claims the value it stores.
    pub(super) fn store_lists_as_vectors(
        &self,
        labels: &[String],
        properties: &mut [(String, Value)],
    ) {
        let Some(validator) = &self.validator else {
            return;
        };
        for (key, value) in properties {
            if matches!(value, Value::List(_))
                && let Some(vector @ Value::Vector(_)) =
                    validator.convert_node_property(labels, key, value)
            {
                *value = vector;
            }
        }
    }

    /// Claims the MERGE pattern `key` for the writer's transaction, which
    /// creates it (see [`ConstraintValidator::claim_pattern`]); nothing
    /// without a validator.
    ///
    /// # Errors
    ///
    /// A write conflict when another transaction claimed the pattern.
    pub fn claim_pattern(
        &self,
        key: &super::merge_claim::PatternKey<'_>,
    ) -> Result<(), OperatorError> {
        match &self.validator {
            Some(validator) => validator.claim_pattern(key),
            None => Ok(()),
        }
    }

    /// Adds `n` to the count `field` selects, if this writer counts.
    fn count(&self, field: impl Fn(&WriteCounter) -> &AtomicU64, n: usize) {
        if n > 0
            && let Some(counter) = &self.counter
        {
            field(counter).fetch_add(n as u64, Ordering::Relaxed);
        }
    }

    /// A writer whose writes are pending writes of transaction
    /// `transaction`, which reads at `snapshot`: it sees them, no other
    /// reader does, and nothing commits them.
    #[cfg(test)]
    pub(crate) fn pending(
        store: Arc<RowGroupStore>,
        transaction: TransactionId,
        snapshot: grafeo_common::types::EpochId,
    ) -> Self {
        let recording = Recording {
            target: Arc::clone(&store) as Arc<dyn GraphBackend>,
            recorder: Arc::new(PendingWrites {
                writer: Writer::Transaction {
                    id: transaction,
                    snapshot,
                },
            }),
        };
        Self::new(store, recording)
    }

    /// The store the writer reads.
    #[must_use]
    pub fn store(&self) -> &Arc<dyn GraphStore> {
        &self.store
    }

    /// Who the writer reads as.
    #[must_use]
    pub fn view(&self) -> ReadView {
        self.view
    }

    /// The transaction written as, if any.
    #[must_use]
    pub fn transaction_id(&self) -> Option<TransactionId> {
        self.view.transaction
    }

    /// The position after the transaction's last change, see
    /// [`ChangeRecorder::change_mark`].
    #[must_use]
    pub fn change_mark(&self) -> Option<ChangeMark> {
        self.recording.recorder.change_mark()
    }

    /// The nodes the transaction's changes after `mark` write, see
    /// [`ChangeRecorder::nodes_written_after`].
    pub fn nodes_written_after(
        &self,
        mark: ChangeMark,
        nodes: &mut Vec<NodeId>,
    ) -> Option<ChangeMark> {
        self.recording.recorder.nodes_written_after(mark, nodes)
    }

    /// The node as this writer's transaction sees it, its own writes included.
    ///
    /// # Errors
    ///
    /// Returns the error of a read the store cannot do.
    pub fn node(&self, id: NodeId) -> Result<Option<Node>, OperatorError> {
        Ok(self.store.node(id, self.view)?)
    }

    /// The edge as this writer's transaction sees it, its own writes included.
    ///
    /// # Errors
    ///
    /// Returns the error of a read the store cannot do.
    pub fn edge(&self, id: EdgeId) -> Result<Option<Edge>, OperatorError> {
        Ok(self.store.edge(id, self.view)?)
    }

    /// Whether this writer's transaction sees the node, without reading its
    /// labels and properties.
    ///
    /// # Errors
    ///
    /// Returns the error of a read the store cannot do.
    pub fn has_node(&self, id: NodeId) -> Result<bool, OperatorError> {
        Ok(self.store.is_node_visible(id, self.view)?)
    }

    /// Whether this writer's transaction sees the edge, without reading its
    /// properties.
    ///
    /// # Errors
    ///
    /// Returns the error of a read the store cannot do.
    pub fn has_edge(&self, id: EdgeId) -> Result<bool, OperatorError> {
        Ok(self.store.is_edge_visible(id, self.view)?)
    }

    /// Fails when this writer's transaction cannot see the node: one it
    /// deleted earlier, or one that does not exist. A write to it would change
    /// nothing anyone sees.
    fn require_node(&self, id: NodeId) -> Result<(), OperatorError> {
        if self.has_node(id)? {
            Ok(())
        } else {
            Err(OperatorError::Execution(format!(
                "Node {} does not exist or has been deleted in this transaction",
                id.as_u64()
            )))
        }
    }

    /// Fails when this writer's transaction cannot see the edge, like
    /// [`require_node`](Self::require_node).
    fn require_edge(&self, id: EdgeId) -> Result<(), OperatorError> {
        if self.has_edge(id)? {
            Ok(())
        } else {
            Err(OperatorError::Execution(format!(
                "Relationship {} does not exist or has been deleted in this transaction",
                id.as_u64()
            )))
        }
    }

    /// Claims what the next store change writes, for write-conflict
    /// detection, through the recording's recorder. An edge's endpoints are
    /// claimed once the edge passed its checks, right before it is written:
    /// an edge refused claims nothing, so it holds off no delete. The delete
    /// of a node also conflicts with an edge another transaction creates to
    /// it.
    fn claim(&self, claim: WriteClaim) -> Result<(), OperatorError> {
        self.recording.recorder.claim(claim)
    }

    /// Marks this writer's store changes as in progress while the guard
    /// lives (see [`WriteClaims::write_in_progress`]): a checkpoint or a
    /// copy of the store waits for them, and they wait for one. `None` for
    /// a recorder whose writes hold checkpoints off themselves.
    ///
    /// Each public write method takes it once, right before its first store
    /// change; the methods it calls never take it again (it is not
    /// reentrant), and the expressions a `derive` of
    /// [`create_node_with`](Self::create_node_with) evaluates run without it.
    fn write_in_progress(&self) -> Option<WriteInProgress<'_>> {
        self.recording.recorder.write_in_progress()
    }

    /// Applies `op` through the recording's backend and records it when it
    /// changed something; whether it did. A write the store refuses changes
    /// nothing and records nothing. Called with the write freeze held.
    fn apply_op(&self, op: DataOp) -> Result<bool, OperatorError> {
        let recording = &self.recording;
        let applied = recording
            .target
            .apply(&op, recording.recorder.writer())
            .map_err(store_refused)?;
        record_applied(recording, op, applied)
    }

    // === Nodes ===

    /// Creates a node after checking it against the schema: allowed labels,
    /// type defaults, property types, NOT NULL, UNIQUE and NODE KEY.
    ///
    /// # Errors
    ///
    /// Returns the first constraint the node would violate; nothing is written then.
    pub fn create_node(
        &self,
        labels: &[String],
        properties: Vec<(String, Value)>,
    ) -> Result<NodeId, OperatorError> {
        let properties = self.new_node_properties(labels, properties)?;
        if let Some(validator) = &self.validator {
            validator.validate_node_properties_declared(labels, &properties)?;
            self.check_node_values(validator.as_ref(), labels, &properties, None)?;
            validator.validate_node_complete(labels, &properties)?;
            validator.check_unique_node(labels, &properties, None, None)?;
        }
        let _writing = self.write_in_progress();
        self.insert_node(labels, &properties)
    }

    /// Creates a node whose remaining properties depend on the node itself
    /// (MERGE `ON CREATE SET` expressions that read it): writes `properties`,
    /// then the ones `derive` computes from the new id. The whole set is
    /// checked like [`create_node`](Self::create_node) before `derive`'s
    /// values are written.
    ///
    /// # Errors
    ///
    /// Returns the first constraint violated, or `derive`'s error.
    pub fn create_node_with(
        &self,
        labels: &[String],
        properties: Vec<(String, Value)>,
        derive: impl FnOnce(NodeId) -> Result<Vec<(String, Value)>, OperatorError>,
    ) -> Result<NodeId, OperatorError> {
        let properties = self.new_node_properties(labels, properties)?;
        if let Some(validator) = &self.validator {
            validator.validate_node_properties_declared(labels, &properties)?;
            self.check_node_values(validator.as_ref(), labels, &properties, None)?;
        }
        let id = {
            let _writing = self.write_in_progress();
            self.insert_node(labels, &properties)?
        };

        // Evaluates expressions: no write is in progress meanwhile.
        let mut derived = derive(id)?;
        refuse_too_deep(plain_values(&derived))?;
        if let Some(validator) = &self.validator {
            convert_values(&mut derived, |key, value| {
                validator.convert_node_property(labels, key, value)
            });
            validator.validate_node_properties_declared(labels, &derived)?;
            self.check_node_values(validator.as_ref(), labels, &derived, Some(id))?;
            let all = overlay(properties, &derived);
            validator.validate_node_complete(labels, &all)?;
            validator.check_unique_node(labels, &all, Some(id), None)?;
        }
        let _writing = self.write_in_progress();
        self.write_values(Entity::Node(id), &derived)?;
        Ok(id)
    }

    /// Sets properties of a node, checked against its labels' constraints.
    ///
    /// `assignments` are `(key, value)` pairs, where a `(MAP_ASSIGNMENT, map)` pair
    /// assigns every entry of the map and a null map entry removes the
    /// property. With `replace`, a map assignment also removes the
    /// properties the map leaves out (`SET n = {...}`). A null map changes
    /// nothing.
    ///
    /// # Errors
    ///
    /// Returns an error for a map assignment of a value that is neither a
    /// map nor null (invalid value type), a node the transaction deleted, a
    /// write conflict or the first constraint violated.
    pub fn set_node_properties(
        &self,
        id: NodeId,
        assignments: &[(String, Value)],
        replace: bool,
    ) -> Result<(), OperatorError> {
        refuse_non_map(assignments)?;
        refuse_too_deep(assigned_values(assignments))?;
        self.require_node(id)?;
        // A list that can change no property writes nothing, so it claims
        // nothing: a MERGE that only matches, or `SET n += {}`, does not
        // conflict with another transaction's (`SET n = {}` replaces, and
        // does).
        if changes_no_property(assignments, replace) {
            return Ok(());
        }
        self.claim(WriteClaim::Node(id))?;
        let mut assignments = Cow::Borrowed(assignments);
        if let Some(validator) = &self.validator {
            let needs_node = replace
                || assigned_values(&assignments)
                    .any(|(key, value)| validator.constrains_node_property(key, value));
            if !needs_node {
                for (key, value) in assigned_values(&assignments) {
                    validator.validate_node_property(&[], key, value)?;
                }
            } else if let Some(node) = self.node(id)? {
                let labels = node_labels(&node);
                if let Some(converted) = convert_assignments(&assignments, |key, value| {
                    validator.convert_node_property(&labels, key, value)
                }) {
                    assignments = Cow::Owned(converted);
                }
                self.check_node_set(validator.as_ref(), &node, &assignments, replace)?;
            }
        }
        let _writing = self.write_in_progress();
        self.apply_set(Entity::Node(id), &assignments, replace)?;
        Ok(())
    }

    /// Removes a property from a node, checked like setting it to null.
    /// Returns whether the node had it.
    ///
    /// # Errors
    ///
    /// Returns an error for a node the transaction deleted, a write conflict
    /// or the constraint the removal would violate (`NOT NULL`, `NODE KEY`).
    pub fn remove_node_property(&self, id: NodeId, key: &str) -> Result<bool, OperatorError> {
        self.require_node(id)?;
        self.claim(WriteClaim::Node(id))?;
        let Some(node) = self.node(id)? else {
            return Ok(false);
        };
        if node.get_property(key).is_none() {
            return Ok(false);
        }
        if let Some(validator) = &self.validator {
            self.check_node_set(
                validator.as_ref(),
                &node,
                &[(key.to_string(), Value::Null)],
                false,
            )?;
        }
        let _writing = self.write_in_progress();
        self.remove_value(Entity::Node(id), key)?;
        Ok(true)
    }

    /// Adds labels to a node, after checking the node against the
    /// constraints of the labels it gets. Returns how many were new.
    ///
    /// # Errors
    ///
    /// Returns an error for a node the transaction deleted, a write conflict
    /// or the first constraint violated.
    pub fn add_labels(&self, id: NodeId, labels: &[String]) -> Result<usize, OperatorError> {
        self.require_node(id)?;
        self.claim(WriteClaim::Node(id))?;
        let Some(node) = self.node(id)? else {
            return Ok(0);
        };
        let mut converted = Vec::new();
        if let Some(validator) = &self.validator {
            let added: Vec<String> = labels
                .iter()
                .filter(|label| !node.has_label(label))
                .cloned()
                .collect();
            if !added.is_empty() {
                let mut all_labels = node_labels(&node);
                all_labels.extend(added.iter().cloned());
                validator.validate_node_labels_allowed(&all_labels)?;
                // A value the type of a new label converts (an integer of a
                // FLOAT64 property) is checked and stored converted, as a
                // write of it is.
                let mut values = property_list(&node.properties);
                for (key, value) in &mut values {
                    if let Some(conversion) =
                        validator.convert_node_property(&all_labels, key, value)
                    {
                        *value = conversion.clone();
                        converted.push((key.clone(), conversion));
                    }
                }
                // The node does not carry the new labels yet, so their UNIQUE
                // checks cannot find the node itself.
                self.check_node_values(validator.as_ref(), &added, &values, None)?;
                validator.validate_node_complete(&added, &values)?;
                validator.check_unique_node(&added, &values, Some(id), None)?;
            }
        }
        let _writing = self.write_in_progress();
        let mut added = 0;
        for label in labels {
            let new = self.apply_op(DataOp::AddNodeLabel {
                id,
                label: ArcStr::from(label.as_str()),
            })?;
            added += usize::from(new);
        }
        self.write_values(Entity::Node(id), &converted)?;
        self.count(|c| &c.labels_added, added);
        Ok(added)
    }

    /// Removes labels from a node. Returns how many it had.
    ///
    /// Where an edge type's rule on its endpoints applies, a removal claims the node as a delete
    /// does: a new edge's claim on its endpoints conflicts only with that, and a new edge could
    /// need the label.
    ///
    /// # Errors
    ///
    /// Returns an error for a node the transaction deleted, a schema violation for a node or an
    /// edge the removal would leave breaking a rule, or a write conflict.
    pub fn remove_labels(&self, id: NodeId, labels: &[String]) -> Result<usize, OperatorError> {
        self.require_node(id)?;
        let claims_as_a_delete = match &self.validator {
            Some(validator) => self.check_labels_removed(validator.as_ref(), id, labels)?,
            None => false,
        };
        self.claim(if claims_as_a_delete {
            WriteClaim::NodeLabelsRemoved(id)
        } else {
            WriteClaim::Node(id)
        })?;
        if self.node(id)?.is_none() {
            return Ok(0);
        }
        let _writing = self.write_in_progress();
        let mut removed = 0;
        for label in labels {
            let had = self.apply_op(DataOp::RemoveNodeLabel {
                id,
                label: ArcStr::from(label.as_str()),
            })?;
            removed += usize::from(had);
        }
        self.count(|c| &c.labels_removed, removed);
        Ok(removed)
    }

    /// Deletes a node. With `detach` its edges go too; without, a node that
    /// still has edges is an error.
    ///
    /// # Errors
    ///
    /// Returns a write conflict (also with a transaction that creates an
    /// edge to the node), or an error for a node with edges and no `detach`.
    pub fn delete_node(&self, id: NodeId, detach: bool) -> Result<bool, OperatorError> {
        self.claim(WriteClaim::NodeDelete(id))?;
        if self.deleted_by_this_transaction(id)? {
            // A statement names a node once per row: the first delete did the work.
            return Ok(false);
        }
        let _writing = self.write_in_progress();
        if detach {
            // Every edge the transaction sees: a self-loop is in both lists
            // and goes once.
            for (_, edge) in self.store.edges(id, Direction::Both, &[], self.view)? {
                self.remove_edge(edge, Some(id))?;
            }
        } else {
            let degree = self.connected_edge_count(id)?;
            if degree > 0 {
                return Err(OperatorError::edges_still_exist(format!(
                    "Cannot delete node with {degree} connected edge(s). Use DETACH DELETE."
                )));
            }
        }
        let deleted = self.apply_op(DataOp::DeleteNode { id })?;
        self.count(|c| &c.nodes_deleted, usize::from(deleted));
        Ok(deleted)
    }

    /// Whether this writer's transaction deleted node `id`: its snapshot sees
    /// the node and the transaction no longer does. Without a transaction,
    /// never.
    fn deleted_by_this_transaction(&self, id: NodeId) -> Result<bool, OperatorError> {
        Ok(self.view.transaction.is_some()
            && !self.store.is_node_visible(id, self.view)?
            && self
                .store
                .is_node_visible(id, ReadView::committed(self.view.epoch))?)
    }

    /// The edges of node `id` that a delete without `DETACH` refuses: the
    /// edges this writer's transaction sees (its own new ones included), and
    /// those committed by now that it did not delete itself, so edges others
    /// created or committed after its snapshot still count. An edge the
    /// transaction deleted is one its snapshot sees that it no longer sees.
    /// Without a transaction, the edges committed by now.
    fn connected_edge_count(&self, id: NodeId) -> Result<usize, OperatorError> {
        let latest = ReadView::latest();
        let committed: FxHashSet<EdgeId> = self
            .store
            .edges(id, Direction::Both, &[], latest)?
            .into_iter()
            .map(|(_, edge)| edge)
            .collect();
        if self.view.transaction.is_none() {
            return Ok(committed.len());
        }
        let seen: FxHashSet<EdgeId> = self
            .store
            .edges(id, Direction::Both, &[], self.view)?
            .into_iter()
            .map(|(_, edge)| edge)
            .collect();
        let mut count = seen.len();
        let snapshot = ReadView::committed(self.view.epoch);
        for edge in committed.difference(&seen) {
            // Committed by now and not seen: refused unless the transaction
            // deleted it, an edge its snapshot sees.
            if !self.store.is_edge_visible(*edge, snapshot)? {
                count += 1;
            }
        }
        Ok(count)
    }

    // === Edges ===

    /// Creates an edge after checking that the transaction sees both
    /// endpoints and checking the edge against the schema: allowed type,
    /// endpoint labels, type defaults, property types and required
    /// properties. Then it claims the endpoints against a concurrent delete,
    /// so an edge refused claims nothing.
    ///
    /// # Errors
    ///
    /// Returns an error for an endpoint the transaction does not see (one it
    /// deleted, or that does not exist), the first constraint the edge would
    /// violate, or a write conflict with a transaction that deletes an
    /// endpoint; nothing is written then.
    pub fn create_edge(
        &self,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
        properties: Vec<(String, Value)>,
    ) -> Result<EdgeId, OperatorError> {
        let mut properties = self.new_edge_properties(edge_type, properties)?;
        self.require_node(src)?;
        self.require_node(dst)?;
        if let Some(validator) = &self.validator {
            self.check_new_edge(validator.as_ref(), src, dst, edge_type)?;
            convert_values(&mut properties, |key, value| {
                validator.convert_edge_property(edge_type, key, value)
            });
            validator.validate_edge_properties_declared(edge_type, &properties)?;
            for (name, value) in &properties {
                validator.validate_edge_property(edge_type, name, value)?;
            }
            validator.validate_edge_complete(edge_type, &properties)?;
        }
        self.claim(WriteClaim::Endpoints(src, dst))?;
        let _writing = self.write_in_progress();
        self.insert_edge(src, dst, edge_type, &properties)
    }

    /// Creates an edge whose remaining properties depend on the edge itself
    /// (MERGE `ON CREATE SET` expressions that read it), like
    /// [`create_node_with`](Self::create_node_with); the endpoints are
    /// checked and claimed as [`create_edge`](Self::create_edge) does.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`create_edge`](Self::create_edge), or
    /// `derive`'s error.
    pub fn create_edge_with(
        &self,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
        properties: Vec<(String, Value)>,
        derive: impl FnOnce(EdgeId) -> Result<Vec<(String, Value)>, OperatorError>,
    ) -> Result<EdgeId, OperatorError> {
        let mut properties = self.new_edge_properties(edge_type, properties)?;
        self.require_node(src)?;
        self.require_node(dst)?;
        if let Some(validator) = &self.validator {
            self.check_new_edge(validator.as_ref(), src, dst, edge_type)?;
            convert_values(&mut properties, |key, value| {
                validator.convert_edge_property(edge_type, key, value)
            });
            validator.validate_edge_properties_declared(edge_type, &properties)?;
            for (name, value) in &properties {
                validator.validate_edge_property(edge_type, name, value)?;
            }
        }
        self.claim(WriteClaim::Endpoints(src, dst))?;
        let id = {
            let _writing = self.write_in_progress();
            self.insert_edge(src, dst, edge_type, &properties)?
        };

        // Evaluates expressions: no write is in progress meanwhile.
        let mut derived = derive(id)?;
        refuse_too_deep(plain_values(&derived))?;
        if let Some(validator) = &self.validator {
            convert_values(&mut derived, |key, value| {
                validator.convert_edge_property(edge_type, key, value)
            });
            validator.validate_edge_properties_declared(edge_type, &derived)?;
            for (name, value) in &derived {
                validator.validate_edge_property(edge_type, name, value)?;
            }
            validator.validate_edge_complete(edge_type, &overlay(properties, &derived))?;
        }
        let _writing = self.write_in_progress();
        self.write_values(Entity::Edge(id), &derived)?;
        Ok(id)
    }

    /// Sets properties of an edge, checked against its type; `assignments`
    /// and `replace` work as in [`set_node_properties`](Self::set_node_properties).
    ///
    /// # Errors
    ///
    /// Returns an error for an edge the transaction deleted, a write conflict
    /// or the first constraint violated.
    pub fn set_edge_properties(
        &self,
        id: EdgeId,
        assignments: &[(String, Value)],
        replace: bool,
    ) -> Result<(), OperatorError> {
        refuse_non_map(assignments)?;
        refuse_too_deep(assigned_values(assignments))?;
        self.require_edge(id)?;
        // As for a node: a list that can change no property claims nothing.
        if changes_no_property(assignments, replace) {
            return Ok(());
        }
        self.claim(WriteClaim::Edge(id))?;
        let mut assignments = Cow::Borrowed(assignments);
        if let Some(validator) = &self.validator
            && let Some(edge) = self.edge(id)?
        {
            let edge_type = edge.edge_type.as_str();
            if let Some(converted) = convert_assignments(&assignments, |key, value| {
                validator.convert_edge_property(edge_type, key, value)
            }) {
                assignments = Cow::Owned(converted);
            }
            let existing = property_list(&edge.properties);
            let changes = expand_assignments(&existing, &assignments, replace);
            validator.validate_edge_properties_declared(edge_type, &changes)?;
            for (name, value) in changes {
                validator.validate_edge_property(edge_type, &name, &value)?;
            }
        }
        let _writing = self.write_in_progress();
        self.apply_set(Entity::Edge(id), &assignments, replace)?;
        Ok(())
    }

    /// Removes a property from an edge, checked like setting it to null.
    /// Returns whether the edge had it.
    ///
    /// # Errors
    ///
    /// Returns an error for an edge the transaction deleted, a write conflict
    /// or the constraint the removal would violate.
    pub fn remove_edge_property(&self, id: EdgeId, key: &str) -> Result<bool, OperatorError> {
        self.require_edge(id)?;
        self.claim(WriteClaim::Edge(id))?;
        let Some(edge) = self.edge(id)? else {
            return Ok(false);
        };
        if edge.get_property(key).is_none() {
            return Ok(false);
        }
        if let Some(validator) = &self.validator {
            validator.validate_edge_property(edge.edge_type.as_str(), key, &Value::Null)?;
        }
        let _writing = self.write_in_progress();
        self.remove_value(Entity::Edge(id), key)?;
        Ok(true)
    }

    /// Deletes an edge.
    ///
    /// # Errors
    ///
    /// Returns a write conflict.
    pub fn delete_edge(&self, id: EdgeId) -> Result<bool, OperatorError> {
        let _writing = self.write_in_progress();
        self.remove_edge(id, None)
    }

    // === Bulk creates ===

    /// Creates one node with `labels` per property list of `rows`, in
    /// order, each checked as [`create_node`](Self::create_node) checks it:
    /// a row sees the rows before it (a `UNIQUE` value repeated within the
    /// rows is refused). Returns the ids in row order.
    ///
    /// With a recording whose recorder takes bulk writes
    /// ([`ChangeRecorder::bulk`]) the rows are one bulk write: their ids are
    /// one range reserved from the store and recorded as one entry before
    /// the first row is applied, which the commit stamps and a rollback
    /// undoes as a range; the rows are checked one by one and applied in
    /// chunks of up to [`CHUNK_ROWS`] ([`GraphBackend::apply_chunk`]), after
    /// a check of the query's deadline each, without before-images, and kept
    /// for the commit only when the recorder asks for the rows. Rows of a
    /// label with a uniqueness constraint apply one at a time, so each is
    /// checked against those before it. Any other writer creates row by row.
    ///
    /// # Errors
    ///
    /// Returns the first row's error. The chunks before it stay written, and
    /// so do their records (the range, or one entry per row): the
    /// transaction's rollback, or the statement's, takes them back.
    pub fn create_nodes(
        &self,
        labels: &[String],
        rows: Vec<Vec<(String, Value)>>,
    ) -> Result<Vec<NodeId>, OperatorError> {
        let Some((recording, target, keep)) = self.bulk() else {
            return rows
                .into_iter()
                .map(|properties| self.create_node(labels, properties))
                .collect();
        };
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let ids = target
            .reserve_node_ids(row_count(rows.len())?)
            .map_err(store_refused)?;
        recording.recorder.record_bulk(Table::Nodes, ids.clone())?;
        let writer = recording.recorder.writer();
        let distinct = distinct_labels(labels);
        let mut kept = (keep == BulkRows::Keep).then(|| Vec::with_capacity(rows.len()));
        let mut created = Vec::with_capacity(rows.len());
        let mut chunk = Vec::with_capacity(rows.len().min(CHUNK_ROWS));
        // A row checked against the rows before it needs them written first.
        let row_by_row = self
            .validator
            .as_ref()
            .is_some_and(|validator| validator.checks_unique_nodes(labels));
        for (properties, raw) in rows.into_iter().zip(ids) {
            let properties = self.new_node_properties(labels, properties)?;
            if let Some(validator) = &self.validator {
                validator.validate_node_properties_declared(labels, &properties)?;
                self.check_node_values(validator.as_ref(), labels, &properties, None)?;
                validator.validate_node_complete(labels, &properties)?;
                validator.check_unique_node(labels, &properties, None, None)?;
            }
            let id = NodeId::new(raw);
            chunk.push(DataOp::CreateNode {
                id,
                labels: distinct.clone(),
                properties: present_values(&properties),
            });
            created.push(id);
            if row_by_row || chunk.len() == CHUNK_ROWS {
                self.apply_bulk_chunk(target, writer, &mut chunk, &mut kept)?;
            }
        }
        self.apply_bulk_chunk(target, writer, &mut chunk, &mut kept)?;
        if let Some(rows) = kept {
            recording.recorder.record_bulk_rows(rows)?;
        }
        Ok(created)
    }

    /// Creates the edges of `edges`, in order, each checked as
    /// [`create_edge`](Self::create_edge) checks it. Returns the ids in
    /// order.
    ///
    /// With a recording whose recorder takes bulk writes, the edges are one
    /// bulk write, as [`create_nodes`](Self::create_nodes) describes. Each
    /// endpoint is checked and claimed once per call, before the first edge
    /// that names it is written; the new edges are not claimed: their ids
    /// are the call's reserved range, which no other transaction can name,
    /// and a concurrent delete of an endpoint meets the endpoint's claim.
    ///
    /// # Errors
    ///
    /// Returns the first edge's error, as
    /// [`create_nodes`](Self::create_nodes) does.
    pub fn create_edges(&self, edges: Vec<NewEdge>) -> Result<Vec<EdgeId>, OperatorError> {
        let Some((recording, target, keep)) = self.bulk() else {
            return edges
                .into_iter()
                .map(|edge| self.create_edge(edge.src, edge.dst, &edge.edge_type, edge.properties))
                .collect();
        };
        if edges.is_empty() {
            return Ok(Vec::new());
        }
        let ids = target
            .reserve_edge_ids(row_count(edges.len())?)
            .map_err(store_refused)?;
        recording.recorder.record_bulk(Table::Edges, ids.clone())?;
        let writer = recording.recorder.writer();
        let mut kept = (keep == BulkRows::Keep).then(|| Vec::with_capacity(edges.len()));
        let mut created = Vec::with_capacity(edges.len());
        // The endpoints seen and claimed: the transaction's view of them
        // holds for the call, which deletes nothing.
        let mut endpoints: FxHashSet<NodeId> = FxHashSet::default();
        let mut edge_type: Option<ArcStr> = None;
        let mut chunk = Vec::with_capacity(edges.len().min(CHUNK_ROWS));
        for (edge, raw) in edges.into_iter().zip(ids) {
            let NewEdge {
                src,
                dst,
                edge_type: name,
                properties,
            } = edge;
            let mut properties = self.new_edge_properties(&name, properties)?;
            let new_src = !endpoints.contains(&src);
            let new_dst = !endpoints.contains(&dst);
            // A batch names its endpoints by id: one this transaction does
            // not see is "not found", as a single create through the direct
            // API reports it.
            for (new, endpoint) in [(new_src, src), (new_dst, dst)] {
                if new && !self.has_node(endpoint)? {
                    return Err(OperatorError::from(
                        grafeo_common::utils::error::Error::NodeNotFound(endpoint),
                    ));
                }
            }
            if let Some(validator) = &self.validator {
                self.check_new_edge(validator.as_ref(), src, dst, &name)?;
                convert_values(&mut properties, |key, value| {
                    validator.convert_edge_property(&name, key, value)
                });
                validator.validate_edge_properties_declared(&name, &properties)?;
                for (key, value) in &properties {
                    validator.validate_edge_property(&name, key, value)?;
                }
                validator.validate_edge_complete(&name, &properties)?;
            }
            if new_src || new_dst {
                self.claim(WriteClaim::Endpoints(src, dst))?;
                endpoints.insert(src);
                endpoints.insert(dst);
            }
            // One name per type, not one per edge.
            let edge_type = match &edge_type {
                Some(shared) if shared.as_str() == name => shared.clone(),
                _ => edge_type.insert(ArcStr::from(name.as_str())).clone(),
            };
            let id = EdgeId::new(raw);
            chunk.push(DataOp::CreateEdge {
                id,
                src,
                dst,
                edge_type,
                properties: present_values(&properties),
            });
            created.push(id);
            if chunk.len() == CHUNK_ROWS {
                self.apply_bulk_chunk(target, writer, &mut chunk, &mut kept)?;
            }
        }
        self.apply_bulk_chunk(target, writer, &mut chunk, &mut kept)?;
        if let Some(rows) = kept {
            recording.recorder.record_bulk_rows(rows)?;
        }
        Ok(created)
    }

    /// Applies `chunk`, a bulk create's next rows (at most [`CHUNK_ROWS`]),
    /// after a check of the query's deadline, as one write in progress (see
    /// [`WriteClaims::write_in_progress`]: a checkpoint waits for at most one
    /// chunk); counts its rows and moves them to `kept`, when the recorder
    /// keeps them, leaving `chunk` empty, after the recorder reserved their
    /// memory. On `Err` the rows of the chunk are not counted; the bulk
    /// range's rollback takes back what the store wrote.
    fn apply_bulk_chunk(
        &self,
        target: &Arc<dyn GraphBackend>,
        writer: Writer,
        chunk: &mut Vec<DataOp>,
        kept: &mut Option<Vec<DataOp>>,
    ) -> Result<(), OperatorError> {
        if chunk.is_empty() {
            return Ok(());
        }
        crate::execution::deadline::check()?;
        if kept.is_some() {
            self.recording.recorder.reserve_bulk_rows(chunk)?;
        }
        let writing = self.write_in_progress();
        target.apply_chunk(chunk, writer).map_err(store_refused)?;
        drop(writing);
        for op in chunk.iter() {
            match op {
                DataOp::CreateNode { labels, .. } => {
                    self.count(|c| &c.nodes_created, 1);
                    self.count(|c| &c.labels_added, labels.len());
                }
                _ => self.count(|c| &c.edges_created, 1),
            }
            self.count(|c| &c.properties_set, op_values(op));
        }
        match kept {
            Some(kept) => kept.append(chunk),
            None => chunk.clear(),
        }
        after_data_write()
    }

    /// The recording, backend and row handling of a bulk write: `Some` when
    /// the writer records into a recorder that takes bulk writes.
    fn bulk(&self) -> Option<(&Recording, &Arc<dyn GraphBackend>, BulkRows)> {
        let recording = &self.recording;
        let keep = recording.recorder.bulk()?;
        Some((recording, &recording.target, keep))
    }

    /// [`delete_edge`](Self::delete_edge), for a caller whose write is
    /// already in progress.
    /// Deletes edge `id`; `deleted_with` names the node whose detach delete
    /// removes it, which its recorded before-image carries for change data
    /// capture.
    fn remove_edge(&self, id: EdgeId, deleted_with: Option<NodeId>) -> Result<bool, OperatorError> {
        self.claim(WriteClaim::EdgeDelete(id))?;
        let recording = &self.recording;
        let op = DataOp::DeleteEdge { id };
        let mut applied = recording
            .target
            .apply(&op, recording.recorder.writer())
            .map_err(store_refused)?;
        if let (
            Some(node),
            Applied::Changed {
                before: Before::Edge(image),
                ..
            },
        ) = (deleted_with, &mut applied)
        {
            image.deleted_with = Some(node);
        }
        let deleted = record_applied(recording, op, applied)?;
        self.count(|c| &c.edges_deleted, usize::from(deleted));
        Ok(deleted)
    }

    // === Checks ===

    /// The properties a new node with `labels` gets: `properties` with the
    /// validator's type defaults added and each value converted to the type
    /// the schema declares for it, once the labels are allowed. No value may
    /// nest too deep, a default included: a custom validator's default is
    /// written like any other value.
    fn new_node_properties(
        &self,
        labels: &[String],
        mut properties: Vec<(String, Value)>,
    ) -> Result<Vec<(String, Value)>, OperatorError> {
        if let Some(validator) = &self.validator {
            validator.validate_node_labels_allowed(labels)?;
            validator.inject_defaults(labels, &mut properties);
            convert_values(&mut properties, |key, value| {
                validator.convert_node_property(labels, key, value)
            });
        }
        refuse_too_deep(plain_values(&properties))?;
        Ok(properties)
    }

    /// The properties a new edge of `edge_type` gets: `properties` with the
    /// validator's type defaults added. No value may nest too deep, a
    /// default included, as for a node.
    fn new_edge_properties(
        &self,
        edge_type: &str,
        mut properties: Vec<(String, Value)>,
    ) -> Result<Vec<(String, Value)>, OperatorError> {
        if let Some(validator) = &self.validator {
            validator.inject_edge_defaults(edge_type, &mut properties);
        }
        refuse_too_deep(plain_values(&properties))?;
        Ok(properties)
    }

    /// Checks property values for a node with `labels`: types, NOT NULL and
    /// single-property UNIQUE. `own` is the node when it exists already: a
    /// value it has cannot make it a duplicate.
    fn check_node_values(
        &self,
        validator: &dyn ConstraintValidator,
        labels: &[String],
        values: &[(String, Value)],
        own: Option<NodeId>,
    ) -> Result<(), OperatorError> {
        for (name, value) in values {
            validator.validate_node_property(labels, name, value)?;
            let unchanged = match own {
                Some(id) => self.store.node_property(id, name, self.view)?.as_ref() == Some(value),
                None => false,
            };
            if !unchanged {
                validator.check_unique_node_property(labels, name, value, own)?;
            }
        }
        Ok(())
    }

    /// Checks a SET on `node` against the constraints of its own labels. The
    /// constraints on several properties see the node's properties after it.
    fn check_node_set(
        &self,
        validator: &dyn ConstraintValidator,
        node: &Node,
        assignments: &[(String, Value)],
        replace: bool,
    ) -> Result<(), OperatorError> {
        let labels = node_labels(node);
        let existing = property_list(&node.properties);
        let changes = expand_assignments(&existing, assignments, replace);
        validator.validate_node_properties_declared(&labels, &changes)?;
        self.check_node_values(validator, &labels, &changes, Some(node.id))?;
        validator.check_unique_node(
            &labels,
            &overlay(existing, &changes),
            Some(node.id),
            Some(node),
        )
    }

    /// Checks an edge's type and endpoint labels.
    /// Checks what node `id` is left with once `labels` go, as a create would check it: no label,
    /// a property no remaining label declares, or an edge whose endpoint no longer fits. Whether
    /// a removal happens and an edge type's rule on its endpoints applies. A label it does not
    /// have changes nothing, so it checks nothing.
    fn check_labels_removed(
        &self,
        validator: &dyn ConstraintValidator,
        id: NodeId,
        labels: &[String],
    ) -> Result<bool, OperatorError> {
        let Some(node) = self.node(id)? else {
            return Ok(false);
        };
        let held = node_labels(&node);
        if !labels.iter().any(|label| held.contains(label)) {
            return Ok(false);
        }
        let remaining: Vec<String> = held
            .into_iter()
            .filter(|label| !labels.contains(label))
            .collect();
        if remaining.is_empty() {
            validator.validate_node_labels_allowed(&remaining)?;
        }
        validator
            .validate_node_properties_declared(&remaining, &property_list(&node.properties))?;
        if !validator.constrains_some_edge_endpoints() {
            return Ok(false);
        }
        for (direction, is_source) in [(Direction::Outgoing, true), (Direction::Incoming, false)] {
            for (other, edge) in self.store.edges(id, direction, &[], self.view)? {
                let Some(edge_type) = self.store.edge_type(edge, self.view)? else {
                    continue;
                };
                if !validator.constrains_edge_endpoints(&edge_type) {
                    continue;
                }
                let others = if other == id {
                    remaining.clone()
                } else {
                    self.node(other)?.map_or_default(|node| node_labels(&node))
                };
                let (source, target) = if is_source {
                    (&remaining, &others)
                } else {
                    (&others, &remaining)
                };
                validator.validate_edge_endpoints(&edge_type, source, target)?;
            }
        }
        Ok(true)
    }

    fn check_new_edge(
        &self,
        validator: &dyn ConstraintValidator,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
    ) -> Result<(), OperatorError> {
        validator.validate_edge_type_allowed(edge_type)?;
        if !validator.constrains_edge_endpoints(edge_type) {
            return Ok(());
        }
        let labels_of = |id| -> Result<Vec<String>, OperatorError> {
            Ok(self.node(id)?.map_or_default(|node| node_labels(&node)))
        };
        validator.validate_edge_endpoints(edge_type, &labels_of(src)?, &labels_of(dst)?)
    }

    // === Store writes ===

    /// Creates a node through the recording's backend as one change, with
    /// its labels and every value of `properties` that is not null (checked
    /// already), at an id reserved from the backend. It claims nothing: no
    /// other transaction knows the new id before this one commits.
    fn insert_node(
        &self,
        labels: &[String],
        properties: &[(String, Value)],
    ) -> Result<NodeId, OperatorError> {
        let recording = &self.recording;
        let labels = distinct_labels(labels);
        let values = present_values(properties);
        let (label_count, value_count) = (labels.len(), values.len());
        let target = &recording.target;
        let id = NodeId::new(target.reserve_node_ids(1).map_err(store_refused)?.start);
        let op = DataOp::CreateNode {
            id,
            labels,
            properties: values,
        };
        let applied = target
            .apply(&op, recording.recorder.writer())
            .map_err(store_refused)?;
        if !record_applied(recording, op, applied)? {
            return Err(OperatorError::Internal(format!(
                "the store created no node {}",
                id.as_u64()
            )));
        }
        self.count(|c| &c.nodes_created, 1);
        self.count(|c| &c.labels_added, label_count);
        self.count(|c| &c.properties_set, value_count);
        Ok(id)
    }

    /// Creates an edge (checked already, its endpoints claimed) through the
    /// recording's backend as one change, with every value of `properties`
    /// that is not null: at an id reserved from the backend and claimed
    /// before the store changes (a concurrent `DETACH DELETE` of an endpoint
    /// lists the edge).
    fn insert_edge(
        &self,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
        properties: &[(String, Value)],
    ) -> Result<EdgeId, OperatorError> {
        let recording = &self.recording;
        let values = present_values(properties);
        let value_count = values.len();
        let target = &recording.target;
        let id = EdgeId::new(target.reserve_edge_ids(1).map_err(store_refused)?.start);
        self.claim(WriteClaim::Edge(id))?;
        let op = DataOp::CreateEdge {
            id,
            src,
            dst,
            edge_type: ArcStr::from(edge_type),
            properties: values,
        };
        let applied = target
            .apply(&op, recording.recorder.writer())
            .map_err(store_refused)?;
        if !record_applied(recording, op, applied)? {
            return Err(OperatorError::Internal(format!(
                "the store created no edge {}",
                id.as_u64()
            )));
        }
        self.count(|c| &c.edges_created, 1);
        self.count(|c| &c.properties_set, value_count);
        Ok(id)
    }

    fn write_values(
        &self,
        entity: Entity,
        values: &[(String, Value)],
    ) -> Result<(), OperatorError> {
        for (name, value) in values {
            self.write_value(entity, name, value.clone())?;
        }
        Ok(())
    }

    /// Writes a property value; a null removes the property, since a property
    /// with a null value does not exist.
    fn write_value(&self, entity: Entity, key: &str, value: Value) -> Result<(), OperatorError> {
        if value.is_null() {
            return self.remove_value(entity, key);
        }
        let key = PropertyKey::new(key);
        let op = match entity {
            Entity::Node(id) => DataOp::SetNodeProperty { id, key, value },
            Entity::Edge(id) => DataOp::SetEdgeProperty { id, key, value },
        };
        let changed = self.apply_op(op)?;
        self.count(|c| &c.properties_set, usize::from(changed));
        Ok(())
    }

    fn remove_value(&self, entity: Entity, key: &str) -> Result<(), OperatorError> {
        let key = PropertyKey::new(key);
        let op = match entity {
            Entity::Node(id) => DataOp::RemoveNodeProperty { id, key },
            Entity::Edge(id) => DataOp::RemoveEdgeProperty { id, key },
        };
        let removed = self.apply_op(op)?;
        self.count(|c| &c.properties_set, usize::from(removed));
        Ok(())
    }

    fn existing_keys(&self, entity: Entity) -> Result<Vec<String>, OperatorError> {
        let properties = match entity {
            Entity::Node(id) => self.node(id)?.map(|node| node.properties),
            Entity::Edge(id) => self.edge(id)?.map(|edge| edge.properties),
        };
        Ok(properties.map_or_default(|properties| {
            properties
                .iter()
                .map(|(key, _)| key.as_str().to_string())
                .collect()
        }))
    }

    /// Applies a SET: plain assignments write their value, map entries write
    /// theirs or remove the property for a null, and `replace` first removes
    /// every property.
    fn apply_set(
        &self,
        entity: Entity,
        assignments: &[(String, Value)],
        replace: bool,
    ) -> Result<(), OperatorError> {
        for (name, value) in assignments {
            if name != MAP_ASSIGNMENT {
                self.write_value(entity, name, value.clone())?;
                continue;
            }
            let Value::Map(map) = value else {
                continue;
            };
            if replace {
                for key in self.existing_keys(entity)? {
                    self.remove_value(entity, &key)?;
                }
            }
            for (key, entry) in map.iter() {
                if entry.is_null() {
                    self.remove_value(entity, key.as_str())?;
                } else {
                    self.write_value(entity, key.as_str(), entry.clone())?;
                }
            }
        }
        Ok(())
    }
}

/// Whether a property set of `assignments` can change no property: every
/// assignment is a map assignment of null (`SET n = null`, `SET n += null`,
/// which write nothing) or, without `replace`, merges an empty map
/// (`SET n += {}`). A named property, a map with entries and a replace with
/// a map can; a value that is neither a map nor null was refused before.
fn changes_no_property(assignments: &[(String, Value)], replace: bool) -> bool {
    // A replace without assignments keeps the conservative answer it had.
    (!replace || !assignments.is_empty())
        && assignments.iter().all(|(name, value)| {
            name == MAP_ASSIGNMENT
                && match value {
                    Value::Null => true,
                    Value::Map(map) => !replace && map.is_empty(),
                    _ => false,
                }
        })
}

/// Records in `recording` what the store reported it applied for `op`;
/// whether the write changed something. A write that changed nothing
/// records nothing.
fn record_applied(
    recording: &Recording,
    op: DataOp,
    applied: Applied,
) -> Result<bool, OperatorError> {
    let changed = match applied {
        Applied::Changed { before, version } => {
            recording.recorder.record(op, before, version)?;
            true
        }
        Applied::Unchanged => false,
        // Committed at once without a before-image (an immediate write whose
        // entries nothing reads): nothing to record, only that it changed.
        Applied::Committed => {
            recording.recorder.committed();
            true
        }
    };
    if changed {
        after_data_write()?;
    }
    Ok(changed)
}

/// Runs the hook a test armed for after a data write.
fn after_data_write() -> Result<(), OperatorError> {
    grafeo_common::testing::commit_hook::run_after_data_write()
        .map_err(|_| OperatorError::Execution("injected data-write failure".to_string()))
}

/// The statement error of a write the graph's backend refused: a node
/// delete while the node has edges is the constraint a user sees, anything
/// else (a spilled value that cannot be read, a store limit) an execution
/// error.
fn store_refused(error: ApplyError) -> OperatorError {
    match error {
        ApplyError::HasEdges(id) => OperatorError::edges_still_exist(format!(
            "Cannot delete node {} with connected edge(s). Use DETACH DELETE.",
            id.as_u64()
        )),
        // The memory limit refused, before any change: `GRAFEO-S001`.
        ApplyError::Limit(refusal) => {
            OperatorError::Wrapped(Box::new(grafeo_common::utils::error::Error::from(*refusal)))
        }
        // A part the write needs could not be read from the file: its error.
        ApplyError::Load(failure) => OperatorError::Wrapped(Box::new(failure.into_error())),
        other => OperatorError::Execution(other.to_string()),
    }
}

/// The recorder of [`GraphWriter::pending`]: each write is a pending write
/// of one transaction, which no change set records, so nothing commits it.
#[cfg(test)]
struct PendingWrites {
    writer: Writer,
}

#[cfg(test)]
impl WriteClaims for PendingWrites {
    fn claim(&self, _claim: WriteClaim) -> Result<(), OperatorError> {
        Ok(())
    }

    fn write_in_progress(&self) -> Option<WriteInProgress<'_>> {
        None
    }
}

#[cfg(test)]
impl ChangeRecorder for PendingWrites {
    fn writer(&self) -> Writer {
        self.writer
    }

    fn record(
        &self,
        _op: DataOp,
        _before: Before,
        _version: PendingVersion,
    ) -> Result<(), OperatorError> {
        Ok(())
    }
}

/// The recorder of [`Recording::plan_only`]: it refuses every claim and every record, so a write
/// through it fails before it changes anything (each write claims first).
struct PlanOnlyWrites {
    epoch: EpochId,
}

/// The refusal of a write through a plan that was only built.
fn plan_only_refusal() -> OperatorError {
    OperatorError::Execution(
        "a plan built to be explained is never run: it writes nothing".to_string(),
    )
}

impl WriteClaims for PlanOnlyWrites {
    fn claim(&self, _claim: WriteClaim) -> Result<(), OperatorError> {
        Err(plan_only_refusal())
    }

    fn write_in_progress(&self) -> Option<WriteInProgress<'_>> {
        None
    }
}

impl ChangeRecorder for PlanOnlyWrites {
    fn writer(&self) -> Writer {
        Writer::Immediate {
            epoch: self.epoch,
            before_images: false,
        }
    }

    fn record(
        &self,
        _op: DataOp,
        _before: Before,
        _version: PendingVersion,
    ) -> Result<(), OperatorError> {
        Err(plan_only_refusal())
    }
}

impl Recording {
    /// The recording of a plan that is built and never run (`EXPLAIN` outside a transaction):
    /// writers can be made for its write operators, and every write through it is refused
    /// before it changes anything. It reads at `epoch`.
    #[must_use]
    pub fn plan_only(target: Arc<dyn GraphBackend>, epoch: EpochId) -> Self {
        Self {
            target,
            recorder: Arc::new(PlanOnlyWrites { epoch }),
        }
    }
}

/// The recorder of [`GraphWriter::immediate`]: each write commits at once
/// at the store's next epoch, claims nothing and keeps nothing.
struct ImmediateWrites {
    store: Arc<RowGroupStore>,
}

impl WriteClaims for ImmediateWrites {
    fn claim(&self, _claim: WriteClaim) -> Result<(), OperatorError> {
        Ok(())
    }

    fn write_in_progress(&self) -> Option<WriteInProgress<'_>> {
        None
    }
}

impl ChangeRecorder for ImmediateWrites {
    fn writer(&self) -> Writer {
        Writer::Immediate {
            epoch: self.store.current_epoch().next(),
            before_images: false,
        }
    }

    fn record(
        &self,
        _op: DataOp,
        _before: Before,
        _version: PendingVersion,
    ) -> Result<(), OperatorError> {
        Ok(())
    }
}

/// The labels of a new node, each once, in the order given: `(:A:A)` gives
/// the node one label.
fn distinct_labels(labels: &[String]) -> Labels {
    let mut distinct = Labels::new();
    for label in labels {
        if !distinct.iter().any(|seen| seen.as_str() == label) {
            distinct.push(ArcStr::from(label.as_str()));
        }
    }
    distinct
}

/// The values of a new entity's properties, in the order given: a null is
/// no property.
fn present_values(properties: &[(String, Value)]) -> Properties {
    properties
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| (PropertyKey::new(key.as_str()), value.clone()))
        .collect()
}

/// The node's labels as strings.
fn node_labels(node: &Node) -> Vec<String> {
    node.labels
        .iter()
        .map(|label| label.as_str().to_string())
        .collect()
}

/// A property map as `(key, value)` pairs.
fn property_list(properties: &PropertyMap) -> Vec<(String, Value)> {
    properties
        .iter()
        .map(|(key, value)| (key.as_str().to_string(), value.clone()))
        .collect()
}

/// Refuses a map assignment of a value that is neither a map nor null
/// (`SET n += 5`), before anything is claimed: invalid value type (22G12).
fn refuse_non_map(assignments: &[(String, Value)]) -> Result<(), OperatorError> {
    match assignments.iter().find(|(name, value)| {
        name == MAP_ASSIGNMENT && !matches!(value, Value::Map(_) | Value::Null)
    }) {
        // The type alone says what is wrong; the value may be long.
        Some((_, value)) => Err(OperatorError::wrong_kind(format!(
            "SET of all properties takes a map or null, not a value of type {}",
            value.type_name()
        ))),
        None => Ok(()),
    }
}

/// Refuses a property value nested deeper than a database can store
/// ([`MAX_PROPERTY_VALUE_DEPTH`] lists, maps and paths), before anything is
/// written, so a checkpoint never meets one. A limit on input, reported as
/// the property size limit is: a constraint violation (an invalid value).
fn refuse_too_deep<'v>(
    mut values: impl Iterator<Item = (&'v str, &'v Value)>,
) -> Result<(), OperatorError> {
    match values.find(|(_, value)| nests_too_deep(value)) {
        Some((key, _)) => Err(OperatorError::limit_violation(format!(
            "property {key:?}: the value nests lists, maps and paths more than \
             {MAX_PROPERTY_VALUE_DEPTH} levels deep, deeper than a database can store"
        ))),
        None => Ok(()),
    }
}

/// The `(key, value)` pairs of a property list, as written.
fn plain_values(properties: &[(String, Value)]) -> impl Iterator<Item = (&str, &Value)> {
    properties.iter().map(|(key, value)| (key.as_str(), value))
}

/// Replaces each value of a property list that `convert` converts to the
/// type the schema declares for its key (see
/// [`ConstraintValidator::convert_node_property`]).
fn convert_values(
    properties: &mut [(String, Value)],
    convert: impl Fn(&str, &Value) -> Option<Value>,
) {
    for (key, value) in properties {
        if let Some(converted) = convert(key, value) {
            *value = converted;
        }
    }
}

/// The assignments of a SET with each value that `convert` converts
/// replaced, also the entries of a map assignment. `None` when no value
/// converts.
fn convert_assignments(
    assignments: &[(String, Value)],
    convert: impl Fn(&str, &Value) -> Option<Value>,
) -> Option<Vec<(String, Value)>> {
    let convert_one = |name: &str, value: &Value| -> Option<Value> {
        match value {
            Value::Map(map) if name == MAP_ASSIGNMENT => {
                let mut converted_any = false;
                let entries = map
                    .iter()
                    .map(|(key, entry)| {
                        let converted = convert(key.as_str(), entry);
                        converted_any |= converted.is_some();
                        (key.clone(), converted.unwrap_or_else(|| entry.clone()))
                    })
                    .collect();
                converted_any.then(|| Value::Map(Arc::new(map_of_entries(entries))))
            }
            _ if name == MAP_ASSIGNMENT => None,
            _ => convert(name, value),
        }
    };
    let converted: Vec<Option<Value>> = assignments
        .iter()
        .map(|(name, value)| convert_one(name, value))
        .collect();
    if converted.iter().all(Option::is_none) {
        return None;
    }
    Some(
        assignments
            .iter()
            .zip(converted)
            .map(|((name, value), converted)| {
                (name.clone(), converted.unwrap_or_else(|| value.clone()))
            })
            .collect(),
    )
}

/// The `(key, value)` pairs a SET writes: the entries of a map assignment,
/// and every other assignment itself.
fn assigned_values(assignments: &[(String, Value)]) -> impl Iterator<Item = (&str, &Value)> {
    assignments.iter().flat_map(|(name, value)| {
        let single = (name != MAP_ASSIGNMENT).then_some((name.as_str(), value));
        let entries = match value {
            Value::Map(map) if name == MAP_ASSIGNMENT => Some(map),
            _ => None,
        };
        single.into_iter().chain(
            entries
                .into_iter()
                .flat_map(|map| map.iter().map(|(key, value)| (key.as_str(), value))),
        )
    })
}

/// The property changes a SET makes: map assignments count as one change
/// per entry, and with `replace` the existing properties the map leaves out
/// become null.
fn expand_assignments(
    existing: &[(String, Value)],
    assignments: &[(String, Value)],
    replace: bool,
) -> Vec<(String, Value)> {
    let mut changes: Vec<(String, Value)> = Vec::new();
    let mut replaces_all = false;
    for (name, value) in assignments {
        match (name.as_str(), value) {
            (MAP_ASSIGNMENT, Value::Map(map)) => {
                replaces_all |= replace;
                changes.extend(
                    map.iter()
                        .map(|(key, value)| (key.as_str().to_string(), value.clone())),
                );
            }
            (MAP_ASSIGNMENT, _) => {}
            _ => changes.push((name.clone(), value.clone())),
        }
    }
    if replaces_all {
        for (key, _) in existing {
            if !changes.iter().any(|(name, _)| name == key) {
                changes.push((key.clone(), Value::Null));
            }
        }
    }
    changes
}

/// `base` with `changes` applied on top (a change replaces the same key).
fn overlay(mut base: Vec<(String, Value)>, changes: &[(String, Value)]) -> Vec<(String, Value)> {
    for (name, value) in changes {
        base.retain(|(key, _)| key != name);
        base.push((name.clone(), value.clone()));
    }
    base
}

#[cfg(test)]
mod tests {
    use grafeo_common::types::ReadView;
    use std::sync::Arc;
    use std::time::Duration;

    use grafeo_common::storage::value_codec::MAX_PROPERTY_VALUE_DEPTH;
    use grafeo_common::types::{EdgeId, NodeId, PropertyKey, Value};

    use super::{GraphWriter, OperatorError};
    use crate::graph::GraphStore as _;
    use crate::graph::rowgroup::RowGroupStore;

    /// A string inside `depth` lists.
    pub(super) fn nested(depth: usize) -> Value {
        let mut value = Value::from("Prague");
        for _ in 0..depth {
            value = Value::List(Arc::from(vec![value]));
        }
        value
    }

    fn writer() -> (Arc<RowGroupStore>, GraphWriter) {
        let store = Arc::new(RowGroupStore::new());
        (Arc::clone(&store), GraphWriter::immediate(store))
    }

    pub(super) fn labels(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_string()).collect()
    }

    pub(super) fn pairs(key: &str, value: &Value) -> Vec<(String, Value)> {
        vec![(key.to_string(), value.clone())]
    }

    #[test]
    fn values_nested_deeper_than_a_file_holds_are_refused_before_any_write() {
        let (store, writer) = writer();
        let too_deep = nested(MAX_PROPERTY_VALUE_DEPTH + 1);
        let trips = PropertyKey::new("trips");

        let mut properties = pairs("name", &Value::from("Alix"));
        properties.extend(pairs("trips", &too_deep));
        let error = writer
            .create_node(&labels(&["Person"]), properties)
            .unwrap_err();
        assert!(
            matches!(error, super::OperatorError::ConstraintViolation(..)),
            "an invalid value, not an internal error: {error:?}"
        );
        let error = error.to_string();
        assert!(
            error.contains("\"trips\"") && error.contains(&MAX_PROPERTY_VALUE_DEPTH.to_string()),
            "the error names the property and the limit: {error}"
        );
        assert_eq!(
            store.node_count(ReadView::latest()).unwrap(),
            0,
            "a refused node is not created"
        );

        let deepest = nested(MAX_PROPERTY_VALUE_DEPTH);
        let alix = writer
            .create_node(&labels(&["Person"]), pairs("trips", &deepest))
            .expect("the deepest value a file holds is accepted");
        assert!(
            writer
                .set_node_properties(alix, &pairs("trips", &too_deep), false)
                .is_err(),
            "SET n.trips"
        );
        let map = Value::Map(Arc::new(
            [(trips.clone(), too_deep.clone())].into_iter().collect(),
        ));
        assert!(
            writer
                .set_node_properties(alix, &pairs(super::MAP_ASSIGNMENT, &map), false)
                .is_err(),
            "SET n += {{trips: ...}}"
        );
        assert_eq!(
            store
                .node_property(alix, trips.as_str(), ReadView::latest())
                .unwrap(),
            Some(deepest),
            "a refused SET leaves the value as it was"
        );
        assert!(
            writer
                .create_node_with(&labels(&["Person"]), Vec::new(), |_| Ok(pairs(
                    "trips", &too_deep
                )))
                .is_err(),
            "a derived value of MERGE ... ON CREATE SET"
        );

        let gus = writer
            .create_node(&labels(&["Person"]), Vec::new())
            .unwrap();
        let edges_before = store.edge_count(ReadView::latest()).unwrap();
        assert!(
            writer
                .create_edge(alix, gus, "KNOWS", pairs("route", &too_deep))
                .is_err(),
            "CREATE ()-[{{route: ...}}]->()"
        );
        assert_eq!(
            store.edge_count(ReadView::latest()).unwrap(),
            edges_before,
            "a refused edge is not created"
        );
        let knows = writer.create_edge(alix, gus, "KNOWS", Vec::new()).unwrap();
        assert!(
            writer
                .set_edge_properties(knows, &pairs("route", &too_deep), false)
                .is_err(),
            "SET r.route"
        );
        assert!(
            writer
                .create_edge_with(alix, gus, "KNOWS", Vec::new(), |_| Ok(pairs(
                    "route", &too_deep
                )))
                .is_err(),
            "a derived edge value"
        );
    }

    /// A validator that accepts every value, gives every node a `trips`
    /// default nested deeper than a database can store, as a custom
    /// [`ConstraintValidator`](super::ConstraintValidator) may, and refuses
    /// edges of type `HATES` and edge properties named `grudge`.
    pub(super) struct CustomRules;

    impl super::ConstraintValidator for CustomRules {
        fn validate_node_property(
            &self,
            _: &[String],
            _: &str,
            _: &Value,
        ) -> Result<(), OperatorError> {
            Ok(())
        }

        fn validate_node_complete(
            &self,
            _: &[String],
            _: &[(String, Value)],
        ) -> Result<(), OperatorError> {
            Ok(())
        }

        fn check_unique_node_property(
            &self,
            _: &[String],
            _: &str,
            _: &Value,
            _: Option<NodeId>,
        ) -> Result<(), OperatorError> {
            Ok(())
        }

        fn validate_edge_property(
            &self,
            _: &str,
            key: &str,
            _: &Value,
        ) -> Result<(), OperatorError> {
            if key == "grudge" {
                return Err(OperatorError::schema_violation("no grudges".to_string()));
            }
            Ok(())
        }

        fn validate_edge_complete(
            &self,
            _: &str,
            _: &[(String, Value)],
        ) -> Result<(), OperatorError> {
            Ok(())
        }

        fn validate_edge_type_allowed(&self, edge_type: &str) -> Result<(), OperatorError> {
            if edge_type == "HATES" {
                return Err(OperatorError::schema_violation("no hate".to_string()));
            }
            Ok(())
        }

        fn inject_defaults(&self, _: &[String], properties: &mut Vec<(String, Value)>) {
            properties.push(("trips".to_string(), nested(MAX_PROPERTY_VALUE_DEPTH + 1)));
        }

        /// A `ROUTE` gets `km: 88` unless given one; a `TRAVELS` gets a
        /// `legs` default nested deeper than a database can store.
        fn inject_edge_defaults(&self, edge_type: &str, properties: &mut Vec<(String, Value)>) {
            match edge_type {
                "ROUTE" if !properties.iter().any(|(key, _)| key == "km") => {
                    properties.push(("km".to_string(), Value::Int64(88)));
                }
                "TRAVELS" => {
                    properties.push(("legs".to_string(), nested(MAX_PROPERTY_VALUE_DEPTH + 1)));
                }
                _ => {}
            }
        }
    }

    /// The validator's edge type defaults fill the properties a new edge is
    /// not given, through `create_edge` and `create_edge_with`: a value the
    /// caller gives or MERGE derives wins.
    #[test]
    fn edge_defaults_fill_what_the_caller_leaves_out() {
        let (store, writer) = writer();
        let writer = writer.with_validator(Arc::new(CustomRules));
        let alix = store.create_node(&["Person"]);
        let gus = store.create_node(&["Person"]);
        let km = PropertyKey::new("km");
        let km_of = |edge| {
            store
                .edge_property(edge, km.as_str(), ReadView::latest())
                .unwrap()
        };

        let route = writer.create_edge(alix, gus, "ROUTE", Vec::new()).unwrap();
        assert_eq!(km_of(route), Some(Value::Int64(88)), "create_edge");
        let given = writer
            .create_edge(alix, gus, "ROUTE", pairs("km", &Value::Int64(3)))
            .unwrap();
        assert_eq!(km_of(given), Some(Value::Int64(3)), "a given value");
        let merged = writer
            .create_edge_with(alix, gus, "ROUTE", Vec::new(), |_| Ok(Vec::new()))
            .unwrap();
        assert_eq!(km_of(merged), Some(Value::Int64(88)), "create_edge_with");
        let derived = writer
            .create_edge_with(alix, gus, "ROUTE", Vec::new(), |_| {
                Ok(pairs("km", &Value::Int64(19)))
            })
            .unwrap();
        assert_eq!(km_of(derived), Some(Value::Int64(19)), "a derived value");
        let knows = writer.create_edge(alix, gus, "KNOWS", Vec::new()).unwrap();
        assert_eq!(km_of(knows), None, "another edge type has no default");
    }

    /// A default the validator adds is checked as a value the caller gives
    /// is: one nested too deep is refused before the node or edge is
    /// written.
    #[test]
    fn a_default_nested_deeper_than_a_file_holds_is_refused_before_any_write() {
        let (store, writer) = writer();
        let writer = writer.with_validator(Arc::new(CustomRules));
        let refused_trips = |result: &Result<NodeId, OperatorError>| {
            matches!(result, Err(OperatorError::ConstraintViolation(_, message))
                if message.contains("\"trips\""))
        };

        let created = writer.create_node(&labels(&["Person"]), pairs("name", &Value::from("Alix")));
        assert!(refused_trips(&created), "create_node: {created:?}");
        let merged = writer.create_node_with(&labels(&["Person"]), Vec::new(), |_| {
            Ok(pairs("name", &Value::from("Gus")))
        });
        assert!(refused_trips(&merged), "create_node_with: {merged:?}");
        assert_eq!(
            store.node_count(ReadView::latest()).unwrap(),
            0,
            "no node with the default is written"
        );

        let alix = store.create_node(&["Person"]);
        let gus = store.create_node(&["Person"]);
        let refused_legs = |result: &Result<EdgeId, OperatorError>| {
            matches!(result, Err(OperatorError::ConstraintViolation(_, message))
                if message.contains("\"legs\""))
        };
        let created = writer.create_edge(alix, gus, "TRAVELS", Vec::new());
        assert!(refused_legs(&created), "create_edge: {created:?}");
        let merged = writer.create_edge_with(alix, gus, "TRAVELS", Vec::new(), |_| Ok(Vec::new()));
        assert!(refused_legs(&merged), "create_edge_with: {merged:?}");
        assert_eq!(
            store.edge_count(ReadView::latest()).unwrap(),
            0,
            "no edge with the default is written"
        );
    }

    // === Every write method ===

    /// How long a write that should wait gets to finish anyway.
    pub(super) const BRIEFLY: Duration = Duration::from_millis(100);

    /// The committed graph a transaction writes to: Alix (in Amsterdam), who
    /// knows Gus since 3, and Vincent, who has no edges.
    pub(super) struct People {
        pub(super) alix: NodeId,
        pub(super) gus: NodeId,
        pub(super) vincent: NodeId,
        pub(super) knows: EdgeId,
    }

    /// A store holding [`People`], committed. Every call builds the same
    /// store, with the same ids.
    pub(super) fn people_store() -> (Arc<RowGroupStore>, People) {
        let store = Arc::new(RowGroupStore::new());
        let alix = store.create_node(&["Person"]);
        store.set_node_property(alix, "city", Value::from("Amsterdam"));
        let gus = store.create_node(&["Person"]);
        let vincent = store.create_node(&["Person"]);
        let knows = store.create_edge(alix, gus, "KNOWS");
        store.set_edge_property(knows, "since", Value::Int64(3));
        let people = People {
            alix,
            gus,
            vincent,
            knows,
        };
        (store, people)
    }

    /// A write method of a transaction, called on [`People`].
    pub(super) type Write = fn(&GraphWriter, &People) -> Result<(), OperatorError>;

    /// Every write method of [`GraphWriter`], each changing what the
    /// transaction sees.
    pub(super) fn every_write() -> Vec<(&'static str, Write)> {
        vec![
            ("create_node", |writer, _| {
                writer
                    .create_node(&labels(&["Person"]), pairs("name", &Value::from("Mia")))
                    .map(drop)
            }),
            ("create_node_with", |writer, _| {
                writer
                    .create_node_with(&labels(&["Person"]), Vec::new(), |_| {
                        Ok(pairs("name", &Value::from("Jules")))
                    })
                    .map(drop)
            }),
            ("set_node_properties", |writer, people| {
                writer.set_node_properties(
                    people.alix,
                    &pairs("city", &Value::from("Prague")),
                    false,
                )
            }),
            ("remove_node_property", |writer, people| {
                writer.remove_node_property(people.alix, "city").map(drop)
            }),
            ("add_labels", |writer, people| {
                writer
                    .add_labels(people.alix, &labels(&["Traveller"]))
                    .map(drop)
            }),
            ("remove_labels", |writer, people| {
                writer
                    .remove_labels(people.alix, &labels(&["Person"]))
                    .map(drop)
            }),
            ("delete_node detaching", |writer, people| {
                writer.delete_node(people.gus, true).map(drop)
            }),
            ("delete_node", |writer, people| {
                writer.delete_node(people.vincent, false).map(drop)
            }),
            ("create_edge", |writer, people| {
                writer
                    .create_edge(
                        people.alix,
                        people.vincent,
                        "KNOWS",
                        pairs("since", &Value::Int64(19)),
                    )
                    .map(drop)
            }),
            ("create_edge_with", |writer, people| {
                writer
                    .create_edge_with(people.alix, people.vincent, "KNOWS", Vec::new(), |_| {
                        Ok(pairs("since", &Value::Int64(88)))
                    })
                    .map(drop)
            }),
            ("set_edge_properties", |writer, people| {
                writer.set_edge_properties(people.knows, &pairs("since", &Value::Int64(88)), false)
            }),
            ("remove_edge_property", |writer, people| {
                writer.remove_edge_property(people.knows, "since").map(drop)
            }),
            ("delete_edge", |writer, people| {
                writer.delete_edge(people.knows).map(drop)
            }),
        ]
    }
}

/// The writer with a recording: through a change target, into a change set.
#[cfg(test)]
#[path = "writer_recording_tests.rs"]
mod recording_tests;
