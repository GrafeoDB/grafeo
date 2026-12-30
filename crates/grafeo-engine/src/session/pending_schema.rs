//! Schema statements in a transaction: they queue for its commit.
//!
//! A statement runs its checks as it does outside a transaction, then claims its names
//! and queues its ops in the transaction's change set. The session's view of the catalog
//! is a copy of its own from the first such statement on, with the queued ops applied, so
//! the transaction sees them and nobody else does. At the commit the ops are checked again
//! against the catalog as committed, the vector and text indexes built, and everything
//! logged as one group with the data; they apply once the data is stamped, under the
//! commit lock. A rollback drops the queue and the copy, and leaves nothing to undo.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use grafeo_common::change::StandaloneOp;
use grafeo_common::storage::catalog_record::{CatalogKey, CatalogRecord, IndexRecord};
use grafeo_common::types::{EpochId, ReadView, TransactionId};
use grafeo_common::utils::error::{Error, Result, TransactionError};

use grafeo_core::graph::GraphStore;
use grafeo_core::graph::rowgroup::RowGroupStore;

use super::SessionInner;
use crate::catalog::{Catalog, CatalogConstraintValidator, RuleScope, check_data_against_rules};
use crate::database::catalog_records::record_name;
use crate::database::catalog_section::catalog_records;
use crate::database::index::{IndexTarget, drop_names_left_without_index, store_has};
use crate::database::standalone::{
    Applying, apply, apply_to_catalog, claims_of, copy_of_catalog, index_key, load_index_parts,
    refuse_drop_with_changes_in,
};
use crate::query::cache::{QueryCache, SESSION_SHARE};
use crate::transaction::{BuiltIndex, QueuedSchemaOp, StandaloneChange};

/// A transaction's own view of the catalog.
pub(super) struct PendingSchema {
    /// The catalog at its first schema statement: a savepoint rollback reapplies the
    /// queue on this, so its view does not move.
    base: Arc<Catalog>,
    /// The base with the queue applied.
    overlay: Arc<Catalog>,
    /// The plans it makes, which read the overlay.
    pub(super) plans: Arc<QueryCache>,
}

/// The property indexes that serve a label and a key in a graph.
#[derive(Clone, Copy)]
pub(super) struct PropertyIndexesOn {
    /// The index on the key, on every label.
    pub every_label: bool,
    /// The index on the key of this label.
    pub this_label: bool,
}

impl PropertyIndexesOn {
    /// Whether either is there.
    pub fn any(self) -> bool {
        self.every_label || self.this_label
    }
}

impl SessionInner {
    /// The catalog this session's statements read: the open transaction's own view, when
    /// it ran a schema statement.
    pub(super) fn effective_catalog(&self) -> Arc<Catalog> {
        match &*self.pending_schema.lock() {
            Some(pending) => Arc::clone(&pending.overlay),
            None => Arc::clone(&self.catalog),
        }
    }

    /// Queues `change`, whose checks passed, for the commit of the open transaction.
    ///
    /// # Errors
    ///
    /// A write conflict (`GRAFEO-T001`) when another open transaction claimed one of its
    /// names: the statement leaves nothing.
    pub(super) fn queue_schema_change(&self, change: StandaloneChange) -> Result<()> {
        let (Some(transaction), Some(changes)) = (
            *self.current_transaction.lock(),
            self.changes.lock().clone(),
        ) else {
            return Err(Error::Transaction(TransactionError::InvalidState(
                "a schema statement needs the transaction's change set".to_string(),
            )));
        };
        let mark = self.transaction_manager.mark_claims(transaction)?;
        for claim in change
            .ops()
            .flat_map(claims_of)
            .chain(change.claims().cloned())
        {
            if let Err(error) = self.transaction_manager.record_key(transaction, claim) {
                self.transaction_manager.restore_claims(transaction, mark)?;
                return Err(error);
            }
        }
        let mut pending = self.pending_schema.lock();
        let (overlay, plans) = match &*pending {
            Some(pending) => (Arc::clone(&pending.overlay), Arc::clone(&pending.plans)),
            None => {
                let base = Arc::new(copy_of_catalog(&self.catalog)?);
                let overlay = Arc::new(copy_of_catalog(&base)?);
                let plans = Arc::new(QueryCache::with_limit(
                    self.query_cache.limit() / SESSION_SHARE,
                ));
                *pending = Some(PendingSchema {
                    base,
                    overlay: Arc::clone(&overlay),
                    plans: Arc::clone(&plans),
                });
                (overlay, plans)
            }
        };
        drop(pending);
        // What a statement built reads no write of the transaction: the commit builds it
        // again. Built here, it told the statement's errors early.
        for (op, _) in change.into_ops() {
            apply_to_catalog(&op, &overlay)?;
            let graph = match (&op, self.root_store()) {
                (StandaloneOp::CreateGraph { .. }, Some(root)) => {
                    Some(root.new_unnamed_graph().map_err(|error| {
                        Error::Internal(format!("the graph could not be made: {error}"))
                    })?)
                }
                _ => None,
            };
            changes.queue_schema(op, graph);
        }
        self.refresh_pending_graphs(&changes);
        // The transaction's own plans only: the change is not committed.
        plans.advance();
        Ok(())
    }

    /// The graphs the queue created and dropped, for the transaction's own statements.
    fn refresh_pending_graphs(&self, changes: &crate::transaction::TransactionChanges) {
        let mut graphs = self.stores.pending_graphs.write();
        graphs.created.clear();
        graphs.dropped.clear();
        graphs.made.clear();
        changes.read_schema(|queue| {
            for queued in queue {
                match (&queued.op, &queued.graph) {
                    (StandaloneOp::CreateGraph { name }, Some(graph)) => {
                        graphs.created.insert(name.clone(), Arc::clone(graph));
                        graphs.made.insert(name.clone());
                    }
                    (StandaloneOp::DropGraph { name }, _) => {
                        graphs.created.remove(name);
                        graphs.dropped.insert(name.clone());
                    }
                    _ => {}
                }
            }
        });
    }

    /// Back to the first `len` queued ops, at a savepoint rollback: the view is rebuilt
    /// on the base, not on what others committed since.
    pub(super) fn schema_back_to(&self, len: usize) -> Result<()> {
        let Some(changes) = self.changes.lock().clone() else {
            return Ok(());
        };
        if changes.schema_len() == len {
            return Ok(());
        }
        let current = self.current_graph_created_here();
        changes.truncate_schema(len);
        let mut pending = self.pending_schema.lock();
        if let Some(pending) = &mut *pending {
            let overlay = copy_of_catalog(&pending.base)?;
            changes.read_schema(|queue| {
                queue
                    .iter()
                    .try_for_each(|queued| apply_to_catalog(&queued.op, &overlay))
            })?;
            pending.overlay = Arc::new(overlay);
            pending.plans = Arc::new(QueryCache::with_limit(
                self.query_cache.limit() / SESSION_SHARE,
            ));
        }
        drop(pending);
        self.refresh_pending_graphs(&changes);
        self.leave_graph_if_gone(current);
        Ok(())
    }

    /// Whether the session is in a graph the transaction created, also one it has dropped
    /// since, by its name.
    fn current_graph_created_here(&self) -> Option<String> {
        let current = self.current_graph.lock().clone()?;
        let key = self.effective_graph_key(&current);
        self.stores
            .pending_graphs
            .read()
            .made
            .contains(&key)
            .then_some(current)
    }

    /// Leaves `created`, a graph the transaction made, when an undo took it away.
    fn leave_graph_if_gone(&self, created: Option<String>) {
        if let Some(name) = created
            && self.named_graph(&self.effective_graph_key(&name)).is_none()
        {
            *self.current_graph.lock() = None;
        }
    }

    /// Drops the view and the graphs of a transaction that ended without its commit.
    pub(super) fn forget_pending_schema(&self) {
        let current = self.current_graph_created_here();
        *self.pending_schema.lock() = None;
        {
            let mut graphs = self.stores.pending_graphs.write();
            graphs.created.clear();
            graphs.dropped.clear();
            graphs.made.clear();
        }
        self.leave_graph_if_gone(current);
    }

    /// Checks the queue, made on the view `pending`, against what is committed, and builds its
    /// vector and text indexes, under the commit lock: the indexes the ops put, by position.
    ///
    /// # Errors
    ///
    /// A write conflict (`GRAFEO-T001`) for an op that no longer applies, or a graph
    /// another transaction writes; the error of a build, or of reading a part on file an
    /// index is created from. Nothing is logged then.
    pub(super) fn ready_schema_ops(
        &self,
        transaction: TransactionId,
        queue: &[QueuedSchemaOp],
        pending: Option<&PendingSchema>,
    ) -> Result<Vec<Option<BuiltIndex>>> {
        if queue.is_empty() {
            return Ok(Vec::new());
        }
        let conflict = |what: String| {
            Error::Transaction(TransactionError::WriteConflict(format!(
                "{what}: another commit changed it since this transaction's statement"
            )))
        };
        // A put replaces the whole definition by one made from this transaction's view, so
        // what another commit changed in it since would be lost.
        let by_key = |catalog: &Catalog| -> Result<HashMap<_, _>> {
            let records = catalog_records(catalog, Vec::new(), &[], false)?.into_iter();
            Ok(records.map(|record| (record.key(), record)).collect())
        };
        let viewed = by_key(pending.map_or(&self.catalog, |pending| &pending.base))?;
        let committed = by_key(&self.catalog)?;
        let check = copy_of_catalog(&self.catalog)?;
        let root = self.root_store();
        let open = self.transaction_manager.open_change_sets_while_frozen();
        let mut made = HashSet::new();
        let view = ReadView::transaction(transaction, EpochId::LATEST);
        let mut built = Vec::with_capacity(queue.len());
        for queued in queue {
            let key = match &queued.op {
                StandaloneOp::PutCatalog(record) => Some(record.key()),
                StandaloneOp::DropCatalog(key) => Some(key.clone()),
                _ => None,
            };
            let pair = key.map(|key| (viewed.get(&key), committed.get(&key)));
            if let Some((then, now)) = pair.filter(|(then, now)| then != now) {
                return Err(conflict(now.or(then).map_or_default(record_name)));
            }
            // Its statement saw no graph of it, so another commit made one: the drop, or the
            // same name anew, would leave that graph without its rules.
            if let StandaloneOp::DropCatalog(CatalogKey::GraphType(name)) = &queued.op
                && self.graph_typed_by(&check, name).is_some()
            {
                return Err(conflict(format!("graph type '{name}'")));
            }
            apply_to_catalog(&queued.op, &check).map_err(|error| conflict(error.to_string()))?;
            let mut index = None;
            match &queued.op {
                StandaloneOp::CreateGraph { name } => {
                    if root.as_ref().is_some_and(|root| root.graph(name).is_some())
                        && !queue_dropped_before(queue, queued, name)
                    {
                        return Err(conflict(format!("graph '{name}'")));
                    }
                    made.insert(name.clone());
                }
                StandaloneOp::DropGraph { name } => {
                    if !made.remove(name) {
                        if root.as_ref().is_some_and(|root| root.graph(name).is_none()) {
                            return Err(conflict(format!("graph '{name}'")));
                        }
                        refuse_drop_with_changes_in(&open, name)?;
                    }
                }
                StandaloneOp::PutCatalog(CatalogRecord::Index(record)) => {
                    index = self.build_for_commit(record, view)?;
                }
                _ => {}
            }
            if let Some(root) = &root {
                load_index_parts(&queued.op, root)?;
            }
            built.push(index);
        }
        // What one side dropped and the other uses: a name of what is gone that neither the
        // transaction's view nor the committed schema has. One that either side left on its
        // own is allowed, and may be old.
        let overlay = pending.map_or(&self.catalog, |pending| &pending.overlay);
        let mine = names_of_the_gone(overlay, &[]);
        let theirs = names_of_the_gone(&self.catalog, &[]);
        if let Some(gone) = names_of_the_gone(&check, &self.reachable_named_graphs())
            .into_iter()
            .filter(|name| !mine.contains(name) && !theirs.contains(name))
            .filter_map(|(_, gone)| viewed.get(&gone).or(committed.get(&gone)))
            .min_by_key(|gone| record_name(gone))
        {
            return Err(conflict(record_name(gone)));
        }
        // Again under the commit lock: what others committed since the statement counts.
        let ops: Vec<&StandaloneOp> = queue.iter().map(|queued| &queued.op).collect();
        self.check_change_over_data(&ops, view, &self.catalog)?;
        Ok(built)
    }

    /// What a statement of this session reads the data at: its transaction's view, or
    /// every commit so far.
    pub(super) fn statement_view(&self) -> ReadView {
        match (*self.current_transaction.lock(), &*self.changes.lock()) {
            (Some(transaction), Some(changes)) => {
                ReadView::transaction(transaction, changes.snapshot())
            }
            _ => ReadView::latest(),
        }
    }

    /// The graphs a uniqueness rule on `node_type` and `key`, which `change` adds, reaches with no
    /// index on `key`: by storage key (`None` for the default graph). Where a write of the
    /// label would meet the rule, as the check over the data reads it. An index is there as
    /// the transaction's queue leaves it, in order: one it creates counts, one it drops does
    /// not.
    ///
    /// # Errors
    ///
    /// A record of the change that does not apply to a copy of the catalog: damage.
    #[cfg(feature = "gql")]
    pub(super) fn graphs_a_rule_needs_an_index_in(
        &self,
        change: &StandaloneChange,
        node_type: &str,
        key: &str,
    ) -> Result<Vec<Option<String>>> {
        let what_if = Arc::new(what_if_catalog(change.ops(), &self.effective_catalog())?);
        Ok(self
            .reachable_graphs()
            .into_iter()
            .filter(|(graph, store)| {
                !(self.property_indexes_on(graph, &**store, short_name(node_type), key)).any()
                    && validator_of(&what_if, graph.as_deref()).checks_with(node_type)
            })
            .map(|(graph, _)| graph)
            .collect())
    }

    /// The property indexes that serve `label` and `key` in `store`, the graph `graph`, as the
    /// transaction's queue leaves them, in order: one it creates counts, one it drops does not.
    pub(super) fn property_indexes_on(
        &self,
        graph: &Option<String>,
        store: &dyn GraphStore,
        label: &str,
        key: &str,
    ) -> PropertyIndexesOn {
        use grafeo_common::storage::catalog_record::{CatalogKey, IndexKeyRecord, IndexKindRecord};

        let mut there = PropertyIndexesOn {
            every_label: store.index_serves(&[], key),
            this_label: store.has_label_index(label, key),
        };
        let Some(changes) = self.changes.lock().clone() else {
            return there;
        };
        changes.read_schema(|queue| {
            for queued in queue {
                match &queued.op {
                    StandaloneOp::PutCatalog(CatalogRecord::Index(record))
                        if record.graph == *graph
                            && matches!(&record.index, IndexKindRecord::Property { key: on } if on == key) =>
                    {
                        there.every_label = true;
                    }
                    StandaloneOp::DropCatalog(CatalogKey::Index {
                        graph: on_graph,
                        index: IndexKeyRecord::Property { key: on },
                    }) if on_graph == graph && on == key => there.every_label = false,
                    StandaloneOp::PutCatalog(CatalogRecord::LabelIndex(record))
                        if record.graph == *graph
                            && record.label == label
                            && record.key == key =>
                    {
                        there.this_label = true;
                    }
                    StandaloneOp::DropCatalog(CatalogKey::LabelIndex {
                        graph: on_graph,
                        label: on_label,
                        key: on,
                    }) if on_graph == graph && on_label == label && on == key => {
                        there.this_label = false;
                    }
                    _ => {}
                }
            }
        });
        there
    }

    /// Whether the graph `graph` (`None` the default graph), whose store is `store`, has the
    /// index `target` stands for, as the transaction's queue leaves it: the store's indexes
    /// with the queued puts and drops of that graph applied in order, so an index it creates
    /// counts and one it drops does not (#723).
    pub(super) fn has_index_of(
        &self,
        graph: &Option<String>,
        store: &RowGroupStore,
        target: &IndexTarget,
    ) -> bool {
        use grafeo_common::storage::catalog_record::CatalogKey;

        let Some(key) = target.search_key() else {
            return self
                .property_indexes_on(graph, store, &target.label, &target.property)
                .any();
        };
        let mut there = store_has(store, target);
        let Some(changes) = self.changes.lock().clone() else {
            return there;
        };
        changes.read_schema(|queue| {
            for queued in queue {
                match &queued.op {
                    StandaloneOp::PutCatalog(CatalogRecord::Index(record))
                        if record.graph == *graph && index_key(&record.index) == key =>
                    {
                        there = true;
                    }
                    StandaloneOp::DropCatalog(CatalogKey::Index {
                        graph: on_graph,
                        index,
                    }) if on_graph == graph && *index == key => there = false,
                    _ => {}
                }
            }
        });
        there
    }

    /// Adds to `change` what dropping the indexes `dropped` matches in the graph `graph` does
    /// to the index names, by every graph this session reaches as its transaction leaves them
    /// (see [`drop_names_left_without_index`]).
    pub(super) fn drop_names_left_without_index(
        &self,
        change: &mut StandaloneChange,
        graph: Option<&str>,
        dropped: impl Fn(&IndexTarget) -> bool,
    ) {
        drop_names_left_without_index(
            change,
            &self.effective_catalog(),
            &self.reachable_lpg_graphs(),
            graph,
            dropped,
            |(key, store), target| self.has_index_of(key, store, target),
        );
    }

    /// Adds to `change`, which drops the named graph with storage key `key`, the drop of each
    /// index name only that graph has an index of (#723).
    #[cfg(feature = "gql")]
    pub(super) fn drop_names_only_graph_had(&self, change: &mut StandaloneChange, key: &str) {
        let Some(store) = self.named_graph(key) else {
            return;
        };
        let graph = Some(key.to_string());
        self.drop_names_left_without_index(change, Some(key), |target| {
            self.has_index_of(&graph, &store, target)
        });
    }

    /// Every graph a statement of this session can reach, by storage key (`None` for the
    /// default graph).
    fn reachable_graphs(&self) -> Vec<(Option<String>, Arc<dyn GraphStore>)> {
        std::iter::once((None, Arc::clone(&self.stores.graph_store)))
            .chain(
                self.reachable_named_graphs()
                    .into_iter()
                    .map(|(name, graph)| (Some(name), graph as Arc<dyn GraphStore>)),
            )
            .collect()
    }

    /// The built-in store of every graph a statement of this session can reach, by storage
    /// key, as [`reachable_graphs`](Self::reachable_graphs): none on a backend of its own.
    pub(super) fn reachable_lpg_graphs(&self) -> Vec<(Option<String>, Arc<RowGroupStore>)> {
        let Some(root) = self.root_store() else {
            return Vec::new();
        };
        std::iter::once((None, root))
            .chain(
                self.reachable_named_graphs()
                    .into_iter()
                    .map(|(name, graph)| (Some(name), graph)),
            )
            .collect()
    }

    /// The named graphs a statement of this session can reach, by storage key: the committed
    /// ones its transaction did not drop, and the ones it created.
    pub(super) fn reachable_named_graphs(&self) -> Vec<(String, Arc<RowGroupStore>)> {
        let mut graphs: Vec<(String, Arc<RowGroupStore>)> = self
            .root_store()
            .map_or_default(|root| root.graph_names())
            .into_iter()
            .filter_map(|name| self.named_graph(&name).map(|graph| (name, graph)))
            .collect();
        let pending = self.stores.pending_graphs.read();
        for (name, graph) in &pending.created {
            if !graphs.iter().any(|(key, _)| key == name) {
                graphs.push((name.clone(), Arc::clone(graph)));
            }
        }
        graphs
    }

    /// Fails when the data, as `view` sees it, breaks a rule `ops` add to `base`: a named
    /// constraint, a node or edge type, or a graph type a graph has. The one check for
    /// every statement that adds a rule, and for the commit of one in a transaction.
    ///
    /// # Errors
    ///
    /// `GRAFEO-V001`, naming the rule and a value; a graph type's with GQLSTATUS G2000.
    pub(super) fn check_change_over_data(
        &self,
        ops: &[&StandaloneOp],
        view: ReadView,
        base: &Catalog,
    ) -> Result<()> {
        use crate::database::catalog_records::{
            constraint_definition, edge_type_definition, node_type_definition,
        };

        let mut scope = RuleScope::default();
        // Every type the statement changes, also to one with nothing left to check by itself: a
        // closed graph type that lists it may then no longer allow what a graph holds.
        let mut changed_labels = Vec::new();
        let mut changed_edge_types = Vec::new();
        let mut constraints = Vec::new();
        let mut graph_types = Vec::new();
        let mut bound_graphs = Vec::new();
        let mut dropped_graphs = Vec::new();
        let mut creates_a_graph = false;
        for op in ops {
            match op {
                StandaloneOp::DropGraph { name } => dropped_graphs.push(name),
                StandaloneOp::CreateGraph { .. } => creates_a_graph = true,
                _ => {}
            }
            let StandaloneOp::PutCatalog(record) = op else {
                continue;
            };
            match record {
                CatalogRecord::Constraint(record) => {
                    constraints.push(constraint_definition(record.clone()));
                }
                CatalogRecord::NodeType(record) => {
                    let def = node_type_definition(record.clone())?;
                    changed_labels.push(short_name(&def.name).to_string());
                    if !def.properties.is_empty() || !def.constraints.is_empty() {
                        scope.labels.push(short_name(&def.name).to_string());
                    }
                }
                CatalogRecord::EdgeType(record) => {
                    let def = edge_type_definition(record.clone())?;
                    changed_edge_types.push(short_name(&def.name).to_string());
                    if !def.properties.is_empty()
                        || !def.source_node_types.is_empty()
                        || !def.target_node_types.is_empty()
                    {
                        scope.edge_types.push(short_name(&def.name).to_string());
                    }
                }
                CatalogRecord::GraphType(record) => graph_types.push(record.name.clone()),
                CatalogRecord::GraphBinding(record) => bound_graphs.push(record.graph.clone()),
                _ => {}
            }
        }
        // Types declared with a graph or a graph type are theirs (`CREATE PROPERTY GRAPH`,
        // `CREATE GRAPH TYPE`): a new graph starts empty and a new type binds none, so what
        // other graphs hold of their labels is not theirs to judge. A graph that has the
        // type is checked whole below.
        if creates_a_graph || !graph_types.is_empty() {
            scope.labels.clear();
            scope.edge_types.clear();
            changed_labels.clear();
            changed_edge_types.clear();
        }
        let graphs: Vec<_> = self
            .reachable_graphs()
            .into_iter()
            .filter(|(key, _)| {
                key.as_ref()
                    .is_none_or(|key| !dropped_graphs.contains(&key))
            })
            .collect();
        if constraints.is_empty()
            && changed_labels.is_empty()
            && changed_edge_types.is_empty()
            && graph_types.is_empty()
            && bound_graphs.is_empty()
        {
            return Ok(());
        }
        let what_if = Arc::new(copy_of_catalog(base)?);
        let mut kept_rules: Vec<HashMap<String, Vec<Vec<String>>>> = graphs
            .iter()
            .map(|(key, _)| {
                let validator = validator_of(&what_if, key.as_deref());
                changed_labels
                    .iter()
                    .map(|label| (label.clone(), validator.uniqueness_rules(label)))
                    .filter(|(_, rules)| !rules.is_empty())
                    .collect()
            })
            .collect();
        for op in ops {
            apply_to_catalog(op, &what_if)?;
            for ((key, _), kept) in graphs.iter().zip(&mut kept_rules) {
                if kept.is_empty() {
                    continue;
                }
                let validator = validator_of(&what_if, key.as_deref());
                kept.retain(|label, rules| {
                    let now = validator.uniqueness_rules(label);
                    rules.retain(|keys| now.contains(keys));
                    !rules.is_empty()
                });
            }
        }
        for mut def in constraints {
            let node_type = def.label;
            def.label = short_name(&node_type).to_string();
            def.name = short_name(&def.name).to_string();
            for (key, store) in &graphs {
                // Only where a write of the label would meet it.
                if validator_of(&what_if, key.as_deref()).checks_with(&node_type) {
                    crate::catalog::check_rule_over_nodes(&def, &**store, view)
                        .map_err(crate::query::executor::convert_operator_error)?;
                }
            }
        }
        let bindings = what_if.all_graph_type_bindings();
        for ((key, store), kept_rules) in graphs.into_iter().zip(kept_rules) {
            let whole_graph = key.as_ref().is_some_and(|key| {
                bound_graphs.contains(key)
                    || bindings
                        .iter()
                        .any(|(graph, bound)| graph == key && graph_types.contains(bound))
            });
            let validator = validator_of(&what_if, key.as_deref());
            let mut scope = RuleScope {
                whole_graph,
                // A graph whose own type changes is checked whole.
                kept_rules: if whole_graph {
                    HashMap::new()
                } else {
                    kept_rules
                },
                ..scope.clone()
            };
            // On this graph, a changed type its closed type lists is checked as a write of its
            // nodes or edges would be: only those are read.
            for label in &changed_labels {
                if validator.closed_type_lists_node(label) {
                    scope.in_its_type = true;
                    if !scope.labels.contains(label) {
                        scope.labels.push(label.clone());
                    }
                }
            }
            for edge_type in &changed_edge_types {
                if validator.closed_type_lists_edge(edge_type) {
                    scope.in_its_type = true;
                    if !scope.edge_types.contains(edge_type) {
                        scope.edge_types.push(edge_type.clone());
                    }
                }
            }
            if scope.labels.is_empty() && scope.edge_types.is_empty() && !whole_graph {
                continue;
            }
            if let Some(key) = &key {
                refuse_emptied_type(key, &*store, base, &what_if, view)?;
            }
            check_data_against_rules(&validator, &*store, &scope, view)
                .map_err(crate::query::executor::convert_operator_error)?;
        }
        Ok(())
    }

    /// Fails when `source`, the data of a `CREATE GRAPH ... AS COPY OF`, breaks the graph
    /// type `change` gives the new graph `key`.
    ///
    /// # Errors
    ///
    /// `GRAFEO-V001` with GQLSTATUS G2000 (ISO/IEC 39075 12.4).
    #[cfg(feature = "gql")]
    pub(super) fn check_copy_against_its_type(
        &self,
        change: &StandaloneChange,
        source: &dyn GraphStore,
        key: &str,
    ) -> Result<()> {
        let typed = change.ops().any(|op| {
            matches!(op, StandaloneOp::PutCatalog(CatalogRecord::GraphBinding(record)) if record.graph == key)
        });
        if !typed {
            return Ok(());
        }
        let what_if = Arc::new(what_if_catalog(change.ops(), &self.effective_catalog())?);
        let scope = RuleScope {
            whole_graph: true,
            ..RuleScope::default()
        };
        check_data_against_rules(
            &validator_of(&what_if, Some(key)),
            source,
            &scope,
            ReadView::latest(),
        )
        .map_err(crate::query::executor::convert_operator_error)
    }

    /// Builds the indexes [`check_writes_against_new_rules`](Self::check_writes_against_new_rules)
    /// is about to look up that wait for their first use: before the commit starts, which keeps
    /// every other commit and transaction start out. One integer compare for a commit the rules
    /// did not change under.
    pub(super) fn build_indexes_for_new_rules(
        &self,
        transaction: TransactionId,
        changes: Option<&crate::transaction::TransactionChanges>,
    ) {
        let began = self
            .rules_at_begin
            .load(std::sync::atomic::Ordering::Relaxed);
        if self.catalog.rules_generation() == began {
            return;
        }
        let waits = changes.is_some_and(|changes| {
            changes.read(|set| {
                set.written_entities().into_iter().any(|written| {
                    self.stores
                        .lpg_store(written.graph)
                        .is_some_and(|store| !store.waiting_indexes().is_empty())
                })
            })
        });
        if waits {
            // The check builds what it looks up. Its verdict counts only once no other commit can
            // come in between: the commit checks again, and refuses what this one refused.
            let _ = self.check_writes_against_new_rules(transaction, changes);
        }
    }

    /// Checks what the transaction wrote against the rules, as it stands, when they
    /// changed since it began. One integer compare for every other commit.
    ///
    /// # Errors
    ///
    /// What a write of it would meet now (see
    /// [`check_writes_against_rules`](crate::catalog::check_writes_against_rules)).
    pub(super) fn check_writes_against_new_rules(
        &self,
        transaction: TransactionId,
        changes: Option<&crate::transaction::TransactionChanges>,
    ) -> Result<()> {
        let began = self
            .rules_at_begin
            .load(std::sync::atomic::Ordering::Relaxed);
        let Some(changes) = changes.filter(|_| self.catalog.rules_generation() != began) else {
            return Ok(());
        };
        crate::catalog::check_writes_against_rules(&self.catalog, transaction, changes, |graph| {
            self.stores.store_for_key(graph)
        })
    }

    /// Fails when another open transaction claimed the name a statement creates: the
    /// conflict, not what that transaction's view hides from this one.
    ///
    /// # Errors
    ///
    /// A write conflict (`GRAFEO-T001`).
    #[cfg(feature = "gql")]
    pub(super) fn refuse_name_claimed(&self, kind: &str, name: &str) -> Result<()> {
        let own = *self.current_transaction.lock();
        self.transaction_manager
            .refuse_claimed(&crate::database::standalone::name_claim(kind, name), own)
    }

    /// [`refuse_name_claimed`](Self::refuse_name_claimed) of the name `cmd` creates.
    ///
    /// # Errors
    ///
    /// A write conflict (`GRAFEO-T001`).
    #[cfg(feature = "gql")]
    pub(super) fn refuse_claimed_name(
        &self,
        cmd: &grafeo_adapters::query::gql::ast::SchemaStatement,
    ) -> Result<()> {
        use grafeo_adapters::query::gql::ast::SchemaStatement;

        match cmd {
            SchemaStatement::CreateNodeType(stmt) => {
                self.refuse_name_claimed("node type", &self.effective_type_key(&stmt.name))
            }
            SchemaStatement::CreateEdgeType(stmt) => {
                self.refuse_name_claimed("edge type", &self.effective_type_key(&stmt.name))
            }
            SchemaStatement::CreateGraphType(stmt) => {
                self.refuse_name_claimed("graph type", &self.effective_type_key(&stmt.name))
            }
            SchemaStatement::CreateIndex(stmt) => {
                self.refuse_name_claimed("index name", &stmt.name)
            }
            SchemaStatement::CreateConstraint(stmt) => {
                stmt.name.as_deref().map_or(Ok(()), |name| {
                    self.refuse_name_claimed("constraint", &self.effective_type_key(name))
                })
            }
            SchemaStatement::CreateSchema { name, .. } => self.refuse_name_claimed("schema", name),
            SchemaStatement::CreateProcedure(stmt) => {
                self.refuse_name_claimed("procedure", &stmt.name)
            }
            _ => Ok(()),
        }
    }

    /// Takes out of `indexes` those the transaction's own statements dropped: they stand
    /// in the store until the commit.
    #[cfg(feature = "gql")]
    pub(super) fn hide_indexes_dropped_here(
        &self,
        indexes: &mut Vec<crate::database::index::ListedIndex>,
    ) {
        use grafeo_common::storage::catalog_record::{CatalogKey, IndexKeyRecord};

        let Some(changes) = self.changes.lock().clone() else {
            return;
        };
        changes.read_schema(|queue| {
            for queued in queue {
                if let StandaloneOp::DropCatalog(CatalogKey::LabelIndex { label, key, .. }) =
                    &queued.op
                {
                    indexes.retain(|listed| {
                        listed.name.is_some()
                            || listed.property != *key
                            || listed.label.as_deref() != Some(label.as_str())
                    });
                    continue;
                }
                let StandaloneOp::DropCatalog(CatalogKey::Index { index, .. }) = &queued.op else {
                    continue;
                };
                indexes.retain(|listed| {
                    listed.name.is_some()
                        || match index {
                            IndexKeyRecord::Property { key } => {
                                listed.property != *key || listed.label.is_some()
                            }
                            IndexKeyRecord::Vector { label, property }
                            | IndexKeyRecord::Text { label, property } => {
                                listed.property != *property
                                    || listed.label.as_deref() != Some(label.as_str())
                            }
                        }
                });
            }
        });
    }

    /// The vector or text index `record` puts, read at `view`.
    fn build_for_commit(&self, record: &IndexRecord, view: ReadView) -> Result<Option<BuiltIndex>> {
        match self.stores.lpg_store(record.graph.as_deref()) {
            Some(store) => crate::database::index::built_for_commit(&*store, record, view),
            None => Ok(None),
        }
    }

    /// Applies the queue: its log group is written and its data stamped.
    ///
    /// # Errors
    ///
    /// An op that does not apply though it was checked: the commit stays unpublished,
    /// which poisons the database until a reopen replays the group.
    pub(super) fn apply_schema_ops(
        &self,
        queue: &[QueuedSchemaOp],
        built: Vec<Option<BuiltIndex>>,
    ) -> Result<()> {
        for (queued, index) in queue.iter().zip(built) {
            match (&queued.op, &queued.graph, self.root_store()) {
                (StandaloneOp::CreateGraph { name }, Some(graph), Some(root)) => {
                    root.install_graph(name, Arc::clone(graph));
                }
                (op, _, root) => {
                    apply(op, index, root.as_ref(), &self.catalog, Applying::Live)?;
                }
            }
        }
        Ok(())
    }

    /// What the session does once the queue applied: other sessions plan anew, and it
    /// leaves a graph or a schema that is gone.
    pub(super) fn schema_committed(&self, queue: &[QueuedSchemaOp]) {
        {
            let mut graphs = self.stores.pending_graphs.write();
            graphs.created.clear();
            graphs.dropped.clear();
            graphs.made.clear();
        }
        if queue.is_empty() {
            return;
        }
        for queued in queue {
            match &queued.op {
                StandaloneOp::DropGraph { name } => {
                    let mut current = self.current_graph.lock();
                    if current
                        .as_deref()
                        .is_some_and(|graph| graph.eq_ignore_ascii_case(name))
                    {
                        *current = None;
                    }
                }
                StandaloneOp::DropCatalog(
                    grafeo_common::storage::catalog_record::CatalogKey::Schema(name),
                ) => {
                    let mut current = self.current_schema.lock();
                    if current
                        .as_deref()
                        .is_some_and(|schema| schema.eq_ignore_ascii_case(name))
                    {
                        *current = None;
                    }
                }
                _ => {}
            }
        }
        // Committed: every session's plans are made again.
        self.query_cache.advance();
    }
}

/// Fails when the change to `what_if` empties a side of the closed graph type the graph
/// `key` has, and the graph holds elements on that side: ISO/IEC 39075 4.13.2.1 has an empty
/// closed type allow none, where the write checks read an empty list as open.
fn refuse_emptied_type(
    key: &str,
    store: &dyn GraphStore,
    base: &Catalog,
    what_if: &Catalog,
    view: ReadView,
) -> Result<()> {
    let Some(name) = what_if.get_graph_type_binding(key) else {
        return Ok(());
    };
    let (Some(before), Some(after)) = (
        base.get_graph_type_def(&name),
        what_if.get_graph_type_def(&name),
    ) else {
        return Ok(());
    };
    if after.open {
        return Ok(());
    }
    let refuse = |side: &str| {
        crate::query::executor::convert_operator_error(
            grafeo_core::execution::operators::OperatorError::schema_violation(format!(
                "graph type '{name}' would allow no {side}, and graph '{key}' holds some"
            )),
        )
    };
    if after.allowed_node_types.is_empty()
        && !before.allowed_node_types.is_empty()
        && store.node_count(view)? > 0
    {
        return Err(refuse("nodes"));
    }
    if after.allowed_edge_types.is_empty()
        && !before.allowed_edge_types.is_empty()
        && store.edge_count(view)? > 0
    {
        return Err(refuse("edges"));
    }
    Ok(())
}

/// Each name `catalog` and the graphs `graphs` have of what `catalog` lacks, as who names it
/// and what it names: the types a graph type lists, and the schema of a type or graph.
fn names_of_the_gone(
    catalog: &Catalog,
    graphs: &[(String, Arc<RowGroupStore>)],
) -> Vec<(CatalogKey, CatalogKey)> {
    use CatalogKey::{EdgeType, GraphBinding, GraphType, NodeType, Schema};
    let mut names = Vec::new();
    let mut there: HashSet<_> = catalog.schema_names().into_iter().map(Schema).collect();
    there.extend(catalog.all_node_type_names().into_iter().map(NodeType));
    there.extend(catalog.all_edge_type_names().into_iter().map(EdgeType));
    for def in catalog.all_graph_type_defs() {
        let nodes = def.allowed_node_types.into_iter().map(NodeType);
        let listed = nodes.chain(def.allowed_edge_types.into_iter().map(EdgeType));
        names.extend(listed.map(|of| (GraphType(def.name.clone()), of)));
        there.insert(GraphType(def.name));
    }
    let graphs = graphs.iter().map(|(name, _)| GraphBinding(name.clone()));
    for key in there.iter().cloned().chain(graphs) {
        if let NodeType(name) | EdgeType(name) | GraphType(name) | GraphBinding(name) = &key
            && let Some((schema, _)) = name.split_once('/')
        {
            names.push((key.clone(), Schema(schema.to_string())));
        }
    }
    names.retain(|(_, of)| !there.contains(of));
    names
}

/// The name of a type without its schema.
fn short_name(name: &str) -> &str {
    name.rsplit_once('/').map_or(name, |(_, short)| short)
}

/// A copy of `base` with `ops` applied, to check data against before they apply.
#[cfg(feature = "gql")]
fn what_if_catalog<'a>(
    ops: impl Iterator<Item = &'a StandaloneOp>,
    base: &Catalog,
) -> Result<Catalog> {
    let what_if = copy_of_catalog(base)?;
    for op in ops {
        apply_to_catalog(op, &what_if)?;
    }
    Ok(what_if)
}

/// The checks a write to the graph with storage key `key` goes through under `catalog`,
/// without what reads the store: uniqueness takes a pass of its own.
fn validator_of(catalog: &Arc<Catalog>, key: Option<&str>) -> CatalogConstraintValidator {
    CatalogConstraintValidator::of_graph(catalog, key)
}

/// Whether the queue drops graph `name` before `queued`, so a graph of that name may
/// stand until then.
fn queue_dropped_before(queue: &[QueuedSchemaOp], queued: &QueuedSchemaOp, name: &str) -> bool {
    queue
        .iter()
        .take_while(|other| !std::ptr::eq(*other, queued))
        .any(|other| matches!(&other.op, StandaloneOp::DropGraph { name: dropped } if dropped == name))
}
