//! The row-group store's side of the store contract: `apply`, `commit`
//! (`stamp` here) and the rollbacks (`undo`) (sections 3 and 6).
//!
//! A transaction's create writes a row stamped with the transaction; its
//! delete marks the row the same way; `stamp` overwrites those marks with
//! the commit epoch and moves the counts, `undo` takes the rows out or the
//! marks off. A value or label write puts the newest state in place and
//! first keeps what it replaces in the transaction's undo node of the
//! vector (`updates`), unless the transaction created the row itself (no
//! one else sees it) or a node of the transaction holds it already (the
//! write reports [`PendingVersion::Replaced`]); `stamp` gives the node the
//! commit epoch, `undo` writes the kept state back and takes it out of the
//! node, or writes the before-image back for a replaced version. Replay and
//! an immediate write stamp as they apply, through the same functions:
//! replay keeps nothing (no reader runs during recovery) unless the store
//! keeps history (`history`), an immediate write keeps what it replaces in a
//! node stamped with its epoch, for the readers at earlier epochs, until
//! `collect`, which the engine asks for after each write at its read
//! horizon. Every write that stamps a vector or may keep
//! something lists its vector for `collect`, and every write stamped at once
//! and every entry a commit stamps counts toward the next collect after a
//! write (`collect`). A property set to
//! null removes the property: the store holds no null (#412 decision Q8).

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use grafeo_common::change::{
    Before, BulkRange, Change, ChangeMark, DataOp, Entity, Labels, PendingVersion, Properties,
    Table,
};
use grafeo_common::memory::buffer::BufferManager;
use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, PropertyKey, TransactionId, Value};
use grafeo_common::utils::error::LimitBound;
use grafeo_common::utils::hash::FxHashSet;

use super::account::{Line, Needed, StoreAccount};
use super::checkpoint::Marks;
use super::column::Columns;
use super::part_load::Room;
use super::residency::Missing;
use super::versions::VECTOR_ROWS;
use super::{
    ABSENT, Adjacent, EdgeGroup, Inner, NodeGroup, PENDING, ROWS_PER_GROUP, Read, RowGroupStore,
    Touched, kept_label_ids, locate,
};
use crate::graph::apply::{
    Applied, ApplyError, BackendTransaction, GraphBackend, Writer, check_bulk_row, check_chunk,
};
use crate::graph::lpg::dictionary::NameDictionary;

/// How a write is applied.
#[derive(Debug, Clone, Copy)]
struct Mode {
    writer: Writer,
    /// What the writer sees.
    read: Read,
    /// The stamp of what it writes: its transaction's, or the epoch of a
    /// write stamped at once.
    stamp: u64,
    /// The epoch of a write stamped at once (replay, an immediate write).
    epoch: Option<EpochId>,
    /// Whether it builds before-images.
    images: bool,
    /// Whether the store keeps history: replay then keeps what it replaces
    /// (`history`).
    history: bool,
}

impl Mode {
    /// How `writer` writes, in a store that keeps history (`history`) or
    /// not.
    fn of(writer: Writer, history: bool) -> Result<Self, ApplyError> {
        match writer {
            Writer::Transaction { id, snapshot } => Ok(Self {
                writer,
                read: Read::transaction(id, snapshot),
                stamp: pending_stamp(id)?,
                epoch: None,
                images: true,
                history,
            }),
            Writer::Replay { epoch } | Writer::Immediate { epoch, .. } => {
                if epoch.as_u64() >= PENDING {
                    return Err(ApplyError::Refused(format!(
                        "epoch {} is past the epochs a row group can stamp",
                        epoch.as_u64()
                    )));
                }
                Ok(Self {
                    writer,
                    read: Read::at(epoch),
                    stamp: epoch.as_u64(),
                    epoch: Some(epoch),
                    images: writer.builds_images(),
                    history,
                })
            }
        }
    }

    fn stamped(self) -> bool {
        self.epoch.is_some()
    }

    /// Whether the memory limit may refuse the write: a transaction's or an
    /// immediate one. Replay never refuses (the log holds what committed).
    fn refusable(self) -> bool {
        Room::of(self.writer) == Room::Refusable
    }

    /// Whether a value or label write of a row created by `created` keeps
    /// what it replaces, for the readers that must not see it, and under
    /// which stamp and snapshot: a transaction's write of a row it did not
    /// create; an immediate write of a row an earlier epoch created, for
    /// the readers before the write's epoch, whether or not one runs (a
    /// collect after the write drops it once one is due, when none does;
    /// #412 S6, decision B); replay only in a store that keeps history, as
    /// an immediate write keeps it, for the readers of the history the log
    /// holds (no reader runs during recovery otherwise).
    fn keeps(self, created: u64) -> Option<(u64, u64)> {
        if created == self.stamp {
            return None;
        }
        match self.writer {
            Writer::Transaction { snapshot, .. } => Some((self.stamp, snapshot.as_u64())),
            Writer::Immediate { epoch, .. } => Some((self.stamp, epoch.as_u64())),
            Writer::Replay { epoch } => self.history.then_some((self.stamp, epoch.as_u64())),
        }
    }

    /// The vector `op` makes versions in, which the store lists for
    /// `collect`: a create's or a delete's (it stamps the vector), a value
    /// or label write's but in replay without history (which keeps
    /// nothing; [`Inner::left_stale`] lists its vector when it must).
    /// `None` for an RDF op.
    fn lists(self, op: &DataOp) -> Option<(Table, u64)> {
        let replay = matches!(self.writer, Writer::Replay { .. }) && !self.history;
        match op {
            DataOp::CreateNode { id, .. } | DataOp::DeleteNode { id } => {
                Some((Table::Nodes, id.as_u64()))
            }
            DataOp::CreateEdge { id, .. } | DataOp::DeleteEdge { id } => {
                Some((Table::Edges, id.as_u64()))
            }
            DataOp::SetNodeProperty { id, .. }
            | DataOp::RemoveNodeProperty { id, .. }
            | DataOp::AddNodeLabel { id, .. }
            | DataOp::RemoveNodeLabel { id, .. } => {
                (!replay).then_some((Table::Nodes, id.as_u64()))
            }
            DataOp::SetEdgeProperty { id, .. } | DataOp::RemoveEdgeProperty { id, .. } => {
                (!replay).then_some((Table::Edges, id.as_u64()))
            }
            DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. } => None,
        }
    }

    /// What `apply` returns for a write that changed something.
    fn applied(self, before: impl FnOnce() -> Before, version: PendingVersion) -> Applied {
        if self.images {
            Applied::Changed {
                before: before(),
                version,
            }
        } else {
            Applied::Committed
        }
    }

    /// The version a delete reports: `Replaced` when the transaction deletes
    /// what it created itself (undo restores its pending create).
    fn version_of(self, created: u64) -> PendingVersion {
        if !self.stamped() && created == self.stamp {
            PendingVersion::Replaced
        } else {
            PendingVersion::Created
        }
    }
}

/// The stamp of transaction `id`'s pending versions.
fn pending_stamp(id: TransactionId) -> Result<u64, ApplyError> {
    if id == TransactionId::SYSTEM {
        return Err(ApplyError::Refused(
            "a transaction's write needs the transaction's id, not the system one".to_string(),
        ));
    }
    if id.as_u64() >= PENDING - 1 {
        return Err(ApplyError::Refused(format!(
            "transaction {} is past the ids a row group can stamp",
            id.as_u64()
        )));
    }
    Ok(PENDING | id.as_u64())
}

/// Reserves `count` ids of `next`, all below the invalid id (`u64::MAX`).
fn reserve(next: &AtomicU64, count: u64, what: &str) -> Result<Range<u64>, ApplyError> {
    let mut start = next.load(Ordering::Acquire);
    loop {
        let end = start
            .checked_add(count)
            .filter(|end| *end < u64::MAX)
            .ok_or_else(|| {
                ApplyError::Refused(format!(
                    "{count} {what} ids from {start}: the ids are exhausted"
                ))
            })?;
        match next.compare_exchange_weak(start, end, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(start..end),
            Err(current) => start = current,
        }
    }
}

/// The vectors a bulk range spans, at most: what its commit may stamp.
fn bulk_vectors(range: &BulkRange) -> usize {
    let rows = range.ids.end.saturating_sub(range.ids.start);
    usize::try_from(rows / VECTOR_ROWS as u64 + 1).unwrap_or(usize::MAX)
}

/// The error of a broken invariant: an entry the store has no pending
/// version for.
fn not_pending(entity: Entity, what: &str) -> ApplyError {
    ApplyError::Refused(format!(
        "{} has no pending {what} of this transaction",
        crate::graph::apply::describe(entity)
    ))
}

/// The error of an entry whose before-image does not fit its op.
fn misfit(op: &DataOp, before: &Before) -> ApplyError {
    ApplyError::Refused(format!(
        "an entry of kind {} with a before-image that does not fit it: {before:?}",
        op.kind()
    ))
}

/// Checks what `stamp` found of a value or label write of transaction
/// `pending`: the newest undo node of the row is the transaction's (or was
/// stamped `at` by an earlier entry of the commit), or the transaction
/// created the row and kept nothing.
fn check_kept(
    entity: Entity,
    kept: Option<u64>,
    created: u64,
    pending: u64,
    at: u64,
    what: &str,
) -> Result<(), ApplyError> {
    let own_node = kept.is_some_and(|stamp| stamp == pending || stamp == at);
    if own_node || created == pending || created == at {
        Ok(())
    } else {
        Err(not_pending(entity, what))
    }
}

fn refuse_triple(op: &DataOp) -> ApplyError {
    ApplyError::Refused(format!(
        "{} is an RDF op; a labeled property graph's store does not take it",
        op.kind()
    ))
}

impl Inner {
    /// Moves label id `label`'s count by `delta`, counting what its list grew
    /// by.
    fn count_label(&mut self, label: u32, delta: i64) {
        let grown = self.counts.label(label, delta);
        self.account.grown(Line::Labels, grown);
    }

    /// Moves edge type id `edge_type`'s count by `delta`, counting what its
    /// list grew by.
    fn count_edge_type(&mut self, edge_type: u32, delta: i64) {
        let grown = self.counts.edge_type(edge_type, delta);
        self.account.grown(Line::EdgeTypes, grown);
    }

    /// The ids of label names the dictionary holds (it forgets none).
    fn known_label_ids(&self, labels: &Labels) -> Result<Vec<u32>, ApplyError> {
        let mut ids = labels
            .iter()
            .map(|label| {
                self.label_id(label).ok_or_else(|| {
                    ApplyError::Refused(format!("label {label} is not in the dictionary"))
                })
            })
            .collect::<Result<Vec<u32>, ApplyError>>()?;
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    fn create_node(
        &mut self,
        id: NodeId,
        labels: &Labels,
        properties: &Properties,
        mode: Mode,
    ) -> Result<Applied, ApplyError> {
        let raw = id.as_u64();
        let (index, row) = locate(raw);
        let Self {
            nodes,
            labels: label_names,
            keys,
            account,
            ..
        } = &mut *self;
        // One lookup of the row group for the check and the write; a row is
        // taken when it exists in some version or waits (`NodeGroup::taken`).
        let entry = nodes.entry(index);
        if let Entry::Occupied(group) = &entry {
            let group = group.get();
            debug_assert_eq!(group.index, index, "a node group under another key");
            if group.taken(row)? {
                return Err(ApplyError::Exists(Entity::Node(id)));
            }
        }
        let label_ids = label_ids_in(label_names, account, labels);
        let values = key_ids_in(keys, account, properties);
        let group = entry.or_insert_with(|| NodeGroup::new(index));
        group.versions_mut()?.set_created(row, mode.stamp);
        // Stamped at once, readers see it now: the next checkpoint writes
        // it (a transaction's write is marked when `stamp` commits it).
        if mode.stamped() {
            group.marks.rows.mark(row);
        }
        group.set_labels(row, &label_ids)?;
        for (key, value) in values {
            if group.columns.set(key, row, value)? {
                account.column_made(Table::Nodes, key);
            }
        }
        if mode.stamped() {
            self.counts.nodes += 1;
            for label in &label_ids {
                self.count_label(*label, 1);
            }
        }
        if !self.indexes.is_empty() {
            self.index_created(raw)?;
        }
        Ok(mode.applied(|| Before::Absent, PendingVersion::Created))
    }

    fn create_edge(
        &mut self,
        id: EdgeId,
        (src, dst): (NodeId, NodeId),
        edge_type: &ArcStr,
        properties: &Properties,
        mode: Mode,
        mut chunk: Option<&mut ChunkEntries>,
    ) -> Result<Applied, ApplyError> {
        let raw = id.as_u64();
        // The ends are looked up first, so the edge's row group is looked up
        // once; a taken id is still refused before a missing end.
        let mut missing_end = None;
        for end in [src, dst] {
            if !self.node_visible(end.as_u64(), mode.read)? {
                missing_end = Some(end);
                break;
            }
        }
        let (index, row) = locate(raw);
        let Self {
            edges,
            edge_types,
            keys,
            account,
            ..
        } = &mut *self;
        let entry = edges.entry(index);
        if let Entry::Occupied(group) = &entry {
            let group = group.get();
            debug_assert_eq!(group.index, index, "an edge group under another key");
            if group.taken(row)? {
                return Err(ApplyError::Exists(Entity::Edge(id)));
            }
        }
        if let Some(end) = missing_end {
            return Err(ApplyError::Missing(Entity::Node(end)));
        }
        let (type_id, grown) = edge_types.get_or_create_counted(edge_type);
        account.grown(Line::EdgeTypes, grown);
        let values = key_ids_in(keys, account, properties);
        let group = entry.or_insert_with(|| EdgeGroup::new(index));
        group.versions_mut()?.set_created(row, mode.stamp);
        if mode.stamped() {
            group.marks.rows.mark(row);
        }
        group.set_ends(row, src.as_u64(), dst.as_u64(), type_id)?;
        for (key, value) in values {
            if group.columns.set(key, row, value)? {
                account.column_made(Table::Edges, key);
            }
        }
        for (node, other, outgoing) in self.kept_ends(src.as_u64(), dst.as_u64()) {
            let adjacent = Adjacent {
                edge_type: type_id,
                other,
                edge: raw,
            };
            if let Some(chunk) = chunk.as_deref_mut() {
                // The chunk's entries go to the lists at its end (`push_chunk`).
                chunk[usize::from(outgoing)].push((node, adjacent));
                continue;
            }
            let (group, row) = locate(node);
            let group = self
                .node_group_mut(group)
                .ok_or_else(|| ApplyError::Missing(Entity::Node(NodeId::new(node))))?;
            group.adjacency_mut(outgoing)?.push(row, adjacent);
            if mode.stamped() {
                group.marks.mark_adjacency(outgoing);
            }
        }
        if mode.stamped() {
            self.counts.edges += 1;
            self.count_edge_type(type_id, 1);
        }
        Ok(mode.applied(|| Before::Absent, PendingVersion::Created))
    }

    fn delete_node(&mut self, id: NodeId, mode: Mode) -> Result<Applied, ApplyError> {
        let raw = id.as_u64();
        let Some((group, row)) = self.node(raw)? else {
            return mode.writer.unseen(Entity::Node(id));
        };
        let version = group.version(row)?;
        if !version.visible(mode.read) {
            return mode.writer.unseen(Entity::Node(id));
        }
        if version.deleted != ABSENT {
            // Another transaction deletes it: the claims never let two.
            return Err(ApplyError::Missing(Entity::Node(id)));
        }
        if self.sees_an_edge_of(raw, mode.read)? {
            return Err(ApplyError::HasEdges(id));
        }
        let labels = group.labels_of(row)?;
        let image = if mode.images {
            self.node_image(raw)?
        } else {
            None
        };
        let Some((group, row)) = self.node_mut(raw)? else {
            return Err(ApplyError::Missing(Entity::Node(id)));
        };
        group.versions_mut()?.set_deleted(row, mode.stamp);
        if mode.stamped() {
            group.marks.rows.mark(row);
        }
        if mode.stamped() {
            self.counts.nodes -= 1;
            for label in labels {
                self.count_label(label, -1);
            }
        }
        Ok(mode.applied(
            || Before::Node(Box::new(image.expect("the image of a node it read"))),
            mode.version_of(version.created),
        ))
    }

    fn delete_edge(&mut self, id: EdgeId, mode: Mode) -> Result<Applied, ApplyError> {
        let raw = id.as_u64();
        let Some((group, row)) = self.edge(raw)? else {
            return mode.writer.unseen(Entity::Edge(id));
        };
        let version = group.version(row)?;
        if !version.visible(mode.read) {
            return mode.writer.unseen(Entity::Edge(id));
        }
        if version.deleted != ABSENT {
            return Err(ApplyError::Missing(Entity::Edge(id)));
        }
        let (_, _, type_id) = group.ends(row)?;
        let image = if mode.images {
            self.edge_image(raw)?
        } else {
            None
        };
        let Some((group, row)) = self.edge_mut(raw)? else {
            return Err(ApplyError::Missing(Entity::Edge(id)));
        };
        group.versions_mut()?.set_deleted(row, mode.stamp);
        if mode.stamped() {
            self.counts.edges -= 1;
            self.count_edge_type(type_id, -1);
            self.mark_op(&DataOp::DeleteEdge { id });
        }
        Ok(mode.applied(
            || Before::Edge(Box::new(image.expect("the image of an edge it read"))),
            mode.version_of(version.created),
        ))
    }
}

impl Inner {
    /// Applies `op` as `mode` writes.
    fn apply_op(&mut self, op: &DataOp, mode: Mode) -> Result<Applied, ApplyError> {
        match op {
            DataOp::CreateNode {
                id,
                labels,
                properties,
            } => self.create_node(*id, labels, properties, mode),
            DataOp::CreateEdge {
                id,
                src,
                dst,
                edge_type,
                properties,
            } => self.create_edge(*id, (*src, *dst), edge_type, properties, mode, None),
            DataOp::DeleteNode { id } => self.delete_node(*id, mode),
            DataOp::DeleteEdge { id } => self.delete_edge(*id, mode),
            DataOp::SetNodeProperty { id, key, value } => {
                self.write_value(Entity::Node(*id), key, Some(value), mode)
            }
            DataOp::RemoveNodeProperty { id, key } => {
                self.write_value(Entity::Node(*id), key, None, mode)
            }
            DataOp::SetEdgeProperty { id, key, value } => {
                self.write_value(Entity::Edge(*id), key, Some(value), mode)
            }
            DataOp::RemoveEdgeProperty { id, key } => {
                self.write_value(Entity::Edge(*id), key, None, mode)
            }
            DataOp::AddNodeLabel { id, label } => self.write_label(*id, label, true, mode),
            DataOp::RemoveNodeLabel { id, label } => self.write_label(*id, label, false, mode),
            DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. } => Err(refuse_triple(op)),
        }
    }

    /// Checks every create of a chunk (see `check_chunk`) as its own apply
    /// would, before any of them is written: an id below the largest, not
    /// taken, not twice in the chunk, and an edge's ends seen by the writer.
    /// The ends are looked up once each: the chunk creates no node they could
    /// meet, and the lock is held from here to the last write.
    fn check_chunk_rows(&self, ops: &[DataOp], read: Read) -> Result<(), ApplyError> {
        let mut ids = Vec::with_capacity(ops.len());
        // A chunk of edges names about as many ends as edges: room for them at once.
        let ends = if matches!(ops.first(), Some(DataOp::CreateEdge { .. })) {
            ops.len()
        } else {
            0
        };
        let mut seen_ends = FxHashSet::with_capacity_and_hasher(ends, Default::default());
        for op in ops {
            refuse_the_largest_id(op)?;
            match op {
                DataOp::CreateNode { id, .. } => {
                    if self.row_taken(Table::Nodes, id.as_u64())? {
                        return Err(ApplyError::Exists(Entity::Node(*id)));
                    }
                    ids.push(id.as_u64());
                }
                DataOp::CreateEdge { id, src, dst, .. } => {
                    if self.row_taken(Table::Edges, id.as_u64())? {
                        return Err(ApplyError::Exists(Entity::Edge(*id)));
                    }
                    for end in [src, dst] {
                        // Seen first here: on `Err` the set goes with the chunk.
                        if seen_ends.insert(*end) && !self.node_visible(end.as_u64(), read)? {
                            return Err(ApplyError::Missing(Entity::Node(*end)));
                        }
                    }
                    ids.push(id.as_u64());
                }
                _ => return check_chunk(std::slice::from_ref(op)),
            }
        }
        if !ids.is_sorted_by(|a, b| a < b) {
            ids.sort_unstable();
            if let Some(twice) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
                return Err(ApplyError::Exists(match ops[0] {
                    DataOp::CreateNode { .. } => Entity::Node(NodeId::new(twice[0])),
                    _ => Entity::Edge(EdgeId::new(twice[0])),
                }));
            }
        }
        Ok(())
    }

    /// What admission takes for a chunk: its values' bytes, the decoded bytes
    /// of the cold columns they go to (each column once, as the first create
    /// thaws it for the rest), and whether it may grow the index buffers.
    fn chunk_admission(&self, ops: &[DataOp]) -> (usize, usize, bool) {
        // A row at a time, the bracket counts a row's structure within 64 ops, and the
        // grant's step covers that; a chunk admits its structure with its values.
        let payload = ops
            .iter()
            .map(|op| op.payload_bytes() + structure_bytes(op))
            .sum();
        let indexes = ops.iter().any(|op| self.may_grow_indexes(op));
        if !self.account.holds_cold() {
            return (payload, 0, indexes);
        }
        let mut thawed = FxHashSet::default();
        let mut thaw = 0;
        for op in ops {
            let (nodes, raw, properties) = match op {
                DataOp::CreateNode { id, properties, .. } => (true, id.as_u64(), properties),
                DataOp::CreateEdge { id, properties, .. } => (false, id.as_u64(), properties),
                _ => continue,
            };
            let group = locate(raw).0;
            let columns = if nodes {
                self.nodes.get(&group).map(|group| &group.columns)
            } else {
                self.edges.get(&group).map(|group| &group.columns)
            };
            for (key, _) in properties {
                if let (Some(columns), Some(key)) = (columns, self.keys.get_id(key.as_str()))
                    && thawed.insert((nodes, group, key))
                {
                    thaw += columns.thaw_bytes(key);
                }
            }
        }
        (payload, thaw, indexes)
    }

    /// Writes one create of a chunk, an edge's adjacency into `chunk`.
    fn create_in_chunk(
        &mut self,
        op: &DataOp,
        mode: Mode,
        chunk: &mut ChunkEntries,
    ) -> Result<Applied, ApplyError> {
        match op {
            DataOp::CreateNode {
                id,
                labels,
                properties,
            } => self.create_node(*id, labels, properties, mode),
            DataOp::CreateEdge {
                id,
                src,
                dst,
                edge_type,
                properties,
            } => self.create_edge(*id, (*src, *dst), edge_type, properties, mode, Some(chunk)),
            _ => check_chunk(std::slice::from_ref(op)).map(|()| Applied::Unchanged),
        }
    }

    /// Puts a chunk's adjacency entries in its nodes' lists: per direction,
    /// ordered by [`order_entries`], one run per node row group, each group
    /// taken into the bracket right before its lists change (see
    /// [`Adjacency::push_run`]).
    fn push_chunk(&mut self, chunk: &mut ChunkEntries, mode: Mode) -> Result<(), ApplyError> {
        let mut rows = Vec::new();
        for (direction, entries) in chunk.iter_mut().enumerate() {
            let outgoing = direction == 1;
            let sorted = order_entries(entries);
            for run in entries.chunk_by(|a, b| locate(a.0).0 == locate(b.0).0) {
                let index = locate(run[0].0).0;
                self.touch(Touched {
                    nodes: [Some(index), None],
                    edge: None,
                });
                // Only ends `create_edge` saw are in a chunk: a missing group is a corrupt store.
                let group = self
                    .node_group_mut(index)
                    .ok_or_else(|| ApplyError::Missing(Entity::Node(NodeId::new(run[0].0))))?;
                rows.clear();
                rows.extend(run.iter().map(|(node, entry)| (locate(*node).1, *entry)));
                group.adjacency_mut(outgoing)?.push_run(&rows, sorted);
                if mode.stamped() {
                    group.marks.mark_adjacency(outgoing);
                }
            }
        }
        Ok(())
    }
}

/// The bytes a created node's row adds besides its values' own bytes, at most: its
/// version and its labels (checked by
/// `account::tests::a_chunk_adds_no_more_structure_than_admission_takes`).
pub(super) const NODE_ROW_BYTES: usize = 32;

/// The bytes a created edge's row adds besides its values' own bytes, at most: its
/// version, its ends and type, and in each adjacency direction a new delta row (a map
/// slot with the map's room to grow, and a list's first room for four entries).
pub(super) const EDGE_ROW_BYTES: usize = 512;

/// The bytes a value adds to its column besides its own bytes, at most: its slot, and a
/// string's header.
pub(super) const VALUE_BYTES: usize = 32;

/// The bytes a create adds besides its values' own bytes ([`DataOp::payload_bytes`]), at
/// most, which a chunk's admission takes for it: what a row at a time is counted for
/// within a bracket of 64 ops, and the grant's step covers. Not the offsets a row group's
/// lists pad for rows below a new one, once per group, which neither path admits.
pub(super) fn structure_bytes(op: &DataOp) -> usize {
    match op {
        DataOp::CreateNode { properties, .. } => NODE_ROW_BYTES + properties.len() * VALUE_BYTES,
        DataOp::CreateEdge { properties, .. } => EDGE_ROW_BYTES + properties.len() * VALUE_BYTES,
        _ => 0,
    }
}

/// A chunk's adjacency entries, (node, entry), incoming at 0 and outgoing
/// at 1: written to the lists at the chunk's end, a run per row group.
type ChunkEntries = [Vec<(u64, Adjacent)>; 2];

/// Orders one direction's entries of a chunk for [`Adjacency::push_run`], and says
/// whether they are now sorted by node and then by entry. Entries already in node order
/// sort each node's run, a degree's worth. Entries of one node row group in any other
/// order stay as they are: they go to the delta, whose merge sorts each row itself.
/// Entries across groups are sorted whole, which groups them.
fn order_entries(entries: &mut [(u64, Adjacent)]) -> bool {
    if entries.is_sorted_by_key(|(node, _)| *node) {
        for run in entries.chunk_by_mut(|a, b| a.0 == b.0) {
            run.sort_unstable();
        }
        return true;
    }
    let first = locate(entries[0].0).0;
    if entries.iter().all(|(node, _)| locate(*node).0 == first) {
        return false;
    }
    entries.sort_unstable();
    true
}

/// Refuses a create at the largest id: the next id is one past the largest,
/// and the last id has none, so it is refused before anything of it is
/// stored.
fn refuse_the_largest_id(op: &DataOp) -> Result<(), ApplyError> {
    let (what, raw) = match op {
        DataOp::CreateNode { id, .. } => ("node", id.as_u64()),
        DataOp::CreateEdge { id, .. } => ("edge", id.as_u64()),
        _ => return Ok(()),
    };
    if raw == u64::MAX {
        return Err(ApplyError::Refused(format!(
            "{what} id {raw}: the largest id leaves no next one"
        )));
    }
    Ok(())
}

impl RowGroupStore {
    /// Applies `op` as `writer` once: admitted first (a refusal changes
    /// nothing), counted, and the account settled after.
    fn apply_once(
        &self,
        op: &DataOp,
        writer: Writer,
        admission: Room,
    ) -> Result<Attempt<Applied>, ApplyError> {
        let mode = Mode::of(writer, self.keeps_history())?;
        self.refuse_if_dropped()?;
        refuse_the_largest_id(op)?;
        let (applied, moved) = {
            let mut inner = self.inner.write();
            // Every part the op touches is in memory before it changes
            // anything (#713): else the part loads and the op runs again.
            if let Some(missing) = inner.missing_for(op) {
                return Ok(Attempt::Load(missing));
            }
            // Admitted before any change, so a refusal changes nothing.
            if mode.refusable() {
                let payload = op.payload_bytes();
                let thaw = inner.thaw_bytes(op);
                let indexes = inner.may_grow_indexes(op);
                inner
                    .account
                    .admit(payload, thaw, indexes, admission)
                    .map_err(|Needed(bytes)| ApplyError::Memory(bytes))?;
            }
            // Counted when the bracket closes: at the commit or the rollback
            // of a transaction's writes, at once for a write stamped at once.
            inner.touch(Touched::of(op));
            let applied = {
                let inner = &mut *inner;
                let applied = inner.apply_op(op, mode);
                // Listed also when the op failed: one that failed halfway may
                // have stamped its vector, and a vector listed with nothing in
                // it leaves the list at the next collect.
                if !matches!(applied, Ok(Applied::Unchanged)) {
                    // A replay that keeps nothing lists what it left for a
                    // collect all the same (`stale_bounds`).
                    if let Some((table, raw)) = mode.lists(op).or_else(|| inner.left_stale(op)) {
                        if inner.list(table, raw) {
                            self.note_listed();
                        }
                        // Stamped at once: what it kept or stamped waits for a
                        // reader before its epoch alone.
                        if mode.stamped() {
                            self.note_settled(1);
                        }
                    }
                    // Stamped at once, readers see it now: the writes mark what
                    // they change for the next checkpoint as they apply it; one
                    // that failed halfway marks all its op names.
                    if mode.stamped() && applied.is_err() {
                        inner.mark_op(op);
                    }
                }
                applied
            };
            if mode.stamped() {
                inner.close_bracket();
            }
            let applied = applied?;
            // Under the lock: a reader that holds it finds the counts and
            // the epoch they count up to together (`counts_answer`).
            if let Some(epoch) = mode.epoch {
                self.sync_epoch(epoch);
            }
            // An immediate write commits as it applies: a count it moved far
            // enough replans what was planned from it. A replay's moves are
            // anchored once the open ends (`anchor_plan_statistics`).
            let moved =
                matches!(writer, Writer::Immediate { .. }) && inner.counts.plan_statistics_moved();
            (applied, moved)
        };
        self.note_plan_statistics(moved);
        match op {
            DataOp::CreateNode { id, .. } => {
                self.next_node_id
                    .fetch_max(id.as_u64() + 1, Ordering::AcqRel);
            }
            DataOp::CreateEdge { id, .. } => {
                self.next_edge_id
                    .fetch_max(id.as_u64() + 1, Ordering::AcqRel);
            }
            _ => {}
        }
        Ok(Attempt::Done(applied))
    }

    /// Applies a chunk of creates (see [`GraphBackend::apply_chunk`]) once,
    /// under one hold of the lock: every row checked and the chunk admitted
    /// before the first write, so a refusal or a bad row changes nothing;
    /// each create then applies and is listed as [`apply_once`](Self::apply_once)
    /// applies it, and the chunk's adjacency goes to the lists at its end.
    fn apply_chunk_once(&self, ops: &[DataOp], writer: Writer) -> Result<Attempt<()>, ApplyError> {
        let mode = Mode::of(writer, self.keeps_history())?;
        self.refuse_if_dropped()?;
        let moved = {
            let mut inner = self.inner.write();
            // As `apply_once`: every op's parts in memory before the first write.
            if let Some(missing) = ops.iter().find_map(|op| inner.missing_for(op)) {
                return Ok(Attempt::Load(missing));
            }
            inner.check_chunk_rows(ops, mode.read)?;
            if mode.refusable() {
                let (payload, thaw, indexes) = inner.chunk_admission(ops);
                inner
                    .account
                    .admit(payload, thaw, indexes, Room::Refusable)
                    .map_err(|Needed(bytes)| ApplyError::Memory(bytes))?;
            }
            let inner = &mut *inner;
            let mut chunk = ChunkEntries::default();
            let mut applied = Ok(());
            for op in ops {
                inner.touch(Touched::of(op));
                let created = inner.create_in_chunk(op, mode, &mut chunk);
                if let Some((table, raw)) = mode.lists(op)
                    && inner.list(table, raw)
                {
                    self.note_listed();
                }
                if let Err(error) = created {
                    // Checked above, so a broken invariant; marked as a failed
                    // op of `apply_once` is.
                    if mode.stamped() {
                        inner.mark_op(op);
                    }
                    applied = Err(error);
                    break;
                }
            }
            if applied.is_ok() {
                applied = inner.push_chunk(&mut chunk, mode);
            }
            if mode.stamped() {
                self.note_settled(ops.len());
                inner.close_bracket();
            }
            applied?;
            if let Some(epoch) = mode.epoch {
                self.sync_epoch(epoch);
            }
            matches!(writer, Writer::Immediate { .. }) && inner.counts.plan_statistics_moved()
        };
        self.note_plan_statistics(moved);
        for op in ops {
            match op {
                DataOp::CreateNode { id, .. } => {
                    self.next_node_id
                        .fetch_max(id.as_u64() + 1, Ordering::AcqRel);
                }
                DataOp::CreateEdge { id, .. } => {
                    self.next_edge_id
                        .fetch_max(id.as_u64() + 1, Ordering::AcqRel);
                }
                _ => {}
            }
        }
        Ok(Attempt::Done(()))
    }

    /// Runs `attempt` until it meets no part on file: each part it names
    /// loads outside the store's lock, then it runs again, nothing changed
    /// before. Bounded: a part a concurrent eviction drops again after its
    /// load costs one more try, and a write that keeps losing its parts is
    /// refused instead of running on. `room` says whether the memory limit
    /// may refuse a load; it is asked only when a part loads, so a write
    /// that finds its parts in memory pays nothing for it.
    fn with_parts<T>(
        &self,
        room: impl Fn() -> Room,
        attempt: impl Fn() -> Result<Attempt<T>, ApplyError>,
    ) -> Result<T, ApplyError> {
        for _ in 0..MAX_PART_LOADS {
            match attempt()? {
                Attempt::Done(done) => return Ok(done),
                Attempt::Load(missing) => self.load_for_write(missing, room())?,
            }
        }
        Err(ApplyError::Refused(format!(
            "a write's parts left memory again {MAX_PART_LOADS} times while it loaded them"
        )))
    }

    /// Loads `missing` for a write, outside the store's lock.
    ///
    /// # Errors
    ///
    /// The memory limit's refusal ([`ApplyError::Limit`]), or the load's own
    /// error ([`ApplyError::Load`]): nothing changed.
    fn load_for_write(&self, missing: Missing, room: Room) -> Result<(), ApplyError> {
        self.load(missing, room)
            .map_err(|error| match error.limit_refusal() {
                Some(refusal) => ApplyError::Limit(Box::new(refusal.clone())),
                None => ApplyError::Load(crate::graph::apply::LoadFailure::new(error)),
            })
    }

    /// Runs `attempt` with a refusable admission; when the memory limit
    /// refuses it before any change, frees what it can outside the store's
    /// lock and runs it once more, with `retry`'s admission: refusable, or
    /// forced for a delete, which the limit never refuses (see `account`).
    fn with_room<T>(
        &self,
        retry: impl Fn() -> Room,
        attempt: impl Fn(Room) -> Result<T, ApplyError>,
    ) -> Result<T, ApplyError> {
        match attempt(Room::Refusable) {
            Err(ApplyError::Memory(needed)) => {
                let Some(manager) = self.memory_manager() else {
                    return Err(ApplyError::Memory(needed));
                };
                // Asked only after a refusal: a write the limit admits pays
                // nothing for it.
                let retry = retry();
                if !manager.make_room(needed) && retry == Room::Refusable {
                    return Err(memory_refused(manager, needed));
                }
                match attempt(retry) {
                    Err(ApplyError::Memory(needed)) => Err(memory_refused(manager, needed)),
                    applied => applied,
                }
            }
            applied => applied,
        }
    }
}

/// What one try of a write did: it ran, or it met a part on file and changed
/// nothing.
enum Attempt<T> {
    /// It ran.
    Done(T),
    /// Load this part and run it again.
    Load(Missing),
}

/// The loads one write may make: every part an op names is one load, and the
/// vector index's superset names a part per row group holding the label.
const MAX_PART_LOADS: usize = 1 << 16;

/// The refusal of `needed` more bytes against the memory limit.
fn memory_refused(manager: &BufferManager, needed: usize) -> ApplyError {
    ApplyError::Limit(Box::new(manager.refusal(LimitBound::MemoryLimit, needed)))
}

/// Label ids for `labels` in `dictionary`, ascending without repeats,
/// created as needed; what the dictionary grew by goes to `account`. Takes
/// the fields, not the store, so a create can name its labels while it
/// holds its row group.
fn label_ids_in(
    dictionary: &mut NameDictionary,
    account: &mut StoreAccount,
    labels: &Labels,
) -> Vec<u32> {
    let mut grown = 0;
    let mut ids: Vec<u32> = labels
        .iter()
        .map(|label| {
            let (id, bytes) = dictionary.get_or_create_counted(label);
            grown += bytes;
            id
        })
        .collect();
    account.grown(Line::Labels, grown);
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Key ids for `properties` in `dictionary`, created as needed (see
/// [`label_ids_in`]); a null is no value (#412 decision Q8), so it is left
/// out.
fn key_ids_in<'a>(
    dictionary: &mut NameDictionary,
    account: &mut StoreAccount,
    properties: &'a Properties,
) -> Vec<(u32, &'a Value)> {
    let mut grown = 0;
    let ids = properties
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| {
            let (id, bytes) = dictionary.get_or_create_counted(key.as_str());
            grown += bytes;
            (id, value)
        })
        .collect();
    account.grown(Line::Keys, grown);
    ids
}

/// The parts of one row group a value write changes: the columns, the row,
/// the creator's stamp and the checkpoint marks.
type ValueTarget<'a> = (&'a mut Columns, usize, u64, &'a mut Marks);

/// The columns, the row, the creator's stamp and the checkpoint marks of
/// the node or edge `read` sees, in one lookup of its row group; `None`
/// when `read` does not see it. Takes the tables, not the store, so a write
/// can name its key while it holds them.
fn seen_columns<'a>(
    nodes: &'a mut BTreeMap<u64, NodeGroup>,
    edges: &'a mut BTreeMap<u64, EdgeGroup>,
    entity: Entity,
    read: Read,
) -> Result<Option<ValueTarget<'a>>, ApplyError> {
    grafeo_common::work::count(grafeo_common::work::Work::RowGroupLookup, 1);
    match entity {
        Entity::Node(id) => {
            let (index, row) = locate(id.as_u64());
            let Some(group) = nodes.get_mut(&index) else {
                return Ok(None);
            };
            debug_assert_eq!(group.index, index, "a node group under another key");
            if !group.versions()?.visible(row, read) {
                return Ok(None);
            }
            let created = group.version(row)?.created;
            Ok(Some((&mut group.columns, row, created, &mut group.marks)))
        }
        Entity::Edge(id) => {
            let (index, row) = locate(id.as_u64());
            let Some(group) = edges.get_mut(&index) else {
                return Ok(None);
            };
            debug_assert_eq!(group.index, index, "an edge group under another key");
            if !group.versions()?.visible(row, read) {
                return Ok(None);
            }
            let created = group.version(row)?.created;
            Ok(Some((&mut group.columns, row, created, &mut group.marks)))
        }
    }
}

/// The table of `entity`.
fn table_of(entity: Entity) -> Table {
    match entity {
        Entity::Node(_) => Table::Nodes,
        Entity::Edge(_) => Table::Edges,
    }
}

impl GraphBackend for RowGroupStore {
    fn reserve_node_ids(&self, count: u64) -> Result<Range<u64>, ApplyError> {
        reserve(&self.next_node_id, count, "node")
    }

    fn reserve_edge_ids(&self, count: u64) -> Result<Range<u64>, ApplyError> {
        reserve(&self.next_edge_id, count, "edge")
    }

    /// Applies `op` once; when the memory limit refuses it before any
    /// change, frees what it can outside the store's lock and applies it once
    /// more (see `account`). A delete is never refused: its part loads and
    /// its retry take what it needs past the limit, after asking for room.
    fn apply(&self, op: &DataOp, writer: Writer) -> Result<Applied, ApplyError> {
        let room = || match op {
            DataOp::DeleteNode { .. } | DataOp::DeleteEdge { .. } => Room::Forced,
            _ => Room::of(writer),
        };
        let applied = self.with_parts(room, || {
            self.with_room(room, |admission| self.apply_once(op, writer, admission))
        });
        // Returned as it is: an `Applied` moved out and wrapped again costs
        // every write a copy of it (Callgrind, store_apply rows).
        if applied.is_ok() && op.holds_point() {
            self.mark_points();
        }
        applied
    }

    /// Checks every row and admits the whole chunk before its first write,
    /// so on `Err` nothing of the chunk changed; then applies the rows in one
    /// hold of the lock, and their adjacency at the end, a run per row group
    /// and direction. A refusal by the memory limit frees what it can and
    /// tries the chunk once more, as [`apply`](GraphBackend::apply) does.
    fn apply_chunk(&self, ops: &[DataOp], writer: Writer) -> Result<(), ApplyError> {
        check_chunk(ops)?;
        if matches!(writer, Writer::Transaction { .. }) {
            // A bulk write's rows, as `apply_bulk_row` takes them.
            for op in ops {
                check_bulk_row(op, writer)?;
            }
        }
        self.with_parts(
            || Room::of(writer),
            || self.with_room(|| Room::Refusable, |_| self.apply_chunk_once(ops, writer)),
        )?;
        if ops.iter().any(DataOp::holds_point) {
            self.mark_points();
        }
        Ok(())
    }

    /// The row-group store's pending versions need no opening: the handle
    /// names them.
    fn begin(
        &self,
        transaction: TransactionId,
        snapshot: EpochId,
    ) -> Result<BackendTransaction, ApplyError> {
        pending_stamp(transaction)?;
        Ok(BackendTransaction::new(transaction, snapshot))
    }

    /// Stamps the pending versions the changes name with `epoch`; the
    /// statistics counters and dirty marks take the changes.
    fn commit(
        &self,
        transaction: BackendTransaction,
        entries: &mut dyn Iterator<Item = &Change>,
        epoch: EpochId,
    ) -> Result<(), ApplyError> {
        let pending = pending_stamp(transaction.id())?;
        let at = epoch.as_u64();
        let moved = {
            let mut inner = self.inner.write();
            // The writes' bracket closes first. A commit stamps the versions
            // its writes made, in place, and grows no part but the counts'
            // lists and the checkpoint marks, which it counts where they grow:
            // it needs no bracket (a debug build checks it brackets to the
            // same).
            inner.close_bracket();
            #[cfg(debug_assertions)]
            let entries: Vec<&Change> = entries.collect();
            #[cfg(debug_assertions)]
            let check = inner.commit_check(&entries);
            #[cfg(debug_assertions)]
            let entries = &mut entries.iter().copied();
            let mut settled = 0;
            let mut stamped = Ok(());
            for change in entries {
                // Marked also when the stamp fails: what it stamped is seen.
                match change {
                    Change::Data { op, before, .. } => {
                        settled += 1;
                        stamped = inner.stamp_op(op, before, pending, at);
                        let (nodes, edges) = inner.mark_op(op);
                        inner.account.grown(Line::NodeTables, nodes);
                        inner.account.grown(Line::EdgeTables, edges);
                    }
                    Change::Bulk(range) => {
                        settled += bulk_vectors(range);
                        inner.stamp_bulk(range, pending, at)?;
                        inner.mark_bulk(range);
                    }
                    // An RDF graph operation is the RDF store's; a commit
                    // passes a backend only the entries of its own graphs.
                    Change::RdfGraph { .. } => {}
                }
                if stamped.is_err() {
                    break;
                }
            }
            #[cfg(debug_assertions)]
            inner.check_commit(&check);
            inner.settle();
            // Counted also when a stamp failed halfway: what it stamped
            // waits for the collect like the rest.
            self.note_settled(settled);
            stamped?;
            // Under the lock, as `apply` moves it.
            self.sync_epoch(epoch);
            // A count the commit moved far enough replans what was planned
            // from it.
            inner.counts.plan_statistics_moved()
        };
        self.note_plan_statistics(moved);
        Ok(())
    }

    fn rollback(
        &self,
        transaction: BackendTransaction,
        entries: &mut dyn DoubleEndedIterator<Item = &Change>,
    ) -> Result<(), ApplyError> {
        self.undo(transaction.id(), entries)
    }

    /// Undoes the changes since the savepoint, as a rollback does; the
    /// pending versions before it stay the transaction's.
    fn rollback_to(
        &self,
        transaction: BackendTransaction,
        _savepoint: ChangeMark,
        changes_since: &mut dyn DoubleEndedIterator<Item = &Change>,
    ) -> Result<(), ApplyError> {
        self.undo(transaction.id(), changes_since)
    }

    /// Collects the row groups the writes since the last collect listed,
    /// in the root and every named graph.
    fn collect(&self, horizon: EpochId) {
        self.gc_versions_after_write(horizon);
    }

    /// Nothing: as a backend of one's own the row-group store is in memory
    /// (a database file checkpoints it itself, without this contract).
    fn durable_epoch(&self) -> EpochId {
        EpochId::INITIAL
    }

    /// Keeps nothing across a restart: the log keeps every commit.
    fn flush(&self, _epoch: EpochId) -> Result<(), ApplyError> {
        Ok(())
    }
}

impl RowGroupStore {
    /// Undoes `transaction`'s `entries`, last to first: drops the version an
    /// entry created, writes the before-image back into one it replaced; a
    /// bulk range drops its pending ids. Every part the undo reads is in
    /// memory before it changes anything, loaded as a write's are (#713) but
    /// whatever the memory limit: a rollback must not fail.
    fn undo(
        &self,
        transaction: TransactionId,
        entries: &mut dyn DoubleEndedIterator<Item = &Change>,
    ) -> Result<(), ApplyError> {
        let pending = pending_stamp(transaction)?;
        let entries: Vec<&Change> = entries.collect();
        self.with_parts(|| Room::Forced, || self.undo_once(pending, &entries))
    }

    /// Undoes `entries` once, or names a part on file and changes nothing.
    fn undo_once(&self, pending: u64, entries: &[&Change]) -> Result<Attempt<()>, ApplyError> {
        let mut inner = self.inner.write();
        if let Some(missing) = entries
            .iter()
            .find_map(|change| inner.missing_for_undo(change, pending))
        {
            return Ok(Attempt::Load(missing));
        }
        let mut undone = Ok(());
        for change in entries.iter().rev() {
            match change {
                Change::Data {
                    op,
                    before,
                    version,
                    ..
                } => {
                    inner.touch(Touched::of(op));
                    undone = inner.undo_op(op, before, *version, pending);
                }
                Change::Bulk(range) => undone = inner.undo_bulk(range, pending),
                // The RDF store's, never a backend's (see `commit`).
                Change::RdfGraph { .. } => {}
            }
            if undone.is_err() {
                break;
            }
        }
        inner.close_bracket();
        self.stale_bounds.note_undo();
        undone.map(Attempt::Done)
    }
}

impl Inner {
    /// The columns, the row and the creator's stamp of a node or an edge
    /// the store holds, with its row group's checkpoint marks.
    fn columns_mut(
        &mut self,
        entity: Entity,
    ) -> Result<(&mut Columns, usize, u64, &mut Marks), ApplyError> {
        // Commit and undo call it on rows their transaction wrote: `Missing` is a corrupt store.
        match entity {
            Entity::Node(id) => {
                let Some((group, row)) = self.node_mut(id.as_u64())? else {
                    return Err(ApplyError::Missing(entity));
                };
                let created = group.version(row)?.created;
                Ok((&mut group.columns, row, created, &mut group.marks))
            }
            Entity::Edge(id) => {
                let Some((group, row)) = self.edge_mut(id.as_u64())? else {
                    return Err(ApplyError::Missing(entity));
                };
                let created = group.version(row)?.created;
                Ok((&mut group.columns, row, created, &mut group.marks))
            }
        }
    }

    /// Sets (`Some`) or removes (`None`) a value of a node or an edge. A set
    /// to null removes the value (#412 decision Q8); one of a value the
    /// entity lacks changes nothing, also in replay, where a property set
    /// always applies.
    fn write_value(
        &mut self,
        entity: Entity,
        key: &PropertyKey,
        value: Option<&Value>,
        mode: Mode,
    ) -> Result<Applied, ApplyError> {
        let set = value.is_some();
        let value = value.filter(|value| !value.is_null());
        // A node's indexes need the value the write replaces.
        let indexed = matches!(entity, Entity::Node(_)) && !self.indexes.is_empty();
        let Self {
            nodes,
            edges,
            keys,
            account,
            ..
        } = &mut *self;
        let Some((columns, row, created, marks)) = seen_columns(nodes, edges, entity, mode.read)?
        else {
            return mode.writer.unseen(entity);
        };
        let absent = || match mode.writer {
            Writer::Replay { .. } if set => Ok(Applied::Committed),
            _ => mode.writer.no_op(ApplyError::Missing(entity)),
        };
        let key = match value {
            Some(_) => {
                let (key, grown) = keys.get_or_create_counted(key.as_str());
                account.grown(Line::Keys, grown);
                key
            }
            None => match keys.get_id(key.as_str()) {
                Some(key) => key,
                None => return absent(),
            },
        };
        if mode.stamped() {
            marks.mark_key(key, row);
        }
        let old = if mode.images || value.is_none() || indexed {
            columns.get(key, row)?
        } else {
            None
        };
        if value.is_none() && old.is_none() {
            return absent();
        }
        let (version, made) = columns.write(key, row, value, mode.keeps(created))?;
        if made {
            account.column_made(table_of(entity), key);
        }
        if let (true, Entity::Node(id)) = (indexed, entity) {
            self.index_value(id.as_u64(), key, old.as_ref())?;
        }
        Ok(mode.applied(|| Before::Value(old), version))
    }

    /// Adds (`add`) or removes a node's label.
    fn write_label(
        &mut self,
        id: NodeId,
        label: &ArcStr,
        add: bool,
        mode: Mode,
    ) -> Result<Applied, ApplyError> {
        let raw = id.as_u64();
        // One lookup for the checks; a label is named only once they pass.
        let Some((group, row)) = self.node_seen(raw, mode.read)? else {
            return mode.writer.unseen(Entity::Node(id));
        };
        debug_assert!(group.versions()?.exists(row), "a row a reader sees exists");
        let named = self.label_id(label);
        if named.is_none() && !add {
            return mode.writer.no_op(ApplyError::Missing(Entity::Node(id)));
        }
        let has = match named {
            Some(label_id) => group.label(label_id)?.is_some_and(|rows| rows.get(row)),
            None => false,
        };
        if has == add {
            let error = if add {
                ApplyError::Exists(Entity::Node(id))
            } else {
                ApplyError::Missing(Entity::Node(id))
            };
            return mode.writer.no_op(error);
        }
        let created = group.version(row)?.created;
        let before = if mode.images {
            self.label_names(&group.labels_of(row)?)
        } else {
            Labels::new()
        };
        let label_id = match named {
            Some(label_id) => label_id,
            None => {
                let (label_id, grown) = self.labels.get_or_create_counted(label);
                self.account.grown(Line::Labels, grown);
                label_id
            }
        };
        let Some((group, row)) = self.node_mut(raw)? else {
            return Err(ApplyError::Missing(Entity::Node(id)));
        };
        let version = match mode.keeps(created) {
            Some((stamp, snapshot)) => {
                let labels = &group.labels;
                if group
                    .label_updates
                    .keep(row, stamp, snapshot, || kept_label_ids(labels, row))
                {
                    PendingVersion::Created
                } else {
                    PendingVersion::Replaced
                }
            }
            None => PendingVersion::Created,
        };
        group.put_label(label_id, row, add)?;
        if mode.stamped() {
            group.marks.mark_label(label_id, row);
            self.count_label(label_id, if add { 1 } else { -1 });
        }
        if !self.indexes.is_empty() {
            self.index_labels(raw, Some(label.as_str()))?;
        }
        Ok(mode.applied(|| Before::Labels(before), version))
    }

    /// Commits the kept value of `key` of a node or an edge that
    /// transaction `pending` wrote: its undo node gets epoch `at`. A row the
    /// transaction created has no node (no one else saw it).
    fn stamp_value(
        &mut self,
        entity: Entity,
        key: &PropertyKey,
        pending: u64,
        at: u64,
    ) -> Result<(), ApplyError> {
        let key = self.keys.get_id(key.as_str()).ok_or_else(|| {
            ApplyError::Refused(format!("property key {key} is not in the dictionary"))
        })?;
        let (columns, row, created, _) = self
            .columns_mut(entity)
            .map_err(|_| not_pending(entity, "value"))?;
        let kept = columns.stamp(key, row, pending, at)?;
        check_kept(entity, kept, created, pending, at, "value")
    }

    /// Commits one entry of transaction `pending` at epoch `at`.
    fn stamp_op(
        &mut self,
        op: &DataOp,
        before: &Before,
        pending: u64,
        at: u64,
    ) -> Result<(), ApplyError> {
        match op {
            DataOp::CreateNode { id, labels, .. } => {
                let label_ids = self.known_label_ids(labels)?;
                let (group, row) = self
                    .node_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(Entity::Node(*id), "create"))?;
                if group
                    .versions_mut()?
                    .commit_created(row..row + 1, pending, at)
                    .is_empty()
                {
                    return Err(not_pending(Entity::Node(*id), "create"));
                }
                self.counts.nodes += 1;
                for label in label_ids {
                    self.count_label(label, 1);
                }
            }
            DataOp::DeleteNode { id } => {
                let Before::Node(image) = before else {
                    return Err(misfit(op, before));
                };
                let label_ids = self.known_label_ids(&image.labels)?;
                let (group, row) = self
                    .node_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(Entity::Node(*id), "delete"))?;
                if group.versions_mut()?.deleted(row) != pending {
                    return Err(not_pending(Entity::Node(*id), "delete"));
                }
                group.versions_mut()?.set_deleted(row, at);
                self.counts.nodes -= 1;
                for label in label_ids {
                    self.count_label(label, -1);
                }
            }
            DataOp::CreateEdge { id, .. } => {
                let (group, row) = self
                    .edge_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(Entity::Edge(*id), "create"))?;
                let (_, _, type_id) = group.ends(row)?;
                if group
                    .versions_mut()?
                    .commit_created(row..row + 1, pending, at)
                    .is_empty()
                {
                    return Err(not_pending(Entity::Edge(*id), "create"));
                }
                self.counts.edges += 1;
                self.count_edge_type(type_id, 1);
            }
            DataOp::DeleteEdge { id } => {
                let (group, row) = self
                    .edge_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(Entity::Edge(*id), "delete"))?;
                let (_, _, type_id) = group.ends(row)?;
                if group.versions_mut()?.deleted(row) != pending {
                    return Err(not_pending(Entity::Edge(*id), "delete"));
                }
                group.versions_mut()?.set_deleted(row, at);
                self.counts.edges -= 1;
                self.count_edge_type(type_id, -1);
            }
            DataOp::AddNodeLabel { id, label } | DataOp::RemoveNodeLabel { id, label } => {
                let label_id = self.label_id(label).ok_or_else(|| {
                    ApplyError::Refused(format!("label {label} is not in the dictionary"))
                })?;
                let entity = Entity::Node(*id);
                let (group, row) = self
                    .node_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(entity, "label"))?;
                let created = group.version(row)?.created;
                let kept = group.label_updates.stamp(row, pending, at);
                check_kept(entity, kept, created, pending, at, "label")?;
                let delta = if matches!(op, DataOp::AddNodeLabel { .. }) {
                    1
                } else {
                    -1
                };
                self.count_label(label_id, delta);
            }
            DataOp::SetNodeProperty { id, key, .. } | DataOp::RemoveNodeProperty { id, key } => {
                self.stamp_value(Entity::Node(*id), key, pending, at)?;
            }
            DataOp::SetEdgeProperty { id, key, .. } | DataOp::RemoveEdgeProperty { id, key } => {
                self.stamp_value(Entity::Edge(*id), key, pending, at)?;
            }
            DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. } => {
                return Err(refuse_triple(op));
            }
        }
        Ok(())
    }

    /// Commits the rows transaction `pending` created in a bulk range, a
    /// vector at a time (change target R7; one constant stamp for a vector
    /// the transaction filled): the row groups the range has no rows in
    /// cost nothing, absent ids are skipped.
    fn stamp_bulk(&mut self, range: &BulkRange, pending: u64, at: u64) -> Result<(), ApplyError> {
        if range.ids.is_empty() {
            return Ok(());
        }
        let (first, _) = locate(range.ids.start);
        let (last, _) = locate(range.ids.end - 1);
        // The rows of the range in group `index`.
        let rows_in = |index: u64| {
            let base = index * ROWS_PER_GROUP;
            let start = range.ids.start.max(base) - base;
            let end = range.ids.end.min(base + ROWS_PER_GROUP) - base;
            usize::try_from(start).expect("a row below 65,536")
                ..usize::try_from(end).expect("a row count up to 65,536")
        };
        // What the counts' lists grew by, counted after the groups' loop.
        let mut grown = 0;
        let line = match range.table {
            Table::Nodes => Line::Labels,
            Table::Edges => Line::EdgeTypes,
        };
        match range.table {
            Table::Nodes => {
                for (index, group) in self.nodes.range_mut(first..=last) {
                    let runs = group
                        .versions_mut()?
                        .commit_created(rows_in(*index), pending, at);
                    let rows: usize = runs.iter().map(ExactSizeIterator::len).sum();
                    self.counts.nodes += i64::try_from(rows).expect("rows of a row group");
                    for (label, members) in group.label_bitmaps()? {
                        let labeled: usize =
                            runs.iter().map(|run| members.count_in(run.clone())).sum();
                        if labeled > 0 {
                            grown += self
                                .counts
                                .label(label, i64::try_from(labeled).expect("rows of a row group"));
                        }
                    }
                }
            }
            Table::Edges => {
                for (index, group) in self.edges.range_mut(first..=last) {
                    for run in group
                        .versions_mut()?
                        .commit_created(rows_in(*index), pending, at)
                    {
                        for row in run {
                            self.counts.edges += 1;
                            grown += self.counts.edge_type(group.ends(row)?.2, 1);
                        }
                    }
                }
            }
        }
        self.account.grown(line, grown);
        Ok(())
    }

    /// Takes a node row out whole, and first out of every index.
    fn remove_node_row(&mut self, raw: u64) -> Result<(), ApplyError> {
        if !self.indexes.is_empty() {
            self.unindex(raw)?;
        }
        if let Some((group, row)) = self.node_mut(raw)? {
            group.remove(row)?;
        }
        Ok(())
    }

    /// Takes an edge row out with its adjacency entries.
    pub(super) fn remove_edge_row(&mut self, raw: u64) -> Result<(), ApplyError> {
        let Some((group, row)) = self.edge_mut(raw)? else {
            return Ok(());
        };
        let (src, dst, _) = group.ends(row)?;
        group.remove(row)?;
        for (node, _, outgoing) in self.kept_ends(src, dst) {
            let (group, row) = locate(node);
            if let Some(group) = self.node_group_mut(group) {
                group.adjacency_mut(outgoing)?.remove(row, raw);
            }
        }
        Ok(())
    }

    /// Undoes one entry of transaction `pending`, which did `version` to the
    /// transaction's version of what it wrote.
    fn undo_op(
        &mut self,
        op: &DataOp,
        before: &Before,
        version: PendingVersion,
        pending: u64,
    ) -> Result<(), ApplyError> {
        match (op, before) {
            (DataOp::CreateNode { id, .. }, Before::Absent) => {
                let created = match self.node(id.as_u64())? {
                    Some((group, row)) => Some(group.version(row)?.created),
                    None => None,
                };
                if created != Some(pending) {
                    return Err(not_pending(Entity::Node(*id), "create"));
                }
                self.remove_node_row(id.as_u64())?;
            }
            (DataOp::CreateEdge { id, .. }, Before::Absent) => {
                let created = match self.edge(id.as_u64())? {
                    Some((group, row)) => Some(group.version(row)?.created),
                    None => None,
                };
                if created != Some(pending) {
                    return Err(not_pending(Entity::Edge(*id), "create"));
                }
                self.remove_edge_row(id.as_u64())?;
            }
            (DataOp::DeleteNode { id }, Before::Node(_)) => {
                let (group, row) = self
                    .node_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(Entity::Node(*id), "delete"))?;
                if group.versions_mut()?.deleted(row) != pending {
                    return Err(not_pending(Entity::Node(*id), "delete"));
                }
                group.versions_mut()?.set_deleted(row, ABSENT);
            }
            (DataOp::DeleteEdge { id }, Before::Edge(_)) => {
                let (group, row) = self
                    .edge_mut(id.as_u64())?
                    .ok_or_else(|| not_pending(Entity::Edge(*id), "delete"))?;
                if group.versions_mut()?.deleted(row) != pending {
                    return Err(not_pending(Entity::Edge(*id), "delete"));
                }
                group.versions_mut()?.set_deleted(row, ABSENT);
            }
            (
                DataOp::SetNodeProperty { id, key, .. } | DataOp::RemoveNodeProperty { id, key },
                Before::Value(old),
            ) => self.restore_value(Entity::Node(*id), key, old.as_ref(), version, pending)?,
            (
                DataOp::SetEdgeProperty { id, key, .. } | DataOp::RemoveEdgeProperty { id, key },
                Before::Value(old),
            ) => self.restore_value(Entity::Edge(*id), key, old.as_ref(), version, pending)?,
            (
                DataOp::AddNodeLabel { id, .. } | DataOp::RemoveNodeLabel { id, .. },
                Before::Labels(labels),
            ) => {
                let entity = Entity::Node(*id);
                let label_ids = self.known_label_ids(labels)?;
                // Undo runs newest first, so a node the transaction created is still here.
                let Some((group, row)) = self.node_mut(id.as_u64())? else {
                    return Err(ApplyError::Missing(entity));
                };
                // A replaced version keeps its node: the before-image is
                // the transaction's own labels. A created one gives back
                // what its node kept, unless the transaction created the
                // row and kept nothing.
                let restored = match version {
                    PendingVersion::Replaced => label_ids,
                    PendingVersion::Created => match group.label_updates.undo(row, pending) {
                        Some(kept) => kept.into_vec(),
                        None if group.version(row)?.created == pending => label_ids,
                        None => return Err(not_pending(entity, "label")),
                    },
                };
                group.set_labels(row, &restored)?;
                if !self.indexes.is_empty() {
                    self.index_labels(id.as_u64(), None)?;
                }
            }
            (DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. }, _) => {
                return Err(refuse_triple(op));
            }
            _ => return Err(misfit(op, before)),
        }
        Ok(())
    }

    /// Undoes a value write of transaction `pending`: a replaced version
    /// gets its before-image back (the transaction's own earlier value) and
    /// keeps its undo node; a created one gets what its node kept, and
    /// leaves the node, or its before-image when the transaction created
    /// the row and kept nothing. `Some` sets the value, `None` removes it.
    fn restore_value(
        &mut self,
        entity: Entity,
        key: &PropertyKey,
        old: Option<&Value>,
        version: PendingVersion,
        pending: u64,
    ) -> Result<(), ApplyError> {
        let key_id = self.keys.get_id(key.as_str()).ok_or_else(|| {
            ApplyError::Refused(format!("property key {key} is not in the dictionary"))
        })?;
        let indexed = matches!(entity, Entity::Node(_)) && !self.indexes.is_empty();
        let (columns, row, created, _) = self.columns_mut(entity)?;
        // The value undone, which the indexes may lose.
        let undone = if indexed {
            columns.get(key_id, row)?
        } else {
            None
        };
        match version {
            PendingVersion::Replaced => columns.restore(key_id, row, old)?,
            PendingVersion::Created => {
                if !columns.undo(key_id, row, pending)? {
                    if created != pending {
                        return Err(not_pending(entity, "value"));
                    }
                    columns.restore(key_id, row, old)?;
                }
            }
        }
        if let (true, Entity::Node(id)) = (indexed, entity) {
            self.index_value(id.as_u64(), key_id, undone.as_ref())?;
        }
        Ok(())
    }

    /// Whether transaction `pending` created row `raw` of `table`. A bulk
    /// range is recorded before its rows are in, so a write that could not
    /// load a part leaves ids without rows. A group whose versions are on file
    /// has no change, so none of the transaction's rows: nothing is loaded to
    /// tell. The lookups fail only with a part on file ([`Missing`]), and the
    /// match names it, so another error cannot pass for "not created".
    pub(super) fn created_by(&self, table: Table, raw: u64, pending: u64) -> bool {
        let created = match table {
            Table::Nodes => self
                .node(raw)
                .and_then(|found| found.map(|(group, row)| group.version(row)).transpose()),
            Table::Edges => self
                .edge(raw)
                .and_then(|found| found.map(|(group, row)| group.version(row)).transpose()),
        };
        match created {
            Ok(Some(version)) => version.created == pending,
            Ok(None) | Err(Missing { .. }) => false,
        }
    }

    /// Takes out the rows transaction `pending` created in a bulk range,
    /// last first; absent ids are skipped.
    fn undo_bulk(&mut self, range: &BulkRange, pending: u64) -> Result<(), ApplyError> {
        for raw in range.ids.clone().rev() {
            if !self.created_by(range.table, raw, pending) {
                continue;
            }
            match range.table {
                Table::Nodes => {
                    self.touch(Touched {
                        nodes: [Some(locate(raw).0), None],
                        edge: None,
                    });
                    self.remove_node_row(raw)?;
                }
                Table::Edges => {
                    if let Some((group, row)) = self.edge(raw)? {
                        let (src, dst, _) = group.ends(row)?;
                        let (src, dst) = (locate(src).0, locate(dst).0);
                        self.touch(Touched {
                            nodes: [Some(src), (dst != src).then_some(dst)],
                            edge: Some(locate(raw).0),
                        });
                        self.remove_edge_row(raw)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    /// A write the memory limit refuses `refusals` times, then applies; a
    /// third try fails the test, so a retry that never stops cannot hang it.
    fn tries(
        store: &RowGroupStore,
        retry: Room,
        needed: usize,
        refusals: usize,
    ) -> (Result<(), ApplyError>, Vec<Room>) {
        let admissions = RefCell::new(Vec::new());
        let result = store.with_room(
            || retry,
            |admission| {
                let mut seen = admissions.borrow_mut();
                assert!(seen.len() < 2, "a third try of one write");
                seen.push(admission);
                if seen.len() <= refusals {
                    Err(ApplyError::Memory(needed))
                } else {
                    Ok(())
                }
            },
        );
        (result, admissions.into_inner())
    }

    fn with_limit() -> RowGroupStore {
        let store = RowGroupStore::new();
        store.attach_memory(BufferManager::with_budget(64 << 20));
        store
    }

    /// Room exists: 1 byte; none can be made: more than the budget.
    const FITS: usize = 1;
    const NEVER_FITS: usize = usize::MAX / 4;

    /// A refused write is tried at most twice, whatever the manager answers,
    /// and a refusal of the second try is the limit's.
    #[test]
    fn a_write_refused_by_the_memory_limit_is_tried_at_most_twice() {
        use Room::{Forced, Refusable};
        let store = with_limit();
        let limit = |result: &Result<(), ApplyError>| matches!(result, Err(ApplyError::Limit(_)));

        // Room was made, and the retry is refused again.
        let (result, seen) = tries(&store, Refusable, FITS, usize::MAX);
        assert!(limit(&result), "{result:?}");
        assert_eq!(seen, [Refusable, Refusable]);

        // A forced retry without room, refused again.
        let (result, seen) = tries(&store, Forced, NEVER_FITS, usize::MAX);
        assert!(limit(&result), "{result:?}");
        assert_eq!(seen, [Refusable, Forced]);

        // No room for a refusable write: no retry.
        let (result, seen) = tries(&store, Refusable, NEVER_FITS, usize::MAX);
        assert!(limit(&result), "{result:?}");
        assert_eq!(seen, [Refusable]);

        // A retry that fits applies, with the retry's admission.
        for retry in [Refusable, Forced] {
            let (result, seen) = tries(&store, retry, FITS, 1);
            assert!(result.is_ok(), "{result:?}");
            assert_eq!(seen, [Refusable, retry]);
        }

        // Without a manager there is nothing to free: the refusal as it came.
        let (result, seen) = tries(&RowGroupStore::new(), Forced, FITS, usize::MAX);
        assert!(
            matches!(result, Err(ApplyError::Memory(FITS))),
            "{result:?}"
        );
        assert_eq!(seen, [Refusable]);
    }

    mod chunk_order {
        use std::collections::BTreeMap;

        use super::super::super::adjacency::Adjacency;
        use super::*;
        use crate::graph::conformance::Rng;

        fn entry(edge_type: u32, other: u64, edge: u64) -> Adjacent {
            Adjacent {
                edge_type,
                other,
                edge,
            }
        }

        /// Pushes one direction's entries of a chunk as `push_chunk` does: ordered, then
        /// a run per node row group into that group's adjacency. Whether they were
        /// sorted, and the groups in the order taken.
        fn push_ordered(
            groups: &mut BTreeMap<u64, Adjacency>,
            entries: &mut [(u64, Adjacent)],
        ) -> (bool, Vec<u64>) {
            let sorted = order_entries(entries);
            let mut taken = Vec::new();
            for run in entries.chunk_by(|a, b| locate(a.0).0 == locate(b.0).0) {
                let index = locate(run[0].0).0;
                taken.push(index);
                let rows: Vec<(usize, Adjacent)> = run
                    .iter()
                    .map(|(node, entry)| (locate(*node).1, *entry))
                    .collect();
                groups.entry(index).or_default().push_run(&rows, sorted);
            }
            (sorted, taken)
        }

        /// The same entries a row at a time.
        fn push_each(groups: &mut BTreeMap<u64, Adjacency>, entries: &[(u64, Adjacent)]) {
            for (node, entry) in entries {
                let (index, row) = locate(*node);
                groups.entry(index).or_default().push(row, *entry);
            }
        }

        /// Each node's list as `of` reads it, sorted first when `as_sets`.
        fn read(
            groups: &BTreeMap<u64, Adjacency>,
            nodes: &[u64],
            as_sets: bool,
        ) -> Vec<Vec<Adjacent>> {
            nodes
                .iter()
                .map(|node| {
                    let (index, row) = locate(*node);
                    let mut list: Vec<Adjacent> = groups
                        .get(&index)
                        .map_or_default(|adjacency| adjacency.of(row).collect());
                    if as_sets {
                        list.sort_unstable();
                    }
                    list
                })
                .collect()
        }

        fn merge(groups: &mut BTreeMap<u64, Adjacency>) {
            for adjacency in groups.values_mut() {
                adjacency.merge();
            }
        }

        /// Both directions' entries of edges (source, target, type), ids from `first`.
        fn directions(edges: &[(u64, u64, u32)], first: u64) -> [Vec<(u64, Adjacent)>; 2] {
            let mut incoming = Vec::new();
            let mut outgoing = Vec::new();
            for (id, &(src, dst, edge_type)) in (first..).zip(edges) {
                outgoing.push((src, entry(edge_type, dst, id)));
                incoming.push((dst, entry(edge_type, src, id)));
            }
            [incoming, outgoing]
        }

        /// Pushes both directions of `edges` ordered and a row at a time, checks the
        /// lists agree as sets before a merge, and returns whether each direction was
        /// sorted and stayed merged (took the direct path), incoming first.
        fn push_both(
            chunked: &mut [BTreeMap<u64, Adjacency>; 2],
            rows: &mut [BTreeMap<u64, Adjacency>; 2],
            edges: &[(u64, u64, u32)],
            first: u64,
            nodes: &[u64],
            what: &str,
        ) -> [(bool, bool); 2] {
            let mut entries = directions(edges, first);
            let mut found = [(false, false); 2];
            for direction in 0..2 {
                push_each(&mut rows[direction], &entries[direction]);
                let (sorted, _) = push_ordered(&mut chunked[direction], &mut entries[direction]);
                let merged = chunked[direction].values().all(Adjacency::is_merged);
                found[direction] = (sorted, merged);
                assert_eq!(
                    read(&chunked[direction], nodes, true),
                    read(&rows[direction], nodes, true),
                    "{what}, direction {direction}: the lists as sets"
                );
            }
            found
        }

        /// Merges both and checks the lists agree entry for entry.
        fn merged_agree(
            chunked: &mut [BTreeMap<u64, Adjacency>; 2],
            rows: &mut [BTreeMap<u64, Adjacency>; 2],
            nodes: &[u64],
            what: &str,
        ) {
            for direction in 0..2 {
                merge(&mut chunked[direction]);
                merge(&mut rows[direction]);
                assert_eq!(
                    read(&chunked[direction], nodes, false),
                    read(&rows[direction], nodes, false),
                    "{what}, direction {direction}: the merged lists"
                );
            }
        }

        /// A chunk in order of source and random by target: the outgoing side is
        /// sorted and goes straight to the lists, the incoming side goes to the delta;
        /// both read as a row at a time does, as sets before a merge and entry for
        /// entry after.
        #[test]
        fn a_chunk_in_source_order_lists_both_directions_as_rows_do() {
            let mut rng = Rng::new(450);
            let nodes: Vec<u64> = (0..64).collect();
            let mut edges = Vec::new();
            for src in 0..64 {
                for _ in 0..=rng.below(4) {
                    let dst = rng.below(64) as u64;
                    edges.push((src, dst, u32::from(rng.below(2) == 1)));
                }
            }
            let mut chunked: [BTreeMap<u64, Adjacency>; 2] = Default::default();
            let mut rows: [BTreeMap<u64, Adjacency>; 2] = Default::default();
            let what = "source order";
            let [incoming, outgoing] = push_both(&mut chunked, &mut rows, &edges, 1, &nodes, what);
            assert_eq!(outgoing, (true, true), "outgoing: sorted, the direct path");
            assert_eq!(incoming, (false, false), "incoming: grouped, the delta");
            merged_agree(&mut chunked, &mut rows, &nodes, what);
        }

        /// A chunk in node order whose entries are out of order inside each node (two
        /// edge types, other ends descending) has each node's run sorted, goes
        /// straight to the lists, and `of_type` finds each entry.
        #[test]
        fn a_chunk_in_node_order_sorts_each_node_onto_the_lists() {
            let mut entries = Vec::new();
            for node in [3, 5] {
                for (edge_type, other) in [(1, 9), (0, 8), (1, 4), (0, 2)] {
                    entries.push((node, entry(edge_type, other, node * 10 + other)));
                }
            }
            let mut groups = BTreeMap::new();
            let (sorted, taken) = push_ordered(&mut groups, &mut entries);
            assert!(sorted, "node order: sorted");
            assert_eq!(taken, [0]);
            assert!(entries.is_sorted(), "each node's run sorted by entry");
            let adjacency = &groups[&0];
            assert!(adjacency.is_merged(), "the direct path");
            for node in [3, 5] {
                let row = usize::try_from(node).unwrap();
                let others = |edge_type| -> Vec<u64> {
                    adjacency.of_type(row, edge_type).map(|a| a.other).collect()
                };
                assert_eq!(others(0), [2, 8], "node {node}, type 0");
                assert_eq!(others(1), [4, 9], "node {node}, type 1");
            }
        }

        /// A random chunk across two node row groups is sorted, each group taken once
        /// and straight to its lists, and both groups read as a row at a time does.
        #[test]
        fn a_random_chunk_across_two_groups_takes_each_group_once() {
            let mut rng = Rng::new(451);
            let node = |rng: &mut Rng| {
                let row = rng.below(32) as u64;
                if rng.below(2) == 0 {
                    row
                } else {
                    ROWS_PER_GROUP + row
                }
            };
            let edges: Vec<(u64, u64, u32)> = (0..300)
                .map(|_| (node(&mut rng), node(&mut rng), u32::from(rng.below(2) == 1)))
                .collect();
            let nodes: Vec<u64> = (0..32).chain(ROWS_PER_GROUP..ROWS_PER_GROUP + 32).collect();
            for (direction, mut entries) in directions(&edges, 1).into_iter().enumerate() {
                let mut chunked = BTreeMap::new();
                let mut rows = BTreeMap::new();
                push_each(&mut rows, &entries);
                let (sorted, taken) = push_ordered(&mut chunked, &mut entries);
                assert!(sorted, "direction {direction}: across groups, sorted");
                assert_eq!(taken, [0, 1], "direction {direction}: each group once");
                assert!(
                    chunked.values().all(Adjacency::is_merged),
                    "direction {direction}: the direct path"
                );
                assert_eq!(read(&chunked, &nodes, true), read(&rows, &nodes, true));
                merge(&mut chunked);
                merge(&mut rows);
                assert_eq!(read(&chunked, &nodes, false), read(&rows, &nodes, false));
            }
        }

        /// Chunks below the last list and then past it: a sorted chunk past the end of
        /// a merged adjacency goes straight to the lists, one below it goes to the
        /// delta, and every step reads as a row at a time does.
        #[test]
        fn chunks_below_and_past_the_last_list_read_as_rows_do() {
            let mut rng = Rng::new(452);
            let nodes: Vec<u64> = (0..48).collect();
            let sorted_chunk = |rng: &mut Rng, sources: Range<u64>| -> Vec<(u64, u64, u32)> {
                sources
                    .flat_map(|src| [(src, 40 + src % 8, 0), (src, rng.below(48) as u64, 1)])
                    .collect()
            };
            let mut chunked: [BTreeMap<u64, Adjacency>; 2] = Default::default();
            let mut rows: [BTreeMap<u64, Adjacency>; 2] = Default::default();
            let past = sorted_chunk(&mut rng, 10..20);
            let [_, outgoing] = push_both(&mut chunked, &mut rows, &past, 1, &nodes, "first");
            assert_eq!(outgoing, (true, true), "first: the direct path");
            let below = sorted_chunk(&mut rng, 0..5);
            let [_, outgoing] = push_both(&mut chunked, &mut rows, &below, 100, &nodes, "below");
            assert_eq!(outgoing, (true, false), "below the last list: the delta");
            merged_agree(&mut chunked, &mut rows, &nodes, "below");
            let later = sorted_chunk(&mut rng, 30..40);
            let [_, outgoing] = push_both(&mut chunked, &mut rows, &later, 200, &nodes, "past");
            assert_eq!(
                outgoing,
                (true, true),
                "past the last list: the direct path"
            );
            let random: Vec<(u64, u64, u32)> = (0..40)
                .map(|_| (rng.below(48) as u64, rng.below(48) as u64, 0))
                .collect();
            let [_, outgoing] = push_both(&mut chunked, &mut rows, &random, 300, &nodes, "random");
            assert!(!outgoing.0, "random: not sorted");
            merged_agree(&mut chunked, &mut rows, &nodes, "random");
        }
    }
}
