//! The row-group store's vector indexes: an HNSW index per label and key
//! that holds the newest vector of each node with the label, and the
//! searches at a view (see the parent module).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use grafeo_common::storage::SectionSource;
use grafeo_common::types::{ArcStr, EpochId, NodeId, PropertyKey, ReadView, Value};
use grafeo_common::utils::hash::FxHashSet;

use super::super::account::Line;
use super::super::residency::{Missing, ReadError};
use super::super::{ABSENT, Inner, PENDING, ROWS_PER_GROUP, Read, RowGroupStore, Touched, locate};
use super::key::{SearchKey, SearchKeyRef, search_key};
use super::on_file::{SavedForm, TakenForm};
use super::saved::{SavedDefinition, SavedIndexMeta, SavedMeta};
use super::slots::{Kind, Slot};
use super::{EVERY_GROUP, IndexSearch};
use crate::index::ranking::by_ascending_distance;
use crate::index::vector::{
    DistanceMetric, HnswConfig, QuantizationType, VectorAccessor, VectorIndexKind, brute_force_knn,
    compute_distance, is_indexable,
};

/// The search beam width of a search through an index, as `LpgStore`'s.
const EF: usize = 64;

/// The share of an index's saved members past which a restore costs more than a build from
/// the rows, as (part, whole): a listed node is removed from the saved graph and inserted
/// again, about 4.4 times the cost of a node of a build. Measured on 2026-12-03 on an AMD
/// Ryzen 7 7800X3D, release build, 12,000 docs of 16 dimensions all listed: a build from the
/// rows 0.70 to 0.75 s (59 to 63 us a node), the restore 3.13 to 3.36 s (261 to 280 us a
/// listed node). At this share both cost the same, so an open never costs more than a build.
/// A cost switch, not a setting.
const RESTORE_LISTED_SHARE: (u64, u64) = (2, 9);

/// Whether a build from the rows costs less than a restore of an index with `members` saved
/// members, `listed` of its nodes listed ([`RESTORE_LISTED_SHARE`]).
pub(crate) fn built_cheaper(listed: usize, members: u64) -> bool {
    let (part, whole) = RESTORE_LISTED_SHARE;
    u64::try_from(listed)
        .unwrap_or(u64::MAX)
        .saturating_mul(whole)
        > members.saturating_mul(part)
}

/// About the heap bytes a vector index of `dimensions` takes per node it holds: its graph's
/// neighbours and, under binary or product `quantization`, the node's code. The vectors stay in the
/// rows, where the index reads them. What a build reserves before it reads the first row.
#[must_use]
pub fn vector_index_bytes_per_node(
    dimensions: Option<usize>,
    quantization: QuantizationType,
) -> usize {
    let code = match quantization {
        QuantizationType::None | QuantizationType::Scalar => 0,
        // Without dimensions yet, a code of 192 (the guess of the estimate before).
        coded => coded.code_bytes(dimensions.unwrap_or(192)),
    };
    code.saturating_add(256)
}

/// A vector index of the store, with the label and key it indexes.
pub(super) struct VectorEntry {
    label: ArcStr,
    property: PropertyKey,
    index: Arc<VectorIndexKind>,
    /// The index's heap bytes as the store's writes last left them (see
    /// [`VectorIndexKind::counted_bytes`]).
    counted: AtomicUsize,
    /// Whether it waits for its first use (`slots`): it is empty, and the
    /// writes leave it so. One being built takes them, and has its slot still.
    pub(super) waits: bool,
    /// Its saved form in the database file, until its first use restored it
    /// (`on_file`).
    pub(super) saved: Option<SavedForm>,
}

impl VectorEntry {
    /// `index` on `label` and `property`, which the writes keep.
    fn new(label: &str, property: &str, index: Arc<VectorIndexKind>) -> Self {
        Self {
            label: ArcStr::from(label),
            property: PropertyKey::new(property),
            counted: AtomicUsize::new(index.counted_bytes()),
            index,
            waits: false,
            saved: None,
        }
    }

    /// The label and key it indexes.
    pub(super) fn on(&self) -> (&str, &str) {
        (self.label.as_str(), self.property.as_str())
    }

    /// An index of its definition, without a vector.
    pub(super) fn emptied(&self) -> VectorIndexKind {
        self.index.emptied()
    }

    /// Puts `index` in place of the one it has, which it returns.
    pub(super) fn put(&mut self, index: VectorIndexKind) -> Arc<VectorIndexKind> {
        self.counted = AtomicUsize::new(index.counted_bytes());
        std::mem::replace(&mut self.index, Arc::new(index))
    }

    /// Makes it wait for its first use again, empty, with the saved form it
    /// has. Returns the index it had.
    pub(super) fn reset(&mut self) -> Arc<VectorIndexKind> {
        self.waits = true;
        self.put(self.emptied())
    }

    /// About the heap bytes it takes per node it holds.
    pub(super) fn bytes_per_node(&self) -> usize {
        let quantization = self
            .index
            .quantization_type()
            .unwrap_or(QuantizationType::None);
        vector_index_bytes_per_node(Some(self.index.config().dimensions), quantization)
    }

    /// The index's heap bytes as the writes keep them, with the lists of
    /// the saves in progress and what it keeps of its saved form: a few loads.
    pub(super) fn counted_bytes(&self) -> usize {
        self.counted.load(Ordering::Relaxed)
            + self.index.hnsw().saving_bytes()
            + self.saved.as_ref().map_or(0, SavedForm::counted_bytes)
    }

    /// The index's heap bytes by a walk of its topology, of the saves in
    /// progress and of what it keeps of its saved form: the oracle.
    pub(super) fn walk_bytes(&self) -> usize {
        self.index.heap_memory_bytes()
            + self.index.hnsw().saving_walk_bytes()
            + self.saved.as_ref().map_or(0, SavedForm::walk_bytes)
    }

    /// Notes what the index holds now, after a write to it.
    fn note(&self) {
        self.counted
            .store(self.index.counted_bytes(), Ordering::Relaxed);
    }
}

/// A vector index as a checkpoint took it while commits were held off: what
/// it indexes, the index, and the node row groups whose content in it its
/// writes changed since it was taken before (`take_touched`); none for a
/// copy, which writes every group. Of an index that waits for its first use,
/// `on_file` is what there is to write.
pub(in crate::graph::rowgroup) struct TakenVectorIndex {
    pub(in crate::graph::rowgroup) label: String,
    pub(in crate::graph::rowgroup) property: String,
    pub(in crate::graph::rowgroup) index: Arc<VectorIndexKind>,
    pub(in crate::graph::rowgroup) touched: FxHashSet<u64>,
    /// The save of the index begun as it was taken: every member a write
    /// changes after the epoch is listed, until the section finishes it or
    /// the snapshot is dropped.
    pub(in crate::graph::rowgroup) saving: SnapshotSaving,
    /// The saved form of an index still to be restored from it.
    pub(super) on_file: Option<TakenForm>,
}

/// A save of a vector index from a checkpoint's snapshot until its section
/// is written: it owns the index, and the snapshot ends it when it is dropped,
/// written or not ([`RowGroupStore::end_vector_save`]).
pub(in crate::graph::rowgroup) struct SnapshotSaving {
    index: Arc<VectorIndexKind>,
    token: u64,
}

impl SnapshotSaving {
    fn begin(index: &Arc<VectorIndexKind>) -> Self {
        Self {
            index: Arc::clone(index),
            token: index.hnsw().start_saving(),
        }
    }

    /// Ends the save: the raw ids of the members a write changed since the
    /// snapshot, ascending, each once; none once it has ended.
    fn finish(&self) -> Vec<u64> {
        self.index.hnsw().finish_saving(self.token)
    }
}

impl RowGroupStore {
    /// Ends `saving`, with the bytes of its list out of the account: the raw
    /// ids of the members a write changed since the snapshot, ascending,
    /// each once; none once it has ended.
    pub(in crate::graph::rowgroup) fn end_vector_save(&self, saving: &SnapshotSaving) -> Vec<u64> {
        let mut inner = self.inner.write();
        // Counted on its own: the writes' bracket closes first.
        inner.close_bracket();
        let before = inner.vector_saving_bytes();
        let listed = saving.finish();
        let after = inner.vector_saving_bytes();
        inner.account.moved_line(Line::VectorIndexes, before, after);
        listed
    }
}

impl std::fmt::Debug for TakenVectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TakenVectorIndex")
            .field("label", &self.label)
            .field("property", &self.property)
            .field("touched", &self.touched)
            .finish_non_exhaustive()
    }
}

/// The vectors of one key as the store holds them now, the newest in
/// place: what its vector indexes hold and measure.
struct NewestVectors<'a> {
    inner: &'a Inner,
    key: Option<u32>,
    /// Whether a member's part may be on file: one of a node that lost the
    /// label, in a row group where no node has it, while the listed members
    /// of a saved form leave. It is about to leave too, so what it measures
    /// matters to no one.
    may_miss: bool,
}

impl VectorAccessor for NewestVectors<'_> {
    fn get_vector(&self, id: NodeId) -> Option<Arc<[f32]>> {
        // Every caller has the index's vector parts in memory: a write through
        // `missing_for`'s superset, the index's creation and each hold of its
        // first-use build through `missing_for_index`'s over every group, a
        // search and a removal (`unindex`) by `vector_members_on_file` before
        // they start, a restore through its holds, or at the open, which has
        // every part in memory. A miss here is a bug, read as an unknown
        // vector, so it lowers recall and never breaks the graph. A dead
        // node's vector is there until its reclamation takes it out.
        let found = self.inner.node_or_waiting(id.as_u64());
        debug_assert!(
            found.is_ok() || self.may_miss,
            "a vector index member's part is on file"
        );
        let (group, row) = found.ok()??;
        let value = group.columns.get(self.key?, row);
        debug_assert!(
            value.is_ok() || self.may_miss,
            "a vector index member's chunk is on file"
        );
        match value.ok()?? {
            Value::Vector(vector) => Some(vector),
            _ => None,
        }
    }
}

impl Inner {
    /// The vector indexes by label and property, each with the row groups
    /// its writes touched since it was taken before: taken from it when
    /// `take`, none otherwise. One that waits for its first use, or is being
    /// built, has its saved form to write, or nothing yet.
    pub(in crate::graph::rowgroup) fn taken_vector_indexes(
        &mut self,
        take: bool,
    ) -> Vec<TakenVectorIndex> {
        // The saves begun come into the account on their own.
        self.close_bracket();
        let before = self.vector_saving_bytes();
        let mut taken: Vec<TakenVectorIndex> = self
            .indexes
            .vector
            .iter()
            .filter_map(|(key, entry)| {
                let (label, property) = (Some(key.label.as_str()), key.property.as_str());
                let on_file = if self.indexes.has_slot_on(Kind::Vector, label, property) {
                    Some(self.taken_form(entry)?)
                } else {
                    None
                };
                // Begun before the touched groups are taken: a write between
                // the two is both listed and touched.
                let saving = SnapshotSaving::begin(&entry.index);
                Some(TakenVectorIndex {
                    label: key.label.clone(),
                    property: key.property.clone(),
                    index: Arc::clone(&entry.index),
                    // What a restore in progress touched is for the checkpoint
                    // that writes the index: this one writes the form.
                    touched: if take && on_file.is_none() {
                        entry.index.hnsw().take_touched()
                    } else {
                        FxHashSet::default()
                    },
                    saving,
                    on_file,
                })
            })
            .collect();
        taken.sort_by(|a, b| (&a.label, &a.property).cmp(&(&b.label, &b.property)));
        let after = self.vector_saving_bytes();
        self.account.moved_line(Line::VectorIndexes, before, after);
        taken
    }

    /// The bytes the saves of its vector indexes in progress hold.
    fn vector_saving_bytes(&self) -> usize {
        self.indexes
            .vector
            .values()
            .map(|entry| entry.index.hnsw().saving_bytes())
            .sum()
    }

    /// The node rows, ascending, whose state as an index on `property`
    /// reads it may differ from their state at `epoch`: their create, a
    /// write over their value of the key, or a write over their labels is
    /// pending or after `epoch`, or they are deleted and not yet reclaimed.
    /// A deleted node stays in the index until its reclamation
    /// (`unindex_dead`), while the rows at `epoch` hold no deleted row; a
    /// value or a label removed leaves the index at once
    /// (`sync_vector_entry`). Besides the rows that wait for a reclamation,
    /// only a row with a stamp or a chain can (see
    /// [`unsettled_rows`](Self::unsettled_rows)). A deleted row is listed only
    /// when `holds` says the index has it: one the index never held, such as
    /// a node without the label, has nothing there to take out.
    pub(in crate::graph::rowgroup) fn rows_changed_after(
        &self,
        property: &str,
        epoch: u64,
        holds: &dyn Fn(NodeId) -> bool,
    ) -> Vec<NodeId> {
        let key = self.keys.get_id(property);
        let after = |stamp: u64| stamp != ABSENT && (stamp & PENDING != 0 || stamp > epoch);
        let mut rows = Vec::new();
        for (index, group) in &self.nodes {
            let base = index * ROWS_PER_GROUP;
            rows.extend(
                group
                    .dead
                    .rows()
                    .map(|row| NodeId::new(base + row as u64))
                    .filter(|&id| holds(id)),
            );
            // Versions on file hold no stamp, and a chain keeps its group's
            // parts in memory (it lists the group): nothing there changed.
            let Some(versions) = group.versions.get() else {
                continue;
            };
            let unsettled = Self::unsettled_rows(group, key).expect("its versions are in memory");
            for row in unsettled {
                let version = versions.get(row);
                let changed = after(version.created)
                    || (version.deleted != ABSENT && holds(NodeId::new(base + row as u64)))
                    || key.is_some_and(|key| {
                        group.columns.kept(key, row).any(|(stamp, _)| after(stamp))
                    })
                    || group
                        .label_updates
                        .kept_stamped(row)
                        .any(|(stamp, _)| after(stamp));
                if changed {
                    rows.push(NodeId::new(base + row as u64));
                }
            }
        }
        rows.sort_unstable();
        rows
    }

    /// The newest vectors of `property`.
    fn newest_vectors(&self, property: &str) -> NewestVectors<'_> {
        NewestVectors {
            inner: self,
            key: self.keys.get_id(property),
            may_miss: false,
        }
    }

    /// The vector `entry`'s index holds for node `raw`: the node's newest
    /// value of the key, when it is a vector the index can measure and the
    /// node has the label now.
    fn newest_vector(&self, raw: u64, entry: &VectorEntry) -> Result<Option<Arc<[f32]>>, Missing> {
        let (index, row) = locate(raw);
        let (Some(group), Some(label)) = (self.node_group(index), self.label_id(&entry.label))
        else {
            return Ok(None);
        };
        // Before the versions: those of a row group where no node has the
        // label may be on file.
        if !group.label(label)?.is_some_and(|rows| rows.get(row)) || self.node(raw)?.is_none() {
            return Ok(None);
        }
        let Some(key) = self.keys.get_id(entry.property.as_str()) else {
            return Ok(None);
        };
        Ok(match group.columns.get(key, row)? {
            Some(Value::Vector(vector))
                if is_indexable(&vector, entry.index.config().dimensions) =>
            {
                Some(vector)
            }
            _ => None,
        })
    }

    /// Whether the vector index on `on` holds node `raw`, by its newest state.
    pub(super) fn takes_vector(&self, raw: u64, on: SearchKeyRef<'_>) -> Result<bool, Missing> {
        let entry = self.indexes.vector.get(&on);
        let held = entry.map(|entry| self.newest_vector(raw, entry));
        Ok(held.transpose()?.flatten().is_some())
    }

    /// Brings `entry`'s index in line with node `raw`'s newest state: it
    /// holds the node's vector, taken again when `value_changed` or when it
    /// lacks it, or it does not hold the node.
    pub(super) fn sync_vector_entry(
        &self,
        raw: u64,
        entry: &VectorEntry,
        value_changed: bool,
    ) -> Result<(), Missing> {
        let id = NodeId::new(raw);
        let vectors = self.newest_vectors(entry.property.as_str());
        match self.newest_vector(raw, entry)? {
            Some(vector) => {
                if value_changed || !entry.index.contains(id) {
                    entry.index.insert(id, &vector, &vectors);
                    entry.note();
                }
            }
            None => {
                if entry.index.contains(id) {
                    entry.index.remove(id, &vectors);
                    entry.note();
                }
            }
        }
        Ok(())
    }

    /// Brings the vector indexes the writes keep on key `key` (`None`: any)
    /// and of label `label` (`None`: any) in line with node `raw` (see
    /// [`sync_vector_entry`](Self::sync_vector_entry)), and notes the node for
    /// those still to be restored from their saved form (`on_file`).
    pub(in crate::graph::rowgroup) fn sync_vectors(
        &self,
        raw: u64,
        key: Option<&str>,
        label: Option<&str>,
        value_changed: bool,
    ) -> Result<(), Missing> {
        for entry in self.indexes.vector.values() {
            if key.is_some_and(|key| key != entry.property.as_str())
                || label.is_some_and(|label| label != entry.label.as_str())
            {
                continue;
            }
            // A change of labels is noted whatever the node has now: it may
            // have lost this one.
            if let Some(form) = &entry.saved
                && (label.is_some() || !value_changed || self.form_may_hold(raw, entry))
            {
                form.note(raw);
            }
            if !entry.waits {
                self.sync_vector_entry(raw, entry, value_changed)?;
            }
        }
        Ok(())
    }

    /// Takes node `id` out of every vector index, mending the links of the
    /// nodes around it while their vectors are in place, and notes it for those
    /// still to be restored from their saved form.
    pub(in crate::graph::rowgroup) fn unindex_vectors(&self, id: NodeId) {
        for entry in self.indexes.vector.values() {
            if let Some(form) = &entry.saved
                && self.form_may_hold(id.as_u64(), entry)
            {
                form.note(id.as_u64());
            }
            if !entry.waits && entry.index.contains(id) {
                entry
                    .index
                    .remove(id, &self.newest_vectors(entry.property.as_str()));
                entry.note();
            }
        }
    }

    /// Takes the nodes of `listed` that `entry`'s index holds out of it, a part
    /// of those whose content its saved form does not vouch for.
    pub(super) fn take_listed_out(&self, entry: &VectorEntry, listed: &[NodeId]) {
        let vectors = NewestVectors {
            may_miss: true,
            ..self.newest_vectors(entry.property.as_str())
        };
        for &id in listed {
            if entry.index.contains(id) {
                entry.index.remove(id, &vectors);
            }
        }
        entry.note();
    }

    /// Enters the nodes of `listed` the rows have a vector of in `entry`'s
    /// index.
    pub(super) fn enter_listed(
        &self,
        entry: &VectorEntry,
        listed: &[NodeId],
    ) -> Result<(), Missing> {
        for id in listed {
            self.sync_vector_entry(id.as_u64(), entry, false)?;
        }
        Ok(())
    }

    /// Brings a vector index the store takes in line with the newest state
    /// of the nodes whose versions readers may tell apart (see
    /// `reconcile_text`).
    fn reconcile_vectors(&self, entry: &VectorEntry) -> Result<(), Missing> {
        let key = self.keys.get_id(entry.property.as_str());
        // Only the listed row groups hold stamps or chains (`collect`).
        for (number, group) in self.listed_node_groups() {
            let base = number * ROWS_PER_GROUP;
            for row in Self::unsettled_rows(group, key)? {
                let value_changed =
                    key.is_some_and(|key| group.columns.kept(key, row).next().is_some());
                self.sync_vector_entry(base + row as u64, entry, value_changed)?;
            }
        }
        Ok(())
    }

    /// Node `raw`'s vector of key `key` as `read` sees the node, when the
    /// node has label id `label` (`None`: any label) at the view.
    fn vector_at(
        &self,
        raw: u64,
        label: Option<u32>,
        key: u32,
        read: Read,
    ) -> Result<Option<Arc<[f32]>>, Missing> {
        let Some((group, row)) = self.node(raw)? else {
            return Ok(None);
        };
        if !group.version(row)?.visible(read) {
            return Ok(None);
        }
        if let Some(label) = label
            && !group
                .has_label_at(row, label, read)
                .ok_or_else(|| group.label_missing(label))?
        {
            return Ok(None);
        }
        Ok(match group.columns.get_at(key, row, read)? {
            Some(Value::Vector(vector)) => Some(vector),
            _ => None,
        })
    }

    /// The vectors of `property` of the nodes `read` sees with `label`
    /// (every node it sees without one), for a scan.
    fn scanned_vectors(
        &self,
        label: Option<&str>,
        property: &str,
        read: Read,
    ) -> Result<Vec<(NodeId, Arc<[f32]>)>, Missing> {
        let Some(key) = self.keys.get_id(property) else {
            return Ok(Vec::new());
        };
        let label = match label {
            Some(name) => match self.label_id(name) {
                Some(label) => Some(label),
                None => return Ok(Vec::new()),
            },
            None => None,
        };
        let mut found = Vec::new();
        for (number, group) in self.node_groups() {
            let base = number * ROWS_PER_GROUP;
            for (row, _) in group.versions()?.rows() {
                let raw = base + row as u64;
                if let Some(vector) = self.vector_at(raw, label, key, read)? {
                    found.push((NodeId::new(raw), vector));
                }
            }
        }
        Ok(found)
    }

    /// The `k` nodes `read` sees nearest to `query` by `metric`, nearest
    /// first: through the vector index on `label` and `property` when its
    /// metric is `metric`, by a scan of the vectors at the view otherwise
    /// (as `LpgStore` searches).
    pub(in crate::graph::rowgroup) fn vector_search_at(
        &self,
        label: Option<&str>,
        property: &str,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        read: Read,
    ) -> Result<Vec<(NodeId, f64)>, ReadError> {
        if let Some(name) = label
            && let Some(entry) = self.indexes.vector.get(&search_key(name, property))
            && entry.index.config().metric == metric
        {
            let search = IndexSearch {
                k,
                ef: Some(EF),
                allowed: None,
            };
            return Ok(self
                .indexed_nearest(entry, query, search, read)?
                .into_iter()
                .map(|(id, distance)| (id, f64::from(distance)))
                .collect());
        }
        let vectors = self.scanned_vectors(label, property, read)?;
        Ok(brute_force_knn(
            vectors.iter().map(|(id, vector)| (*id, vector.as_ref())),
            query,
            k,
            metric,
        )
        .into_iter()
        .map(|(id, distance)| (id, f64::from(distance)))
        .collect())
    }

    /// The `search.k` nodes `read` sees nearest to `query`, through
    /// `entry`'s index with `search`'s beam width (the index's own when
    /// `None`), among `search`'s allowed nodes only when given: the index's
    /// nearest nodes among those every reader sees alike, fetched again with
    /// twice as many until `k` are left after the ones the view does not see
    /// (or the index has no more), and the vectors at the view of the nodes
    /// whose value or labels a chain holds, measured here by the index's
    /// metric.
    fn indexed_nearest(
        &self,
        entry: &VectorEntry,
        query: &[f32],
        search: IndexSearch<'_>,
        read: Read,
    ) -> Result<Vec<(NodeId, f32)>, ReadError> {
        // The running query's deadline, a unit of work per fetch, per node the index search
        // expands, per candidate and per changed row.
        let mut ticker = crate::execution::deadline::Ticker::new();
        let timeout = |_| {
            grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::timeout(),
            )
        };
        // The walk measures members anywhere in the index: their parts load first.
        if let Some(missing) = self.vector_members_on_file(&entry.label, entry.property.as_str()) {
            return Err(ReadError::OnFile(missing));
        }
        let IndexSearch { k, ef, allowed } = search;
        let key = self.keys.get_id(entry.property.as_str());
        let changed = self.changed_rows(key);
        let vectors = self.newest_vectors(entry.property.as_str());
        let size = entry.index.len();
        let mut fetch = k;
        let mut found = loop {
            ticker.tick().map_err(timeout)?;
            let nearest = entry
                .index
                .search_visiting(query, fetch, ef, allowed, &vectors, &mut || ticker.tick())
                .map_err(timeout)?;
            let complete = nearest.len() < fetch || fetch >= size;
            let mut kept: Vec<(NodeId, f32)> = Vec::with_capacity(nearest.len());
            for (id, distance) in nearest {
                ticker.tick().map_err(timeout)?;
                if !changed.contains(&id.as_u64()) && self.node_visible(id.as_u64(), read)? {
                    kept.push((id, distance));
                }
            }
            if kept.len() >= k || complete {
                break kept;
            }
            fetch = fetch.saturating_mul(2).min(size);
        };
        if changed.is_empty() {
            found.truncate(k);
            return Ok(found);
        }
        let metric = entry.index.config().metric;
        let label = self.label_id(&entry.label);
        if let (Some(label), Some(key)) = (label, key) {
            for raw in changed {
                ticker.tick().map_err(timeout)?;
                if allowed.is_some_and(|allowed| !allowed.contains(&NodeId::new(raw))) {
                    continue;
                }
                if let Some(vector) = self.vector_at(raw, Some(label), key, read)?
                    && vector.len() == query.len()
                {
                    found.push((NodeId::new(raw), compute_distance(query, &vector, metric)));
                }
            }
        }
        found.sort_by(by_ascending_distance);
        found.truncate(k);
        Ok(found)
    }

    /// The nodes `read` sees within `threshold` of `query` by `metric`,
    /// nearest first, by a scan of the vectors at the view (an HNSW index
    /// has no threshold search; `LpgStore` scans too).
    pub(in crate::graph::rowgroup) fn vector_search_within_at(
        &self,
        label: Option<&str>,
        property: &str,
        query: &[f32],
        threshold: f64,
        metric: DistanceMetric,
        read: Read,
    ) -> Result<Vec<(NodeId, f64)>, Missing> {
        let mut found: Vec<(NodeId, f64)> = self
            .scanned_vectors(label, property, read)?
            .into_iter()
            .filter(|(_, vector)| vector.len() == query.len())
            .filter_map(|(id, vector)| {
                let distance = f64::from(compute_distance(query, &vector, metric));
                (distance <= threshold).then_some((id, distance))
            })
            .collect();
        found.sort_by(by_ascending_distance);
        Ok(found)
    }

    /// Whether a vector index on `property` exists, for any label.
    pub(in crate::graph::rowgroup) fn has_vector_index_on(&self, property: &str) -> bool {
        self.indexes
            .vector
            .values()
            .any(|entry| entry.property.as_str() == property)
    }

    /// The configuration of the vector index on `label` and `property`.
    pub(in crate::graph::rowgroup) fn vector_index_config(
        &self,
        label: &str,
        property: &str,
    ) -> Option<HnswConfig> {
        self.indexes
            .vector
            .get(&search_key(label, property))
            .map(|entry| entry.index.config().clone())
    }
}

impl RowGroupStore {
    /// Holds a vector index for a label and a property by its definition,
    /// without reading a row: its first use builds it in `index`, a new one of
    /// the definition, without a vector (#713). One on the pair already, built
    /// or declared, is kept.
    pub fn declare_vector_index(&self, label: &str, property: &str, index: VectorIndexKind) {
        self.declare_vector(label, property, index, None);
    }

    /// [`declare_vector_index`](Self::declare_vector_index) with the index's
    /// `saved` form, if the database file has one.
    pub(super) fn declare_vector(
        &self,
        label: &str,
        property: &str,
        index: VectorIndexKind,
        saved: Option<SavedForm>,
    ) {
        debug_assert!(index.is_empty(), "a declared index holds no vector");
        let mut inner = self.inner.write();
        if inner.vector_index_config(label, property).is_some() {
            return;
        }
        let mut entry = VectorEntry::new(label, property, Arc::new(index));
        entry.waits = true;
        entry.saved = saved;
        inner.counting(Touched::none(), |inner| {
            let indexes = &mut inner.indexes;
            indexes
                .vector
                .insert(SearchKey::new(label, property), entry);
            let slot = Slot::new(Kind::Vector, Some(label), property);
            indexes.declared.push(slot);
        });
        inner.settle();
        self.note_declared(&inner.indexes);
    }

    /// Builds the vector index on `label` and `property`, if it waits for its
    /// first use, for a search that is about to read it.
    ///
    /// # Errors
    ///
    /// As [`require_search`](Self::require_search).
    #[inline]
    fn require_vector_index(
        &self,
        label: &str,
        property: &str,
    ) -> grafeo_common::utils::error::Result<()> {
        self.require_search(Kind::Vector, label, property)
    }

    /// Builds the vector index a search by `metric` reads
    /// ([`Inner::vector_search_at`]), if it waits for its first use: a search
    /// by another metric than the index's reads the rows.
    ///
    /// # Errors
    ///
    /// As [`require_search`](Self::require_search).
    pub(in crate::graph::rowgroup) fn require_vector_index_for(
        &self,
        label: Option<&str>,
        property: &str,
        metric: DistanceMetric,
    ) -> grafeo_common::utils::error::Result<()> {
        let Some(label) = label else {
            return Ok(());
        };
        if !self.has_declared_search.load(Ordering::Relaxed) {
            return Ok(());
        }
        let config = self.inner.read().vector_index_config(label, property);
        if config.is_some_and(|config| config.metric == metric) {
            self.require_vector_index(label, property)?;
        }
        Ok(())
    }

    /// Stores a vector index for a label and a property, in place of one on
    /// the same pair (see `LpgStore::add_vector_index`). The store keeps it
    /// from then on: the writes give it each node's newest vector. It first
    /// brings the index in line with the newest state of the nodes whose
    /// versions readers may tell apart (see
    /// [`add_text_index`](Self::add_text_index)).
    ///
    /// # Errors
    ///
    /// As [`load_index_parts`](Self::load_index_parts): the store takes no index, and keeps
    /// one on the pair.
    pub fn add_vector_index(
        &self,
        label: &str,
        property: &str,
        index: Arc<VectorIndexKind>,
    ) -> grafeo_common::utils::error::Result<()> {
        self.with_index_parts(Some(label), property, EVERY_GROUP, |inner| {
            let entry = VectorEntry::new(label, property, index);
            inner.reconcile_vectors(&entry)?;
            self.put_ready(inner, entry);
            Ok(())
        })
    }

    /// Puts `entry`, which holds every row, in `inner`, its own, in place of one on the same
    /// label and property, built or declared.
    fn put_ready(&self, inner: &mut Inner, entry: VectorEntry) {
        let indexes = &mut inner.indexes;
        let (label, property) = entry.on();
        indexes.drop_slot(Kind::Vector, Some(label), property);
        let key = SearchKey::new(label, property);
        indexes.vector.insert(key, entry);
        self.note_declared(indexes);
    }

    /// The index of this graph with `definition` that `meta`, a `VectorStore` section's
    /// metadata, holds: the one [`restore_vector_index`](Self::restore_vector_index) takes.
    #[must_use]
    pub fn saved_vector_index<'m>(
        &self,
        meta: &'m SavedMeta,
        definition: &SavedDefinition,
    ) -> Option<&'m SavedIndexMeta> {
        let graph_id = self.graph_id();
        meta.indexes
            .iter()
            .find(|index| index.graph_id == graph_id && index.definition == *definition)
    }

    /// Restores the vector index on `label` and `property` from the saved section `source`
    /// holds, and returns `true`. `index`, a fresh index of the definition `meta` was saved
    /// with, takes the saved graph, aliases, quantizer and codes
    /// ([`read_vector_index`](super::saved::read_vector_index)), then every listed node from
    /// the rows: the listed members are removed, with their lists and the links to them, and
    /// each listed row is inserted, all in ascending id order. The store then keeps the index
    /// as [`add_vector_index`](Self::add_vector_index) keeps one it built.
    ///
    /// Returns `false`, the store unchanged, when the section lists more of the index's
    /// members than a restore takes again cheaper than a build from the rows (2 in 9): the
    /// caller builds it. The section alone decides, so a file
    /// takes the same path at every open.
    ///
    /// # Errors
    ///
    /// The errors of `read_vector_index`: the store is then unchanged, and the caller builds
    /// the index from the rows. The same for a part of the rows on file, an internal error:
    /// the open restores its indexes before any part goes to file.
    pub fn restore_vector_index(
        &self,
        label: &str,
        property: &str,
        index: Arc<VectorIndexKind>,
        source: &dyn SectionSource,
        meta: &SavedIndexMeta,
    ) -> grafeo_common::utils::error::Result<bool> {
        let memory = self.memory_manager();
        let listed = super::saved::read_listed(source, meta, memory)?;
        if built_cheaper(listed.len(), meta.members()) {
            return Ok(false);
        }
        super::saved::read_vector_index_listing(source, meta, &index, memory, &listed)?;
        let mut inner = self.inner.write();
        let entry = VectorEntry::new(label, property, index);
        let restored = inner.counting(Touched::none(), |inner| {
            // Every listed node comes from the rows: the members leave at the
            // levels the image gives them, with their lists and the links to
            // them, and the rows' come in at their own levels, all in
            // ascending id order. A link to a listed node the image does not
            // hold sits only in a listed node's list (any list that gained it
            // was noted changed), so the removals take it out; the reader
            // refuses one in an unlisted node's list.
            inner.take_listed_out(&entry, &listed);
            inner.enter_listed(&entry, &listed)?;
            inner.reconcile_vectors(&entry)?;
            self.put_ready(inner, entry);
            Ok(())
        });
        inner.settle();
        restored.map_err(Missing::unexpected)?;
        Ok(true)
    }

    /// The nodes `view` sees nearest to `query`, nearest first, through the
    /// vector index on `label` and `property`, by the index's metric, with
    /// `search`'s `k`, beam width and allowed nodes: the database's
    /// `vector_search`. The index holds each node's newest vector; the nodes
    /// whose vector or labels a version some reader may still need holds are
    /// measured at the view instead, so the answer is the view's. `None`
    /// without the index. The first search after an open builds the index, if
    /// the file did not hold it (#713).
    ///
    /// The store's lock is held for the search, and no other lock is taken
    /// with it but the index's own, in the order the writes take them.
    ///
    /// # Errors
    ///
    /// The timeout of a search past the running query's deadline, or the
    /// error of building the index.
    pub fn vector_index_search_at(
        &self,
        label: &str,
        property: &str,
        query: &[f32],
        search: IndexSearch<'_>,
        view: ReadView,
    ) -> grafeo_common::utils::error::Result<Option<Vec<(NodeId, f32)>>> {
        self.require_vector_index(label, property)?;
        self.read_or_fail(|inner| {
            let Some(entry) = inner.indexes.vector.get(&search_key(label, property)) else {
                return Ok(None);
            };
            inner
                .indexed_nearest(entry, query, search, Read::view(view))
                .map(Some)
        })
    }

    /// [`vector_index_search_at`](Self::vector_index_search_at) for each of
    /// `queries`, in their order, under one hold of the store's lock (in
    /// parallel with the `parallel` feature). `None` without the index.
    ///
    /// # Errors
    ///
    /// As [`vector_index_search_at`](Self::vector_index_search_at).
    pub fn vector_index_batch_search_at(
        &self,
        label: &str,
        property: &str,
        queries: &[Vec<f32>],
        search: IndexSearch<'_>,
        view: ReadView,
    ) -> grafeo_common::utils::error::Result<Option<Vec<Vec<(NodeId, f32)>>>> {
        self.require_vector_index(label, property)?;
        let read = Read::view(view);
        self.read_or_fail(|inner| {
            let Some(entry) = inner.indexes.vector.get(&search_key(label, property)) else {
                return Ok(None);
            };
            crate::index::vector::batch::map(queries, |query| {
                inner.indexed_nearest(entry, query, search, read)
            })
            .into_iter()
            .collect::<Result<Vec<_>, ReadError>>()
            .map(Some)
        })
    }

    /// Node `id`'s vector of `property` as `view` sees it (any label), for
    /// a reranking of search results at the view.
    ///
    /// # Errors
    ///
    /// Fails when a part the node's row needs is on file.
    pub fn vector_at(
        &self,
        id: NodeId,
        property: &str,
        view: ReadView,
    ) -> grafeo_common::utils::error::Result<Option<Arc<[f32]>>> {
        self.read_with(|inner| match inner.keys.get_id(property) {
            Some(key) => inner.vector_at(id.as_u64(), None, key, Read::view(view)),
            None => Ok(None),
        })
    }

    /// The nodes, ascending, whose vector of `property` or labels may differ
    /// from their state at `epoch`, deleted and pending ones too: what an
    /// index built at `epoch` may lack. Complete while a reader pins `epoch`,
    /// as no version after it is collected then.
    #[must_use]
    pub fn nodes_changed_after(&self, property: &str, epoch: EpochId) -> Vec<NodeId> {
        self.inner
            .read()
            .rows_changed_after(property, epoch.as_u64(), &|_| true)
    }

    /// Retrieves the vector index for a label and a property, built now if it
    /// waits for its first use. `None` without the index, or when that build
    /// fails (a search gives the error).
    ///
    /// The handle is for reads (searches, lengths, statistics). Write through the store, which
    /// counts what the index holds: an insert or a removal made through the handle leaves the
    /// store's memory account stale.
    #[must_use]
    pub fn get_vector_index(&self, label: &str, property: &str) -> Option<Arc<VectorIndexKind>> {
        self.require_vector_index(label, property).ok()?;
        self.inner
            .read()
            .indexes
            .vector
            .get(&search_key(label, property))
            .map(|entry| Arc::clone(&entry.index))
    }

    /// The quantization of the vector index on `label` and `property`, built
    /// or declared; `None` without the index.
    #[must_use]
    pub fn vector_index_quantization(
        &self,
        label: &str,
        property: &str,
    ) -> Option<QuantizationType> {
        let inner = self.inner.read();
        let entry = inner.indexes.vector.get(&search_key(label, property))?;
        Some(
            entry
                .index
                .quantization_type()
                .unwrap_or(QuantizationType::None),
        )
    }

    /// Removes the vector index for a label and a property, built or declared.
    /// Returns `true` if the index existed and was removed.
    pub fn remove_vector_index(&self, label: &str, property: &str) -> bool {
        let mut inner = self.inner.write();
        inner.indexes.drop_slot(Kind::Vector, Some(label), property);
        self.note_declared(&inner.indexes);
        let removed = inner.counting(Touched::none(), |inner| {
            inner
                .indexes
                .vector
                .remove(&search_key(label, property))
                .is_some()
        });
        inner.settle();
        removed
    }

    /// The vector indexes of this store: label, property, heap bytes and
    /// vectors. The bytes are as the account counts them (`counted`), without
    /// a walk, or by one.
    pub(in crate::graph::rowgroup) fn vector_index_figures(
        &self,
        counted: bool,
    ) -> Vec<(String, String, usize, usize)> {
        let inner = self.inner.read();
        let indexes = &inner.indexes;
        let figures = indexes.vector.iter().map(|(key, entry)| {
            let waiting = indexes.members_counted(Kind::Vector, key);
            (
                key.label.clone(),
                key.property.clone(),
                if counted {
                    entry.counted_bytes()
                } else {
                    entry.walk_bytes()
                },
                waiting.unwrap_or_else(|| entry.index.len()),
            )
        });
        figures.collect()
    }

    /// Whether a part its vector indexes read only the database file holds:
    /// the versions or the indexed column of a row group with an index's
    /// label, which an open has not loaded yet, also of an index that waits
    /// for its first use. Its named graphs' are not asked.
    #[must_use]
    pub fn vector_index_parts_on_file(&self) -> bool {
        let inner = self.inner.read();
        inner.indexes.vector.keys().any(|key| {
            inner
                .label_column_on_file(&key.label, &key.property)
                .is_some()
        })
    }

    /// Returns all vector indexes as `(label, property, index)`: one that
    /// waits for its first use is empty.
    #[must_use]
    pub fn vector_index_entries(&self) -> Vec<(String, String, Arc<VectorIndexKind>)> {
        self.inner
            .read()
            .indexes
            .vector
            .iter()
            .map(|(key, entry)| {
                (
                    key.label.clone(),
                    key.property.clone(),
                    Arc::clone(&entry.index),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use grafeo_common::types::Value;

    use super::{QuantizationType, VectorAccessor, vector_index_bytes_per_node};
    use crate::graph::conformance::{Tx, people};
    use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause, RowGroupStore};
    use crate::index::vector::{DistanceMetric, HnswConfig, HnswIndex, VectorIndexKind};

    /// A vector index build reserves the code its quantization keeps per node and the graph's
    /// neighbours, not a full-precision vector: the index reads the vectors from the rows.
    #[test]
    fn a_vector_index_build_reserves_its_code_not_the_vector() {
        let per_node = |quantization| vector_index_bytes_per_node(Some(768), quantization);
        assert_eq!(per_node(QuantizationType::None), 256);
        assert_eq!(per_node(QuantizationType::Scalar), 256);
        assert_eq!(per_node(QuantizationType::Binary), 96 + 256);
        assert_eq!(
            per_node(QuantizationType::Product { num_subvectors: 16 }),
            16 + 256
        );
    }

    /// A dead node's vector is there for its index until its reclamation
    /// (#660): the index still links through it, so a measure of it must
    /// not read as an unknown vector.
    #[test]
    fn a_waiting_nodes_vector_is_measured_until_its_reclamation() {
        let store = RowGroupStore::new();
        store.set_reclaim_limit(usize::MAX);
        let index = Arc::new(VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
            2,
            DistanceMetric::Euclidean,
        ))));
        store
            .add_vector_index("Person", "embedding", Arc::clone(&index))
            .unwrap();
        let people = people(&store).unwrap();
        let mut tx = Tx::begin(&store, 10);
        tx.set_node(
            people.alix,
            "embedding",
            Value::Vector(vec![1.0, 0.0].into()),
        )
        .unwrap();
        tx.commit().unwrap();
        let mut tx = Tx::begin(&store, 11);
        tx.delete_edge(people.alix_gus).unwrap();
        tx.delete_node(people.alix).unwrap();
        let deleted = tx.commit().unwrap();
        store.collect(deleted);
        assert_eq!(store.reclaimable().rows, 2, "Alix and her edge wait");

        let measured = |store: &RowGroupStore| {
            store
                .inner
                .read()
                .newest_vectors("embedding")
                .get_vector(people.alix)
        };
        assert_eq!(
            measured(&store).as_deref(),
            Some(&[1.0, 0.0][..]),
            "it waits"
        );
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_eq!(measured(&store), None, "reclaimed");
    }
}
