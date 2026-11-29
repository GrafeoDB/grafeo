//! The row-group store's vector indexes: an HNSW index per label and key
//! that holds the newest vector of each node with the label, and the
//! searches at a view (see the parent module).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use grafeo_common::types::{ArcStr, NodeId, PropertyKey, ReadView, Value};
use grafeo_common::utils::hash::FxHashSet;

use super::super::{ABSENT, Inner, PENDING, ROWS_PER_GROUP, Read, RowGroupStore, Touched};
use super::IndexSearch;
use super::key::{SearchKey, search_key};
use crate::index::ranking::by_ascending_distance;
use crate::index::vector::{
    DistanceMetric, HnswConfig, VectorAccessor, VectorIndexKind, brute_force_knn, compute_distance,
    is_indexable,
};

/// The search beam width of a search through an index, as `LpgStore`'s.
const EF: usize = 64;

/// A vector index of the store, with the label and key it indexes.
pub(super) struct VectorEntry {
    label: ArcStr,
    property: PropertyKey,
    index: Arc<VectorIndexKind>,
    /// The index's heap bytes as the store's writes last left them (see
    /// [`VectorIndexKind::counted_bytes`]).
    counted: AtomicUsize,
}

impl VectorEntry {
    /// The index's heap bytes as the writes keep them: one load.
    pub(super) fn counted_bytes(&self) -> usize {
        self.counted.load(Ordering::Relaxed)
    }

    /// The index's heap bytes by a walk of its topology: the oracle.
    pub(super) fn walk_bytes(&self) -> usize {
        self.index.heap_memory_bytes()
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
/// copy, which writes every group.
pub(in crate::graph::rowgroup) struct TakenVectorIndex {
    pub(in crate::graph::rowgroup) label: String,
    pub(in crate::graph::rowgroup) property: String,
    pub(in crate::graph::rowgroup) index: Arc<VectorIndexKind>,
    pub(in crate::graph::rowgroup) touched: FxHashSet<u64>,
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
}

impl VectorAccessor for NewestVectors<'_> {
    fn get_vector(&self, id: NodeId) -> Option<Arc<[f32]>> {
        let (group, row) = self.inner.node(id.as_u64())?;
        match group.columns.get(self.key?, row)? {
            Value::Vector(vector) => Some(vector),
            _ => None,
        }
    }
}

impl Inner {
    /// The vector indexes by label and property, each with the row groups
    /// its writes touched since it was taken before: taken from it when
    /// `take`, none otherwise.
    pub(in crate::graph::rowgroup) fn taken_vector_indexes(
        &self,
        take: bool,
    ) -> Vec<TakenVectorIndex> {
        let mut taken: Vec<TakenVectorIndex> = self
            .indexes
            .vector
            .iter()
            .map(|(key, entry)| TakenVectorIndex {
                label: key.label.clone(),
                property: key.property.clone(),
                index: Arc::clone(&entry.index),
                touched: if take {
                    entry.index.hnsw().take_touched()
                } else {
                    FxHashSet::default()
                },
            })
            .collect();
        taken.sort_by(|a, b| (&a.label, &a.property).cmp(&(&b.label, &b.property)));
        taken
    }

    /// The node rows, ascending, whose state as an index on `property`
    /// reads it may differ from their state at `epoch`: their create, a
    /// write over their value of the key, or a write over their labels is
    /// pending or after `epoch`, or they are deleted and not yet collected.
    /// A deleted node stays in the index until the collect takes its row
    /// out (`unindex`), while the rows at `epoch` hold no deleted row; a
    /// value or a label removed leaves the index at once
    /// (`sync_vector_entry`). Only a row with a stamp or a chain can (see
    /// [`unsettled_rows`](Self::unsettled_rows)).
    pub(in crate::graph::rowgroup) fn rows_changed_after(
        &self,
        property: &str,
        epoch: u64,
    ) -> Vec<NodeId> {
        let key = self.keys.get_id(property);
        let after = |stamp: u64| stamp != ABSENT && (stamp & PENDING != 0 || stamp > epoch);
        let mut rows = Vec::new();
        for (index, group) in &self.nodes {
            let base = index * ROWS_PER_GROUP;
            for row in Self::unsettled_rows(group, key) {
                let version = group.versions.get(row);
                let changed = after(version.created)
                    || version.deleted != ABSENT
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
        rows
    }

    /// The newest vectors of `property`.
    fn newest_vectors(&self, property: &str) -> NewestVectors<'_> {
        NewestVectors {
            inner: self,
            key: self.keys.get_id(property),
        }
    }

    /// The vector `entry`'s index holds for node `raw`: the node's newest
    /// value of the key, when it is a vector the index can measure and the
    /// node has the label now.
    fn newest_vector(&self, raw: u64, entry: &VectorEntry) -> Option<Arc<[f32]>> {
        let (group, row) = self.node(raw)?;
        let label = self.label_id(&entry.label)?;
        if !group.labels.get(&label).is_some_and(|rows| rows.get(row)) {
            return None;
        }
        match group
            .columns
            .get(self.keys.get_id(entry.property.as_str())?, row)?
        {
            Value::Vector(vector) if is_indexable(&vector, entry.index.config().dimensions) => {
                Some(vector)
            }
            _ => None,
        }
    }

    /// Brings `entry`'s index in line with node `raw`'s newest state: it
    /// holds the node's vector, taken again when `value_changed` or when it
    /// lacks it, or it does not hold the node.
    fn sync_vector_entry(&self, raw: u64, entry: &VectorEntry, value_changed: bool) {
        let id = NodeId::new(raw);
        let vectors = self.newest_vectors(entry.property.as_str());
        match self.newest_vector(raw, entry) {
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
    }

    /// Brings the vector indexes on key `key` (`None`: any) and of label
    /// `label` (`None`: any) in line with node `raw` (see
    /// [`sync_vector_entry`](Self::sync_vector_entry)).
    pub(in crate::graph::rowgroup) fn sync_vectors(
        &self,
        raw: u64,
        key: Option<&str>,
        label: Option<&str>,
        value_changed: bool,
    ) {
        for entry in self.indexes.vector.values() {
            if key.is_some_and(|key| key != entry.property.as_str())
                || label.is_some_and(|label| label != entry.label.as_str())
            {
                continue;
            }
            self.sync_vector_entry(raw, entry, value_changed);
        }
    }

    /// Takes node `id` out of every vector index, mending the links of the
    /// nodes around it while their vectors are in place.
    pub(in crate::graph::rowgroup) fn unindex_vectors(&self, id: NodeId) {
        for entry in self.indexes.vector.values() {
            if entry.index.contains(id) {
                entry
                    .index
                    .remove(id, &self.newest_vectors(entry.property.as_str()));
                entry.note();
            }
        }
    }

    /// Brings a vector index the store takes in line with the newest state
    /// of the nodes whose versions readers may tell apart (see
    /// `reconcile_text`).
    fn reconcile_vectors(&self, entry: &VectorEntry) {
        let key = self.keys.get_id(entry.property.as_str());
        // Only the listed row groups hold stamps or chains (`collect`).
        for (number, group) in self.listed_node_groups() {
            let base = number * ROWS_PER_GROUP;
            for row in Self::unsettled_rows(group, key) {
                let value_changed =
                    key.is_some_and(|key| group.columns.kept(key, row).next().is_some());
                self.sync_vector_entry(base + row as u64, entry, value_changed);
            }
        }
    }

    /// Node `raw`'s vector of key `key` as `read` sees the node, when the
    /// node has label id `label` (`None`: any label) at the view.
    fn vector_at(&self, raw: u64, label: Option<u32>, key: u32, read: Read) -> Option<Arc<[f32]>> {
        let (group, row) = self.node(raw)?;
        if !group.version(row).visible(read)
            || label.is_some_and(|label| !group.has_label_at(row, label, read))
        {
            return None;
        }
        match group.columns.get_at(key, row, read)? {
            Value::Vector(vector) => Some(vector),
            _ => None,
        }
    }

    /// The vectors of `property` of the nodes `read` sees with `label`
    /// (every node it sees without one), for a scan.
    fn scanned_vectors(
        &self,
        label: Option<&str>,
        property: &str,
        read: Read,
    ) -> Vec<(NodeId, Arc<[f32]>)> {
        let Some(key) = self.keys.get_id(property) else {
            return Vec::new();
        };
        let label = match label {
            Some(name) => match self.label_id(name) {
                Some(label) => Some(label),
                None => return Vec::new(),
            },
            None => None,
        };
        let mut found = Vec::new();
        for (number, group) in &self.nodes {
            let base = number * ROWS_PER_GROUP;
            for (row, _) in group.versions.rows() {
                let raw = base + row as u64;
                if let Some(vector) = self.vector_at(raw, label, key, read) {
                    found.push((NodeId::new(raw), vector));
                }
            }
        }
        found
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
    ) -> grafeo_common::utils::error::Result<Vec<(NodeId, f64)>> {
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
        let vectors = self.scanned_vectors(label, property, read);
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
    ) -> grafeo_common::utils::error::Result<Vec<(NodeId, f32)>> {
        // The running query's deadline, a unit of work per fetch, per node the index search
        // expands, per candidate and per changed row.
        let mut ticker = crate::execution::deadline::Ticker::new();
        let timeout = |_| {
            grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::timeout(),
            )
        };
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
                if !changed.contains(&id.as_u64()) && self.node_visible(id.as_u64(), read) {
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
                if let Some(vector) = self.vector_at(raw, Some(label), key, read)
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
    ) -> Vec<(NodeId, f64)> {
        let mut found: Vec<(NodeId, f64)> = self
            .scanned_vectors(label, property, read)
            .into_iter()
            .filter(|(_, vector)| vector.len() == query.len())
            .filter_map(|(id, vector)| {
                let distance = f64::from(compute_distance(query, &vector, metric));
                (distance <= threshold).then_some((id, distance))
            })
            .collect();
        found.sort_by(by_ascending_distance);
        found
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
    /// Stores a vector index for a label and a property, in place of one on
    /// the same pair (see `LpgStore::add_vector_index`). The store keeps it
    /// from then on: the writes give it each node's newest vector. It first
    /// brings the index in line with the newest state of the nodes whose
    /// versions readers may tell apart (see
    /// [`add_text_index`](Self::add_text_index)).
    pub fn add_vector_index(&self, label: &str, property: &str, index: Arc<VectorIndexKind>) {
        let mut inner = self.inner.write();
        let entry = VectorEntry {
            label: ArcStr::from(label),
            property: PropertyKey::new(property),
            counted: AtomicUsize::new(index.counted_bytes()),
            index,
        };
        inner.counting(Touched::none(), |inner| {
            inner.reconcile_vectors(&entry);
            inner
                .indexes
                .vector
                .insert(SearchKey::new(label, property), entry);
        });
        inner.settle();
    }

    /// The nodes `view` sees nearest to `query`, nearest first, through the
    /// vector index on `label` and `property`, by the index's metric, with
    /// `search`'s `k`, beam width and allowed nodes: the database's
    /// `vector_search`. The index holds each node's newest vector; the nodes
    /// whose vector or labels a version some reader may still need holds are
    /// measured at the view instead, so the answer is the view's. `None`
    /// without the index.
    ///
    /// The store's lock is held for the search, and no other lock is taken
    /// with it but the index's own, in the order the writes take them.
    ///
    /// # Errors
    ///
    /// The timeout of a search past the running query's deadline.
    pub fn vector_index_search_at(
        &self,
        label: &str,
        property: &str,
        query: &[f32],
        search: IndexSearch<'_>,
        view: ReadView,
    ) -> grafeo_common::utils::error::Result<Option<Vec<(NodeId, f32)>>> {
        let inner = self.inner.read();
        let Some(entry) = inner.indexes.vector.get(&search_key(label, property)) else {
            return Ok(None);
        };
        inner
            .indexed_nearest(entry, query, search, Read::view(view))
            .map(Some)
    }

    /// [`vector_index_search_at`](Self::vector_index_search_at) for each of
    /// `queries`, in their order, under one hold of the store's lock (in
    /// parallel with the `parallel` feature). `None` without the index.
    ///
    /// # Errors
    ///
    /// The timeout of a search past the running query's deadline.
    pub fn vector_index_batch_search_at(
        &self,
        label: &str,
        property: &str,
        queries: &[Vec<f32>],
        search: IndexSearch<'_>,
        view: ReadView,
    ) -> grafeo_common::utils::error::Result<Option<Vec<Vec<(NodeId, f32)>>>> {
        let inner = self.inner.read();
        let Some(entry) = inner.indexes.vector.get(&search_key(label, property)) else {
            return Ok(None);
        };
        let read = Read::view(view);
        crate::index::vector::batch::map(queries, |query| {
            inner.indexed_nearest(entry, query, search, read)
        })
        .into_iter()
        .collect::<grafeo_common::utils::error::Result<Vec<_>>>()
        .map(Some)
    }

    /// Node `id`'s vector of `property` as `view` sees it (any label), for
    /// a reranking of search results at the view.
    #[must_use]
    pub fn vector_at(&self, id: NodeId, property: &str, view: ReadView) -> Option<Arc<[f32]>> {
        let inner = self.inner.read();
        let key = inner.keys.get_id(property)?;
        inner.vector_at(id.as_u64(), None, key, Read::view(view))
    }

    /// Retrieves the vector index for a label and a property.
    ///
    /// The handle is for reads (searches, lengths, statistics). Write through the store, which
    /// counts what the index holds: an insert or a removal made through the handle leaves the
    /// store's memory account stale.
    #[must_use]
    pub fn get_vector_index(&self, label: &str, property: &str) -> Option<Arc<VectorIndexKind>> {
        self.inner
            .read()
            .indexes
            .vector
            .get(&search_key(label, property))
            .map(|entry| Arc::clone(&entry.index))
    }

    /// Removes the vector index for a label and a property. Returns `true`
    /// if the index existed and was removed.
    pub fn remove_vector_index(&self, label: &str, property: &str) -> bool {
        let mut inner = self.inner.write();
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

    /// The vector indexes of this store as the account counts them: label,
    /// property, heap bytes and vectors, without a walk.
    pub(in crate::graph::rowgroup) fn vector_index_figures(
        &self,
    ) -> Vec<(String, String, usize, usize)> {
        self.inner
            .read()
            .indexes
            .vector
            .iter()
            .map(|(key, entry)| {
                (
                    key.label.clone(),
                    key.property.clone(),
                    entry.counted_bytes(),
                    entry.index.len(),
                )
            })
            .collect()
    }

    /// Returns all vector indexes as `(label, property, index)`.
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
