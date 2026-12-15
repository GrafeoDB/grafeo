//! Vector similarity search support.
//!
//! This module provides infrastructure for storing and searching vector embeddings,
//! enabling AI/ML use cases like RAG, semantic search, and recommendations.
//!
//! # Distance Metrics
//!
//! Choose the metric based on your embedding type:
//!
//! | Metric | Best For | Range |
//! |--------|----------|-------|
//! | [`Cosine`](DistanceMetric::Cosine) | Normalized embeddings (text) | [0, 2] |
//! | [`Euclidean`](DistanceMetric::Euclidean) | Raw embeddings | [0, inf) |
//! | [`DotProduct`](DistanceMetric::DotProduct) | Max inner product search | (-inf, inf) |
//! | [`Manhattan`](DistanceMetric::Manhattan) | Outlier-resistant | [0, inf) |
//!
//! # Index Types
//!
//! | Index | Complexity | Use Case |
//! |-------|------------|----------|
//! | [`brute_force_knn`] | O(n) | Small datasets, exact results |
//! | [`HnswIndex`] | O(log n) | Large datasets, approximate results |
//!
//! # Example
//!
//! ```
//! use grafeo_core::index::vector::{compute_distance, DistanceMetric, brute_force_knn};
//! use grafeo_common::types::NodeId;
//!
//! // Compute distance between two vectors
//! let query = [0.1f32, 0.2, 0.3];
//! let doc1 = [0.1f32, 0.2, 0.35];
//! let doc2 = [0.5f32, 0.6, 0.7];
//!
//! let dist1 = compute_distance(&query, &doc1, DistanceMetric::Cosine);
//! let dist2 = compute_distance(&query, &doc2, DistanceMetric::Cosine);
//!
//! // doc1 is more similar (smaller distance)
//! assert!(dist1 < dist2);
//!
//! // Brute-force k-NN search
//! let vectors = vec![
//!     (NodeId::new(1), doc1.as_slice()),
//!     (NodeId::new(2), doc2.as_slice()),
//! ];
//!
//! let results = brute_force_knn(vectors.into_iter(), &query, 1, DistanceMetric::Cosine);
//! assert_eq!(results[0].0, NodeId::new(1)); // doc1 is closest
//! ```
//!
//! # HNSW Index (requires `vector-index` feature)
//!
//! For larger datasets, use the HNSW approximate nearest neighbor index:
//!
//! ```no_run
//! # #[cfg(feature = "vector-index")]
//! # {
//! use grafeo_core::index::vector::{
//!     DistanceMetric, HnswConfig, HnswIndex, VectorAccessor, VectorIndexBuilder,
//! };
//! use grafeo_common::types::NodeId;
//! use std::sync::Arc;
//! use std::collections::HashMap;
//!
//! let config = HnswConfig::new(384, DistanceMetric::Cosine);
//! let mut builder = VectorIndexBuilder::new(HnswIndex::new(config));
//!
//! // Build an accessor backed by a HashMap
//! let mut map: HashMap<NodeId, Arc<[f32]>> = HashMap::new();
//! let embedding: Arc<[f32]> = vec![0.1f32; 384].into();
//! map.insert(NodeId::new(1), embedding.clone());
//! let accessor = |id: NodeId| -> Option<Arc<[f32]>> { map.get(&id).cloned() };
//!
//! // Insert vectors while building (the accessor reads the neighbors')
//! builder.insert(NodeId::new(1), &embedding, &accessor);
//! let index = builder.finish();
//!
//! // Search (O(log n))
//! let query = vec![0.15f32; 384];
//! let results = index.search(&query, 10, &accessor);
//! # }
//! ```

mod accessor;
mod distance;
mod mmr;
pub mod quantization;
mod simd;
pub mod storage;
pub mod zone_map;

#[cfg(all(test, feature = "vector-index"))]
mod allowlist_tests;
#[cfg(feature = "vector-index")]
pub(crate) mod batch;
#[cfg(feature = "vector-index")]
mod config;
#[cfg(feature = "vector-index")]
mod hnsw;
#[cfg(feature = "vector-index")]
pub mod paged_topology;
#[cfg(feature = "vector-index")]
mod quantized_hnsw;
#[cfg(feature = "vector-index")]
pub mod section;

pub use accessor::{PropertyVectorAccessor, VectorAccessor, VectorAccessorKind};
pub use distance::{
    DistanceMetric, compute_distance, cosine_distance, cosine_similarity, dot_product,
    euclidean_distance, euclidean_distance_squared, l2_norm, manhattan_distance, normalize,
    simd_support,
};
pub use mmr::mmr_select;
pub use quantization::{BinaryQuantizer, ProductQuantizer, QuantizationType, ScalarQuantizer};
#[cfg(feature = "mmap")]
pub use storage::MmapStorage;
pub use storage::{RamStorage, StorageBackend, VectorStorage};
pub use zone_map::VectorZoneMap;

#[cfg(feature = "vector-index")]
pub use config::HnswConfig;
#[cfg(feature = "vector-index")]
pub(crate) use hnsw::BrokenLink;
#[cfg(feature = "vector-index")]
pub use hnsw::{HnswIndex, SavedNode, SavingGuard, TOUCH_SHIFT};
#[cfg(feature = "vector-index")]
pub use quantized_hnsw::{QuantizedHnswIndex, SavedQuantizer};
#[cfg(feature = "vector-index")]
pub use section::VectorStoreSection;
// VectorIndexKind is defined below in this file (not in a sub-module).

use grafeo_common::types::NodeId;
#[cfg(feature = "vector-index")]
use grafeo_common::utils::error::Result;
#[cfg(feature = "vector-index")]
use std::collections::HashSet;

// ── TopologyVisitor ────────────────────────────────────────────────

/// Receives an HNSW topology one node at a time.
///
/// [`HnswIndex::visit_topology`] calls [`header`](Self::header) once, then
/// [`node`](Self::node) for every node in increasing id order, so a visitor
/// can write the topology out without holding a copy of it.
#[cfg(feature = "vector-index")]
pub trait TopologyVisitor {
    /// Receives the entry point, the top level and the number of nodes that
    /// follow.
    ///
    /// # Errors
    ///
    /// Returns the visitor's own error, which ends the visit.
    fn header(
        &mut self,
        entry_point: Option<NodeId>,
        max_level: usize,
        node_count: usize,
    ) -> Result<()>;

    /// Receives node `id` and its neighbor lists, layer 0 first.
    ///
    /// # Errors
    ///
    /// Returns the visitor's own error, which ends the visit.
    fn node(&mut self, id: NodeId, layers: &[Vec<NodeId>]) -> Result<()>;
}

// ── VectorIndexKind ────────────────────────────────────────────────

/// Unified enum for vector indexes stored in the LPG store.
///
/// Wraps either a plain [`HnswIndex`] or a [`QuantizedHnswIndex`],
/// allowing the store and engine to handle both through a single type.
#[cfg(feature = "vector-index")]
pub enum VectorIndexKind {
    /// Standard full-precision HNSW index.
    Hnsw(HnswIndex),
    /// Quantized HNSW index (scalar, binary, or product quantization).
    Quantized(QuantizedHnswIndex),
}

#[cfg(feature = "vector-index")]
impl VectorIndexKind {
    /// Returns the HNSW configuration.
    #[must_use]
    pub fn config(&self) -> &HnswConfig {
        match self {
            Self::Hnsw(idx) => idx.config(),
            Self::Quantized(idx) => idx.config(),
        }
    }

    /// Returns the number of vectors in the index.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Hnsw(idx) => idx.len(),
            Self::Quantized(idx) => idx.len(),
        }
    }

    /// Returns true if the index is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Hnsw(idx) => idx.is_empty(),
            Self::Quantized(idx) => idx.is_empty(),
        }
    }

    /// Returns true if the index contains the given ID.
    #[must_use]
    pub fn contains(&self, id: NodeId) -> bool {
        match self {
            Self::Hnsw(idx) => idx.contains(id),
            Self::Quantized(idx) => idx.contains(id),
        }
    }

    /// Removes a vector from the index, mending the links of the nodes that
    /// led to it (see [`HnswIndex::remove`]).
    ///
    /// The accessor reads the vectors of those nodes.
    pub(crate) fn remove(&self, id: NodeId, accessor: &impl VectorAccessor) -> bool {
        match self {
            Self::Hnsw(idx) => idx.remove(id, accessor),
            Self::Quantized(idx) => idx.remove(id, accessor),
        }
    }

    /// Inserts a vector into the index.
    ///
    /// The accessor reads the other members' vectors (neighbor distances,
    /// and a quantizer's training).
    pub(crate) fn insert(&self, id: NodeId, vector: &[f32], accessor: &impl VectorAccessor) {
        match self {
            Self::Hnsw(idx) => idx.insert(id, vector, accessor),
            Self::Quantized(idx) => idx.insert(id, vector, accessor),
        }
    }

    /// Searches for the k nearest neighbors.
    #[must_use]
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        accessor: &impl VectorAccessor,
    ) -> Vec<(NodeId, f32)> {
        match self {
            Self::Hnsw(idx) => idx.search(query, k, accessor),
            Self::Quantized(idx) => idx.search(query, k, accessor),
        }
    }

    /// Searches with a custom ef (beam width) parameter.
    #[must_use]
    pub fn search_with_ef(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        accessor: &impl VectorAccessor,
    ) -> Vec<(NodeId, f32)> {
        match self {
            Self::Hnsw(idx) => idx.search_with_ef(query, k, ef, accessor),
            Self::Quantized(idx) => idx.search_with_ef(query, k, ef, accessor),
        }
    }

    /// Searches with an allowlist filter.
    #[must_use]
    pub fn search_with_filter(
        &self,
        query: &[f32],
        k: usize,
        allowlist: &HashSet<NodeId>,
        accessor: &impl VectorAccessor,
    ) -> Vec<(NodeId, f32)> {
        match self {
            Self::Hnsw(idx) => idx.search_with_filter(query, k, allowlist, accessor),
            Self::Quantized(idx) => idx.search_with_filter(query, k, allowlist, accessor),
        }
    }

    /// Searches with a custom ef and an allowlist filter.
    #[must_use]
    pub fn search_with_ef_and_filter(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        allowlist: &HashSet<NodeId>,
        accessor: &impl VectorAccessor,
    ) -> Vec<(NodeId, f32)> {
        match self {
            Self::Hnsw(idx) => idx.search_with_ef_and_filter(query, k, ef, allowlist, accessor),
            Self::Quantized(idx) => {
                idx.search_with_ef_and_filter(query, k, ef, allowlist, accessor)
            }
        }
    }

    /// The search behind every `search` method of either kind: the `k` nearest nodes to `query`,
    /// with beam width `ef` (`None`: the index's own, scaled for an allowlist as
    /// [`search_with_filter`](Self::search_with_filter) scales it), among `allowlist` when given,
    /// calling `visit` before each node the graph search expands, so a caller can bound the work
    /// (a query's deadline).
    ///
    /// # Errors
    ///
    /// The first error of `visit`, which ends the search.
    pub fn search_visiting<E>(
        &self,
        query: &[f32],
        k: usize,
        ef: Option<usize>,
        allowlist: Option<&HashSet<NodeId>>,
        accessor: &impl VectorAccessor,
        visit: &mut impl FnMut() -> std::result::Result<(), E>,
    ) -> std::result::Result<Vec<(NodeId, f32)>, E> {
        match self {
            Self::Hnsw(idx) => {
                let ef = ef.unwrap_or_else(|| match allowlist {
                    Some(allowlist) => idx.filtered_ef(k, allowlist),
                    None => idx.config().ef,
                });
                idx.search_visiting(query, k, ef, allowlist, accessor, visit)
            }
            Self::Quantized(idx) => {
                let ef = ef.unwrap_or_else(|| match allowlist {
                    Some(allowlist) => idx.filtered_ef(k, allowlist),
                    None => idx.config().ef,
                });
                idx.search_visiting(query, k, ef, allowlist, accessor, visit)
            }
        }
    }

    /// Batch search for multiple queries.
    #[must_use]
    pub fn batch_search(
        &self,
        queries: &[Vec<f32>],
        k: usize,
        accessor: &impl VectorAccessor,
    ) -> Vec<Vec<(NodeId, f32)>> {
        match self {
            Self::Hnsw(idx) => idx.batch_search(queries, k, accessor),
            Self::Quantized(idx) => idx.batch_search(queries, k, accessor),
        }
    }

    /// Batch search with custom ef for multiple queries.
    #[must_use]
    pub fn batch_search_with_ef(
        &self,
        queries: &[Vec<f32>],
        k: usize,
        ef: usize,
        accessor: &impl VectorAccessor,
    ) -> Vec<Vec<(NodeId, f32)>> {
        match self {
            Self::Hnsw(idx) => idx.batch_search_with_ef(queries, k, ef, accessor),
            Self::Quantized(idx) => idx.batch_search_with_ef(queries, k, ef, accessor),
        }
    }

    /// Batch search with an allowlist filter for multiple queries.
    #[must_use]
    pub fn batch_search_with_filter(
        &self,
        queries: &[Vec<f32>],
        k: usize,
        allowlist: &HashSet<NodeId>,
        accessor: &impl VectorAccessor,
    ) -> Vec<Vec<(NodeId, f32)>> {
        match self {
            Self::Hnsw(idx) => idx.batch_search_with_filter(queries, k, allowlist, accessor),
            Self::Quantized(idx) => idx.batch_search_with_filter(queries, k, allowlist, accessor),
        }
    }

    /// Batch search with custom ef and an allowlist filter.
    #[must_use]
    pub fn batch_search_with_ef_and_filter(
        &self,
        queries: &[Vec<f32>],
        k: usize,
        ef: usize,
        allowlist: &HashSet<NodeId>,
        accessor: &impl VectorAccessor,
    ) -> Vec<Vec<(NodeId, f32)>> {
        match self {
            Self::Hnsw(idx) => {
                idx.batch_search_with_ef_and_filter(queries, k, ef, allowlist, accessor)
            }
            Self::Quantized(idx) => {
                idx.batch_search_with_ef_and_filter(queries, k, ef, allowlist, accessor)
            }
        }
    }

    /// Snapshot the HNSW topology for serialization.
    #[must_use]
    pub fn snapshot_topology(&self) -> (Option<NodeId>, usize, Vec<(NodeId, Vec<Vec<NodeId>>)>) {
        match self {
            Self::Hnsw(idx) => idx.snapshot_topology(),
            Self::Quantized(idx) => idx.snapshot_topology(),
        }
    }

    /// Restore topology from a snapshot.
    pub(crate) fn restore_topology(
        &self,
        entry_point: Option<NodeId>,
        max_level: usize,
        node_data: Vec<(NodeId, Vec<Vec<NodeId>>)>,
    ) {
        match self {
            Self::Hnsw(idx) => idx.restore_topology(entry_point, max_level, node_data),
            Self::Quantized(idx) => idx.restore_topology(entry_point, max_level, node_data),
        }
    }

    /// Hands the topology to `visitor` one node at a time, in increasing id
    /// order (see [`HnswIndex::visit_topology`]).
    ///
    /// The index's read locks (nodes, entry point and level) are held for the
    /// whole visit: while a checkpoint writes the topology, inserts into this
    /// index wait, and so do searches that arrive after a waiting insert
    /// (`parking_lot`'s locks are fair). Memory meanwhile: the checkpoint
    /// holds one piece and one node's bytes, and a heap-backed index first
    /// sorts a reference to each of its nodes (16 bytes per node, O(node
    /// count)); an mmap-backed one reuses one node's lists from node to node.
    ///
    /// # Errors
    ///
    /// Returns the first error `visitor` returns.
    pub fn visit_topology(&self, visitor: &mut dyn TopologyVisitor) -> Result<()> {
        match self {
            Self::Hnsw(idx) => idx.visit_topology(visitor),
            Self::Quantized(idx) => idx.visit_topology(visitor),
        }
    }

    /// Starts restoring a topology node by node (see
    /// [`HnswIndex::begin_restore`]).
    pub(crate) fn begin_restore(
        &self,
        entry_point: Option<NodeId>,
        max_level: usize,
        node_count: usize,
    ) {
        match self {
            Self::Hnsw(idx) => idx.begin_restore(entry_point, max_level, node_count),
            Self::Quantized(idx) => idx.begin_restore(entry_point, max_level, node_count),
        }
    }

    /// Restores one node of a topology begun with
    /// [`begin_restore`](Self::begin_restore) (see
    /// [`HnswIndex::restore_node`]).
    pub(crate) fn restore_node(&self, id: NodeId, layers: Vec<Vec<NodeId>>) {
        match self {
            Self::Hnsw(idx) => idx.restore_node(id, layers),
            Self::Quantized(idx) => idx.restore_node(id, layers),
        }
    }

    /// The first neighbor reference that breaks the rules of the topology
    /// (see [`HnswIndex::first_broken_link`]).
    pub(crate) fn first_broken_link(&self) -> Option<BrokenLink> {
        match self {
            Self::Hnsw(idx) => idx.first_broken_link(),
            Self::Quantized(idx) => idx.first_broken_link(),
        }
    }

    /// Returns estimated heap memory in bytes: a walk, the oracle of
    /// [`counted_bytes`](Self::counted_bytes).
    #[must_use]
    pub fn heap_memory_bytes(&self) -> usize {
        match self {
            Self::Hnsw(idx) => idx.heap_memory_bytes(),
            Self::Quantized(idx) => idx.heap_memory_bytes(),
        }
    }

    /// [`heap_memory_bytes`](Self::heap_memory_bytes), as the writes keep
    /// it: without a walk.
    #[must_use]
    pub fn counted_bytes(&self) -> usize {
        match self {
            Self::Hnsw(idx) => idx.counted_bytes(),
            Self::Quantized(idx) => idx.counted_bytes(),
        }
    }

    /// Returns the quantization type, if this is a quantized index.
    #[must_use]
    pub fn quantization_type(&self) -> Option<QuantizationType> {
        match self {
            Self::Hnsw(_) => None,
            Self::Quantized(idx) => Some(idx.quantization_type()),
        }
    }

    /// A new index of its definition and seed, without a vector.
    pub(crate) fn emptied(&self) -> Self {
        match self {
            Self::Hnsw(idx) => Self::Hnsw(idx.emptied()),
            Self::Quantized(idx) => Self::Quantized(idx.emptied()),
        }
    }

    /// The HNSW index under either kind: the topology and its members.
    #[must_use]
    pub fn hnsw(&self) -> &HnswIndex {
        match self {
            Self::Hnsw(idx) => idx,
            Self::Quantized(idx) => idx.hnsw(),
        }
    }

    /// Returns a reference to the inner `HnswIndex`, if this is a plain HNSW variant.
    #[must_use]
    pub fn as_hnsw(&self) -> Option<&HnswIndex> {
        match self {
            Self::Hnsw(idx) => Some(idx),
            Self::Quantized(_) => None,
        }
    }

    /// Returns a reference to the inner `QuantizedHnswIndex`, if quantized.
    #[must_use]
    pub fn as_quantized(&self) -> Option<&QuantizedHnswIndex> {
        match self {
            Self::Hnsw(_) => None,
            Self::Quantized(idx) => Some(idx),
        }
    }
}

#[cfg(feature = "vector-index")]
impl From<HnswIndex> for VectorIndexKind {
    fn from(idx: HnswIndex) -> Self {
        Self::Hnsw(idx)
    }
}

#[cfg(feature = "vector-index")]
impl From<QuantizedHnswIndex> for VectorIndexKind {
    fn from(idx: QuantizedHnswIndex) -> Self {
        Self::Quantized(idx)
    }
}

/// A vector index being built: the builder alone holds it, so only it
/// inserts, until [`finish`](Self::finish) gives the index to register (for
/// example with `RowGroupStore::add_vector_index`). An index the store holds
/// changes only through the store's writes: [`VectorIndexKind`],
/// [`HnswIndex`] and [`QuantizedHnswIndex`] have no public mutator.
#[cfg(feature = "vector-index")]
pub struct VectorIndexBuilder {
    index: VectorIndexKind,
}

#[cfg(feature = "vector-index")]
impl VectorIndexBuilder {
    /// A builder of `index`, a new index of either kind.
    #[must_use]
    pub fn new(index: impl Into<VectorIndexKind>) -> Self {
        Self {
            index: index.into(),
        }
    }

    /// Inserts `vector` as node `id`'s. The accessor reads the other
    /// members' vectors (neighbor distances, and a quantizer's training).
    pub fn insert(&mut self, id: NodeId, vector: &[f32], accessor: &impl VectorAccessor) {
        self.index.insert(id, vector, accessor);
    }

    /// The index built, to register.
    #[must_use]
    pub fn finish(self) -> VectorIndexKind {
        self.index
    }
}

/// Configuration for vector search operations.
#[derive(Debug, Clone)]
pub struct VectorConfig {
    /// Expected vector dimensions (for validation).
    pub dimensions: usize,
    /// Distance metric for similarity computation.
    pub metric: DistanceMetric,
}

impl VectorConfig {
    /// Creates a new vector configuration.
    #[must_use]
    pub const fn new(dimensions: usize, metric: DistanceMetric) -> Self {
        Self { dimensions, metric }
    }

    /// Creates a configuration for cosine similarity with the given dimensions.
    #[must_use]
    pub const fn cosine(dimensions: usize) -> Self {
        Self::new(dimensions, DistanceMetric::Cosine)
    }

    /// Creates a configuration for Euclidean distance with the given dimensions.
    #[must_use]
    pub const fn euclidean(dimensions: usize) -> Self {
        Self::new(dimensions, DistanceMetric::Euclidean)
    }
}

impl Default for VectorConfig {
    fn default() -> Self {
        Self {
            dimensions: 384, // Common embedding size (MiniLM, etc.)
            metric: DistanceMetric::default(),
        }
    }
}

/// The first value of `vector` that is NaN or infinite, with its position.
#[must_use]
pub fn first_non_finite(vector: &[f32]) -> Option<(usize, f32)> {
    vector
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
}

/// Whether an index of `dimensions` can measure `vector`: it has that many
/// values, and none of them is NaN or infinite (a distance to such a vector
/// is NaN, which orders before or after every other distance at random).
#[must_use]
pub fn is_indexable(vector: &[f32], dimensions: usize) -> bool {
    vector.len() == dimensions && first_non_finite(vector).is_none()
}

/// Checks that a query vector has only finite values: a NaN or an infinity
/// makes every distance to it NaN, so a search would return its vectors in
/// no order, without distances.
///
/// # Errors
///
/// Returns [`Error::InvalidValue`](grafeo_common::utils::error::Error::InvalidValue)
/// naming the position and the value of the first NaN or infinite value.
pub fn check_query_values(query: &[f32]) -> grafeo_common::utils::error::Result<()> {
    match first_non_finite(query) {
        Some((position, value)) => Err(grafeo_common::utils::error::Error::InvalidValue(format!(
            "the query vector has {value} at position {position}: a vector search takes \
                 finite numbers only"
        ))),
        None => Ok(()),
    }
}

/// Checks a query vector for a search of the vector index on
/// `:label(property)`, whose vectors have `dimensions` values: it must have
/// as many, all of them finite (see [`check_query_values`]). A search with
/// another size cannot measure a single vector of the index.
///
/// # Errors
///
/// Returns [`Error::InvalidValue`](grafeo_common::utils::error::Error::InvalidValue)
/// naming the index and both sizes, or the first NaN or infinite value.
pub fn check_query_vector(
    query: &[f32],
    dimensions: usize,
    label: &str,
    property: &str,
) -> grafeo_common::utils::error::Result<()> {
    if query.len() != dimensions {
        return Err(grafeo_common::utils::error::Error::InvalidValue(format!(
            "the query vector has {} dimensions; the index on :{label}({property}) expects \
             {dimensions}",
            query.len()
        )));
    }
    check_query_values(query)
}

/// Performs brute-force k-nearest neighbor search.
///
/// This is O(n) where n is the number of vectors. Use this for:
/// - Small datasets (< 10K vectors)
/// - Baseline comparisons
/// - Exact nearest neighbor search
///
/// For larger datasets, use an approximate index like HNSW.
///
/// # Arguments
///
/// * `vectors` - Iterator of (id, vector) pairs to search
/// * `query` - The query vector
/// * `k` - Number of nearest neighbors to return
/// * `metric` - Distance metric to use
///
/// # Returns
///
/// Vector of (id, distance) pairs sorted by distance (ascending), equal
/// distances by ascending id and a NaN distance last. A vector
/// with another number of values than `query` has no distance to it and is
/// left out.
///
/// # Example
///
/// ```
/// use grafeo_core::index::vector::{brute_force_knn, DistanceMetric};
/// use grafeo_common::types::NodeId;
///
/// let vectors = vec![
///     (NodeId::new(1), [0.1f32, 0.2, 0.3].as_slice()),
///     (NodeId::new(2), [0.4f32, 0.5, 0.6].as_slice()),
///     (NodeId::new(3), [0.7f32, 0.8, 0.9].as_slice()),
/// ];
///
/// let query = [0.15f32, 0.25, 0.35];
/// let results = brute_force_knn(vectors.into_iter(), &query, 2, DistanceMetric::Euclidean);
///
/// assert_eq!(results.len(), 2);
/// assert_eq!(results[0].0, NodeId::new(1)); // Closest
/// ```
pub fn brute_force_knn<'a, I>(
    vectors: I,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
) -> Vec<(NodeId, f32)>
where
    I: Iterator<Item = (NodeId, &'a [f32])>,
{
    let results: Vec<(NodeId, f32)> = vectors
        .filter(|(_, vec)| vec.len() == query.len())
        .map(|(id, vec)| (id, compute_distance(query, vec, metric)))
        .collect();

    nearest(results, k)
}

/// Performs brute-force k-nearest neighbor search with a filter predicate.
///
/// Only considers vectors where the predicate returns true.
///
/// # Arguments
///
/// * `vectors` - Iterator of (id, vector) pairs to search
/// * `query` - The query vector
/// * `k` - Number of nearest neighbors to return
/// * `metric` - Distance metric to use
/// * `predicate` - Filter function; only vectors where this returns true are considered
///
/// # Returns
///
/// Vector of (id, distance) pairs sorted by distance (ascending), equal
/// distances by ascending id and a NaN distance last. A vector
/// with another number of values than `query` is left out.
pub fn brute_force_knn_filtered<'a, I, F>(
    vectors: I,
    query: &[f32],
    k: usize,
    metric: DistanceMetric,
    predicate: F,
) -> Vec<(NodeId, f32)>
where
    I: Iterator<Item = (NodeId, &'a [f32])>,
    F: Fn(NodeId) -> bool,
{
    let results: Vec<(NodeId, f32)> = vectors
        .filter(|(id, vec)| vec.len() == query.len() && predicate(*id))
        .map(|(id, vec)| (id, compute_distance(query, vec, metric)))
        .collect();

    nearest(results, k)
}

/// The `k` nearest of `results`, nearest first: equal distances by ascending
/// id and a NaN distance last. The `k` are selected before they are sorted,
/// and the order is total, so which `k` and their order do not depend on the
/// order `results` came in.
fn nearest(mut results: Vec<(NodeId, f32)>, k: usize) -> Vec<(NodeId, f32)> {
    let order = crate::index::ranking::by_ascending_distance;
    if k == 0 {
        return Vec::new();
    }
    if results.len() > k {
        results.select_nth_unstable_by(k - 1, order);
        results.truncate(k);
    }
    results.sort_unstable_by(order);
    results
}

/// Computes the distance between a query and multiple vectors in batch.
///
/// More efficient than computing distances one by one for large batches.
///
/// # Returns
///
/// Vector of (id, distance) pairs in the same order as input.
pub fn batch_distances<'a, I>(
    vectors: I,
    query: &[f32],
    metric: DistanceMetric,
) -> Vec<(NodeId, f32)>
where
    I: Iterator<Item = (NodeId, &'a [f32])>,
{
    vectors
        .map(|(id, vec)| (id, compute_distance(query, vec, metric)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A builder fills the index it alone holds, of either kind, and
    /// `finish` gives it back with every member it inserted.
    #[cfg(feature = "vector-index")]
    #[test]
    fn a_builder_fills_its_index_and_finish_gives_it_back() {
        use std::sync::Arc;
        let vectors: Vec<Arc<[f32]>> = (0..40u8)
            .map(|i| Arc::from([f32::from(i), 1.0, f32::from(i % 7)].as_slice()))
            .collect();
        let accessor = |id: NodeId| vectors.get(usize::try_from(id.as_u64()).ok()?).cloned();
        let config = || HnswConfig::new(3, DistanceMetric::Euclidean);
        for kind in [
            VectorIndexKind::Hnsw(HnswIndex::with_seed(config(), 7)),
            VectorIndexKind::Quantized(QuantizedHnswIndex::new(config(), QuantizationType::Scalar)),
        ] {
            let mut builder = VectorIndexBuilder::new(kind);
            for (id, vector) in vectors.iter().enumerate() {
                builder.insert(NodeId::new(id as u64), vector, &accessor);
            }
            let index = builder.finish();
            assert_eq!(index.len(), 40);
            assert!((0..40).all(|id| index.contains(NodeId::new(id))));
            assert_eq!(
                index.search(&[3.0, 1.0, 3.0], 1, &accessor)[0].0,
                NodeId::new(3)
            );
        }
    }

    #[test]
    fn test_vector_config_default() {
        let config = VectorConfig::default();
        assert_eq!(config.dimensions, 384);
        assert_eq!(config.metric, DistanceMetric::Cosine);
    }

    #[test]
    fn test_vector_config_constructors() {
        let cosine = VectorConfig::cosine(768);
        assert_eq!(cosine.dimensions, 768);
        assert_eq!(cosine.metric, DistanceMetric::Cosine);

        let euclidean = VectorConfig::euclidean(1536);
        assert_eq!(euclidean.dimensions, 1536);
        assert_eq!(euclidean.metric, DistanceMetric::Euclidean);
    }

    /// Equal distances rank by ascending id whatever order the vectors come
    /// in, so a cut inside the tie keeps the lowest ids (#619).
    #[test]
    fn brute_force_ties_rank_by_ascending_node_id() {
        let same = [1.0f32, 0.0, 0.0];
        let nearest = [0.5f32, 0.0, 0.0];
        // 7 is coprime with 50: every id from 1 to 50 once, scrambled.
        let mut vectors: Vec<(NodeId, &[f32])> = (0..50_u64)
            .map(|i| (NodeId::new((i * 7) % 50 + 1), same.as_slice()))
            .collect();
        vectors.push((NodeId::new(99), nearest.as_slice()));
        let query = [0.0f32, 0.0, 0.0];

        let ids = |results: Vec<(NodeId, f32)>| -> Vec<u64> {
            results.into_iter().map(|(id, _)| id.as_u64()).collect()
        };
        let results = brute_force_knn(
            vectors.iter().copied(),
            &query,
            5,
            DistanceMetric::Euclidean,
        );
        assert_eq!(ids(results), vec![99, 1, 2, 3, 4]);
        let filtered = brute_force_knn_filtered(
            vectors.iter().copied(),
            &query,
            3,
            DistanceMetric::Euclidean,
            |id| id.as_u64() % 2 == 0,
        );
        assert_eq!(ids(filtered), vec![2, 4, 6]);
    }

    /// A vector holding a NaN is at NaN distance from every query: it ranks
    /// after every number, not wherever the sort leaves it.
    #[test]
    fn brute_force_ranks_nan_distances_last() {
        let broken = [f32::NAN, 0.0, 0.0];
        let far = [3.0f32, 0.0, 0.0];
        let near = [1.0f32, 0.0, 0.0];
        let vectors: Vec<(NodeId, &[f32])> = vec![
            (NodeId::new(1), broken.as_slice()),
            (NodeId::new(2), far.as_slice()),
            (NodeId::new(3), near.as_slice()),
        ];
        let results = brute_force_knn(
            vectors.into_iter(),
            &[0.0, 0.0, 0.0],
            3,
            DistanceMetric::Euclidean,
        );
        let ids: Vec<u64> = results.iter().map(|(id, _)| id.as_u64()).collect();
        assert_eq!(ids, vec![3, 2, 1]);
    }

    #[test]
    fn test_brute_force_knn() {
        let vectors = vec![
            (NodeId::new(1), [0.0f32, 0.0, 0.0].as_slice()),
            (NodeId::new(2), [1.0f32, 0.0, 0.0].as_slice()),
            (NodeId::new(3), [2.0f32, 0.0, 0.0].as_slice()),
            (NodeId::new(4), [3.0f32, 0.0, 0.0].as_slice()),
        ];

        let query = [0.5f32, 0.0, 0.0];
        let results = brute_force_knn(vectors.into_iter(), &query, 2, DistanceMetric::Euclidean);

        assert_eq!(results.len(), 2);
        // Closest should be node 1 (dist 0.5) or node 2 (dist 0.5)
        assert!(results[0].0 == NodeId::new(1) || results[0].0 == NodeId::new(2));
    }

    #[test]
    fn test_brute_force_knn_empty() {
        let vectors: Vec<(NodeId, &[f32])> = vec![];
        let query = [0.0f32, 0.0];
        let results = brute_force_knn(vectors.into_iter(), &query, 10, DistanceMetric::Cosine);
        assert!(results.is_empty(), "{results:?}");
    }

    #[test]
    fn test_brute_force_knn_k_larger_than_n() {
        let vectors = vec![
            (NodeId::new(1), [0.0f32, 0.0].as_slice()),
            (NodeId::new(2), [1.0f32, 0.0].as_slice()),
        ];

        let query = [0.0f32, 0.0];
        let results = brute_force_knn(vectors.into_iter(), &query, 10, DistanceMetric::Euclidean);

        // Should return all 2 vectors, not 10
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn test_brute_force_knn_filtered() {
        let vectors = vec![
            (NodeId::new(1), [0.0f32, 0.0].as_slice()),
            (NodeId::new(2), [1.0f32, 0.0].as_slice()),
            (NodeId::new(3), [2.0f32, 0.0].as_slice()),
        ];

        let query = [0.0f32, 0.0];

        // Only consider even IDs
        let results = brute_force_knn_filtered(
            vectors.into_iter(),
            &query,
            10,
            DistanceMetric::Euclidean,
            |id| id.as_u64() % 2 == 0,
        );

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, NodeId::new(2));
    }

    #[test]
    fn test_batch_distances() {
        let vectors = vec![
            (NodeId::new(1), [0.0f32, 0.0].as_slice()),
            (NodeId::new(2), [3.0f32, 4.0].as_slice()),
        ];

        let query = [0.0f32, 0.0];
        let results = batch_distances(vectors.into_iter(), &query, DistanceMetric::Euclidean);

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, NodeId::new(1));
        assert!((results[0].1 - 0.0).abs() < 0.001);
        assert_eq!(results[1].0, NodeId::new(2));
        assert!((results[1].1 - 5.0).abs() < 0.001); // 3-4-5 triangle
    }

    // ── VectorIndexKind Quantized dispatch ────────────────────────────

    #[cfg(feature = "vector-index")]
    mod vector_index_kind_tests {
        use super::super::*;
        use std::collections::HashSet;

        /// The vectors of nodes 1 to `n`, a grid of 4 dimensions, as a store
        /// would serve them: the quantized index reads them through it.
        struct Grid(usize);

        impl Grid {
            fn vector(&self, i: usize) -> Vec<f32> {
                (0..4)
                    .map(|j| ((i * 4 + j) as f32) / (self.0 * 4) as f32)
                    .collect()
            }
        }

        impl VectorAccessor for Grid {
            fn get_vector(&self, id: NodeId) -> Option<std::sync::Arc<[f32]>> {
                let i = usize::try_from(id.as_u64()).ok()?.checked_sub(1)?;
                (i < self.0).then(|| self.vector(i).into())
            }
        }

        fn build_quantized_kind(n: usize) -> (VectorIndexKind, Grid) {
            let config = HnswConfig::new(4, DistanceMetric::Euclidean);
            let q = QuantizedHnswIndex::new(config, QuantizationType::Scalar);
            let grid = Grid(n);
            for i in 0..n {
                q.insert(NodeId::new(i as u64 + 1), &grid.vector(i), &grid);
            }
            (VectorIndexKind::Quantized(q), grid)
        }

        #[test]
        fn quantized_kind_basic_ops() {
            let (kind, _) = build_quantized_kind(20);
            assert_eq!(kind.len(), 20);
            assert!(!kind.is_empty());
            assert!(kind.contains(NodeId::new(1)));
            assert!(!kind.contains(NodeId::new(999)));
        }

        #[test]
        fn quantized_kind_insert_and_search() {
            let (kind, grid) = build_quantized_kind(30);
            let query = vec![0.5, 0.5, 0.0, 0.0];
            let results = kind.search(&query, 3, &grid);
            assert_eq!(results.len(), 3);
        }

        #[test]
        fn quantized_kind_search_with_ef() {
            let (kind, grid) = build_quantized_kind(30);
            let query = vec![0.5, 0.5, 0.0, 0.0];
            let results = kind.search_with_ef(&query, 3, 50, &grid);
            assert_eq!(results.len(), 3);
        }

        #[test]
        fn quantized_kind_search_with_filter() {
            let (kind, grid) = build_quantized_kind(30);
            let allowlist: HashSet<NodeId> = (1..=10).map(NodeId::new).collect();
            let query = vec![0.1, 0.1, 0.0, 0.0];
            let results = kind.search_with_filter(&query, 5, &allowlist, &grid);
            assert!(!results.is_empty(), "results is empty");
            for (id, _) in &results {
                assert!(allowlist.contains(id));
            }
        }

        #[test]
        fn quantized_kind_search_with_ef_and_filter() {
            let (kind, grid) = build_quantized_kind(30);
            let allowlist: HashSet<NodeId> = (5..=15).map(NodeId::new).collect();
            let query = vec![0.3, 0.3, 0.0, 0.0];
            let results = kind.search_with_ef_and_filter(&query, 3, 50, &allowlist, &grid);
            for (id, _) in &results {
                assert!(allowlist.contains(id));
            }
        }

        #[test]
        fn quantized_kind_batch_search() {
            let (kind, grid) = build_quantized_kind(30);
            let queries = vec![vec![0.1, 0.0, 0.0, 0.0], vec![0.9, 0.9, 0.0, 0.0]];
            let results = kind.batch_search(&queries, 2, &grid);
            assert_eq!(results.len(), 2);
        }

        #[test]
        fn quantized_kind_batch_search_with_ef() {
            let (kind, grid) = build_quantized_kind(30);
            let queries = vec![vec![0.1, 0.0, 0.0, 0.0]];
            let results = kind.batch_search_with_ef(&queries, 2, 50, &grid);
            assert_eq!(results.len(), 1);
        }

        #[test]
        fn quantized_kind_batch_search_with_filter() {
            let (kind, grid) = build_quantized_kind(30);
            let allowlist: HashSet<NodeId> = (1..=10).map(NodeId::new).collect();
            let queries = vec![vec![0.1, 0.0, 0.0, 0.0]];
            let results = kind.batch_search_with_filter(&queries, 5, &allowlist, &grid);
            assert_eq!(results.len(), 1);
            for (id, _) in &results[0] {
                assert!(allowlist.contains(id));
            }
        }

        #[test]
        fn quantized_kind_batch_search_with_ef_and_filter() {
            let (kind, grid) = build_quantized_kind(30);
            let allowlist: HashSet<NodeId> = (1..=15).map(NodeId::new).collect();
            let queries = vec![vec![0.2, 0.0, 0.0, 0.0]];
            let results = kind.batch_search_with_ef_and_filter(&queries, 3, 50, &allowlist, &grid);
            assert_eq!(results.len(), 1);
            for (id, _) in &results[0] {
                assert!(allowlist.contains(id));
            }
        }

        #[test]
        fn quantized_kind_remove() {
            let (kind, grid) = build_quantized_kind(5);
            assert!(kind.remove(NodeId::new(1), &grid));
            assert_eq!(kind.len(), 4);
            assert!(!kind.contains(NodeId::new(1)));
        }

        #[test]
        // reason: test indices 0..10 are non-negative
        #[allow(clippy::cast_sign_loss)]
        fn quantized_kind_snapshot_restore() {
            let (kind, grid) = build_quantized_kind(10);
            let (entry, level, nodes) = kind.snapshot_topology();

            let config = HnswConfig::new(4, DistanceMetric::Euclidean);
            let kind2 = VectorIndexKind::Quantized(QuantizedHnswIndex::new(
                config,
                QuantizationType::Scalar,
            ));
            for i in 0..10 {
                let vec: Vec<f32> = (0..4).map(|j| ((i * 4 + j) as f32) / 40.0).collect();
                kind2.insert(NodeId::new(i as u64 + 1), &vec, &grid);
            }
            kind2.restore_topology(entry, level, nodes);
            assert_eq!(kind2.len(), 10);
        }

        #[test]
        fn quantized_kind_heap_memory() {
            let (kind, _) = build_quantized_kind(10);
            assert!(kind.heap_memory_bytes() > 0);
        }

        #[test]
        fn quantized_kind_type_accessors() {
            let (kind, _) = build_quantized_kind(1);
            assert!(kind.as_quantized().is_some());
            assert!(kind.as_hnsw().is_none());
            assert_eq!(kind.quantization_type(), Some(QuantizationType::Scalar));
        }

        #[test]
        fn from_trait_impls() {
            let config = HnswConfig::new(4, DistanceMetric::Euclidean);

            let hnsw = HnswIndex::new(config.clone());
            let kind: VectorIndexKind = hnsw.into();
            assert!(kind.as_hnsw().is_some());

            let quantized = QuantizedHnswIndex::new(config, QuantizationType::Binary);
            let kind2: VectorIndexKind = quantized.into();
            assert!(kind2.as_quantized().is_some());
            assert_eq!(kind2.quantization_type(), Some(QuantizationType::Binary));
        }
    }
}
