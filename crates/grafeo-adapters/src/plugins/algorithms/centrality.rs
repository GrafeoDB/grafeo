//! Centrality algorithms: PageRank, Betweenness, Closeness, Degree.
//!
//! These algorithms measure node importance in a graph based on various
//! criteria including connectivity, path involvement, and link structure.

use std::collections::VecDeque;
use std::sync::OnceLock;

use grafeo_common::types::{NodeId, Value};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_common::utils::hash::{FxHashMap, FxHashSet};
use grafeo_core::graph::Direction;
use grafeo_core::graph::GraphStore;
#[cfg(test)]
#[cfg(test)]
use grafeo_core::graph::rowgroup::RowGroupStore;

use super::super::{AlgorithmResult, Domain, ParameterDef, ParameterType, Prepared};
use super::traits::{
    GraphAlgorithm, NodeValueResultBuilder, Ticker, impl_algorithm, int_value, node_id_from_param,
};

// ============================================================================
// Degree Centrality
// ============================================================================

/// Result of degree centrality computation.
#[derive(Debug, Clone)]
pub struct DegreeCentralityResult {
    /// In-degree for each node.
    pub in_degree: FxHashMap<NodeId, usize>,
    /// Out-degree for each node.
    pub out_degree: FxHashMap<NodeId, usize>,
    /// Total degree (in + out) for each node.
    pub total_degree: FxHashMap<NodeId, usize>,
}

/// Computes degree centrality for all nodes.
///
/// Degree centrality is the simplest centrality measure, counting the
/// number of edges connected to each node.
///
/// # Arguments
///
/// * `store` - The graph store
///
/// # Returns
///
/// In-degree, out-degree, and total degree for each node.
///
/// # Complexity
///
/// O(V + E)
///
/// # Errors
///
/// The error of a read of the store that fails.
pub fn degree_centrality(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
) -> grafeo_common::utils::error::Result<DegreeCentralityResult> {
    let graph = super::traits::GraphView::new(store, view);
    let found = degree_centrality_on(&graph);
    graph.finish(found)?
}

/// [`degree_centrality`] on the graph a [`GraphView`](super::traits::GraphView) reads.
pub(crate) fn degree_centrality_on(
    store: &super::traits::GraphView<'_>,
) -> grafeo_common::utils::error::Result<DegreeCentralityResult> {
    let mut ticker = Ticker::new();
    let mut in_degree: FxHashMap<NodeId, usize> = FxHashMap::default();
    let mut out_degree: FxHashMap<NodeId, usize> = FxHashMap::default();

    let nodes = store.node_ids();

    // Initialize all nodes
    for &node in &nodes {
        in_degree.insert(node, 0);
        out_degree.insert(node, 0);
    }

    // Count degrees
    for &node in &nodes {
        ticker.tick()?;
        let out_edges = store.edges(node, Direction::Outgoing);
        out_degree.insert(node, out_edges.len());

        // For incoming edges, we count edges targeting this node
        for (neighbor, _) in out_edges {
            ticker.tick()?;
            *in_degree.entry(neighbor).or_insert(0) += 1;
        }
    }

    // Compute total degree
    let total_degree: FxHashMap<NodeId, usize> = nodes
        .iter()
        .map(|&n| {
            let in_d = *in_degree.get(&n).unwrap_or(&0);
            let out_d = *out_degree.get(&n).unwrap_or(&0);
            (n, in_d + out_d)
        })
        .collect();

    Ok(DegreeCentralityResult {
        in_degree,
        out_degree,
        total_degree,
    })
}

/// Computes normalized degree centrality.
///
/// Normalizes by dividing by (n-1) where n is the node count.
///
/// # Errors
///
/// The error of a read of the store that fails.
pub fn degree_centrality_normalized(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = degree_centrality_normalized_on(&graph);
    graph.finish(found)?
}

/// [`degree_centrality_normalized`] on the graph a [`GraphView`](super::traits::GraphView) reads.
pub(crate) fn degree_centrality_normalized_on(
    store: &super::traits::GraphView<'_>,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let result = degree_centrality_on(store)?;
    let n = result.total_degree.len();

    if n <= 1 {
        return Ok(result
            .total_degree
            .into_iter()
            .map(|(k, _)| (k, 0.0))
            .collect());
    }

    let norm = (n - 1) as f64;
    Ok(result
        .total_degree
        .into_iter()
        .map(|(k, v)| (k, v as f64 / norm))
        .collect())
}

// ============================================================================
// PageRank
// ============================================================================

/// Computes PageRank for all nodes using power iteration.
///
/// PageRank measures node importance based on the link structure,
/// where a node is important if it's linked to by other important nodes.
///
/// # Arguments
///
/// * `store` - The graph store
/// * `damping` - Damping factor (typically 0.85)
/// * `max_iterations` - Maximum number of iterations
/// * `tolerance` - Convergence tolerance (stop when change < tolerance)
/// * `directed` - `true` follows edge direction and counts every edge, parallel
///   edges included; `false` walks the simple undirected graph: each pair of
///   distinct neighbours once, in both directions, whatever the edge types,
///   directions or count, with self-loops ignored
///
/// # Returns
///
/// PageRank score for each node.
///
/// # Complexity
///
/// O(iterations × (V + E))
///
/// # Errors
///
/// The error of a read of the store that fails.
pub fn pagerank(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
    directed: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = pagerank_on(&graph, None, damping, max_iterations, tolerance, directed)
        .map(|found| found.scores);
    graph.finish(found)?
}

/// [`pagerank`] from chosen nodes (personalized PageRank): the walk starts at `sources`, and
/// both its random jump and the score of a node with no way out go back to them, in equal
/// parts. No node is left out, but what is near the sources scores higher. A node the sources
/// cannot reach scores 0, and so can a node farther away than the walk gets before it stops: a
/// smaller `tolerance` and a larger `max_iterations` reach farther.
///
/// `sources` is a list of node ids, and the order of the list and repeats in it change nothing.
/// With every node of the graph in it, the scores are [`pagerank`]'s to the last bit.
///
/// # Errors
///
/// An invalid parameter value if `sources` is empty or holds a node the graph does not
/// hold, and the error of a read of the store that fails.
pub fn personalized_pagerank(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
    sources: &[NodeId],
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
    directed: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = pagerank_on(
        &graph,
        Some(sources),
        damping,
        max_iterations,
        tolerance,
        directed,
    )
    .map(|found| found.scores);
    graph.finish(found)?
}

/// The scores of a power iteration, and whether they settled: an iteration changed none of
/// them by `tolerance` or more before `max_iterations` ran out.
pub(crate) struct Scores {
    pub(crate) scores: FxHashMap<NodeId, f64>,
    pub(crate) converged: bool,
}

/// [`pagerank`], or with `sources` [`personalized_pagerank`], on the graph a
/// [`GraphView`](super::traits::GraphView) reads.
pub(crate) fn pagerank_on(
    store: &super::traits::GraphView<'_>,
    sources: Option<&[NodeId]>,
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
    directed: bool,
) -> grafeo_common::utils::error::Result<Scores> {
    pagerank_in_order_on(
        store,
        &store.node_ids(),
        sources,
        damping,
        max_iterations,
        tolerance,
        directed,
    )
}

/// [`pagerank`] over `nodes`, in their order: each node's score sums its
/// incoming contributions, and the dangling mass sums, in the order of
/// `nodes`. Given the nodes in the order of a key ([`order_by_key`]), the
/// scores are bit-identical whatever order the nodes and edges were inserted
/// in; with keys that sort like the node ids, they equal [`pagerank`]'s.
///
/// `nodes` must be the nodes of `store`, each once; an edge to a node not in
/// `nodes` is not followed.
///
/// [`order_by_key`]: super::order_by_key
///
/// # Errors
///
/// The error of a read of the store that fails.
pub fn pagerank_in_order(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
    nodes: &[NodeId],
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
    directed: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = pagerank_in_order_on(
        &graph,
        nodes,
        None,
        damping,
        max_iterations,
        tolerance,
        directed,
    )
    .map(|found| found.scores);
    graph.finish(found)?
}

/// [`personalized_pagerank`] over `nodes`, in their order, as [`pagerank_in_order`] is
/// [`pagerank`] in theirs: given the nodes in the order of a key ([`order_by_key`]), the
/// scores are bit-identical whatever order the nodes and edges were inserted in.
///
/// `nodes` must be the nodes of `store`, each once, and each of `sources` one of them. The
/// order of `sources` and repeats in it change nothing.
///
/// [`order_by_key`]: super::order_by_key
///
/// # Errors
///
/// An invalid parameter value if `sources` is empty or holds a node that is not one of
/// `nodes`, and the error of a read of the store that fails.
#[allow(
    clippy::too_many_arguments,
    reason = "the arguments of pagerank_in_order, and the sources"
)]
pub fn personalized_pagerank_in_order(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
    nodes: &[NodeId],
    sources: &[NodeId],
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
    directed: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = pagerank_in_order_on(
        &graph,
        nodes,
        Some(sources),
        damping,
        max_iterations,
        tolerance,
        directed,
    )
    .map(|found| found.scores);
    graph.finish(found)?
}

/// [`pagerank_in_order`] on the graph a [`GraphView`](super::traits::GraphView) reads. With
/// `sources`, the walk starts at them and returns to them, as in [`personalized_pagerank`]:
/// each must be one of `nodes`.
pub(crate) fn pagerank_in_order_on(
    store: &super::traits::GraphView<'_>,
    nodes: &[NodeId],
    sources: Option<&[NodeId]>,
    damping: f64,
    max_iterations: usize,
    tolerance: f64,
    directed: bool,
) -> grafeo_common::utils::error::Result<Scores> {
    let mut ticker = Ticker::new();
    let n = nodes.len();

    // Build node index mapping for efficient access
    let mut node_to_idx: FxHashMap<NodeId, usize> = FxHashMap::default();
    for (idx, &node) in nodes.iter().enumerate() {
        node_to_idx.insert(node, idx);
    }

    // Where the sources are among the nodes, in the order of the nodes, so the order they were
    // given in and a source given twice change nothing.
    let restarts: Option<Vec<usize>> = match sources {
        None => None,
        Some([]) => return Err(no_sources()),
        Some(sources) => {
            let mut is_source = vec![false; n];
            for &source in sources {
                let Some(&idx) = node_to_idx.get(&source) else {
                    return Err(source_missing(source));
                };
                is_source[idx] = true;
            }
            Some((0..n).filter(|&idx| is_source[idx]).collect())
        }
    };

    if n == 0 {
        return Ok(Scores {
            scores: FxHashMap::default(),
            converged: true,
        });
    }

    // The nodes each node passes its score to.
    let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, &node) in nodes.iter().enumerate() {
        for (neighbor, _) in store.edges(node, Direction::Outgoing) {
            ticker.tick()?;
            let Some(&j) = node_to_idx.get(&neighbor) else {
                continue;
            };
            if directed {
                out_edges[idx].push(j);
            } else if j != idx {
                out_edges[idx].push(j);
                out_edges[j].push(idx);
            }
        }
    }
    if !directed {
        // Drop parallel edges in linear time: `last_seen[j]` is the last node
        // whose list kept j. The scores do not depend on the list order, as
        // `new_scores[j]` adds its contributions in the order of the nodes.
        let mut last_seen = vec![usize::MAX; n];
        for (i, neighbors) in out_edges.iter_mut().enumerate() {
            neighbors.retain(|&j| {
                let first = last_seen[j] != i;
                last_seen[j] = i;
                first
            });
        }
    }
    let out_degree: Vec<usize> = out_edges.iter().map(Vec::len).collect();

    // The walk starts, jumps and leaves a node with no way out evenly over `spread` nodes: all
    // of them, or the sources. With every node a source these are the same numbers.
    let spread = restarts.as_ref().map_or(n, Vec::len) as f64;

    // Initialize PageRank scores
    let initial_score = 1.0 / spread;
    let mut scores = match &restarts {
        None => vec![initial_score; n],
        Some(at) => {
            let mut start = vec![0.0; n];
            for &idx in at {
                start[idx] = initial_score;
            }
            start
        }
    };
    let mut new_scores = vec![0.0; n];

    // Identify dangling nodes (no outgoing edges)
    let dangling: Vec<usize> = (0..n).filter(|&i| out_degree[i] == 0).collect();

    // Power iteration
    let mut converged = false;
    for _ in 0..max_iterations {
        // Compute dangling contribution
        let dangling_sum: f64 = dangling.iter().map(|&i| scores[i]).sum();
        let dangling_contrib = damping * dangling_sum / spread;

        // Reset new scores with teleportation and dangling contribution
        let teleport = (1.0 - damping) / spread;
        match &restarts {
            None => new_scores.fill(teleport + dangling_contrib),
            Some(at) => {
                new_scores.fill(0.0);
                for &idx in at {
                    new_scores[idx] = teleport + dangling_contrib;
                }
            }
        }

        // Add contributions from incoming edges, a unit of work per node: the inner loop is the
        // hot one, and a node's edges are bounded by the graph's.
        for (i, edges) in out_edges.iter().enumerate() {
            ticker.tick()?;
            if !edges.is_empty() {
                let contrib = damping * scores[i] / edges.len() as f64;
                for &j in edges {
                    new_scores[j] += contrib;
                }
            }
        }

        // Check convergence
        let max_diff: f64 = scores
            .iter()
            .zip(new_scores.iter())
            .map(|(old, new)| (old - new).abs())
            .fold(0.0, f64::max);

        std::mem::swap(&mut scores, &mut new_scores);

        if max_diff < tolerance {
            converged = true;
            break;
        }
    }

    // Convert back to NodeId map
    Ok(Scores {
        scores: nodes
            .iter()
            .enumerate()
            .map(|(idx, &node)| (node, scores[idx]))
            .collect(),
        converged,
    })
}

/// The error of `sources` that is an empty list (an invalid parameter value, 22023): it names
/// no node to start from, and ranking from every node instead would be hard to notice.
#[cold]
#[inline(never)]
fn no_sources() -> Error {
    Error::from(QueryError::new(
        QueryErrorKind::InvalidParameterValue,
        "pagerank: 'sources' is an empty list, so there is no node to start from; leave it out \
         to rank from every node"
            .to_string(),
    ))
}

/// The error of a source the ranked graph does not hold (an invalid parameter value, 22023):
/// never there, deleted, or outside the projection.
#[cold]
#[inline(never)]
fn source_missing(source: NodeId) -> Error {
    Error::from(QueryError::new(
        QueryErrorKind::InvalidParameterValue,
        format!(
            "pagerank: source {} is not a node of the graph being ranked",
            source.as_u64()
        ),
    ))
}

/// An item of the procedure's `sources` as a node id. An item of another type is an argument of
/// the wrong type (22G03), worded as `CALL` words one.
fn source_of(item: &Value) -> Result<NodeId> {
    match item {
        Value::Int64(id) => node_id_from_param(*id, "sources"),
        other => Err(Error::from(QueryError::new(
            QueryErrorKind::InvalidValueType,
            format!(
                "argument 'sources' of pagerank must be a list of node ids, got a {} value",
                other.type_name()
            ),
        ))),
    }
}

/// The visible out-neighbours of each of `nodes` among `nodes`, in adjacency
/// order, read once for the algorithms that walk them from every node. A node
/// committed after `nodes` was read is left out, so a walk never reaches a
/// node outside them.
fn out_neighbors(
    store: &super::traits::GraphView<'_>,
    ticker: &mut Ticker,
    nodes: &[NodeId],
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, Vec<NodeId>>> {
    let members: FxHashSet<NodeId> = nodes.iter().copied().collect();
    nodes
        .iter()
        .map(|&node| {
            ticker.tick()?;
            let neighbors = store
                .edges(node, Direction::Outgoing)
                .into_iter()
                .map(|(neighbor, _)| neighbor)
                .filter(|neighbor| members.contains(neighbor))
                .collect();
            Ok((node, neighbors))
        })
        .collect()
}

// ============================================================================
// Betweenness Centrality (Brandes' Algorithm)
// ============================================================================

/// Computes betweenness centrality using Brandes' algorithm.
///
/// Betweenness centrality measures how often a node lies on shortest
/// paths between other nodes.
///
/// # Arguments
///
/// * `store` - The graph store
/// * `normalized` - Whether to divide by (n-1)(n-2), the number of ordered pairs
///   of other nodes, so that a score is at most 1
///
/// # Returns
///
/// Betweenness centrality score for each node.
///
/// # Panics
///
/// Panics if internal BFS state is inconsistent (should not happen with a valid `GraphStore`).
///
/// # Complexity
///
/// O(V × E) for unweighted graphs
///
/// # Errors
///
/// The error of a read of the store that fails.
pub fn betweenness_centrality(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
    normalized: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = betweenness_centrality_on(&graph, normalized);
    graph.finish(found)?
}

/// [`betweenness_centrality`] on the graph a [`GraphView`](super::traits::GraphView) reads.
pub(crate) fn betweenness_centrality_on(
    store: &super::traits::GraphView<'_>,
    normalized: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let mut ticker = Ticker::new();
    let nodes = store.node_ids();
    let n = nodes.len();

    let mut centrality: FxHashMap<NodeId, f64> = FxHashMap::default();
    for &node in &nodes {
        centrality.insert(node, 0.0);
    }

    if n <= 2 {
        return Ok(centrality);
    }

    let neighbors = out_neighbors(store, &mut ticker, &nodes)?;

    // Brandes' algorithm: run BFS from each source
    for &source in &nodes {
        // BFS data structures
        let mut stack: Vec<NodeId> = Vec::new();
        let mut predecessors: FxHashMap<NodeId, Vec<NodeId>> = FxHashMap::default();
        let mut sigma: FxHashMap<NodeId, f64> = FxHashMap::default(); // Number of shortest paths
        let mut dist: FxHashMap<NodeId, i64> = FxHashMap::default();

        // Initialize
        for &node in &nodes {
            predecessors.insert(node, Vec::new());
            sigma.insert(node, 0.0);
            dist.insert(node, -1);
        }
        sigma.insert(source, 1.0);
        dist.insert(source, 0);

        // BFS
        let mut queue: VecDeque<NodeId> = VecDeque::new();
        queue.push_back(source);

        while let Some(v) = queue.pop_front() {
            stack.push(v);
            let dist_v = *dist.get(&v).expect("BFS: node popped from queue has dist");

            for &w in &neighbors[&v] {
                ticker.tick()?;
                // First visit?
                if *dist.get(&w).expect("BFS: all nodes initialized with dist") < 0 {
                    dist.insert(w, dist_v + 1);
                    queue.push_back(w);
                }

                // Shortest path to w via v?
                if *dist.get(&w).expect("BFS: all nodes initialized with dist") == dist_v + 1 {
                    let sigma_v = *sigma
                        .get(&v)
                        .expect("BFS: all nodes initialized with sigma");
                    *sigma.entry(w).or_insert(0.0) += sigma_v;
                    predecessors.entry(w).or_default().push(v);
                }
            }
        }

        // Accumulation
        let mut delta: FxHashMap<NodeId, f64> = FxHashMap::default();
        for &node in &nodes {
            delta.insert(node, 0.0);
        }

        while let Some(w) = stack.pop() {
            if w == source {
                continue;
            }

            let sigma_w = *sigma
                .get(&w)
                .expect("BFS: all nodes initialized with sigma");
            let delta_w = *delta
                .get(&w)
                .expect("BFS: all nodes initialized with delta");

            for v in predecessors.get(&w).unwrap_or(&Vec::new()) {
                ticker.tick()?;
                let sigma_v = *sigma.get(v).expect("BFS: all nodes initialized with sigma");
                let coeff = (sigma_v / sigma_w) * (1.0 + delta_w);
                *delta.entry(*v).or_insert(0.0) += coeff;
            }

            *centrality.entry(w).or_insert(0.0) += delta_w;
        }
    }

    // Normalize if requested
    if normalized && n > 2 {
        let norm = 1.0 / ((n - 1) * (n - 2)) as f64;
        for (_, v) in &mut centrality {
            *v *= norm;
        }
    }

    Ok(centrality)
}

// ============================================================================
// Closeness Centrality
// ============================================================================

/// Computes closeness centrality for all nodes.
///
/// Closeness centrality is the reciprocal of the average shortest path
/// distance from a node to all other reachable nodes.
///
/// # Arguments
///
/// * `store` - The graph store
/// * `wf_improved` - Use Wasserman-Faust improved formula for disconnected graphs
///
/// # Returns
///
/// Closeness centrality score for each node.
///
/// # Panics
///
/// Panics if internal BFS state is inconsistent (should not happen with a valid `GraphStore`).
///
/// # Complexity
///
/// O(V × (V + E))
///
/// # Errors
///
/// The error of a read of the store that fails.
pub fn closeness_centrality(
    store: &dyn GraphStore,
    view: grafeo_common::types::ReadView,
    wf_improved: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let graph = super::traits::GraphView::new(store, view);
    let found = closeness_centrality_on(&graph, wf_improved);
    graph.finish(found)?
}

/// [`closeness_centrality`] on the graph a [`GraphView`](super::traits::GraphView) reads.
pub(crate) fn closeness_centrality_on(
    store: &super::traits::GraphView<'_>,
    wf_improved: bool,
) -> grafeo_common::utils::error::Result<FxHashMap<NodeId, f64>> {
    let mut ticker = Ticker::new();
    let nodes = store.node_ids();
    let n = nodes.len();

    let mut centrality: FxHashMap<NodeId, f64> = FxHashMap::default();

    if n <= 1 {
        for &node in &nodes {
            centrality.insert(node, 0.0);
        }
        return Ok(centrality);
    }

    let neighbors = out_neighbors(store, &mut ticker, &nodes)?;

    for &source in &nodes {
        // BFS to find shortest paths
        let mut dist: FxHashMap<NodeId, usize> = FxHashMap::default();
        let mut queue: VecDeque<NodeId> = VecDeque::new();

        dist.insert(source, 0);
        queue.push_back(source);

        while let Some(v) = queue.pop_front() {
            let dist_v = *dist.get(&v).expect("BFS: node popped from queue has dist");

            for &w in &neighbors[&v] {
                ticker.tick()?;
                if !dist.contains_key(&w) {
                    dist.insert(w, dist_v + 1);
                    queue.push_back(w);
                }
            }
        }

        // Compute closeness
        let reachable = dist.len() - 1; // Exclude source
        let total_dist: usize = dist.values().sum();

        let closeness = if total_dist > 0 && reachable > 0 {
            if wf_improved {
                // Wasserman-Faust: (reachable/(n-1)) * (reachable/total_dist)
                let reachable_f = reachable as f64;
                let n_minus_1 = (n - 1) as f64;
                (reachable_f / n_minus_1) * (reachable_f / total_dist as f64)
            } else {
                // Standard: reachable / total_dist
                reachable as f64 / total_dist as f64
            }
        } else {
            0.0
        };

        centrality.insert(source, closeness);
    }

    Ok(centrality)
}

// ============================================================================
// Algorithm Wrappers for Plugin Registry
// ============================================================================

/// Static parameter definitions for PageRank algorithm.
static PAGERANK_PARAMS: OnceLock<Vec<ParameterDef>> = OnceLock::new();

fn pagerank_params() -> &'static [ParameterDef] {
    PAGERANK_PARAMS.get_or_init(|| {
        vec![
            ParameterDef {
                name: "damping".to_string(),
                description: "Damping factor (default: 0.85)".to_string(),
                param_type: ParameterType::Float,
                required: false,
                default: Some("0.85".to_string()),
                domain: Domain::Unit,
            },
            ParameterDef {
                name: "max_iterations".to_string(),
                description: "Maximum iterations (default: 100)".to_string(),
                param_type: ParameterType::Integer,
                required: false,
                default: Some("100".to_string()),
                domain: Domain::NonNegative,
            },
            ParameterDef {
                name: "tolerance".to_string(),
                description: "Convergence tolerance (default: 1e-6)".to_string(),
                param_type: ParameterType::Float,
                required: false,
                default: Some("1e-6".to_string()),
                domain: Domain::NonNegative,
            },
            ParameterDef {
                name: "directed".to_string(),
                description: "Follow edge direction (default: true); false walks each neighbour pair once, both ways"
                    .to_string(),
                param_type: ParameterType::Boolean,
                required: false,
                default: Some("true".to_string()),
                domain: Domain::OfType,
            },
            ParameterDef {
                name: "sources".to_string(),
                description: "Node ids to rank from (default: every node): the walk starts at them and returns to them, in equal parts"
                    .to_string(),
                param_type: ParameterType::List,
                required: false,
                default: None,
                domain: Domain::OfType,
            },
        ]
    })
}

/// PageRank algorithm wrapper for the plugin registry.
pub struct PageRankAlgorithm;

impl_algorithm! {
    PageRankAlgorithm,
    name: "pagerank",
    description: "PageRank algorithm for measuring node importance",
    params: pagerank_params,
    compute(store, params) {
        let damping = params.required_float("damping")?;
        // Clamp to non-negative: negative iterations treated as 0
        let max_iter = params.required_count("max_iterations")?;
        let tolerance = params.required_float("tolerance")?;
        let directed = params.required_bool("directed")?;
        let sources = params
            .get_list("sources")
            .map(|items| items.iter().map(source_of).collect::<Result<Vec<NodeId>>>())
            .transpose()?;

        let found = pagerank_on(
            store,
            sources.as_deref(),
            damping,
            max_iter,
            tolerance,
            directed,
        )?;

        let mut builder = NodeValueResultBuilder::with_capacity("pagerank", found.scores.len());
        for (node, score) in found.scores {
            builder.push(node, Value::Float64(score));
        }

        let mut result = builder.build();
        result.sort_by_id_columns(1);
        // A tolerance of 0 asks for every iteration, so running them all is no news.
        if !found.converged && tolerance > 0.0 {
            result = result.with_warning(grafeo_common::utils::warning::Warning::NotConverged);
        }
        Ok(result)
    }
}

/// Static parameter definitions for Betweenness Centrality algorithm.
static BETWEENNESS_PARAMS: OnceLock<Vec<ParameterDef>> = OnceLock::new();

fn betweenness_params() -> &'static [ParameterDef] {
    BETWEENNESS_PARAMS.get_or_init(|| {
        vec![ParameterDef {
            name: "normalized".to_string(),
            description: "Normalize scores (default: true)".to_string(),
            param_type: ParameterType::Boolean,
            required: false,
            default: Some("true".to_string()),
            domain: Domain::OfType,
        }]
    })
}

/// Betweenness centrality algorithm wrapper.
pub struct BetweennessCentralityAlgorithm;

impl_algorithm! {
    BetweennessCentralityAlgorithm,
    name: "betweenness_centrality",
    description: "Betweenness centrality using Brandes' algorithm",
    params: betweenness_params,
    compute(store, params) {
        let normalized = params.required_bool("normalized")?;

        let scores = betweenness_centrality_on(store, normalized)?;

        let mut builder = NodeValueResultBuilder::with_capacity("betweenness", scores.len());
        for (node, score) in scores {
            builder.push(node, Value::Float64(score));
        }

        let mut result = builder.build();
        result.sort_by_id_columns(1);
        Ok(result)
    }
}

/// Static parameter definitions for Closeness Centrality algorithm.
static CLOSENESS_PARAMS: OnceLock<Vec<ParameterDef>> = OnceLock::new();

fn closeness_params() -> &'static [ParameterDef] {
    CLOSENESS_PARAMS.get_or_init(|| {
        vec![ParameterDef {
            name: "wf_improved".to_string(),
            description: "Use Wasserman-Faust formula for disconnected graphs (default: false)"
                .to_string(),
            param_type: ParameterType::Boolean,
            required: false,
            default: Some("false".to_string()),
            domain: Domain::OfType,
        }]
    })
}

/// Closeness centrality algorithm wrapper.
pub struct ClosenessCentralityAlgorithm;

impl_algorithm! {
    ClosenessCentralityAlgorithm,
    name: "closeness_centrality",
    description: "Closeness centrality based on shortest path distances",
    params: closeness_params,
    compute(store, params) {
        let wf_improved = params.required_bool("wf_improved")?;

        let scores = closeness_centrality_on(store, wf_improved)?;

        let mut builder = NodeValueResultBuilder::with_capacity("closeness", scores.len());
        for (node, score) in scores {
            builder.push(node, Value::Float64(score));
        }

        let mut result = builder.build();
        result.sort_by_id_columns(1);
        Ok(result)
    }
}

/// Static parameter definitions for Degree Centrality algorithm.
static DEGREE_PARAMS: OnceLock<Vec<ParameterDef>> = OnceLock::new();

fn degree_params() -> &'static [ParameterDef] {
    DEGREE_PARAMS.get_or_init(|| {
        vec![ParameterDef {
            name: "normalized".to_string(),
            description: "Normalize by (n-1) (default: false)".to_string(),
            param_type: ParameterType::Boolean,
            required: false,
            default: Some("false".to_string()),
            domain: Domain::OfType,
        }]
    })
}

/// Degree centrality algorithm wrapper.
pub struct DegreeCentralityAlgorithm;

impl GraphAlgorithm for DegreeCentralityAlgorithm {
    fn name(&self) -> &str {
        "degree_centrality"
    }

    fn description(&self) -> &str {
        "Degree centrality (node connectivity measure)"
    }

    fn parameters(&self) -> &[ParameterDef] {
        degree_params()
    }

    fn compute(
        &self,
        store: &dyn GraphStore,
        view: grafeo_common::types::ReadView,
        params: &Prepared,
    ) -> Result<AlgorithmResult> {
        let graph = super::traits::GraphView::new(store, view);
        let store = &graph;
        let found = super::traits::evaluated(|| {
            let normalized = params.required_bool("normalized")?;

            if normalized {
                let scores = degree_centrality_normalized_on(store)?;

                let mut builder =
                    NodeValueResultBuilder::with_capacity("degree_centrality", scores.len());
                for (node, score) in scores {
                    builder.push(node, Value::Float64(score));
                }
                let mut result = builder.build();
                result.sort_by_id_columns(1);
                Ok(result)
            } else {
                let result = degree_centrality_on(store)?;

                let mut output = AlgorithmResult::new(vec![
                    "node_id".to_string(),
                    "in_degree".to_string(),
                    "out_degree".to_string(),
                    "total_degree".to_string(),
                ]);

                for (&node, &total) in &result.total_degree {
                    let in_d = *result.in_degree.get(&node).unwrap_or(&0);
                    let out_d = *result.out_degree.get(&node).unwrap_or(&0);

                    output.add_row(vec![
                        int_value(node.0)?,
                        int_value(in_d)?,
                        int_value(out_d)?,
                        int_value(total)?,
                    ]);
                }

                output.sort_by_id_columns(1);
                Ok(output)
            }
        });
        graph.finish(found)?
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugins::Parameters;
    use grafeo_common::types::ReadView;

    fn create_test_graph() -> RowGroupStore {
        let store = RowGroupStore::new();

        // Create a simple graph:
        //   0 -> 1 -> 2
        //   |    |
        //   v    v
        //   3 -> 4
        let n0 = store.create_node(&["Node"]);
        let n1 = store.create_node(&["Node"]);
        let n2 = store.create_node(&["Node"]);
        let n3 = store.create_node(&["Node"]);
        let n4 = store.create_node(&["Node"]);

        store.create_edge(n0, n1, "EDGE");
        store.create_edge(n0, n3, "EDGE");
        store.create_edge(n1, n2, "EDGE");
        store.create_edge(n1, n4, "EDGE");
        store.create_edge(n3, n4, "EDGE");

        store
    }

    fn create_pagerank_graph() -> RowGroupStore {
        // Simple graph for PageRank testing
        // A -> B -> C
        // A -> C
        let store = RowGroupStore::new();

        let a = store.create_node(&["Node"]);
        let b = store.create_node(&["Node"]);
        let c = store.create_node(&["Node"]);

        store.create_edge(a, b, "LINK");
        store.create_edge(b, c, "LINK");
        store.create_edge(a, c, "LINK");

        store
    }

    #[test]
    fn test_degree_centrality() {
        let store = create_test_graph();
        let result = degree_centrality(&store, ReadView::latest()).unwrap();

        // Node 0 has 2 outgoing edges
        assert_eq!(*result.out_degree.get(&NodeId::new(0)).unwrap(), 2);

        // Node 4 has 0 outgoing edges but receives from 1 and 3
        assert_eq!(*result.out_degree.get(&NodeId::new(4)).unwrap(), 0);
        assert_eq!(*result.in_degree.get(&NodeId::new(4)).unwrap(), 2);
    }

    #[test]
    fn test_degree_centrality_normalized() {
        let store = create_test_graph();
        let result = degree_centrality_normalized(&store, ReadView::latest()).unwrap();

        // All normalized values should be between 0 and 1
        for (_, &score) in &result {
            assert!((0.0..=1.0).contains(&score));
        }
    }

    #[test]
    fn test_pagerank_basic() {
        let store = create_pagerank_graph();
        let scores = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-6, true).unwrap();

        assert_eq!(scores.len(), 3);

        // All scores should be positive
        for (_, &score) in &scores {
            assert!(score > 0.0);
        }

        // Scores should sum to approximately 1
        let total: f64 = scores.values().sum();
        assert!((total - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_pagerank_dangling() {
        // Graph with dangling node (no outgoing edges)
        let store = RowGroupStore::new();
        let a = store.create_node(&["Node"]);
        let b = store.create_node(&["Node"]);
        store.create_edge(a, b, "EDGE");
        // b is dangling

        let scores = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-6, true).unwrap();
        assert_eq!(scores.len(), 2);

        // Dangling node should still have positive PageRank
        assert!(*scores.get(&b).unwrap() > 0.0);
    }

    #[test]
    fn test_pagerank_empty() {
        let store = RowGroupStore::new();
        let scores = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-6, true).unwrap();
        assert!(scores.is_empty());
    }

    #[test]
    fn test_betweenness_centrality() {
        let store = create_test_graph();
        let scores = betweenness_centrality(&store, ReadView::latest(), false).unwrap();

        assert_eq!(scores.len(), 5);

        // All scores should be non-negative
        for (_, &score) in &scores {
            assert!(score >= 0.0);
        }
    }

    #[test]
    fn test_betweenness_centrality_normalized() {
        let scores = |size: u64, edges: &[(u64, u64)]| {
            let store = RowGroupStore::new();
            let nodes: Vec<NodeId> = (0..size).map(|_| store.create_node(&["Node"])).collect();
            for &(from, to) in edges {
                store.create_edge(NodeId::new(from), NodeId::new(to), "EDGE");
            }
            let scores = betweenness_centrality(&store, ReadView::latest(), true).unwrap();
            nodes.iter().map(|node| scores[node]).collect::<Vec<_>>()
        };

        // The scores networkx gives for the same directed graphs: a path, a
        // star with edges both ways, and a cycle.
        let third = 1.0 / 3.0;
        for (size, edges, expected) in [
            (4, &[(0, 1), (1, 2), (2, 3)][..], [0.0, third, third, 0.0]),
            (
                4,
                &[(0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0)],
                [1.0, 0.0, 0.0, 0.0],
            ),
            (4, &[(0, 1), (1, 2), (2, 3), (3, 0)], [0.5; 4]),
        ] {
            let found = scores(size, edges);
            for (score, expected) in found.iter().zip(expected) {
                assert!((score - expected).abs() < 1e-12, "{edges:?}: {found:?}");
            }
        }
    }

    #[test]
    fn test_closeness_centrality() {
        let store = create_test_graph();
        let scores = closeness_centrality(&store, ReadView::latest(), false).unwrap();

        assert_eq!(scores.len(), 5);

        // All scores should be non-negative
        for (_, &score) in &scores {
            assert!(score >= 0.0);
        }

        // Source node (0) should have positive closeness (can reach others)
        assert!(*scores.get(&NodeId::new(0)).unwrap() > 0.0);
    }

    #[test]
    fn test_closeness_wf_improved() {
        let store = create_test_graph();
        let scores_standard = closeness_centrality(&store, ReadView::latest(), false).unwrap();
        let scores_wf = closeness_centrality(&store, ReadView::latest(), true).unwrap();

        // WF improved scores may differ but should still be valid
        for (node, &wf_score) in &scores_wf {
            assert!(wf_score >= 0.0);
            // WF formula typically gives different but related values
            let _std_score = scores_standard.get(node).unwrap();
        }
    }

    #[test]
    fn test_closeness_disconnected() {
        // Graph with isolated node
        let store = RowGroupStore::new();
        let a = store.create_node(&["Node"]);
        let _b = store.create_node(&["Node"]); // Isolated

        let scores = closeness_centrality(&store, ReadView::latest(), false).unwrap();

        // Isolated node has 0 closeness
        assert_eq!(*scores.get(&a).unwrap(), 0.0);
    }

    #[test]
    fn test_single_node() {
        let store = RowGroupStore::new();
        store.create_node(&["Node"]);

        let degree = degree_centrality(&store, ReadView::latest()).unwrap();
        assert_eq!(degree.total_degree.len(), 1);

        let pr = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-6, true).unwrap();
        assert_eq!(pr.len(), 1);

        let bc = betweenness_centrality(&store, ReadView::latest(), false).unwrap();
        assert_eq!(bc.len(), 1);

        let cc = closeness_centrality(&store, ReadView::latest(), false).unwrap();
        assert_eq!(cc.len(), 1);
    }

    // ========================================================================
    // Algorithm Wrapper Tests (for coverage of GraphAlgorithm trait impls)
    // ========================================================================

    #[test]
    fn test_pagerank_algorithm_wrapper() {
        let store = create_pagerank_graph();
        let algo = PageRankAlgorithm;

        // Test trait methods
        assert_eq!(algo.name(), "pagerank");
        assert!(
            !algo.description().is_empty(),
            "algo.description() is empty"
        );
        let names: Vec<&str> = algo.parameters().iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "damping",
                "max_iterations",
                "tolerance",
                "directed",
                "sources"
            ]
        );

        // Test execute with default params
        let params = Parameters::new();
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.columns.len(), 2); // node_id, pagerank
        assert_eq!(result.row_count(), 3);

        // Test execute with custom params
        let mut params = Parameters::new();
        params.set_float("damping", 0.9);
        params.set_int("max_iterations", 50);
        params.set_float("tolerance", 1e-4);
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.row_count(), 3);
    }

    #[test]
    fn test_betweenness_algorithm_wrapper() {
        let store = create_test_graph();
        let algo = BetweennessCentralityAlgorithm;

        // Test trait methods
        assert_eq!(algo.name(), "betweenness_centrality");
        assert!(
            !algo.description().is_empty(),
            "algo.description() is empty"
        );
        assert_eq!(algo.parameters().len(), 1);

        // Test execute with default params (normalized=true)
        let params = Parameters::new();
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.columns.len(), 2); // node_id, betweenness
        assert_eq!(result.row_count(), 5);

        // Test execute with normalized=false
        let mut params = Parameters::new();
        params.set_bool("normalized", false);
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.row_count(), 5);
    }

    #[test]
    fn test_closeness_algorithm_wrapper() {
        let store = create_test_graph();
        let algo = ClosenessCentralityAlgorithm;

        // Test trait methods
        assert_eq!(algo.name(), "closeness_centrality");
        assert!(
            !algo.description().is_empty(),
            "algo.description() is empty"
        );
        assert_eq!(algo.parameters().len(), 1);

        // Test execute with default params (wf_improved=false)
        let params = Parameters::new();
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.columns.len(), 2); // node_id, closeness
        assert_eq!(result.row_count(), 5);

        // Test execute with wf_improved=true
        let mut params = Parameters::new();
        params.set_bool("wf_improved", true);
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.row_count(), 5);
    }

    #[test]
    fn test_degree_algorithm_wrapper() {
        let store = create_test_graph();
        let algo = DegreeCentralityAlgorithm;

        // Test trait methods
        assert_eq!(algo.name(), "degree_centrality");
        assert!(
            !algo.description().is_empty(),
            "algo.description() is empty"
        );
        assert_eq!(algo.parameters().len(), 1);

        // Test execute with default params (normalized=false) - returns 4 columns
        let params = Parameters::new();
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.columns.len(), 4); // node_id, in_degree, out_degree, total_degree
        assert_eq!(result.row_count(), 5);

        // Test execute with normalized=true - returns 2 columns
        let mut params = Parameters::new();
        params.set_bool("normalized", true);
        let result = algo.execute(&store, ReadView::latest(), &params).unwrap();
        assert_eq!(result.columns.len(), 2); // node_id, degree_centrality
        assert_eq!(result.row_count(), 5);
    }

    #[test]
    fn test_betweenness_small_graph() {
        // Test n <= 2 edge case
        let store = RowGroupStore::new();
        let a = store.create_node(&["Node"]);
        let b = store.create_node(&["Node"]);
        store.create_edge(a, b, "EDGE");

        let scores = betweenness_centrality(&store, ReadView::latest(), false).unwrap();
        assert_eq!(scores.len(), 2);
        // With only 2 nodes, betweenness is 0 for both
        assert_eq!(*scores.get(&a).unwrap(), 0.0);
        assert_eq!(*scores.get(&b).unwrap(), 0.0);

        let scores_norm = betweenness_centrality(&store, ReadView::latest(), true).unwrap();
        assert_eq!(scores_norm.len(), 2);
    }

    #[test]
    fn test_closeness_empty_graph() {
        let store = RowGroupStore::new();
        let scores = closeness_centrality(&store, ReadView::latest(), false).unwrap();
        assert!(scores.is_empty());

        let scores_wf = closeness_centrality(&store, ReadView::latest(), true).unwrap();
        assert!(scores_wf.is_empty());
    }

    #[test]
    fn test_closeness_single_node() {
        let store = RowGroupStore::new();
        let a = store.create_node(&["Node"]);

        let scores = closeness_centrality(&store, ReadView::latest(), false).unwrap();
        assert_eq!(scores.len(), 1);
        assert_eq!(*scores.get(&a).unwrap(), 0.0);

        let scores_wf = closeness_centrality(&store, ReadView::latest(), true).unwrap();
        assert_eq!(scores_wf.len(), 1);
        assert_eq!(*scores_wf.get(&a).unwrap(), 0.0);
    }

    #[test]
    fn test_degree_empty_graph() {
        let store = RowGroupStore::new();
        let result = degree_centrality(&store, ReadView::latest()).unwrap();
        assert!(result.total_degree.is_empty());

        let normalized = degree_centrality_normalized(&store, ReadView::latest()).unwrap();
        assert!(normalized.is_empty());
    }

    #[test]
    fn test_pagerank_convergence() {
        // Test that PageRank converges with tight tolerance
        let store = create_pagerank_graph();
        let scores_tight = pagerank(&store, ReadView::latest(), 0.85, 1000, 1e-10, true).unwrap();
        let scores_loose = pagerank(&store, ReadView::latest(), 0.85, 1000, 1e-2, true).unwrap();

        // Both should produce valid results
        assert_eq!(scores_tight.len(), 3);
        assert_eq!(scores_loose.len(), 3);

        // Tight tolerance should sum closer to 1.0
        let sum_tight: f64 = scores_tight.values().sum();
        let sum_loose: f64 = scores_loose.values().sum();
        assert!((sum_tight - 1.0).abs() <= (sum_loose - 1.0).abs() + 0.001);
    }

    #[test]
    fn test_pagerank_low_damping() {
        // Test with low damping (more teleportation)
        let store = create_pagerank_graph();
        let scores_low = pagerank(&store, ReadView::latest(), 0.5, 100, 1e-6, true).unwrap();
        let scores_high = pagerank(&store, ReadView::latest(), 0.99, 100, 1e-6, true).unwrap();

        // Both should be valid
        assert_eq!(scores_low.len(), 3);
        assert_eq!(scores_high.len(), 3);

        // Low damping should give more uniform distribution
        let variance_low: f64 = {
            let mean = scores_low.values().sum::<f64>() / 3.0;
            scores_low
                .values()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / 3.0
        };
        let variance_high: f64 = {
            let mean = scores_high.values().sum::<f64>() / 3.0;
            scores_high
                .values()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / 3.0
        };
        assert!(variance_low <= variance_high + 0.01);
    }

    #[test]
    fn test_betweenness_linear_graph() {
        // Linear graph: A -> B -> C -> D
        // B and C should have highest betweenness
        let store = RowGroupStore::new();
        let a = store.create_node(&["Node"]);
        let b = store.create_node(&["Node"]);
        let c = store.create_node(&["Node"]);
        let d = store.create_node(&["Node"]);

        store.create_edge(a, b, "EDGE");
        store.create_edge(b, c, "EDGE");
        store.create_edge(c, d, "EDGE");

        let scores = betweenness_centrality(&store, ReadView::latest(), false).unwrap();

        // Middle nodes should have higher betweenness than endpoints
        let bc_b = *scores.get(&b).unwrap();
        let bc_c = *scores.get(&c).unwrap();
        let bc_a = *scores.get(&a).unwrap();
        let bc_d = *scores.get(&d).unwrap();

        assert!(bc_b >= bc_a);
        assert!(bc_c >= bc_d);
    }

    #[test]
    fn test_degree_centrality_with_self_loop() {
        let store = RowGroupStore::new();
        let n0 = store.create_node(&["Node"]);
        let n1 = store.create_node(&["Node"]);
        store.create_edge(n0, n0, "SELF"); // self-loop
        store.create_edge(n0, n1, "EDGE");

        let result = degree_centrality(&store, ReadView::latest()).unwrap();
        // Self-loop counts as both out and in for n0
        assert_eq!(*result.out_degree.get(&n0).unwrap(), 2); // self + n1
        assert_eq!(*result.in_degree.get(&n0).unwrap(), 1); // self
        assert_eq!(*result.in_degree.get(&n1).unwrap(), 1); // from n0
    }

    /// Builds a store with `n` nodes and one directed edge per pair in `edges`.
    fn store_from_edges(n: usize, edges: &[(usize, usize)]) -> (RowGroupStore, Vec<NodeId>) {
        let store = RowGroupStore::new();
        let nodes: Vec<NodeId> = (0..n).map(|_| store.create_node(&["Node"])).collect();
        for &(u, v) in edges {
            store.create_edge(nodes[u], nodes[v], "EDGE");
        }
        (store, nodes)
    }

    #[test]
    fn test_undirected_pagerank_is_symmetric_on_a_path() {
        // The path d - a - b - c, created as a -> b, b -> c, a -> d (a = 0, b = 1,
        // c = 2, d = 3): the inner nodes rank first and equal, the ends last.
        let (store, nodes) = store_from_edges(4, &[(0, 1), (1, 2), (0, 3)]);
        let scores = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-12, false).unwrap();
        assert!((scores[&nodes[0]] - scores[&nodes[1]]).abs() < 1e-12);
        assert!((scores[&nodes[2]] - scores[&nodes[3]]).abs() < 1e-12);
        assert!(scores[&nodes[0]] > scores[&nodes[2]]);
        assert!((scores.values().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_undirected_pagerank_counts_each_pair_once() {
        // Parallel edges in either direction and a self-loop change nothing.
        let (once, a) = store_from_edges(3, &[(0, 1), (1, 2)]);
        let (many, b) = store_from_edges(3, &[(0, 1), (1, 0), (0, 1), (1, 2), (2, 2)]);
        let x = pagerank(&once, ReadView::latest(), 0.85, 100, 1e-12, false).unwrap();
        let y = pagerank(&many, ReadView::latest(), 0.85, 100, 1e-12, false).unwrap();
        for i in 0..3 {
            assert_eq!(x[&a[i]].to_bits(), y[&b[i]].to_bits(), "node {i}");
        }
    }

    #[test]
    fn test_undirected_pagerank_with_isolated_nodes_sums_to_one() {
        let (store, nodes) = store_from_edges(4, &[(0, 1)]);
        let scores = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-12, false).unwrap();
        assert!((scores.values().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(scores[&nodes[2]].to_bits(), scores[&nodes[3]].to_bits());
        assert!(scores[&nodes[0]] > scores[&nodes[2]]);
    }

    #[test]
    fn test_directed_pagerank_keeps_direction_and_parallel_edges() {
        // a -> b twice, b -> c: c collects the most, and the doubled edge counts twice.
        let (store, nodes) = store_from_edges(3, &[(0, 1), (0, 1), (1, 2)]);
        let directed = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-12, true).unwrap();
        assert!(directed[&nodes[2]] > directed[&nodes[0]]);
        let undirected = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-12, false).unwrap();
        assert!((undirected[&nodes[0]] - undirected[&nodes[2]]).abs() < 1e-12);
    }

    #[test]
    fn test_pagerank_procedure_takes_directed() {
        use super::super::traits::GraphAlgorithm;

        let (store, _) = store_from_edges(4, &[(0, 1), (1, 2), (0, 3)]);
        let mut params = Parameters::new();
        params.set_bool("directed", false);
        let result = PageRankAlgorithm
            .execute(&store, ReadView::latest(), &params)
            .unwrap();
        let expected = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-6, false).unwrap();
        assert_eq!(result.rows.len(), 4);
        for row in &result.rows {
            let (Value::Int64(id), Value::Float64(score)) = (&row[0], &row[1]) else {
                panic!("unexpected row {row:?}");
            };
            let node = NodeId::new(u64::try_from(*id).unwrap());
            assert_eq!(score.to_bits(), expected[&node].to_bits());
        }
    }

    /// The graph of #889: a -> b -> c, d -> b, and e alone.
    fn sources_graph() -> (RowGroupStore, Vec<NodeId>) {
        store_from_edges(5, &[(0, 1), (1, 2), (3, 1)])
    }

    fn from_sources(
        store: &RowGroupStore,
        sources: &[NodeId],
        directed: bool,
    ) -> FxHashMap<NodeId, f64> {
        personalized_pagerank(
            store,
            ReadView::latest(),
            sources,
            0.85,
            1000,
            1e-12,
            directed,
        )
        .unwrap()
    }

    fn is_zero(score: f64) -> bool {
        score.to_bits() == 0.0_f64.to_bits()
    }

    #[test]
    fn test_personalized_pagerank_ranks_from_its_source() {
        // From a, the walk goes a -> b -> c and c, with no way out, sends it back to a:
        // a = 0.15 + 0.85 c, b = 0.85 a, c = 0.85 b. networkx gives the same to four places
        // (0.3887, 0.3304, 0.2809) with personalization={a: 1}. Nothing reaches d or e.
        let (store, nodes) = sources_graph();
        let scores = from_sources(&store, &nodes[..1], true);
        let a = 0.15 / (1.0 - 0.85_f64.powi(3));
        for (node, expected) in [(0, a), (1, 0.85 * a), (2, 0.85 * 0.85 * a)] {
            assert!(
                (scores[&nodes[node]] - expected).abs() < 1e-9,
                "node {node}: {} for {expected}",
                scores[&nodes[node]]
            );
        }
        assert!((scores[&nodes[0]] - 0.3887).abs() < 5e-5);
        assert!(is_zero(scores[&nodes[3]]) && is_zero(scores[&nodes[4]]));
        assert!((scores.values().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_personalized_pagerank_from_every_node_is_pagerank() {
        // Every node a source: the same numbers to the last bit, directed or not. Node 5 has
        // no edges and node 3 an edge to itself.
        let (store, nodes) = store_from_edges(6, &[(0, 1), (1, 2), (2, 0), (3, 1), (3, 3), (4, 2)]);
        for directed in [true, false] {
            let plain = pagerank(&store, ReadView::latest(), 0.85, 100, 1e-9, directed).unwrap();
            let from_all = personalized_pagerank(
                &store,
                ReadView::latest(),
                &nodes,
                0.85,
                100,
                1e-9,
                directed,
            )
            .unwrap();
            for node in &nodes {
                assert_eq!(
                    plain[node].to_bits(),
                    from_all[node].to_bits(),
                    "directed {directed}"
                );
            }
        }
    }

    #[test]
    fn test_personalized_pagerank_order_and_repeats_of_sources_change_nothing() {
        let (store, nodes) = sources_graph();
        let once = from_sources(&store, &[nodes[0], nodes[3]], true);
        let again = from_sources(&store, &[nodes[3], nodes[0], nodes[3]], true);
        for node in &nodes {
            assert_eq!(once[node].to_bits(), again[node].to_bits());
        }
        // d is a source now and scores; nothing reaches e.
        assert!(once[&nodes[3]] > 0.0);
        assert!(is_zero(once[&nodes[4]]));
        // Two sources share the start: each of them scores less than it does alone.
        assert!(once[&nodes[0]] < from_sources(&store, &nodes[..1], true)[&nodes[0]]);
    }

    #[test]
    fn test_personalized_pagerank_returns_to_a_source_with_no_way_out() {
        // e has no edges: the whole walk stays on it.
        let (store, nodes) = sources_graph();
        let scores = from_sources(&store, &nodes[4..], true);
        assert!((scores[&nodes[4]] - 1.0).abs() < 1e-12);
        assert!(nodes[..4].iter().all(|node| is_zero(scores[node])));
    }

    #[test]
    fn test_personalized_pagerank_undirected_walks_both_ways() {
        // From c: a, b and d are all within reach once direction is ignored; e is not.
        // Undirected, b has the three neighbours a, c and d, and each of them only b, so
        // a = d = 0.85 b / 3, c = 0.15 + 0.85 b / 3 and b = 0.85 (a + c + d) = 0.85 (0.15 +
        // 0.85 b), which gives b = 0.85 * 0.15 / (1 - 0.85^2) = 0.85 / 1.85.
        let (store, nodes) = sources_graph();
        let scores = from_sources(&store, &nodes[2..3], false);
        let b = 0.85 / 1.85;
        let a = 0.85 * b / 3.0;
        for (node, expected) in [(0, a), (1, b), (2, 0.15 + a), (3, a)] {
            assert!(
                (scores[&nodes[node]] - expected).abs() < 1e-9,
                "node {node}: {} for {expected}",
                scores[&nodes[node]]
            );
        }
        assert!(is_zero(scores[&nodes[4]]));
        assert!((scores.values().sum::<f64>() - 1.0).abs() < 1e-9);
        // Directed, nothing leaves c but the way back to itself.
        let directed = from_sources(&store, &nodes[2..3], true);
        assert!((directed[&nodes[2]] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_personalized_pagerank_refuses_a_source_that_is_not_there() {
        let (store, nodes) = sources_graph();
        let error = personalized_pagerank(
            &store,
            ReadView::latest(),
            &[nodes[0], NodeId::new(999)],
            0.85,
            100,
            1e-6,
            true,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("source 999 is not a node"),
            "{error}"
        );
    }

    #[test]
    fn test_personalized_pagerank_refuses_no_sources() {
        let (store, _) = sources_graph();
        let empty = RowGroupStore::new();
        for store in [&store, &empty] {
            let error =
                personalized_pagerank(store, ReadView::latest(), &[], 0.85, 100, 1e-6, true)
                    .unwrap_err();
            assert!(
                error.to_string().contains("'sources' is an empty list"),
                "{error}"
            );
        }
        // In a graph with no nodes, a source is a node that is not there.
        let error = personalized_pagerank(
            &empty,
            ReadView::latest(),
            &[NodeId::new(0)],
            0.85,
            100,
            1e-6,
            true,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("source 0 is not a node"),
            "{error}"
        );
    }

    #[test]
    fn test_personalized_pagerank_in_the_order_of_the_ids_is_personalized_pagerank() {
        // Given the nodes in the order of their ids, every sum runs as it does without an
        // order: the same numbers to the last bit, directed or not. Node 5 has no edges and
        // node 3 an edge to itself.
        let (store, nodes) = store_from_edges(6, &[(0, 1), (1, 2), (2, 0), (3, 1), (3, 3), (4, 2)]);
        for directed in [true, false] {
            let plain = personalized_pagerank(
                &store,
                ReadView::latest(),
                &[nodes[0], nodes[3]],
                0.85,
                100,
                1e-9,
                directed,
            )
            .unwrap();
            let in_order = personalized_pagerank_in_order(
                &store,
                ReadView::latest(),
                &nodes,
                &[nodes[3], nodes[0], nodes[3]],
                0.85,
                100,
                1e-9,
                directed,
            )
            .unwrap();
            assert!(plain[&nodes[3]] > 0.0);
            for node in &nodes {
                assert_eq!(
                    plain[node].to_bits(),
                    in_order[node].to_bits(),
                    "directed {directed}"
                );
            }
        }
    }

    #[test]
    fn test_personalized_pagerank_in_order_finds_its_sources_in_any_order_of_the_nodes() {
        // The graph of #889 with its nodes given backwards, e first: a source is found by its
        // id and not by its place among the nodes, and from a the scores are those worked
        // out above.
        let (store, nodes) = sources_graph();
        let backwards: Vec<NodeId> = nodes.iter().rev().copied().collect();
        let scores = personalized_pagerank_in_order(
            &store,
            ReadView::latest(),
            &backwards,
            &nodes[..1],
            0.85,
            1000,
            1e-12,
            true,
        )
        .unwrap();
        let a = 0.15 / (1.0 - 0.85_f64.powi(3));
        for (node, expected) in [(0, a), (1, 0.85 * a), (2, 0.85 * 0.85 * a)] {
            assert!(
                (scores[&nodes[node]] - expected).abs() < 1e-9,
                "node {node}: {} for {expected}",
                scores[&nodes[node]]
            );
        }
        assert!(is_zero(scores[&nodes[3]]) && is_zero(scores[&nodes[4]]));
    }

    #[test]
    fn test_personalized_pagerank_in_order_refuses_bad_sources() {
        let (store, nodes) = sources_graph();
        let from = |sources: &[NodeId]| {
            personalized_pagerank_in_order(
                &store,
                ReadView::latest(),
                &nodes,
                sources,
                0.85,
                100,
                1e-6,
                true,
            )
        };
        let error = from(&[nodes[0], NodeId::new(999)]).unwrap_err();
        assert!(
            error.to_string().contains("source 999 is not a node"),
            "{error}"
        );
        let error = from(&[]).unwrap_err();
        assert!(
            error.to_string().contains("'sources' is an empty list"),
            "{error}"
        );
    }

    #[test]
    fn test_pagerank_procedure_takes_sources() {
        use super::super::traits::GraphAlgorithm;

        let (store, nodes) = sources_graph();
        let id = |node: NodeId| int_value(node.as_u64()).unwrap();
        let mut params = Parameters::new();
        params.set_list("sources", vec![id(nodes[0])]);
        let result = PageRankAlgorithm
            .execute(&store, ReadView::latest(), &params)
            .unwrap();
        let expected = personalized_pagerank(
            &store,
            ReadView::latest(),
            &nodes[..1],
            0.85,
            100,
            1e-6,
            true,
        )
        .unwrap();
        assert_eq!(result.rows.len(), 5);
        for row in &result.rows {
            let (Value::Int64(id), Value::Float64(score)) = (&row[0], &row[1]) else {
                panic!("unexpected row {row:?}");
            };
            let node = NodeId::new(u64::try_from(*id).unwrap());
            assert_eq!(score.to_bits(), expected[&node].to_bits());
        }

        // An empty list, a node that is not there and an item that is no node id are refused.
        for (items, says) in [
            (vec![], "'sources' is an empty list"),
            (vec![Value::Int64(999)], "source 999 is not a node"),
            (
                vec![Value::Float64(0.5)],
                "argument 'sources' of pagerank must be a list of node ids, got a FLOAT64 value",
            ),
            (vec![Value::Int64(-1)], "must be non-negative"),
        ] {
            let mut params = Parameters::new();
            params.set_list("sources", items);
            let error = PageRankAlgorithm
                .execute(&store, ReadView::latest(), &params)
                .unwrap_err();
            assert!(error.to_string().contains(says), "{error}");
        }

        // An item that is no node id is an argument of the wrong type, as CALL's own check
        // of a type says it (22G03), not an operand of the wrong kind (22G12).
        let mut params = Parameters::new();
        params.set_list("sources", vec![id(nodes[0]), Value::Bool(true)]);
        let error = PageRankAlgorithm
            .execute(&store, ReadView::latest(), &params)
            .unwrap_err();
        assert_eq!(
            grafeo_common::utils::GqlStatus::from(&error).as_str(),
            "22G03",
            "{error}"
        );
    }

    #[test]
    fn test_personalized_pagerank_finds_a_source_by_its_id_not_its_position() {
        // Node 0 is deleted first, so a .. e of the graph of #889 are ids 1 to 5 at positions
        // 0 to 4: a source read as a position would start one node along, or past the end.
        let (store, nodes) = store_from_edges(6, &[(1, 2), (2, 3), (4, 2)]);
        assert!(store.delete_node(nodes[0]));
        let scores = from_sources(&store, &nodes[1..2], true);
        assert_eq!(scores.len(), 5);
        let a = 0.15 / (1.0 - 0.85_f64.powi(3));
        for (node, expected) in [(1, a), (2, 0.85 * a), (3, 0.85 * 0.85 * a)] {
            assert!(
                (scores[&nodes[node]] - expected).abs() < 1e-9,
                "node {node}: {} for {expected}",
                scores[&nodes[node]]
            );
        }
        assert!(is_zero(scores[&nodes[4]]) && is_zero(scores[&nodes[5]]));
        let scores = from_sources(&store, &nodes[5..], true);
        assert!((scores[&nodes[5]] - 1.0).abs() < 1e-12);
        assert!(nodes[1..5].iter().all(|node| is_zero(scores[node])));
    }

    #[test]
    fn test_personalized_pagerank_starts_on_its_sources() {
        let (store, nodes) = sources_graph();
        let after = |sources: &[NodeId], iterations| {
            personalized_pagerank(
                &store,
                ReadView::latest(),
                sources,
                0.85,
                iterations,
                1e-12,
                true,
            )
            .unwrap()
        };
        // No step taken: the start, in equal parts on a and d.
        let start = after(&[nodes[0], nodes[3]], 0);
        for (node, expected) in nodes.iter().zip([0.5_f64, 0.0, 0.0, 0.5, 0.0]) {
            assert_eq!(start[node].to_bits(), expected.to_bits(), "{node:?}");
        }
        // One step from a: the jump puts 0.15 back on a and the walk 0.85 on b. Nothing
        // dangles yet, since c and e hold nothing.
        let one = after(&nodes[..1], 1);
        for (node, expected) in nodes.iter().zip([0.15, 0.85, 0.0, 0.0, 0.0]) {
            assert!(
                (one[node] - expected).abs() < 1e-12,
                "{node:?}: {}",
                one[node]
            );
        }
    }

    #[test]
    fn test_personalized_pagerank_of_two_sources_on_a_cycle() {
        // p -> q, q -> p, q -> r, t -> p; r has no way out. From p and r, with d = 0.85, each
        // step puts (1 - d) / 2 + d r / 2 on each source, and the edges carry the rest:
        // p = (1 - d) / 2 + d r / 2 + d q / 2 + d t, r = (1 - d) / 2 + d r / 2 + d q / 2,
        // q = d p, t = 0 (nothing reaches it). So p = r, and p (2 - d - d^2) = 1 - d, where
        // 2 - d - d^2 = (1 - d)(2 + d): p = r = 1 / (2 + d), q = d / (2 + d).
        let (store, nodes) = store_from_edges(4, &[(0, 1), (1, 0), (1, 2), (3, 0)]);
        let scores = from_sources(&store, &[nodes[0], nodes[2]], true);
        let p = 1.0 / 2.85;
        for (node, expected) in [(0, p), (1, 0.85 * p), (2, p)] {
            assert!(
                (scores[&nodes[node]] - expected).abs() < 1e-9,
                "node {node}: {} for {expected}",
                scores[&nodes[node]]
            );
        }
        assert!(is_zero(scores[&nodes[3]]));
    }
}
