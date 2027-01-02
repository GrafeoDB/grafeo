//! Run graph algorithms directly from Python with Rust performance.
//!
//! Access via `db.algorithms` - all the classic algorithms are here:
//! traversals, shortest paths, centrality measures, community detection,
//! spanning trees, and network flow.

use std::collections::{BTreeMap, HashMap, HashSet};

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict};

use grafeo_adapters::plugins::algorithms::{self, GraphAlgorithm, KeyOrderError};
use grafeo_adapters::plugins::{Parameters, Prepared};
use grafeo_common::types::{NodeId, ReadView, Value};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};
use grafeo_core::execution::operators::value_utils::compare_values_total;
use grafeo_core::graph::GraphStore;
use grafeo_engine::Snapshot;
use grafeo_engine::database::GrafeoDB;

use crate::error::PyGrafeoError;
use crate::gil::without_gil;
use crate::types::PyValue;

/// The nodes of a store in the order of a key (`key=`), with their keys as
/// Python objects.
struct KeyOrder {
    nodes: Vec<NodeId>,
    keys: HashMap<NodeId, Py<PyAny>>,
}

/// A `key=` that cannot order the nodes, as a `GrafeoError`.
fn key_error(message: String) -> PyGrafeoError {
    PyGrafeoError::from(Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        message,
    )))
}

/// The `sources=` of `pagerank`: not given, node ids, or with `key=` the key and values of it.
enum Sources<'a> {
    NotGiven,
    Ids(Vec<NodeId>),
    Keys(&'a str, Vec<Value>),
}

/// `sources=` given with `key=`, as values of the key. A `bytes` or a `bytearray` can be one
/// value of a key, so it is not taken apart into a list of its bytes: it is refused, as a
/// `str` is.
fn key_values(sources: &Bound<'_, PyAny>) -> PyResult<Vec<Value>> {
    if sources.is_instance_of::<PyBytes>() || sources.is_instance_of::<PyByteArray>() {
        return Err(PyTypeError::new_err(format!(
            "sources must be a list of values of the key, not a single {} value",
            sources.get_type().name()?
        )));
    }
    let items: Vec<Bound<'_, PyAny>> = sources.extract()?;
    items
        .iter()
        .map(|item| Ok(PyValue::from_py_named(item, "argument", "sources")?))
        .collect()
}

/// The nodes of `ordered`, in its order.
fn nodes_of(ordered: &[(NodeId, Value)]) -> Vec<NodeId> {
    ordered.iter().map(|(node, _)| *node).collect()
}

/// The node that holds each of `sources` as its value for `key`, among the nodes in the order
/// of `key` (from [`ordered_by_key`]). A source is found as the order compares values, so `1`
/// finds the node whose value is `1.0`.
///
/// A source that no node holds is an invalid parameter value (22023), as a source that is no
/// node's id is.
fn nodes_of_keys(
    ordered: &[(NodeId, Value)],
    key: &str,
    sources: &[Value],
) -> Result<Vec<NodeId>, Error> {
    sources
        .iter()
        .map(|source| {
            ordered
                .binary_search_by(|(_, value)| compare_values_total(value, source))
                .map(|at| ordered[at].0)
                .map_err(|_| {
                    Error::from(QueryError::new(
                        QueryErrorKind::InvalidParameterValue,
                        format!(
                            "pagerank: source {source} is not the '{key}' of any node of the \
                             graph being ranked"
                        ),
                    ))
                })
        })
        .collect()
}

/// The nodes of `store` in the order of `key` with their values, or `None`
/// without a key. Raised before the algorithm runs: a node without the key
/// and two with equal values. A value that cannot be read raises the read's
/// error.
fn ordered_by_key(
    store: &dyn GraphStore,
    view: ReadView,
    key: Option<&str>,
) -> Result<Option<Vec<(NodeId, Value)>>, PyGrafeoError> {
    let Some(key) = key else {
        return Ok(None);
    };
    algorithms::order_by_key(store, view, key)
        .map(Some)
        .map_err(|error| match &error {
            KeyOrderError::Read { source, .. } => PyGrafeoError::Database {
                message: error.to_string(),
                code: Some(source.error_code()),
                gql_status: Some(grafeo_common::utils::GqlStatus::from(&**source)),
            },
            KeyOrderError::Missing { .. } | KeyOrderError::Repeated { .. } => {
                key_error(error.to_string())
            }
        })
}

/// The order of `key` (from [`ordered_by_key`]) with its values as Python
/// keys, or `None` without a key. Raised before any result is returned: a
/// value Python cannot use as a dict key (a list, a map, a vector, a
/// duration), and two values Python treats as the same key (`True` and `1`),
/// whose results would otherwise land on one key.
fn key_order(
    py: Python<'_>,
    key: Option<&str>,
    ordered: Option<Vec<(NodeId, Value)>>,
) -> PyResult<Option<KeyOrder>> {
    let (Some(key), Some(ordered)) = (key, ordered) else {
        return Ok(None);
    };
    // Each Python key, with the node that holds it.
    let seen = PyDict::new(py);
    let mut nodes = Vec::with_capacity(ordered.len());
    let mut keys: HashMap<NodeId, Py<PyAny>> = HashMap::with_capacity(ordered.len());
    for (node, value) in ordered {
        let python_key = PyValue::to_py(&value, py)?.into_bound(py);
        if python_key.hash().is_err() {
            return Err(PyErr::from(key_error(format!(
                "node {} has a value for the key '{key}' that Python cannot use as a key ({}): \
                 {value}",
                node.as_u64(),
                python_key.get_type().name()?
            ))));
        }
        if let Some(other) = seen.get_item(&python_key)? {
            let other = NodeId::new(other.extract()?);
            return Err(PyErr::from(key_error(format!(
                "nodes {} and {} have values for the key '{key}' that Python treats as the same \
                 key: {} and {}",
                other.as_u64(),
                node.as_u64(),
                keys[&other].bind(py).repr()?,
                python_key.repr()?
            ))));
        }
        seen.set_item(&python_key, node.as_u64())?;
        nodes.push(node);
        keys.insert(node, python_key.unbind());
    }
    Ok(Some(KeyOrder { nodes, keys }))
}

/// A per-node result as a dict: by node id in node-id order, or with `key=`
/// by key value in key order.
fn node_dict<'py, T>(
    py: Python<'py>,
    result: impl IntoIterator<Item = (NodeId, T)>,
    order: Option<&KeyOrder>,
) -> PyResult<Py<PyAny>>
where
    T: IntoPyObject<'py>,
{
    let mut by_node: BTreeMap<NodeId, T> = result.into_iter().collect();
    let dict = PyDict::new(py);
    match order {
        Some(order) => {
            for node in &order.nodes {
                if let Some(value) = by_node.remove(node) {
                    dict.set_item(order.keys[node].bind(py), value)?;
                }
            }
        }
        None => {
            for (node, value) in by_node {
                dict.set_item(node.0, value)?;
            }
        }
    }
    Ok(dict.into_any().unbind())
}

/// A set of nodes as a list: node ids in node-id order, or with `key=` key
/// values in key order.
fn node_list(
    py: Python<'_>,
    nodes: impl IntoIterator<Item = NodeId>,
    order: Option<&KeyOrder>,
) -> PyResult<Py<PyAny>> {
    match order {
        Some(order) => {
            let members: HashSet<NodeId> = nodes.into_iter().collect();
            let values: Vec<Py<PyAny>> = order
                .nodes
                .iter()
                .filter(|node| members.contains(node))
                .map(|node| order.keys[node].clone_ref(py))
                .collect();
            Ok(values.into_pyobject(py)?.into_any().unbind())
        }
        None => {
            let mut ids: Vec<u64> = nodes.into_iter().map(|node| node.0).collect();
            ids.sort_unstable();
            Ok(ids.into_pyobject(py)?.into_any().unbind())
        }
    }
}

/// Run graph algorithms at Rust speed from Python.
///
/// Get this via `db.algorithms` or `db.graph(name).algorithms`. All
/// algorithms run directly on the Rust graph store, with no copying to Python
/// data structures; results come back as Python dicts and lists.
///
/// Which graph they read: `db.algorithms` reads the graph `set_graph()`
/// selects (the default graph when none is selected), like `execute()` and
/// `CALL grafeo.<algorithm>()`; `db.graph(name).algorithms` reads that graph.
/// Every method takes a keyword-only `projection=` that names a projection
/// (`create_projection()`) to read instead. The methods that return a value
/// per node, the articulation points and the k-core also take `key=`: a node
/// property every node in scope holds once (an id from outside the database),
/// which keys the result instead of the node id. PageRank, Louvain and label
/// propagation then also run in key order, so their results do not depend on
/// the order the nodes and edges were inserted in; the others only change
/// their keys. The key values must work as Python dict keys: strings,
/// numbers, booleans, bytes, dates, times and datetimes do; a list, a map, a
/// vector or a duration raises `GrafeoError`, and so do two values Python
/// treats as the same key (`True` and `1`).
#[pyclass(name = "Algorithms")]
pub struct PyAlgorithms {
    db: crate::database::SharedDb,
    /// The named graph (schema, name) of a `GraphHandle`; `None` reads the
    /// graph `set_graph()` selects.
    graph: Option<(Option<String>, String)>,
}

impl PyAlgorithms {
    /// The algorithms of the database: they read the graph `set_graph()`
    /// selects, or the default graph when none is selected.
    pub(crate) fn new(db: crate::database::SharedDb) -> Self {
        Self { db, graph: None }
    }

    /// The algorithms of one named graph (`db.graph(name).algorithms`).
    pub(crate) fn for_graph(
        db: crate::database::SharedDb,
        schema: Option<String>,
        name: String,
    ) -> Self {
        Self {
            db,
            graph: Some((schema, name)),
        }
    }

    /// A snapshot of what an algorithm reads: the projection when the call
    /// names one (projection names are database-wide, so it wins over the
    /// graph), else the handle's graph, else the selected graph, one pinned
    /// state for the whole run. A graph or projection that does not exist is
    /// an error, never another graph.
    fn snapshot_for(
        &self,
        db: &GrafeoDB,
        projection: Option<&str>,
    ) -> Result<Snapshot, PyGrafeoError> {
        if let Some(name) = projection {
            return db.projection(name).ok_or_else(|| {
                PyGrafeoError::from(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    format!("Projection '{name}' does not exist"),
                )))
            });
        }
        let snapshot = match &self.graph {
            Some((schema, name)) => db
                .graph_in(schema.as_deref(), name)
                .and_then(|graph| graph.snapshot()),
            None => db.snapshot(),
        };
        Ok(snapshot?)
    }

    /// Runs `compute` on a snapshot of what the algorithm reads (see
    /// [`snapshot_for`](Self::snapshot_for)) with the GIL released, under the
    /// database's query deadline from the call's start
    /// ([`GrafeoDB::query_deadline`]); a read the store cannot do raises its
    /// error, and a run past the deadline the query timeout, as `execute` does.
    fn compute<T: Send, E: Into<PyGrafeoError>>(
        &self,
        py: Python<'_>,
        projection: Option<&str>,
        compute: impl FnOnce(&dyn GraphStore, ReadView) -> Result<T, E> + Send,
    ) -> PyResult<T> {
        without_gil(py, || {
            let db = self.db.read()?;
            let _deadline = grafeo_core::execution::deadline::enter(db.query_deadline());
            let snapshot = self.snapshot_for(&db, projection)?;
            compute(snapshot.store(), snapshot.view()).map_err(Into::into)
        })
    }

    /// Like [`compute`](Self::compute), in the node order of `key=` (see
    /// [`ordered_by_key`]): `compute` gets the ordered nodes, read with the
    /// algorithm, and the order comes back with its keys as Python objects.
    /// Under the database's query deadline, as [`compute`](Self::compute).
    fn compute_keyed<T: Send, E: Into<PyGrafeoError>>(
        &self,
        py: Python<'_>,
        projection: Option<&str>,
        key: Option<&str>,
        compute: impl FnOnce(&dyn GraphStore, ReadView, Option<&[NodeId]>) -> Result<T, E> + Send,
    ) -> PyResult<(T, Option<KeyOrder>)> {
        self.compute_keyed_with_values(py, projection, key, |store, view, ordered| {
            let nodes = ordered.map(nodes_of);
            compute(store, view, nodes.as_deref())
        })
    }

    /// [`compute_keyed`](Self::compute_keyed) for an algorithm that takes values of the key
    /// as arguments: `compute` gets each ordered node with its value.
    fn compute_keyed_with_values<T: Send, E: Into<PyGrafeoError>>(
        &self,
        py: Python<'_>,
        projection: Option<&str>,
        key: Option<&str>,
        compute: impl FnOnce(&dyn GraphStore, ReadView, Option<&[(NodeId, Value)]>) -> Result<T, E>
        + Send,
    ) -> PyResult<(T, Option<KeyOrder>)> {
        let (result, ordered) = without_gil(py, || {
            let db = self.db.read()?;
            let _deadline = grafeo_core::execution::deadline::enter(db.query_deadline());
            let snapshot = self.snapshot_for(&db, projection)?;
            let (store, view) = (snapshot.store(), snapshot.view());
            let ordered = ordered_by_key(store, view, key)?;
            let result = compute(store, view, ordered.as_deref()).map_err(Into::into)?;
            Ok::<_, PyGrafeoError>((result, ordered))
        })?;
        Ok((result, key_order(py, key, ordered)?))
    }
}

#[pymethods]
impl PyAlgorithms {
    // ==========================================================================
    // Traversal Algorithms
    // ==========================================================================

    /// Breadth-first search from a starting node.
    ///
    /// Args:
    ///     start: Starting node ID
    ///
    /// Returns:
    ///     List of node IDs in BFS order
    #[pyo3(signature = (start, *, projection=None))]
    fn bfs(
        &self,
        start: Option<u64>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Vec<u64>> {
        let [start] = required_nodes(&algorithms::BfsAlgorithm, [("start", start)])?;
        let result = self.compute(py, projection, |store, view| {
            algorithms::bfs(store, view, start)
        })?;
        Ok(result.into_iter().map(|n| n.0).collect())
    }

    /// BFS layers - returns nodes grouped by distance from start.
    ///
    /// Args:
    ///     start: Starting node ID
    ///
    /// Returns:
    ///     List of lists, where result[i] contains nodes at distance i
    #[pyo3(signature = (start, *, projection=None))]
    fn bfs_layers(
        &self,
        start: u64,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Vec<Vec<u64>>> {
        let layers = self.compute(py, projection, |store, view| {
            algorithms::bfs_layers(store, view, NodeId::new(start))
        })?;
        Ok(layers
            .into_iter()
            .map(|layer| layer.into_iter().map(|n| n.0).collect())
            .collect())
    }

    /// Depth-first search from a starting node.
    ///
    /// Args:
    ///     start: Starting node ID
    ///
    /// Returns:
    ///     List of node IDs in post-order (finished order)
    #[pyo3(signature = (start, *, projection=None))]
    fn dfs(
        &self,
        start: Option<u64>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Vec<u64>> {
        let [start] = required_nodes(&algorithms::DfsAlgorithm, [("start", start)])?;
        let result = self.compute(py, projection, |store, view| {
            algorithms::dfs(store, view, start)
        })?;
        Ok(result.into_iter().map(|n| n.0).collect())
    }

    /// DFS visiting all nodes in the graph.
    ///
    /// Returns:
    ///     List of all node IDs in DFS post-order
    #[pyo3(signature = (*, projection=None))]
    fn dfs_all(&self, projection: Option<&str>, py: Python<'_>) -> PyResult<Vec<u64>> {
        let result = self.compute(py, projection, |store, view| {
            algorithms::dfs_all(store, view)
        })?;
        Ok(result.into_iter().map(|n| n.0).collect())
    }

    // ==========================================================================
    // Component Algorithms
    // ==========================================================================

    /// Find connected components (treating graph as undirected).
    ///
    /// Args:
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to component ID
    #[pyo3(signature = (*, projection=None, key=None))]
    fn connected_components(
        &self,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::connected_components(store, view)
        })?;
        node_dict(py, result, order.as_ref())
    }

    /// Count the number of connected components.
    #[pyo3(signature = (*, projection=None))]
    fn connected_component_count(
        &self,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<usize> {
        self.compute(py, projection, |store, view| {
            algorithms::connected_component_count(store, view)
        })
    }

    /// Find strongly connected components.
    ///
    /// Returns:
    ///     List of lists, each inner list is a strongly connected component in
    ///     node-id order
    #[pyo3(signature = (*, projection=None))]
    fn strongly_connected_components(
        &self,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Vec<Vec<u64>>> {
        let result = self.compute(py, projection, |store, view| {
            algorithms::strongly_connected_components(store, view)
        })?;

        // Group nodes by component ID, each component in node-id order (the
        // result is a hash map, whose order changes from call to call).
        let mut grouped: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for (node, comp_id) in result {
            grouped.entry(comp_id).or_default().push(node.0);
        }

        Ok(grouped
            .into_values()
            .map(|mut component| {
                component.sort_unstable();
                component
            })
            .collect())
    }

    /// Topological sort of the graph.
    ///
    /// Returns:
    ///     List of node IDs in topological order, or None if graph has cycle
    #[pyo3(signature = (*, projection=None))]
    fn topological_sort(
        &self,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Option<Vec<u64>>> {
        let result = self.compute(py, projection, |store, view| {
            algorithms::topological_sort(store, view)
        })?;
        Ok(result.map(|v| v.into_iter().map(|n| n.0).collect()))
    }

    /// Check if the graph is a DAG.
    #[pyo3(signature = (*, projection=None))]
    fn is_dag(&self, projection: Option<&str>, py: Python<'_>) -> PyResult<bool> {
        self.compute(py, projection, |store, view| {
            algorithms::is_dag(store, view)
        })
    }

    // ==========================================================================
    // Shortest Path Algorithms
    // ==========================================================================

    /// Dijkstra's shortest path algorithm.
    ///
    /// Args:
    ///     source: Source node ID
    ///     target: Optional target node ID (returns single path if provided)
    ///     weight: Optional edge property name for weights (default: 1.0)
    ///
    /// Returns:
    ///     If target is None: Dict mapping node ID to distance
    ///     If target is provided: Tuple of (distance, path) or None if unreachable
    #[pyo3(signature = (source, target=None, weight=None, *, projection=None))]
    fn dijkstra(
        &self,
        source: Option<u64>,
        target: Option<u64>,
        weight: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let [source] = required_nodes(&algorithms::DijkstraAlgorithm, [("source", source)])?;
        if let Some(target_id) = target {
            let path = self.compute(py, projection, |store, view| {
                algorithms::dijkstra_path(store, view, source, NodeId::new(target_id), weight)
            })?;
            match path {
                Some((dist, path)) => {
                    let path_list: Vec<u64> = path.into_iter().map(|n| n.0).collect();
                    Ok((dist, path_list).into_pyobject(py)?.into_any().unbind())
                }
                None => Ok(py.None()),
            }
        } else {
            let result = self.compute(py, projection, |store, view| {
                algorithms::dijkstra(store, view, source, weight)
            })?;
            let distances: BTreeMap<u64, f64> = result
                .distances
                .into_iter()
                .map(|(n, d)| (n.0, d))
                .collect();
            Ok(distances.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Single-source shortest paths with string node name support.
    ///
    /// LDBC Graphanalytics-compatible API: accepts node names (or numeric IDs
    /// as strings) and returns distances keyed by node name.
    ///
    /// Args:
    ///     source: Source node name (or numeric ID as string)
    ///     weight_attr: Optional edge property name for weights (default: 1.0)
    ///
    /// Returns:
    ///     Dict mapping node name (str) to distance (float)
    #[pyo3(signature = (source, weight_attr=None, *, projection=None))]
    fn sssp(
        &self,
        source: Option<&str>,
        weight_attr: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::SsspAlgorithm, |params| match source {
            Some(source) => params.set_string("source", source),
            None => params.set_null("source"),
        })?;
        let source = params
            .required_string("source")
            .map_err(PyGrafeoError::from)?;
        let distances = self.compute(py, projection, |store, view| {
            // Resolve source: try integer parse first, then name property lookup
            let source_id = if let Ok(id) = source.parse::<u64>() {
                NodeId::new(id)
            } else {
                let candidates =
                    store.find_nodes_by_property("name", &Value::from(source), view)?;
                match candidates.len() {
                    0 => {
                        return Err(PyGrafeoError::InvalidArgument(format!(
                            "No node found with name '{source}'"
                        )));
                    }
                    1 => candidates[0],
                    _ => {
                        return Err(PyGrafeoError::InvalidArgument(format!(
                            "Multiple nodes found with name '{source}', use node ID instead"
                        )));
                    }
                }
            };

            let result = algorithms::dijkstra(store, view, source_id, weight_attr)?;

            // Map node IDs to names (falling back to string ID)
            let mut distances: BTreeMap<String, f64> = BTreeMap::new();
            for (node, dist) in result.distances {
                let name = match store.node_property(node, "name", view)? {
                    Some(Value::String(name)) => name.to_string(),
                    _ => node.0.to_string(),
                };
                distances.insert(name, dist);
            }
            Ok::<_, PyGrafeoError>(distances)
        })?;

        Ok(distances.into_pyobject(py)?.into_any().unbind())
    }

    /// A* shortest path algorithm.
    ///
    /// Args:
    ///     source: Source node ID
    ///     target: Target node ID
    ///     heuristic: Optional dict mapping node ID to heuristic value
    ///     weight: Optional edge property name for weights
    ///
    /// Returns:
    ///     Tuple of (distance, path) or None if unreachable
    #[pyo3(signature = (source, target, heuristic=None, weight=None, *, projection=None))]
    fn astar(
        &self,
        source: u64,
        target: u64,
        heuristic: Option<&Bound<'_, PyDict>>,
        weight: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        // Build heuristic function
        let h_map: HashMap<u64, f64> = if let Some(h) = heuristic {
            let mut map = HashMap::new();
            for (k, v) in h.iter() {
                let node_id: u64 = k.extract()?;
                let value: f64 = v.extract()?;
                map.insert(node_id, value);
            }
            map
        } else {
            HashMap::new()
        };

        let heuristic_fn = |n: NodeId| -> f64 { h_map.get(&n.0).copied().unwrap_or(0.0) };

        let path = self.compute(py, projection, |store, view| {
            algorithms::astar(
                store,
                view,
                NodeId::new(source),
                NodeId::new(target),
                weight,
                heuristic_fn,
            )
        })?;
        match path {
            Some((dist, path)) => {
                let path_list: Vec<u64> = path.into_iter().map(|n| n.0).collect();
                Ok((dist, path_list).into_pyobject(py)?.into_any().unbind())
            }
            None => Ok(py.None()),
        }
    }

    /// Bellman-Ford shortest path algorithm (handles negative weights).
    ///
    /// Args:
    ///     source: Source node ID
    ///     weight: Optional edge property name for weights
    ///
    /// Returns:
    ///     Dict with 'distances', 'predecessors', and 'has_negative_cycle' keys
    #[pyo3(signature = (source, weight=None, *, projection=None))]
    fn bellman_ford(
        &self,
        source: Option<u64>,
        weight: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let [source] = required_nodes(&algorithms::BellmanFordAlgorithm, [("source", source)])?;
        let result = self.compute(py, projection, |store, view| {
            algorithms::bellman_ford(store, view, source, weight)
        })?;

        let distances: BTreeMap<u64, f64> = result
            .distances
            .into_iter()
            .map(|(n, d)| (n.0, d))
            .collect();
        let predecessors: BTreeMap<u64, u64> = result
            .predecessors
            .into_iter()
            .map(|(n, p)| (n.0, p.0))
            .collect();

        let dict = PyDict::new(py);
        dict.set_item("distances", distances.into_pyobject(py)?)?;
        dict.set_item("predecessors", predecessors.into_pyobject(py)?)?;
        dict.set_item("has_negative_cycle", result.has_negative_cycle)?;

        Ok(dict.into_any().unbind())
    }

    /// Floyd-Warshall all-pairs shortest paths.
    ///
    /// Args:
    ///     weight: Optional edge property name for weights
    ///
    /// Returns:
    ///     Dict mapping (source, target) tuples to distances
    #[pyo3(signature = (weight=None, *, projection=None))]
    fn floyd_warshall(
        &self,
        weight: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let result = self.compute(py, projection, |store, view| {
            algorithms::floyd_warshall(store, view, weight)
        })?;

        let dict = PyDict::new(py);
        let nodes = result.nodes();
        for from_node in nodes {
            for to_node in nodes {
                if let Some(dist) = result.distance(*from_node, *to_node) {
                    let key = (from_node.0, to_node.0);
                    dict.set_item(key, dist)?;
                }
            }
        }

        Ok(dict.into_any().unbind())
    }

    // ==========================================================================
    // Centrality Algorithms
    // ==========================================================================

    /// Compute degree centrality for all nodes.
    ///
    /// Args:
    ///     normalized: If True, normalize by (n-1) (default: False)
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to centrality score
    #[pyo3(signature = (normalized=None, *, projection=None, key=None))]
    fn degree_centrality(
        &self,
        normalized: Option<bool>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::DegreeCentralityAlgorithm, |params| {
            if let Some(normalized) = normalized {
                params.set_bool("normalized", normalized);
            }
        })?;
        if params
            .required_bool("normalized")
            .map_err(PyGrafeoError::from)?
        {
            let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
                algorithms::degree_centrality_normalized(store, view)
            })?;
            node_dict(py, result, order.as_ref())
        } else {
            let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
                algorithms::degree_centrality(store, view)
            })?;
            let mut degrees = Vec::with_capacity(result.total_degree.len());
            for (&node, &total) in &result.total_degree {
                let in_d = *result.in_degree.get(&node).unwrap_or(&0);
                let out_d = *result.out_degree.get(&node).unwrap_or(&0);
                let node_dict = PyDict::new(py);
                node_dict.set_item("in_degree", in_d)?;
                node_dict.set_item("out_degree", out_d)?;
                node_dict.set_item("total_degree", total)?;
                degrees.push((node, node_dict));
            }
            // In node-id (or key) order, the same in every process.
            node_dict(py, degrees, order.as_ref())
        }
    }

    /// Compute PageRank scores.
    ///
    /// Args:
    ///     damping: Damping factor (default: 0.85)
    ///     max_iterations: Maximum iterations (default: 100)
    ///     tolerance: Convergence tolerance (default: 1e-6)
    ///     directed: Follow edge direction (default: True). False walks the
    ///         simple undirected graph: each pair of connected nodes once, in
    ///         both directions, whatever the edge types or count; self-loops
    ///         are ignored.
    ///     sources: A list of node IDs to rank from (default: every node), for
    ///         a personalized PageRank: the walk starts at them, and both its
    ///         random jump and the score of a node with no way out go back
    ///         to them, in equal parts. What is near them scores higher. A
    ///         node they cannot reach scores 0, and so can a node farther
    ///         away than the walk gets before it stops: a smaller
    ///         ``tolerance`` and a larger ``max_iterations`` reach farther.
    ///         The order of the list and repeats in it change nothing. An
    ///         empty list, and a node the graph or the projection does not
    ///         hold, raise GrafeoError. With ``key``, a list of values of
    ///         the key instead of node IDs: a value that no node in scope
    ///         holds raises GrafeoError.
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order, and the algorithm runs
    ///         in key order (visits, sums, ties and numbering), so the result
    ///         does not depend on the order nodes and edges were inserted in.
    ///         A node without it, or two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to PageRank score
    #[allow(
        clippy::too_many_arguments,
        reason = "each Python keyword argument is a parameter"
    )]
    #[pyo3(signature = (damping=None, max_iterations=None, tolerance=None, directed=None, *, sources=None, projection=None, key=None))]
    fn pagerank(
        &self,
        damping: Option<f64>,
        max_iterations: Option<i64>,
        tolerance: Option<f64>,
        directed: Option<bool>,
        sources: Option<Bound<'_, PyAny>>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        // Read first, as an argument is: without `key` the sources are node ids, with it
        // values of the key, which are looked up once the key order is read.
        let sources = match (sources, key) {
            (None, _) => Sources::NotGiven,
            (Some(ids), None) => {
                let ids: Vec<u64> = ids.extract()?;
                Sources::Ids(ids.into_iter().map(NodeId::new).collect())
            }
            (Some(values), Some(key)) => Sources::Keys(key, key_values(&values)?),
        };
        let params = checked(&algorithms::PageRankAlgorithm, |params| {
            if let Some(damping) = damping {
                params.set_float("damping", damping);
            }
            if let Some(max_iterations) = max_iterations {
                params.set_int("max_iterations", max_iterations);
            }
            if let Some(tolerance) = tolerance {
                params.set_float("tolerance", tolerance);
            }
            if let Some(directed) = directed {
                params.set_bool("directed", directed);
            }
        })?;
        let damping = params
            .required_float("damping")
            .map_err(PyGrafeoError::from)?;
        let max_iterations = params
            .required_count("max_iterations")
            .map_err(PyGrafeoError::from)?;
        let tolerance = params
            .required_float("tolerance")
            .map_err(PyGrafeoError::from)?;
        let directed = params
            .required_bool("directed")
            .map_err(PyGrafeoError::from)?;
        let (result, order) =
            self.compute_keyed_with_values(py, projection, key, |store, view, ordered| {
                match (ordered, &sources) {
                    (None, Sources::NotGiven) => algorithms::pagerank(
                        store,
                        view,
                        damping,
                        max_iterations,
                        tolerance,
                        directed,
                    ),
                    (None, Sources::Ids(sources)) => algorithms::personalized_pagerank(
                        store,
                        view,
                        sources,
                        damping,
                        max_iterations,
                        tolerance,
                        directed,
                    ),
                    (Some(ordered), Sources::NotGiven) => algorithms::pagerank_in_order(
                        store,
                        view,
                        &nodes_of(ordered),
                        damping,
                        max_iterations,
                        tolerance,
                        directed,
                    ),
                    (Some(ordered), Sources::Keys(key, sources)) => {
                        algorithms::personalized_pagerank_in_order(
                            store,
                            view,
                            &nodes_of(ordered),
                            &nodes_of_keys(ordered, key, sources)?,
                            damping,
                            max_iterations,
                            tolerance,
                            directed,
                        )
                    }
                    // Node ids are read only without `key` and values of the key only with
                    // it. Were that to change, the sources are refused here and not dropped.
                    (None, Sources::Keys(..)) | (Some(_), Sources::Ids(_)) => Err(Error::Internal(
                        "pagerank: 'sources' and 'key' were not read together".to_string(),
                    )),
                }
            })?;
        node_dict(py, result, order.as_ref())
    }

    /// Compute betweenness centrality using Brandes' algorithm.
    ///
    /// Args:
    ///     normalized: If True, normalize scores (default: True)
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///         The scores follow the internal node order either way.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to betweenness score
    #[pyo3(signature = (normalized=None, *, projection=None, key=None))]
    fn betweenness_centrality(
        &self,
        normalized: Option<bool>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::BetweennessCentralityAlgorithm, |params| {
            if let Some(normalized) = normalized {
                params.set_bool("normalized", normalized);
            }
        })?;
        let normalized = params
            .required_bool("normalized")
            .map_err(PyGrafeoError::from)?;
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::betweenness_centrality(store, view, normalized)
        })?;
        node_dict(py, result, order.as_ref())
    }

    /// Compute closeness centrality.
    ///
    /// Args:
    ///     wf_improved: Use Wasserman-Faust formula (default: False)
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///         The scores follow the internal node order either way.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to closeness score
    #[pyo3(signature = (wf_improved=None, *, projection=None, key=None))]
    fn closeness_centrality(
        &self,
        wf_improved: Option<bool>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::ClosenessCentralityAlgorithm, |params| {
            if let Some(wf_improved) = wf_improved {
                params.set_bool("wf_improved", wf_improved);
            }
        })?;
        let wf_improved = params
            .required_bool("wf_improved")
            .map_err(PyGrafeoError::from)?;
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::closeness_centrality(store, view, wf_improved)
        })?;
        node_dict(py, result, order.as_ref())
    }

    // ==========================================================================
    // Community Detection
    // ==========================================================================

    /// Detect communities using Label Propagation.
    ///
    /// Args:
    ///     max_iterations: Maximum iterations (default: 100, 0 for unlimited)
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order, and the algorithm runs
    ///         in key order (visits, sums, ties and numbering), so the result
    ///         does not depend on the order nodes and edges were inserted in.
    ///         A node without it, or two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to community ID; communities are
    ///     numbered 0, 1, 2, ... in the order of their smallest node ID (or key)
    #[pyo3(signature = (max_iterations=None, *, projection=None, key=None))]
    fn label_propagation(
        &self,
        max_iterations: Option<i64>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::LabelPropagationAlgorithm, |params| {
            if let Some(max_iterations) = max_iterations {
                params.set_int("max_iterations", max_iterations);
            }
        })?;
        let max_iterations = params
            .required_count("max_iterations")
            .map_err(PyGrafeoError::from)?;
        let (result, order) =
            self.compute_keyed(py, projection, key, |store, view, nodes| match nodes {
                Some(nodes) => {
                    algorithms::label_propagation_in_order(store, view, nodes, max_iterations)
                }
                None => algorithms::label_propagation(store, view, max_iterations),
            })?;
        node_dict(py, result, order.as_ref())
    }

    /// Detect communities using Louvain algorithm.
    ///
    /// Args:
    ///     resolution: Resolution parameter (default: 1.0)
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order, and the algorithm runs
    ///         in key order (visits, sums, ties and numbering), so the result
    ///         does not depend on the order nodes and edges were inserted in.
    ///         A node without it, or two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict with 'communities' (node ID or key to community, numbered 0, 1,
    ///     2, ... in the order of their smallest node ID or key), 'modularity',
    ///     and 'num_communities' keys
    #[pyo3(signature = (resolution=None, *, projection=None, key=None))]
    fn louvain(
        &self,
        resolution: Option<f64>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::LouvainAlgorithm, |params| {
            if let Some(resolution) = resolution {
                params.set_float("resolution", resolution);
            }
        })?;
        let resolution = params
            .required_float("resolution")
            .map_err(PyGrafeoError::from)?;
        let (result, order) =
            self.compute_keyed(py, projection, key, |store, view, nodes| match nodes {
                Some(nodes) => algorithms::louvain_in_order(store, view, nodes, resolution),
                None => algorithms::louvain(store, view, resolution),
            })?;

        let dict = PyDict::new(py);
        dict.set_item(
            "communities",
            node_dict(py, result.communities, order.as_ref())?,
        )?;
        dict.set_item("modularity", result.modularity)?;
        dict.set_item("num_communities", result.num_communities)?;

        Ok(dict.into_any().unbind())
    }

    // ==========================================================================
    // Minimum Spanning Tree
    // ==========================================================================

    /// Compute MST using Kruskal's algorithm.
    ///
    /// Args:
    ///     weight: Edge property name for weights (default: 1.0)
    ///
    /// Returns:
    ///     Dict with 'edges' (list of (src, dst, weight)) and 'total_weight'
    #[pyo3(signature = (weight=None, *, projection=None))]
    fn kruskal(
        &self,
        weight: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let result = self.compute(py, projection, |store, view| {
            algorithms::kruskal(store, view, weight)
        })?;

        let edges: Vec<(u64, u64, f64)> = result
            .edges
            .iter()
            .map(|(src, dst, _, w)| (src.0, dst.0, *w))
            .collect();

        let dict = PyDict::new(py);
        dict.set_item("edges", edges.into_pyobject(py)?)?;
        dict.set_item("total_weight", result.total_weight)?;

        Ok(dict.into_any().unbind())
    }

    /// Compute MST using Prim's algorithm.
    ///
    /// Args:
    ///     weight: Edge property name for weights (default: 1.0)
    ///     start: Starting node ID (optional)
    ///
    /// Returns:
    ///     Dict with 'edges' (list of (src, dst, weight)) and 'total_weight'
    #[pyo3(signature = (weight=None, start=None, *, projection=None))]
    fn prim(
        &self,
        weight: Option<&str>,
        start: Option<u64>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let start_node = start.map(NodeId::new);
        let result = self.compute(py, projection, |store, view| {
            algorithms::prim(store, view, weight, start_node)
        })?;

        let edges: Vec<(u64, u64, f64)> = result
            .edges
            .iter()
            .map(|(src, dst, _, w)| (src.0, dst.0, *w))
            .collect();

        let dict = PyDict::new(py);
        dict.set_item("edges", edges.into_pyobject(py)?)?;
        dict.set_item("total_weight", result.total_weight)?;

        Ok(dict.into_any().unbind())
    }

    // ==========================================================================
    // Network Flow
    // ==========================================================================

    /// Compute maximum flow using Edmonds-Karp.
    ///
    /// Args:
    ///     source: Source node ID
    ///     sink: Sink node ID
    ///     capacity: Edge property name for capacities (default: 1.0)
    ///
    /// Returns:
    ///     Dict with 'max_flow' and 'flow_edges' (list of (src, dst, flow))
    #[pyo3(signature = (source, sink, capacity=None, *, projection=None))]
    fn max_flow(
        &self,
        source: Option<u64>,
        sink: Option<u64>,
        capacity: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let [source, sink] = required_nodes(
            &algorithms::MaxFlowAlgorithm,
            [("source", source), ("sink", sink)],
        )?;
        let result = self.compute(py, projection, |store, view| {
            algorithms::max_flow(store, view, source, sink, capacity)
        })?;
        match result {
            Some(result) => {
                let flow_edges: Vec<(u64, u64, f64)> = result
                    .flow_edges
                    .iter()
                    .map(|(src, dst, f)| (src.0, dst.0, *f))
                    .collect();

                let dict = PyDict::new(py);
                dict.set_item("max_flow", result.max_flow)?;
                dict.set_item("flow_edges", flow_edges.into_pyobject(py)?)?;

                Ok(dict.into_any().unbind())
            }
            None => {
                Err(PyGrafeoError::InvalidArgument("Invalid source or sink node".into()).into())
            }
        }
    }

    /// Compute minimum cost maximum flow.
    ///
    /// Args:
    ///     source: Source node ID
    ///     sink: Sink node ID
    ///     capacity: Edge property name for capacities (default: 1.0)
    ///     cost: Edge property name for costs (default: 0.0)
    ///
    /// Returns:
    ///     Dict with 'max_flow', 'total_cost', and 'flow_edges'
    #[pyo3(signature = (source, sink, capacity=None, cost=None, *, projection=None))]
    fn min_cost_max_flow(
        &self,
        source: Option<u64>,
        sink: Option<u64>,
        capacity: Option<&str>,
        cost: Option<&str>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let [source, sink] = required_nodes(
            &algorithms::MinCostFlowAlgorithm,
            [("source", source), ("sink", sink)],
        )?;
        let result = self.compute(py, projection, |store, view| {
            algorithms::min_cost_max_flow(store, view, source, sink, capacity, cost)
        })?;
        match result {
            Some(result) => {
                let flow_edges: Vec<(u64, u64, f64, f64)> = result
                    .flow_edges
                    .iter()
                    .map(|(src, dst, f, c)| (src.0, dst.0, *f, *c))
                    .collect();

                let dict = PyDict::new(py);
                dict.set_item("max_flow", result.max_flow)?;
                dict.set_item("total_cost", result.total_cost)?;
                dict.set_item("flow_edges", flow_edges.into_pyobject(py)?)?;

                Ok(dict.into_any().unbind())
            }
            None => {
                Err(PyGrafeoError::InvalidArgument("Invalid source or sink node".into()).into())
            }
        }
    }

    // ==========================================================================
    // Clustering Algorithms
    // ==========================================================================

    /// Compute local and global clustering coefficients.
    ///
    /// The clustering coefficient measures how close a node's neighbors are
    /// to being a complete graph (clique).
    ///
    /// Args:
    ///     parallel: Enable parallel computation (default: True)
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The per-node results
    ///         are keyed by it instead of the node id, in key order. A node
    ///         without it, or two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict with 'coefficients' and 'triangle_counts' (node ID or key to
    ///     value, in node-id or key order), 'total_triangles', and
    ///     'global_coefficient' keys
    #[pyo3(signature = (parallel=None, *, projection=None, key=None))]
    fn clustering_coefficient(
        &self,
        parallel: Option<bool>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::ClusteringCoefficientAlgorithm, |params| {
            if let Some(parallel) = parallel {
                params.set_bool("parallel", parallel);
            }
        })?;
        let parallel = params
            .required_bool("parallel")
            .map_err(PyGrafeoError::from)?;
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            if parallel {
                algorithms::clustering_coefficient_parallel(store, view, 50)
            } else {
                algorithms::clustering_coefficient(store, view)
            }
        })?;

        let dict = PyDict::new(py);
        dict.set_item(
            "coefficients",
            node_dict(py, result.coefficients, order.as_ref())?,
        )?;
        dict.set_item(
            "triangle_counts",
            node_dict(py, result.triangle_counts, order.as_ref())?,
        )?;
        dict.set_item("total_triangles", result.total_triangles)?;
        dict.set_item("global_coefficient", result.global_coefficient)?;

        Ok(dict.into_any().unbind())
    }

    /// Count the number of triangles containing each node.
    ///
    /// Args:
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to triangle count
    #[pyo3(signature = (*, projection=None, key=None))]
    fn triangle_count(
        &self,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::triangle_count(store, view)
        })?;
        node_dict(py, result, order.as_ref())
    }

    /// Get the total number of unique triangles in the graph.
    ///
    /// Each triangle is counted exactly once.
    ///
    /// Returns:
    ///     Total unique triangle count
    #[pyo3(signature = (*, projection=None))]
    fn total_triangles(&self, projection: Option<&str>, py: Python<'_>) -> PyResult<u64> {
        self.compute(py, projection, |store, view| {
            algorithms::total_triangles(store, view)
        })
    }

    /// Compute the global (average) clustering coefficient.
    ///
    /// Returns:
    ///     Average clustering coefficient across all nodes (0.0 to 1.0)
    #[pyo3(signature = (*, projection=None))]
    fn global_clustering_coefficient(
        &self,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<f64> {
        self.compute(py, projection, |store, view| {
            algorithms::global_clustering_coefficient(store, view)
        })
    }

    /// Compute local clustering coefficients for each node.
    ///
    /// Args:
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     Dict mapping node ID (or key) to local clustering coefficient (0.0
    ///     to 1.0)
    #[pyo3(signature = (*, projection=None, key=None))]
    fn local_clustering_coefficient(
        &self,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::local_clustering_coefficient(store, view)
        })?;
        node_dict(py, result, order.as_ref())
    }

    // ==========================================================================
    // Structure Analysis
    // ==========================================================================

    /// Find articulation points (cut vertices).
    ///
    /// Args:
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     List of node IDs (or keys) that are articulation points, in node-id
    ///     (or key) order
    #[pyo3(signature = (*, projection=None, key=None))]
    fn articulation_points(
        &self,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::articulation_points(store, view)
        })?;
        node_list(py, result, order.as_ref())
    }

    /// Find bridges (cut edges).
    ///
    /// Returns:
    ///     List of (source, target) tuples representing bridges
    #[pyo3(signature = (*, projection=None))]
    fn bridges(&self, projection: Option<&str>, py: Python<'_>) -> PyResult<Vec<(u64, u64)>> {
        let result = self.compute(py, projection, |store, view| {
            algorithms::bridges(store, view)
        })?;
        Ok(result.into_iter().map(|(s, t)| (s.0, t.0)).collect())
    }

    /// Compute k-core decomposition.
    ///
    /// The graph is treated as simple and undirected: edge direction is
    /// ignored, parallel edges count once and self-loops are ignored.
    ///
    /// Args:
    ///     k: If provided, return only nodes in the k-core
    ///     key: A node property every node in scope holds, each with its own
    ///         value (an id from outside the database). The result is keyed by
    ///         it instead of the node id, in key order. A node without it, or
    ///         two with equal values, raise GrafeoError.
    ///
    /// Returns:
    ///     If k is None: Dict with 'core_numbers' (node ID or key to core
    ///     number) and 'max_core' (the largest core number) keys
    ///     If k is provided: List of node IDs (or keys) in the k-core, in
    ///     node-id (or key) order
    #[pyo3(signature = (k=None, *, projection=None, key=None))]
    fn kcore(
        &self,
        k: Option<i64>,
        projection: Option<&str>,
        key: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::KCoreAlgorithm, |params| {
            if let Some(k) = k {
                params.set_int("k", k);
            }
        })?;
        let k = params.get_count("k").map_err(PyGrafeoError::from)?;
        let (result, order) = self.compute_keyed(py, projection, key, |store, view, _| {
            algorithms::kcore_decomposition(store, view)
        })?;

        if let Some(k_val) = k {
            node_list(py, result.k_core(k_val), order.as_ref())
        } else {
            // In node-id (or key) order, the same in every process.
            let core_numbers = node_dict(py, result.core_numbers, order.as_ref())?;
            let dict = PyDict::new(py);
            dict.set_item("core_numbers", core_numbers)?;
            dict.set_item("max_core", result.max_core)?;
            Ok(dict.into_any().unbind())
        }
    }

    /// Compute the k-truss decomposition.
    ///
    /// The truss number of an edge is the largest k for which the edge is in
    /// the k-truss: the subgraph where every edge lies in at least k - 2
    /// triangles. The graph is treated as simple and undirected: edge
    /// direction is ignored, parallel edges count once and self-loops are in
    /// no truss.
    ///
    /// Args:
    ///     k: If provided, return only the edges in the k-truss
    ///
    /// Returns:
    ///     If k is None: Dict with 'truss_numbers' ((source, target) to truss
    ///     number, one entry per edge with source < target, in node-id order)
    ///     and 'max_truss' (the largest truss number) keys
    ///     If k is provided: List of (source, target) tuples in the k-truss,
    ///     source < target, in node-id order
    #[pyo3(signature = (k=None, *, projection=None))]
    fn ktruss(
        &self,
        k: Option<i64>,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        let params = checked(&algorithms::KTrussAlgorithm, |params| {
            if let Some(k) = k {
                params.set_int("k", k);
            }
        })?;
        let k = params.get_count("k").map_err(PyGrafeoError::from)?;
        let result = self.compute(py, projection, |store, view| {
            algorithms::ktruss_decomposition(store, view)
        })?;

        if let Some(k_val) = k {
            let edges: Vec<(u64, u64)> = result
                .k_truss(k_val)
                .into_iter()
                .map(|(source, target)| (source.0, target.0))
                .collect();
            Ok(edges.into_pyobject(py)?.into_any().unbind())
        } else {
            // In node-id order, the same in every process.
            let by_edge: BTreeMap<(u64, u64), usize> = result
                .truss_numbers
                .into_iter()
                .map(|((source, target), truss)| ((source.0, target.0), truss))
                .collect();
            let truss_numbers = PyDict::new(py);
            for (edge, truss) in by_edge {
                truss_numbers.set_item(edge, truss)?;
            }
            let dict = PyDict::new(py);
            dict.set_item("truss_numbers", truss_numbers)?;
            dict.set_item("max_truss", result.max_truss)?;
            Ok(dict.into_any().unbind())
        }
    }

    // ==========================================================================
    // Pattern Matching
    // ==========================================================================

    /// Count the copies of a pattern graph in the graph.
    ///
    /// The count is of non-induced subgraph isomorphisms (monomorphisms):
    /// every pattern edge must map to a graph edge, while graph edges between
    /// mapped nodes that the pattern lacks are allowed. Edge direction is
    /// ignored. Each distinct copy counts once per automorphism of the
    /// pattern, so a triangle pattern counts six per triangle. A pattern
    /// self-loop needs a self-loop in the graph.
    ///
    /// Args:
    ///     pattern_edges: The pattern's edges as (u, v) pairs of node numbers,
    ///         each from 0 up to pattern_nodes - 1
    ///     pattern_nodes: The number of nodes in the pattern
    ///
    /// Returns:
    ///     The number of mappings of the pattern into the graph
    #[pyo3(signature = (pattern_edges, pattern_nodes, *, projection=None))]
    fn subgraph_isomorphism_count(
        &self,
        pattern_edges: Vec<(i64, i64)>,
        pattern_nodes: i64,
        projection: Option<&str>,
        py: Python<'_>,
    ) -> PyResult<i64> {
        // The pairs in the form `CALL` gives them, `"0-1,1-2"`, so the algorithm's own parse and
        // domain checks serve both ways in (a negative number is no pair of node numbers there).
        let text = pattern_edges
            .iter()
            .map(|(from, to)| format!("{from}-{to}"))
            .collect::<Vec<_>>()
            .join(",");
        let mut params = Parameters::new();
        params.set_string("pattern_edges", text);
        params.set_int("pattern_nodes", pattern_nodes);
        let result = self.compute(py, projection, |store, view| {
            algorithms::SubgraphIsomorphismAlgorithm.execute(store, view, &params)
        })?;
        match result.rows.first().and_then(|row| row.first()) {
            Some(Value::Int64(count)) => Ok(*count),
            _ => Err(PyErr::from(PyGrafeoError::from(Error::Internal(
                "subgraph_isomorphism gave no count".to_string(),
            )))),
        }
    }

    fn __repr__(&self) -> String {
        "Algorithms()".to_string()
    }
}

/// The keyword arguments `fill` sets, prepared for `algorithm` as `CALL` prepares them (see
/// [`Parameters::resolved`]): a required one without a value is refused, and one outside its
/// domain, so neither way in runs it on a missing value or one outside it; an optional one
/// without a value (a None) takes the default its definition declares, the one
/// `CALL grafeo.procedures()` lists, so a method holds no default of its own. For a method that
/// runs the algorithm's functions on a projection, which `GraphAlgorithm::execute` cannot.
fn checked(
    algorithm: &dyn GraphAlgorithm,
    fill: impl FnOnce(&mut Parameters),
) -> Result<Prepared, PyGrafeoError> {
    let mut params = Parameters::new();
    fill(&mut params);
    Ok(params.resolved(algorithm)?)
}

/// The node ids of the required node-id arguments `nodes` of `algorithm`, checked as `CALL`
/// checks them (see [`Parameters::resolved`]): a None is refused as a null, naming the argument.
/// An id above the largest `CALL` can give is refused too, as no node has it.
fn required_nodes<const N: usize>(
    algorithm: &dyn GraphAlgorithm,
    nodes: [(&str, Option<u64>); N],
) -> Result<[NodeId; N], PyGrafeoError> {
    let mut params = Parameters::new();
    for (name, id) in nodes {
        match id.map(|id| (id, i64::try_from(id))) {
            Some((_, Ok(id))) => params.set_int(name, id),
            Some((id, Err(_))) => {
                return Err(PyGrafeoError::from(Error::from(QueryError::new(
                    QueryErrorKind::InvalidParameterValue,
                    format!(
                        "argument '{name}' of {} must be a node id, got {id}",
                        algorithm.name()
                    ),
                ))));
            }
            None => params.set_null(name),
        }
    }
    params.resolved(algorithm)?;
    let mut ids = [NodeId::INVALID; N];
    for (slot, (name, id)) in ids.iter_mut().zip(nodes) {
        let id = id.ok_or_else(|| {
            PyGrafeoError::from(Error::Internal(format!(
                "required argument '{name}' passed the check without a value"
            )))
        })?;
        *slot = NodeId::new(id);
    }
    Ok(ids)
}
