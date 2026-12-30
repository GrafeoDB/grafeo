//! Upserts: create or update nodes and edges by a key property, and updates
//! of existing nodes by a key property.
//!
//! Each upsert writes with one `UNWIND $rows ... MERGE ... SET ...` statement
//! (an edge upsert looks up its endpoints first), so the rows are checked,
//! logged, reported to CDC and counted like any query. Rows
//! apply in order and see the writes of the rows before them: a key repeated
//! within one call behaves like repeated calls (the first creates, the next
//! update). An update finds its nodes in one map by key and sets them
//! through the writer, in one write (see [`GrafeoDB::update_nodes`]).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use grafeo_common::types::{NodeId, PropertyKey, ReadView, TemporalComparison, Value};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_core::execution::operators::value_utils::{equals, holds_vector};
use grafeo_core::execution::operators::{HashKey, OperatorError};
use grafeo_core::graph::GraphStore;

use super::Open;
use super::graph_handle::GraphHandle;
use super::{GrafeoDB, QueryResult};
use crate::query::planner::lpg::value_join::rows_beat_a_seek;
use crate::session::Session;
use crate::session::SessionInner;

/// At most this many skipped row indices are reported.
const MAX_SKIPPED_ROWS: usize = 1_000;

/// What an upsert did with its rows.
///
/// Read, not built, outside this crate: later releases may add fields.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct UpsertSummary {
    /// Rows that created a node or edge.
    pub created: usize,
    /// Rows that updated an existing node or edge.
    pub updated: usize,
    /// Rows that were not written: a row without its key, an edge row
    /// without a source or target field, and an edge row whose endpoint key
    /// matches no node or more than one node.
    pub skipped: usize,
    /// The indices of the skipped rows, in order (at most 1,000).
    pub skipped_rows: Vec<usize>,
}

/// How [`GrafeoDB::upsert_edges`] finds edges and their endpoints.
///
/// Start from [`EdgeUpsertOptions::new()`] (the defaults) and change options
/// with the `with_*` methods. Later releases may add options, so outside this
/// crate it cannot be built with a struct literal.
///
/// # Examples
///
/// ```
/// use grafeo_engine::database::EdgeUpsertOptions;
///
/// let options = EdgeUpsertOptions::new()
///     .with_endpoint_labels(["File"])
///     .with_src_field("from")
///     .with_dst_field("to")
///     .with_replace(true);
/// assert_eq!(options.key, "id");
/// ```
///
/// ```compile_fail,E0639
/// use grafeo_engine::database::EdgeUpsertOptions;
///
/// let options = EdgeUpsertOptions {
///     replace: true,
///     ..EdgeUpsertOptions::default()
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct EdgeUpsertOptions {
    /// The property that identifies an edge between two nodes (default `id`).
    pub key: String,
    /// The node property the endpoint fields hold (default `id`). A property
    /// index on it makes the lookups fast.
    pub endpoint_key: String,
    /// Labels an endpoint must have (default none: the key alone).
    pub endpoint_labels: Vec<String>,
    /// The row field with the source node's key (default `src`).
    pub src_field: String,
    /// The row field with the target node's key (default `dst`).
    pub dst_field: String,
    /// Whether an edge's properties become exactly the row's (default
    /// `false`: the row's properties are merged into the edge's).
    pub replace: bool,
}

impl Default for EdgeUpsertOptions {
    fn default() -> Self {
        Self {
            key: "id".to_string(),
            endpoint_key: "id".to_string(),
            endpoint_labels: Vec::new(),
            src_field: "src".to_string(),
            dst_field: "dst".to_string(),
            replace: false,
        }
    }
}

impl EdgeUpsertOptions {
    /// The default options: edges keyed by `id`, endpoints found by their
    /// `id` property from the `src` and `dst` fields, properties merged.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the property that identifies an edge between two nodes.
    #[must_use]
    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.key = key.into();
        self
    }

    /// Sets the node property the endpoint fields hold.
    #[must_use]
    pub fn with_endpoint_key(mut self, endpoint_key: impl Into<String>) -> Self {
        self.endpoint_key = endpoint_key.into();
        self
    }

    /// Sets the labels an endpoint must have.
    #[must_use]
    pub fn with_endpoint_labels(
        mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.endpoint_labels = labels.into_iter().map(Into::into).collect();
        self
    }

    /// Sets the row field with the source node's key.
    #[must_use]
    pub fn with_src_field(mut self, src_field: impl Into<String>) -> Self {
        self.src_field = src_field.into();
        self
    }

    /// Sets the row field with the target node's key.
    #[must_use]
    pub fn with_dst_field(mut self, dst_field: impl Into<String>) -> Self {
        self.dst_field = dst_field.into();
        self
    }

    /// Sets whether an edge's properties become exactly the row's (`true`)
    /// or the row's properties are merged into the edge's (`false`).
    #[must_use]
    pub fn with_replace(mut self, replace: bool) -> Self {
        self.replace = replace;
        self
    }
}

/// Creates or updates one node per row, matched by `key` and all of `labels`.
///
/// With `replace`, a node's properties become exactly the row's (key
/// included); without, the row's properties are merged into the node's and
/// none is removed. Labels are never removed.
fn upsert_nodes(
    run: impl FnOnce(&str, HashMap<String, Value>) -> Result<QueryResult>,
    labels: &[&str],
    key: &str,
    rows: Vec<HashMap<PropertyKey, Value>>,
    replace: bool,
) -> Result<UpsertSummary> {
    check_name("key", key)?;
    let label_pattern = labels
        .iter()
        .map(|label| check_name("label", label).map(|()| format!(":{}", quote(label))))
        .collect::<Result<String>>()?;
    let total = rows.len();
    let key_property = PropertyKey::new(key);
    let items = rows
        .into_iter()
        .enumerate()
        .filter(|(_, row)| row.get(&key_property).is_some_and(|value| !value.is_null()))
        .map(|(index, row)| item(index, [("row", map_value(row))]))
        .collect();
    let set = if replace { "=" } else { "+=" };
    let query = format!(
        "UNWIND $rows AS item \
         MERGE (n{label_pattern} {{{key}: item.row.{key}}}) \
         SET n {set} item.row \
         RETURN item.i",
        key = quote(key),
    );
    summarize(run, &query, items, total, |counters| counters.nodes_created)
}

/// Updates the nodes that have `key` and all of `labels`, one row at a time,
/// and creates none: the row's properties are merged into each node its key
/// matches, as `UNWIND $rows AS r MATCH (n:Labels {key: r.key}) SET n += r`
/// does. A row whose key matches no node, or without the key, is skipped.
///
/// One write through the session's writer, so it is checked, logged to the
/// WAL and reported to change data capture as that statement is: each row
/// is set on the nodes (at the write's view, so a transaction's own nodes
/// count) whose `key` its key equals, as `=` finds them equal (`5` and
/// `5.0` are), as the statement plans it (see [`KeyFinder`]). A row writes
/// its own key value only, so no row changes which nodes another row
/// matches, and finding them all first gives what the rows one by one
/// would.
fn update_nodes(
    session: &SessionInner,
    labels: &[&str],
    key: &str,
    rows: Vec<HashMap<PropertyKey, Value>>,
) -> Result<UpsertSummary> {
    check_name("key", key)?;
    for label in labels {
        check_name("label", label)?;
    }
    let total = rows.len();
    let key_property = PropertyKey::new(key);
    let labels: Vec<String> = labels.iter().map(|label| (*label).to_string()).collect();
    super::index::with_logged_warnings(|| {
        session.write(|writer| {
            let store = writer.store();
            let view = writer.view();
            let mut finder = KeyFinder::new(&**store, &labels, key, total);
            let mut written = BTreeSet::new();
            for (index, row) in rows.into_iter().enumerate() {
                let Some(value) = row.get(&key_property).filter(|value| !value.is_null()) else {
                    continue;
                };
                let matched = finder.find(&**store, view, &labels, key, value)?;
                if matched.is_empty() {
                    continue;
                }
                let assignments: Vec<(String, Value)> = row
                    .into_iter()
                    .map(|(name, value)| (name.as_str().to_string(), value))
                    .collect();
                for node in matched {
                    writer.set_node_properties(node, &assignments, false)?;
                }
                written.insert(index);
            }
            Ok(summary(total, &written, 0))
        })
    })
}

/// The nodes of each label of a list, by their value of a key property.
struct NodesByKey {
    /// By ascending id under each key.
    nodes: HashMap<HashKey, Vec<(NodeId, Value)>>,
    /// Whether a value is or holds a vector, a node's or one looked up: the keys then are
    /// [`for_equality_beside_vectors_in`](HashKey::for_equality_beside_vectors_in).
    beside_vectors: bool,
}

impl NodesByKey {
    /// `nodes`, by ascending id, by their values.
    fn of(nodes: Vec<(NodeId, Value)>) -> Self {
        let beside_vectors = nodes.iter().any(|(_, value)| holds_vector(value));
        Self::keyed(nodes, beside_vectors)
    }

    fn keyed(nodes: Vec<(NodeId, Value)>, beside_vectors: bool) -> Self {
        let mut keyed = Self {
            nodes: HashMap::new(),
            beside_vectors,
        };
        for (node, value) in nodes {
            if let Some(key) = keyed.key(&value) {
                keyed.nodes.entry(key).or_default().push((node, value));
            }
        }
        keyed
    }

    fn key(&self, value: &Value) -> Option<HashKey> {
        let comparison = TemporalComparison::default();
        if self.beside_vectors {
            HashKey::for_equality_beside_vectors_in(value, comparison)
        } else {
            HashKey::for_equality_in(value, comparison)
        }
    }

    /// The nodes `=` may find equal to `value`: every one it finds, and maybe others.
    fn get(&mut self, value: &Value) -> &[(NodeId, Value)] {
        if !self.beside_vectors && holds_vector(value) {
            let mut nodes: Vec<_> = self.nodes.drain().flat_map(|(_, nodes)| nodes).collect();
            nodes.sort_unstable_by_key(|(node, _)| *node);
            *self = Self::keyed(nodes, true);
        }
        self.key(value)
            .and_then(|key| self.nodes.get(&key))
            .map_or(&[], Vec::as_slice)
    }
}

/// How [`update_nodes`] finds the nodes a row's key matches, chosen as the
/// planner chooses for `UNWIND $rows AS r MATCH (n:Labels {key: r.key})`
/// (see [`rows_beat_a_seek`]): with a property index on the key and rows at
/// most a third of the first label's nodes, a lookup per row through the
/// index; otherwise one pass over the label's nodes into a map by key.
enum KeyFinder {
    /// A lookup through the key's index per row.
    Seek,
    /// The map, built on the first row that needs it.
    Map(Option<NodesByKey>),
}

/// `labels` as the store's lookups take them.
fn label_names(labels: &[String]) -> Vec<&str> {
    labels.iter().map(String::as_str).collect()
}

impl KeyFinder {
    fn new(store: &dyn GraphStore, labels: &[String], key: &str, rows: usize) -> Self {
        if !store.index_serves(&label_names(labels), key) {
            return Self::Map(None);
        }
        let nodes = match labels.first() {
            Some(label) => store.label_node_estimate(label),
            None => store.node_estimate(),
        };
        if rows_beat_a_seek(rows, nodes) {
            Self::Map(None)
        } else {
            Self::Seek
        }
    }

    /// The nodes `view` sees that have all of `labels` and whose `key`
    /// equals `value` under `=`, by ascending id.
    fn find(
        &mut self,
        store: &dyn GraphStore,
        view: ReadView,
        labels: &[String],
        key: &str,
        value: &Value,
    ) -> std::result::Result<Vec<NodeId>, OperatorError> {
        if matches!(self, Self::Seek) {
            if let Some(candidates) =
                store.find_indexed_maybe_equal(&label_names(labels), key, value, view)?
            {
                let mut matched = Vec::new();
                for node in candidates {
                    if has_labels(store, node, labels, view)?
                        && store
                            .node_property(node, key, view)?
                            .is_some_and(|stored| equal(&stored, value))
                    {
                        matched.push(node);
                    }
                }
                return Ok(matched);
            }
            // The index is gone: the map finds the same nodes.
            *self = Self::Map(None);
        }
        let Self::Map(map) = self else {
            unreachable!("a seek returned above");
        };
        let map = match map {
            Some(map) => map,
            None => map.insert(nodes_by_key(store, view, labels, key)?),
        };
        Ok(map
            .get(value)
            .iter()
            .filter(|(_, stored)| equal(stored, value))
            .map(|(node, _)| *node)
            .collect())
    }
}

/// The nodes `view` sees with all of `labels` (every node without labels),
/// by their value of `key` under `=`: one pass over the first label's nodes.
fn nodes_by_key(
    store: &dyn GraphStore,
    view: ReadView,
    labels: &[String],
    key: &str,
) -> std::result::Result<NodesByKey, OperatorError> {
    let candidates = match labels.first() {
        Some(first) => store.nodes_by_label(first, view)?,
        None => store.node_ids(view)?,
    };
    let mut nodes = Vec::new();
    for node in candidates {
        if !has_labels(store, node, labels.get(1..).unwrap_or(&[]), view)? {
            continue;
        }
        if let Some(value) = store.node_property(node, key, view)?
            && !value.is_null()
        {
            nodes.push((node, value));
        }
    }
    Ok(NodesByKey::of(nodes))
}

/// Whether `node` has every one of `labels` as `view` sees it.
fn has_labels(
    store: &dyn GraphStore,
    node: NodeId,
    labels: &[String],
    view: ReadView,
) -> std::result::Result<bool, OperatorError> {
    for label in labels {
        if !store.node_has_label(node, label, view)?.unwrap_or(false) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the query's `=` is True of the stored value and the row's key
/// (`5 = 5.0`; a string never equals a number, and a key that holds a null
/// equals nothing), with a local datetime read in UTC against a zoned one, as
/// GQL reads it by default and as [`NodesByKey`] files the keys: values it
/// finds equal share a key there.
fn equal(stored: &Value, value: &Value) -> bool {
    equals(stored, value, TemporalComparison::default()) == Some(true)
}

/// Creates or updates one edge per row between the nodes whose
/// `options.endpoint_key` is the row's source and target field, matched by
/// its type and `options.key`. Every other field of a row is an edge
/// property. A row is skipped when it lacks the key, the source field or the
/// target field, or when no node or more than one node has its endpoint
/// key; endpoints are never created.
fn upsert_edges(
    session: &SessionInner,
    edge_type: &str,
    rows: Vec<HashMap<PropertyKey, Value>>,
    options: &EdgeUpsertOptions,
) -> Result<UpsertSummary> {
    check_name("edge type", edge_type)?;
    for (what, name) in [
        ("key", &options.key),
        ("endpoint key", &options.endpoint_key),
        ("source field", &options.src_field),
        ("target field", &options.dst_field),
    ] {
        check_name(what, name)?;
    }
    let (key_field, src_field, dst_field) = (&options.key, &options.src_field, &options.dst_field);
    if key_field == src_field || key_field == dst_field || src_field == dst_field {
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "upsert: the key ({key_field}), source field ({src_field}) and target field \
                 ({dst_field}) must be different fields"
            ),
        )));
    }
    let endpoint_labels = options
        .endpoint_labels
        .iter()
        .map(|label| check_name("label", label).map(|()| format!(":{}", quote(label))))
        .collect::<Result<String>>()?;
    let total = rows.len();
    let (src, dst) = (
        PropertyKey::new(options.src_field.as_str()),
        PropertyKey::new(options.dst_field.as_str()),
    );
    let key = PropertyKey::new(options.key.as_str());
    let mut items: Vec<(usize, Value)> = rows
        .into_iter()
        .enumerate()
        .filter_map(|(index, mut row)| {
            let source = row.remove(&src).filter(|value| !value.is_null())?;
            let target = row.remove(&dst).filter(|value| !value.is_null())?;
            if row.get(&key).is_none_or(Value::is_null) {
                return None;
            }
            Some((
                index,
                item(
                    index,
                    [("src", source), ("dst", target), ("props", map_value(row))],
                ),
            ))
        })
        .collect();
    let set = if options.replace { "=" } else { "+=" };
    let query = format!(
        "UNWIND $rows AS item \
         MATCH (s{endpoint_labels} {{{endpoint_key}: item.src}}), \
               (d{endpoint_labels} {{{endpoint_key}: item.dst}}) \
         MERGE (s)-[r:{edge_type} {{{key}: item.props.{key}}}]->(d) \
         SET r {set} item.props \
         RETURN item.i, id(s), id(d)",
        endpoint_key = quote(&options.endpoint_key),
        edge_type = quote(edge_type),
        key = quote(&options.key),
    );

    // A row whose endpoint key more than one node has matches one pair of
    // endpoints per node and comes back once per pair (a row can also come
    // back once per edge of an existing pair, which is not ambiguous). Such
    // an attempt is undone and the call runs again without those rows, so
    // they write nothing; each attempt drops at least one row.
    let result = loop {
        if items.is_empty() {
            return Ok(summary(total, &BTreeSet::new(), 0));
        }
        let mut ambiguous = BTreeSet::new();
        let attempt = session.as_one_write(|| {
            let rows = items
                .iter()
                .map(|(_, item)| item.clone())
                .collect::<Vec<_>>();
            let result = session.execute_with_params(
                &query,
                HashMap::from([("rows".to_string(), Value::List(rows.into()))]),
            )?;
            ambiguous = rows_with_several_endpoint_pairs(&result);
            if ambiguous.is_empty() {
                Ok(result)
            } else {
                Err(Error::Internal("upsert: ambiguous endpoint keys".into()))
            }
        });
        match attempt {
            Ok(result) => break result,
            Err(_) if !ambiguous.is_empty() => {
                items.retain(|(index, _)| !ambiguous.contains(index));
            }
            Err(error) => return Err(error),
        }
    };
    Ok(count(&result, total, result.counters.edges_created))
}

/// The row indices the upsert statement returned, from its first column.
fn returned_rows(result: &QueryResult) -> impl Iterator<Item = usize> + '_ {
    result.rows().iter().filter_map(|row| match row.first() {
        Some(Value::Int64(index)) => usize::try_from(*index).ok(),
        _ => None,
    })
}

/// The row indices the edge upsert statement returned with more than one
/// pair of endpoints (its second and third columns).
fn rows_with_several_endpoint_pairs(result: &QueryResult) -> BTreeSet<usize> {
    let mut pairs: HashMap<usize, BTreeSet<(i64, i64)>> = HashMap::new();
    for row in result.rows() {
        if let (Some(Value::Int64(index)), Some(Value::Int64(source)), Some(Value::Int64(target))) =
            (row.first(), row.get(1), row.get(2))
            && let Ok(index) = usize::try_from(*index)
        {
            pairs.entry(index).or_default().insert((*source, *target));
        }
    }
    pairs
        .into_iter()
        .filter(|(_, endpoints)| endpoints.len() > 1)
        .map(|(index, _)| index)
        .collect()
}

/// Runs the upsert statement over `items` and counts what it did with the
/// `total` rows (see [`count`]).
fn summarize(
    run: impl FnOnce(&str, HashMap<String, Value>) -> Result<QueryResult>,
    query: &str,
    items: Vec<Value>,
    total: usize,
    created: impl Fn(&super::WriteCounters) -> u64,
) -> Result<UpsertSummary> {
    if items.is_empty() {
        return Ok(summary(total, &BTreeSet::new(), 0));
    }
    let result = run(
        query,
        HashMap::from([("rows".to_string(), Value::List(items.into()))]),
    )?;
    Ok(count(&result, total, created(&result.counters)))
}

/// What the upsert statement did with the `total` rows: the rows it returns
/// were written, `created` of them new.
fn count(result: &QueryResult, total: usize, created: u64) -> UpsertSummary {
    let written: BTreeSet<usize> = returned_rows(result).collect();
    summary(
        total,
        &written,
        usize::try_from(created).unwrap_or(usize::MAX),
    )
}

fn summary(total: usize, written: &BTreeSet<usize>, created: usize) -> UpsertSummary {
    let created = created.min(written.len());
    let skipped_rows: Vec<usize> = (0..total)
        .filter(|index| !written.contains(index))
        .collect();
    UpsertSummary {
        created,
        updated: written.len() - created,
        skipped: skipped_rows.len(),
        skipped_rows: skipped_rows.into_iter().take(MAX_SKIPPED_ROWS).collect(),
    }
}

/// One row of the statement's `$rows`: its index and its fields.
fn item<const N: usize>(index: usize, fields: [(&str, Value); N]) -> Value {
    let mut map = BTreeMap::new();
    map.insert(
        PropertyKey::new("i"),
        Value::Int64(i64::try_from(index).unwrap_or(i64::MAX)),
    );
    for (name, value) in fields {
        map.insert(PropertyKey::new(name), value);
    }
    Value::Map(map.into())
}

fn map_value(row: HashMap<PropertyKey, Value>) -> Value {
    Value::Map(row.into_iter().collect::<BTreeMap<_, _>>().into())
}

/// A name quoted as a GQL identifier.
fn quote(name: &str) -> String {
    format!("`{}`", name.replace('`', "``"))
}

fn check_name(what: &str, name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!("upsert: the {what} must not be empty"),
        )));
    }
    Ok(())
}

impl Open {
    pub(crate) fn upsert_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        replace: bool,
    ) -> Result<UpsertSummary> {
        upsert_nodes(
            |query, params| self.execute_with_params(query, params),
            labels,
            key,
            rows,
            replace,
        )
    }

    pub(crate) fn upsert_edges(
        &self,
        edge_type: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        options: &EdgeUpsertOptions,
    ) -> Result<UpsertSummary> {
        upsert_edges(&self.session_unlisted(), edge_type, rows, options)
    }

    pub(crate) fn update_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
    ) -> Result<UpsertSummary> {
        update_nodes(&self.session_unlisted(), labels, key, rows)
    }
}

impl GraphHandle<'_> {
    /// [`GrafeoDB::upsert_nodes`] in this graph.
    ///
    /// # Errors
    ///
    /// Returns an error if the graph no longer exists or a row breaks a
    /// constraint or the schema.
    pub fn upsert_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        replace: bool,
    ) -> Result<UpsertSummary> {
        upsert_nodes(
            |query, params| self.execute_with_params(query, params),
            labels,
            key,
            rows,
            replace,
        )
    }

    /// [`GrafeoDB::upsert_edges`] in this graph.
    ///
    /// # Errors
    ///
    /// Returns an error if the graph no longer exists or a row breaks the
    /// schema.
    pub fn upsert_edges(
        &self,
        edge_type: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        options: &EdgeUpsertOptions,
    ) -> Result<UpsertSummary> {
        self.with_one_call_session(|session| upsert_edges(session, edge_type, rows, options))
    }

    /// [`GrafeoDB::update_nodes`] in this graph.
    ///
    /// # Errors
    ///
    /// Returns an error if the graph no longer exists or a row breaks a
    /// constraint or the schema.
    pub fn update_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
    ) -> Result<UpsertSummary> {
        self.with_one_call_session(|session| update_nodes(session, labels, key, rows))
    }
}

impl SessionInner {
    pub(crate) fn upsert_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        replace: bool,
    ) -> Result<UpsertSummary> {
        upsert_nodes(
            |query, params| self.execute_with_params(query, params),
            labels,
            key,
            rows,
            replace,
        )
    }

    pub(crate) fn upsert_edges(
        &self,
        edge_type: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        options: &EdgeUpsertOptions,
    ) -> Result<UpsertSummary> {
        upsert_edges(self, edge_type, rows, options)
    }

    pub(crate) fn update_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
    ) -> Result<UpsertSummary> {
        update_nodes(self, labels, key, rows)
    }
}

// The database's public methods: each reaches the open state for its call (#712).
impl GrafeoDB {
    /// Creates or updates one node per row in the current graph, matched by
    /// `key` and all of `labels`, in one statement.
    ///
    /// With `replace`, a node's properties become exactly the row's (key
    /// included); without, the row's properties are merged into the node's
    /// and none is removed. Labels are never removed. Rows apply in order: a
    /// key repeated within one call creates one node, which the later rows
    /// update. A row without the key is skipped.
    ///
    /// # Errors
    ///
    /// Returns an error if a row breaks a constraint or the schema; nothing
    /// of the call is written then.
    pub fn upsert_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        replace: bool,
    ) -> Result<UpsertSummary> {
        self.live()?.upsert_nodes(labels, key, rows, replace)
    }

    /// Creates or updates one edge of `edge_type` per row in the current
    /// graph, between the nodes the row's source and target fields name, in
    /// one statement (see [`EdgeUpsertOptions`]).
    ///
    /// A row is skipped when it lacks the edge key, the source field or the
    /// target field, or when no node or more than one node has its endpoint
    /// key; endpoints are never created. Rows
    /// apply in order: a key repeated within one call creates one edge, which
    /// the later rows update.
    ///
    /// # Errors
    ///
    /// Returns an error if a row breaks the schema, nothing of the call is
    /// written then, or if the edge key, source field and target field are
    /// not three different fields.
    pub fn upsert_edges(
        &self,
        edge_type: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        options: &EdgeUpsertOptions,
    ) -> Result<UpsertSummary> {
        self.live()?.upsert_edges(edge_type, rows, options)
    }

    /// Updates the existing nodes in the current graph that have `key` and
    /// all of `labels`, one row at a time, and creates none.
    ///
    /// A row's properties are merged into each node its key matches (the
    /// others stay), as `UNWIND $rows AS r MATCH (n:Labels {key: r.key}) SET
    /// n += r` does: a null value removes the property, and a key that
    /// several nodes have updates all of them. A row whose key matches no
    /// such node, or without the key, is skipped. The call is one write,
    /// logged and reported to change data capture as that statement is.
    ///
    /// Without a property index on `key`, it reads the nodes of the first
    /// label once, so it takes time linear in the rows and those nodes. With
    /// one, rows up to a third of those nodes look their nodes up through
    /// the index instead, as the statement does.
    ///
    /// The summary counts the updated and the skipped rows; `created` is 0.
    ///
    /// # Errors
    ///
    /// Returns an error if a row breaks a constraint or the schema; nothing
    /// of the call is written then.
    pub fn update_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
    ) -> Result<UpsertSummary> {
        self.live()?.update_nodes(labels, key, rows)
    }
}

// The session's public methods: each reaches the session's slot for its call (#712).
impl Session {
    /// [`GrafeoDB::upsert_nodes`] in the session's graph, inside its
    /// transaction when one is open.
    ///
    /// # Errors
    ///
    /// Returns an error if a row breaks a constraint or the schema.
    pub fn upsert_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        replace: bool,
    ) -> Result<UpsertSummary> {
        self.inner()?.upsert_nodes(labels, key, rows, replace)
    }

    /// [`GrafeoDB::upsert_edges`] in the session's graph, inside its
    /// transaction when one is open.
    ///
    /// # Errors
    ///
    /// Returns an error if a row breaks the schema.
    pub fn upsert_edges(
        &self,
        edge_type: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
        options: &EdgeUpsertOptions,
    ) -> Result<UpsertSummary> {
        self.inner()?.upsert_edges(edge_type, rows, options)
    }

    /// [`GrafeoDB::update_nodes`] in the session's graph, inside its
    /// transaction when one is open.
    ///
    /// # Errors
    ///
    /// Returns an error if a row breaks a constraint or the schema.
    pub fn update_nodes(
        &self,
        labels: &[&str],
        key: &str,
        rows: Vec<HashMap<PropertyKey, Value>>,
    ) -> Result<UpsertSummary> {
        self.inner()?.update_nodes(labels, key, rows)
    }
}
