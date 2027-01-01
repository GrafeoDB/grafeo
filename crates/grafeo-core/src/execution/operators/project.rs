//! Project operator for selecting and transforming columns.

use super::filter::{ExpressionPredicate, FilterExpression, SessionContext};
use super::{Operator, OperatorError, OperatorResult};
use crate::execution::pipeline::{ChunkSizeHint, PushOperator, Sink};
use crate::execution::{DataChunk, ValueVector};
use crate::graph::GraphStore;
use crate::graph::lpg::{Edge, Node};
use grafeo_common::types::{EdgeId, LogicalType, NodeId, PropertyKey, ReadView, Value};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;

/// A projection expression.
#[non_exhaustive]
pub enum ProjectExpr {
    /// Reference to an input column.
    Column(usize),
    /// A constant value.
    Constant(Value),
    /// Property access on a node/edge column.
    PropertyAccess {
        /// The column containing the node or edge ID.
        column: usize,
        /// The property name to access.
        property: String,
    },
    /// Edge type accessor (for type(r) function).
    EdgeType {
        /// The column containing the edge ID.
        column: usize,
    },
    /// Full expression evaluation (for CASE WHEN, etc.).
    Expression {
        /// The filter expression to evaluate.
        expr: FilterExpression,
        /// Variable name to column index mapping.
        variable_columns: HashMap<String, usize>,
    },
    /// Resolve a node ID column to a full node map with metadata and properties.
    NodeResolve {
        /// The column containing the node ID.
        column: usize,
    },
    /// Resolve an edge ID column to a full edge map with metadata and properties.
    EdgeResolve {
        /// The column containing the edge ID.
        column: usize,
    },
    /// Evaluates an expression whose value is a node, an edge, a list of them
    /// (as ids, like `relationships(p)` and the variable of a variable-length
    /// edge pattern) or a value that holds them (a map, a list literal, a
    /// path), and returns node and edge maps in their place, as
    /// [`NodeResolve`](Self::NodeResolve) and [`EdgeResolve`](Self::EdgeResolve)
    /// do for a column.
    Entities {
        /// The expression to evaluate.
        expr: FilterExpression,
        /// Variable name to column index mapping.
        variable_columns: HashMap<String, usize>,
        /// What the value holds.
        kind: EntityValue,
    },
    /// Returns the first non-null value from two columns (used for RIGHT/FULL join dedup).
    Coalesce {
        /// Primary column index.
        first: usize,
        /// Fallback column index.
        second: usize,
    },
}

/// What a [`ProjectExpr::Entities`] value holds: where in it nodes and edges
/// sit, as ids.
///
/// A list, a map or a path holds a node or an edge as its id, so what the
/// value holds is known from the query, not from the value: the planner
/// tracks it per column, and a column's type says it to the operators that
/// read the column (`LogicalType::Node`, `LogicalType::List(Node)`, a
/// `LogicalType::Struct` for a map, see [`EntityValue::of_type`]).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum EntityValue {
    /// One node id.
    Node,
    /// One edge id.
    Edge,
    /// A list of node ids.
    Nodes,
    /// A list of edge ids.
    Edges,
    /// A value that holds nodes or edges deeper inside, where its type says:
    /// a path (`LogicalType::Path`: node ids, then edge ids), a map
    /// (`LogicalType::Struct`, by key), a list with one type per item
    /// (`LogicalType::Tuple`, a list literal such as `[n, 1]`) or a list of
    /// such values (`LogicalType::List`). Made by [`EntityValue::of_type`].
    Nested(LogicalType),
}

impl EntityValue {
    /// What a value of type `value_type` holds, or `None` when it holds no
    /// node or edge.
    #[must_use]
    pub fn of_type(value_type: &LogicalType) -> Option<Self> {
        match value_type {
            LogicalType::Node => Some(Self::Node),
            LogicalType::Edge => Some(Self::Edge),
            LogicalType::List(item) if **item == LogicalType::Node => Some(Self::Nodes),
            LogicalType::List(item) if **item == LogicalType::Edge => Some(Self::Edges),
            other if holds_entities(other) => Some(Self::Nested(other.clone())),
            _ => None,
        }
    }

    /// The type of a column that holds this.
    #[must_use]
    pub fn logical_type(&self) -> LogicalType {
        match self {
            Self::Node => LogicalType::Node,
            Self::Edge => LogicalType::Edge,
            Self::Nodes => LogicalType::List(Box::new(LogicalType::Node)),
            Self::Edges => LogicalType::List(Box::new(LogicalType::Edge)),
            Self::Nested(value_type) => value_type.clone(),
        }
    }

    /// What one item of a list that holds this holds (`head`, `last`, `[i]`
    /// with an unknown `i`, UNWIND): the items' common kind, `None` when the
    /// items of a list literal differ or hold no node or edge.
    #[must_use]
    pub fn item(&self) -> Option<Self> {
        Self::of_type(&item_type(&self.logical_type()))
    }

    /// What item `index` of a list that holds this holds (a negative index
    /// counts from the end).
    #[must_use]
    pub fn item_at(&self, index: i64) -> Option<Self> {
        Self::of_type(&item_type_at(&self.logical_type(), index))
    }

    /// What the value under `key` of a map that holds this holds.
    #[must_use]
    pub fn field(&self, key: &str) -> Option<Self> {
        Self::of_type(&field_type(&self.logical_type(), key))
    }

    /// What the items `start..end` of a list that holds this hold (a slice,
    /// `tail`; a bound `None` is the start or the end, a negative one counts
    /// from the end, as `slice_range` reads them): a list holds the same, a list
    /// literal what its items in that range hold. `None` for a value that is
    /// not a list.
    #[must_use]
    pub fn slice(&self, start: Option<i64>, end: Option<i64>) -> Option<Self> {
        Self::of_type(&slice_type(self.logical_type(), start, end))
    }

    /// What a list that holds this holds with its items in reverse order
    /// (`reverse`). `None` for a value that is not a list.
    #[must_use]
    pub fn reversed(&self) -> Option<Self> {
        Self::of_type(&reversed_type(self.logical_type()))
    }

    /// What a list of values that hold this holds (`collect`).
    #[must_use]
    pub fn list(&self) -> Self {
        match self {
            Self::Node => Self::Nodes,
            Self::Edge => Self::Edges,
            other => Self::Nested(LogicalType::List(Box::new(other.logical_type()))),
        }
    }

    /// What a list literal holds whose items hold `items` (`None` for a
    /// plain value), or `None` when no item holds a node or edge.
    #[must_use]
    pub fn list_of(items: &[Option<Self>]) -> Option<Self> {
        Self::of_type(&list_type(items.iter().map(Self::type_of).collect()))
    }

    /// What a map literal holds whose keys hold `fields` (`None` for a plain
    /// value), or `None` when no key holds a node or edge.
    #[must_use]
    pub fn map_of(fields: &[(String, Option<Self>)]) -> Option<Self> {
        Self::of_type(&struct_type(
            fields
                .iter()
                .map(|(key, kind)| (key.clone(), Self::type_of(kind)))
                .collect(),
        ))
    }

    /// The type of a value that holds `kind`: `Any` for a plain value.
    fn type_of(kind: &Option<Self>) -> LogicalType {
        kind.as_ref().map_or(LogicalType::Any, Self::logical_type)
    }
}

/// Whether a value of type `value_type` holds a node or an edge: a node, an
/// edge or a path, or a list, map or struct with one inside.
pub(crate) fn holds_entities(value_type: &LogicalType) -> bool {
    match value_type {
        LogicalType::Node | LogicalType::Edge | LogicalType::Path => true,
        LogicalType::List(item) => holds_entities(item),
        LogicalType::Map { value, .. } => holds_entities(value),
        LogicalType::Tuple(items) => items.iter().any(holds_entities),
        LogicalType::Struct(fields) => fields.iter().any(|(_, field)| holds_entities(field)),
        _ => false,
    }
}

/// The type of one item of a list of type `list`, whatever its position:
/// the item type of a list, the type all items of a tuple share, `Any`
/// otherwise.
pub(crate) fn item_type(list: &LogicalType) -> LogicalType {
    match list {
        LogicalType::List(item) => (**item).clone(),
        LogicalType::Tuple(items) => match items.split_first() {
            Some((first, rest)) if rest.iter().all(|item| item == first) => first.clone(),
            _ => LogicalType::Any,
        },
        _ => LogicalType::Any,
    }
}

/// The type of item `index` of a list of type `list` (a negative index
/// counts from the end).
pub(crate) fn item_type_at(list: &LogicalType, index: i64) -> LogicalType {
    match list {
        LogicalType::Tuple(items) => {
            let position = if index < 0 {
                i64::try_from(items.len())
                    .ok()
                    .and_then(|len| usize::try_from(len + index).ok())
            } else {
                usize::try_from(index).ok()
            };
            position
                .and_then(|position| items.get(position))
                .cloned()
                .unwrap_or(LogicalType::Any)
        }
        other => item_type(other),
    }
}

/// The positions the slice `[start..end]` of a list or string of `len` items
/// takes, as openCypher and GQL read its bounds: a negative bound counts from
/// the end (`-2` is `len - 2`), a missing one is the start or the end, each
/// is clamped to `0..=len`, and a start at or past the end gives no items.
pub(crate) fn slice_range(
    len: usize,
    start: Option<i64>,
    end: Option<i64>,
) -> std::ops::Range<usize> {
    let position = |bound: i64| match usize::try_from(bound) {
        Ok(from_start) => from_start.min(len),
        Err(_) => usize::try_from(bound.unsigned_abs()).map_or(0, |back| len.saturating_sub(back)),
    };
    let start = start.map_or(0, position);
    let end = end.map_or(len, position);
    start..end.max(start)
}

/// The type of the items `start..end` of a list of type `list` (a slice,
/// `tail`; `end` `None` is the end): a list keeps its type, a tuple keeps
/// the types of the items in that range. `Any` for a type that is not a
/// list.
pub(crate) fn slice_type(list: LogicalType, start: Option<i64>, end: Option<i64>) -> LogicalType {
    match list {
        LogicalType::Tuple(items) => {
            let range = slice_range(items.len(), start, end);
            list_type(items[range].to_vec())
        }
        list @ LogicalType::List(_) => list,
        _ => LogicalType::Any,
    }
}

/// The type of a list of type `list` with its items in reverse order
/// (`reverse`). `Any` for a type that is not a list.
pub(crate) fn reversed_type(list: LogicalType) -> LogicalType {
    match list {
        LogicalType::Tuple(mut items) => {
            items.reverse();
            LogicalType::Tuple(items)
        }
        list @ LogicalType::List(_) => list,
        _ => LogicalType::Any,
    }
}

/// The type of the value under `key` of a map of type `map`.
pub(crate) fn field_type(map: &LogicalType, key: &str) -> LogicalType {
    match map {
        LogicalType::Struct(fields) => fields
            .iter()
            .find(|(name, _)| name == key)
            .map_or(LogicalType::Any, |(_, field)| field.clone()),
        LogicalType::Map { value, .. } => (**value).clone(),
        _ => LogicalType::Any,
    }
}

/// The type of a list literal whose items have the types `items`: a list of
/// their type when they agree, a tuple when they differ, `Any` when none
/// holds a node or edge.
pub(crate) fn list_type(items: Vec<LogicalType>) -> LogicalType {
    if !items.iter().any(holds_entities) {
        return LogicalType::Any;
    }
    match items.split_first() {
        Some((first, rest)) if rest.iter().all(|item| item == first) => {
            LogicalType::List(Box::new(first.clone()))
        }
        _ => LogicalType::Tuple(
            items
                .into_iter()
                .map(|item| {
                    if holds_entities(&item) {
                        item
                    } else {
                        LogicalType::Any
                    }
                })
                .collect(),
        ),
    }
}

/// The type of a map literal whose keys have the types `fields`: a struct
/// of them, `Any` when none holds a node or edge.
pub(crate) fn struct_type(fields: Vec<(String, LogicalType)>) -> LogicalType {
    if !fields.iter().any(|(_, field)| holds_entities(field)) {
        return LogicalType::Any;
    }
    LogicalType::Struct(
        fields
            .into_iter()
            .map(|(key, field)| {
                if holds_entities(&field) {
                    (key, field)
                } else {
                    (key, LogicalType::Any)
                }
            })
            .collect(),
    )
}

/// A chunk of at most this many rows, as one inside a subquery often is, has its columns copied:
/// that costs less than giving back their room (see [`DataChunk::fitted`]). Not 2, as instruction
/// counts alone say: where the sizes change from chunk to chunk, it costs wrong branches up to 6.
const FEW_ROWS: usize = 6;

/// A project operator that selects and transforms columns.
pub struct ProjectOperator {
    /// Child operator to read from.
    child: Box<dyn Operator>,
    /// Projection expressions.
    projections: Vec<ProjectExpr>,
    /// Output column types.
    output_types: Vec<LogicalType>,
    /// Optional store for property access, with the view its reads answer
    /// at.
    store: Option<(Arc<dyn GraphStore>, ReadView)>,
    /// Session context for introspection functions in expression evaluation.
    session_context: SessionContext,
    /// Output chunks still to give: the runs after the first of an input
    /// chunk whose references change type (see
    /// [`resolving_references`](Self::resolving_references)).
    pending: VecDeque<DataChunk>,
    /// Whether node and edge references in the output become records (see
    /// [`resolving_references`](Self::resolving_references)).
    resolves_references: bool,
    /// Whether it is the last part of the sort below it (see
    /// [`finishing_a_sort`](Self::finishing_a_sort)).
    finishes_sort: bool,
}

impl ProjectOperator {
    /// Creates a new project operator.
    ///
    /// # Panics
    ///
    /// Panics if `projections` and `output_types` have different lengths.
    pub fn new(
        child: Box<dyn Operator>,
        projections: Vec<ProjectExpr>,
        output_types: Vec<LogicalType>,
    ) -> Self {
        assert_eq!(projections.len(), output_types.len());
        let output_types = record_types(&projections, output_types);
        Self {
            child,
            projections,
            output_types,
            store: None,
            session_context: SessionContext::default(),
            pending: VecDeque::new(),
            resolves_references: false,
            finishes_sort: false,
        }
    }

    /// Creates a project operator whose property lookups read `store` at
    /// `view`.
    ///
    /// # Panics
    ///
    /// Panics if `projections` and `output_types` have different lengths.
    pub fn with_store(
        child: Box<dyn Operator>,
        projections: Vec<ProjectExpr>,
        output_types: Vec<LogicalType>,
        store: Arc<dyn GraphStore>,
        view: ReadView,
    ) -> Self {
        assert_eq!(projections.len(), output_types.len());
        let output_types = record_types(&projections, output_types);
        Self {
            child,
            projections,
            output_types,
            store: Some((store, view)),
            session_context: SessionContext::default(),
            pending: VecDeque::new(),
            resolves_references: false,
            finishes_sort: false,
        }
    }

    /// The store and the view its lookups read at, required by `what`.
    fn reader(&self, what: &str) -> Result<(&Arc<dyn GraphStore>, ReadView), OperatorError> {
        self.store
            .as_ref()
            .map(|(store, view)| (store, *view))
            .ok_or_else(|| OperatorError::Internal(format!("Store required for {what}")))
    }

    /// Sets the session context for introspection functions.
    pub fn with_session_context(mut self, context: SessionContext) -> Self {
        self.session_context = context;
        self
    }

    /// Gives every node and edge reference in a column of any value (an item
    /// of a list whose items differ in kind, see [`Value::NodeRef`]) as its
    /// node or edge record, at any depth, and types each row by what it holds,
    /// starting a chunk where that type changes: for a RETURN, which no
    /// reference leaves.
    #[must_use]
    pub fn resolving_references(mut self) -> Self {
        self.resolves_references = true;
        self
    }

    /// Makes it the last part of the sort it reads: a RETURN's records, made
    /// of the sorted rows. Both run as one operator, which spills as the sort
    /// alone does (see [`SortedProjectPushOperator`]), and PROFILE shows them
    /// as that sort.
    #[must_use]
    pub fn finishing_a_sort(mut self) -> Self {
        self.finishes_sort = true;
        self
    }

    /// Whether it is the last part of the sort it reads.
    pub(crate) fn finishes_a_sort(&self) -> bool {
        self.finishes_sort
    }

    /// The name of its input.
    #[cfg(feature = "spill")]
    pub(crate) fn child_name(&self) -> &'static str {
        self.child.name()
    }

    /// Its input, with `child` in its place.
    pub(crate) fn replace_child(&mut self, child: Box<dyn Operator>) -> Box<dyn Operator> {
        std::mem::replace(&mut self.child, child)
    }

    /// The columns of `output` that still hold nodes or edges, as ids or
    /// references at any depth, resolved, with each row's type: all but
    /// those whose projection made the records.
    fn resolve_references(
        &self,
        output: &DataChunk,
    ) -> Result<Vec<(usize, Vec<Value>, Vec<LogicalType>)>, OperatorError> {
        let mut per_row = Vec::new();
        for (index, column) in output.columns().iter().enumerate() {
            if matches!(column.data_type(), LogicalType::Records(_)) || !column.holds_reference() {
                continue;
            }
            let (store, view) = self.reader("reference resolution")?;
            let mut values = Vec::with_capacity(column.len());
            let mut types = Vec::with_capacity(column.len());
            for row in 0..column.len() {
                let value = column.kept_value(row).unwrap_or(Value::Null);
                let shape = reference_shape(&value);
                values.push(resolve_entities(store.as_ref(), view, &value, &shape)?);
                types.push(shape);
            }
            per_row.push((index, values, types));
        }
        Ok(per_row)
    }

    /// Decomposes this operator into its child and projections for push-based conversion.
    pub fn into_parts(self) -> (Box<dyn Operator>, Vec<ProjectExpr>, Vec<LogicalType>) {
        (self.child, self.projections, self.output_types)
    }

    /// Creates a project operator that selects specific columns.
    pub fn select_columns(
        child: Box<dyn Operator>,
        columns: Vec<usize>,
        types: Vec<LogicalType>,
    ) -> Self {
        let projections = columns.into_iter().map(ProjectExpr::Column).collect();
        Self::new(child, projections, types)
    }

    /// The projections of `input`: the first chunk of its output. The others
    /// go to `pending`.
    fn project(&mut self, mut input: DataChunk) -> OperatorResult {
        // Create output chunk
        let mut output = DataChunk::with_capacity(&self.output_types, input.row_count());
        // The columns to pass on as they are, by output and input index: taken
        // out of the input once every other projection has read it.
        let mut passed_on: Vec<(usize, usize)> = Vec::new();

        // Evaluate each projection
        for (i, proj) in self.projections.iter().enumerate() {
            match proj {
                ProjectExpr::Column(col_idx) => {
                    // Copy column from input to output
                    let input_col = input.column(*col_idx).ok_or_else(|| {
                        OperatorError::ColumnNotFound(format!("Column {col_idx}"))
                    })?;

                    // The last copy of a column that keeps its rows and type
                    let later = &self.projections[i + 1..];
                    if input.row_count() > FEW_ROWS
                        && !(later.iter())
                            .any(|p| matches!(p, ProjectExpr::Column(c) if c == col_idx))
                        && input.selection().is_none()
                        && input_col.len() == input.row_count()
                        && (self.output_types[i] == LogicalType::Any
                            || self.output_types[i] == *input_col.data_type())
                    {
                        passed_on.push((i, *col_idx));
                        continue;
                    }

                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    // A copy the planner declared `Any` keeps the input's
                    // type: node and edge IDs stay nodes and edges (in an
                    // `Any` column an ID reads the properties of whichever
                    // entity has it), and every value is copied as it is.
                    if self.output_types[i] == LogicalType::Any {
                        *output_col = ValueVector::with_capacity(
                            input_col.data_type().clone(),
                            input.row_count(),
                        );
                    }

                    // Copy selected rows
                    for row in input.selected_indices() {
                        if let Some(value) = input_col.get_value(row) {
                            output_col.push_value(value);
                        }
                    }
                }
                ProjectExpr::Constant(value) => {
                    // Push constant for each row
                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");
                    for _ in input.selected_indices() {
                        output_col.push_value(value.clone());
                    }
                }
                ProjectExpr::PropertyAccess { column, property } => {
                    // Access property from node/edge in the specified column
                    let input_col = input
                        .column(*column)
                        .ok_or_else(|| OperatorError::ColumnNotFound(format!("Column {column}")))?;

                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    let (store, view) = self.reader("property access")?;
                    let prop_key = PropertyKey::new(property);

                    // A column of nodes holds nothing else: the chunk's
                    // values are read in one batch (one store read, the
                    // key looked up once), a null for a null row and for
                    // a node without the property.
                    if *input_col.data_type() == LogicalType::Node {
                        let rows: Vec<usize> = input.selected_indices().collect();
                        let nodes: Vec<NodeId> = rows
                            .iter()
                            .filter_map(|&row| input_col.get_node_id(row))
                            .collect();
                        let mut values = store
                            .node_property_batch(&nodes, &prop_key, view)?
                            .into_iter();
                        for row in rows {
                            let value = if input_col.get_node_id(row).is_some() {
                                values.next().flatten()
                            } else {
                                None
                            };
                            output_col.push_value(value.unwrap_or(Value::Null));
                        }
                        continue;
                    }
                    if *input_col.data_type() == LogicalType::Edge {
                        let rows: Vec<usize> = input.selected_indices().collect();
                        let edges: Vec<grafeo_common::types::EdgeId> = rows
                            .iter()
                            .filter_map(|&row| input_col.get_edge_id(row))
                            .collect();
                        let mut values = store
                            .edge_property_batch(&edges, &prop_key, view)?
                            .into_iter();
                        for row in rows {
                            let value = if input_col.get_edge_id(row).is_some() {
                                values.next().flatten()
                            } else {
                                None
                            };
                            output_col.push_value(value.unwrap_or(Value::Null));
                        }
                        continue;
                    }

                    // Extract property for each row.
                    // For typed columns (VectorData::NodeId / EdgeId) there is
                    // no ambiguity. For Generic/Any columns (e.g. after a hash
                    // join), both get_node_id and get_edge_id can succeed on the
                    // same Int64 value, so we verify against the store to resolve
                    // the entity type.
                    for row in input.selected_indices() {
                        // One value of the entity, read without building it.
                        let value = if let Some(node_id) = input_col.get_node_id(row) {
                            if let Some(prop) = store.node_property(node_id, property, view)? {
                                prop
                            } else if let Some(edge_id) = input_col.get_edge_id(row) {
                                // Node lookup failed: the ID may belong to an
                                // edge (common with Generic columns after joins).
                                store
                                    .edge_property(edge_id, property, view)?
                                    .unwrap_or(Value::Null)
                            } else {
                                Value::Null
                            }
                        } else if let Some(edge_id) = input_col.get_edge_id(row) {
                            store
                                .edge_property(edge_id, property, view)?
                                .unwrap_or(Value::Null)
                        } else {
                            match input_col.get_value(row) {
                                Some(Value::Map(map)) => {
                                    map.get(&prop_key).cloned().unwrap_or(Value::Null)
                                }
                                // A component of a temporal value or a point
                                // (`d.month`, `p.x`)
                                Some(value) => value.component(property).unwrap_or(Value::Null),
                                None => Value::Null,
                            }
                        };
                        output_col.push_value(value);
                    }
                }
                ProjectExpr::EdgeType { column } => {
                    // Get edge type string from an edge column
                    let input_col = input
                        .column(*column)
                        .ok_or_else(|| OperatorError::ColumnNotFound(format!("Column {column}")))?;

                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    let (store, view) = self.reader("edge type access")?;

                    for row in input.selected_indices() {
                        let value = if let Some(edge_id) = input_col.get_edge_id(row) {
                            store
                                .edge_type(edge_id, view)?
                                .map_or(Value::Null, Value::String)
                        } else {
                            Value::Null
                        };
                        output_col.push_value(value);
                    }
                }
                ProjectExpr::Expression {
                    expr,
                    variable_columns,
                } => {
                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    let (store, view) = self.reader("expression evaluation")?;

                    // Use the ExpressionPredicate for expression evaluation
                    let evaluator = ExpressionPredicate::new(
                        expr.clone(),
                        variable_columns.clone(),
                        Arc::clone(store),
                        view,
                    )
                    .with_session_context(self.session_context.clone());

                    // A node or edge column holds ids: it takes a node or edge
                    // map (the items of `nodes(p)`) by its id, and anything
                    // that names no entity as null, never as entity 0.
                    let entities = matches!(
                        output_col.data_type(),
                        LogicalType::Node | LogicalType::Edge
                    );
                    for row in input.selected_indices() {
                        let value = evaluator.eval_at(&input, row)?.unwrap_or(Value::Null);
                        let value = if entities { entity_id(value) } else { value };
                        output_col.push_value(value);
                    }
                }
                ProjectExpr::NodeResolve { column } | ProjectExpr::EdgeResolve { column } => {
                    let input_col = input
                        .column(*column)
                        .ok_or_else(|| OperatorError::ColumnNotFound(format!("Column {column}")))?;

                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    let (store, view) = self.reader("entity resolution")?;

                    // The planner says by name whether the column holds nodes
                    // or edges; a column typed by its rows says it per chunk,
                    // which wins: the branches of a set operation may bind one
                    // name to nodes in one branch and to edges in another.
                    let edges = match input_col.data_type() {
                        LogicalType::Edge => true,
                        LogicalType::Node => false,
                        _ => matches!(proj, ProjectExpr::EdgeResolve { .. }),
                    };
                    // The column's type says which records this chunk holds.
                    let kind = if edges {
                        LogicalType::Edge
                    } else {
                        LogicalType::Node
                    };
                    *output_col = ValueVector::with_capacity(
                        LogicalType::Records(Box::new(kind)),
                        input.row_count(),
                    );
                    for row in input.selected_indices() {
                        let value = if edges {
                            match input_col.get_edge_id(row) {
                                Some(edge_id) => store
                                    .edge(edge_id, view)?
                                    .map_or(Value::Null, |e| edge_to_map(&e)),
                                None => Value::Null,
                            }
                        } else {
                            match input_col.get_node_id(row) {
                                Some(node_id) => store
                                    .node(node_id, view)?
                                    .map_or(Value::Null, |n| node_to_map(&n)),
                                None => Value::Null,
                            }
                        };
                        output_col.push_value(value);
                    }
                }
                ProjectExpr::Entities {
                    expr,
                    variable_columns,
                    kind,
                } => {
                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    let (store, view) = self.reader("expression evaluation")?;

                    let evaluator = ExpressionPredicate::new(
                        expr.clone(),
                        variable_columns.clone(),
                        Arc::clone(store),
                        view,
                    )
                    .with_session_context(self.session_context.clone());

                    let shape = kind.logical_type();
                    for row in input.selected_indices() {
                        let value = evaluator.eval_at(&input, row)?.unwrap_or(Value::Null);
                        output_col.push_value(resolve_entities(
                            store.as_ref(),
                            view,
                            &value,
                            &shape,
                        )?);
                    }
                }
                ProjectExpr::Coalesce { first, second } => {
                    let first_col = input
                        .column(*first)
                        .ok_or_else(|| OperatorError::ColumnNotFound(format!("Column {first}")))?;
                    let second_col = input
                        .column(*second)
                        .ok_or_else(|| OperatorError::ColumnNotFound(format!("Column {second}")))?;

                    let output_col = output
                        .column_mut(i)
                        .expect("column exists: index matches projection schema");

                    for row in input.selected_indices() {
                        let value = match first_col.get_value(row) {
                            Some(Value::Null) | None => {
                                second_col.kept_value(row).unwrap_or(Value::Null)
                            }
                            Some(_) => first_col.kept_value(row).unwrap_or(Value::Null),
                        };
                        output_col.push_value(value);
                    }
                }
            }
        }

        for &(i, col_idx) in &passed_on {
            let output_col = output
                .column_mut(i)
                .expect("column exists: index matches projection schema");
            let input_col = input
                .column_mut(col_idx)
                .expect("column exists: it was found above");
            std::mem::swap(output_col, input_col);
        }

        output.set_count(input.row_count());
        // A column passed on has the room its producer gave it, which may be
        // for many more rows, and what keeps the chunk counts its rows only.
        if !passed_on.is_empty() {
            output = output.fitted();
        }
        let per_row = if self.resolves_references {
            self.resolve_references(&output)?
        } else {
            Vec::new()
        };
        // An empty chunk stays one chunk: no chunk would end the stream.
        if per_row.is_empty() || input.row_count() == 0 {
            return Ok(Some(output));
        }
        let mut runs = split_per_row(output, per_row, input.row_count()).into_iter();
        let first = runs.next();
        self.pending.extend(runs);
        Ok(first)
    }
}

impl Operator for ProjectOperator {
    fn next(&mut self) -> OperatorResult {
        if let Some(chunk) = self.pending.pop_front() {
            return Ok(Some(chunk));
        }
        // Get next chunk from child
        let Some(input) = self.child.next()? else {
            return Ok(None);
        };
        self.project(input)
    }

    fn reset(&mut self) {
        self.pending.clear();
        self.child.reset();
    }

    fn name(&self) -> &'static str {
        "Project"
    }

    fn profile_name(&self) -> &'static str {
        if self.finishes_sort {
            self.child.name()
        } else {
            self.name()
        }
    }

    fn profile_note(&self) -> Option<String> {
        self.finishes_sort
            .then(|| self.child.profile_note())
            .flatten()
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// A push sort and the projection that
/// [finishes](ProjectOperator::finishing_a_sort) it, as one operator.
pub struct SortedProjectPushOperator {
    sort: Box<dyn PushOperator>,
    project: ProjectOperator,
}

impl SortedProjectPushOperator {
    /// `project`, whose child it no longer reads, over what `sort` gives.
    pub(crate) fn new(sort: Box<dyn PushOperator>, project: ProjectOperator) -> Self {
        Self { sort, project }
    }
}

impl PushOperator for SortedProjectPushOperator {
    fn push(&mut self, chunk: DataChunk, sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        let project = &mut self.project;
        self.sort.push(chunk, &mut ProjectingSink { project, sink })
    }

    fn finalize(&mut self, sink: &mut dyn Sink) -> Result<(), OperatorError> {
        let project = &mut self.project;
        self.sort.finalize(&mut ProjectingSink { project, sink })
    }

    fn preferred_chunk_size(&self) -> ChunkSizeHint {
        self.sort.preferred_chunk_size()
    }

    fn name(&self) -> &'static str {
        self.sort.name()
    }

    fn profile_note(&self) -> Option<String> {
        self.sort.profile_note()
    }
}

/// What a [`SortedProjectPushOperator`]'s sort hands its rows to.
struct ProjectingSink<'a> {
    project: &'a mut ProjectOperator,
    sink: &'a mut dyn Sink,
}

impl Sink for ProjectingSink<'_> {
    fn consume(&mut self, chunk: DataChunk) -> Result<bool, OperatorError> {
        let mut next = self.project.project(chunk)?;
        while let Some(chunk) = next {
            if !self.sink.consume(chunk)? {
                self.project.pending.clear();
                return Ok(false);
            }
            next = self.project.pending.pop_front();
        }
        Ok(true)
    }

    fn finalize(&mut self) -> Result<(), OperatorError> {
        self.sink.finalize()
    }

    fn name(&self) -> &'static str {
        self.sink.name()
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        unreachable!("the sink of one call, only ever borrowed")
    }
}

/// The vector type of a run of rows of type `row_type`: records of it when
/// it holds a node or an edge, plain values otherwise.
fn run_vector_type(row_type: &LogicalType) -> LogicalType {
    if holds_entities(row_type) {
        LogicalType::Records(Box::new(row_type.clone()))
    } else {
        LogicalType::Any
    }
}

/// `output`'s `rows` with the `per_row` columns filled in, as chunks of
/// consecutive rows whose per-row columns share a vector type (a null fits
/// any): `output` itself when one run holds every row, otherwise one chunk
/// per run, each row copied once.
fn split_per_row(
    mut output: DataChunk,
    per_row: Vec<(usize, Vec<Value>, Vec<LogicalType>)>,
    rows: usize,
) -> Vec<DataChunk> {
    let width = per_row.len();
    // Whether the rows `left` and `right` of a per-row column go into one
    // vector: both hold no node or edge (plain values), or both have one type.
    // Compared in place: no vector type is built per row.
    let same_vector = |column: usize, left: usize, right: usize| {
        let types = &per_row[column].2;
        let (left, right) = (&types[left], &types[right]);
        match (holds_entities(left), holds_entities(right)) {
            (false, false) => true,
            (true, true) => left == right,
            _ => false,
        }
    };
    // The runs, flat: each one's end row, and per per-row column a row that
    // gives the run its type (`None` while every row of it is null, which
    // fits any). Nothing is allocated per run but its vector.
    let mut ends: Vec<usize> = Vec::new();
    let mut typed_by: Vec<Option<usize>> = Vec::new();
    let mut current: Vec<Option<usize>> = vec![None; width];
    for row in 0..rows {
        let fits = (0..width).all(|column| match current[column] {
            Some(known) if !per_row[column].1[row].is_null() => same_vector(column, known, row),
            _ => true,
        });
        if !fits {
            ends.push(row);
            typed_by.extend_from_slice(&current);
            current.fill(None);
        }
        for (column, known) in current.iter_mut().enumerate() {
            if known.is_none() && !per_row[column].1[row].is_null() {
                *known = Some(row);
            }
        }
    }
    ends.push(rows);
    typed_by.extend_from_slice(&current);
    let mut columns: Vec<(usize, std::vec::IntoIter<Value>, Vec<LogicalType>)> = per_row
        .into_iter()
        .map(|(index, values, types)| (index, values.into_iter(), types))
        .collect();
    let indexes: Vec<usize> = columns.iter().map(|(index, _, _)| *index).collect();
    // The vector of `len` rows of per-row column `column` in run `run`.
    let mut vector = |column: usize, run: usize, len: usize| {
        let (_, values, types) = &mut columns[column];
        let vector_type = typed_by[run * width + column]
            .map_or(LogicalType::Any, |row| run_vector_type(&types[row]));
        let mut vector = ValueVector::with_capacity(vector_type, len);
        for value in values.take(len) {
            vector.push_value(value);
        }
        vector
    };
    if ends.len() == 1 {
        for (column, index) in indexes.iter().enumerate() {
            *output
                .column_mut(*index)
                .expect("column exists: index matches projection schema") = vector(column, 0, rows);
        }
        return vec![output];
    }
    let mut chunks = Vec::with_capacity(ends.len());
    let mut start = 0;
    for (run, &end) in ends.iter().enumerate() {
        let len = end - start;
        let run_columns = (0..output.column_count())
            .map(|column| {
                if let Some(position) = indexes.iter().position(|index| *index == column) {
                    vector(position, run, len)
                } else {
                    let source = output
                        .column(column)
                        .expect("column exists: index matches projection schema");
                    let mut vector = ValueVector::with_capacity(source.data_type().clone(), len);
                    for row in start..end {
                        vector.push_value(source.get_value(row).unwrap_or(Value::Null));
                    }
                    vector
                }
            })
            .collect();
        chunks.push(DataChunk::new(run_columns));
        start = end;
    }
    chunks
}

/// Replaces the entity ids in `value` with node or edge maps, where its
/// type `shape` (an [`EntityValue`]'s type) says they are: the value
/// itself, the items of a list, the keys of a map, the nodes and edges of a
/// path. A reference says it itself, wherever it is. Ids of entities `view` cannot see become null; values that are
/// already maps (or null) are kept.
fn resolve_entities(
    store: &dyn GraphStore,
    view: ReadView,
    value: &Value,
    shape: &LogicalType,
) -> Result<Value, OperatorError> {
    let each = |values: &[Value], item: &dyn Fn(usize) -> Option<LogicalType>| {
        values
            .iter()
            .enumerate()
            .map(|(i, value)| match item(i) {
                Some(item) => resolve_entities(store, view, value, &item),
                None => resolve_entities(store, view, value, &LogicalType::Any),
            })
            .collect::<Result<Vec<_>, OperatorError>>()
    };
    Ok(match (shape, value) {
        // A reference says its kind itself.
        (_, Value::NodeRef(id)) => store
            .node(*id, view)?
            .map_or(Value::Null, |n| node_to_map(&n)),
        (_, Value::EdgeRef(id)) => store
            .edge(*id, view)?
            .map_or(Value::Null, |e| edge_to_map(&e)),
        (LogicalType::Node, Value::Int64(id)) => match u64::try_from(*id) {
            Ok(id) => store
                .node(NodeId::new(id), view)?
                .map_or(Value::Null, |n| node_to_map(&n)),
            Err(_) => Value::Null,
        },
        (LogicalType::Edge, Value::Int64(id)) => match u64::try_from(*id) {
            Ok(id) => store
                .edge(EdgeId::new(id), view)?
                .map_or(Value::Null, |e| edge_to_map(&e)),
            Err(_) => Value::Null,
        },
        (LogicalType::List(item), Value::List(items)) => {
            Value::List(each(items, &|_| Some((**item).clone()))?.into())
        }
        (LogicalType::Tuple(types), Value::List(items)) => {
            Value::List(each(items, &|i| types.get(i).cloned())?.into())
        }
        (LogicalType::Struct(_) | LogicalType::Map { .. }, Value::Map(map)) => {
            let mut resolved = BTreeMap::new();
            for (key, value) in map.iter() {
                let field = field_type(shape, key.as_str());
                resolved.insert(key.clone(), resolve_entities(store, view, value, &field)?);
            }
            Value::Map(Arc::new(resolved))
        }
        (LogicalType::Path, Value::Path { nodes, edges }) => Value::Path {
            nodes: each(nodes, &|_| Some(LogicalType::Node))?.into(),
            edges: each(edges, &|_| Some(LogicalType::Edge))?.into(),
        },
        // The type says nothing of what this list, map or path holds: its references do.
        _ if value.holds_reference() => {
            resolve_entities(store, view, value, &reference_shape(value))?
        }
        _ => value.clone(),
    })
}

/// `value` as its record when it is a node or an edge itself, null when `view`
/// does not see it. Any other value stays as it is, with the references inside.
///
/// # Errors
///
/// An error of the store reading the node or edge.
pub fn record_of(
    store: &dyn GraphStore,
    view: ReadView,
    value: Value,
) -> Result<Value, OperatorError> {
    match value {
        Value::NodeRef(_) | Value::EdgeRef(_) => {
            resolve_entities(store, view, &value, &LogicalType::Any)
        }
        other => Ok(other),
    }
}

/// The shape of `value` for [`resolve_entities`]: where in it the node and
/// edge references sit (`Node`, `Edge`, a tuple per list item, a struct per
/// map key, a path), `Any` for a value that holds none.
pub(super) fn reference_shape(value: &Value) -> LogicalType {
    match value {
        Value::NodeRef(_) => LogicalType::Node,
        Value::EdgeRef(_) => LogicalType::Edge,
        _ if !value.holds_reference() => LogicalType::Any,
        Value::List(items) => LogicalType::Tuple(items.iter().map(reference_shape).collect()),
        Value::Map(map) => LogicalType::Struct(
            map.iter()
                .map(|(key, value)| (key.as_str().to_string(), reference_shape(value)))
                .collect(),
        ),
        Value::Path { .. } => LogicalType::Path,
        _ => LogicalType::Any,
    }
}

/// The output types of `projections`: a projection that builds node and edge
/// records types its column [`LogicalType::Records`] of the shape it builds,
/// whatever `declared` says, so the records of a result are known by type.
fn record_types(projections: &[ProjectExpr], mut declared: Vec<LogicalType>) -> Vec<LogicalType> {
    // In place: a collected copy was one allocation per operator built.
    for (projection, declared) in projections.iter().zip(declared.iter_mut()) {
        match projection {
            ProjectExpr::NodeResolve { .. } => {
                *declared = LogicalType::Records(Box::new(LogicalType::Node));
            }
            ProjectExpr::EdgeResolve { .. } => {
                *declared = LogicalType::Records(Box::new(LogicalType::Edge));
            }
            ProjectExpr::Entities { kind, .. } => {
                *declared = LogicalType::Records(Box::new(kind.logical_type()));
            }
            _ => {}
        }
    }
    declared
}

/// Converts a [`Node`] to a `Value::Map` with metadata and properties.
///
/// The map contains all node properties at the top level, `_id` (integer)
/// and `_labels` (list of strings): those two always hold the node's id and
/// labels, also when a property has the name (#254), which the map then
/// leaves out.
pub(crate) fn node_to_map(node: &Node) -> Value {
    let mut map = node.properties.to_btree_map();
    // reason: entity IDs stored as i64, standard encoding
    #[allow(clippy::cast_possible_wrap)]
    let node_id_i64 = node.id.as_u64() as i64;
    map.insert(PropertyKey::new("_id"), Value::Int64(node_id_i64));
    let labels: Vec<Value> = node
        .labels
        .iter()
        .map(|l| Value::String(l.clone()))
        .collect();
    map.insert(PropertyKey::new("_labels"), Value::List(labels.into()));
    Value::Map(Arc::new(map))
}

/// Converts an [`Edge`] to a `Value::Map` with metadata and properties.
///
/// The map contains all edge properties at the top level, `_id`, `_type`,
/// `_source` and `_target`: those always hold the edge's identity, also when
/// a property has the name (#254), which the map then leaves out.
fn edge_to_map(edge: &Edge) -> Value {
    let mut map = edge.properties.to_btree_map();
    // reason: entity IDs stored as i64, standard encoding
    #[allow(clippy::cast_possible_wrap)]
    let edge_id_i64 = edge.id.as_u64() as i64;
    // reason: entity IDs stored as i64, standard encoding
    #[allow(clippy::cast_possible_wrap)]
    let src_id_i64 = edge.src.as_u64() as i64;
    // reason: entity IDs stored as i64, standard encoding
    #[allow(clippy::cast_possible_wrap)]
    let dst_id_i64 = edge.dst.as_u64() as i64;
    map.insert(PropertyKey::new("_id"), Value::Int64(edge_id_i64));
    map.insert(
        PropertyKey::new("_type"),
        Value::String(edge.edge_type.clone()),
    );
    map.insert(PropertyKey::new("_source"), Value::Int64(src_id_i64));
    map.insert(PropertyKey::new("_target"), Value::Int64(dst_id_i64));
    Value::Map(Arc::new(map))
}

/// The id a value gives a node or edge column: an id, the `_id` of an entity
/// map, or null.
fn entity_id(value: Value) -> Value {
    match value {
        Value::Int64(_) | Value::NodeRef(_) | Value::EdgeRef(_) | Value::Null => value,
        Value::Map(map) => match map.get(&PropertyKey::new("_id")) {
            Some(id @ Value::Int64(_)) => id.clone(),
            _ => Value::Null,
        },
        _ => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::chunk::DataChunkBuilder;
    use crate::graph::rowgroup::RowGroupStore;
    use grafeo_common::types::Value;

    struct MockScanOperator {
        chunks: Vec<DataChunk>,
        position: usize,
    }

    impl Operator for MockScanOperator {
        fn next(&mut self) -> OperatorResult {
            if self.position < self.chunks.len() {
                let chunk = std::mem::replace(&mut self.chunks[self.position], DataChunk::empty());
                self.position += 1;
                Ok(Some(chunk))
            } else {
                Ok(None)
            }
        }

        fn reset(&mut self) {
            self.position = 0;
        }

        fn name(&self) -> &'static str {
            "MockScan"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// What `projections` with the column types `types` make of the chunk `chunk` gives, from
    /// `next` and from a sink: a chunk each.
    fn projected_chunks(
        chunk: impl Fn() -> DataChunk,
        projections: fn() -> Vec<ProjectExpr>,
        types: &[LogicalType],
    ) -> [DataChunk; 2] {
        #[derive(Default)]
        struct Collect(Vec<DataChunk>);
        impl Sink for Collect {
            fn consume(&mut self, chunk: DataChunk) -> Result<bool, OperatorError> {
                self.0.push(chunk);
                Ok(true)
            }
            fn finalize(&mut self) -> Result<(), OperatorError> {
                Ok(())
            }
            fn name(&self) -> &'static str {
                "Collect"
            }
            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
                self
            }
        }

        let project = |chunks| {
            let scan = MockScanOperator {
                chunks,
                position: 0,
            };
            ProjectOperator::new(Box::new(scan), projections(), types.to_vec())
        };
        let mut operator = project(vec![chunk()]);
        let pulled = operator.next().unwrap().unwrap();
        assert!(operator.next().unwrap().is_none());
        let mut pushed = Collect::default();
        ProjectingSink {
            project: &mut project(Vec::new()),
            sink: &mut pushed,
        }
        .consume(chunk())
        .unwrap();
        assert_eq!(pushed.0.len(), 1);
        [pulled, pushed.0.remove(0)]
    }

    /// The rows and the column types of [`projected_chunks`], the same from both.
    fn projected(
        chunk: &DataChunk,
        projections: fn() -> Vec<ProjectExpr>,
        types: &[LogicalType],
    ) -> (Vec<Vec<Value>>, Vec<LogicalType>) {
        let rows = |chunk: &DataChunk| -> Vec<Vec<Value>> {
            assert!(chunk.selection().is_none());
            for column in chunk.columns() {
                assert_eq!(column.len(), chunk.row_count());
            }
            let row = |row| {
                let values = chunk.columns().iter();
                values
                    .map(|column| column.kept_value(row).unwrap_or(Value::Null))
                    .collect()
            };
            (0..chunk.row_count()).map(row).collect()
        };
        let [pulled, pushed] = projected_chunks(|| chunk.clone(), projections, types);
        assert_eq!(rows(&pulled), rows(&pushed));
        assert_eq!(pulled.column_types(), pushed.column_types());
        (rows(&pulled), pulled.column_types())
    }

    /// A column passed on gives the values of its selected rows, the nulls too, whether it goes on
    /// whole or is copied, as few rows are, and beside projections that read it.
    #[test]
    fn a_column_passed_on_keeps_its_values() {
        for rows in [FEW_ROWS, FEW_ROWS + 1] {
            assert_values_kept(rows);
        }
    }

    /// Asserts it for `count` rows, of three kinds in turn.
    fn assert_values_kept(count: usize) {
        let name = |name: &str| Value::from(name);
        let mut names = ValueVector::with_type(LogicalType::String);
        let mut ages = ValueVector::with_type(LogicalType::Int64);
        let mut nodes = ValueVector::with_type(LogicalType::Node);
        let mut edges = ValueVector::with_type(LogicalType::Edge);
        let mut mixed = ValueVector::new();
        let values = [
            (name("Mia"), Value::Int64(1)),
            (Value::Null, name("a")),
            (name("Butch"), Value::Null),
        ];
        let values = || (0..).zip(values.iter().cloned().cycle().take(count));
        for (row, (value, other)) in values() {
            names.push_value(value);
            ages.push_value(Value::Int64(20 + row));
            nodes.push_node_id(NodeId::new(row.unsigned_abs()));
            edges.push_edge_id(EdgeId::new(7 + row.unsigned_abs()));
            mixed.push_value(other);
        }
        let whole = DataChunk::new(vec![names, ages, nodes, edges, mixed]);
        let mut selected = whole.clone();
        selected.set_selection(crate::execution::SelectionVector::from_predicate(
            count,
            |row| row != 1,
        ));
        let mut empty = whole.clone();
        empty.reset();

        // Node and edge ids, a column twice around one that reads it, and a constant
        let projections = || {
            vec![
                ProjectExpr::Column(0),
                ProjectExpr::Column(2),
                ProjectExpr::Coalesce {
                    first: 0,
                    second: 1,
                },
                ProjectExpr::Column(3),
                ProjectExpr::Column(0),
                ProjectExpr::Constant(Value::Int64(5)),
                ProjectExpr::Column(4),
                ProjectExpr::Column(0),
            ]
        };
        let row = |(row, (value, mixed)): (i64, (Value, Value))| {
            let first = if value.is_null() {
                Value::Int64(20 + row)
            } else {
                value.clone()
            };
            vec![
                value.clone(),
                Value::NodeRef(NodeId::new(row.unsigned_abs())),
                first,
                Value::EdgeRef(EdgeId::new(7 + row.unsigned_abs())),
                value.clone(),
                Value::Int64(5),
                mixed,
                value,
            ]
        };
        let expected: Vec<_> = values().map(row).collect();
        let any = [const { LogicalType::Any }; 8];
        let mut own = any.clone();
        own[0] = LogicalType::String;
        own[1] = LogicalType::Node;
        own[3] = LogicalType::Edge;
        for types in [any, own] {
            let (rows, columns) = projected(&whole, projections, &types);
            assert_eq!(rows, expected);
            assert_eq!(columns[1], LogicalType::Node);
            assert_eq!(columns[3], LogicalType::Edge);
            let (rows, _) = projected(&selected, projections, &types);
            assert_eq!(rows[0], expected[0]);
            assert_eq!(rows[1..], expected[2..]);
            let (rows, columns) = projected(&empty, projections, &types);
            assert_eq!(rows, Vec::<Vec<Value>>::new());
            assert_eq!(columns.len(), 8);
        }
    }

    /// A chunk of few rows with room for many gives a chunk with room for its rows, whether its
    /// columns go on whole or are copied: a sort or a join that keeps the chunk counts the rows.
    #[test]
    fn a_projection_keeps_no_room_beyond_its_rows() {
        let own = [LogicalType::String, LogicalType::Node, LogicalType::Any];
        let any = [const { LogicalType::Any }; 3];
        let with_room = |rows| {
            let mut chunk = DataChunk::with_capacity(&own, 2048);
            let mia = [Value::from("Mia"), Value::Int64(1), Value::Int64(1)];
            for (column, value) in mia.into_iter().enumerate() {
                for _ in 0..rows {
                    chunk.column_mut(column).unwrap().push_value(value.clone());
                }
            }
            chunk.set_count(rows);
            chunk
        };
        // A selection has its rows copied, however many they are
        let selected = |rows| {
            let mut chunk = with_room(rows + 1);
            chunk.set_selection(crate::execution::SelectionVector::from_predicate(
                rows + 1,
                |row| row > 0,
            ));
            chunk
        };
        let projections = || (0..3).map(ProjectExpr::Column).collect();
        for (types, rows) in [
            (&own, 1),
            (&any, 1),
            (&own, FEW_ROWS + 1),
            (&any, FEW_ROWS + 1),
        ] {
            let whole = projected_chunks(|| with_room(rows), projections, types);
            let copied = projected_chunks(|| selected(rows), projections, types);
            for chunk in whole.into_iter().chain(copied) {
                assert_eq!(chunk.row_count(), rows);
                for column in chunk.columns() {
                    let room = column.slot_bytes();
                    let kind = column.data_type();
                    assert!(room <= rows * size_of::<Value>(), "{kind:?}: {room}");
                }
            }
        }
    }

    /// A column whose declared type is another one than its own is copied into that type.
    #[test]
    fn a_column_of_another_type_is_copied_into_the_declared_one() {
        let mut ids = ValueVector::with_type(LogicalType::Int64);
        ids.push_int64(3);
        ids.push_value(Value::Null);
        let chunk = DataChunk::new(vec![ids]);
        let projections = || vec![ProjectExpr::Column(0), ProjectExpr::Column(0)];
        let types = [LogicalType::Node, LogicalType::Int64];
        let (rows, columns) = projected(&chunk, projections, &types);
        assert_eq!(columns, types);
        assert_eq!(rows[0], [Value::NodeRef(NodeId::new(3)), Value::Int64(3)]);
        assert_eq!(rows[1], [Value::Null, Value::Null]);
    }

    #[test]
    fn test_project_select_columns() {
        // Create input with 3 columns: [int, string, int]
        let mut builder =
            DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::String, LogicalType::Int64]);

        builder.column_mut(0).unwrap().push_int64(1);
        builder.column_mut(1).unwrap().push_string("hello");
        builder.column_mut(2).unwrap().push_int64(100);
        builder.advance_row();

        builder.column_mut(0).unwrap().push_int64(2);
        builder.column_mut(1).unwrap().push_string("world");
        builder.column_mut(2).unwrap().push_int64(200);
        builder.advance_row();

        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Project to select columns 2 and 0 (reordering)
        let mut project = ProjectOperator::select_columns(
            Box::new(mock_scan),
            vec![2, 0],
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        let result = project.next().unwrap().unwrap();

        assert_eq!(result.column_count(), 2);
        assert_eq!(result.row_count(), 2);

        // Check values are reordered
        assert_eq!(result.column(0).unwrap().get_int64(0), Some(100));
        assert_eq!(result.column(1).unwrap().get_int64(0), Some(1));
    }

    /// A copy declared `Any` keeps the input column's type, so node IDs stay
    /// node IDs (in an `Any` column an ID reads whichever entity has it); a
    /// declared type still applies.
    #[test]
    fn a_copy_declared_any_keeps_the_input_type() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Int64]);
        for id in 1..=3_u64 {
            builder
                .column_mut(0)
                .unwrap()
                .push_node_id(grafeo_common::types::NodeId::new(id));
            builder
                .column_mut(1)
                .unwrap()
                .push_int64(i64::try_from(id).unwrap() * 10);
            builder.advance_row();
        }
        let mock_scan = MockScanOperator {
            chunks: vec![builder.finish()],
            position: 0,
        };
        let mut project = ProjectOperator::new(
            Box::new(mock_scan),
            vec![
                ProjectExpr::Column(0),
                ProjectExpr::Column(1),
                ProjectExpr::Column(1),
            ],
            vec![LogicalType::Any, LogicalType::Any, LogicalType::Int32],
        );

        let result = project.next().unwrap().unwrap();
        let ids = result.column(0).unwrap();
        assert_eq!(ids.data_type(), &LogicalType::Node);
        assert_eq!(
            ids.get_node_id(2),
            Some(grafeo_common::types::NodeId::new(3))
        );
        assert_eq!(result.column(1).unwrap().data_type(), &LogicalType::Int64);
        assert_eq!(result.column(1).unwrap().get_int64(0), Some(10));
        // A copy declared with a type of its own keeps the declared type.
        assert_eq!(result.column(2).unwrap().data_type(), &LogicalType::Int32);
        assert_eq!(result.column(2).unwrap().get_int64(2), Some(30));
    }

    #[test]
    fn test_project_constant() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(1);
        builder.advance_row();
        builder.column_mut(0).unwrap().push_int64(2);
        builder.advance_row();

        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Project with a constant
        let mut project = ProjectOperator::new(
            Box::new(mock_scan),
            vec![
                ProjectExpr::Column(0),
                ProjectExpr::Constant(Value::String("constant".into())),
            ],
            vec![LogicalType::Int64, LogicalType::String],
        );

        let result = project.next().unwrap().unwrap();

        assert_eq!(result.column_count(), 2);
        assert_eq!(result.column(1).unwrap().get_string(0), Some("constant"));
        assert_eq!(result.column(1).unwrap().get_string(1), Some("constant"));
    }

    #[test]
    fn test_project_empty_input() {
        let mock_scan = MockScanOperator {
            chunks: vec![],
            position: 0,
        };

        let mut project =
            ProjectOperator::select_columns(Box::new(mock_scan), vec![0], vec![LogicalType::Int64]);

        assert!(project.next().unwrap().is_none());
    }

    #[test]
    fn test_project_column_not_found() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(1);
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Reference column index 5 which doesn't exist
        let mut project = ProjectOperator::new(
            Box::new(mock_scan),
            vec![ProjectExpr::Column(5)],
            vec![LogicalType::Int64],
        );

        let result = project.next();
        assert!(result.is_err(), "Should fail with ColumnNotFound");
    }

    #[test]
    fn test_project_multiple_constants() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(1);
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        let mut project = ProjectOperator::new(
            Box::new(mock_scan),
            vec![
                ProjectExpr::Constant(Value::Int64(42)),
                ProjectExpr::Constant(Value::String("fixed".into())),
                ProjectExpr::Constant(Value::Bool(true)),
            ],
            vec![LogicalType::Int64, LogicalType::String, LogicalType::Bool],
        );

        let result = project.next().unwrap().unwrap();
        assert_eq!(result.column_count(), 3);
        assert_eq!(result.column(0).unwrap().get_int64(0), Some(42));
        assert_eq!(result.column(1).unwrap().get_string(0), Some("fixed"));
        assert_eq!(
            result.column(2).unwrap().get_value(0),
            Some(Value::Bool(true))
        );
    }

    #[test]
    fn test_project_identity() {
        // Select all columns in original order
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::String]);
        builder.column_mut(0).unwrap().push_int64(10);
        builder.column_mut(1).unwrap().push_string("test");
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        let mut project = ProjectOperator::select_columns(
            Box::new(mock_scan),
            vec![0, 1],
            vec![LogicalType::Int64, LogicalType::String],
        );

        let result = project.next().unwrap().unwrap();
        assert_eq!(result.column(0).unwrap().get_int64(0), Some(10));
        assert_eq!(result.column(1).unwrap().get_string(0), Some("test"));
    }

    #[test]
    fn test_project_name() {
        let mock_scan = MockScanOperator {
            chunks: vec![],
            position: 0,
        };
        let project =
            ProjectOperator::select_columns(Box::new(mock_scan), vec![0], vec![LogicalType::Int64]);
        assert_eq!(project.name(), "Project");
    }

    /// A node or edge column takes an entity map by its `_id`; a value that
    /// names no entity is null there, never entity 0.
    #[test]
    fn test_project_entity_values_into_entity_columns() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(1);
        builder.advance_row();
        let mock_scan = MockScanOperator {
            chunks: vec![builder.finish()],
            position: 0,
        };
        let map = |entries: &[(&str, Value)]| {
            Value::Map(Arc::new(
                entries
                    .iter()
                    .map(|(key, value)| (PropertyKey::new(*key), value.clone()))
                    .collect(),
            ))
        };
        let expression = |value: Value| ProjectExpr::Expression {
            expr: FilterExpression::Literal(value),
            variable_columns: HashMap::new(),
        };
        let mut project = ProjectOperator::with_store(
            Box::new(mock_scan),
            vec![
                expression(map(&[("_id", Value::Int64(7))])),
                expression(map(&[("name", Value::from("Alix"))])),
                expression(Value::from("Alix")),
            ],
            vec![LogicalType::Node, LogicalType::Node, LogicalType::Edge],
            Arc::new(RowGroupStore::new()),
            ReadView::latest(),
        );

        let result = project.next().unwrap().unwrap();
        assert_eq!(
            result.column(0).unwrap().get_node_id(0),
            Some(NodeId::new(7))
        );
        assert_eq!(result.column(1).unwrap().get_node_id(0), None);
        assert_eq!(result.column(2).unwrap().get_edge_id(0), None);
    }

    #[test]
    // reason: test IDs are small sequential counters
    #[allow(clippy::cast_possible_wrap)]
    fn test_project_node_resolve() {
        // Create a store with a test node
        let store = RowGroupStore::new();
        let node_id = store.create_node(&["Person"]);
        store.set_node_property(node_id, "name", Value::String("Alix".into()));
        store.set_node_property(node_id, "age", Value::Int64(30));

        // Create input chunk with a NodeId column
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(node_id);
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        let mut project = ProjectOperator::with_store(
            Box::new(mock_scan),
            vec![ProjectExpr::NodeResolve { column: 0 }],
            vec![LogicalType::Any],
            Arc::new(store),
            ReadView::latest(),
        );

        let result = project.next().unwrap().unwrap();
        assert_eq!(result.column_count(), 1);

        let value = result.column(0).unwrap().get_value(0).unwrap();
        if let Value::Map(map) = value {
            assert_eq!(
                map.get(&PropertyKey::new("_id")),
                Some(&Value::Int64(node_id.as_u64() as i64))
            );
            assert!(map.get(&PropertyKey::new("_labels")).is_some());
            assert_eq!(
                map.get(&PropertyKey::new("name")),
                Some(&Value::String("Alix".into()))
            );
            assert_eq!(map.get(&PropertyKey::new("age")), Some(&Value::Int64(30)));
        } else {
            panic!("Expected Value::Map, got {:?}", value);
        }
    }

    /// A property of a node column, read in one batch: the value of each
    /// node in row order, a null for a null row, for a node without the
    /// property and for a node the view does not see.
    #[test]
    fn test_project_property_of_a_node_column() {
        let store = RowGroupStore::new();
        let alix = store.create_node(&["Person"]);
        let gus = store.create_node(&["Person"]);
        let vincent = store.create_node(&["Person"]);
        store.set_node_property(alix, "age", Value::Int64(30));
        store.set_node_property(vincent, "age", Value::Int64(41));

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        for node in [Some(vincent), None, Some(gus), Some(alix), Some(NodeId(99))] {
            let column = builder.column_mut(0).unwrap();
            match node {
                Some(node) => column.push_node_id(node),
                None => column.push_value(Value::Null),
            }
            builder.advance_row();
        }
        let mock_scan = MockScanOperator {
            chunks: vec![builder.finish()],
            position: 0,
        };
        let mut project = ProjectOperator::with_store(
            Box::new(mock_scan),
            vec![ProjectExpr::PropertyAccess {
                column: 0,
                property: "age".to_string(),
            }],
            vec![LogicalType::Any],
            Arc::new(store),
            ReadView::latest(),
        );

        let result = project.next().unwrap().unwrap();
        let ages: Vec<Option<Value>> = (0..result.row_count())
            .map(|row| result.column(0).unwrap().get_value(row))
            .collect();
        assert_eq!(
            ages,
            [
                Some(Value::Int64(41)),
                Some(Value::Null),
                Some(Value::Null),
                Some(Value::Int64(30)),
                Some(Value::Null),
            ]
        );
    }

    #[test]
    // reason: test IDs are small sequential counters
    #[allow(clippy::cast_possible_wrap)]
    fn test_project_edge_resolve() {
        let store = RowGroupStore::new();
        let src = store.create_node(&["Person"]);
        let dst = store.create_node(&["Company"]);
        let edge_id = store.create_edge(src, dst, "WORKS_AT");
        store.set_edge_property(edge_id, "since", Value::Int64(2020));

        // Create input chunk with an EdgeId column
        let mut builder = DataChunkBuilder::new(&[LogicalType::Edge]);
        builder.column_mut(0).unwrap().push_edge_id(edge_id);
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        let mut project = ProjectOperator::with_store(
            Box::new(mock_scan),
            vec![ProjectExpr::EdgeResolve { column: 0 }],
            vec![LogicalType::Any],
            Arc::new(store),
            ReadView::latest(),
        );

        let result = project.next().unwrap().unwrap();
        let value = result.column(0).unwrap().get_value(0).unwrap();
        if let Value::Map(map) = value {
            assert_eq!(
                map.get(&PropertyKey::new("_id")),
                Some(&Value::Int64(edge_id.as_u64() as i64))
            );
            assert_eq!(
                map.get(&PropertyKey::new("_type")),
                Some(&Value::String("WORKS_AT".into()))
            );
            assert_eq!(
                map.get(&PropertyKey::new("_source")),
                Some(&Value::Int64(src.as_u64() as i64))
            );
            assert_eq!(
                map.get(&PropertyKey::new("_target")),
                Some(&Value::Int64(dst.as_u64() as i64))
            );
            assert_eq!(
                map.get(&PropertyKey::new("since")),
                Some(&Value::Int64(2020))
            );
        } else {
            panic!("Expected Value::Map, got {:?}", value);
        }
    }

    #[test]
    fn test_project_resolve_missing_entity() {
        use grafeo_common::types::NodeId;

        let store = RowGroupStore::new();

        // Create input chunk with a NodeId that doesn't exist in the store
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        builder
            .column_mut(0)
            .unwrap()
            .push_node_id(NodeId::new(999));
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        let mut project = ProjectOperator::with_store(
            Box::new(mock_scan),
            vec![ProjectExpr::NodeResolve { column: 0 }],
            vec![LogicalType::Any],
            Arc::new(store),
            ReadView::latest(),
        );

        let result = project.next().unwrap().unwrap();
        assert_eq!(result.column(0).unwrap().get_value(0), Some(Value::Null));
    }

    #[test]
    fn test_project_into_any() {
        let mock = MockScanOperator {
            chunks: vec![],
            position: 0,
        };
        let op = ProjectOperator::select_columns(Box::new(mock), vec![0], vec![LogicalType::Int64]);
        let any = Box::new(op).into_any();
        assert!(any.downcast::<ProjectOperator>().is_ok());
    }

    #[test]
    fn test_project_into_parts() {
        let mock = MockScanOperator {
            chunks: vec![],
            position: 0,
        };
        let op = ProjectOperator::new(
            Box::new(mock),
            vec![
                ProjectExpr::Column(0),
                ProjectExpr::Constant(Value::Int64(1)),
            ],
            vec![LogicalType::Int64, LogicalType::Int64],
        );
        let (child, projections, output_types) = op.into_parts();
        assert_eq!(projections.len(), 2);
        assert_eq!(output_types.len(), 2);
        // Verify child is still functional
        let mut child = child;
        assert!(child.next().unwrap().is_none());
    }

    /// A property of an edge column, read in one batch: the value of each
    /// edge in row order, a null for a null row, for an edge without the
    /// property and for an edge the view does not see.
    #[test]
    fn test_project_property_of_an_edge_column() {
        let store = RowGroupStore::new();
        let a = store.create_node(&["Person"]);
        let b = store.create_node(&["Person"]);
        let e1 = store.create_edge(a, b, "KNOWS");
        let e2 = store.create_edge(b, a, "KNOWS");
        let e3 = store.create_edge(a, b, "LIKES");
        store.set_edge_property(e1, "since", Value::Int64(2019));
        store.set_edge_property(e3, "since", Value::Int64(2024));

        let mut builder = DataChunkBuilder::new(&[LogicalType::Edge]);
        for edge in [Some(e3), None, Some(e2), Some(e1), Some(EdgeId(99))] {
            let column = builder.column_mut(0).unwrap();
            match edge {
                Some(edge) => column.push_edge_id(edge),
                None => column.push_value(Value::Null),
            }
            builder.advance_row();
        }
        let mock_scan = MockScanOperator {
            chunks: vec![builder.finish()],
            position: 0,
        };
        let mut project = ProjectOperator::with_store(
            Box::new(mock_scan),
            vec![ProjectExpr::PropertyAccess {
                column: 0,
                property: "since".to_string(),
            }],
            vec![LogicalType::Any],
            Arc::new(store),
            ReadView::latest(),
        );

        let result = project.next().unwrap().unwrap();
        let years: Vec<Option<Value>> = (0..result.row_count())
            .map(|row| result.column(0).unwrap().get_value(row))
            .collect();
        assert_eq!(
            years,
            [
                Some(Value::Int64(2024)),
                Some(Value::Null),
                Some(Value::Null),
                Some(Value::Int64(2019)),
                Some(Value::Null),
            ]
        );
    }

    /// A property named like a structural key never replaces the node's or
    /// edge's identity in its map (#254); other properties, those that start
    /// with `_` too, keep their values.
    #[test]
    fn entity_maps_keep_their_identity() {
        let map = |value: Value| match value {
            Value::Map(map) => map,
            other => panic!("{other:?}"),
        };
        let mut node = crate::graph::lpg::Node::new(NodeId::new(3));
        node.add_label("Person");
        node.set_property("_id", Value::from("x"));
        node.set_property("_labels", Value::from("y"));
        node.set_property("_created", Value::Int64(2020));
        node.set_property("id", Value::Int64(7));
        let node = map(node_to_map(&node));
        assert_eq!(node.get(&PropertyKey::new("_id")), Some(&Value::Int64(3)));
        assert_eq!(
            node.get(&PropertyKey::new("_labels")),
            Some(&Value::List(vec![Value::from("Person")].into()))
        );
        assert_eq!(
            node.get(&PropertyKey::new("_created")),
            Some(&Value::Int64(2020))
        );
        assert_eq!(node.get(&PropertyKey::new("id")), Some(&Value::Int64(7)));

        let mut edge =
            crate::graph::lpg::Edge::new(EdgeId::new(5), NodeId::new(3), NodeId::new(4), "KNOWS");
        for key in ["_id", "_type", "_source", "_target"] {
            edge.set_property(key, Value::from("user"));
        }
        edge.set_property("source", Value::from("jdt"));
        edge.set_property("_note", Value::from("met in Paris"));
        let edge = map(edge_to_map(&edge));
        assert_eq!(edge.get(&PropertyKey::new("_id")), Some(&Value::Int64(5)));
        assert_eq!(
            edge.get(&PropertyKey::new("_type")),
            Some(&Value::from("KNOWS"))
        );
        assert_eq!(
            edge.get(&PropertyKey::new("_source")),
            Some(&Value::Int64(3))
        );
        assert_eq!(
            edge.get(&PropertyKey::new("_target")),
            Some(&Value::Int64(4))
        );
        assert_eq!(
            edge.get(&PropertyKey::new("source")),
            Some(&Value::from("jdt"))
        );
        assert_eq!(
            edge.get(&PropertyKey::new("_note")),
            Some(&Value::from("met in Paris"))
        );
    }
}
