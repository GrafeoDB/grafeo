//! Mutation operators for creating and deleting graph elements.
//!
//! These operators modify the graph structure:
//! - `CreateNodeOperator`: Creates new nodes
//! - `CreateEdgeOperator`: Creates new edges
//! - `CreateOperator`: Creates the nodes and edges of a whole clause
//! - `DeleteOperator`: Deletes the nodes and edges of a whole clause

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use grafeo_common::types::{EdgeId, LogicalType, NodeId, PropertyKey, Value};

use super::filter::{ExpressionPredicate, FilterExpression};
use super::{GraphWriter, IdKind, Operator, OperatorError, OperatorResult, SessionContext};
use crate::execution::chunk::{DataChunk, DataChunkBuilder, copied_column_types};
use crate::execution::vector::{DEFAULT_VECTOR_CAPACITY, ValueVector};
use crate::graph::GraphStore;
use crate::graph::lpg::Node;

/// Trait for validating schema constraints during mutation operations.
///
/// Implementors check type definitions, NOT NULL, and UNIQUE constraints
/// before data is written to the store.
pub trait ConstraintValidator: Send + Sync {
    /// Validates a single property value for a node with the given labels.
    ///
    /// Checks type compatibility and NOT NULL constraints.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the value type is incompatible or a NOT NULL constraint is violated.
    fn validate_node_property(
        &self,
        labels: &[String],
        key: &str,
        value: &Value,
    ) -> Result<(), OperatorError>;

    /// Validates that all required properties are present after creating a node.
    ///
    /// Checks NOT NULL constraints for properties that were not explicitly set.
    ///
    /// # Errors
    ///
    /// Returns `Err` if a required (NOT NULL) property is missing.
    fn validate_node_complete(
        &self,
        labels: &[String],
        properties: &[(String, Value)],
    ) -> Result<(), OperatorError>;

    /// Checks UNIQUE constraint for a node property value. `node` is the node
    /// itself, if it exists already, which the check leaves out: it may have
    /// the value in another form (`1` and `1.0`).
    ///
    /// # Errors
    ///
    /// Returns `Err` if another node with the same label already has this value.
    fn check_unique_node_property(
        &self,
        labels: &[String],
        key: &str,
        value: &Value,
        node: Option<NodeId>,
    ) -> Result<(), OperatorError>;

    /// Checks the UNIQUE and NODE KEY constraints on several properties,
    /// which hold for the combination of values, against the full set of
    /// properties a node gets. `node` is the node itself, which the check
    /// leaves out, and `before` the node as a SET finds it: a combination the
    /// SET does not change needs no check.
    /// ([`check_unique_node_property`](Self::check_unique_node_property)
    /// covers constraints on one property.)
    ///
    /// # Errors
    ///
    /// Returns `Err` if another node with the constraint's label has the same
    /// values for all of its properties.
    fn check_unique_node(
        &self,
        labels: &[String],
        properties: &[(String, Value)],
        node: Option<NodeId>,
        before: Option<&Node>,
    ) -> Result<(), OperatorError> {
        let _ = (labels, properties, node, before);
        Ok(())
    }

    /// Claims the MERGE pattern `key` for the writing transaction, before a
    /// MERGE creates it: of two transactions that claim one pattern, the
    /// second fails with a retryable write conflict (see
    /// [`merge_claim`](super::merge_claim)). Nothing by default.
    ///
    /// # Errors
    ///
    /// A write conflict when another open transaction claimed the pattern,
    /// and the error of a transaction that cannot claim.
    fn claim_pattern(&self, key: &super::merge_claim::PatternKey<'_>) -> Result<(), OperatorError> {
        let _ = key;
        Ok(())
    }

    /// Validates a single property value for an edge of the given type.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the value type is incompatible with the edge schema.
    fn validate_edge_property(
        &self,
        edge_type: &str,
        key: &str,
        value: &Value,
    ) -> Result<(), OperatorError>;

    /// Validates that all required properties are present after creating an edge.
    ///
    /// # Errors
    ///
    /// Returns `Err` if a required property is missing from the edge.
    fn validate_edge_complete(
        &self,
        edge_type: &str,
        properties: &[(String, Value)],
    ) -> Result<(), OperatorError>;

    /// Validates that the node labels are allowed by the bound graph type.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any label is not defined in the graph type.
    fn validate_node_labels_allowed(&self, labels: &[String]) -> Result<(), OperatorError> {
        let _ = labels;
        Ok(())
    }

    /// Validates that the edge type is allowed by the bound graph type.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the edge type is not defined in the graph type.
    fn validate_edge_type_allowed(&self, edge_type: &str) -> Result<(), OperatorError> {
        let _ = edge_type;
        Ok(())
    }

    /// Whether some edge type's rule on its endpoints applies to this graph, so that a label a
    /// node loses may be one an edge needs.
    fn constrains_some_edge_endpoints(&self) -> bool {
        false
    }

    /// Validates that edge endpoints have the correct node type labels.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the source or target node labels do not match the edge type definition.
    fn validate_edge_endpoints(
        &self,
        edge_type: &str,
        source_labels: &[String],
        target_labels: &[String],
    ) -> Result<(), OperatorError> {
        let _ = (edge_type, source_labels, target_labels);
        Ok(())
    }

    /// Whether [`validate_edge_endpoints`](Self::validate_edge_endpoints)
    /// checks anything for `edge_type`. A writer reads the endpoints' labels
    /// only when it does.
    fn constrains_edge_endpoints(&self, edge_type: &str) -> bool {
        let _ = edge_type;
        true
    }

    /// Whether checking a new node of `labels` reads the nodes written
    /// before it (a UNIQUE or NODE KEY constraint of one of the labels): a
    /// bulk create then writes each row before it checks the next, so a value
    /// repeated within the rows is refused.
    fn checks_unique_nodes(&self, labels: &[String]) -> bool {
        let _ = labels;
        true
    }

    /// Whether checking `value` for property `key` of an existing node needs
    /// the node's labels or its other properties. When no value a SET writes
    /// does, a writer checks each value on its own (with no labels) and does
    /// not read the node.
    fn constrains_node_property(&self, key: &str, value: &Value) -> bool {
        let _ = (key, value);
        true
    }

    /// Injects default values for properties that are defined in a type but
    /// not explicitly provided.
    fn inject_defaults(&self, labels: &[String], properties: &mut Vec<(String, Value)>) {
        let _ = (labels, properties);
    }

    /// Injects the default values of the edge type `edge_type` for the
    /// properties a new edge is not given, like
    /// [`inject_defaults`](Self::inject_defaults) for a node.
    fn inject_edge_defaults(&self, edge_type: &str, properties: &mut Vec<(String, Value)>) {
        let _ = (edge_type, properties);
    }

    /// The value a node with `labels` stores for property `key` when the
    /// type the schema declares for it takes `value` by an implicit
    /// conversion, such as an integer written to a `FLOAT64` property.
    /// `None` when `value` is stored as it is (also when it does not conform:
    /// [`validate_node_property`](Self::validate_node_property) refuses it).
    /// A writer converts before it validates.
    fn convert_node_property(&self, labels: &[String], key: &str, value: &Value) -> Option<Value> {
        let _ = (labels, key, value);
        None
    }

    /// The value an edge of `edge_type` stores for property `key`, like
    /// [`convert_node_property`](Self::convert_node_property).
    fn convert_edge_property(&self, edge_type: &str, key: &str, value: &Value) -> Option<Value> {
        let _ = (edge_type, key, value);
        None
    }

    /// Checks that a node with `labels` (all of its labels) may have each
    /// property `properties` gives a value (a null removes one): in a graph
    /// of a closed graph type, one that a node type of its labels declares.
    ///
    /// # Errors
    ///
    /// Returns `Err` naming the first property no node type of the node
    /// declares.
    fn validate_node_properties_declared(
        &self,
        labels: &[String],
        properties: &[(String, Value)],
    ) -> Result<(), OperatorError> {
        let _ = (labels, properties);
        Ok(())
    }

    /// Checks that an edge of `edge_type` may have each property
    /// `properties` gives a value, like
    /// [`validate_node_properties_declared`](Self::validate_node_properties_declared).
    ///
    /// # Errors
    ///
    /// Returns `Err` naming the first property the edge type does not
    /// declare.
    fn validate_edge_properties_declared(
        &self,
        edge_type: &str,
        properties: &[(String, Value)],
    ) -> Result<(), OperatorError> {
        let _ = (edge_type, properties);
        Ok(())
    }
}

/// Operator that creates new nodes.
///
/// For each input row, creates a new node with the specified labels
/// and properties, then outputs the row with the new node.
pub struct CreateNodeOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Input operator.
    input: Option<Box<dyn Operator>>,
    /// Labels for the new nodes.
    labels: Vec<String>,
    /// Properties to set (name -> column index or constant value).
    properties: Vec<(String, PropertySource)>,
    /// Output schema.
    output_schema: Vec<LogicalType>,
    /// Column index for the created node variable.
    output_column: usize,
    /// Whether this operator has been executed (for no-input case).
    executed: bool,
    /// Evaluates computed property values (`PropertySource::Expression`).
    expressions: PropertyExpressions,
}

/// Evaluators for the computed property values (`PropertySource::Expression`)
/// of a CREATE or MERGE operator, such as `{id: toString(i)}`.
///
/// Compiled on first use: the search store and transaction context are
/// attached to the operator after construction.
#[derive(Default)]
pub(super) struct PropertyExpressions {
    search_store: Option<Arc<dyn GraphStore>>,
    session_context: SessionContext,
    compiled: Option<Vec<Option<ExpressionPredicate>>>,
}

impl PropertyExpressions {
    /// Creates evaluators that use `search_store` and `session_context`.
    pub(super) fn new(
        search_store: Option<Arc<dyn GraphStore>>,
        session_context: SessionContext,
    ) -> Self {
        Self {
            search_store,
            session_context,
            compiled: None,
        }
    }

    /// Resolves every property for one input row, evaluating computed values
    /// against that row. Both read as `writer`'s transaction sees the graph.
    pub(super) fn resolve_row(
        &mut self,
        properties: &[(String, PropertySource)],
        chunk: &DataChunk,
        row: usize,
        writer: &GraphWriter,
    ) -> Result<Vec<(String, Value)>, OperatorError> {
        if self.compiled.is_none() {
            let mut compiled = Vec::with_capacity(properties.len());
            for (_, source) in properties {
                let PropertySource::Expression {
                    expr,
                    variable_columns,
                } = source
                else {
                    compiled.push(None);
                    continue;
                };
                let search_store = self.search_store.as_ref().ok_or_else(|| {
                    OperatorError::Internal(
                        "computed property value requires a search store; planner did not attach one"
                            .to_string(),
                    )
                })?;
                let predicate = ExpressionPredicate::new(
                    (**expr).clone(),
                    variable_columns.clone(),
                    Arc::clone(search_store),
                    writer.view(),
                )
                .with_session_context(self.session_context.clone());
                compiled.push(Some(predicate));
            }
            self.compiled = Some(compiled);
        }
        let compiled = self.compiled.as_deref().unwrap_or_default();
        properties
            .iter()
            .enumerate()
            .map(|(i, (name, source))| {
                let value = match compiled.get(i).and_then(Option::as_ref) {
                    Some(predicate) => predicate.eval_at(chunk, row)?.unwrap_or(Value::Null),
                    None => source.resolve(chunk, row, writer)?,
                };
                Ok((name.clone(), value))
            })
            .collect()
    }
}

/// Source for a property value.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum PropertySource {
    /// Get value from an input column.
    Column(usize),
    /// Use a constant value.
    Constant(Value),
    /// Access a named property from a map/node/edge in an input column.
    PropertyAccess {
        /// The column containing the map, node ID, or edge ID.
        column: usize,
        /// The property name to extract.
        property: String,
    },
    /// A value computed per row, such as `toString(i)` or `i * 2` in
    /// `CREATE (:X {id: toString(i)})`. Also used by `MERGE ... ON CREATE/MATCH
    /// SET`, where the expression may reference the MERGE variable, which only
    /// exists after the merge resolves.
    ///
    /// `resolve` cannot evaluate this variant and returns `Value::Null`: the
    /// CREATE and MERGE operators evaluate it (see `PropertyExpressions`).
    Expression {
        /// The expression to evaluate against an augmented row.
        expr: Box<FilterExpression>,
        /// Variable-name to column-index map for the augmented row layout.
        variable_columns: HashMap<String, usize>,
    },
}

impl PropertySource {
    /// Resolves a property value from a data chunk row.
    ///
    /// A property of a node or edge is read as `writer`'s transaction sees
    /// it, so a value comes also from a node or edge the statement created
    /// earlier (`CREATE (a:N {k: 3}) CREATE (:P {k: a.k})`).
    ///
    /// Returns `Value::Null` for [`PropertySource::Expression`]: those sources
    /// require an operator-specific augmented row and must be intercepted by
    /// the producing operator (currently the MERGE node and edge operators).
    ///
    /// # Errors
    ///
    /// The error of a read of the store that fails.
    pub fn resolve(
        &self,
        chunk: &crate::execution::chunk::DataChunk,
        row: usize,
        writer: &GraphWriter,
    ) -> Result<Value, OperatorError> {
        Ok(match self {
            PropertySource::Column(col_idx) => chunk
                .column(*col_idx)
                .and_then(|c| c.kept_value(row))
                .unwrap_or(Value::Null),
            PropertySource::Constant(v) => v.clone(),
            PropertySource::PropertyAccess { column, property } => {
                let Some(col) = chunk.column(*column) else {
                    return Ok(Value::Null);
                };
                // Try node ID first, then edge ID, then map value
                if let Some(node_id) = col.get_node_id(row) {
                    writer
                        .node(node_id)?
                        .and_then(|node| node.get_property(property).cloned())
                        .unwrap_or(Value::Null)
                } else if let Some(edge_id) = col.get_edge_id(row) {
                    writer
                        .edge(edge_id)?
                        .and_then(|edge| edge.get_property(property).cloned())
                        .unwrap_or(Value::Null)
                } else {
                    match col.get_value(row) {
                        Some(Value::Map(map)) => map
                            .get(&PropertyKey::new(property))
                            .cloned()
                            .unwrap_or(Value::Null),
                        // A component of a temporal value or a point (`d.month`, `p.x`)
                        Some(value) => value.component(property).unwrap_or(Value::Null),
                        None => Value::Null,
                    }
                }
            }
            // Expression sources require an augmented row built by the producer.
            // Reaching this branch means an operator forgot to intercept it.
            PropertySource::Expression { .. } => Value::Null,
        })
    }
}

impl CreateNodeOperator {
    /// Creates a new node creation operator.
    ///
    /// # Arguments
    /// * `writer` - Writes the nodes; a store alone writes without a
    ///   transaction, checks or conflict tracking.
    /// * `input` - Optional input operator (None for standalone CREATE).
    /// * `labels` - Labels to assign to created nodes.
    /// * `properties` - Properties to set on created nodes.
    /// * `output_schema` - Schema of the output.
    /// * `output_column` - Column index where the created node ID goes.
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Option<Box<dyn Operator>>,
        labels: Vec<String>,
        properties: Vec<(String, PropertySource)>,
        output_schema: Vec<LogicalType>,
        output_column: usize,
    ) -> Self {
        Self {
            writer: writer.into(),
            input,
            labels,
            properties,
            output_schema,
            output_column,
            executed: false,
            expressions: PropertyExpressions::default(),
        }
    }

    /// Provides a search-store handle so computed property values
    /// (`PropertySource::Expression`) can be evaluated.
    #[must_use]
    pub fn with_search_store(mut self, search_store: Arc<dyn GraphStore>) -> Self {
        self.expressions.search_store = Some(search_store);
        self
    }

    /// Sets the session context used when evaluating computed property values.
    #[must_use]
    pub fn with_session_context(mut self, context: SessionContext) -> Self {
        self.expressions.session_context = context;
        self
    }
}

impl Operator for CreateNodeOperator {
    fn next(&mut self) -> OperatorResult {
        if let Some(ref mut input) = self.input {
            // For each input row, create a node
            let Some(chunk) = input.next()? else {
                return Ok(None);
            };
            let mut types = output_types(&chunk, self.output_column, &self.output_schema);
            if let Some(node_type) = types.get_mut(self.output_column) {
                *node_type = LogicalType::Node;
            }
            let mut builder = DataChunkBuilder::with_capacity(&types, chunk.row_count());

            for row in chunk.selected_indices() {
                let properties =
                    self.expressions
                        .resolve_row(&self.properties, &chunk, row, &self.writer)?;
                let node_id = self.writer.create_node(&self.labels, properties)?;

                // The input columns before the new node's column, then the node.
                copy_columns(&chunk, row, &mut builder, self.output_column);
                if let Some(dst) = builder.column_mut(self.output_column) {
                    dst.push_value(id_value(node_id.0));
                }
                builder.advance_row();
            }

            return Ok(Some(builder.finish()));
        }

        // No input: create a single node
        if self.executed {
            return Ok(None);
        }
        self.executed = true;

        // Resolve constant properties. Computed values need a row: the
        // planner gives such a CREATE a single-row input instead.
        let properties: Vec<(String, Value)> = self
            .properties
            .iter()
            .filter_map(|(name, source)| {
                if let PropertySource::Constant(value) = source {
                    Some((name.clone(), value.clone()))
                } else {
                    None
                }
            })
            .collect();
        let node_id = self.writer.create_node(&self.labels, properties)?;

        let mut types = self.output_schema.clone();
        if let Some(node_type) = types.get_mut(self.output_column) {
            *node_type = LogicalType::Node;
        }
        let mut builder = DataChunkBuilder::with_capacity(&types, 1);
        if let Some(dst) = builder.column_mut(self.output_column) {
            dst.push_value(id_value(node_id.0));
        }
        builder.advance_row();

        Ok(Some(builder.finish()))
    }

    fn reset(&mut self) {
        if let Some(ref mut input) = self.input {
            input.reset();
        }
        self.executed = false;
    }

    fn name(&self) -> &'static str {
        "CreateNode"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// The start of a relationship a CREATE or MERGE creates, for [`id_at`]'s errors.
const START: &str = "the start of the created relationship";
/// The end of a relationship a CREATE or MERGE creates, for [`id_at`]'s errors.
const END: &str = "the end of the created relationship";

/// The node in `column` of `row`, the endpoint a CREATE or MERGE connects;
/// `column_name` names it in the errors. A null is refused, and anything but
/// a node is refused as an operand of the wrong kind (22G12), an integer
/// included unless the plan typed the column as nodes (see
/// [`id_kind`](super::id_kind)).
fn id_at(
    chunk: &DataChunk,
    column: usize,
    row: usize,
    column_name: &str,
) -> Result<u64, OperatorError> {
    let vector = chunk
        .column(column)
        .ok_or_else(|| OperatorError::ColumnNotFound(format!("{column_name} column {column}")))?;
    match super::node_at(vector, row) {
        Ok(Some(id)) => Ok(id.as_u64()),
        // A node an OPTIONAL MATCH did not find, for one.
        Ok(None) => Err(OperatorError::TypeMismatch {
            expected: format!("a node for {column_name}"),
            found: "null".to_string(),
        }),
        Err(_) => Err(super::not_an_element(
            &format!("a node for {column_name}"),
            vector.kept_value(row).as_ref(),
        )),
    }
}

/// The node or edge a SET, REMOVE or DELETE writes to in a row: what the
/// column holds there, an id of the column's kind (see [`super::id_kind`]) or
/// a reference (an item of a list that mixes nodes and edges). The kind comes
/// with the value, so no write reads a node's id as an edge's.
#[derive(Clone, Copy)]
enum Target {
    /// A node.
    Node(NodeId),
    /// An edge.
    Edge(EdgeId),
}

impl Target {
    /// The node, for a write that only a node takes (a label); an edge is
    /// refused as an operand of the wrong kind (22G12).
    fn node(self, what: &str) -> Result<NodeId, OperatorError> {
        match self {
            Target::Node(id) => Ok(id),
            Target::Edge(_) => Err(OperatorError::wrong_kind(format!(
                "{what} takes a node, not an edge"
            ))),
        }
    }
}

/// What a SET, REMOVE or DELETE writes to in `row`, or `None` when it is null
/// (a node an OPTIONAL MATCH did not find): such a write is a no-op for the
/// row (ISO/IEC 39075 13.3 GR 8, 13.4 GR 4, 13.5 GR 4), which is passed on
/// unchanged. CREATE and MERGE endpoints read [`id_at`], which refuses a null.
fn target_at(
    chunk: &DataChunk,
    column: usize,
    row: usize,
    kind: &str,
) -> Result<Option<Target>, OperatorError> {
    let vector = chunk
        .column(column)
        .ok_or_else(|| OperatorError::ColumnNotFound(format!("{kind} column {column}")))?;
    if vector.is_null(row) {
        return Ok(None);
    }
    match (vector.get_value(row), super::id_kind(vector)) {
        // Ids travel as the bits of an i64, in a column the plan typed so.
        (Some(Value::Int64(id)), Some(IdKind::Node)) => {
            Ok(Some(Target::Node(NodeId(id.cast_unsigned()))))
        }
        (Some(Value::Int64(id)), Some(IdKind::Edge)) => {
            Ok(Some(Target::Edge(EdgeId(id.cast_unsigned()))))
        }
        (Some(Value::NodeRef(id)), _) => Ok(Some(Target::Node(id))),
        (Some(Value::EdgeRef(id)), _) => Ok(Some(Target::Edge(id))),
        (found, _) => Err(super::not_an_element(
            &format!("a node or an edge for the {kind}"),
            found.as_ref(),
        )),
    }
}

/// The column types of the output chunk for `chunk`, as many as the declared
/// ones: its own for the first `copied` columns, copied from it (a node or edge
/// stays one, see `ColumnTypes`), then the declared ones. Input columns past the
/// declared ones (the planner's hidden expression columns) are not passed on.
fn output_types(chunk: &DataChunk, copied: usize, declared: &[LogicalType]) -> Vec<LogicalType> {
    let copied = copied.min(chunk.column_count()).min(declared.len());
    let input: Vec<LogicalType> = chunk.column_types().into_iter().take(copied).collect();
    let mut types = copied_column_types(&input, declared);
    types.extend(declared.iter().skip(copied).cloned());
    types
}

/// Copies the first `columns` input columns of `row` to the output row.
fn copy_columns(chunk: &DataChunk, row: usize, builder: &mut DataChunkBuilder, columns: usize) {
    for col_idx in 0..columns.min(chunk.column_count()) {
        if let (Some(src), Some(dst)) = (chunk.column(col_idx), builder.column_mut(col_idx)) {
            dst.push_value(src.get_value(row).unwrap_or(Value::Null));
        }
    }
}

/// Encodes an entity id for an output column.
fn id_value(id: u64) -> Value {
    Value::Int64(id.cast_signed())
}

/// Operator that creates new edges.
pub struct CreateEdgeOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Input operator.
    input: Box<dyn Operator>,
    /// Column index for the source node.
    from_column: usize,
    /// Column index for the target node.
    to_column: usize,
    /// Edge type.
    edge_type: String,
    /// Properties to set.
    properties: Vec<(String, PropertySource)>,
    /// Output schema.
    output_schema: Vec<LogicalType>,
    /// Column index for the created edge variable (if any).
    output_column: Option<usize>,
    /// Evaluates computed property values (`PropertySource::Expression`).
    expressions: PropertyExpressions,
}

impl CreateEdgeOperator {
    /// Creates a new edge creation operator.
    ///
    /// Use builder methods to set additional options:
    /// - [`with_properties`](Self::with_properties) - set edge properties
    /// - [`with_output_column`](Self::with_output_column) - output the created edge ID
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Box<dyn Operator>,
        from_column: usize,
        to_column: usize,
        edge_type: String,
        output_schema: Vec<LogicalType>,
    ) -> Self {
        Self {
            writer: writer.into(),
            input,
            from_column,
            to_column,
            edge_type,
            properties: Vec::new(),
            output_schema,
            output_column: None,
            expressions: PropertyExpressions::default(),
        }
    }

    /// Sets the properties to assign to created edges.
    pub fn with_properties(mut self, properties: Vec<(String, PropertySource)>) -> Self {
        self.properties = properties;
        self
    }

    /// Sets the output column for the created edge ID.
    pub fn with_output_column(mut self, column: usize) -> Self {
        self.output_column = Some(column);
        self
    }

    /// Provides a search-store handle so computed property values
    /// (`PropertySource::Expression`) can be evaluated.
    #[must_use]
    pub fn with_search_store(mut self, search_store: Arc<dyn GraphStore>) -> Self {
        self.expressions.search_store = Some(search_store);
        self
    }

    /// Sets the session context used when evaluating computed property values.
    #[must_use]
    pub fn with_session_context(mut self, context: SessionContext) -> Self {
        self.expressions.session_context = context;
        self
    }
}

impl Operator for CreateEdgeOperator {
    fn next(&mut self) -> OperatorResult {
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        let mut types = output_types(&chunk, chunk.column_count(), &self.output_schema);
        if let Some(edge_type) = self.output_column.and_then(|column| types.get_mut(column)) {
            *edge_type = LogicalType::Edge;
        }
        let mut builder = DataChunkBuilder::with_capacity(&types, chunk.row_count());

        for row in chunk.selected_indices() {
            let from = NodeId(id_at(&chunk, self.from_column, row, START)?);
            let to = NodeId(id_at(&chunk, self.to_column, row, END)?);
            let properties =
                self.expressions
                    .resolve_row(&self.properties, &chunk, row, &self.writer)?;
            let edge_id = self
                .writer
                .create_edge(from, to, &self.edge_type, properties)?;

            copy_columns(&chunk, row, &mut builder, chunk.column_count());
            if let Some(out_col) = self.output_column
                && let Some(dst) = builder.column_mut(out_col)
            {
                dst.push_value(id_value(edge_id.0));
            }
            builder.advance_row();
        }

        Ok(Some(builder.finish()))
    }

    fn reset(&mut self) {
        self.input.reset();
    }

    fn name(&self) -> &'static str {
        "CreateEdge"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// One node or edge a [`CreateOperator`] creates for each row.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum CreateStep {
    /// A node, whose id goes to a new column.
    Node {
        /// Labels for the node.
        labels: Vec<String>,
        /// Properties to set, resolved against the row so far.
        properties: Vec<(String, PropertySource)>,
    },
    /// An edge between the nodes in two columns of the row so far.
    Edge {
        /// Column index for the source node.
        from_column: usize,
        /// Column index for the target node.
        to_column: usize,
        /// Edge type.
        edge_type: String,
        /// Properties to set, resolved against the row so far.
        properties: Vec<(String, PropertySource)>,
        /// Whether the edge's id goes to a new column (a named edge).
        output: bool,
    },
}

impl CreateStep {
    /// A node with `labels` and `properties`.
    #[must_use]
    pub fn node(labels: Vec<String>, properties: Vec<(String, PropertySource)>) -> Self {
        Self::Node { labels, properties }
    }

    /// An edge of `edge_type` with `properties`, from the node in
    /// `from_column` to the one in `to_column`; its id goes to a new column
    /// when `output`.
    #[must_use]
    pub fn edge(
        from_column: usize,
        to_column: usize,
        edge_type: String,
        properties: Vec<(String, PropertySource)>,
        output: bool,
    ) -> Self {
        Self::Edge {
            from_column,
            to_column,
            edge_type,
            properties,
            output,
        }
    }
}

/// Operator that creates the nodes and edges of the patterns of an INSERT
/// or CREATE clause.
///
/// For each input chunk, runs the steps in order over all its rows: a node
/// step creates a node per row and adds a column of their ids, an edge step
/// creates an edge per row between two nodes of the row and, for a named
/// edge, adds a column. A step reads the columns of the input and of the
/// steps before it. That is what a chain of [`CreateNodeOperator`] and
/// [`CreateEdgeOperator`] does, without an operator per node or edge: a
/// clause of thousands of patterns is one operator, not a chain as long, and
/// the columns are not copied once per step.
pub struct CreateOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Input operator; a single empty row for a clause that starts a
    /// statement.
    input: Box<dyn Operator>,
    /// The input columns passed on: the planner's hidden expression columns
    /// past them are not.
    input_width: usize,
    /// What to create for each row, in order.
    steps: Vec<CreateStep>,
    /// Evaluates the computed property values of each step.
    expressions: Vec<PropertyExpressions>,
    /// The MERGE pattern the steps create, claimed for each row before any
    /// of them runs; `None` for an INSERT or CREATE.
    claim: Option<Vec<super::merge_claim::ClaimSource>>,
}

impl CreateOperator {
    /// Creates an operator that runs `steps` for each row of `input`,
    /// passing on its first `input_width` columns and a column per node and
    /// named edge it creates.
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Box<dyn Operator>,
        input_width: usize,
        steps: Vec<CreateStep>,
    ) -> Self {
        let expressions = steps
            .iter()
            .map(|_| PropertyExpressions::default())
            .collect();
        Self {
            writer: writer.into(),
            input,
            input_width,
            steps,
            expressions,
            claim: None,
        }
    }

    /// Makes the steps the create branch of a MERGE of the pattern `claim`
    /// lists, in path order: for each row the operator resolves every step's
    /// properties once, claims the pattern's key with those values (see
    /// [`GraphWriter::claim_pattern`]), then creates with the same values. A
    /// row whose bound node is null claims nothing, so the create's own error
    /// comes out. The steps' properties read the input columns only.
    #[must_use]
    pub fn with_claim(mut self, claim: Vec<super::merge_claim::ClaimSource>) -> Self {
        self.claim = Some(claim);
        self
    }

    /// The key of the claimed pattern for `row` of `chunk`, from the values
    /// `resolved` (step by step, `rows` per step); `None` when a bound node is null or a
    /// value is not equal to itself.
    fn claim_key<'s>(
        &'s self,
        claim: &[super::merge_claim::ClaimSource],
        resolved: &'s [Vec<(String, Value)>],
        rows: usize,
        chunk: &DataChunk,
        row: usize,
    ) -> Result<Option<super::merge_claim::PatternKey<'s>>, OperatorError> {
        use super::merge_claim::{ClaimSource, PatternKey};
        let not_a = |kind: &str, step: usize| {
            OperatorError::Internal(format!("a MERGE claim names step {step}, not a {kind}"))
        };
        let mut builder = PatternKey::builder();
        for source in claim {
            match *source {
                ClaimSource::Bound(column) => {
                    let Some(id) = chunk.column(column).and_then(|ids| ids.get_node_id(row)) else {
                        return Ok(None);
                    };
                    builder.bound_node(id);
                }
                ClaimSource::Node(step) => {
                    let Some(CreateStep::Node { labels, .. }) = self.steps.get(step) else {
                        return Err(not_a("node", step));
                    };
                    builder.node(labels, &resolved[step * rows + row]);
                }
                ClaimSource::Relationship { step, direction } => {
                    let Some(CreateStep::Edge { edge_type, .. }) = self.steps.get(step) else {
                        return Err(not_a("relationship", step));
                    };
                    builder.relationship(edge_type, &resolved[step * rows + row], direction);
                }
            }
        }
        Ok(builder.finish())
    }

    /// Provides a search-store handle so computed property values
    /// (`PropertySource::Expression`) can be evaluated.
    #[must_use]
    pub fn with_search_store(mut self, search_store: Arc<dyn GraphStore>) -> Self {
        for expressions in &mut self.expressions {
            expressions.search_store = Some(Arc::clone(&search_store));
        }
        self
    }

    /// Sets the session context used when evaluating computed property values.
    #[must_use]
    pub fn with_session_context(mut self, context: SessionContext) -> Self {
        for expressions in &mut self.expressions {
            expressions.session_context = context.clone();
        }
        self
    }
}

impl Operator for CreateOperator {
    fn next(&mut self) -> OperatorResult {
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        // The passed-on input columns of the selected rows, densely.
        let rows: Vec<usize> = chunk.selected_indices().collect();
        let columns = chunk
            .columns()
            .iter()
            .take(self.input_width)
            .map(|column| {
                let mut passed = ValueVector::with_capacity(column.data_type().clone(), rows.len());
                for &row in &rows {
                    column.copy_row_to(row, &mut passed);
                }
                passed
            })
            .collect();
        let mut out = DataChunk::new(columns);
        out.set_count(rows.len());

        // A MERGE's create branch: every row's values first, then each row's
        // claim, before anything is created with those values.
        let mut resolved = match &self.claim {
            Some(claim) => {
                // One list, step by step, a row's values each.
                let mut resolved = Vec::with_capacity(self.steps.len() * rows.len());
                for (step, expressions) in self.steps.iter().zip(&mut self.expressions) {
                    let properties = match step {
                        CreateStep::Node { properties, .. }
                        | CreateStep::Edge { properties, .. } => properties,
                    };
                    for row in 0..rows.len() {
                        let mut values =
                            expressions.resolve_row(properties, &out, row, &self.writer)?;
                        if let CreateStep::Node { labels, .. } = step {
                            self.writer.store_lists_as_vectors(labels, &mut values);
                        }
                        resolved.push(values);
                    }
                }
                for row in 0..rows.len() {
                    if let Some(key) = self.claim_key(claim, &resolved, rows.len(), &out, row)? {
                        self.writer.claim_pattern(&key)?;
                    }
                }
                Some(resolved)
            }
            None => None,
        };
        let writer = &self.writer;
        let mut values = |index: usize,
                          expressions: &mut PropertyExpressions,
                          properties: &[(String, PropertySource)],
                          out: &DataChunk,
                          row: usize|
         -> Result<Vec<(String, Value)>, OperatorError> {
            match &mut resolved {
                Some(resolved) => Ok(std::mem::take(&mut resolved[index * rows.len() + row])),
                None => expressions.resolve_row(properties, out, row, writer),
            }
        };

        for (index, (step, expressions)) in self.steps.iter().zip(&mut self.expressions).enumerate()
        {
            match step {
                CreateStep::Node { labels, properties } => {
                    let mut ids = ValueVector::with_capacity(LogicalType::Node, rows.len());
                    for row in 0..rows.len() {
                        let properties = values(index, expressions, properties, &out, row)?;
                        ids.push_node_id(self.writer.create_node(labels, properties)?);
                    }
                    out.push_column(ids);
                }
                CreateStep::Edge {
                    from_column,
                    to_column,
                    edge_type,
                    properties,
                    output,
                } => {
                    let mut ids =
                        output.then(|| ValueVector::with_capacity(LogicalType::Edge, rows.len()));
                    for row in 0..rows.len() {
                        let from = NodeId(id_at(&out, *from_column, row, START)?);
                        let to = NodeId(id_at(&out, *to_column, row, END)?);
                        let properties = values(index, expressions, properties, &out, row)?;
                        let edge_id = self.writer.create_edge(from, to, edge_type, properties)?;
                        if let Some(ids) = &mut ids {
                            ids.push_edge_id(edge_id);
                        }
                    }
                    if let Some(ids) = ids {
                        out.push_column(ids);
                    }
                }
            }
        }
        Ok(Some(out))
    }

    fn reset(&mut self) {
        self.input.reset();
    }

    fn name(&self) -> &'static str {
        "Create"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Operator that deletes the nodes and edges of a DELETE clause.
pub struct DeleteOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Input operator.
    input: Box<dyn Operator>,
    /// The columns that hold what a row deletes, nodes or edges.
    columns: Vec<usize>,
    /// Output schema.
    output_schema: Vec<LogicalType>,
    /// Whether to detach (delete connected edges) before deleting.
    detach: bool,
    /// Whether it reads its whole input before it deletes anything.
    at_the_end: bool,
    /// Its rows, once it read them all and deleted what they name.
    rows: Option<VecDeque<DataChunk>>,
    /// What those rows and the deletes they name hold under the statement's
    /// memory (see [`capture`](crate::execution::memory::capture)): bound at
    /// the query memory limit, past the memory limit, so a full database can
    /// still delete (#450), unless [`refusing_past_the_limit`](Self::refusing_past_the_limit).
    memory: crate::execution::memory::OperatorMemory,
}

impl DeleteOperator {
    /// Creates a delete of what `columns` hold, row by row.
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Box<dyn Operator>,
        columns: Vec<usize>,
        output_schema: Vec<LogicalType>,
        detach: bool,
    ) -> Self {
        Self {
            writer: writer.into(),
            input,
            columns,
            output_schema,
            detach,
            at_the_end: false,
            rows: None,
            memory: crate::execution::memory::capture().forced(),
        }
    }

    /// Reads its whole input first, then deletes the edges and then the nodes:
    /// a node goes with the edges any row names, and one with an edge that no
    /// row names is refused.
    #[must_use]
    pub fn deleting_at_the_end(mut self) -> Self {
        self.at_the_end = true;
        self
    }

    /// Counts its rows under the memory limit, refused past it: the delete of
    /// a statement that also writes otherwise (#450).
    #[must_use]
    pub fn refusing_past_the_limit(mut self) -> Self {
        self.memory = crate::execution::memory::capture();
        self
    }

    /// Reads the whole input and deletes what its rows name.
    fn delete_all(&mut self) -> Result<VecDeque<DataChunk>, OperatorError> {
        let mut rows = VecDeque::new();
        let (mut nodes, mut edges) = (Vec::new(), Vec::new());
        while let Some(chunk) = self.input.next()? {
            crate::execution::deadline::check()?;
            self.memory.add_with(|| {
                crate::execution::memory::chunk_bytes(&chunk)
                    + chunk.row_count() * self.columns.len() * size_of::<NodeId>()
            })?;
            for row in chunk.selected_indices() {
                for &column in &self.columns {
                    match target_at(&chunk, column, row, "DELETE")? {
                        Some(Target::Node(id)) => nodes.push(id),
                        Some(Target::Edge(id)) => edges.push(id),
                        None => {}
                    }
                }
            }
            rows.push_back(chunk);
        }
        // A node or edge that several rows name is gone after the first.
        for edges in edges.chunks(DEFAULT_VECTOR_CAPACITY) {
            crate::execution::deadline::check()?;
            for &id in edges {
                self.writer.delete_edge(id)?;
            }
        }
        for nodes in nodes.chunks(DEFAULT_VECTOR_CAPACITY) {
            crate::execution::deadline::check()?;
            for &id in nodes {
                self.writer.delete_node(id, self.detach)?;
            }
        }
        Ok(rows)
    }

    /// The rows of `chunk` with the output's columns, for the next clause.
    fn passed_on(&self, chunk: &DataChunk) -> DataChunk {
        let types = output_types(chunk, chunk.column_count(), &self.output_schema);
        let mut builder = DataChunkBuilder::with_capacity(&types, chunk.row_count());
        for row in chunk.selected_indices() {
            copy_columns(chunk, row, &mut builder, chunk.column_count());
            builder.advance_row();
        }
        builder.finish()
    }
}

impl Operator for DeleteOperator {
    fn next(&mut self) -> OperatorResult {
        if self.at_the_end {
            if self.rows.is_none() {
                self.rows = Some(self.delete_all()?);
            }
            let chunk = self.rows.as_mut().and_then(VecDeque::pop_front);
            return Ok(chunk.map(|chunk| self.passed_on(&chunk)));
        }
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        for row in chunk.selected_indices() {
            for &column in &self.columns {
                match target_at(&chunk, column, row, "DELETE")? {
                    Some(Target::Node(id)) => self.writer.delete_node(id, self.detach)?,
                    Some(Target::Edge(id)) => self.writer.delete_edge(id)?,
                    None => false,
                };
            }
        }
        Ok(Some(self.passed_on(&chunk)))
    }

    fn reset(&mut self) {
        self.input.reset();
        self.rows = None;
        self.memory.clear();
    }

    fn name(&self) -> &'static str {
        "Delete"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Operator that adds labels to nodes.
pub struct AddLabelOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Child operator providing nodes.
    input: Box<dyn Operator>,
    /// Column index containing node IDs.
    node_column: usize,
    /// Labels to add.
    labels: Vec<String>,
    /// Output schema.
    output_schema: Vec<LogicalType>,
    /// Column index for the update count (last column).
    count_column: usize,
}

impl AddLabelOperator {
    /// Creates a new add label operator.
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Box<dyn Operator>,
        node_column: usize,
        labels: Vec<String>,
        output_schema: Vec<LogicalType>,
    ) -> Self {
        let count_column = output_schema.len() - 1;
        Self {
            writer: writer.into(),
            input,
            node_column,
            labels,
            count_column,
            output_schema,
        }
    }
}

impl Operator for AddLabelOperator {
    fn next(&mut self) -> OperatorResult {
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        let types = output_types(&chunk, chunk.column_count(), &self.output_schema);
        let mut builder = DataChunkBuilder::with_capacity(&types, chunk.row_count());

        for row in chunk.selected_indices() {
            let added = match target_at(&chunk, self.node_column, row, "node")? {
                Some(target) => self
                    .writer
                    .add_labels(target.node("a label")?, &self.labels)?,
                None => 0,
            };

            copy_columns(&chunk, row, &mut builder, chunk.column_count());
            if let Some(dst) = builder.column_mut(self.count_column) {
                dst.push_value(Value::Int64(i64::try_from(added).unwrap_or(i64::MAX)));
            }
            builder.advance_row();
        }

        Ok(Some(builder.finish()))
    }

    fn reset(&mut self) {
        self.input.reset();
    }

    fn name(&self) -> &'static str {
        "AddLabel"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Operator that removes labels from nodes.
pub struct RemoveLabelOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Child operator providing nodes.
    input: Box<dyn Operator>,
    /// Column index containing node IDs.
    node_column: usize,
    /// Labels to remove.
    labels: Vec<String>,
    /// Output schema.
    output_schema: Vec<LogicalType>,
    /// Column index for the update count (last column).
    count_column: usize,
}

impl RemoveLabelOperator {
    /// Creates a new remove label operator.
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Box<dyn Operator>,
        node_column: usize,
        labels: Vec<String>,
        output_schema: Vec<LogicalType>,
    ) -> Self {
        let count_column = output_schema.len() - 1;
        Self {
            writer: writer.into(),
            input,
            node_column,
            labels,
            count_column,
            output_schema,
        }
    }
}

impl Operator for RemoveLabelOperator {
    fn next(&mut self) -> OperatorResult {
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        let types = output_types(&chunk, chunk.column_count(), &self.output_schema);
        let mut builder = DataChunkBuilder::with_capacity(&types, chunk.row_count());

        for row in chunk.selected_indices() {
            let removed = match target_at(&chunk, self.node_column, row, "node")? {
                Some(target) => self
                    .writer
                    .remove_labels(target.node("a label")?, &self.labels)?,
                None => 0,
            };

            copy_columns(&chunk, row, &mut builder, chunk.column_count());
            if let Some(dst) = builder.column_mut(self.count_column) {
                dst.push_value(Value::Int64(i64::try_from(removed).unwrap_or(i64::MAX)));
            }
            builder.advance_row();
        }

        Ok(Some(builder.finish()))
    }

    fn reset(&mut self) {
        self.input.reset();
    }

    fn name(&self) -> &'static str {
        "RemoveLabel"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Operator that sets properties on nodes or edges.
///
/// This operator reads node/edge IDs from a column and sets the
/// specified properties on each entity.
pub struct SetPropertyOperator {
    /// Validated, versioned writes.
    writer: GraphWriter,
    /// Child operator providing entities.
    input: Box<dyn Operator>,
    /// Column index containing entity IDs (node or edge).
    entity_column: usize,
    /// Properties to set (name -> source).
    properties: Vec<(String, PropertySource)>,
    /// Output schema.
    output_schema: Vec<LogicalType>,
    /// Whether to replace all properties (true) or merge (false) for map assignments.
    replace: bool,
}

impl SetPropertyOperator {
    /// Creates a new set property operator for the nodes and edges in
    /// `entity_column`.
    pub fn new(
        writer: impl Into<GraphWriter>,
        input: Box<dyn Operator>,
        entity_column: usize,
        properties: Vec<(String, PropertySource)>,
        output_schema: Vec<LogicalType>,
    ) -> Self {
        Self {
            writer: writer.into(),
            input,
            entity_column,
            properties,
            output_schema,
            replace: false,
        }
    }

    /// Sets whether this operator replaces all properties (for map assignment).
    pub fn with_replace(mut self, replace: bool) -> Self {
        self.replace = replace;
        self
    }
}

impl Operator for SetPropertyOperator {
    fn next(&mut self) -> OperatorResult {
        let Some(chunk) = self.input.next()? else {
            return Ok(None);
        };
        let types = output_types(&chunk, chunk.column_count(), &self.output_schema);
        let mut builder = DataChunkBuilder::with_capacity(&types, chunk.row_count());

        for row in chunk.selected_indices() {
            if let Some(target) = target_at(&chunk, self.entity_column, row, "entity")? {
                let assignments: Vec<(String, Value)> = self
                    .properties
                    .iter()
                    .map(|(name, source)| {
                        Ok((name.clone(), source.resolve(&chunk, row, &self.writer)?))
                    })
                    .collect::<Result<_, OperatorError>>()?;
                match target {
                    Target::Node(id) => {
                        self.writer
                            .set_node_properties(id, &assignments, self.replace)?;
                    }
                    Target::Edge(id) => {
                        self.writer
                            .set_edge_properties(id, &assignments, self.replace)?;
                    }
                }
            }

            copy_columns(&chunk, row, &mut builder, chunk.column_count());
            builder.advance_row();
        }

        Ok(Some(builder.finish()))
    }

    fn reset(&mut self) {
        self.input.reset();
    }

    fn name(&self) -> &'static str {
        "SetProperty"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::DataChunk;
    use crate::execution::chunk::DataChunkBuilder;
    use crate::graph::rowgroup::RowGroupStore;
    use grafeo_common::types::ReadView;
    use grafeo_common::types::{EpochId, TransactionId};

    // ── Helpers ────────────────────────────────────────────────────

    fn create_test_store() -> Arc<RowGroupStore> {
        Arc::new(RowGroupStore::new())
    }

    struct MockInput {
        chunk: Option<DataChunk>,
    }

    impl MockInput {
        fn boxed(chunk: DataChunk) -> Box<Self> {
            Box::new(Self { chunk: Some(chunk) })
        }
    }

    impl Operator for MockInput {
        fn next(&mut self) -> OperatorResult {
            Ok(self.chunk.take())
        }
        fn reset(&mut self) {}
        fn name(&self) -> &'static str {
            "MockInput"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    struct EmptyInput;
    impl Operator for EmptyInput {
        fn next(&mut self) -> OperatorResult {
            Ok(None)
        }
        fn reset(&mut self) {}
        fn name(&self) -> &'static str {
            "EmptyInput"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    fn node_id_chunk(ids: &[NodeId]) -> DataChunk {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        for id in ids {
            builder.column_mut(0).unwrap().push_node_id(*id);
            builder.advance_row();
        }
        builder.finish()
    }

    fn edge_id_chunk(ids: &[EdgeId]) -> DataChunk {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Edge]);
        for id in ids {
            builder.column_mut(0).unwrap().push_edge_id(*id);
            builder.advance_row();
        }
        builder.finish()
    }

    // ── CreateNodeOperator ──────────────────────────────────────

    #[test]
    fn test_create_node_standalone() {
        let store = create_test_store();

        let mut op = CreateNodeOperator::new(
            Arc::clone(&store),
            None,
            vec!["Person".to_string()],
            vec![(
                "name".to_string(),
                PropertySource::Constant(Value::String("Alix".into())),
            )],
            vec![LogicalType::Int64],
            0,
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);

        // Second call should return None (standalone executes once)
        assert!(op.next().unwrap().is_none());

        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 1);
    }

    #[test]
    // reason: test IDs are small sequential counters
    #[allow(clippy::cast_possible_wrap)]
    fn test_create_edge() {
        let store = create_test_store();

        let node1 = store.create_node(&["Person"]);
        let node2 = store.create_node(&["Person"]);

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(node1);
        builder.column_mut(1).unwrap().push_node_id(node2);
        builder.advance_row();

        let mut op = CreateEdgeOperator::new(
            Arc::clone(&store),
            MockInput::boxed(builder.finish()),
            0,
            1,
            "KNOWS".to_string(),
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        let _chunk = op.next().unwrap().unwrap();
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 1);
    }

    #[test]
    fn test_delete_node() {
        let store = create_test_store();

        let node_id = store.create_node(&["Person"]);
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 1);

        let mut op = DeleteOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node_id])),
            vec![0],
            vec![LogicalType::Node],
            false,
        );

        let chunk = op.next().unwrap().unwrap();
        // Pass-through: output row contains the original node ID
        assert_eq!(chunk.row_count(), 1);
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 0);
    }

    // ── DeleteOperator, edges ────────────────────────────────────

    #[test]
    fn test_delete_edge() {
        let store = create_test_store();

        let n1 = store.create_node(&["Person"]);
        let n2 = store.create_node(&["Person"]);
        let eid = store.create_edge(n1, n2, "KNOWS");
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 1);

        let mut op = DeleteOperator::new(
            Arc::clone(&store),
            MockInput::boxed(edge_id_chunk(&[eid])),
            vec![0],
            vec![LogicalType::Node],
            false,
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 0);
    }

    #[test]
    fn test_delete_edge_no_input_returns_none() {
        let store = create_test_store();

        let mut op = DeleteOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            vec![0],
            vec![LogicalType::Int64],
            false,
        );

        assert!(op.next().unwrap().is_none());
    }

    #[test]
    fn test_delete_multiple_edges() {
        let store = create_test_store();

        let n1 = store.create_node(&["N"]);
        let n2 = store.create_node(&["N"]);
        let e1 = store.create_edge(n1, n2, "R");
        let e2 = store.create_edge(n2, n1, "S");
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 2);

        let mut op = DeleteOperator::new(
            Arc::clone(&store),
            MockInput::boxed(edge_id_chunk(&[e1, e2])),
            vec![0],
            vec![LogicalType::Node],
            false,
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 2);
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 0);
    }

    // ── DeleteOperator at the end ────────────────────────────────

    /// The node in the first row, the edge that leaves it in the second.
    fn node_then_edge(node: NodeId, edge: EdgeId) -> Box<dyn Operator> {
        let mut builder = DataChunkBuilder::with_capacity(&[LogicalType::Any], 2);
        for value in [Value::NodeRef(node), Value::EdgeRef(edge)] {
            builder.column_mut(0).unwrap().push_value(value);
            builder.advance_row();
        }
        MockInput::boxed(builder.finish())
    }

    #[test]
    fn a_node_goes_with_an_edge_of_a_later_row() {
        for at_the_end in [false, true] {
            let store = create_test_store();
            let (vincent, jules) = (store.create_node(&["P"]), store.create_node(&["P"]));
            let edge = store.create_edge(vincent, jules, "KNOWS");
            let mut op = DeleteOperator::new(
                Arc::clone(&store),
                node_then_edge(vincent, edge),
                vec![0],
                vec![LogicalType::Any],
                false,
            );
            if at_the_end {
                op = op.deleting_at_the_end();
                let chunk = op.next().unwrap().unwrap();
                assert_eq!(chunk.row_count(), 2, "its rows come back");
                assert!(op.next().unwrap().is_none());
                assert_eq!(store.node_count(ReadView::latest()).unwrap(), 1);
                assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 0);
            } else {
                // Row by row the edge still exists at the node's row.
                assert!(matches!(
                    op.next(),
                    Err(OperatorError::ConstraintViolation(..))
                ));
            }
        }
    }

    // ── DeleteOperator with DETACH ───────────────────────────────

    #[test]
    fn test_delete_node_detach() {
        let store = create_test_store();

        let n1 = store.create_node(&["Person"]);
        let n2 = store.create_node(&["Person"]);
        store.create_edge(n1, n2, "KNOWS");
        store.create_edge(n2, n1, "FOLLOWS");
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 2);

        let mut op = DeleteOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[n1])),
            vec![0],
            vec![LogicalType::Node],
            true, // detach = true
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 1);
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 0); // edges detached
    }

    // ── AddLabelOperator ─────────────────────────────────────────

    #[test]
    fn test_add_label() {
        let store = create_test_store();

        let node = store.create_node(&["Person"]);

        let mut op = AddLabelOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec!["Employee".to_string()],
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        let chunk = op.next().unwrap().unwrap();
        let updated = chunk.column(1).unwrap().get_int64(0).unwrap();
        assert_eq!(updated, 1);

        // Verify label was added
        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        let labels: Vec<&str> = node_data.labels.iter().map(|l| l.as_ref()).collect();
        assert!(labels.contains(&"Person"));
        assert!(labels.contains(&"Employee"));
    }

    #[test]
    fn test_add_multiple_labels() {
        let store = create_test_store();

        let node = store.create_node(&["Base"]);

        let mut op = AddLabelOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec!["LabelA".to_string(), "LabelB".to_string()],
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        let chunk = op.next().unwrap().unwrap();
        let updated = chunk.column(1).unwrap().get_int64(0).unwrap();
        assert_eq!(updated, 2); // 2 labels added

        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        let labels: Vec<&str> = node_data.labels.iter().map(|l| l.as_ref()).collect();
        assert!(labels.contains(&"LabelA"));
        assert!(labels.contains(&"LabelB"));
    }

    #[test]
    fn test_add_label_no_input_returns_none() {
        let store = create_test_store();

        let mut op = AddLabelOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec!["Foo".to_string()],
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        assert!(op.next().unwrap().is_none());
    }

    // ── RemoveLabelOperator ──────────────────────────────────────

    #[test]
    fn test_remove_label() {
        let store = create_test_store();

        let node = store.create_node(&["Person", "Employee"]);

        let mut op = RemoveLabelOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec!["Employee".to_string()],
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        let chunk = op.next().unwrap().unwrap();
        let updated = chunk.column(1).unwrap().get_int64(0).unwrap();
        assert_eq!(updated, 1);

        // Verify label was removed
        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        let labels: Vec<&str> = node_data.labels.iter().map(|l| l.as_ref()).collect();
        assert!(labels.contains(&"Person"));
        assert!(!labels.contains(&"Employee"));
    }

    #[test]
    fn test_remove_nonexistent_label() {
        let store = create_test_store();

        let node = store.create_node(&["Person"]);

        let mut op = RemoveLabelOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec!["NonExistent".to_string()],
            vec![LogicalType::Int64, LogicalType::Int64],
        );

        let chunk = op.next().unwrap().unwrap();
        let updated = chunk.column(1).unwrap().get_int64(0).unwrap();
        assert_eq!(updated, 0); // nothing removed
    }

    // ── SetPropertyOperator ──────────────────────────────────────

    #[test]
    fn test_set_node_property_constant() {
        let store = create_test_store();

        let node = store.create_node(&["Person"]);

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec![(
                "name".to_string(),
                PropertySource::Constant(Value::String("Alix".into())),
            )],
            vec![LogicalType::Int64],
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);

        // Verify property was set
        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        assert_eq!(
            node_data
                .properties
                .get(&grafeo_common::types::PropertyKey::new("name")),
            Some(&Value::String("Alix".into()))
        );
    }

    #[test]
    // reason: test IDs are small sequential counters
    #[allow(clippy::cast_possible_wrap)]
    fn test_set_node_property_from_column() {
        let store = create_test_store();

        let node = store.create_node(&["Person"]);

        // Input: column 0 = node ID, column 1 = property value
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::String]);
        builder.column_mut(0).unwrap().push_node_id(node);
        builder
            .column_mut(1)
            .unwrap()
            .push_value(Value::String("Gus".into()));
        builder.advance_row();

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(builder.finish()),
            0,
            vec![("name".to_string(), PropertySource::Column(1))],
            vec![LogicalType::Int64, LogicalType::String],
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);

        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        assert_eq!(
            node_data
                .properties
                .get(&grafeo_common::types::PropertyKey::new("name")),
            Some(&Value::String("Gus".into()))
        );
    }

    #[test]
    fn test_set_edge_property() {
        let store = create_test_store();

        let n1 = store.create_node(&["N"]);
        let n2 = store.create_node(&["N"]);
        let eid = store.create_edge(n1, n2, "KNOWS");

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(edge_id_chunk(&[eid])),
            0,
            vec![(
                "weight".to_string(),
                PropertySource::Constant(Value::Float64(0.75)),
            )],
            vec![LogicalType::Int64],
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);

        let edge_data = store.edge(eid, ReadView::latest()).unwrap().unwrap();
        assert_eq!(
            edge_data
                .properties
                .get(&grafeo_common::types::PropertyKey::new("weight")),
            Some(&Value::Float64(0.75))
        );
    }

    #[test]
    fn test_set_multiple_properties() {
        let store = create_test_store();

        let node = store.create_node(&["Person"]);

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec![
                (
                    "name".to_string(),
                    PropertySource::Constant(Value::String("Alix".into())),
                ),
                (
                    "age".to_string(),
                    PropertySource::Constant(Value::Int64(30)),
                ),
            ],
            vec![LogicalType::Int64],
        );

        op.next().unwrap().unwrap();

        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        assert_eq!(
            node_data
                .properties
                .get(&grafeo_common::types::PropertyKey::new("name")),
            Some(&Value::String("Alix".into()))
        );
        assert_eq!(
            node_data
                .properties
                .get(&grafeo_common::types::PropertyKey::new("age")),
            Some(&Value::Int64(30))
        );
    }

    #[test]
    fn test_set_property_no_input_returns_none() {
        let store = create_test_store();

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec![("x".to_string(), PropertySource::Constant(Value::Int64(1)))],
            vec![LogicalType::Int64],
        );

        assert!(op.next().unwrap().is_none());
    }

    // ── Error paths ──────────────────────────────────────────────

    #[test]
    fn test_delete_node_without_detach_errors_when_edges_exist() {
        let store = create_test_store();

        let n1 = store.create_node(&["Person"]);
        let n2 = store.create_node(&["Person"]);
        store.create_edge(n1, n2, "KNOWS");

        let mut op = DeleteOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[n1])),
            vec![0],
            vec![LogicalType::Int64],
            false, // no detach
        );

        let err = op.next().unwrap_err();
        match err {
            OperatorError::ConstraintViolation(_, msg) => {
                assert!(msg.contains("connected edge"), "unexpected message: {msg}");
            }
            other => panic!("expected ConstraintViolation, got {other:?}"),
        }
        // Node should still exist
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 2);
    }

    // ── CreateNodeOperator with input ───────────────────────────

    #[test]
    fn test_create_node_with_input_operator() {
        let store = create_test_store();

        // Seed node to provide input rows
        let existing = store.create_node(&["Seed"]);

        let mut op = CreateNodeOperator::new(
            Arc::clone(&store),
            Some(MockInput::boxed(node_id_chunk(&[existing]))),
            vec!["Created".to_string()],
            vec![(
                "source".to_string(),
                PropertySource::Constant(Value::String("from_input".into())),
            )],
            vec![LogicalType::Int64, LogicalType::Int64], // input col + output col
            1,                                            // output column for new node ID
        );

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);

        // Should have created one new node (2 total: Seed + Created)
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 2);

        // Exhausted
        assert!(op.next().unwrap().is_none());
    }

    // ── CreateEdgeOperator with properties and output column ────

    #[test]
    // reason: test IDs are small sequential counters
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    fn test_create_edge_with_properties_and_output_column() {
        let store = create_test_store();

        let n1 = store.create_node(&["Person"]);
        let n2 = store.create_node(&["Person"]);

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(n1);
        builder.column_mut(1).unwrap().push_node_id(n2);
        builder.advance_row();

        let mut op = CreateEdgeOperator::new(
            Arc::clone(&store),
            MockInput::boxed(builder.finish()),
            0,
            1,
            "KNOWS".to_string(),
            vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
        )
        .with_properties(vec![(
            "since".to_string(),
            PropertySource::Constant(Value::Int64(2024)),
        )])
        .with_output_column(2);

        let chunk = op.next().unwrap().unwrap();
        assert_eq!(chunk.row_count(), 1);
        assert_eq!(store.edge_count(ReadView::latest()).unwrap(), 1);

        // Verify the output chunk contains the edge in column 2, as an edge
        // (whatever type the planner declared for it)
        assert_eq!(chunk.column_types()[2], LogicalType::Edge);
        let edge_id = chunk
            .column(2)
            .and_then(|c| c.get_edge_id(0))
            .expect("edge ID should be in output column 2");

        // Verify the edge has the property
        let edge = store
            .edge(edge_id, ReadView::latest())
            .unwrap()
            .expect("edge should exist");
        assert_eq!(
            edge.properties
                .get(&grafeo_common::types::PropertyKey::new("since")),
            Some(&Value::Int64(2024))
        );
    }

    // ── SetPropertyOperator with map replacement ────────────────

    #[test]
    fn test_set_property_map_replace() {
        use std::collections::BTreeMap;

        let store = create_test_store();

        let node = store.create_node(&["Person"]);
        store.set_node_property(node, "old_prop", Value::String("should_be_removed".into()));

        let mut map = BTreeMap::new();
        map.insert(PropertyKey::new("new_key"), Value::String("new_val".into()));

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec![(
                "*".to_string(),
                PropertySource::Constant(Value::Map(Arc::new(map))),
            )],
            vec![LogicalType::Int64],
        )
        .with_replace(true);

        op.next().unwrap().unwrap();

        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        // Old property should be gone
        assert!(
            node_data
                .properties
                .get(&PropertyKey::new("old_prop"))
                .is_none()
        );
        // New property should exist
        assert_eq!(
            node_data.properties.get(&PropertyKey::new("new_key")),
            Some(&Value::String("new_val".into()))
        );
    }

    // ── SetPropertyOperator with map merge (no replace) ─────────

    #[test]
    fn test_set_property_map_merge() {
        use std::collections::BTreeMap;

        let store = create_test_store();

        let node = store.create_node(&["Person"]);
        store.set_node_property(node, "existing", Value::Int64(42));

        let mut map = BTreeMap::new();
        map.insert(PropertyKey::new("added"), Value::String("hello".into()));

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(node_id_chunk(&[node])),
            0,
            vec![(
                "*".to_string(),
                PropertySource::Constant(Value::Map(Arc::new(map))),
            )],
            vec![LogicalType::Int64],
        ); // replace defaults to false

        op.next().unwrap().unwrap();

        let node_data = store.node(node, ReadView::latest()).unwrap().unwrap();
        // Existing property should still be there
        assert_eq!(
            node_data.properties.get(&PropertyKey::new("existing")),
            Some(&Value::Int64(42))
        );
        // New property should also exist
        assert_eq!(
            node_data.properties.get(&PropertyKey::new("added")),
            Some(&Value::String("hello".into()))
        );
    }

    // ── PropertySource::PropertyAccess ──────────────────────────

    #[test]
    // reason: test IDs are small sequential counters
    #[allow(clippy::cast_possible_wrap)]
    fn test_property_source_property_access() {
        let store = create_test_store();

        let source_node = store.create_node(&["Source"]);
        store.set_node_property(source_node, "name", Value::String("Alix".into()));

        let target_node = store.create_node(&["Target"]);

        // Build chunk: col 0 = source node ID (Node type for PropertyAccess), col 1 = target node ID
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(source_node);
        builder.column_mut(1).unwrap().push_node_id(target_node);
        builder.advance_row();

        let mut op = SetPropertyOperator::new(
            Arc::clone(&store),
            MockInput::boxed(builder.finish()),
            1, // entity column = target node
            vec![(
                "copied_name".to_string(),
                PropertySource::PropertyAccess {
                    column: 0,
                    property: "name".to_string(),
                },
            )],
            vec![LogicalType::Node, LogicalType::Int64],
        );

        op.next().unwrap().unwrap();

        let target_data = store
            .node(target_node, ReadView::latest())
            .unwrap()
            .unwrap();
        assert_eq!(
            target_data.properties.get(&PropertyKey::new("copied_name")),
            Some(&Value::String("Alix".into()))
        );
    }

    // ── ConstraintValidator integration ─────────────────────────

    #[test]
    fn test_create_node_with_constraint_validator() {
        let store = create_test_store();

        struct RejectAgeValidator;
        impl ConstraintValidator for RejectAgeValidator {
            fn validate_node_property(
                &self,
                _labels: &[String],
                key: &str,
                _value: &Value,
            ) -> Result<(), OperatorError> {
                if key == "forbidden" {
                    return Err(OperatorError::schema_violation(
                        "property 'forbidden' is not allowed".to_string(),
                    ));
                }
                Ok(())
            }
            fn validate_node_complete(
                &self,
                _labels: &[String],
                _properties: &[(String, Value)],
            ) -> Result<(), OperatorError> {
                Ok(())
            }
            fn check_unique_node_property(
                &self,
                _labels: &[String],
                _key: &str,
                _value: &Value,
                _: Option<NodeId>,
            ) -> Result<(), OperatorError> {
                Ok(())
            }
            fn validate_edge_property(
                &self,
                _edge_type: &str,
                _key: &str,
                _value: &Value,
            ) -> Result<(), OperatorError> {
                Ok(())
            }
            fn validate_edge_complete(
                &self,
                _edge_type: &str,
                _properties: &[(String, Value)],
            ) -> Result<(), OperatorError> {
                Ok(())
            }
        }

        // Valid property should succeed
        let mut op = CreateNodeOperator::new(
            GraphWriter::immediate(Arc::clone(&store)).with_validator(Arc::new(RejectAgeValidator)),
            None,
            vec!["Thing".to_string()],
            vec![(
                "name".to_string(),
                PropertySource::Constant(Value::String("ok".into())),
            )],
            vec![LogicalType::Int64],
            0,
        );

        assert!(op.next().is_ok());
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 1);

        // Forbidden property should fail
        let mut op = CreateNodeOperator::new(
            GraphWriter::immediate(Arc::clone(&store)).with_validator(Arc::new(RejectAgeValidator)),
            None,
            vec!["Thing".to_string()],
            vec![(
                "forbidden".to_string(),
                PropertySource::Constant(Value::Int64(1)),
            )],
            vec![LogicalType::Int64],
            0,
        );

        let err = op.next().unwrap_err();
        assert!(matches!(err, OperatorError::ConstraintViolation(..)));
        // Node count should still be 2 (the node is created before validation, but the error
        // propagates - this tests the validation logic fires)
    }

    // ── Reset behavior ──────────────────────────────────────────

    #[test]
    fn test_create_node_reset_allows_re_execution() {
        let store = create_test_store();

        let mut op = CreateNodeOperator::new(
            Arc::clone(&store),
            None,
            vec!["Person".to_string()],
            vec![],
            vec![LogicalType::Int64],
            0,
        );

        // First execution
        assert!(op.next().unwrap().is_some());
        assert!(op.next().unwrap().is_none());

        // Reset and re-execute
        op.reset();
        assert!(op.next().unwrap().is_some());

        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 2);
    }

    // ── Operator name() ──────────────────────────────────────────

    #[test]
    fn test_operator_names() {
        let store = create_test_store();

        let op = CreateNodeOperator::new(
            Arc::clone(&store),
            None,
            vec![],
            vec![],
            vec![LogicalType::Int64],
            0,
        );
        assert_eq!(op.name(), "CreateNode");

        let op = CreateEdgeOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            1,
            "R".to_string(),
            vec![LogicalType::Int64],
        );
        assert_eq!(op.name(), "CreateEdge");

        let op = DeleteOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            vec![0],
            vec![LogicalType::Int64],
            false,
        );
        assert_eq!(op.name(), "Delete");

        let op = AddLabelOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec!["L".to_string()],
            vec![LogicalType::Int64],
        );
        assert_eq!(op.name(), "AddLabel");

        let op = RemoveLabelOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec!["L".to_string()],
            vec![LogicalType::Int64],
        );
        assert_eq!(op.name(), "RemoveLabel");

        let op = SetPropertyOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec![],
            vec![LogicalType::Int64],
        );
        assert_eq!(op.name(), "SetProperty");
    }

    // ── into_any() coverage ─────────────────────────────────────

    #[test]
    fn test_create_node_into_any() {
        let store = create_test_store();
        let op = CreateNodeOperator::new(
            Arc::clone(&store),
            None,
            vec!["Person".to_string()],
            vec![],
            vec![LogicalType::Int64],
            0,
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<CreateNodeOperator>().is_ok());
    }

    #[test]
    fn test_create_edge_into_any() {
        let store = create_test_store();
        let op = CreateEdgeOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            1,
            "KNOWS".to_string(),
            vec![LogicalType::Int64],
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<CreateEdgeOperator>().is_ok());
    }

    #[test]
    fn test_delete_into_any() {
        let store = create_test_store();
        let op = DeleteOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            vec![0],
            vec![LogicalType::Int64],
            false,
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<DeleteOperator>().is_ok());
    }

    #[test]
    fn test_add_label_into_any() {
        let store = create_test_store();
        let op = AddLabelOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec!["Label".to_string()],
            vec![LogicalType::Int64],
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<AddLabelOperator>().is_ok());
    }

    #[test]
    fn test_remove_label_into_any() {
        let store = create_test_store();
        let op = RemoveLabelOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec!["Label".to_string()],
            vec![LogicalType::Int64],
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<RemoveLabelOperator>().is_ok());
    }

    #[test]
    fn test_set_property_into_any() {
        let store = create_test_store();
        let op = SetPropertyOperator::new(
            Arc::clone(&store),
            Box::new(EmptyInput),
            0,
            vec![],
            vec![LogicalType::Int64],
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<SetPropertyOperator>().is_ok());
    }

    // ── ConstraintValidator default methods ──────────────────────

    /// A minimal validator that implements only the required methods,
    /// relying on defaults for the optional ones.
    struct MinimalValidator;

    impl ConstraintValidator for MinimalValidator {
        fn validate_node_property(
            &self,
            _labels: &[String],
            _key: &str,
            _value: &Value,
        ) -> Result<(), OperatorError> {
            Ok(())
        }
        fn validate_node_complete(
            &self,
            _labels: &[String],
            _properties: &[(String, Value)],
        ) -> Result<(), OperatorError> {
            Ok(())
        }
        fn check_unique_node_property(
            &self,
            _labels: &[String],
            _key: &str,
            _value: &Value,
            _: Option<NodeId>,
        ) -> Result<(), OperatorError> {
            Ok(())
        }
        fn validate_edge_property(
            &self,
            _edge_type: &str,
            _key: &str,
            _value: &Value,
        ) -> Result<(), OperatorError> {
            Ok(())
        }
        fn validate_edge_complete(
            &self,
            _edge_type: &str,
            _properties: &[(String, Value)],
        ) -> Result<(), OperatorError> {
            Ok(())
        }
    }

    #[test]
    fn test_constraint_validator_default_node_labels_allowed() {
        let v = MinimalValidator;
        assert!(
            v.validate_node_labels_allowed(&["Person".to_string(), "Actor".to_string()])
                .is_ok()
        );
    }

    #[test]
    fn test_constraint_validator_default_edge_type_allowed() {
        let v = MinimalValidator;
        assert!(v.validate_edge_type_allowed("KNOWS").is_ok());
    }

    #[test]
    fn test_constraint_validator_default_edge_endpoints() {
        let v = MinimalValidator;
        assert!(
            v.validate_edge_endpoints("KNOWS", &["Person".to_string()], &["Person".to_string()],)
                .is_ok()
        );
    }

    #[test]
    fn test_constraint_validator_default_inject_defaults() {
        let v = MinimalValidator;
        let mut props = vec![("name".to_string(), Value::String("Alix".into()))];
        v.inject_defaults(&["Person".to_string()], &mut props);
        // Default impl is a no-op
        assert_eq!(props.len(), 1);
    }

    // ── PropertySource tests ────────────────────────────────────

    #[test]
    fn test_property_source_column() {
        let writer = GraphWriter::immediate(create_test_store());
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(42);
        builder.advance_row();
        let chunk = builder.finish();

        let src = PropertySource::Column(0);
        assert_eq!(src.resolve(&chunk, 0, &writer).unwrap(), Value::Int64(42));
    }

    #[test]
    fn test_property_source_constant() {
        let writer = GraphWriter::immediate(create_test_store());
        let chunk = DataChunk::empty();

        let src = PropertySource::Constant(Value::String("hello".into()));
        assert_eq!(
            src.resolve(&chunk, 0, &writer).unwrap(),
            Value::String("hello".into()),
        );
    }

    #[test]
    fn test_property_source_column_out_of_bounds() {
        let writer = GraphWriter::immediate(create_test_store());
        let chunk = DataChunk::empty();

        let src = PropertySource::Column(99);
        assert_eq!(src.resolve(&chunk, 0, &writer).unwrap(), Value::Null);
    }

    #[test]
    fn test_property_source_property_access_from_map() {
        let writer = GraphWriter::immediate(create_test_store());
        let mut map = std::collections::BTreeMap::new();
        map.insert(PropertyKey::new("age"), Value::Int64(30));

        let mut builder = DataChunkBuilder::new(&[LogicalType::Any]);
        builder
            .column_mut(0)
            .unwrap()
            .push_value(Value::Map(Arc::new(map)));
        builder.advance_row();
        let chunk = builder.finish();

        let src = PropertySource::PropertyAccess {
            column: 0,
            property: "age".to_string(),
        };
        assert_eq!(src.resolve(&chunk, 0, &writer).unwrap(), Value::Int64(30));
    }

    #[test]
    fn test_property_source_property_access_missing_column() {
        let writer = GraphWriter::immediate(create_test_store());
        let chunk = DataChunk::empty();

        let src = PropertySource::PropertyAccess {
            column: 99,
            property: "name".to_string(),
        };
        assert_eq!(src.resolve(&chunk, 0, &writer).unwrap(), Value::Null);
    }

    /// A property of a node or edge the writer's transaction created, not
    /// yet committed, reads as that transaction sees it, not as missing.
    #[test]
    fn a_property_access_reads_what_its_transaction_wrote() {
        let store = create_test_store();
        let writer =
            GraphWriter::pending(Arc::clone(&store), TransactionId::new(3), EpochId::INITIAL);
        let alix = writer
            .create_node(
                &["Person".to_string()],
                vec![("age".to_string(), Value::Int64(19))],
            )
            .unwrap();
        let gus = writer
            .create_node(&["Person".to_string()], Vec::new())
            .unwrap();
        let knows = writer
            .create_edge(
                alix,
                gus,
                "KNOWS",
                vec![("since".to_string(), Value::Int64(88))],
            )
            .unwrap();
        assert_eq!(
            store
                .node(alix, ReadView::latest())
                .unwrap()
                .and_then(|node| node.get_property("age").cloned()),
            None,
            "a read outside the transaction does not see its value"
        );
        assert_eq!(
            store
                .edge(knows, ReadView::latest())
                .unwrap()
                .and_then(|edge| edge.get_property("since").cloned()),
            None,
            "a read outside the transaction does not see its value"
        );

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Edge]);
        builder.column_mut(0).unwrap().push_node_id(alix);
        builder.column_mut(1).unwrap().push_edge_id(knows);
        builder.advance_row();
        let chunk = builder.finish();

        let age = PropertySource::PropertyAccess {
            column: 0,
            property: "age".to_string(),
        };
        let since = PropertySource::PropertyAccess {
            column: 1,
            property: "since".to_string(),
        };
        assert_eq!(age.resolve(&chunk, 0, &writer).unwrap(), Value::Int64(19));
        assert_eq!(since.resolve(&chunk, 0, &writer).unwrap(), Value::Int64(88));
    }
}
