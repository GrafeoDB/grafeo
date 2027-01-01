//! Logical query plan representation.
//!
//! The logical plan is the intermediate representation between parsed queries
//! and physical execution. Both GQL and Cypher queries are translated to this
//! common representation.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;

use grafeo_common::types::{STAR, Value};

use crate::auth::ExternalAccess;
use crate::query::planner::common::output_column_name;
pub use grafeo_core::execution::operators::BuiltinFunction;

mod always_bound;
#[cfg(feature = "triple-store")]
pub(crate) use always_bound::BoundSets;
pub(crate) use always_bound::always_bound;
pub use pattern_elements::PatternElements;

mod pattern_elements;
pub(crate) mod subqueries;

mod expression_variables;
pub(crate) use expression_variables::collect_expression_variables;

/// A count expression for SKIP/LIMIT: either a resolved literal or an unresolved parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CountExpr {
    /// A resolved integer count.
    Literal(usize),
    /// An unresolved parameter reference (e.g., `$limit`).
    Parameter(String),
}

impl CountExpr {
    /// Returns the resolved count, or panics if still a parameter reference.
    ///
    /// Call this only after parameter substitution has run.
    ///
    /// # Panics
    ///
    /// Panics if the expression is an unresolved `Parameter` reference.
    pub fn value(&self) -> usize {
        match self {
            Self::Literal(n) => *n,
            Self::Parameter(name) => panic!("Unresolved parameter: ${name}"),
        }
    }

    /// Returns the resolved count, or an error if still a parameter reference.
    ///
    /// # Errors
    ///
    /// Returns an error string if the expression is an unresolved `Parameter`.
    pub fn try_value(&self) -> Result<usize, String> {
        match self {
            Self::Literal(n) => Ok(*n),
            Self::Parameter(name) => Err(format!("Unresolved SKIP/LIMIT parameter: ${name}")),
        }
    }

    /// The count a SKIP or LIMIT value gives, written as a literal or given
    /// as a parameter alike: a non-negative integer. A negative integer is
    /// the negative-limit error (ISO GQL 22G02), any other value an invalid
    /// value type (22G03), with the same message whichever way it came.
    ///
    /// # Errors
    ///
    /// As above.
    pub fn count_of(value: &Value) -> grafeo_common::utils::error::Result<usize> {
        Self::count_in(value, CountClauses::SkipLimit.skip())
    }

    /// [`count_of`](Self::count_of) for the clause named `clause` in its
    /// errors (`OFFSET` in SQL/PGQ, see [`CountClauses`]).
    ///
    /// # Errors
    ///
    /// As [`count_of`](Self::count_of).
    pub fn count_in(value: &Value, clause: &str) -> grafeo_common::utils::error::Result<usize> {
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        match value {
            Value::Int64(n) => usize::try_from(*n).map_err(|_| {
                Error::from(QueryError::new(
                    QueryErrorKind::NegativeLimit,
                    format!("{clause} must be non-negative, got {n}"),
                ))
            }),
            other => Err(Error::from(QueryError::new(
                QueryErrorKind::InvalidValueType,
                format!("{clause} must be an integer, got {other}"),
            ))),
        }
    }

    /// Returns the count as f64 for cardinality estimation (defaults to 10 for unresolved params).
    pub fn estimate(&self) -> f64 {
        match self {
            Self::Literal(n) => *n as f64,
            Self::Parameter(_) => 10.0, // reasonable default for unresolved params
        }
    }
}

impl fmt::Display for CountExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Literal(n) => write!(f, "{n}"),
            Self::Parameter(name) => write!(f, "${name}"),
        }
    }
}

impl From<usize> for CountExpr {
    fn from(n: usize) -> Self {
        Self::Literal(n)
    }
}

impl PartialEq<usize> for CountExpr {
    fn eq(&self, other: &usize) -> bool {
        matches!(self, Self::Literal(n) if n == other)
    }
}

/// What a statement calls its clauses that skip and limit rows, for the
/// errors of their counts: GQL and Cypher write `SKIP` and `LIMIT`, SQL/PGQ
/// `OFFSET` and `LIMIT`. The errors' status and code are the same either
/// way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CountClauses {
    /// `SKIP` and `LIMIT`, named together as `SKIP/LIMIT`.
    #[default]
    SkipLimit,
    /// SQL's `OFFSET` and `LIMIT`, each named by itself.
    OffsetLimit,
}

impl CountClauses {
    /// The name of the clause that skips rows, in an error.
    #[must_use]
    pub fn skip(self) -> &'static str {
        match self {
            Self::SkipLimit => "SKIP/LIMIT",
            Self::OffsetLimit => "OFFSET",
        }
    }

    /// The name of the clause that limits rows, in an error.
    #[must_use]
    pub fn limit(self) -> &'static str {
        match self {
            Self::SkipLimit => "SKIP/LIMIT",
            Self::OffsetLimit => "LIMIT",
        }
    }
}

/// A logical query plan.
#[derive(Debug, Clone)]
pub struct LogicalPlan {
    /// The root operator of the plan.
    pub root: LogicalOperator,
    /// When true, return the plan tree as text instead of executing.
    pub explain: bool,
    /// When true, execute the query and return per-operator runtime metrics.
    pub profile: bool,
    /// Default parameter values from variable declarations (e.g., GraphQL
    /// `query($limit: Int = 2)`). The processor merges these with caller-supplied
    /// params, giving caller values higher precedence.
    pub default_params: HashMap<String, Value>,
    /// The graph the statement names for itself (SQL/PGQ `GRAPH_TABLE (g
    /// ...)`), which it reads in place of the session's current graph.
    pub graph: Option<String>,
    /// What executing the plan returns (set by the SPARQL translator for ASK,
    /// CONSTRUCT and DESCRIBE).
    pub result_kind: crate::database::ResultKind,
    /// What the statement calls its SKIP and LIMIT clauses, for the errors
    /// of a count given as a parameter (set by the SQL/PGQ translator).
    pub count_clauses: CountClauses,
    /// The warnings translation found (a deprecated literal): every run of
    /// the plan, a cached one too, reports them.
    pub warnings: grafeo_common::utils::warning::WarningSet,
    /// Whether the optimizer found that no write of this plan needs its rows
    /// read first (see `planner::lpg::after_write`), so that no run of the plan
    /// looks again. `false` says that one does, or that nobody looked: the
    /// planner then decides for each write. It follows from the plan alone, so
    /// it holds as long as the plan does.
    pub(crate) no_rows_first: bool,
    /// The paths that only conditions on their edges read, with how many there
    /// are, as the optimizer found them (see `paths_of_conditions` there). A
    /// plan that nobody optimized has none, and keeps the columns of its paths.
    pub(crate) paths_of_conditions: HashMap<String, usize>,
    /// The words of the statement that start with `_`, as the names the
    /// engine makes up do: a `*` stands for a column of such a name only when
    /// the statement writes it (set by the GQL and Cypher translators, see
    /// [`is_spelled`]).
    pub(crate) written_names: BTreeSet<String>,
}

impl LogicalPlan {
    /// Creates a new logical plan with the given root operator.
    pub fn new(root: LogicalOperator) -> Self {
        Self {
            root,
            explain: false,
            profile: false,
            default_params: HashMap::new(),
            graph: None,
            result_kind: crate::database::ResultKind::Rows,
            count_clauses: CountClauses::SkipLimit,
            warnings: grafeo_common::utils::warning::WarningSet::EMPTY,
            no_rows_first: false,
            paths_of_conditions: HashMap::new(),
            written_names: BTreeSet::new(),
        }
    }

    /// Creates an EXPLAIN plan that returns the plan tree without executing.
    pub fn explain(root: LogicalOperator) -> Self {
        Self {
            root,
            explain: true,
            profile: false,
            default_params: HashMap::new(),
            graph: None,
            result_kind: crate::database::ResultKind::Rows,
            count_clauses: CountClauses::SkipLimit,
            warnings: grafeo_common::utils::warning::WarningSet::EMPTY,
            no_rows_first: false,
            paths_of_conditions: HashMap::new(),
            written_names: BTreeSet::new(),
        }
    }

    /// An estimate of the memory the plan holds, in bytes: its operators and
    /// expressions, and the names, values and subplans they own, each
    /// counted once. What the plan cache charges an entry for its plan
    /// (computed once, when the plan is stored).
    #[must_use]
    pub fn estimated_bytes(&self) -> usize {
        let params = self
            .default_params
            .iter()
            .map(|(name, value)| name.capacity() + value.estimated_size_bytes())
            .fold(0, usize::saturating_add);
        let written = self
            .written_names
            .iter()
            .map(|name| std::mem::size_of::<String>() + name.capacity())
            .fold(0, usize::saturating_add);
        let paths = (self.paths_of_conditions.keys())
            .map(|name| std::mem::size_of::<(String, usize)>() + name.capacity())
            .fold(0, usize::saturating_add);
        std::mem::size_of::<Self>()
            .saturating_add(operator_heap_bytes(&self.root))
            .saturating_add(params)
            .saturating_add(written)
            .saturating_add(paths)
            .saturating_add(self.graph.as_ref().map_or(0, String::capacity))
    }

    /// Returns the plan marked as returning `kind`.
    #[must_use]
    pub fn with_result_kind(mut self, kind: crate::database::ResultKind) -> Self {
        self.result_kind = kind;
        self
    }

    /// Creates a PROFILE plan that executes and returns per-operator metrics.
    pub fn profile(root: LogicalOperator) -> Self {
        Self {
            root,
            explain: false,
            profile: true,
            default_params: HashMap::new(),
            graph: None,
            result_kind: crate::database::ResultKind::Rows,
            count_clauses: CountClauses::SkipLimit,
            warnings: grafeo_common::utils::warning::WarningSet::EMPTY,
            no_rows_first: false,
            paths_of_conditions: HashMap::new(),
            written_names: BTreeSet::new(),
        }
    }
}

/// A logical operator in the query plan.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LogicalOperator {
    /// Scan all nodes, optionally filtered by label.
    NodeScan(NodeScanOp),

    /// Scan all edges, optionally filtered by type.
    EdgeScan(EdgeScanOp),

    /// Expand from nodes to neighbors via edges.
    Expand(ExpandOp),

    /// Filter rows based on a predicate.
    Filter(FilterOp),

    /// Project specific columns.
    Project(ProjectOp),

    /// Join two inputs.
    Join(JoinOp),

    /// Aggregate with grouping.
    Aggregate(AggregateOp),

    /// Limit the number of results.
    Limit(LimitOp),

    /// Skip a number of results.
    Skip(SkipOp),

    /// Sort results.
    Sort(SortOp),

    /// Remove duplicate results.
    Distinct(DistinctOp),

    /// Create a new node.
    CreateNode(CreateNodeOp),

    /// Create a new edge.
    CreateEdge(CreateEdgeOp),

    /// Create the nodes and edges of the patterns of an `INSERT` or `CREATE`
    /// clause, all in one operator.
    Create(CreateOp),

    /// Delete nodes and edges.
    Delete(DeleteOp),

    /// Set properties on a node or edge.
    SetProperty(SetPropertyOp),

    /// Add labels to a node.
    AddLabel(AddLabelOp),

    /// Remove labels from a node.
    RemoveLabel(RemoveLabelOp),

    /// Read every row of the input before the first one goes on: between two
    /// write clauses that touch each other, so that the first is done for
    /// every row before the second starts.
    Eager(EagerOp),

    /// Return results (terminal operator).
    Return(ReturnOp),

    /// Empty result set.
    Empty,

    // ==================== RDF/SPARQL Operators ====================
    /// Scan RDF triples matching a pattern.
    TripleScan(TripleScanOp),

    /// Unbounded RDF endpoint reachability through a finite property path.
    PropertyPath(PropertyPathOp),

    /// The named graphs of the dataset, one row per graph.
    NamedGraphs(NamedGraphsOp),

    /// One row: the values an `EXISTS` read for the row it tests. Made only while planning that
    /// `EXISTS`, so nothing before the planner meets it.
    RowValues(RowValuesOp),

    /// A pattern evaluated in a named graph, empty when the dataset has none of that name.
    InNamedGraph(InNamedGraphOp),

    /// Union of multiple result sets.
    Union(UnionOp),

    /// Left outer join for OPTIONAL patterns.
    LeftJoin(LeftJoinOp),

    /// Anti-join for MINUS patterns.
    AntiJoin(AntiJoinOp),

    /// The rows of a filter joined with its decorrelated `EXISTS` subqueries,
    /// one after the other (see `optimizer::delim`).
    SubqueryJoin(SubqueryJoinOp),

    /// SPARQL CONSTRUCT: evaluate WHERE, substitute bindings into template,
    /// output (subject, predicate, object) columns.
    Construct(ConstructOp),

    /// Bind a variable to an expression.
    Bind(BindOp),

    /// Unwind a list into individual rows.
    Unwind(UnwindOp),

    /// Collect grouped key-value rows into a single Map value.
    /// Used for Gremlin `groupCount()` semantics.
    MapCollect(MapCollectOp),

    /// Merge a node pattern (match or create).
    Merge(MergeOp),

    /// Merge a relationship pattern (match or create).
    MergeRelationship(MergeRelationshipOp),

    /// Find shortest path between nodes.
    ShortestPath(ShortestPathOp),

    // ==================== SPARQL Update Operators ====================
    /// Insert RDF triples.
    InsertTriple(InsertTripleOp),

    /// Delete RDF triples.
    DeleteTriple(DeleteTripleOp),

    /// SPARQL MODIFY operation (DELETE/INSERT WHERE).
    /// Evaluates WHERE once, applies DELETE templates, then INSERT templates.
    Modify(ModifyOp),

    /// Clear a graph (remove all triples).
    ClearGraph(ClearGraphOp),

    /// Create a new named graph.
    CreateGraph(CreateGraphOp),

    /// Drop (remove) a named graph.
    DropGraph(DropGraphOp),

    /// Load data from a URL into a graph.
    LoadGraph(LoadGraphOp),

    /// Copy triples from one graph to another.
    CopyGraph(CopyGraphOp),

    /// Move triples from one graph to another.
    MoveGraph(MoveGraphOp),

    /// Add (merge) triples from one graph to another.
    AddGraph(AddGraphOp),

    /// Per-row aggregation over a list-valued column (horizontal aggregation, GE09).
    HorizontalAggregate(HorizontalAggregateOp),

    // ==================== Vector Search Operators ====================
    /// Scan using vector similarity search.
    VectorScan(VectorScanOp),

    /// Join graph patterns with vector similarity search.
    ///
    /// Computes vector distances between entities from the left input and
    /// a query vector, then joins with similarity scores. Useful for:
    /// - Filtering graph traversal results by vector similarity
    /// - Computing aggregated embeddings and finding similar entities
    /// - Combining multiple vector sources with graph structure
    VectorJoin(VectorJoinOp),

    /// Scan using full-text search with BM25 scoring.
    TextScan(TextScanOp),

    // ==================== Set Operations ====================
    /// Set difference: rows in left that are not in right.
    Except(ExceptOp),

    /// Set intersection: rows common to all inputs.
    Intersect(IntersectOp),

    /// Fallback: use left result if non-empty, otherwise right.
    Otherwise(OtherwiseOp),

    // ==================== Correlated Subquery ====================
    /// Apply (lateral join): evaluate a subplan per input row.
    Apply(ApplyOp),

    /// Parameter scan: leaf of a correlated inner plan that receives values
    /// from the outer Apply operator. The column names match `ApplyOp.shared_variables`.
    ParameterScan(ParameterScanOp),

    /// The distinct values of some columns of the left input of the nearest
    /// semi or anti join above: the leaf a decorrelated `EXISTS` subquery
    /// starts from (see `optimizer::delim`).
    DelimScan(DelimScanOp),

    // ==================== DDL Operators ====================
    /// Define a property graph schema (SQL/PGQ DDL).
    CreatePropertyGraph(CreatePropertyGraphOp),
    /// Drop a property graph (SQL/PGQ DDL).
    DropPropertyGraph(DropPropertyGraphOp),

    // ==================== Multi-Way Join ====================
    /// Multi-way join using worst-case optimal join (leapfrog).
    /// Used for cyclic patterns (triangles, cliques) with 3+ relations.
    MultiWayJoin(MultiWayJoinOp),

    // ==================== Procedure Call Operators ====================
    /// Invoke a stored procedure (CALL ... YIELD).
    CallProcedure(CallProcedureOp),

    // ==================== Data Import Operators ====================
    /// Load data from a file (CSV, JSONL, or Parquet), producing one row per record.
    LoadData(LoadDataOp),
}

/// The bytes `operator` holds outside its own value: the operators below it
/// (each boxed, so counted whole) and the expressions it evaluates.
fn operator_heap_bytes(operator: &LogicalOperator) -> usize {
    let children = operator
        .children()
        .into_iter()
        .map(|child| {
            std::mem::size_of::<LogicalOperator>().saturating_add(operator_heap_bytes(child))
        })
        .fold(0, usize::saturating_add);
    let expressions = operator
        .expressions()
        .into_iter()
        .map(expression_bytes)
        .fold(0, usize::saturating_add);
    children.saturating_add(expressions)
}

/// The bytes `expression` holds: its own value, the expressions below it,
/// and the names, values and subplans it owns. Every kind is matched by
/// name, so a new one says what it holds before it compiles.
fn expression_bytes(expression: &LogicalExpression) -> usize {
    let below = |expressions: &mut dyn Iterator<Item = &LogicalExpression>| {
        expressions
            .map(expression_bytes)
            .fold(0, usize::saturating_add)
    };
    let subplan = |plan: &LogicalOperator| {
        std::mem::size_of::<LogicalOperator>().saturating_add(operator_heap_bytes(plan))
    };
    let owned = match expression {
        LogicalExpression::Literal(value) => value.estimated_size_bytes(),
        LogicalExpression::Variable(name)
        | LogicalExpression::Parameter(name)
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name) => name.capacity(),
        LogicalExpression::Property { variable, property } => {
            variable.capacity() + property.capacity()
        }
        LogicalExpression::Binary { left, right, .. } => {
            below(&mut [&**left, &**right].into_iter())
        }
        LogicalExpression::Unary { operand, .. } => expression_bytes(operand),
        LogicalExpression::FunctionCall { name, args, .. }
        | LogicalExpression::SparqlCall { name, args } => {
            name.capacity().saturating_add(below(&mut args.iter()))
        }
        LogicalExpression::List(items) => below(&mut items.iter()),
        LogicalExpression::Map(entries) => entries
            .iter()
            .map(|(key, value)| key.capacity().saturating_add(expression_bytes(value)))
            .fold(0, usize::saturating_add),
        LogicalExpression::IndexAccess { base, index } => {
            below(&mut [&**base, &**index].into_iter())
        }
        LogicalExpression::MapAccess { base, key } => {
            key.capacity().saturating_add(expression_bytes(base))
        }
        LogicalExpression::SliceAccess { base, start, end } => below(
            &mut std::iter::once(&**base)
                .chain(start.as_deref())
                .chain(end.as_deref()),
        ),
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => below(
            &mut operand
                .as_deref()
                .into_iter()
                .chain(when_clauses.iter().flat_map(|(when, then)| [when, then]))
                .chain(else_clause.as_deref()),
        ),
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => variable.capacity().saturating_add(below(
            &mut [&**list_expr, &**map_expr]
                .into_iter()
                .chain(filter_expr.as_deref()),
        )),
        LogicalExpression::ListPredicate {
            variable,
            list_expr,
            predicate,
            ..
        } => variable
            .capacity()
            .saturating_add(below(&mut [&**list_expr, &**predicate].into_iter())),
        LogicalExpression::ExistsSubquery(plan)
        | LogicalExpression::CountSubquery(plan)
        | LogicalExpression::ValueSubquery(plan) => subplan(plan),
        LogicalExpression::MapProjection { base, entries } => entries
            .iter()
            .map(|entry| match entry {
                MapProjectionEntry::PropertySelector(name) => name.capacity(),
                MapProjectionEntry::LiteralEntry(key, value) => {
                    key.capacity().saturating_add(expression_bytes(value))
                }
                MapProjectionEntry::AllProperties => 0,
            })
            .fold(base.capacity(), usize::saturating_add),
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => (accumulator.capacity() + variable.capacity())
            .saturating_add(below(&mut [&**initial, &**list, &**expression].into_iter())),
        LogicalExpression::PatternComprehension {
            subplan: plan,
            projection,
        } => subplan(plan).saturating_add(expression_bytes(projection)),
    };
    std::mem::size_of::<LogicalExpression>().saturating_add(owned)
}

/// Something a statement reaches outside the database with (a file it loads, a procedure that
/// reads or writes outside), which a session without external access refuses (see
/// [`Identity::with_external_access`](crate::auth::Identity::with_external_access)).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutsideReach {
    /// What reaches outside, as the refusal names it: `LOAD DATA FROM 'people.csv'`, a
    /// procedure's name.
    pub what: String,
    /// How it reaches outside.
    pub how: ExternalAccess,
}

/// `child` with `f` applied, in the same box: a rewrite pass allocates no box per operator.
fn rebox(
    mut child: Box<LogicalOperator>,
    f: &mut dyn FnMut(LogicalOperator) -> LogicalOperator,
) -> Box<LogicalOperator> {
    let taken = std::mem::replace(&mut *child, LogicalOperator::Empty);
    *child = f(taken);
    child
}

impl LogicalOperator {
    /// The first part of this plan that reaches outside the database, if any: a `LOAD DATA` (and
    /// Cypher's `LOAD CSV`), a SPARQL `LOAD`, or a procedure call `call` answers for (a built-in
    /// procedure by its declared access, a stored one by its body), in this operator, its
    /// expressions, the subqueries inside them and the operators below. It reads the plan only:
    /// no argument needs a value.
    ///
    /// Every operator and every expression is matched by name, so a new one states what it
    /// reaches before it compiles.
    pub fn reaches_outside(
        &self,
        call: &mut dyn FnMut(&CallProcedureOp) -> Option<OutsideReach>,
    ) -> Option<OutsideReach> {
        let own = match self {
            Self::LoadData(op) => Some(OutsideReach {
                what: format!("LOAD DATA FROM '{}'", op.path),
                how: ExternalAccess::Reads,
            }),
            Self::LoadGraph(op) => Some(OutsideReach {
                what: format!("LOAD <{}>", op.source),
                how: ExternalAccess::Reads,
            }),
            Self::CallProcedure(op) => call(op),
            Self::NodeScan(_)
            | Self::EdgeScan(_)
            | Self::Expand(_)
            | Self::Join(_)
            | Self::LeftJoin(_)
            | Self::AntiJoin(_)
            | Self::SubqueryJoin(_)
            | Self::MultiWayJoin(_)
            | Self::Aggregate(_)
            | Self::HorizontalAggregate(_)
            | Self::Filter(_)
            | Self::Project(_)
            | Self::Limit(_)
            | Self::Skip(_)
            | Self::Sort(_)
            | Self::Distinct(_)
            | Self::Eager(_)
            | Self::Create(_)
            | Self::CreateNode(_)
            | Self::CreateEdge(_)
            | Self::Delete(_)
            | Self::SetProperty(_)
            | Self::AddLabel(_)
            | Self::RemoveLabel(_)
            | Self::InNamedGraph(_)
            | Self::TripleScan(_)
            | Self::Union(_)
            | Self::Except(_)
            | Self::Intersect(_)
            | Self::Otherwise(_)
            | Self::Apply(_)
            | Self::ParameterScan(_)
            | Self::DelimScan(_)
            | Self::Empty
            | Self::Return(_)
            | Self::Bind(_)
            | Self::Unwind(_)
            | Self::MapCollect(_)
            | Self::Merge(_)
            | Self::MergeRelationship(_)
            | Self::ShortestPath(_)
            | Self::PropertyPath(_)
            | Self::NamedGraphs(_)
            | Self::RowValues(_)
            | Self::InsertTriple(_)
            | Self::DeleteTriple(_)
            | Self::Modify(_)
            | Self::ClearGraph(_)
            | Self::CreateGraph(_)
            | Self::DropGraph(_)
            | Self::CopyGraph(_)
            | Self::MoveGraph(_)
            | Self::AddGraph(_)
            | Self::Construct(_)
            | Self::VectorScan(_)
            | Self::VectorJoin(_)
            | Self::TextScan(_)
            | Self::CreatePropertyGraph(_)
            | Self::DropPropertyGraph(_) => None,
        };
        own.or_else(|| {
            self.expressions()
                .into_iter()
                .find_map(|expression| expression.reaches_outside(call))
        })
        .or_else(|| {
            self.children()
                .into_iter()
                .find_map(|child| child.reaches_outside(call))
        })
    }

    /// The expressions this operator evaluates itself (not those of the operators below, see
    /// [`children`](Self::children)): its predicates, projections, keys, property values and
    /// arguments.
    #[must_use]
    pub fn expressions(&self) -> Vec<&LogicalExpression> {
        fn values(properties: &[(String, LogicalExpression)]) -> Vec<&LogicalExpression> {
            properties.iter().map(|(_, value)| value).collect()
        }
        match self {
            Self::Join(op) => op
                .conditions
                .iter()
                .flat_map(|condition| [&condition.left, &condition.right])
                .collect(),
            Self::MultiWayJoin(op) => op
                .conditions
                .iter()
                .flat_map(|condition| [&condition.left, &condition.right])
                .collect(),
            Self::LeftJoin(op) => op.condition.iter().collect(),
            Self::Aggregate(op) => op
                .group_by
                .iter()
                .chain(op.aggregates.iter().flat_map(|aggregate| {
                    aggregate
                        .expression
                        .iter()
                        .chain(aggregate.expression2.iter())
                }))
                .chain(op.having.iter())
                .collect(),
            Self::Filter(op) => vec![&op.predicate],
            Self::Project(op) => op
                .projections
                .iter()
                .map(|projection| &projection.expression)
                .collect(),
            Self::Sort(op) => op.keys.iter().map(|key| &key.expression).collect(),
            Self::Create(op) => op.property_values().collect(),
            Self::CreateNode(op) => values(&op.properties),
            Self::CreateEdge(op) => values(&op.properties),
            Self::SetProperty(op) => values(&op.properties),
            Self::Return(op) => op.items.iter().map(|item| &item.expression).collect(),
            Self::Bind(op) => vec![&op.expression],
            Self::Unwind(op) => vec![&op.expression],
            Self::Merge(op) => values(&op.match_properties)
                .into_iter()
                .chain(values(&op.on_create))
                .chain(values(&op.on_match))
                .collect(),
            Self::MergeRelationship(op) => values(&op.match_properties)
                .into_iter()
                .chain(values(&op.on_create))
                .chain(values(&op.on_match))
                .collect(),
            Self::ShortestPath(op) => op
                .conditions()
                .map(|condition| &condition.predicate)
                .collect(),
            Self::VectorScan(op) => vec![&op.query_vector],
            Self::VectorJoin(op) => vec![&op.query_vector],
            Self::TextScan(op) => vec![&op.query],
            Self::CallProcedure(op) => op.arguments.iter().collect(),
            Self::NodeScan(_)
            | Self::EdgeScan(_)
            | Self::Expand(_)
            | Self::AntiJoin(_)
            | Self::SubqueryJoin(_)
            | Self::HorizontalAggregate(_)
            | Self::Limit(_)
            | Self::Skip(_)
            | Self::Distinct(_)
            | Self::Eager(_)
            | Self::Delete(_)
            | Self::AddLabel(_)
            | Self::RemoveLabel(_)
            | Self::InNamedGraph(_)
            | Self::TripleScan(_)
            | Self::Union(_)
            | Self::Except(_)
            | Self::Intersect(_)
            | Self::Otherwise(_)
            | Self::Apply(_)
            | Self::ParameterScan(_)
            | Self::DelimScan(_)
            | Self::Empty
            | Self::MapCollect(_)
            | Self::PropertyPath(_)
            | Self::NamedGraphs(_)
            | Self::RowValues(_)
            | Self::InsertTriple(_)
            | Self::DeleteTriple(_)
            | Self::Modify(_)
            | Self::ClearGraph(_)
            | Self::CreateGraph(_)
            | Self::DropGraph(_)
            | Self::LoadGraph(_)
            | Self::CopyGraph(_)
            | Self::MoveGraph(_)
            | Self::AddGraph(_)
            | Self::Construct(_)
            | Self::CreatePropertyGraph(_)
            | Self::DropPropertyGraph(_)
            | Self::LoadData(_) => Vec::new(),
        }
    }

    /// Returns `true` if this operator or any of its children perform mutations.
    #[must_use]
    pub fn has_mutations(&self) -> bool {
        self.writes_or(CallProcedureOp::writes)
    }

    /// Whether this plan writes the graph it runs on: a mutation, but not a
    /// call whose procedure writes [another graph](CallWrites::AnotherGraph)
    /// alone.
    #[must_use]
    pub fn writes_its_graph(&self) -> bool {
        self.writes_or(|call| call.writes == CallWrites::ItsGraph)
    }

    /// Whether this operator or one below it is a mutation, or a procedure
    /// call that `call` says writes.
    fn writes_or(&self, call: fn(&CallProcedureOp) -> bool) -> bool {
        match self {
            // Direct mutation operators
            Self::CreateNode(_)
            | Self::CreateEdge(_)
            | Self::Create(_)
            | Self::Delete(_)
            | Self::SetProperty(_)
            | Self::AddLabel(_)
            | Self::RemoveLabel(_)
            | Self::Merge(_)
            | Self::MergeRelationship(_)
            | Self::InsertTriple(_)
            | Self::DeleteTriple(_)
            | Self::Modify(_)
            | Self::ClearGraph(_)
            | Self::CreateGraph(_)
            | Self::DropGraph(_)
            | Self::LoadGraph(_)
            | Self::CopyGraph(_)
            | Self::MoveGraph(_)
            | Self::AddGraph(_)
            | Self::CreatePropertyGraph(_)
            | Self::DropPropertyGraph(_) => true,

            // Operators with an `input` child
            Self::Filter(op) => op.input.writes_or(call),
            Self::Project(op) => op.input.writes_or(call),
            Self::Aggregate(op) => op.input.writes_or(call),
            Self::Limit(op) => op.input.writes_or(call),
            Self::InNamedGraph(op) => op.input.writes_or(call),
            Self::Skip(op) => op.input.writes_or(call),
            Self::Sort(op) => op.input.writes_or(call),
            Self::Distinct(op) => op.input.writes_or(call),
            Self::Eager(op) => op.input.writes_or(call),
            Self::Unwind(op) => op.input.writes_or(call),
            Self::Bind(op) => op.input.writes_or(call),
            Self::MapCollect(op) => op.input.writes_or(call),
            Self::Return(op) => op.input.writes_or(call),
            Self::HorizontalAggregate(op) => op.input.writes_or(call),
            Self::VectorScan(op) => op
                .input
                .as_deref()
                .is_some_and(|input| input.writes_or(call)),
            Self::VectorJoin(op) => op.input.writes_or(call),
            Self::TextScan(_) => false,

            // Operators with two children
            Self::Join(op) => op.left.writes_or(call) || op.right.writes_or(call),
            Self::LeftJoin(op) => op.left.writes_or(call) || op.right.writes_or(call),
            Self::AntiJoin(op) => op.left.writes_or(call) || op.right.writes_or(call),
            Self::SubqueryJoin(op) => {
                op.left.writes_or(call) || op.sides.iter().any(|side| side.plan.writes_or(call))
            }
            Self::Except(op) => op.left.writes_or(call) || op.right.writes_or(call),
            Self::Intersect(op) => op.left.writes_or(call) || op.right.writes_or(call),
            Self::Otherwise(op) => op.left.writes_or(call) || op.right.writes_or(call),
            Self::Union(op) => op.inputs.iter().any(|i| i.writes_or(call)),
            Self::MultiWayJoin(op) => op.inputs.iter().any(|i| i.writes_or(call)),
            Self::Apply(op) => op.input.writes_or(call) || op.subplan.writes_or(call),

            // Read-only operators whose input may still write, as in
            // `MATCH (a) SET a.x = 1 WITH a MATCH (b) ...` where the second
            // scan runs on top of the SET.
            Self::NodeScan(op) => op
                .input
                .as_deref()
                .is_some_and(|input| input.writes_or(call)),
            Self::EdgeScan(op) => op
                .input
                .as_deref()
                .is_some_and(|input| input.writes_or(call)),
            Self::TripleScan(op) => op
                .input
                .as_deref()
                .is_some_and(|input| input.writes_or(call)),
            Self::Expand(op) => op.input.writes_or(call),
            Self::ShortestPath(op) => op.input.writes_or(call),

            // Leaf operators (read-only)
            Self::PropertyPath(_)
            | Self::NamedGraphs(_)
            | Self::RowValues(_)
            | Self::Empty
            | Self::ParameterScan(_)
            | Self::DelimScan(_)
            | Self::LoadData(_) => false,
            Self::CallProcedure(op) => call(op),
            Self::Construct(op) => op.input.writes_or(call),
        }
    }

    /// Returns references to the child operators.
    ///
    /// Used by [`crate::query::profile::build_profile_tree`] to walk the logical
    /// plan tree in post-order, matching operators to profiling entries.
    #[must_use]
    pub fn children(&self) -> Vec<&LogicalOperator> {
        match self.inputs() {
            (Some(only), None, _) if self.subquery_sides().is_empty() => vec![only],
            (Some(first), Some(second), _) => vec![first, second],
            (None, _, list) => list.iter().collect(),
            _ => self.each_child().collect(),
        }
    }

    /// The operators [`Self::children`] lists, one by one, for a walk that runs
    /// each time a statement is planned.
    pub(crate) fn each_child(&self) -> impl Iterator<Item = &LogicalOperator> {
        let (first, second, rest) = self.inputs();
        let sides = self.subquery_sides().iter().map(|side| &side.plan);
        first.into_iter().chain(second).chain(rest).chain(sides)
    }

    /// The subqueries a [`Self::SubqueryJoin`] tests its rows with.
    #[inline]
    fn subquery_sides(&self) -> &[SubquerySide] {
        match self {
            Self::SubqueryJoin(op) => &op.sides,
            _ => &[],
        }
    }

    /// The child operators: the one or two an operator names, or its list. The
    /// subqueries of a [`Self::SubqueryJoin`] are in [`Self::subquery_sides`].
    #[inline]
    fn inputs(&self) -> (Option<&Self>, Option<&Self>, &[Self]) {
        match self {
            // Optional single input
            Self::NodeScan(op) => (op.input.as_deref(), None, &[]),
            Self::EdgeScan(op) => (op.input.as_deref(), None, &[]),
            Self::TripleScan(op) => (op.input.as_deref(), None, &[]),
            Self::VectorScan(op) => (op.input.as_deref(), None, &[]),
            Self::CreateNode(op) => (op.input.as_deref(), None, &[]),
            Self::Create(op) => (op.input.as_deref(), None, &[]),
            Self::InsertTriple(op) => (op.input.as_deref(), None, &[]),
            Self::DeleteTriple(op) => (op.input.as_deref(), None, &[]),

            // Single required input
            Self::Expand(op) => (Some(&*op.input), None, &[]),
            Self::Filter(op) => (Some(&*op.input), None, &[]),
            Self::Project(op) => (Some(&*op.input), None, &[]),
            Self::Aggregate(op) => (Some(&*op.input), None, &[]),
            Self::Limit(op) => (Some(&*op.input), None, &[]),
            Self::InNamedGraph(op) => (Some(&*op.input), None, &[]),
            Self::Skip(op) => (Some(&*op.input), None, &[]),
            Self::Sort(op) => (Some(&*op.input), None, &[]),
            Self::Distinct(op) => (Some(&*op.input), None, &[]),
            Self::Eager(op) => (Some(&*op.input), None, &[]),
            Self::Return(op) => (Some(&*op.input), None, &[]),
            Self::Unwind(op) => (Some(&*op.input), None, &[]),
            Self::Bind(op) => (Some(&*op.input), None, &[]),
            Self::Construct(op) => (Some(&*op.input), None, &[]),
            Self::MapCollect(op) => (Some(&*op.input), None, &[]),
            Self::ShortestPath(op) => (Some(&*op.input), None, &[]),
            Self::Merge(op) => (Some(&*op.input), None, &[]),
            Self::MergeRelationship(op) => (Some(&*op.input), None, &[]),
            Self::CreateEdge(op) => (Some(&*op.input), None, &[]),
            Self::Delete(op) => (Some(&*op.input), None, &[]),
            Self::SetProperty(op) => (Some(&*op.input), None, &[]),
            Self::AddLabel(op) => (Some(&*op.input), None, &[]),
            Self::RemoveLabel(op) => (Some(&*op.input), None, &[]),
            Self::HorizontalAggregate(op) => (Some(&*op.input), None, &[]),
            Self::VectorJoin(op) => (Some(&*op.input), None, &[]),
            Self::Modify(op) => (Some(&*op.where_clause), None, &[]),
            Self::SubqueryJoin(op) => (Some(&*op.left), None, &[]),

            // Two children (left + right)
            Self::Join(op) => (Some(&*op.left), Some(&*op.right), &[]),
            Self::LeftJoin(op) => (Some(&*op.left), Some(&*op.right), &[]),
            Self::AntiJoin(op) => (Some(&*op.left), Some(&*op.right), &[]),
            Self::Except(op) => (Some(&*op.left), Some(&*op.right), &[]),
            Self::Intersect(op) => (Some(&*op.left), Some(&*op.right), &[]),
            Self::Otherwise(op) => (Some(&*op.left), Some(&*op.right), &[]),

            // Two children (input + subplan)
            Self::Apply(op) => (Some(&*op.input), Some(&*op.subplan), &[]),

            // Vec children
            Self::Union(op) => (None, None, &op.inputs),
            Self::MultiWayJoin(op) => (None, None, &op.inputs),

            // Leaf operators
            Self::Empty
            | Self::PropertyPath(_)
            | Self::NamedGraphs(_)
            | Self::RowValues(_)
            | Self::ParameterScan(_)
            | Self::DelimScan(_)
            | Self::CallProcedure(_)
            | Self::ClearGraph(_)
            | Self::CreateGraph(_)
            | Self::DropGraph(_)
            | Self::LoadGraph(_)
            | Self::CopyGraph(_)
            | Self::MoveGraph(_)
            | Self::AddGraph(_)
            | Self::CreatePropertyGraph(_)
            | Self::DropPropertyGraph(_)
            | Self::LoadData(_)
            | Self::TextScan(_) => (None, None, &[]),
        }
    }

    /// Returns a new `LogicalOperator` with each child replaced by `f(child)`.
    ///
    /// Mirrors [`Self::children`] in arm coverage; any new operator variant
    /// must extend both. Child-recursive optimizer passes (e.g. predicate
    /// propagation) call this to descend without enumerating every variant
    /// at every call site, eliminating a "forgot to recurse into the new
    /// variant" bug class.
    #[must_use]
    #[inline]
    pub fn map_children<F: FnMut(LogicalOperator) -> LogicalOperator>(self, mut f: F) -> Self {
        self.map_children_with(&mut f)
    }

    /// [`map_children`](Self::map_children) over one closure type: the walk is compiled once,
    /// not once per caller's closure.
    fn map_children_with(self, f: &mut dyn FnMut(LogicalOperator) -> LogicalOperator) -> Self {
        match self {
            // Optional single input
            Self::NodeScan(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::NodeScan(op)
            }
            Self::EdgeScan(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::EdgeScan(op)
            }
            Self::TripleScan(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::TripleScan(op)
            }
            Self::VectorScan(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::VectorScan(op)
            }
            Self::CreateNode(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::CreateNode(op)
            }
            Self::Create(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::Create(op)
            }
            Self::InsertTriple(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::InsertTriple(op)
            }
            Self::DeleteTriple(mut op) => {
                op.input = op.input.map(|i| rebox(i, &mut *f));
                Self::DeleteTriple(op)
            }

            // Single required input
            Self::Expand(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Expand(op)
            }
            Self::Filter(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Filter(op)
            }
            Self::Project(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Project(op)
            }
            Self::Aggregate(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Aggregate(op)
            }
            Self::InNamedGraph(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::InNamedGraph(op)
            }
            Self::Limit(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Limit(op)
            }
            Self::Skip(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Skip(op)
            }
            Self::Sort(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Sort(op)
            }
            Self::Distinct(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Distinct(op)
            }
            Self::Eager(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Eager(op)
            }
            Self::Return(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Return(op)
            }
            Self::Unwind(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Unwind(op)
            }
            Self::Bind(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Bind(op)
            }
            Self::Construct(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Construct(op)
            }
            Self::MapCollect(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::MapCollect(op)
            }
            Self::ShortestPath(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::ShortestPath(op)
            }
            Self::Merge(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Merge(op)
            }
            Self::MergeRelationship(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::MergeRelationship(op)
            }
            Self::CreateEdge(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::CreateEdge(op)
            }
            Self::Delete(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::Delete(op)
            }
            Self::SetProperty(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::SetProperty(op)
            }
            Self::AddLabel(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::AddLabel(op)
            }
            Self::RemoveLabel(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::RemoveLabel(op)
            }
            Self::HorizontalAggregate(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::HorizontalAggregate(op)
            }
            Self::VectorJoin(mut op) => {
                op.input = rebox(op.input, &mut *f);
                Self::VectorJoin(op)
            }
            Self::Modify(mut op) => {
                op.where_clause = rebox(op.where_clause, &mut *f);
                Self::Modify(op)
            }

            // Two children (left + right)
            Self::Join(mut op) => {
                op.left = rebox(op.left, &mut *f);
                op.right = rebox(op.right, &mut *f);
                Self::Join(op)
            }
            Self::LeftJoin(mut op) => {
                op.left = rebox(op.left, &mut *f);
                op.right = rebox(op.right, &mut *f);
                Self::LeftJoin(op)
            }
            Self::AntiJoin(mut op) => {
                op.left = rebox(op.left, &mut *f);
                op.right = rebox(op.right, &mut *f);
                Self::AntiJoin(op)
            }
            Self::SubqueryJoin(mut op) => {
                op.left = rebox(op.left, &mut *f);
                for side in &mut op.sides {
                    side.plan = f(std::mem::replace(&mut side.plan, Self::Empty));
                }
                Self::SubqueryJoin(op)
            }
            Self::Except(mut op) => {
                op.left = rebox(op.left, &mut *f);
                op.right = rebox(op.right, &mut *f);
                Self::Except(op)
            }
            Self::Intersect(mut op) => {
                op.left = rebox(op.left, &mut *f);
                op.right = rebox(op.right, &mut *f);
                Self::Intersect(op)
            }
            Self::Otherwise(mut op) => {
                op.left = rebox(op.left, &mut *f);
                op.right = rebox(op.right, &mut *f);
                Self::Otherwise(op)
            }

            // Two children (input + subplan)
            Self::Apply(mut op) => {
                op.input = rebox(op.input, &mut *f);
                op.subplan = rebox(op.subplan, &mut *f);
                Self::Apply(op)
            }

            // Vec children
            Self::Union(mut op) => {
                op.inputs = op.inputs.into_iter().map(&mut *f).collect();
                Self::Union(op)
            }
            Self::MultiWayJoin(mut op) => {
                op.inputs = op.inputs.into_iter().map(&mut *f).collect();
                Self::MultiWayJoin(op)
            }

            // Leaf operators
            leaf @ (Self::Empty
            | Self::PropertyPath(_)
            | Self::NamedGraphs(_)
            | Self::RowValues(_)
            | Self::ParameterScan(_)
            | Self::DelimScan(_)
            | Self::CallProcedure(_)
            | Self::ClearGraph(_)
            | Self::CreateGraph(_)
            | Self::DropGraph(_)
            | Self::LoadGraph(_)
            | Self::CopyGraph(_)
            | Self::MoveGraph(_)
            | Self::AddGraph(_)
            | Self::CreatePropertyGraph(_)
            | Self::DropPropertyGraph(_)
            | Self::LoadData(_)
            | Self::TextScan(_)) => leaf,
        }
    }

    /// Returns a compact display label for this operator, used in PROFILE output.
    #[must_use]
    pub fn display_label(&self) -> String {
        match self {
            Self::NamedGraphs(op) => format!("GRAPH ?{}", op.variable),
            Self::RowValues(op) => format!("Row ({})", op.names.join(", ")),
            Self::InNamedGraph(op) => format!("GRAPH {}", op.graph),
            Self::PropertyPath(op) => format!(
                "{} {:?}{} {}",
                fmt_triple_component(&op.subject),
                op.path,
                match (op.zero_length, op.repeats) {
                    (false, _) => "+",
                    (true, true) => "*",
                    (true, false) => "?",
                },
                fmt_triple_component(&op.object),
            ),
            Self::NodeScan(op) => {
                let label = op.label.as_deref().unwrap_or("*");
                format!("{}:{}", op.variable, label)
            }
            Self::EdgeScan(op) => {
                let types = if op.edge_types.is_empty() {
                    "*".to_string()
                } else {
                    op.edge_types.join("|")
                };
                format!("{}:{}", op.variable, types)
            }
            Self::Expand(op) => {
                let types = if op.edge_types.is_empty() {
                    "*".to_string()
                } else {
                    op.edge_types.join("|")
                };
                let dir = match op.direction {
                    ExpandDirection::Outgoing => "->",
                    ExpandDirection::Incoming => "<-",
                    ExpandDirection::Both => "--",
                };
                format!(
                    "({from}){dir}[:{types}]{dir}({to})",
                    from = op.from_variable,
                    to = op.to_variable,
                )
            }
            Self::Filter(op) => {
                let hint = op
                    .pushdown_hint
                    .as_ref()
                    .map_or_else(String::new, hint_text);
                format!("{}{hint}", fmt_expr(&op.predicate))
            }
            Self::Project(op) => {
                let cols: Vec<String> = op
                    .projections
                    .iter()
                    .map(|p| match &p.alias {
                        Some(alias) => alias.clone(),
                        None => fmt_expr(&p.expression),
                    })
                    .collect();
                cols.join(", ")
            }
            Self::Join(op) => format!("{:?}", op.join_type),
            Self::Aggregate(op) => {
                let groups: Vec<String> = op.group_by.iter().map(fmt_expr).collect();
                format!("group: [{}]", groups.join(", "))
            }
            Self::Limit(op) => format!("{}", op.count),
            Self::Skip(op) => format!("{}", op.count),
            Self::Sort(op) => {
                let keys: Vec<String> = op
                    .keys
                    .iter()
                    .map(|k| {
                        let dir = match k.order {
                            SortOrder::Ascending => "ASC",
                            SortOrder::Descending => "DESC",
                        };
                        format!("{} {dir}", fmt_expr(&k.expression))
                    })
                    .collect();
                keys.join(", ")
            }
            Self::Distinct(_) | Self::Eager(_) => String::new(),
            Self::Return(op) => {
                let items: Vec<String> = op
                    .items
                    .iter()
                    .map(|item| match &item.alias {
                        Some(alias) => alias.clone(),
                        None => fmt_expr(&item.expression),
                    })
                    .collect();
                items.join(", ")
            }
            Self::Union(op) => format!("{} branches", op.inputs.len()),
            Self::MultiWayJoin(op) => {
                format!("{} inputs", op.inputs.len())
            }
            Self::LeftJoin(_) => String::new(),
            Self::AntiJoin(_) => String::new(),
            Self::SubqueryJoin(op) => match op.sides.as_slice() {
                [side] => side.display_label(),
                sides => format!("{} subqueries", sides.len()),
            },
            Self::Unwind(op) => op.variable.clone(),
            Self::Bind(op) => op.variable.clone(),
            Self::MapCollect(op) => op.alias.clone(),
            Self::ShortestPath(op) => {
                format!("{} -> {}", op.source_var, op.target_var)
            }
            Self::Merge(op) => op.variable.clone(),
            Self::MergeRelationship(op) => op.variable.clone(),
            Self::CreateNode(op) => {
                let labels = op.labels.join(":");
                format!("{}:{labels}", op.variable)
            }
            Self::CreateEdge(op) => {
                format!(
                    "[{}:{}]",
                    op.variable.as_deref().unwrap_or("?"),
                    op.edge_type
                )
            }
            Self::Create(op) => op.describe(),
            Self::Delete(op) => op.variables.join(", "),
            Self::SetProperty(op) => op.variable.clone(),
            Self::AddLabel(op) => {
                let labels = op.labels.join(":");
                format!("{}:{labels}", op.variable)
            }
            Self::RemoveLabel(op) => {
                let labels = op.labels.join(":");
                format!("{}:{labels}", op.variable)
            }
            Self::CallProcedure(op) => op.name.join("."),
            Self::LoadData(op) => format!("{} AS {}", op.path, op.variable),
            Self::Apply(_) => String::new(),
            Self::VectorScan(op) => op.variable.clone(),
            Self::VectorJoin(op) => op.right_variable.clone(),
            Self::TextScan(op) => format!("{}:{}", op.variable, op.label),
            Self::DelimScan(op) => op.columns.join(", "),
            _ => String::new(),
        }
    }
}

/// Whether one of the sort `keys` reads, through an alias of `ret`, a name
/// that the record of a node or an edge has and the node or edge itself has
/// not (`RETURN n AS m ORDER BY m._id`).
pub(crate) fn reads_a_record(keys: &[SortKey], ret: &ReturnOp) -> bool {
    fn reads(expression: &LogicalExpression, ret: &ReturnOp) -> bool {
        match expression {
            LogicalExpression::Variable(_) | LogicalExpression::Literal(_) => false,
            LogicalExpression::Property { variable, property } => {
                matches!(
                    property.as_str(),
                    "_id" | "_labels" | "_type" | "_source" | "_target"
                ) && ret
                    .items
                    .iter()
                    .any(|item| item.alias.as_ref() == Some(variable))
            }
            nested => {
                let mut found = false;
                let _ = nested.clone().map_children(|child| {
                    found |= reads(&child, ret);
                    child
                });
                found
            }
        }
    }
    keys.iter().any(|key| reads(&key.expression, ret))
}

/// Whether `expr` has an `EXISTS`, `COUNT` or value subquery or a pattern
/// comprehension, whose plan may read variables of the row that
/// `collect_expression_variables` does not list, and reads the store
/// again for each row.
pub(crate) fn has_subquery(expr: &LogicalExpression) -> bool {
    match expr {
        LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::PatternComprehension { .. } => true,
        LogicalExpression::Literal(_)
        | LogicalExpression::Variable(_)
        | LogicalExpression::Property { .. }
        | LogicalExpression::Parameter(_)
        | LogicalExpression::Labels(_)
        | LogicalExpression::Type(_)
        | LogicalExpression::Id(_) => false,
        LogicalExpression::Binary { left, right, .. } => has_subquery(left) || has_subquery(right),
        LogicalExpression::Unary { operand, .. } => has_subquery(operand),
        LogicalExpression::FunctionCall { args: items, .. }
        | LogicalExpression::SparqlCall { args: items, .. }
        | LogicalExpression::List(items) => items.iter().any(has_subquery),
        LogicalExpression::Map(pairs) => pairs.iter().any(|(_, value)| has_subquery(value)),
        LogicalExpression::IndexAccess { base, index } => has_subquery(base) || has_subquery(index),
        LogicalExpression::MapAccess { base, .. } => has_subquery(base),
        LogicalExpression::SliceAccess { base, start, end } => {
            has_subquery(base)
                || start.as_deref().is_some_and(has_subquery)
                || end.as_deref().is_some_and(has_subquery)
        }
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand.as_deref().is_some_and(has_subquery)
                || when_clauses
                    .iter()
                    .any(|(condition, result)| has_subquery(condition) || has_subquery(result))
                || else_clause.as_deref().is_some_and(has_subquery)
        }
        LogicalExpression::ListComprehension {
            list_expr,
            filter_expr,
            map_expr,
            ..
        } => {
            has_subquery(list_expr)
                || filter_expr.as_deref().is_some_and(has_subquery)
                || has_subquery(map_expr)
        }
        LogicalExpression::ListPredicate {
            list_expr,
            predicate,
            ..
        } => has_subquery(list_expr) || has_subquery(predicate),
        LogicalExpression::MapProjection { entries, .. } => entries.iter().any(|entry| {
            matches!(
                entry,
                MapProjectionEntry::LiteralEntry(_, value) if has_subquery(value)
            )
        }),
        LogicalExpression::Reduce {
            initial,
            list,
            expression,
            ..
        } => has_subquery(initial) || has_subquery(list) || has_subquery(expression),
    }
}

/// What the generated name of a path starts with where a GQL `MATCH` gives a path
/// the name `p` of a bound variable: a filter `p = _joined_path_0` above the
/// match keeps the rows with the same path. The binder refuses a `p` that
/// cannot hold a path.
pub(crate) const JOINED_PATH: &str = "_joined_path_";

/// The `p` of such a filter's `condition`.
pub(crate) fn joined_path(condition: &LogicalExpression) -> Option<&str> {
    let LogicalExpression::Binary { left, op, right } = condition else {
        return None;
    };
    match (&**left, op, &**right) {
        (LogicalExpression::Variable(name), BinaryOp::Eq, LogicalExpression::Variable(path)) => {
            path.starts_with(JOINED_PATH).then_some(name.as_str())
        }
        _ => None,
    }
}

/// Adds `more` to `bound`, with room for all of it first: a set that grows on
/// the way allocates by the random order of `more`, and Work per Query counts
/// allocations.
pub(crate) fn add_all(bound: &mut HashSet<String>, more: HashSet<String>) {
    bound.reserve(more.len());
    bound.extend(more);
}

impl LogicalOperator {
    /// The variables the rows of this operator hold, or `None` when they are
    /// not known here (a procedure without `YIELD`, a `RETURN *` of a
    /// subquery, RDF and graph management plans): callers then leave its plan
    /// as it is. A `WITH` (`Project`) holds only what it projects. `imports`
    /// is what a subquery's `CALL { WITH * ... }` imports: the variables of
    /// the row it runs for. Every operator has an arm, so a new one says what
    /// it binds before it compiles.
    #[must_use]
    pub(crate) fn bound_variables(
        &self,
        imports: Option<&HashSet<String>>,
    ) -> Option<HashSet<String>> {
        // A pattern has a few filters for each of its elements: they take no stack
        let mut op = self;
        while let Self::Filter(filter) = op {
            op = &filter.input;
        }
        let mut bound = HashSet::new();
        match op {
            Self::Empty => {}
            Self::NodeScan(scan) => {
                if let Some(input) = &scan.input {
                    bound = input.bound_variables(imports)?;
                }
                bound.insert(scan.variable.clone());
            }
            Self::EdgeScan(scan) => {
                if let Some(input) = &scan.input {
                    bound = input.bound_variables(imports)?;
                }
                bound.insert(scan.variable.clone());
            }
            Self::Expand(expand) => {
                bound = expand.input.bound_variables(imports)?;
                bound.insert(expand.to_variable.clone());
                bound.extend(expand.edge_variable.iter().cloned());
                bound.extend(expand.path_alias.iter().cloned());
            }
            Self::Filter(filter) => return filter.input.bound_variables(imports),
            Self::InNamedGraph(graph) => {
                bound = graph.input.bound_variables(imports)?;
                if let NamedGraph::Variable(variable) = &graph.graph {
                    bound.insert(variable.clone());
                }
            }
            Self::Limit(limit) => return limit.input.bound_variables(imports),
            Self::Skip(skip) => return skip.input.bound_variables(imports),
            Self::Sort(sort) => return sort.input.bound_variables(imports),
            Self::Distinct(distinct) => return distinct.input.bound_variables(imports),
            Self::Eager(eager) => return eager.input.bound_variables(imports),
            Self::Project(project) => {
                if project.pass_through_input {
                    bound = project.input.bound_variables(imports)?;
                }
                for projection in &project.projections {
                    match (&projection.alias, &projection.expression) {
                        (Some(alias), _) => {
                            bound.insert(alias.clone());
                        }
                        (None, LogicalExpression::Variable(name)) => {
                            bound.insert(name.clone());
                        }
                        _ => {}
                    }
                }
            }
            Self::Aggregate(aggregate) => {
                for key in &aggregate.group_by {
                    if let LogicalExpression::Variable(name) = key {
                        bound.insert(name.clone());
                    }
                }
                bound.extend(aggregate.aggregates.iter().filter_map(|a| a.alias.clone()));
            }
            Self::Unwind(unwind) => {
                bound = unwind.input.bound_variables(imports)?;
                bound.insert(unwind.variable.clone());
                bound.extend(unwind.ordinality_var.iter().cloned());
                bound.extend(unwind.offset_var.iter().cloned());
            }
            Self::Bind(bind) => {
                bound = bind.input.bound_variables(imports)?;
                bound.insert(bind.variable.clone());
            }
            Self::Join(join) => {
                for side in join.passed_on() {
                    add_all(&mut bound, side.bound_variables(imports)?);
                }
            }
            Self::LeftJoin(join) => {
                bound = join.left.bound_variables(imports)?;
                add_all(&mut bound, join.right.bound_variables(imports)?);
            }
            // A subquery starts from the variables it imports from the row it
            // runs for: the ones its `WITH` names, or all of them for `WITH *`.
            Self::ParameterScan(scan) => {
                if scan.columns.iter().any(|column| column == STAR) {
                    return imports.cloned();
                }
                bound.extend(scan.columns.iter().cloned());
            }
            Self::DelimScan(scan) => bound.extend(scan.columns.iter().cloned()),
            // `CALL { ... }` adds the columns its subquery returns to each row.
            Self::Apply(apply) => {
                bound = apply.input.bound_variables(imports)?;
                for name in apply.added_columns() {
                    if name == STAR {
                        return None;
                    }
                    bound.insert(name);
                }
            }
            Self::Return(ret) => {
                for item in &ret.items {
                    let name = output_column_name(item.alias.as_deref(), &item.expression);
                    if name == STAR && item.alias.is_none() {
                        return ret.input.bound_variables(imports);
                    }
                    bound.insert(name);
                }
            }
            // A write passes its input's rows on, with what it creates.
            Self::CreateNode(create) => {
                if let Some(input) = &create.input {
                    bound = input.bound_variables(imports)?;
                }
                bound.insert(create.variable.clone());
            }
            Self::CreateEdge(create) => {
                bound = create.input.bound_variables(imports)?;
                bound.extend(create.variable.iter().cloned());
            }
            Self::Create(create) => {
                if let Some(input) = &create.input {
                    bound = input.bound_variables(imports)?;
                }
                bound.extend(create.variables().map(str::to_string));
            }
            Self::Merge(merge) => {
                bound = merge.input.bound_variables(imports)?;
                bound.insert(merge.variable.clone());
            }
            Self::MergeRelationship(merge) => {
                bound = merge.input.bound_variables(imports)?;
                bound.insert(merge.variable.clone());
            }
            Self::Delete(op) => return op.input.bound_variables(imports),
            Self::SetProperty(op) => return op.input.bound_variables(imports),
            Self::AddLabel(op) => return op.input.bound_variables(imports),
            Self::RemoveLabel(op) => return op.input.bound_variables(imports),
            Self::ShortestPath(path) => {
                bound = path.input.bound_variables(imports)?;
                bound.insert(path.path_alias.clone());
                bound.extend(path.element_variables().cloned());
                if path.binds_target {
                    bound.insert(path.target_var.clone());
                }
            }
            Self::MapCollect(collect) => {
                bound.insert(collect.alias.clone());
            }
            Self::HorizontalAggregate(aggregate) => {
                bound = aggregate.input.bound_variables(imports)?;
                bound.insert(aggregate.alias.clone());
            }
            Self::VectorScan(scan) => {
                if let Some(input) = &scan.input {
                    bound = input.bound_variables(imports)?;
                }
                bound.insert(scan.variable.clone());
            }
            Self::VectorJoin(join) => {
                bound = join.input.bound_variables(imports)?;
                bound.insert(join.right_variable.clone());
                bound.extend(join.score_variable.iter().cloned());
            }
            Self::TextScan(scan) => {
                bound.insert(scan.variable.clone());
                bound.extend(scan.score_column.iter().cloned());
            }
            Self::LoadData(load) => {
                bound.insert(load.variable.clone());
            }
            Self::CallProcedure(call) => {
                let yields = call.yield_items.as_ref()?;
                bound.extend(yields.iter().map(|item| {
                    item.alias
                        .clone()
                        .unwrap_or_else(|| item.field_name.clone())
                }));
            }
            // The rows of a filtering join are the left side's; those of a
            // set operation have the columns of every branch.
            Self::AntiJoin(join) => return join.left.bound_variables(imports),
            Self::SubqueryJoin(join) => {
                let mut bound = join.left.bound_variables(imports)?;
                bound.extend(join.marks().map(str::to_string));
                return Some(bound);
            }
            Self::Union(_) | Self::Except(_) | Self::Intersect(_) | Self::Otherwise(_) => {
                return op.set_operation_columns()?.bound_variables(imports);
            }
            Self::MultiWayJoin(join) => {
                for input in &join.inputs {
                    add_all(&mut bound, input.bound_variables(imports)?);
                }
            }
            // The row an EXISTS runs for: its names are its columns.
            Self::RowValues(values) => bound.extend(values.names.iter().cloned()),
            // RDF and graph management plans have no node patterns to close.
            Self::PropertyPath(_)
            | Self::NamedGraphs(_)
            | Self::TripleScan(_)
            | Self::Construct(_)
            | Self::InsertTriple(_)
            | Self::DeleteTriple(_)
            | Self::Modify(_)
            | Self::ClearGraph(_)
            | Self::CreateGraph(_)
            | Self::DropGraph(_)
            | Self::LoadGraph(_)
            | Self::CopyGraph(_)
            | Self::MoveGraph(_)
            | Self::AddGraph(_)
            | Self::CreatePropertyGraph(_)
            | Self::DropPropertyGraph(_) => return None,
        }
        Some(bound)
    }

    /// The names this subquery's columns have in the query around it, in their
    /// order, with `*` for a `RETURN *` (the translators expand the one that
    /// ends a `CALL` subquery, so one left here returns variables not known
    /// here). Of the items without an alias only a variable and a property have
    /// one. A procedure called without `YIELD` gives none: its columns are not
    /// known here.
    pub(crate) fn returned_names(&self) -> Vec<String> {
        self.returned(&|item| match (&item.alias, &item.expression) {
            (Some(alias), _) => Some(alias.clone()),
            (None, LogicalExpression::Variable(_) | LogicalExpression::Property { .. }) => {
                Some(output_column_name(None, &item.expression))
            }
            _ => None,
        })
    }

    /// The columns this subquery adds to each row, which a `*` after it stands
    /// for: [`Self::returned_names`], and the items without an alias, by the
    /// text of their expression.
    pub(crate) fn returned_columns(&self) -> Vec<String> {
        self.returned(&|item| Some(output_column_name(item.alias.as_deref(), &item.expression)))
    }

    /// The columns this subquery returns as a bare variable, which is how the
    /// translators write out a `*`.
    pub(crate) fn returned_variables(&self) -> Vec<String> {
        self.returned(&|item| match (&item.alias, &item.expression) {
            (None, LogicalExpression::Variable(name)) => Some(name.clone()),
            _ => None,
        })
    }

    /// The columns this subquery returns, those of a `RETURN` as `name` has them.
    fn returned(&self, name: &dyn Fn(&ReturnItem) -> Option<String>) -> Vec<String> {
        match self {
            Self::Return(ret) => ret.items.iter().filter_map(name).collect(),
            Self::CallProcedure(call) => call
                .yield_items
                .iter()
                .flatten()
                .map(|item| item.alias.as_ref().unwrap_or(&item.field_name).clone())
                .collect(),
            // The `WHERE` that follows a procedure's `YIELD`.
            Self::Filter(filter) if matches!(*filter.input, Self::CallProcedure(_)) => {
                filter.input.returned(name)
            }
            Self::Aggregate(aggregate) => aggregate
                .aggregates
                .iter()
                .filter_map(|aggregate| aggregate.alias.clone())
                .collect(),
            Self::InNamedGraph(graph) => {
                let mut names = graph.input.returned(name);
                if let NamedGraph::Variable(variable) = &graph.graph {
                    names.push(variable.clone());
                }
                names
            }
            Self::Sort(sort) => sort.input.returned(name),
            Self::Limit(limit) => limit.input.returned(name),
            Self::Skip(skip) => skip.input.returned(name),
            Self::Distinct(distinct) => distinct.input.returned(name),
            // The branches of a set operation return the same names.
            Self::Union(_) | Self::Except(_) | Self::Intersect(_) | Self::Otherwise(_) => self
                .set_operation_columns()
                .map_or_else(Vec::new, |side| side.returned(name)),
            _ => Vec::new(),
        }
    }

    /// The names that two columns of a row have: a `CALL { ... }` may return a
    /// column without an alias beside one of its name (`CALL { ... RETURN 1 }
    /// CALL { ... RETURN 1 }`), and no name can tell the two apart.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    pub(crate) fn repeated_columns(&self, imports: Option<&HashSet<String>>) -> HashSet<String> {
        fn add(
            plan: &LogicalOperator,
            imports: Option<&HashSet<String>>,
            repeated: &mut HashSet<String>,
        ) {
            match plan {
                // These give columns of their own.
                LogicalOperator::Return(_)
                | LogicalOperator::Aggregate(_)
                | LogicalOperator::Union(_)
                | LogicalOperator::Except(_)
                | LogicalOperator::Intersect(_)
                | LogicalOperator::Otherwise(_) => {}
                LogicalOperator::Project(project) if !project.pass_through_input => {}
                LogicalOperator::Apply(apply) => {
                    let held = apply.input.bound_variables(imports).unwrap_or_default();
                    let added = apply.added_columns().into_iter();
                    repeated.extend(added.filter(|name| held.contains(name)));
                    add(&apply.input, imports, repeated);
                }
                _ => {
                    for child in plan.children() {
                        add(child, imports, repeated);
                    }
                }
            }
        }
        let mut repeated = HashSet::new();
        add(self, imports, &mut repeated);
        repeated
    }

    /// The branch whose columns a set operation returns: the first input of a `UNION`, the left
    /// side of `EXCEPT`, `INTERSECT` and `OTHERWISE` (the translators check that the branches
    /// agree, `check_branch_columns`). `None` for any other operator, and for a `UNION` without
    /// inputs.
    #[must_use]
    pub(crate) fn set_operation_columns(&self) -> Option<&LogicalOperator> {
        match self {
            Self::Union(union) => union.inputs.first(),
            Self::Except(op) => Some(&op.left),
            Self::Intersect(op) => Some(&op.left),
            Self::Otherwise(op) => Some(&op.left),
            _ => None,
        }
    }
}

/// The text of an EXPLAIN plan, the expands the planner runs as a
/// reachability search, the clauses it reads after a write and the writes it
/// gives their rows once they are all read, which it marks.
struct ExplainText<'a> {
    text: String,
    reachability: Vec<crate::query::planner::lpg::reachability::ReachabilityExpand<'a>>,
    after_write: Vec<&'a LogicalOperator>,
    rows_first: Vec<&'a LogicalOperator>,
}

impl fmt::Write for ExplainText<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.text.push_str(s);
        Ok(())
    }
}

impl LogicalOperator {
    /// Formats this operator tree as a human-readable plan for EXPLAIN output.
    pub fn explain_tree(&self) -> String {
        self.explain_tree_with(
            crate::query::optimizer::PlannerRules::all(),
            grafeo_common::types::StatementLanguage::default(),
        )
    }

    /// [`Self::explain_tree`] of a statement in `language` that runs with `rules`.
    pub(crate) fn explain_tree_with(
        &self,
        rules: crate::query::optimizer::PlannerRules,
        language: grafeo_common::types::StatementLanguage,
    ) -> String {
        use grafeo_core::execution::operators::value_utils::EqualAcrossKinds;
        let reachability = if rules.has(crate::query::optimizer::PlannerRule::Reachability) {
            crate::query::planner::lpg::reachability::reachability_expands(
                self,
                EqualAcrossKinds::of(language),
            )
        } else {
            Vec::new()
        };
        let mut output = ExplainText {
            text: String::new(),
            reachability,
            after_write: crate::query::planner::lpg::after_write::clauses_after_a_write(self),
            rows_first: crate::query::planner::lpg::after_write::writes_with_their_rows_first(self),
        };
        self.fmt_tree(&mut output, 0);
        without_marks(&output.text)
    }

    fn fmt_tree(&self, out: &mut ExplainText<'_>, depth: usize) {
        use std::fmt::Write;

        let indent = "  ".repeat(depth);
        // A clause the planner reads after a write in the statement, or a
        // write whose rows it reads first.
        let marked = |ops: &[&Self]| ops.iter().any(|op| std::ptr::eq(*op, self));
        let after = if marked(&out.after_write) {
            format!(" {}", crate::query::planner::lpg::after_write::MARKER)
        } else if marked(&out.rows_first) {
            format!(" {}", crate::query::planner::lpg::after_write::ROWS_FIRST)
        } else {
            String::new()
        };
        match self {
            Self::NodeScan(op) => {
                let label = op.label.as_deref().unwrap_or("*");
                let _ = writeln!(out, "{indent}NodeScan ({var}:{label})", var = op.variable);
                if let Some(input) = &op.input {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::EdgeScan(op) => {
                let types = if op.edge_types.is_empty() {
                    "*".to_string()
                } else {
                    op.edge_types.join("|")
                };
                let _ = writeln!(out, "{indent}EdgeScan ({var}:{types})", var = op.variable);
            }
            Self::Expand(op) => {
                let dir = match op.direction {
                    ExpandDirection::Outgoing => "->",
                    ExpandDirection::Incoming => "<-",
                    ExpandDirection::Both => "--",
                };
                let hops = match (op.min_hops, op.max_hops) {
                    (1, Some(1)) if !op.quantified => String::new(),
                    (min, Some(max)) if min == max => format!("*{min}"),
                    (min, Some(max)) => format!("*{min}..{max}"),
                    (min, None) => format!("*{min}.."),
                };
                // `[:T*1..2]` for a typed expand, `[*1..2]` for an untyped
                // one with a hop range, and `[:*]` for an untyped single hop
                let edge = match (op.edge_types.is_empty(), hops.is_empty()) {
                    (false, _) => format!(":{}{hops}", op.edge_types.join("|")),
                    (true, false) => hops,
                    (true, true) => ":*".to_string(),
                };
                let mode = out
                    .reachability
                    .iter()
                    .find(|found| std::ptr::eq(found.expand, op))
                    .map_or(String::new(), |found| format!(" {}", found.mode.marker()));
                let _ = writeln!(
                    out,
                    "{indent}Expand ({from}){dir}[{edge}]{dir}({to}){mode}",
                    from = op.from_variable,
                    to = op.to_variable,
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Filter(op) => {
                let hint = op
                    .pushdown_hint
                    .as_ref()
                    .map_or_else(String::new, hint_text);
                let _ = writeln!(
                    out,
                    "{indent}Filter ({expr}){hint}{after}",
                    expr = fmt_expr(&op.predicate)
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Project(op) => {
                let cols: Vec<String> = op
                    .projections
                    .iter()
                    .map(|p| {
                        let expr = fmt_expr(&p.expression);
                        match &p.alias {
                            Some(alias) => format!("{expr} AS {alias}"),
                            None => expr,
                        }
                    })
                    .collect();
                let _ = writeln!(
                    out,
                    "{indent}Project ({cols}){after}",
                    cols = cols.join(", ")
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Join(op) => {
                let _ = writeln!(out, "{indent}Join ({ty:?})", ty = op.join_type);
                op.left.fmt_tree(out, depth + 1);
                op.right.fmt_tree(out, depth + 1);
            }
            Self::Aggregate(op) => {
                let groups: Vec<String> = op.group_by.iter().map(fmt_expr).collect();
                let aggs: Vec<String> = op
                    .aggregates
                    .iter()
                    .map(|a| {
                        let func = format!("{:?}", a.function).to_lowercase();
                        match &a.alias {
                            Some(alias) => format!("{func}(...) AS {alias}"),
                            None => format!("{func}(...)"),
                        }
                    })
                    .collect();
                // A count of a label's nodes reads the store's count.
                if let (Some(label), Self::NodeScan(scan)) = (op.counted_label(), op.input.as_ref())
                {
                    let _ = writeln!(
                        out,
                        "{indent}LabelCount ({var}:{label}, aggs: [{aggs}]){after}",
                        var = scan.variable,
                        aggs = aggs.join(", "),
                    );
                    return;
                }
                // A range the aggregate folds in one store call.
                if let Some(shape) = op.range_fold_shape()
                    && matches!(
                        shape.filter.pushdown_hint,
                        Some(PushdownHint::RangeFold { .. })
                    )
                {
                    let _ = writeln!(
                        out,
                        "{indent}RangeFold ({var}:{label}, aggs: [{aggs}]){after}",
                        var = shape.variable,
                        label = shape.label,
                        aggs = aggs.join(", "),
                    );
                    op.input.fmt_tree(out, depth + 1);
                    return;
                }
                let _ = writeln!(
                    out,
                    "{indent}Aggregate (group: [{groups}], aggs: [{aggs}]){after}",
                    groups = groups.join(", "),
                    aggs = aggs.join(", "),
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::InNamedGraph(op) => {
                let _ = writeln!(out, "{indent}InNamedGraph ({}){after}", op.graph);
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Limit(op) => {
                let _ = writeln!(out, "{indent}Limit ({}){after}", op.count);
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Skip(op) => {
                let _ = writeln!(out, "{indent}Skip ({})", op.count);
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Sort(op) => {
                let keys: Vec<String> = op
                    .keys
                    .iter()
                    .map(|k| {
                        let dir = match k.order {
                            SortOrder::Ascending => "ASC",
                            SortOrder::Descending => "DESC",
                        };
                        format!("{} {dir}", fmt_expr(&k.expression))
                    })
                    .collect();
                let _ = writeln!(out, "{indent}Sort ({keys}){after}", keys = keys.join(", "));
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Distinct(op) => {
                let _ = writeln!(out, "{indent}Distinct");
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Eager(op) => {
                let _ = writeln!(out, "{indent}Eager");
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Return(op) => {
                let items: Vec<String> = op
                    .items
                    .iter()
                    .map(|item| {
                        let expr = fmt_expr(&item.expression);
                        match &item.alias {
                            Some(alias) => format!("{expr} AS {alias}"),
                            None => expr,
                        }
                    })
                    .collect();
                let distinct = if op.distinct { " DISTINCT" } else { "" };
                let _ = writeln!(
                    out,
                    "{indent}Return{distinct} ({items}){after}",
                    items = items.join(", ")
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Union(op) => {
                let _ = writeln!(out, "{indent}Union ({n} branches)", n = op.inputs.len());
                for input in &op.inputs {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::MultiWayJoin(op) => {
                let vars = op.shared_variables.join(", ");
                let _ = writeln!(
                    out,
                    "{indent}MultiWayJoin ({n} inputs, shared: [{vars}])",
                    n = op.inputs.len()
                );
                for input in &op.inputs {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::LeftJoin(op) => {
                if let Some(cond) = &op.condition {
                    let _ = writeln!(out, "{indent}LeftJoin (condition: {cond:?})");
                } else {
                    let _ = writeln!(out, "{indent}LeftJoin");
                }
                op.left.fmt_tree(out, depth + 1);
                op.right.fmt_tree(out, depth + 1);
            }
            Self::AntiJoin(op) => {
                let _ = writeln!(out, "{indent}AntiJoin");
                op.left.fmt_tree(out, depth + 1);
                op.right.fmt_tree(out, depth + 1);
            }
            Self::SubqueryJoin(op) => op.fmt_tree(out, depth),
            Self::Unwind(op) => {
                let _ = writeln!(out, "{indent}Unwind ({var}){after}", var = op.variable);
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Bind(op) => {
                let _ = writeln!(out, "{indent}Bind ({var})", var = op.variable);
                op.input.fmt_tree(out, depth + 1);
            }
            Self::MapCollect(op) => {
                let _ = writeln!(
                    out,
                    "{indent}MapCollect ({key} -> {val} AS {alias})",
                    key = op.key_var,
                    val = op.value_var,
                    alias = op.alias
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Apply(op) => {
                let _ = writeln!(out, "{indent}Apply{after}");
                op.input.fmt_tree(out, depth + 1);
                op.subplan.fmt_tree(out, depth + 1);
            }
            Self::Except(op) => {
                let all = if op.all { " ALL" } else { "" };
                let _ = writeln!(out, "{indent}Except{all}");
                op.left.fmt_tree(out, depth + 1);
                op.right.fmt_tree(out, depth + 1);
            }
            Self::Intersect(op) => {
                let all = if op.all { " ALL" } else { "" };
                let _ = writeln!(out, "{indent}Intersect{all}");
                op.left.fmt_tree(out, depth + 1);
                op.right.fmt_tree(out, depth + 1);
            }
            Self::Otherwise(op) => {
                let _ = writeln!(out, "{indent}Otherwise");
                op.left.fmt_tree(out, depth + 1);
                op.right.fmt_tree(out, depth + 1);
            }
            Self::ShortestPath(op) => {
                // The condition every edge of a path meets, checked in the search
                let edges = op.edge_condition.as_ref().map_or_else(String::new, |c| {
                    format!(" [edges: {}]", fmt_expr(&c.predicate))
                });
                // The selection and path mode of a selective path pattern
                let selection = op.selection.explain();
                let mode = match op.path_mode {
                    PathMode::Walk => "",
                    PathMode::Trail => " [TRAIL]",
                    PathMode::Simple => " [SIMPLE]",
                    PathMode::Acyclic => " [ACYCLIC]",
                };
                // A chain of edge patterns: the whole path pattern, then the
                // conditions of the later edge patterns and the nodes between
                let mut steps = String::new();
                if !op.steps.is_empty() {
                    let edge = |direction: ExpandDirection,
                                types: &[String],
                                variable: Option<&String>,
                                (min, max): (u32, Option<u32>),
                                quantified: bool| {
                        let (left, right) = match direction {
                            ExpandDirection::Outgoing => ("-", "->"),
                            ExpandDirection::Incoming => ("<-", "-"),
                            ExpandDirection::Both => ("-", "-"),
                        };
                        let types = if types.is_empty() {
                            String::new()
                        } else {
                            format!(":{}", types.join("|"))
                        };
                        let variable = variable.map_or("", String::as_str);
                        let hops = match (quantified, max) {
                            (false, _) => String::new(),
                            (true, Some(max)) => format!("{{{min},{max}}}"),
                            (true, None) => format!("{{{min},}}"),
                        };
                        format!("{left}[{variable}{types}]{right}{hops}")
                    };
                    let mut path = edge(
                        op.direction,
                        &op.edge_types,
                        op.edge_variable.as_ref(),
                        (op.min_hops, op.max_hops),
                        op.quantified,
                    );
                    for step in &op.steps {
                        let node = step.node_variable.as_deref().unwrap_or("");
                        let _ = write!(
                            path,
                            "({node}){}",
                            edge(
                                step.direction,
                                &step.edge_types,
                                step.edge_variable.as_ref(),
                                (step.min_hops, step.max_hops),
                                step.quantified,
                            )
                        );
                    }
                    let _ = write!(steps, " [path: {path}]");
                }
                for step in &op.steps {
                    if let Some(c) = &step.node_condition {
                        let _ = write!(steps, " [node: {}]", fmt_expr(&c.predicate));
                    }
                    if let Some(c) = &step.edge_condition {
                        let _ = write!(steps, " [edges: {}]", fmt_expr(&c.predicate));
                    }
                }
                let _ = writeln!(
                    out,
                    "{indent}ShortestPath ({from} -> {to}){selection}{mode}{edges}{steps}",
                    from = op.source_var,
                    to = op.target_var
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Merge(op) => {
                let hint = op
                    .index_hint
                    .as_ref()
                    .map_or(String::new(), |property| format!(" [index: {property}]"));
                let _ = writeln!(out, "{indent}Merge ({var}){hint}{after}", var = op.variable);
                op.input.fmt_tree(out, depth + 1);
            }
            Self::MergeRelationship(op) => {
                let _ = writeln!(
                    out,
                    "{indent}MergeRelationship ({var}){after}",
                    var = op.variable
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::CreateNode(op) => {
                let labels = op.labels.join(":");
                let _ = writeln!(
                    out,
                    "{indent}CreateNode ({var}:{labels}){after}",
                    var = op.variable
                );
                if let Some(input) = &op.input {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::CreateEdge(op) => {
                let var = op.variable.as_deref().unwrap_or("?");
                let _ = writeln!(
                    out,
                    "{indent}CreateEdge ({from})-[{var}:{ty}]->({to}){after}",
                    from = op.from_variable,
                    ty = op.edge_type,
                    to = op.to_variable
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::Create(op) => {
                let _ = writeln!(out, "{indent}Create {}{after}", op.describe());
                if let Some(input) = &op.input {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::Delete(op) => {
                let _ = writeln!(out, "{indent}Delete ({}){after}", op.variables.join(", "));
                op.input.fmt_tree(out, depth + 1);
            }
            Self::SetProperty(op) => {
                let props: Vec<String> = op
                    .properties
                    .iter()
                    .map(|(k, _)| format!("{}.{k}", op.variable))
                    .collect();
                let _ = writeln!(
                    out,
                    "{indent}SetProperty ({props}){after}",
                    props = props.join(", ")
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::AddLabel(op) => {
                let labels = op.labels.join(":");
                let _ = writeln!(
                    out,
                    "{indent}AddLabel ({var}:{labels}){after}",
                    var = op.variable
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::RemoveLabel(op) => {
                let labels = op.labels.join(":");
                let _ = writeln!(
                    out,
                    "{indent}RemoveLabel ({var}:{labels}){after}",
                    var = op.variable
                );
                op.input.fmt_tree(out, depth + 1);
            }
            Self::CallProcedure(op) => {
                let _ = writeln!(
                    out,
                    "{indent}CallProcedure ({name})",
                    name = op.name.join(".")
                );
            }
            Self::LoadData(op) => {
                let format_name = match op.format {
                    LoadDataFormat::Csv => "LoadCsv",
                    LoadDataFormat::Jsonl => "LoadJsonl",
                    LoadDataFormat::Parquet => "LoadParquet",
                    _ => "LoadData",
                };
                let headers = if op.with_headers && op.format == LoadDataFormat::Csv {
                    " WITH HEADERS"
                } else {
                    ""
                };
                let _ = writeln!(
                    out,
                    "{indent}{format_name}{headers} ('{path}' AS {var})",
                    path = op.path,
                    var = op.variable,
                );
            }
            Self::PropertyPath(_) => {
                let _ = writeln!(out, "{indent}PropertyPath ({})", self.display_label());
            }
            Self::TripleScan(op) => {
                let _ = writeln!(
                    out,
                    "{indent}TripleScan ({s} {p} {o})",
                    s = fmt_triple_component(&op.subject),
                    p = fmt_triple_component(&op.predicate),
                    o = fmt_triple_component(&op.object)
                );
                if let Some(input) = &op.input {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::VectorScan(op) => {
                let metric = op.metric.map_or("default", |m| match m {
                    VectorMetric::Cosine => "cosine",
                    VectorMetric::Euclidean => "euclidean",
                    VectorMetric::DotProduct => "dot_product",
                    VectorMetric::Manhattan => "manhattan",
                });
                let mode = match op.k {
                    Some(k) => format!("top-{k}"),
                    None => "threshold".to_string(),
                };
                let _ = writeln!(
                    out,
                    "{indent}VectorScan ({var}:{label}.{prop}, {metric}, {mode})",
                    var = op.variable,
                    label = op.label.as_deref().unwrap_or("*"),
                    prop = op.property,
                );
                if let Some(input) = &op.input {
                    input.fmt_tree(out, depth + 1);
                }
            }
            Self::TextScan(op) => {
                let mode = match (op.k, op.threshold) {
                    (Some(k), _) => format!("top-{k}"),
                    (None, Some(t)) => format!("threshold>={t}"),
                    (None, None) => "default-top-100".to_string(),
                };
                let query = fmt_expr(&op.query);
                let _ = writeln!(
                    out,
                    "{indent}TextScan ({var}:{label}.{prop}, query={query}, {mode})",
                    var = op.variable,
                    label = op.label,
                    prop = op.property,
                );
            }
            Self::Empty => {
                let _ = writeln!(out, "{indent}Empty");
            }
            // The distinct values of the delim join's left input it starts from.
            Self::DelimScan(op) => {
                let _ = writeln!(out, "{indent}DelimScan ({})", op.columns.join(", "));
            }
            // `HorizontalAggregate (total := Sum(e.w))`: per row, over the list
            Self::HorizontalAggregate(op) => {
                let distinct = if op.distinct { "DISTINCT " } else { "" };
                let _ = writeln!(
                    out,
                    "{indent}HorizontalAggregate ({alias} := {function:?}({distinct}{list}.{property}))",
                    alias = op.alias,
                    function = op.function,
                    list = op.list_column,
                    property = op.property,
                );
                op.input.fmt_tree(out, depth + 1);
            }
            // Remaining operators: show a simple name
            _ => {
                let _ = writeln!(out, "{indent}{:?}", std::mem::discriminant(self));
            }
        }
    }
}

/// The text of a [`PushdownHint::HashJoin`]: `[hash join: t.k = f.k, ...]`.
/// A filter's hint as `EXPLAIN` shows it, after the filter's predicate.
fn hint_text(hint: &PushdownHint) -> String {
    match hint {
        PushdownHint::IndexLookup { property } => format!(" [index: {property}]"),
        PushdownHint::IndexesAndRemainder { property } => {
            format!(" [indexes and remainder: {property}]")
        }
        PushdownHint::KeyColumn { property } => format!(" [key column: {property}]"),
        PushdownHint::RangeScan { property } => format!(" [range: {property}]"),
        PushdownHint::RangeFold { property } => format!(" [range fold: {property}]"),
        PushdownHint::LabelFirst => " [label-first]".to_string(),
        PushdownHint::LabelUnion { labels } => format!(" [labels: {}]", labels.join("|")),
        PushdownHint::IdSeek => " [seek: id]".to_string(),
        PushdownHint::ExpandToKey { key, .. } => format!(" [expand to key: {key}]"),
        PushdownHint::IntersectExpand { target } => {
            format!(" [IntersectExpand into: {target}]")
        }
        PushdownHint::ExpandInto { target } => format!(" [expand into: {target}]"),
        PushdownHint::HashJoin { keys } => hash_join_hint(keys),
        PushdownHint::NoIndex { key, labels, then } => {
            let path = then.as_deref().map_or_else(String::new, hint_text);
            let labels: Vec<String> = labels.iter().map(|label| format!(":{label}")).collect();
            format!(
                "{path} [no index: {key} is indexed on {} only]",
                labels.join(", ")
            )
        }
    }
}

fn hash_join_hint(keys: &[(LogicalExpression, LogicalExpression)]) -> String {
    let keys: Vec<String> = keys
        .iter()
        .map(|(scanned, row)| format!("{} = {}", fmt_expr(scanned), fmt_expr(row)))
        .collect();
    format!(" [hash join: {}]", keys.join(", "))
}

/// The text of a plan as EXPLAIN and PROFILE show it: without the control characters of [`STAR`] and
/// [`HIDDEN_COLUMN`].
pub(crate) fn without_marks(text: &str) -> String {
    (text.replace(STAR, "*")).replace(['\u{1}', '\u{2}', '\u{3}'], " ")
}

/// Format a logical expression compactly for EXPLAIN output.
fn fmt_expr(expr: &LogicalExpression) -> String {
    match expr {
        LogicalExpression::Variable(name) => name.clone(),
        LogicalExpression::Property { variable, property } => format!("{variable}.{property}"),
        LogicalExpression::MapAccess { base, key } => format!("{}.{key}", fmt_expr(base)),
        LogicalExpression::Literal(val) => format!("{val}"),
        LogicalExpression::Binary { left, op, right } => {
            format!(
                "{} {op:?} {}",
                fmt_operand(left, *op, false),
                fmt_operand(right, *op, true)
            )
        }
        LogicalExpression::Unary { op, operand } => {
            if matches!(operand.as_ref(), LogicalExpression::Binary { .. }) {
                format!("{op:?} ({})", fmt_expr(operand))
            } else {
                format!("{op:?} {}", fmt_expr(operand))
            }
        }
        LogicalExpression::FunctionCall { name, args, .. }
        | LogicalExpression::SparqlCall { name, args } => {
            let arg_strs: Vec<String> = args.iter().map(fmt_expr).collect();
            format!("{name}({})", arg_strs.join(", "))
        }
        LogicalExpression::List(items) => {
            let items: Vec<String> = items.iter().map(fmt_expr).collect();
            format!("[{}]", items.join(", "))
        }
        LogicalExpression::Map(entries) => {
            let entries: Vec<String> = entries
                .iter()
                .map(|(key, value)| format!("{key}: {}", fmt_expr(value)))
                .collect();
            format!("{{{}}}", entries.join(", "))
        }
        LogicalExpression::IndexAccess { base, index } => {
            format!("{}[{}]", fmt_expr(base), fmt_expr(index))
        }
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            use std::fmt::Write as _;

            let mut text = String::from("CASE");
            if let Some(operand) = operand {
                text.push(' ');
                text.push_str(&fmt_expr(operand));
            }
            for (condition, result) in when_clauses {
                let _ = write!(
                    text,
                    " WHEN {} THEN {}",
                    fmt_expr(condition),
                    fmt_expr(result)
                );
            }
            if let Some(else_clause) = else_clause {
                let _ = write!(text, " ELSE {}", fmt_expr(else_clause));
            }
            text.push_str(" END");
            text
        }
        LogicalExpression::ExistsSubquery(plan) => format!("EXISTS {{ {} }}", fmt_inline(plan)),
        LogicalExpression::CountSubquery(plan) => format!("COUNT {{ {} }}", fmt_inline(plan)),
        LogicalExpression::ValueSubquery(plan) => format!("VALUE {{ {} }}", fmt_inline(plan)),
        _ => format!("{expr:?}"),
    }
}

/// The plan of a subquery on one line, from its top operator down to its
/// scan: `Expand (n)->[:USES]->(_anon_0) <- NodeScan (n:Method)`.
fn fmt_inline(plan: &LogicalOperator) -> String {
    plan.explain_tree()
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" <- ")
}

/// An operand of `parent` for EXPLAIN, in parentheses where the order of
/// the operators would otherwise read differently: `n:A And (n:B Or n:C)`,
/// `a Sub (b Sub c)`.
fn fmt_operand(expr: &LogicalExpression, parent: BinaryOp, right: bool) -> String {
    let text = fmt_expr(expr);
    let LogicalExpression::Binary { op, .. } = expr else {
        return text;
    };
    let (child, outer) = (binding_strength(*op), binding_strength(parent));
    let associative = *op == parent
        && matches!(
            op,
            BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::Xor
                | BinaryOp::Add
                | BinaryOp::Mul
                | BinaryOp::Concat
        );
    if child < outer || (right && child == outer && !associative) {
        format!("({text})")
    } else {
        text
    }
}

/// How tightly `op` binds its operands, higher binding tighter.
fn binding_strength(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Or => 1,
        BinaryOp::Xor => 2,
        BinaryOp::And => 3,
        BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge
        | BinaryOp::SameElement => 4,
        BinaryOp::Add | BinaryOp::Sub => 6,
        BinaryOp::Mul | BinaryOp::Div | BinaryOp::Mod => 7,
        _ => 5,
    }
}

/// Format a triple component for EXPLAIN output.
fn fmt_triple_component(comp: &TripleComponent) -> String {
    match comp {
        TripleComponent::Variable(name) => format!("?{name}"),
        TripleComponent::Iri(iri) => format!("<{iri}>"),
        TripleComponent::Literal(val) => format!("{val}"),
        TripleComponent::LangLiteral { value, lang } => format!("\"{value}\"@{lang}"),
        TripleComponent::BlankNode(label) => format!("_:{label}"),
    }
}

/// Scan nodes from the graph.
#[derive(Debug, Clone)]
pub struct NodeScanOp {
    /// Variable name to bind the node to.
    pub variable: String,
    /// Optional label filter.
    pub label: Option<String>,
    /// Child operator (if any, for chained patterns).
    pub input: Option<Box<LogicalOperator>>,
}

/// Scan edges from the graph.
#[derive(Debug, Clone)]
pub struct EdgeScanOp {
    /// Variable name to bind the edge to.
    pub variable: String,
    /// Edge type filter (empty = match all types).
    pub edge_types: Vec<String>,
    /// Child operator (if any).
    pub input: Option<Box<LogicalOperator>>,
}

/// Path traversal mode for variable-length expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum PathMode {
    /// Allows repeated nodes and edges (default).
    #[default]
    Walk,
    /// No repeated edges.
    Trail,
    /// No repeated nodes except endpoints.
    Simple,
    /// No repeated nodes at all.
    Acyclic,
}

/// Expand from nodes to their neighbors.
#[derive(Debug, Clone)]
pub struct ExpandOp {
    /// Source node variable.
    pub from_variable: String,
    /// Target node variable to bind.
    pub to_variable: String,
    /// Edge variable to bind (optional).
    pub edge_variable: Option<String>,
    /// Direction of expansion.
    pub direction: ExpandDirection,
    /// Edge type filter (empty = match all types, multiple = match any).
    pub edge_types: Vec<String>,
    /// Minimum hops (for variable-length patterns).
    pub min_hops: u32,
    /// Maximum hops (for variable-length patterns).
    pub max_hops: Option<u32>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
    /// Path alias for variable-length patterns (e.g., `p` in `p = (a)-[*1..3]->(b)`).
    /// When set, a path length column will be output under this name.
    pub path_alias: Option<String>,
    /// Path traversal mode (WALK, TRAIL, SIMPLE, ACYCLIC).
    pub path_mode: PathMode,
    /// Whether the pattern has a quantifier (`*1..1`, `{1,1}`): its edge
    /// variable then binds the list of the path's edges, also for one hop.
    pub quantified: bool,
}

impl ExpandOp {
    /// Whether this expands a variable-length path. The GQL, Cypher and
    /// SQL/PGQ translators set `quantified` for one; other plans (Gremlin,
    /// built in code) only set hop bounds, so those count too.
    #[must_use]
    pub fn is_variable_length(&self) -> bool {
        self.quantified || self.min_hops != 1 || self.max_hops != Some(1)
    }

    /// Whether the edge variable binds one edge, or null for a path without
    /// one (GQL's questioned edge, `->?`), and not the list of the path's
    /// edges.
    #[must_use]
    pub fn binds_one_edge(&self) -> bool {
        !self.quantified && self.max_hops == Some(1)
    }
}

/// Direction for edge expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExpandDirection {
    /// Follow outgoing edges.
    Outgoing,
    /// Follow incoming edges.
    Incoming,
    /// Follow edges in either direction.
    Both,
}

/// Join two inputs.
#[derive(Debug, Clone)]
pub struct JoinOp {
    /// Left input.
    pub left: Box<LogicalOperator>,
    /// Right input.
    pub right: Box<LogicalOperator>,
    /// Join type.
    pub join_type: JoinType,
    /// Join conditions.
    pub conditions: Vec<JoinCondition>,
}

impl JoinOp {
    /// The sides whose columns the joined rows hold: not the right side of a
    /// semi- or anti-join, which only says whether a left row stays (an
    /// `EXISTS`), so a name bound there is another variable than the same name
    /// outside.
    pub(crate) fn passed_on(&self) -> impl Iterator<Item = &LogicalOperator> {
        let right = !matches!(self.join_type, JoinType::Semi | JoinType::Anti);
        std::iter::once(self.left.as_ref()).chain(right.then_some(self.right.as_ref()))
    }
}

/// Join type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum JoinType {
    /// Inner join.
    Inner,
    /// Left outer join.
    Left,
    /// Right outer join.
    Right,
    /// Full outer join.
    Full,
    /// Cross join (Cartesian product).
    Cross,
    /// Semi join (returns left rows with matching right rows).
    Semi,
    /// Anti join (returns left rows without matching right rows).
    Anti,
}

/// A join condition.
#[derive(Debug, Clone)]
pub struct JoinCondition {
    /// Left expression.
    pub left: LogicalExpression,
    /// Right expression.
    pub right: LogicalExpression,
}

/// Multi-way join for worst-case optimal joins (leapfrog).
///
/// Unlike binary `JoinOp`, this joins 3+ relations simultaneously
/// using the leapfrog trie join algorithm. Preferred for cyclic patterns
/// (triangles, cliques) where cascading binary joins hit O(N^2).
#[derive(Debug, Clone)]
pub struct MultiWayJoinOp {
    /// Input relations (one per relation in the join).
    pub inputs: Vec<LogicalOperator>,
    /// All pairwise join conditions.
    pub conditions: Vec<JoinCondition>,
    /// Variables shared across multiple inputs (intersection keys).
    pub shared_variables: Vec<String>,
}

/// Aggregate with grouping.
#[derive(Debug, Clone)]
pub struct AggregateOp {
    /// Group by expressions.
    pub group_by: Vec<LogicalExpression>,
    /// Aggregate functions.
    pub aggregates: Vec<AggregateExpr>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
    /// HAVING clause filter (applied after aggregation).
    pub having: Option<LogicalExpression>,
}

impl AggregateOp {
    /// The label whose nodes this aggregate only counts: `count(*)` and
    /// `count(n)` of the scanned node, none distinct, with no grouping and no
    /// `HAVING`, over a scan of one label and nothing else (`MATCH (n:Graph)
    /// RETURN count(*)`). The planner reads the store's count of the label
    /// for it, without the scan, and EXPLAIN shows that.
    #[must_use]
    pub fn counted_label(&self) -> Option<&str> {
        let LogicalOperator::NodeScan(scan) = self.input.as_ref() else {
            return None;
        };
        let (Some(label), None) = (&scan.label, &scan.input) else {
            return None;
        };
        let counts_nodes = |aggregate: &AggregateExpr| {
            !aggregate.distinct
                && aggregate.expression2.is_none()
                && match (aggregate.function, &aggregate.expression) {
                    (AggregateFunction::Count, None) => true,
                    (
                        AggregateFunction::Count | AggregateFunction::CountNonNull,
                        Some(LogicalExpression::Variable(variable)),
                    ) => *variable == scan.variable,
                    _ => false,
                }
        };
        (self.group_by.is_empty()
            && self.having.is_none()
            && !self.aggregates.is_empty()
            && self.aggregates.iter().all(counts_nodes))
        .then_some(label.as_str())
    }

    /// The shape a range fold reads this aggregate as: `count(*)`, `count(n)`,
    /// and `count`, `sum`, `avg`, `min` and `max` of properties of `n`, none
    /// distinct, with no grouping and no `HAVING`, over a filter on a scan of
    /// one label with no input, also through a projection that only names
    /// properties of `n` (SQL/PGQ's `COLUMNS (n.k AS len)`). Whether the
    /// filter is a range the scan can read is the planner's to say.
    #[must_use]
    pub fn range_fold_shape(&self) -> Option<RangeFoldShape<'_>> {
        // Every aggregate one the fold takes, checked before anything is
        // allocated: most aggregates are not.
        let folds = |aggregate: &AggregateExpr| {
            !aggregate.distinct
                && aggregate.expression2.is_none()
                && matches!(
                    aggregate.function,
                    AggregateFunction::Count
                        | AggregateFunction::CountNonNull
                        | AggregateFunction::Sum
                        | AggregateFunction::Avg
                        | AggregateFunction::Min
                        | AggregateFunction::Max
                )
        };
        if !self.group_by.is_empty()
            || self.having.is_some()
            || self.aggregates.is_empty()
            || !self.aggregates.iter().all(folds)
        {
            return None;
        }
        // A projection between (SQL/PGQ's `COLUMNS`) may only name properties
        // of the scanned node.
        let below = match self.input.as_ref() {
            LogicalOperator::Project(project) if !project.pass_through_input => {
                project.input.as_ref()
            }
            LogicalOperator::Return(project) if !project.distinct => project.input.as_ref(),
            other => other,
        };
        let LogicalOperator::Filter(filter) = below else {
            return None;
        };
        let LogicalOperator::NodeScan(scan) = filter.input.as_ref() else {
            return None;
        };
        let (Some(label), None) = (&scan.label, &scan.input) else {
            return None;
        };
        // Its items as (expression, alias), read once the shape is the fold's.
        let projection: Option<Vec<(&LogicalExpression, Option<&String>)>> =
            match self.input.as_ref() {
                LogicalOperator::Project(project) => Some(
                    project
                        .projections
                        .iter()
                        .map(|item| (&item.expression, item.alias.as_ref()))
                        .collect(),
                ),
                LogicalOperator::Return(project) => Some(
                    project
                        .items
                        .iter()
                        .map(|item| (&item.expression, item.alias.as_ref()))
                        .collect(),
                ),
                _ => None,
            };
        let named: Vec<(&str, &str)> = match &projection {
            Some(items) => items
                .iter()
                .map(|(expression, alias)| match (expression, alias) {
                    (LogicalExpression::Property { variable, property }, Some(alias))
                        if *variable == scan.variable =>
                    {
                        Some((alias.as_str(), property.as_str()))
                    }
                    _ => None,
                })
                .collect::<Option<_>>()?,
            None => Vec::new(),
        };
        let mut reads = Vec::with_capacity(self.aggregates.len());
        for aggregate in &self.aggregates {
            let counts = matches!(
                aggregate.function,
                AggregateFunction::Count | AggregateFunction::CountNonNull
            );
            let read = match &aggregate.expression {
                None if aggregate.function == AggregateFunction::Count => Some(None),
                // The scanned node is never null: its count counts the rows.
                Some(LogicalExpression::Variable(variable))
                    if counts && projection.is_none() && *variable == scan.variable =>
                {
                    Some(None)
                }
                Some(LogicalExpression::Property { variable, property })
                    if projection.is_none() && *variable == scan.variable =>
                {
                    Some(Some(property.as_str()))
                }
                Some(LogicalExpression::Variable(alias)) if projection.is_some() => named
                    .iter()
                    .find(|(name, _)| name == alias)
                    .map(|(_, property)| Some(*property)),
                _ => None,
            };
            reads.push(read?);
        }
        Some(RangeFoldShape {
            filter,
            variable: &scan.variable,
            label,
            reads,
            through_projection: projection.is_some(),
        })
    }

    /// The filter of the aggregate's [range fold shape](Self::range_fold_shape),
    /// for the hint `EXPLAIN` shows on it.
    pub(crate) fn range_fold_filter_mut(&mut self) -> Option<&mut FilterOp> {
        self.range_fold_shape()?;
        let below = match self.input.as_mut() {
            LogicalOperator::Project(project) => project.input.as_mut(),
            LogicalOperator::Return(project) => project.input.as_mut(),
            other => other,
        };
        match below {
            LogicalOperator::Filter(filter) => Some(filter),
            _ => None,
        }
    }
}

/// What a range fold reads an aggregate as (see
/// [`AggregateOp::range_fold_shape`]).
#[derive(Debug)]
pub struct RangeFoldShape<'a> {
    /// The filter whose range the fold reads.
    pub filter: &'a FilterOp,
    /// The scanned node.
    pub variable: &'a str,
    /// The scanned label.
    pub label: &'a str,
    /// The property each aggregate reads, in order: `None` for a count of the
    /// rows.
    pub reads: Vec<Option<&'a str>>,
    /// Whether a projection that names properties stands between the
    /// aggregate and the filter.
    pub through_projection: bool,
}

/// Whether a horizontal aggregate operates on edges or nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum EntityKind {
    /// Aggregate over edges in a path.
    Edge,
    /// Aggregate over nodes in a path.
    Node,
}

/// Per-row aggregation over a list-valued column (horizontal aggregation, GE09).
///
/// For each input row, reads a list of entity IDs from `list_column`, accesses
/// `property` on each entity, computes the aggregate, and emits the scalar result.
#[derive(Debug, Clone)]
pub struct HorizontalAggregateOp {
    /// The list column name: a group variable (`e` of `-[e]->{1,3}`), the
    /// list of the edge ids of each path.
    pub list_column: String,
    /// Whether the list contains edge IDs or node IDs.
    pub entity_kind: EntityKind,
    /// The aggregate function to apply.
    pub function: AggregateFunction,
    /// Whether the aggregate reads each distinct value once.
    pub distinct: bool,
    /// The percentile of `PERCENTILE_DISC` and `PERCENTILE_CONT`, as written:
    /// the planner evaluates it once (see [`AggregateExpr::percentile`]).
    pub percentile: Option<LogicalExpression>,
    /// The separator of `LISTAGG` and `GROUP_CONCAT`.
    pub separator: Option<String>,
    /// The property to access on each entity.
    pub property: String,
    /// Output alias for the result column.
    pub alias: String,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// An aggregate expression.
#[derive(Debug, Clone)]
pub struct AggregateExpr {
    /// Aggregate function.
    pub function: AggregateFunction,
    /// Expression to aggregate (first/only argument, y for binary set functions).
    pub expression: Option<LogicalExpression>,
    /// Second expression for binary set functions (x for COVAR, CORR, REGR_*).
    pub expression2: Option<LogicalExpression>,
    /// Whether to use DISTINCT.
    pub distinct: bool,
    /// Alias for the result.
    pub alias: Option<String>,
    /// The percentile of `PERCENTILE_DISC` and `PERCENTILE_CONT`, as written:
    /// a literal, a parameter or an expression of them, constant over the
    /// aggregation. The planner evaluates it once, after the parameters are
    /// substituted, and refuses one outside 0 to 1.
    pub percentile: Option<LogicalExpression>,
    /// Separator string for GROUP_CONCAT / LISTAGG (defaults to space for GROUP_CONCAT, comma for LISTAGG).
    pub separator: Option<String>,
    /// Whether a `collect` keeps a null operand as an item: set only by the
    /// rewrite of a pattern comprehension, whose list has one item per match,
    /// a null projection among them. No function name sets it.
    pub keep_nulls: bool,
}

/// What a call resolves to: a built-in function, or an aggregate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Callee {
    /// A built-in function the expression evaluator computes.
    Builtin(BuiltinFunction),
    /// An aggregate, which groups rows.
    Aggregate(AggregateFunction),
}

#[cfg(test)]
impl Callee {
    /// The callee `name` resolves to, for tests that build calls by hand.
    ///
    /// # Panics
    ///
    /// When `name` is neither an aggregate nor a built-in function.
    pub(crate) fn named(name: &str) -> Self {
        AggregateFunction::from_name(name)
            .map(Self::Aggregate)
            .or_else(|| BuiltinFunction::from_name(name).map(Self::Builtin))
            .unwrap_or_else(|| panic!("{name} is no function"))
    }
}

impl LogicalExpression {
    /// Whether this is the `*` of a `RETURN *`, not a variable of that name.
    pub(crate) fn is_star(&self) -> bool {
        matches!(self, Self::Variable(name) if name == STAR)
    }

    /// The built-in function this calls, if it is a call of one.
    #[cfg(any(feature = "gql", feature = "cypher", test))]
    pub(crate) fn called(&self) -> Option<BuiltinFunction> {
        match self {
            Self::FunctionCall {
                callee: Callee::Builtin(function),
                ..
            } => Some(*function),
            _ => None,
        }
    }

    /// A call of `function` the planner or a translator makes itself (a
    /// label in a pattern becomes `hasLabel`), named by the function's name.
    #[must_use]
    pub fn builtin(function: BuiltinFunction, args: Vec<LogicalExpression>) -> Self {
        Self::FunctionCall {
            callee: Callee::Builtin(function),
            name: function.name().to_string(),
            args,
            distinct: false,
        }
    }
}

/// Aggregate function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AggregateFunction {
    /// Count all rows (COUNT(*)).
    Count,
    /// Count non-null values (COUNT(expr)).
    CountNonNull,
    /// Sum values.
    Sum,
    /// Average values.
    Avg,
    /// Minimum value.
    Min,
    /// Maximum value.
    Max,
    /// Collect into list.
    Collect,
    /// Sample standard deviation (STDEV).
    StdDev,
    /// Population standard deviation (STDEVP).
    StdDevPop,
    /// Sample variance (VAR_SAMP / VARIANCE).
    Variance,
    /// Population variance (VAR_POP).
    VariancePop,
    /// Discrete percentile (PERCENTILE_DISC).
    PercentileDisc,
    /// Continuous percentile (PERCENTILE_CONT).
    PercentileCont,
    /// Concatenate values with separator (GROUP_CONCAT).
    GroupConcat,
    /// Return an arbitrary value from the group (SAMPLE).
    Sample,
    /// Sample covariance (COVAR_SAMP(y, x)).
    CovarSamp,
    /// Population covariance (COVAR_POP(y, x)).
    CovarPop,
    /// Pearson correlation coefficient (CORR(y, x)).
    Corr,
    /// Regression slope (REGR_SLOPE(y, x)).
    RegrSlope,
    /// Regression intercept (REGR_INTERCEPT(y, x)).
    RegrIntercept,
    /// Coefficient of determination (REGR_R2(y, x)).
    RegrR2,
    /// Regression count of non-null pairs (REGR_COUNT(y, x)).
    RegrCount,
    /// Regression sum of squares for x (REGR_SXX(y, x)).
    RegrSxx,
    /// Regression sum of squares for y (REGR_SYY(y, x)).
    RegrSyy,
    /// Regression sum of cross-products (REGR_SXY(y, x)).
    RegrSxy,
    /// Regression average of x (REGR_AVGX(y, x)).
    RegrAvgx,
    /// Regression average of y (REGR_AVGY(y, x)).
    RegrAvgy,
}

impl AggregateFunction {
    /// Every spelling of an aggregate, with its function; case does not
    /// matter. `count` is [`Count`](Self::Count): the translators turn
    /// `count(x)` into [`CountNonNull`](Self::CountNonNull) themselves.
    #[cfg(any(
        test,
        feature = "gql",
        feature = "cypher",
        feature = "sql-pgq",
        feature = "sparql"
    ))]
    pub(crate) const ALIASES: &'static [(&'static str, AggregateFunction)] = &[
        ("count", Self::Count),
        ("sum", Self::Sum),
        ("avg", Self::Avg),
        ("min", Self::Min),
        ("max", Self::Max),
        ("collect", Self::Collect),
        // The ISO GQL name of `collect`.
        ("collect_list", Self::Collect),
        ("stdev", Self::StdDev),
        ("stddev", Self::StdDev),
        ("stddev_samp", Self::StdDev),
        ("stdevp", Self::StdDevPop),
        ("stddevp", Self::StdDevPop),
        ("stddev_pop", Self::StdDevPop),
        ("variance", Self::Variance),
        ("var_samp", Self::Variance),
        ("var_pop", Self::VariancePop),
        ("percentile_disc", Self::PercentileDisc),
        ("percentileDisc", Self::PercentileDisc),
        ("percentile_cont", Self::PercentileCont),
        ("percentileCont", Self::PercentileCont),
        ("group_concat", Self::GroupConcat),
        ("groupConcat", Self::GroupConcat),
        ("listagg", Self::GroupConcat),
        ("sample", Self::Sample),
        ("covar_samp", Self::CovarSamp),
        ("covar_pop", Self::CovarPop),
        ("corr", Self::Corr),
        ("regr_slope", Self::RegrSlope),
        ("regr_intercept", Self::RegrIntercept),
        ("regr_r2", Self::RegrR2),
        ("regr_count", Self::RegrCount),
        ("regr_sxx", Self::RegrSxx),
        ("regr_syy", Self::RegrSyy),
        ("regr_sxy", Self::RegrSxy),
        ("regr_avgx", Self::RegrAvgx),
        ("regr_avgy", Self::RegrAvgy),
    ];

    /// The aggregate a call names, in any case.
    #[cfg(any(
        test,
        feature = "gql",
        feature = "cypher",
        feature = "sql-pgq",
        feature = "sparql"
    ))]
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALIASES
            .iter()
            .find(|(alias, _)| alias.eq_ignore_ascii_case(name))
            .map(|&(_, function)| function)
    }
}

/// Hint about how a filter will be executed at the physical level.
///
/// Set during EXPLAIN annotation to communicate pushdown decisions.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum PushdownHint {
    /// Equality predicate resolved via a property index.
    IndexLookup {
        /// The indexed property name.
        property: String,
    },
    /// Range predicate resolved via a range/btree index.
    RangeScan {
        /// The indexed property name.
        property: String,
    },
    /// A range the aggregate over it folds in one store call (see
    /// [`AggregateOp::range_fold_shape`]).
    RangeFold {
        /// The range's property.
        property: String,
    },
    /// No index available, but label narrows the scan before filtering.
    LabelFirst,
    /// The predicate requires one of several labels: the scan reads the
    /// nodes of those labels, each once, instead of every node.
    LabelUnion {
        /// The labels, as the predicate names them.
        labels: Vec<String>,
    },
    /// The node is looked up by ID for each input row.
    IdSeek,
    /// The filter pins the target of its expand by a key: the expand finds the
    /// nodes that hold it once and goes on from them.
    ExpandToKey {
        /// The indexed property, or `id()`.
        key: String,
        /// What the label checks of the whole chain of filters over the expand say of the nodes
        /// that hold it, which this filter alone may not show.
        labels: grafeo_core::execution::operators::KeyLabels,
    },
    /// The filter's expand closes a cycle right after another hop: the two
    /// intersect the lists of the bound nodes they meet between.
    IntersectExpand {
        /// The variable of the node the last hop comes back to.
        target: String,
    },
    /// The filter's expand closes a cycle: it looks up the edges to the node
    /// `target` of each row instead of listing every edge.
    ExpandInto {
        /// The variable of the node the expand comes back to.
        target: String,
    },
    /// The nodes are scanned once and joined to the input's rows by hash on
    /// values that must be equal: each key is the value of the scanned node,
    /// then that of the row.
    HashJoin {
        /// The keys, as the filter writes them.
        keys: Vec<(LogicalExpression, LogicalExpression)>,
    },
    /// A key's holders come from the indexes of some labels and a read of the key's column for
    /// the rest.
    IndexesAndRemainder {
        /// The key.
        property: String,
    },
    /// A key's holders come from a read of the key's column, with no index.
    KeyColumn {
        /// The key.
        property: String,
    },
    /// The filter pins a key that only other labels have an index on, so it reads no index:
    /// `EXPLAIN` says so beside the path it takes.
    NoIndex {
        /// The key.
        key: String,
        /// The labels with an index on it.
        labels: Vec<String>,
        /// The path the filter takes.
        then: Option<Box<PushdownHint>>,
    },
}

/// Filter rows based on a predicate.
#[derive(Debug, Clone)]
pub struct FilterOp {
    /// The filter predicate.
    pub predicate: LogicalExpression,
    /// Input operator.
    pub input: Box<LogicalOperator>,
    /// Optional hint about pushdown strategy (populated by EXPLAIN).
    pub pushdown_hint: Option<PushdownHint>,
}

/// Project specific columns.
#[derive(Debug, Clone)]
pub struct ProjectOp {
    /// Columns to project.
    pub projections: Vec<Projection>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
    /// When true, all input columns are passed through and the explicit
    /// projections are appended as additional output columns. Used by GQL
    /// LET clauses which add bindings without replacing the existing scope.
    pub pass_through_input: bool,
    /// The names that a repeated GQL pattern binds here, or below for this to
    /// pass on, each to the list of the elements it names, one per repetition
    /// (group variables, ISO/IEC 39075:2024 16.7), with what its items are.
    pub group_variables: Vec<(String, EntityKind)>,
}

/// A single projection (column selection or computation).
#[derive(Debug, Clone)]
pub struct Projection {
    /// Expression to compute.
    pub expression: LogicalExpression,
    /// Alias for the result.
    pub alias: Option<String>,
}

/// Limit the number of results.
#[derive(Debug, Clone)]
pub struct LimitOp {
    /// Maximum number of rows to return (literal or parameter reference).
    pub count: CountExpr,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Skip a number of results.
#[derive(Debug, Clone)]
pub struct SkipOp {
    /// Number of rows to skip (literal or parameter reference).
    pub count: CountExpr,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Sort results.
#[derive(Debug, Clone)]
pub struct SortOp {
    /// Sort keys.
    pub keys: Vec<SortKey>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
    /// Whether the nodes and edges of the RETURN it sorts go on as references, for a query around
    /// it, where a statement's own result gets their records. The planner sets it for the body of
    /// a `CALL` or a `VALUE`, and the GQL translator for a RETURN before `NEXT`.
    pub passes_on: bool,
}

/// A sort key.
#[derive(Debug, Clone)]
pub struct SortKey {
    /// Expression to sort by.
    pub expression: LogicalExpression,
    /// Sort order.
    pub order: SortOrder,
    /// Optional null ordering (NULLS FIRST / NULLS LAST).
    pub nulls: Option<NullsOrdering>,
}

/// Sort order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SortOrder {
    /// Ascending order.
    Ascending,
    /// Descending order.
    Descending,
}

/// Null ordering for sort operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NullsOrdering {
    /// Nulls sort before all non-null values.
    First,
    /// Nulls sort after all non-null values.
    Last,
}

/// Read every row of the input before the first one goes on.
#[derive(Debug, Clone)]
pub struct EagerOp {
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Remove duplicate results.
#[derive(Debug, Clone)]
pub struct DistinctOp {
    /// Input operator.
    pub input: Box<LogicalOperator>,
    /// The columns to compare.
    pub columns: DistinctColumns,
}

/// The columns a [`DistinctOp`] compares.
#[derive(Debug, Clone)]
pub enum DistinctColumns {
    /// Every column.
    All,
    /// The columns with these names, or every column when there is none.
    Only(Vec<String>),
    /// The columns a `*` stands for: every one but those the engine adds for
    /// what a pattern leaves unnamed (see `is_unnamed`). It holds the names
    /// the translator made up for such a node, edge or path.
    Star(BTreeSet<String>),
}

/// How the names start that the planner and the optimizer give to what a
/// pattern leaves unnamed, and to the parts of a path beside the path itself.
const PATTERN_COLUMNS: [&str; 6] = [
    "_anon_edge_",
    "_cycle_end_",
    "_bound_edge_",
    "_path_nodes_",
    "_path_edges_",
    "_path_length_",
];

/// Whether the column `name` is one the engine added for what a pattern leaves
/// unnamed: a name of `unnamed`, or one the planner makes up for a pattern, and
/// none of `written` (see [`is_spelled`]).
pub(crate) fn is_unnamed(
    name: &str,
    unnamed: &BTreeSet<String>,
    written: &BTreeSet<String>,
) -> bool {
    let made_up = unnamed.contains(name)
        || PATTERN_COLUMNS
            .iter()
            .any(|prefix| name.starts_with(prefix));
    made_up && !is_spelled(name, written)
}

/// Whether a statement can name the column `name`. The names the engine makes
/// up (for an unnamed node or edge, the parts of a path, a helper column) are
/// one word that starts with `_` and that the statement does not spell;
/// `written` holds the words of the statement that start so. A name in
/// backquotes can be more than its first word.
pub(crate) fn is_spelled(name: &str, written: &BTreeSet<String>) -> bool {
    let word = name
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .next()
        .unwrap_or(name);
    !name.starts_with('_') || written.contains(word) || written.contains(name)
}

/// The start of the name a column of a `CALL` without `YIELD` has where the
/// statement gives its own name to something else. Its control character keeps
/// it apart from any name a person writes, as do the ones in the marks in
/// a `CALL (*)` body: `\u{2}` for all such columns, `\u{1}n` for no longer `n`. A projection of
/// `\u{3}7\u{3}` notes the names of the rows below a `WITH`; `\u{3}7\u{3}n` in a bare pattern above
/// it is an error where they have `n`, and `\u{2}\u{3}n` one where no column is `n`.
pub(crate) const HIDDEN_COLUMN: &str = "_hidden\u{1}";

/// The name a result gives `column`, one of `columns`: its own, also for a
/// [`HIDDEN_COLUMN`], or `None` when another column has that name.
pub(crate) fn shown_name<'a>(column: &'a str, columns: &[String]) -> Option<&'a str> {
    (column.strip_prefix(HIDDEN_COLUMN)).map_or(Some(column), |name| {
        (!columns.iter().any(|other| other == name)).then_some(name)
    })
}

/// Whether a `RETURN *` gives the column `name`: one [`is_spelled`], and not
/// of a form the engine names its own columns by without asking `written`,
/// which holds the words of comments and strings too. A `DISTINCT` asks
/// [`is_unnamed`] instead: a column too many repeats a row, one too few loses it.
pub(crate) fn is_in_star(name: &str, written: &BTreeSet<String>) -> bool {
    const HELPER_COLUMNS: [&str; 12] = [
        "_edge_count",
        "_vscore_",
        "_tscore_",
        "__subquery_",
        "__delete_expr_",
        "__set_expr_",
        "__expr_",
        "__list__",
        "__unwind_list__",
        "__mark_",
        "__tp_",
        "__counted",
    ];
    is_spelled(name, written)
        && !(PATTERN_COLUMNS.iter().chain(&HELPER_COLUMNS)).any(|form| name.starts_with(form))
}

/// Create the nodes and edges of the patterns of an `INSERT` or `CREATE`
/// clause, in order, for each input row.
///
/// One operator for the whole clause, where a [`CreateNodeOp`] or
/// [`CreateEdgeOp`] per node or edge would nest one level per pattern: every
/// stage walks the plan recursively, so a clause of thousands of patterns
/// stays one level deep (see [`crate::query::limits`]).
#[derive(Debug, Clone)]
pub struct CreateOp {
    /// What to create for each row, in order: an edge's endpoints are bound
    /// by the input rows or created before it.
    pub elements: Vec<CreateElement>,
    /// Input operator; `None` for a clause that starts the statement, which
    /// runs once.
    pub input: Option<Box<LogicalOperator>>,
    /// The MERGE pattern the elements create, claimed for each row once they
    /// are created: set on the create branch of a MERGE, `None` for an
    /// INSERT or CREATE. Shared, as a cached plan is cloned for each run.
    pub claim: Option<std::sync::Arc<PatternClaim>>,
}

/// The MERGE pattern a [`CreateOp`] creates, in path order, as its claim
/// reads it: the labels, types and property values are the elements' own,
/// the MERGE pattern's (see `grafeo_core::execution::operators::merge_claim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatternClaim {
    /// The node variables in path order: the start, then each relationship's
    /// far end. One the input rows hold is a bound node; any other is the
    /// node the first [`CreateElement::Node`] of the variable creates.
    pub nodes: Vec<String>,
    /// Per relationship in path order: the index of its
    /// [`CreateElement::Edge`] in the elements, and whether it matches either
    /// way (an undirected relationship, created left to right).
    pub relationships: Vec<(usize, bool)>,
}

impl CreateOp {
    /// The variables the operator binds, in order: each node and each named
    /// edge it creates.
    pub fn variables(&self) -> impl Iterator<Item = &str> {
        self.elements.iter().filter_map(|element| match element {
            CreateElement::Node { variable, .. } => Some(variable.as_str()),
            CreateElement::Edge { variable, .. } => variable.as_deref(),
        })
    }

    /// The expressions of the property values, in order.
    pub fn property_values(&self) -> impl Iterator<Item = &LogicalExpression> {
        self.elements
            .iter()
            .flat_map(|element| element.properties().iter().map(|(_, value)| value))
    }

    /// The expressions of the property values, in order, to change.
    pub fn property_values_mut(&mut self) -> impl Iterator<Item = &mut LogicalExpression> {
        self.elements.iter_mut().flat_map(|element| {
            let properties = match element {
                CreateElement::Node { properties, .. } | CreateElement::Edge { properties, .. } => {
                    properties
                }
            };
            properties.iter_mut().map(|(_, value)| value)
        })
    }

    /// The elements as EXPLAIN lists them: `(a:Person), (a)-[e:KNOWS]->(b)`.
    #[must_use]
    pub fn describe(&self) -> String {
        let elements: Vec<String> = self
            .elements
            .iter()
            .map(|element| match element {
                CreateElement::Node {
                    variable, labels, ..
                } => format!("({variable}:{})", labels.join(":")),
                CreateElement::Edge {
                    variable,
                    from_variable,
                    to_variable,
                    edge_type,
                    ..
                } => format!(
                    "({from_variable})-[{}:{edge_type}]->({to_variable})",
                    variable.as_deref().unwrap_or("?")
                ),
            })
            .collect();
        let elements = elements.join(", ");
        if self.claim.is_some() {
            format!("{elements} claims MERGE pattern")
        } else {
            elements
        }
    }
}

/// A node or an edge a [`CreateOp`] creates.
#[derive(Debug, Clone)]
pub enum CreateElement {
    /// A new node.
    Node {
        /// Variable name to bind the created node to.
        variable: String,
        /// Labels for the new node.
        labels: Vec<String>,
        /// Properties for the new node.
        properties: Vec<(String, LogicalExpression)>,
    },
    /// A new edge between two nodes of the row.
    Edge {
        /// Variable name to bind the created edge to.
        variable: Option<String>,
        /// Source node variable.
        from_variable: String,
        /// Target node variable.
        to_variable: String,
        /// Edge type.
        edge_type: String,
        /// Properties for the new edge.
        properties: Vec<(String, LogicalExpression)>,
    },
}

impl CreateElement {
    /// The properties of the new node or edge.
    #[must_use]
    pub fn properties(&self) -> &[(String, LogicalExpression)] {
        match self {
            Self::Node { properties, .. } | Self::Edge { properties, .. } => properties,
        }
    }
}

/// Create a new node.
#[derive(Debug, Clone)]
pub struct CreateNodeOp {
    /// Variable name to bind the created node to.
    pub variable: String,
    /// Labels for the new node.
    pub labels: Vec<String>,
    /// Properties for the new node.
    pub properties: Vec<(String, LogicalExpression)>,
    /// Input operator (for chained creates).
    pub input: Option<Box<LogicalOperator>>,
}

/// Create a new edge.
#[derive(Debug, Clone)]
pub struct CreateEdgeOp {
    /// Variable name to bind the created edge to.
    pub variable: Option<String>,
    /// Source node variable.
    pub from_variable: String,
    /// Target node variable.
    pub to_variable: String,
    /// Edge type.
    pub edge_type: String,
    /// Properties for the new edge.
    pub properties: Vec<(String, LogicalExpression)>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// A `DELETE` clause: deletes the nodes and edges its items name, all of them
/// by the end of the clause (ISO/IEC 39075 13.5).
#[derive(Debug, Clone)]
pub struct DeleteOp {
    /// The variables of the items, in the order the clause names them; an
    /// item that is an expression is computed below, into a variable.
    pub variables: Vec<String>,
    /// Whether a node's edges are deleted with it (`DETACH`); without, a
    /// node with an edge the clause leaves is an error.
    pub detach: bool,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Set properties on a node or edge.
#[derive(Debug, Clone)]
pub struct SetPropertyOp {
    /// Variable of the entity to update.
    pub variable: String,
    /// Properties to set (name -> expression).
    pub properties: Vec<(String, LogicalExpression)>,
    /// Whether to replace all properties (vs. merge).
    pub replace: bool,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Add labels to a node.
#[derive(Debug, Clone)]
pub struct AddLabelOp {
    /// Variable of the node to update.
    pub variable: String,
    /// Labels to add.
    pub labels: Vec<String>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Remove labels from a node.
#[derive(Debug, Clone)]
pub struct RemoveLabelOp {
    /// Variable of the node to update.
    pub variable: String,
    /// Labels to remove.
    pub labels: Vec<String>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

// ==================== RDF/SPARQL Operators ====================

/// The dataset of a query with a `FROM` or `FROM NAMED` clause, or of an update's `WHERE` under
/// `WITH`: what its basic patterns and its `GRAPH` patterns read.
#[derive(Debug, Clone, Default)]
pub struct DatasetRestriction {
    /// The graphs whose merge is the default graph; none: an empty default graph, as `FROM NAMED`
    /// alone makes (SPARQL 1.1 sec 13.2).
    pub default_graphs: Vec<String>,
    /// The graphs a `GRAPH` pattern visits.
    pub named_graphs: DatasetNamedGraphs,
}

impl DatasetRestriction {
    /// The named graphs when the dataset lists them, rather than having the store's.
    #[must_use]
    pub fn listed_named_graphs(&self) -> Option<&[String]> {
        match &self.named_graphs {
            DatasetNamedGraphs::OfTheStore => None,
            DatasetNamedGraphs::Listed(names) => Some(names),
        }
    }
}

/// The named graphs of a dataset.
#[derive(Debug, Clone, Default)]
pub enum DatasetNamedGraphs {
    /// The store's: `WITH` sets the default graph alone (SPARQL 1.1 Update sec 3.1.3).
    #[default]
    OfTheStore,
    /// These alone: what `FROM NAMED` lists, and none with `FROM` alone (SPARQL 1.1 sec 13.2).
    Listed(Vec<String>),
}

/// Endpoint reachability for an outer SPARQL `+`, `*` or `?` property path.
#[derive(Debug, Clone)]
pub struct PropertyPathOp {
    /// Starting term or variable.
    pub subject: TripleComponent,
    /// Ending term or variable.
    pub object: TripleComponent,
    /// Finite path the outer quantifier applies to.
    pub path: grafeo_core::execution::operators::PathStep,
    /// Whether the zero-length path is included (`*` and `?`).
    pub zero_length: bool,
    /// Whether the path may be taken more than once (`+` and `*`).
    pub repeats: bool,
    /// Active named graph or graph variable; absent for the default graph.
    pub graph: Option<TripleComponent>,
    /// Dataset restriction from FROM / FROM NAMED.
    pub dataset: Option<DatasetRestriction>,
}

/// The hidden name the pattern of a `GRAPH ?variable` group reads its graph under where its reads
/// are not `?variable`'s (see [`GroupGraph`]); `depth` counts the `GRAPH` groups around the group,
/// so nested groups of one variable read theirs apart. No query can write the name
/// ([`is_hidden_variable`]).
#[must_use]
pub fn group_graph_name(variable: &str, depth: usize) -> String {
    format!("{HIDDEN_PREFIX}{variable} at {depth}")
}

/// Whether `name` is a hidden name: one no query can write, which no solution shows (`SELECT *`
/// leaves it out) and no pattern shares as a variable of its own (see [`group_graph_name`]).
#[must_use]
pub fn is_hidden_variable(name: &str) -> bool {
    name.starts_with(HIDDEN_PREFIX)
}

/// The start of every hidden name: a variable has no space.
const HIDDEN_PREFIX: &str = "graph of GRAPH ?";

/// How the pattern of a `GRAPH ?g` group reads its graph where that is not `?g` (SPARQL 1.1 sec
/// 18.6 evaluates the pattern in each graph, then joins it with `?g` bound to that graph).
#[derive(Debug, Clone)]
pub struct GroupGraph {
    /// The hidden name it reads the graph under (see [`group_graph_name`]).
    pub name: String,
    /// Whether the whole pattern reads it so: the pattern names `?g` itself, which is then free in
    /// it. Otherwise only its sub-selects do, whose names are their own, and its other reads bind
    /// `?g`.
    pub whole_pattern: bool,
}

/// The named graphs of the dataset, one row per graph with `variable` bound
/// to its IRI: the one solution of an empty pattern in `GRAPH ?g { ... }`,
/// which SPARQL evaluates once per named graph (SPARQL 1.1 sec 18.6).
#[derive(Debug, Clone)]
pub struct NamedGraphsOp {
    /// The graph variable.
    pub variable: String,
    /// FROM NAMED: when it lists graphs, those are the named graphs.
    pub dataset: Option<DatasetRestriction>,
}

/// One row of the values of `names`, as the row an `EXISTS` is tested for binds them.
#[derive(Debug, Clone)]
pub struct RowValuesOp {
    /// The names, which are the columns.
    pub names: Vec<String>,
}

/// The graph of a `GRAPH` pattern.
#[derive(Debug, Clone)]
pub enum NamedGraph {
    /// One graph, by its IRI.
    Iri(String),
    /// Every named graph of the dataset in turn, this variable bound to its IRI.
    Variable(String),
}

impl fmt::Display for NamedGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Iri(iri) => write!(f, "<{iri}>"),
            Self::Variable(variable) => write!(f, "?{variable}"),
        }
    }
}

/// A pattern evaluated in a named graph of the dataset (SPARQL 1.1 sec 18.6): nothing when the
/// dataset has no such graph, whatever the pattern gives without reading it, and with a variable
/// once per graph, so a sub-SELECT's aggregate, `ORDER BY` and `LIMIT` are per graph. The planner
/// lists the graphs per run, so a cached plan holds no list.
#[derive(Debug, Clone)]
pub struct InNamedGraphOp {
    /// The graph or graphs it is evaluated in.
    pub graph: NamedGraph,
    /// FROM NAMED: when it lists graphs, those are the named graphs.
    pub dataset: Option<DatasetRestriction>,
    /// The pattern, its scans already reading the graph.
    pub input: Box<LogicalOperator>,
    /// With a variable, how the pattern reads the graph where it is not the variable's.
    pub read_as: Option<GroupGraph>,
}

/// Scan RDF triples matching a pattern.
#[derive(Debug, Clone)]
pub struct TripleScanOp {
    /// Subject pattern (variable name or IRI).
    pub subject: TripleComponent,
    /// Predicate pattern (variable name or IRI).
    pub predicate: TripleComponent,
    /// Object pattern (variable name, IRI, or literal).
    pub object: TripleComponent,
    /// Named graph (optional).
    pub graph: Option<TripleComponent>,
    /// Input operator (for chained patterns).
    pub input: Option<Box<LogicalOperator>>,
    /// Dataset restriction from SPARQL FROM / FROM NAMED clauses.
    pub dataset: Option<DatasetRestriction>,
}

/// The graphs a triple scan reads, as its scan reads them: what its estimates are taken from.
#[derive(Debug, PartialEq, Eq)]
pub enum GraphsRead<'a> {
    /// The store's default graph.
    Default,
    /// These named graphs, merged; none reads nothing.
    Named(Vec<&'a str>),
    /// Every named graph of the store: `GRAPH ?g` without `FROM NAMED`.
    EveryNamed,
}

impl TripleScanOp {
    /// The graphs the scan reads (see [`graphs_read`]).
    #[must_use]
    pub fn graphs_read(&self) -> GraphsRead<'_> {
        graphs_read(self.graph.as_ref(), self.dataset.as_ref())
    }
}

impl PropertyPathOp {
    /// The graphs the path searches (see [`graphs_read`]).
    #[must_use]
    pub fn graphs_read(&self) -> GraphsRead<'_> {
        graphs_read(self.graph.as_ref(), self.dataset.as_ref())
    }
}

/// The graphs a pattern or path in `graph` under `dataset` reads, as the scan and the path search
/// read them: in `GRAPH <iri>` its graph (none when the dataset does not list it), in `GRAPH ?g`
/// the dataset's named graphs or every named graph, and outside a `GRAPH` the graphs `FROM`
/// merges, or the default graph without a dataset. Each graph once.
#[must_use]
pub fn graphs_read<'a>(
    graph: Option<&'a TripleComponent>,
    dataset: Option<&'a DatasetRestriction>,
) -> GraphsRead<'a> {
    let once = |names: &'a [String]| {
        let mut names: Vec<&str> = names.iter().map(String::as_str).collect();
        grafeo_common::utils::sorting::sort_rarely_by(&mut names, Ord::cmp);
        names.dedup();
        GraphsRead::Named(names)
    };
    let listed = dataset.and_then(DatasetRestriction::listed_named_graphs);
    let name = match graph {
        Some(TripleComponent::Variable(_)) => {
            return listed.map_or(GraphsRead::EveryNamed, once);
        }
        Some(TripleComponent::Iri(name)) => Some(name.as_str()),
        Some(TripleComponent::Literal(Value::String(name))) => Some(name.as_str()),
        _ => None,
    };
    match (name, dataset) {
        (Some(name), _) if listed.is_some_and(|names| !names.iter().any(|n| n == name)) => {
            GraphsRead::Named(Vec::new())
        }
        (Some(name), _) => GraphsRead::Named(vec![name]),
        (None, Some(dataset)) => once(&dataset.default_graphs),
        (None, None) => GraphsRead::Default,
    }
}

/// A component of a triple pattern.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum TripleComponent {
    /// A variable to bind.
    Variable(String),
    /// A constant IRI.
    Iri(String),
    /// A constant literal value.
    Literal(Value),
    /// A language-tagged string literal (RDF `rdf:langString`).
    ///
    /// Carries the lexical value and the BCP47 language tag separately so that
    /// the tag survives the translator to planner to RDF store round-trip.
    LangLiteral {
        /// The lexical string value.
        value: String,
        /// BCP47 language tag, e.g. `"fr"`, `"en-GB"`.
        lang: String,
    },
    /// A blank node with a scoped label (used in INSERT DATA).
    BlankNode(String),
}

impl TripleComponent {
    /// Returns the variable name if this component is a `Variable`, or `None`.
    #[must_use]
    pub fn as_variable(&self) -> Option<&str> {
        match self {
            Self::Variable(v) => Some(v),
            _ => None,
        }
    }
}

/// Union of multiple result sets.
#[derive(Debug, Clone)]
pub struct UnionOp {
    /// Inputs to union together.
    pub inputs: Vec<LogicalOperator>,
}

/// Set difference: rows in left that are not in right.
#[derive(Debug, Clone)]
pub struct ExceptOp {
    /// Left input.
    pub left: Box<LogicalOperator>,
    /// Right input (rows to exclude).
    pub right: Box<LogicalOperator>,
    /// If true, preserve duplicates (EXCEPT ALL); if false, deduplicate (EXCEPT DISTINCT).
    pub all: bool,
}

/// Set intersection: rows common to both inputs.
#[derive(Debug, Clone)]
pub struct IntersectOp {
    /// Left input.
    pub left: Box<LogicalOperator>,
    /// Right input.
    pub right: Box<LogicalOperator>,
    /// If true, preserve duplicates (INTERSECT ALL); if false, deduplicate (INTERSECT DISTINCT).
    pub all: bool,
}

/// Fallback operator: use left result if non-empty, otherwise use right.
#[derive(Debug, Clone)]
pub struct OtherwiseOp {
    /// Primary input (preferred).
    pub left: Box<LogicalOperator>,
    /// Fallback input (used only if left produces zero rows).
    pub right: Box<LogicalOperator>,
}

/// Apply (lateral join): evaluate a subplan for each row of the outer input.
///
/// The subplan can reference variables bound by the outer input. Results are
/// concatenated (cross-product per row).
#[derive(Debug, Clone)]
pub struct ApplyOp {
    /// Outer input providing rows.
    pub input: Box<LogicalOperator>,
    /// Subplan to evaluate per outer row.
    pub subplan: Box<LogicalOperator>,
    /// Variables imported from the outer scope into the inner plan.
    /// When non-empty, the planner injects these via `ParameterState`.
    pub shared_variables: Vec<String>,
    /// When true, uses left-join semantics: outer rows with no matching inner
    /// rows are emitted with NULLs for the inner columns (OPTIONAL CALL).
    pub optional: bool,
    /// When true, the subplan runs only for its writes: each outer row comes
    /// out once, as it came in, however many rows the subplan produces for it
    /// (none included), and none of the subplan's columns are added. This is
    /// how a Cypher `FOREACH` runs its updates, and a `CALL` subquery without
    /// a final `RETURN` (a unit subquery; GQL: without a result) its body.
    pub unit: bool,
}

impl ApplyOp {
    /// The names of the columns the subplan adds to each row (see
    /// [`LogicalOperator::returned_names`]): none when it runs only for its
    /// writes, also where its last clause is a `CALL ... YIELD`.
    pub(crate) fn added_names(&self) -> Vec<String> {
        if self.unit {
            Vec::new()
        } else {
            self.subplan.returned_names()
        }
    }

    /// The columns the subplan adds to each row, as [`Self::added_names`] and
    /// with those that only a `*` reads (see [`LogicalOperator::returned_columns`]).
    pub(crate) fn added_columns(&self) -> Vec<String> {
        if self.unit {
            Vec::new()
        } else {
            self.subplan.returned_columns()
        }
    }
}

/// Parameter scan: leaf operator for correlated subquery inner plans.
///
/// Emits a single row containing the values injected from the outer Apply.
/// Column names correspond to the outer variables imported via WITH.
#[derive(Debug, Clone)]
pub struct ParameterScanOp {
    /// Column names for the injected parameters.
    pub columns: Vec<String>,
}

/// The leaf of a decorrelated subquery: one row per distinct value of
/// `columns` among the rows the nearest [`SubqueryJoinOp`] above gives it, so
/// the subquery runs once over those values and never over rows no outer row
/// holds.
#[derive(Debug, Clone)]
pub struct DelimScanOp {
    /// The left input's columns whose distinct values it gives.
    pub columns: Vec<String>,
}

/// Left outer join for OPTIONAL patterns.
#[derive(Debug, Clone)]
pub struct LeftJoinOp {
    /// Left (required) input.
    pub left: Box<LogicalOperator>,
    /// Right (optional) input.
    pub right: Box<LogicalOperator>,
    /// Optional filter condition.
    pub condition: Option<LogicalExpression>,
}

/// The rows of `left`, each at most once, joined with the decorrelated `EXISTS`
/// subqueries of a filter in the order of `sides`: each side tests the rows the
/// side before it keeps. A list, so a filter of any number of them is one level
/// of the plan.
#[derive(Debug, Clone)]
pub struct SubqueryJoinOp {
    /// The rows.
    pub left: Box<LogicalOperator>,
    /// The subqueries; never empty.
    pub sides: Vec<SubquerySide>,
}

impl SubqueryJoinOp {
    /// One line per side, over its subquery, under a line for the whole when there
    /// are more. The first side reads the rows, and each other one the rows the side
    /// before it gives.
    #[inline(never)]
    fn fmt_tree(&self, out: &mut ExplainText<'_>, mut depth: usize) {
        use std::fmt::Write;

        if self.sides.len() > 1 {
            let _ = writeln!(
                out,
                "{}SubqueryJoin ({} subqueries)",
                "  ".repeat(depth),
                self.sides.len()
            );
            depth += 1;
        }
        let indent = "  ".repeat(depth);
        let mut rows = Some(&self.left);
        for side in &self.sides {
            let _ = match &side.test {
                SubqueryTest::Exists => writeln!(out, "{indent}Join (Semi)"),
                SubqueryTest::NotExists => writeln!(out, "{indent}Join (Anti)"),
                SubqueryTest::Mark(column) => writeln!(
                    out,
                    "{indent}MarkJoin ({column} on {shared})",
                    shared = side.shared.join(", ")
                ),
            };
            if let Some(rows) = rows.take() {
                rows.fmt_tree(out, depth + 1);
            }
            side.plan.fmt_tree(out, depth + 1);
        }
    }

    /// The columns the sides add, in order.
    pub(crate) fn marks(&self) -> impl Iterator<Item = &str> {
        self.sides.iter().filter_map(|side| match &side.test {
            SubqueryTest::Mark(column) => Some(column.as_str()),
            SubqueryTest::Exists | SubqueryTest::NotExists => None,
        })
    }
}

/// One subquery of a [`SubqueryJoinOp`]. A row matches when the subquery gives a
/// row with the same values of `shared`, where a null is the same as a null.
#[derive(Debug, Clone)]
pub struct SubquerySide {
    /// The subquery, which starts from a [`DelimScanOp`]: the distinct values of
    /// `shared` among the rows.
    pub plan: LogicalOperator,
    /// The columns the rows and the subquery match on.
    pub shared: Vec<String>,
    /// What its patterns use the names of the rows as.
    pub elements: PatternElements,
    /// Which rows ask for it, if not all: one that the guard rejects may hold anything.
    pub guard: Option<LogicalExpression>,
    /// What a match does.
    pub test: SubqueryTest,
}

impl SubquerySide {
    /// The label `PROFILE` shows for it.
    pub(crate) fn display_label(&self) -> String {
        match &self.test {
            SubqueryTest::Exists => "Semi".to_string(),
            SubqueryTest::NotExists => "Anti".to_string(),
            SubqueryTest::Mark(column) => column.clone(),
        }
    }
}

/// What a match does with a row of a [`SubqueryJoinOp`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubqueryTest {
    /// Keeps the rows with a match (a semi join).
    Exists,
    /// Keeps the rows without a match (an anti join).
    NotExists,
    /// Keeps every row, with this boolean column: whether it has a match (a mark
    /// join, as DuckDB calls it).
    Mark(String),
}

/// Anti-join for MINUS patterns.
#[derive(Debug, Clone)]
pub struct AntiJoinOp {
    /// Left input (results to keep if no match on right).
    pub left: Box<LogicalOperator>,
    /// Right input (patterns to exclude).
    pub right: Box<LogicalOperator>,
    /// The variables of the pattern both sides may bind (SPARQL): a right
    /// row removes a left row only when both bind one of them. Not the
    /// variable of a `GRAPH ?g` around the MINUS, which names their graph.
    pub shared: Vec<String>,
}

/// Bind a variable to an expression.
#[derive(Debug, Clone)]
pub struct BindOp {
    /// Expression to compute.
    pub expression: LogicalExpression,
    /// Variable to bind the result to.
    pub variable: String,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Unwind a list into individual rows.
///
/// For each input row, evaluates the expression (which should return a list)
/// and emits one row for each element in the list.
#[derive(Debug, Clone)]
pub struct UnwindOp {
    /// The list expression to unwind.
    pub expression: LogicalExpression,
    /// The variable name for each element.
    pub variable: String,
    /// Optional variable for 1-based element position (ORDINALITY).
    pub ordinality_var: Option<String>,
    /// Optional variable for 0-based element position (OFFSET).
    pub offset_var: Option<String>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Collect grouped key-value rows into a single Map value.
/// Used for Gremlin `groupCount()` semantics.
#[derive(Debug, Clone)]
pub struct MapCollectOp {
    /// Variable holding the map key.
    pub key_var: String,
    /// Variable holding the map value.
    pub value_var: String,
    /// Output variable alias.
    pub alias: String,
    /// Input operator (typically a grouped aggregate).
    pub input: Box<LogicalOperator>,
}

/// Merge a pattern (match or create).
///
/// MERGE tries to match a pattern in the graph. If found, returns the existing
/// elements (optionally applying ON MATCH SET). If not found, creates the pattern
/// (optionally applying ON CREATE SET).
#[derive(Debug, Clone)]
pub struct MergeOp {
    /// The node to merge.
    pub variable: String,
    /// Labels to match/create.
    pub labels: Vec<String>,
    /// Properties that must match (used for both matching and creation).
    pub match_properties: Vec<(String, LogicalExpression)>,
    /// Properties to set on CREATE.
    pub on_create: Vec<(String, LogicalExpression)>,
    /// Properties to set on MATCH.
    pub on_match: Vec<(String, LogicalExpression)>,
    /// Labels to add on CREATE (`ON CREATE SET n:Label`).
    pub on_create_labels: Vec<String>,
    /// Labels to add on MATCH (`ON MATCH SET n:Label`).
    pub on_match_labels: Vec<String>,
    /// The property whose index the merge looks its node up through, for
    /// `EXPLAIN` (`Merge (n) [index: name]`): set when `EXPLAIN` annotates the
    /// plan with the store's indexes, `None` before or when it scans the
    /// label.
    pub index_hint: Option<String>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Merge a relationship pattern (match or create between two bound nodes).
///
/// MERGE on a relationship tries to find an existing relationship of the given type
/// between the source and target nodes. If found, returns the existing relationship
/// (optionally applying ON MATCH SET). If not found, creates it (optionally applying
/// ON CREATE SET).
#[derive(Debug, Clone)]
pub struct MergeRelationshipOp {
    /// Variable to bind the relationship to.
    pub variable: String,
    /// Source node variable (must already be bound): the node the
    /// relationship points from (the right node of `(a)<-[:T]-(b)`).
    pub source_variable: String,
    /// Target node variable (must already be bound).
    pub target_variable: String,
    /// Whether the pattern has no direction (`(a)-[:T]-(b)`): a relationship
    /// either way round between the nodes matches, and when none does one is
    /// created from source to target.
    pub undirected: bool,
    /// Relationship type.
    pub edge_type: String,
    /// Properties that must match (used for both matching and creation).
    pub match_properties: Vec<(String, LogicalExpression)>,
    /// Properties to set on CREATE.
    pub on_create: Vec<(String, LogicalExpression)>,
    /// Properties to set on MATCH.
    pub on_match: Vec<(String, LogicalExpression)>,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

/// Find shortest path between two nodes.
///
/// This operator uses breadth-first search to find the shortest path(s)
/// between a source node and a target node, optionally filtered by edge type.
/// A pair without a path within the hop bounds produces no row. It is the
/// search of every selective path pattern (ISO/IEC 39075:2024 16.6): each
/// pair of endpoints of each input row keeps the paths of its
/// [`Self::selection`], among those of its [`Self::path_mode`].
#[derive(Debug, Clone)]
pub struct ShortestPathOp {
    /// Input operator providing source/target nodes.
    pub input: Box<LogicalOperator>,
    /// Variable name for the source node.
    pub source_var: String,
    /// Variable name for the target node.
    pub target_var: String,
    /// Edge type filter (empty = match all types, multiple = match any).
    pub edge_types: Vec<String>,
    /// Direction of edge traversal.
    pub direction: ExpandDirection,
    /// Variable name to bind the path result.
    pub path_alias: String,
    /// Which paths of each pair the search keeps.
    pub selection: PathSelection,
    /// The paths the search follows (WALK, TRAIL, SIMPLE, ACYCLIC).
    pub path_mode: PathMode,
    /// Whether the search binds [`Self::target_var`] to every node it
    /// reaches, each a pair of its own, instead of searching for the node
    /// the input row binds to it.
    pub binds_target: bool,
    /// Minimum number of edges of the first edge pattern, from its
    /// quantifier: of the whole path when [`Self::steps`] is empty.
    pub min_hops: u32,
    /// Maximum number of edges of the first edge pattern (`None` =
    /// unbounded): of the whole path when [`Self::steps`] is empty.
    pub max_hops: Option<u32>,
    /// The variable of the edge pattern, bound to the edges of each path (see
    /// [`Self::quantified`]). `None` when the pattern names no edge, or names
    /// one bound before (an [`Self::edge_condition`] then keeps to it).
    pub edge_variable: Option<String>,
    /// Whether the edge pattern has a quantifier: its variable is then a
    /// group variable, bound to the list of the path's edges, and otherwise
    /// to the path's one edge.
    pub quantified: bool,
    /// A condition every edge of a path meets, checked during the search, so
    /// that the shortest paths are picked among the paths the pattern matches
    /// (ISO/IEC 39075:2024 16.6): the property map and `WHERE` of the edge
    /// pattern, or the equality with an edge bound before.
    pub edge_condition: Option<ShortestPathCondition>,
    /// The edge patterns after the first, in path order, each with the node
    /// pattern before it: the path pattern is linear, and a path's length
    /// counts the edges of every one. Empty for one edge pattern.
    pub steps: Vec<ShortestPathStep>,
}

impl ShortestPathOp {
    /// The conditions the search checks: on the edges of every edge pattern
    /// and on the nodes between them.
    pub fn conditions(&self) -> impl Iterator<Item = &ShortestPathCondition> {
        self.edge_condition.iter().chain(
            self.steps
                .iter()
                .flat_map(|step| step.node_condition.iter().chain(&step.edge_condition)),
        )
    }

    /// The conditions of [`Self::conditions`], to change.
    pub fn conditions_mut(&mut self) -> impl Iterator<Item = &mut ShortestPathCondition> {
        self.edge_condition
            .iter_mut()
            .chain(self.steps.iter_mut().flat_map(|step| {
                step.node_condition
                    .iter_mut()
                    .chain(step.edge_condition.iter_mut())
            }))
    }

    /// The variables the search binds besides its ends and its path: the
    /// edge variables and the variables of the nodes between the edge
    /// patterns.
    pub fn element_variables(&self) -> impl Iterator<Item = &String> {
        self.edge_variable.iter().chain(
            self.steps
                .iter()
                .flat_map(|step| step.node_variable.iter().chain(&step.edge_variable)),
        )
    }
}

/// An edge pattern of a path search after its first (see
/// [`ShortestPathOp::steps`]), and the node pattern before it.
#[derive(Debug, Clone)]
pub struct ShortestPathStep {
    /// The variable of the node pattern before the edge pattern, bound to
    /// that node of each path. `None` when it names none, or one bound before
    /// (its [`Self::node_condition`] then keeps to it).
    pub node_variable: Option<String>,
    /// The labels, property map and `WHERE` of that node pattern, checked
    /// during the search on the node where the edge pattern starts.
    pub node_condition: Option<ShortestPathCondition>,
    /// Edge type filter (empty = match all types, multiple = match any).
    pub edge_types: Vec<String>,
    /// Direction of edge traversal.
    pub direction: ExpandDirection,
    /// Minimum number of edges of this edge pattern, from its quantifier.
    pub min_hops: u32,
    /// Maximum number of edges of this edge pattern (`None` = unbounded).
    pub max_hops: Option<u32>,
    /// The variable of the edge pattern (see
    /// [`ShortestPathOp::edge_variable`]).
    pub edge_variable: Option<String>,
    /// Whether the edge pattern has a quantifier (see
    /// [`ShortestPathOp::quantified`]).
    pub quantified: bool,
    /// A condition every edge of this edge pattern meets (see
    /// [`ShortestPathOp::edge_condition`]).
    pub edge_condition: Option<ShortestPathCondition>,
}

/// Which paths a path search keeps for each pair of endpoints: the selection
/// of a path search prefix (ISO/IEC 39075:2024 16.6 `<path search prefix>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathSelection {
    /// `ANY k`: k paths of each pair, whichever; the search keeps the k
    /// shortest.
    Any(usize),
    /// `SHORTEST k` (`ANY SHORTEST` and `shortestPath` are 1): the k
    /// shortest paths of each pair.
    Shortest(usize),
    /// `SHORTEST k GROUPS` (`ALL SHORTEST` and `allShortestPaths` are 1):
    /// every path of the k shortest lengths of each pair.
    ShortestGroups(usize),
}

impl PathSelection {
    /// The selection as EXPLAIN shows it, empty for the one shortest path.
    fn explain(self) -> String {
        match self {
            Self::Any(count) => format!(" [ANY {count}]"),
            Self::Shortest(1) => String::new(),
            Self::Shortest(count) => format!(" [SHORTEST {count}]"),
            Self::ShortestGroups(1) => " [ALL SHORTEST]".to_string(),
            Self::ShortestGroups(count) => format!(" [SHORTEST {count} GROUPS]"),
        }
    }
}

/// A condition on the edges a shortest-path search may take, or on the nodes
/// between its edge patterns (see [`ShortestPathOp::edge_condition`] and
/// [`ShortestPathStep::node_condition`]).
#[derive(Debug, Clone)]
pub struct ShortestPathCondition {
    /// The variable the predicate reads the candidate edge or node as.
    pub variable: String,
    /// The predicate: it reads the candidate and the variables of the input
    /// row.
    pub predicate: LogicalExpression,
}

// ==================== SPARQL Update Operators ====================

/// Insert RDF triples.
#[derive(Debug, Clone)]
pub struct InsertTripleOp {
    /// Subject of the triple.
    pub subject: TripleComponent,
    /// Predicate of the triple.
    pub predicate: TripleComponent,
    /// Object of the triple.
    pub object: TripleComponent,
    /// Named graph (optional).
    pub graph: Option<String>,
    /// Input operator (provides variable bindings).
    pub input: Option<Box<LogicalOperator>>,
}

/// Delete RDF triples.
#[derive(Debug, Clone)]
pub struct DeleteTripleOp {
    /// Subject pattern.
    pub subject: TripleComponent,
    /// Predicate pattern.
    pub predicate: TripleComponent,
    /// Object pattern.
    pub object: TripleComponent,
    /// Named graph (optional).
    pub graph: Option<String>,
    /// Input operator (provides variable bindings).
    pub input: Option<Box<LogicalOperator>>,
}

/// SPARQL MODIFY operation (DELETE/INSERT WHERE).
///
/// Per SPARQL 1.1 Update spec, this operator:
/// 1. Evaluates the WHERE clause once to get bindings
/// 2. Applies DELETE templates using those bindings
/// 3. Applies INSERT templates using the SAME bindings
///
/// This ensures DELETE and INSERT see consistent data.
#[derive(Debug, Clone)]
pub struct ModifyOp {
    /// DELETE triple templates (patterns with variables).
    pub delete_templates: Vec<TripleTemplate>,
    /// INSERT triple templates (patterns with variables).
    pub insert_templates: Vec<TripleTemplate>,
    /// WHERE clause that provides variable bindings.
    pub where_clause: Box<LogicalOperator>,
    /// Named graph context (for WITH clause).
    pub graph: Option<String>,
}

/// A triple template for DELETE/INSERT operations.
#[derive(Debug, Clone)]
pub struct TripleTemplate {
    /// Subject (may be a variable).
    pub subject: TripleComponent,
    /// Predicate (may be a variable).
    pub predicate: TripleComponent,
    /// Object (may be a variable or literal).
    pub object: TripleComponent,
    /// Named graph (optional).
    pub graph: Option<String>,
}

/// SPARQL CONSTRUCT: evaluate WHERE, substitute bindings into template.
///
/// Produces rows with columns `subject`, `predicate`, `object` by instantiating
/// the template once per binding from the WHERE clause.
#[derive(Debug, Clone)]
pub struct ConstructOp {
    /// Triple templates to instantiate.
    pub templates: Vec<TripleTemplate>,
    /// Input operator (WHERE clause evaluation).
    pub input: Box<LogicalOperator>,
}

/// Clear all triples from a graph.
#[derive(Debug, Clone)]
pub struct ClearGraphOp {
    /// The graphs to clear: the default graph, one named graph, every named
    /// graph (`NAMED`) or every graph (`ALL`).
    pub target: grafeo_common::storage::log_record::RdfGraphTarget,
    /// Whether to silently ignore errors.
    pub silent: bool,
}

/// Create a new named graph.
#[derive(Debug, Clone)]
pub struct CreateGraphOp {
    /// IRI of the graph to create.
    pub graph: String,
    /// Whether to silently ignore if graph already exists.
    pub silent: bool,
}

/// Drop (remove) a named graph.
#[derive(Debug, Clone)]
pub struct DropGraphOp {
    /// The graphs to drop: the default graph (which a drop empties), one
    /// named graph, every named graph (`NAMED`) or every graph (`ALL`).
    pub target: grafeo_common::storage::log_record::RdfGraphTarget,
    /// Whether to silently ignore errors.
    pub silent: bool,
}

/// Load data from a URL into a graph.
#[derive(Debug, Clone)]
pub struct LoadGraphOp {
    /// Source URL to load data from.
    pub source: String,
    /// Destination graph (None = default graph).
    pub destination: Option<String>,
    /// Whether to silently ignore errors.
    pub silent: bool,
}

/// Copy triples from one graph to another.
#[derive(Debug, Clone)]
pub struct CopyGraphOp {
    /// Source graph.
    pub source: Option<String>,
    /// Destination graph.
    pub destination: Option<String>,
    /// Whether to silently ignore errors.
    pub silent: bool,
}

/// Move triples from one graph to another.
#[derive(Debug, Clone)]
pub struct MoveGraphOp {
    /// Source graph.
    pub source: Option<String>,
    /// Destination graph.
    pub destination: Option<String>,
    /// Whether to silently ignore errors.
    pub silent: bool,
}

/// Add (merge) triples from one graph to another.
#[derive(Debug, Clone)]
pub struct AddGraphOp {
    /// Source graph.
    pub source: Option<String>,
    /// Destination graph.
    pub destination: Option<String>,
    /// Whether to silently ignore errors.
    pub silent: bool,
}

// ==================== Vector Search Operators ====================

/// Vector similarity scan operation.
///
/// Performs approximate nearest neighbor search using a vector index (HNSW)
/// or brute-force search for small datasets. Returns nodes/edges whose
/// embeddings are similar to the query vector.
///
/// # Example GQL
///
/// ```gql
/// MATCH (m:Movie)
/// WHERE vector_similarity(m.embedding, $query_vector) > 0.8
/// RETURN m.title
/// ```
#[derive(Debug, Clone)]
pub struct VectorScanOp {
    /// Variable name to bind matching entities to.
    pub variable: String,
    /// Name of the vector index to use (None = brute-force).
    pub index_name: Option<String>,
    /// Property containing the vector embedding.
    pub property: String,
    /// Optional label filter (scan only nodes with this label).
    pub label: Option<String>,
    /// The query vector expression.
    pub query_vector: LogicalExpression,
    /// Number of nearest neighbors to return (None = threshold mode only).
    pub k: Option<usize>,
    /// Distance metric (None = use index default, typically cosine).
    pub metric: Option<VectorMetric>,
    /// Minimum similarity threshold (filters results below this).
    pub min_similarity: Option<f32>,
    /// Maximum distance threshold (filters results above this).
    pub max_distance: Option<f32>,
    /// Input operator (for hybrid queries combining graph + vector).
    pub input: Option<Box<LogicalOperator>>,
}

/// Vector distance/similarity metric for vector scan operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VectorMetric {
    /// Cosine similarity (1 - cosine_distance). Best for normalized embeddings.
    Cosine,
    /// Euclidean (L2) distance. Best when magnitude matters.
    Euclidean,
    /// Dot product. Best for maximum inner product search.
    DotProduct,
    /// Manhattan (L1) distance. Less sensitive to outliers.
    Manhattan,
}

/// Join graph patterns with vector similarity search.
///
/// This operator takes entities from the left input and computes vector
/// similarity against a query vector, outputting (entity, distance) pairs.
///
/// # Use Cases
///
/// 1. **Hybrid graph + vector queries**: Find similar nodes after graph traversal
/// 2. **Aggregated embeddings**: Use AVG(embeddings) as query vector
/// 3. **Filtering by similarity**: Join with threshold-based filtering
///
/// # Example
///
/// ```gql
/// // Find movies similar to what the user liked
/// MATCH (u:User {id: $user_id})-[:LIKED]->(liked:Movie)
/// WITH avg(liked.embedding) AS user_taste
/// VECTOR JOIN (m:Movie) ON m.embedding
/// WHERE vector_similarity(m.embedding, user_taste) > 0.7
/// RETURN m.title
/// ```
#[derive(Debug, Clone)]
pub struct VectorJoinOp {
    /// Input operator providing entities to match against.
    pub input: Box<LogicalOperator>,
    /// Variable from input to extract vectors from (for entity-to-entity similarity).
    /// If None, uses `query_vector` directly.
    pub left_vector_variable: Option<String>,
    /// Property containing the left vector (used with `left_vector_variable`).
    pub left_property: Option<String>,
    /// The query vector expression (constant or computed).
    pub query_vector: LogicalExpression,
    /// Variable name to bind the right-side matching entities.
    pub right_variable: String,
    /// Property containing the right-side vector embeddings.
    pub right_property: String,
    /// Optional label filter for right-side entities.
    pub right_label: Option<String>,
    /// Name of vector index on right side (None = brute-force).
    pub index_name: Option<String>,
    /// Number of nearest neighbors per left-side entity.
    pub k: usize,
    /// Distance metric.
    pub metric: Option<VectorMetric>,
    /// Minimum similarity threshold.
    pub min_similarity: Option<f32>,
    /// Maximum distance threshold.
    pub max_distance: Option<f32>,
    /// Variable to bind the distance/similarity score.
    pub score_variable: Option<String>,
}

/// Text search scan using BM25 inverted index.
#[derive(Debug, Clone)]
pub struct TextScanOp {
    /// Variable to bind matched nodes.
    pub variable: String,
    /// Label of nodes to search.
    pub label: String,
    /// Property holding the text to search.
    pub property: String,
    /// The search query expression (must resolve to a string).
    pub query: LogicalExpression,
    /// Top-k limit (None = threshold mode or default 100).
    pub k: Option<usize>,
    /// Minimum score threshold (None = top-k mode).
    pub threshold: Option<f64>,
    /// Optional column name to bind the BM25 score.
    pub score_column: Option<String>,
}

/// Return results (terminal operator).
#[derive(Debug, Clone)]
pub struct ReturnOp {
    /// Items to return.
    pub items: Vec<ReturnItem>,
    /// Whether to return distinct results.
    pub distinct: bool,
    /// Input operator.
    pub input: Box<LogicalOperator>,
}

impl ReturnOp {
    /// Whether it returns every column (`RETURN *`).
    pub(crate) fn is_star(&self) -> bool {
        self.items.iter().any(|item| item.expression.is_star())
    }
}

/// A single return item.
#[derive(Debug, Clone)]
pub struct ReturnItem {
    /// Expression to return.
    pub expression: LogicalExpression,
    /// Alias for the result column.
    pub alias: Option<String>,
}

/// Define a property graph (SQL/PGQ DDL): its node and edge types, a closed
/// graph type of them and an empty graph of that type.
#[derive(Debug, Clone)]
pub struct CreatePropertyGraphOp {
    /// Graph name: of the graph and of its graph type.
    pub name: String,
    /// `OR REPLACE`: replace a property graph of the same name.
    pub or_replace: bool,
    /// `IF NOT EXISTS`: change nothing when it exists.
    pub if_not_exists: bool,
    /// Node tables, each a node type.
    pub node_tables: Vec<PropertyGraphNodeTable>,
    /// Edge tables, each an edge type between two of the node tables.
    pub edge_tables: Vec<PropertyGraphEdgeTable>,
}

/// A column of a property graph table: a typed property, a part of the
/// table's primary key, or (in an edge table) an endpoint.
#[derive(Debug, Clone)]
pub struct PropertyGraphColumn {
    /// Column name, the property's name.
    pub name: String,
    /// The property's type.
    pub data_type: crate::catalog::PropertyDataType,
    /// Whether the column is part of the table's primary key.
    pub primary_key: bool,
    /// Whether the column references a node table: an edge's endpoint, not
    /// a property.
    pub references: bool,
}

/// A node table in a property graph definition.
#[derive(Debug, Clone)]
pub struct PropertyGraphNodeTable {
    /// Table name (the node type's name and label).
    pub name: String,
    /// Columns.
    pub columns: Vec<PropertyGraphColumn>,
}

/// An edge table in a property graph definition.
#[derive(Debug, Clone)]
pub struct PropertyGraphEdgeTable {
    /// Table name (the edge type's name).
    pub name: String,
    /// Columns, with the two that reference the source and the target.
    pub columns: Vec<PropertyGraphColumn>,
    /// Source node table name.
    pub source_table: String,
    /// Target node table name.
    pub target_table: String,
}

/// Drop a property graph (SQL/PGQ DDL): the graph, its graph type and the
/// element types only that graph type has.
#[derive(Debug, Clone)]
pub struct DropPropertyGraphOp {
    /// Graph name.
    pub name: String,
    /// `IF EXISTS`: change nothing when there is no such property graph.
    pub if_exists: bool,
}

// ==================== Procedure Call Types ====================

/// A CALL procedure operation.
///
/// ```text
/// CALL grafeo.pagerank({damping: 0.85}) YIELD nodeId, score
/// ```
#[derive(Debug, Clone)]
pub struct CallProcedureOp {
    /// Dotted procedure name, e.g. `["grafeo", "pagerank"]`.
    pub name: Vec<String>,
    /// Argument expressions (constants in Phase 1).
    pub arguments: Vec<LogicalExpression>,
    /// Optional YIELD clause: which columns to expose + aliases.
    pub yield_items: Option<Vec<ProcedureYield>>,
    /// What the procedure writes. The plan of a statement gets a stored
    /// procedure's answer from its body, once it is translated.
    pub writes: CallWrites,
}

/// What a procedure call writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallWrites {
    /// Nothing.
    Nothing,
    /// Another graph than the one the call runs on, which the `USE` of a
    /// stored procedure's body names.
    AnotherGraph,
    /// The graph the call runs on.
    ItsGraph,
}

impl CallProcedureOp {
    /// A call of the procedure `name`, which writes what the built-in
    /// procedure of that name declares (see [`Procedure::graph_access`](crate::procedures::Procedure::graph_access)):
    /// only the load procedures write. A call of a stored procedure gets its
    /// answer from the session.
    #[must_use]
    pub fn new(
        name: Vec<String>,
        arguments: Vec<LogicalExpression>,
        yield_items: Option<Vec<ProcedureYield>>,
    ) -> Self {
        let loads = crate::procedures::registry()
            .get(&name)
            .is_some_and(|procedure| {
                procedure.graph_access() == crate::procedures::GraphAccess::Writes
            });
        Self {
            name,
            arguments,
            yield_items,
            writes: if loads {
                CallWrites::ItsGraph
            } else {
                CallWrites::Nothing
            },
        }
    }

    /// The name a stored procedure is looked up by: the whole name as
    /// written, its parts joined with dots (`CALL test.doNothing()` calls the
    /// procedure `test.doNothing`, never one named `doNothing`).
    #[must_use]
    pub fn stored_name(&self) -> String {
        self.name.join(".")
    }

    /// Whether the procedure writes, any graph (see [`CallWrites`]).
    #[must_use]
    pub fn writes(&self) -> bool {
        self.writes != CallWrites::Nothing
    }
}

/// A single YIELD item in a procedure call.
#[derive(Debug, Clone)]
pub struct ProcedureYield {
    /// Column name from the procedure result.
    pub field_name: String,
    /// Optional alias (YIELD score AS rank).
    pub alias: Option<String>,
}

impl ProcedureYield {
    /// Checks that each output `items` give is a new variable: two may not
    /// share a name, and none may take a name in `bound`, the variables
    /// bound before the call.
    ///
    /// # Errors
    ///
    /// A semantic error (42000) naming the name.
    pub fn check_names(
        items: &[Self],
        bound: &std::collections::HashSet<String>,
    ) -> grafeo_common::utils::error::Result<()> {
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};
        fn name_of(item: &ProcedureYield) -> &String {
            item.alias.as_ref().unwrap_or(&item.field_name)
        }
        // A YIELD list is a handful of names: a scan of the earlier ones, no set.
        for (position, item) in items.iter().enumerate() {
            let name = name_of(item);
            let message = if items[..position]
                .iter()
                .any(|earlier| name_of(earlier) == name)
            {
                format!("YIELD gives two outputs the name '{name}'")
            } else if bound.contains(name) {
                format!("YIELD names '{name}', which is already bound before the CALL")
            } else {
                continue;
            };
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                message,
            )));
        }
        Ok(())
    }
}

/// Re-export format enum from the physical operator.
pub use grafeo_core::execution::operators::LoadDataFormat;

/// LOAD DATA operator: reads a file and produces rows.
///
/// With headers (CSV), each row is bound as a `Value::Map` with column names as keys.
/// Without headers (CSV), each row is bound as a `Value::List` of string values.
/// JSONL always produces `Value::Map`. Parquet always produces `Value::Map`.
#[derive(Debug, Clone)]
pub struct LoadDataOp {
    /// File format.
    pub format: LoadDataFormat,
    /// Whether the file has a header row (CSV only, ignored for JSONL/Parquet).
    pub with_headers: bool,
    /// File path (local filesystem).
    pub path: String,
    /// Variable name to bind each row to.
    pub variable: String,
    /// Field separator character (CSV only, default: comma).
    pub field_terminator: Option<char>,
}

/// A logical expression.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LogicalExpression {
    /// A literal value.
    Literal(Value),

    /// A variable reference.
    Variable(String),

    /// Property access (e.g., n.name).
    Property {
        /// The variable to access.
        variable: String,
        /// The property name.
        property: String,
    },

    /// Binary operation.
    Binary {
        /// Left operand.
        left: Box<LogicalExpression>,
        /// Operator.
        op: BinaryOp,
        /// Right operand.
        right: Box<LogicalExpression>,
    },

    /// Unary operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand.
        operand: Box<LogicalExpression>,
    },

    /// A call of a built-in or an aggregate, resolved by the translator.
    FunctionCall {
        /// What the call resolves to.
        callee: Callee,
        /// The name as the query wrote it, for `EXPLAIN` and errors only:
        /// decisions read `callee`.
        name: String,
        /// Arguments.
        args: Vec<LogicalExpression>,
        /// Whether DISTINCT is applied (e.g., COUNT(DISTINCT x)).
        distinct: bool,
    },

    /// A call of a SPARQL function, by name: only the RDF planner computes it.
    SparqlCall {
        /// The function's name, as the query wrote it.
        name: String,
        /// Arguments.
        args: Vec<LogicalExpression>,
    },

    /// List literal.
    List(Vec<LogicalExpression>),

    /// Map literal (e.g., {name: 'Alix', age: 30}).
    Map(Vec<(String, LogicalExpression)>),

    /// Index access (e.g., `list[0]`).
    IndexAccess {
        /// The base expression (typically a list or string).
        base: Box<LogicalExpression>,
        /// The index expression.
        index: Box<LogicalExpression>,
    },

    /// Dotted key access into a map value (e.g., `n.meta.route`): evaluates
    /// like `n.meta['route']`, and names its column as written. Translators
    /// build it only on a base that can be a map (see
    /// `translators::common::map_access`).
    MapAccess {
        /// The map-valued base expression.
        base: Box<LogicalExpression>,
        /// The key.
        key: String,
    },

    /// Slice access (e.g., list[1..3]).
    SliceAccess {
        /// The base expression (typically a list or string).
        base: Box<LogicalExpression>,
        /// Start index (None means from beginning).
        start: Option<Box<LogicalExpression>>,
        /// End index (None means to end).
        end: Option<Box<LogicalExpression>>,
    },

    /// CASE expression.
    Case {
        /// Test expression (for simple CASE).
        operand: Option<Box<LogicalExpression>>,
        /// WHEN clauses.
        when_clauses: Vec<(LogicalExpression, LogicalExpression)>,
        /// ELSE clause.
        else_clause: Option<Box<LogicalExpression>>,
    },

    /// Parameter reference.
    Parameter(String),

    /// Labels of a node.
    Labels(String),

    /// Type of an edge.
    Type(String),

    /// ID of a node or edge.
    Id(String),

    /// List comprehension: [x IN list WHERE predicate | expression]
    ListComprehension {
        /// Variable name for each element.
        variable: String,
        /// The source list expression.
        list_expr: Box<LogicalExpression>,
        /// Optional filter predicate.
        filter_expr: Option<Box<LogicalExpression>>,
        /// The mapping expression for each element.
        map_expr: Box<LogicalExpression>,
    },

    /// List predicate: all/any/none/single(x IN list WHERE pred).
    ListPredicate {
        /// The kind of list predicate.
        kind: ListPredicateKind,
        /// The iteration variable name.
        variable: String,
        /// The source list expression.
        list_expr: Box<LogicalExpression>,
        /// The predicate to test for each element.
        predicate: Box<LogicalExpression>,
    },

    /// EXISTS subquery.
    ExistsSubquery(Box<LogicalOperator>),

    /// COUNT subquery.
    CountSubquery(Box<LogicalOperator>),

    /// VALUE subquery: returns scalar value from first row of inner query.
    ValueSubquery(Box<LogicalOperator>),

    /// Map projection: `node { .prop1, .prop2, key: expr, .* }`.
    MapProjection {
        /// The base variable name.
        base: String,
        /// Projection entries (property selectors, literal entries, all-properties).
        entries: Vec<MapProjectionEntry>,
    },

    /// reduce() accumulator: `reduce(acc = init, x IN list | expr)`.
    Reduce {
        /// Accumulator variable name.
        accumulator: String,
        /// Initial value for the accumulator.
        initial: Box<LogicalExpression>,
        /// Iteration variable name.
        variable: String,
        /// List to iterate over.
        list: Box<LogicalExpression>,
        /// Body expression evaluated per iteration (references both accumulator and variable).
        expression: Box<LogicalExpression>,
    },

    /// Pattern comprehension: `[(pattern) WHERE pred | expr]`.
    ///
    /// Executes the inner subplan, evaluates the projection for each row,
    /// and collects the results into a list.
    PatternComprehension {
        /// The subplan produced by translating the pattern (+optional WHERE).
        subplan: Box<LogicalOperator>,
        /// The projection expression evaluated for each match.
        projection: Box<LogicalExpression>,
    },
}

impl LogicalExpression {
    /// The first subquery inside this expression that reaches outside the database (see
    /// [`LogicalOperator::reaches_outside`]), if any.
    pub fn reaches_outside(
        &self,
        call: &mut dyn FnMut(&CallProcedureOp) -> Option<OutsideReach>,
    ) -> Option<OutsideReach> {
        let mut first = |expressions: &mut dyn Iterator<Item = &LogicalExpression>| {
            for expression in expressions {
                if let Some(reach) = expression.reaches_outside(call) {
                    return Some(reach);
                }
            }
            None
        };
        match self {
            Self::ExistsSubquery(plan) | Self::CountSubquery(plan) | Self::ValueSubquery(plan) => {
                plan.reaches_outside(call)
            }
            Self::PatternComprehension {
                subplan,
                projection,
            } => subplan
                .reaches_outside(call)
                .or_else(|| projection.reaches_outside(call)),
            Self::Binary { left, right, .. } => first(&mut [&**left, &**right].into_iter()),
            Self::Unary { operand, .. } => operand.reaches_outside(call),
            Self::FunctionCall { args, .. } | Self::SparqlCall { args, .. } => {
                first(&mut args.iter())
            }
            Self::List(items) => first(&mut items.iter()),
            Self::Map(entries) => first(&mut entries.iter().map(|(_, value)| value)),
            Self::IndexAccess { base, index } => first(&mut [&**base, &**index].into_iter()),
            Self::MapAccess { base, .. } => base.reaches_outside(call),
            Self::SliceAccess { base, start, end } => first(
                &mut std::iter::once(&**base)
                    .chain(start.as_deref())
                    .chain(end.as_deref()),
            ),
            Self::Case {
                operand,
                when_clauses,
                else_clause,
            } => first(
                &mut operand
                    .as_deref()
                    .into_iter()
                    .chain(when_clauses.iter().flat_map(|(when, then)| [when, then]))
                    .chain(else_clause.as_deref()),
            ),
            Self::ListComprehension {
                list_expr,
                filter_expr,
                map_expr,
                ..
            } => first(
                &mut [&**list_expr, &**map_expr]
                    .into_iter()
                    .chain(filter_expr.as_deref()),
            ),
            Self::ListPredicate {
                list_expr,
                predicate,
                ..
            } => first(&mut [&**list_expr, &**predicate].into_iter()),
            Self::MapProjection { entries, .. } => {
                first(&mut entries.iter().filter_map(|entry| match entry {
                    MapProjectionEntry::LiteralEntry(_, value) => Some(value),
                    MapProjectionEntry::PropertySelector(_) | MapProjectionEntry::AllProperties => {
                        None
                    }
                }))
            }
            Self::Reduce {
                initial,
                list,
                expression,
                ..
            } => first(&mut [&**initial, &**list, &**expression].into_iter()),
            Self::Literal(_)
            | Self::Variable(_)
            | Self::Property { .. }
            | Self::Parameter(_)
            | Self::Labels(_)
            | Self::Type(_)
            | Self::Id(_) => None,
        }
    }

    /// The `AND` of `conjuncts`, or `None` when there are none.
    ///
    /// See [`Self::balanced`]: an `AND` of any number of conjuncts stays
    /// shallow, so the stages after this one can recurse into it.
    #[must_use]
    pub fn conjunction(conjuncts: impl IntoIterator<Item = Self>) -> Option<Self> {
        Self::balanced(BinaryOp::And, conjuncts)
    }

    /// This expression with each expression directly in it replaced by `f(child)`. A plan inside it
    /// (an `EXISTS`, a pattern comprehension's) is not an expression and stays as it is. A new
    /// variant fails to compile here until it says what it holds.
    #[must_use]
    #[inline]
    pub fn map_children<F: FnMut(Self) -> Self>(self, mut f: F) -> Self {
        self.map_children_with(&mut f)
    }

    /// The one body of [`Self::map_children`], shared by every closure.
    fn map_children_with(self, f: &mut dyn FnMut(Self) -> Self) -> Self {
        match self {
            Self::Literal(_)
            | Self::Variable(_)
            | Self::Property { .. }
            | Self::Parameter(_)
            | Self::Labels(_)
            | Self::Type(_)
            | Self::Id(_)
            | Self::ExistsSubquery(_)
            | Self::CountSubquery(_)
            | Self::ValueSubquery(_) => self,
            Self::Binary { left, op, right } => Self::Binary {
                left: Box::new(f(*left)),
                op,
                right: Box::new(f(*right)),
            },
            Self::Unary { op, operand } => Self::Unary {
                op,
                operand: Box::new(f(*operand)),
            },
            Self::FunctionCall {
                callee,
                name,
                args,
                distinct,
            } => Self::FunctionCall {
                callee,
                name,
                args: args.into_iter().map(&mut *f).collect(),
                distinct,
            },
            Self::SparqlCall { name, args } => Self::SparqlCall {
                name,
                args: args.into_iter().map(&mut *f).collect(),
            },
            Self::List(items) => Self::List(items.into_iter().map(&mut *f).collect()),
            Self::Map(pairs) => Self::Map(
                pairs
                    .into_iter()
                    .map(|(key, value)| (key, f(value)))
                    .collect(),
            ),
            Self::IndexAccess { base, index } => Self::IndexAccess {
                base: Box::new(f(*base)),
                index: Box::new(f(*index)),
            },
            Self::MapAccess { base, key } => Self::MapAccess {
                base: Box::new(f(*base)),
                key,
            },
            Self::SliceAccess { base, start, end } => Self::SliceAccess {
                base: Box::new(f(*base)),
                start: start.map(|start| Box::new(f(*start))),
                end: end.map(|end| Box::new(f(*end))),
            },
            Self::Case {
                operand,
                when_clauses,
                else_clause,
            } => Self::Case {
                operand: operand.map(|operand| Box::new(f(*operand))),
                when_clauses: when_clauses
                    .into_iter()
                    .map(|(condition, result)| (f(condition), f(result)))
                    .collect(),
                else_clause: else_clause.map(|clause| Box::new(f(*clause))),
            },
            Self::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => Self::ListComprehension {
                variable,
                list_expr: Box::new(f(*list_expr)),
                filter_expr: filter_expr.map(|filter| Box::new(f(*filter))),
                map_expr: Box::new(f(*map_expr)),
            },
            Self::ListPredicate {
                kind,
                variable,
                list_expr,
                predicate,
            } => Self::ListPredicate {
                kind,
                variable,
                list_expr: Box::new(f(*list_expr)),
                predicate: Box::new(f(*predicate)),
            },
            Self::MapProjection { base, entries } => Self::MapProjection {
                base,
                entries: entries
                    .into_iter()
                    .map(|entry| match entry {
                        MapProjectionEntry::LiteralEntry(key, value) => {
                            MapProjectionEntry::LiteralEntry(key, f(value))
                        }
                        other => other,
                    })
                    .collect(),
            },
            Self::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => Self::Reduce {
                accumulator,
                initial: Box::new(f(*initial)),
                variable,
                list: Box::new(f(*list)),
                expression: Box::new(f(*expression)),
            },
            Self::PatternComprehension {
                subplan,
                projection,
            } => Self::PatternComprehension {
                subplan,
                projection: Box::new(f(*projection)),
            },
        }
    }

    /// The `OR` of `disjuncts`, or `None` when there are none (see
    /// [`Self::balanced`]).
    #[must_use]
    pub fn disjunction(disjuncts: impl IntoIterator<Item = Self>) -> Option<Self> {
        Self::balanced(BinaryOp::Or, disjuncts)
    }

    /// Joins `operands` with `op`, an associative operator (`AND`, `OR`,
    /// `XOR`), into a balanced tree that keeps their order, or `None` when
    /// there are none.
    ///
    /// The tree is as deep as the logarithm of the operand count, where
    /// joining them one by one from the left makes it as deep as the count.
    /// Every stage that walks an expression recurses into it, so a chain of
    /// thousands of conditions built from the left could overflow the stack
    /// (see [`crate::query::limits`]).
    #[must_use]
    pub fn balanced(op: BinaryOp, operands: impl IntoIterator<Item = Self>) -> Option<Self> {
        Self::join_balanced(op, operands.into_iter().collect())
    }

    /// [`Self::balanced`] over a list, so that it is compiled once.
    fn join_balanced(op: BinaryOp, mut layer: Vec<Self>) -> Option<Self> {
        while layer.len() > 1 {
            let mut joined = Vec::with_capacity(layer.len().div_ceil(2));
            let mut operands = layer.into_iter();
            while let Some(left) = operands.next() {
                joined.push(match operands.next() {
                    Some(right) => Self::Binary {
                        left: Box::new(left),
                        op,
                        right: Box::new(right),
                    },
                    None => left,
                });
            }
            layer = joined;
        }
        layer.pop()
    }
}

/// An entry in a map projection.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum MapProjectionEntry {
    /// `.propertyName`: shorthand for `propertyName: base.propertyName`.
    PropertySelector(String),
    /// `key: expression`: explicit key-value pair.
    LiteralEntry(String, LogicalExpression),
    /// `.*`: include all properties of the base entity.
    AllProperties,
}

/// The kind of list predicate function.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ListPredicateKind {
    /// all(x IN list WHERE pred): true if pred holds for every element.
    All,
    /// any(x IN list WHERE pred): true if pred holds for at least one element.
    Any,
    /// none(x IN list WHERE pred): true if pred holds for no element.
    None,
    /// single(x IN list WHERE pred): true if pred holds for exactly one element.
    Single,
}

/// Binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryOp {
    /// Equality comparison (=).
    Eq,
    /// Inequality comparison (<>).
    Ne,
    /// Less than (<).
    Lt,
    /// Less than or equal (<=).
    Le,
    /// Greater than (>).
    Gt,
    /// Greater than or equal (>=).
    Ge,

    /// Logical AND.
    And,
    /// Logical OR.
    Or,
    /// Logical XOR.
    Xor,

    /// Addition (+).
    Add,
    /// Subtraction (-).
    Sub,
    /// Multiplication (*).
    Mul,
    /// Division (/).
    Div,
    /// Modulo (%).
    Mod,

    /// String concatenation.
    Concat,
    /// String starts with.
    StartsWith,
    /// String ends with.
    EndsWith,
    /// String contains.
    Contains,

    /// Collection membership (IN).
    In,
    /// Pattern matching (LIKE).
    Like,
    /// Regex matching (=~).
    Regex,
    /// Power/exponentiation (^).
    Pow,
    /// The node or edge a pattern meets (the left variable) is the one a variable
    /// bound before (the right) holds: a planner check, no language writes it. A
    /// value, or an element of the other kind, is refused (22G12), where `=` would
    /// find them apart or read an integer as an id; a null matches nothing.
    SameElement,
    /// Whether a comparison of the two values may raise under SQL/PGQ (two kinds, or a list or
    /// map): a planner check, no language writes it. The early guard of a comparison that may
    /// raise is `OfTwoKinds(x, y) OR x < y`, which keeps the rows the comparison would raise on
    /// and drops those it drops without an error (see `optimizer::kinds_guards`).
    OfTwoKinds,
}

/// Unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnaryOp {
    /// Logical NOT.
    Not,
    /// Numeric negation.
    Neg,
    /// Unary plus: a number as it is, as negation reads numbers.
    Pos,
    /// IS NULL check.
    IsNull,
    /// IS NOT NULL check.
    IsNotNull,
    /// Whether a variable holds a node: false for a null, a value and an edge, and never an
    /// error. No language writes it.
    IsNode,
    /// The check that the names of three lists, of nodes, of edges and of lists of edges, hold
    /// these or nulls: any other row is an error. No language writes it.
    HoldsElements,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_node_scan_plan() {
        let plan = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".into()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".into(),
                label: Some("Person".into()),
                input: None,
            })),
        }));

        // Verify structure
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            assert!(!ret.distinct);
            if let LogicalOperator::NodeScan(scan) = ret.input.as_ref() {
                assert_eq!(scan.variable, "n");
                assert_eq!(scan.label, Some("Person".into()));
            } else {
                panic!("Expected NodeScan");
            }
        } else {
            panic!("Expected Return");
        }
    }

    /// No language has a subquery expression that loads or calls today, so the plans are made by
    /// hand: a check of what a statement may reach does not lean on that.
    #[test]
    fn a_load_or_a_call_in_a_subquery_of_an_expression_reaches_outside() {
        let load = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: true,
            path: "people.csv".to_string(),
            variable: "row".to_string(),
            field_terminator: None,
        });
        let call = LogicalOperator::CallProcedure(CallProcedureOp {
            name: vec!["fetch".to_string()],
            arguments: Vec::new(),
            yield_items: None,
            writes: CallWrites::Nothing,
        });
        for (inner, what) in [(load, "LOAD DATA FROM 'people.csv'"), (call, "fetch")] {
            for subquery in [
                LogicalExpression::ExistsSubquery,
                LogicalExpression::CountSubquery,
                LogicalExpression::ValueSubquery,
            ] {
                // NOT (subquery), as the predicate of a filter below another operator.
                let plan = LogicalOperator::Limit(LimitOp {
                    count: 1.into(),
                    input: Box::new(LogicalOperator::Filter(FilterOp {
                        predicate: LogicalExpression::Unary {
                            op: UnaryOp::Not,
                            operand: Box::new(subquery(Box::new(inner.clone()))),
                        },
                        input: Box::new(LogicalOperator::Empty),
                        pushdown_hint: None,
                    })),
                });
                let reach = plan.reaches_outside(&mut |call| {
                    Some(OutsideReach {
                        what: call.name.join("."),
                        how: ExternalAccess::Reads,
                    })
                });
                assert_eq!(reach.map(|reach| reach.what).as_deref(), Some(what));
            }
        }
    }

    #[test]
    fn test_filter_plan() {
        let plan = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Property {
                    variable: "n".into(),
                    property: "name".into(),
                },
                alias: Some("name".into()),
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: "n".into(),
                        property: "age".into(),
                    }),
                    op: BinaryOp::Gt,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".into(),
                    label: Some("Person".into()),
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::Filter(filter) = ret.input.as_ref() {
                if let LogicalExpression::Binary { op, .. } = &filter.predicate {
                    assert_eq!(*op, BinaryOp::Gt);
                } else {
                    panic!("Expected Binary expression");
                }
            } else {
                panic!("Expected Filter");
            }
        } else {
            panic!("Expected Return");
        }
    }

    // ========================================================================
    // has_mutations(): the index-scan operators carry an `input` subtree
    // (used to combine graph patterns with vector/text scoring) and must
    // recurse into it so a mutation buried under one is not misclassified
    // as read-only.
    // ========================================================================

    fn read_only_scan() -> LogicalOperator {
        LogicalOperator::NodeScan(NodeScanOp {
            variable: "n".into(),
            label: Some("Article".into()),
            input: None,
        })
    }

    fn mutating_create_node() -> LogicalOperator {
        LogicalOperator::CreateNode(CreateNodeOp {
            variable: "n".into(),
            labels: vec!["Article".into()],
            properties: vec![],
            input: None,
        })
    }

    #[test]
    fn test_text_scan_is_leaf_no_mutations() {
        let op = LogicalOperator::TextScan(TextScanOp {
            variable: "doc".into(),
            label: "Article".into(),
            property: "body".into(),
            query: LogicalExpression::Literal(Value::String("rust".into())),
            k: Some(10),
            threshold: None,
            score_column: None,
        });
        assert!(!op.has_mutations(), "TextScan is a leaf and never mutates");
    }

    #[test]
    fn test_vector_scan_no_input_no_mutations() {
        let op = LogicalOperator::VectorScan(VectorScanOp {
            variable: "doc".into(),
            index_name: None,
            property: "embedding".into(),
            label: Some("Article".into()),
            query_vector: LogicalExpression::Literal(Value::Vector(vec![0.5_f32].into())),
            k: Some(10),
            metric: None,
            min_similarity: None,
            max_distance: None,
            input: None,
        });
        assert!(!op.has_mutations(), "VectorScan with no input is read-only");
    }

    #[test]
    fn test_vector_scan_recurses_into_mutating_input() {
        let op = LogicalOperator::VectorScan(VectorScanOp {
            variable: "doc".into(),
            index_name: None,
            property: "embedding".into(),
            label: Some("Article".into()),
            query_vector: LogicalExpression::Literal(Value::Vector(vec![0.5_f32].into())),
            k: Some(10),
            metric: None,
            min_similarity: None,
            max_distance: None,
            input: Some(Box::new(mutating_create_node())),
        });
        assert!(
            op.has_mutations(),
            "VectorScan must propagate mutations from its input subtree"
        );
    }

    #[test]
    fn test_vector_scan_recurses_into_read_only_input() {
        let op = LogicalOperator::VectorScan(VectorScanOp {
            variable: "doc".into(),
            index_name: None,
            property: "embedding".into(),
            label: Some("Article".into()),
            query_vector: LogicalExpression::Literal(Value::Vector(vec![0.5_f32].into())),
            k: Some(10),
            metric: None,
            min_similarity: None,
            max_distance: None,
            input: Some(Box::new(read_only_scan())),
        });
        assert!(
            !op.has_mutations(),
            "VectorScan with read-only input is read-only"
        );
    }

    #[test]
    fn test_vector_join_recurses_into_mutating_input() {
        let op = LogicalOperator::VectorJoin(VectorJoinOp {
            input: Box::new(mutating_create_node()),
            left_vector_variable: None,
            left_property: None,
            query_vector: LogicalExpression::Literal(Value::Vector(vec![0.5_f32].into())),
            right_variable: "m".into(),
            right_property: "embedding".into(),
            right_label: Some("Movie".into()),
            index_name: None,
            k: 10,
            metric: Some(VectorMetric::Cosine),
            min_similarity: None,
            max_distance: None,
            score_variable: None,
        });
        assert!(
            op.has_mutations(),
            "VectorJoin must recurse into input, was previously hard-coded false"
        );
    }

    #[test]
    fn test_vector_join_with_read_only_input_is_read_only() {
        let op = LogicalOperator::VectorJoin(VectorJoinOp {
            input: Box::new(read_only_scan()),
            left_vector_variable: None,
            left_property: None,
            query_vector: LogicalExpression::Literal(Value::Vector(vec![0.5_f32].into())),
            right_variable: "m".into(),
            right_property: "embedding".into(),
            right_label: Some("Movie".into()),
            index_name: None,
            k: 10,
            metric: Some(VectorMetric::Cosine),
            min_similarity: None,
            max_distance: None,
            score_variable: None,
        });
        assert!(!op.has_mutations());
    }

    // ========================================================================
    // TextScan EXPLAIN/fmt_tree labeling: distinguishes top-k, threshold, and
    // the default-top-100 path (when both k and threshold are None).
    // ========================================================================

    fn text_scan_with_modes(k: Option<usize>, threshold: Option<f64>) -> String {
        let plan = LogicalPlan::new(LogicalOperator::TextScan(TextScanOp {
            variable: "doc".into(),
            label: "Article".into(),
            property: "body".into(),
            query: LogicalExpression::Literal(Value::String("rust".into())),
            k,
            threshold,
            score_column: None,
        }));
        plan.root.explain_tree()
    }

    #[test]
    fn test_text_scan_display_top_k_mode() {
        let out = text_scan_with_modes(Some(10), None);
        assert!(out.contains("top-10"), "expected top-10 in:\n{out}");
        assert!(
            !out.contains("threshold"),
            "top-k mode should not say threshold:\n{out}"
        );
    }

    #[test]
    fn test_text_scan_display_threshold_mode() {
        let out = text_scan_with_modes(None, Some(0.5));
        assert!(
            out.contains("threshold>=0.5"),
            "expected threshold>=0.5 in:\n{out}"
        );
        assert!(
            !out.contains("top-"),
            "threshold mode should not say top-:\n{out}"
        );
    }

    #[test]
    fn test_text_scan_display_default_mode_when_both_none() {
        let out = text_scan_with_modes(None, None);
        assert!(
            out.contains("default-top-100"),
            "expected default-top-100 (both k and threshold None) in:\n{out}"
        );
    }

    #[test]
    fn test_text_scan_display_k_takes_precedence_over_threshold() {
        // When both are set, k wins (top-k mode is what the planner actually executes).
        let out = text_scan_with_modes(Some(5), Some(0.3));
        assert!(out.contains("top-5"), "expected top-5 in:\n{out}");
        assert!(
            !out.contains("threshold"),
            "k should take precedence over threshold:\n{out}"
        );
    }

    /// EXPLAIN tree for Project(Filter(Expand(NodeScan))) includes each
    /// operator name, uses 2-space indentation per depth, and calls
    /// `display_label` semantics (labels appear in the tree).
    #[test]
    fn test_explain_tree_basic_operators() {
        let plan = LogicalOperator::Project(ProjectOp {
            projections: vec![Projection {
                expression: LogicalExpression::Property {
                    variable: "b".into(),
                    property: "name".into(),
                },
                alias: Some("name".into()),
            }],
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: "b".into(),
                        property: "age".into(),
                    }),
                    op: BinaryOp::Gt,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                },
                input: Box::new(LogicalOperator::Expand(ExpandOp {
                    quantified: false,
                    from_variable: "a".into(),
                    to_variable: "b".into(),
                    edge_variable: None,
                    direction: ExpandDirection::Outgoing,
                    edge_types: vec!["KNOWS".into()],
                    min_hops: 1,
                    max_hops: Some(1),
                    input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                        variable: "a".into(),
                        label: Some("Person".into()),
                        input: None,
                    })),
                    path_alias: None,
                    path_mode: PathMode::Walk,
                })),
                pushdown_hint: Some(PushdownHint::LabelFirst),
            })),
            pass_through_input: false,
            group_variables: Vec::new(),
        });

        let tree = plan.explain_tree();

        // Each operator appears with the expected name
        assert!(tree.contains("Project"), "missing Project in:\n{tree}");
        assert!(tree.contains("Filter"), "missing Filter in:\n{tree}");
        assert!(tree.contains("Expand"), "missing Expand in:\n{tree}");
        assert!(tree.contains("NodeScan"), "missing NodeScan in:\n{tree}");

        // Indentation: Project at depth 0, Filter at depth 1 (2 spaces),
        // Expand at depth 2 (4 spaces), NodeScan at depth 3 (6 spaces).
        assert!(tree.starts_with("Project"));
        assert!(
            tree.contains("\n  Filter"),
            "Filter should be indented by 2 spaces"
        );
        assert!(
            tree.contains("\n    Expand"),
            "Expand should be indented by 4 spaces"
        );
        assert!(
            tree.contains("\n      NodeScan"),
            "NodeScan should be indented by 6 spaces"
        );

        // Labels from display_label-style rendering appear: Person label,
        // KNOWS edge type, label-first pushdown hint, projection alias.
        assert!(tree.contains("Person"));
        assert!(tree.contains("KNOWS"));
        assert!(tree.contains("[label-first]"));
        assert!(tree.contains("AS name"));
    }

    /// `has_mutations` recurses through Project/Filter into their inputs.
    #[test]
    fn test_has_mutations_recursive() {
        // Project(Filter(CreateNode)) ⇒ true
        let with_mutation = LogicalOperator::Project(ProjectOp {
            projections: vec![],
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Literal(Value::Bool(true)),
                input: Box::new(LogicalOperator::CreateNode(CreateNodeOp {
                    variable: "n".into(),
                    labels: vec!["Person".into()],
                    properties: vec![],
                    input: None,
                })),
                pushdown_hint: None,
            })),
            pass_through_input: false,
            group_variables: Vec::new(),
        });
        assert!(with_mutation.has_mutations());

        // Project(Filter(NodeScan)) ⇒ false
        let read_only = LogicalOperator::Project(ProjectOp {
            projections: vec![],
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Literal(Value::Bool(true)),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".into(),
                    label: None,
                    input: None,
                })),
                pushdown_hint: None,
            })),
            pass_through_input: false,
            group_variables: Vec::new(),
        });
        assert!(!read_only.has_mutations());
    }

    /// Union returns all its branches in order via `children()`, and
    /// Apply returns both input and subplan.
    #[test]
    fn test_children_collection_for_union_and_apply() {
        let leaf = |label: &str| {
            LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".into(),
                label: Some(label.into()),
                input: None,
            })
        };

        let union = LogicalOperator::Union(UnionOp {
            inputs: vec![leaf("Amsterdam"), leaf("Berlin"), leaf("Prague")],
        });
        let children = union.children();
        assert_eq!(children.len(), 3);
        match children[0] {
            LogicalOperator::NodeScan(s) => assert_eq!(s.label.as_deref(), Some("Amsterdam")),
            _ => panic!("Expected NodeScan"),
        }
        match children[2] {
            LogicalOperator::NodeScan(s) => assert_eq!(s.label.as_deref(), Some("Prague")),
            _ => panic!("Expected NodeScan"),
        }

        let apply = LogicalOperator::Apply(ApplyOp {
            input: Box::new(leaf("Person")),
            subplan: Box::new(leaf("Company")),
            shared_variables: vec![],
            optional: false,
            unit: false,
        });
        let apply_children = apply.children();
        assert_eq!(apply_children.len(), 2);
        match apply_children[0] {
            LogicalOperator::NodeScan(s) => assert_eq!(s.label.as_deref(), Some("Person")),
            _ => panic!("Expected input NodeScan"),
        }
        match apply_children[1] {
            LogicalOperator::NodeScan(s) => assert_eq!(s.label.as_deref(), Some("Company")),
            _ => panic!("Expected subplan NodeScan"),
        }
    }

    /// Unresolved `CountExpr::Parameter` falls back to a default estimate of 10.0.
    #[test]
    fn test_count_expr_parameter_default() {
        let param = CountExpr::Parameter("limit".to_string());
        assert!((param.estimate() - 10.0).abs() < f64::EPSILON);

        let literal = CountExpr::Literal(42);
        assert!((literal.estimate() - 42.0).abs() < f64::EPSILON);
        assert_eq!(literal.value(), 42);
        assert_eq!(literal.try_value(), Ok(42));

        // try_value returns an error for unresolved parameters,
        // preserving the parameter name in the message.
        let err = param.try_value().unwrap_err();
        assert!(err.contains("$limit"), "error should mention $limit: {err}");

        // Display/Equality sanity
        assert_eq!(format!("{literal}"), "42");
        assert_eq!(format!("{param}"), "$limit");
        assert_eq!(literal, 42usize);
    }

    // ==================== CountExpr ====================

    #[test]
    fn count_expr_literal_value() {
        let count = CountExpr::Literal(42);
        assert_eq!(count.value(), 42);
        assert_eq!(count.try_value(), Ok(42));
        assert!((count.estimate() - 42.0).abs() < f64::EPSILON);
    }

    #[test]
    fn count_expr_parameter_try_value_errors() {
        let count = CountExpr::Parameter("limit".into());
        let err = count.try_value().unwrap_err();
        assert!(err.contains("$limit"));
        // Estimate falls back to default for unresolved parameters.
        assert!((count.estimate() - 10.0).abs() < f64::EPSILON);
    }

    #[test]
    #[should_panic(expected = "Unresolved parameter: $rows")]
    fn count_expr_parameter_value_panics() {
        let count = CountExpr::Parameter("rows".into());
        let _ = count.value();
    }

    #[test]
    fn count_expr_display_and_conversions() {
        assert_eq!(format!("{}", CountExpr::Literal(7)), "7");
        assert_eq!(format!("{}", CountExpr::Parameter("n".into())), "$n");
        let from_usize: CountExpr = 3usize.into();
        assert_eq!(from_usize, CountExpr::Literal(3));
        assert_eq!(CountExpr::Literal(5), 5usize);
        assert!(CountExpr::Parameter("x".into()) != 5usize);
    }

    // ==================== LogicalPlan constructors ====================

    #[test]
    fn logical_plan_constructors() {
        let leaf = || LogicalOperator::Empty;

        let normal = LogicalPlan::new(leaf());
        assert!(!normal.explain);
        assert!(!normal.profile);
        assert!(normal.default_params.is_empty());

        let explained = LogicalPlan::explain(leaf());
        assert!(explained.explain);
        assert!(!explained.profile);

        let profiled = LogicalPlan::profile(leaf());
        assert!(!profiled.explain);
        assert!(profiled.profile);
    }

    // ==================== Helpers for tests ====================

    fn var(name: &str) -> LogicalExpression {
        LogicalExpression::Variable(name.into())
    }

    fn leaf_empty() -> Box<LogicalOperator> {
        Box::new(LogicalOperator::Empty)
    }

    fn leaf_node_scan(v: &str) -> Box<LogicalOperator> {
        Box::new(LogicalOperator::NodeScan(NodeScanOp {
            variable: v.into(),
            label: None,
            input: None,
        }))
    }

    fn leaf_create_node(v: &str) -> Box<LogicalOperator> {
        Box::new(LogicalOperator::CreateNode(CreateNodeOp {
            variable: v.into(),
            labels: vec!["Person".into()],
            properties: vec![],
            input: None,
        }))
    }

    // ==================== has_mutations ====================

    #[test]
    fn has_mutations_direct_operators_are_mutating() {
        // A representative direct mutation operator.
        let op = LogicalOperator::CreateNode(CreateNodeOp {
            variable: "vincent".into(),
            labels: vec!["Person".into()],
            properties: vec![],
            input: None,
        });
        assert!(op.has_mutations());

        let delete = LogicalOperator::Delete(DeleteOp {
            variables: vec!["vincent".into()],
            detach: true,
            input: leaf_node_scan("vincent"),
        });
        assert!(delete.has_mutations());

        let set_prop = LogicalOperator::SetProperty(SetPropertyOp {
            variable: "mia".into(),
            properties: vec![("city".into(), LogicalExpression::Literal(Value::Null))],
            replace: false,
            input: leaf_node_scan("mia"),
        });
        assert!(set_prop.has_mutations());

        let insert_triple = LogicalOperator::InsertTriple(InsertTripleOp {
            subject: TripleComponent::Iri("s".into()),
            predicate: TripleComponent::Iri("p".into()),
            object: TripleComponent::Iri("o".into()),
            graph: None,
            input: None,
        });
        assert!(insert_triple.has_mutations());

        let clear = LogicalOperator::ClearGraph(ClearGraphOp {
            target: grafeo_common::storage::log_record::RdfGraphTarget::Default,
            silent: false,
        });
        assert!(clear.has_mutations());

        let ddl = LogicalOperator::CreatePropertyGraph(CreatePropertyGraphOp {
            name: "g".into(),
            or_replace: false,
            if_not_exists: false,
            node_tables: vec![],
            edge_tables: vec![],
        });
        assert!(ddl.has_mutations());
    }

    #[test]
    fn has_mutations_sees_writes_below_a_scan() {
        // `MATCH (a) SET a.city = null WITH a MATCH (b) ...`: the second scan
        // runs on top of the SET.
        let set_prop = Box::new(LogicalOperator::SetProperty(SetPropertyOp {
            variable: "mia".into(),
            properties: vec![("city".into(), LogicalExpression::Literal(Value::Null))],
            replace: false,
            input: leaf_node_scan("mia"),
        }));
        let scan = LogicalOperator::NodeScan(NodeScanOp {
            variable: "vincent".into(),
            label: None,
            input: Some(set_prop),
        });
        assert!(scan.has_mutations());
        assert!(!leaf_node_scan("vincent").has_mutations());
    }

    #[test]
    fn has_mutations_propagates_through_single_input_operators() {
        let base = || {
            LogicalOperator::SetProperty(SetPropertyOp {
                variable: "butch".into(),
                properties: vec![],
                replace: false,
                input: leaf_node_scan("butch"),
            })
        };

        // Filter, Project, Limit, Skip, Sort, Distinct, Unwind, Bind, MapCollect,
        // Return, HorizontalAggregate all wrap the input.
        let filter = LogicalOperator::Filter(FilterOp {
            predicate: var("x"),
            input: Box::new(base()),
            pushdown_hint: None,
        });
        assert!(filter.has_mutations());

        let project = LogicalOperator::Project(ProjectOp {
            projections: vec![],
            input: Box::new(base()),
            pass_through_input: false,
            group_variables: Vec::new(),
        });
        assert!(project.has_mutations());

        let agg = LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![],
            aggregates: vec![],
            input: Box::new(base()),
            having: None,
        });
        assert!(agg.has_mutations());

        let limit = LogicalOperator::Limit(LimitOp {
            count: CountExpr::Literal(10),
            input: Box::new(base()),
        });
        assert!(limit.has_mutations());

        let skip = LogicalOperator::Skip(SkipOp {
            count: CountExpr::Literal(5),
            input: Box::new(base()),
        });
        assert!(skip.has_mutations());

        let sort = LogicalOperator::Sort(SortOp {
            keys: vec![],
            input: Box::new(base()),
            passes_on: false,
        });
        assert!(sort.has_mutations());

        let distinct = LogicalOperator::Distinct(DistinctOp {
            input: Box::new(base()),
            columns: DistinctColumns::All,
        });
        assert!(distinct.has_mutations());

        let unwind = LogicalOperator::Unwind(UnwindOp {
            expression: var("xs"),
            variable: "x".into(),
            ordinality_var: None,
            offset_var: None,
            input: Box::new(base()),
        });
        assert!(unwind.has_mutations());

        let bind = LogicalOperator::Bind(BindOp {
            expression: var("x"),
            variable: "y".into(),
            input: Box::new(base()),
        });
        assert!(bind.has_mutations());

        let map_collect = LogicalOperator::MapCollect(MapCollectOp {
            key_var: "k".into(),
            value_var: "v".into(),
            alias: "m".into(),
            input: Box::new(base()),
        });
        assert!(map_collect.has_mutations());

        let ret = LogicalOperator::Return(ReturnOp {
            items: vec![],
            distinct: false,
            input: Box::new(base()),
        });
        assert!(ret.has_mutations());

        let hagg = LogicalOperator::HorizontalAggregate(HorizontalAggregateOp {
            list_column: "_path".into(),
            entity_kind: EntityKind::Edge,
            function: AggregateFunction::Sum,
            distinct: false,
            percentile: None,
            separator: None,
            property: "weight".into(),
            alias: "total".into(),
            input: Box::new(base()),
        });
        assert!(hagg.has_mutations());

        let construct = LogicalOperator::Construct(ConstructOp {
            templates: vec![],
            input: Box::new(base()),
        });
        assert!(construct.has_mutations());
    }

    #[test]
    fn has_mutations_vector_operators_are_readonly() {
        let vscan = LogicalOperator::VectorScan(VectorScanOp {
            variable: "m".into(),
            index_name: None,
            property: "embedding".into(),
            label: None,
            query_vector: LogicalExpression::Literal(Value::Null),
            k: Some(5),
            metric: Some(VectorMetric::Cosine),
            min_similarity: None,
            max_distance: None,
            input: None,
        });
        assert!(!vscan.has_mutations());

        let vjoin = LogicalOperator::VectorJoin(VectorJoinOp {
            input: leaf_node_scan("m"),
            left_vector_variable: None,
            left_property: None,
            query_vector: LogicalExpression::Literal(Value::Null),
            right_variable: "n".into(),
            right_property: "embedding".into(),
            right_label: None,
            index_name: None,
            k: 3,
            metric: None,
            min_similarity: None,
            max_distance: None,
            score_variable: None,
        });
        assert!(!vjoin.has_mutations());
    }

    #[test]
    fn has_mutations_two_children_and_union_apply() {
        let mutating = || *leaf_create_node("jules");
        let read = || *leaf_node_scan("jules");

        let join_readonly = LogicalOperator::Join(JoinOp {
            left: Box::new(read()),
            right: Box::new(read()),
            join_type: JoinType::Inner,
            conditions: vec![],
        });
        assert!(!join_readonly.has_mutations());

        let join_right_mutates = LogicalOperator::Join(JoinOp {
            left: Box::new(read()),
            right: Box::new(mutating()),
            join_type: JoinType::Left,
            conditions: vec![],
        });
        assert!(join_right_mutates.has_mutations());

        let left_join = LogicalOperator::LeftJoin(LeftJoinOp {
            left: Box::new(mutating()),
            right: Box::new(read()),
            condition: None,
        });
        assert!(left_join.has_mutations());

        let anti_join = LogicalOperator::AntiJoin(AntiJoinOp {
            left: Box::new(read()),
            right: Box::new(mutating()),
            shared: Vec::new(),
        });
        assert!(anti_join.has_mutations());

        let except = LogicalOperator::Except(ExceptOp {
            left: Box::new(read()),
            right: Box::new(read()),
            all: true,
        });
        assert!(!except.has_mutations());

        let intersect = LogicalOperator::Intersect(IntersectOp {
            left: Box::new(mutating()),
            right: Box::new(read()),
            all: false,
        });
        assert!(intersect.has_mutations());

        let otherwise = LogicalOperator::Otherwise(OtherwiseOp {
            left: Box::new(read()),
            right: Box::new(mutating()),
        });
        assert!(otherwise.has_mutations());

        let union = LogicalOperator::Union(UnionOp {
            inputs: vec![read(), mutating(), read()],
        });
        assert!(union.has_mutations());

        let mwj = LogicalOperator::MultiWayJoin(MultiWayJoinOp {
            inputs: vec![read(), read()],
            conditions: vec![],
            shared_variables: vec!["a".into()],
        });
        assert!(!mwj.has_mutations());

        let apply_readonly = LogicalOperator::Apply(ApplyOp {
            input: Box::new(read()),
            subplan: Box::new(read()),
            shared_variables: vec![],
            optional: false,
            unit: false,
        });
        assert!(!apply_readonly.has_mutations());

        let apply_inner_mutates = LogicalOperator::Apply(ApplyOp {
            input: Box::new(read()),
            subplan: Box::new(mutating()),
            shared_variables: vec![],
            optional: true,
            unit: false,
        });
        assert!(apply_inner_mutates.has_mutations());
    }

    #[test]
    fn has_mutations_leaf_operators_are_readonly() {
        assert!(!LogicalOperator::Empty.has_mutations());
        assert!(
            !LogicalOperator::ParameterScan(ParameterScanOp {
                columns: vec!["a".into()],
            })
            .has_mutations()
        );
        assert!(
            !LogicalOperator::CallProcedure(CallProcedureOp::new(
                vec!["grafeo".into(), "pagerank".into()],
                vec![],
                None
            ))
            .has_mutations()
        );
        assert!(
            !LogicalOperator::LoadData(LoadDataOp {
                format: LoadDataFormat::Csv,
                with_headers: true,
                path: "/tmp/x.csv".into(),
                variable: "row".into(),
                field_terminator: None,
            })
            .has_mutations()
        );
        assert!(
            !LogicalOperator::TripleScan(TripleScanOp {
                subject: TripleComponent::Variable("s".into()),
                predicate: TripleComponent::Variable("p".into()),
                object: TripleComponent::Variable("o".into()),
                graph: None,
                input: None,
                dataset: None,
            })
            .has_mutations()
        );
    }

    // ==================== children() ====================

    /// The names of a join take the same room each time: a set that grew by the
    /// random order of the names both sides have would make the allocations of a
    /// plan differ from run to run.
    #[test]
    fn the_bound_variables_of_a_join_take_the_same_room_each_time() {
        let side = |names: std::ops::Range<usize>| {
            LogicalOperator::ParameterScan(ParameterScanOp {
                columns: names.map(|name| name.to_string()).collect(),
            })
        };
        for (left, right, shared) in (1..9).flat_map(|left| {
            (1..9).flat_map(move |right| (0..=left.min(right)).map(move |both| (left, right, both)))
        }) {
            let sides = || {
                let first = left - shared;
                [side(0..left), side(first..first + right)]
            };
            let [a, b] = sides().map(Box::new);
            let inner = LogicalOperator::Join(JoinOp {
                left: a,
                right: b,
                join_type: JoinType::Inner,
                conditions: vec![],
            });
            let [a, b] = sides().map(Box::new);
            let optional = LogicalOperator::LeftJoin(LeftJoinOp {
                left: a,
                right: b,
                condition: None,
            });
            let many = LogicalOperator::MultiWayJoin(MultiWayJoinOp {
                inputs: sides().into(),
                conditions: vec![],
                shared_variables: vec![],
            });
            for join in [inner, optional, many] {
                let rooms = (0..50)
                    .map(|_| {
                        let bound = join.bound_variables(None).unwrap();
                        assert_eq!(bound.len(), left + right - shared);
                        bound.capacity()
                    })
                    .collect::<HashSet<_>>();
                assert_eq!(rooms.len(), 1, "{left}, {right}, {shared}: {join:?}");
            }
        }
    }

    #[test]
    fn children_of_leaf_operators() {
        assert!(LogicalOperator::Empty.children().is_empty());
        assert!(
            LogicalOperator::CallProcedure(CallProcedureOp::new(vec!["p".into()], vec![], None))
                .children()
                .is_empty()
        );
        assert!(
            LogicalOperator::CreateGraph(CreateGraphOp {
                graph: "g".into(),
                silent: false,
            })
            .children()
            .is_empty()
        );
        assert!(
            LogicalOperator::LoadData(LoadDataOp {
                format: LoadDataFormat::Jsonl,
                with_headers: false,
                path: "x.jsonl".into(),
                variable: "r".into(),
                field_terminator: None,
            })
            .children()
            .is_empty()
        );
    }

    #[test]
    fn children_of_optional_input_operators() {
        let ns_no_input = LogicalOperator::NodeScan(NodeScanOp {
            variable: "n".into(),
            label: None,
            input: None,
        });
        assert_eq!(ns_no_input.children().len(), 0);

        let ns_with_input = LogicalOperator::NodeScan(NodeScanOp {
            variable: "n".into(),
            label: None,
            input: Some(leaf_empty()),
        });
        assert_eq!(ns_with_input.children().len(), 1);

        let edge_scan_in = LogicalOperator::EdgeScan(EdgeScanOp {
            variable: "e".into(),
            edge_types: vec![],
            input: Some(leaf_empty()),
        });
        assert_eq!(edge_scan_in.children().len(), 1);
    }

    #[test]
    fn children_of_two_child_operators() {
        let join = LogicalOperator::Join(JoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            join_type: JoinType::Cross,
            conditions: vec![],
        });
        assert_eq!(join.children().len(), 2);

        let apply = LogicalOperator::Apply(ApplyOp {
            input: leaf_empty(),
            subplan: leaf_empty(),
            shared_variables: vec![],
            optional: false,
            unit: false,
        });
        assert_eq!(apply.children().len(), 2);

        let union = LogicalOperator::Union(UnionOp {
            inputs: vec![*leaf_empty(), *leaf_empty(), *leaf_empty()],
        });
        assert_eq!(union.children().len(), 3);
    }

    #[test]
    fn children_of_modify_returns_where_clause() {
        let modify = LogicalOperator::Modify(ModifyOp {
            delete_templates: vec![],
            insert_templates: vec![],
            where_clause: leaf_empty(),
            graph: None,
        });
        assert_eq!(modify.children().len(), 1);
    }

    // ==================== display_label ====================

    #[test]
    fn display_label_spot_checks() {
        let ns = LogicalOperator::NodeScan(NodeScanOp {
            variable: "vincent".into(),
            label: Some("Person".into()),
            input: None,
        });
        assert_eq!(ns.display_label(), "vincent:Person");

        let ns_no_label = LogicalOperator::NodeScan(NodeScanOp {
            variable: "mia".into(),
            label: None,
            input: None,
        });
        assert_eq!(ns_no_label.display_label(), "mia:*");

        let edge_scan = LogicalOperator::EdgeScan(EdgeScanOp {
            variable: "e".into(),
            edge_types: vec!["KNOWS".into(), "LIKES".into()],
            input: None,
        });
        assert_eq!(edge_scan.display_label(), "e:KNOWS|LIKES");

        let edge_scan_any = LogicalOperator::EdgeScan(EdgeScanOp {
            variable: "e".into(),
            edge_types: vec![],
            input: None,
        });
        assert_eq!(edge_scan_any.display_label(), "e:*");

        let expand = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".into()],
            min_hops: 1,
            max_hops: Some(1),
            input: leaf_node_scan("a"),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        assert_eq!(expand.display_label(), "(a)->[:KNOWS]->(b)");

        let expand_in = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_variable: None,
            direction: ExpandDirection::Incoming,
            edge_types: vec![],
            min_hops: 1,
            max_hops: Some(1),
            input: leaf_node_scan("a"),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        assert_eq!(expand_in.display_label(), "(a)<-[:*]<-(b)");

        let expand_both = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_variable: None,
            direction: ExpandDirection::Both,
            edge_types: vec![],
            min_hops: 1,
            max_hops: Some(1),
            input: leaf_node_scan("a"),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        assert_eq!(expand_both.display_label(), "(a)--[:*]--(b)");
    }

    #[test]
    fn display_label_filter_pushdown_hints() {
        let make = |hint: Option<PushdownHint>| {
            LogicalOperator::Filter(FilterOp {
                predicate: var("x"),
                input: leaf_empty(),
                pushdown_hint: hint,
            })
        };

        let f_none = make(None);
        let s = f_none.display_label();
        assert!(!s.contains('['));

        let f_index = make(Some(PushdownHint::IndexLookup {
            property: "name".into(),
        }));
        assert!(f_index.display_label().contains("[index: name]"));

        let f_range = make(Some(PushdownHint::RangeScan {
            property: "age".into(),
        }));
        assert!(f_range.display_label().contains("[range: age]"));

        let f_label = make(Some(PushdownHint::LabelFirst));
        assert!(f_label.display_label().contains("[label-first]"));
    }

    #[test]
    fn display_label_projection_join_sort_return() {
        let proj = LogicalOperator::Project(ProjectOp {
            projections: vec![
                Projection {
                    expression: var("n"),
                    alias: Some("person".into()),
                },
                Projection {
                    expression: LogicalExpression::Property {
                        variable: "n".into(),
                        property: "city".into(),
                    },
                    alias: None,
                },
            ],
            input: leaf_empty(),
            pass_through_input: false,
            group_variables: Vec::new(),
        });
        let s = proj.display_label();
        assert!(s.contains("person"));
        assert!(s.contains("n.city"));

        let join = LogicalOperator::Join(JoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            join_type: JoinType::Cross,
            conditions: vec![],
        });
        assert_eq!(join.display_label(), "Cross");

        let agg = LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![var("city")],
            aggregates: vec![],
            input: leaf_empty(),
            having: None,
        });
        assert_eq!(agg.display_label(), "group: [city]");

        let limit = LogicalOperator::Limit(LimitOp {
            count: CountExpr::Literal(10),
            input: leaf_empty(),
        });
        assert_eq!(limit.display_label(), "10");

        let skip = LogicalOperator::Skip(SkipOp {
            count: CountExpr::Parameter("off".into()),
            input: leaf_empty(),
        });
        assert_eq!(skip.display_label(), "$off");

        let sort = LogicalOperator::Sort(SortOp {
            keys: vec![
                SortKey {
                    expression: var("a"),
                    order: SortOrder::Ascending,
                    nulls: None,
                },
                SortKey {
                    expression: var("b"),
                    order: SortOrder::Descending,
                    nulls: None,
                },
            ],
            input: leaf_empty(),
            passes_on: false,
        });
        let s = sort.display_label();
        assert!(s.contains("a ASC"));
        assert!(s.contains("b DESC"));

        let distinct = LogicalOperator::Distinct(DistinctOp {
            input: leaf_empty(),
            columns: DistinctColumns::All,
        });
        assert_eq!(distinct.display_label(), "");

        let ret = LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: var("n"),
                    alias: Some("node".into()),
                },
                ReturnItem {
                    expression: var("m"),
                    alias: None,
                },
            ],
            distinct: true,
            input: leaf_empty(),
        });
        let s = ret.display_label();
        assert!(s.contains("node"));
        assert!(s.contains('m'));
    }

    #[test]
    fn display_label_remaining_operators() {
        let union = LogicalOperator::Union(UnionOp {
            inputs: vec![*leaf_empty(), *leaf_empty()],
        });
        assert_eq!(union.display_label(), "2 branches");

        let mwj = LogicalOperator::MultiWayJoin(MultiWayJoinOp {
            inputs: vec![*leaf_empty(), *leaf_empty(), *leaf_empty()],
            conditions: vec![],
            shared_variables: vec![],
        });
        assert_eq!(mwj.display_label(), "3 inputs");

        let lj = LogicalOperator::LeftJoin(LeftJoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            condition: None,
        });
        assert_eq!(lj.display_label(), "");

        let aj = LogicalOperator::AntiJoin(AntiJoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            shared: Vec::new(),
        });
        assert_eq!(aj.display_label(), "");

        let unwind = LogicalOperator::Unwind(UnwindOp {
            expression: var("xs"),
            variable: "item".into(),
            ordinality_var: None,
            offset_var: None,
            input: leaf_empty(),
        });
        assert_eq!(unwind.display_label(), "item");

        let bind = LogicalOperator::Bind(BindOp {
            expression: var("x"),
            variable: "y".into(),
            input: leaf_empty(),
        });
        assert_eq!(bind.display_label(), "y");

        let mapc = LogicalOperator::MapCollect(MapCollectOp {
            key_var: "k".into(),
            value_var: "v".into(),
            alias: "counts".into(),
            input: leaf_empty(),
        });
        assert_eq!(mapc.display_label(), "counts");

        let sp = LogicalOperator::ShortestPath(ShortestPathOp {
            input: leaf_empty(),
            source_var: "a".into(),
            target_var: "b".into(),
            edge_types: vec![],
            direction: ExpandDirection::Outgoing,
            path_alias: "p".into(),
            selection: PathSelection::Shortest(1),
            path_mode: PathMode::Walk,
            binds_target: false,
            min_hops: 1,
            max_hops: None,
            edge_variable: None,
            quantified: true,
            edge_condition: None,
            steps: Vec::new(),
        });
        assert_eq!(sp.display_label(), "a -> b");

        let merge = LogicalOperator::Merge(MergeOp {
            index_hint: None,
            variable: "django".into(),
            labels: vec![],
            match_properties: vec![],
            on_create: vec![],
            on_match: vec![],
            on_create_labels: Vec::new(),
            on_match_labels: Vec::new(),
            input: leaf_empty(),
        });
        assert_eq!(merge.display_label(), "django");

        let merge_rel = LogicalOperator::MergeRelationship(MergeRelationshipOp {
            variable: "r".into(),
            source_variable: "a".into(),
            target_variable: "b".into(),
            edge_type: "KNOWS".into(),
            match_properties: vec![],
            on_create: vec![],
            on_match: vec![],
            undirected: false,
            input: leaf_empty(),
        });
        assert_eq!(merge_rel.display_label(), "r");

        let cnode = LogicalOperator::CreateNode(CreateNodeOp {
            variable: "shosanna".into(),
            labels: vec!["Person".into(), "Hero".into()],
            properties: vec![],
            input: None,
        });
        assert_eq!(cnode.display_label(), "shosanna:Person:Hero");

        let cedge_with = LogicalOperator::CreateEdge(CreateEdgeOp {
            variable: Some("r".into()),
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_type: "KNOWS".into(),
            properties: vec![],
            input: leaf_empty(),
        });
        assert_eq!(cedge_with.display_label(), "[r:KNOWS]");

        let cedge_without = LogicalOperator::CreateEdge(CreateEdgeOp {
            variable: None,
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_type: "KNOWS".into(),
            properties: vec![],
            input: leaf_empty(),
        });
        assert_eq!(cedge_without.display_label(), "[?:KNOWS]");

        let delete = LogicalOperator::Delete(DeleteOp {
            variables: vec!["hans".into(), "r".into()],
            detach: false,
            input: leaf_empty(),
        });
        assert_eq!(delete.display_label(), "hans, r");

        let set_prop = LogicalOperator::SetProperty(SetPropertyOp {
            variable: "beatrix".into(),
            properties: vec![],
            replace: false,
            input: leaf_empty(),
        });
        assert_eq!(set_prop.display_label(), "beatrix");

        let add_lbl = LogicalOperator::AddLabel(AddLabelOp {
            variable: "n".into(),
            labels: vec!["A".into(), "B".into()],
            input: leaf_empty(),
        });
        assert_eq!(add_lbl.display_label(), "n:A:B");

        let rm_lbl = LogicalOperator::RemoveLabel(RemoveLabelOp {
            variable: "n".into(),
            labels: vec!["A".into()],
            input: leaf_empty(),
        });
        assert_eq!(rm_lbl.display_label(), "n:A");

        let call = LogicalOperator::CallProcedure(CallProcedureOp::new(
            vec!["grafeo".into(), "pagerank".into()],
            vec![],
            None,
        ));
        assert_eq!(call.display_label(), "grafeo.pagerank");

        let load = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: true,
            path: "data.csv".into(),
            variable: "r".into(),
            field_terminator: None,
        });
        assert_eq!(load.display_label(), "data.csv AS r");

        let apply = LogicalOperator::Apply(ApplyOp {
            input: leaf_empty(),
            subplan: leaf_empty(),
            shared_variables: vec![],
            optional: false,
            unit: false,
        });
        assert_eq!(apply.display_label(), "");

        let vscan = LogicalOperator::VectorScan(VectorScanOp {
            variable: "m".into(),
            index_name: None,
            property: "embedding".into(),
            label: None,
            query_vector: LogicalExpression::Literal(Value::Null),
            k: Some(5),
            metric: None,
            min_similarity: None,
            max_distance: None,
            input: None,
        });
        assert_eq!(vscan.display_label(), "m");

        let vjoin = LogicalOperator::VectorJoin(VectorJoinOp {
            input: leaf_empty(),
            left_vector_variable: None,
            left_property: None,
            query_vector: LogicalExpression::Literal(Value::Null),
            right_variable: "t".into(),
            right_property: "emb".into(),
            right_label: None,
            index_name: None,
            k: 3,
            metric: None,
            min_similarity: None,
            max_distance: None,
            score_variable: None,
        });
        assert_eq!(vjoin.display_label(), "t");

        // Empty / catch-all branch.
        assert_eq!(LogicalOperator::Empty.display_label(), "");
    }

    // ==================== explain_tree / fmt_tree ====================

    #[test]
    fn explain_tree_covers_all_common_arms() {
        // Build a deeply nested tree that exercises many arms.
        let ns = LogicalOperator::NodeScan(NodeScanOp {
            variable: "n".into(),
            label: Some("Person".into()),
            input: Some(Box::new(LogicalOperator::Empty)),
        });
        let out = ns.explain_tree();
        assert!(out.contains("NodeScan (n:Person)"));
        assert!(out.contains("Empty"));

        let ns_star = LogicalOperator::NodeScan(NodeScanOp {
            variable: "n".into(),
            label: None,
            input: None,
        });
        assert!(ns_star.explain_tree().contains("NodeScan (n:*)"));

        let es = LogicalOperator::EdgeScan(EdgeScanOp {
            variable: "e".into(),
            edge_types: vec![],
            input: None,
        });
        assert!(es.explain_tree().contains("EdgeScan (e:*)"));
    }

    #[test]
    fn explain_tree_expand_variants() {
        let mk_quantified = |min, max, dir, quantified| {
            LogicalOperator::Expand(ExpandOp {
                quantified,
                from_variable: "a".into(),
                to_variable: "b".into(),
                edge_variable: None,
                direction: dir,
                edge_types: vec!["KNOWS".into()],
                min_hops: min,
                max_hops: max,
                input: leaf_node_scan("a"),
                path_alias: None,
                path_mode: PathMode::Walk,
            })
            .explain_tree()
        };
        let mk = |min, max, dir| mk_quantified(min, max, dir, min != 1 || max != Some(1));

        let s = mk(1, Some(1), ExpandDirection::Outgoing);
        assert!(s.contains("(a)->[:KNOWS]->(b)"));
        // A quantified one hop binds a list of edges, so it shows its quantifier.
        let s = mk_quantified(1, Some(1), ExpandDirection::Outgoing, true);
        assert!(s.contains("(a)->[:KNOWS*1]->(b)"), "{s}");
        let s = mk(2, Some(2), ExpandDirection::Incoming);
        assert!(s.contains("*2"));
        assert!(s.contains("<-"));
        let s = mk(1, Some(3), ExpandDirection::Both);
        assert!(s.contains("*1..3"));
        assert!(s.contains("--"));
        let s = mk(2, None, ExpandDirection::Outgoing);
        assert!(s.contains("*2.."));

        // An untyped expand prints its hop range once, without the type
        // marker of a single hop
        let untyped = |min, max, quantified| {
            LogicalOperator::Expand(ExpandOp {
                quantified,
                from_variable: "a".into(),
                to_variable: "b".into(),
                edge_variable: None,
                direction: ExpandDirection::Both,
                edge_types: Vec::new(),
                min_hops: min,
                max_hops: max,
                input: leaf_node_scan("a"),
                path_alias: None,
                path_mode: PathMode::Walk,
            })
            .explain_tree()
        };
        let s = untyped(1, Some(2), true);
        assert!(s.contains("(a)--[*1..2]--(b)"), "{s}");
        let s = untyped(1, Some(1), false);
        assert!(s.contains("(a)--[:*]--(b)"), "{s}");
    }

    #[test]
    fn explain_tree_filter_with_all_hints() {
        let base = || {
            LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: "n".into(),
                        property: "age".into(),
                    }),
                    op: BinaryOp::Eq,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                },
                input: leaf_node_scan("n"),
                pushdown_hint: None,
            })
        };
        let mut f = base();
        if let LogicalOperator::Filter(ref mut op) = f {
            op.pushdown_hint = Some(PushdownHint::IndexLookup {
                property: "age".into(),
            });
        }
        assert!(f.explain_tree().contains("[index: age]"));

        if let LogicalOperator::Filter(ref mut op) = f {
            op.pushdown_hint = Some(PushdownHint::RangeScan {
                property: "age".into(),
            });
        }
        assert!(f.explain_tree().contains("[range: age]"));

        if let LogicalOperator::Filter(ref mut op) = f {
            op.pushdown_hint = Some(PushdownHint::LabelFirst);
        }
        assert!(f.explain_tree().contains("[label-first]"));
    }

    #[test]
    fn explain_tree_projection_aggregate_sort_return() {
        let proj = LogicalOperator::Project(ProjectOp {
            projections: vec![
                Projection {
                    expression: var("n"),
                    alias: Some("who".into()),
                },
                Projection {
                    expression: var("m"),
                    alias: None,
                },
            ],
            input: leaf_empty(),
            pass_through_input: true,
            group_variables: Vec::new(),
        });
        let s = proj.explain_tree();
        assert!(s.contains("Project"));
        assert!(s.contains("n AS who"));

        let agg = LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![var("city")],
            aggregates: vec![
                AggregateExpr {
                    function: AggregateFunction::Count,
                    expression: None,
                    expression2: None,
                    distinct: false,
                    alias: Some("c".into()),
                    percentile: None,
                    separator: None,
                    keep_nulls: false,
                },
                AggregateExpr {
                    function: AggregateFunction::Sum,
                    expression: Some(var("x")),
                    expression2: None,
                    distinct: false,
                    alias: None,
                    percentile: None,
                    separator: None,
                    keep_nulls: false,
                },
            ],
            input: leaf_empty(),
            having: None,
        });
        let s = agg.explain_tree();
        assert!(s.contains("Aggregate"));
        assert!(s.contains("count(...) AS c"));
        assert!(s.contains("sum(...)"));

        let sort = LogicalOperator::Sort(SortOp {
            keys: vec![SortKey {
                expression: var("age"),
                order: SortOrder::Descending,
                nulls: None,
            }],
            input: leaf_empty(),
            passes_on: false,
        });
        assert!(sort.explain_tree().contains("age DESC"));

        let ret_distinct = LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: var("n"),
                alias: Some("who".into()),
            }],
            distinct: true,
            input: leaf_empty(),
        });
        let s = ret_distinct.explain_tree();
        assert!(s.contains("Return DISTINCT"));
        assert!(s.contains("n AS who"));

        let limit = LogicalOperator::Limit(LimitOp {
            count: CountExpr::Literal(5),
            input: leaf_empty(),
        });
        assert!(limit.explain_tree().contains("Limit (5)"));

        let skip = LogicalOperator::Skip(SkipOp {
            count: CountExpr::Literal(2),
            input: leaf_empty(),
        });
        assert!(skip.explain_tree().contains("Skip (2)"));

        let distinct = LogicalOperator::Distinct(DistinctOp {
            input: leaf_empty(),
            columns: DistinctColumns::All,
        });
        assert!(distinct.explain_tree().contains("Distinct"));
    }

    #[test]
    fn explain_tree_joins_and_set_ops() {
        let join = LogicalOperator::Join(JoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            join_type: JoinType::Inner,
            conditions: vec![],
        });
        assert!(join.explain_tree().contains("Join (Inner)"));

        let left_join_cond = LogicalOperator::LeftJoin(LeftJoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            condition: Some(var("x")),
        });
        assert!(
            left_join_cond
                .explain_tree()
                .contains("LeftJoin (condition:")
        );

        let left_join_none = LogicalOperator::LeftJoin(LeftJoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            condition: None,
        });
        let s = left_join_none.explain_tree();
        assert!(s.contains("LeftJoin"));
        assert!(!s.contains("condition:"));

        let anti = LogicalOperator::AntiJoin(AntiJoinOp {
            left: leaf_empty(),
            right: leaf_empty(),
            shared: Vec::new(),
        });
        assert!(anti.explain_tree().contains("AntiJoin"));

        let union = LogicalOperator::Union(UnionOp {
            inputs: vec![*leaf_empty(), *leaf_empty()],
        });
        assert!(union.explain_tree().contains("Union (2 branches)"));

        let mwj = LogicalOperator::MultiWayJoin(MultiWayJoinOp {
            inputs: vec![*leaf_empty(), *leaf_empty()],
            conditions: vec![],
            shared_variables: vec!["a".into(), "b".into()],
        });
        let s = mwj.explain_tree();
        assert!(s.contains("MultiWayJoin"));
        assert!(s.contains("shared: [a, b]"));

        let except_all = LogicalOperator::Except(ExceptOp {
            left: leaf_empty(),
            right: leaf_empty(),
            all: true,
        });
        assert!(except_all.explain_tree().contains("Except ALL"));
        let except = LogicalOperator::Except(ExceptOp {
            left: leaf_empty(),
            right: leaf_empty(),
            all: false,
        });
        assert!(except.explain_tree().contains("Except\n"));

        let inter_all = LogicalOperator::Intersect(IntersectOp {
            left: leaf_empty(),
            right: leaf_empty(),
            all: true,
        });
        assert!(inter_all.explain_tree().contains("Intersect ALL"));
        let inter = LogicalOperator::Intersect(IntersectOp {
            left: leaf_empty(),
            right: leaf_empty(),
            all: false,
        });
        assert!(inter.explain_tree().contains("Intersect\n"));

        let otherwise = LogicalOperator::Otherwise(OtherwiseOp {
            left: leaf_empty(),
            right: leaf_empty(),
        });
        assert!(otherwise.explain_tree().contains("Otherwise"));
    }

    #[test]
    fn explain_tree_unwind_bind_mapcollect_apply_sp() {
        let unwind = LogicalOperator::Unwind(UnwindOp {
            expression: var("xs"),
            variable: "item".into(),
            ordinality_var: None,
            offset_var: None,
            input: leaf_empty(),
        });
        assert!(unwind.explain_tree().contains("Unwind (item)"));

        let bind = LogicalOperator::Bind(BindOp {
            expression: var("x"),
            variable: "y".into(),
            input: leaf_empty(),
        });
        assert!(bind.explain_tree().contains("Bind (y)"));

        let mapc = LogicalOperator::MapCollect(MapCollectOp {
            key_var: "k".into(),
            value_var: "v".into(),
            alias: "m".into(),
            input: leaf_empty(),
        });
        let s = mapc.explain_tree();
        assert!(s.contains("MapCollect"));
        assert!(s.contains("k -> v AS m"));

        let apply = LogicalOperator::Apply(ApplyOp {
            input: leaf_empty(),
            subplan: leaf_empty(),
            shared_variables: vec!["a".into()],
            optional: true,
            unit: false,
        });
        assert!(apply.explain_tree().contains("Apply"));

        let sp = LogicalOperator::ShortestPath(ShortestPathOp {
            input: leaf_empty(),
            source_var: "a".into(),
            target_var: "b".into(),
            edge_types: vec![],
            direction: ExpandDirection::Outgoing,
            path_alias: "p".into(),
            selection: PathSelection::Shortest(1),
            path_mode: PathMode::Walk,
            binds_target: false,
            min_hops: 1,
            max_hops: None,
            edge_variable: None,
            quantified: true,
            edge_condition: None,
            steps: Vec::new(),
        });
        assert!(sp.explain_tree().contains("ShortestPath (a -> b)"));
    }

    #[test]
    fn explain_tree_mutations() {
        let merge = LogicalOperator::Merge(MergeOp {
            index_hint: None,
            variable: "vincent".into(),
            labels: vec!["Person".into()],
            match_properties: vec![],
            on_create: vec![],
            on_match: vec![],
            on_create_labels: Vec::new(),
            on_match_labels: Vec::new(),
            input: leaf_empty(),
        });
        assert!(merge.explain_tree().contains("Merge (vincent)"));

        let merge_rel = LogicalOperator::MergeRelationship(MergeRelationshipOp {
            variable: "r".into(),
            source_variable: "a".into(),
            target_variable: "b".into(),
            edge_type: "KNOWS".into(),
            match_properties: vec![],
            on_create: vec![],
            on_match: vec![],
            undirected: false,
            input: leaf_empty(),
        });
        assert!(merge_rel.explain_tree().contains("MergeRelationship (r)"));

        let cnode = LogicalOperator::CreateNode(CreateNodeOp {
            variable: "mia".into(),
            labels: vec!["Person".into()],
            properties: vec![],
            input: Some(leaf_empty()),
        });
        let s = cnode.explain_tree();
        assert!(s.contains("CreateNode (mia:Person)"));
        assert!(s.contains("Empty"));

        let cnode_no_input = LogicalOperator::CreateNode(CreateNodeOp {
            variable: "mia".into(),
            labels: vec![],
            properties: vec![],
            input: None,
        });
        assert!(cnode_no_input.explain_tree().contains("CreateNode (mia:)"));

        let cedge = LogicalOperator::CreateEdge(CreateEdgeOp {
            variable: Some("r".into()),
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_type: "KNOWS".into(),
            properties: vec![],
            input: leaf_empty(),
        });
        assert!(
            cedge
                .explain_tree()
                .contains("CreateEdge (a)-[r:KNOWS]->(b)")
        );

        let cedge_anon = LogicalOperator::CreateEdge(CreateEdgeOp {
            variable: None,
            from_variable: "a".into(),
            to_variable: "b".into(),
            edge_type: "KNOWS".into(),
            properties: vec![],
            input: leaf_empty(),
        });
        assert!(cedge_anon.explain_tree().contains("[?:KNOWS]"));

        let delete = LogicalOperator::Delete(DeleteOp {
            variables: vec!["butch".into(), "r".into()],
            detach: true,
            input: leaf_empty(),
        });
        assert!(delete.explain_tree().contains("Delete (butch, r)"));

        let set_prop = LogicalOperator::SetProperty(SetPropertyOp {
            variable: "n".into(),
            properties: vec![("name".into(), var("x")), ("age".into(), var("y"))],
            replace: false,
            input: leaf_empty(),
        });
        let s = set_prop.explain_tree();
        assert!(s.contains("SetProperty"));
        assert!(s.contains("n.name"));
        assert!(s.contains("n.age"));

        let add_lbl = LogicalOperator::AddLabel(AddLabelOp {
            variable: "n".into(),
            labels: vec!["A".into()],
            input: leaf_empty(),
        });
        assert!(add_lbl.explain_tree().contains("AddLabel (n:A)"));

        let rm_lbl = LogicalOperator::RemoveLabel(RemoveLabelOp {
            variable: "n".into(),
            labels: vec!["A".into(), "B".into()],
            input: leaf_empty(),
        });
        assert!(rm_lbl.explain_tree().contains("RemoveLabel (n:A:B)"));
    }

    #[test]
    fn explain_tree_call_and_load_data() {
        let call = LogicalOperator::CallProcedure(CallProcedureOp::new(
            vec!["grafeo".into(), "pagerank".into()],
            vec![],
            None,
        ));
        assert!(
            call.explain_tree()
                .contains("CallProcedure (grafeo.pagerank)")
        );

        let csv = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: true,
            path: "data.csv".into(),
            variable: "row".into(),
            field_terminator: None,
        });
        let s = csv.explain_tree();
        assert!(s.contains("LoadCsv"));
        assert!(s.contains("WITH HEADERS"));
        assert!(s.contains("data.csv"));
        assert!(s.contains("AS row"));

        let csv_no_hdr = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: false,
            path: "data.csv".into(),
            variable: "row".into(),
            field_terminator: None,
        });
        assert!(!csv_no_hdr.explain_tree().contains("WITH HEADERS"));

        let jsonl = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Jsonl,
            with_headers: false,
            path: "data.jsonl".into(),
            variable: "r".into(),
            field_terminator: None,
        });
        assert!(jsonl.explain_tree().contains("LoadJsonl"));

        let parquet = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Parquet,
            with_headers: false,
            path: "data.parquet".into(),
            variable: "r".into(),
            field_terminator: None,
        });
        assert!(parquet.explain_tree().contains("LoadParquet"));
    }

    #[test]
    fn explain_tree_triple_scan_and_fallback() {
        let ts = LogicalOperator::TripleScan(TripleScanOp {
            subject: TripleComponent::Variable("s".into()),
            predicate: TripleComponent::Iri("http://ex/p".into()),
            object: TripleComponent::Literal(Value::Int64(5)),
            graph: None,
            input: Some(leaf_empty()),
            dataset: None,
        });
        let s = ts.explain_tree();
        assert!(s.contains("TripleScan"));
        assert!(s.contains("?s"));
        assert!(s.contains("<http://ex/p>"));
        assert!(s.contains("Empty"));

        let ts_no_input = LogicalOperator::TripleScan(TripleScanOp {
            subject: TripleComponent::Variable("s".into()),
            predicate: TripleComponent::Variable("p".into()),
            object: TripleComponent::Variable("o".into()),
            graph: None,
            input: None,
            dataset: None,
        });
        assert!(ts_no_input.explain_tree().contains("TripleScan"));

        // Fallback arm for operators without a specific formatter.
        let graph_op = LogicalOperator::CreateGraph(CreateGraphOp {
            graph: "g".into(),
            silent: false,
        });
        let out = graph_op.explain_tree();
        assert!(!out.is_empty(), "out is empty");
    }

    // ==================== fmt_expr helper ====================

    #[test]
    fn fmt_expr_covers_common_variants() {
        let v = var("n");
        assert_eq!(fmt_expr(&v), "n");

        let p = LogicalExpression::Property {
            variable: "n".into(),
            property: "age".into(),
        };
        assert_eq!(fmt_expr(&p), "n.age");

        let route = LogicalExpression::MapAccess {
            base: Box::new(LogicalExpression::Property {
                variable: "n".into(),
                property: "meta".into(),
            }),
            key: "route".into(),
        };
        assert_eq!(fmt_expr(&route), "n.meta.route");

        let lit = LogicalExpression::Literal(Value::Int64(42));
        assert_eq!(fmt_expr(&lit), "42");

        let bin = LogicalExpression::Binary {
            left: Box::new(var("a")),
            op: BinaryOp::Eq,
            right: Box::new(LogicalExpression::Literal(Value::Int64(1))),
        };
        let s = fmt_expr(&bin);
        assert!(s.contains("Eq"));
        assert!(s.contains('a'));

        let un = LogicalExpression::Unary {
            op: UnaryOp::Not,
            operand: Box::new(var("a")),
        };
        let s = fmt_expr(&un);
        assert!(s.contains("Not"));

        let fc = LogicalExpression::FunctionCall {
            callee: Callee::named("toLower"),
            name: "toLower".into(),
            args: vec![var("name")],
            distinct: false,
        };
        assert_eq!(fmt_expr(&fc), "toLower(name)");

        let list =
            LogicalExpression::List(vec![var("a"), LogicalExpression::Literal(Value::Int64(1))]);
        assert_eq!(fmt_expr(&list), "[a, 1]");

        let map = LogicalExpression::Map(vec![
            ("k".into(), p.clone()),
            ("v".into(), LogicalExpression::List(Vec::new())),
        ]);
        assert_eq!(fmt_expr(&map), "{k: n.age, v: []}");

        let index = LogicalExpression::IndexAccess {
            base: Box::new(p),
            index: Box::new(LogicalExpression::Literal(Value::Int64(0))),
        };
        assert_eq!(fmt_expr(&index), "n.age[0]");

        // Fallback arm: non-common variant hits the `_ => format!("{expr:?}")` path.
        let labels = LogicalExpression::Labels("n".into());
        assert_eq!(fmt_expr(&labels), format!("{labels:?}"));
    }

    // ==================== fmt_triple_component helper ====================

    #[test]
    fn fmt_triple_component_variants() {
        assert_eq!(
            fmt_triple_component(&TripleComponent::Variable("s".into())),
            "?s"
        );
        assert_eq!(
            fmt_triple_component(&TripleComponent::Iri("http://ex/p".into())),
            "<http://ex/p>"
        );
        assert!(fmt_triple_component(&TripleComponent::Literal(Value::Int64(10))).contains("10"));
        assert_eq!(
            fmt_triple_component(&TripleComponent::LangLiteral {
                value: "hello".into(),
                lang: "en".into(),
            }),
            "\"hello\"@en"
        );
        assert_eq!(
            fmt_triple_component(&TripleComponent::BlankNode("b0".into())),
            "_:b0"
        );
    }

    // ==================== TripleComponent::as_variable ====================

    #[test]
    fn triple_component_as_variable() {
        assert_eq!(
            TripleComponent::Variable("s".into()).as_variable(),
            Some("s")
        );
        assert_eq!(
            TripleComponent::Iri("http://ex/p".into()).as_variable(),
            None
        );
        assert_eq!(
            TripleComponent::Literal(Value::Int64(1)).as_variable(),
            None
        );
        assert_eq!(TripleComponent::BlankNode("b".into()).as_variable(), None);
        assert_eq!(
            TripleComponent::LangLiteral {
                value: "v".into(),
                lang: "en".into(),
            }
            .as_variable(),
            None
        );
    }

    /// A `CALL` adds the variables its subquery returns to the row. A
    /// `RETURN *` left unexpanded returns variables not known here, so the
    /// row's are not known either (the translators expand the one that ends a
    /// `CALL` subquery).
    #[test]
    fn bound_variables_through_a_call_subquery() {
        let scan = |variable: &str| {
            LogicalOperator::NodeScan(NodeScanOp {
                variable: variable.into(),
                label: None,
                input: None,
            })
        };
        let item = |name: &str| ReturnItem {
            expression: LogicalExpression::Variable(name.into()),
            alias: None,
        };
        let call = |items: Vec<ReturnItem>| {
            LogicalOperator::Apply(ApplyOp {
                input: Box::new(scan("a")),
                subplan: Box::new(LogicalOperator::Return(ReturnOp {
                    items,
                    distinct: false,
                    input: Box::new(scan("b")),
                })),
                shared_variables: vec![],
                optional: false,
                unit: false,
            })
        };
        assert_eq!(
            call(vec![item("b")]).bound_variables(None),
            Some(HashSet::from(["a".to_string(), "b".to_string()]))
        );
        assert_eq!(call(vec![item(STAR)]).bound_variables(None), None);
    }

    /// A procedure call adds the names it yields, also under the `WHERE` that
    /// follows; without a `YIELD` its columns are not known here.
    #[test]
    fn bound_variables_through_a_procedure_call() {
        let yielded = |field: &str, alias: Option<&str>| ProcedureYield {
            field_name: field.into(),
            alias: alias.map(Into::into),
        };
        let call = |items| {
            let name = vec!["grafeo".to_string(), "labels".to_string()];
            LogicalOperator::CallProcedure(CallProcedureOp::new(name, vec![], items))
        };
        let apply = |subplan, unit| {
            LogicalOperator::Apply(ApplyOp {
                input: Box::new(LogicalOperator::Empty),
                subplan: Box::new(subplan),
                shared_variables: vec![],
                optional: false,
                unit,
            })
            .bound_variables(None)
        };
        let after = |subplan| apply(subplan, false);
        let items = || Some(vec![yielded("label", Some("m")), yielded("count", None)]);
        let names = Some(HashSet::from(["m".to_string(), "count".to_string()]));
        assert_eq!(after(call(items())), names);
        assert_eq!(
            after(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Literal(Value::Bool(true)),
                input: Box::new(call(items())),
                pushdown_hint: None,
            })),
            names
        );
        assert_eq!(after(call(None)), Some(HashSet::new()));
        // A subquery without a result adds nothing.
        assert_eq!(apply(call(items()), true), Some(HashSet::new()));
    }

    /// The row an `EXISTS` runs for binds its names: its columns are known.
    #[test]
    fn bound_variables_of_a_row() {
        let row = LogicalOperator::RowValues(RowValuesOp {
            names: vec!["s".into(), "o".into()],
        });
        assert_eq!(
            row.bound_variables(None),
            Some(HashSet::from(["s".to_string(), "o".to_string()]))
        );
    }
}

#[cfg(test)]
mod catalogue {
    //! Class test 0: the catalogue of this file's enums (`tests/catalogue/`), as the class tests
    //! read it.

    use super::{AggregateFunction, BinaryOp, LogicalExpression, LogicalOperator, UnaryOp};

    /// Takes the variant list once: an exhaustive match, which fails to compile when the enum gains a
    /// variant this list does not name, and the names, which the test holds to the checked-in file.
    macro_rules! catalogue {
        ($name_of:ident, $names:ident, $enum:ident: $($variant:ident),+ $(,)?) => {
            fn $name_of(value: &$enum) -> &'static str {
                match value {
                    $($enum::$variant { .. } => stringify!($variant),)+
                }
            }
            const $names: &[&str] = &[$(stringify!($variant)),+];
        };
    }

    /// The names a catalogue file lists: one per line, `#` lines and blank lines aside.
    fn listed(file: &str) -> Vec<&str> {
        file.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect()
    }

    catalogue!(
        logical_operator_name,
        LOGICAL_OPERATOR_NAMES,
        LogicalOperator: NodeScan, EdgeScan, Expand, Filter, Project, Join, Aggregate, Limit, Skip, Sort, Distinct, CreateNode, CreateEdge, Create, Delete, SetProperty, AddLabel, RemoveLabel, Return, Empty, TripleScan, PropertyPath, NamedGraphs, RowValues, InNamedGraph, Union, LeftJoin, AntiJoin, SubqueryJoin, Construct, Bind, Unwind, MapCollect, Merge, MergeRelationship, ShortestPath, InsertTriple, DeleteTriple, Modify, ClearGraph, CreateGraph, DropGraph, LoadGraph, CopyGraph, MoveGraph, AddGraph, HorizontalAggregate, VectorScan, VectorJoin, TextScan, Except, Intersect, Otherwise, Apply, ParameterScan, DelimScan, CreatePropertyGraph, DropPropertyGraph, MultiWayJoin, CallProcedure, LoadData, Eager
    );

    catalogue!(
        logical_expression_name,
        LOGICAL_EXPRESSION_NAMES,
        LogicalExpression: Literal, Variable, Property, Binary, Unary, FunctionCall, SparqlCall, List, Map, IndexAccess, MapAccess, SliceAccess, Case, Parameter, Labels, Type, Id, ListComprehension, ListPredicate, ExistsSubquery, CountSubquery, ValueSubquery, MapProjection, Reduce, PatternComprehension
    );

    catalogue!(
        binary_op_name,
        BINARY_OP_NAMES,
        BinaryOp: Eq, Ne, Lt, Le, Gt, Ge, And, Or, Xor, Add, Sub, Mul, Div, Mod, Concat, StartsWith, EndsWith, Contains, In, Like, Regex, Pow, SameElement, OfTwoKinds
    );

    catalogue!(
        unary_op_name,
        UNARY_OP_NAMES,
        UnaryOp: Not, Neg, Pos, IsNull, IsNotNull, IsNode, HoldsElements
    );

    catalogue!(
        aggregate_function_name,
        AGGREGATE_FUNCTION_NAMES,
        AggregateFunction: Count, CountNonNull, Sum, Avg, Min, Max, Collect, StdDev, StdDevPop, Variance, VariancePop, PercentileDisc, PercentileCont, GroupConcat, Sample, CovarSamp, CovarPop, Corr, RegrSlope, RegrIntercept, RegrR2, RegrCount, RegrSxx, RegrSyy, RegrSxy, RegrAvgx, RegrAvgy
    );

    #[test]
    fn logical_operator_catalogue_names_every_variant() {
        std::hint::black_box(logical_operator_name as fn(&LogicalOperator) -> &'static str);
        let file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/catalogue/logical_operator.txt"
        ));
        assert_eq!(listed(file), LOGICAL_OPERATOR_NAMES);
    }

    #[test]
    fn logical_expression_catalogue_names_every_variant() {
        std::hint::black_box(logical_expression_name as fn(&LogicalExpression) -> &'static str);
        let file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/catalogue/logical_expression.txt"
        ));
        assert_eq!(listed(file), LOGICAL_EXPRESSION_NAMES);
    }

    #[test]
    fn binary_op_catalogue_names_every_variant() {
        std::hint::black_box(binary_op_name as fn(&BinaryOp) -> &'static str);
        let file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/catalogue/binary_op.txt"
        ));
        assert_eq!(listed(file), BINARY_OP_NAMES);
    }

    #[test]
    fn unary_op_catalogue_names_every_variant() {
        std::hint::black_box(unary_op_name as fn(&UnaryOp) -> &'static str);
        let file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/catalogue/unary_op.txt"
        ));
        assert_eq!(listed(file), UNARY_OP_NAMES);
    }

    #[test]
    fn aggregate_function_catalogue_names_every_variant() {
        std::hint::black_box(aggregate_function_name as fn(&AggregateFunction) -> &'static str);
        let file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/catalogue/aggregate_function.txt"
        ));
        assert_eq!(listed(file), AGGREGATE_FUNCTION_NAMES);
    }
}
