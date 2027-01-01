//! LPG (Labeled Property Graph) planner.
//!
//! Converts logical plans with LPG operators (NodeScan, Expand, etc.) to
//! physical operators that execute against an LPG store.
//!
//! # Structure
//!
//! Logical operators are consumed by `plan_operator`, dispatched to
//! per-operator submodules that share the crate-private `Planner`
//! struct:
//!
//! | Submodule    | Owns                                                         |
//! |--------------|--------------------------------------------------------------|
//! | `scan`       | `plan_node_scan`: label, property, and index-seek scans      |
//! | `expand`     | single-hop and multi-hop expansion (factorized chain)        |
//! | `filter`     | predicate rewriting, zone maps, index pushdown, EXISTS/COUNT |
//! | `expression` | `LogicalExpression` -> `FilterExpression` conversion         |
//! | `join`       | hash, nested-loop, leapfrog, multi-way, semi/anti            |
//! | `aggregate`, `project`, `mutation` | the rest of the pipeline               |
//!
//! # Rewrites applied during planning
//!
//! The planner is not a pure tree walker: it performs several shape
//! transforms up-front because they decide which *physical* operator is
//! legal, not just which is faster. Each rewrite lives in the submodule
//! that owns the corresponding logical operator.
//!
//! 1. **Factorized counts** (`aggregate::factorized_over`): a bare
//!    `COUNT` over two or more consecutive `Expand`s counts the paths level
//!    by level, without flattening them, unless the degree count
//!    (`aggregate::edge_count_over`) counts the last hop's edges of each row
//!    from the adjacency, which is faster. Any other chain of expands streams
//!    hop by hop, which stops early under a LIMIT and holds one chunk (a
//!    flattened factorized chain built the whole product first). Disabled
//!    when `factorized_execution` is false on the planner.
//!
//! 2. **EXISTS / NOT EXISTS as semi/anti joins** (`filter::exists_joins`):
//!    anything more than a trivial single-hop EXISTS is rewritten to a
//!    semi-join (EXISTS) or anti-join (NOT EXISTS) before the filter is
//!    planned. A literal nested re-execution would re-scan the subquery
//!    per outer row; the join form piggy-backs on the regular hash-join
//!    infrastructure. The fast path in `expression::convert_expression`
//!    keeps trivial single-hop EXISTS as inline predicates so small
//!    queries stay scan-local; in WHERE only when the pattern starts from a
//!    node of the row and shares no other variable with it, because the
//!    join form matches every shared variable.
//!
//! 3. **EXISTS inside OR** (`filter::extract_exists_from_or`):
//!    semi-joins filter rows and therefore compose incorrectly with the
//!    disjunctive scalar side of an OR. The rewrite splits the OR into a
//!    semi-join branch and a regular filter branch, UNIONNs them, and
//!    deduplicates. Without the split, rows satisfied only by the scalar
//!    side would be dropped.
//!
//! 4. **COUNT subquery comparisons** (`filter::extract_count_comparison`):
//!    `COUNT { ... } op N` rewrites into Apply + Aggregate + Filter.
//!    Evaluating the COUNT inline per row would be a correlated
//!    subquery; Apply + Aggregate reuses the hash-aggregate physical
//!    operator.
//!
//! # Filter pushdown and index selection
//!
//! `filter::plan_filter` is the central point. It tries a sequence of
//! optimisations before falling back to a generic `FilterOperator`; the
//! ordering is load-bearing:
//!
//! 1. **Complex EXISTS / OR / COUNT rewrites** (above). These must run
//!    first because later steps assume a pure-scalar predicate.
//! 2. **Zone-map short-circuit**: if the column's zone summary proves the
//!    predicate cannot match any row group, plan an `EmptyOperator`.
//! 3. **Property index seek**: equality on an indexed property becomes an
//!    index scan (O(1) per lookup) instead of a filtered full scan. A scan
//!    for each input row looks its key up per row (`seek`), or, without an
//!    index, is joined to the input by hash on equal values (`value_join`).
//! 4. **Range index lookup**: `>`, `<`, `>=`, `<=` on an indexed
//!    property becomes a range scan.
//! 5. **Hybrid vector+text pushdown** (feature-gated): compound
//!    AND/OR predicates over `vector_match` / `text_match` are folded
//!    into a single fused scan.
//! 6. **Generic `FilterOperator`**: the residual predicate wraps the
//!    input scan.
//!
//! Whatever *remains* after a pushdown (e.g. the non-index-backed half
//! of an AND) is planned as a residual filter on top of the chosen scan,
//! so the returned tree is always semantically equivalent to the
//! input plan.
//!
//! # Transaction context
//!
//! Every operator reads at the planner's view
//! ([`Planner::read_view`]), its `viewing_epoch` and `transaction_id`:
//! factorised chains and mutations carry it so MVCC visibility is applied
//! at every hop. See [`crate::transaction`] for the epoch/visibility rules.

pub(crate) mod after_write;
pub(crate) mod aggregate;
mod expand;
mod expression;
pub(crate) mod filter;
mod filter_hybrid;
mod join;
mod load;
mod mutation;
mod project;
pub(crate) mod reachability;
#[cfg(prepared_plans)]
pub(crate) mod recipe;
pub(crate) mod scan;
pub(crate) mod seek;
pub(crate) mod subquery;
pub(crate) mod value_join;

use crate::query::optimizer::without_call_columns;
use crate::query::plan::CallProcedureOp;
#[cfg(feature = "text-index")]
use crate::query::plan::TextScanOp;
use crate::query::plan::{
    AddLabelOp, AggregateFunction as LogicalAggregateFunction, AggregateOp, AntiJoinOp, ApplyOp,
    BinaryOp, CreateEdgeOp, CreateElement, CreateNodeOp, CreateOp, DeleteOp, DistinctOp,
    EntityKind as LogicalEntityKind, ExceptOp, ExpandDirection, ExpandOp, FilterOp, HIDDEN_COLUMN,
    HorizontalAggregateOp, IntersectOp, JoinOp, JoinType, LeftJoinOp, LimitOp, LogicalExpression,
    LogicalOperator, LogicalPlan, MapCollectOp, MergeOp, MergeRelationshipOp, MultiWayJoinOp,
    NodeScanOp, OtherwiseOp, PathMode, RemoveLabelOp, ReturnOp, SetPropertyOp, ShortestPathOp,
    SkipOp, SortOp, SortOrder, UnaryOp, UnionOp, UnwindOp, shown_name,
};
#[cfg(feature = "vector-index")]
use crate::query::plan::{VectorMetric, VectorScanOp};
use grafeo_common::collections::{GrafeoMap, GrafeoSet};
use grafeo_common::grafeo_debug_span;
use grafeo_common::types::{EpochId, ReadView, TransactionId};
use grafeo_common::types::{LogicalType, Value};
use grafeo_common::utils::error::{Error, Result};
use grafeo_core::execution::operators::{
    AddLabelOperator, AggregateExpr as PhysicalAggregateExpr, ApplyOperator, BuiltinFunction,
    ConstraintValidator, CreateOperator, CreateStep, DeleteOperator, EagerOperator, EmptyOperator,
    EntityKind, EntityValue, ExecutionPathMode, ExpandOperator, ExpandStep, ExpressionPredicate,
    FactorizedAggregate, FactorizedAggregateOperator, FilterExpression, FilterOperator,
    HashAggregateOperator, HashJoinOperator, HorizontalAggregateOperator,
    JoinType as PhysicalJoinType, LazyFactorizedChainOperator, LeapfrogJoinOperator,
    LoadDataOperator, MapCollectOperator, MergeConfig, MergeOperator, MergeRelationshipConfig,
    MergeRelationshipOperator, NestedLoopJoinOperator, NodeListOperator, Operator,
    ParameterScanOperator, ProjectExpr, ProjectOperator, PropertySource, RangeScanOperator,
    RemoveLabelOperator, ScanOperator, SetPropertyOperator, ShortestPathOperator,
    SimpleAggregateOperator, SortDirection, SortKey as PhysicalSortKey, SortOperator,
    UnwindOperator, VariableLengthExpandOperator,
};
use grafeo_core::graph::GraphBackend;
use grafeo_core::graph::{Direction, GraphStore};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::query::planner::common;
use crate::query::planner::common::{
    expression_to_string, output_column_name, resolved_column_name,
};
use crate::query::planner::{
    PhysicalPlan, convert_aggregate_function, convert_binary_op, convert_unary_op,
    value_to_logical_type,
};
use crate::transaction::TransactionManager;

/// What the column name of an anonymous edge starts with; a number follows.
const ANONYMOUS_EDGE: &str = "_anon_edge_";

/// The operators under `root` that give a statement its result: the sides of
/// its set operations, which are compared as they are returned, or `root`
/// itself without one.
fn results_of(root: &LogicalOperator) -> Vec<&LogicalOperator> {
    fn sides<'a>(
        left: &'a LogicalOperator,
        right: &'a LogicalOperator,
    ) -> Vec<&'a LogicalOperator> {
        [left, right].into_iter().flat_map(results_of).collect()
    }
    match root {
        LogicalOperator::Union(union) => union.inputs.iter().flat_map(results_of).collect(),
        LogicalOperator::Except(except) => sides(&except.left, &except.right),
        LogicalOperator::Intersect(intersect) => sides(&intersect.left, &intersect.right),
        LogicalOperator::Otherwise(otherwise) => sides(&otherwise.left, &otherwise.right),
        // The DISTINCT of a UNION
        LogicalOperator::Distinct(distinct)
            if matches!(distinct.input.as_ref(), LogicalOperator::Union(_)) =>
        {
            results_of(&distinct.input)
        }
        root => vec![root],
    }
}

/// The names the plan under `root` binds that a column name made up for an anonymous edge could
/// be. The planner reads them for every statement it plans, so no other name is copied.
fn edge_names_of(root: &LogicalOperator) -> GrafeoSet<String> {
    let mut names = GrafeoSet::default();
    crate::query::optimizer::plan_names_starting_with(root, ANONYMOUS_EDGE, &mut names);
    names
}

/// Adds the types of the edges that the plan under `op` creates to `types`.
fn note_created_types(op: &LogicalOperator, types: &std::cell::RefCell<Vec<String>>) {
    match op {
        LogicalOperator::CreateEdge(create) => types.borrow_mut().push(create.edge_type.clone()),
        LogicalOperator::Create(create) => {
            for element in &create.elements {
                if let CreateElement::Edge { edge_type, .. } = element {
                    types.borrow_mut().push(edge_type.clone());
                }
            }
        }
        _ => {}
    }
    for child in op.each_child() {
        note_created_types(child, types);
    }
}

/// How the planned query's rows reach the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Delivery {
    /// As one result, read in full before it is returned.
    Collected,
    /// As a stream, chunk by chunk, with bounded memory.
    Streamed,
    /// Not at all: the plan is only built, never run (`EXPLAIN`), so it
    /// builds no index that waits for its first use.
    Never,
}

/// What the planner knows about named columns: which hold scalar values or
/// records, edge IDs, lists of nodes or edges, or group lists.
#[derive(Clone, Default)]
struct ColumnKinds {
    scalar: GrafeoSet<String>,
    edge: GrafeoSet<String>,
    entity_list: GrafeoMap<String, grafeo_core::execution::operators::EntityValue>,
    group_list: GrafeoSet<String>,
}

impl ColumnKinds {
    /// Keeps what is known of the names `keep` holds for.
    fn retain(&mut self, keep: impl Fn(&str) -> bool) {
        self.scalar.retain(|name| keep(name));
        self.edge.retain(|name| keep(name));
        self.entity_list.retain(|name, _| keep(name));
        self.group_list.retain(|name| keep(name));
    }

    /// Adds what `other` knows.
    fn add(&mut self, other: Self) {
        self.scalar.extend(other.scalar);
        self.edge.extend(other.edge);
        self.entity_list.extend(other.entity_list);
        self.group_list.extend(other.group_list);
    }
}

/// The outer row of a correlated subquery while that is planned.
#[derive(Clone)]
struct CorrelatedRow {
    /// The values of the columns the subquery imports.
    state: Arc<grafeo_core::execution::operators::ParameterState>,
    /// What these columns hold. A scan of them after a `WITH` of the
    /// subquery that leaves them out brings them, and this, back.
    kinds: ColumnKinds,
}

/// Which kind of store the database is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StoreKind {
    /// The built-in store, with its vector and text indexes.
    BuiltIn,
    /// A store of its own (`with_read_store` or `with_store`), which keeps
    /// only the indexes it reports: a text search without one is then the
    /// unsupported error, with no CREATE INDEX hint.
    External,
}

/// Converts a logical plan to a physical operator tree for LPG stores.
pub struct Planner {
    /// The graph store (read-only operations).
    pub(super) store: Arc<dyn GraphStore>,
    /// Writable graph store (None for read-only databases).
    pub(super) write_store: Option<Arc<dyn GraphBackend>>,
    /// Transaction manager for MVCC operations.
    pub(super) transaction_manager: Option<Arc<TransactionManager>>,
    /// Current transaction ID (if in a transaction).
    pub(super) transaction_id: Option<TransactionId>,
    /// Epoch to use for visibility checks.
    pub(super) viewing_epoch: EpochId,
    /// Counter for generating unique anonymous edge column names.
    pub(super) anon_edge_counter: std::cell::Cell<u32>,
    /// The names starting with [`ANONYMOUS_EDGE`] that the plan being planned
    /// binds, which an anonymous edge's column name skips (a user variable
    /// `_anon_edge_0` stays the user's).
    pub(super) taken_edge_names: std::cell::RefCell<GrafeoSet<String>>,
    /// The names the statement gives beside the columns of its `CALL`s without
    /// `YIELD`; `None` without such a call.
    pub(super) names_beside_calls: std::cell::RefCell<Option<HashSet<String>>>,
    /// The columns of the rows below a `WITH`, by its mark (see [`HIDDEN_COLUMN`]).
    pub(super) rows_below: std::cell::RefCell<HashMap<String, Vec<String>>>,
    /// The addresses of the operators that give the statement its result (see
    /// [`results_of`]). Empty for a body that passes its nodes on.
    results: std::cell::RefCell<Vec<usize>>,
    /// The names a `*` stands for that start with `_`: the statement's words
    /// (see [`LogicalPlan::written_names`]) and the columns of the procedures
    /// planned so far, which a call without `YIELD` binds unspelled.
    pub(super) written_names: std::cell::RefCell<std::collections::BTreeSet<String>>,
    /// Edge conditions a filter hands to the variable-length expand that
    /// binds their path, to check during its search (see
    /// `plan_filter_into_variable_length_expand`).
    pub(super) pending_edge_conditions: std::cell::RefCell<Vec<expand::PendingEdgeCondition>>,
    /// The routes `plan_filter` builds and the builds that decline, in the order they run (see
    /// [`FilterRoute::name`](filter::FilterRoute::name)), for a test to pin.
    #[cfg(test)]
    pub(crate) filter_routes_taken: std::cell::RefCell<Vec<String>>,
    /// Counter for the column names of subqueries planned per row.
    pub(super) subquery_counter: std::cell::Cell<u32>,
    /// Whether to use factorized execution for multi-hop queries.
    pub(super) factorized_execution: bool,
    /// The rules this planner applies (see [`PlannerRules`](crate::query::optimizer::PlannerRules)).
    rules: crate::query::optimizer::PlannerRules,
    /// What a filter knows of the target of an expand below it, by the
    /// variable the expand binds: set by the filter, taken by the expand.
    hop_targets: std::cell::RefCell<GrafeoMap<String, expand::HopTarget>>,
    /// Whether a plan without `ORDER BY` returns its rows in random order.
    shuffle_unordered: bool,
    /// Whether the rows are collected or streamed (a stream is shuffled per
    /// chunk), or the plan is not run at all.
    delivery: Delivery,
    /// Who it plans for: a session's plans run
    /// inside the statement's memory scope (see [`Self::in_session`]).
    #[cfg(any(lpg_language, rdf_language))]
    planned_for: super::PlannedFor,
    /// Whether a value of the query can hold a node or edge reference (an
    /// expression that reads a node or an edge as a value, a set operation
    /// whose branches differ in kind): a RETURN planned after that resolves
    /// them (see `ProjectOperator::resolving_references`), and only then.
    pub(super) references: std::cell::Cell<bool>,
    /// Variables that hold scalar values (from UNWIND/FOR), not node/edge IDs.
    /// Used by plan_return to assign `LogicalType::Any` instead of `Node`.
    pub(super) scalar_columns: std::cell::RefCell<GrafeoSet<String>>,
    /// Variables that hold edge IDs (from MATCH edge patterns).
    /// Used by plan_return to emit `EdgeResolve` instead of `NodeResolve`.
    pub(super) edge_columns: std::cell::RefCell<GrafeoSet<String>>,
    /// Columns that hold a list of node or edge ids (the variable of a
    /// variable-length edge pattern, a collected list) or a value with node
    /// or edge ids inside (a map or list literal, a path, see
    /// [`EntityValue::Nested`]), and WITH aliases of them. RETURN returns
    /// the nodes and edges in them as node and edge maps.
    pub(super) entity_list_columns:
        std::cell::RefCell<GrafeoMap<String, grafeo_core::execution::operators::EntityValue>>,
    /// Optional constraint validator for schema enforcement during mutations.
    pub(super) validator: Option<Arc<dyn ConstraintValidator>>,
    /// Catalog for user-defined procedure lookup.
    pub(super) catalog: Option<Arc<crate::catalog::Catalog>>,
    /// LPG store handle for procedures that need direct index access (vector
    /// and text search reach HNSW / BM25 indexes owned by the LPG store).
    pub(super) lpg_store: Option<Arc<grafeo_core::graph::rowgroup::RowGroupStore>>,
    /// Which kind of store the database is on.
    pub(super) store_kind: StoreKind,
    /// The database's named projections, so `CALL grafeo.<algorithm>({projection: ...})`
    /// can run on one.
    pub(super) projections: Option<crate::session::ProjectionRegistry>,
    /// The procedures registered on the database's configuration, which `CALL` calls by
    /// their whole name beside the built-in ones.
    pub(super) procedures: crate::procedures::RegisteredProcedures,
    /// The outer row of the correlated subquery being planned, which a
    /// `ParameterScan` in it reads (see [`Self::plan_for_a_row`]).
    correlated_row: std::cell::RefCell<Option<CorrelatedRow>>,
    /// The left inputs of the delim joins being planned, innermost last: a
    /// `DelimScan` reads the distinct values of the innermost (see
    /// `plan_subquery_side`), each with what its columns hold.
    delim_buffers: std::cell::RefCell<
        Vec<(
            Arc<grafeo_core::execution::operators::DelimBuffer>,
            ColumnKinds,
        )>,
    >,
    /// Variables from variable-length expand patterns (group-list variables).
    /// Used by the aggregate planner to detect horizontal aggregation (GE09).
    pub(super) group_list_variables: std::cell::RefCell<GrafeoSet<String>>,
    /// How the statement being planned writes, known while its root is
    /// planned (see [`value_join::StatementScope`]).
    pub(super) statement_writes: std::cell::Cell<Option<value_join::StatementWrites>>,
    /// Whether the operator being planned runs after a write of its
    /// statement that does not come to it through its input (the right side
    /// of a join whose left side writes, a subquery, see
    /// [`after_write::right_side_runs_after_a_write`] and
    /// [`after_write::subquery_runs_after_a_write`]): it reads the store as
    /// that write left it, not as it is while planning.
    pub(super) after_a_write: std::cell::Cell<bool>,
    /// Whether all the rows of what is being planned are read before its statement writes anything
    /// (see `plan_write_input`).
    before_the_writes: std::cell::Cell<bool>,
    /// Whether the optimizer found that no write of the plan needs its rows
    /// first (see [`LogicalPlan::no_rows_first`]).
    no_rows_first: std::cell::Cell<bool>,
    /// While the writes of a chain are planned below its top one, whether the
    /// lowest reads the rows whole for all of them (see `plan_write_input`).
    chain_rows_first: std::cell::Cell<Option<bool>>,
    /// When true, each physical operator is wrapped in `ProfiledOperator`.
    profiling: std::cell::Cell<bool>,
    /// Profile entries collected during planning (post-order).
    profile_entries: std::cell::RefCell<Vec<crate::query::profile::ProfileEntry>>,
    /// The index the operator planned now reads, until its profile entry takes
    /// it (see [`Self::note_index`]).
    #[cfg(feature = "testing-physical-shape")]
    index_read: std::cell::RefCell<Option<String>>,
    /// The store's edge type names, read once per plan when a pattern names
    /// a type (see [`stored_edge_types`](Self::stored_edge_types)).
    edge_type_names: std::cell::OnceCell<Vec<String>>,
    /// The types of the edges the plan creates, noted before any of it is
    /// planned: a body that runs once a row may read a type before it
    /// creates it.
    created_edge_types: std::cell::RefCell<Vec<String>>,
    /// Where the plan's writers write and record their writes: the active
    /// graph's store and the transaction's changes in it. `None` outside a
    /// transaction, where writers write through the write store; a plan in
    /// a transaction without one cannot write (see `graph_writer`).
    recording: Option<grafeo_core::execution::operators::Recording>,
    /// Counts the writes of the plan's writers.
    write_counter: Arc<grafeo_core::execution::operators::WriteCounter>,
    /// Counts the rows the plan's access operators read from storage.
    read_counter: Arc<grafeo_core::execution::operators::ReadCounter>,
    /// Session context for introspection functions (info, schema, current_schema, etc.).
    pub(super) session_context: grafeo_core::execution::operators::SessionContext,
    /// When true, expand operators use epoch-only visibility (no MVCC version
    /// chain walks).  Set when the plan contains no mutations, so PENDING
    /// writes are impossible to observe.
    pub(super) read_only: bool,
    /// LIMIT hint pushed down from `plan_limit` to leaf scan operators.
    ///
    /// Phase 4e: when `plan_limit`'s input is a Filter that plans to a
    /// `RangeScanOperator`, the inner operator gets `with_limit(n)` so
    /// its materialization step terminates after `n` matches. The outer
    /// `LimitOperator` still wraps the result for correctness.
    ///
    /// Save-and-restore pattern: callers set the hint via
    /// `Cell::replace`, recurse, then restore. This handles nested
    /// LIMITs (e.g. subqueries) without state leaking across scopes.
    pub(super) limit_hint: std::cell::Cell<Option<usize>>,
    /// The addresses of the expands of the plan being planned that run as a
    /// reachability search (see [`reachability`]), with their mode and the
    /// number of edge conditions they check, found when planning starts;
    /// `None` with the search turned off, which only tests do.
    reachability_expands:
        std::cell::RefCell<Option<Vec<(usize, (reachability::ReachabilityMode, usize))>>>,
    /// The paths of the plan being planned that only conditions on their edges read, with how
    /// many there are (see [`LogicalPlan::paths_of_conditions`]).
    paths_of_conditions: std::cell::RefCell<std::collections::HashMap<String, usize>>,
    /// The bytes one path search may hold: a variable-length expand from
    /// one input row, or a shortest-path search for one (see
    /// [`Self::with_path_search_budget`]).
    path_search_budget: usize,
    /// The path expansions the statement's path searches may still make,
    /// shared by all of them (see [`Self::with_path_expansion_limit`]).
    path_expansions: Arc<grafeo_core::execution::operators::PathExpansions>,
    /// The session's part of the planning of the statement being planned,
    /// so the body of a stored procedure it calls is planned as the same
    /// statement run directly (see `plan_user_procedure`); `None` for a
    /// planner built outside a session, which cannot call one.
    #[cfg(stored_procedures)]
    session_planning: Option<crate::session::SessionPlanning>,
}

impl Planner {
    /// Creates a planner without transaction context: its operators read
    /// as a committed reader at `viewing_epoch`.
    #[must_use]
    pub fn new(store: Arc<dyn GraphStore>, viewing_epoch: EpochId) -> Self {
        let epoch = viewing_epoch;
        Self {
            store,
            write_store: None,
            transaction_manager: None,
            transaction_id: None,
            viewing_epoch: epoch,
            anon_edge_counter: std::cell::Cell::new(0),
            taken_edge_names: std::cell::RefCell::new(GrafeoSet::default()),
            names_beside_calls: std::cell::RefCell::default(),
            rows_below: std::cell::RefCell::default(),
            results: std::cell::RefCell::new(Vec::new()),
            written_names: std::cell::RefCell::default(),
            pending_edge_conditions: std::cell::RefCell::new(Vec::new()),
            #[cfg(test)]
            filter_routes_taken: std::cell::RefCell::new(Vec::new()),
            subquery_counter: std::cell::Cell::new(0),
            factorized_execution: true,
            rules: crate::query::optimizer::PlannerRules::all(),
            hop_targets: std::cell::RefCell::new(GrafeoMap::default()),
            shuffle_unordered: false,
            delivery: Delivery::Collected,
            #[cfg(any(lpg_language, rdf_language))]
            planned_for: super::PlannedFor::Standalone,
            references: std::cell::Cell::new(false),
            scalar_columns: std::cell::RefCell::new(GrafeoSet::default()),
            edge_columns: std::cell::RefCell::new(GrafeoSet::default()),
            entity_list_columns: std::cell::RefCell::new(GrafeoMap::default()),
            validator: None,
            catalog: None,
            lpg_store: None,
            store_kind: StoreKind::BuiltIn,
            projections: None,
            procedures: crate::procedures::RegisteredProcedures::default(),
            correlated_row: std::cell::RefCell::new(None),
            delim_buffers: std::cell::RefCell::new(Vec::new()),
            group_list_variables: std::cell::RefCell::new(GrafeoSet::default()),
            statement_writes: std::cell::Cell::new(None),
            after_a_write: std::cell::Cell::new(false),
            before_the_writes: std::cell::Cell::new(false),
            no_rows_first: std::cell::Cell::new(false),
            chain_rows_first: std::cell::Cell::new(None),
            profiling: std::cell::Cell::new(false),
            profile_entries: std::cell::RefCell::new(Vec::new()),
            #[cfg(feature = "testing-physical-shape")]
            index_read: std::cell::RefCell::default(),
            edge_type_names: std::cell::OnceCell::new(),
            created_edge_types: std::cell::RefCell::default(),
            recording: None,
            write_counter: Arc::default(),
            read_counter: Arc::default(),
            session_context: grafeo_core::execution::operators::SessionContext::default(),
            read_only: false,
            limit_hint: std::cell::Cell::new(None),
            reachability_expands: std::cell::RefCell::new(Some(Vec::new())),
            paths_of_conditions: std::cell::RefCell::default(),
            path_search_budget: grafeo_core::execution::operators::DEFAULT_PATH_SEARCH_BUDGET,
            path_expansions: Arc::default(),
            #[cfg(stored_procedures)]
            session_planning: None,
        }
    }

    /// Writes the plan's writes through `recording`'s store and records
    /// them in the transaction's changes, with their claims: what a
    /// transaction's plan does.
    #[must_use]
    pub(crate) fn with_recording(
        mut self,
        recording: Option<grafeo_core::execution::operators::Recording>,
    ) -> Self {
        self.recording = recording;
        self
    }

    /// Whether the plan is only built, never run, as an `EXPLAIN`'s is.
    #[cfg(lpg_language)]
    #[must_use]
    pub(crate) fn with_plan_only(mut self, plan_only: bool) -> Self {
        if plan_only {
            self.delivery = Delivery::Never;
        }
        self
    }

    /// Creates a new planner with transaction context for MVCC-aware planning.
    #[must_use]
    pub fn with_context(
        store: Arc<dyn GraphStore>,
        write_store: Option<Arc<dyn GraphBackend>>,
        transaction_manager: Arc<TransactionManager>,
        transaction_id: Option<TransactionId>,
        viewing_epoch: EpochId,
    ) -> Self {
        Self {
            store,
            write_store,
            transaction_manager: Some(transaction_manager),
            transaction_id,
            viewing_epoch,
            anon_edge_counter: std::cell::Cell::new(0),
            taken_edge_names: std::cell::RefCell::new(GrafeoSet::default()),
            names_beside_calls: std::cell::RefCell::default(),
            rows_below: std::cell::RefCell::default(),
            results: std::cell::RefCell::new(Vec::new()),
            written_names: std::cell::RefCell::default(),
            pending_edge_conditions: std::cell::RefCell::new(Vec::new()),
            #[cfg(test)]
            filter_routes_taken: std::cell::RefCell::new(Vec::new()),
            subquery_counter: std::cell::Cell::new(0),
            factorized_execution: true,
            rules: crate::query::optimizer::PlannerRules::all(),
            hop_targets: std::cell::RefCell::new(GrafeoMap::default()),
            shuffle_unordered: false,
            delivery: Delivery::Collected,
            #[cfg(any(lpg_language, rdf_language))]
            planned_for: super::PlannedFor::Standalone,
            references: std::cell::Cell::new(false),
            scalar_columns: std::cell::RefCell::new(GrafeoSet::default()),
            edge_columns: std::cell::RefCell::new(GrafeoSet::default()),
            entity_list_columns: std::cell::RefCell::new(GrafeoMap::default()),
            validator: None,
            catalog: None,
            lpg_store: None,
            store_kind: StoreKind::BuiltIn,
            projections: None,
            procedures: crate::procedures::RegisteredProcedures::default(),
            correlated_row: std::cell::RefCell::new(None),
            delim_buffers: std::cell::RefCell::new(Vec::new()),
            group_list_variables: std::cell::RefCell::new(GrafeoSet::default()),
            statement_writes: std::cell::Cell::new(None),
            after_a_write: std::cell::Cell::new(false),
            before_the_writes: std::cell::Cell::new(false),
            no_rows_first: std::cell::Cell::new(false),
            chain_rows_first: std::cell::Cell::new(None),
            profiling: std::cell::Cell::new(false),
            profile_entries: std::cell::RefCell::new(Vec::new()),
            #[cfg(feature = "testing-physical-shape")]
            index_read: std::cell::RefCell::default(),
            edge_type_names: std::cell::OnceCell::new(),
            created_edge_types: std::cell::RefCell::default(),
            recording: None,
            write_counter: Arc::default(),
            read_counter: Arc::default(),
            session_context: grafeo_core::execution::operators::SessionContext::default(),
            read_only: false,
            limit_hint: std::cell::Cell::new(None),
            reachability_expands: std::cell::RefCell::new(Some(Vec::new())),
            paths_of_conditions: std::cell::RefCell::default(),
            path_search_budget: grafeo_core::execution::operators::DEFAULT_PATH_SEARCH_BUDGET,
            path_expansions: Arc::default(),
            #[cfg(stored_procedures)]
            session_planning: None,
        }
    }

    /// Marks this planner as planning a read-only query (no mutations): its
    /// operators read as a committed reader, without the transaction's view.
    #[must_use]
    pub fn with_read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Sets the bytes one path search of the plan may hold: the paths a
    /// variable-length expand has found from one input row and not yet
    /// emitted or extended, and the paths a shortest-path search follows and
    /// keeps for one. A search that would hold more fails with an error
    /// that names the ways to need fewer paths. The default is
    /// [`DEFAULT_PATH_SEARCH_BUDGET`](grafeo_core::execution::operators::DEFAULT_PATH_SEARCH_BUDGET).
    #[must_use]
    pub fn with_path_search_budget(mut self, bytes: usize) -> Self {
        self.path_search_budget = bytes;
        self
    }

    /// Sets the path expansions the statement's variable-length and
    /// shortest-path searches may make together: each edge they read to
    /// extend a path, and each node and edge id they copy out of a path into
    /// a row. A search past it fails with `GRAFEO-Q009`. The default is
    /// [`DEFAULT_PATH_EXPANSION_LIMIT`](grafeo_core::execution::operators::DEFAULT_PATH_EXPANSION_LIMIT).
    #[must_use]
    pub fn with_path_expansion_limit(mut self, expansions: u64) -> Self {
        let limited = grafeo_core::execution::operators::PathExpansions::new(expansions);
        // The planner's own count, not shared yet while it is built: set in place
        match Arc::get_mut(&mut self.path_expansions) {
            Some(count) => *count = limited,
            None => self.path_expansions = Arc::new(limited),
        }
        self
    }

    /// Takes the expansions from `expansions` instead of a count of its own,
    /// so the path searches of a stored procedure's body count for the
    /// statement that calls it.
    #[must_use]
    pub fn with_path_expansions(
        mut self,
        expansions: Arc<grafeo_core::execution::operators::PathExpansions>,
    ) -> Self {
        self.path_expansions = expansions;
        self
    }

    /// The path expansions the statement's path searches may still make.
    #[must_use]
    pub fn path_expansions(&self) -> Arc<grafeo_core::execution::operators::PathExpansions> {
        Arc::clone(&self.path_expansions)
    }

    /// Returns the writable store, or `TransactionError::ReadOnly` if unavailable.
    fn write_store(&self) -> Result<Arc<dyn GraphBackend>> {
        self.write_store
            .as_ref()
            .map(Arc::clone)
            .ok_or(Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ))
    }

    /// A writer for this statement's mutations: the writable store with the
    /// transaction context, the transaction's recording and the constraint
    /// validator.
    ///
    /// # Errors
    ///
    /// Fails without a writable store, and without the transaction's
    /// recording (outside a transaction, or in one no longer open): a write
    /// there would be neither claimed nor recorded, so no commit could
    /// publish it and no rollback undo it.
    fn graph_writer(&self) -> Result<grafeo_core::execution::operators::GraphWriter> {
        let store = self.write_store()?;
        let Some(recording) = &self.recording else {
            let message = match self.transaction_id {
                Some(transaction) => format!(
                    "transaction {} is not open: it cannot write",
                    transaction.as_u64()
                ),
                None => "a write runs in a transaction, and this statement has none".to_string(),
            };
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(message),
            ));
        };
        let mut writer =
            grafeo_core::execution::operators::GraphWriter::new(store, recording.clone());
        if let Some(ref validator) = self.validator {
            writer = writer.with_validator(Arc::clone(validator));
        }
        Ok(writer.with_counter(Arc::clone(&self.write_counter)))
    }

    /// Counts the writes of the plan's writers: nodes and edges created and
    /// deleted, properties set, labels added and removed.
    #[must_use]
    pub fn write_counter(&self) -> Arc<grafeo_core::execution::operators::WriteCounter> {
        Arc::clone(&self.write_counter)
    }

    /// Counts the writes into `counter` instead of a counter of its own, so
    /// the writes of a stored procedure's body count for the statement that
    /// calls it.
    #[must_use]
    pub fn with_write_counter(
        mut self,
        counter: Arc<grafeo_core::execution::operators::WriteCounter>,
    ) -> Self {
        self.write_counter = counter;
        self
    }

    /// Counts the rows the plan's access operators read from storage,
    /// before any filter: the statement's `rows_scanned`.
    #[must_use]
    pub fn read_counter(&self) -> Arc<grafeo_core::execution::operators::ReadCounter> {
        Arc::clone(&self.read_counter)
    }

    /// Where the statement's warnings go: those the translation of a plan
    /// this planner plans found, and those its run raises, a stored
    /// procedure's body included. A planner given no statement's context
    /// (see [`with_session_context`](Self::with_session_context)) has none:
    /// it answers a new sink, which no result reads.
    #[must_use]
    pub fn warnings(&self) -> Arc<grafeo_common::utils::warning::WarningSink> {
        self.session_context.warnings.clone().unwrap_or_default()
    }

    /// Counts the reads into `counter` instead of a counter of its own, so
    /// the reads of a stored procedure's body count for the statement that
    /// calls it.
    #[must_use]
    pub fn with_read_counter(
        mut self,
        counter: Arc<grafeo_core::execution::operators::ReadCounter>,
    ) -> Self {
        self.read_counter = counter;
        self
    }

    /// Returns the viewing epoch for this planner.
    #[must_use]
    pub fn viewing_epoch(&self) -> EpochId {
        self.viewing_epoch
    }

    /// Returns the transaction ID for this planner, if any.
    #[must_use]
    pub fn transaction_id(&self) -> Option<TransactionId> {
        self.transaction_id
    }

    /// The view this planner's reads and operators read at: its
    /// transaction at its snapshot, or committed at its viewing epoch,
    /// as a read-only plan reads (it has no writes of its own to see).
    #[must_use]
    pub fn read_view(&self) -> ReadView {
        if self.read_only {
            ReadView::committed(self.viewing_epoch)
        } else {
            ReadView::new(self.viewing_epoch, self.transaction_id)
        }
    }

    /// The stored edge type names a pattern's `names` match: each name
    /// itself, and every type of the store, or of an edge the statement
    /// creates, that differs from it only in ASCII case (a pattern's
    /// types match regardless of case; the store matches the names it is
    /// given exactly). The store's types are read once per plan.
    ///
    /// # Errors
    ///
    /// The error of the store's read of its edge types.
    pub(crate) fn stored_edge_types(&self, names: &[String]) -> Result<Vec<String>> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let stored = match self.edge_type_names.get() {
            Some(stored) => stored,
            None => {
                let read = self.store.all_edge_types()?;
                self.edge_type_names.get_or_init(|| read)
            }
        };
        let mut resolved: Vec<String> = Vec::with_capacity(names.len());
        for name in names {
            for candidate in std::iter::once(name).chain(
                stored
                    .iter()
                    .chain(self.created_edge_types.borrow().iter())
                    .filter(|stored| *stored != name && stored.eq_ignore_ascii_case(name)),
            ) {
                if !resolved.contains(candidate) {
                    resolved.push(candidate.clone());
                }
            }
        }
        Ok(resolved)
    }

    /// Returns a reference to the transaction manager, if available.
    #[must_use]
    pub fn transaction_manager(&self) -> Option<&Arc<TransactionManager>> {
        self.transaction_manager.as_ref()
    }

    /// Enables or disables factorized execution for multi-hop queries.
    #[must_use]
    pub fn with_factorized_execution(mut self, enabled: bool) -> Self {
        self.factorized_execution = enabled;
        self
    }

    /// Applies only the rules that `rules` turns on.
    #[must_use]
    #[cfg(lpg_language)]
    pub(crate) fn with_rules(mut self, rules: crate::query::optimizer::PlannerRules) -> Self {
        self.rules = rules;
        self
    }

    /// Lets variable-length expands run as a reachability search where
    /// [`reachability`] allows it (the default); off, every walk is
    /// enumerated, which tests compare with.
    #[must_use]
    #[cfg(lpg_language)]
    pub(crate) fn with_reachability(mut self, enabled: bool) -> Self {
        self.reachability_expands = std::cell::RefCell::new(enabled.then(Vec::new));
        self
    }

    /// Returns the rows of plans without `ORDER BY` in random order (the
    /// `shuffle_unordered` test option).
    #[must_use]
    pub fn with_shuffle_unordered(mut self, shuffle: bool) -> Self {
        self.shuffle_unordered = shuffle;
        self
    }

    /// Marks the planner as a session's: every plan it makes must run inside
    /// the statement's memory scope
    /// ([`enter_operator_memory`](grafeo_core::execution::enter_operator_memory),
    /// which its materializing operators capture at construction), and a debug
    /// build fails a plan outside one instead of leaving its operators'
    /// memory uncounted.
    #[cfg(lpg_language)]
    #[must_use]
    pub(crate) fn in_session(self) -> Self {
        Self {
            #[cfg(any(lpg_language, rdf_language))]
            planned_for: super::PlannedFor::Session,
            ..self
        }
    }

    /// Checks, in a debug build, that a session's plan runs inside its
    /// statement's memory scope (see [`Self::in_session`]).
    pub(super) fn check_statement_scope(&self) {
        #[cfg(any(lpg_language, rdf_language))]
        debug_assert!(
            self.planned_for == super::PlannedFor::Standalone
                || grafeo_core::execution::in_operator_memory_scope(),
            "a session plans a statement outside its memory scope: enter the statement's \
             memory (StatementMemory::Unbudgeted where its operators never run)"
        );
    }

    /// Plans for a stream: with `shuffle_unordered`, the rows of each chunk
    /// are shuffled on their own instead of the whole result, which would
    /// have to be read before the first row.
    #[must_use]
    pub fn for_streaming(mut self) -> Self {
        self.delivery = Delivery::Streamed;
        self
    }

    /// The root operator, behind a shuffle when the option is on and the
    /// plan does not order its rows.
    pub(super) fn shuffled_root(
        &self,
        logical_plan: &LogicalPlan,
        operator: Box<dyn Operator>,
    ) -> Box<dyn Operator> {
        use grafeo_core::execution::operators::ShuffleOperator;
        if !self.shuffle_unordered || super::common::orders_rows(&logical_plan.root) {
            return operator;
        }
        Box::new(match self.delivery {
            Delivery::Streamed => ShuffleOperator::per_chunk(operator),
            Delivery::Collected | Delivery::Never => ShuffleOperator::new(operator),
        })
    }

    /// Sets the constraint validator for schema enforcement during mutations.
    #[must_use]
    pub fn with_validator(mut self, validator: Arc<dyn ConstraintValidator>) -> Self {
        self.validator = Some(validator);
        self
    }

    /// Sets the catalog for user-defined procedure lookup.
    #[must_use]
    pub fn with_catalog(mut self, catalog: Arc<crate::catalog::Catalog>) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Attaches an LPG store handle so `CALL grafeo.search.*` procedures can
    /// reach the vector and text indexes.
    #[must_use]
    pub fn with_lpg_store(
        mut self,
        lpg_store: Arc<grafeo_core::graph::rowgroup::RowGroupStore>,
    ) -> Self {
        self.lpg_store = Some(lpg_store);
        self
    }

    /// Marks the database as one on a store of its own (`with_store`).
    #[must_use]
    pub fn with_external_store(mut self) -> Self {
        self.store_kind = StoreKind::External;
        self
    }

    /// Attaches the database's projections, so `CALL grafeo.<algorithm>({projection: ...})`
    /// can run on one.
    #[must_use]
    pub fn with_projections(mut self, projections: crate::session::ProjectionRegistry) -> Self {
        self.projections = Some(projections);
        self
    }

    /// Attaches the procedures registered on the database's configuration, so `CALL`
    /// calls them.
    #[must_use]
    pub fn with_procedures(mut self, procedures: crate::procedures::RegisteredProcedures) -> Self {
        self.procedures = procedures;
        self
    }

    /// Plans the body of a stored procedure the statement calls with a
    /// planner built from `planning`, the session's, as the same statement
    /// run directly is planned.
    #[must_use]
    #[cfg(stored_procedures)]
    pub(crate) fn with_session_planning(
        mut self,
        planning: crate::session::SessionPlanning,
    ) -> Self {
        self.session_planning = Some(planning);
        self
    }

    /// Sets the session context for introspection functions.
    #[must_use]
    pub fn with_session_context(
        mut self,
        context: grafeo_core::execution::operators::SessionContext,
    ) -> Self {
        self.session_context = context;
        self
    }

    /// What the planner knows about named columns.
    fn column_kinds(&self) -> ColumnKinds {
        ColumnKinds {
            scalar: self.scalar_columns.borrow().clone(),
            edge: self.edge_columns.borrow().clone(),
            entity_list: self.entity_list_columns.borrow().clone(),
            group_list: self.group_list_variables.borrow().clone(),
        }
    }

    /// What the named column holds when it holds nodes or edges, classified
    /// the way RETURN classifies it: a node or edge list as registered, nothing
    /// for a scalar, a path detail or a group list, an edge for an edge column
    /// and otherwise a node.
    pub(super) fn column_entity(&self, name: &str) -> Option<EntityValue> {
        if let Some(kind) = self.entity_list_columns.borrow().get(name).cloned() {
            return Some(kind);
        }
        if name.starts_with("_path_")
            || self.scalar_columns.borrow().contains(name)
            || self.group_list_variables.borrow().contains(name)
        {
            return None;
        }
        Some(if self.edge_columns.borrow().contains(name) {
            EntityValue::Edge
        } else {
            EntityValue::Node
        })
    }

    /// Records that the named column holds `kind`: a node (the default), an
    /// edge, a node or edge list, a value with nodes or edges inside, or a
    /// scalar value (`None`).
    pub(super) fn set_column_entity(&self, name: &str, kind: Option<EntityValue>) {
        // A remove hashes even on an empty set, and most of these are empty.
        fn forget(set: &mut GrafeoSet<String>, name: &str) {
            if !set.is_empty() {
                set.remove(name);
            }
        }
        forget(&mut self.scalar_columns.borrow_mut(), name);
        forget(&mut self.edge_columns.borrow_mut(), name);
        forget(&mut self.group_list_variables.borrow_mut(), name);
        let mut entity_lists = self.entity_list_columns.borrow_mut();
        if !entity_lists.is_empty() {
            entity_lists.remove(name);
        }
        match kind {
            Some(EntityValue::Node) => {}
            Some(EntityValue::Edge) => {
                self.edge_columns.borrow_mut().insert(name.to_string());
            }
            Some(nested) => {
                entity_lists.insert(name.to_string(), nested);
            }
            None => {
                self.scalar_columns.borrow_mut().insert(name.to_string());
            }
        }
    }

    /// Replaces what the planner knows about named columns.
    fn set_column_kinds(&self, kinds: ColumnKinds) {
        *self.scalar_columns.borrow_mut() = kinds.scalar;
        *self.edge_columns.borrow_mut() = kinds.edge;
        *self.entity_list_columns.borrow_mut() = kinds.entity_list;
        *self.group_list_variables.borrow_mut() = kinds.group_list;
    }

    /// Ends the scope of every variable that is none of the `columns` an
    /// operator passes on: a name used again later is a new variable, of
    /// which nothing is known (so a pattern's node, see
    /// [`Self::column_entity`]).
    #[inline(never)]
    fn keep_kinds_of(&self, columns: &[String]) {
        // Searched, not hashed: a set would be an allocation for every plan.
        let kept = |name: &String| columns.contains(name);
        self.scalar_columns.borrow_mut().retain(kept);
        self.edge_columns.borrow_mut().retain(kept);
        self.entity_list_columns
            .borrow_mut()
            .retain(|name, _| kept(name));
        self.group_list_variables.borrow_mut().retain(kept);
    }

    /// Records that each of `columns` holds what `kinds` says of it.
    fn set_kinds_of(&self, columns: &[String], mut kinds: ColumnKinds) {
        let named = |name: &str| columns.iter().any(|column| column == name);
        kinds.retain(named);
        let mut known = self.column_kinds();
        known.retain(|name| !named(name));
        known.add(kinds);
        self.set_column_kinds(known);
    }

    /// Plans a subquery or a side of a join whose columns the rows do not
    /// get (EXISTS, COUNT): what the planner knows of the names is as it was
    /// before.
    pub(super) fn plan_aside<T>(&self, plan: impl FnOnce() -> Result<T>) -> Result<T> {
        let before = self.column_kinds();
        let planned = plan();
        self.set_column_kinds(before);
        planned
    }

    /// Plans a subquery or the right side of a join whose columns the rows
    /// with the columns `outer` get too: a name of theirs keeps its kind, and
    /// of the others only the returned columns' are known.
    pub(super) fn plan_beside(
        &self,
        outer: &[String],
        plan: impl FnOnce() -> Result<(Box<dyn Operator>, Vec<String>)>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let ((operator, columns), kinds) =
            self.plan_aside(|| Ok((plan()?, self.column_kinds())))?;
        let added: Vec<String> = columns
            .iter()
            .filter(|column| !outer.contains(column))
            .cloned()
            .collect();
        self.set_kinds_of(&added, kinds);
        Ok((operator, columns))
    }

    /// Plans `inner`, a subquery that runs once per row with the parameters
    /// `state` (or once, without any): it knows the kinds of the row's
    /// columns it imports, and no other name of the row. The state and what
    /// the planner knows of an enclosing subquery come back afterwards.
    pub(super) fn plan_for_a_row(
        &self,
        state: Option<&Arc<grafeo_core::execution::operators::ParameterState>>,
        after_a_write: bool,
        inner: &LogicalOperator,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let mut kinds = self.column_kinds();
        kinds.retain(|name| state.is_some_and(|state| state.columns.iter().any(|c| c == name)));
        self.set_column_kinds(kinds.clone());
        let previous = state.map(|state| {
            self.correlated_row.replace(Some(CorrelatedRow {
                state: Arc::clone(state),
                kinds,
            }))
        });
        let planned = self.plan_after_a_write(after_a_write, inner);
        if let Some(previous) = previous {
            *self.correlated_row.borrow_mut() = previous;
        }
        planned
    }

    /// Plans the branches of a set operation (UNION, EXCEPT, INTERSECT,
    /// OTHERWISE), each from what the planner knew before the first: a branch
    /// is a query of its own, so what one binds or returns under a name says
    /// nothing about that name in the next (an edge `x` in one branch and a
    /// node `x` in the other, or a returned record and a bound ID). After the
    /// last branch the planner knows what any branch added, as the operators
    /// above the set operation read the columns of every branch. A column that
    /// holds one kind in one branch and another in the next (nodes, edges, a
    /// list, map or path of them, plain values) is a value of any kind to
    /// them, as the item of a list such as `[a, r, 1]` is.
    pub(super) fn plan_branches<'a>(
        &self,
        branches: impl IntoIterator<Item = &'a LogicalOperator>,
    ) -> Result<Vec<(Box<dyn Operator>, Vec<String>)>> {
        let before = self.column_kinds();
        let mut after = ColumnKinds::default();
        let mut planned = Vec::new();
        let mut held: Vec<Vec<Option<EntityValue>>> = Vec::new();
        for (index, branch) in branches.into_iter().enumerate() {
            if index > 0 {
                self.set_column_kinds(before.clone());
            }
            if (self.results.borrow()).contains(&std::ptr::from_ref(branch).addr()) {
                self.take_names_beside_calls(branch);
            }
            let (operator, columns) = self.with_records(branch, self.plan_operator(branch)?);
            held.push(
                columns
                    .iter()
                    .map(|name| self.column_entity(name))
                    .collect(),
            );
            planned.push((operator, columns));
            after.add(self.column_kinds());
        }
        self.set_column_kinds(after);

        let width = held.iter().map(Vec::len).max().unwrap_or(0);
        for column in 0..width {
            let kinds: Vec<_> = held
                .iter()
                .filter_map(|branch| branch.get(column))
                .collect();
            if kinds.iter().any(|&kind| kind != kinds[0]) {
                self.references.set(true);
                for (_, columns) in &planned {
                    if let Some(name) = columns.get(column) {
                        self.set_column_entity(name, None);
                    }
                }
            }
        }
        Ok(planned)
    }

    /// Generates an edge column name from an expand's edge variable (or an
    /// anonymous fallback) and registers it in `edge_columns` so downstream
    /// RETURN emits `EdgeResolve` instead of `NodeResolve`.
    ///
    /// Returns the column name for the caller to push into its output columns.
    pub(super) fn register_edge_column(&self, edge_variable: &Option<String>) -> String {
        let name = edge_variable.clone().unwrap_or_else(|| {
            let taken = self.taken_edge_names.borrow();
            loop {
                let count = self.anon_edge_counter.get();
                self.anon_edge_counter.set(count + 1);
                let name = format!("{ANONYMOUS_EDGE}{count}");
                if !taken.contains(&name) {
                    break name;
                }
            }
        });
        self.set_column_entity(&name, Some(EntityValue::Edge));
        name
    }

    /// Counts the expands of the chain at the top of `op` (see
    /// [`Self::collect_expand_chain`]).
    ///
    /// Returns the count and the operator below the chain (the base of the
    /// chain).
    fn count_expand_chain(op: &LogicalOperator) -> (usize, &LogicalOperator) {
        let chain = Self::collect_expand_chain(op);
        match chain.first() {
            Some(first) => (chain.len(), &first.input),
            None => (0, op),
        }
    }

    /// Collects the consecutive single-hop expands at the top of `op`, each
    /// going on from the target of the one below it: a factorized chain reads
    /// the source of each level from the target of the level before. The
    /// chain ends below an expand from another variable, such as a second
    /// expand from the target an expand started at (see the optimizer's
    /// `start_at_the_sought_end`).
    ///
    /// Returns expands in order from innermost (base) to outermost.
    fn collect_expand_chain(op: &LogicalOperator) -> Vec<&ExpandOp> {
        let mut chain: Vec<&ExpandOp> = Vec::new();
        let mut current = op;

        while let LogicalOperator::Expand(expand) = current {
            let is_single_hop =
                !expand.quantified && expand.min_hops == 1 && expand.max_hops == Some(1);
            let goes_on = chain
                .last()
                .is_none_or(|outer| outer.from_variable == expand.to_variable);
            if !is_single_hop || !goes_on {
                break;
            }
            chain.push(expand);
            current = &expand.input;
        }

        chain.reverse();
        chain
    }

    /// Records the names of `logical_plan` that the column names the planner
    /// makes up for anonymous edges skip, the ones a `*` stands for, and the
    /// types of the edges it creates.
    fn take_names(&self, logical_plan: &LogicalPlan) {
        *self.taken_edge_names.borrow_mut() = edge_names_of(&logical_plan.root);
        self.take_names_beside_calls(&logical_plan.root);
        note_created_types(&logical_plan.root, &self.created_edge_types);
        self.written_names
            .borrow_mut()
            .clone_from(&logical_plan.written_names);
    }

    /// Records the names `plan`, a statement or a branch of one, gives beside
    /// the columns of its `CALL`s without `YIELD`.
    fn take_names_beside_calls(&self, plan: &LogicalOperator) {
        *self.names_beside_calls.borrow_mut() = without_call_columns(plan).map(|plan| {
            let mut names = HashSet::new();
            subquery::names_given(&plan, &mut names);
            names
        });
    }

    /// The columns of `CALL`s without `YIELD` in the row around a body, if `items` has the mark for
    /// all of them, but for each `n` with its mark: the body gave that name a value itself.
    pub(super) fn call_columns_around(&self, items: &[String]) -> Vec<String> {
        let marked = |name: &str| items.contains(&format!("{HIDDEN_COLUMN}{name}"));
        let row = self.correlated_row.borrow();
        let given = self.names_beside_calls.borrow();
        let columns = (row.iter().filter(|_| marked("\u{2}"))).flat_map(|row| &row.state.columns);
        let of_a_call = |column: &&String| {
            let name = column.strip_prefix(HIDDEN_COLUMN);
            (name.is_some() || !given.iter().any(|names| names.contains(*column)))
                && !marked(&format!("\u{1}{}", name.unwrap_or(column.as_str())))
        };
        columns.filter(of_a_call).cloned().collect()
    }

    /// Records which operators of `logical_plan` give the statement its result.
    fn take_results(&self, logical_plan: &LogicalPlan) {
        *self.results.borrow_mut() = results_of(&logical_plan.root)
            .into_iter()
            .map(|op| std::ptr::from_ref(op).addr())
            .collect();
    }

    /// Plans a logical plan into a physical operator.
    ///
    /// # Errors
    ///
    /// Returns an error if the logical plan contains unsupported operators
    /// or invalid expressions.
    pub fn plan(&self, logical_plan: &LogicalPlan) -> Result<PhysicalPlan> {
        self.take_results(logical_plan);
        let PhysicalPlan { operator, columns } = self.plan_columns(logical_plan)?;
        let (operator, columns) = self.with_records(&logical_plan.root, (operator, columns));
        Ok(PhysicalPlan { operator, columns })
    }

    /// [`plan`](Self::plan) of a statement or a stored procedure's body whose
    /// columns pass its nodes and edges on, as references.
    pub(crate) fn plan_columns(&self, logical_plan: &LogicalPlan) -> Result<PhysicalPlan> {
        let _span = grafeo_debug_span!("grafeo::query::plan");
        grafeo_common::work::count(grafeo_common::work::Work::PlanBuilt, 1);
        self.check_statement_scope();
        let warnings = self.warnings();
        warnings.raise_all(logical_plan.warnings);
        let _warnings = grafeo_core::execution::warnings::enter(warnings);
        self.take_names(logical_plan);
        self.no_rows_first.set(logical_plan.no_rows_first);
        (self.paths_of_conditions).replace(logical_plan.paths_of_conditions.clone());
        self.find_reachability_expands(&logical_plan.root);
        let (operator, columns) = self.plan_operator(&logical_plan.root)?;
        let operator = self.shuffled_root(logical_plan, operator);
        Ok(PhysicalPlan { operator, columns })
    }

    /// Plans a logical plan with profiling: each physical operator is wrapped
    /// in [`ProfiledOperator`](grafeo_core::execution::ProfiledOperator) to
    /// collect row counts and timing. Returns the physical plan together with
    /// the collected [`ProfileEntry`](crate::query::profile::ProfileEntry)
    /// items in post-order (children before parents).
    ///
    /// # Errors
    ///
    /// Returns an error if the logical plan contains unsupported operators
    /// or invalid expressions.
    pub fn plan_profiled(
        &self,
        logical_plan: &LogicalPlan,
    ) -> Result<(PhysicalPlan, Vec<crate::query::profile::ProfileEntry>)> {
        grafeo_common::work::count(grafeo_common::work::Work::PlanBuilt, 1);
        self.profiling.set(true);
        self.profile_entries.borrow_mut().clear();
        #[cfg(feature = "testing-physical-shape")]
        self.index_read.take();
        self.check_statement_scope();
        let warnings = self.warnings();
        warnings.raise_all(logical_plan.warnings);
        let _warnings = grafeo_core::execution::warnings::enter(warnings);
        self.take_names(logical_plan);
        self.take_results(logical_plan);
        self.no_rows_first.set(logical_plan.no_rows_first);
        (self.paths_of_conditions).replace(logical_plan.paths_of_conditions.clone());
        self.find_reachability_expands(&logical_plan.root);

        let result = self.plan_operator(&logical_plan.root);

        self.profiling.set(false);
        let (operator, columns) = result?;
        let entries = self.profile_entries.borrow_mut().drain(..).collect();

        let (operator, columns) = self.with_records(&logical_plan.root, (operator, columns));
        Ok((PhysicalPlan { operator, columns }, entries))
    }

    /// `planned`, the plan of `op`, with records for the nodes and edges a stored
    /// procedure passes on where `op` gives a statement its result (see
    /// [`results_of`]) and no RETURN makes them: `CALL mine()`, or a `YIELD`
    /// that ends the statement.
    fn with_records(
        &self,
        op: &LogicalOperator,
        planned: (Box<dyn Operator>, Vec<String>),
    ) -> (Box<dyn Operator>, Vec<String>) {
        fn ends_in_a_call(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::CallProcedure(_) => true,
                LogicalOperator::Return(_) => false,
                op => op.children().into_iter().any(ends_in_a_call),
            }
        }
        let address = std::ptr::from_ref(op).addr();
        let hidden = |column: &String| column.starts_with(HIDDEN_COLUMN);
        if !(self.references.get() || planned.1.iter().any(hidden))
            || !self.results.borrow().contains(&address)
            || !ends_in_a_call(op)
        {
            return planned;
        }
        let (operator, columns) = planned;
        let (kept, columns): (Vec<usize>, Vec<String>) = (columns.iter().enumerate())
            .filter_map(|(index, column)| Some((index, shown_name(column, &columns)?.to_string())))
            .unzip();
        for column in &columns {
            self.set_column_entity(column, None);
        }
        let operator = ProjectOperator::with_store(
            operator,
            kept.into_iter().map(ProjectExpr::Column).collect(),
            vec![LogicalType::Any; columns.len()],
            Arc::clone(&self.store) as Arc<dyn GraphStore>,
            self.read_view(),
        )
        .resolving_references();
        (Box::new(operator), columns)
    }

    /// `value` as its record when it is a node or an edge itself.
    #[cfg(stored_procedures)]
    pub(crate) fn record_of(
        &self,
        value: Value,
    ) -> std::result::Result<Value, grafeo_core::execution::operators::OperatorError> {
        grafeo_core::execution::operators::record_of(self.store.as_ref(), self.read_view(), value)
    }

    /// Finds the variable-length expands of `root` that run as a
    /// reachability search, for [`Self::reachability_of`].
    fn find_reachability_expands(&self, root: &LogicalOperator) {
        if let Some(found) = self.reachability_expands.borrow_mut().as_mut() {
            *found = reachability::reachability_expands(root, self.equal_across_kinds())
                .into_iter()
                .map(|found| {
                    let address = std::ptr::from_ref(found.expand).addr();
                    (address, (found.mode, found.conditions))
                })
                .collect();
        }
    }

    /// How `expand` runs as a reachability search, if it does, and how many
    /// edge conditions it checks then. A copy of the
    /// plan made while planning has other addresses, so its expands enumerate
    /// their walks: slower, never wrong.
    fn reachability_of(
        &self,
        expand: &ExpandOp,
    ) -> Option<(reachability::ReachabilityMode, usize)> {
        let address = std::ptr::from_ref(expand).addr();
        self.reachability_expands
            .borrow()
            .as_ref()?
            .iter()
            .find(|(found, _)| *found == address)
            .map(|(_, search)| *search)
    }

    /// Runs `plan` with profiling off. A subquery inside an expression
    /// (`EXISTS`, `COUNT`, `VALUE`) has no node of its own in the logical
    /// tree PROFILE walks: PROFILE shows it in the predicate of the operator
    /// that holds it, as EXPLAIN does, and its rows and time count in that
    /// operator's. Recording its entries would shift every later one onto
    /// the wrong operator.
    pub(super) fn without_profiling<T>(&self, plan: impl FnOnce() -> Result<T>) -> Result<T> {
        let profiling = self.profiling.replace(false);
        let planned = plan();
        self.profiling.set(profiling);
        planned
    }

    /// Names the index on `property` of `labels` (none: of every label) that
    /// the operator planned now reads: its profile entry, the next one kept,
    /// carries the name into the plan's shape
    /// ([`physical_shape`](crate::query::physical_shape)). Nothing in a build
    /// without shapes.
    #[cfg_attr(
        not(feature = "testing-physical-shape"),
        allow(clippy::unused_self, unused_variables)
    )]
    pub(super) fn note_index<L: AsRef<str>>(&self, labels: &[L], property: &str) {
        #[cfg(feature = "testing-physical-shape")]
        if self.profiling.get() {
            let labels: Vec<&str> = labels.iter().map(AsRef::as_ref).collect();
            let name = if labels.is_empty() {
                property.to_string()
            } else {
                format!("{}:{property}", labels.join("|"))
            };
            self.index_read.replace(Some(name));
        }
    }

    /// Adds a profile entry that keeps its line, with the index noted for it.
    pub(super) fn push_kept_entry(&self, entry: crate::query::profile::ProfileEntry) {
        #[cfg(feature = "testing-physical-shape")]
        let entry = crate::query::profile::ProfileEntry {
            index: self.index_read.take(),
            ..entry
        };
        self.profile_entries.borrow_mut().push(entry);
    }

    /// If profiling is enabled, a planned result as [`Self::profiled`].
    fn maybe_profile(
        &self,
        result: Result<(Box<dyn Operator>, Vec<String>)>,
        op: &LogicalOperator,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        if self.profiling.get() {
            let (physical, columns) = result?;
            let mut label = op.display_label();
            if let LogicalOperator::Expand(expand) = op
                && let Some((mode, _)) = self.reachability_of(expand)
            {
                label.push(' ');
                label.push_str(mode.marker());
            }
            Ok((self.profiled(physical, label), columns))
        } else {
            result
        }
    }

    /// `physical` in a `ProfiledOperator`, with its
    /// [`ProfileEntry`](crate::query::profile::ProfileEntry) recorded.
    fn profiled(&self, physical: Box<dyn Operator>, label: String) -> Box<dyn Operator> {
        let (entry, stats) =
            crate::query::profile::ProfileEntry::new(physical.profile_name(), label);
        self.push_kept_entry(entry);
        Box::new(grafeo_core::execution::ProfiledOperator::new(
            physical, stats,
        ))
    }

    /// Plans the input of an operator that can start a query. `Empty`, the
    /// one empty row a query starts from (`RETURN 1`, a first `WITH`, `UNWIND`,
    /// `OPTIONAL MATCH` or `CALL`, a filter moved down to it), is a single row
    /// without columns; any other input is planned as usual. `plan_operator`
    /// refuses `Empty`, so the row is profiled here: PROFILE walks the logical
    /// tree, `Empty` included, and needs an entry for each of its operators.
    fn plan_input(&self, input: &LogicalOperator) -> Result<(Box<dyn Operator>, Vec<String>)> {
        if !matches!(input, LogicalOperator::Empty) {
            return self.plan_operator(input);
        }
        let row: Box<dyn Operator> =
            Box::new(grafeo_core::execution::operators::single_row::SingleRowOperator::new());
        self.maybe_profile(Ok((row, Vec::new())), input)
    }

    /// Plans a single logical operator.
    fn plan_operator(&self, op: &LogicalOperator) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let _statement = value_join::StatementScope::enter(&self.statement_writes, op);
        // A chain of filters over a node scan reads the labels with the
        // fewest nodes (see `scan.rs`); PROFILE then shows the plan that runs.
        // Boxed: this frame is on the stack once per level of the plan (see
        // `crate::query::limits`), an operator in it would make it larger.
        let reordered = match op {
            LogicalOperator::Filter(filter) => self
                .scan_fewest_nodes(filter)
                .map(|filter| Box::new(LogicalOperator::Filter(filter))),
            _ => None,
        };
        let op = reordered.as_deref().unwrap_or(op);
        let result = match op {
            LogicalOperator::NodeScan(scan) => self.plan_node_scan(scan),
            // A chain of expands streams, one hop after another, so a LIMIT
            // or a filter above it stops early and holds one chunk; only a
            // bare count over a chain is factorized (see `plan_aggregate`),
            // which flattens nothing.
            LogicalOperator::Expand(expand) => self.plan_expand(expand),
            LogicalOperator::Return(ret) => self.plan_return(ret),
            LogicalOperator::Filter(filter) => {
                let (operator, row) = self.plan_filter(filter)?;
                self.check_filter_names(filter, &row)?;
                Ok((operator, row))
            }
            LogicalOperator::Project(project) => self.plan_project(project),
            LogicalOperator::Limit(limit) => self.plan_limit(limit),
            LogicalOperator::Skip(skip) => self.plan_skip(skip),
            LogicalOperator::Sort(sort) => self.plan_sort(sort, None),
            LogicalOperator::Aggregate(agg) => self.plan_aggregate(agg),
            LogicalOperator::Join(join) => self.plan_join(join),
            LogicalOperator::Union(union) => self.plan_union(union),
            LogicalOperator::Except(except) => self.plan_except(except),
            LogicalOperator::Intersect(intersect) => self.plan_intersect(intersect),
            LogicalOperator::Otherwise(otherwise) => self.plan_otherwise(otherwise),
            LogicalOperator::Apply(apply) => self.plan_apply(apply),
            LogicalOperator::Distinct(distinct) => self.plan_distinct(distinct),
            LogicalOperator::Eager(eager) => self.plan_eager(eager),
            LogicalOperator::CreateNode(create) => self.plan_create_node(create),
            LogicalOperator::CreateEdge(create) => self.plan_create_edge(create),
            LogicalOperator::Create(create) => self.plan_create(create),
            LogicalOperator::Delete(delete) => self.plan_delete(delete),
            LogicalOperator::LeftJoin(left_join) => self.plan_left_join(left_join),
            LogicalOperator::AntiJoin(anti_join) => self.plan_anti_join(anti_join),
            LogicalOperator::SubqueryJoin(join) => self.plan_subquery_join(join),
            LogicalOperator::Unwind(unwind) => self.plan_unwind(unwind),
            LogicalOperator::Merge(merge) => self.plan_merge(merge),
            LogicalOperator::MergeRelationship(merge_rel) => {
                self.plan_merge_relationship(merge_rel)
            }
            LogicalOperator::AddLabel(add_label) => self.plan_add_label(add_label),
            LogicalOperator::RemoveLabel(remove_label) => self.plan_remove_label(remove_label),
            LogicalOperator::SetProperty(set_prop) => self.plan_set_property(set_prop),
            LogicalOperator::ShortestPath(sp) => self.plan_shortest_path(sp),
            LogicalOperator::MapCollect(mc) => self.plan_map_collect(mc),
            LogicalOperator::CallProcedure(call) => {
                let (operator, mut columns) = self.plan_aside(|| self.plan_call_procedure(call))?;
                self.written_names
                    .borrow_mut()
                    .extend(columns.iter().cloned());
                let beside = self.names_beside_calls.borrow();
                let beside = beside.as_ref().filter(|_| call.yield_items.is_none());
                for column in &mut columns {
                    if beside.is_some_and(|names| names.contains(column)) {
                        column.insert_str(0, HIDDEN_COLUMN);
                    }
                    self.set_column_entity(column, None);
                }
                Ok((operator, columns))
            }
            LogicalOperator::ParameterScan(param_scan) => self.plan_parameter_scan(param_scan),
            LogicalOperator::DelimScan(scan) => self.plan_delim_scan(scan),
            LogicalOperator::MultiWayJoin(mwj) => self.plan_multi_way_join(mwj),
            LogicalOperator::HorizontalAggregate(ha) => self.plan_horizontal_aggregate(ha),
            LogicalOperator::LoadData(load) => self.plan_load_data(load),
            LogicalOperator::Empty => Err(Error::Internal("Empty plan".to_string())),
            #[cfg(feature = "vector-index")]
            LogicalOperator::VectorScan(scan) => self.plan_vector_scan(scan),
            #[cfg(not(feature = "vector-index"))]
            LogicalOperator::VectorScan(_) => Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(
                    "this build has no vector indexes (the `vector-index` feature)",
                ),
            )),
            LogicalOperator::VectorJoin(_) => Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(
                    "this build has no vector indexes (the `vector-index` feature)",
                ),
            )),
            #[cfg(feature = "text-index")]
            LogicalOperator::TextScan(scan) => self.plan_text_scan(scan),
            #[cfg(not(feature = "text-index"))]
            LogicalOperator::TextScan(_) => Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(
                    "this build has no text indexes (the `text-index` feature)",
                ),
            )),
            _ => Err(Error::Internal(format!(
                "Unsupported operator: {:?}",
                std::mem::discriminant(op)
            ))),
        };
        // These pass on other columns than their input's: the variables they
        // leave out are out of scope.
        if let (
            LogicalOperator::Project(_)
            | LogicalOperator::Return(_)
            | LogicalOperator::Aggregate(_)
            | LogicalOperator::MapCollect(_)
            | LogicalOperator::Sort(_)
            | LogicalOperator::Limit(_),
            Ok((_, columns)),
        ) = (op, &result)
        {
            self.keep_kinds_of(columns);
        }
        self.maybe_profile(result, op)
    }

    /// Plans a `LOAD DATA` source: a loaded row is a value (a map or a
    /// list), not a node.
    #[inline(never)]
    fn plan_load_data(
        &self,
        load: &crate::query::plan::LoadDataOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let operator: Box<dyn Operator> = Box::new(LoadDataOperator::new(
            load.path.clone(),
            load.format,
            load.with_headers,
            load.field_terminator,
            load.variable.clone(),
        ));
        self.set_column_entity(&load.variable, None);
        Ok((operator, vec![load.variable.clone()]))
    }

    /// Plans a horizontal aggregate operator (per-row aggregation over a list column).
    fn plan_horizontal_aggregate(
        &self,
        ha: &HorizontalAggregateOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (child_op, child_columns) = self.plan_operator(&ha.input)?;

        let list_col_idx = child_columns
            .iter()
            .position(|c| c == &ha.list_column)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "HorizontalAggregate list column '{}' not found in {:?}",
                    ha.list_column, child_columns
                ))
            })?;

        let entity_kind = match ha.entity_kind {
            LogicalEntityKind::Edge => EntityKind::Edge,
            LogicalEntityKind::Node => EntityKind::Node,
        };

        let function = self.aggregate_function(ha.function);
        let input_column_count = child_columns.len();

        let operator: Box<dyn Operator> = Box::new(
            HorizontalAggregateOperator::new(
                child_op,
                list_col_idx,
                entity_kind,
                function,
                ha.property.clone(),
                Arc::clone(&self.store) as Arc<dyn GraphStore>,
                input_column_count,
                self.read_view(),
            )
            .with_aggregate_options(
                ha.distinct,
                self.constant_percentile(ha.function, ha.percentile.as_ref())?,
                ha.separator.clone(),
            )
            .with_temporal(self.session_context.temporal_comparison),
        );

        let mut columns = child_columns;
        columns.push(ha.alias.clone());
        // Mark the result as a scalar column
        self.set_column_entity(&ha.alias, None);

        Ok((operator, columns))
    }

    /// Plans a `MapCollect` operator that collapses grouped rows into a single Map value.
    fn plan_map_collect(&self, mc: &MapCollectOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (child_op, child_columns) = self.plan_operator(&mc.input)?;
        let key_idx = child_columns
            .iter()
            .position(|c| c == &mc.key_var)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "MapCollect key '{}' not in columns {:?}",
                    mc.key_var, child_columns
                ))
            })?;
        let value_idx = child_columns
            .iter()
            .position(|c| c == &mc.value_var)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "MapCollect value '{}' not in columns {:?}",
                    mc.value_var, child_columns
                ))
            })?;
        let operator = Box::new(MapCollectOperator::new(child_op, key_idx, value_idx));
        // The map's lists hold the nodes or edges of their group (Gremlin's
        // `group()`), and its column says nothing of that: RETURN has to look.
        if self.column_entity(&mc.value_var).is_some() {
            self.references.set(true);
        }
        self.set_column_entity(&mc.alias, None);
        Ok((operator, vec![mc.alias.clone()]))
    }

    /// Plans a text search scan operator using BM25 inverted index.
    #[cfg(feature = "text-index")]
    fn plan_text_scan(&self, scan: &TextScanOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        use grafeo_core::execution::operators::TextScanOperator;

        let query_string = match &scan.query {
            LogicalExpression::Literal(Value::String(s)) => s.to_string(),
            LogicalExpression::Parameter(name) => {
                return Err(Error::Internal(format!(
                    "TextScan query parameter ${} not resolved",
                    name
                )));
            }
            _ => {
                return Err(grafeo_common::utils::error::Error::from(
                    grafeo_common::utils::error::QueryError::semantic(
                        "a text search query must be a string literal or a parameter",
                    ),
                ));
            }
        };

        let operator = if let Some(k) = scan.k {
            TextScanOperator::top_k(
                Arc::clone(&self.store),
                &scan.label,
                &scan.property,
                &query_string,
                k,
                self.read_view(),
            )
        } else if let Some(threshold) = scan.threshold {
            TextScanOperator::with_threshold(
                Arc::clone(&self.store),
                &scan.label,
                &scan.property,
                &query_string,
                threshold,
                self.read_view(),
            )
        } else {
            TextScanOperator::top_k(
                Arc::clone(&self.store),
                &scan.label,
                &scan.property,
                &query_string,
                100,
                self.read_view(),
            )
        };
        self.note_index(&[&scan.label], &scan.property);
        // The documents the query's view sees.
        let operator: Box<dyn Operator> = Box::new(operator.with_read_counter(self.read_counter()));

        let mut columns = vec![scan.variable.clone()];
        if let Some(ref score_col) = scan.score_column {
            columns.push(score_col.clone());
        }

        Ok((operator, columns))
    }

    /// Plans a VectorScan logical operator into a physical VectorScanOperator.
    #[cfg(feature = "vector-index")]
    pub(super) fn plan_vector_scan(
        &self,
        scan: &VectorScanOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        use grafeo_core::execution::operators::VectorScanOperator;
        use grafeo_core::index::vector::DistanceMetric;

        // Hybrid shape `VectorScan(input=graph_pattern)` is not supported by
        // the physical VectorScanOperator: it has no input slot and would
        // silently drop upstream bindings. Reject rather than plan it
        // incorrectly; callers should build a VectorJoin for this case.
        if scan.input.is_some() {
            return Err(Error::Internal(
                "VectorScan with an input subtree is not supported, use VectorJoin for hybrid graph+vector queries".to_string(),
            ));
        }

        let query_vec = self.resolve_vector_literal(&scan.query_vector)?;

        let requested_metric = scan.metric.map(|m| match m {
            VectorMetric::Cosine => DistanceMetric::Cosine,
            VectorMetric::Euclidean => DistanceMetric::Euclidean,
            VectorMetric::DotProduct => DistanceMetric::DotProduct,
            VectorMetric::Manhattan => DistanceMetric::Manhattan,
        });

        // Top-k mode uses HNSW when available; a threshold scan has no k, and
        // the operator bounds it by the label's node count when it first runs,
        // at its own view: planning reads nothing (`EXPLAIN` plans at any epoch).
        let k = scan.k;

        // A query vector the index cannot measure is an error that names the
        // index (#593), whichever metric the predicate asks for: a search of
        // the index, or a scan of its vectors, would find nothing (or measure
        // NaN), where the predicate evaluated per node gives NULL.
        let index = scan.label.as_ref().and_then(|label| {
            self.store
                .vector_index_config(label, &scan.property)
                .map(|config| (label, config))
        });
        match &index {
            Some((label, config)) => grafeo_core::index::vector::check_query_vector(
                &query_vec,
                config.dimensions,
                label,
                &scan.property,
            )?,
            None => grafeo_core::index::vector::check_query_values(&query_vec)?,
        }

        // Pick the metric we'll execute under. When the user asked for a
        // specific one, honor it. Otherwise inherit the index's metric (so a
        // cosine-built index drives cosine scoring) or default to Cosine for
        // the unindexed brute-force path.
        let index_metric = index.map(|(_, config)| config.metric);
        let metric = requested_metric
            .or(index_metric)
            .unwrap_or(DistanceMetric::Cosine);

        if index_metric == Some(metric) {
            self.note_index(scan.label.as_slice(), &scan.property);
        }
        // The store's vector_search routes HNSW when an index exists whose
        // metric matches `metric`, and brute-force scan otherwise. No handle
        // downcast; no Arc<dyn Any>.
        let mut operator = VectorScanOperator::new(
            Arc::clone(&self.store),
            scan.label.clone(),
            scan.property.clone(),
            query_vec,
            k,
            metric,
            self.read_view(),
        )
        .with_read_counter(self.read_counter());

        if let Some(sim) = scan.min_similarity {
            operator = operator.with_min_similarity(sim);
        }
        if let Some(dist) = scan.max_distance {
            operator = operator.with_max_distance(dist);
        }

        let mut columns = vec![scan.variable.clone()];
        // VectorScan always projects a score column keyed by the resolved
        // metric (after index-driven fallback) so downstream score reuse
        // matches the actual distance values written out.
        let metric_tag = match metric {
            DistanceMetric::Cosine => "cos",
            DistanceMetric::Euclidean => "euc",
            DistanceMetric::DotProduct => "dot",
            DistanceMetric::Manhattan => "man",
            // Future metrics (DistanceMetric is #[non_exhaustive]) fall back
            // to a generic tag so they still produce a stable column name.
            _ => "other",
        };
        columns.push(project::vector_score_column_name(
            metric_tag,
            &scan.property,
            &scan.variable,
            &scan.query_vector,
        ));

        Ok((Box::new(operator), columns))
    }

    /// Resolves a LogicalExpression to a Vec<f32> for vector operations.
    #[cfg(feature = "vector-index")]
    pub(super) fn resolve_vector_literal(&self, expr: &LogicalExpression) -> Result<Vec<f32>> {
        // f64→f32 precision loss throughout is intentional: vectors are stored and searched as f32.
        #[allow(clippy::cast_possible_truncation)]
        match expr {
            LogicalExpression::Literal(Value::Vector(v)) => Ok(v.to_vec()),
            LogicalExpression::Literal(Value::List(list)) => {
                let mut vec = Vec::with_capacity(list.len());
                for item in list.iter() {
                    vec.push(item.as_vector_component().ok_or_else(|| {
                        Error::Internal("Vector elements must be numeric".to_string())
                    })?);
                }
                Ok(vec)
            }
            // GQL/Cypher parser produces List([Literal(Float64), ...]) for inline vectors like
            // [0.9, 0.1, 0.0] — handle this form by recursively resolving each element.
            LogicalExpression::List(items) => {
                let mut vec = Vec::with_capacity(items.len());
                for item in items {
                    let component = match item {
                        LogicalExpression::Literal(value) => value.as_vector_component(),
                        _ => None,
                    };
                    vec.push(component.ok_or_else(|| {
                        Error::Internal("Vector elements must be numeric literals".to_string())
                    })?);
                }
                Ok(vec)
            }
            _ => Err(Error::Internal("Expected vector literal".to_string())),
        }
    }
}

/// An operator that yields a static set of rows (for `grafeo.procedures()` etc.).
struct StaticResultOperator {
    rows: Vec<Vec<Value>>,
    column_indices: Vec<usize>,
    row_index: usize,
    /// The most rows of a chunk it hands on.
    chunk_rows: usize,
}

impl StaticResultOperator {
    /// The columns `column_indices` of `rows`.
    fn new(rows: Vec<Vec<Value>>, column_indices: Vec<usize>) -> Self {
        Self {
            rows,
            column_indices,
            row_index: 0,
            chunk_rows: grafeo_common::testing::execution_chunk::chunk_rows(1024),
        }
    }
}

impl Operator for StaticResultOperator {
    fn next(&mut self) -> grafeo_core::execution::operators::OperatorResult {
        use grafeo_core::execution::DataChunk;

        if self.row_index >= self.rows.len() {
            return Ok(None);
        }

        let remaining = self.rows.len() - self.row_index;
        let chunk_rows = remaining.min(self.chunk_rows);
        let col_count = self.column_indices.len();

        let col_types: Vec<LogicalType> = vec![LogicalType::Any; col_count];
        let mut chunk = DataChunk::with_capacity(&col_types, chunk_rows);

        for row_offset in 0..chunk_rows {
            let row = &self.rows[self.row_index + row_offset];
            for (col_idx, &src_idx) in self.column_indices.iter().enumerate() {
                let value = row.get(src_idx).cloned().unwrap_or(Value::Null);
                if let Some(col) = chunk.column_mut(col_idx) {
                    col.push_value(value);
                }
            }
        }
        chunk.set_count(chunk_rows);

        self.row_index += chunk_rows;
        Ok(Some(chunk))
    }

    fn reset(&mut self) {
        self.row_index = 0;
    }

    fn name(&self) -> &'static str {
        "StaticResult"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::plan::{
        AggregateExpr as LogicalAggregateExpr, CreateEdgeOp, CreateNodeOp, DeleteOp,
        DistinctOp as LogicalDistinctOp, ExpandOp, FilterOp, JoinCondition, JoinOp,
        LimitOp as LogicalLimitOp, NodeScanOp, PathMode, ReturnItem, ReturnOp,
        SkipOp as LogicalSkipOp, SortKey, SortOp,
    };
    use grafeo_common::types::Value;
    use grafeo_core::execution::operators::AggregateFunction as PhysicalAggregateFunction;
    use grafeo_core::graph::rowgroup::RowGroupStore;

    fn create_test_store() -> Arc<RowGroupStore> {
        let store = Arc::new(RowGroupStore::new());
        store.create_node(&["Person"]);
        store.create_node(&["Person"]);
        store.create_node(&["Company"]);
        store
    }

    // ==================== Simple Scan Tests ====================

    #[test]
    fn test_plan_simple_scan() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n:Person) RETURN n
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: Some("Person".to_string()),
                input: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_scan_without_label() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN n
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_return_with_alias() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n:Person) RETURN n AS person
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: Some("person".to_string()),
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: Some("Person".to_string()),
                input: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["person"]);
    }

    #[test]
    fn test_plan_return_property() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n:Person) RETURN n.name
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Property {
                    variable: "n".to_string(),
                    property: "name".to_string(),
                },
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: Some("Person".to_string()),
                input: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n.name"]);
    }

    #[test]
    fn test_plan_return_literal() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN 42 AS answer
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Literal(Value::Int64(42)),
                alias: Some("answer".to_string()),
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["answer"]);
    }

    // ==================== Filter Tests ====================

    #[test]
    fn test_plan_filter_equality() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n:Person) WHERE n.age = 30 RETURN n
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "age".to_string(),
                    }),
                    op: BinaryOp::Eq,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: Some("Person".to_string()),
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_filter_compound_and() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // WHERE n.age > 20 AND n.age < 40
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Binary {
                        left: Box::new(LogicalExpression::Property {
                            variable: "n".to_string(),
                            property: "age".to_string(),
                        }),
                        op: BinaryOp::Gt,
                        right: Box::new(LogicalExpression::Literal(Value::Int64(20))),
                    }),
                    op: BinaryOp::And,
                    right: Box::new(LogicalExpression::Binary {
                        left: Box::new(LogicalExpression::Property {
                            variable: "n".to_string(),
                            property: "age".to_string(),
                        }),
                        op: BinaryOp::Lt,
                        right: Box::new(LogicalExpression::Literal(Value::Int64(40))),
                    }),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_filter_unary_not() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // WHERE NOT n.active
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Unary {
                    op: UnaryOp::Not,
                    operand: Box::new(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "active".to_string(),
                    }),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_filter_is_null() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // WHERE n.email IS NULL
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Unary {
                    op: UnaryOp::IsNull,
                    operand: Box::new(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "email".to_string(),
                    }),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_filter_function_call() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // WHERE size(n.friends) > 0
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::FunctionCall {
                        callee: crate::query::plan::Callee::named("size"),
                        name: "size".to_string(),
                        args: vec![LogicalExpression::Property {
                            variable: "n".to_string(),
                            property: "friends".to_string(),
                        }],
                        distinct: false,
                    }),
                    op: BinaryOp::Gt,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(0))),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    // ==================== Expand Tests ====================

    #[test]
    fn test_plan_expand_outgoing() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (a:Person)-[:KNOWS]->(b) RETURN a, b
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: None,
                direction: ExpandDirection::Outgoing,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(1),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: Some("Person".to_string()),
                    input: None,
                })),
                path_alias: None,
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        // The return should have columns [a, b]
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_expand_with_edge_variable() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (a)-[r:KNOWS]->(b) RETURN a, r, b
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("r".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: Some("r".to_string()),
                direction: ExpandDirection::Outgoing,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(1),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: None,
                    input: None,
                })),
                path_alias: None,
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"r".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    // ==================== Limit/Skip/Sort Tests ====================

    #[test]
    fn test_plan_limit() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN n LIMIT 10
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Limit(LogicalLimitOp {
                count: 10.into(),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_skip() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN n SKIP 5
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Skip(LogicalSkipOp {
                count: 5.into(),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    // ==================== Phase 4e: LIMIT pushdown ====================

    #[test]
    fn test_limit_pushdown_into_range_scan_sets_inner_limit() {
        use grafeo_core::execution::operators::{LimitOperator, RangeScanOperator};
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // LIMIT 5 over WHERE n.age > 30 over MATCH (n:Person)
        let logical = LogicalPlan::new(LogicalOperator::Limit(LogicalLimitOp {
            count: 5.into(),
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "age".to_string(),
                    }),
                    op: BinaryOp::Gt,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: Some("Person".to_string()),
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        let root = physical.into_operator();

        // Top: LimitOperator
        let limit_op = root
            .into_any()
            .downcast::<LimitOperator>()
            .expect("top operator is LimitOperator");
        let (inner, limit_count) = limit_op.into_parts();
        assert_eq!(limit_count, 5, "outer LimitOperator preserves the cap");

        // Inner: RangeScanOperator with limit pushed down
        let range_op = inner
            .into_any()
            .downcast::<RangeScanOperator>()
            .expect("inner operator is RangeScanOperator");
        assert_eq!(
            range_op.limit(),
            Some(5),
            "LIMIT 5 must be pushed into the inner range scan"
        );
    }

    #[test]
    fn test_limit_pushdown_blocked_by_sort_in_between() {
        use grafeo_core::execution::operators::{
            LimitOperator, ProjectOperator, RangeScanOperator, TopKOperator,
        };
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // LIMIT 5 over SORT BY n.name over WHERE n.age > 30 over Scan(n:Person)
        // runs as one top-k of 5, which reads its whole input: the LIMIT must
        // NOT be pushed through it into the range scan.
        let logical = LogicalPlan::new(LogicalOperator::Limit(LogicalLimitOp {
            count: 5.into(),
            input: Box::new(LogicalOperator::Sort(SortOp {
                keys: vec![SortKey {
                    expression: LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "name".to_string(),
                    },
                    order: SortOrder::Ascending,
                    nulls: None,
                }],
                input: Box::new(LogicalOperator::Filter(FilterOp {
                    predicate: LogicalExpression::Binary {
                        left: Box::new(LogicalExpression::Property {
                            variable: "n".to_string(),
                            property: "age".to_string(),
                        }),
                        op: BinaryOp::Gt,
                        right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                    },
                    input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                        variable: "n".to_string(),
                        label: Some("Person".to_string()),
                        input: None,
                    })),
                    pushdown_hint: None,
                })),
                passes_on: false,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        let root = physical.into_operator();

        // Walk down: TopK → Project → RangeScan, asserting at each step.
        // The top-k also drops the sort-key column (`n_name`) it needed.
        let top_k = root
            .into_any()
            .downcast::<TopKOperator>()
            .expect("LIMIT over ORDER BY runs as a top-k");
        assert_eq!(top_k.output_width(), Some(1));
        let (after_sort, _keys, limit) = top_k.into_parts();
        assert_eq!(limit, 5);

        // The top-k reads its input through a Project that materializes the
        // sort keys. The fold from Filter+NodeScan to RangeScan happens
        // inside that Project.
        let project_op = after_sort
            .into_any()
            .downcast::<ProjectOperator>()
            .expect("operator under the top-k must be Project (it materializes sort keys)");
        let (after_project, _projs, _types) = project_op.into_parts();

        let range_op = after_project
            .into_any()
            .downcast::<RangeScanOperator>()
            .expect("operator under Project must be RangeScan (Filter folded into scan)");

        // Core assertion of the test: with a sort between the LIMIT and
        // the range scan, LIMIT must NOT be pushed into the scan: doing so
        // would let the top-k observe a truncated input and lose the
        // globally-smallest rows.
        assert_eq!(
            range_op.limit(),
            None,
            "a sort between LIMIT and RangeScan must block LIMIT pushdown"
        );

        // Sanity: the planner cleared its scratch limit-hint after
        // planning, so subsequent plans aren't contaminated.
        assert_eq!(
            planner.limit_hint.get(),
            None,
            "limit_hint must be cleared after plan_limit returns"
        );

        // Fixture sanity: a Limit-over-Filter (no Sort) DOES push down,
        // proving the negative result above isn't a misconfigured fixture.
        let direct = LogicalPlan::new(LogicalOperator::Limit(LogicalLimitOp {
            count: 5.into(),
            input: Box::new(LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "age".to_string(),
                    }),
                    op: BinaryOp::Gt,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
                },
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: Some("Person".to_string()),
                    input: None,
                })),
                pushdown_hint: None,
            })),
        }));
        let direct_phys = planner.plan(&direct).unwrap();
        let direct_root = direct_phys.into_operator();
        let direct_limit = direct_root
            .into_any()
            .downcast::<LimitOperator>()
            .expect("direct top is LimitOperator");
        let (direct_inner, _) = direct_limit.into_parts();
        let direct_range = direct_inner
            .into_any()
            .downcast::<RangeScanOperator>()
            .expect("direct inner is RangeScanOperator");
        assert_eq!(
            direct_range.limit(),
            Some(5),
            "fixture sanity: pushdown DOES fire when input is Filter"
        );
    }

    #[test]
    fn test_plan_sort() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN n ORDER BY n.name ASC
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Sort(SortOp {
                keys: vec![SortKey {
                    expression: LogicalExpression::Variable("n".to_string()),
                    order: SortOrder::Ascending,
                    nulls: None,
                }],
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                passes_on: false,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_sort_descending() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // ORDER BY n DESC
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Sort(SortOp {
                keys: vec![SortKey {
                    expression: LogicalExpression::Variable("n".to_string()),
                    order: SortOrder::Descending,
                    nulls: None,
                }],
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                passes_on: false,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_distinct() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN DISTINCT n
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Distinct(LogicalDistinctOp {
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                columns: crate::query::plan::DistinctColumns::All,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_distinct_with_columns() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // DISTINCT on specific columns (column-specific dedup)
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Distinct(LogicalDistinctOp {
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                columns: crate::query::plan::DistinctColumns::Only(vec!["n".to_string()]),
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_distinct_with_nonexistent_columns() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // When distinct columns don't match any output columns,
        // it falls back to full-row distinct.
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Distinct(LogicalDistinctOp {
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                columns: crate::query::plan::DistinctColumns::Only(vec!["nonexistent".to_string()]),
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    // ==================== Aggregate Tests ====================

    #[test]
    fn test_plan_aggregate_count() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN count(n)
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("cnt".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Aggregate(AggregateOp {
                group_by: vec![],
                aggregates: vec![LogicalAggregateExpr {
                    function: LogicalAggregateFunction::Count,
                    expression: Some(LogicalExpression::Variable("n".to_string())),
                    expression2: None,
                    distinct: false,
                    alias: Some("cnt".to_string()),
                    percentile: None,
                    separator: None,
                    keep_nulls: false,
                }],
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                having: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"cnt".to_string()));
    }

    #[test]
    fn test_plan_aggregate_with_group_by() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n:Person) RETURN n.city, count(n) GROUP BY n.city
        let logical = LogicalPlan::new(LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![LogicalExpression::Property {
                variable: "n".to_string(),
                property: "city".to_string(),
            }],
            aggregates: vec![LogicalAggregateExpr {
                function: LogicalAggregateFunction::Count,
                expression: Some(LogicalExpression::Variable("n".to_string())),
                expression2: None,
                distinct: false,
                alias: Some("cnt".to_string()),
                percentile: None,
                separator: None,
                keep_nulls: false,
            }],
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: Some("Person".to_string()),
                input: None,
            })),
            having: None,
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns().len(), 2);
    }

    #[test]
    fn test_plan_aggregate_sum() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // SUM(n.value)
        let logical = LogicalPlan::new(LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![],
            aggregates: vec![LogicalAggregateExpr {
                function: LogicalAggregateFunction::Sum,
                expression: Some(LogicalExpression::Property {
                    variable: "n".to_string(),
                    property: "value".to_string(),
                }),
                expression2: None,
                distinct: false,
                alias: Some("total".to_string()),
                percentile: None,
                separator: None,
                keep_nulls: false,
            }],
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
            having: None,
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"total".to_string()));
    }

    #[test]
    fn test_plan_aggregate_avg() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // AVG(n.score)
        let logical = LogicalPlan::new(LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![],
            aggregates: vec![LogicalAggregateExpr {
                function: LogicalAggregateFunction::Avg,
                expression: Some(LogicalExpression::Property {
                    variable: "n".to_string(),
                    property: "score".to_string(),
                }),
                expression2: None,
                distinct: false,
                alias: Some("average".to_string()),
                percentile: None,
                separator: None,
                keep_nulls: false,
            }],
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
            having: None,
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"average".to_string()));
    }

    #[test]
    fn test_plan_aggregate_min_max() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MIN(n.age), MAX(n.age)
        let logical = LogicalPlan::new(LogicalOperator::Aggregate(AggregateOp {
            group_by: vec![],
            aggregates: vec![
                LogicalAggregateExpr {
                    function: LogicalAggregateFunction::Min,
                    expression: Some(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "age".to_string(),
                    }),
                    expression2: None,
                    distinct: false,
                    alias: Some("youngest".to_string()),
                    percentile: None,
                    separator: None,
                    keep_nulls: false,
                },
                LogicalAggregateExpr {
                    function: LogicalAggregateFunction::Max,
                    expression: Some(LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "age".to_string(),
                    }),
                    expression2: None,
                    distinct: false,
                    alias: Some("oldest".to_string()),
                    percentile: None,
                    separator: None,
                    keep_nulls: false,
                },
            ],
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
            having: None,
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"youngest".to_string()));
        assert!(physical.columns().contains(&"oldest".to_string()));
    }

    // ==================== Join Tests ====================

    #[test]
    fn test_plan_inner_join() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // Inner join between two scans
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Join(JoinOp {
                left: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: Some("Person".to_string()),
                    input: None,
                })),
                right: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "b".to_string(),
                    label: Some("Company".to_string()),
                    input: None,
                })),
                join_type: JoinType::Inner,
                conditions: vec![JoinCondition {
                    left: LogicalExpression::Variable("a".to_string()),
                    right: LogicalExpression::Variable("b".to_string()),
                }],
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_cross_join() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // Cross join (no conditions)
        let logical = LogicalPlan::new(LogicalOperator::Join(JoinOp {
            left: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "a".to_string(),
                label: None,
                input: None,
            })),
            right: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "b".to_string(),
                label: None,
                input: None,
            })),
            join_type: JoinType::Cross,
            conditions: vec![],
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns().len(), 2);
    }

    #[test]
    fn test_plan_left_join() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        let logical = LogicalPlan::new(LogicalOperator::Join(JoinOp {
            left: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "a".to_string(),
                label: None,
                input: None,
            })),
            right: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "b".to_string(),
                label: None,
                input: None,
            })),
            join_type: JoinType::Left,
            conditions: vec![],
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns().len(), 2);
    }

    // ==================== Mutation Tests ====================

    fn create_writable_planner(store: &Arc<RowGroupStore>) -> Planner {
        let mut p = Planner::new(
            Arc::clone(store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );
        p.write_store = Some(Arc::clone(store) as Arc<dyn GraphBackend>);
        p.recording = Some(grafeo_core::execution::operators::Recording::immediate(
            Arc::clone(store),
        ));
        p
    }

    #[test]
    fn test_plan_create_node() {
        let store = create_test_store();
        let planner = create_writable_planner(&store);

        // CREATE (n:Person {name: 'Alix'})
        let logical = LogicalPlan::new(LogicalOperator::CreateNode(CreateNodeOp {
            variable: "n".to_string(),
            labels: vec!["Person".to_string()],
            properties: vec![(
                "name".to_string(),
                LogicalExpression::Literal(Value::String("Alix".into())),
            )],
            input: None,
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"n".to_string()));
    }

    #[test]
    fn test_plan_create_edge() {
        let store = create_test_store();
        let planner = create_writable_planner(&store);

        // MATCH (a), (b) CREATE (a)-[:KNOWS]->(b)
        let logical = LogicalPlan::new(LogicalOperator::CreateEdge(CreateEdgeOp {
            variable: Some("r".to_string()),
            from_variable: "a".to_string(),
            to_variable: "b".to_string(),
            edge_type: "KNOWS".to_string(),
            properties: vec![],
            input: Box::new(LogicalOperator::Join(JoinOp {
                left: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: None,
                    input: None,
                })),
                right: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "b".to_string(),
                    label: None,
                    input: None,
                })),
                join_type: JoinType::Cross,
                conditions: vec![],
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"r".to_string()));
    }

    #[test]
    fn test_plan_delete() {
        let store = create_test_store();
        let planner = create_writable_planner(&store);

        // MATCH (n) DELETE n
        let logical = LogicalPlan::new(LogicalOperator::Delete(DeleteOp {
            variables: vec!["n".to_string()],
            detach: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"n".to_string()));
    }

    // ==================== Error Cases ====================

    #[test]
    fn test_plan_empty_errors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        let logical = LogicalPlan::new(LogicalOperator::Empty);
        let result = planner.plan(&logical);
        assert!(result.is_err());
    }

    #[test]
    fn test_plan_missing_variable_in_return() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // Return variable that doesn't exist in input
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("missing".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "n".to_string(),
                label: None,
                input: None,
            })),
        }));

        let result = planner.plan(&logical);
        assert!(result.is_err());
    }

    // ==================== Helper Function Tests ====================

    #[test]
    fn test_convert_binary_ops() {
        assert!(convert_binary_op(BinaryOp::Eq).is_ok());
        assert!(convert_binary_op(BinaryOp::Ne).is_ok());
        assert!(convert_binary_op(BinaryOp::Lt).is_ok());
        assert!(convert_binary_op(BinaryOp::Le).is_ok());
        assert!(convert_binary_op(BinaryOp::Gt).is_ok());
        assert!(convert_binary_op(BinaryOp::Ge).is_ok());
        assert!(convert_binary_op(BinaryOp::And).is_ok());
        assert!(convert_binary_op(BinaryOp::Or).is_ok());
        assert!(convert_binary_op(BinaryOp::Add).is_ok());
        assert!(convert_binary_op(BinaryOp::Sub).is_ok());
        assert!(convert_binary_op(BinaryOp::Mul).is_ok());
        assert!(convert_binary_op(BinaryOp::Div).is_ok());
    }

    #[test]
    fn test_convert_unary_ops() {
        assert!(convert_unary_op(UnaryOp::Not).is_ok());
        assert!(convert_unary_op(UnaryOp::IsNull).is_ok());
        assert!(convert_unary_op(UnaryOp::IsNotNull).is_ok());
        assert!(convert_unary_op(UnaryOp::Neg).is_ok());
    }

    #[test]
    fn test_convert_aggregate_functions() {
        assert!(matches!(
            convert_aggregate_function(LogicalAggregateFunction::Count),
            PhysicalAggregateFunction::Count
        ));
        assert!(matches!(
            convert_aggregate_function(LogicalAggregateFunction::Sum),
            PhysicalAggregateFunction::Sum
        ));
        assert!(matches!(
            convert_aggregate_function(LogicalAggregateFunction::Avg),
            PhysicalAggregateFunction::Avg
        ));
        assert!(matches!(
            convert_aggregate_function(LogicalAggregateFunction::Min),
            PhysicalAggregateFunction::Min
        ));
        assert!(matches!(
            convert_aggregate_function(LogicalAggregateFunction::Max),
            PhysicalAggregateFunction::Max
        ));
    }

    #[test]
    fn test_planner_accessors() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );

        assert!(planner.transaction_id().is_none());
        assert!(planner.transaction_manager().is_none());
        let _ = planner.viewing_epoch(); // Just ensure it's accessible
    }

    #[test]
    fn test_physical_plan_accessors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        let logical = LogicalPlan::new(LogicalOperator::NodeScan(NodeScanOp {
            variable: "n".to_string(),
            label: None,
            input: None,
        }));

        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);

        // Test into_operator
        let _ = physical.into_operator();
    }

    // ==================== Variable Length Path Tests ====================

    #[test]
    fn test_plan_expand_variable_length() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (a)-[:KNOWS*1..3]->(b) RETURN a, b
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: None,
                direction: ExpandDirection::Outgoing,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(3),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: None,
                    input: None,
                })),
                path_alias: None,
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_expand_with_path_alias() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH p = (a)-[:KNOWS*1..3]->(b) RETURN a, b
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: None,
                direction: ExpandDirection::Outgoing,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(3),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: None,
                    input: None,
                })),
                path_alias: Some("p".to_string()),
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        // Verify plan was created successfully with expected output columns
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_expand_incoming() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_factorized_execution(false);

        // MATCH (a)<-[:KNOWS]-(b) RETURN a, b
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: None,
                direction: ExpandDirection::Incoming,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(1),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: None,
                    input: None,
                })),
                path_alias: None,
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_expand_both_directions() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_factorized_execution(false);

        // MATCH (a)-[:KNOWS]-(b) RETURN a, b
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: None,
                direction: ExpandDirection::Both,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(1),
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: None,
                    input: None,
                })),
                path_alias: None,
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    // ==================== With Context Tests ====================

    #[test]
    fn test_planner_with_context() {
        use crate::transaction::TransactionManager;

        let store = create_test_store();
        let transaction_manager = Arc::new(TransactionManager::new());
        let transaction_id = transaction_manager.begin();
        let epoch = transaction_manager.current_epoch();

        let planner = Planner::with_context(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            Some(Arc::clone(&store) as Arc<dyn GraphBackend>),
            Arc::clone(&transaction_manager),
            Some(transaction_id),
            epoch,
        );

        assert_eq!(planner.transaction_id(), Some(transaction_id));
        assert!(planner.transaction_manager().is_some());
        assert_eq!(planner.viewing_epoch(), epoch);
    }

    #[test]
    fn test_planner_with_factorized_execution_disabled() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_factorized_execution(false);

        // Two consecutive expands - should NOT use factorized execution
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("c".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: "b".to_string(),
                to_variable: "c".to_string(),
                edge_variable: None,
                direction: ExpandDirection::Outgoing,
                edge_types: vec![],
                min_hops: 1,
                max_hops: Some(1),
                input: Box::new(LogicalOperator::Expand(ExpandOp {
                    quantified: false,
                    from_variable: "a".to_string(),
                    to_variable: "b".to_string(),
                    edge_variable: None,
                    direction: ExpandDirection::Outgoing,
                    edge_types: vec![],
                    min_hops: 1,
                    max_hops: Some(1),
                    input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                        variable: "a".to_string(),
                        label: None,
                        input: None,
                    })),
                    path_alias: None,
                    path_mode: PathMode::Walk,
                })),
                path_alias: None,
                path_mode: PathMode::Walk,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"c".to_string()));
    }

    // ==================== Sort with Property Tests ====================

    #[test]
    fn test_plan_sort_by_property() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // MATCH (n) RETURN n ORDER BY n.name ASC
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(LogicalOperator::Sort(SortOp {
                keys: vec![SortKey {
                    expression: LogicalExpression::Property {
                        variable: "n".to_string(),
                        property: "name".to_string(),
                    },
                    order: SortOrder::Ascending,
                    nulls: None,
                }],
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "n".to_string(),
                    label: None,
                    input: None,
                })),
                passes_on: false,
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        // Should have the property column projected
        assert!(physical.columns().contains(&"n".to_string()));
    }

    // ==================== Scan with Input Tests ====================

    #[test]
    fn test_plan_scan_with_input() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // A scan with another scan as input (for chained patterns)
        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![
                ReturnItem {
                    expression: LogicalExpression::Variable("a".to_string()),
                    alias: None,
                },
                ReturnItem {
                    expression: LogicalExpression::Variable("b".to_string()),
                    alias: None,
                },
            ],
            distinct: false,
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "b".to_string(),
                label: Some("Company".to_string()),
                input: Some(Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "a".to_string(),
                    label: Some("Person".to_string()),
                    input: None,
                }))),
            })),
        }));

        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    // ==================== Additional Coverage Tests ====================
    //
    // These tests target branches that were not exercised by the original
    // planner tests: builder methods, read-only flag, profiled planning,
    // unsupported operator error paths, and the dispatch branches for every
    // plan_* function reachable through plan_operator.

    use crate::catalog::Catalog;
    use crate::query::plan::{
        AddLabelOp, AntiJoinOp, ApplyOp, BindOp, EdgeScanOp, ExceptOp, HorizontalAggregateOp,
        IntersectOp, LeftJoinOp, LoadDataFormat, LoadDataOp, MapCollectOp, MergeOp,
        MergeRelationshipOp, MultiWayJoinOp, OtherwiseOp, ParameterScanOp, PathSelection,
        RemoveLabelOp, SetPropertyOp, ShortestPathOp, TripleComponent, TripleScanOp, UnionOp,
        UnwindOp,
    };
    use grafeo_core::execution::operators::SessionContext;

    fn full_store() -> Arc<RowGroupStore> {
        // Richer store so expand and shortest path tests have real data.
        let store = Arc::new(RowGroupStore::new());
        let vincent = store.create_node(&["Person"]);
        let jules = store.create_node(&["Person"]);
        let mia = store.create_node(&["Person"]);
        let _company = store.create_node(&["Company"]);
        store.create_edge(vincent, jules, "KNOWS");
        store.create_edge(jules, mia, "KNOWS");
        store
    }

    fn scan_person(var: &str) -> LogicalOperator {
        LogicalOperator::NodeScan(NodeScanOp {
            variable: var.to_string(),
            label: Some("Person".to_string()),
            input: None,
        })
    }

    fn scan_any(var: &str) -> LogicalOperator {
        LogicalOperator::NodeScan(NodeScanOp {
            variable: var.to_string(),
            label: None,
            input: None,
        })
    }

    // ==================== Builder Methods ====================

    #[test]
    fn test_with_read_only_flag() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_read_only(true);
        assert!(planner.read_only);

        let planner_off = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_read_only(false);
        assert!(!planner_off.read_only);
    }

    #[test]
    fn test_with_catalog() {
        let store = create_test_store();
        let catalog = Arc::new(Catalog::new());
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_catalog(Arc::clone(&catalog));
        assert!(planner.catalog.is_some());
    }

    #[test]
    fn test_with_session_context() {
        let store = create_test_store();
        let context = SessionContext {
            current_schema: Some("public".to_string()),
            current_graph: Some("main".to_string()),
            ..SessionContext::default()
        };
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
        .with_session_context(context);
        assert_eq!(
            planner.session_context.current_schema.as_deref(),
            Some("public")
        );
        assert_eq!(
            planner.session_context.current_graph.as_deref(),
            Some("main")
        );
    }

    // ==================== register_edge_column ====================

    #[test]
    fn test_register_edge_column_named() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );
        let name = planner.register_edge_column(&Some("r".to_string()));
        assert_eq!(name, "r");
        assert!(planner.edge_columns.borrow().contains("r"));
    }

    #[test]
    fn test_register_edge_column_anonymous_counter_advances() {
        let store = create_test_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );
        let a = planner.register_edge_column(&None);
        let b = planner.register_edge_column(&None);
        assert_eq!(a, "_anon_edge_0");
        assert_eq!(b, "_anon_edge_1");
        assert!(planner.edge_columns.borrow().contains("_anon_edge_0"));
        assert!(planner.edge_columns.borrow().contains("_anon_edge_1"));
    }

    // ==================== write_store() error path ====================

    #[test]
    fn test_create_node_without_write_store_errors() {
        // Read-only planner: CREATE should fail with ReadOnly transaction error.
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        let logical = LogicalPlan::new(LogicalOperator::CreateNode(CreateNodeOp {
            variable: "n".to_string(),
            labels: vec!["Person".to_string()],
            properties: vec![],
            input: None,
        }));

        let result = planner.plan(&logical);
        assert!(result.is_err());
    }

    // ==================== plan_profiled ====================

    #[test]
    fn test_plan_profiled_collects_entries() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        let logical = LogicalPlan::new(LogicalOperator::Return(ReturnOp {
            items: vec![ReturnItem {
                expression: LogicalExpression::Variable("n".to_string()),
                alias: None,
            }],
            distinct: false,
            input: Box::new(scan_person("n")),
        }));

        let (physical, entries) = planner.plan_profiled(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
        // Post-order: scan, then return (at least two entries).
        assert!(
            entries.len() >= 2,
            "expected entries, got {}",
            entries.len()
        );
        // After profiling, the internal flag is cleared.
        assert!(!planner.profiling.get());
    }

    #[test]
    fn test_plan_profiled_propagates_plan_errors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Empty);
        let result = planner.plan_profiled(&logical);
        assert!(result.is_err());
        // Profiling must still be reset to false even on error.
        assert!(!planner.profiling.get());
    }

    // ==================== Unsupported operator error paths ====================

    #[test]
    fn test_plan_edge_scan_is_unsupported() {
        // LPG planner does not handle bare EdgeScan; this hits the catch-all branch.
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::EdgeScan(EdgeScanOp {
            variable: "e".to_string(),
            edge_types: vec![],
            input: None,
        }));
        let err = planner.plan(&logical).err().expect("plan should fail");
        assert!(format!("{err}").contains("Unsupported operator"));
    }

    #[test]
    fn test_plan_triple_scan_is_unsupported() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::TripleScan(TripleScanOp {
            subject: TripleComponent::Variable("s".to_string()),
            predicate: TripleComponent::Variable("p".to_string()),
            object: TripleComponent::Variable("o".to_string()),
            graph: None,
            input: None,
            dataset: None,
        }));
        assert!(planner.plan(&logical).is_err());
    }

    #[test]
    fn test_plan_bind_is_unsupported() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Bind(BindOp {
            expression: LogicalExpression::Literal(Value::Int64(1)),
            variable: "x".to_string(),
            input: Box::new(scan_any("n")),
        }));
        assert!(planner.plan(&logical).is_err());
    }

    #[test]
    fn test_plan_parameter_scan_without_apply_errors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::ParameterScan(ParameterScanOp {
            columns: vec!["n".to_string()],
        }));
        let err = planner.plan(&logical).err().expect("plan should fail");
        assert!(format!("{err}").contains("ParameterScan"));
    }

    // ==================== plan_operator dispatch branches ====================

    #[test]
    fn test_plan_union_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Union(UnionOp {
            inputs: vec![scan_person("n"), scan_person("n")],
        }));
        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_except_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Except(ExceptOp {
            left: Box::new(scan_person("n")),
            right: Box::new(scan_person("n")),
            all: false,
        }));
        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_intersect_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Intersect(IntersectOp {
            left: Box::new(scan_person("n")),
            right: Box::new(scan_person("n")),
            all: false,
        }));
        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_otherwise_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Otherwise(OtherwiseOp {
            left: Box::new(scan_person("n")),
            right: Box::new(scan_any("n")),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["n"]);
    }

    #[test]
    fn test_plan_left_join_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::LeftJoin(LeftJoinOp {
            left: Box::new(scan_any("a")),
            right: Box::new(scan_any("b")),
            condition: None,
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_anti_join_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::AntiJoin(AntiJoinOp {
            left: Box::new(scan_any("a")),
            right: Box::new(scan_any("b")),
            shared: Vec::new(),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
    }

    #[test]
    fn test_plan_apply_uncorrelated_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::Apply(ApplyOp {
            input: Box::new(scan_any("a")),
            subplan: Box::new(scan_any("b")),
            shared_variables: vec![],
            optional: false,
            unit: false,
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"a".to_string()));
        assert!(physical.columns().contains(&"b".to_string()));
    }

    #[test]
    fn test_plan_unwind_literal_list() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);

        // UNWIND [1,2,3] AS x
        let logical = LogicalPlan::new(LogicalOperator::Unwind(UnwindOp {
            expression: LogicalExpression::List(vec![
                LogicalExpression::Literal(Value::Int64(1)),
                LogicalExpression::Literal(Value::Int64(2)),
                LogicalExpression::Literal(Value::Int64(3)),
            ]),
            variable: "x".to_string(),
            ordinality_var: None,
            offset_var: None,
            input: Box::new(LogicalOperator::Empty),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"x".to_string()));
    }

    #[test]
    fn test_plan_merge_dispatch() {
        let store = create_test_store();
        let planner = create_writable_planner(&store);

        // MERGE (n:Person)
        let logical = LogicalPlan::new(LogicalOperator::Merge(MergeOp {
            index_hint: None,
            variable: "n".to_string(),
            labels: vec!["Person".to_string()],
            match_properties: vec![],
            on_create: vec![],
            on_match: vec![],
            on_create_labels: Vec::new(),
            on_match_labels: Vec::new(),
            input: Box::new(LogicalOperator::Empty),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"n".to_string()));
    }

    #[test]
    fn test_plan_merge_relationship_dispatch() {
        let store = full_store();
        let planner = create_writable_planner(&store);

        // MATCH (a:Person),(b:Person) MERGE (a)-[r:KNOWS]->(b)
        let logical = LogicalPlan::new(LogicalOperator::MergeRelationship(MergeRelationshipOp {
            variable: "r".to_string(),
            source_variable: "a".to_string(),
            target_variable: "b".to_string(),
            edge_type: "KNOWS".to_string(),
            match_properties: vec![],
            on_create: vec![],
            on_match: vec![],
            undirected: false,
            input: Box::new(LogicalOperator::Join(JoinOp {
                left: Box::new(scan_person("a")),
                right: Box::new(scan_person("b")),
                join_type: JoinType::Cross,
                conditions: vec![],
            })),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"r".to_string()));
    }

    #[test]
    fn test_plan_add_label_dispatch() {
        let store = full_store();
        let planner = create_writable_planner(&store);
        let logical = LogicalPlan::new(LogicalOperator::AddLabel(AddLabelOp {
            variable: "n".to_string(),
            labels: vec!["VIP".to_string()],
            input: Box::new(scan_person("n")),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"labels_added".to_string()));
    }

    #[test]
    fn test_plan_remove_label_dispatch() {
        let store = full_store();
        let planner = create_writable_planner(&store);
        let logical = LogicalPlan::new(LogicalOperator::RemoveLabel(RemoveLabelOp {
            variable: "n".to_string(),
            labels: vec!["Person".to_string()],
            input: Box::new(scan_person("n")),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"labels_removed".to_string()));
    }

    #[test]
    fn test_plan_set_property_dispatch() {
        let store = full_store();
        let planner = create_writable_planner(&store);
        let logical = LogicalPlan::new(LogicalOperator::SetProperty(SetPropertyOp {
            variable: "n".to_string(),
            properties: vec![(
                "city".to_string(),
                LogicalExpression::Literal(Value::String("Amsterdam".into())),
            )],
            replace: false,
            input: Box::new(scan_person("n")),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"n".to_string()));
    }

    #[test]
    fn test_plan_delete_edge_dispatch() {
        let store = full_store();
        let planner = create_writable_planner(&store);

        // Register the edge column first via an outgoing expand, then DELETE r.
        let expand_op = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".to_string(),
            to_variable: "b".to_string(),
            edge_variable: Some("r".to_string()),
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".to_string()],
            min_hops: 1,
            max_hops: Some(1),
            input: Box::new(scan_person("a")),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        let logical = LogicalPlan::new(LogicalOperator::Delete(DeleteOp {
            variables: vec!["r".to_string()],
            detach: false,
            input: Box::new(expand_op),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"r".to_string()));
    }

    #[test]
    fn test_plan_shortest_path_dispatch() {
        let store = full_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );

        // SHORTEST PATH (a)-(b)
        let logical = LogicalPlan::new(LogicalOperator::ShortestPath(ShortestPathOp {
            input: Box::new(LogicalOperator::Join(JoinOp {
                left: Box::new(scan_person("a")),
                right: Box::new(scan_person("b")),
                join_type: JoinType::Cross,
                conditions: vec![],
            })),
            source_var: "a".to_string(),
            target_var: "b".to_string(),
            edge_types: vec!["KNOWS".to_string()],
            direction: ExpandDirection::Outgoing,
            path_alias: "p".to_string(),
            selection: PathSelection::Shortest(1),
            path_mode: PathMode::Walk,
            binds_target: false,
            min_hops: 1,
            max_hops: None,
            edge_variable: Some("r".to_string()),
            quantified: true,
            edge_condition: None,
            steps: Vec::new(),
        }));
        let physical = planner.plan(&logical).unwrap();
        // The length, the edge variable, then the path's nodes, edges and
        // value, as a variable-length expand names them
        assert_eq!(
            &physical.columns()[2..],
            ["_path_length_p", "r", "_path_nodes_p", "_path_edges_p", "p"]
        );
    }

    #[test]
    fn test_plan_shortest_path_missing_source_errors() {
        let store = full_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );
        let logical = LogicalPlan::new(LogicalOperator::ShortestPath(ShortestPathOp {
            input: Box::new(scan_person("a")),
            source_var: "missing".to_string(),
            target_var: "a".to_string(),
            edge_types: vec![],
            direction: ExpandDirection::Both,
            path_alias: "p".to_string(),
            selection: PathSelection::Shortest(1),
            path_mode: PathMode::Walk,
            binds_target: false,
            min_hops: 1,
            max_hops: None,
            edge_variable: None,
            quantified: true,
            edge_condition: None,
            steps: Vec::new(),
        }));
        let err = planner.plan(&logical).err().expect("plan should fail");
        assert!(format!("{err}").contains("Source variable"));
    }

    #[test]
    fn test_plan_map_collect_dispatch() {
        // Build rows with two columns named 'k' and 'v', then collect k->v into a map.
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let input_with_kv = LogicalOperator::Project(crate::query::plan::ProjectOp {
            projections: vec![
                crate::query::plan::Projection {
                    expression: LogicalExpression::Literal(Value::String("key".into())),
                    alias: Some("k".to_string()),
                },
                crate::query::plan::Projection {
                    expression: LogicalExpression::Literal(Value::Int64(1)),
                    alias: Some("v".to_string()),
                },
            ],
            input: Box::new(scan_person("n")),
            pass_through_input: false,
            group_variables: Vec::new(),
        });
        let logical = LogicalPlan::new(LogicalOperator::MapCollect(MapCollectOp {
            key_var: "k".to_string(),
            value_var: "v".to_string(),
            alias: "m".to_string(),
            input: Box::new(input_with_kv),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["m"]);
    }

    #[test]
    fn test_plan_map_collect_missing_key_errors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::MapCollect(MapCollectOp {
            key_var: "not_there".to_string(),
            value_var: "also_missing".to_string(),
            alias: "m".to_string(),
            input: Box::new(scan_any("n")),
        }));
        let err = planner.plan(&logical).err().expect("plan should fail");
        let msg = format!("{err}");
        assert!(msg.contains("MapCollect key"), "got: {msg}");
    }

    #[test]
    fn test_plan_map_collect_missing_value_errors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        // Input has column "n" so key resolves but value does not.
        let logical = LogicalPlan::new(LogicalOperator::MapCollect(MapCollectOp {
            key_var: "n".to_string(),
            value_var: "missing_value".to_string(),
            alias: "m".to_string(),
            input: Box::new(scan_any("n")),
        }));
        let err = planner.plan(&logical).err().expect("plan should fail");
        let msg = format!("{err}");
        assert!(msg.contains("MapCollect value"), "got: {msg}");
    }

    #[test]
    fn test_plan_horizontal_aggregate_missing_column_errors() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let logical = LogicalPlan::new(LogicalOperator::HorizontalAggregate(
            HorizontalAggregateOp {
                list_column: "not_a_column".to_string(),
                entity_kind: crate::query::plan::EntityKind::Edge,
                function: LogicalAggregateFunction::Count,
                distinct: false,
                percentile: None,
                separator: None,
                property: "age".to_string(),
                alias: "total".to_string(),
                input: Box::new(scan_any("n")),
            },
        ));
        let err = planner.plan(&logical).err().expect("plan should fail");
        assert!(format!("{err}").contains("HorizontalAggregate"));
    }

    #[test]
    fn test_plan_load_data_dispatch() {
        let store = create_test_store();
        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        // Path does not need to exist: planning just builds the operator.
        let logical = LogicalPlan::new(LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: true,
            path: "/nonexistent/data.csv".to_string(),
            variable: "row".to_string(),
            field_terminator: Some(','),
        }));
        let physical = planner.plan(&logical).unwrap();
        assert_eq!(physical.columns(), &["row"]);
    }

    #[test]
    fn test_plan_multi_way_join_dispatch() {
        // Three-way join over three expand inputs. Some configurations may
        // error during planning; we just require no panic.
        let store = full_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );
        let ab = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".to_string(),
            to_variable: "b".to_string(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".to_string()],
            min_hops: 1,
            max_hops: Some(1),
            input: Box::new(scan_person("a")),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        let bc = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "b".to_string(),
            to_variable: "c".to_string(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".to_string()],
            min_hops: 1,
            max_hops: Some(1),
            input: Box::new(scan_person("b")),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        let ca = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "c".to_string(),
            to_variable: "a".to_string(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".to_string()],
            min_hops: 1,
            max_hops: Some(1),
            input: Box::new(scan_person("c")),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        let logical = LogicalPlan::new(LogicalOperator::MultiWayJoin(MultiWayJoinOp {
            inputs: vec![ab, bc, ca],
            conditions: vec![],
            shared_variables: vec!["a".to_string(), "b".to_string(), "c".to_string()],
        }));
        let _ = planner.plan(&logical);
    }

    #[test]
    fn test_plan_horizontal_aggregate_dispatch() {
        // Variable-length expand produces a list column that the aggregate targets.
        let store = full_store();
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );

        let path = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".to_string(),
            to_variable: "b".to_string(),
            edge_variable: Some("r".to_string()),
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".to_string()],
            min_hops: 1,
            max_hops: Some(3),
            input: Box::new(scan_person("a")),
            path_alias: Some("p".to_string()),
            path_mode: PathMode::Walk,
        });
        // Variable-length expand emits a column named _path_edges_p.
        let logical = LogicalPlan::new(LogicalOperator::HorizontalAggregate(
            HorizontalAggregateOp {
                list_column: "_path_edges_p".to_string(),
                entity_kind: crate::query::plan::EntityKind::Edge,
                function: LogicalAggregateFunction::Count,
                distinct: false,
                percentile: None,
                separator: None,
                property: "weight".to_string(),
                alias: "edge_count".to_string(),
                input: Box::new(path),
            },
        ));
        let physical = planner.plan(&logical).unwrap();
        assert!(physical.columns().contains(&"edge_count".to_string()));
    }

    // ==================== count_expand_chain edge case ====================

    #[test]
    fn test_count_expand_chain_variable_length_breaks_chain() {
        // A variable-length expand (not single-hop) should NOT count in the chain.
        let var_expand = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: "a".to_string(),
            to_variable: "b".to_string(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: vec!["KNOWS".to_string()],
            min_hops: 1,
            max_hops: Some(3),
            input: Box::new(scan_person("a")),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        let (count, _) = Planner::count_expand_chain(&var_expand);
        assert_eq!(count, 0);
    }

    /// Two expands from the same node (`(c)<-[:LIVES_IN]-(a)-[:KNOWS]->(b)`
    /// started at `a`) are no chain: the second goes on from `a`, not from
    /// the target of the first, which a factorized chain would read.
    #[test]
    fn test_count_expand_chain_ends_at_an_expand_from_another_variable() {
        let hop = |from: &str, to: &str, input: LogicalOperator| {
            LogicalOperator::Expand(ExpandOp {
                quantified: false,
                from_variable: from.to_string(),
                to_variable: to.to_string(),
                edge_variable: None,
                direction: ExpandDirection::Outgoing,
                edge_types: vec!["KNOWS".to_string()],
                min_hops: 1,
                max_hops: Some(1),
                input: Box::new(input),
                path_alias: None,
                path_mode: PathMode::Walk,
            })
        };
        let star = hop("a", "c", hop("a", "b", scan_person("a")));
        let (count, base) = Planner::count_expand_chain(&star);
        assert_eq!(count, 1, "the outer expand alone");
        assert!(matches!(base, LogicalOperator::Expand(inner) if inner.to_variable == "b"));
        let chain = hop("b", "c", hop("a", "b", scan_person("a")));
        let (count, base) = Planner::count_expand_chain(&chain);
        assert_eq!(count, 2, "a path goes on from each target");
        assert!(matches!(base, LogicalOperator::NodeScan(_)));
    }

    // ==================== StaticResultOperator ====================

    #[test]
    fn test_static_result_operator_emits_rows_and_resets() {
        use grafeo_common::types::Value;
        use grafeo_core::execution::operators::Operator;
        let rows = vec![
            vec![Value::Int64(1), Value::String("Vincent".into())],
            vec![Value::Int64(2), Value::String("Jules".into())],
        ];
        let mut op = StaticResultOperator::new(rows, vec![0, 1]);
        assert_eq!(op.name(), "StaticResult");
        let chunk = op.next().unwrap().expect("first chunk");
        assert_eq!(chunk.row_count(), 2);
        // Exhausted.
        assert!(op.next().unwrap().is_none());
        // Reset allows re-emitting.
        op.reset();
        assert!(op.next().unwrap().is_some());
        // into_any round trip.
        let boxed: Box<dyn Operator> =
            Box::new(StaticResultOperator::new(vec![vec![Value::Null]], vec![0]));
        let _any = boxed.into_any();
    }

    // ==================== VectorScan k-bounding regression ====================

    /// `VectorScanOp.k = None` means "return every match," but feeding
    /// `usize::MAX` into the store's vector_search degrades HNSW to a full
    /// traversal and (pre-saturating-mul) could overflow quantized rescore
    /// paths. The planner must bound k to the label's node count (or the
    /// global count when no label is set, or zero when the label is unknown).
    ///
    /// We can't inspect VectorScanOperator.k directly — it's private — so the
    /// assertion here is that planning succeeds across all three branches
    /// without panicking or surfacing an internal-state error. Paired with
    /// the store's `nodes_by_label_count` tests, this guards the full path.
    #[cfg(feature = "vector-index")]
    #[test]
    fn test_plan_vector_scan_k_none_bounds_across_label_states() {
        use crate::query::plan::VectorScanOp;

        let store = create_test_store();
        // Sanity: the test store has 2 Person nodes, 1 Company, 0 Unknown.
        assert_eq!(
            store
                .nodes_by_label_count("Person", ReadView::latest())
                .unwrap(),
            2
        );
        assert_eq!(
            store
                .nodes_by_label_count("Unknown", ReadView::latest())
                .unwrap(),
            0
        );
        assert_eq!(store.node_count(ReadView::latest()).unwrap(), 3);

        let planner = Planner::new(store, grafeo_common::types::EpochId::LATEST);
        let make_scan = |label: Option<&str>| VectorScanOp {
            variable: "n".to_string(),
            index_name: None,
            property: "embedding".to_string(),
            label: label.map(str::to_string),
            query_vector: LogicalExpression::Literal(Value::List(
                vec![
                    Value::Float64(1.0),
                    Value::Float64(0.0),
                    Value::Float64(0.0),
                ]
                .into(),
            )),
            k: None,
            metric: Some(VectorMetric::Cosine),
            min_similarity: Some(0.5),
            max_distance: None,
            input: None,
        };

        for label in [Some("Person"), Some("Unknown"), None] {
            let (_op, cols) = planner
                .plan_vector_scan(&make_scan(label))
                .unwrap_or_else(|e| panic!("plan_vector_scan failed for {label:?}: {e:?}"));
            assert_eq!(cols[0], "n", "variable column must be first for {label:?}");
        }
    }
}
