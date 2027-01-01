//! Lightweight handles for database interaction.
//!
//! A session is your conversation with the database. Each session can have
//! its own transaction state, so concurrent sessions don't interfere with
//! each other. Sessions are cheap to create - spin up as many as you need.
//!
//! # Stability
//!
//! The `grafeo` crate re-exports this module. Its items are stable unless
//! their documentation has a `# Stability: Experimental` section: see
//! <https://grafeo.dev/stability/>.

mod pending_schema;
mod planning;
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
mod prepared;
#[cfg(feature = "triple-store")]
mod rdf;
mod slot;
#[cfg(feature = "testing-warning-probe")]
mod warning_probe;

pub use slot::Session;
// Streams exist with GQL only (`query::executor::stream`).
#[cfg(feature = "gql")]
pub(crate) use slot::OperatorSlot;
pub(crate) use slot::Slots;
#[cfg(feature = "testing-warning-probe")]
pub use warning_probe::ProbeStage;

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
#[cfg(query_language)]
use std::time::Duration;

#[cfg(any(query_language, feature = "metrics"))]
use grafeo_common::clock::Instant;
use grafeo_common::grafeo_debug_span;
use grafeo_common::grafeo_info_span;
use grafeo_common::types::{EdgeId, NodeId};
use grafeo_common::types::{EpochId, PropertyKey, ReadView, TransactionId, Value};
use grafeo_common::utils::error::Result;
use grafeo_core::graph::Direction;
use grafeo_core::graph::GraphBackend;
use grafeo_core::graph::GraphStore;
use grafeo_core::graph::lpg::{Edge, Node};
#[cfg(feature = "triple-store")]
use grafeo_core::graph::rdf::RdfStore;
use grafeo_core::graph::rowgroup::RowGroupStore;

use crate::catalog::Catalog;
use crate::config::GraphModel;
use crate::database::QueryResult;
use crate::database::direct;
#[cfg(query_language)]
use crate::query::Executor;
use crate::query::cache::QueryCache;
use crate::transaction::TransactionManager;

use planning::{GraphAccess, GraphStores};
#[cfg(lpg_language)]
pub(crate) use planning::{SessionPlanning, StatementPlanning};

/// Storage key suffix for the implicit default graph within a schema.
/// Auto-created by `CREATE SCHEMA` and auto-dropped by `DROP SCHEMA`.
const SCHEMA_DEFAULT_GRAPH: &str = "__default__";

/// The database's named graph projections, shared by its sessions.
pub(crate) type ProjectionRegistry = Arc<
    parking_lot::RwLock<
        std::collections::HashMap<String, Arc<grafeo_core::graph::GraphProjection>>,
    >,
>;

/// The storage key of `graph` in `schema`, as graphs are stored in the root
/// store: `None` is the default graph.
pub(crate) fn graph_storage_key(schema: Option<&str>, graph: Option<&str>) -> Option<String> {
    match (schema, graph) {
        (None, None) => None,
        (Some(s), None) => Some(format!("{s}/{SCHEMA_DEFAULT_GRAPH}")),
        (None, Some(name)) if name.eq_ignore_ascii_case("default") => None,
        (Some(s), Some(name)) if name.eq_ignore_ascii_case("default") => {
            Some(format!("{s}/{SCHEMA_DEFAULT_GRAPH}"))
        }
        (None, Some(name)) => Some(name.to_string()),
        (Some(s), Some(g)) => Some(format!("{s}/{g}")),
    }
}

/// A statement focused on a graph by its `USE` (see
/// [`Session::focus_statement`]): the session's statement graph until this
/// drops, when it goes back to the one before (a statement run inside
/// another, as a procedure body is, focuses on its own graph and then leaves
/// the outer one's).
#[cfg(feature = "gql")]
struct StatementFocus<'a> {
    session: &'a SessionInner,
    previous: Option<String>,
}

#[cfg(feature = "gql")]
impl Drop for StatementFocus<'_> {
    fn drop(&mut self) {
        *self.session.statement_graph.lock() = self.previous.take();
    }
}

/// A statement that reads at an epoch: the session's viewing epoch until this drops, when it
/// goes back to the one before.
#[cfg(feature = "gql")]
struct EpochFocus<'a> {
    session: &'a SessionInner,
    previous: Option<EpochId>,
}

#[cfg(feature = "gql")]
impl Drop for EpochFocus<'_> {
    fn drop(&mut self) {
        *self.session.viewing_epoch_override.lock() = self.previous;
    }
}

/// How a statement writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlanWrites {
    /// Whether it writes at all, in its own graph or in another one a
    /// stored procedure body's `USE` names: it runs as a write, in a
    /// transaction, refused where the session may not write.
    any: bool,
    /// Whether it writes the graph it runs on, which needs a write grant for
    /// that graph: a write in its plan, or a call of a stored procedure whose
    /// body, without a `USE` of its own, writes.
    own_graph: bool,
}

impl PlanWrites {
    /// How the statement with the plan `root` writes. Only the LPG languages
    /// ask.
    #[cfg(lpg_language)]
    fn of(root: &crate::query::plan::LogicalOperator) -> Self {
        Self {
            any: root.has_mutations(),
            own_graph: root.writes_its_graph(),
        }
    }
}

impl From<bool> for PlanWrites {
    /// A statement that writes its own graph, or nothing.
    fn from(writes: bool) -> Self {
        Self {
            any: writes,
            own_graph: writes,
        }
    }
}

/// What a session does once the change of a schema statement is applied.
#[cfg(feature = "gql")]
enum AfterSchemaChange {
    /// Nothing.
    Nothing,
    /// Leaves the schema of this name, dropped, if it is the session's.
    LeaveSchema(String),
    /// Converts the lists that the builds of the new vector indexes on `label`
    /// met, on these properties: they were written after the conversion before.
    #[cfg(feature = "vector-index")]
    ConvertLists {
        /// The indexes' label.
        label: String,
        /// Their properties.
        properties: Vec<String>,
    },
}

#[cfg(feature = "gql")]
impl AfterSchemaChange {
    /// The conversion of the lists on `label` and `properties`: nothing when
    /// no build met a list.
    fn convert_lists(label: String, properties: Vec<String>) -> Self {
        #[cfg(feature = "vector-index")]
        if !properties.is_empty() {
            return Self::ConvertLists { label, properties };
        }
        let _ = (label, properties);
        Self::Nothing
    }
}

/// What `DROP INDEX` did with one definition of the name in the active graph.
#[cfg(feature = "gql")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NamedDrop {
    /// The active graph has no index of it.
    NotHere,
    /// The drop of the active graph's index is in the change.
    Dropped,
    /// The active graph's index stays: another name stands for it (hash or B-tree only).
    KeptForAnotherName,
}

/// Parses a DDL default-value literal string into a [`Value`].
///
/// Handles string literals (single- or double-quoted), integers, floats,
/// decimals (spelled with the suffix `M`), booleans (`true`/`false`), and
/// `NULL`.
#[cfg(feature = "gql")]
fn parse_default_literal(text: &str) -> Value {
    if text.eq_ignore_ascii_case("null") {
        return Value::Null;
    }
    if text.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if text.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    // String literal: strip surrounding quotes
    if (text.starts_with('\'') && text.ends_with('\''))
        || (text.starts_with('"') && text.ends_with('"'))
    {
        return Value::String(text[1..text.len() - 1].into());
    }
    if let Some(decimal) = text
        .strip_suffix('M')
        .and_then(|digits| grafeo_common::types::Decimal::parse(digits).ok())
    {
        return Value::Decimal(decimal);
    }
    // Try integer, then float
    if let Ok(i) = text.parse::<i64>() {
        return Value::Int64(i);
    }
    if let Ok(f) = text.parse::<f64>() {
        return Value::Float64(f);
    }
    // Fallback: treat as string
    Value::String(text.into())
}

/// Properties as a declaration states them, whatever their order.
#[cfg(feature = "gql")]
fn declared_properties(properties: &[crate::catalog::TypedProperty]) -> Vec<String> {
    let mut declared: Vec<String> = properties.iter().map(|p| format!("{p:?}")).collect();
    declared.sort_unstable();
    declared
}

/// Whether two lists hold the same names, whatever their order.
#[cfg(feature = "gql")]
fn same_names(first: &[String], second: &[String]) -> bool {
    let sorted = |names: &[String]| {
        let mut names = names.to_vec();
        grafeo_common::utils::sorting::sort_rarely_by(&mut names, Ord::cmp);
        names
    };
    sorted(first) == sorted(second)
}

/// The error of a second, different declaration of a type's name.
#[cfg(feature = "gql")]
fn other_declaration(kind: &str, name: &str) -> grafeo_common::utils::error::Error {
    use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};
    let short = crate::catalog::unqualified(name);
    Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        format!(
            "{kind} '{short}' is already declared differently: a name stands for one type \
             across graph types, so declare it the same way or use another name"
        ),
    ))
}

/// What a status line adds for the types a statement dropped with their graph type.
#[cfg(feature = "gql")]
fn types_gone(gone: &[String]) -> String {
    if gone.is_empty() {
        String::new()
    } else {
        format!(", and its types {}", gone.join(", "))
    }
}

/// The catalog's property for a property definition of a type DDL statement,
/// with its default value.
///
/// # Errors
///
/// A semantic error when the catalog refuses the type (one that nests too
/// many `LIST<...>` levels).
#[cfg(feature = "gql")]
fn typed_property(
    definition: &grafeo_adapters::query::gql::ast::PropertyDefinition,
) -> Result<crate::catalog::TypedProperty> {
    use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

    let data_type = crate::catalog::PropertyDataType::from_type_name(&definition.data_type)
        .map_err(|e| Error::from(QueryError::new(QueryErrorKind::Semantic, e.to_string())))?;
    Ok(crate::catalog::TypedProperty {
        name: definition.name.clone(),
        data_type,
        nullable: definition.nullable,
        default_value: definition
            .default_value
            .as_ref()
            .map(|s| parse_default_literal(s)),
    })
}

/// Adds the properties of a later occurrence of node type `type_name` in a
/// graph type to those of the earlier ones: a property declared in several
/// is NOT NULL when one declares it so, and keeps the first default value.
/// One property declared with two types is an error naming both.
#[cfg(feature = "gql")]
fn merge_occurrence(
    into: &mut Vec<crate::catalog::TypedProperty>,
    more: Vec<crate::catalog::TypedProperty>,
    type_name: &str,
) -> Result<()> {
    use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

    for property in more {
        match into.iter_mut().find(|known| known.name == property.name) {
            Some(known) if known.data_type != property.data_type => {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    format!(
                        "node type '{type_name}' declares property '{}' as {} and as {}",
                        property.name, known.data_type, property.data_type
                    ),
                )));
            }
            Some(known) => {
                known.nullable &= property.nullable;
                if known.default_value.is_none() {
                    known.default_value = property.default_value;
                }
            }
            None => into.push(property),
        }
    }
    crate::catalog::TypedProperty::check_list_levels(into.as_slice())
        .map_err(|e| Error::from(QueryError::new(QueryErrorKind::Semantic, e.to_string())))
}

/// The error of patterns of one edge type that its one definition cannot hold.
#[cfg(feature = "gql")]
fn unsupported_edge_patterns(name: &str, what: &str) -> grafeo_common::utils::error::Error {
    use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};
    let short = crate::catalog::unqualified(name);
    Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        format!(
            "edge type '{short}' appears in this graph type with {what}, which is not supported \
             yet: its patterns must have the same properties and may differ on one side only"
        ),
    ))
}

/// Adds the endpoints of a later pattern of edge type `name` to those of the earlier ones. The
/// catalog holds a list of sources and a list of targets, each of one with each of the other,
/// so the two lists together must state no pair that no pattern did: `(:A)-[:E]->(:B)` with
/// `(:C)-[:E]->(:D)` would accept `A` to `D`, and fails.
#[cfg(feature = "gql")]
fn merge_endpoints(
    name: &str,
    sources: &mut Vec<String>,
    targets: &mut Vec<String>,
    more_sources: &[String],
    more_targets: &[String],
) -> Result<()> {
    let both = |first: &[String], second: &[String]| {
        let mut names = first.to_vec();
        for name in second {
            if !names.contains(name) {
                names.push(name.clone());
            }
        }
        names
    };
    let all_sources = both(sources, more_sources);
    let all_targets = both(targets, more_targets);
    let stated = |source: &String, target: &String| {
        (sources.contains(source) && targets.contains(target))
            || (more_sources.contains(source) && more_targets.contains(target))
    };
    if !all_sources
        .iter()
        .all(|source| all_targets.iter().all(|target| stated(source, target)))
    {
        return Err(unsupported_edge_patterns(
            name,
            "endpoints that differ on both sides",
        ));
    }
    *sources = all_sources;
    *targets = all_targets;
    Ok(())
}

/// The catalog's properties for the property definitions of one node or
/// edge type in a type DDL statement, with their default values.
///
/// # Errors
///
/// A semantic error when the catalog refuses a property's type (one that
/// nests too many `LIST<...>` levels), or the types nest more `LIST<...>`
/// levels in all than the type's catalog record holds.
#[cfg(feature = "gql")]
fn typed_properties(
    definitions: &[grafeo_adapters::query::gql::ast::PropertyDefinition],
) -> Result<Vec<crate::catalog::TypedProperty>> {
    use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

    let properties = definitions
        .iter()
        .map(typed_property)
        .collect::<Result<Vec<_>>>()?;
    crate::catalog::TypedProperty::check_list_levels(&properties)
        .map_err(|e| Error::from(QueryError::new(QueryErrorKind::Semantic, e.to_string())))?;
    Ok(properties)
}

/// How a session's queries are planned, from the database's configuration.
#[cfg(query_language)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct PlanOptions {
    /// Whether to use factorized execution for multi-hop queries.
    #[cfg(lpg_language)]
    pub factorized_execution: bool,
    /// Whether queries without `ORDER BY` return their rows in random order
    /// (the `shuffle_unordered` test option).
    pub shuffle_unordered: bool,
    /// The planner rules queries are planned with: all of them, unless a test
    /// turns some off (see [`Session::set_planner_rules`]).
    pub rules: crate::query::optimizer::PlannerRules,
    /// The bytes one path search may hold (`Config::path_search_budget`).
    pub path_search_budget: usize,
    /// The statement and name lengths the parsers accept (`Config::parse_limits`).
    pub parse_limits: grafeo_adapters::query::limits::ParseLimits,
    /// The path expansions one statement may make (`Config::path_expansion_limit`).
    #[cfg(lpg_language)]
    pub path_expansion_limit: u64,
}

#[cfg(lpg_language)]
impl PlanOptions {
    /// Whether the planner executes factorized under `rules`: the database's setting and the
    /// rule.
    pub(crate) fn factorized_execution_under(
        &self,
        rules: crate::query::optimizer::PlannerRules,
    ) -> bool {
        self.factorized_execution
            && rules.has(crate::query::optimizer::PlannerRule::FactorizedExecution)
    }
}

/// Runtime configuration for creating a new session.
///
/// Groups the shared parameters passed to all session constructors, keeping
/// call sites readable and avoiding long argument lists.
pub(crate) struct SessionConfig {
    pub transaction_manager: Arc<TransactionManager>,
    /// Where the session lists the streams it opens, which `close()` empties (#712).
    #[cfg(feature = "gql")]
    pub slots: Arc<Slots>,
    pub query_cache: Arc<QueryCache>,
    pub catalog: Arc<Catalog>,
    #[cfg(lpg_language)]
    pub factorized_execution: bool,
    #[cfg(query_language)]
    pub shuffle_unordered: bool,
    pub graph_model: GraphModel,
    #[cfg(query_language)]
    pub query_timeout: Option<Duration>,
    pub max_property_size: Option<usize>,
    /// The bytes one path search may hold (`Config::path_search_budget`).
    #[cfg(query_language)]
    pub path_search_budget: usize,
    /// The statement and name lengths the parsers accept (`Config::parse_limits`).
    #[cfg(query_language)]
    pub parse_limits: grafeo_adapters::query::limits::ParseLimits,
    /// The path expansions one statement may make (`Config::path_expansion_limit`).
    #[cfg(lpg_language)]
    pub path_expansion_limit: u64,
    /// Buffer manager for memory-aware query execution.
    #[cfg(any(lpg_language, rdf_language))]
    pub buffer_manager: Option<Arc<grafeo_common::memory::buffer::BufferManager>>,
    /// The open's spill account, which bounds the queries' spill files.
    #[cfg(feature = "spill")]
    pub spill_account: Option<Arc<grafeo_core::execution::spill::SpillAccount>>,
    /// What one statement's operators may hold (`Config::with_query_memory_limit`).
    #[cfg(any(lpg_language, rdf_language))]
    pub query_memory_limit: Option<usize>,
    pub commit_counter: Arc<AtomicUsize>,
    pub gc_interval: usize,
    /// When true, the session permanently blocks all mutations.
    pub read_only: bool,
    /// The identity bound to this session (for permission checks).
    pub identity: crate::auth::Identity,
    /// Named graph projections shared with the database.
    #[cfg(lpg_language)]
    pub projections: Arc<
        parking_lot::RwLock<
            std::collections::HashMap<String, Arc<grafeo_core::graph::GraphProjection>>,
        >,
    >,
    /// The procedures registered on the database's configuration.
    #[cfg(query_language)]
    pub procedures: crate::procedures::RegisteredProcedures,
}

/// Whether a session runs the statements that start or end a transaction
/// (see [`Session::refuse_transaction_statements`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransactionStatements {
    /// They run: a session of its own.
    Allowed,
    /// They are refused: the session of a binding's transaction object.
    Refused,
    /// They are refused: the session of one call, which ends with it, so a transaction
    /// would too, and what follows would commit at once.
    OneCall,
}

/// What a session holds: its database's stores, catalog, logs and caches, and its own state.
/// It lives in the slot of a [`Session`], which the database's `close()` takes (#712).
pub(crate) struct SessionInner {
    /// The built-in store, which holds the named graphs (read it through
    /// [`root_store`](Self::root_store)), and the default graph's stores.
    stores: GraphStores,
    /// Schema and metadata catalog shared across sessions.
    catalog: Arc<Catalog>,
    /// RDF triple store (if RDF feature is enabled).
    #[cfg(feature = "triple-store")]
    rdf_store: Arc<RdfStore>,
    /// Transaction manager.
    transaction_manager: Arc<TransactionManager>,
    /// Query cache shared across sessions.
    query_cache: Arc<QueryCache>,
    /// The session's own plan cache, in front of the shared one.
    session_plans: crate::query::cache::SessionPlans,
    /// Where the session's streams are listed (#712).
    #[cfg(feature = "gql")]
    pub(crate) slots: Arc<Slots>,
    /// Current transaction ID (if any). Behind a Mutex so that GQL commands
    /// (`START TRANSACTION`, `COMMIT`, `ROLLBACK`) can manage transactions
    /// from within `execute(&self)`.
    current_transaction: parking_lot::Mutex<Option<TransactionId>>,
    /// When the current transaction began, which openCypher's `transaction`
    /// clocks (`date.transaction()`) read.
    transaction_started: parking_lot::Mutex<grafeo_common::types::Timestamp>,
    /// Whether the current transaction is read-only (blocks mutations).
    read_only_tx: parking_lot::Mutex<bool>,
    /// Whether the database itself is read-only (set at open time, never changes).
    /// When true, `read_only_tx` is always true regardless of transaction flags.
    db_read_only: bool,
    /// The identity bound to this session (determines permission level),
    /// shared with the planning of its statements.
    identity: Arc<crate::auth::Identity>,
    /// Whether the session is in auto-commit mode.
    auto_commit: bool,
    /// How the session's queries are planned.
    #[cfg(query_language)]
    plan_options: PlanOptions,
    /// The graph data model this session operates on.
    graph_model: GraphModel,
    /// Maximum time a query may run before being cancelled.
    #[cfg(query_language)]
    query_timeout: Option<Duration>,
    /// Maximum size in bytes for a single property value.
    max_property_size: Option<usize>,
    /// Buffer manager for memory-aware execution: the operators' grants.
    #[cfg(any(lpg_language, rdf_language))]
    buffer_manager: Option<Arc<grafeo_common::memory::buffer::BufferManager>>,
    /// The open's spill account, which bounds the queries' spill files.
    #[cfg(feature = "spill")]
    spill_account: Option<Arc<grafeo_core::execution::spill::SpillAccount>>,
    /// What one statement's operators may hold, per open (None: the global limit).
    #[cfg(any(lpg_language, rdf_language))]
    query_memory_limit: Option<usize>,
    /// Shared commit counter for triggering auto-GC.
    commit_counter: Arc<AtomicUsize>,
    /// GC every N commits (0 = disabled).
    gc_interval: usize,
    /// The WAL this session's commits write their groups to (`None`
    /// without a WAL).
    #[cfg(feature = "wal")]
    wal: Option<Arc<grafeo_storage::wal::Wal>>,
    /// CDC log for change tracking.
    #[cfg(feature = "cdc")]
    cdc_log: Arc<crate::cdc::CdcLog>,
    /// Whether this session's commits report their changes to `cdc_log`.
    #[cfg(feature = "cdc")]
    records_cdc: bool,
    /// Current graph name (for multi-graph USE GRAPH support). None = default graph.
    current_graph: parking_lot::Mutex<Option<String>>,
    /// The graph the statement being run is focused on (`USE g <statement>`),
    /// which it reads and writes in place of `current_graph` (see
    /// [`focus_statement`](Self::focus_statement)). None outside one.
    statement_graph: parking_lot::Mutex<Option<String>>,
    /// Current schema name (ISO/IEC 39075 Section 4.7.3: independent from session graph).
    /// None = "not set" (uses default schema).
    current_schema: parking_lot::Mutex<Option<String>>,
    /// Home schema and graph (ISO/IEC 39075 Section 4.7.3): what the session
    /// started in and SESSION RESET returns to, unchanged by USE and SESSION SET.
    /// None = default.
    home_schema: Option<String>,
    home_graph: Option<String>,
    /// Session time zone override.
    time_zone: parking_lot::Mutex<Option<String>>,
    /// Session-level parameters (SET PARAMETER).
    session_params:
        parking_lot::Mutex<std::collections::HashMap<String, grafeo_common::types::Value>>,
    /// Override epoch for time-travel queries (None = use transaction/current epoch).
    viewing_epoch_override: parking_lot::Mutex<Option<EpochId>>,
    /// Savepoints within the current transaction.
    savepoints: parking_lot::Mutex<Vec<SavepointState>>,
    /// The statements of the open transaction that hold a claim mark now (they nest: a write
    /// of several statements runs its statements inside its own). The claim log is kept while
    /// one does or a savepoint is open.
    statement_marks: std::sync::atomic::AtomicUsize,
    /// The statements of this session running now (they nest: a write of several statements,
    /// a procedure's body). A transaction the database gave up on is rolled back only while
    /// none runs, so no statement restores its savepoint after that rollback.
    running_statements: std::sync::atomic::AtomicUsize,
    /// Whether the open transaction is an explicit one, not a statement's own: only an
    /// explicit one is rolled back when the database gives up on it (a statement's own ends
    /// with its statement).
    explicit_transaction: std::sync::atomic::AtomicBool,
    /// The notice of the commit that just crossed the snapshot retention limit while only
    /// readers that cannot expire held the oldest epoch, for the statement that made it.
    limit_notice: parking_lot::Mutex<Option<crate::transaction::HeldPastLimit>>,
    /// The error of the open transaction the database gave up on: its snapshot expired
    /// (`GRAFEO-T012`), or it lost a key or MERGE claim (`GRAFEO-T001`). It was rolled back
    /// at that error, and every call fails with it until `ROLLBACK`, which clears it, or
    /// `COMMIT`, which clears it and fails with it.
    failed: parking_lot::Mutex<Option<grafeo_common::utils::error::TransactionError>>,
    /// The catalog's rules as the open transaction began: a commit that finds them
    /// changed checks its writes again.
    rules_at_begin: std::sync::atomic::AtomicU64,
    /// The open transaction's own view of the catalog, from its first schema statement.
    pending_schema: parking_lot::Mutex<Option<pending_schema::PendingSchema>>,
    /// Nesting depth for nested transactions (0 = outermost).
    /// Nested `START TRANSACTION` creates an auto-savepoint; nested `COMMIT`
    /// releases it, nested `ROLLBACK` rolls back to it.
    transaction_nesting_depth: parking_lot::Mutex<u32>,
    /// The epoch the last commit of this session published its changes
    /// at: `None` before one, and for a commit that wrote nothing.
    last_commit_epoch: parking_lot::Mutex<Option<EpochId>>,
    /// Whether the statements that start or end a transaction (`START
    /// TRANSACTION`, `COMMIT`, `ROLLBACK`) are refused, as they are in the
    /// session of a binding's transaction object, which ends with its own
    /// commit or rollback call. See
    /// [`refuse_transaction_statements`](Self::refuse_transaction_statements).
    transaction_statements: TransactionStatements,
    /// What the current transaction changed, in every graph it wrote: its
    /// writers record into it, and its commit, rollback and savepoints work
    /// from it.
    changes: parking_lot::Mutex<Option<Arc<crate::transaction::TransactionChanges>>>,
    /// Count of active `ResultStream`s pinned to this session. Commit and
    /// rollback block while any streams are outstanding so mid-iteration
    /// snapshots are not invalidated. Shared with the owned streams, which
    /// outlive the borrow of the session.
    active_streams: Arc<AtomicUsize>,
    /// Set when the session is dropped: an owned stream still open then
    /// fails on its next pull, as the drop rolled its transaction back.
    ended: Arc<std::sync::atomic::AtomicBool>,
    /// Shared metrics registry (populated when the `metrics` feature is enabled).
    #[cfg(feature = "metrics")]
    pub(crate) metrics: Option<Arc<crate::metrics::MetricsRegistry>>,
    /// Transaction start time for duration tracking.
    #[cfg(feature = "metrics")]
    tx_start_time: parking_lot::Mutex<Option<Instant>>,
    /// Named graph projections shared with the database.
    #[cfg(lpg_language)]
    projections: Arc<
        parking_lot::RwLock<
            std::collections::HashMap<String, Arc<grafeo_core::graph::GraphProjection>>,
        >,
    >,
    /// The procedures registered on the database's configuration, which `CALL`
    /// calls beside the built-in ones.
    #[cfg(query_language)]
    procedures: crate::procedures::RegisteredProcedures,
    /// The warning probe the tests set (see [`ProbeStage`]).
    #[cfg(feature = "testing-warning-probe")]
    warning_probe: parking_lot::Mutex<Option<ProbeStage>>,
}

/// One of a session's counts, held while it lives, unwinding included: a statement of the open
/// transaction holding a claim mark (`statement_marks`), or a statement running
/// (`running_statements`).
struct HeldCount<'a>(&'a std::sync::atomic::AtomicUsize);

impl<'a> HeldCount<'a> {
    fn new(marks: &'a std::sync::atomic::AtomicUsize) -> Self {
        marks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self(marks)
    }
}

impl Drop for HeldCount<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A savepoint: its name, and how far the transaction's changes reached
/// when it was taken, in every graph at once.
#[derive(Clone)]
struct SavepointState {
    name: String,
    /// The position in the transaction's change set.
    mark: grafeo_common::change::ChangeMark,
    /// The same boundary in the transaction's conflict claims.
    claims: crate::transaction::ClaimMark,
    /// How many schema ops the transaction had queued.
    schema_ops: usize,
}

impl SessionInner {
    /// Creates a session that reads and writes `store`. A build with the
    /// triple store uses `with_rdf_store` instead.
    #[cfg(not(feature = "triple-store"))]
    pub(crate) fn with_store(store: Arc<RowGroupStore>, cfg: SessionConfig) -> Self {
        let graph_store = Arc::clone(&store) as Arc<dyn GraphStore>;
        let graph_store_mut = Some(Arc::clone(&store) as Arc<dyn GraphBackend>);
        Self {
            stores: GraphStores {
                root: Some(store),
                graph_store,
                graph_store_mut,
                pending_graphs: Arc::default(),
            },
            catalog: cfg.catalog,
            transaction_manager: cfg.transaction_manager,
            session_plans: crate::query::cache::SessionPlans::new(Arc::clone(&cfg.query_cache)),
            query_cache: cfg.query_cache,
            #[cfg(feature = "gql")]
            slots: cfg.slots,
            current_transaction: parking_lot::Mutex::new(None),
            transaction_started: parking_lot::Mutex::new(grafeo_common::types::Timestamp::now()),
            read_only_tx: parking_lot::Mutex::new(cfg.read_only),
            db_read_only: cfg.read_only,
            identity: Arc::new(cfg.identity),
            auto_commit: true,
            #[cfg(query_language)]
            plan_options: PlanOptions {
                #[cfg(lpg_language)]
                factorized_execution: cfg.factorized_execution,
                shuffle_unordered: cfg.shuffle_unordered,
                rules: crate::query::optimizer::PlannerRules::all(),
                path_search_budget: cfg.path_search_budget,
                parse_limits: cfg.parse_limits,
                #[cfg(lpg_language)]
                path_expansion_limit: cfg.path_expansion_limit,
            },
            graph_model: cfg.graph_model,
            #[cfg(query_language)]
            query_timeout: cfg.query_timeout,
            max_property_size: cfg.max_property_size,
            #[cfg(any(lpg_language, rdf_language))]
            buffer_manager: cfg.buffer_manager,
            #[cfg(feature = "spill")]
            spill_account: cfg.spill_account,
            #[cfg(any(lpg_language, rdf_language))]
            query_memory_limit: cfg.query_memory_limit,
            commit_counter: cfg.commit_counter,
            gc_interval: cfg.gc_interval,
            #[cfg(feature = "wal")]
            wal: None,
            #[cfg(feature = "cdc")]
            cdc_log: Arc::new(crate::cdc::CdcLog::new()),
            #[cfg(feature = "cdc")]
            records_cdc: false,
            current_graph: parking_lot::Mutex::new(None),
            statement_graph: parking_lot::Mutex::new(None),
            current_schema: parking_lot::Mutex::new(None),
            home_schema: None,
            home_graph: None,
            time_zone: parking_lot::Mutex::new(None),
            session_params: parking_lot::Mutex::new(std::collections::HashMap::new()),
            viewing_epoch_override: parking_lot::Mutex::new(None),
            savepoints: parking_lot::Mutex::new(Vec::new()),
            statement_marks: std::sync::atomic::AtomicUsize::new(0),
            running_statements: std::sync::atomic::AtomicUsize::new(0),
            explicit_transaction: std::sync::atomic::AtomicBool::new(false),
            limit_notice: parking_lot::Mutex::new(None),
            failed: parking_lot::Mutex::new(None),
            rules_at_begin: std::sync::atomic::AtomicU64::new(0),
            pending_schema: parking_lot::Mutex::new(None),
            transaction_nesting_depth: parking_lot::Mutex::new(0),
            last_commit_epoch: parking_lot::Mutex::new(None),
            transaction_statements: TransactionStatements::Allowed,
            changes: parking_lot::Mutex::new(None),
            active_streams: Arc::new(AtomicUsize::new(0)),
            ended: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "metrics")]
            metrics: None,
            #[cfg(feature = "metrics")]
            tx_start_time: parking_lot::Mutex::new(None),
            #[cfg(lpg_language)]
            projections: cfg.projections,
            #[cfg(query_language)]
            procedures: cfg.procedures,
            #[cfg(feature = "testing-warning-probe")]
            warning_probe: parking_lot::Mutex::new(None),
        }
    }

    /// The session's built-in store: the default graph's store, which holds
    /// the named graphs; `None` on a backend of one's own.
    fn root_store(&self) -> Option<Arc<RowGroupStore>> {
        self.stores.root.as_ref().map(Arc::clone)
    }

    /// The named graph with storage key `key`: `None` when there is none, as
    /// on a backend of one's own, which holds no named graphs.
    fn named_graph(&self, key: &str) -> Option<Arc<RowGroupStore>> {
        self.stores.named_graph(key)
    }

    /// The built-in store, for a feature only it has (`what`): an error on
    /// a backend of one's own.
    ///
    /// # Errors
    ///
    /// On a session on a backend of one's own.
    #[cfg(feature = "gql")]
    fn require_root_store(&self, what: &str) -> Result<Arc<RowGroupStore>> {
        self.root_store().ok_or_else(|| {
            grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(format!(
                    "{what} needs the built-in store: a database on a backend of its own has none"
                )),
            )
        })
    }

    /// The session's WAL, if it logs its writes.
    #[cfg(feature = "wal")]
    fn wal(&self) -> Option<&Arc<grafeo_storage::wal::Wal>> {
        self.wal.as_ref()
    }

    /// Whether this session's commits read what their writes did after
    /// they are applied: when they log them to the WAL or report them to
    /// change data capture.
    fn reads_committed_rows(&self) -> bool {
        #[cfg(feature = "wal")]
        let wal = self.wal.is_some();
        #[cfg(not(feature = "wal"))]
        let wal = false;
        #[cfg(feature = "cdc")]
        let cdc = self.records_cdc;
        #[cfg(not(feature = "cdc"))]
        let cdc = false;
        wal || cdc
    }

    /// Turns the session's own plan cache off, for a session of one call: it ends before a
    /// repeat could hit it. Its statements read the shared cache.
    pub(crate) fn turn_off_session_plans(&mut self) {
        self.session_plans.turn_off();
    }

    /// Sets the WAL for this session (shared with the database).
    ///
    /// Each commit writes one group: the records of its change set (see
    /// `database::wal_log`), its RDF triples included.
    #[cfg(feature = "wal")]
    pub(crate) fn set_wal(&mut self, wal: Arc<grafeo_storage::wal::Wal>) {
        self.wal = Some(wal);
    }

    /// Writes the WAL group of the commit `commit` of `transaction_id` from
    /// what it changed, when the session logs (see
    /// [`wal_log::write_commit`](crate::database::wal_log::write_commit)).
    ///
    /// # Errors
    ///
    /// As `write_commit`: the commit is taken back, or ends without
    /// completing when its outcome is unknown.
    #[cfg(feature = "wal")]
    fn write_commit_group<'a>(
        &self,
        commit: crate::transaction::CommitGuard<'a>,
        transaction_id: TransactionId,
        changes: Option<&crate::transaction::TransactionChanges>,
        schema: &[crate::transaction::QueuedSchemaOp],
    ) -> Result<(
        crate::transaction::CommitGuard<'a>,
        Option<crate::database::wal_log::Logged>,
    )> {
        // A session that reports to change data capture reserves its
        // commit's timestamps with its group, under the commit lock.
        #[cfg(feature = "cdc")]
        let clock = self.records_cdc.then(|| self.cdc_log.clock().as_ref());
        #[cfg(not(feature = "cdc"))]
        let clock = None;
        match (self.wal(), changes) {
            (Some(wal), Some(changes)) => crate::database::wal_log::write_commit(
                wal,
                commit,
                transaction_id,
                changes,
                schema,
                grafeo_common::storage::log_record::Origin::Transaction,
                clock,
            ),
            _ => Ok((commit, None)),
        }
    }

    /// Sets the CDC log for this session (shared with the database): each
    /// commit reports the changes of its change set to it when it is
    /// published (see `CdcLog::record_commit`).
    #[cfg(feature = "cdc")]
    pub(crate) fn set_cdc_log(&mut self, cdc_log: Arc<crate::cdc::CdcLog>) {
        self.cdc_log = cdc_log;
        self.records_cdc = true;
    }

    /// Sets the metrics registry for this session (shared with the database).
    #[cfg(feature = "metrics")]
    pub(crate) fn set_metrics(&mut self, metrics: Arc<crate::metrics::MetricsRegistry>) {
        self.metrics = Some(metrics);
    }

    /// Creates a session on a backend of one's own (`GrafeoDB::with_store`,
    /// `with_read_store`): its reads read `read_store`, its writes apply in
    /// `write_store` through the store contract, in transactions the
    /// backend opens, commits and rolls back. It has no named graphs and no
    /// indexes of the built-in store.
    ///
    /// # Errors
    ///
    /// Returns an error if the internal arena allocation fails (out of memory).
    pub(crate) fn with_external_store(
        read_store: Arc<dyn GraphStore>,
        write_store: Option<Arc<dyn GraphBackend>>,
        cfg: SessionConfig,
    ) -> Result<Self> {
        Ok(Self {
            stores: GraphStores {
                root: None,
                graph_store: read_store,
                graph_store_mut: write_store,
                pending_graphs: Arc::default(),
            },
            catalog: cfg.catalog,
            #[cfg(feature = "triple-store")]
            rdf_store: Arc::new(RdfStore::new()),
            transaction_manager: cfg.transaction_manager,
            session_plans: crate::query::cache::SessionPlans::new(Arc::clone(&cfg.query_cache)),
            query_cache: cfg.query_cache,
            #[cfg(feature = "gql")]
            slots: cfg.slots,
            current_transaction: parking_lot::Mutex::new(None),
            transaction_started: parking_lot::Mutex::new(grafeo_common::types::Timestamp::now()),
            read_only_tx: parking_lot::Mutex::new(cfg.read_only),
            db_read_only: cfg.read_only,
            identity: Arc::new(cfg.identity),
            auto_commit: true,
            #[cfg(query_language)]
            plan_options: PlanOptions {
                #[cfg(lpg_language)]
                factorized_execution: cfg.factorized_execution,
                shuffle_unordered: cfg.shuffle_unordered,
                rules: crate::query::optimizer::PlannerRules::all(),
                path_search_budget: cfg.path_search_budget,
                parse_limits: cfg.parse_limits,
                #[cfg(lpg_language)]
                path_expansion_limit: cfg.path_expansion_limit,
            },
            graph_model: cfg.graph_model,
            #[cfg(query_language)]
            query_timeout: cfg.query_timeout,
            max_property_size: cfg.max_property_size,
            #[cfg(any(lpg_language, rdf_language))]
            buffer_manager: cfg.buffer_manager,
            #[cfg(feature = "spill")]
            spill_account: cfg.spill_account,
            #[cfg(any(lpg_language, rdf_language))]
            query_memory_limit: cfg.query_memory_limit,
            commit_counter: cfg.commit_counter,
            gc_interval: cfg.gc_interval,
            #[cfg(feature = "wal")]
            wal: None,
            #[cfg(feature = "cdc")]
            cdc_log: Arc::new(crate::cdc::CdcLog::new()),
            #[cfg(feature = "cdc")]
            records_cdc: false,
            current_graph: parking_lot::Mutex::new(None),
            statement_graph: parking_lot::Mutex::new(None),
            current_schema: parking_lot::Mutex::new(None),
            home_schema: None,
            home_graph: None,
            time_zone: parking_lot::Mutex::new(None),
            session_params: parking_lot::Mutex::new(std::collections::HashMap::new()),
            viewing_epoch_override: parking_lot::Mutex::new(None),
            savepoints: parking_lot::Mutex::new(Vec::new()),
            statement_marks: std::sync::atomic::AtomicUsize::new(0),
            running_statements: std::sync::atomic::AtomicUsize::new(0),
            explicit_transaction: std::sync::atomic::AtomicBool::new(false),
            limit_notice: parking_lot::Mutex::new(None),
            failed: parking_lot::Mutex::new(None),
            rules_at_begin: std::sync::atomic::AtomicU64::new(0),
            pending_schema: parking_lot::Mutex::new(None),
            transaction_nesting_depth: parking_lot::Mutex::new(0),
            last_commit_epoch: parking_lot::Mutex::new(None),
            transaction_statements: TransactionStatements::Allowed,
            changes: parking_lot::Mutex::new(None),
            active_streams: Arc::new(AtomicUsize::new(0)),
            ended: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "metrics")]
            metrics: None,
            #[cfg(feature = "metrics")]
            tx_start_time: parking_lot::Mutex::new(None),
            #[cfg(lpg_language)]
            projections: cfg.projections,
            #[cfg(query_language)]
            procedures: cfg.procedures,
            #[cfg(feature = "testing-warning-probe")]
            warning_probe: parking_lot::Mutex::new(None),
        })
    }

    #[must_use]
    pub(crate) fn graph_model(&self) -> GraphModel {
        self.graph_model
    }

    // === Session State Management ===

    pub(crate) fn use_graph(&self, name: &str) {
        *self.current_graph.lock() = Some(name.to_string());
    }

    #[must_use]
    pub(crate) fn current_graph(&self) -> Option<String> {
        self.current_graph.lock().clone()
    }

    pub(crate) fn set_schema(&self, name: &str) {
        *self.current_schema.lock() = Some(name.to_string());
    }

    #[must_use]
    pub(crate) fn current_schema(&self) -> Option<String> {
        self.current_schema.lock().clone()
    }

    /// Sets the home schema and graph (`None` = default), which `HOME_SCHEMA`
    /// and `HOME_GRAPH` return.
    pub(crate) fn set_home(&mut self, schema: Option<String>, graph: Option<String>) {
        self.home_schema = schema;
        self.home_graph = graph;
    }

    /// Computes the effective storage key for a graph, accounting for schema context.
    ///
    /// Per ISO/IEC 39075 Section 17.2, graphs resolve relative to the current schema.
    /// Uses `/` as separator since it is invalid in GQL identifiers.
    fn effective_graph_key(&self, graph_name: &str) -> String {
        let schema = self.current_schema.lock().clone();
        match schema {
            Some(s) => format!("{s}/{graph_name}"),
            None => graph_name.to_string(),
        }
    }

    /// Computes the effective storage key for a type, accounting for schema context.
    ///
    /// Mirrors `effective_graph_key()`: types resolve relative to the current schema.
    #[cfg(any(feature = "gql", feature = "sql-pgq"))]
    fn effective_type_key(&self, type_name: &str) -> String {
        let schema = self.current_schema.lock().clone();
        match schema {
            Some(s) => format!("{s}/{type_name}"),
            None => type_name.to_string(),
        }
    }

    /// A graph that has the graph type with the key `graph_type` in `catalog` as its type,
    /// which keeps the graph type from being dropped (ISO/IEC 39075:2024 12.7,
    /// Syntax Rule 6). The binding a dropped graph left behind does not count.
    fn graph_typed_by(&self, catalog: &Catalog, graph_type: &str) -> Option<String> {
        catalog
            .all_graph_type_bindings()
            .into_iter()
            .filter(|(graph, bound)| bound == graph_type && self.named_graph(graph).is_some())
            .map(|(graph, _)| graph)
            .min()
    }

    /// The error that refuses to drop `graph_type`, the type of `graph`.
    #[cfg(any(feature = "gql", feature = "sql-pgq"))]
    fn graph_type_in_use(graph_type: &str, graph: &str) -> grafeo_common::utils::error::Error {
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};
        Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "graph type '{graph_type}' is the type of graph '{graph}': drop the graph first"
            ),
        ))
    }

    /// Refuses to drop the definition of a node or edge type, `type_key` in the catalog, that a
    /// closed graph type a graph is bound to lists, whether or not the graph holds any of it: the
    /// closed type would go on naming a type that no longer says what it allows. `ALTER GRAPH
    /// TYPE ... DROP` takes it out first, and checks the data.
    ///
    /// # Errors
    ///
    /// A semantic error naming the graph type and the graph, as `DROP GRAPH TYPE` has.
    #[cfg(feature = "gql")]
    fn refuse_drop_of_a_listed_type(
        &self,
        type_key: &str,
        name: &str,
        is_edge: bool,
    ) -> grafeo_common::utils::error::Result<()> {
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};
        let catalog = self.effective_catalog();
        for (graph, graph_type) in catalog.all_graph_type_bindings() {
            let Some(def) = catalog.get_graph_type_def(&graph_type) else {
                continue;
            };
            let listed = if is_edge {
                &def.allowed_edge_types
            } else {
                &def.allowed_node_types
            };
            if def.open
                || !listed.iter().any(|on| on == type_key)
                || self.named_graph(&graph).is_none()
            {
                continue;
            }
            let kind = if is_edge { "EDGE" } else { "NODE" };
            // Named as a statement in the schema writes them: the graph type lists only types of
            // its own schema, which is the one the type is dropped in.
            let (graph_type, graph) = (
                crate::catalog::unqualified(&graph_type),
                crate::catalog::unqualified(&graph),
            );
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "closed graph type '{graph_type}' of graph '{graph}' lists type '{name}': \
                     take it out first with ALTER GRAPH TYPE {graph_type} DROP {kind} TYPE {name}"
                ),
            )));
        }
        // A standalone type a graph type lists governs that graph type's graphs too (#764):
        // the graph type would go on naming a type that no longer exists.
        let standalone = if is_edge {
            catalog
                .get_edge_type_def(type_key)
                .is_some_and(|def| def.standalone)
        } else {
            catalog
                .get_node_type(type_key)
                .is_some_and(|def| def.standalone)
        };
        if !standalone {
            return Ok(());
        }
        let mut listing: Vec<String> = catalog
            .all_graph_type_defs()
            .into_iter()
            .filter(|def| {
                let listed = if is_edge {
                    &def.allowed_edge_types
                } else {
                    &def.allowed_node_types
                };
                !crate::catalog::is_current_graph_type(&def.name)
                    && listed.iter().any(|on| on == type_key)
            })
            .map(|def| def.name)
            .collect();
        listing.sort_unstable();
        let Some(graph_type) = listing.first() else {
            return Ok(());
        };
        let kind = if is_edge { "EDGE" } else { "NODE" };
        let graph_type = crate::catalog::unqualified(graph_type);
        Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "graph type '{graph_type}' lists type '{name}': take it out first with ALTER \
                 GRAPH TYPE {graph_type} DROP {kind} TYPE {name}"
            ),
        )))
    }

    /// Whether the node type (with `is_edge`, the edge type) stored as `type_key` stands on its
    /// own (#764): made by `CREATE NODE TYPE` or `CREATE EDGE TYPE`, so it stays a rule by its
    /// label when a graph type lists it. That is a type marked so, or one that no graph type
    /// lists, which only those statements leave (Cypher's `__current__` lists rules by label).
    /// `false` for a type that does not exist.
    #[cfg(feature = "gql")]
    fn stands_alone(&self, type_key: &str, is_edge: bool) -> bool {
        let catalog = self.effective_catalog();
        let Some(schema) = catalog.schema() else {
            return false;
        };
        if is_edge {
            catalog
                .get_edge_type_def(type_key)
                .is_some_and(|def| def.standalone || !schema.lists_edge_type(type_key))
        } else {
            catalog
                .get_node_type(type_key)
                .is_some_and(|def| def.standalone || !schema.lists_node_type(type_key))
        }
    }

    /// Adds to `change` the element types that `inline_types`, the body of the graph type
    /// `graph_type`, declare, and gives the names of the node types and of the edge types in it.
    /// One that `replaced`, the graph type before, alone lists may change.
    ///
    /// # Errors
    ///
    /// Types that contradict each other or one that exists, a reference to none, or a property
    /// type the catalog refuses.
    #[cfg(feature = "gql")]
    fn declare_inline_types(
        &self,
        inline_types: &[grafeo_adapters::query::gql::ast::InlineElementType],
        graph_type: &str,
        replaced: Option<&crate::catalog::GraphTypeDefinition>,
        change: &mut crate::transaction::StandaloneChange,
    ) -> Result<(Vec<String>, Vec<String>)> {
        use crate::catalog::{EdgeTypeDefinition, NodeTypeDefinition};
        use crate::database::catalog_records::{edge_type_record, node_type_record};
        use grafeo_adapters::query::gql::ast::InlineElementType;
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::CatalogRecord;
        use grafeo_common::utils::error::{Error, QueryError};

        let (mut node_types, mut edge_types) = (Vec::new(), Vec::new());
        // The properties of every inline element type, with their
        // default values, first, so a property type the catalog
        // refuses declares none of them.
        let mut inline_properties = inline_types
            .iter()
            .map(|inline| {
                let (InlineElementType::Node { properties, .. }
                | InlineElementType::Edge { properties, .. }) = inline;
                typed_properties(properties).map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        // A node type declared more than once (`(:City)-[:R]->(:City
        // {name STRING})`) is one type with the properties and key
        // labels of every occurrence, put at its first one. So is an
        // edge type, whose patterns must agree on its properties and
        // whose endpoints are those of every pattern.
        let mut key_labels: Vec<Vec<String>> = Vec::new();
        let mut first_occurrence: grafeo_common::utils::hash::FxHashMap<String, usize> =
            grafeo_common::utils::hash::FxHashMap::default();
        let mut edge_occurrences: grafeo_common::utils::hash::FxHashMap<
            String,
            (usize, Vec<String>, Vec<String>),
        > = grafeo_common::utils::hash::FxHashMap::default();
        for (index, inline) in inline_types.iter().enumerate() {
            let labels = match inline {
                InlineElementType::Node {
                    name,
                    key_labels: labels,
                    is_reference: false,
                    ..
                } => {
                    let name = self.effective_type_key(name);
                    if let Some(&first) = first_occurrence.get(&name) {
                        let more = inline_properties[index].take().unwrap_or_default();
                        let into = inline_properties[first].get_or_insert_default();
                        merge_occurrence(into, more, &name)?;
                        for label in labels {
                            if !key_labels[first].contains(label) {
                                key_labels[first].push(label.clone());
                            }
                        }
                    } else {
                        first_occurrence.insert(name, index);
                    }
                    labels.clone()
                }
                InlineElementType::Edge {
                    name,
                    key_labels: labels,
                    source_node_types,
                    target_node_types,
                    is_reference: false,
                    ..
                } => {
                    let name = self.effective_type_key(name);
                    if let Some((first, sources, targets)) = edge_occurrences.get_mut(&name) {
                        let more = inline_properties[index].take().unwrap_or_default();
                        let known = inline_properties[*first].as_deref().unwrap_or(&[]);
                        if declared_properties(known) != declared_properties(&more)
                            || !same_names(&key_labels[*first], labels)
                        {
                            return Err(unsupported_edge_patterns(&name, "different properties"));
                        }
                        merge_endpoints(
                            &name,
                            sources,
                            targets,
                            source_node_types,
                            target_node_types,
                        )?;
                    } else {
                        edge_occurrences.insert(
                            name,
                            (index, source_node_types.clone(), target_node_types.clone()),
                        );
                    }
                    labels.clone()
                }
                InlineElementType::Node { key_labels, .. }
                | InlineElementType::Edge { key_labels, .. } => key_labels.clone(),
            };
            key_labels.push(labels);
        }

        // GG03: Process inline element type entries. Per ISO/IEC 39075,
        // a bare `NODE TYPE Name` or `EDGE TYPE Name` inside a graph
        // type body is a reference; anything with a property block or
        // a KEY clause is an inline declaration, which registers or
        // replaces the type. See issue #316.
        for ((inline, typed_properties), key_labels) in
            inline_types.iter().zip(inline_properties).zip(&key_labels)
        {
            match inline {
                InlineElementType::Node {
                    name, is_reference, ..
                } => {
                    let inline_effective = self.effective_type_key(name);
                    if *is_reference {
                        // Reference: validate existence; declare nothing.
                        if self
                            .effective_catalog()
                            .get_node_type(&inline_effective)
                            .is_none()
                        {
                            return Err(Error::from(QueryError::invalid_reference(format!(
                                "Referenced node type '{inline_effective}' does not exist"
                            ))));
                        }
                    } else if let Some(typed_properties) = typed_properties {
                        // The key labels are also the type's parent
                        // types, as before they were stored.
                        let def = NodeTypeDefinition {
                            name: inline_effective.clone(),
                            properties: typed_properties,
                            constraints: self.effective_catalog().rules_on(&inline_effective),
                            parent_types: key_labels.clone(),
                            key_labels: key_labels.clone(),
                            standalone: self.stands_alone(&inline_effective, false),
                        };
                        let own = replaced
                            .is_some_and(|old| old.allowed_node_types.contains(&inline_effective));
                        if self.declares_node_type(&def, graph_type, own)? {
                            change.push(StandaloneOp::PutCatalog(CatalogRecord::NodeType(
                                node_type_record(&def),
                            )));
                        }
                    }
                    if !node_types.contains(&inline_effective) {
                        node_types.push(inline_effective);
                    }
                }
                InlineElementType::Edge {
                    name, is_reference, ..
                } => {
                    let inline_effective = self.effective_type_key(name);
                    if *is_reference {
                        if self
                            .effective_catalog()
                            .get_edge_type_def(&inline_effective)
                            .is_none()
                        {
                            return Err(Error::from(QueryError::invalid_reference(format!(
                                "Referenced edge type '{inline_effective}' does not exist"
                            ))));
                        }
                    } else if let Some(typed_properties) = typed_properties {
                        let (_, source_node_types, target_node_types) = edge_occurrences
                            .remove(&inline_effective)
                            .unwrap_or_default();
                        let def = EdgeTypeDefinition {
                            name: inline_effective.clone(),
                            properties: typed_properties,
                            constraints: Vec::new(),
                            source_node_types,
                            target_node_types,
                            key_labels: key_labels.clone(),
                            standalone: self.stands_alone(&inline_effective, true),
                        };
                        let own = replaced
                            .is_some_and(|old| old.allowed_edge_types.contains(&inline_effective));
                        if let Some(def) = self.declares_edge_type(def, graph_type, own)? {
                            change.push(StandaloneOp::PutCatalog(CatalogRecord::EdgeType(
                                edge_type_record(&def)?,
                            )));
                        }
                    }
                    if !edge_types.contains(&inline_effective) {
                        edge_types.push(inline_effective);
                    }
                }
            }
        }
        Ok((node_types, edge_types))
    }

    /// Adds to `change` the mark of each of `nodes` and `edges`, the types a graph type is about
    /// to list, that stands on its own unmarked (see [`stands_alone`](Self::stands_alone)) and
    /// that `change` does not put already: marked, it keeps applying by its label (#764).
    ///
    /// # Errors
    ///
    /// An edge type whose record would not fit (see `edge_type_record`).
    #[cfg(feature = "gql")]
    fn mark_standalone_types(
        &self,
        nodes: &[String],
        edges: &[String],
        change: &mut crate::transaction::StandaloneChange,
    ) -> Result<()> {
        use crate::database::catalog_records::{edge_type_record, node_type_record};
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::CatalogRecord;

        let puts = |change: &crate::transaction::StandaloneChange, is_edge: bool, name: &str| {
            change.ops().any(|op| match op {
                StandaloneOp::PutCatalog(CatalogRecord::NodeType(record)) => {
                    !is_edge && record.name == name
                }
                StandaloneOp::PutCatalog(CatalogRecord::EdgeType(record)) => {
                    is_edge && record.name == name
                }
                _ => false,
            })
        };
        let catalog = self.effective_catalog();
        for name in nodes {
            if let Some(mut def) = catalog.get_node_type(name).filter(|def| !def.standalone)
                && self.stands_alone(name, false)
                && !puts(change, false, name)
            {
                def.standalone = true;
                change.push(StandaloneOp::PutCatalog(CatalogRecord::NodeType(
                    node_type_record(&def),
                )));
            }
        }
        for name in edges {
            if let Some(mut def) = catalog
                .get_edge_type_def(name)
                .filter(|def| !def.standalone)
                && self.stands_alone(name, true)
                && !puts(change, true, name)
            {
                def.standalone = true;
                change.push(StandaloneOp::PutCatalog(CatalogRecord::EdgeType(
                    edge_type_record(&def)?,
                )));
            }
        }
        Ok(())
    }

    /// Returns the effective storage key for the current graph, accounting for schema.
    ///
    /// Combines `current_schema` and `current_graph` into a flat lookup key.
    fn active_graph_storage_key(&self) -> Option<String> {
        let graph = self.effective_graph();
        let schema = self.current_schema.lock().clone();
        graph_storage_key(schema.as_deref(), graph.as_deref())
    }

    /// The graph the statement being run reads and writes: the one its `USE`
    /// names, else the session's current graph.
    fn effective_graph(&self) -> Option<String> {
        self.statement_graph
            .lock()
            .clone()
            .or_else(|| self.current_graph.lock().clone())
    }

    /// Focuses the statement being run on `graph`, the graph its `USE` names
    /// (ISO/IEC 39075 use graph clause): until the returned guard drops, it
    /// reads and writes that graph in place of the session's current graph,
    /// which stays as it is. `None` leaves the statement on the current graph.
    ///
    /// # Errors
    ///
    /// An invalid reference when no graph has that name, and a permission
    /// error when the user may not read it.
    #[cfg(feature = "gql")]
    fn focus_statement(&self, graph: Option<&str>) -> Result<Option<StatementFocus<'_>>> {
        let Some(name) = graph else {
            return Ok(None);
        };
        planning::check_focus(
            &self.identity,
            &self.stores,
            self.current_schema().as_deref(),
            name,
        )?;
        let previous = self.statement_graph.lock().replace(name.to_string());
        Ok(Some(StatementFocus {
            session: self,
            previous,
        }))
    }

    /// Returns the graph store for the currently active graph: the session's
    /// default `graph_store` when no graph is selected, otherwise the named
    /// graph's store from the root store. Writes go through a transaction's
    /// recording (see [`GraphAccess::recording`]), which logs them and
    /// reports them to change data capture at commit.
    pub(crate) fn active_store(&self) -> Arc<dyn GraphStore> {
        self.store_for_key(self.active_graph_storage_key().as_deref())
    }

    /// The graph store for the graph with storage key `key` (see
    /// [`active_store`](Self::active_store)).
    fn store_for_key(&self, key: Option<&str>) -> Arc<dyn GraphStore> {
        self.stores.store_for_key(key)
    }

    /// The built-in store of the currently active graph (`None` on a
    /// backend of one's own): its indexes answer the index checks.
    fn active_lpg_store(&self) -> Option<Arc<RowGroupStore>> {
        self.stores
            .lpg_store(self.active_lpg_graph_key().as_deref())
    }

    /// The storage key of the graph [`active_lpg_store`](Self::active_lpg_store)
    /// writes to: the active graph, or `None` (the default graph) when no
    /// graph of that name exists, which is where writes then go.
    fn active_lpg_graph_key(&self) -> Option<String> {
        self.stores.written_key(self.active_graph_storage_key())
    }

    /// Resolves a graph name to a built-in store: `None` and `"default"`
    /// (and a name no graph has) resolve to the session's root store; `None`
    /// on a backend of one's own.
    fn resolve_store(&self, graph_name: &Option<String>) -> Option<Arc<RowGroupStore>> {
        match graph_name {
            Some(name) if !name.eq_ignore_ascii_case("default") => {
                self.named_graph(name).or_else(|| self.root_store())
            }
            _ => self.root_store(),
        }
    }

    pub(crate) fn set_time_zone(&self, tz: &str) -> Result<()> {
        use grafeo_common::types::TemporalComparison;
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        if TemporalComparison::parse_displacement(tz).is_none() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::InvalidTimeZoneDisplacement,
                format!(
                    "'{tz}' is not a time zone displacement: give a UTC offset such as \
                     '+01:00', '-05:30', 'Z' or 'UTC'"
                ),
            )));
        }
        *self.time_zone.lock() = Some(tz.to_string());
        Ok(())
    }

    /// Sets a time zone that already passed [`set_time_zone`](Self::set_time_zone)'s
    /// check (the database's, from an earlier one-shot call).
    pub(crate) fn inherit_time_zone(&self, zone: String) {
        *self.time_zone.lock() = Some(zone);
    }

    /// How this session compares a zoned datetime or time with a local one in a statement of
    /// `language`: openCypher keeps the types apart, the others read the local one at the
    /// session time zone (UTC without one).
    #[cfg(lpg_language)]
    fn temporal_comparison(
        &self,
        language: grafeo_common::types::StatementLanguage,
    ) -> grafeo_common::types::TemporalComparison {
        use grafeo_common::types::TemporalComparison;
        if language == grafeo_common::types::StatementLanguage::Cypher {
            return TemporalComparison::TypesApart;
        }
        let offset = self
            .time_zone
            .lock()
            .as_deref()
            .and_then(TemporalComparison::parse_displacement)
            .unwrap_or(0);
        TemporalComparison::LocalAt(offset)
    }

    #[must_use]
    pub(crate) fn time_zone(&self) -> Option<String> {
        self.time_zone.lock().clone()
    }

    pub(crate) fn set_parameter(&self, key: &str, value: grafeo_common::types::Value) {
        self.session_params.lock().insert(key.to_string(), value);
    }

    #[must_use]
    pub(crate) fn get_parameter(&self, key: &str) -> Option<grafeo_common::types::Value> {
        self.session_params.lock().get(key).cloned()
    }

    pub(crate) fn reset_session(&self) {
        self.reset_schema();
        self.reset_graph();
        *self.time_zone.lock() = None;
        self.session_params.lock().clear();
        *self.viewing_epoch_override.lock() = None;
    }

    pub(crate) fn reset_schema(&self) {
        self.current_schema.lock().clone_from(&self.home_schema);
    }

    pub(crate) fn reset_graph(&self) {
        self.current_graph.lock().clone_from(&self.home_graph);
    }

    pub(crate) fn reset_time_zone(&self) {
        *self.time_zone.lock() = None;
    }

    pub(crate) fn reset_parameters(&self) {
        self.session_params.lock().clear();
    }

    // --- Time-travel API ---

    pub(crate) fn set_viewing_epoch(&self, epoch: EpochId) {
        *self.viewing_epoch_override.lock() = Some(epoch);
    }

    pub(crate) fn clear_viewing_epoch(&self) {
        *self.viewing_epoch_override.lock() = None;
    }

    #[must_use]
    pub(crate) fn viewing_epoch(&self) -> Option<EpochId> {
        *self.viewing_epoch_override.lock()
    }

    pub(crate) fn get_node_history(
        &self,
        id: NodeId,
    ) -> Result<Vec<(EpochId, Option<EpochId>, Node)>> {
        self.active_store().node_history(id)
    }

    pub(crate) fn get_edge_history(
        &self,
        id: EdgeId,
    ) -> Result<Vec<(EpochId, Option<EpochId>, Edge)>> {
        self.active_store().edge_history(id)
    }

    /// Checks that the session's graph model supports LPG operations.
    #[cfg(feature = "gql")]
    fn require_lpg(&self, language: &str) -> Result<()> {
        if self.graph_model == GraphModel::Rdf {
            return Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(format!(
                    "this is an RDF database: {language} queries need an LPG database"
                )),
            ));
        }
        Ok(())
    }

    /// Checks that the session's identity is permitted to execute the given
    /// statement kind. Returns an error if the role is insufficient.
    ///
    /// Short-circuits for Admin identities (the common case for embedded use
    /// and benchmarks) to avoid any overhead on the hot path.
    #[inline]
    fn require_permission(&self, kind: crate::auth::StatementKind) -> Result<()> {
        // Fast path: Admin can do everything
        if self.identity.can_admin() {
            return Ok(());
        }
        crate::auth::check_permission(&self.identity, kind)
            .map_err(grafeo_common::utils::error::Error::from)
    }

    /// Fails when this session may not write: its role is read-only, or a
    /// read-only transaction or a read-only database is open.
    fn check_writable(&self) -> Result<()> {
        self.require_permission(crate::auth::StatementKind::Write)?;
        if *self.read_only_tx.lock() {
            return Err(grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }
        // After `close()` the commit would fail (see
        // `TransactionManager::check_open`): fail before writing, also a
        // write outside a transaction, which has no commit.
        self.transaction_manager.check_open()
    }

    /// Executes a session or transaction command, returning an empty result.
    #[cfg(feature = "gql")]
    fn execute_session_command(
        &self,
        cmd: grafeo_adapters::query::gql::ast::SessionCommand,
    ) -> Result<QueryResult> {
        use grafeo_adapters::query::gql::ast::SessionCommand;
        use grafeo_adapters::query::gql::ast::TransactionIsolationLevel;
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::{CatalogRecord, GraphBindingRecord};
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        // Check role-based permission for graph management commands.
        let writes = Self::session_command_writes(&cmd);
        if writes {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }
        // Session state + transaction control: always allowed

        // Check per-graph grants for graph-scoped commands
        if self.identity.has_grants() {
            match &cmd {
                SessionCommand::CreateGraph { name, .. }
                | SessionCommand::DropGraph { name, .. }
                    if !self
                        .identity
                        .can_access_graph(name, crate::auth::Role::ReadWrite) =>
                {
                    return Err(Error::from(QueryError::permission_denied(format!(
                        "no grant for graph '{name}' (user: {})",
                        self.identity.user_id()
                    ))));
                }
                _ => {}
            }
        }

        // Block DDL in read-only transactions (ISO/IEC 39075 Section 8);
        // session state and transaction control are allowed.
        if writes && *self.read_only_tx.lock() {
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }

        // Graph commands are standalone changes (see `database::standalone`):
        // once the checks above passed, they hold commits off, check what
        // they change, log it as a WAL group of their own and apply it, also
        // inside a transaction, whose rollback keeps it. Projections change
        // only this session's state, which nothing persists.
        match cmd {
            SessionCommand::CreateGraph {
                name,
                or_replace,
                if_not_exists,
                typed,
                like_graph,
                copy_of,
                open: _,
            } => {
                // Before `IF NOT EXISTS`, which covers only a graph that exists: an
                // empty name is no name.
                crate::database::refuse_empty_graph_name(&name)?;
                // ISO/IEC 39075 Section 12.4: graphs are created within the current schema
                if name.contains('/') {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        format!(
                            "Graph name '{name}' must not contain '/' (reserved as schema/graph separator)"
                        ),
                    )));
                }
                let storage_key = self.effective_graph_key(&name);
                // A replace drops the graph first, so it holds as a drop does.
                let held = self.hold_for_standalone(or_replace)?;
                self.refuse_name_claimed("graph", &storage_key)?;
                if or_replace
                    && let Some(src) = like_graph.as_ref().or(copy_of.as_ref())
                    && self.effective_graph_key(src) == storage_key
                {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        format!("Graph '{name}' cannot be replaced by a copy of itself"),
                    )));
                }
                // Its copy is logged and applied with the graph's creation, as one group of
                // its own, which no transaction can take back.
                if copy_of.is_some() && self.in_transaction() {
                    return Err(Error::Transaction(
                        grafeo_common::utils::error::TransactionError::ActiveTransaction(
                        "CREATE GRAPH ... AS COPY OF cannot run in a transaction: run it outside \
                         one"
                        .to_string(),
                    ),
                    ));
                }

                // Validate source graph exists for LIKE / AS COPY OF
                if let Some(ref src) = like_graph {
                    let src_key = self.effective_graph_key(src);
                    if self.named_graph(&src_key).is_none() {
                        return Err(Error::from(QueryError::new(
                            QueryErrorKind::InvalidReference,
                            format!("Source graph '{src}' does not exist"),
                        )));
                    }
                }
                if let Some(ref src) = copy_of {
                    let src_key = self.effective_graph_key(src);
                    if self.named_graph(&src_key).is_none() {
                        return Err(Error::from(QueryError::new(
                            QueryErrorKind::InvalidReference,
                            format!("Source graph '{src}' does not exist"),
                        )));
                    }
                }

                let mut change = crate::transaction::StandaloneChange::new();
                if self.named_graph(&storage_key).is_some() {
                    if if_not_exists {
                        return Ok(QueryResult::empty());
                    }
                    if !or_replace {
                        return Err(Error::from(QueryError::new(
                            QueryErrorKind::Semantic,
                            format!("Graph '{name}' already exists"),
                        )));
                    }
                    // ISO/IEC 39075 12.4: the old graph goes in the same change as the new one
                    // comes, so a failure or a crash leaves one of them.
                    if !self.in_transaction() {
                        crate::database::standalone::refuse_drop_with_open_changes(
                            &self.transaction_manager,
                            &held,
                            &storage_key,
                        )?;
                    }
                    self.drop_names_only_graph_had(&mut change, &storage_key);
                    change.push(StandaloneOp::DropGraph {
                        name: storage_key.clone(),
                    });
                }
                change.push(StandaloneOp::CreateGraph {
                    name: storage_key.clone(),
                });

                // Bind to graph type if specified.
                // If the parser produced a '/' in the name it is already a qualified
                // "schema/type" key; otherwise resolve against the current schema.
                if let Some(type_name) = typed {
                    let graph_type = if type_name.contains('/') {
                        type_name
                    } else {
                        self.effective_type_key(&type_name)
                    };
                    if self
                        .effective_catalog()
                        .get_graph_type_def(&graph_type)
                        .is_none()
                    {
                        return Err(Error::from(QueryError::new(
                            QueryErrorKind::InvalidReference,
                            crate::catalog::CatalogError::TypeNotFound(graph_type).to_string(),
                        )));
                    }
                    change.push(StandaloneOp::PutCatalog(CatalogRecord::GraphBinding(
                        GraphBindingRecord {
                            graph: storage_key.clone(),
                            graph_type,
                        },
                    )));
                }

                // LIKE and AS COPY OF: copy the source's graph type binding,
                // when its graph type exists.
                if let Some(src) = like_graph.as_ref().or(copy_of.as_ref()) {
                    let src_key = self.effective_graph_key(src);
                    if let Some(src_type) =
                        self.effective_catalog().get_graph_type_binding(&src_key)
                        && self
                            .effective_catalog()
                            .get_graph_type_def(&src_type)
                            .is_some()
                    {
                        change.push(StandaloneOp::PutCatalog(CatalogRecord::GraphBinding(
                            GraphBindingRecord {
                                graph: storage_key.clone(),
                                graph_type: src_type,
                            },
                        )));
                    }
                }

                crate::database::standalone::index_new_graph_for_its_rules(
                    &mut change,
                    &self.effective_catalog(),
                    &storage_key,
                )?;

                // AS COPY OF: the new graph holds the source's data, logged
                // and applied with the graph's creation (#423).
                if let Some(ref src) = copy_of {
                    let src_key = self.effective_graph_key(src);
                    let source = self.named_graph(&src_key).ok_or_else(|| {
                        Error::from(QueryError::new(
                            QueryErrorKind::InvalidReference,
                            format!("Source graph '{src}' does not exist"),
                        ))
                    })?;
                    self.check_copy_against_its_type(&change, &*source, &storage_key)?;
                    crate::database::standalone::commit_copy(
                        change,
                        &held,
                        #[cfg(feature = "wal")]
                        self.wal().map(|wal| &**wal),
                        &self.require_root_store("CREATE GRAPH ... AS COPY OF")?,
                        &self.catalog,
                        &self.transaction_manager,
                        (&source, &storage_key),
                    )?;
                    return Ok(QueryResult::empty());
                }

                self.commit_standalone(change, &held)?;
                Ok(QueryResult::empty())
            }
            SessionCommand::DropGraph { name, if_exists } => {
                let storage_key = self.effective_graph_key(&name);
                // A drop also keeps the writes of open transactions out
                // while it checks them (see `GrafeoDB::drop_graph`).
                let held = self.hold_for_standalone(true)?;
                if self.named_graph(&storage_key).is_none() {
                    if if_exists {
                        return Ok(QueryResult::empty());
                    }
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::InvalidReference,
                        format!("Graph '{name}' does not exist"),
                    )));
                }
                if !self.in_transaction() {
                    crate::database::standalone::refuse_drop_with_open_changes(
                        &self.transaction_manager,
                        &held,
                        &storage_key,
                    )?;
                }
                let mut change = crate::transaction::StandaloneChange::new();
                self.drop_names_only_graph_had(&mut change, &storage_key);
                change.push(StandaloneOp::DropGraph { name: storage_key });
                self.commit_standalone(change, &held)?;
                drop(held);
                // In a transaction the session leaves it at the commit.
                if self.in_transaction() {
                    return Ok(QueryResult::empty());
                }
                // If this session was using the dropped graph, reset to default
                let mut current = self.current_graph.lock();
                if current
                    .as_deref()
                    .is_some_and(|g| g.eq_ignore_ascii_case(&name))
                {
                    *current = None;
                }
                Ok(QueryResult::empty())
            }
            SessionCommand::UseGraph(name) => {
                // Check per-graph grant before switching
                if self.identity.has_grants()
                    && !name.eq_ignore_ascii_case("default")
                    && !self
                        .identity
                        .can_access_graph(&name, crate::auth::Role::ReadOnly)
                {
                    return Err(Error::from(QueryError::permission_denied(format!(
                        "no grant for graph '{name}' (user: {})",
                        self.identity.user_id()
                    ))));
                }
                // Verify graph exists (resolve within current schema)
                let effective_key = self.effective_graph_key(&name);
                if !name.eq_ignore_ascii_case("default")
                    && self.named_graph(&effective_key).is_none()
                {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::InvalidReference,
                        format!("Graph '{name}' does not exist"),
                    )));
                }
                self.use_graph(&name);
                Ok(QueryResult::empty())
            }
            SessionCommand::SessionSetGraph(name) => {
                // ISO/IEC 39075 Section 7.1 GR2: set session graph (resolved within current schema)
                // Check per-graph grant before switching (same as USE GRAPH)
                if self.identity.has_grants()
                    && !name.eq_ignore_ascii_case("default")
                    && !self
                        .identity
                        .can_access_graph(&name, crate::auth::Role::ReadOnly)
                {
                    return Err(Error::from(QueryError::permission_denied(format!(
                        "no grant for graph '{name}' (user: {})",
                        self.identity.user_id()
                    ))));
                }
                let effective_key = self.effective_graph_key(&name);
                if !name.eq_ignore_ascii_case("default")
                    && self.named_graph(&effective_key).is_none()
                {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::InvalidReference,
                        format!("Graph '{name}' does not exist"),
                    )));
                }
                self.use_graph(&name);
                Ok(QueryResult::empty())
            }
            SessionCommand::SessionSetSchema(name) => {
                // ISO/IEC 39075 Section 7.1 GR1: set session schema (independent of graph)
                if !self.effective_catalog().schema_exists(&name) {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::InvalidReference,
                        format!("Schema '{name}' does not exist"),
                    )));
                }
                self.set_schema(&name);
                Ok(QueryResult::empty())
            }
            SessionCommand::SessionSetTimeZone(tz) => {
                self.set_time_zone(&tz)?;
                Ok(QueryResult::empty())
            }
            #[cfg(feature = "gql")]
            SessionCommand::SessionSetParameter(key, expr) => {
                if key.eq_ignore_ascii_case("viewing_epoch") {
                    match Self::eval_integer_literal(&expr) {
                        Some(n) if n >= 0 => {
                            // reason: guard ensures n >= 0
                            #[allow(clippy::cast_sign_loss)]
                            let epoch = n as u64;
                            self.set_viewing_epoch(EpochId::new(epoch));
                            Ok(QueryResult::status(format!("Set viewing_epoch to {n}")))
                        }
                        _ => Err(Error::from(QueryError::new(
                            QueryErrorKind::Semantic,
                            "viewing_epoch must be a non-negative integer literal",
                        ))),
                    }
                } else {
                    // For now, store parameter name with Null value.
                    // Full expression evaluation would require building and executing a plan.
                    self.set_parameter(&key, Value::Null);
                    Ok(QueryResult::empty())
                }
            }
            SessionCommand::SessionReset(target) => {
                use grafeo_adapters::query::gql::ast::SessionResetTarget;
                match target {
                    SessionResetTarget::All => self.reset_session(),
                    SessionResetTarget::Schema => self.reset_schema(),
                    SessionResetTarget::Graph => self.reset_graph(),
                    SessionResetTarget::TimeZone => self.reset_time_zone(),
                    SessionResetTarget::Parameters => self.reset_parameters(),
                }
                Ok(QueryResult::empty())
            }
            SessionCommand::SessionClose => {
                self.reset_session();
                Ok(QueryResult::empty())
            }
            SessionCommand::StartTransaction { .. }
            | SessionCommand::Commit
            | SessionCommand::Rollback
                if self.transaction_statements == TransactionStatements::Refused =>
            {
                let statement = match &cmd {
                    SessionCommand::StartTransaction { .. } => "START TRANSACTION",
                    SessionCommand::Commit => "COMMIT",
                    _ => "ROLLBACK",
                };
                Err(Error::Transaction(
                    grafeo_common::utils::error::TransactionError::InvalidState(format!(
                        "{statement} cannot run inside a transaction object: end the \
                         transaction with its commit() or rollback() call instead \
                         (commitTransaction() or rollbackTransaction() in WebAssembly)"
                    )),
                ))
            }
            SessionCommand::StartTransaction { .. }
            | SessionCommand::Commit
            | SessionCommand::Rollback
                if self.transaction_statements == TransactionStatements::OneCall =>
            {
                let hint = "this call runs in a session of its own, which ends with it: use \
                            begin_transaction (beginTransaction in JavaScript), or run the \
                            statements in a session";
                let message = match &cmd {
                    SessionCommand::StartTransaction { .. } => {
                        format!("START TRANSACTION would end with the call: {hint}")
                    }
                    _ => format!("No active transaction: {hint}"),
                };
                Err(Error::Transaction(
                    grafeo_common::utils::error::TransactionError::InvalidState(message),
                ))
            }
            SessionCommand::StartTransaction {
                read_only,
                isolation_level,
            } => {
                let engine_level = isolation_level.map(|l| match l {
                    TransactionIsolationLevel::ReadCommitted => {
                        crate::transaction::IsolationLevel::ReadCommitted
                    }
                    TransactionIsolationLevel::SnapshotIsolation => {
                        crate::transaction::IsolationLevel::SnapshotIsolation
                    }
                    TransactionIsolationLevel::Serializable => {
                        crate::transaction::IsolationLevel::Serializable
                    }
                });
                self.begin_transaction_inner(read_only, engine_level)?;
                Ok(QueryResult::status("Transaction started"))
            }
            SessionCommand::Commit => {
                self.commit_inner()?;
                let mut result = QueryResult::status("Transaction committed");
                if let Some(notice) = self.limit_notice.lock().take() {
                    result.warnings.push(notice.query_warning());
                }
                Ok(result)
            }
            SessionCommand::Rollback => {
                self.rollback_inner()?;
                Ok(QueryResult::status("Transaction rolled back"))
            }
            SessionCommand::Savepoint(name) => {
                self.savepoint(&name)?;
                Ok(QueryResult::status(format!("Savepoint '{name}' created")))
            }
            SessionCommand::RollbackToSavepoint(name) => {
                self.rollback_to_savepoint(&name)?;
                Ok(QueryResult::status(format!(
                    "Rolled back to savepoint '{name}'"
                )))
            }
            SessionCommand::ReleaseSavepoint(name) => {
                self.release_savepoint(&name)?;
                Ok(QueryResult::status(format!("Savepoint '{name}' released")))
            }
            SessionCommand::CreateProjection {
                name,
                node_labels,
                edge_types,
            } => {
                use grafeo_core::graph::{GraphProjection, ProjectionSpec};
                use std::collections::hash_map::Entry;

                let spec = ProjectionSpec::new()
                    .with_node_labels(node_labels)
                    .with_edge_types(edge_types);

                let store = self.active_store();
                let projection = Arc::new(GraphProjection::new(store, spec));
                let mut projections = self.projections.write();
                match projections.entry(name.clone()) {
                    Entry::Occupied(_) => Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        format!("Projection '{name}' already exists"),
                    ))),
                    Entry::Vacant(e) => {
                        e.insert(projection);
                        Ok(QueryResult::status(format!("Projection '{name}' created")))
                    }
                }
            }
            SessionCommand::DropProjection { name } => {
                let removed = self.projections.write().remove(&name).is_some();
                if !removed {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::InvalidReference,
                        format!("Projection '{name}' does not exist"),
                    )));
                }
                Ok(QueryResult::status(format!("Projection '{name}' dropped")))
            }
            SessionCommand::ShowProjections => {
                let mut names: Vec<String> = self.projections.read().keys().cloned().collect();
                names.sort_unstable();
                let rows: Vec<Vec<Value>> =
                    names.into_iter().map(|n| vec![Value::from(n)]).collect();
                Ok(QueryResult {
                    columns: vec!["name".to_string()],
                    column_types: Vec::new(),
                    rows,
                    ..QueryResult::empty()
                })
            }
        }
    }

    /// Holds commits off for a standalone change (a schema statement, a
    /// graph command, an index call), as
    /// [`GrafeoDB::hold_for_standalone`](crate::GrafeoDB) does.
    ///
    /// # Errors
    ///
    /// The database-closed error after `close()`,
    /// and the incomplete-commit error after a commit that did not complete.
    fn hold_for_standalone(&self, writes_too: bool) -> Result<crate::transaction::CommitsHeld<'_>> {
        crate::database::standalone::hold(&self.transaction_manager, writes_too)
    }

    /// Logs `change` as a WAL group of its own and applies it (see
    /// `database::standalone::commit`), holding commits off (`held`).
    ///
    /// # Errors
    ///
    /// The error of writing the group, which applies nothing; an op that
    /// does not apply once logged, which poisons the database.
    fn commit_standalone(
        &self,
        change: crate::transaction::StandaloneChange,
        held: &crate::transaction::CommitsHeld<'_>,
    ) -> Result<()> {
        // A rule the data breaks is refused here, ahead of logging: `standalone::apply`
        // installs what replay gives it without a check, so an older file still opens.
        self.check_change_over_data(
            &change.ops().collect::<Vec<_>>(),
            self.statement_view(),
            &self.effective_catalog(),
        )?;
        // In a transaction it waits for the commit.
        if self.in_transaction() {
            return self.queue_schema_change(change);
        }
        for claim in change
            .ops()
            .flat_map(crate::database::standalone::claims_of)
            .chain(change.claims().cloned())
        {
            self.transaction_manager.refuse_claimed(&claim, None)?;
        }
        crate::database::standalone::commit(
            change,
            held,
            #[cfg(feature = "wal")]
            self.wal().map(|wal| &**wal),
            self.stores.root.as_ref(),
            &self.catalog,
            &self.transaction_manager,
        )?;
        // As the database's: every cached plan is made again after a change
        // of the catalog, which committed here.
        self.query_cache.advance();
        Ok(())
    }

    /// The store a statement reads: the graph it names for itself
    /// (`GRAPH_TABLE (g ...)`), else the session's current graph.
    ///
    /// # Errors
    ///
    /// An invalid reference when no graph has that name, and a permission
    /// error when the user may not read it.
    #[cfg(feature = "sql-pgq")]
    fn statement_store(&self, graph: Option<&str>) -> Result<Arc<dyn GraphStore>> {
        use grafeo_common::utils::error::{Error, QueryError};

        let Some(name) = graph else {
            return Ok(self.active_store());
        };
        if self.identity.has_grants()
            && !self
                .identity
                .can_access_graph(name, crate::auth::Role::ReadOnly)
        {
            return Err(Error::from(QueryError::permission_denied(format!(
                "no grant for graph '{name}' (user: {})",
                self.identity.user_id()
            ))));
        }
        let key = self.effective_graph_key(name);
        if self.named_graph(&key).is_some() {
            return Ok(self.store_for_key(Some(&key)));
        }
        Err(Error::from(QueryError::invalid_reference(format!(
            "Graph '{name}' does not exist"
        ))))
    }

    /// SQL/PGQ `CREATE PROPERTY GRAPH`: one standalone change declares a node
    /// type per node table (its columns typed properties, its `PRIMARY KEY`
    /// the type's key constraint), an edge type per edge table between the
    /// node types its `REFERENCES` columns name (the other columns its
    /// properties), a closed graph type of them, and an empty graph of that
    /// type, all named as the statement names them.
    ///
    /// # Errors
    ///
    /// A graph, a graph type or an element type of the same name exists
    /// (without `OR REPLACE`, or one that is not this property graph's);
    /// `OR REPLACE` of a graph type another graph has; the user may not run
    /// DDL; a read-only transaction.
    #[cfg(feature = "sql-pgq")]
    fn create_property_graph(
        &self,
        op: &crate::query::plan::CreatePropertyGraphOp,
    ) -> Result<QueryResult> {
        use crate::catalog::{
            EdgeTypeDefinition, GraphTypeDefinition, NodeTypeDefinition, TypeConstraint,
            TypedProperty,
        };
        use crate::database::catalog_records::{
            edge_type_record, graph_type_record, node_type_record,
        };
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::{
            CatalogKey, CatalogRecord, GraphBindingRecord,
        };
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        let semantic =
            |message: String| Error::from(QueryError::new(QueryErrorKind::Semantic, message));
        self.require_permission(crate::auth::StatementKind::Admin)?;
        if *self.read_only_tx.lock() {
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }
        crate::database::refuse_empty_graph_name(&op.name)?;
        if op.name.contains('/') {
            return Err(semantic(format!(
                "Graph name '{}' must not contain '/' (reserved as schema/graph separator)",
                op.name
            )));
        }
        let graph_key = self.effective_graph_key(&op.name);
        let type_key = self.effective_type_key(&op.name);
        // A replaced graph is dropped: open writes to it are refused first.
        let held = self.hold_for_standalone(op.or_replace)?;

        let graph_exists = self.named_graph(&graph_key).is_some();
        let old_type = self.effective_catalog().get_graph_type_def(&type_key);
        if (graph_exists || old_type.is_some()) && op.if_not_exists {
            return Ok(Self::ddl_status("No change".to_string()));
        }
        if !op.or_replace {
            if graph_exists {
                return Err(semantic(format!("Graph '{}' already exists", op.name)));
            }
            if old_type.is_some() {
                return Err(semantic(format!("Graph type '{}' already exists", op.name)));
            }
        }
        // OR REPLACE drops the graph type first, which another graph's type
        // keeps (as GQL's CREATE OR REPLACE GRAPH TYPE).
        if old_type.is_some()
            && let Some(graph) = self.graph_typed_by(&self.effective_catalog(), &type_key)
            && graph != graph_key
        {
            return Err(Self::graph_type_in_use(&op.name, &graph));
        }
        // The element types the replaced graph type alone has go with it.
        let replaced = old_type
            .as_ref()
            .map_or_default(|def| self.element_types_only_of(def));

        let properties = |columns: &[crate::query::plan::PropertyGraphColumn]| {
            let properties: Vec<TypedProperty> = columns
                .iter()
                .filter(|column| !column.references)
                .map(|column| TypedProperty {
                    name: column.name.clone(),
                    data_type: column.data_type.clone(),
                    nullable: !column.primary_key,
                    default_value: None,
                })
                .collect();
            TypedProperty::check_list_levels(&properties).map_err(|e| semantic(e.to_string()))?;
            Ok::<_, Error>(properties)
        };

        let mut change = crate::transaction::StandaloneChange::new();
        if op.or_replace && graph_exists {
            crate::database::standalone::refuse_drop_with_open_changes(
                &self.transaction_manager,
                &held,
                &graph_key,
            )?;
            self.drop_names_only_graph_had(&mut change, &graph_key);
            change.push(StandaloneOp::DropGraph {
                name: graph_key.clone(),
            });
        }
        if old_type.is_some() {
            change.push(StandaloneOp::DropCatalog(CatalogKey::GraphType(
                type_key.clone(),
            )));
        }
        let mut node_types = Vec::new();
        for table in &op.node_tables {
            let key = self.effective_type_key(&table.name);
            if self.effective_catalog().get_node_type(&key).is_some() && !replaced.0.contains(&key)
            {
                return Err(semantic(format!(
                    "Node type '{}' already exists",
                    table.name
                )));
            }
            let primary_key: Vec<String> = table
                .columns
                .iter()
                .filter(|column| column.primary_key)
                .map(|column| column.name.clone())
                .collect();
            let mut constraints = self.effective_catalog().rules_on(&key);
            if !primary_key.is_empty() {
                constraints.push(TypeConstraint::PrimaryKey(primary_key));
            }
            let def = NodeTypeDefinition {
                name: key.clone(),
                properties: properties(&table.columns)?,
                constraints,
                parent_types: Vec::new(),
                key_labels: Vec::new(),
                standalone: false,
            };
            change.push(StandaloneOp::PutCatalog(CatalogRecord::NodeType(
                node_type_record(&def),
            )));
            node_types.push(key);
        }
        let mut edge_types = Vec::new();
        for table in &op.edge_tables {
            let key = self.effective_type_key(&table.name);
            if self.effective_catalog().get_edge_type_def(&key).is_some()
                && !replaced.1.contains(&key)
            {
                return Err(semantic(format!(
                    "Edge type '{}' already exists",
                    table.name
                )));
            }
            let def = EdgeTypeDefinition {
                name: key.clone(),
                properties: properties(&table.columns)?,
                constraints: Vec::new(),
                source_node_types: vec![self.effective_type_key(&table.source_table)],
                target_node_types: vec![self.effective_type_key(&table.target_table)],
                key_labels: Vec::new(),
                standalone: false,
            };
            change.push(StandaloneOp::PutCatalog(CatalogRecord::EdgeType(
                edge_type_record(&def)?,
            )));
            edge_types.push(key);
        }
        // The replaced graph type's own element types this one does not
        // declare again.
        for key in replaced.0.iter().filter(|key| !node_types.contains(key)) {
            self.drop_node_type(key.clone(), &mut change)?;
        }
        for key in replaced.1.iter().filter(|key| !edge_types.contains(key)) {
            change.push(StandaloneOp::DropCatalog(CatalogKey::EdgeType(key.clone())));
        }
        change.push(StandaloneOp::PutCatalog(CatalogRecord::GraphType(
            graph_type_record(&GraphTypeDefinition {
                name: type_key.clone(),
                allowed_node_types: node_types,
                allowed_edge_types: edge_types,
                open: false,
            }),
        )));
        change.push(StandaloneOp::CreateGraph {
            name: graph_key.clone(),
        });
        change.push(StandaloneOp::PutCatalog(CatalogRecord::GraphBinding(
            GraphBindingRecord {
                graph: graph_key.clone(),
                graph_type: type_key,
            },
        )));
        crate::database::standalone::index_new_graph_for_its_rules(
            &mut change,
            &self.effective_catalog(),
            &graph_key,
        )?;
        self.commit_standalone(change, &held)?;
        Ok(Self::ddl_status(format!(
            "Property graph '{}' created ({} node tables, {} edge tables)",
            op.name,
            op.node_tables.len(),
            op.edge_tables.len()
        )))
    }

    /// SQL/PGQ `DROP PROPERTY GRAPH`: the graph, its graph type and the node
    /// and edge types no other graph type has, in one standalone change.
    ///
    /// # Errors
    ///
    /// No graph or graph type of that name (without `IF EXISTS`); a graph
    /// type another graph has; a named constraint on a node type that goes; open
    /// writes to the graph; the user may not run DDL; a read-only transaction.
    #[cfg(feature = "sql-pgq")]
    fn drop_property_graph(
        &self,
        op: &crate::query::plan::DropPropertyGraphOp,
    ) -> Result<QueryResult> {
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::CatalogKey;
        use grafeo_common::utils::error::{Error, QueryError};

        self.require_permission(crate::auth::StatementKind::Admin)?;
        if *self.read_only_tx.lock() {
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }
        let graph_key = self.effective_graph_key(&op.name);
        let type_key = self.effective_type_key(&op.name);
        let held = self.hold_for_standalone(true)?;
        let graph_exists = self.named_graph(&graph_key).is_some();
        let graph_type = self.effective_catalog().get_graph_type_def(&type_key);
        if !graph_exists && graph_type.is_none() {
            if op.if_exists {
                return Ok(Self::ddl_status("No change".to_string()));
            }
            return Err(Error::from(QueryError::invalid_reference(format!(
                "Property graph '{}' does not exist",
                op.name
            ))));
        }
        if graph_type.is_some()
            && let Some(graph) = self.graph_typed_by(&self.effective_catalog(), &type_key)
            && graph != graph_key
        {
            return Err(Self::graph_type_in_use(&op.name, &graph));
        }
        let mut change = crate::transaction::StandaloneChange::new();
        if graph_exists {
            crate::database::standalone::refuse_drop_with_open_changes(
                &self.transaction_manager,
                &held,
                &graph_key,
            )?;
            self.drop_names_only_graph_had(&mut change, &graph_key);
            change.push(StandaloneOp::DropGraph {
                name: graph_key.clone(),
            });
        }
        if let Some(def) = &graph_type {
            let (node_types, edge_types) = self.element_types_only_of(def);
            change.push(StandaloneOp::DropCatalog(CatalogKey::GraphType(type_key)));
            for key in node_types {
                self.drop_node_type(key, &mut change)?;
            }
            for key in edge_types {
                change.push(StandaloneOp::DropCatalog(CatalogKey::EdgeType(key)));
            }
        }
        self.commit_standalone(change, &held)?;
        drop(held);
        let mut current = self.current_graph.lock();
        if current
            .as_deref()
            .is_some_and(|g| g.eq_ignore_ascii_case(&op.name))
        {
            *current = None;
        }
        Ok(Self::ddl_status(format!(
            "Property graph '{}' dropped",
            op.name
        )))
    }

    /// The result of a SQL/PGQ DDL statement: one row with its `status`, as
    /// a SQL client reads it.
    #[cfg(feature = "sql-pgq")]
    fn ddl_status(message: String) -> QueryResult {
        QueryResult {
            columns: vec!["status".into()],
            column_types: vec![grafeo_common::types::LogicalType::String],
            type_runs: Vec::new(),
            rows: vec![vec![Value::from(message)]],
            execution_time_ms: None,
            rows_scanned: None,
            status_message: None,
            gql_status: grafeo_common::utils::GqlStatus::SUCCESS,
            counters: Default::default(),
            profile: None,
            kind: crate::database::ResultKind::Rows,
            warnings: Vec::new(),
        }
    }

    /// The node and edge types of graph type `def` that no other graph type
    /// lists: they go when `def` goes.
    #[cfg(feature = "sql-pgq")]
    fn element_types_only_of(
        &self,
        def: &crate::catalog::GraphTypeDefinition,
    ) -> (Vec<String>, Vec<String>) {
        let others: Vec<_> = self
            .effective_catalog()
            .schema()
            .map_or_default(crate::catalog::SchemaCatalog::all_graph_type_defs)
            .into_iter()
            .filter(|other| other.name != def.name)
            .collect();
        let only =
            |types: &[String], listed: fn(&crate::catalog::GraphTypeDefinition) -> &[String]| {
                types
                    .iter()
                    .filter(|key| !others.iter().any(|other| listed(other).contains(key)))
                    .cloned()
                    .collect::<Vec<_>>()
            };
        (
            only(&def.allowed_node_types, |other| &other.allowed_node_types),
            only(&def.allowed_edge_types, |other| &other.allowed_edge_types),
        )
    }

    /// Executes a schema DDL command, returning a status result.
    ///
    /// A statement that changes the schema is a standalone change (see
    /// `database::standalone`): while it holds commits off it checks
    /// everything it changes against the catalog and the store, then the
    /// change is logged as a WAL group of its own and applied. It takes
    /// effect at once, also inside a transaction, whose rollback keeps it.
    /// A statement its checks refuse changes nothing.
    #[cfg(feature = "gql")]
    fn execute_schema_command(
        &self,
        cmd: grafeo_adapters::query::gql::ast::SchemaStatement,
    ) -> Result<QueryResult> {
        use grafeo_adapters::query::gql::ast::SchemaStatement;

        match cmd {
            SchemaStatement::ShowIndexes => return self.execute_show_indexes(),
            SchemaStatement::ShowConstraints => return self.execute_show_constraints(),
            SchemaStatement::ShowNodeTypes => return self.execute_show_node_types(),
            SchemaStatement::ShowEdgeTypes => return self.execute_show_edge_types(),
            SchemaStatement::ShowGraphTypes => return self.execute_show_graph_types(),
            SchemaStatement::ShowGraphType(name) => return self.execute_show_graph_type(&name),
            SchemaStatement::ShowCurrentGraphType => {
                return self.execute_show_current_graph_type();
            }
            SchemaStatement::ShowGraphs => return self.execute_show_graphs(),
            SchemaStatement::ShowSchemas => return self.execute_show_schemas(),
            _ => {}
        }

        // A vector index takes the lists of numbers already written as
        // vectors: they are converted first, in a transaction of their own.
        self.refuse_claimed_name(&cmd)?;
        self.convert_vector_index_lists(&cmd)?;
        // DROP SCHEMA drops the schema's default graph: it also keeps the
        // writes of open transactions out while it checks them (see
        // `GrafeoDB::drop_graph`).
        let held = self.hold_for_standalone(matches!(cmd, SchemaStatement::DropSchema { .. }))?;
        let mut change = crate::transaction::StandaloneChange::new();
        let (result, after) = self.schema_change(cmd, &mut change, &held)?;
        self.commit_standalone(change, &held)?;
        drop(held);
        match after {
            AfterSchemaChange::Nothing => {}
            // In a transaction the session leaves it at the commit.
            AfterSchemaChange::LeaveSchema(_) if self.in_transaction() => {}
            AfterSchemaChange::LeaveSchema(name) => {
                // If this session was using the dropped schema, reset it.
                let mut current = self.current_schema.lock();
                if current
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case(&name))
                {
                    *current = None;
                }
            }
            #[cfg(feature = "vector-index")]
            AfterSchemaChange::ConvertLists { label, properties } => {
                for property in &properties {
                    self.convert_vector_lists_on(&label, property, None)
                        .map_err(|error| {
                            crate::database::index::lists_left_to_a_rebuild(error, &label, property)
                        })?;
                }
            }
        }
        // The cached plans are made again where the change commits: at once
        // outside a transaction (`commit_standalone`), at the transaction's
        // commit otherwise (`schema_committed`), never at a rollback.
        Ok(result)
    }

    /// Whether the graph type `graph_type` declares `def`: not when its name stands for a
    /// type already and it states nothing of its own, as `(:City)` in a pattern over a
    /// declared `City` only names it. A name is one type until each graph type has its own
    /// (0.7.0, #676), so a different declaration fails; an identical one stays that one
    /// type as it is, and a replace may change one that only it lists (`own`).
    ///
    /// # Errors
    ///
    /// A semantic error naming the type.
    #[cfg(feature = "gql")]
    fn declares_node_type(
        &self,
        def: &crate::catalog::NodeTypeDefinition,
        graph_type: &str,
        own: bool,
    ) -> Result<bool> {
        let catalog = self.effective_catalog();
        let Some(existing) = catalog.get_node_type(&def.name) else {
            return Ok(true);
        };
        if (def.properties.is_empty() && def.key_labels.is_empty())
            || (declared_properties(&existing.properties) == declared_properties(&def.properties)
                && same_names(&existing.parent_types, &def.parent_types)
                && same_names(&existing.key_labels, &def.key_labels))
        {
            return Ok(false);
        }
        let listed_elsewhere = catalog
            .all_graph_type_defs()
            .iter()
            .any(|other| other.name != graph_type && other.allowed_node_types.contains(&def.name));
        if own && !listed_elsewhere && !existing.standalone {
            return Ok(true);
        }
        Err(other_declaration("node type", &def.name))
    }

    /// What the graph type `graph_type` declares of the edge type `def`, to store: `None`
    /// when that changes nothing, as with `(:A)-[:E]->(:B)` over an `E` of those endpoints,
    /// where properties and keys left out stay the type's. As for
    /// [`declares_node_type`](Self::declares_node_type), a different declaration fails,
    /// and a replace may change a type only it lists (`own`).
    ///
    /// A pattern names a type that is not its own only as it is, endpoints included: a type
    /// that stands on its own (#764, see [`stands_alone`](Self::stands_alone)), whose endpoints
    /// reach every graph it governs, so a replace may not change it either; one another graph
    /// type lists; or one of Cypher's `__current__`, whose types are rules by label in every
    /// graph.
    ///
    /// # Errors
    ///
    /// A semantic error naming the type.
    #[cfg(feature = "gql")]
    fn declares_edge_type(
        &self,
        mut def: crate::catalog::EdgeTypeDefinition,
        graph_type: &str,
        own: bool,
    ) -> Result<Option<crate::catalog::EdgeTypeDefinition>> {
        let catalog = self.effective_catalog();
        let Some(existing) = catalog.get_edge_type_def(&def.name) else {
            return Ok(Some(def));
        };
        if def.properties.is_empty() && def.key_labels.is_empty() {
            if def.source_node_types.is_empty() && def.target_node_types.is_empty() {
                return Ok(None);
            }
            def.properties.clone_from(&existing.properties);
            def.constraints.clone_from(&existing.constraints);
            def.key_labels.clone_from(&existing.key_labels);
        }
        let listed_elsewhere = catalog
            .all_graph_type_defs()
            .iter()
            .any(|other| other.name != graph_type && other.allowed_edge_types.contains(&def.name));
        if own && !listed_elsewhere && !existing.standalone {
            return Ok(Some(def));
        }
        if declared_properties(&existing.properties) != declared_properties(&def.properties)
            || !same_names(&existing.key_labels, &def.key_labels)
            || !same_names(&existing.source_node_types, &def.source_node_types)
            || !same_names(&existing.target_node_types, &def.target_node_types)
        {
            return Err(other_declaration("edge type", &def.name));
        }
        Ok(None)
    }

    /// Adds the index a uniqueness rule's check reads to `change`, which adds the rule: on
    /// its first key, the one the check looks up, in each graph the rule reaches that has
    /// none. Under the constraint's name when it was given one the statement can take, so
    /// `DROP INDEX` can remove it; a statement that builds nothing names nothing.
    ///
    /// # Errors
    ///
    /// A record of the change that does not apply to a copy of the catalog: damage.
    #[cfg(feature = "gql")]
    fn index_rule(
        &self,
        change: &mut crate::transaction::StandaloneChange,
        stmt: &grafeo_adapters::query::gql::ast::CreateConstraintStatement,
        kind: crate::catalog::ConstraintType,
    ) -> Result<()> {
        use crate::catalog::ConstraintType;
        use grafeo_adapters::query::gql::ast::IndexKind;
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::{
            CatalogRecord, IndexNameKindRecord, IndexNameRecord,
        };

        let (ConstraintType::Unique | ConstraintType::NodeKey, Some(key)) =
            (kind, stmt.properties.first())
        else {
            return Ok(());
        };
        let on = self.effective_type_key(&stmt.label);
        let label = crate::catalog::unqualified(&on);
        let graphs = self.graphs_a_rule_needs_an_index_in(change, &on, key)?;
        if graphs.is_empty() {
            return Ok(());
        }
        for graph in &graphs {
            change.push(crate::database::index::put_label_index(
                graph.as_deref(),
                label,
                key,
            ));
        }
        if let Some(name) = &stmt.name {
            let property = std::slice::from_ref(key);
            if !self.index_name_in_use(name, label, property, IndexKind::Property) {
                change.push(StandaloneOp::PutCatalog(CatalogRecord::IndexName(
                    IndexNameRecord {
                        name: name.clone(),
                        label: label.to_string(),
                        property: key.clone(),
                        kind: IndexNameKindRecord::Hash,
                    },
                )));
            }
        }
        Ok(())
    }

    /// What the status of dropping the constraint `name` adds about its index, which stays:
    /// how to remove it when it has the constraint's name.
    #[cfg(feature = "gql")]
    fn index_that_stays(&self, name: &str) -> String {
        use crate::catalog::ConstraintType;

        let catalog = self.effective_catalog();
        let Some(def) = catalog
            .constraint(&self.effective_type_key(name))
            .filter(|def| matches!(def.kind, ConstraintType::Unique | ConstraintType::NodeKey))
        else {
            return String::new();
        };
        let on = crate::catalog::unqualified(&def.label);
        let Some(key) = def.properties.first() else {
            return String::new();
        };
        let named_for_it = catalog.indexes_named(name).iter().any(|index| {
            catalog
                .get_label_name(index.label)
                .is_some_and(|label| *label == *on)
                && catalog
                    .get_property_key_name(index.property_key)
                    .is_some_and(|property| *property == **key)
        });
        if named_for_it {
            format!("; index '{name}' stays, DROP INDEX {name} removes it")
        } else if self
            .active_lpg_store()
            .is_some_and(|store| store.index_serves(&[on], key))
        {
            format!("; the index on property {key} stays")
        } else {
            String::new()
        }
    }

    /// Adds the drop of the node type `key` to `change`.
    ///
    /// # Errors
    ///
    /// A named constraint on it, to drop first: it would stay listed and check nothing.
    #[cfg(feature = "gql")]
    fn drop_node_type(
        &self,
        key: String,
        change: &mut crate::transaction::StandaloneChange,
    ) -> Result<()> {
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::CatalogKey;
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        let constraints = self.effective_catalog().constraints();
        if let Some(constraint) = constraints.iter().find(|on| on.label == key) {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "node type '{}' would go, and constraint '{}' is on it: drop the constraint \
                     first",
                    crate::catalog::unqualified(&key),
                    crate::catalog::unqualified(&constraint.name)
                ),
            )));
        }
        change.push(StandaloneOp::DropCatalog(CatalogKey::NodeType(key)));
        Ok(())
    }

    /// Adds the drop of each of `nodes` and `edges`, types the graph type `graph_type`
    /// stops listing, that no other graph type lists, to `change`: the types of a graph
    /// type go with it (ISO/IEC 39075 12.7 and 4.13.2.2), also one it named by reference.
    /// Cypher's `__current__` keeps its types, which are rules by label, and every graph type
    /// leaves a type that stands on its own (#764). The names of the types going.
    ///
    /// # Errors
    ///
    /// A named constraint on one of them, to drop first: the statement leaves nothing.
    #[cfg(feature = "gql")]
    fn drop_types_only_listed_by(
        &self,
        graph_type: &str,
        nodes: &[String],
        edges: &[String],
        change: &mut crate::transaction::StandaloneChange,
    ) -> Result<Vec<String>> {
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::CatalogKey;

        let catalog = self.effective_catalog();
        if crate::catalog::is_current_graph_type(graph_type) {
            return Ok(Vec::new());
        }
        let others: Vec<_> = catalog
            .all_graph_type_defs()
            .into_iter()
            .filter(|def| def.name != graph_type)
            .collect();
        let short = |name: &str| crate::catalog::unqualified(name).to_string();
        let mut gone = Vec::new();
        for name in nodes {
            if catalog.get_node_type(name).is_none_or(|def| def.standalone)
                || others
                    .iter()
                    .any(|def| def.allowed_node_types.contains(name))
            {
                continue;
            }
            self.drop_node_type(name.clone(), change)?;
            gone.push(short(name));
        }
        for name in edges {
            if catalog
                .get_edge_type_def(name)
                .is_some_and(|def| !def.standalone)
                && !others
                    .iter()
                    .any(|def| def.allowed_edge_types.contains(name))
            {
                change.push(StandaloneOp::DropCatalog(CatalogKey::EdgeType(
                    name.clone(),
                )));
                gone.push(short(name));
            }
        }
        Ok(gone)
    }

    /// The checks of the schema statement `cmd` (no `SHOW`), which add what
    /// it changes to `change` without changing anything: the result it
    /// returns once `change` is applied, and what the session does then. The
    /// caller holds commits off (`held`).
    ///
    /// # Errors
    ///
    /// The error that refuses the statement; `change` is not applied then.
    #[cfg(feature = "gql")]
    fn schema_change(
        &self,
        cmd: grafeo_adapters::query::gql::ast::SchemaStatement,
        change: &mut crate::transaction::StandaloneChange,
        held: &crate::transaction::CommitsHeld<'_>,
    ) -> Result<(QueryResult, AfterSchemaChange)> {
        use crate::catalog::{CatalogError, EdgeTypeDefinition, NodeTypeDefinition};
        use crate::database::catalog_records::{
            constraint_record, edge_type_record, graph_type_record, node_type_record,
            procedure_record,
        };
        use grafeo_adapters::query::gql::ast::SchemaStatement;
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::catalog_record::{
            CatalogKey, CatalogRecord, IndexNameKindRecord, IndexNameRecord, SchemaRecord,
        };
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        let semantic =
            |message: String| Error::from(QueryError::new(QueryErrorKind::Semantic, message));
        let invalid_reference = |message: String| {
            Error::from(QueryError::new(QueryErrorKind::InvalidReference, message))
        };
        let done = |result: QueryResult| Ok((result, AfterSchemaChange::Nothing));

        match cmd {
            SchemaStatement::CreateNodeType(stmt) => {
                let effective_name = self.effective_type_key(&stmt.name);
                // A replace keeps the mark of a standalone type a graph type lists (#764).
                let def = NodeTypeDefinition {
                    name: effective_name.clone(),
                    properties: typed_properties(&stmt.properties)?,
                    constraints: self.effective_catalog().rules_on(&effective_name),
                    parent_types: stmt.parent_types.clone(),
                    key_labels: Vec::new(),
                    standalone: self
                        .effective_catalog()
                        .get_node_type(&effective_name)
                        .is_some_and(|def| def.standalone),
                };
                if !stmt.or_replace
                    && self
                        .effective_catalog()
                        .get_node_type(&effective_name)
                        .is_some()
                {
                    if stmt.if_not_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(semantic(
                        CatalogError::TypeAlreadyExists(effective_name).to_string(),
                    ));
                }
                change.push(StandaloneOp::PutCatalog(CatalogRecord::NodeType(
                    node_type_record(&def),
                )));
                done(QueryResult::status(format!(
                    "Created node type '{}'",
                    stmt.name
                )))
            }
            SchemaStatement::CreateEdgeType(stmt) => {
                let effective_name = self.effective_type_key(&stmt.name);
                let def = EdgeTypeDefinition {
                    name: effective_name.clone(),
                    properties: typed_properties(&stmt.properties)?,
                    constraints: Vec::new(),
                    source_node_types: stmt.source_node_types.clone(),
                    target_node_types: stmt.target_node_types.clone(),
                    key_labels: Vec::new(),
                    standalone: self
                        .effective_catalog()
                        .get_edge_type_def(&effective_name)
                        .is_some_and(|def| def.standalone),
                };
                if !stmt.or_replace
                    && self
                        .effective_catalog()
                        .get_edge_type_def(&effective_name)
                        .is_some()
                {
                    if stmt.if_not_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(semantic(
                        CatalogError::TypeAlreadyExists(effective_name).to_string(),
                    ));
                }
                change.push(StandaloneOp::PutCatalog(CatalogRecord::EdgeType(
                    edge_type_record(&def)?,
                )));
                done(QueryResult::status(format!(
                    "Created edge type '{}'",
                    stmt.name
                )))
            }
            SchemaStatement::CreateVectorIndex(stmt) => {
                use grafeo_adapters::query::gql::ast::IndexKind;
                let properties = [stmt.property.clone()];
                if self.index_name_in_use(
                    &stmt.name,
                    &stmt.node_label,
                    &properties,
                    IndexKind::Vector,
                ) {
                    if stmt.if_not_exists {
                        return done(QueryResult::status("No change".to_string()));
                    }
                    return Err(semantic(format!("Index '{}' already exists", stmt.name)));
                }
                let lists = self.vector_index_change(
                    change,
                    &stmt.node_label,
                    &stmt.property,
                    stmt.dimensions,
                    stmt.metric.as_deref(),
                )?;
                // Its name, for SHOW INDEXES and DROP INDEX.
                change.push(StandaloneOp::PutCatalog(CatalogRecord::IndexName(
                    IndexNameRecord {
                        name: stmt.name.clone(),
                        label: stmt.node_label.clone(),
                        property: stmt.property.clone(),
                        kind: IndexNameKindRecord::Vector,
                    },
                )));
                let result = QueryResult::status(format!("Created vector index '{}'", stmt.name));
                Ok((
                    result,
                    AfterSchemaChange::convert_lists(
                        stmt.node_label,
                        lists.then_some(stmt.property).into_iter().collect(),
                    ),
                ))
            }
            SchemaStatement::DropNodeType { name, if_exists } => {
                let effective_name = self.effective_type_key(&name);
                if self
                    .effective_catalog()
                    .get_node_type(&effective_name)
                    .is_none()
                {
                    if if_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(invalid_reference(
                        CatalogError::TypeNotFound(effective_name).to_string(),
                    ));
                }
                self.refuse_drop_of_a_listed_type(&effective_name, &name, false)?;
                self.drop_node_type(effective_name, change)?;
                done(QueryResult::status(format!("Dropped node type '{name}'")))
            }
            SchemaStatement::DropEdgeType { name, if_exists } => {
                let effective_name = self.effective_type_key(&name);
                if self
                    .effective_catalog()
                    .get_edge_type_def(&effective_name)
                    .is_none()
                {
                    if if_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(invalid_reference(
                        CatalogError::TypeNotFound(effective_name).to_string(),
                    ));
                }
                self.refuse_drop_of_a_listed_type(&effective_name, &name, true)?;
                change.push(StandaloneOp::DropCatalog(CatalogKey::EdgeType(
                    effective_name,
                )));
                done(QueryResult::status(format!("Dropped edge type '{name}'")))
            }
            SchemaStatement::CreateIndex(stmt) => {
                use grafeo_adapters::query::gql::ast::IndexKind;
                // No ordered index exists yet (#715): refused before anything is made, so no
                // hash index stands in for it. A file that declares one still opens.
                if stmt.index_kind == IndexKind::BTree {
                    return Err(grafeo_common::utils::error::Error::from(
                        grafeo_common::utils::error::QueryError::unsupported(
                            "USING BTREE: an ordered index is not available yet; create the index without USING for equality lookups",
                        ),
                    ));
                }
                // A name stands for one index definition, as `DROP INDEX`
                // drops it; each graph may have that index.
                if self.index_name_in_use(
                    &stmt.name,
                    &stmt.label,
                    &stmt.properties,
                    stmt.index_kind,
                ) {
                    if stmt.if_not_exists {
                        return done(QueryResult::status("No change".to_string()));
                    }
                    return Err(semantic(format!("Index '{}' already exists", stmt.name)));
                }
                let graph = self.active_lpg_graph_key();
                let (index_type_str, name_kind) = match stmt.index_kind {
                    IndexKind::Property => ("property", IndexNameKindRecord::Hash),
                    IndexKind::BTree => ("btree", IndexNameKindRecord::BTree),
                    IndexKind::Text => ("text", IndexNameKindRecord::FullText),
                    IndexKind::Vector => ("vector", IndexNameKindRecord::Vector),
                };
                let mut lists = Vec::new();
                for prop in &stmt.properties {
                    match stmt.index_kind {
                        IndexKind::Property | IndexKind::BTree => {
                            // An index that covers the label and the key already serves: the
                            // name stands for it.
                            let covered = self.active_lpg_store().is_some_and(|store| {
                                self.property_indexes_on(&graph, &*store, &stmt.label, prop)
                                    .any()
                            });
                            if !covered {
                                change.push(crate::database::index::put_label_index(
                                    graph.as_deref(),
                                    &stmt.label,
                                    prop,
                                ));
                            }
                        }
                        IndexKind::Text => {
                            self.text_index_change(change, &stmt.label, prop, &stmt.options)?;
                        }
                        IndexKind::Vector => {
                            if self.vector_index_change(
                                change,
                                &stmt.label,
                                prop,
                                stmt.options.dimensions,
                                stmt.options.metric.as_deref(),
                            )? {
                                lists.push(prop.clone());
                            }
                        }
                    }
                }
                // Each property's index by its name, for SHOW INDEXES and
                // DROP INDEX.
                for prop in &stmt.properties {
                    change.push(StandaloneOp::PutCatalog(CatalogRecord::IndexName(
                        IndexNameRecord {
                            name: stmt.name.clone(),
                            label: stmt.label.clone(),
                            property: prop.clone(),
                            kind: name_kind,
                        },
                    )));
                }
                let result = QueryResult::status(format!(
                    "Created {} index '{}'",
                    index_type_str, stmt.name
                ));
                Ok((result, AfterSchemaChange::convert_lists(stmt.label, lists)))
            }
            SchemaStatement::DropIndex { name, if_exists } => {
                // The definitions of the name, one per property: the active graph's index of
                // each goes. The name belongs to the database, and stays while another graph
                // has an index of it (#723).
                let catalog = self.effective_catalog();
                let named = catalog.indexes_named(&name);
                if named.is_empty() {
                    if if_exists {
                        return done(QueryResult::status("No change".to_string()));
                    }
                    return Err(invalid_reference(format!("Index '{name}' does not exist")));
                }
                let outcomes: Vec<NamedDrop> = named
                    .iter()
                    .map(|def| self.drop_named_index(change, def))
                    .collect();
                let targets: Vec<_> = named
                    .iter()
                    .filter_map(|def| crate::database::index::IndexTarget::of(&catalog, def))
                    .collect();
                let active = self.active_lpg_graph_key();
                let others: Vec<_> = self
                    .reachable_lpg_graphs()
                    .into_iter()
                    .filter(|(graph, _)| *graph != active)
                    .collect();
                let another_has = crate::database::index::any_graph_has(
                    &others,
                    &targets,
                    |(graph, store), target| self.has_index_of(graph, store, target),
                );
                let here = outcomes
                    .iter()
                    .any(|outcome| *outcome != NamedDrop::NotHere);
                if !here && another_has {
                    // Another graph's index is not this graph's to drop.
                    if if_exists {
                        return done(QueryResult::status("No change".to_string()));
                    }
                    return Err(invalid_reference(format!(
                        "Index '{name}' does not exist in this graph"
                    )));
                }
                // Held whether the name goes or stays: a second drop of it elsewhere could
                // count this graph's index as still there.
                change.claim(crate::database::standalone::name_claim("index name", &name));
                // The name stays while another graph lists its index under it, unless an
                // index here stays for another name: then the name goes everywhere. No
                // graph's index: a name an older release left behind, which this drop removes.
                let stays = another_has && !outcomes.contains(&NamedDrop::KeptForAnotherName);
                if !stays {
                    change.push(StandaloneOp::DropCatalog(CatalogKey::IndexName(
                        name.clone(),
                    )));
                }
                done(QueryResult::status(format!("Dropped index '{name}'")))
            }
            SchemaStatement::CreateConstraint(stmt) => {
                use crate::catalog::{ConstraintDefinition, ConstraintType};
                use grafeo_adapters::query::gql::ast::ConstraintKind;
                let kind = match stmt.constraint_kind {
                    ConstraintKind::Unique => ConstraintType::Unique,
                    ConstraintKind::NodeKey => ConstraintType::NodeKey,
                    ConstraintKind::NotNull => ConstraintType::NotNull,
                    ConstraintKind::Exists => ConstraintType::Exists,
                };
                // A constraint belongs to the schema it is made in, as a type does: its name
                // and its label are stored as `schema/name`.
                let label = self.effective_type_key(&stmt.label);
                let in_schema = self.current_schema.lock().is_some();
                for (what, given) in [
                    ("Constraint name", stmt.name.as_ref()),
                    ("Label", in_schema.then_some(&stmt.label)),
                ] {
                    if let Some(given) = given.filter(|given| given.contains('/')) {
                        return Err(semantic(format!(
                            "{what} '{given}' must not contain '/' (reserved as schema/graph separator)"
                        )));
                    }
                }
                let name = match &stmt.name {
                    Some(name) => name.clone(),
                    None => {
                        // The default name joins the properties with `_`, so a
                        // property `a_b` and the pair `(a, b)` share it: a
                        // different constraint that has it moves this one to
                        // the next free suffix. The same constraint keeps it,
                        // so creating it twice still fails.
                        let base = format!(
                            "{}_{}_{}",
                            stmt.label,
                            stmt.properties.join("_"),
                            kind.name_suffix()
                        )
                        .replace('/', "_");
                        let mut name = base.clone();
                        let mut suffix = 2;
                        while let Some(other) =
                            (self.effective_catalog()).constraint(&self.effective_type_key(&name))
                        {
                            if other.label == label
                                && other.properties == stmt.properties
                                && other.kind == kind
                            {
                                break;
                            }
                            name = format!("{base}_{suffix}");
                            suffix += 1;
                        }
                        name
                    }
                };
                let key = self.effective_type_key(&name);
                if self.effective_catalog().constraint(&key).is_some() {
                    if stmt.if_not_exists {
                        return done(QueryResult::status(format!(
                            "Constraint '{name}' already exists"
                        )));
                    }
                    return Err(semantic(format!("constraint '{name}' already exists")));
                }
                let def = ConstraintDefinition {
                    name: key,
                    label,
                    properties: stmt.properties.clone(),
                    kind,
                };
                change.push(StandaloneOp::PutCatalog(CatalogRecord::Constraint(
                    constraint_record(&def),
                )));
                self.index_rule(change, &stmt, kind)?;
                done(QueryResult::status(format!(
                    "Created {} constraint '{name}'",
                    kind.name_suffix()
                )))
            }
            SchemaStatement::DropConstraint { name, if_exists } => {
                let key = self.effective_type_key(&name);
                if self.effective_catalog().constraint(&key).is_none() {
                    if if_exists {
                        return done(QueryResult::status(format!(
                            "No constraint '{name}' to drop"
                        )));
                    }
                    return Err(invalid_reference(format!(
                        "constraint '{name}' does not exist"
                    )));
                }
                let stays = self.index_that_stays(&name);
                change.push(StandaloneOp::DropCatalog(CatalogKey::Constraint(key)));
                done(QueryResult::status(format!(
                    "Dropped constraint '{name}'{stays}"
                )))
            }
            SchemaStatement::CreateGraphType(stmt) => {
                use crate::catalog::GraphTypeDefinition;

                let effective_name = self.effective_type_key(&stmt.name);
                let exists = self
                    .effective_catalog()
                    .get_graph_type_def(&effective_name)
                    .is_some();
                // OR REPLACE drops the graph type it replaces first (ISO/IEC
                // 39075:2024 12.6, General Rule 2), which 12.7 refuses for
                // the type of a graph: before anything is declared.
                if stmt.or_replace
                    && let Some(graph) =
                        self.graph_typed_by(&self.effective_catalog(), &effective_name)
                {
                    return Err(Self::graph_type_in_use(&stmt.name, &graph));
                }
                // Refused, or nothing to do, before its element types are
                // declared.
                if exists && !stmt.or_replace {
                    if stmt.if_not_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(semantic(
                        CatalogError::TypeAlreadyExists(effective_name).to_string(),
                    ));
                }

                // What it replaces, whose own declarations it may change.
                let replaced = self
                    .effective_catalog()
                    .get_graph_type_def(&effective_name)
                    .filter(|_| exists);

                // GG04: LIKE clause copies type from existing graph
                let (mut node_types, mut edge_types, open) =
                    if let Some(ref like_graph) = stmt.like_graph {
                        // Infer types from the graph's bound type, or use its
                        // existing types: the graph's key in the current
                        // schema, as CREATE GRAPH ... LIKE resolves it
                        let like_key = self.effective_graph_key(like_graph);
                        if let Some(type_name) =
                            self.effective_catalog().get_graph_type_binding(&like_key)
                        {
                            if let Some(existing) = self
                                .effective_catalog()
                                .schema()
                                .and_then(|s| s.get_graph_type(&type_name))
                            {
                                (
                                    existing.allowed_node_types.clone(),
                                    existing.allowed_edge_types.clone(),
                                    existing.open,
                                )
                            } else {
                                (Vec::new(), Vec::new(), true)
                            }
                        } else {
                            // An untyped graph's type is the open graph type,
                            // which declares nothing: the catalog's node and
                            // edge types are not the graph's.
                            (Vec::new(), Vec::new(), true)
                        }
                    } else {
                        // Prefix element type names with schema for consistency
                        let nt = stmt
                            .node_types
                            .iter()
                            .map(|n| self.effective_type_key(n))
                            .collect();
                        let et = stmt
                            .edge_types
                            .iter()
                            .map(|n| self.effective_type_key(n))
                            .collect();
                        (nt, et, stmt.open)
                    };

                let (nodes, edges) = self.declare_inline_types(
                    &stmt.inline_types,
                    &effective_name,
                    replaced.as_ref(),
                    change,
                )?;
                for (names, declared) in [(&mut node_types, nodes), (&mut edge_types, edges)] {
                    for name in declared {
                        if !names.contains(&name) {
                            names.push(name);
                        }
                    }
                }

                let def = GraphTypeDefinition {
                    name: effective_name.clone(),
                    allowed_node_types: node_types,
                    allowed_edge_types: edge_types,
                    open,
                };
                // What it stops listing goes, as with `ALTER GRAPH TYPE ... DROP`.
                let stopped_listing = |before: &[String], after: &[String]| -> Vec<String> {
                    before
                        .iter()
                        .filter(|name| !after.contains(name))
                        .cloned()
                        .collect()
                };
                let gone = match &replaced {
                    Some(old) => self.drop_types_only_listed_by(
                        &effective_name,
                        &stopped_listing(&old.allowed_node_types, &def.allowed_node_types),
                        &stopped_listing(&old.allowed_edge_types, &def.allowed_edge_types),
                        change,
                    )?,
                    None => Vec::new(),
                };
                // A standalone type it lists keeps applying by its label (#764).
                self.mark_standalone_types(
                    &def.allowed_node_types,
                    &def.allowed_edge_types,
                    change,
                )?;
                // The type it replaces is dropped first, which also drops
                // the bindings a dropped graph left to its name.
                if exists {
                    change.push(StandaloneOp::DropCatalog(CatalogKey::GraphType(
                        effective_name,
                    )));
                }
                change.push(StandaloneOp::PutCatalog(CatalogRecord::GraphType(
                    graph_type_record(&def),
                )));
                done(QueryResult::status(format!(
                    "Created graph type '{}'{}",
                    stmt.name,
                    types_gone(&gone)
                )))
            }
            SchemaStatement::DropGraphType { name, if_exists } => {
                let effective_name = self.effective_type_key(&name);
                // A graph type that a graph has as its type stays, also with
                // IF EXISTS, which only spares one that does not exist
                // (ISO/IEC 39075:2024 12.7, Syntax Rule 6, General Rule 1).
                if let Some(graph) = self.graph_typed_by(&self.effective_catalog(), &effective_name)
                {
                    return Err(Self::graph_type_in_use(&name, &graph));
                }
                if self
                    .effective_catalog()
                    .get_graph_type_def(&effective_name)
                    .is_none()
                {
                    if if_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(invalid_reference(
                        CatalogError::TypeNotFound(effective_name).to_string(),
                    ));
                }
                let def = self.effective_catalog().get_graph_type_def(&effective_name);
                let (nodes, edges) = def.map_or_else(Default::default, |def| {
                    (def.allowed_node_types, def.allowed_edge_types)
                });
                let gone =
                    self.drop_types_only_listed_by(&effective_name, &nodes, &edges, change)?;
                change.push(StandaloneOp::DropCatalog(CatalogKey::GraphType(
                    effective_name,
                )));
                done(QueryResult::status(format!(
                    "Dropped graph type '{name}'{}",
                    types_gone(&gone)
                )))
            }
            SchemaStatement::CreateSchema {
                name,
                if_not_exists,
            } => {
                if name.contains('/') {
                    return Err(semantic(format!(
                        "Schema name '{name}' must not contain '/' (reserved as schema/graph separator)"
                    )));
                }
                if self.effective_catalog().schema_names().contains(&name) {
                    if if_not_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(semantic(
                        CatalogError::SchemaAlreadyExists(name).to_string(),
                    ));
                }
                change.push(StandaloneOp::PutCatalog(CatalogRecord::Schema(
                    SchemaRecord { name: name.clone() },
                )));
                // The schema's default graph partition, so that SESSION SET
                // SCHEMA + queries work without an explicit graph.
                let default_key = format!("{name}/{SCHEMA_DEFAULT_GRAPH}");
                if self.named_graph(&default_key).is_none() {
                    change.push(StandaloneOp::CreateGraph { name: default_key });
                }
                done(QueryResult::status(format!("Created schema '{name}'")))
            }
            SchemaStatement::DropSchema { name, if_exists } => {
                // ISO/IEC 39075 Section 12.3: schema must be empty before dropping.
                // The auto-created __default__ graph is exempt from the check.
                let prefix = format!("{name}/");
                let default_graph_key = format!("{name}/{SCHEMA_DEFAULT_GRAPH}");
                let has_graphs = self
                    .reachable_named_graphs()
                    .iter()
                    .any(|(g, _)| g.starts_with(&prefix) && *g != default_graph_key);
                let has_types = self
                    .effective_catalog()
                    .all_node_type_names()
                    .iter()
                    .any(|n| n.starts_with(&prefix))
                    || self
                        .effective_catalog()
                        .all_edge_type_names()
                        .iter()
                        .any(|n| n.starts_with(&prefix))
                    || self
                        .effective_catalog()
                        .all_graph_type_names()
                        .iter()
                        .any(|n| n.starts_with(&prefix));
                if has_graphs || has_types {
                    return Err(semantic(format!(
                        "Schema '{name}' is not empty: drop all graphs and types first"
                    )));
                }
                if !self.effective_catalog().schema_names().contains(&name) {
                    if if_exists {
                        return done(QueryResult::status("No change"));
                    }
                    return Err(invalid_reference(
                        CatalogError::SchemaNotFound(name).to_string(),
                    ));
                }
                change.push(StandaloneOp::DropCatalog(CatalogKey::Schema(name.clone())));
                // The auto-created default graph partition goes with it.
                if self.named_graph(&default_graph_key).is_some() {
                    if !self.in_transaction() {
                        crate::database::standalone::refuse_drop_with_open_changes(
                            &self.transaction_manager,
                            held,
                            &default_graph_key,
                        )?;
                    }
                    self.drop_names_only_graph_had(change, &default_graph_key);
                    change.push(StandaloneOp::DropGraph {
                        name: default_graph_key,
                    });
                }
                Ok((
                    QueryResult::status(format!("Dropped schema '{name}'")),
                    AfterSchemaChange::LeaveSchema(name),
                ))
            }
            SchemaStatement::AlterNodeType(stmt) => {
                use grafeo_adapters::query::gql::ast::TypeAlteration;
                let effective_name = self.effective_type_key(&stmt.name);
                // The whole statement or nothing: the alterations apply to a
                // copy of the type, which replaces it once all of them pass.
                let mut def = self
                    .effective_catalog()
                    .get_node_type(&effective_name)
                    .ok_or_else(|| {
                        invalid_reference(
                            CatalogError::TypeNotFound(effective_name.clone()).to_string(),
                        )
                    })?;
                for alt in &stmt.alterations {
                    match alt {
                        TypeAlteration::AddProperty(prop) => crate::catalog::add_property(
                            &effective_name,
                            &mut def.properties,
                            typed_property(prop)?,
                        ),
                        TypeAlteration::DropProperty(name) => crate::catalog::drop_property(
                            &effective_name,
                            &mut def.properties,
                            name,
                        ),
                    }
                    .map_err(|e| semantic(e.to_string()))?;
                }
                change.push(StandaloneOp::PutCatalog(CatalogRecord::NodeType(
                    node_type_record(&def),
                )));
                done(QueryResult::status(format!(
                    "Altered node type '{}'",
                    stmt.name
                )))
            }
            SchemaStatement::AlterEdgeType(stmt) => {
                use grafeo_adapters::query::gql::ast::TypeAlteration;
                let effective_name = self.effective_type_key(&stmt.name);
                // The whole statement or nothing (see ALTER NODE TYPE).
                let mut def = self
                    .effective_catalog()
                    .get_edge_type_def(&effective_name)
                    .ok_or_else(|| {
                        invalid_reference(
                            CatalogError::TypeNotFound(effective_name.clone()).to_string(),
                        )
                    })?;
                for alt in &stmt.alterations {
                    match alt {
                        TypeAlteration::AddProperty(prop) => crate::catalog::add_property(
                            &effective_name,
                            &mut def.properties,
                            typed_property(prop)?,
                        ),
                        TypeAlteration::DropProperty(name) => crate::catalog::drop_property(
                            &effective_name,
                            &mut def.properties,
                            name,
                        ),
                    }
                    .map_err(|e| semantic(e.to_string()))?;
                }
                change.push(StandaloneOp::PutCatalog(CatalogRecord::EdgeType(
                    edge_type_record(&def)?,
                )));
                done(QueryResult::status(format!(
                    "Altered edge type '{}'",
                    stmt.name
                )))
            }
            SchemaStatement::AlterGraphType(stmt) => {
                use grafeo_adapters::query::gql::ast::GraphTypeAlteration;
                let effective_name = self.effective_type_key(&stmt.name);
                // The whole statement or nothing (see ALTER NODE TYPE); the
                // graphs of the type keep it.
                let mut def = self
                    .effective_catalog()
                    .get_graph_type_def(&effective_name)
                    .ok_or_else(|| {
                        invalid_reference(
                            CatalogError::TypeNotFound(effective_name.clone()).to_string(),
                        )
                    })?;
                let (nodes_before, edges_before) = (
                    def.allowed_node_types.clone(),
                    def.allowed_edge_types.clone(),
                );
                // Adding replaces nothing: another declaration of a type that exists fails.
                self.declare_inline_types(&stmt.inline_types, &effective_name, None, change)?;
                // A type is named as the graph type lists it: by its key in the current
                // schema, as CREATE GRAPH TYPE lists its types.
                for alt in &stmt.alterations {
                    match alt {
                        GraphTypeAlteration::AddNodeType(name) => {
                            let key = self.effective_type_key(name);
                            if !def.allowed_node_types.contains(&key) {
                                def.allowed_node_types.push(key);
                            }
                        }
                        GraphTypeAlteration::DropNodeType(name) => {
                            let key = self.effective_type_key(name);
                            def.allowed_node_types.retain(|t| *t != key);
                        }
                        GraphTypeAlteration::AddEdgeType(name) => {
                            let key = self.effective_type_key(name);
                            if !def.allowed_edge_types.contains(&key) {
                                def.allowed_edge_types.push(key);
                            }
                        }
                        GraphTypeAlteration::DropEdgeType(name) => {
                            let key = self.effective_type_key(name);
                            def.allowed_edge_types.retain(|t| *t != key);
                        }
                    }
                }
                let removed = |before: Vec<String>, after: &[String]| -> Vec<String> {
                    before
                        .into_iter()
                        .filter(|name| !after.contains(name))
                        .collect()
                };
                let added = |before: &[String], after: &[String]| -> Vec<String> {
                    after
                        .iter()
                        .filter(|name| !before.contains(name))
                        .cloned()
                        .collect()
                };
                self.mark_standalone_types(
                    &added(&nodes_before, &def.allowed_node_types),
                    &added(&edges_before, &def.allowed_edge_types),
                    change,
                )?;
                let gone = self.drop_types_only_listed_by(
                    &effective_name,
                    &removed(nodes_before, &def.allowed_node_types),
                    &removed(edges_before, &def.allowed_edge_types),
                    change,
                )?;
                change.push(StandaloneOp::PutCatalog(CatalogRecord::GraphType(
                    graph_type_record(&def),
                )));
                done(QueryResult::status(format!(
                    "Altered graph type '{}'{}",
                    stmt.name,
                    types_gone(&gone)
                )))
            }
            SchemaStatement::CreateProcedure(stmt) => {
                use crate::catalog::ProcedureDefinition;

                // A name registered on the database's configuration exists: it is never
                // replaced.
                if self.procedures.get_by_name(&stmt.name).is_some() {
                    if stmt.or_replace {
                        return Err(semantic(format!(
                            "Procedure '{}' is registered on the database's configuration: \
                             CREATE OR REPLACE PROCEDURE does not replace it",
                            stmt.name
                        )));
                    }
                    if stmt.if_not_exists {
                        return done(QueryResult::empty());
                    }
                    return Err(semantic(
                        CatalogError::ProcedureAlreadyExists(stmt.name.clone()).to_string(),
                    ));
                }
                if !stmt.or_replace && self.effective_catalog().get_procedure(&stmt.name).is_some()
                {
                    if stmt.if_not_exists {
                        return done(QueryResult::empty());
                    }
                    return Err(semantic(
                        CatalogError::ProcedureAlreadyExists(stmt.name.clone()).to_string(),
                    ));
                }
                let def = ProcedureDefinition {
                    name: stmt.name.clone(),
                    params: stmt
                        .params
                        .iter()
                        .map(|p| (p.name.clone(), p.param_type.clone()))
                        .collect(),
                    returns: stmt
                        .returns
                        .iter()
                        .map(|r| (r.name.clone(), r.return_type.clone()))
                        .collect(),
                    body: stmt.body.clone(),
                };
                change.push(StandaloneOp::PutCatalog(CatalogRecord::Procedure(
                    procedure_record(&def),
                )));
                done(QueryResult::status(format!(
                    "Created procedure '{}'",
                    stmt.name
                )))
            }
            SchemaStatement::DropProcedure { name, if_exists } => {
                if self.procedures.get_by_name(&name).is_some() {
                    return Err(semantic(format!(
                        "Procedure '{name}' is registered on the database's configuration: \
                         DROP PROCEDURE drops only a stored procedure"
                    )));
                }
                if self.effective_catalog().get_procedure(&name).is_none() {
                    if if_exists {
                        return done(QueryResult::empty());
                    }
                    return Err(invalid_reference(
                        CatalogError::ProcedureNotFound(name).to_string(),
                    ));
                }
                change.push(StandaloneOp::DropCatalog(CatalogKey::Procedure(
                    name.clone(),
                )));
                done(QueryResult::status(format!("Dropped procedure '{name}'")))
            }
            SchemaStatement::ShowIndexes
            | SchemaStatement::ShowConstraints
            | SchemaStatement::ShowNodeTypes
            | SchemaStatement::ShowEdgeTypes
            | SchemaStatement::ShowGraphTypes
            | SchemaStatement::ShowGraphType(_)
            | SchemaStatement::ShowCurrentGraphType
            | SchemaStatement::ShowGraphs
            | SchemaStatement::ShowSchemas => Err(Error::Internal(
                "a SHOW statement changes nothing: it runs before the hold".to_string(),
            )),
        }
    }

    /// Before `cmd` builds a vector index in the active graph, converts the
    /// lists of numbers its property holds on the label's nodes to vectors,
    /// and refuses the statement for a list or vector the index could not
    /// take (see `database::index::vector_index_lists`). The conversion is an
    /// implicit transaction, all or none, committed before the index, which
    /// takes effect at once: inside an open transaction, whose rollback
    /// would undo the conversion and keep the index, a statement with lists
    /// to convert is refused.
    ///
    /// # Errors
    ///
    /// The check that refuses the index, the refusal inside a transaction,
    /// or the conversion's error.
    #[cfg(feature = "gql")]
    fn convert_vector_index_lists(
        &self,
        cmd: &grafeo_adapters::query::gql::ast::SchemaStatement,
    ) -> Result<()> {
        #[cfg(feature = "vector-index")]
        {
            use grafeo_adapters::query::gql::ast::{IndexKind, SchemaStatement};

            let targets: Vec<(&str, &str, Option<usize>)> = match cmd {
                // IF NOT EXISTS of a name in use keeps that index and
                // converts nothing.
                SchemaStatement::CreateVectorIndex(stmt)
                    if stmt.if_not_exists
                        && self.index_name_in_use(
                            &stmt.name,
                            &stmt.node_label,
                            std::slice::from_ref(&stmt.property),
                            IndexKind::Vector,
                        ) =>
                {
                    return Ok(());
                }
                SchemaStatement::CreateVectorIndex(stmt) => {
                    vec![(&stmt.node_label, &stmt.property, stmt.dimensions)]
                }
                SchemaStatement::CreateIndex(stmt) if stmt.index_kind == IndexKind::Vector => stmt
                    .properties
                    .iter()
                    .map(|property| {
                        (
                            stmt.label.as_str(),
                            property.as_str(),
                            stmt.options.dimensions,
                        )
                    })
                    .collect(),
                _ => return Ok(()),
            };
            for (label, property, dimensions) in targets {
                self.convert_vector_lists_on(label, property, dimensions)?;
            }
        }
        let _ = cmd;
        Ok(())
    }

    /// Converts the lists of numbers `property` holds on the nodes with
    /// `label` in the active graph to vectors, for a vector index of
    /// `dimensions`, as one implicit transaction.
    ///
    /// # Errors
    ///
    /// As [`convert_vector_index_lists`](Self::convert_vector_index_lists).
    #[cfg(all(feature = "gql", feature = "vector-index"))]
    fn convert_vector_lists_on(
        &self,
        label: &str,
        property: &str,
        dimensions: Option<usize>,
    ) -> Result<()> {
        use crate::database::index::{
            convert_vector_lists, lists_in_a_transaction, vector_index_lists,
        };

        let Some(store) = self.active_lpg_store() else {
            return Ok(());
        };
        let lists = vector_index_lists(&*store, label, property, dimensions)?;
        if lists.is_empty() {
            return Ok(());
        }
        if self.in_transaction() {
            return Err(lists_in_a_transaction(label, property, lists.len()));
        }
        self.write(|writer| convert_vector_lists(writer, property, lists))
    }

    /// Adds to `change` the put of a vector index of `property` on the nodes
    /// with `label` in the active graph, built from their vectors (see
    /// `database::index::vector_index_at`). Whether the build met a list,
    /// written after the conversion before the statement's hold: it is
    /// converted once the index is in.
    ///
    /// # Errors
    ///
    /// The errors of the build, the refusal of a list inside a transaction,
    /// and an error in a build without the `vector-index` feature.
    #[cfg(feature = "gql")]
    fn vector_index_change(
        &self,
        change: &mut crate::transaction::StandaloneChange,
        label: &str,
        property: &str,
        dimensions: Option<usize>,
        metric: Option<&str>,
    ) -> Result<bool> {
        #[cfg(feature = "vector-index")]
        {
            let graph = self.active_lpg_graph_key();
            let store = self
                .active_lpg_store()
                .map_or_else(|| self.require_root_store("a vector index"), Ok)?;
            // Held by the change until the index is in.
            if let Some(grant) = crate::database::index::reserve_index_build(
                &store,
                label,
                grafeo_core::graph::rowgroup::vector_index_bytes_per_node(
                    dimensions,
                    grafeo_core::index::vector::QuantizationType::None,
                ),
            )? {
                change.hold(grant);
            }
            let mut lists = 0;
            let index = crate::database::index::vector_index_at(
                &*store,
                label,
                property,
                dimensions,
                metric,
                None,
                None,
                grafeo_core::index::vector::QuantizationType::None,
                ReadView::latest(),
                Some(&mut lists),
            )?;
            if lists > 0 && self.in_transaction() {
                return Err(crate::database::index::lists_in_a_transaction(
                    label, property, lists,
                ));
            }
            let record = crate::database::index::vector_index_record(
                graph.as_deref(),
                label,
                property,
                &index,
            )?;
            change.push_built(
                grafeo_common::change::StandaloneOp::PutCatalog(
                    grafeo_common::storage::catalog_record::CatalogRecord::Index(record),
                ),
                crate::transaction::BuiltIndex::Vector(index),
            );
            Ok(lists > 0)
        }
        #[cfg(not(feature = "vector-index"))]
        {
            let _ = (change, label, property, dimensions, metric);
            Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(
                    "this build has no vector indexes (the `vector-index` feature)",
                ),
            ))
        }
    }

    /// Whether creating index `name` (of `kind`, on `label` and
    /// `properties`) would give the name a second meaning: the name stands
    /// for another label, property set or kind, or the active graph has the
    /// index already, as its transaction leaves it. The same definition in
    /// another graph is not a second meaning: index names are the catalog's,
    /// the indexes each graph's.
    #[cfg(feature = "gql")]
    fn index_name_in_use(
        &self,
        name: &str,
        label: &str,
        properties: &[String],
        kind: grafeo_adapters::query::gql::ast::IndexKind,
    ) -> bool {
        use crate::catalog::IndexType;
        use crate::database::index::IndexTarget;
        use grafeo_adapters::query::gql::ast::IndexKind;

        let named: Vec<_> = self
            .effective_catalog()
            .all_indexes()
            .into_iter()
            .filter(|def| def.name == name)
            .collect();
        if named.is_empty() {
            return false;
        }
        let index_type = match kind {
            IndexKind::Property => IndexType::Hash,
            IndexKind::BTree => IndexType::BTree,
            IndexKind::Text => IndexType::FullText,
            IndexKind::Vector => IndexType::Vector,
        };
        let same_definition = named.len() == properties.len()
            && named.iter().all(|def| {
                def.index_type == index_type
                    && self
                        .effective_catalog()
                        .get_label_name(def.label)
                        .is_some_and(|known| *known == *label)
                    && self
                        .effective_catalog()
                        .get_property_key_name(def.property_key)
                        .is_some_and(|key| properties.iter().any(|p| **p == *key))
            });
        if !same_definition {
            return true;
        }
        let Some(store) = self.active_lpg_store() else {
            return false;
        };
        let graph = self.active_lpg_graph_key();
        properties.iter().all(|property| {
            let target = IndexTarget {
                kind: index_type,
                label: Arc::from(label),
                property: Arc::from(property.as_str()),
            };
            self.has_index_of(&graph, &store, &target)
        })
    }

    /// Drops the index of the active graph that `def`, a definition of the
    /// name `DROP INDEX` drops, stands for, as the transaction leaves the
    /// graph's indexes: the text or vector index of its label and property
    /// for a full-text or vector one. Else the property index of its label
    /// and property, or, without one, the index of its property on every
    /// label, unless another name still stands for the index.
    #[cfg(feature = "gql")]
    fn drop_named_index(
        &self,
        change: &mut crate::transaction::StandaloneChange,
        def: &crate::catalog::IndexDefinition,
    ) -> NamedDrop {
        use crate::catalog::IndexType;
        use grafeo_common::storage::catalog_record::IndexKeyRecord;

        let catalog = self.effective_catalog();
        let (Some(target), Some(store)) = (
            crate::database::index::IndexTarget::of(&catalog, def),
            self.active_lpg_store(),
        ) else {
            return NamedDrop::NotHere;
        };
        let graph = self.active_lpg_graph_key();
        if let Some(key) = target.search_key() {
            if !self.has_index_of(&graph, &store, &target) {
                return NamedDrop::NotHere;
            }
            change.push(crate::database::index::drop_index(graph.as_deref(), key));
            return NamedDrop::Dropped;
        }
        let there = self.property_indexes_on(&graph, &*store, &target.label, &target.property);
        let others = catalog.all_indexes();
        let mut others = others.iter().filter(|other| {
            other.name != def.name
                && other.property_key == def.property_key
                && matches!(other.index_type, IndexType::Hash | IndexType::BTree)
        });
        if there.this_label {
            if others.any(|other| other.label == def.label) {
                return NamedDrop::KeptForAnotherName;
            }
            change.push(crate::database::index::drop_label_index(
                graph.as_deref(),
                &target.label,
                &target.property,
            ));
            return NamedDrop::Dropped;
        }
        if !there.every_label {
            return NamedDrop::NotHere;
        }
        if others.next().is_some() {
            return NamedDrop::KeptForAnotherName;
        }
        change.push(crate::database::index::drop_index(
            graph.as_deref(),
            IndexKeyRecord::Property {
                key: target.property.to_string(),
            },
        ));
        NamedDrop::Dropped
    }

    /// Adds to `change` the put of a text index of `property` on the nodes
    /// with `label` in the active graph, with the text index options of
    /// `options`, built from their text values.
    ///
    /// # Errors
    ///
    /// An invalid-value error for options no text index takes, and an error
    /// in a build without the `text-index` feature.
    #[cfg(feature = "gql")]
    fn text_index_change(
        &self,
        change: &mut crate::transaction::StandaloneChange,
        label: &str,
        property: &str,
        options: &grafeo_adapters::query::gql::ast::IndexOptions,
    ) -> Result<()> {
        #[cfg(feature = "text-index")]
        {
            let options = grafeo_core::index::text::TextIndexOptions::from_parts(
                options.k1,
                options.b,
                options.tokenizer.as_deref(),
                options.stop_words.as_deref(),
            )?;
            let graph = self.active_lpg_graph_key();
            let store = self
                .active_lpg_store()
                .map_or_else(|| self.require_root_store("a text index"), Ok)?;
            // Held by the change until the index is in.
            if let Some(grant) = crate::database::index::reserve_index_build(
                &store,
                label,
                grafeo_core::graph::rowgroup::TEXT_INDEX_BYTES_PER_NODE,
            )? {
                change.hold(grant);
            }
            let index =
                crate::database::index::text_index_from_data(&*store, label, property, &options)?;
            change.push_built(
                crate::database::index::put_index(
                    graph.as_deref(),
                    crate::database::index::text_index_kind(label, property, &options)?,
                ),
                crate::transaction::BuiltIndex::Text(index),
            );
            Ok(())
        }
        #[cfg(not(feature = "text-index"))]
        {
            let _ = (change, label, property, options);
            Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(
                    "this build has no text indexes (the `text-index` feature)",
                ),
            ))
        }
    }

    /// Returns a table of the active graph's indexes, as its transaction
    /// leaves them: the ones `CREATE INDEX` made, by name, and the ones made
    /// through the API, whose name is null (and whose label is null for a
    /// property index, which covers every label). A name whose index only
    /// another graph has is not listed (#723).
    #[cfg(feature = "gql")]
    fn execute_show_indexes(&self) -> Result<QueryResult> {
        let store = self.active_lpg_store();
        let graph = self.active_lpg_graph_key();
        let mut indexes = crate::database::index::listed_indexes(
            &self.effective_catalog(),
            store.as_deref(),
            |target| {
                store
                    .as_deref()
                    .is_some_and(|store| self.has_index_of(&graph, store, target))
            },
        );
        self.hide_indexes_dropped_here(&mut indexes);
        let columns = vec![
            "name".to_string(),
            "type".to_string(),
            "label".to_string(),
            "property".to_string(),
        ];
        let rows: Vec<Vec<Value>> = indexes
            .into_iter()
            .map(|index| {
                vec![
                    index.name.map_or(Value::Null, Value::from),
                    Value::from(format!("{:?}", index.kind)),
                    index.label.map_or(Value::Null, Value::from),
                    Value::from(index.property),
                ]
            })
            .collect();
        Ok(QueryResult {
            columns,
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns a table of all constraints (currently metadata-only).
    #[cfg(feature = "gql")]
    fn execute_show_constraints(&self) -> Result<QueryResult> {
        let schema = self.current_schema.lock().clone();
        let short = |name: &str| match &schema {
            Some(_) => Value::from(crate::catalog::unqualified(name)),
            None => Value::from(name),
        };
        let rows = self
            .effective_catalog()
            .constraints()
            .into_iter()
            .filter(|def| def.schema() == schema.as_deref())
            .map(|def| {
                vec![
                    short(&def.name),
                    Value::from(def.kind.display_name()),
                    short(&def.label),
                    Value::from(def.properties.join(", ")),
                ]
            })
            .collect();
        Ok(QueryResult {
            columns: vec![
                "name".to_string(),
                "type".to_string(),
                "label".to_string(),
                "properties".to_string(),
            ],
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns a table of all registered node types in the current schema.
    #[cfg(feature = "gql")]
    fn execute_show_node_types(&self) -> Result<QueryResult> {
        let columns = vec![
            "name".to_string(),
            "properties".to_string(),
            "constraints".to_string(),
            "parents".to_string(),
        ];
        let schema = self.current_schema.lock().clone();
        let all_names = self.effective_catalog().all_node_type_names();
        let type_names: Vec<String> = match &schema {
            Some(s) => {
                let prefix = format!("{s}/");
                all_names
                    .into_iter()
                    .filter_map(|n| n.strip_prefix(&prefix).map(String::from))
                    .collect()
            }
            None => all_names.into_iter().filter(|n| !n.contains('/')).collect(),
        };
        let rows: Vec<Vec<Value>> = type_names
            .into_iter()
            .filter_map(|name| {
                let lookup = match &schema {
                    Some(s) => format!("{s}/{name}"),
                    None => name.clone(),
                };
                let def = self.effective_catalog().get_node_type(&lookup)?;
                let props: Vec<String> = def
                    .properties
                    .iter()
                    .map(|p| {
                        let nullable = if p.nullable { "" } else { " NOT NULL" };
                        format!("{} {}{}", p.name, p.data_type, nullable)
                    })
                    .collect();
                let constraints: Vec<String> =
                    def.constraints.iter().map(ToString::to_string).collect();
                let parents = def.parent_types.join(", ");
                Some(vec![
                    Value::from(name),
                    Value::from(props.join(", ")),
                    Value::from(constraints.join(", ")),
                    Value::from(parents),
                ])
            })
            .collect();
        Ok(QueryResult {
            columns,
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns a table of all registered edge types in the current schema.
    #[cfg(feature = "gql")]
    fn execute_show_edge_types(&self) -> Result<QueryResult> {
        let columns = vec![
            "name".to_string(),
            "properties".to_string(),
            "source_types".to_string(),
            "target_types".to_string(),
        ];
        let schema = self.current_schema.lock().clone();
        let all_names = self.effective_catalog().all_edge_type_names();
        let type_names: Vec<String> = match &schema {
            Some(s) => {
                let prefix = format!("{s}/");
                all_names
                    .into_iter()
                    .filter_map(|n| n.strip_prefix(&prefix).map(String::from))
                    .collect()
            }
            None => all_names.into_iter().filter(|n| !n.contains('/')).collect(),
        };
        let rows: Vec<Vec<Value>> = type_names
            .into_iter()
            .filter_map(|name| {
                let lookup = match &schema {
                    Some(s) => format!("{s}/{name}"),
                    None => name.clone(),
                };
                let def = self.effective_catalog().get_edge_type_def(&lookup)?;
                let props: Vec<String> = def
                    .properties
                    .iter()
                    .map(|p| {
                        let nullable = if p.nullable { "" } else { " NOT NULL" };
                        format!("{} {}{}", p.name, p.data_type, nullable)
                    })
                    .collect();
                let src = def.source_node_types.join(", ");
                let tgt = def.target_node_types.join(", ");
                Some(vec![
                    Value::from(name),
                    Value::from(props.join(", ")),
                    Value::from(src),
                    Value::from(tgt),
                ])
            })
            .collect();
        Ok(QueryResult {
            columns,
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns a table of all registered graph types in the current schema.
    #[cfg(feature = "gql")]
    fn execute_show_graph_types(&self) -> Result<QueryResult> {
        let columns = vec![
            "name".to_string(),
            "open".to_string(),
            "node_types".to_string(),
            "edge_types".to_string(),
        ];
        let schema = self.current_schema.lock().clone();
        let all_names = self.effective_catalog().all_graph_type_names();
        let type_names: Vec<String> = match &schema {
            Some(s) => {
                let prefix = format!("{s}/");
                all_names
                    .into_iter()
                    .filter_map(|n| n.strip_prefix(&prefix).map(String::from))
                    .collect()
            }
            None => all_names.into_iter().filter(|n| !n.contains('/')).collect(),
        };
        let rows: Vec<Vec<Value>> = type_names
            .into_iter()
            .filter_map(|name| {
                let lookup = match &schema {
                    Some(s) => format!("{s}/{name}"),
                    None => name.clone(),
                };
                let def = self.effective_catalog().get_graph_type_def(&lookup)?;
                // Strip schema prefix from allowed type names for display
                let strip = |n: &String| -> String {
                    match &schema {
                        Some(s) => n.strip_prefix(&format!("{s}/")).unwrap_or(n).to_string(),
                        None => n.clone(),
                    }
                };
                let node_types: Vec<String> = def.allowed_node_types.iter().map(strip).collect();
                let edge_types: Vec<String> = def.allowed_edge_types.iter().map(strip).collect();
                Some(vec![
                    Value::from(name),
                    Value::from(def.open),
                    Value::from(node_types.join(", ")),
                    Value::from(edge_types.join(", ")),
                ])
            })
            .collect();
        Ok(QueryResult {
            columns,
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns the list of named graphs visible in the current schema context.
    ///
    /// When a session schema is set, only graphs belonging to that schema are
    /// shown (their compound prefix is stripped). When no schema is set, graphs
    /// without a schema prefix are shown (the default schema).
    #[cfg(feature = "gql")]
    fn execute_show_graphs(&self) -> Result<QueryResult> {
        let schema = self.current_schema.lock().clone();
        let mut all_names = self
            .root_store()
            .map_or_default(|store| store.graph_names());
        {
            let pending = self.stores.pending_graphs.read();
            all_names.retain(|name| !pending.dropped.contains(name));
            all_names.extend(
                pending
                    .created
                    .keys()
                    .filter(|name| {
                        self.root_store()
                            .is_none_or(|root| root.graph(name).is_none())
                    })
                    .cloned(),
            );
        }

        let mut names: Vec<String> = match &schema {
            Some(s) => {
                let prefix = format!("{s}/");
                all_names
                    .into_iter()
                    .filter_map(|n| n.strip_prefix(&prefix).map(String::from))
                    .filter(|n| n != SCHEMA_DEFAULT_GRAPH)
                    .collect()
            }
            None => all_names.into_iter().filter(|n| !n.contains('/')).collect(),
        };
        names.sort_unstable();

        let rows: Vec<Vec<Value>> = names.into_iter().map(|n| vec![Value::from(n)]).collect();
        Ok(QueryResult {
            columns: vec!["name".to_string()],
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns the list of all schema namespaces.
    #[cfg(feature = "gql")]
    fn execute_show_schemas(&self) -> Result<QueryResult> {
        let mut names = self.effective_catalog().schema_names();
        names.sort_unstable();
        let rows: Vec<Vec<Value>> = names.into_iter().map(|n| vec![Value::from(n)]).collect();
        Ok(QueryResult {
            columns: vec!["name".to_string()],
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns detailed info for a specific graph type.
    #[cfg(feature = "gql")]
    fn execute_show_graph_type(&self, name: &str) -> Result<QueryResult> {
        use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind};

        let def = self
            .effective_catalog()
            .get_graph_type_def(name)
            .ok_or_else(|| {
                Error::from(QueryError::new(
                    QueryErrorKind::InvalidReference,
                    format!("Graph type '{name}' not found"),
                ))
            })?;

        let columns = vec![
            "name".to_string(),
            "open".to_string(),
            "node_types".to_string(),
            "edge_types".to_string(),
        ];
        let rows = vec![vec![
            Value::from(def.name),
            Value::from(def.open),
            Value::from(def.allowed_node_types.join(", ")),
            Value::from(def.allowed_edge_types.join(", ")),
        ]];
        Ok(QueryResult {
            columns,
            column_types: Vec::new(),
            rows,
            ..QueryResult::empty()
        })
    }

    /// Returns the graph type bound to the current graph.
    #[cfg(feature = "gql")]
    fn execute_show_current_graph_type(&self) -> Result<QueryResult> {
        let graph_name = self
            .current_graph()
            .unwrap_or_else(|| "default".to_string());
        let columns = vec![
            "graph".to_string(),
            "graph_type".to_string(),
            "open".to_string(),
            "node_types".to_string(),
            "edge_types".to_string(),
        ];

        if let Some(type_name) = self.effective_catalog().get_graph_type_binding(&graph_name)
            && let Some(def) = self.effective_catalog().get_graph_type_def(&type_name)
        {
            let rows = vec![vec![
                Value::from(graph_name),
                Value::from(type_name),
                Value::from(def.open),
                Value::from(def.allowed_node_types.join(", ")),
                Value::from(def.allowed_edge_types.join(", ")),
            ]];
            return Ok(QueryResult {
                columns,
                column_types: Vec::new(),
                rows,
                ..QueryResult::empty()
            });
        }

        // No graph type binding found
        Ok(QueryResult {
            columns,
            column_types: Vec::new(),
            rows: vec![vec![
                Value::from(graph_name),
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
            ]],
            ..QueryResult::empty()
        })
    }

    #[cfg(feature = "gql")]
    pub(crate) fn execute(&self, query: &str) -> Result<QueryResult> {
        self.timed(|| self.execute_gql(query, None))
    }

    /// Executes a GQL statement, with `params` filled in when given: a
    /// parameterized statement is checked, tracked and planned exactly like
    /// the same statement with literal values.
    #[cfg(feature = "gql")]
    fn execute_gql(
        &self,
        query: &str,
        params: Option<&std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        self.require_lpg("GQL")?;

        #[cfg(feature = "testing-statement-injection")]
        grafeo_common::testing::statement_failure::maybe_fail_statement().map_err(|e| {
            grafeo_common::utils::error::Error::Internal(format!("injected failure: {e}"))
        })?;

        use crate::query::{binder::Binder, processor::QueryLanguage, translators::gql};

        let _span = grafeo_info_span!(
            "grafeo::session::execute",
            language = "gql",
            query_len = query.len(),
        );

        let start_time = Instant::now();

        // Only walk the operator tree when it matters: non-admin identities
        // need permission checks, read-only transactions need mutation
        // blocking. Admin sessions in auto-commit mode skip the tree walk.
        // EXPLAIN runs nothing, so it passes whatever its plan would write
        // (its graph access is checked where it is answered).
        let check_writes = |plan: &crate::query::plan::LogicalPlan| -> Result<()> {
            let read_only = *self.read_only_tx.lock();
            let need_check = read_only || !self.identity.can_admin();
            let is_mutation = need_check && !plan.explain && plan.root.has_mutations();
            if is_mutation {
                self.require_permission(crate::auth::StatementKind::Write)?;
            }
            if read_only && is_mutation {
                return Err(grafeo_common::utils::error::Error::Transaction(
                    grafeo_common::utils::error::TransactionError::ReadOnly,
                ));
            }
            Ok(())
        };

        // A statement whose optimized plan is cached skips the parse and
        // translation: a translation depends on the text alone, and only
        // plans are cached, never session or schema commands. A statement
        // with values takes its prepared plan, which keeps the parameters,
        // and fills a copy of it with this call's values (`fill_prepared`).
        let cache_key = self.plan_cache_key(query, QueryLanguage::Gql)?;
        // Read before planning: a change of the schema meanwhile keeps the
        // plan out of the cache.
        let generation = self.plan_cache().generation();
        let cached = self.cached_plan(&cache_key, params);
        // The graph a `USE g` focuses the statement on, from here to its end.
        let mut _focus = None;
        let optimized_plan = if let Some((plan, fill)) = cached {
            self.check_external_access(&plan)?;
            _focus = self.focus_statement(plan.graph.as_deref())?;
            check_writes(&plan)?;
            self.fill_prepared(&cache_key, plan, fill)?
        } else {
            // A statement with values that binds by value keeps its parsed
            // plan, which each call fills, binds and optimizes with its values
            // (`plan_with_values`).
            let parsed = params.and_then(|_| {
                self.plan_cache()
                    .get(&cache_key, crate::query::cache::Stage::Parsed)
            });
            let bound_by_value = parsed.is_some();
            let mut logical_plan = match parsed {
                Some(plan) => {
                    self.check_external_access(&plan)?;
                    // Filled and bound per call: this run's copy.
                    plan.plan().clone()
                }
                None => match gql::translate_full(query, &self.plan_options.parse_limits)? {
                    gql::GqlTranslationResult::SessionCommand(cmd) => {
                        return self.execute_session_command(cmd);
                    }
                    gql::GqlTranslationResult::SchemaCommand(cmd) => {
                        self.check_schema_command(&cmd)?;
                        return self.execute_schema_command(cmd);
                    }
                    gql::GqlTranslationResult::Plan(plan) => self.translated(plan)?,
                },
            };
            _focus = self.focus_statement(logical_plan.graph.as_deref())?;
            check_writes(&logical_plan)?;

            // An empty parameter map fills in nothing and shares the plan of
            // the same call without one, which `cached_plan` looked up before
            // the parse.
            let params = params_to_fill(&mut logical_plan, params)?;
            if let Some(params) = params {
                let active = self.active_store();
                self.plan_with_values(
                    &cache_key,
                    logical_plan,
                    params,
                    &active,
                    bound_by_value,
                    generation,
                )?
            } else {
                // Semantic validation
                let mut binder = Binder::new();
                let _binding_context = binder.bind(&logical_plan)?;

                // Optimize the plan
                let active = self.active_store();
                let optimizer =
                    self.optimizer_for(&active, crate::query::processor::QueryLanguage::Gql);
                let plan = optimizer.optimize(logical_plan)?;

                // Cached for future use, and run from the cache's copy.
                prepared::RunPlan::Shared(self.plan_cache().put(
                    cache_key,
                    crate::query::cache::Stage::Optimized,
                    plan,
                    generation,
                ))
            }
        };

        // Resolve the active store for query execution
        let active = self.active_store();

        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::Gql,
            start_time,
        ) {
            return answer;
        }

        let writes = PlanWrites::of(&optimized_plan.root);
        let has_mutations = writes.any;

        let result = self.with_auto_commit(writes, || {
            // Get transaction context for MVCC visibility
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;

            // Convert to physical plan with transaction context
            // (Physical planning cannot be cached as it depends on transaction state)
            // Safe to use read-only fast path when: this query has no mutations AND
            // there is no active transaction that may have prior uncommitted writes.
            let has_active_tx = self.current_transaction.lock().is_some();
            let read_only = !has_mutations && !has_active_tx;
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store_with_read_only(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                read_only,
                grafeo_common::types::StatementLanguage::Gql,
            )?;
            let physical_plan = Self::physical_plan(&optimized_plan, &planner)?;

            // Execute the plan via push-based pipeline when possible
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            let result = Self::run_in_pipeline(&executor, physical_plan.into_operator())?;

            // Add execution metrics (the executor set `rows_scanned`).
            let result = QueryResult {
                execution_time_ms: Some(start_time.elapsed().as_secs_f64() * 1000.0),
                ..result
            };

            Ok(result)
        });

        // Record metrics for this query execution.
        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("gql", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "gql")]
    pub(crate) fn execute_streaming_owned(
        &self,
        query: &str,
    ) -> Result<crate::query::executor::stream::OwnedResultStream> {
        use crate::query::executor::stream::{OwnedResultStream, OwnedStreamGuard};

        let plan = self.build_streaming_plan(query)?;
        OwnedResultStream::new(
            plan,
            &self.slots,
            Some(OwnedStreamGuard::new(&self.active_streams, &self.ended)),
        )
    }

    /// Builds a pull-based physical pipeline for streaming, returning the
    /// root operator and metadata needed to wrap it in a `ResultStream` or
    /// `OwnedResultStream`. The stream holds its committed snapshot pin;
    /// an ordinary transaction already owns its snapshot.
    ///
    /// Rejects session/schema commands, mutations, EXPLAIN/PROFILE, and plans
    /// that require a push-based pipeline. Used by both
    /// [`Session::execute_streaming`] and [`GrafeoDB::execute_streaming`].
    #[cfg(feature = "gql")]
    pub(crate) fn build_streaming_plan(
        &self,
        query: &str,
    ) -> Result<crate::query::executor::stream::StreamPlan> {
        use crate::query::{binder::Binder, processor::QueryLanguage, translators::gql};

        self.require_lpg("GQL")?;

        let _span = grafeo_info_span!(
            "grafeo::session::execute_streaming",
            language = "gql",
            query_len = query.len(),
        );

        // Parse and translate, rejecting anything that isn't a streamable query.
        let translation = gql::translate_full(query, &self.plan_options.parse_limits)?;
        let logical_plan = match translation {
            gql::GqlTranslationResult::SessionCommand(_) => {
                return Err(grafeo_common::utils::error::Error::from(
                    grafeo_common::utils::error::QueryError::new(
                        grafeo_common::utils::error::QueryErrorKind::Semantic,
                        "session commands cannot be streamed; use execute() instead",
                    ),
                ));
            }
            gql::GqlTranslationResult::SchemaCommand(_) => {
                return Err(grafeo_common::utils::error::Error::from(
                    grafeo_common::utils::error::QueryError::new(
                        grafeo_common::utils::error::QueryErrorKind::Semantic,
                        "schema DDL cannot be streamed; use execute() instead",
                    ),
                ));
            }
            gql::GqlTranslationResult::Plan(plan) => {
                let plan = self.translated(plan)?;
                if plan.root.has_mutations() {
                    return Err(grafeo_common::utils::error::Error::from(
                        grafeo_common::utils::error::QueryError::new(
                            grafeo_common::utils::error::QueryErrorKind::Semantic,
                            "mutating queries cannot be streamed; use execute() instead",
                        ),
                    ));
                }
                if !self.identity.can_admin() {
                    self.require_permission(crate::auth::StatementKind::Read)?;
                }
                plan
            }
        };
        // The stream keeps the store it is planned on: the graph a `USE g`
        // focuses it on needs to hold only while it is built.
        let _focus = self.focus_statement(logical_plan.graph.as_deref())?;
        self.check_graph_access(false)?;

        // Cache + bind + optimize (same path as execute).
        let cache_key = self.plan_cache_key(query, QueryLanguage::Gql)?;
        // Read before planning: a change of the schema meanwhile keeps the
        // plan out of the cache.
        let generation = self.plan_cache().generation();
        let optimized_plan = if let Some(cached) = self
            .plan_cache()
            .get(&cache_key, crate::query::cache::Stage::Optimized)
        {
            prepared::RunPlan::Shared(cached)
        } else {
            // A stream takes no parameters: the plan's defaults fill what they
            // can and a parameter nobody supplied fails here, as `execute`
            // fails, so the plan it caches holds no parameter.
            let mut logical_plan = logical_plan;
            params_to_fill(&mut logical_plan, None)?;
            let mut binder = Binder::new();
            let _binding_context = binder.bind(&logical_plan)?;
            let active = self.active_store();
            let optimizer =
                self.optimizer_for(&active, crate::query::processor::QueryLanguage::Gql);
            let plan = optimizer.optimize(logical_plan)?;
            prepared::RunPlan::Shared(self.plan_cache().put(
                cache_key,
                crate::query::cache::Stage::Optimized,
                plan,
                generation,
            ))
        };

        if optimized_plan.explain || optimized_plan.profile {
            return Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::new(
                    grafeo_common::utils::error::QueryErrorKind::Semantic,
                    "EXPLAIN and PROFILE cannot be streamed; use execute() instead",
                ),
            ));
        }

        // Plan to physical operators.
        let active = self.active_store();
        let has_active_tx = self.current_transaction.lock().is_some();
        // An ordinary transaction owns its snapshot. A historical stream,
        // including one inside a transaction, holds its own epoch until drop,
        // and so does one outside a transaction at the published epoch (a
        // read statement pins its epoch for its run).
        let (view, pin) = match self.read_view()? {
            (view, None) if view.transaction.is_none() => {
                let pin = self.transaction_manager.pin_read();
                (
                    ReadView::committed(pin.epoch()),
                    Some(crate::transaction::ReadHold::Pin { _pin: pin }),
                )
            }
            read => read,
        };
        let (viewing_epoch, transaction_id) = (view.epoch, view.transaction);
        // The statement's memory, which its operators capture while it is
        // planned and converted.
        let _memory = self.enter_statement_memory();
        let planner = self
            .create_planner_for_store_with_read_only(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                !has_active_tx,
                grafeo_common::types::StatementLanguage::Gql,
            )?
            .for_streaming();
        let physical_plan = Self::physical_plan(&optimized_plan, &planner)?;
        let columns = physical_plan.columns.clone();
        let warnings = planner.warnings();

        // Streaming only supports the pure pull path. Reject plans that would
        // require push operators (Sort, Aggregate, Distinct, etc.) so we never
        // silently materialize under the hood.
        let (source, push_ops) = Self::pipeline_of(physical_plan.into_operator());
        if !push_ops.is_empty() {
            return Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::new(
                    grafeo_common::utils::error::QueryErrorKind::Semantic,
                    "query requires a push-based pipeline (ORDER BY / aggregate / DISTINCT) \
                     which cannot be streamed; use execute() instead",
                ),
            ));
        }

        Ok(crate::query::executor::stream::StreamPlan {
            operator: source,
            columns,
            deadline: self.query_deadline(),
            pin,
            warnings,
        })
    }

    #[cfg(feature = "gql")]
    pub(crate) fn execute_at_epoch(&self, query: &str, epoch: EpochId) -> Result<QueryResult> {
        self.execute_at_epoch_with_params(query, epoch, None)
    }

    #[cfg(feature = "gql")]
    pub(crate) fn execute_at_epoch_with_params(
        &self,
        query: &str,
        epoch: EpochId,
        params: Option<std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        let _focus = EpochFocus {
            session: self,
            previous: self.viewing_epoch_override.lock().replace(epoch),
        };
        if let Some(p) = params {
            self.execute_with_params(query, p)
        } else {
            self.execute(query)
        }
    }

    #[cfg(feature = "gql")]
    pub(crate) fn execute_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        let params = crate::query::processor::refuse_deep_params(params)?;
        self.timed(|| self.execute_gql(query, Some(&params)))
    }

    #[cfg(not(any(feature = "gql", feature = "cypher")))]
    pub(crate) fn execute_with_params(
        &self,
        _query: &str,
        _params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        Err(grafeo_common::utils::error::Error::from(
            grafeo_common::utils::error::QueryError::unsupported(
                "this build has no query language (the `gql` or `cypher` feature)",
            ),
        ))
    }

    #[cfg(not(any(feature = "gql", feature = "cypher")))]
    pub(crate) fn execute(&self, _query: &str) -> Result<QueryResult> {
        Err(grafeo_common::utils::error::Error::from(
            grafeo_common::utils::error::QueryError::unsupported(
                "this build has no query language (the `gql` or `cypher` feature)",
            ),
        ))
    }

    #[cfg(feature = "cypher")]
    pub(crate) fn execute_cypher(&self, query: &str) -> Result<QueryResult> {
        self.timed(|| self.execute_cypher_inner(query, None))
    }

    #[cfg(feature = "cypher")]
    pub(crate) fn execute_cypher_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        let params = crate::query::processor::refuse_deep_params(params)?;
        self.timed(|| self.execute_cypher_inner(query, Some(&params)))
    }

    /// Executes a Cypher statement, with `params` filled in when given (see
    /// [`execute_gql`](Self::execute_gql)).
    #[cfg(feature = "cypher")]
    fn execute_cypher_inner(
        &self,
        query: &str,
        params: Option<&std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        use crate::query::{binder::Binder, processor::QueryLanguage, translators::cypher};

        let start_time = Instant::now();

        // A statement without parameters whose optimized plan is cached
        // skips the parse and translation (see execute_gql).
        let cache_key = self.plan_cache_key(query, QueryLanguage::Cypher)?;
        let generation = self.plan_cache().generation();
        let cached = self.cached_plan(&cache_key, params);
        let optimized_plan = if let Some((plan, fill)) = cached {
            self.check_external_access(&plan)?;
            self.fill_prepared(&cache_key, plan, fill)?
        } else {
            // A statement that binds by value keeps its parsed plan (see
            // execute_gql).
            let parsed = params.and_then(|_| {
                self.plan_cache()
                    .get(&cache_key, crate::query::cache::Stage::Parsed)
            });
            let bound_by_value = parsed.is_some();
            let mut logical_plan = match parsed {
                Some(plan) => {
                    self.check_external_access(&plan)?;
                    // Filled and bound per call: this run's copy.
                    plan.plan().clone()
                }
                // Schema DDL and SHOW commands run before the normal query path.
                None => match cypher::translate_full(query, &self.plan_options.parse_limits)? {
                    cypher::CypherTranslationResult::SchemaCommand(cmd) => {
                        self.check_schema_command(&cmd)?;
                        return self.execute_schema_command(cmd);
                    }
                    cypher::CypherTranslationResult::ShowIndexes => {
                        return self.execute_show_indexes();
                    }
                    cypher::CypherTranslationResult::ShowConstraints => {
                        return self.execute_show_constraints();
                    }
                    cypher::CypherTranslationResult::ShowCurrentGraphType => {
                        return self.execute_show_current_graph_type();
                    }
                    cypher::CypherTranslationResult::Plan(plan) => self.translated(plan)?,
                },
            };

            let params = params_to_fill(&mut logical_plan, params)?;
            if let Some(params) = params {
                {
                    let active = self.active_store();
                    self.plan_with_values(
                        &cache_key,
                        logical_plan,
                        params,
                        &active,
                        bound_by_value,
                        generation,
                    )?
                }
            } else {
                // Semantic validation
                let mut binder = Binder::new();
                let _binding_context = binder.bind(&logical_plan)?;

                // Optimize the plan
                let active = self.active_store();
                let optimizer =
                    self.optimizer_for(&active, crate::query::processor::QueryLanguage::Cypher);
                let plan = optimizer.optimize(logical_plan)?;

                // Cached, and run from the cache's copy.
                prepared::RunPlan::Shared(self.plan_cache().put(
                    cache_key,
                    crate::query::cache::Stage::Optimized,
                    plan,
                    generation,
                ))
            }
        };

        // Check role-based permission for mutations
        if optimized_plan.root.has_mutations() {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }

        // Resolve the active store for query execution
        let active = self.active_store();

        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::Cypher,
            start_time,
        ) {
            return answer;
        }

        let writes = PlanWrites::of(&optimized_plan.root);

        let result = self.with_auto_commit(writes, || {
            // Get transaction context for MVCC visibility
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;

            // Convert to physical plan with transaction context
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                grafeo_common::types::StatementLanguage::Cypher,
            )?;
            let mut physical_plan = Self::physical_plan(&optimized_plan, &planner)?;

            // Execute the plan
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            executor.execute(physical_plan.operator.as_mut())
        });

        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("cypher", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "gremlin")]
    pub(crate) fn execute_gremlin(&self, query: &str) -> Result<QueryResult> {
        self.timed(|| self.execute_gremlin_untimed(query))
    }

    /// [`execute_gremlin`](Self::execute_gremlin) without the time of the whole call.
    #[cfg(feature = "gremlin")]
    fn execute_gremlin_untimed(&self, query: &str) -> Result<QueryResult> {
        use crate::query::{binder::Binder, processor::substitute_params, translators::gremlin};

        let start_time = Instant::now();

        // Parse and translate the query to a logical plan
        let mut logical_plan =
            self.translated(gremlin::translate(query, &self.plan_options.parse_limits)?)?;

        // No parameters are supplied, so one the query uses is missing.
        substitute_params(&mut logical_plan, &std::collections::HashMap::new())?;

        // Semantic validation
        let mut binder = Binder::new();
        let _binding_context = binder.bind(&logical_plan)?;

        // Optimize the plan
        let active = self.active_store();
        let optimizer =
            self.optimizer_for(&active, crate::query::processor::QueryLanguage::Gremlin);
        let optimized_plan = optimizer.optimize(logical_plan)?;

        let writes = PlanWrites::of(&optimized_plan.root);
        let has_mutations = writes.any;
        if has_mutations {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }
        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::Gremlin,
            start_time,
        ) {
            return answer;
        }

        let result = self.with_auto_commit(writes, || {
            // Get transaction context for MVCC visibility
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;

            // Convert to physical plan with transaction context
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                grafeo_common::types::StatementLanguage::Gremlin,
            )?;
            let mut physical_plan = planner.plan(&optimized_plan)?;

            // Execute the plan
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            executor.execute(physical_plan.operator.as_mut())
        });

        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("gremlin", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "gremlin")]
    pub(crate) fn execute_gremlin_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        let params = crate::query::processor::refuse_deep_params(params)?;
        self.timed(|| self.execute_gremlin_with_params_untimed(query, params))
    }

    /// [`execute_gremlin_with_params`](Self::execute_gremlin_with_params) without the time of the whole call.
    #[cfg(feature = "gremlin")]
    fn execute_gremlin_with_params_untimed(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        use crate::query::{binder::Binder, processor::substitute_params, translators::gremlin};

        let start_time = Instant::now();

        // Parse and translate the query to a logical plan
        let mut logical_plan =
            self.translated(gremlin::translate(query, &self.plan_options.parse_limits)?)?;

        // Substitute parameters
        substitute_params(&mut logical_plan, &params)?;

        // Semantic validation
        let mut binder = Binder::new();
        let _binding_context = binder.bind(&logical_plan)?;

        // Optimize the plan
        let active = self.active_store();
        let optimizer =
            self.optimizer_for(&active, crate::query::processor::QueryLanguage::Gremlin);
        let optimized_plan = optimizer.optimize(logical_plan)?;

        let writes = PlanWrites::of(&optimized_plan.root);
        let has_mutations = writes.any;
        if has_mutations {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }
        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::Gremlin,
            start_time,
        ) {
            return answer;
        }

        let result = self.with_auto_commit(writes, || {
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                grafeo_common::types::StatementLanguage::Gremlin,
            )?;
            let mut physical_plan = planner.plan(&optimized_plan)?;
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            executor.execute(physical_plan.operator.as_mut())
        });

        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("gremlin", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "graphql")]
    pub(crate) fn execute_graphql(&self, query: &str) -> Result<QueryResult> {
        self.timed(|| self.execute_graphql_untimed(query))
    }

    /// [`execute_graphql`](Self::execute_graphql) without the time of the whole call.
    #[cfg(feature = "graphql")]
    fn execute_graphql_untimed(&self, query: &str) -> Result<QueryResult> {
        use crate::query::{binder::Binder, processor::substitute_params, translators::graphql};

        let start_time = Instant::now();

        let mut logical_plan =
            self.translated(graphql::translate(query, &self.plan_options.parse_limits)?)?;

        // Substitute default parameter values from variable declarations; a
        // variable without a default is missing.
        let defaults = logical_plan.default_params.clone();
        substitute_params(&mut logical_plan, &defaults)?;

        let mut binder = Binder::new();
        let _binding_context = binder.bind(&logical_plan)?;

        let active = self.active_store();
        let optimizer =
            self.optimizer_for(&active, crate::query::processor::QueryLanguage::GraphQL);
        let optimized_plan = optimizer.optimize(logical_plan)?;
        let writes = PlanWrites::of(&optimized_plan.root);
        let has_mutations = writes.any;
        if has_mutations {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }
        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::GraphQl,
            start_time,
        ) {
            return answer;
        }

        let result = self.with_auto_commit(writes, || {
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                grafeo_common::types::StatementLanguage::GraphQl,
            )?;
            let mut physical_plan = planner.plan(&optimized_plan)?;
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            executor.execute(physical_plan.operator.as_mut())
        });

        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("graphql", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "graphql")]
    pub(crate) fn execute_graphql_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        let params = crate::query::processor::refuse_deep_params(params)?;
        self.timed(|| self.execute_graphql_with_params_untimed(query, params))
    }

    /// [`execute_graphql_with_params`](Self::execute_graphql_with_params) without the time of the whole call.
    #[cfg(feature = "graphql")]
    fn execute_graphql_with_params_untimed(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        use crate::query::{binder::Binder, processor::substitute_params, translators::graphql};

        let start_time = Instant::now();

        // Parse and translate the query to a logical plan
        let mut logical_plan = self.translated(graphql::translate_with_params(
            query,
            &params,
            &self.plan_options.parse_limits,
        )?)?;

        // Merge default params with caller-supplied params
        if !logical_plan.default_params.is_empty() {
            let mut merged = logical_plan.default_params.clone();
            merged.extend(params.iter().map(|(k, v)| (k.clone(), v.clone())));
            substitute_params(&mut logical_plan, &merged)?;
        } else {
            substitute_params(&mut logical_plan, &params)?;
        }

        // Semantic validation
        let mut binder = Binder::new();
        let _binding_context = binder.bind(&logical_plan)?;

        // Optimize the plan
        let active = self.active_store();
        let optimizer =
            self.optimizer_for(&active, crate::query::processor::QueryLanguage::GraphQL);
        let optimized_plan = optimizer.optimize(logical_plan)?;

        let writes = PlanWrites::of(&optimized_plan.root);
        let has_mutations = writes.any;
        if has_mutations {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }
        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::GraphQl,
            start_time,
        ) {
            return answer;
        }

        let result = self.with_auto_commit(writes, || {
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                grafeo_common::types::StatementLanguage::GraphQl,
            )?;
            let mut physical_plan = planner.plan(&optimized_plan)?;
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            executor.execute(physical_plan.operator.as_mut())
        });

        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("graphql", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "sql-pgq")]
    pub(crate) fn execute_sql(&self, query: &str) -> Result<QueryResult> {
        self.timed(|| self.execute_sql_inner(query, None))
    }

    /// Executes a SQL/PGQ statement, with `params` filled in when given (see
    /// [`execute_gql`](Self::execute_gql)).
    #[cfg(feature = "sql-pgq")]
    fn execute_sql_inner(
        &self,
        query: &str,
        params: Option<&std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        use crate::query::{
            binder::Binder, plan::LogicalOperator, processor::QueryLanguage, translators::sql_pgq,
        };

        // For a PROFILE's total time, and the query metrics.
        let start_time = Instant::now();

        // A statement without parameters whose optimized plan is cached
        // skips the parse and translation (see execute_gql); DDL is never
        // cached.
        let cache_key = self.plan_cache_key(query, QueryLanguage::SqlPgq)?;
        let generation = self.plan_cache().generation();
        let cached = self.cached_plan(&cache_key, params);
        let optimized_plan = if let Some((plan, fill)) = cached {
            self.check_external_access(&plan)?;
            self.fill_prepared(&cache_key, plan, fill)?
        } else {
            // A statement that binds by value keeps its parsed plan (see
            // execute_gql).
            let parsed = params.and_then(|_| {
                self.plan_cache()
                    .get(&cache_key, crate::query::cache::Stage::Parsed)
            });
            let bound_by_value = parsed.is_some();
            let mut logical_plan = match parsed {
                Some(plan) => {
                    self.check_external_access(&plan)?;
                    // Filled and bound per call: this run's copy.
                    plan.plan().clone()
                }
                None => {
                    // Parse and translate
                    let logical_plan = self
                        .translated(sql_pgq::translate(query, &self.plan_options.parse_limits)?)?;

                    // Property graph DDL is a standalone change of its own (see
                    // `create_property_graph`), outside the query pipeline.
                    match &logical_plan.root {
                        LogicalOperator::CreatePropertyGraph(op) => {
                            return self.create_property_graph(op);
                        }
                        LogicalOperator::DropPropertyGraph(op) => {
                            return self.drop_property_graph(op);
                        }
                        // Without the labeled property graph there are no
                        // graphs to declare or drop.
                        _ => {}
                    }
                    logical_plan
                }
            };

            let params = params_to_fill(&mut logical_plan, params)?;
            if let Some(params) = params {
                {
                    // `GRAPH_TABLE (g ...)` is optimized for the graph it reads.
                    let active = self.statement_store(logical_plan.graph.as_deref())?;
                    self.plan_with_values(
                        &cache_key,
                        logical_plan,
                        params,
                        &active,
                        bound_by_value,
                        generation,
                    )?
                }
            } else {
                let mut binder = Binder::new();
                let _binding_context = binder.bind(&logical_plan)?;
                let active = self.statement_store(logical_plan.graph.as_deref())?;
                let optimizer =
                    self.optimizer_for(&active, crate::query::processor::QueryLanguage::SqlPgq);
                let plan = optimizer.optimize(logical_plan)?;
                prepared::RunPlan::Shared(self.plan_cache().put(
                    cache_key,
                    crate::query::cache::Stage::Optimized,
                    plan,
                    generation,
                ))
            }
        };

        // `GRAPH_TABLE (g ...)` reads the graph g, else the current graph.
        let active = self.statement_store(optimized_plan.graph.as_deref())?;
        if let Some(answer) = self.explain_or_profile(
            &optimized_plan,
            &active,
            grafeo_common::types::StatementLanguage::SqlPgq,
            start_time,
        ) {
            return answer;
        }
        let writes = PlanWrites::of(&optimized_plan.root);
        let has_mutations = writes.any;
        if has_mutations {
            self.require_permission(crate::auth::StatementKind::Write)?;
        }

        let result = self.with_auto_commit(writes, || {
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            let planner = self.create_planner_for_store(
                Arc::clone(&active),
                viewing_epoch,
                transaction_id,
                grafeo_common::types::StatementLanguage::SqlPgq,
            )?;
            let mut physical_plan = Self::physical_plan(&optimized_plan, &planner)?;
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            executor.execute(physical_plan.operator.as_mut())
        });

        #[cfg(feature = "metrics")]
        {
            let elapsed_ms = start_time.elapsed().as_secs_f64() * 1000.0;
            self.record_query_metrics("sql", elapsed_ms, &result);
        }

        result
    }

    #[cfg(feature = "sql-pgq")]
    pub(crate) fn execute_sql_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        let params = crate::query::processor::refuse_deep_params(params)?;
        self.timed(|| self.execute_sql_inner(query, Some(&params)))
    }

    pub(crate) fn execute_language(
        &self,
        query: &str,
        language: &str,
        params: Option<std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        let _span = grafeo_info_span!(
            "grafeo::session::execute",
            language,
            query_len = query.len(),
        );
        match language {
            "gql" => {
                if let Some(p) = params {
                    self.execute_with_params(query, p)
                } else {
                    self.execute(query)
                }
            }
            #[cfg(feature = "cypher")]
            "cypher" => {
                if let Some(p) = params {
                    self.execute_cypher_with_params(query, p)
                } else {
                    self.execute_cypher(query)
                }
            }
            #[cfg(feature = "gremlin")]
            "gremlin" => {
                if let Some(p) = params {
                    self.execute_gremlin_with_params(query, p)
                } else {
                    self.execute_gremlin(query)
                }
            }
            #[cfg(feature = "graphql")]
            "graphql" => {
                if let Some(p) = params {
                    self.execute_graphql_with_params(query, p)
                } else {
                    self.execute_graphql(query)
                }
            }
            #[cfg(all(feature = "graphql", feature = "triple-store"))]
            "graphql-rdf" => {
                if let Some(p) = params {
                    self.execute_graphql_rdf_with_params(query, p)
                } else {
                    self.execute_graphql_rdf(query)
                }
            }
            #[cfg(feature = "sql-pgq")]
            "sql" | "sql-pgq" => {
                if let Some(p) = params {
                    self.execute_sql_with_params(query, p)
                } else {
                    self.execute_sql(query)
                }
            }
            #[cfg(all(feature = "sparql", feature = "triple-store"))]
            "sparql" => {
                if let Some(p) = params {
                    self.execute_sparql_with_params(query, p)
                } else {
                    self.execute_sparql(query)
                }
            }
            other => Err(Self::unknown_language(other)),
        }
    }

    /// See the public session's method.
    #[cfg(feature = "testing-physical-shape")]
    pub(crate) fn physical_shape(
        &self,
        query: &str,
        language: &str,
        params: Option<std::collections::HashMap<String, Value>>,
    ) -> Result<crate::query::physical_shape::PhysicalShape> {
        crate::query::physical_shape::capture(|| {
            self.execute_language(&format!("EXPLAIN {query}"), language, params)
        })?
        .ok_or_else(|| {
            grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::semantic(
                    "the statement was not planned, so it has no shape: a parameter has no \
                     value, or the statement runs without a plan",
                ),
            )
        })
    }

    pub(crate) fn clear_plan_cache(&self) {
        self.query_cache.advance();
    }

    pub(crate) fn begin_transaction(&mut self) -> Result<()> {
        self.begin_transaction_inner(false, None)
    }

    pub(crate) fn begin_transaction_with_isolation(
        &mut self,
        isolation_level: crate::transaction::IsolationLevel,
    ) -> Result<()> {
        self.begin_transaction_inner(false, Some(isolation_level))
    }

    /// Core transaction begin logic, usable from both `&mut self` and `&self` paths.
    fn begin_transaction_inner(
        &self,
        read_only: bool,
        isolation_level: Option<crate::transaction::IsolationLevel>,
    ) -> Result<()> {
        self.begin_transaction_of(read_only, isolation_level, true)
    }

    /// The transaction one statement (or one write of several, `as_one_write`) runs in outside
    /// an explicit transaction: its snapshot never expires (see
    /// `TransactionManager::begin_statement`).
    fn begin_statement_transaction(&self) -> Result<()> {
        self.begin_transaction_of(false, None, false)
    }

    /// Begins a transaction, explicit (its snapshot can expire under the snapshot retention
    /// limit) or a statement's own.
    fn begin_transaction_of(
        &self,
        read_only: bool,
        isolation_level: Option<crate::transaction::IsolationLevel>,
        explicit: bool,
    ) -> Result<()> {
        let _span = grafeo_debug_span!("grafeo::tx::begin", read_only);
        self.check_failed()?;
        // Serializable needs the reads of queries recorded to catch write
        // skew, and they are not yet: refuse it rather than run snapshot
        // isolation under its name.
        if isolation_level == Some(crate::transaction::IsolationLevel::Serializable) {
            return Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::unsupported(
                    "the SERIALIZABLE isolation level is not available yet: queries do not record \
                 their reads, so it could not prevent write skew; snapshot isolation (the \
                 default) is the strongest level",
                ),
            ));
        }
        let mut current = self.current_transaction.lock();
        if current.is_some() {
            // Nested transaction: create an auto-savepoint instead of a new tx.
            drop(current);
            let mut depth = self.transaction_nesting_depth.lock();
            *depth += 1;
            let sp_name = format!("_nested_tx_{}", *depth);
            self.savepoint(&sp_name)?;
            return Ok(());
        }

        // Read before it begins: a rule that came between counts as changed.
        self.rules_at_begin.store(
            self.catalog.rules_generation(),
            std::sync::atomic::Ordering::Relaxed,
        );
        let transaction_id = match isolation_level {
            _ if !explicit => self.transaction_manager.begin_statement(),
            Some(level) => self.transaction_manager.begin_with_isolation(level),
            None => self.transaction_manager.begin(),
        };
        *current = Some(transaction_id);
        *self.transaction_started.lock() = grafeo_common::types::Timestamp::now();
        self.explicit_transaction
            .store(explicit, std::sync::atomic::Ordering::Relaxed);
        let changes = self.transaction_manager.changes(transaction_id);
        if let Some(changes) = &changes {
            // The rows of its batch calls are kept for the commit only when
            // it logs them or reports them to change data capture.
            changes.set_keeps_bulk_rows(self.reads_committed_rows());
        }
        *self.changes.lock() = changes;
        *self.read_only_tx.lock() = read_only || self.db_read_only;

        #[cfg(feature = "metrics")]
        {
            crate::metrics::record_metric!(self.metrics, tx_active, inc);
            *self.tx_start_time.lock() = Some(Instant::now());
        }

        Ok(())
    }

    pub(crate) fn commit(&mut self) -> Result<()> {
        let committed = self.commit_inner();
        // The API returns no result to show it on: `tracing` has it.
        self.limit_notice.lock().take();
        committed
    }

    /// The epoch the last commit of this session published its changes at:
    /// `None` before one, and after a commit that wrote nothing.
    pub(crate) fn last_commit_epoch(&self) -> Option<EpochId> {
        *self.last_commit_epoch.lock()
    }

    /// Core commit logic, usable from both `&mut self` and `&self` paths.
    fn commit_inner(&self) -> Result<()> {
        let _span = grafeo_debug_span!("grafeo::tx::commit");
        *self.last_commit_epoch.lock() = None;
        // A transaction the database gave up on was rolled back already: it ends here.
        if let Some(failed) = self.failed.lock().take() {
            return Err(grafeo_common::utils::error::Error::Transaction(failed));
        }

        #[cfg(feature = "testing-statement-injection")]
        if let Err(e) = grafeo_common::testing::statement_failure::maybe_fail_commit() {
            // Commit fails before any state is finalized. Treat it like any
            // other pre-prepare commit failure and auto-rollback so the
            // session returns to a clean, consistent state (matches real
            // DB semantics: commit failure implies the transaction is
            // aborted, not left in-flight).
            let _ = self.rollback_inner();
            return Err(grafeo_common::utils::error::Error::Internal(format!(
                "injected commit failure: {e}"
            )));
        }

        self.check_no_active_streams("commit")?;
        // Nested transaction: release the auto-savepoint (changes are preserved).
        {
            let mut depth = self.transaction_nesting_depth.lock();
            if *depth > 0 {
                let sp_name = format!("_nested_tx_{depth}");
                *depth -= 1;
                drop(depth);
                return self.release_savepoint(&sp_name);
            }
        }

        let transaction_id = self.current_transaction.lock().take().ok_or_else(|| {
            grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(
                    "No active transaction".to_string(),
                ),
            )
        })?;

        let changes = self.changes.lock().take();
        // Taken out before the commit lock, with no session lock held across it.
        let schema = changes
            .as_ref()
            .map_or_else(Vec::new, |changes| changes.take_schema());
        let pending = self.pending_schema.lock().take();
        self.build_indexes_for_new_rules(transaction_id, changes.as_deref());
        // Until `commit.complete()`, the commit holds its writes, readers do
        // not see its epoch, and no other commit or transaction start can
        // run: the versions, events and WAL records below are complete
        // before anything that comes after the commit (#548).
        let started = if schema.is_empty() {
            self.transaction_manager.start_commit(transaction_id)
        } else {
            self.transaction_manager
                .start_commit_when_quiet(transaction_id)
        };
        let commit = match started {
            Ok(commit) => commit,
            Err(e) => {
                // Conflict detected: abort the transaction completely so its
                // entities are released and its versions discarded (#409).
                let _ = self.abort_transaction(transaction_id, changes.as_deref());
                #[cfg(feature = "metrics")]
                {
                    crate::metrics::record_metric!(self.metrics, tx_active, dec);
                    crate::metrics::record_metric!(self.metrics, tx_conflicts, inc);
                    if let Some(start) = self.tx_start_time.lock().take() {
                        let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                        crate::metrics::record_metric!(
                            self.metrics,
                            tx_duration,
                            observe duration_ms
                        );
                    }
                }
                return Err(e);
            }
        };
        let commit_epoch = commit.epoch();
        // A committed change, for the checkpointer, is what the WAL records
        // (a read, or a write that matched nothing, is none).
        #[cfg(feature = "grafeo-file")]
        let commit = {
            let mut commit = commit;
            commit.set_changed(crate::transaction::TransactionChanges::records_a_change(
                changes.as_deref(),
                &schema,
            ));
            commit
        };

        #[cfg(feature = "testing-statement-injection")]
        grafeo_common::testing::commit_hook::run_after_commit_epoch();

        // A rule that came since it began did not check its writes.
        if let Err(error) = self.check_writes_against_new_rules(transaction_id, changes.as_deref())
        {
            commit.abort();
            let _ = self.abort_transaction(transaction_id, changes.as_deref());
            return Err(error);
        }

        // A commit that drops a graph keeps the writes of open transactions out, as such a
        // statement does outside a transaction: none records a change there meanwhile.
        let frozen = schema
            .iter()
            .any(|queued| {
                matches!(
                    queued.op,
                    grafeo_common::change::StandaloneOp::DropGraph { .. }
                )
            })
            .then(|| self.transaction_manager.freeze_writes());
        // Checked and built before anything is logged: a commit refused here leaves
        // nothing.
        let built = match self.ready_schema_ops(transaction_id, &schema, pending.as_ref()) {
            Ok(built) => built,
            Err(error) => {
                drop(frozen);
                commit.abort();
                let _ = self.abort_transaction(transaction_id, changes.as_deref());
                return Err(error);
            }
        };

        // Write the transaction's group to the WAL before anything of it is
        // stamped or reported (#498): a group that is not written leaves
        // nothing behind, so the commit is taken back and the transaction
        // rolled back.
        #[cfg(feature = "wal")]
        let (commit, logged) =
            match self.write_commit_group(commit, transaction_id, changes.as_deref(), &schema) {
                Ok(written) => written,
                Err(error) => {
                    drop(frozen);
                    // A taken-back commit left the transaction active: roll
                    // it back, so the session can go on (and retry).
                    if self.transaction_manager.state(transaction_id)
                        == Some(crate::transaction::TransactionState::Active)
                    {
                        let _ = self.abort_transaction(transaction_id, changes.as_deref());
                    }
                    return Err(error);
                }
            };

        // Reset read-only flag and clear savepoints before completing the
        // commit: the session's next transaction begins after it.
        *self.read_only_tx.lock() = self.db_read_only;
        self.savepoints.lock().clear();

        // The group is in the log: the commit lock goes, so the next commit
        // writes its group while this one syncs and waits for its turn.
        let publish = if schema.is_empty() {
            crate::transaction::WrittenCommit::Released(commit.written())
        } else {
            crate::transaction::WrittenCommit::Held(commit)
        };
        #[cfg(feature = "testing-statement-injection")]
        grafeo_common::testing::commit_hook::run_after_commit_written();

        // Durable as the mode asks before anything is published (in `Sync`
        // mode one fsync covers the groups of every commit waiting here). A
        // group written but not made durable may survive, so the commit ends
        // unpublished, which poisons the database until a reopen decides from
        // the log.
        #[cfg(feature = "wal")]
        if let (Some(wal), Some(logged)) = (self.wal(), &logged) {
            crate::database::wal_log::sync_commit(wal, logged)?;
        }

        // The timestamps the commit reserved with its group, if it wrote one,
        // with the image rule's verdicts.
        #[cfg(all(feature = "cdc", feature = "wal"))]
        let captured = logged
            .as_ref()
            .and_then(|logged| logged.clock.map(|first| (first, logged.refused.clone())));
        #[cfg(all(feature = "cdc", not(feature = "wal")))]
        let captured: Option<(
            grafeo_common::types::HlcTimestamp,
            Vec<(usize, grafeo_common::storage::log_record::ImageLogged)>,
        )> = None;

        // In the commit's turn, after every commit below it is published:
        // what must follow the epochs.
        // What the RDF apply adds to the overlay for older readers, for the snapshot retention
        // ledger (the change set counts the labeled property graph's own).
        let published = publish.complete_replacing(|| {
            // Commit the changes at the commit epoch, per graph through the
            // backend each was applied to: the row-group store's pending
            // versions become visible at the epoch once it is published, and
            // its counters and epoch follow. A backend that fails leaves the
            // commit half done: it is not published, which poisons the
            // database.
            if let Some(changes) = &changes
                && let Err(error) = changes.commit(commit_epoch)
            {
                return Err(grafeo_common::utils::error::Error::Internal(format!(
                    "the commit of transaction {transaction_id:?} could not stamp its changes: \
                     {error}"
                )));
            }

            // Apply the RDF triples and graph operations, in recorded order,
            // in one apply that publishes what it changed at the commit epoch:
            // the store holds only committed triples, readers that began after
            // the commit see them from now on, and readers at an earlier
            // snapshot read around them.
            #[cfg(feature = "triple-store")]
            let mut replaced = 0;
            #[cfg(feature = "triple-store")]
            if let Some(changes) = &changes {
                replaced = changes
                    .apply_rdf(
                        &self.rdf_store,
                        grafeo_core::graph::rdf::ApplyMode::Publish(commit_epoch),
                    )
                    .map_err(|error| {
                        grafeo_common::utils::error::Error::Internal(format!(
                            "the commit of transaction {transaction_id:?} could not apply its \
                             RDF changes: {error}"
                        ))
                    })? as u64;
            }

            // Its schema statements, after its data: a new index holds it.
            self.apply_schema_ops(&schema, built)?;

            #[cfg(feature = "testing-statement-injection")]
            grafeo_common::testing::commit_hook::run_after_commit_stamped();

            // Report the changes to CDC at the commit epoch, in epoch order,
            // so the events' timestamps follow the commit epochs.
            #[cfg(feature = "cdc")]
            if self.records_cdc
                && let Some(changes) = &changes
            {
                changes.read(|set| {
                    let logged = captured
                        .as_ref()
                        .map(|(first, refused)| (*first, refused.as_slice()));
                    self.cdc_log.record_commit_at(set, commit_epoch, logged);
                });
            }

            #[cfg(feature = "testing-statement-injection")]
            grafeo_common::testing::commit_hook::run_after_commit_logged();

            // The stores the transaction wrote moved to the epoch when it
            // was stamped, so a lookup at a store's own epoch sees the commit
            // from then on; the database's direct reads and queries read at
            // the published epoch, which moves only once the commit is
            // complete. The database has one epoch: the root store follows
            // every commit, also one that only wrote named graphs (a
            // checkpoint saves the root's epoch for all of them).
            if let Some(root) = self.root_store() {
                root.sync_epoch(commit_epoch);
            }
            #[cfg(not(feature = "triple-store"))]
            let replaced = 0;
            Ok(replaced)
        });
        #[cfg(feature = "wal")]
        let published = published
            .map_err(|error| crate::database::wal_log::publish_error(error, logged.is_some()));
        drop(frozen);
        self.schema_committed(&schema);
        if let Some(notice) = published? {
            *self.limit_notice.lock() = Some(notice);
        }
        *self.last_commit_epoch.lock() = Some(commit_epoch);
        #[cfg(feature = "triple-store")]
        crate::transaction::prune_rdf_overlay(&self.rdf_store, &self.transaction_manager);
        let written = changes
            .as_ref()
            .map_or_default(|changes| changes.written_graphs());

        // Collect the versions no reader needs any more in the root and the
        // stores the commit wrote (after every commit, when a collect is due
        // for them), and now and then the finished transactions.
        let after =
            crate::database::collect::AfterWrite::next(&self.commit_counter, self.gc_interval);
        if after.collect {
            #[cfg(feature = "metrics")]
            let gc_start = Instant::now();

            // The root (the built-in store, or the backend a database was
            // built on) and the named graphs the commit wrote.
            let root: Option<Arc<dyn GraphBackend>> = match self.root_store() {
                Some(root) => Some(root as Arc<dyn GraphBackend>),
                None => self.stores.graph_store_mut.as_ref().map(Arc::clone),
            };
            let written_stores: Vec<Arc<RowGroupStore>> = written
                .iter()
                .filter_map(|graph_name| self.resolve_store(graph_name))
                .collect();
            let stores: Vec<&dyn GraphBackend> = root
                .iter()
                .map(|root| &**root)
                .chain(
                    written_stores
                        .iter()
                        .map(|store| &**store as &dyn GraphBackend),
                )
                .collect();
            after.run(&self.transaction_manager, &stores);

            #[cfg(feature = "metrics")]
            if after.periodic {
                crate::metrics::record_metric!(self.metrics, gc_runs, inc);
                let gc_duration_ms = gc_start.elapsed().as_secs_f64() * 1000.0;
                crate::metrics::record_metric!(self.metrics, gc_duration, observe gc_duration_ms);
            }
        }

        #[cfg(feature = "metrics")]
        {
            crate::metrics::record_metric!(self.metrics, tx_active, dec);
            crate::metrics::record_metric!(self.metrics, tx_committed, inc);
            if let Some(start) = self.tx_start_time.lock().take() {
                let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                crate::metrics::record_metric!(self.metrics, tx_duration, observe duration_ms);
            }
        }

        // Committed and collected: the set, emptied, is the next
        // transaction's, with its buffers.
        if let Some(changes) = changes {
            self.transaction_manager.recycle(changes);
        }
        Ok(())
    }

    pub(crate) fn rollback(&mut self) -> Result<()> {
        self.rollback_inner()
    }

    /// Core rollback logic, usable from both `&mut self` and `&self` paths.
    fn rollback_inner(&self) -> Result<()> {
        self.check_no_active_streams("rollback")?;
        self.rollback_regardless_of_streams()
    }

    /// [`rollback_inner`](Self::rollback_inner) without the open-stream
    /// check: for the session's drop, after which an open owned stream fails
    /// on its next pull.
    fn rollback_regardless_of_streams(&self) -> Result<()> {
        let _span = grafeo_debug_span!("grafeo::tx::rollback");
        // A transaction the database gave up on was rolled back already: it ends here.
        if self.failed.lock().take().is_some() {
            return Ok(());
        }
        // Given up on since the last call: the whole transaction ends here, at any level.
        if let Some((_, rolled_back)) = self.roll_back_given_up() {
            return rolled_back;
        }
        // Nested transaction: rollback to the auto-savepoint.
        {
            let mut depth = self.transaction_nesting_depth.lock();
            if *depth > 0 {
                let sp_name = format!("_nested_tx_{depth}");
                *depth -= 1;
                drop(depth);
                return self.rollback_to_savepoint(&sp_name);
            }
        }
        self.rollback_transaction()
    }

    /// Rolls the whole open transaction back, whatever its nesting level.
    fn rollback_transaction(&self) -> Result<()> {
        let transaction_id = self.current_transaction.lock().take().ok_or_else(|| {
            grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(
                    "No active transaction".to_string(),
                ),
            )
        })?;

        let changes = self.changes.lock().take();
        let result = self.abort_transaction(transaction_id, changes.as_deref());
        // Undone: the set, emptied, is the next transaction's.
        if result.is_ok()
            && let Some(changes) = changes
        {
            self.transaction_manager.recycle(changes);
        }

        #[cfg(feature = "metrics")]
        if result.is_ok() {
            crate::metrics::record_metric!(self.metrics, tx_active, dec);
            crate::metrics::record_metric!(self.metrics, tx_rolled_back, inc);
            if let Some(start) = self.tx_start_time.lock().take() {
                let duration_ms = start.elapsed().as_secs_f64() * 1000.0;
                crate::metrics::record_metric!(self.metrics, tx_duration, observe duration_ms);
            }
        }

        result
    }

    /// Aborts a transaction that has already been taken out of
    /// `current_transaction`: undoes what it changed (`changes`), in every
    /// graph it wrote (its RDF triples, which only its commit applies, are
    /// dropped with the rest of the set), and marks it aborted in the
    /// transaction manager. Nothing of it reached the WAL or change data
    /// capture, which hear of a transaction at its commit.
    ///
    /// Shared by rollback and by a commit that fails validation, so a failed
    /// commit leaves no active transaction holding its entities.
    ///
    /// # Errors
    ///
    /// A backend that fails to roll back poisons the database; the
    /// transaction is aborted either way.
    fn abort_transaction(
        &self,
        transaction_id: TransactionId,
        changes: Option<&crate::transaction::TransactionChanges>,
    ) -> Result<()> {
        *self.read_only_tx.lock() = self.db_read_only;

        // Roll the transaction back in every graph it wrote, as a store
        // change in progress: a checkpoint never reads the store or the
        // change sets halfway through it.
        let undone = match changes {
            Some(changes) => {
                let _writing = self.transaction_manager.write_in_progress();
                changes.rollback()
            }
            None => Ok(()),
        };

        self.savepoints.lock().clear();
        self.forget_pending_schema();

        let result = self.transaction_manager.abort(transaction_id);

        match undone {
            Ok(()) => result,
            Err(failure) => Err(self.rollback_failed(transaction_id, &failure)),
        }
    }

    /// The error of a backend that failed to roll back, a broken invariant:
    /// it poisons the database.
    fn rollback_failed(
        &self,
        transaction_id: TransactionId,
        failure: &grafeo_core::graph::apply::ApplyError,
    ) -> grafeo_common::utils::error::Error {
        let message = format!(
            "the rollback of transaction {transaction_id:?} could not undo its changes: {failure}"
        );
        self.transaction_manager.poison(&message);
        grafeo_common::utils::error::Error::Internal(message)
    }

    pub(crate) fn savepoint(&self, name: &str) -> Result<()> {
        self.check_live()?;
        let tx_id = self.current_transaction.lock().ok_or_else(|| {
            grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(
                    "No active transaction".to_string(),
                ),
            )
        })?;

        let state = self.capture_savepoint(tx_id, name)?;
        self.savepoints.lock().push(state);
        Ok(())
    }

    /// The state a savepoint named `name` restores: how far the open
    /// transaction's changes reach.
    fn capture_savepoint(
        &self,
        transaction_id: TransactionId,
        name: &str,
    ) -> Result<SavepointState> {
        let (mark, schema_ops) = self.changes.lock().as_ref().map_or_else(
            || (grafeo_common::change::ChangeSet::new().mark(), 0),
            |changes| (changes.mark(), changes.schema_len()),
        );
        Ok(SavepointState {
            name: name.to_string(),
            mark,
            claims: self.transaction_manager.mark_claims(transaction_id)?,
            schema_ops,
        })
    }

    pub(crate) fn rollback_to_savepoint(&self, name: &str) -> Result<()> {
        self.check_live()?;
        let transaction_id = self.current_transaction.lock().ok_or_else(|| {
            grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(
                    "No active transaction".to_string(),
                ),
            )
        })?;

        let mut savepoints = self.savepoints.lock();

        // Find the savepoint by name (search from the end for nested savepoints)
        let pos = savepoints
            .iter()
            .rposition(|sp| sp.name == name)
            .ok_or_else(|| {
                grafeo_common::utils::error::Error::Transaction(
                    grafeo_common::utils::error::TransactionError::InvalidState(format!(
                        "Savepoint '{name}' not found"
                    )),
                )
            })?;

        let sp_state = savepoints[pos].clone();

        self.restore_savepoint(transaction_id, &sp_state)?;
        // Remove this savepoint and all later ones
        savepoints.truncate(pos);
        drop(savepoints);
        self.trim_claims_unless_marked(transaction_id);
        Ok(())
    }

    /// Undoes what transaction `transaction_id` did after `sp_state` was
    /// captured: its changes in every graph, its RDF triples included, each
    /// backend rolling back to the savepoint; the transaction goes on.
    ///
    /// # Errors
    ///
    /// A backend that fails to roll back poisons the database.
    fn restore_savepoint(
        &self,
        transaction_id: TransactionId,
        sp_state: &SavepointState,
    ) -> Result<()> {
        // A failed undo already removed its change-set tail. A retry must
        // not mistake that empty tail for successful undo and release claims.
        self.transaction_manager.check_no_incomplete_commit()?;
        let changes = self.changes.lock().clone();
        // A store change in progress: a checkpoint never reads the store or
        // the change sets halfway through it.
        let _writing = self.transaction_manager.write_in_progress();
        if let Some(changes) = &changes {
            changes
                .rollback_to(sp_state.mark)
                .map_err(|failure| self.rollback_failed(transaction_id, &failure))?;
        }
        self.transaction_manager
            .restore_claims(transaction_id, sp_state.claims)?;
        self.schema_back_to(sp_state.schema_ops)
    }

    pub(crate) fn release_savepoint(&self, name: &str) -> Result<()> {
        self.check_live()?;
        let transaction_id = self.current_transaction.lock().ok_or_else(|| {
            grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(
                    "No active transaction".to_string(),
                ),
            )
        })?;

        let mut savepoints = self.savepoints.lock();
        let pos = savepoints
            .iter()
            .rposition(|sp| sp.name == name)
            .ok_or_else(|| {
                grafeo_common::utils::error::Error::Transaction(
                    grafeo_common::utils::error::TransactionError::InvalidState(format!(
                        "Savepoint '{name}' not found"
                    )),
                )
            })?;
        savepoints.remove(pos);
        drop(savepoints);
        self.trim_claims_unless_marked(transaction_id);
        Ok(())
    }

    pub(crate) fn refuse_transaction_statements(&mut self) {
        self.transaction_statements = TransactionStatements::Refused;
    }

    /// Refuses the statements that start or end a transaction, as this session lasts for
    /// one call: the error says what to use instead.
    pub(crate) fn last_for_one_call(&mut self) {
        self.transaction_statements = TransactionStatements::OneCall;
    }

    #[cfg(query_language)]
    pub(crate) fn set_query_timeout(&mut self, timeout: Option<Duration>) {
        self.query_timeout = timeout;
    }

    #[must_use]
    pub(crate) fn in_transaction(&self) -> bool {
        // A failed transaction is open until `ROLLBACK` or `COMMIT`.
        self.current_transaction.lock().is_some() || self.failed.lock().is_some()
    }

    /// Returns the current transaction ID, if any.
    #[must_use]
    pub(crate) fn current_transaction_id(&self) -> Option<TransactionId> {
        *self.current_transaction.lock()
    }

    /// Returns a reference to the transaction manager.
    #[must_use]
    pub(crate) fn transaction_manager(&self) -> &TransactionManager {
        &self.transaction_manager
    }

    /// What the open transaction changed so far, if one is open.
    pub(crate) fn current_changes(&self) -> Option<Arc<crate::transaction::TransactionChanges>> {
        self.changes.lock().clone()
    }

    pub(crate) fn set_auto_commit(&mut self, auto_commit: bool) {
        self.auto_commit = auto_commit;
    }

    #[must_use]
    pub(crate) fn auto_commit(&self) -> bool {
        self.auto_commit
    }

    /// Returns `true` if a write runs in a transaction of its own: it writes
    /// and no transaction is open, whatever the auto-commit setting (#536).
    fn needs_auto_commit(&self, has_mutations: bool) -> bool {
        has_mutations && self.current_transaction.lock().is_none()
    }

    /// Runs one statement and gives its result the time of the whole call
    /// (#461): parsing, planning, execution and, for a statement outside a
    /// transaction, its commit.
    #[cfg(query_language)]
    fn timed(&self, run: impl FnOnce() -> Result<QueryResult>) -> Result<QueryResult> {
        let start = Instant::now();
        let mut result = run();
        if let Ok(result) = &mut result {
            result.execution_time_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        result
    }

    /// Whether running `plan` writes: `EXPLAIN` shows the plan and runs nothing.
    /// A GraphQL operation's kind answers instead.
    #[cfg(any(
        feature = "gql",
        feature = "cypher",
        feature = "gremlin",
        feature = "sql-pgq",
        feature = "sparql"
    ))]
    fn plan_runs_writes(&self, plan: crate::query::plan::LogicalPlan) -> bool {
        !plan.explain && self.with_call_writes(plan).root.has_mutations()
    }

    #[cfg(query_language)]
    pub(crate) fn statement_writes(&self, query: &str, language: &str) -> Result<bool> {
        let limits = &self.plan_options.parse_limits;
        Ok(match language {
            #[cfg(feature = "gql")]
            "gql" => {
                use crate::query::translators::gql::{GqlTranslationResult as Gql, translate_full};
                match translate_full(query, limits)? {
                    Gql::SessionCommand(command) => {
                        return Ok(Self::session_command_writes(&command));
                    }
                    Gql::SchemaCommand(command) => {
                        return Ok(Self::schema_command_writes(&command));
                    }
                    Gql::Plan(plan) => self.plan_runs_writes(plan),
                }
            }
            #[cfg(feature = "cypher")]
            "cypher" => {
                use crate::query::translators::cypher::{
                    CypherTranslationResult as Cypher, translate_full,
                };
                match translate_full(query, limits)? {
                    Cypher::Plan(plan) => self.plan_runs_writes(plan),
                    Cypher::SchemaCommand(command) => {
                        return Ok(Self::schema_command_writes(&command));
                    }
                    Cypher::ShowIndexes
                    | Cypher::ShowConstraints
                    | Cypher::ShowCurrentGraphType => {
                        return Ok(false);
                    }
                }
            }
            #[cfg(feature = "gremlin")]
            "gremlin" => self.plan_runs_writes(crate::query::translators::gremlin::translate(
                query, limits,
            )?),
            // Its kind says so. Translating it takes the values of its parameters.
            #[cfg(feature = "graphql")]
            "graphql" => crate::query::translators::graphql_selections::writes(query, limits)?,
            #[cfg(all(feature = "graphql", feature = "triple-store"))]
            "graphql-rdf" => crate::query::translators::graphql_selections::writes(query, limits)?,
            #[cfg(feature = "sql-pgq")]
            "sql" | "sql-pgq" => self.plan_runs_writes(
                crate::query::translators::sql_pgq::translate(query, limits)?,
            ),
            #[cfg(all(feature = "sparql", feature = "triple-store"))]
            "sparql" => {
                self.plan_runs_writes(crate::query::translators::sparql::translate(query, limits)?)
            }
            other => return Err(Self::unknown_language(other)),
        })
    }

    /// Whether a schema statement changes the catalog: every one but the SHOW
    /// statements, which read it and run in a read-only database or
    /// transaction, for any role that may read.
    #[cfg(feature = "gql")]
    fn schema_command_writes(command: &grafeo_adapters::query::gql::ast::SchemaStatement) -> bool {
        use grafeo_adapters::query::gql::ast::SchemaStatement;

        !matches!(
            command,
            SchemaStatement::ShowIndexes
                | SchemaStatement::ShowConstraints
                | SchemaStatement::ShowNodeTypes
                | SchemaStatement::ShowEdgeTypes
                | SchemaStatement::ShowGraphTypes
                | SchemaStatement::ShowGraphType(_)
                | SchemaStatement::ShowCurrentGraphType
                | SchemaStatement::ShowGraphs
                | SchemaStatement::ShowSchemas
        )
    }

    /// Fails when this session may not run a schema statement: DDL needs the
    /// Admin role, and a read-only transaction or database refuses it
    /// (25G03); a SHOW needs only the right to read.
    #[cfg(feature = "gql")]
    fn check_schema_command(
        &self,
        command: &grafeo_adapters::query::gql::ast::SchemaStatement,
    ) -> Result<()> {
        if !Self::schema_command_writes(command) {
            return self.require_permission(crate::auth::StatementKind::Read);
        }
        self.require_permission(crate::auth::StatementKind::Admin)?;
        if *self.read_only_tx.lock() {
            return Err(grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::ReadOnly,
            ));
        }
        Ok(())
    }

    /// Whether a GQL session command writes: the graph and projection
    /// commands, which a read-only database or transaction refuses.
    #[cfg(feature = "gql")]
    fn session_command_writes(command: &grafeo_adapters::query::gql::ast::SessionCommand) -> bool {
        use grafeo_adapters::query::gql::ast::SessionCommand;

        matches!(
            command,
            SessionCommand::CreateGraph { .. }
                | SessionCommand::DropGraph { .. }
                | SessionCommand::CreateProjection { .. }
                | SessionCommand::DropProjection { .. }
        )
    }

    /// The error for a query language this build does not know.
    fn unknown_language(language: &str) -> grafeo_common::utils::error::Error {
        grafeo_common::utils::error::Error::from(grafeo_common::utils::error::QueryError::new(
            grafeo_common::utils::error::QueryErrorKind::Semantic,
            format!("Unknown query language: '{language}'"),
        ))
    }

    /// Wraps `body` in an automatic begin/commit when [`needs_auto_commit`]
    /// returns `true`. On error the transaction is rolled back.
    ///
    /// Every statement and direct write passes here: a write fails first
    /// when the session may not write (see `check_writable`). A statement
    /// that writes only in other graphs, through stored procedure bodies
    /// focused on them, needs no write grant for its own (see
    /// [`PlanWrites`]).
    fn with_auto_commit<T, F>(&self, writes: impl Into<PlanWrites>, body: F) -> Result<T>
    where
        T: 'static,
        F: FnOnce() -> Result<T>,
    {
        let writes = writes.into();
        self.check_graph_access(writes)?;
        if writes.any {
            self.check_writable()?;
        }
        self.in_statement_transaction(writes.any, body)
            .map(|mut output| {
                // The notice of this statement's own commit, when it crossed the limit, on
                // its result; a direct write has none to show it (`tracing` has it).
                if let Some(notice) = self.limit_notice.lock().take()
                    && let Some(result) =
                        (&mut output as &mut dyn std::any::Any).downcast_mut::<QueryResult>()
                {
                    result.warnings.push(notice.query_warning());
                }
                output
            })
    }

    /// Runs `body`, one statement, as a transaction runs it: a write
    /// (`has_mutations`) outside a transaction in one of its own, which
    /// commits when `body` succeeds and rolls back when it fails; inside the
    /// open transaction, whose writes from `body` are undone when it fails,
    /// and which goes on. A read outside a transaction pins the published
    /// epoch for its run (#412 decision Q6). A historical override pins its
    /// selected epoch even inside a transaction, so collection keeps it.
    pub(super) fn in_statement_transaction<T, F>(&self, has_mutations: bool, body: F) -> Result<T>
    where
        F: FnOnce() -> Result<T>,
    {
        self.check_failed()?;
        // Refuse a fenced write before creating a savepoint or executing it.
        if has_mutations {
            self.transaction_manager.check_no_incomplete_commit()?;
        }
        if self.needs_auto_commit(has_mutations) {
            let _running = HeldCount::new(&self.running_statements);
            self.in_own_transaction(body)
        } else {
            // Inside an open transaction a failed statement undoes its own
            // writes, and the transaction goes on.
            let transaction = *self.current_transaction.lock();
            // Given up on since the last call (by another session's commit): rolled back now.
            if transaction.is_some() {
                self.check_live()?;
            }
            let running = HeldCount::new(&self.running_statements);
            // Before `body` reads the published epoch: it reads there or
            // later; a time-travel read at its epoch, refused before the
            // history floor. Dropped when `body` returns or unwinds.
            let _pin = if transaction.is_none() || self.viewing_epoch().is_some() {
                Some(self.pin_read_statement()?)
            } else {
                None
            };
            // Counted from before the mark until the undo below is done: a statement inside this
            // one, or one finishing meanwhile on another thread, keeps the log.
            let open = transaction
                .filter(|_| has_mutations)
                .map(|_| HeldCount::new(&self.statement_marks));
            let start = transaction
                .filter(|_| has_mutations)
                .map(|tx| {
                    self.capture_savepoint(tx, "statement")
                        .map(|state| (tx, state))
                })
                .transpose()?;
            let mut panic = None;
            let result = match (caught(body, &mut panic), &start) {
                (Err(error), Some((tx, start))) => Err(with_failed_rollback(
                    error,
                    self.restore_savepoint(*tx, start),
                )),
                (result, _) => result,
            };
            drop(open);
            if let Some((tx, _)) = start {
                self.trim_claims_unless_marked(tx);
            }
            drop(running);
            let result = self.after_given_up(result);
            if let Some(panic) = panic {
                std::panic::resume_unwind(panic);
            }
            result
        }
    }

    /// Runs `body` in a transaction of its own, which ends with it however it ends: committed,
    /// or rolled back when `body` fails or panics, or when its commit is refused. A transaction
    /// left open would take the session's next writes, which nobody would see.
    fn in_own_transaction<T>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> {
        // The commit would be refused: fail before anything is written.
        self.check_no_active_streams("commit")?;
        self.begin_statement_transaction()?;
        let mut panic = None;
        let result = caught(body, &mut panic);
        // A transaction `body` began and left open is a level of this one, and ends with it.
        *self.transaction_nesting_depth.lock() = 0;
        let result = match result.and_then(|value| self.commit_inner().map(|()| value)) {
            // Also when `body` left a stream open: its transaction does not wait for that.
            Err(error) if self.in_transaction() => Err(with_failed_rollback(
                error,
                self.rollback_regardless_of_streams(),
            )),
            result => result,
        };
        if let Some(panic) = panic {
            std::panic::resume_unwind(panic);
        }
        result
    }

    /// Fails with the error the open transaction was given up on, while the session is in it
    /// (see the `failed` field).
    pub(crate) fn check_failed(&self) -> Result<()> {
        match &*self.failed.lock() {
            Some(failed) => Err(grafeo_common::utils::error::Error::Transaction(
                failed.clone(),
            )),
            None => Ok(()),
        }
    }

    /// Rolls the open transaction back when the database gave up on it (its snapshot expired,
    /// or it lost a key or MERGE claim), so its writes and claims go now, and keeps the session
    /// in the failed transaction until `ROLLBACK`. Returns the error then. While a stream of
    /// the session is open, which reads the transaction's writes, the rollback waits for the
    /// next call.
    fn roll_back_if_given_up(&self) -> Option<grafeo_common::utils::error::Error> {
        let (failed, rolled_back) = self.roll_back_given_up()?;
        *self.failed.lock() = Some(failed.clone());
        Some(with_failed_rollback(
            grafeo_common::utils::error::Error::Transaction(failed),
            rolled_back,
        ))
    }

    /// The rollback of [`roll_back_if_given_up`](Self::roll_back_if_given_up), without the
    /// failed state: why the database gave up, and how the rollback went.
    fn roll_back_given_up(
        &self,
    ) -> Option<(grafeo_common::utils::error::TransactionError, Result<()>)> {
        if self.active_streams.load(Ordering::Acquire) > 0 {
            return None;
        }
        let transaction_id = (*self.current_transaction.lock())?;
        // A statement's own transaction ends with it; inside a statement, its savepoint is
        // restored first (the next call does it).
        if !self
            .explicit_transaction
            .load(std::sync::atomic::Ordering::Relaxed)
            || self
                .running_statements
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        {
            return None;
        }
        let failed = self.transaction_manager.given_up_on(transaction_id)?;
        // The whole transaction, not the innermost nested level.
        *self.transaction_nesting_depth.lock() = 0;
        Some((failed, self.rollback_transaction()))
    }

    /// [`check_failed`](Self::check_failed), and the rollback of a transaction the database
    /// gave up on since the last call (see [`roll_back_if_given_up`](Self::roll_back_if_given_up)).
    fn check_live(&self) -> Result<()> {
        self.check_failed()?;
        self.roll_back_if_given_up().map_or(Ok(()), Err)
    }

    /// `result`, or, when it failed because the database gave up on the open transaction, that
    /// error, once the transaction is rolled back.
    fn after_given_up<T>(&self, result: Result<T>) -> Result<T> {
        match result {
            Err(error) => Err(self.roll_back_if_given_up().unwrap_or(error)),
            ok => ok,
        }
    }

    /// Drops the open transaction's claim log once no mark can rewind it: no statement holds
    /// one and no savepoint is open. The write set keeps the claims; a later mark starts a new
    /// log, and no rewind reaches past its own mark.
    fn trim_claims_unless_marked(&self, transaction_id: TransactionId) {
        if self
            .statement_marks
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
            && self.savepoints.lock().is_empty()
        {
            self.transaction_manager.trim_claims(transaction_id);
        }
    }

    /// Runs `body`, which may run several statements, as one write: in a
    /// transaction of its own when none is open, otherwise inside the open
    /// one. An error undoes everything `body` wrote; an open transaction
    /// goes on.
    #[cfg(feature = "gql")]
    pub(crate) fn as_one_write<T: 'static>(&self, body: impl FnOnce() -> Result<T>) -> Result<T> {
        self.check_failed()?;
        if self.current_transaction.lock().is_some() {
            return self.with_auto_commit(true, body);
        }
        let result = self.in_own_transaction(|| self.with_auto_commit(true, body))?;
        // No result shows it (the caller's API reports a summary): `tracing` has it.
        self.limit_notice.lock().take();
        Ok(result)
    }

    /// Fails when the selected graph is gone or this identity has no grant
    /// for it (see `check_active_graph` and `check_graph_grant`). Every
    /// statement checks this in `with_auto_commit`; `EXPLAIN`, which shows a
    /// plan without running it, and streamed queries check it themselves.
    fn check_graph_access(&self, writes: impl Into<PlanWrites>) -> Result<()> {
        let writes = writes.into();
        self.check_active_graph()?;
        if writes.any {
            self.check_reads_the_present()?;
        }
        self.check_graph_grant(writes.own_graph)
    }

    /// Fails while the session reads at an earlier epoch
    /// ([`set_viewing_epoch`](Self::set_viewing_epoch), `execute_at_epoch`): a
    /// write there would change the past.
    fn check_reads_the_present(&self) -> Result<()> {
        match *self.viewing_epoch_override.lock() {
            Some(epoch) => Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::new(
                    grafeo_common::utils::error::QueryErrorKind::Semantic,
                    format!(
                        "cannot write while the session reads at an earlier epoch ({}): \
                         clear the viewing epoch first",
                        epoch.as_u64()
                    ),
                ),
            )),
            None => Ok(()),
        }
    }

    /// Fails when this identity has per-graph grants and none covers the
    /// selected graph at the level the statement needs: any grant to read, a
    /// read-write one to write. `use_graph` selects a graph without the check
    /// `USE GRAPH` makes, so every statement and direct call checks here. The
    /// default graph needs no grant, as for `USE GRAPH`.
    fn check_graph_grant(&self, writes: bool) -> Result<()> {
        planning::check_graph_grant(&self.identity, self.effective_graph().as_deref(), writes)
    }

    /// Fails when the selected graph no longer exists, because another session
    /// dropped it or its schema: the statement would otherwise read and write
    /// the default graph.
    fn check_active_graph(&self) -> Result<()> {
        match self.active_graph_storage_key() {
            Some(key) if self.named_graph(&key).is_none() => {
                let name = self
                    .effective_graph()
                    .unwrap_or_else(|| "default".to_string());
                Err(grafeo_common::utils::error::Error::from(
                    grafeo_common::utils::error::QueryError::new(
                        grafeo_common::utils::error::QueryErrorKind::InvalidReference,
                        format!("Graph '{name}' does not exist"),
                    ),
                ))
            }
            _ => Ok(()),
        }
    }

    /// Returns `Err(Transaction(InvalidState))` if any `ResultStream` is
    /// still outstanding for this session.
    fn check_no_active_streams(&self, op: &str) -> Result<()> {
        if self.active_streams.load(Ordering::Acquire) > 0 {
            return Err(grafeo_common::utils::error::Error::Transaction(
                grafeo_common::utils::error::TransactionError::InvalidState(format!(
                    "Cannot {op} while streaming results are active; drop the stream first"
                )),
            ));
        }
        Ok(())
    }

    /// Computes the wall-clock deadline for query execution.
    #[must_use]
    #[cfg(query_language)]
    fn query_deadline(&self) -> Option<Instant> {
        crate::config::Config::deadline_after(self.query_timeout)
    }

    /// Creates an executor with deadline and timeout duration configured.
    #[cfg(query_language)]
    fn executor_with_deadline(&self, columns: Vec<String>) -> Executor {
        Executor::with_columns(columns)
            .with_deadline(self.query_deadline())
            .with_timeout_duration(self.query_timeout)
    }

    /// The executor of a plan `planner` built: with the deadline and the
    /// timeout, and reporting the planner's write and read counters and the
    /// statement's warnings.
    #[cfg(lpg_language)]
    fn make_executor(&self, planner: &crate::query::Planner, columns: Vec<String>) -> Executor {
        self.executor_with_deadline(columns)
            .with_write_counter(planner.write_counter())
            .with_read_counter(planner.read_counter())
            .with_warnings(planner.warnings())
    }

    /// Enters the memory of one statement on this thread, until the returned
    /// scope drops: the operators built while it is planned and converted
    /// capture it at construction.
    #[cfg(any(lpg_language, rdf_language))]
    pub(crate) fn enter_statement_memory(&self) -> grafeo_core::execution::MemoryScope {
        grafeo_core::execution::enter_operator_memory(statement_memory(self))
    }

    /// Creates a per-query `OperatorMemoryContext`: the buffer manager, the
    /// query memory limit the statement's operators are bounded by together
    /// (the configured one, never above the global limit), and with spilling
    /// the open's spill account when the open has a spill path (a per-query
    /// subdirectory). In every build its operators take grants; without
    /// spilling they refuse at the limit.
    ///
    /// Returns `None` only when the database has no buffer manager, in which
    /// case its operators run without a budget.
    #[cfg(any(lpg_language, rdf_language))]
    pub(crate) fn make_operator_memory_context(
        &self,
    ) -> Option<grafeo_core::execution::OperatorMemoryContext> {
        let bm = self.buffer_manager.as_ref()?;
        // Without a set query memory limit the cap is the budget, and its
        // refusal names the memory limit.
        let context = grafeo_core::execution::OperatorMemoryContext::new(std::sync::Arc::clone(bm));
        let context = match self.query_memory_limit {
            Some(query_limit) => context.with_query_limit(query_limit),
            None => context,
        };
        #[cfg(feature = "spill")]
        let context = context.with_spill_manager(self.make_spill_manager(bm));
        Some(context)
    }

    /// The per-query spill manager: a unique subdirectory of the open's spill
    /// path, created only if the query spills (see `SpillManager::create_file`),
    /// bounded by the open's spill account. No spill path: no manager, and the
    /// operators cannot spill.
    #[cfg(all(feature = "spill", any(lpg_language, rdf_language)))]
    fn make_spill_manager(
        &self,
        bm: &grafeo_common::memory::buffer::BufferManager,
    ) -> Option<std::sync::Arc<grafeo_core::execution::SpillManager>> {
        // Numbers the per-query spill directories. Not the commit counter: that
        // one paces garbage collection, and a query is not a commit (#565).
        static NEXT_QUERY_DIR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

        bm.config().spill_path.as_ref().and_then(|spill_path| {
            let query_id = NEXT_QUERY_DIR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let query_dir = spill_path.join(format!("query_{query_id}"));
            let mut manager = grafeo_core::execution::SpillManager::new(&query_dir)
                .ok()?
                .with_owned_dir();
            // The open's spill account bounds the query's files with the rest.
            if let Some(account) = &self.spill_account {
                manager = manager.with_account(std::sync::Arc::clone(account));
            }
            Some(std::sync::Arc::new(manager))
        })
    }

    /// Records query metrics for any language.
    ///
    /// Called after query execution to update counters, latency histogram,
    /// and per-language tracking.
    #[cfg(feature = "metrics")]
    #[cfg(query_language)]
    fn record_query_metrics(
        &self,
        language: &str,
        elapsed_ms: f64,
        result: &Result<crate::database::QueryResult>,
    ) {
        use crate::metrics::record_metric;

        record_metric!(self.metrics, query_count, inc);
        if let Some(ref reg) = self.metrics {
            reg.query_count_by_language.increment(language);
        }
        record_metric!(self.metrics, query_latency, observe elapsed_ms);
        match result {
            Ok(r) => {
                let returned = r.rows.len() as u64;
                record_metric!(self.metrics, rows_returned, add returned);
                if let Some(scanned) = r.rows_scanned {
                    record_metric!(self.metrics, rows_scanned, add scanned);
                }
            }
            Err(e) => {
                record_metric!(self.metrics, query_errors, inc);
                // A timeout names its limit when one is set, so its code
                // tells it apart, not its message.
                if e.error_code() == grafeo_common::utils::error::ErrorCode::QueryTimeout {
                    record_metric!(self.metrics, query_timeouts, inc);
                }
            }
        }
    }

    /// Evaluates a simple integer literal from a session parameter expression.
    #[cfg(feature = "gql")]
    fn eval_integer_literal(expr: &grafeo_adapters::query::gql::ast::Expression) -> Option<i64> {
        use grafeo_adapters::query::gql::ast::{Expression, Literal};
        match expr {
            Expression::Literal(Literal::Integer(n)) => Some(*n),
            _ => None,
        }
    }

    /// The MVCC epoch and transaction, plus a pin for a historical override.
    /// Keep the pin through planning and execution: the override may name an
    /// epoch older than the open transaction's snapshot, or change meanwhile.
    fn get_transaction_context(
        &self,
    ) -> Result<(
        EpochId,
        Option<TransactionId>,
        Option<crate::transaction::ReadHold>,
    )> {
        let (epoch, transaction_id, historical, read) = self.statement_epoch()?;
        if historical {
            let pin = self.transaction_manager.pin_read_at(epoch)?;
            return Ok((
                pin.epoch(),
                None,
                Some(crate::transaction::ReadHold::Pin { _pin: pin }),
            ));
        }
        Ok((
            epoch,
            transaction_id,
            read.map(|read| crate::transaction::ReadHold::Snapshot { _read: read }),
        ))
    }

    /// The epoch a statement reads at, its transaction, and whether the epoch is a historical
    /// override, which a statement that reads pins (see `get_transaction_context`).
    ///
    /// # Errors
    ///
    /// `GRAFEO-T012` once the transaction's snapshot expired: the read in it is held, with
    /// its epoch, while the statement runs.
    fn statement_epoch(
        &self,
    ) -> Result<(
        EpochId,
        Option<TransactionId>,
        bool,
        Option<crate::transaction::SnapshotRead>,
    )> {
        self.check_failed()?;
        let viewing = *self.viewing_epoch_override.lock();
        let transaction = *self.current_transaction.lock();
        // A historical override reads committed data, excluding pending
        // writes, and inside a transaction no later than its snapshot.
        if let Some(epoch) = viewing {
            // Checked, not held: the historical read pins its own epoch.
            if let Some(transaction_id) = transaction {
                drop(self.transaction_manager.read_in(transaction_id)?);
            }
            let epoch = transaction
                .and_then(|transaction_id| self.transaction_manager.start_epoch(transaction_id))
                .map_or(epoch, |start| epoch.min(start));
            return Ok((epoch, None, true, None));
        }

        if let Some(transaction_id) = transaction {
            Ok(match self.transaction_manager.read_in(transaction_id)? {
                Some(read) => (read.epoch(), Some(transaction_id), false, Some(read)),
                None => (
                    self.transaction_manager.current_epoch(),
                    Some(transaction_id),
                    false,
                    None,
                ),
            })
        } else {
            Ok((self.transaction_manager.current_epoch(), None, false, None))
        }
    }

    /// Pins the epoch selected for a statement, including a historical
    /// override inside a transaction, or the published epoch otherwise.
    ///
    /// # Errors
    ///
    /// For a time-travel read before the history floor: "history before ...
    /// is not retained" (see `TransactionManager::pin_read_at`).
    pub(crate) fn pin_read_statement(&self) -> Result<crate::transaction::ReadPin> {
        let viewing = *self.viewing_epoch_override.lock();
        match viewing {
            Some(epoch) => self.transaction_manager.pin_read_at(epoch),
            None => Ok(self.transaction_manager.pin_read()),
        }
    }

    /// The view the session's direct reads and streams read at: its
    /// transaction at its snapshot, committed at the published epoch, or
    /// committed at a viewing epoch, which the returned pin holds until the
    /// read is done (see [`get_transaction_context`](Self::get_transaction_context)).
    fn read_view(&self) -> Result<(ReadView, Option<crate::transaction::ReadHold>)> {
        let (epoch, transaction_id, pin) = self.after_given_up(self.get_transaction_context())?;
        Ok((ReadView::new(epoch, transaction_id), pin))
    }

    /// Turns the reachability search of variable-length expands on (the
    /// default) or off, when every walk is enumerated, so tests can compare
    /// the two plans (the tests in `reachability.rs`, which need GQL and
    /// Cypher).
    #[cfg(all(test, feature = "gql", feature = "cypher"))]
    pub(crate) fn set_reachability(&mut self, enabled: bool) {
        self.plan_options.rules = self
            .plan_options
            .rules
            .with(crate::query::optimizer::PlannerRule::Reachability, enabled);
    }

    #[doc(hidden)]
    #[cfg(query_language)]
    pub(crate) fn set_planner_rules(&mut self, rules: crate::query::optimizer::PlannerRules) {
        self.plan_options.rules = rules;
    }

    /// An optimizer for this session's queries on `store`.
    #[cfg(lpg_language)]
    fn optimizer_for(
        &self,
        store: &Arc<dyn GraphStore>,
        language: crate::query::processor::QueryLanguage,
    ) -> crate::query::optimizer::Optimizer {
        crate::query::optimizer::Optimizer::from_graph_store(store.as_ref())
            .with_rules(self.plan_options.rules)
            .with_degree_samples_from(Arc::clone(store))
            .with_equal_across_kinds(language.equal_across_kinds())
    }

    #[cfg(any(feature = "gql", feature = "gremlin", feature = "graphql"))]
    /// Plans `plan` physically and drops the operators without running them, so `EXPLAIN` refuses
    /// what planning refuses (a procedure's arguments, a `YIELD` column) as the statement would.
    /// It plans in a read context at the session's snapshot: it begins no transaction, also for
    /// a write, and planning has no side effects. It pins no epoch either, since planning reads
    /// no versioned rows, so an `EXPLAIN` at a historical epoch collection has passed still
    /// plans. A plan that still names a parameter no value fills (`EXPLAIN` given no values) is
    /// not planned: it is no statement that can run, and what it would refuse depends on the
    /// values.
    ///
    /// # Errors
    ///
    /// The error planning the statement gives.
    fn plan_and_drop(
        &self,
        plan: &crate::query::plan::LogicalPlan,
        active: &Arc<dyn GraphStore>,
        language: grafeo_common::types::StatementLanguage,
    ) -> Result<()> {
        if crate::query::processor::has_unresolved_parameters(plan) {
            return Ok(());
        }
        let (viewing_epoch, transaction_id, _historical, _read) =
            self.after_given_up(self.statement_epoch())?;
        let mut planning = self.statement_planning(viewing_epoch, transaction_id, false, language);
        planning.session.plan_only = true;
        let planner = planning.planner(Arc::clone(active))?;
        // Planned to be dropped, never run (EXPLAIN): its operators hold
        // nothing, so they take no grants.
        let _memory = grafeo_core::execution::enter_operator_memory(
            grafeo_core::execution::StatementMemory::Unbudgeted,
        );
        #[cfg(feature = "testing-physical-shape")]
        if crate::query::physical_shape::wanted() {
            let (_, entries) = planner.plan_profiled(plan)?;
            return crate::query::physical_shape::record(&plan.root, entries);
        }
        drop(planner.plan(plan)?);
        Ok(())
    }

    /// What an `EXPLAIN` (the plan, with its pushdown hints) or a `PROFILE`
    /// (a run of `plan` that returns its operator tree) of `plan` answers, or
    /// `None` for a plan that runs as usual. Every language that takes the
    /// prefixes answers them here. `language` is the statement's (see
    /// [`create_planner_for_store`](Self::create_planner_for_store)), and
    /// `started` when the statement began, for the profile's total time.
    #[cfg(any(feature = "gql", feature = "gremlin", feature = "graphql"))]
    fn explain_or_profile(
        &self,
        plan: &crate::query::plan::LogicalPlan,
        active: &Arc<dyn GraphStore>,
        language: grafeo_common::types::StatementLanguage,
        started: Instant,
    ) -> Option<Result<QueryResult>> {
        if plan.explain {
            use crate::query::processor::{annotate_pushdown_hints, explain_result};
            return Some(
                self.check_graph_access(PlanWrites::of(&plan.root))
                    .and_then(|()| self.plan_and_drop(plan, active, language))
                    .map(|()| {
                        let mut plan = plan.clone();
                        annotate_pushdown_hints(
                            &mut plan.root,
                            active.as_ref(),
                            self.plan_options.rules,
                        );
                        explain_result(&plan, self.plan_options.rules, language)
                    }),
            );
        }
        if !plan.profile {
            return None;
        }
        let writes = PlanWrites::of(&plan.root);
        Some(self.with_auto_commit(writes, || {
            let (viewing_epoch, transaction_id, _view_pin) = self.get_transaction_context()?;
            // The statement's memory, which its operators capture while it
            // is planned and converted.
            let _memory = self.enter_statement_memory();
            // The profiled run's work, from here (see `grafeo_common::work`).
            let _ = grafeo_common::work::take();
            let planner = self.create_planner_for_store(
                Arc::clone(active),
                viewing_epoch,
                transaction_id,
                language,
            )?;
            let (mut physical_plan, entries) = planner.plan_profiled(plan)?;
            let executor = self.make_executor(&planner, physical_plan.columns.clone());
            // As the statement runs: a GQL one in a pipeline, the other languages pulled
            let _result = if language == grafeo_common::types::StatementLanguage::Gql {
                Self::run_in_pipeline(&executor, physical_plan.into_operator())?
            } else {
                executor.execute(physical_plan.operator.as_mut())?
            };
            let total_time_ms = started.elapsed().as_secs_f64() * 1000.0;
            let profile_tree = crate::query::profile::build_profile_tree(&plan.root, entries)?;
            Ok(crate::query::profile::profile_result(
                &profile_tree,
                total_time_ms,
                &grafeo_common::work::take(),
            )
            .with_warnings(&planner.warnings()))
        }))
    }

    /// Runs `operator` as a GQL statement runs: its sort, grouping, distinct, skip and limit as a
    /// push pipeline (spilling ones under the statement's memory), pulled when it has none of them.
    /// `PROFILE` of a GQL statement runs its plan here too, so it profiles what the run executes.
    #[cfg(lpg_language)]
    fn run_in_pipeline(
        executor: &crate::query::executor::Executor,
        operator: Box<dyn grafeo_core::execution::operators::Operator>,
    ) -> Result<QueryResult> {
        let (mut source, push_ops) = Self::pipeline_of(operator);
        if push_ops.is_empty() {
            executor.execute(source.as_mut())
        } else {
            executor.execute_pipeline(source, push_ops)
        }
    }

    /// `operator` as a pipeline: its source and its push operators, the spilling ones under the
    /// statement's memory.
    #[cfg(lpg_language)]
    fn pipeline_of(
        operator: Box<dyn grafeo_core::execution::operators::Operator>,
    ) -> (
        Box<dyn grafeo_core::execution::operators::Operator>,
        Vec<Box<dyn grafeo_core::execution::pipeline::PushOperator>>,
    ) {
        #[cfg(feature = "spill")]
        {
            grafeo_core::execution::pipeline_convert::convert_to_pipeline_with_memory(
                operator,
                grafeo_core::execution::current_operator_memory(),
            )
        }
        #[cfg(not(feature = "spill"))]
        {
            grafeo_core::execution::pipeline_convert::convert_to_pipeline(operator)
        }
    }

    /// Creates a planner with transaction context and constraint validator.
    ///
    /// The `store` parameter is the graph store to plan against (use
    /// `self.active_store()` for graph-aware execution).
    #[cfg(lpg_language)]
    fn create_planner_for_store(
        &self,
        store: Arc<dyn GraphStore>,
        viewing_epoch: EpochId,
        transaction_id: Option<TransactionId>,
        language: grafeo_common::types::StatementLanguage,
    ) -> Result<crate::query::Planner> {
        self.create_planner_for_store_with_read_only(
            store,
            viewing_epoch,
            transaction_id,
            false,
            language,
        )
    }

    /// A planner with transaction context and constraint validator, whose
    /// writers record in the open transaction's changes.
    ///
    /// # Errors
    ///
    /// Fails when the open transaction wrote the active graph through
    /// another store: the graph was dropped and created again since.
    #[cfg(lpg_language)]
    fn create_planner_for_store_with_read_only(
        &self,
        store: Arc<dyn GraphStore>,
        viewing_epoch: EpochId,
        transaction_id: Option<TransactionId>,
        read_only: bool,
        language: grafeo_common::types::StatementLanguage,
    ) -> Result<crate::query::Planner> {
        self.statement_planning(viewing_epoch, transaction_id, read_only, language)
            .planner(store)
    }

    /// How the planner of the statement being run is built (see
    /// [`StatementPlanning`]): on the active graph, at `viewing_epoch` in
    /// the transaction `transaction_id`, with the session's settings now.
    #[cfg(lpg_language)]
    fn statement_planning(
        &self,
        viewing_epoch: EpochId,
        transaction_id: Option<TransactionId>,
        read_only: bool,
        language: grafeo_common::types::StatementLanguage,
    ) -> StatementPlanning {
        let temporal_comparison = self.temporal_comparison(language);
        StatementPlanning {
            session: SessionPlanning {
                access: self.graph_access(transaction_id.is_some()),
                #[cfg(stored_procedures)]
                identity: Arc::clone(&self.identity),
                plan_options: self.plan_options,
                projections: Arc::clone(&self.projections),
                procedures: self.procedures.clone(),
                // A body is GQL: only an openCypher statement compares
                // otherwise.
                #[cfg(stored_procedures)]
                gql_temporal_comparison: self
                    .temporal_comparison(grafeo_common::types::StatementLanguage::Gql),
                #[cfg(stored_procedures)]
                call_depth: 0,
                #[cfg(stored_procedures)]
                known_writes: None,
                viewing_epoch,
                transaction_id,
                read_only,
                plan_only: false,
            },
            schema: self.current_schema(),
            graph: self.effective_graph(),
            home_schema: self.home_schema.clone(),
            home_graph: self.home_graph.clone(),
            temporal_comparison,
            language,
            statement_clock: match transaction_id {
                Some(_) => grafeo_core::execution::operators::StatementClock::now()
                    .in_transaction(*self.transaction_started.lock()),
                None => grafeo_core::execution::operators::StatementClock::now(),
            },
            warnings: self.statement_warnings(),
        }
    }

    /// Where a statement raises its warnings, made with its planner (the
    /// warning probe's run stage raises into it).
    #[cfg(query_language)]
    fn statement_warnings(&self) -> Arc<grafeo_common::utils::warning::WarningSink> {
        let sink = Arc::new(grafeo_common::utils::warning::WarningSink::new());
        #[cfg(feature = "testing-warning-probe")]
        self.probe_run(&sink);
        sink
    }

    /// `plan`, translated for a statement now (the warning probe's
    /// translate stage adds its notice), once this session may run what it
    /// reaches outside the database (see
    /// [`check_external_access`](Self::check_external_access)): the first
    /// check of every statement, before its graph, its role, a read-only
    /// transaction and its arguments. The plan then says what its calls of
    /// stored procedures write.
    ///
    /// # Errors
    ///
    /// The refusal of a plan that reaches outside on a session without
    /// external access.
    #[cfg(query_language)]
    #[inline]
    fn translated(
        &self,
        plan: crate::query::plan::LogicalPlan,
    ) -> Result<crate::query::plan::LogicalPlan> {
        self.check_external_access(&plan)?;
        #[cfg(feature = "testing-warning-probe")]
        let plan = self.probe_translation(plan);
        Ok(self.with_call_writes(plan))
    }

    /// `plan`, with what its calls of stored procedures write (see
    /// [`mark_writes`](crate::query::executor::user_procedure::mark_writes)).
    /// The cached plan keeps the answer: a change of the catalog drops it.
    #[cfg(query_language)]
    fn with_call_writes(
        &self,
        plan: crate::query::plan::LogicalPlan,
    ) -> crate::query::plan::LogicalPlan {
        #[cfg(stored_procedures)]
        let plan = crate::query::plan::LogicalPlan {
            root: crate::query::executor::user_procedure::mark_writes(
                plan.root,
                &self.effective_catalog(),
                &self.plan_options.parse_limits,
            ),
            ..plan
        };
        plan
    }

    /// Fails when `plan` reaches outside the database (see
    /// [`LogicalOperator::reaches_outside`](crate::query::plan::LogicalOperator::reaches_outside))
    /// and this session's identity has no external access
    /// ([`Identity::with_external_access`](crate::auth::Identity::with_external_access)):
    /// with `GRAFEO-Q008` (GQLSTATUS 42501, as a role's refusal), naming what
    /// reaches outside. It reads the plan only, so `EXPLAIN` and a plan whose
    /// parameters have no values yet are judged too. A session with access
    /// walks nothing.
    #[cfg(query_language)]
    fn check_external_access(&self, plan: &crate::query::plan::LogicalPlan) -> Result<()> {
        if self.identity.can_access_external() {
            return Ok(());
        }
        match self.outside_reach(plan) {
            None => Ok(()),
            Some(reach) => Err(crate::auth::external_access_denied(&reach)),
        }
    }

    /// The first part of `plan`, or of a stored procedure it reaches, that
    /// reaches outside the database. The body of each procedure is read once
    /// and one after another, in the order they are called: a long chain of
    /// calls takes no more stack than one, and a circle ends.
    #[cfg(stored_procedures)]
    fn outside_reach(
        &self,
        plan: &crate::query::plan::LogicalPlan,
    ) -> Option<crate::query::plan::OutsideReach> {
        let catalog = self.effective_catalog();
        let mut seen = std::collections::HashSet::new();
        let mut called = std::collections::VecDeque::new();
        let mut reach_of = |root: &crate::query::plan::LogicalOperator,
                            called: &mut std::collections::VecDeque<_>| {
            root.reaches_outside(&mut |call| {
                // As the planner resolves a call: a load procedure first, then a
                // stored one by its whole name.
                if !crate::loader::is_load(&call.name)
                    && let Some(procedure) = catalog.get_procedure(&call.stored_name())
                {
                    if seen.insert(call.stored_name()) {
                        called.push_back(procedure);
                    }
                    return None;
                }
                self.procedures.outside_reach(call)
            })
        };
        let mut reach = reach_of(&plan.root, &mut called);
        while reach.is_none()
            && let Some(procedure) = called.pop_front()
        {
            // A body that does not translate fails when the call is planned.
            if let Ok(body) = crate::query::translators::gql::translate(
                &procedure.body,
                &self.plan_options.parse_limits,
            ) {
                reach = reach_of(&body.root, &mut called);
            }
        }
        reach
    }

    /// The first part of `plan` that reaches outside the database.
    #[cfg(all(query_language, not(stored_procedures)))]
    fn outside_reach(
        &self,
        plan: &crate::query::plan::LogicalPlan,
    ) -> Option<crate::query::plan::OutsideReach> {
        plan.root
            .reaches_outside(&mut |call| self.procedures.outside_reach(call))
    }

    /// What the statement being run writes through and what checks its
    /// writes (see [`GraphAccess`]); the open transaction's changes only
    /// `in_transaction`.
    fn graph_access(&self, in_transaction: bool) -> GraphAccess {
        GraphAccess {
            stores: self.stores.clone(),
            catalog: self.effective_catalog(),
            transaction_manager: Arc::clone(&self.transaction_manager),
            changes: if in_transaction {
                self.changes.lock().clone()
            } else {
                None
            },
            max_property_size: self.max_property_size,
        }
    }

    /// Writes through a [`GraphWriter`](grafeo_core::execution::operators::GraphWriter)
    /// for the active graph: inside the open transaction, or in an implicit
    /// one that commits when `write` succeeds and rolls back when it fails.
    ///
    /// The database's direct write API goes through here, so its writes are
    /// checked, logged, versioned and reported to CDC exactly like a
    /// statement's.
    ///
    /// # Errors
    ///
    /// Returns the error of `write` (a constraint violation or a write
    /// conflict), `ReadOnly` on a read-only session, or the commit's error.
    pub(crate) fn write<T: 'static>(
        &self,
        write: impl FnOnce(
            &grafeo_core::execution::operators::GraphWriter,
        )
            -> std::result::Result<T, grafeo_core::execution::operators::OperatorError>,
    ) -> Result<T> {
        use grafeo_core::execution::operators::GraphWriter;

        self.check_reads_the_present()?;
        self.with_auto_commit(true, || {
            let access = self.graph_access(true);
            let schema = self.current_schema();
            let key = self.active_graph_storage_key();
            let store = access.stores.write_store_for_key(key.as_deref()).ok_or(
                grafeo_common::utils::error::Error::Transaction(
                    grafeo_common::utils::error::TransactionError::ReadOnly,
                ),
            )?;
            let (epoch, transaction_id, _view_pin) = self.get_transaction_context()?;
            // The graph the writes land in: the active one, or the default
            // graph when no graph of that name exists. The auto-commit opened
            // a transaction when none was open.
            let written = access.stores.written_key(key.clone());
            let recording = access.recording(written.as_deref())?.ok_or_else(|| {
                grafeo_common::utils::error::Error::Transaction(
                    grafeo_common::utils::error::TransactionError::InvalidState(
                        "a direct write runs in a transaction, and none is open".to_string(),
                    ),
                )
            })?;
            let writer = GraphWriter::new(store, recording).with_validator(Arc::new(
                access.constraint_validator(
                    access.stores.store_for_key(key.as_deref()),
                    schema.as_deref(),
                    key.as_deref(),
                    epoch,
                    transaction_id,
                ),
            ));
            write(&writer).map_err(crate::query::executor::convert_operator_error)
        })
    }

    /// Builds a `Value::Map` for the `info()` introspection function.
    #[cfg(lpg_language)]
    fn build_info_value(store: &dyn GraphStore, view: ReadView) -> Result<Value> {
        use grafeo_common::types::PropertyKey;
        use std::collections::BTreeMap;

        let mut map = BTreeMap::new();
        map.insert(PropertyKey::from("mode"), Value::String("lpg".into()));
        // reason: node/edge counts will not exceed i64::MAX
        #[allow(clippy::cast_possible_wrap)]
        let node_count = store.node_count(view)? as i64;
        // reason: value is a small counter, well within i64::MAX
        #[allow(clippy::cast_possible_wrap)]
        let edge_count = store.edge_count(view)? as i64;
        map.insert(PropertyKey::from("node_count"), Value::Int64(node_count));
        map.insert(PropertyKey::from("edge_count"), Value::Int64(edge_count));
        map.insert(
            PropertyKey::from("version"),
            Value::String(env!("CARGO_PKG_VERSION").into()),
        );
        Ok(Value::Map(map.into()))
    }

    /// Builds a `Value::Map` for the `schema()` introspection function.
    #[cfg(lpg_language)]
    fn build_schema_value(store: &dyn GraphStore) -> Result<Value> {
        use grafeo_common::types::PropertyKey;
        use std::collections::BTreeMap;

        let labels: Vec<Value> = store
            .all_labels()?
            .into_iter()
            .map(|l| Value::String(l.into()))
            .collect();
        let edge_types: Vec<Value> = store
            .all_edge_types()?
            .into_iter()
            .map(|t| Value::String(t.into()))
            .collect();
        let property_keys: Vec<Value> = store
            .all_property_keys()?
            .into_iter()
            .map(|k| Value::String(k.into()))
            .collect();

        let mut map = BTreeMap::new();
        map.insert(PropertyKey::from("labels"), Value::List(labels.into()));
        map.insert(
            PropertyKey::from("edge_types"),
            Value::List(edge_types.into()),
        );
        map.insert(
            PropertyKey::from("property_keys"),
            Value::List(property_keys.into()),
        );
        Ok(Value::Map(map.into()))
    }

    // =========================================================================
    // Direct write API (bypasses query planning, not the checks)
    // =========================================================================
    //
    // Each call writes through `write`: in the open transaction, or in an
    // implicit one of its own. The writes are checked, logged, versioned and
    // reported to CDC exactly like the same write in a statement. The writes
    // themselves are shared with the database's direct API (`database::direct`).

    pub(crate) fn create_node(&self, labels: &[&str]) -> Result<NodeId> {
        self.create_node_with_props(labels, std::iter::empty::<(PropertyKey, Value)>())
    }

    pub(crate) fn create_node_with_props(
        &self,
        labels: &[&str],
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Result<NodeId> {
        let labels: Vec<String> = labels.iter().map(|label| (*label).to_string()).collect();
        let properties = direct::direct_properties(properties);
        self.write(|writer| writer.create_node(&labels, properties))
    }

    pub(crate) fn create_edge(&self, src: NodeId, dst: NodeId, edge_type: &str) -> Result<EdgeId> {
        self.create_edge_with_props(
            src,
            dst,
            edge_type,
            std::iter::empty::<(PropertyKey, Value)>(),
        )
    }

    pub(crate) fn create_edge_with_props(
        &self,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Result<EdgeId> {
        let properties = direct::direct_properties(properties);
        self.write(|writer| direct::create_edge(writer, src, dst, edge_type, properties))
    }

    pub(crate) fn set_node_property(&self, id: NodeId, key: &str, value: Value) -> Result<()> {
        self.write(|writer| direct::set_node_property(writer, id, key, value))
    }

    pub(crate) fn set_edge_property(&self, id: EdgeId, key: &str, value: Value) -> Result<()> {
        self.write(|writer| direct::set_edge_property(writer, id, key, value))
    }

    pub(crate) fn remove_node_property(&self, id: NodeId, key: &str) -> Result<bool> {
        self.write(|writer| writer.remove_node_property(id, key))
    }

    pub(crate) fn remove_edge_property(&self, id: EdgeId, key: &str) -> Result<bool> {
        self.write(|writer| writer.remove_edge_property(id, key))
    }

    pub(crate) fn add_node_label(&self, id: NodeId, label: &str) -> Result<bool> {
        self.write(|writer| direct::add_node_label(writer, id, label))
    }

    pub(crate) fn remove_node_label(&self, id: NodeId, label: &str) -> Result<bool> {
        self.write(|writer| direct::remove_node_label(writer, id, label))
    }

    pub(crate) fn delete_node(&self, id: NodeId) -> Result<bool> {
        self.write(|writer| writer.delete_node(id, false))
    }

    pub(crate) fn detach_delete_node(&self, id: NodeId) -> Result<bool> {
        self.write(|writer| writer.delete_node(id, true))
    }

    pub(crate) fn delete_edge(&self, id: EdgeId) -> Result<bool> {
        self.write(|writer| writer.delete_edge(id))
    }

    pub(crate) fn batch_create_nodes(
        &self,
        label: &str,
        property: &str,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<NodeId>> {
        self.write(|writer| direct::create_vector_nodes(writer, label, property, vectors))
    }

    pub(crate) fn batch_create_nodes_with_props(
        &self,
        label: &str,
        properties_list: Vec<std::collections::HashMap<PropertyKey, Value>>,
    ) -> Result<Vec<NodeId>> {
        self.batch_create_nodes_with_labels(&[label], properties_list)
    }

    pub(crate) fn batch_create_nodes_with_labels(
        &self,
        labels: &[&str],
        properties_list: Vec<std::collections::HashMap<PropertyKey, Value>>,
    ) -> Result<Vec<NodeId>> {
        self.write(|writer| direct::create_nodes(writer, labels, properties_list))
    }

    pub(crate) fn batch_create_edges(&self, edges: Vec<direct::BatchEdge>) -> Result<Vec<EdgeId>> {
        self.write(|writer| direct::create_edges(writer, edges))
    }

    pub(crate) fn load_nodes_csv(
        &self,
        path: impl AsRef<std::path::Path>,
        spec: &crate::loader::NodeLoad,
    ) -> Result<crate::loader::LoadReport> {
        self.write(|writer| crate::loader::load_nodes(writer, path.as_ref(), spec))
    }

    pub(crate) fn load_edges_csv(
        &self,
        path: impl AsRef<std::path::Path>,
        spec: &crate::loader::EdgeLoad,
    ) -> Result<crate::loader::LoadReport> {
        self.write(|writer| crate::loader::load_edges(writer, path.as_ref(), spec))
    }

    pub(crate) fn find_nodes_by_property(
        &self,
        property: &str,
        value: &Value,
    ) -> Result<Vec<NodeId>> {
        let (view, _pin) = self.read_view()?;
        let store = self.active_store();
        crate::database::index::with_logged_warnings(|| {
            store.find_nodes_by_property(property, value, view)
        })
    }

    pub(crate) fn create_property_index(&self, property: &str) -> Result<()> {
        let held = self.hold_for_standalone(false)?;
        if self
            .active_lpg_store()
            .is_some_and(|store| store.index_serves(&[], property))
        {
            return Ok(());
        }
        let mut change = crate::transaction::StandaloneChange::new();
        change.push(crate::database::index::put_index(
            self.active_lpg_graph_key().as_deref(),
            grafeo_common::storage::catalog_record::IndexKindRecord::Property {
                key: property.to_string(),
            },
        ));
        self.commit_standalone(change, &held)
    }

    pub(crate) fn drop_property_index(&self, property: &str) -> Result<bool> {
        let held = self.hold_for_standalone(false)?;
        let graph = self.active_lpg_graph_key();
        let drops = self.active_lpg_store().map(|store| {
            crate::database::index::drops_of_property_indexes(&store, graph.as_deref(), property)
        });
        let Some(drops) = drops.filter(|drops| !drops.is_empty()) else {
            return Ok(false);
        };
        let mut change = crate::transaction::StandaloneChange::new();
        for drop in drops {
            change.push(drop);
        }
        // A name no graph has an index of any more goes with the indexes (#723).
        self.drop_names_left_without_index(&mut change, graph.as_deref(), |target| {
            crate::database::index::is_property_index_on(target, property)
        });
        self.commit_standalone(change, &held)?;
        Ok(true)
    }

    #[must_use]
    pub(crate) fn has_property_index(&self, property: &str) -> bool {
        self.active_lpg_store()
            .is_some_and(|store| store.has_property_index(property))
    }

    // =========================================================================
    // Direct Lookup APIs (bypass query planning for O(1) point reads)
    // =========================================================================

    pub(crate) fn get_node(&self, id: NodeId) -> Result<Option<Node>> {
        let (view, _pin) = self.read_view()?;
        self.active_store().node(id, view)
    }

    pub(crate) fn get_node_property(&self, id: NodeId, key: &str) -> Result<Option<Value>> {
        let (view, _pin) = self.read_view()?;
        self.active_store().node_property(id, key, view)
    }

    pub(crate) fn get_edge(&self, id: EdgeId) -> Result<Option<Edge>> {
        let (view, _pin) = self.read_view()?;
        self.active_store().edge(id, view)
    }

    pub(crate) fn get_node_edges(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: &[&str],
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        let (view, _pin) = self.read_view()?;
        crate::database::direct::node_edges(
            &*self.active_store(),
            node,
            direction,
            edge_types,
            view,
        )
    }

    pub(crate) fn get_neighbors_outgoing(&self, node: NodeId) -> Result<Vec<(NodeId, EdgeId)>> {
        self.get_node_edges(node, Direction::Outgoing, &[])
    }

    pub(crate) fn get_neighbors_incoming(&self, node: NodeId) -> Result<Vec<(NodeId, EdgeId)>> {
        self.get_node_edges(node, Direction::Incoming, &[])
    }

    pub(crate) fn get_neighbors_outgoing_by_type(
        &self,
        node: NodeId,
        edge_type: &str,
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        self.get_node_edges(node, Direction::Outgoing, &[edge_type])
    }

    pub(crate) fn node_exists(&self, id: NodeId) -> Result<bool> {
        let (view, _pin) = self.read_view()?;
        self.active_store().is_node_visible(id, view)
    }

    pub(crate) fn edge_exists(&self, id: EdgeId) -> Result<bool> {
        let (view, _pin) = self.read_view()?;
        self.active_store().is_edge_visible(id, view)
    }

    pub(crate) fn get_degree(&self, node: NodeId) -> Result<(usize, usize)> {
        let (view, _pin) = self.read_view()?;
        let active = self.active_store();
        let out = active.degree(node, Direction::Outgoing, view)?;
        let in_degree = active.degree(node, Direction::Incoming, view)?;
        Ok((out, in_degree))
    }

    pub(crate) fn get_nodes_batch(&self, ids: &[NodeId]) -> Result<Vec<Option<Node>>> {
        let (view, _pin) = self.read_view()?;
        let active = self.active_store();
        ids.iter().map(|&id| active.node(id, view)).collect()
    }

    // ── Change Data Capture ─────────────────────────────────────────────

    #[cfg(feature = "cdc")]
    pub(crate) fn history(
        &self,
        entity_id: impl Into<crate::cdc::EntityId>,
    ) -> Result<Vec<crate::cdc::ChangeEvent>> {
        self.require_permission(crate::auth::StatementKind::Read)?;
        let epoch = self.transaction_manager.current_epoch();
        let mut events = self
            .cdc_log
            .history_in(self.active_graph_storage_key().as_deref(), entity_id.into());
        events.retain(|event| event.epoch <= epoch);
        Ok(events)
    }

    #[cfg(feature = "cdc")]
    pub(crate) fn history_since(
        &self,
        entity_id: impl Into<crate::cdc::EntityId>,
        since_epoch: EpochId,
    ) -> Result<Vec<crate::cdc::ChangeEvent>> {
        self.require_permission(crate::auth::StatementKind::Read)?;
        let epoch = self.transaction_manager.current_epoch();
        let mut events = self.cdc_log.history_since_in(
            self.active_graph_storage_key().as_deref(),
            entity_id.into(),
            since_epoch,
        );
        events.retain(|event| event.epoch <= epoch);
        Ok(events)
    }

    #[cfg(feature = "cdc")]
    pub(crate) fn changes_between(
        &self,
        start_epoch: EpochId,
        end_epoch: EpochId,
    ) -> Result<Vec<crate::cdc::ChangeEvent>> {
        self.require_permission(crate::auth::StatementKind::Read)?;
        let end_epoch = self.transaction_manager.readable_epoch(end_epoch);
        Ok(self.cdc_log.changes_between(start_epoch, end_epoch))
    }
}

/// Runs `body`. A panic in it goes to `panic` and comes back as an error, so the caller undoes
/// what `body` wrote before it raises the panic again.
fn caught<T>(
    body: impl FnOnce() -> Result<T>,
    panic: &mut Option<Box<dyn std::any::Any + Send>>,
) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or_else(|raised| {
        *panic = Some(raised);
        Err(grafeo_common::utils::error::Error::Internal(
            "the statement panicked".to_string(),
        ))
    })
}

/// `error`, the error of a statement whose writes were rolled back by
/// `rollback`, telling also that the rollback failed (which poisoned the
/// database) when it did. The statement's error is the one to report either
/// way.
fn with_failed_rollback(
    error: grafeo_common::utils::error::Error,
    rollback: Result<()>,
) -> grafeo_common::utils::error::Error {
    match rollback {
        Err(failed) => grafeo_common::utils::error::Error::Internal(format!(
            "{error}; the statement's writes could not be rolled back: {failed}"
        )),
        Ok(()) => error,
    }
}

impl Drop for SessionInner {
    fn drop(&mut self) {
        // Auto-rollback any active transaction to prevent leaked MVCC state,
        // dangling write locks, and uncommitted versions lingering in the store.
        // With a transaction open, an owned stream still open reads it no
        // more: it fails on its next pull, so the rollback goes ahead under
        // it. A nested transaction rolls back level by level, so every level
        // goes. Without one, a stream holds its own snapshot pin and reads on
        // after the session is gone (a binding's lazy stream does).
        if self.in_transaction() {
            self.ended.store(true, std::sync::atomic::Ordering::Release);
        }
        while self.in_transaction() {
            if self.rollback_regardless_of_streams().is_err() {
                break;
            }
        }

        #[cfg(feature = "metrics")]
        if let Some(ref reg) = self.metrics {
            reg.session_active
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The memory of one statement of `session`: its cap and the buffer manager
/// its operators take their grants from (see
/// [`Session::make_operator_memory_context`]), in every build.
#[cfg(any(lpg_language, rdf_language))]
fn statement_memory(session: &SessionInner) -> grafeo_core::execution::StatementMemory {
    grafeo_core::execution::StatementMemory::of(session.make_operator_memory_context())
}

/// The parameter values to fill into `plan`: `None` for an empty map when the
/// plan has no defaults either, after checking that the plan names no
/// parameter (it fails like any missing value). A statement without
/// parameters then uses its cached plan, like the same call without a map.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
fn params_to_fill<'a>(
    plan: &mut crate::query::plan::LogicalPlan,
    params: Option<&'a std::collections::HashMap<String, Value>>,
) -> Result<Option<&'a std::collections::HashMap<String, Value>>> {
    match params {
        Some(values) if values.is_empty() && plan.default_params.is_empty() => {
            crate::query::processor::substitute_params(plan, values)?;
            Ok(None)
        }
        // An EXPLAIN without parameters shows the plan with them unresolved.
        None if plan.explain && plan.default_params.is_empty() => Ok(None),
        // No parameters: the plan's defaults fill what they can, and a
        // parameter nobody supplied fails here, before planning.
        None => {
            let defaults = plan.default_params.clone();
            crate::query::processor::substitute_params(plan, &defaults)?;
            Ok(None)
        }
        other => Ok(other),
    }
}

// The session's public methods: each reaches the session's slot for its call (#712).
impl Session {
    /// Returns the graph model this session operates on. After `close()` it returns
    /// `GraphModel::Lpg`; it returns a `Result` from 0.7.0.
    #[must_use]
    pub fn graph_model(&self) -> GraphModel {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.graph_model())
    }

    /// Returns the identity bound to this session.
    #[must_use]
    pub fn identity(&self) -> &crate::auth::Identity {
        &self.identity
    }

    /// Sets the current graph for this session (USE GRAPH). After `close()` it does nothing; it
    /// returns a `Result` from 0.7.0.
    pub fn use_graph(&self, name: &str) {
        if let Ok(inner) = self.inner() {
            inner.use_graph(name);
        }
    }

    /// Returns the current graph name, if any. After `close()` it returns `None`; it returns a
    /// `Result` from 0.7.0.
    #[must_use]
    pub fn current_graph(&self) -> Option<String> {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.current_graph())
    }

    /// Sets the current schema for this session (SESSION SET SCHEMA). After `close()` it does
    /// nothing; it returns a `Result` from 0.7.0.
    ///
    /// Per ISO/IEC 39075 Section 7.1 GR1, this is independent of the session graph.
    pub fn set_schema(&self, name: &str) {
        if let Ok(inner) = self.inner() {
            inner.set_schema(name);
        }
    }

    /// Returns the current schema name, if any. After `close()` it returns `None`; it returns a
    /// `Result` from 0.7.0.
    ///
    /// `None` means "not set", which resolves to the default schema.
    #[must_use]
    pub fn current_schema(&self) -> Option<String> {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.current_schema())
    }

    /// Sets the session time zone: a UTC offset (`+01:00`, `-05:30`, `Z` or
    /// `UTC`), ISO GQL's time zone displacement. GQL and SQL/PGQ read a local
    /// datetime or time at this offset when they compare it with a zoned one.
    ///
    /// # Errors
    ///
    /// An invalid time zone displacement (GQLSTATUS 22009) for any other
    /// text, a named zone such as `Europe/Amsterdam` included.
    pub fn set_time_zone(&self, tz: &str) -> Result<()> {
        self.inner()?.set_time_zone(tz)
    }

    /// Returns the session time zone, if set. After `close()` it returns `None`; it returns a
    /// `Result` from 0.7.0.
    #[must_use]
    pub fn time_zone(&self) -> Option<String> {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.time_zone())
    }

    /// Sets a session parameter. After `close()` it does nothing; it returns a `Result` from 0.7.0.
    pub fn set_parameter(&self, key: &str, value: grafeo_common::types::Value) {
        if let Ok(inner) = self.inner() {
            inner.set_parameter(key, value);
        }
    }

    /// Gets a session parameter by cloning it. After `close()` it returns `None`; it returns a
    /// `Result` from 0.7.0.
    #[must_use]
    pub fn get_parameter(&self, key: &str) -> Option<grafeo_common::types::Value> {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.get_parameter(key))
    }

    /// Resets all session state (ISO/IEC 39075 Section 7.2): the schema and
    /// graph back to the session's home, everything else to its default. After `close()` it does
    /// nothing; it returns a `Result` from 0.7.0.
    pub fn reset_session(&self) {
        if let Ok(inner) = self.inner() {
            inner.reset_session();
        }
    }

    /// Resets only the session schema, to the home schema (Section 7.2 GR1). After `close()` it
    /// does nothing; it returns a `Result` from 0.7.0.
    pub fn reset_schema(&self) {
        if let Ok(inner) = self.inner() {
            inner.reset_schema();
        }
    }

    /// Resets only the session graph, to the home graph (Section 7.2 GR2). After `close()` it does
    /// nothing; it returns a `Result` from 0.7.0.
    pub fn reset_graph(&self) {
        if let Ok(inner) = self.inner() {
            inner.reset_graph();
        }
    }

    /// Resets only the session time zone (Section 7.2 GR3). After `close()` it does nothing; it
    /// returns a `Result` from 0.7.0.
    pub fn reset_time_zone(&self) {
        if let Ok(inner) = self.inner() {
            inner.reset_time_zone();
        }
    }

    /// Resets only session parameters (Section 7.2 GR4). After `close()` it does nothing; it
    /// returns a `Result` from 0.7.0.
    pub fn reset_parameters(&self) {
        if let Ok(inner) = self.inner() {
            inner.reset_parameters();
        }
    }

    /// Sets a viewing epoch override for time-travel queries. After `close()` it does nothing; it
    /// returns a `Result` from 0.7.0.
    ///
    /// While set, all queries on this session see the database as it existed
    /// at the given epoch; an epoch after the current one reads at the
    /// current one, so a commit that is not complete stays out of sight. Use
    /// [`clear_viewing_epoch`](Self::clear_viewing_epoch) to return to normal
    /// behavior.
    pub fn set_viewing_epoch(&self, epoch: EpochId) {
        if let Ok(inner) = self.inner() {
            inner.set_viewing_epoch(epoch);
        }
    }

    /// Clears the viewing epoch override, returning to normal behavior. After `close()` it does
    /// nothing; it returns a `Result` from 0.7.0.
    pub fn clear_viewing_epoch(&self) {
        if let Ok(inner) = self.inner() {
            inner.clear_viewing_epoch();
        }
    }

    /// Returns the current viewing epoch override, if any. After `close()` it returns `None`; it
    /// returns a `Result` from 0.7.0.
    #[must_use]
    pub fn viewing_epoch(&self) -> Option<EpochId> {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.viewing_epoch())
    }

    /// Returns all versions of a node with their creation/deletion epochs.
    ///
    /// Properties and labels reflect the current state (not versioned per-epoch).
    ///
    /// # Errors
    ///
    /// The error of a read the store cannot do.
    pub fn get_node_history(&self, id: NodeId) -> Result<Vec<(EpochId, Option<EpochId>, Node)>> {
        self.inner()?.get_node_history(id)
    }

    /// Returns all versions of an edge with their creation/deletion epochs.
    ///
    /// Properties reflect the current state (not versioned per-epoch).
    ///
    /// # Errors
    ///
    /// The error of a read the store cannot do.
    pub fn get_edge_history(&self, id: EdgeId) -> Result<Vec<(EpochId, Option<EpochId>, Edge)>> {
        self.inner()?.get_edge_history(id)
    }

    /// Executes a GQL query.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    ///
    /// // Create a node
    /// session.execute("INSERT (:Person {name: 'Alix', age: 30})")?;
    ///
    /// // Query nodes
    /// let result = session.execute("MATCH (n:Person) RETURN n.name, n.age")?;
    /// for row in result.rows() {
    ///     println!("{:?}", row);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "gql")]
    pub fn execute(&self, query: &str) -> Result<QueryResult> {
        self.inner()?.execute(query)
    }

    /// Executes a GQL query and returns a lazy result stream.
    ///
    /// The stream pulls chunks from the operator pipeline on demand. Use it
    /// when the result set is too large to fit in memory or when you want
    /// first-row latency (process rows as they arrive rather than waiting
    /// for the whole query to complete).
    ///
    /// This is the read-only, pull-only path: `execute_streaming` rejects
    /// mutations (INSERT/DELETE/SET), schema/session commands, EXPLAIN,
    /// PROFILE, and queries whose planner emits a push-based pipeline. Run
    /// those via [`execute`](Self::execute) instead.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.5.40. It may change or be removed in any release, with a
    /// CHANGELOG entry: see <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// Returns an error if parsing or planning fails, if the query is a
    /// kind that cannot be streamed, or if permission checks fail.
    #[cfg(feature = "gql")]
    pub fn execute_streaming(
        &self,
        query: &str,
    ) -> Result<crate::query::executor::stream::ResultStream<'_>> {
        use crate::query::executor::stream::{ResultStream, StreamGuard};

        let inner = self.inner()?;
        let plan = inner.build_streaming_plan(query)?;
        let guard = StreamGuard::new(&inner.active_streams);
        let mut stream = ResultStream::new(plan, &inner.slots, guard)?;
        stream.operator.turn = inner.in_transaction().then(|| Arc::clone(&self.turn));
        Ok(stream)
    }

    /// [`execute_streaming`](Self::execute_streaming) as a stream that owns
    /// what it reads, as [`GrafeoDB::execute_streaming`](crate::GrafeoDB::execute_streaming)
    /// gives: for a caller that keeps the stream past this borrow of the
    /// session (a binding's stream handle). The session's permissions, its
    /// external access included, apply as they do to `execute`, and its
    /// transaction cannot commit or roll back while the stream is open.
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.2. It may change or be removed in any release, with a
    /// CHANGELOG entry: see <https://grafeo.dev/stability/>.
    ///
    /// # Errors
    ///
    /// As [`execute_streaming`](Self::execute_streaming).
    #[cfg(feature = "gql")]
    pub fn execute_streaming_owned(
        &self,
        query: &str,
    ) -> Result<crate::query::executor::stream::OwnedResultStream> {
        let inner = self.inner()?;
        let mut stream = inner.execute_streaming_owned(query)?;
        stream.operator.turn = inner.in_transaction().then(|| Arc::clone(&self.turn));
        Ok(stream)
    }

    /// Executes a GQL query with visibility at the specified epoch.
    ///
    /// This enables time-travel queries: the query sees the database
    /// as it existed at the given epoch. An epoch after the current one reads
    /// at the current one.
    ///
    /// # Errors
    ///
    /// Returns an error if parsing or execution fails.
    #[cfg(feature = "gql")]
    pub fn execute_at_epoch(&self, query: &str, epoch: EpochId) -> Result<QueryResult> {
        self.inner()?.execute_at_epoch(query, epoch)
    }

    /// Executes a GQL query at a specific epoch with optional parameters.
    ///
    /// Combines epoch-based time travel with parameterized queries.
    ///
    /// # Errors
    ///
    /// Returns an error if parsing or execution fails.
    #[cfg(feature = "gql")]
    pub fn execute_at_epoch_with_params(
        &self,
        query: &str,
        epoch: EpochId,
        params: Option<std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        self.inner()?
            .execute_at_epoch_with_params(query, epoch, params)
    }

    /// Executes a GQL query with parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    #[cfg(feature = "gql")]
    pub fn execute_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_with_params(query, params)
    }

    /// Executes a GQL query with parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if no query language is enabled.
    #[cfg(not(any(feature = "gql", feature = "cypher")))]
    pub fn execute_with_params(
        &self,
        _query: &str,
        _params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_with_params(_query, _params)
    }

    /// Executes a GQL query.
    ///
    /// # Errors
    ///
    /// Returns an error if no query language is enabled.
    #[cfg(not(any(feature = "gql", feature = "cypher")))]
    pub fn execute(&self, _query: &str) -> Result<QueryResult> {
        self.inner()?.execute(_query)
    }

    /// Executes a Cypher query.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    #[cfg(feature = "cypher")]
    pub fn execute_cypher(&self, query: &str) -> Result<QueryResult> {
        self.inner()?.execute_cypher(query)
    }

    /// Executes a Cypher query with parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    #[cfg(feature = "cypher")]
    pub fn execute_cypher_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_cypher_with_params(query, params)
    }

    /// Executes a Gremlin query.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    ///
    /// // Create some nodes first
    /// session.create_node(&["Person"]).unwrap();
    ///
    /// // Query using Gremlin
    /// let result = session.execute_gremlin("g.V().hasLabel('Person')")?;
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "gremlin")]
    pub fn execute_gremlin(&self, query: &str) -> Result<QueryResult> {
        self.inner()?.execute_gremlin(query)
    }

    /// Executes a Gremlin query with parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    #[cfg(feature = "gremlin")]
    pub fn execute_gremlin_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_gremlin_with_params(query, params)
    }

    /// Executes a GraphQL query against the LPG store.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    ///
    /// // Create some nodes first
    /// session.create_node(&["User"]).unwrap();
    ///
    /// // Query using GraphQL
    /// let result = session.execute_graphql("query { user { id name } }")?;
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "graphql")]
    pub fn execute_graphql(&self, query: &str) -> Result<QueryResult> {
        self.inner()?.execute_graphql(query)
    }

    /// Executes a GraphQL query with parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    #[cfg(feature = "graphql")]
    pub fn execute_graphql_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_graphql_with_params(query, params)
    }

    /// Executes a SQL/PGQ query (SQL:2023 GRAPH_TABLE).
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    ///
    /// let result = session.execute_sql(
    ///     "SELECT * FROM GRAPH_TABLE (
    ///         MATCH (n:Person)
    ///         COLUMNS (n.name AS name)
    ///     )"
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "sql-pgq")]
    pub fn execute_sql(&self, query: &str) -> Result<QueryResult> {
        self.inner()?.execute_sql(query)
    }

    /// Executes a SQL/PGQ query with parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails to parse or execute.
    #[cfg(feature = "sql-pgq")]
    pub fn execute_sql_with_params(
        &self,
        query: &str,
        params: std::collections::HashMap<String, Value>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_sql_with_params(query, params)
    }

    /// Executes a query in the specified language by name.
    ///
    /// Supported language names: `"gql"`, `"cypher"`, `"gremlin"`, `"graphql"`,
    /// `"graphql-rdf"`, `"sparql"`, `"sql"`. Each requires the corresponding feature flag.
    ///
    /// # Errors
    ///
    /// Returns an error if the language is unknown/disabled or the query fails.
    pub fn execute_language(
        &self,
        query: &str,
        language: &str,
        params: Option<std::collections::HashMap<String, Value>>,
    ) -> Result<QueryResult> {
        self.inner()?.execute_language(query, language, params)
    }

    /// The operators `query` would run, without running it (feature
    /// `testing-physical-shape`, for tests of plan shapes). It is planned where
    /// `EXPLAIN` plans it, so the shape leaves out:
    ///
    /// - a repeated call's own path: a statement the plan cache holds a recipe
    ///   for runs the operators of the recipe, which this does not show;
    /// - which operators run pushed: a GQL statement's sort, grouping,
    ///   distinct, skip and limit become a push pipeline after planning, which
    ///   `PROFILE` shows;
    /// - an index that waits for its first use: a plan that never runs does not
    ///   build it, and reads the scan instead.
    ///
    /// # Errors
    ///
    /// The errors of `EXPLAIN query`, and an error for a statement that is not
    /// planned: one with a parameter `params` gives no value, or one that runs
    /// without a plan.
    #[cfg(feature = "testing-physical-shape")]
    pub fn physical_shape(
        &self,
        query: &str,
        language: &str,
        params: Option<std::collections::HashMap<String, Value>>,
    ) -> Result<crate::query::physical_shape::PhysicalShape> {
        self.inner()?.physical_shape(query, language, params)
    }

    /// Begins a new transaction. After `close()` it does nothing; it returns a `Result` from 0.7.0.
    ///
    /// # Errors
    ///
    /// Returns an error if a transaction is already active.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let mut session = db.session();
    ///
    /// session.begin_transaction()?;
    /// session.execute("INSERT (:Person {name: 'Alix'})")?;
    /// session.execute("INSERT (:Person {name: 'Gus'})")?;
    /// session.commit()?; // Both inserts committed atomically
    /// # Ok(())
    /// # }
    /// ```
    /// Clears all cached query plans.
    ///
    /// The plan cache is shared across all sessions on the same database,
    /// so clearing from one session affects all sessions.
    pub fn clear_plan_cache(&self) {
        if let Ok(inner) = self.inner() {
            inner.clear_plan_cache();
        }
    }

    /// Begins a new transaction on this session.
    ///
    /// Uses the default isolation level (`SnapshotIsolation`).
    ///
    /// # Errors
    ///
    /// Returns an error if a transaction is already active.
    pub fn begin_transaction(&mut self) -> Result<()> {
        self.inner_mut()?.begin_transaction()
    }

    /// Begins a transaction with a specific isolation level.
    ///
    /// See [`begin_transaction`](Self::begin_transaction) for the default (`SnapshotIsolation`).
    ///
    /// # Errors
    ///
    /// Returns an error if a transaction is already active.
    pub fn begin_transaction_with_isolation(
        &mut self,
        isolation_level: crate::transaction::IsolationLevel,
    ) -> Result<()> {
        self.inner_mut()?
            .begin_transaction_with_isolation(isolation_level)
    }

    /// Commits the current transaction.
    ///
    /// Makes all changes since [`begin_transaction`](Self::begin_transaction) permanent.
    ///
    /// # Errors
    ///
    /// Returns an error if no transaction is active.
    pub fn commit(&mut self) -> Result<()> {
        self.inner_mut()?.commit()
    }

    /// Aborts the current transaction.
    ///
    /// Discards all changes since [`begin_transaction`](Self::begin_transaction).
    ///
    /// # Errors
    ///
    /// Returns an error if no transaction is active.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let mut session = db.session();
    ///
    /// session.begin_transaction()?;
    /// session.execute("INSERT (:Person {name: 'Alix'})")?;
    /// session.rollback()?; // Insert is discarded
    /// # Ok(())
    /// # }
    /// ```
    pub fn rollback(&mut self) -> Result<()> {
        self.inner_mut()?.rollback()
    }

    /// Creates a named savepoint within the current transaction.
    ///
    /// The savepoint records how far the transaction's changes reach, in
    /// every graph at once, so
    /// [`rollback_to_savepoint`](Self::rollback_to_savepoint) can undo the
    /// changes made after this point.
    ///
    /// # Errors
    ///
    /// Returns an error if no transaction is active.
    pub fn savepoint(&self, name: &str) -> Result<()> {
        self.inner()?.savepoint(name)
    }

    /// Rolls back to a named savepoint, undoing all writes made after it.
    ///
    /// The savepoint and any savepoints created after it are removed.
    ///
    /// # Errors
    ///
    /// Returns an error if no transaction is active or the savepoint does not exist.
    pub fn rollback_to_savepoint(&self, name: &str) -> Result<()> {
        self.inner()?.rollback_to_savepoint(name)
    }

    /// Releases (removes) a named savepoint without rolling back.
    ///
    /// # Errors
    ///
    /// Returns an error if no transaction is active or the savepoint does not exist.
    pub fn release_savepoint(&self, name: &str) -> Result<()> {
        self.inner()?.release_savepoint(name)
    }

    /// Refuses the statements that start or end a transaction (`START
    /// TRANSACTION`, `COMMIT` and `ROLLBACK`) from now on, with an invalid
    /// transaction state (GQLSTATUS 25000). For the session of a binding's transaction object, which
    /// commits or rolls back with its own call: a `COMMIT` run through it
    /// would end the transaction behind the object's back. Savepoints stay
    /// allowed. After `close()` it does nothing; it returns a `Result` from 0.7.0.
    pub fn refuse_transaction_statements(&mut self) {
        if let Ok(mut inner) = self.inner_mut() {
            inner.refuse_transaction_statements();
        }
    }

    /// Sets the query timeout of this session's queries, in place of the
    /// database's (`None`: no timeout). After `close()` it does nothing; it returns a `Result` from
    /// 0.7.0.
    #[cfg(query_language)]
    pub fn set_query_timeout(&mut self, timeout: Option<Duration>) {
        if let Ok(mut inner) = self.inner_mut() {
            inner.set_query_timeout(timeout);
        }
    }

    /// Returns whether a transaction is active. After `close()` it returns `false`; it returns a
    /// `Result` from 0.7.0.
    #[must_use]
    pub fn in_transaction(&self) -> bool {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.in_transaction())
    }

    /// Prepares the current transaction for a two-phase commit.
    ///
    /// Returns a [`PreparedCommit`](crate::transaction::PreparedCommit) that
    /// lets you inspect pending changes and attach metadata before finalizing.
    /// The mutable borrow prevents concurrent operations while the commit is
    /// pending.
    ///
    /// If the `PreparedCommit` is dropped without calling `commit()` or
    /// `abort()`, the transaction is automatically rolled back.
    ///
    /// # Errors
    ///
    /// Returns an error if no transaction is active.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use grafeo_engine::GrafeoDB;
    ///
    /// let db = GrafeoDB::new_in_memory();
    /// let mut session = db.session();
    ///
    /// session.begin_transaction()?;
    /// session.execute("INSERT (:Person {name: 'Alix'})")?;
    ///
    /// let mut prepared = session.prepare_commit()?;
    /// println!("Nodes written: {}", prepared.info().nodes_written);
    /// prepared.set_metadata("audit_user", "admin");
    /// prepared.commit()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn prepare_commit(&mut self) -> Result<crate::transaction::PreparedCommit<'_>> {
        crate::transaction::PreparedCommit::new(self)
    }

    /// Sets auto-commit mode, which no longer changes how writes run. After `close()` it does
    /// nothing; it returns a `Result` from 0.7.0.
    ///
    /// With no transaction open, every write statement and direct write
    /// runs as a transaction of its own in either mode (#536): it commits
    /// when it succeeds, and one that fails leaves nothing. Open a
    /// transaction with [`begin_transaction`](Self::begin_transaction) to
    /// make several writes commit together.
    #[deprecated(
        since = "0.6.0",
        note = "writes outside a transaction always commit on their own (#536); \
                use `begin_transaction` to group writes. Removed in 0.7.0"
    )]
    pub fn set_auto_commit(&mut self, auto_commit: bool) {
        if let Ok(mut inner) = self.inner_mut() {
            inner.set_auto_commit(auto_commit);
        }
    }

    /// Returns the auto-commit setting, which no longer changes how writes
    /// run (see [`set_auto_commit`](Self::set_auto_commit)). After `close()` it returns `false`; it
    /// returns a `Result` from 0.7.0.
    #[deprecated(
        since = "0.6.0",
        note = "writes outside a transaction always commit on their own (#536). \
                Removed in 0.7.0"
    )]
    #[must_use]
    pub fn auto_commit(&self) -> bool {
        self.inner()
            .map_or_else(|_| Default::default(), |inner| inner.auto_commit())
    }

    /// Whether `query`, in `language` (as [`execute_language`](Self::execute_language)
    /// names it), writes: whether a read-only database or transaction
    /// refuses it. It translates the statement as running it would, and runs
    /// nothing. A write in the plan, a call of a stored procedure whose body
    /// writes, schema DDL, `CREATE GRAPH`, `DROP GRAPH` and projections write;
    /// a query, `EXPLAIN` of anything, `SHOW` and the session and transaction
    /// commands do not. `PROFILE` runs its statement, so it writes when the
    /// statement does.
    ///
    /// The command line tool opens a database read-only for a statement that
    /// does not write.
    ///
    /// # Errors
    ///
    /// Fails when the statement does not parse or translate, as running it
    /// would, or when the build has no such language.
    ///
    /// # Example
    ///
    /// ```
    /// # use grafeo_engine::GrafeoDB;
    /// let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    /// assert!(!session.statement_writes("MATCH (n) RETURN n", "gql")?);
    /// assert!(session.statement_writes("INSERT (:Person {name: 'Alix'})", "gql")?);
    /// # Ok::<(), grafeo_common::utils::error::Error>(())
    /// ```
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.0.
    #[cfg(query_language)]
    pub fn statement_writes(&self, query: &str, language: &str) -> Result<bool> {
        self.inner()?.statement_writes(query, language)
    }

    /// Plans this session's queries with only the rules `rules` turns on, so
    /// that a test can compare the plans: a rule changes how a query runs,
    /// never what it answers. Not for tuning: every rule is on by default and
    /// this may change in any release. After `close()` it does nothing; it returns a `Result` from
    /// 0.7.0.
    #[doc(hidden)]
    #[cfg(query_language)]
    pub fn set_planner_rules(&mut self, rules: crate::query::optimizer::PlannerRules) {
        if let Ok(mut inner) = self.inner_mut() {
            inner.set_planner_rules(rules);
        }
    }

    /// Creates a node with the given labels and returns its ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the node violates the schema, for example a label
    /// a closed graph type does not allow or a `NOT NULL` property it lacks.
    pub fn create_node(&self, labels: &[&str]) -> Result<NodeId> {
        self.inner()?.create_node(labels)
    }

    /// Creates a node with labels and properties and returns its ID.
    ///
    /// # Errors
    ///
    /// Returns an error if the node violates the schema or a constraint, for
    /// example a `UNIQUE` value another node already has.
    pub fn create_node_with_props(
        &self,
        labels: &[&str],
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Result<NodeId> {
        // The caller's iterator runs before the slot's lock: one that calls the database
        // cannot deadlock against a close() waiting for it. A closed session pulls nothing.
        drop(self.inner()?);
        let properties: Vec<(PropertyKey, Value)> = properties
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect();
        self.inner()?.create_node_with_props(labels, properties)
    }

    /// Creates an edge between two existing nodes and returns its ID.
    ///
    /// # Errors
    ///
    /// Returns an error if an endpoint does not exist or the edge violates the
    /// schema (its type or its endpoints' labels).
    pub fn create_edge(&self, src: NodeId, dst: NodeId, edge_type: &str) -> Result<EdgeId> {
        self.inner()?.create_edge(src, dst, edge_type)
    }

    /// Creates an edge with properties between two existing nodes.
    ///
    /// # Errors
    ///
    /// Returns an error if an endpoint does not exist or the edge violates the
    /// schema.
    pub fn create_edge_with_props(
        &self,
        src: NodeId,
        dst: NodeId,
        edge_type: &str,
        properties: impl IntoIterator<Item = (impl Into<PropertyKey>, impl Into<Value>)>,
    ) -> Result<EdgeId> {
        // As `create_node_with_props`: the caller's iterator runs before the slot's lock.
        drop(self.inner()?);
        let properties: Vec<(PropertyKey, Value)> = properties
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect();
        self.inner()?
            .create_edge_with_props(src, dst, edge_type, properties)
    }

    /// Sets a property on a node.
    ///
    /// # Errors
    ///
    /// Returns an error if the node does not exist or the value violates a
    /// constraint of its labels (type, `NOT NULL`, `UNIQUE`, size limit,
    /// vector index size).
    pub fn set_node_property(&self, id: NodeId, key: &str, value: Value) -> Result<()> {
        self.inner()?.set_node_property(id, key, value)
    }

    /// Sets a property on an edge.
    ///
    /// # Errors
    ///
    /// Returns an error if the edge does not exist or the value violates its
    /// type.
    pub fn set_edge_property(&self, id: EdgeId, key: &str, value: Value) -> Result<()> {
        self.inner()?.set_edge_property(id, key, value)
    }

    /// Removes a property from a node. Returns whether the node had it.
    ///
    /// # Errors
    ///
    /// Returns an error if a constraint requires the property (`NOT NULL`,
    /// `NODE KEY`).
    pub fn remove_node_property(&self, id: NodeId, key: &str) -> Result<bool> {
        self.inner()?.remove_node_property(id, key)
    }

    /// Removes a property from an edge. Returns whether the edge had it.
    ///
    /// # Errors
    ///
    /// Returns an error if the edge's type requires the property.
    pub fn remove_edge_property(&self, id: EdgeId, key: &str) -> Result<bool> {
        self.inner()?.remove_edge_property(id, key)
    }

    /// Adds a label to a node. Returns `true` if the label was added, `false`
    /// if the node doesn't exist or already has it.
    ///
    /// # Errors
    ///
    /// Returns an error if the node violates a constraint of the new label.
    pub fn add_node_label(&self, id: NodeId, label: &str) -> Result<bool> {
        self.inner()?.add_node_label(id, label)
    }

    /// Removes a label from a node. Returns `true` if the label was removed,
    /// `false` if the node doesn't exist or doesn't have it.
    ///
    /// # Errors
    ///
    /// Returns an error if another transaction is writing the node.
    pub fn remove_node_label(&self, id: NodeId, label: &str) -> Result<bool> {
        self.inner()?.remove_node_label(id, label)
    }

    /// Deletes a node and returns whether it existed.
    ///
    /// A node that still has edges is not deleted: delete them first with
    /// [`delete_edge`](Self::delete_edge), or use `DETACH DELETE` in a query.
    ///
    /// # Errors
    ///
    /// Returns an error if the node still has edges.
    pub fn delete_node(&self, id: NodeId) -> Result<bool> {
        self.inner()?.delete_node(id)
    }

    /// Deletes a node with all its edges, as `DETACH DELETE` does, and
    /// returns whether the node existed: one change of the write, so the
    /// node and its edges commit, roll back and replay together. Change data
    /// capture reports a Delete event per edge, each naming the node in
    /// `deleted_with`, then the node's.
    ///
    /// # Errors
    ///
    /// Returns a write conflict with another transaction that writes the
    /// node or one of its edges, or creates an edge to it.
    pub fn detach_delete_node(&self, id: NodeId) -> Result<bool> {
        self.inner()?.detach_delete_node(id)
    }

    /// Deletes an edge and returns whether it existed.
    ///
    /// # Errors
    ///
    /// Returns an error if another transaction is writing the edge.
    pub fn delete_edge(&self, id: EdgeId) -> Result<bool> {
        self.inner()?.delete_edge(id)
    }

    /// Creates one node per vector, each with `label` and the vector as
    /// `property`, in one transaction. Returns the IDs in input order.
    ///
    /// # Errors
    ///
    /// Returns the first node's error (for example a vector of another size
    /// than the property's vector index); nothing of the batch is created then.
    pub fn batch_create_nodes(
        &self,
        label: &str,
        property: &str,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<NodeId>> {
        self.inner()?.batch_create_nodes(label, property, vectors)
    }

    /// Creates one node with `label` per property map, in one transaction.
    /// Returns the IDs in input order.
    ///
    /// # Errors
    ///
    /// Returns the first node's error (for example a `UNIQUE` value that
    /// another node, or an earlier node of the batch, already has); nothing of
    /// the batch is created then.
    pub fn batch_create_nodes_with_props(
        &self,
        label: &str,
        properties_list: Vec<std::collections::HashMap<PropertyKey, Value>>,
    ) -> Result<Vec<NodeId>> {
        self.inner()?
            .batch_create_nodes_with_props(label, properties_list)
    }

    /// Creates one node with all of `labels` per property map, in one
    /// transaction. Returns the IDs in input order.
    ///
    /// # Errors
    ///
    /// Returns the first node's error; nothing of the batch is created then.
    pub fn batch_create_nodes_with_labels(
        &self,
        labels: &[&str],
        properties_list: Vec<std::collections::HashMap<PropertyKey, Value>>,
    ) -> Result<Vec<NodeId>> {
        self.inner()?
            .batch_create_nodes_with_labels(labels, properties_list)
    }

    /// Creates the edges, each with its own endpoints, type and properties,
    /// in one transaction. Returns the IDs in input order.
    ///
    /// # Errors
    ///
    /// Returns the first edge's error (an endpoint that does not exist, or a
    /// schema violation); nothing of the batch is created then.
    pub fn batch_create_edges(&self, edges: Vec<direct::BatchEdge>) -> Result<Vec<EdgeId>> {
        self.inner()?.batch_create_edges(edges)
    }

    /// Loads the CSV file at `path` as nodes, as `spec` describes (see
    /// [`GrafeoDB::load_nodes_csv`](crate::GrafeoDB::load_nodes_csv)), in
    /// the session's open transaction, or in one of its own.
    ///
    /// # Errors
    ///
    /// As [`GrafeoDB::load_nodes_csv`](crate::GrafeoDB::load_nodes_csv).
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.1.
    pub fn load_nodes_csv(
        &self,
        path: impl AsRef<std::path::Path>,
        spec: &crate::loader::NodeLoad,
    ) -> Result<crate::loader::LoadReport> {
        self.inner()?.load_nodes_csv(path, spec)
    }

    /// Loads the CSV file at `path` as edges, as `spec` describes (see
    /// [`GrafeoDB::load_edges_csv`](crate::GrafeoDB::load_edges_csv)), in
    /// the session's open transaction, or in one of its own.
    ///
    /// # Errors
    ///
    /// As [`GrafeoDB::load_edges_csv`](crate::GrafeoDB::load_edges_csv).
    ///
    /// # Stability: Experimental
    ///
    /// New in 0.6.1.
    pub fn load_edges_csv(
        &self,
        path: impl AsRef<std::path::Path>,
        spec: &crate::loader::EdgeLoad,
    ) -> Result<crate::loader::LoadReport> {
        self.inner()?.load_edges_csv(path, spec)
    }

    /// Finds the nodes of the session's graph that have a property value.
    ///
    /// With a property index on `property` this is a lookup, otherwise a scan
    /// of the committed nodes. Returns the nodes the session sees: in a
    /// transaction, its own writes found through the index included.
    ///
    /// # Errors
    ///
    /// The error of a read the store cannot do.
    pub fn find_nodes_by_property(&self, property: &str, value: &Value) -> Result<Vec<NodeId>> {
        self.inner()?.find_nodes_by_property(property, value)
    }

    /// Creates an index on a node property of the session's graph. Commits
    /// are held off while it is built, as for `CREATE INDEX`.
    ///
    /// # Errors
    ///
    /// Returns the database-closed error after `close()`, and the incomplete-commit error after a
    /// commit that did not complete.
    pub fn create_property_index(&self, property: &str) -> Result<()> {
        self.inner()?.create_property_index(property)
    }

    /// Drops every index on a node property of the session's graph: the one on every label and
    /// each one on a label. Returns whether there was one.
    ///
    /// # Errors
    ///
    /// As [`create_property_index`](Self::create_property_index).
    pub fn drop_property_index(&self, property: &str) -> Result<bool> {
        self.inner()?.drop_property_index(property)
    }

    /// Returns whether a node property of the session's graph has an index. After `close()` it
    /// returns `false`; it returns a `Result` from 0.7.0.
    #[must_use]
    pub fn has_property_index(&self, property: &str) -> bool {
        self.inner().map_or_else(
            |_| Default::default(),
            |inner| inner.has_property_index(property),
        )
    }

    /// Gets a node by ID directly, bypassing query planning.
    ///
    /// This is the fastest way to retrieve a single node when you know its ID.
    /// Skips parsing, binding, optimization, and physical planning entirely.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(1) average case
    /// - No lock contention (uses DashMap internally)
    /// - ~20-30x faster than equivalent MATCH query
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use grafeo_engine::GrafeoDB;
    /// # let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    /// let node_id = session.create_node(&["Person"]).unwrap();
    ///
    /// // Direct lookup - O(1), no query planning
    /// let node = session.get_node(node_id).unwrap();
    /// assert!(node.is_some());
    /// ```
    ///
    /// # Errors
    ///
    /// The error of a read the store cannot do, or an epoch before retained
    /// history. A read that fails is never an absent node.
    pub fn get_node(&self, id: NodeId) -> Result<Option<Node>> {
        self.inner()?.get_node(id)
    }

    /// Gets a single property from a node by ID, bypassing query planning.
    ///
    /// More efficient than `get_node()` when you only need one property,
    /// as it avoids loading the full node with all properties.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(1) average case
    /// - No query planning overhead
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use grafeo_engine::GrafeoDB;
    /// # use grafeo_common::types::Value;
    /// # let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    /// let id = session.create_node_with_props(&["Person"], [("name", Value::from("Alix"))]).unwrap();
    ///
    /// // Direct property access - O(1)
    /// let name = session.get_node_property(id, "name").unwrap();
    /// assert_eq!(name, Some(Value::String("Alix".into())));
    /// ```
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_node_property(&self, id: NodeId, key: &str) -> Result<Option<Value>> {
        self.inner()?.get_node_property(id, key)
    }

    /// Gets an edge by ID directly, bypassing query planning.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(1) average case
    /// - No lock contention
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_edge(&self, id: EdgeId) -> Result<Option<Edge>> {
        self.inner()?.get_edge(id)
    }

    /// The edges of a node in `direction` as `(neighbor, edge)` pairs, as the
    /// session sees them (its open transaction's own changes included),
    /// without a query: only those of `edge_types` unless it is empty.
    /// `Direction::Both` lists a self-loop once; a node that does not exist
    /// has none. See [`GrafeoDB::get_node_edges`](crate::GrafeoDB::get_node_edges).
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_node_edges(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: &[&str],
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        self.inner()?.get_node_edges(node, direction, edge_types)
    }

    /// Gets outgoing neighbors of a node directly, bypassing query planning.
    ///
    /// Returns (neighbor_id, edge_id) pairs for all outgoing edges.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(degree) where degree is the number of outgoing edges
    /// - Uses adjacency index for direct access
    /// - ~10-20x faster than equivalent MATCH query
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use grafeo_engine::GrafeoDB;
    /// # let db = GrafeoDB::new_in_memory();
    /// let session = db.session();
    /// let alix = session.create_node(&["Person"]).unwrap();
    /// let gus = session.create_node(&["Person"]).unwrap();
    /// session.create_edge(alix, gus, "KNOWS").unwrap();
    ///
    /// // Direct neighbor lookup - O(degree)
    /// let neighbors = session.get_neighbors_outgoing(alix).unwrap();
    /// assert_eq!(neighbors.len(), 1);
    /// assert_eq!(neighbors[0].0, gus);
    /// ```
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_neighbors_outgoing(&self, node: NodeId) -> Result<Vec<(NodeId, EdgeId)>> {
        self.inner()?.get_neighbors_outgoing(node)
    }

    /// Gets incoming neighbors of a node directly, bypassing query planning.
    ///
    /// Returns (neighbor_id, edge_id) pairs for all incoming edges.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(degree) where degree is the number of incoming edges
    /// - Uses backward adjacency index for direct access
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_neighbors_incoming(&self, node: NodeId) -> Result<Vec<(NodeId, EdgeId)>> {
        self.inner()?.get_neighbors_incoming(node)
    }

    /// Gets outgoing neighbors filtered by edge type, bypassing query planning.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use grafeo_engine::GrafeoDB;
    /// # let db = GrafeoDB::new_in_memory();
    /// # let session = db.session();
    /// # let alix = session.create_node(&["Person"]).unwrap();
    /// let neighbors = session.get_neighbors_outgoing_by_type(alix, "KNOWS").unwrap();
    /// ```
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_neighbors_outgoing_by_type(
        &self,
        node: NodeId,
        edge_type: &str,
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        self.inner()?
            .get_neighbors_outgoing_by_type(node, edge_type)
    }

    /// Checks if a node exists, bypassing query planning.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(1)
    /// - Fastest existence check available
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn node_exists(&self, id: NodeId) -> Result<bool> {
        self.inner()?.node_exists(id)
    }

    /// Checks if an edge exists, bypassing query planning.
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn edge_exists(&self, id: EdgeId) -> Result<bool> {
        self.inner()?.edge_exists(id)
    }

    /// Gets the degree (number of edges) of a node.
    ///
    /// Returns (outgoing_degree, incoming_degree).
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_degree(&self, node: NodeId) -> Result<(usize, usize)> {
        self.inner()?.get_degree(node)
    }

    /// Batch lookup of multiple nodes by ID.
    ///
    /// More efficient than calling `get_node()` in a loop because it
    /// amortizes overhead.
    ///
    /// # Performance
    ///
    /// - Time complexity: O(n) where n is the number of IDs
    /// - Better cache utilization than individual lookups
    ///
    /// # Errors
    ///
    /// As [`get_node`](Self::get_node).
    pub fn get_nodes_batch(&self, ids: &[NodeId]) -> Result<Vec<Option<Node>>> {
        self.inner()?.get_nodes_batch(ids)
    }

    /// Returns the full change history for an entity (node or edge) of the
    /// session's current graph, up to the current epoch: a commit's events
    /// are recorded before it is complete, and returned once it is.
    ///
    /// # Errors
    ///
    /// Returns an authorization error if the session lacks read permission.
    #[cfg(feature = "cdc")]
    pub fn history(
        &self,
        entity_id: impl Into<crate::cdc::EntityId>,
    ) -> Result<Vec<crate::cdc::ChangeEvent>> {
        self.inner()?.history(entity_id)
    }

    /// Returns change events for an entity of the session's current graph
    /// since the given epoch, up to the current epoch.
    ///
    /// # Errors
    ///
    /// Returns an authorization error if the session lacks read permission.
    #[cfg(feature = "cdc")]
    pub fn history_since(
        &self,
        entity_id: impl Into<crate::cdc::EntityId>,
        since_epoch: EpochId,
    ) -> Result<Vec<crate::cdc::ChangeEvent>> {
        self.inner()?.history_since(entity_id, since_epoch)
    }

    /// Returns all change events across all entities and graphs in an epoch
    /// range, up to the current epoch; each event names its graph.
    ///
    /// # Errors
    ///
    /// Returns an authorization error if the session lacks read permission.
    #[cfg(feature = "cdc")]
    pub fn changes_between(
        &self,
        start_epoch: EpochId,
        end_epoch: EpochId,
    ) -> Result<Vec<crate::cdc::ChangeEvent>> {
        self.inner()?.changes_between(start_epoch, end_epoch)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gql")]
    use super::parse_default_literal;
    use crate::database::GrafeoDB;
    use grafeo_common::types::ReadView;
    use grafeo_common::types::Value;
    use grafeo_core::graph::GraphStore as _;

    // -----------------------------------------------------------------------
    // parse_default_literal
    // -----------------------------------------------------------------------

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_null() {
        assert_eq!(parse_default_literal("null"), Value::Null);
        assert_eq!(parse_default_literal("NULL"), Value::Null);
        assert_eq!(parse_default_literal("Null"), Value::Null);
    }

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_bool() {
        assert_eq!(parse_default_literal("true"), Value::Bool(true));
        assert_eq!(parse_default_literal("TRUE"), Value::Bool(true));
        assert_eq!(parse_default_literal("false"), Value::Bool(false));
        assert_eq!(parse_default_literal("FALSE"), Value::Bool(false));
    }

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_string_single_quoted() {
        assert_eq!(
            parse_default_literal("'hello'"),
            Value::String("hello".into())
        );
    }

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_string_double_quoted() {
        assert_eq!(
            parse_default_literal("\"world\""),
            Value::String("world".into())
        );
    }

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_integer() {
        assert_eq!(parse_default_literal("42"), Value::Int64(42));
        assert_eq!(parse_default_literal("-7"), Value::Int64(-7));
        assert_eq!(parse_default_literal("0"), Value::Int64(0));
    }

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_float() {
        assert_eq!(parse_default_literal("9.81"), Value::Float64(9.81_f64));
        assert_eq!(parse_default_literal("-0.5"), Value::Float64(-0.5));
    }

    #[cfg(feature = "gql")]
    #[test]
    fn parse_default_literal_fallback_string() {
        // Not a recognized literal, not quoted, not a number
        assert_eq!(
            parse_default_literal("some_identifier"),
            Value::String("some_identifier".into())
        );
    }

    #[test]
    fn test_session_create_node() {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();

        let id = session.create_node(&["Person"]).unwrap();
        assert!(id.is_valid());
        assert_eq!(db.node_count().unwrap(), 1);
    }

    #[test]
    fn test_session_transaction() {
        let db = GrafeoDB::new_in_memory();
        let mut session = db.session();

        assert!(!session.in_transaction());

        session.begin_transaction().unwrap();
        assert!(session.in_transaction());

        session.commit().unwrap();
        assert!(!session.in_transaction());
    }

    #[test]
    fn test_session_transaction_context() {
        let db = GrafeoDB::new_in_memory();
        let mut session = db.session();

        // Without transaction - context should have current epoch and no transaction_id
        let (_epoch1, transaction_id1, _pin1) =
            session.inner().unwrap().get_transaction_context().unwrap();
        assert!(transaction_id1.is_none());

        // Start a transaction
        session.begin_transaction().unwrap();
        let (epoch2, transaction_id2, _pin2) =
            session.inner().unwrap().get_transaction_context().unwrap();
        assert!(transaction_id2.is_some());
        // Transaction should have a valid epoch
        let _ = epoch2; // Use the variable

        // Commit and verify
        session.commit().unwrap();
        let (epoch3, tx_id3, _pin3) = session.inner().unwrap().get_transaction_context().unwrap();
        assert!(tx_id3.is_none());
        // Epoch should have advanced after commit
        assert!(epoch3.as_u64() >= epoch2.as_u64());
    }

    /// A read statement outside a transaction pins the published epoch for
    /// its run (#412 decision Q6): commits published while it runs leave the
    /// read horizon at the read's epoch, and the horizon moves once the read
    /// returns, also when it fails.
    #[cfg(feature = "gql")]
    #[test]
    fn a_read_outside_a_transaction_holds_the_read_horizon_for_its_run() {
        use grafeo_common::utils::error::{Error, Result};

        let db = GrafeoDB::new_in_memory();
        let (session, other) = (db.session(), db.session());
        other.execute("INSERT (:Person {name: 'Alix'})").unwrap();
        let manager = &db.live().unwrap().transaction_manager;
        let pinned = manager.current_epoch();
        session
            .inner()
            .unwrap()
            .in_statement_transaction(false, || {
                other.execute("INSERT (:Person {name: 'Gus'})").unwrap();
                assert!(manager.current_epoch() > pinned, "the insert published");
                assert_eq!(manager.read_horizon(), pinned, "the running read");
                Ok(())
            })
            .unwrap();
        assert_eq!(manager.read_horizon(), manager.current_epoch());

        let failed: Result<()> = session
            .inner()
            .unwrap()
            .in_statement_transaction(false, || {
                other.execute("INSERT (:Person {name: 'Mia'})").unwrap();
                assert!(manager.read_horizon() < manager.current_epoch());
                Err(Error::Internal("the read fails".to_string()))
            });
        assert!(failed.is_err());
        assert_eq!(manager.read_horizon(), manager.current_epoch());
    }

    #[cfg(feature = "gql")]
    #[test]
    fn historical_statement_in_transaction_pins_until_return_error_or_unwind() {
        use grafeo_common::utils::error::{Error, Result};
        use std::panic::{AssertUnwindSafe, catch_unwind};

        for outcome in 0..3 {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            let earlier = db.current_epoch();
            let bootstrap = db.as_of(earlier).unwrap();
            db.execute("INSERT (:Person {name: 'Gus'})").unwrap();
            let snapshot = db.current_epoch();
            let mut session = db.session();
            session.begin_transaction().unwrap();
            session.set_viewing_epoch(earlier);
            let manager = &db.live().unwrap().transaction_manager;

            let result = catch_unwind(AssertUnwindSafe(|| {
                session
                    .inner()
                    .unwrap()
                    .in_statement_transaction(false, || -> Result<()> {
                        drop(bootstrap);
                        db.execute("INSERT (:Person {name: 'Mia'})").unwrap();
                        db.gc();
                        assert_eq!(manager.read_horizon(), earlier, "the historical statement");
                        assert_eq!(manager.history_floor(), earlier);
                        match outcome {
                            0 => Ok(()),
                            1 => Err(Error::Internal("read failed".to_string())),
                            _ => panic!("historical statement unwinds"),
                        }
                    })
            }));
            match outcome {
                0 => result.unwrap().unwrap(),
                1 => assert!(
                    matches!(result.unwrap(), Err(Error::Internal(message)) if message == "read failed")
                ),
                _ => {
                    let panic = result.unwrap_err();
                    assert_eq!(
                        panic.downcast_ref::<&str>(),
                        Some(&"historical statement unwinds")
                    );
                }
            }
            assert!(session.in_transaction());
            assert_eq!(
                manager.read_horizon(),
                snapshot,
                "only the transaction remains"
            );
            session.clear_viewing_epoch();
            db.gc();
            assert_eq!(manager.history_floor(), snapshot);
            assert!(db.as_of(earlier).is_err());
            session.rollback().unwrap();
            assert_eq!(manager.read_horizon(), manager.current_epoch());
        }
    }

    #[cfg(feature = "gql")]
    #[test]
    fn historical_context_keeps_its_epoch_when_override_is_cleared() {
        let db = GrafeoDB::new_in_memory();
        let result = db
            .execute("INSERT (p:Person {age: 1}) RETURN id(p)")
            .unwrap();
        let Value::Int64(id) = result.rows()[0][0] else {
            panic!("expected a node ID");
        };
        let id = grafeo_common::types::NodeId::new(u64::try_from(id).unwrap());
        let earlier = db.current_epoch();
        let bootstrap = db.as_of(earlier).unwrap();
        db.execute("MATCH (p:Person) SET p.age = 2").unwrap();
        let snapshot = db.current_epoch();
        let mut session = db.session();
        session.begin_transaction().unwrap();
        session.set_viewing_epoch(earlier);
        {
            let (epoch, transaction, _pin) =
                session.inner().unwrap().get_transaction_context().unwrap();
            drop(bootstrap);
            session.clear_viewing_epoch();
            db.execute("MATCH (p:Person) SET p.age = 3").unwrap();
            db.gc();
            assert_eq!(
                db.live().unwrap().transaction_manager.history_floor(),
                earlier
            );
            assert_eq!(
                db.live()
                    .unwrap()
                    .lpg_store()
                    .unwrap()
                    .node_property(id, "age", ReadView::new(epoch, transaction))
                    .unwrap(),
                Some(Value::Int64(1))
            );
        }
        db.gc();
        assert_eq!(
            db.live().unwrap().transaction_manager.history_floor(),
            snapshot
        );
        session.rollback().unwrap();
    }

    /// A stream read outside a transaction holds the read horizon at its
    /// epoch for as long as it lives, a session's and the database's.
    #[cfg(feature = "gql")]
    #[test]
    fn a_stream_outside_a_transaction_holds_the_read_horizon_while_it_lives() {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
        let manager = &db.live().unwrap().transaction_manager;
        let pinned = manager.current_epoch();
        let session = db.session();
        let stream = session
            .execute_streaming("MATCH (p:Person) RETURN p.name")
            .unwrap();
        let owned = db
            .execute_streaming("MATCH (p:Person) RETURN p.name")
            .unwrap();
        db.execute("INSERT (:Person {name: 'Gus'})").unwrap();
        assert_eq!(manager.read_horizon(), pinned);
        assert_eq!(
            stream.collect().unwrap().rows.len(),
            1,
            "the stream reads at its epoch"
        );
        assert_eq!(manager.read_horizon(), pinned, "the owned stream");
        drop(owned);
        assert_eq!(manager.read_horizon(), manager.current_epoch());
    }

    #[test]
    fn test_session_rollback() {
        let db = GrafeoDB::new_in_memory();
        let mut session = db.session();

        session.begin_transaction().unwrap();
        session.rollback().unwrap();
        assert!(!session.in_transaction());
    }

    #[test]
    fn test_session_create_node_in_transaction() {
        // Test that session.create_node() is transaction-aware
        let db = GrafeoDB::new_in_memory();

        // Create a node outside of any transaction
        let node_before = db.create_node(&["Person"]).unwrap();
        assert!(node_before.is_valid());
        assert_eq!(
            db.node_count().unwrap(),
            1,
            "Should have 1 node before transaction"
        );

        // Start a transaction and create a node through the session
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let transaction_id = session.inner().unwrap().current_transaction.lock().unwrap();

        // Create a node through session.create_node() - should be versioned with tx
        let node_in_tx = session.create_node(&["Person"]).unwrap();
        assert!(node_in_tx.is_valid());

        // Uncommitted nodes use EpochId::PENDING, so they are invisible to
        // non-versioned lookups. Verify the node is visible only to its own tx.
        assert_eq!(
            db.node_count().unwrap(),
            1,
            "PENDING nodes should be invisible to non-versioned node_count()"
        );
        let epoch = db.live().unwrap().lpg_store().unwrap().current_epoch();
        assert!(
            db.live()
                .unwrap()
                .lpg_store()
                .unwrap()
                .node(node_in_tx, ReadView::transaction(transaction_id, epoch))
                .unwrap()
                .is_some(),
            "Transaction node should be visible to its own transaction"
        );

        // Rollback the transaction
        session.rollback().unwrap();

        // The node created via session.create_node() should be discarded
        let count_after = db.node_count().unwrap();
        assert_eq!(
            count_after, 1,
            "Rollback should discard node created via session.create_node().unwrap(), but got {count_after}"
        );
    }

    #[test]
    fn test_session_create_node_with_props_in_transaction() {
        use grafeo_common::types::Value;

        // Test that session.create_node_with_props() is transaction-aware
        let db = GrafeoDB::new_in_memory();

        // Create a node outside of any transaction
        db.create_node(&["Person"]).unwrap();
        assert_eq!(
            db.node_count().unwrap(),
            1,
            "Should have 1 node before transaction"
        );

        // Start a transaction and create a node with properties
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let transaction_id = session.inner().unwrap().current_transaction.lock().unwrap();

        let node_in_tx = session
            .create_node_with_props(&["Person"], [("name", Value::String("Alix".into()))])
            .unwrap();
        assert!(node_in_tx.is_valid());

        // Uncommitted nodes use EpochId::PENDING, so they are invisible to
        // non-versioned lookups. Verify the node is visible only to its own tx.
        assert_eq!(
            db.node_count().unwrap(),
            1,
            "PENDING nodes should be invisible to non-versioned node_count()"
        );
        let epoch = db.live().unwrap().lpg_store().unwrap().current_epoch();
        assert!(
            db.live()
                .unwrap()
                .lpg_store()
                .unwrap()
                .node(node_in_tx, ReadView::transaction(transaction_id, epoch))
                .unwrap()
                .is_some(),
            "Transaction node should be visible to its own transaction"
        );

        // Rollback the transaction
        session.rollback().unwrap();

        // The node should be discarded
        let count_after = db.node_count().unwrap();
        assert_eq!(
            count_after, 1,
            "Rollback should discard node created via session.create_node_with_props()"
        );
    }

    #[cfg(feature = "gql")]
    mod gql_tests {
        use super::*;

        /// A statement's spill directory took its id from the commit counter,
        /// which also paces garbage collection (#565): every query, reads
        /// included, counted as a commit.
        #[cfg(feature = "spill")]
        #[test]
        fn queries_do_not_count_as_commits() {
            use std::sync::atomic::Ordering;

            let dir = tempfile::tempdir().unwrap();
            let config =
                crate::config::Config::in_memory().with_spill_path(dir.path().join("spill"));
            let db = GrafeoDB::with_config(config).unwrap();
            let session = db.session();
            let before = session
                .inner()
                .unwrap()
                .commit_counter
                .load(Ordering::Relaxed);
            for _ in 0..5 {
                session.execute("MATCH (n) RETURN count(n) AS c").unwrap();
            }
            assert_eq!(
                session
                    .inner()
                    .unwrap()
                    .commit_counter
                    .load(Ordering::Relaxed),
                before
            );
            assert!(!dir.path().join("spill").exists());
        }

        #[test]
        fn test_gql_query_execution() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create some test data
            session.create_node(&["Person"]).unwrap();
            session.create_node(&["Person"]).unwrap();
            session.create_node(&["Animal"]).unwrap();

            // Execute a GQL query
            let result = session.execute("MATCH (n:Person) RETURN n").unwrap();

            // Should return 2 Person nodes
            assert_eq!(result.row_count(), 2);
            assert_eq!(result.column_count(), 1);
            assert_eq!(result.columns[0], "n");
        }

        #[test]
        fn test_gql_empty_result() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // No data in database
            let result = session.execute("MATCH (n:Person) RETURN n").unwrap();

            assert_eq!(result.row_count(), 0);
        }

        #[test]
        fn test_gql_parse_error() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Invalid GQL syntax
            let result = session.execute("MATCH (n RETURN n");

            assert!(result.is_err());
        }

        #[test]
        fn test_gql_relationship_traversal() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create a graph: Alix -> Gus, Alix -> Vincent
            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let vincent = session.create_node(&["Person"]).unwrap();

            session.create_edge(alix, gus, "KNOWS").unwrap();
            session.create_edge(alix, vincent, "KNOWS").unwrap();

            // Execute a path query: MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b
            let result = session
                .execute("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b")
                .unwrap();

            // Should return 2 rows (Alix->Gus, Alix->Vincent)
            assert_eq!(result.row_count(), 2);
            assert_eq!(result.column_count(), 2);
            assert_eq!(result.columns[0], "a");
            assert_eq!(result.columns[1], "b");
        }

        #[test]
        fn test_gql_relationship_with_type_filter() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create a graph: Alix -KNOWS-> Gus, Alix -WORKS_WITH-> Vincent
            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let vincent = session.create_node(&["Person"]).unwrap();

            session.create_edge(alix, gus, "KNOWS").unwrap();
            session.create_edge(alix, vincent, "WORKS_WITH").unwrap();

            // Query only KNOWS relationships
            let result = session
                .execute("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b")
                .unwrap();

            // Should return only 1 row (Alix->Gus)
            assert_eq!(result.row_count(), 1);
        }

        #[test]
        fn test_gql_semantic_error_undefined_variable() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Reference undefined variable 'x' in RETURN
            let result = session.execute("MATCH (n:Person) RETURN x");

            // Should fail with semantic error
            assert!(result.is_err());
            let Err(err) = result else {
                panic!("Expected error")
            };
            assert!(
                err.to_string().contains("Undefined variable"),
                "Expected undefined variable error, got: {}",
                err
            );
        }

        #[test]
        fn test_gql_where_clause_property_filter() {
            use grafeo_common::types::Value;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create people with ages
            session
                .create_node_with_props(&["Person"], [("age", Value::Int64(25))])
                .unwrap();
            session
                .create_node_with_props(&["Person"], [("age", Value::Int64(35))])
                .unwrap();
            session
                .create_node_with_props(&["Person"], [("age", Value::Int64(45))])
                .unwrap();

            // Query with WHERE clause: age > 30
            let result = session
                .execute("MATCH (n:Person) WHERE n.age > 30 RETURN n")
                .unwrap();

            // Should return 2 people (ages 35 and 45)
            assert_eq!(result.row_count(), 2);
        }

        #[test]
        fn test_gql_where_clause_equality() {
            use grafeo_common::types::Value;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create people with names
            session
                .create_node_with_props(&["Person"], [("name", Value::String("Alix".into()))])
                .unwrap();
            session
                .create_node_with_props(&["Person"], [("name", Value::String("Gus".into()))])
                .unwrap();
            session
                .create_node_with_props(&["Person"], [("name", Value::String("Alix".into()))])
                .unwrap();

            // Query with WHERE clause: name = "Alix"
            let result = session
                .execute("MATCH (n:Person) WHERE n.name = \"Alix\" RETURN n")
                .unwrap();

            // Should return 2 people named Alix
            assert_eq!(result.row_count(), 2);
        }

        #[test]
        fn test_gql_return_property_access() {
            use grafeo_common::types::Value;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create people with names and ages
            session
                .create_node_with_props(
                    &["Person"],
                    [
                        ("name", Value::String("Alix".into())),
                        ("age", Value::Int64(30)),
                    ],
                )
                .unwrap();
            session
                .create_node_with_props(
                    &["Person"],
                    [
                        ("name", Value::String("Gus".into())),
                        ("age", Value::Int64(25)),
                    ],
                )
                .unwrap();

            // Query returning properties
            let result = session
                .execute("MATCH (n:Person) RETURN n.name, n.age")
                .unwrap();

            // Should return 2 rows with name and age columns
            assert_eq!(result.row_count(), 2);
            assert_eq!(result.column_count(), 2);
            assert_eq!(result.columns[0], "n.name");
            assert_eq!(result.columns[1], "n.age");

            // Check that we get actual values
            let names: Vec<&Value> = result.rows.iter().map(|r| &r[0]).collect();
            assert!(names.contains(&&Value::String("Alix".into())));
            assert!(names.contains(&&Value::String("Gus".into())));
        }

        #[test]
        fn test_gql_return_mixed_expressions() {
            use grafeo_common::types::Value;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create a person
            session
                .create_node_with_props(&["Person"], [("name", Value::String("Alix".into()))])
                .unwrap();

            // Query returning both node and property
            let result = session
                .execute("MATCH (n:Person) RETURN n, n.name")
                .unwrap();

            assert_eq!(result.row_count(), 1);
            assert_eq!(result.column_count(), 2);
            assert_eq!(result.columns[0], "n");
            assert_eq!(result.columns[1], "n.name");

            // Second column should be the name
            assert_eq!(result.rows[0][1], Value::String("Alix".into()));
        }

        /// Sets the snapshot retention limit of `db`'s transaction manager (Config's setting
        /// comes with a later patch).
        fn retention_limit(db: &GrafeoDB, bytes: u64) {
            db.session()
                .inner()
                .unwrap()
                .transaction_manager
                .set_snapshot_retention_limit(bytes);
        }

        /// Replaces Alix's 64 KiB `bio` `times` times, each in a commit of its own.
        fn rewrite_bio(db: &GrafeoDB, times: usize) {
            for round in 0..times {
                let bio = Value::from(format!("{round}{}", "Vincent ".repeat(8 * 1024)).as_str());
                db.execute_with_params(
                    "MATCH (p:Person {name: 'Alix'}) SET p.bio = $bio",
                    std::collections::HashMap::from([("bio".to_string(), bio)]),
                )
                .unwrap();
            }
        }

        fn assert_expired<T: std::fmt::Debug>(
            result: grafeo_common::utils::error::Result<T>,
            what: &str,
        ) {
            match result {
                Err(error) => assert_eq!(
                    error.error_code().as_str(),
                    "GRAFEO-T012",
                    "{what}: {error}"
                ),
                Ok(value) => panic!("{what}: answered {value:?}"),
            }
        }

        /// An open transaction whose snapshot the commits since it began replaced 1 MiB past:
        /// its next statement, an `EXPLAIN` of one and a direct read fail with `GRAFEO-T012`
        /// (rows 1, 5, 6); under the limit it reads its own state (row 2).
        #[test]
        fn an_expired_transaction_fails_its_statements_explain_and_direct_reads() {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Alix', bio: 'Amsterdam'})")
                .unwrap();
            retention_limit(&db, 1 << 20);
            let mut reader = db.session();
            reader.begin_transaction().unwrap();
            let alix = reader
                .execute("MATCH (p:Person {name: 'Alix'}) RETURN id(p) AS id")
                .unwrap()
                .rows()[0][0]
                .as_int64()
                .unwrap();
            rewrite_bio(&db, 10);
            let bio = reader
                .execute("MATCH (p:Person {name: 'Alix'}) RETURN p.bio AS bio")
                .unwrap();
            assert_eq!(
                bio.rows()[0][0],
                Value::from("Amsterdam"),
                "under the limit"
            );
            rewrite_bio(&db, 10);
            assert_expired(
                reader.execute("MATCH (p:Person {name: 'Alix'}) RETURN p.bio AS bio"),
                "a statement",
            );
            assert_expired(
                reader.execute("EXPLAIN MATCH (p:Person) RETURN p.bio"),
                "an EXPLAIN",
            );
            assert_expired(
                reader.get_node(grafeo_common::types::NodeId::new(
                    u64::try_from(alix).unwrap(),
                )),
                "a direct read",
            );
            assert_expired(reader.commit(), "the commit");
        }

        /// A stream opened in the transaction before the expiry reads its snapshot to the end;
        /// once it is dropped, the next statement fails (row 10).
        #[test]
        fn a_stream_opened_before_the_expiry_reads_its_snapshot() {
            let db = GrafeoDB::new_in_memory();
            db.execute("UNWIND range(1, 3) AS i INSERT (:Person {name: 'Alix', n: i})")
                .unwrap();
            retention_limit(&db, 1 << 20);
            let mut reader = db.session();
            reader.begin_transaction().unwrap();
            let mut stream = reader
                .execute_streaming("MATCH (p:Person) RETURN p.n AS n")
                .unwrap();
            let manager = std::sync::Arc::clone(&reader.inner().unwrap().transaction_manager);
            let held = manager.read_horizon();
            rewrite_bio(&db, 20);
            assert_eq!(
                manager.read_horizon(),
                held,
                "the open stream holds the expired snapshot"
            );
            let mut rows = 0;
            while let Some(chunk) = stream.next_chunk().unwrap() {
                rows += chunk.len();
            }
            assert_eq!(rows, 3, "the stream read its snapshot");
            drop(stream);
            assert_eq!(
                manager.read_horizon(),
                manager.current_epoch(),
                "released when the stream drops"
            );
            assert_expired(
                reader.execute("MATCH (p:Person) RETURN count(p) AS n"),
                "after the stream",
            );
            reader.rollback().unwrap();
        }

        /// A history window keeps the labeled property graph's versions anyway: a reader inside
        /// it does not expire on what they replaced (row 16).
        #[test]
        fn a_reader_inside_the_history_window_keeps_its_snapshot() {
            let db = GrafeoDB::with_config(
                crate::config::Config::in_memory()
                    .with_history_retention(crate::config::HistoryRetention::Forever),
            )
            .unwrap();
            db.execute("INSERT (:Person {name: 'Alix', bio: 'Amsterdam'})")
                .unwrap();
            retention_limit(&db, 1 << 20);
            let mut reader = db.session();
            reader.begin_transaction().unwrap();
            rewrite_bio(&db, 20);
            let bio = reader
                .execute("MATCH (p:Person {name: 'Alix'}) RETURN p.bio AS bio")
                .unwrap();
            assert_eq!(bio.rows()[0][0], Value::from("Amsterdam"));
            reader.rollback().unwrap();
        }

        /// A statement outside an explicit transaction never expires (row 20): a write of
        /// several statements running in a transaction of its own commits, while another
        /// session's commits replace past the limit meanwhile.
        #[test]
        fn a_statement_outside_a_transaction_never_expires() {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Alix', bio: 'Amsterdam'})")
                .unwrap();
            retention_limit(&db, 1 << 20);
            let session = db.session();
            {
                let inner = session.inner().unwrap();
                inner
                    .as_one_write(|| {
                        rewrite_bio(&db, 20);
                        inner.execute("INSERT (:Person {name: 'Gus'})")
                    })
                    .expect("a statement's own transaction commits");
            }
            let gus = db
                .execute("MATCH (p:Person {name: 'Gus'}) RETURN count(p) AS n")
                .unwrap();
            assert_eq!(gus.rows()[0][0], Value::Int64(1));
        }

        /// A reader that cannot expire (a held `db.snapshot()`) past the limit: the commit that
        /// crosses it carries exactly one notice (`01Y02`) naming the bytes, and a later commit
        /// at the same oldest epoch none (once per epoch).
        #[test]
        fn a_held_snapshot_past_the_limit_is_noticed_once_on_the_crossing_statement() {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Alix', bio: 'Amsterdam'})")
                .unwrap();
            retention_limit(&db, 1 << 20);
            let snapshot = db.snapshot().unwrap();
            let mut notices = Vec::new();
            for round in 0..20 {
                let bio = Value::from(format!("{round}{}", "Vincent ".repeat(8 * 1024)).as_str());
                let result = db
                    .execute_with_params(
                        "MATCH (p:Person {name: 'Alix'}) SET p.bio = $bio",
                        std::collections::HashMap::from([("bio".to_string(), bio)]),
                    )
                    .unwrap();
                for warning in &result.warnings {
                    notices.push((
                        round,
                        warning.code.as_str().to_string(),
                        warning.message.clone(),
                    ));
                }
            }
            assert_eq!(notices.len(), 1, "{notices:?}");
            let (_, code, message) = &notices[0];
            assert_eq!(code, "01Y02");
            assert!(
                message.contains("bytes") && message.contains("drop it when done"),
                "{message}"
            );
            drop(snapshot);
        }

        /// After its first `GRAFEO-T012` the transaction is rolled back (row 9): every call
        /// fails with the error (a read, a write, a savepoint, a `BEGIN`) until `ROLLBACK`, and
        /// the session is in the transaction meanwhile. A writer of the key it claimed goes on
        /// at once at the expiry; a writer of an entity it wrote fails until its next call, then
        /// goes on, and a reopen holds that writer's value.
        #[cfg(feature = "grafeo-file")]
        #[test]
        fn an_expired_transaction_is_rolled_back_at_its_first_error() {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("expired.grafeo");
            let paris = "MATCH (p:Person {name: 'Vincent'}) SET p.city = 'Paris'";
            {
                let db = GrafeoDB::open(&path).unwrap();
                db.execute("CREATE CONSTRAINT person_name FOR (p:Person) ON (p.name) UNIQUE")
                    .unwrap();
                db.execute(
                    "INSERT (:Person {name: 'Alix', bio: 'Amsterdam'}), (:Person {name: 'Vincent'})",
                )
                .unwrap();
                retention_limit(&db, 1 << 20);
                let mut expired = db.session();
                expired.begin_transaction().unwrap();
                expired.execute("INSERT (:Person {name: 'Gus'})").unwrap();
                expired
                    .execute("MATCH (p:Person {name: 'Vincent'}) SET p.city = 'Rome'")
                    .unwrap();
                rewrite_bio(&db, 20);
                db.execute("INSERT (:Person {name: 'Gus', city: 'Berlin'})")
                    .expect("the expired transaction's key claim does not count");
                let conflict = db
                    .execute(paris)
                    .expect_err("its write claim holds until its next call");
                assert_eq!(conflict.error_code().as_str(), "GRAFEO-T001", "{conflict}");
                assert_expired(
                    expired.execute("MATCH (p:Person) RETURN count(p) AS n"),
                    "its first statement",
                );
                db.execute(paris).expect("rolled back: the entity is free");
                assert_expired(expired.execute("INSERT (:Person {name: 'Mia'})"), "a write");
                assert_expired(expired.savepoint("again"), "a savepoint");
                assert_expired(expired.begin_transaction(), "a BEGIN");
                assert!(
                    expired.in_transaction(),
                    "in the failed transaction until ROLLBACK"
                );
                expired.rollback().expect("ROLLBACK ends it");
                assert!(!expired.in_transaction());
                let people = expired
                    .execute("MATCH (p:Person) RETURN count(p) AS n")
                    .unwrap();
                assert_eq!(
                    people.rows()[0][0],
                    Value::Int64(3),
                    "Alix, Vincent, Berlin's Gus"
                );
            }
            let db = GrafeoDB::open(&path).unwrap();
            let city = |name: &str| {
                db.execute_with_params(
                    "MATCH (p:Person {name: $name}) RETURN p.city AS city",
                    std::collections::HashMap::from([("name".to_string(), Value::from(name))]),
                )
                .unwrap()
                .rows()
                .iter()
                .map(|row| row[0].clone())
                .collect::<Vec<_>>()
            };
            assert_eq!(city("Vincent"), [Value::from("Paris")]);
            assert_eq!(city("Gus"), [Value::from("Berlin")]);
        }

        /// A transaction doomed by an older one's MERGE claim (`GRAFEO-T001`) is rolled back at
        /// its next call, a read too, and fails every call until `ROLLBACK` (Q6b). A writer of
        /// an entity it wrote fails until then, and goes on after; the older one commits.
        #[test]
        fn a_doomed_transaction_is_rolled_back_at_its_next_call() {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Vincent'})").unwrap();
            let mut older = db.session();
            older.begin_transaction().unwrap();
            let mut doomed = db.session();
            doomed.begin_transaction().unwrap();
            doomed.execute("MERGE (:Memory {key: 'ssi'})").unwrap();
            doomed
                .execute("MATCH (p:Person {name: 'Vincent'}) SET p.city = 'Rome'")
                .unwrap();
            older
                .execute("MERGE (:Memory {key: 'ssi'})")
                .expect("the older takes the claim and dooms the younger");
            let paris = "MATCH (p:Person {name: 'Vincent'}) SET p.city = 'Paris'";
            let conflict = db
                .execute(paris)
                .expect_err("its write claim holds until its next call");
            assert_eq!(conflict.error_code().as_str(), "GRAFEO-T001", "{conflict}");
            let read = doomed
                .execute("MATCH (m:Memory) RETURN count(m) AS n")
                .expect_err("a doomed transaction's read fails");
            assert_eq!(read.error_code().as_str(), "GRAFEO-T001", "{read}");
            assert!(read.to_string().contains("lost this claim"), "{read}");
            db.execute(paris).expect("rolled back: the entity is free");
            let again = doomed
                .execute("MATCH (m:Memory) RETURN count(m) AS n")
                .expect_err("every call fails until ROLLBACK");
            assert_eq!(again.error_code().as_str(), "GRAFEO-T001", "{again}");
            assert!(doomed.in_transaction());
            doomed.rollback().expect("ROLLBACK ends it");
            older.commit().unwrap();
            let memories = db
                .execute("MATCH (m:Memory {key: 'ssi'}) RETURN count(m) AS n")
                .unwrap();
            assert_eq!(memories.rows()[0][0], Value::Int64(1));
            let city = db
                .execute("MATCH (p:Person {name: 'Vincent'}) RETURN p.city AS city")
                .unwrap();
            assert_eq!(city.rows()[0][0], Value::from("Paris"));
        }

        /// A nested `ROLLBACK` of a transaction given up on ends the whole transaction, and a
        /// nested `COMMIT` fails with its error and leaves the session in it until `ROLLBACK`.
        #[test]
        fn a_nested_end_of_an_expired_transaction_ends_it() {
            for nested_commit in [false, true] {
                let db = GrafeoDB::new_in_memory();
                db.execute("INSERT (:Person {name: 'Alix', bio: 'Amsterdam'})")
                    .unwrap();
                retention_limit(&db, 1 << 20);
                let mut expired = db.session();
                expired.begin_transaction().unwrap();
                expired.begin_transaction().unwrap();
                expired.execute("INSERT (:Person {name: 'Gus'})").unwrap();
                rewrite_bio(&db, 20);
                if nested_commit {
                    assert_expired(expired.commit(), "the nested COMMIT");
                    assert!(expired.in_transaction());
                }
                expired.rollback().expect("ROLLBACK ends it");
                assert!(!expired.in_transaction(), "nested_commit: {nested_commit}");
                let gus = db
                    .execute("MATCH (p:Person {name: 'Gus'}) RETURN count(p) AS n")
                    .unwrap();
                assert_eq!(gus.rows()[0][0], Value::Int64(0));
            }
        }

        /// Sets Alix's `bio` to a fresh string of `bytes` bytes `times` times, as direct calls
        /// (`direct`) or as statements.
        fn replace_bio(
            db: &GrafeoDB,
            alix: grafeo_common::types::NodeId,
            direct: bool,
            times: usize,
            bytes: usize,
        ) {
            for round in 0..times {
                let bio = Value::from(format!("{round}{}", "Vincent ".repeat(bytes / 8)).as_str());
                if direct {
                    db.set_node_property(alix, "bio", bio).unwrap();
                } else {
                    db.execute_with_params(
                        "MATCH (p:Person {name: 'Alix'}) SET p.bio = $bio",
                        std::collections::HashMap::from([("bio".to_string(), bio)]),
                    )
                    .unwrap();
                }
            }
        }

        /// A direct call that commits at once counts what it replaces as a statement's commit
        /// does (H5): while a snapshot is held, the same writes give the same ledger total.
        #[test]
        fn direct_writes_count_what_they_replace_as_statements_do() {
            let totals: Vec<u64> = [true, false]
                .into_iter()
                .map(|direct| {
                    let db = GrafeoDB::new_in_memory();
                    let alix = db
                        .create_node_with_props(&["Person"], [("name", Value::from("Alix"))])
                        .unwrap();
                    let snapshot = db.snapshot().unwrap();
                    replace_bio(&db, alix, direct, 5, 8 * 1024);
                    drop(snapshot);
                    db.session()
                        .inner()
                        .unwrap()
                        .transaction_manager
                        .replaced_lpg()
                })
                .collect();
            assert!(
                totals[0] >= 4 * 8 * 1024,
                "four replaced values: {totals:?}"
            );
            assert_eq!(totals[0], totals[1], "direct, then statements");
        }

        /// Direct writes count toward a held snapshot's notice: sixteen replace "Amsterdam" and
        /// then 64 KiB fifteen times, under a 1 MiB limit, and the one statement that passes it
        /// carries `01Y02`, which its 64 KiB alone would not.
        #[test]
        fn direct_writes_count_toward_the_held_snapshot_notice() {
            let db = GrafeoDB::new_in_memory();
            let alix = db
                .create_node_with_props(&["Person"], [("name", Value::from("Alix"))])
                .unwrap();
            db.set_node_property(alix, "bio", Value::from("Amsterdam"))
                .unwrap();
            retention_limit(&db, 1 << 20);
            let snapshot = db.snapshot().unwrap();
            replace_bio(&db, alix, true, 16, 64 * 1024);
            let bio = Value::from(format!("last{}", "Vincent ".repeat(8 * 1024)).as_str());
            let result = db
                .execute_with_params(
                    "MATCH (p:Person {name: 'Alix'}) SET p.bio = $bio",
                    std::collections::HashMap::from([("bio".to_string(), bio)]),
                )
                .unwrap();
            let codes: Vec<&str> = result.warnings.iter().map(|w| w.code.as_str()).collect();
            assert_eq!(codes, ["01Y02"]);
            drop(snapshot);
        }

        /// The open transaction's claim log length (`None`: no log) and write-set size.
        fn claims_of(session: &crate::session::Session) -> (usize, usize) {
            let inner = session.inner().unwrap();
            let transaction = inner.current_transaction.lock().expect("a transaction");
            (
                inner
                    .transaction_manager
                    .claim_log_len(transaction)
                    .unwrap_or(0),
                inner
                    .transaction_manager
                    .get_write_set(transaction)
                    .unwrap()
                    .len(),
            )
        }

        /// A bulk update in one explicit transaction keeps no second copy of its claims: once a
        /// statement ends with no savepoint and no outer statement open, the log of what it
        /// claimed goes, and the write set alone holds the claims until the commit. (A new
        /// node claims nothing, so the items are written in an earlier transaction.)
        #[test]
        fn a_bulk_update_in_one_transaction_keeps_no_claim_log() {
            let db = GrafeoDB::new_in_memory();
            db.execute("UNWIND range(0, 199) AS i INSERT (:Item {id: i})")
                .unwrap();
            let mut session = db.session();
            session.begin_transaction().unwrap();
            for item in 0..200 {
                session
                    .execute(&format!("MATCH (i:Item {{id: {item}}}) SET i.seen = true"))
                    .unwrap();
                let (log, written) = claims_of(&session);
                assert_eq!(log, 0, "after statement {item}: the log is gone");
                assert!(written > item, "the write set keeps the claims");
            }
            session.commit().unwrap();
            let seen = db
                .execute("MATCH (i:Item) WHERE i.seen RETURN count(i) AS n")
                .unwrap();
            assert_eq!(seen.rows()[0][0], Value::Int64(200));
        }

        /// A savepoint keeps the log of what was claimed after it: rolling back to it releases
        /// exactly those claims, and once no savepoint is left the log goes.
        #[test]
        fn a_savepoint_keeps_the_claims_it_can_undo() {
            let db = GrafeoDB::new_in_memory();
            db.execute(
                "INSERT (:Person {name: 'Alix'}), (:Person {name: 'Gus'}),                  (:Person {name: 'Mia'}), (:Person {name: 'Jules'})",
            )
            .unwrap();
            let set_city = |name: &str| {
                format!("MATCH (p:Person {{name: '{name}'}}) SET p.city = 'Amsterdam'")
            };
            let mut session = db.session();
            session.begin_transaction().unwrap();
            session.execute(&set_city("Alix")).unwrap();
            let (_, before) = claims_of(&session);
            session.savepoint("sp").unwrap();
            session.execute(&set_city("Gus")).unwrap();
            let (log, written) = claims_of(&session);
            assert!(log > 0, "the savepoint keeps the log");
            assert!(written > before);
            session.rollback_to_savepoint("sp").unwrap();
            assert_eq!(
                claims_of(&session).1,
                before,
                "only the claims after the savepoint are released"
            );
            session.execute(&set_city("Mia")).unwrap();
            assert_eq!(claims_of(&session).0, 0, "no savepoint left: the log goes");

            session.savepoint("second").unwrap();
            session.execute(&set_city("Jules")).unwrap();
            assert!(claims_of(&session).0 > 0);
            session.release_savepoint("second").unwrap();
            assert_eq!(claims_of(&session).0, 0, "released: the log goes");
            session.commit().unwrap();
            let names = db
                .execute("MATCH (p:Person) WHERE p.city IS NOT NULL RETURN p.name AS n ORDER BY n")
                .unwrap();
            assert_eq!(
                names
                    .rows()
                    .iter()
                    .map(|row| row[0].clone())
                    .collect::<Vec<_>>(),
                [
                    Value::from("Alix"),
                    Value::from("Jules"),
                    Value::from("Mia")
                ]
            );
        }

        /// A statement that fails after earlier ones went undoes only its own claims, with the
        /// log of the earlier ones gone.
        #[test]
        fn a_failed_statement_after_others_undoes_only_its_own_claims() {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Gus'})").unwrap();
            let mut session = db.session();
            session.begin_transaction().unwrap();
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            let (_, before) = claims_of(&session);
            assert!(
                session
                    .execute("MATCH (p:Person {name: 'Gus'}) SET p.city = 'Paris' RETURN 1 / 0")
                    .is_err()
            );
            assert_eq!(claims_of(&session), (0, before), "Gus's claim is released");
            session.commit().unwrap();
            let city = db
                .execute("MATCH (p:Person {name: 'Gus'}) RETURN p.city AS c")
                .unwrap();
            assert_eq!(city.rows()[0][0], Value::Null);
        }

        /// Inside a transaction, a write of several statements (`as_one_write`, as an upsert
        /// runs) that fails undoes all of them: the statements inside it keep their log for the
        /// outer one's undo.
        #[test]
        fn a_write_of_several_statements_undoes_them_all_inside_a_transaction() {
            let db = GrafeoDB::new_in_memory();
            db.execute("INSERT (:Person {name: 'Gus'}), (:Person {name: 'Vincent'})")
                .unwrap();
            let mut session = db.session();
            session.begin_transaction().unwrap();
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            let (_, before) = claims_of(&session);
            {
                let inner = session.inner().unwrap();
                let undone: grafeo_common::utils::error::Result<()> = inner.as_one_write(|| {
                    inner.execute("MATCH (p:Person {name: 'Gus'}) SET p.city = 'Rome'")?;
                    inner.execute("MATCH (p:Person {name: 'Vincent'}) SET p.city = 'Rome'")?;
                    Err(grafeo_common::utils::error::Error::Internal(
                        "undo both".into(),
                    ))
                });
                assert!(undone.is_err());
            }
            assert_eq!(claims_of(&session), (0, before), "both claims are released");
            session.commit().unwrap();
            let cities = db
                .execute("MATCH (p:Person) WHERE p.city IS NOT NULL RETURN count(p) AS n")
                .unwrap();
            assert_eq!(cities.rows()[0][0], Value::Int64(0));
        }
    }

    #[cfg(feature = "cypher")]
    mod cypher_tests {
        use super::*;

        #[test]
        fn test_cypher_query_execution() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create some test data
            session.create_node(&["Person"]).unwrap();
            session.create_node(&["Person"]).unwrap();
            session.create_node(&["Animal"]).unwrap();

            // Execute a Cypher query
            let result = session.execute_cypher("MATCH (n:Person) RETURN n").unwrap();

            // Should return 2 Person nodes
            assert_eq!(result.row_count(), 2);
            assert_eq!(result.column_count(), 1);
            assert_eq!(result.columns[0], "n");
        }

        #[test]
        fn test_cypher_empty_result() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // No data in database
            let result = session.execute_cypher("MATCH (n:Person) RETURN n").unwrap();

            assert_eq!(result.row_count(), 0);
        }

        #[test]
        fn test_cypher_parse_error() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Invalid Cypher syntax
            let result = session.execute_cypher("MATCH (n RETURN n");

            assert!(result.is_err());
        }
    }

    // ==================== Direct Lookup API Tests ====================

    mod direct_lookup_tests {
        use super::*;
        use grafeo_common::types::Value;

        #[test]
        fn test_get_node() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let id = session.create_node(&["Person"]).unwrap();
            let node = session.get_node(id).unwrap();

            assert!(node.is_some());
            let node = node.unwrap();
            assert_eq!(node.id, id);
        }

        #[test]
        fn test_get_node_not_found() {
            use grafeo_common::types::NodeId;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Try to get a non-existent node
            let node = session.get_node(NodeId::new(9999)).unwrap();
            assert!(node.is_none());
        }

        #[test]
        fn test_get_node_property() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let id = session
                .create_node_with_props(&["Person"], [("name", Value::String("Alix".into()))])
                .unwrap();

            let name = session.get_node_property(id, "name").unwrap();
            assert_eq!(name, Some(Value::String("Alix".into())));

            // Non-existent property
            let missing = session.get_node_property(id, "missing").unwrap();
            assert!(missing.is_none());
        }

        #[test]
        fn test_get_edge() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let edge_id = session.create_edge(alix, gus, "KNOWS").unwrap();

            let edge = session.get_edge(edge_id).unwrap();
            assert!(edge.is_some());
            let edge = edge.unwrap();
            assert_eq!(edge.id, edge_id);
            assert_eq!(edge.src, alix);
            assert_eq!(edge.dst, gus);
        }

        #[test]
        fn test_get_edge_not_found() {
            use grafeo_common::types::EdgeId;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let edge = session.get_edge(EdgeId::new(9999)).unwrap();
            assert!(edge.is_none());
        }

        #[test]
        fn test_get_neighbors_outgoing() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let harm = session.create_node(&["Person"]).unwrap();

            session.create_edge(alix, gus, "KNOWS").unwrap();
            session.create_edge(alix, harm, "KNOWS").unwrap();

            let neighbors = session.get_neighbors_outgoing(alix).unwrap();
            assert_eq!(neighbors.len(), 2);

            let neighbor_ids: Vec<_> = neighbors.iter().map(|(node_id, _)| *node_id).collect();
            assert!(neighbor_ids.contains(&gus));
            assert!(neighbor_ids.contains(&harm));
        }

        #[test]
        fn test_get_neighbors_incoming() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let harm = session.create_node(&["Person"]).unwrap();

            session.create_edge(gus, alix, "KNOWS").unwrap();
            session.create_edge(harm, alix, "KNOWS").unwrap();

            let neighbors = session.get_neighbors_incoming(alix).unwrap();
            assert_eq!(neighbors.len(), 2);

            let neighbor_ids: Vec<_> = neighbors.iter().map(|(node_id, _)| *node_id).collect();
            assert!(neighbor_ids.contains(&gus));
            assert!(neighbor_ids.contains(&harm));
        }

        #[test]
        fn test_get_neighbors_outgoing_by_type() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let company = session.create_node(&["Company"]).unwrap();

            session.create_edge(alix, gus, "KNOWS").unwrap();
            session.create_edge(alix, company, "WORKS_AT").unwrap();

            let knows_neighbors = session
                .get_neighbors_outgoing_by_type(alix, "KNOWS")
                .unwrap();
            assert_eq!(knows_neighbors.len(), 1);
            assert_eq!(knows_neighbors[0].0, gus);

            let works_neighbors = session
                .get_neighbors_outgoing_by_type(alix, "WORKS_AT")
                .unwrap();
            assert_eq!(works_neighbors.len(), 1);
            assert_eq!(works_neighbors[0].0, company);

            // No edges of this type
            let no_neighbors = session
                .get_neighbors_outgoing_by_type(alix, "LIKES")
                .unwrap();
            assert!(no_neighbors.is_empty(), "{no_neighbors:?}");
        }

        #[test]
        fn test_node_exists() {
            use grafeo_common::types::NodeId;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let id = session.create_node(&["Person"]).unwrap();

            assert!(session.node_exists(id).unwrap());
            assert!(!session.node_exists(NodeId::new(9999)).unwrap());
        }

        #[test]
        fn test_edge_exists() {
            use grafeo_common::types::EdgeId;

            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let edge_id = session.create_edge(alix, gus, "KNOWS").unwrap();

            assert!(session.edge_exists(edge_id).unwrap());
            assert!(!session.edge_exists(EdgeId::new(9999)).unwrap());
        }

        #[test]
        fn test_get_degree() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let harm = session.create_node(&["Person"]).unwrap();

            // Alix knows Gus and Harm (2 outgoing)
            session.create_edge(alix, gus, "KNOWS").unwrap();
            session.create_edge(alix, harm, "KNOWS").unwrap();
            // Gus knows Alix (1 incoming for Alix)
            session.create_edge(gus, alix, "KNOWS").unwrap();

            let (out_degree, in_degree) = session.get_degree(alix).unwrap();
            assert_eq!(out_degree, 2);
            assert_eq!(in_degree, 1);

            // Node with no edges
            let lonely = session.create_node(&["Person"]).unwrap();
            let (out, in_deg) = session.get_degree(lonely).unwrap();
            assert_eq!(out, 0);
            assert_eq!(in_deg, 0);
        }

        #[test]
        fn test_get_nodes_batch() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();
            let harm = session.create_node(&["Person"]).unwrap();

            let nodes = session.get_nodes_batch(&[alix, gus, harm]).unwrap();
            assert_eq!(nodes.len(), 3);
            assert!(nodes[0].is_some());
            assert!(nodes[1].is_some());
            assert!(nodes[2].is_some());

            // With non-existent node
            use grafeo_common::types::NodeId;
            let nodes_with_missing = session
                .get_nodes_batch(&[alix, NodeId::new(9999), harm])
                .unwrap();
            assert_eq!(nodes_with_missing.len(), 3);
            assert!(nodes_with_missing[0].is_some());
            assert!(nodes_with_missing[1].is_none()); // Missing node
            assert!(nodes_with_missing[2].is_some());
        }

        #[test]
        #[expect(deprecated, reason = "the deprecated setting is what this tests")]
        fn test_auto_commit_setting() {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();

            // Default is auto-commit enabled
            assert!(session.auto_commit());

            session.set_auto_commit(false);
            assert!(!session.auto_commit());

            session.set_auto_commit(true);
            assert!(session.auto_commit());
        }

        #[test]
        fn test_transaction_double_begin_nests() {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();

            session.begin_transaction().unwrap();
            // Second begin_transaction creates a nested transaction (auto-savepoint)
            let result = session.begin_transaction();
            assert!(result.is_ok());
            // Commit the inner (releases savepoint)
            session.commit().unwrap();
            // Commit the outer
            session.commit().unwrap();
        }

        #[test]
        fn test_commit_without_transaction_error() {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();

            let result = session.commit();
            assert!(result.is_err());
        }

        #[test]
        fn test_rollback_without_transaction_error() {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();

            let result = session.rollback();
            assert!(result.is_err());
        }

        #[test]
        fn test_create_edge_in_transaction() {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();

            // Create nodes outside transaction
            let alix = session.create_node(&["Person"]).unwrap();
            let gus = session.create_node(&["Person"]).unwrap();

            // Create edge in transaction
            session.begin_transaction().unwrap();
            let edge_id = session.create_edge(alix, gus, "KNOWS").unwrap();

            // Edge should be visible in the transaction
            assert!(session.edge_exists(edge_id).unwrap());

            // Commit
            session.commit().unwrap();

            // Edge should still be visible
            assert!(session.edge_exists(edge_id).unwrap());
        }

        #[test]
        fn test_neighbors_empty_node() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let lonely = session.create_node(&["Person"]).unwrap();

            assert!(
                session.get_neighbors_outgoing(lonely).unwrap().is_empty(),
                "expected empty"
            );
            assert!(
                session.get_neighbors_incoming(lonely).unwrap().is_empty(),
                "expected empty"
            );
            assert!(
                session
                    .get_neighbors_outgoing_by_type(lonely, "KNOWS")
                    .unwrap()
                    .is_empty(),
                "expected no neighbors"
            );
        }
    }

    #[test]
    fn test_auto_gc_triggers_on_commit_interval() {
        use crate::config::Config;

        let config = Config::in_memory().with_gc_interval(2);
        let db = GrafeoDB::with_config(config).unwrap();
        let mut session = db.session();

        // First commit: counter = 1, no GC (not a multiple of 2)
        session.begin_transaction().unwrap();
        session.create_node(&["A"]).unwrap();
        session.commit().unwrap();

        // Second commit: counter = 2, GC should trigger (multiple of 2)
        session.begin_transaction().unwrap();
        session.create_node(&["B"]).unwrap();
        session.commit().unwrap();

        // Verify the database is still functional after GC
        assert_eq!(db.node_count().unwrap(), 2);
    }

    #[cfg(query_language)]
    #[test]
    fn test_query_timeout_config_propagates_to_session() {
        use crate::config::Config;
        use std::time::Duration;

        let config = Config::in_memory().with_query_timeout(Duration::from_secs(5));
        let db = GrafeoDB::with_config(config).unwrap();
        let session = db.session();

        // Verify the session has a query deadline (timeout was set)
        assert!(session.inner().unwrap().query_deadline().is_some());
    }

    #[cfg(query_language)]
    #[test]
    fn test_default_query_timeout_returns_deadline() {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();

        // Default config has 30s timeout
        assert!(session.inner().unwrap().query_deadline().is_some());
    }

    #[cfg(query_language)]
    #[test]
    fn test_no_query_timeout_returns_no_deadline() {
        use crate::config::Config;

        let config = Config::in_memory().without_query_timeout();
        let db = GrafeoDB::with_config(config).unwrap();
        let session = db.session();

        assert!(session.inner().unwrap().query_deadline().is_none());
    }

    #[test]
    fn test_graph_model_accessor() {
        use crate::config::GraphModel;

        let db = GrafeoDB::new_in_memory();
        let session = db.session();

        assert_eq!(session.graph_model(), GraphModel::Lpg);
    }

    #[test]
    fn test_reject_oversized_property() {
        use crate::config::Config;

        let config = Config::in_memory().with_max_property_size(100);
        let db = GrafeoDB::with_config(config).unwrap();
        let session = db.session();

        let node = session.create_node(&["Test"]).unwrap();

        // Small property should succeed
        session
            .set_node_property(node, "small", Value::from("hello"))
            .unwrap();

        // Large property should be rejected
        let big = "x".repeat(200);
        let result = session.set_node_property(node, "big", Value::from(big.as_str()));
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("exceeds maximum size"),
            "Expected size error, got: {err}"
        );
    }

    #[test]
    fn test_no_property_size_limit() {
        use crate::config::Config;

        let config = Config::in_memory().without_max_property_size();
        let db = GrafeoDB::with_config(config).unwrap();
        let session = db.session();

        let node = session.create_node(&["Test"]).unwrap();

        // Even large properties should succeed with no limit
        let big = "x".repeat(10_000);
        session
            .set_node_property(node, "big", Value::from(big.as_str()))
            .unwrap();
    }

    #[cfg(feature = "gql")]
    #[test]
    fn test_external_store_session() {
        use std::sync::Arc;

        let config = crate::config::Config::in_memory();
        let store = Arc::new(grafeo_core::graph::rowgroup::RowGroupStore::new())
            as Arc<dyn grafeo_core::graph::GraphBackend>;
        let db = GrafeoDB::with_store(store, config).unwrap();

        let mut session = db.session();

        // Use an explicit transaction so that INSERT and MATCH share the same
        // transaction context. With PENDING epochs, uncommitted versions are
        // only visible to the owning transaction.
        session.begin_transaction().unwrap();
        session.execute("INSERT (:Test {name: 'hello'})").unwrap();

        // Verify we can query through it within the same transaction
        let result = session.execute("MATCH (n:Test) RETURN n.name").unwrap();
        assert_eq!(result.row_count(), 1);

        session.commit().unwrap();
    }

    // ==================== Session Command Tests ====================

    #[cfg(feature = "gql")]
    mod session_command_tests {
        use super::*;
        use grafeo_common::types::Value;

        #[test]
        fn test_use_graph_sets_current_graph() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Create the graph first, then USE it
            session.execute("CREATE GRAPH mydb").unwrap();
            session.execute("USE GRAPH mydb").unwrap();

            assert_eq!(session.current_graph(), Some("mydb".to_string()));
        }

        #[test]
        fn test_use_graph_nonexistent_errors() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let result = session.execute("USE GRAPH doesnotexist");
            assert!(result.is_err());
            let err = result.unwrap_err().to_string();
            assert!(
                err.contains("does not exist"),
                "Expected 'does not exist' error, got: {err}"
            );
        }

        #[test]
        fn test_use_graph_default_always_valid() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // "default" is always valid, even without CREATE GRAPH
            session.execute("USE GRAPH default").unwrap();
            assert_eq!(session.current_graph(), Some("default".to_string()));
        }

        #[test]
        fn test_session_set_graph() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH analytics").unwrap();
            session.execute("SESSION SET GRAPH analytics").unwrap();
            assert_eq!(session.current_graph(), Some("analytics".to_string()));
        }

        #[test]
        fn test_session_set_graph_nonexistent_errors() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let result = session.execute("SESSION SET GRAPH nosuchgraph");
            assert!(result.is_err());
        }

        #[test]
        fn test_session_set_time_zone() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            assert_eq!(session.time_zone(), None);

            session.execute("SESSION SET TIME ZONE 'UTC'").unwrap();
            assert_eq!(session.time_zone(), Some("UTC".to_string()));

            session.execute("SESSION SET TIME ZONE '-05:00'").unwrap();
            assert_eq!(session.time_zone(), Some("-05:00".to_string()));

            // A named zone is refused (22009) and the setting stays
            assert!(
                session
                    .execute("SESSION SET TIME ZONE 'America/New_York'")
                    .is_err()
            );
            assert_eq!(session.time_zone(), Some("-05:00".to_string()));
        }

        #[test]
        fn test_session_set_parameter() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session
                .execute("SESSION SET PARAMETER $timeout = 30")
                .unwrap();

            // Parameter is stored (value is Null for now, since expression
            // evaluation is not yet wired up)
            assert!(session.get_parameter("timeout").is_some());
        }

        #[test]
        fn test_session_reset_clears_all_state() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Set various session state
            session.execute("CREATE GRAPH analytics").unwrap();
            session.execute("SESSION SET GRAPH analytics").unwrap();
            session.execute("SESSION SET TIME ZONE 'UTC'").unwrap();
            session
                .execute("SESSION SET PARAMETER $limit = 100")
                .unwrap();

            // Verify state was set
            assert!(session.current_graph().is_some());
            assert!(session.time_zone().is_some());
            assert!(session.get_parameter("limit").is_some());

            // Reset everything
            session.execute("SESSION RESET").unwrap();

            assert_eq!(session.current_graph(), None);
            assert_eq!(session.time_zone(), None);
            assert!(session.get_parameter("limit").is_none());
        }

        #[test]
        fn test_session_close_clears_state() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH analytics").unwrap();
            session.execute("SESSION SET GRAPH analytics").unwrap();
            session.execute("SESSION SET TIME ZONE 'UTC'").unwrap();

            session.execute("SESSION CLOSE").unwrap();

            assert_eq!(session.current_graph(), None);
            assert_eq!(session.time_zone(), None);
        }

        #[test]
        fn test_create_graph() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH mydb").unwrap();

            // Should be able to USE it now
            session.execute("USE GRAPH mydb").unwrap();
            assert_eq!(session.current_graph(), Some("mydb".to_string()));
        }

        #[test]
        fn test_create_graph_duplicate_errors() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH mydb").unwrap();
            let result = session.execute("CREATE GRAPH mydb");

            assert!(result.is_err());
            let err = result.unwrap_err().to_string();
            assert!(
                err.contains("already exists"),
                "Expected 'already exists' error, got: {err}"
            );
        }

        #[test]
        fn test_create_graph_if_not_exists() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH mydb").unwrap();
            // Should succeed silently with IF NOT EXISTS
            session.execute("CREATE GRAPH IF NOT EXISTS mydb").unwrap();
        }

        #[test]
        fn test_drop_graph() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH mydb").unwrap();
            session.execute("DROP GRAPH mydb").unwrap();

            // Should no longer be usable
            let result = session.execute("USE GRAPH mydb");
            assert!(result.is_err());
        }

        #[test]
        fn test_drop_graph_nonexistent_errors() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let result = session.execute("DROP GRAPH nosuchgraph");
            assert!(result.is_err());
            let err = result.unwrap_err().to_string();
            assert!(
                err.contains("does not exist"),
                "Expected 'does not exist' error, got: {err}"
            );
        }

        #[test]
        fn test_drop_graph_if_exists() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Should succeed silently with IF EXISTS
            session.execute("DROP GRAPH IF EXISTS nosuchgraph").unwrap();
        }

        #[test]
        fn test_start_transaction_via_gql() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("START TRANSACTION").unwrap();
            assert!(session.in_transaction());
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            session.execute("COMMIT").unwrap();
            assert!(!session.in_transaction());

            let result = session.execute("MATCH (n:Person) RETURN n.name").unwrap();
            assert_eq!(result.rows.len(), 1);
        }

        #[test]
        fn test_start_transaction_read_only_blocks_insert() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("START TRANSACTION READ ONLY").unwrap();
            let result = session.execute("INSERT (:Person {name: 'Alix'})");
            assert!(result.is_err());
            let err = result.unwrap_err().to_string();
            assert!(
                err.contains("read-only"),
                "Expected read-only error, got: {err}"
            );
            session.execute("ROLLBACK").unwrap();
        }

        #[test]
        fn test_start_transaction_read_only_allows_reads() {
            let db = GrafeoDB::new_in_memory();
            let mut session = db.session();
            session.begin_transaction().unwrap();
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            session.commit().unwrap();

            session.execute("START TRANSACTION READ ONLY").unwrap();
            let result = session.execute("MATCH (n:Person) RETURN n.name").unwrap();
            assert_eq!(result.rows.len(), 1);
            session.execute("COMMIT").unwrap();
        }

        #[test]
        fn test_rollback_via_gql() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("START TRANSACTION").unwrap();
            session.execute("INSERT (:Person {name: 'Alix'})").unwrap();
            session.execute("ROLLBACK").unwrap();

            let result = session.execute("MATCH (n:Person) RETURN n.name").unwrap();
            assert!(result.rows.is_empty(), "{:?}", result.rows);
        }

        #[test]
        fn test_start_transaction_with_isolation_level() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session
                .execute("START TRANSACTION ISOLATION LEVEL SNAPSHOT ISOLATION")
                .unwrap();
            assert!(session.in_transaction());
            session.execute("ROLLBACK").unwrap();
        }

        #[test]
        fn test_session_commands_return_empty_result() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session.execute("CREATE GRAPH test").unwrap();
            let result = session.execute("SESSION SET GRAPH test").unwrap();
            assert_eq!(result.row_count(), 0);
            assert_eq!(result.column_count(), 0);
        }

        #[test]
        fn test_current_graph_default_is_none() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            assert_eq!(session.current_graph(), None);
        }

        #[test]
        fn test_time_zone_default_is_none() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            assert_eq!(session.time_zone(), None);
        }

        #[test]
        fn test_session_state_independent_across_sessions() {
            let db = GrafeoDB::new_in_memory();
            let session1 = db.session();
            let session2 = db.session();

            session1.execute("CREATE GRAPH first").unwrap();
            session1.execute("CREATE GRAPH second").unwrap();
            session1.execute("SESSION SET GRAPH first").unwrap();
            session2.execute("SESSION SET GRAPH second").unwrap();

            assert_eq!(session1.current_graph(), Some("first".to_string()));
            assert_eq!(session2.current_graph(), Some("second".to_string()));
        }

        #[test]
        fn test_show_node_types() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session
                .execute("CREATE NODE TYPE Person (name STRING NOT NULL, age INTEGER)")
                .unwrap();

            let result = session.execute("SHOW NODE TYPES").unwrap();
            assert_eq!(
                result.columns,
                vec!["name", "properties", "constraints", "parents"]
            );
            assert_eq!(result.rows.len(), 1);
            // First column is the type name
            assert_eq!(result.rows[0][0], Value::from("Person"));
        }

        #[test]
        fn test_show_edge_types() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session
                .execute("CREATE EDGE TYPE KNOWS CONNECTING (Person) TO (Person) (since INTEGER)")
                .unwrap();

            let result = session.execute("SHOW EDGE TYPES").unwrap();
            assert_eq!(
                result.columns,
                vec!["name", "properties", "source_types", "target_types"]
            );
            assert_eq!(result.rows.len(), 1);
            assert_eq!(result.rows[0][0], Value::from("KNOWS"));
        }

        #[test]
        fn test_show_graph_types() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session
                .execute("CREATE NODE TYPE Person (name STRING)")
                .unwrap();
            session
                .execute(
                    "CREATE GRAPH TYPE social (\
                        NODE TYPE Person (name STRING)\
                    )",
                )
                .unwrap();

            let result = session.execute("SHOW GRAPH TYPES").unwrap();
            assert_eq!(
                result.columns,
                vec!["name", "open", "node_types", "edge_types"]
            );
            assert_eq!(result.rows.len(), 1);
            assert_eq!(result.rows[0][0], Value::from("social"));
        }

        #[test]
        fn test_show_graph_type_named() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            session
                .execute("CREATE NODE TYPE Person (name STRING)")
                .unwrap();
            session
                .execute(
                    "CREATE GRAPH TYPE social (\
                        NODE TYPE Person (name STRING)\
                    )",
                )
                .unwrap();

            let result = session.execute("SHOW GRAPH TYPE social").unwrap();
            assert_eq!(result.rows.len(), 1);
            assert_eq!(result.rows[0][0], Value::from("social"));
        }

        #[test]
        fn test_show_graph_type_not_found() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let result = session.execute("SHOW GRAPH TYPE nonexistent");
            assert!(result.is_err());
        }

        #[test]
        fn test_show_indexes_via_gql() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let result = session.execute("SHOW INDEXES").unwrap();
            assert_eq!(result.columns, vec!["name", "type", "label", "property"]);
        }

        #[test]
        fn test_show_constraints_via_gql() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            let result = session.execute("SHOW CONSTRAINTS").unwrap();
            assert_eq!(result.columns, vec!["name", "type", "label", "properties"]);
        }

        #[test]
        fn test_pattern_form_graph_type_roundtrip() {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();

            // Register the types first
            session
                .execute("CREATE NODE TYPE Person (name STRING NOT NULL)")
                .unwrap();
            session
                .execute("CREATE NODE TYPE City (name STRING)")
                .unwrap();
            // A pattern names a standalone edge type only as it is, endpoints included (#764).
            session
                .execute("CREATE EDGE TYPE KNOWS CONNECTING (Person) TO (Person) (since INTEGER)")
                .unwrap();
            session
                .execute("CREATE EDGE TYPE LIVES_IN CONNECTING (Person) TO (City)")
                .unwrap();

            // Create graph type using pattern form
            session
                .execute(
                    "CREATE GRAPH TYPE social (\
                        (:Person {name STRING NOT NULL})-[:KNOWS {since INTEGER}]->(:Person),\
                        (:Person)-[:LIVES_IN]->(:City)\
                    )",
                )
                .unwrap();

            // Verify it was created
            let result = session.execute("SHOW GRAPH TYPE social").unwrap();
            assert_eq!(result.rows.len(), 1);
            assert_eq!(result.rows[0][0], Value::from("social"));
        }
    }

    /// A selected graph that was dropped meanwhile resolves to no data and no
    /// writable store, never to the default graph's: a statement that passed
    /// its graph check just before the drop must not read or write there.
    #[test]
    fn a_dropped_selected_graph_resolves_to_nothing() {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
        db.create_graph("model").unwrap();
        let session = db.session();
        session.use_graph("model");
        assert!(db.drop_graph("model").unwrap());

        assert_eq!(
            session
                .inner()
                .unwrap()
                .active_store()
                .node_count(ReadView::latest())
                .unwrap(),
            0
        );
        assert!(
            session
                .inner()
                .unwrap()
                .stores
                .write_store_for_key(
                    session
                        .inner()
                        .unwrap()
                        .active_graph_storage_key()
                        .as_deref()
                )
                .is_none()
        );
    }

    /// A transaction that resolved a graph before it was dropped (a
    /// statement planned in it) writes nothing there after the drop, so its
    /// commit logs nothing under the graph's name: the drop went through as
    /// the transaction had no change in the graph yet, and the dropped
    /// graph's store refuses the write.
    #[test]
    fn a_write_through_a_graph_resolved_before_its_drop_is_refused() {
        use grafeo_common::change::DataOp;
        use grafeo_common::types::{NodeId, PropertyKey};

        let db = GrafeoDB::new_in_memory();
        db.create_graph("trips").unwrap();
        db.graph("trips")
            .unwrap()
            .execute("INSERT (:City {name: 'Prague'})")
            .unwrap();
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let recording = session
            .inner()
            .unwrap()
            .graph_access(true)
            .recording(Some("trips"))
            .unwrap()
            .expect("a recording in the graph");
        assert!(
            db.drop_graph("trips").unwrap(),
            "no change in the graph yet"
        );

        let write = DataOp::SetNodeProperty {
            id: NodeId::new(0),
            key: PropertyKey::new("country"),
            value: Value::from("CZ"),
        };
        let store = &recording.target;
        let refused = store
            .apply(&write, recording.recorder.writer())
            .unwrap_err();
        assert!(refused.to_string().contains("dropped"), "{refused}");
        session.commit().unwrap();
        assert!(db.list_graphs().is_empty(), "{:?}", db.list_graphs());
    }

    /// A write outside a transaction (a transaction of its own) that
    /// resolved a graph before the graph was dropped never lands there: the
    /// drop is refused once the write changed the graph, and the dropped
    /// graph's store refuses the write otherwise, which then leaves nothing.
    /// So the log holds no write into the graph after its drop, and replay
    /// cannot create it again.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn a_write_outside_a_transaction_never_lands_in_a_dropped_graph() {
        use grafeo_common::change::StandaloneOp;
        use grafeo_common::storage::{LogRecord, read_log_records};
        use grafeo_storage::wal::WalScan;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dropped.grafeo");
        let db = GrafeoDB::with_config(crate::Config::persistent(&path)).unwrap();
        db.create_graph("trips").unwrap();
        let session = db.session();
        session.use_graph("trips");
        let city = || vec!["City".to_string()];

        // Written first: the drop is refused, and the write commits.
        session
            .inner()
            .unwrap()
            .write(|writer| {
                writer.create_node(&city(), Vec::new())?;
                let refused = db.drop_graph("trips").unwrap_err();
                assert_eq!(refused.error_code().as_str(), "GRAFEO-T001", "{refused}");
                Ok(())
            })
            .unwrap();
        assert_eq!(db.list_graphs(), ["trips"], "the drop was refused");

        // Dropped first: the write is refused and leaves nothing.
        let refused = session
            .inner()
            .unwrap()
            .write(|writer| {
                assert!(
                    db.drop_graph("trips").unwrap(),
                    "no change in the graph yet"
                );
                writer.create_node(&city(), Vec::new())
            })
            .unwrap_err();
        assert!(refused.to_string().contains("dropped"), "{refused}");
        assert!(db.list_graphs().is_empty(), "{:?}", db.list_graphs());
        assert_eq!(
            db.execute("MATCH (n) RETURN count(n)").unwrap().rows()[0][0],
            Value::Int64(0),
            "nothing landed in the default graph instead"
        );

        let wal = db
            .live()
            .unwrap()
            .wal()
            .cloned()
            .expect("a persistent database logs");
        wal.sync().unwrap();
        let mut records = Vec::new();
        let mut scan = WalScan::open(wal.dir(), wal.scan_options(0)).unwrap();
        while let Some(mut group) = scan.next_group().unwrap() {
            while let Some(payload) = group.next_payload().unwrap() {
                read_log_records(payload, &mut |record| {
                    records.push(record);
                    Ok(())
                })
                .unwrap();
            }
        }
        let dropped_at = records
            .iter()
            .position(|record| {
                matches!(record, LogRecord::Standalone(StandaloneOp::DropGraph { name, .. })
                    if name == "trips")
            })
            .expect("the drop is logged");
        assert!(
            !records[dropped_at..].iter().any(|record| matches!(
                record,
                LogRecord::Data { graph: Some(graph), .. } if graph.contains("trips")
            )),
            "a write into the dropped graph was logged: {records:?}"
        );
    }

    /// A plan that says a call reads, made before the procedure was replaced
    /// by one that writes, fails when it is planned, before anything is
    /// written; the same plan with its calls looked up again says it writes.
    #[cfg(stored_procedures)]
    #[test]
    fn a_plan_that_takes_a_writing_procedure_for_a_read_fails() {
        let db = GrafeoDB::new_in_memory();
        db.execute(
            "CREATE PROCEDURE add_city() RETURNS (n INTEGER) AS { \
             INSERT (:City {name: 'Utrecht'}) RETURN 1 AS n }",
        )
        .unwrap();
        let session = db.session();
        let inner = session.inner().unwrap();
        let plan = crate::query::translators::gql::translate(
            "CALL add_city() YIELD n RETURN n",
            &inner.plan_options.parse_limits,
        )
        .unwrap();
        assert!(!plan.root.has_mutations(), "not looked up yet");
        let (epoch, transaction, _pin) = inner.get_transaction_context().unwrap();
        let _memory = inner.enter_statement_memory();
        let error = inner
            .create_planner_for_store_with_read_only(
                inner.active_store(),
                epoch,
                transaction,
                true,
                grafeo_common::types::StatementLanguage::Gql,
            )
            .unwrap()
            .plan(&plan)
            .err()
            .expect("the body writes")
            .to_string();
        assert!(error.contains("retry the statement"), "{error}");
        assert!(inner.with_call_writes(plan).root.writes_its_graph());
    }
}
