//! Operator for executing user-defined stored procedures.
//!
//! `bind_body` translates the stored GQL body, binds the call's arguments to
//! its parameters and binds it when the call is planned; the operator plans and
//! executes it as a sub-query when the call runs, with a planner the session
//! builds as it builds one for the same statement run directly (see
//! [`StatementPlanning`]).

use std::collections::HashMap;
use std::sync::Arc;

use grafeo_adapters::query::limits::ParseLimits;
use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryError, Result};
use grafeo_core::execution::DataChunk;
use grafeo_core::execution::operators::{
    Operator, OperatorError, OperatorResult, PathExpansions, ReadCounter, WriteCounter,
};

use crate::catalog::Catalog;
use crate::database::QueryResult;
use crate::query::binder::Binder;
use crate::query::plan::{CallWrites, LogicalOperator, LogicalPlan};
use crate::query::processor::substitute_params;
use crate::session::StatementPlanning;

/// How deep stored procedure calls nest at most: the body of a call this
/// deep that calls a procedure fails (a procedure that calls itself, for
/// one).
pub(crate) const MAX_CALL_DEPTH: u8 = 16;

/// The body of procedure `name` with the call's arguments bound to its
/// parameters, as a statement's parameters are (values, never query text),
/// translated and bound as a statement is, so a mistake in it is found when
/// the call is planned, before anything runs. Returned with what the procedures
/// it calls write: `known`, when the call is itself in a body, whose first
/// caller found it.
///
/// # Errors
///
/// Returns the syntax or semantic error of the body (an unbound variable,
/// or a parameter the procedure does not declare, for one), its message
/// naming the procedure.
pub(crate) fn bind_body(
    name: &str,
    body: &str,
    params: &HashMap<String, Value>,
    catalog: &Catalog,
    limits: &ParseLimits,
    known: Option<&Arc<ProcedureWrites>>,
) -> Result<(LogicalPlan, Arc<ProcedureWrites>)> {
    let in_procedure = |error: Error| match error {
        Error::Query(mut query) => {
            query.message = format!("procedure '{name}': {}", query.message);
            Error::Query(query)
        }
        other => other,
    };
    let mut plan = crate::query::translators::gql::translate(body, limits).map_err(in_procedure)?;
    if plan.default_params.is_empty() {
        substitute_params(&mut plan, params).map_err(in_procedure)?;
    } else {
        let mut merged = plan.default_params.clone();
        merged.extend(params.iter().map(|(k, v)| (k.clone(), v.clone())));
        substitute_params(&mut plan, &merged).map_err(in_procedure)?;
    }
    Binder::new().bind(&plan).map_err(in_procedure)?;
    // A condition runs where the names it reads are bound, and a pattern
    // through a node or edge bound before is checked, as in a session's plan
    // (the optimizer's first passes; the body skips the optimizer).
    plan.root = crate::query::optimizer::place_conditions(plan.root, None);
    (plan.root, _) = crate::query::optimizer::close_cycles(plan.root, &[]);
    let known = known
        .cloned()
        .unwrap_or_else(|| Arc::new(procedure_writes(&plan.root, catalog, limits)));
    plan.root = with_calls_marked(plan.root, &known);
    Ok((plan, known))
}

/// What each stored procedure a plan reaches writes, by its name.
pub(crate) type ProcedureWrites = HashMap<String, CallWrites>;

/// `plan`, with what each call of a stored procedure in it writes, by the
/// procedure's body and the procedures that one calls (see [`CallWrites`]).
/// Every translated plan passes here before anything reads
/// [`has_mutations`](LogicalOperator::has_mutations): the optimizer and the
/// planner treat such a call as the write its body is, written inline.
pub(crate) fn mark_writes(
    plan: LogicalOperator,
    catalog: &Catalog,
    limits: &ParseLimits,
) -> LogicalOperator {
    let found = procedure_writes(&plan, catalog, limits);
    with_calls_marked(plan, &found)
}

/// What each stored procedure writes that `plan` calls, or that one of those
/// calls.
fn procedure_writes(
    plan: &LogicalOperator,
    catalog: &Catalog,
    limits: &ParseLimits,
) -> ProcedureWrites {
    let mut found = HashMap::new();
    if !catalog.has_procedures() {
        return found;
    }
    // The body of every procedure the plan reaches, translated once and read
    // one after another: a long chain of calls takes no more stack than one.
    let mut bodies = Vec::new();
    let mut open = stored_calls(plan);
    while let Some(name) = open.pop() {
        if found.contains_key(&name) {
            continue;
        }
        let Some(procedure) = catalog.get_procedure(&name) else {
            continue;
        };
        found.insert(name.clone(), CallWrites::Nothing);
        // A body that does not translate fails when the call is planned.
        if let Ok(body) = crate::query::translators::gql::translate(&procedure.body, limits) {
            open.extend(stored_calls(&body.root));
            bodies.push((name, body));
        }
    }
    // Procedures may call each other in a circle, so this goes on until no
    // answer changes. An answer only ever goes from reading to writing.
    let mut changed = !bodies.is_empty();
    while changed {
        changed = false;
        // Most bodies were found after the ones that call them.
        for (name, body) in bodies.iter_mut().rev() {
            let root = std::mem::replace(&mut body.root, LogicalOperator::Empty);
            body.root = with_calls_marked(root, &found);
            let writes = if body.graph.is_none() && body.root.writes_its_graph() {
                CallWrites::ItsGraph
            } else if body.root.has_mutations() {
                CallWrites::AnotherGraph
            } else {
                CallWrites::Nothing
            };
            changed |= found.insert(name.clone(), writes) != Some(writes);
        }
    }
    found
}

/// The names of the procedures `plan` calls, but for the load procedures, which
/// the planner takes before a stored one.
fn stored_calls(plan: &LogicalOperator) -> Vec<String> {
    let mut names = Vec::new();
    let mut open = vec![plan];
    while let Some(op) = open.pop() {
        if let LogicalOperator::CallProcedure(call) = op
            && !crate::loader::is_load(&call.name)
        {
            names.push(call.stored_name());
        }
        open.extend(op.children());
    }
    names
}

/// `plan`, with what `found` says of each procedure on the calls of it.
fn with_calls_marked(plan: LogicalOperator, found: &ProcedureWrites) -> LogicalOperator {
    if found.is_empty() {
        return plan;
    }
    match plan {
        LogicalOperator::CallProcedure(mut call) if !crate::loader::is_load(&call.name) => {
            if let Some(writes) = found.get(&call.stored_name()) {
                call.writes = *writes;
            }
            LogicalOperator::CallProcedure(call)
        }
        op => op.map_children(|child| with_calls_marked(child, found)),
    }
}

/// What the body of a stored procedure runs with.
pub struct ProcedureContext {
    /// How the body's planner is built: on the graph its `USE` names, else
    /// on the calling statement's, in the calling statement's transaction
    /// (see [`SessionPlanning::for_body`](crate::session::SessionPlanning::for_body)).
    pub(crate) planning: StatementPlanning,
    /// The calling statement's write counter: the body's writes count there.
    pub(crate) write_counter: Arc<WriteCounter>,
    /// The calling statement's read counter: the body's reads count there.
    pub(crate) read_counter: Arc<ReadCounter>,
    /// The calling statement's path expansions: the body's path searches take theirs there.
    pub(crate) path_expansions: Arc<PathExpansions>,
}

/// Number of rows per DataChunk.
const CHUNK_SIZE: usize = 1024;

/// An operator that executes a user-defined stored procedure.
///
/// On first call to `next()`, it:
/// 1. Plans the bound body (`bind_body`) with the planner of its graph
/// 2. Executes it
/// 3. Buffers the results
/// 4. Returns results in chunks
pub struct UserProcedureOperator {
    /// The bound body, with the call's arguments in place.
    plan: LogicalPlan,
    /// Return column names (from procedure definition).
    return_columns: Vec<String>,
    /// The output columns declared as a map: a node or an edge there is its
    /// record.
    record_columns: Vec<usize>,
    /// YIELD column filter (if specified by caller).
    yield_columns: Option<Vec<String>>,
    /// How the body's planner is built.
    planning: StatementPlanning,
    /// The calling statement's write counter.
    write_counter: Arc<WriteCounter>,
    /// The calling statement's read counter.
    read_counter: Arc<ReadCounter>,
    /// The calling statement's path expansions.
    path_expansions: Arc<PathExpansions>,
    /// Buffered result rows from execution.
    result_rows: Option<Vec<Vec<Value>>>,
    /// Current row index into buffered results.
    row_index: usize,
    /// Output column names after YIELD filtering.
    output_columns: Vec<String>,
    /// The calling statement's memory, captured when the call was planned:
    /// the body is planned when it runs, in the same statement's memory.
    memory: Option<grafeo_core::execution::StatementMemory>,
    /// What its buffered result holds under that statement's memory,
    /// captured at construction (see
    /// [`capture`](grafeo_core::execution::memory::capture)); it counts
    /// nothing outside a budgeted statement. Past the query memory limit or
    /// the memory limit the call fails with `GRAFEO-S001`.
    held: grafeo_core::execution::OperatorMemory,
    /// The most rows of a chunk it hands on.
    chunk_rows: usize,
}

impl UserProcedureOperator {
    /// Creates a new user procedure operator running `plan`, a body
    /// `bind_body` bound, whose columns the procedure declares as `returns`:
    /// each a name and a type.
    pub(crate) fn new(
        plan: LogicalPlan,
        returns: &[(String, String)],
        yield_columns: Option<Vec<String>>,
        ctx: ProcedureContext,
    ) -> Self {
        let return_columns: Vec<String> = returns.iter().map(|(name, _)| name.clone()).collect();
        let output_columns = if let Some(ref yields) = yield_columns {
            yields.clone()
        } else {
            return_columns.clone()
        };
        let is_map = |column: &String| {
            returns.iter().any(|(name, declared)| {
                name == column
                    && ["MAP", "RECORD"]
                        .iter()
                        .any(|map| declared.eq_ignore_ascii_case(map))
            })
        };
        let record_columns = (0..output_columns.len())
            .filter(|&index| is_map(&output_columns[index]))
            .collect();
        Self {
            plan,
            return_columns,
            record_columns,
            yield_columns,
            planning: ctx.planning,
            write_counter: ctx.write_counter,
            read_counter: ctx.read_counter,
            path_expansions: ctx.path_expansions,
            result_rows: None,
            row_index: 0,
            output_columns,
            memory: grafeo_core::execution::current_statement_memory(),
            held: grafeo_core::execution::memory::capture(),
            chunk_rows: grafeo_common::testing::execution_chunk::chunk_rows(CHUNK_SIZE),
        }
    }

    /// Executes the stored procedure body and buffers the results.
    fn execute_body(&mut self) -> std::result::Result<(), OperatorError> {
        let logical_plan = &self.plan;

        // The planner the same statement run directly gets, whose writes
        // and reads count in the calling statement's counters.
        let planner = self
            .planning
            .clone()
            .body_planner()
            .map_err(OperatorError::from)?
            .with_write_counter(Arc::clone(&self.write_counter))
            .with_read_counter(Arc::clone(&self.read_counter))
            .with_path_expansions(Arc::clone(&self.path_expansions));

        // In the calling statement's memory; a call planned outside any
        // statement (a planner of no session) runs its body unbudgeted.
        let _memory = grafeo_core::execution::enter_operator_memory(
            self.memory
                .clone()
                .unwrap_or(grafeo_core::execution::StatementMemory::Unbudgeted),
        );
        // A body on another graph gives records, any other its nodes and edges.
        let physical = match logical_plan.graph {
            Some(_) => planner.plan(logical_plan),
            None => planner.plan_columns(logical_plan),
        }
        .map_err(OperatorError::from)?;
        // Checked before the body runs, so a body that does not fit writes
        // nothing.
        let column_indices = self.projection(physical.columns())?;

        // Execute
        let executor = crate::query::executor::Executor::with_columns(physical.columns().to_vec())
            .keeping_references();
        let mut root_op = physical.into_operator();
        let result: QueryResult = executor
            .execute(root_op.as_mut())
            .map_err(OperatorError::from)?;

        let body_width = result.columns.len();
        if let Some(row) = result.rows.iter().find(|row| row.len() != body_width) {
            return Err(semantic(format!(
                "stored procedure body has {body_width} columns, but a row has {} values",
                row.len()
            )));
        }

        let mut rows: Vec<Vec<Value>> = match column_indices {
            None => result.rows,
            Some(indices) => result
                .rows
                .into_iter()
                .map(|row| indices.iter().map(|&i| row[i].clone()).collect())
                .collect(),
        };

        for row in &mut rows {
            for &column in &self.record_columns {
                let value = std::mem::replace(&mut row[column], Value::Null);
                row[column] = planner.record_of(value)?;
            }
        }

        // The result kept until its rows are read, against the statement's
        // memory: the rows, their values and what those hold on the heap (one
        // pass over the values, only when it counts).
        self.held.set_with(|| rows_bytes(&rows))?;
        self.result_rows = Some(rows);
        Ok(())
    }

    /// Which body columns give the output columns, in output order, or
    /// `None` when the body's columns are the output columns as they are.
    /// The body gives the declared columns by name, or by position when no
    /// name matches; a YIELD then picks the declared columns it names.
    ///
    /// # Errors
    ///
    /// A semantic error when the columns found by name, or the body's
    /// columns by position, are not as many as the declared ones, so a body
    /// never returns a value without a column or a column without a value,
    /// and when a YIELD names a column the procedure does not declare.
    fn projection(
        &self,
        body_columns: &[String],
    ) -> std::result::Result<Option<Vec<usize>>, OperatorError> {
        let by_name: Vec<usize> = self
            .return_columns
            .iter()
            .filter_map(|r| body_columns.iter().position(|c| c == r))
            .collect();
        let declared: Vec<usize> = if by_name.is_empty() {
            (0..body_columns.len()).collect()
        } else {
            by_name
        };
        if declared.len() != self.return_columns.len() {
            return Err(semantic(format!(
                "stored procedure body gives {} of its columns, but it declares {}",
                declared.len(),
                self.return_columns.len()
            )));
        }
        let indices =
            match &self.yield_columns {
                None => declared,
                Some(yields) => {
                    yields
                        .iter()
                        .map(|y| {
                            let at = self.return_columns.iter().position(|r| r == y).ok_or_else(|| {
                        semantic(format!(
                            "YIELD names '{y}', which the stored procedure does not declare"
                        ))
                    })?;
                            Ok(declared[at])
                        })
                        .collect::<std::result::Result<Vec<usize>, OperatorError>>()?
                }
            };
        let as_they_are = indices.len() == body_columns.len()
            && indices.iter().enumerate().all(|(i, &at)| i == at);
        Ok((!as_they_are).then_some(indices))
    }
}

/// What `rows` hold, about: a slot per row and value, and what the values
/// hold on the heap.
fn rows_bytes(rows: &[Vec<Value>]) -> usize {
    rows.iter()
        .map(|row| {
            row.iter().map(Value::estimated_size_bytes).fold(
                std::mem::size_of::<Vec<Value>>() + row.len() * std::mem::size_of::<Value>(),
                usize::saturating_add,
            )
        })
        .fold(0, usize::saturating_add)
}

/// A semantic error from the operator.
fn semantic(message: String) -> OperatorError {
    Error::from(QueryError::semantic(message)).into()
}

impl Operator for UserProcedureOperator {
    fn next(&mut self) -> OperatorResult {
        // Execute on first call
        if self.result_rows.is_none() {
            self.execute_body()?;
        }

        let rows = self
            .result_rows
            .as_ref()
            .expect("result_rows populated by execute_body");
        if self.row_index >= rows.len() {
            return Ok(None);
        }

        let end = (self.row_index + self.chunk_rows).min(rows.len());
        let chunk_rows = end - self.row_index;

        let col_count = self.output_columns.len();

        let types: Vec<grafeo_common::types::LogicalType> =
            vec![grafeo_common::types::LogicalType::Any; col_count];
        let mut chunk = DataChunk::with_capacity(&types, chunk_rows);

        for row_idx in self.row_index..end {
            let row = &rows[row_idx];
            for (col_idx, val) in row.iter().enumerate() {
                if let Some(col) = chunk.column_mut(col_idx) {
                    col.push_value(val.clone());
                }
            }
        }
        chunk.set_count(chunk_rows);

        self.row_index = end;
        Ok(Some(chunk))
    }

    fn reset(&mut self) {
        self.row_index = 0;
        self.result_rows = None;
        self.held.clear();
    }

    fn name(&self) -> &'static str {
        "UserProcedure"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}
