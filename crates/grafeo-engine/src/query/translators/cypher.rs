//! Cypher AST to Logical Plan translator.
//!
//! Translates parsed Cypher queries into the common logical plan representation
//! that can be optimized and executed.

use super::common::{
    CallImports, EdgeOccurrence, GeneratedNames, SubqueryKeys, add_write_clause,
    branch_columns_differ, branch_output_columns, build_left_join_with_predicates, call_imports,
    check_branch_columns, collect_expression_variables, combine_with_and,
    comma_part_join_variables, comma_part_reads_earlier_rows, condition_reads, different_edges,
    edges_to_compare, expand_subquery_return_star, has_all_labels, is_aggregate_function,
    is_binary_set_function, no_result, optional_join, push_set_property, with_imports,
    wrap_distinct, wrap_filter, wrap_limit, wrap_return, wrap_skip, wrap_sort,
};
use super::pattern_conditions::PatternConditions;
use crate::query::functions::resolve_call;
use crate::query::limits::DepthBound;
use crate::query::optimizer::bound_names;
use crate::query::plan::BuiltinFunction;
use crate::query::plan::{
    AddLabelOp, AggregateExpr, AggregateFunction, AggregateOp, ApplyOp, BinaryOp, CallProcedureOp,
    CountExpr, CreateElement, CreateOp, DeleteOp, ExpandDirection, ExpandOp, HIDDEN_COLUMN,
    JoinCondition, JoinOp, JoinType, ListPredicateKind, LoadDataFormat, LoadDataOp,
    LogicalExpression, LogicalOperator, LogicalPlan, MapProjectionEntry, MergeOp, NodeScanOp,
    OtherwiseOp, ParameterScanOp, PathMode, PathSelection, PatternElements, ProcedureYield,
    ProjectOp, Projection, RemoveLabelOp, ReturnItem, ReturnOp, SetPropertyOp,
    ShortestPathCondition, ShortestPathOp, SortKey, SortOrder, UnaryOp, UnionOp, UnwindOp,
};
use crate::query::planner::lpg::after_write::Touched;
use crate::query::planner::lpg::subquery::{expression_names, subplan_variables};
use grafeo_adapters::query::cypher::{self, ast};
use grafeo_common::types::{STAR, Value};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

/// Whether aggregate substitution is reading a scalar wrapper or an argument.
#[derive(Clone, Copy)]
enum AggregateSubstitutionMode {
    Scalar,
    Argument { crosses_local_binding: bool },
}

/// Result of translating a Cypher query: either a plan or a schema DDL command.
#[non_exhaustive]
pub enum CypherTranslationResult {
    /// Regular query or mutation, produces a logical plan.
    Plan(LogicalPlan),
    /// Schema DDL (CREATE/DROP INDEX, CREATE/DROP CONSTRAINT).
    SchemaCommand(grafeo_adapters::query::gql::ast::SchemaStatement),
    /// SHOW INDEXES introspection.
    ShowIndexes,
    /// SHOW CONSTRAINTS introspection.
    ShowConstraints,
    /// SHOW CURRENT GRAPH TYPE introspection.
    ShowCurrentGraphType,
}

/// Translates a Cypher query string to a logical plan.
///
/// # Errors
///
/// Returns an error if parsing fails or the query is a schema command
/// that cannot be represented as a logical plan.
pub fn translate(
    query: &str,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<LogicalPlan> {
    match translate_full(query, limits)? {
        CypherTranslationResult::Plan(plan) => Ok(plan),
        _ => Err(Error::from(QueryError::new(
            QueryErrorKind::Unsupported,
            "Schema commands cannot be translated to a logical plan",
        ))),
    }
}

/// Translates a Cypher query, returning either a plan or a schema command.
///
/// # Errors
///
/// Returns an error if parsing fails or the AST contains unsupported constructs.
pub fn translate_full(
    query: &str,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<CypherTranslationResult> {
    let statement = cypher::parse_with(query, limits)?;
    let translator = CypherTranslator::new(query);
    match translator.translate_statement_full(&statement)? {
        CypherTranslationResult::Plan(mut plan) => {
            plan.written_names = translator.names.into_written();
            Ok(CypherTranslationResult::Plan(
                crate::query::limits::check_plan_depth(plan)?,
            ))
        }
        other => Ok(other),
    }
}

/// Cypher AST to logical plan translator.
struct CypherTranslator {
    /// The names made up for anonymous elements, none of them one the
    /// statement spells.
    names: GeneratedNames,
    /// Alias-to-output-column-name mapping from the most recent RETURN/WITH clause.
    /// Used by ORDER BY to resolve alias references to actual output column names.
    return_aliases: RefCell<HashMap<String, String>>,
    /// While the clauses of a CALL subquery are translated, the variables of
    /// the outer row it runs for (`None`: not known, or not in a subquery):
    /// the ones its `WITH *` imports.
    call_scope: RefCell<Option<HashSet<String>>>,
    /// What the clause just translated projects, when it is a WITH or a
    /// RETURN: what an ORDER BY right after it may read.
    sort_scope: RefCell<Option<SortScope>>,
    /// After a CALL without YIELD, the names that the rows the clause being translated starts from
    /// are known to hold: a bare pattern may read any other one from the procedure.
    after_call: RefCell<Option<HashSet<String>>>,
    /// The columns of a WITH whose WHERE read variables it does not project:
    /// they stay in its rows for an ORDER BY, SKIP or LIMIT after it, and
    /// the next other clause projects the rows to these columns.
    with_columns: RefCell<Option<Vec<String>>>,
    /// The variables a WITH does not pass on, while the ORDER BY, SKIP, LIMIT
    /// and WHERE after it are translated: a subquery in that WHERE may not
    /// name one (see [`CypherTranslator::translate_where`]).
    left_out: RefCell<HashSet<String>>,
    /// Whether the clause just translated is a CREATE that reads nothing of
    /// the graph: a CREATE right after it, reading nothing either, joins its
    /// operator (see [`CypherTranslator::translate_create_clause`]).
    after_create: Cell<bool>,
    /// At most how many levels the plan of the clause just translated nests.
    plan_depth: Cell<DepthBound>,
    /// Whether the clauses of a `FOREACH` are being translated (see
    /// [`CypherTranslator::write_clause`]).
    in_foreach: Cell<bool>,
    /// The variables the `CALL` body being translated imports, which a
    /// `WITH` in it passes on whether it names them or not.
    call_imports: CallImports,
    /// The conditions in the patterns of the MATCH being translated.
    pattern_conditions: PatternConditions,
}

/// What a WITH or RETURN projects, for the ORDER BY that follows it
/// (openCypher 9, ORDER BY): it reads what the projection returns, and the
/// variables of the projection's input as well unless the projection
/// aggregates or is DISTINCT.
struct SortScope {
    /// `WITH` or `RETURN`, for messages.
    clause: &'static str,
    /// Whether the projection aggregates.
    aggregating: bool,
    /// Whether the projection is DISTINCT, after which only its columns are
    /// in scope.
    distinct: bool,
    /// The items it projects, or `None` when they are not known here
    /// (`RETURN *`, a `*` whose variables are not known).
    items: Option<Vec<ast::ProjectionItem>>,
    /// For a WITH that projects its items itself (not `WITH *`), neither
    /// aggregating nor DISTINCT: the input variables a sort key reads are
    /// kept for the sort (see [`CypherTranslator::sort_keeping_input`]).
    keeps_input: bool,
    /// For a WITH that is DISTINCT, the variables of its input it does not
    /// pass on (see [`CypherTranslator::left_out_by`]).
    left_out: HashSet<String>,
}

/// The column of a projection item and the text an ORDER BY key that repeats
/// the item's expression has (the aggregate's own name for an aggregate).
struct ProjectedColumn {
    /// What tells its expression from another one.
    identity: String,
    name: String,
    /// Whether the item has an alias, which names its column.
    aliased: bool,
}

impl CypherTranslator {
    fn new(query: &str) -> Self {
        Self {
            names: GeneratedNames::new(query),
            return_aliases: RefCell::new(HashMap::new()),
            call_scope: RefCell::new(None),
            sort_scope: RefCell::new(None),
            after_call: RefCell::new(None),
            with_columns: RefCell::new(None),
            left_out: RefCell::new(HashSet::new()),
            after_create: Cell::new(false),
            plan_depth: Cell::new(DepthBound::UNKNOWN),
            in_foreach: Cell::new(false),
            call_imports: CallImports::default(),
            pattern_conditions: PatternConditions::default(),
        }
    }

    /// Generates a unique anonymous variable name, one the statement does
    /// not spell: a user variable named `_anon_0` stays the user's.
    fn next_anon_var(&self) -> String {
        self.names.next("_anon_")
    }

    /// A name for a node, an edge or a path that a pattern leaves unnamed.
    fn unnamed_element(&self) -> String {
        self.names.next_unnamed("_anon_")
    }

    fn translate_statement(&self, stmt: &ast::Statement) -> Result<LogicalPlan> {
        match stmt {
            ast::Statement::Query(query) => self.translate_query(query),
            ast::Statement::Create(create) => self.translate_create_statement(create),
            ast::Statement::Merge(merge) => self.translate_merge_statement(merge),
            ast::Statement::Delete(_) => Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Standalone DELETE requires a preceding MATCH clause. Use: MATCH (n) WHERE ... DELETE n",
            ))),
            ast::Statement::Set(_) => Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Standalone SET requires a preceding MATCH clause. Use: MATCH (n) WHERE ... SET n.prop = value",
            ))),
            ast::Statement::Remove(_) => Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Standalone REMOVE requires a preceding MATCH clause. Use: MATCH (n) WHERE ... REMOVE n.prop",
            ))),
            ast::Statement::Union { queries, all } => {
                let inputs: Vec<LogicalOperator> = queries
                    .iter()
                    .map(|q| {
                        let plan = self.in_scope(None, false, || self.translate_query(q))?;
                        Ok(plan.root)
                    })
                    .collect::<Result<Vec<_>>>()?;
                check_branch_columns("UNION", &inputs)?;

                let union_op = LogicalOperator::Union(UnionOp { inputs });

                // UNION (not ALL) removes duplicates
                let root = if *all {
                    union_op
                } else {
                    wrap_distinct(union_op)
                };

                Ok(LogicalPlan::new(root))
            }
            ast::Statement::Explain(inner) => {
                let mut plan = self.translate_statement(inner)?;
                plan.explain = true;
                Ok(plan)
            }
            ast::Statement::Profile(inner) => {
                let mut plan = self.translate_statement(inner)?;
                plan.profile = true;
                Ok(plan)
            }
            ast::Statement::Schema(_)
            | ast::Statement::ShowIndexes
            | ast::Statement::ShowConstraints
            | ast::Statement::ShowCurrentGraphType => Err(Error::Internal(
                "Schema commands should be routed through translate_statement_full".to_string(),
            )),
        }
    }

    fn translate_statement_full(&self, stmt: &ast::Statement) -> Result<CypherTranslationResult> {
        match stmt {
            ast::Statement::Schema(schema) => {
                Ok(CypherTranslationResult::SchemaCommand(schema.clone()))
            }
            ast::Statement::ShowIndexes => Ok(CypherTranslationResult::ShowIndexes),
            ast::Statement::ShowConstraints => Ok(CypherTranslationResult::ShowConstraints),
            ast::Statement::ShowCurrentGraphType => {
                Ok(CypherTranslationResult::ShowCurrentGraphType)
            }
            other => {
                let plan = self.translate_statement(other)?;
                Ok(CypherTranslationResult::Plan(plan))
            }
        }
    }

    fn translate_query(&self, query: &ast::Query) -> Result<LogicalPlan> {
        // As in Neo4j, the rows of a CALL subquery that returns some are not
        // the result of a query: a RETURN after it says what is.
        if let Some(ast::Clause::CallSubquery {
            query: inner,
            unions,
            ..
        }) = query.clauses.last()
            && std::iter::once(inner).chain(unions).any(returns_rows)
        {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                concat!(
                    "Query cannot conclude with CALL (must be a RETURN clause, an update clause, ",
                    "a unit subquery call, or a procedure call with no YIELD)"
                ),
            )));
        }
        let mut plan: Option<LogicalOperator> = None;

        for clause in &query.clauses {
            plan = Some(self.translate_clause(clause, plan)?);
        }

        let root = plan
            .ok_or_else(|| Error::from(QueryError::new(QueryErrorKind::Semantic, "Empty query")))?;
        // A query that ends with an update has no result (openCypher).
        if query.clauses.last().is_some_and(ends_without_result) {
            return Ok(LogicalPlan::new(no_result(root)));
        }
        Ok(LogicalPlan::new(root))
    }

    fn translate_clause(
        &self,
        clause: &ast::Clause,
        mut input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // What the clause before projected, if it was a WITH or a RETURN: an
        // ORDER BY sorts it. A WITH or RETURN sets it again; any other clause
        // (a CALL subquery whose body ends with a RETURN among them) clears it.
        let mut sort_scope = self.sort_scope.take();
        let mut left_out = self.left_out.take();
        let after_create = self.after_create.take();
        // Not known while a subquery or a body in this clause is translated.
        let depth = self.plan_depth.replace(DepthBound::UNKNOWN);
        // A clause may walk the plan below it recursively (the variables it
        // binds): stop before that is too deep. A CREATE that joins the one
        // before makes the plan no deeper, and a check for each of thousands
        // would read every value created so far; one that does not join it is
        // checked in `translate_create_clause`.
        let may_join = after_create && matches!(clause, ast::Clause::Create(_));
        let mut depth = match &mut input {
            Some(input) if !may_join => depth.check(input)?,
            Some(_) => depth,
            None => DepthBound::default(),
        };
        let ends_a_with = matches!(
            clause,
            ast::Clause::OrderBy(_)
                | ast::Clause::Skip(_)
                | ast::Clause::Limit(_)
                | ast::Clause::Where(_)
        );
        if ends_a_with
            && let Some(scope) = &mut sort_scope
            && let Some(with) = &input
        {
            left_out = if scope.keeps_input {
                self.left_out_by(with)
            } else {
                std::mem::take(&mut scope.left_out)
            };
        }
        // After a WITH whose WHERE read variables it leaves out, a clause
        // other than ORDER BY, SKIP and LIMIT sees only the WITH's columns.
        let input = match (clause, input) {
            (ast::Clause::OrderBy(_) | ast::Clause::Skip(_) | ast::Clause::Limit(_), input) => {
                input
            }
            (_, Some(input)) => match self.with_columns.take() {
                Some(columns) => {
                    depth = depth.after(Some(DepthBound {
                        operators: 1,
                        expression: 1,
                    }));
                    Some(project_columns(input, columns))
                }
                None => Some(input),
            },
            (_, None) => None,
        };
        check_patterns_in_values(clause)?;
        if let (Some(names), Some(input)) = (&mut *self.after_call.borrow_mut(), &input) {
            *names = bound_names(input, self.call_scope.borrow().as_ref()).unwrap_or_default();
            self.call_imports.hide(names);
        }
        let plan = match clause {
            ast::Clause::Match(match_clause) => {
                (self.call_imports).matching(input, &self.call_scope, |input| {
                    self.translate_match(match_clause, input)
                })
            }
            ast::Clause::OptionalMatch(match_clause) => {
                self.translate_optional_match(match_clause, input)
            }
            ast::Clause::Where(where_clause) => {
                self.translate_where(where_clause, input, &left_out)
            }
            ast::Clause::With(with_clause) => self.translate_with(with_clause, input),
            ast::Clause::Return(return_clause) => self.translate_return(return_clause, input),
            ast::Clause::Unwind(unwind_clause) => self.translate_unwind(unwind_clause, input),
            ast::Clause::OrderBy(order_by) => {
                self.translate_order_by(order_by, input, sort_scope.as_ref())
            }
            ast::Clause::Skip(expr) => self.translate_skip(expr, input),
            ast::Clause::Limit(expr) => self.translate_limit(expr, input),
            ast::Clause::Create(create_clause) => {
                self.translate_create_clause(create_clause, input, after_create)
            }
            ast::Clause::Merge(merge_clause) => self.translate_merge(merge_clause, input),
            ast::Clause::Delete(delete_clause) => {
                self.write_clause(input, |input| self.translate_delete(delete_clause, input))
            }
            ast::Clause::Set(set_clause) => {
                self.write_clause(input, |input| self.translate_set(set_clause, input))
            }
            ast::Clause::Remove(remove_clause) => {
                self.write_clause(input, |input| self.translate_remove(remove_clause, input))
            }
            ast::Clause::Call(call) => self.translate_call_clause(call, input),
            ast::Clause::CallSubquery {
                query,
                scope,
                unions,
                union_all,
            } => self.translate_call_subquery(query, unions, *union_all, scope.as_deref(), input),
            ast::Clause::ForEach(foreach) => self.translate_foreach(foreach, input),
            ast::Clause::LoadCsv(load_csv) => Ok(self.translate_load_csv(load_csv, input)),
        };
        if !matches!(clause, ast::Clause::With(_) | ast::Clause::Return(_)) {
            self.sort_scope.replace(None);
        }
        if !ends_a_with {
            left_out.clear();
        }
        self.left_out.replace(left_out);
        self.after_create.set(matches!(
            clause,
            ast::Clause::Create(create_clause) if !create_reads_graph(create_clause)
        ));
        let plan = plan?;
        let depth = depth.after(levels_added(clause));
        debug_assert!(depth.holds(&plan), "{depth:?} is too low for {clause:?}");
        self.plan_depth.set(depth);
        Ok(plan)
    }

    /// The rows of the file join every incoming row, whose variables stay in
    /// scope, as GQL plans `LOAD DATA`. As the first clause it is the plan.
    fn translate_load_csv(
        &self,
        load_csv: &ast::LoadCsvClause,
        input: Option<LogicalOperator>,
    ) -> LogicalOperator {
        let load = LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: load_csv.with_headers,
            path: load_csv.path.clone(),
            variable: load_csv.variable.clone(),
            field_terminator: load_csv.field_terminator,
        };
        match input {
            None | Some(LogicalOperator::Empty) => LogicalOperator::LoadData(load),
            Some(input) => {
                self.call_imports.end(&load.variable);
                let row = self.bound_before(Some(&input));
                self.names.with_loaded_rows(input, row.as_ref(), load)
            }
        }
    }

    /// A call after other clauses runs once for each of their rows (an
    /// uncorrelated Apply, as GQL plans it): its rows join every incoming row,
    /// whose variables stay in scope. Its arguments are constants.
    fn translate_call_clause(
        &self,
        call: &ast::CallClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let arguments = call
            .arguments
            .iter()
            .map(|a| self.translate_expression(a))
            .collect::<Result<Vec<_>>>()?;

        let yield_items: Option<Vec<ProcedureYield>> = call.yield_items.as_ref().map(|items| {
            items
                .iter()
                .map(|item| ProcedureYield {
                    field_name: item.field_name.clone(),
                    alias: item.alias.clone(),
                })
                .collect()
        });
        if let Some(items) = &yield_items {
            let bound = input
                .as_ref()
                .and_then(|input| input.bound_variables(self.call_scope.borrow().as_ref()))
                .unwrap_or_default();
            ProcedureYield::check_names(items, &bound)?;
        } else {
            self.after_call.replace(Some(HashSet::new()));
        }

        let call_plan = LogicalOperator::CallProcedure(CallProcedureOp::new(
            call.procedure_name.clone(),
            arguments,
            yield_items,
        ));
        Ok(match input {
            None | Some(LogicalOperator::Empty) => call_plan,
            Some(input) => LogicalOperator::Apply(ApplyOp {
                input: Box::new(input),
                subplan: Box::new(call_plan),
                shared_variables: Vec::new(),
                optional: false,
                unit: false,
            }),
        })
    }

    /// Translates `CALL { subquery }` to an Apply operator.
    ///
    /// The subquery sees the outer variables its variable scope clause names
    /// (`CALL (a, b) { ... }`, all of them for `(*)`, none for `()`), or
    /// without one, the variables its importing `WITH` names. It starts from a
    /// `ParameterScan` of them, and they are recorded in
    /// `ApplyOp.shared_variables` so the planner can wire them through
    /// `ParameterState`. Parts joined by `UNION` each import their own; the
    /// Apply imports all of them, and each part's scan names its own. The
    /// imports stay in scope for the whole part: a later `WITH` passes them
    /// on whether it names them or not (see [`CallImports`]).
    fn translate_call_subquery(
        &self,
        inner: &ast::Query,
        unions: &[ast::Query],
        union_all: bool,
        scope: Option<&[String]>,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let outer_names = match &input {
            Some(outer) => bound_names(outer, self.call_scope.borrow().as_ref()),
            None => Some(HashSet::new()),
        };
        let mut shared_variables: Vec<String> = Vec::new();
        let mut parts = Vec::with_capacity(1 + unions.len());
        for part in std::iter::once(inner).chain(unions) {
            let (plan, imported) = self.translate_call_subquery_part(
                part,
                scope,
                input.as_ref(),
                outer_names.as_ref(),
                !unions.is_empty() && !union_all,
            )?;
            for name in imported {
                if !shared_variables.contains(&name) {
                    shared_variables.push(name);
                }
            }
            parts.push(plan);
        }
        if shared_variables.iter().any(|name| name == STAR) {
            shared_variables = vec![STAR.to_string()];
        }
        let sides = || std::iter::once(inner).chain(unions);
        let returning = sides().position(returns_rows);
        let subplan = if parts.len() == 1 {
            parts.remove(0)
        } else {
            // openCypher wants a RETURN on every side or on none: the variables
            // of a side without one are not its columns. Those of a side that is
            // the call of a procedure alone are
            if let Some(returning) = returning
                && let Some((bare, side)) = sides()
                    .enumerate()
                    .find(|(at, side)| !returns_rows(side) && !is_a_procedure_call(&parts[*at]))
            {
                if ends_in_a_procedure(side) {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        concat!(
                            "All UNION branches must return the same columns: a branch that ends ",
                            "in a procedure call after another clause, or with imported ",
                            "variables, needs a RETURN after its YIELD"
                        ),
                    )));
                }
                let named = branch_output_columns(&parts[returning])
                    .unwrap_or_else(|| vec![Some("*".to_string())]);
                return Err(if returning < bare {
                    branch_columns_differ("UNION", &named, &[])
                } else {
                    branch_columns_differ("UNION", &[], &named)
                });
            }
            check_branch_columns("UNION", &parts)?;
            let union = LogicalOperator::Union(UnionOp { inputs: parts });
            if union_all {
                union
            } else {
                wrap_distinct(union)
            }
        };

        // A CALL that comes first runs once, on one empty row. A body
        // without a final RETURN on any side (a unit subquery) runs for its
        // writes and passes each row on once, as it came in (openCypher).
        Ok(LogicalOperator::Apply(ApplyOp {
            input: Box::new(input.unwrap_or(LogicalOperator::Empty)),
            subplan: Box::new(subplan),
            shared_variables,
            optional: false,
            unit: returning.is_none(),
        }))
    }

    /// Translates one part of a `CALL` subquery (the whole body, or one side
    /// of a `UNION` in it): its plan and the outer variables it imports. The
    /// rows of a side are `compared` unless it is a `UNION ALL`.
    fn translate_call_subquery_part(
        &self,
        inner: &ast::Query,
        scope: Option<&[String]>,
        outer: Option<&LogicalOperator>,
        outer_names: Option<&HashSet<String>>,
        compared: bool,
    ) -> Result<(LogicalOperator, Vec<String>)> {
        let mut shared_variables = Vec::new();
        let mut clauses_iter = inner.clauses.iter();

        match scope {
            // After a scope clause, a WITH is an ordinary WITH. With no outer
            // row, `(*)` imports nothing, and named variables are reported as
            // undefined by the binder.
            Some(names) => {
                if outer.is_some() || names.iter().any(|name| name != STAR) {
                    shared_variables = names.to_vec();
                }
            }
            // Without one, an importing WITH names what the subquery sees and
            // is replaced by the ParameterScan.
            None => {
                if outer.is_some()
                    && let Some(ast::Clause::With(with_clause)) = inner.clauses.first()
                    && let Some(imported) =
                        self.importing_with(with_clause, inner.clauses.get(1))?
                {
                    shared_variables = imported;
                    clauses_iter.next();
                }
            }
        }
        let inner_plan = (!shared_variables.is_empty()).then(|| {
            LogicalOperator::ParameterScan(ParameterScanOp {
                columns: shared_variables.clone(),
            })
        });

        // Translate the remaining inner subquery clauses, which see the outer
        // row's variables through `WITH *`, and keep the imports in scope
        // after a `WITH` that leaves them out
        let mut imports = call_imports(&shared_variables, outer_names);
        let whole_row = shared_variables.first().is_some_and(|name| name == STAR);
        if whole_row && self.after_call.borrow().is_some() {
            // The columns of a CALL without YIELD, which the planner finds
            imports.push(format!("{HIDDEN_COLUMN}\u{2}"));
        }
        self.plan_depth.set(DepthBound::UNKNOWN);
        let translated = self.in_scope(outer_names.cloned(), whole_row, || {
            self.call_imports.within(imports, outer, || {
                let mut translated = Ok(inner_plan);
                for clause in clauses_iter {
                    translated =
                        translated.and_then(|plan| self.translate_clause(clause, plan).map(Some));
                }
                translated
            })
        });
        let mut inner_plan = translated?.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "CALL subquery requires at least one clause",
            ))
        })?;
        expand_subquery_return_star(&mut inner_plan, outer_names, &self.names, compared)?;
        Ok((inner_plan, shared_variables))
    }

    /// Runs `translate` for a body or a branch, whose clauses start from another row than the ones
    /// around it, and puts the state of those back. `names` are the variables around a body; it
    /// may read a column of a CALL without YIELD before it only when it takes the `whole_row`.
    fn in_scope<T>(
        &self,
        names: Option<HashSet<String>>,
        whole_row: bool,
        translate: impl FnOnce() -> T,
    ) -> T {
        let call_scope = self.call_scope.replace(names);
        let with_columns = self.with_columns.take();
        let after_call = (self.after_call).replace_with(|row| row.clone().filter(|_| whole_row));
        let imports = self.call_imports.names.borrow().clone();
        let translated = translate();
        self.call_imports.names.replace(imports);
        self.call_scope.replace(call_scope);
        self.with_columns.replace(with_columns);
        self.after_call.replace(after_call);
        translated
    }

    /// Reads the first `WITH` of a `CALL` subquery: the outer variables it
    /// imports (`*` for `WITH *`), or `None` when it names no variable and is
    /// an ordinary `WITH`. As in openCypher, an importing `WITH` only lists
    /// variables; an alias, an expression, `WHERE`, `DISTINCT`, or an
    /// `ORDER BY`, `SKIP` or `LIMIT` after it (the `next` clause) is an error
    /// (a second `WITH` can do those).
    fn importing_with(
        &self,
        with_clause: &ast::WithClause,
        next: Option<&ast::Clause>,
    ) -> Result<Option<Vec<String>>> {
        let mut imported = Vec::new();
        let mut names_variables = with_clause.is_wildcard;
        let mut only_names = true;
        if with_clause.is_wildcard {
            imported.push(STAR.to_string());
        }
        for item in &with_clause.items {
            match &item.expression {
                ast::Expression::Variable(name)
                    if item.alias.as_ref().is_none_or(|alias| alias == name) =>
                {
                    imported.push(name.clone());
                    names_variables = true;
                }
                expression => {
                    only_names = false;
                    let mut variables = HashSet::new();
                    collect_expression_variables(
                        &self.translate_expression(expression)?,
                        &mut variables,
                    );
                    names_variables |= !variables.is_empty();
                }
            }
        }
        if !names_variables {
            return Ok(None);
        }
        let not_allowed = if !only_names {
            Some("Aliasing or expressions are not supported.")
        } else if with_clause.where_clause.is_some() {
            Some("WHERE is not allowed.")
        } else if with_clause.distinct {
            Some("DISTINCT is not allowed.")
        } else {
            match next {
                Some(ast::Clause::OrderBy(_)) => Some("ORDER BY is not allowed."),
                Some(ast::Clause::Skip(_)) => Some("SKIP is not allowed."),
                Some(ast::Clause::Limit(_)) => Some("LIMIT is not allowed."),
                _ => None,
            }
        };
        if let Some(reason) = not_allowed {
            const IMPORTING_WITH: &str =
                "Importing WITH should consist only of simple references to outside variables.";
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!("{IMPORTING_WITH} {reason}"),
            )));
        }
        Ok(Some(imported))
    }

    /// Adds a write clause to `input` (see [`add_write_clause`]). In a
    /// `FOREACH` the clauses run in turn for each element of its list, not
    /// each for the whole list; without a clause before it, `translate` starts
    /// the plan or fails.
    fn write_clause(
        &self,
        input: Option<LogicalOperator>,
        translate: impl FnOnce(Option<LogicalOperator>) -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        match input {
            Some(input) if !self.in_foreach.get() => {
                add_write_clause(input, |input| translate(Some(input)))
            }
            input => translate(input),
        }
    }

    /// Translates `FOREACH (var IN list | clauses)`: for each row, the list is
    /// unwound and the update clauses run once per item, and the row then goes
    /// on once, as it came in (openCypher). The updates run as a unit Apply
    /// (see [`ApplyOp::unit`]) that imports every variable of the row: an
    /// empty or null list writes nothing and keeps the row, a longer one does
    /// not repeat it, and neither `var` nor what the updates bind is a
    /// variable after the `FOREACH`.
    fn translate_foreach(
        &self,
        foreach: &ast::ForEachClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // As the first clause it runs for the one row a query starts from,
        // which has no variables to import.
        let first = input.is_none();
        let input = input.unwrap_or(LogicalOperator::Empty);

        let list_expr = self.translate_expression(&foreach.list)?;

        // Unwind the list of the row the updates run for into one row per item
        let unwind_input = if first {
            LogicalOperator::Empty
        } else {
            LogicalOperator::ParameterScan(ParameterScanOp {
                columns: vec![STAR.to_string()],
            })
        };
        let unwind = LogicalOperator::Unwind(UnwindOp {
            input: Box::new(unwind_input),
            expression: list_expr,
            variable: foreach.variable.clone(),
            ordinality_var: None,
            offset_var: None,
        });

        // Chain the inner update clauses, which see the row's variables (a
        // nested FOREACH or CALL imports them through `*`)
        let outer_names = bound_names(&input, self.call_scope.borrow().as_ref());
        let enclosing_foreach = self.in_foreach.replace(true);
        self.plan_depth.set(DepthBound::UNKNOWN);
        let body = self.in_scope(outer_names, true, || {
            let mut body = Ok(unwind);
            for clause in &foreach.clauses {
                body = body.and_then(|plan| self.translate_clause(clause, Some(plan)));
            }
            body
        });
        self.in_foreach.set(enclosing_foreach);

        Ok(LogicalOperator::Apply(ApplyOp {
            input: Box::new(input),
            subplan: Box::new(body?),
            shared_variables: if first {
                Vec::new()
            } else {
                vec![STAR.to_string()]
            },
            optional: false,
            unit: true,
        }))
    }

    /// Extracts all named variables from a Cypher AST pattern.
    fn pattern_variables(pattern: &ast::Pattern) -> HashSet<String> {
        let mut vars = HashSet::new();
        match pattern {
            ast::Pattern::Node(node) => {
                if let Some(v) = &node.variable {
                    vars.insert(v.clone());
                }
            }
            ast::Pattern::Path(path) => {
                if let Some(v) = &path.start.variable {
                    vars.insert(v.clone());
                }
                for rel in &path.chain {
                    if let Some(v) = &rel.variable {
                        vars.insert(v.clone());
                    }
                    if let Some(v) = &rel.target.variable {
                        vars.insert(v.clone());
                    }
                }
            }
            ast::Pattern::NamedPath { name, pattern, .. } => {
                vars.insert(name.clone());
                vars.extend(Self::pattern_variables(pattern));
            }
        }
        vars
    }

    /// The variable of the node a pattern starts from, if it names one.
    fn pattern_start(pattern: &ast::Pattern) -> Option<&str> {
        match pattern {
            ast::Pattern::Node(node) => node.variable.as_deref(),
            ast::Pattern::Path(path) => path.start.variable.as_deref(),
            ast::Pattern::NamedPath { pattern, .. } => Self::pattern_start(pattern),
        }
    }

    /// Translates the comma-separated patterns of a MATCH (or of an OPTIONAL
    /// MATCH, a subquery's MATCH or a pattern comprehension), creating proper
    /// joins for shared variables instead of cross products, and binding each
    /// relationship once (see [`Self::relationships_to_compare`]).
    ///
    /// The first pattern receives `input` (to chain with prior clauses like
    /// UNWIND or an earlier MATCH). A later pattern goes on from the rows
    /// before it, or is translated on its own and joined to them on the
    /// variables it shares with them, the input's included (see
    /// [`comma_part_join_variables`]).
    fn translate_comma_patterns(
        &self,
        patterns: &[ast::Pattern],
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        if patterns.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Empty MATCH pattern",
            )));
        }
        let parts = patterns.iter().map(Self::pattern_variables);
        self.pattern_conditions.within(parts, || {
            let Some((named, edges, groups)) = self.relationships_to_compare(patterns) else {
                return self.translate_pattern_parts(patterns, input);
            };
            // The condition nests as deep as there are relationships: it is
            // built once the patterns are known not to be too long
            let plan = self.translate_pattern_parts(&named, input)?;
            Ok(match different_edges(&edges, &groups) {
                Some(unique) => wrap_filter(plan, unique),
                None => plan,
            })
        })
    }

    /// openCypher matches relationships isomorphically: a MATCH binds one
    /// relationship at most once, across all its patterns (openCypher 9,
    /// "Uniqueness"; TCK Match3 [15] and [16], Match4 [7]), as GQL's MATCH
    /// DIFFERENT EDGES does. The relationship patterns of `patterns` that may
    /// bind one relationship are compared once all are matched, a
    /// variable-length one by the list of its relationships; the hops of one
    /// variable-length relationship differ already, as its expand follows
    /// trails (see [`Self::translate_relationship`]).
    ///
    /// Returns the patterns with a name for each anonymous relationship that
    /// is compared, and what [`different_edges`] takes, or `None` when no two
    /// relationship patterns can bind one relationship (two of different types
    /// never do).
    fn relationships_to_compare(
        &self,
        patterns: &[ast::Pattern],
    ) -> Option<(Vec<ast::Pattern>, Vec<EdgeOccurrence>, Vec<Vec<usize>>)> {
        let mut edges: Vec<EdgeOccurrence> = patterns
            .iter()
            .flat_map(chain_of)
            .map(|rel| EdgeOccurrence {
                variable: rel.variable.clone().unwrap_or_default(),
                group: rel.length.is_some(),
                types: rel.types.clone(),
                may_be_null: false,
            })
            .collect();
        let groups = edges_to_compare(&edges, false);
        if groups.is_empty() {
            return None;
        }
        let mut named = patterns.to_vec();
        let mut relationships: Vec<&mut ast::RelationshipPattern> = named
            .iter_mut()
            .flat_map(relationship_patterns_mut)
            .collect();
        for &index in groups.iter().flatten() {
            if relationships[index].variable.is_none() {
                let name = self.unnamed_element();
                relationships[index].variable = Some(name.clone());
                edges[index].variable = name;
            }
        }
        Some((named, edges, groups))
    }

    /// Translates comma-separated patterns, creating proper joins for shared
    /// variables instead of cross products (see
    /// [`Self::translate_comma_patterns`]).
    fn translate_pattern_parts(
        &self,
        patterns: &[ast::Pattern],
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // Single pattern: fast path, no join logic needed
        if patterns.len() == 1 {
            return self.translate_pattern(&patterns[0], input);
        }

        // The variables the input binds, those of the outer row for a
        // subquery's `WITH *` included (none when they are not known here)
        let input_vars = input
            .as_ref()
            .and_then(|input| input.bound_variables(self.call_scope.borrow().as_ref()))
            .unwrap_or_default();

        // Multiple patterns: detect shared variables and create joins
        let pattern_vars: Vec<HashSet<String>> =
            patterns.iter().map(Self::pattern_variables).collect();

        let mut plan = self.pattern_conditions.part(&pattern_vars[0], || {
            self.translate_pattern(&patterns[0], input)
        })?;
        let mut bound_vars = pattern_vars[0].clone();

        for (index, pattern) in patterns.iter().enumerate().skip(1) {
            // A part may walk the parts before it recursively (the variables
            // they bind): stop before they are too deep. The filters of an
            // OPTIONAL MATCH still move to its join, so they do not count.
            crate::query::limits::check_optional_patterns_depth(&mut plan)?;
            let current_vars = &pattern_vars[index];
            let shared = comma_part_join_variables(
                current_vars,
                Self::pattern_start(pattern),
                &bound_vars,
                &input_vars,
            );

            // Shared variables: translate independently and inner join,
            // unless the part reads a value of the rows before it
            let waiting = self.pattern_conditions.waiting();
            let translate_part = |input: Option<LogicalOperator>| {
                self.pattern_conditions
                    .part(current_vars, || self.translate_pattern(pattern, input))
            };
            let right = if shared.is_empty() {
                None
            } else {
                Some(translate_part(None)?).filter(|right| {
                    !comma_part_reads_earlier_rows(right, current_vars, &bound_vars, &input_vars)
                })
            };

            if let Some(right) = right {
                let conditions = shared
                    .iter()
                    .map(|var| JoinCondition {
                        left: LogicalExpression::Variable(var.clone()),
                        right: LogicalExpression::Variable(var.clone()),
                    })
                    .collect();
                plan = LogicalOperator::Join(JoinOp {
                    left: Box::new(plan),
                    right: Box::new(right),
                    join_type: JoinType::Inner,
                    conditions,
                });
            } else {
                // Go on from the rows before: a cross product, or an expand
                // from the bound start
                self.pattern_conditions.forget_after(waiting);
                plan = translate_part(Some(plan))?;
            }

            bound_vars.extend(current_vars.iter().cloned());
        }

        Ok(plan)
    }

    fn translate_match(
        &self,
        match_clause: &ast::MatchClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        self.check_match_paths("MATCH", &match_clause.patterns, input.as_ref())?;
        self.translate_comma_patterns(&match_clause.patterns, input)
    }

    fn translate_optional_match(
        &self,
        match_clause: &ast::MatchClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // OPTIONAL MATCH uses LEFT JOIN semantics; one that comes first
        // joins one empty row, so no match is one row of nulls.
        let input = input.unwrap_or(LogicalOperator::Empty);
        self.check_match_paths("OPTIONAL MATCH", &match_clause.patterns, Some(&input))?;

        // Build the right side with proper shared variable joins
        let right = self.translate_comma_patterns(&match_clause.patterns, None)?;

        optional_join(input, right, self.call_scope.borrow().as_ref())
    }

    fn translate_pattern(
        &self,
        pattern: &ast::Pattern,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        match pattern {
            ast::Pattern::Node(node_pattern) => self.translate_node_pattern(node_pattern, input),
            ast::Pattern::Path(path_pattern) => self.translate_path_pattern(path_pattern, input),
            ast::Pattern::NamedPath {
                name,
                path_function,
                pattern,
            } => {
                // Check if this is a path function (shortestPath/allShortestPaths)
                if let Some(func) = path_function {
                    self.translate_shortest_path(name, *func, pattern, input)
                } else {
                    // Pass the path alias through to the inner pattern
                    self.translate_pattern_with_alias(pattern, input, Some(name.clone()))
                }
            }
        }
    }

    fn translate_node_pattern(
        &self,
        node: &ast::NodePattern,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let variable = node
            .variable
            .clone()
            .unwrap_or_else(|| self.unnamed_element());
        let label = node.labels.first().cloned();

        let mut plan = LogicalOperator::NodeScan(NodeScanOp {
            variable: variable.clone(),
            label,
            input: input.map(Box::new),
        });

        // Add hasLabel filters for additional labels (AND semantics).
        // First label is used in NodeScan for scan-time filtering; remaining
        // labels are checked via post-scan Filter.
        if let Some(predicate) = has_all_labels(&variable, extra_labels(node)) {
            plan = wrap_filter(plan, predicate);
        }

        // Add filter for inline properties (e.g., {city: 'NYC'})
        if !node.properties.is_empty() {
            let predicate = self.build_property_predicate(&variable, &node.properties)?;
            plan = self.with_condition(plan, predicate)?;
        }

        Ok(plan)
    }

    /// `plan` with a condition of the element it binds (see
    /// [`PatternConditions::place`]).
    fn with_condition(
        &self,
        plan: LogicalOperator,
        condition: LogicalExpression,
    ) -> Result<LogicalOperator> {
        self.pattern_conditions
            .place(plan, condition, self.call_scope.borrow().as_ref())
    }

    /// Builds a predicate expression for property filters like {name: 'Alix', city: 'NYC'}.
    ///
    /// Each entry is an equality, as in openCypher and ISO GQL: `{key: null}`
    /// compares the property with null, which is unknown, so it matches
    /// nothing (not the elements without the key).
    fn build_property_predicate(
        &self,
        variable: &str,
        properties: &[(String, ast::Expression)],
    ) -> Result<LogicalExpression> {
        let predicates = properties
            .iter()
            .map(|(prop_name, prop_value)| {
                let left = LogicalExpression::Property {
                    variable: variable.to_string(),
                    property: prop_name.clone(),
                };
                // An entry is the equality `variable.property = value` (ISO/IEC 39075 16.3
                // SR 21 h iii), so a null value finds nothing: it never meant "the key is absent".
                let right = self.translate_expression(prop_value)?;
                Ok(LogicalExpression::Binary {
                    left: Box::new(left),
                    op: BinaryOp::Eq,
                    right: Box::new(right),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        combine_with_and(predicates)
    }

    fn translate_path_pattern(
        &self,
        path: &ast::PathPattern,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        self.translate_path_pattern_with_alias(path, input, None)
    }

    fn translate_path_pattern_with_alias(
        &self,
        path: &ast::PathPattern,
        input: Option<LogicalOperator>,
        path_alias: Option<String>,
    ) -> Result<LogicalOperator> {
        crate::query::limits::check_path_length(path.chain.len())?;
        let mut plan = self.translate_node_pattern(&path.start, input)?;

        // A path variable on more than one relationship pattern binds the
        // path of all of them, which no single expand has: the hops are bound
        // one by one and the path is put together after them. On none, it
        // binds the path of the one node, which no expand binds either.
        let whole_path_alias = path_alias.clone().filter(|_| path.chain.len() != 1);
        let Some(alias) = whole_path_alias else {
            for rel in &path.chain {
                plan = self
                    .translate_relationship(rel, plan, path_alias.clone(), false)?
                    .0;
            }
            return Ok(plan);
        };

        let source = Self::get_last_variable(&plan)?;
        let mut hops = Vec::with_capacity(path.chain.len());
        for rel in &path.chain {
            // A variable-length hop has a path of its own, read for its
            // nodes and edges
            let segment = rel.length.is_some().then(|| self.unnamed_element());
            let (next, hop) = self.translate_relationship(rel, plan, segment, true)?;
            plan = next;
            hops.push(hop);
        }
        Ok(crate::query::translators::common::bind_whole_path(
            plan, &alias, &source, &hops,
        ))
    }

    /// Translates a pattern with an optional path alias.
    fn translate_pattern_with_alias(
        &self,
        pattern: &ast::Pattern,
        input: Option<LogicalOperator>,
        path_alias: Option<String>,
    ) -> Result<LogicalOperator> {
        match pattern {
            // A node alone under a path variable is a path of no relationships
            ast::Pattern::Node(node_pattern) if path_alias.is_some() => self
                .translate_path_pattern_with_alias(
                    &ast::PathPattern {
                        start: node_pattern.clone(),
                        chain: Vec::new(),
                        span: None,
                    },
                    input,
                    path_alias,
                ),
            ast::Pattern::Node(node_pattern) => self.translate_node_pattern(node_pattern, input),
            ast::Pattern::Path(path_pattern) => {
                self.translate_path_pattern_with_alias(path_pattern, input, path_alias)
            }
            ast::Pattern::NamedPath {
                name,
                path_function,
                pattern: inner,
            } => {
                // Use the outer path alias if none was passed, otherwise use the inner one
                let alias = path_alias.or_else(|| Some(name.clone()));
                if let Some(func) = path_function {
                    self.translate_shortest_path(name, *func, inner, input)
                } else {
                    self.translate_pattern_with_alias(inner, input, alias)
                }
            }
        }
    }

    fn translate_shortest_path(
        &self,
        path_alias: &str,
        path_function: ast::PathFunction,
        pattern: &ast::Pattern,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // Extract the path pattern from the inner pattern
        let path = match pattern {
            ast::Pattern::Path(p) => p,
            ast::Pattern::Node(_) => {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    "shortestPath requires a path pattern, not a node",
                )));
            }
            ast::Pattern::NamedPath { pattern: inner, .. } => {
                // Recursively get the path pattern
                if let ast::Pattern::Path(p) = inner.as_ref() {
                    p
                } else {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        "shortestPath requires a path pattern",
                    )));
                }
            }
        };

        // One relationship pattern between two node patterns: only the first
        // would be searched, and the nodes between them ignored
        let [rel] = path.chain.as_slice() else {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "shortestPath requires a pattern of exactly one relationship",
            )));
        };
        // The variables the input binds: a relationship variable among them
        // is the one relationship the path may take
        let bound = input
            .as_ref()
            .and_then(|input| input.bound_variables(self.call_scope.borrow().as_ref()))
            .unwrap_or_default();

        let source_var = path
            .start
            .variable
            .clone()
            .unwrap_or_else(|| self.unnamed_element());
        let target_var = rel
            .target
            .variable
            .clone()
            .unwrap_or_else(|| self.unnamed_element());

        // A property map of an end holds for all paths between two ends, or
        // for none, so it cannot read what differs between them
        let own: HashMap<_, _> = rel
            .variable
            .iter()
            .filter(|name| !bound.contains(*name))
            .map(String::as_str)
            .chain([path_alias])
            .map(|name| {
                let message = format!(
                    "a shortestPath with a property map on an end that reads '{name}', which \
                     differs between its paths, is not supported"
                );
                (name.to_string(), message)
            })
            .collect();

        let scan_end = |node: &ast::NodePattern, variable: &String, input: Option<_>| {
            let mut plan = LogicalOperator::NodeScan(NodeScanOp {
                variable: variable.clone(),
                label: node.labels.first().cloned(),
                input: input.map(Box::new),
            });
            if let Some(predicate) = has_all_labels(variable, extra_labels(node)) {
                plan = wrap_filter(plan, predicate);
            }
            for (key, value) in &node.properties {
                let filter_expr = LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Property {
                        variable: variable.clone(),
                        property: key.clone(),
                    }),
                    op: BinaryOp::Eq,
                    right: Box::new(self.translate_expression(value)?),
                };
                plan = self.with_condition(plan, filter_expr)?;
            }
            Ok(plan)
        };
        let mut plan = self.pattern_conditions.refusing(&own, || {
            let source = scan_end(&path.start, &source_var, input)?;
            scan_end(&rel.target, &target_var, Some(source))
        })?;

        let direction = match rel.direction {
            ast::Direction::Outgoing => ExpandDirection::Outgoing,
            ast::Direction::Incoming => ExpandDirection::Incoming,
            ast::Direction::Undirected => ExpandDirection::Both,
        };

        let edge_types = rel.types.clone();
        let selection = match path_function {
            ast::PathFunction::AllShortestPaths => PathSelection::ShortestGroups(1),
            ast::PathFunction::ShortestPath => PathSelection::Shortest(1),
        };
        // The path must fit the relationship's length: `[*]` needs at least
        // one hop, and a relationship without `*` is a single hop.
        let (min_hops, max_hops) = hop_bounds(rel);
        let quantified = rel.length.is_some();

        // The relationship variable binds the relationships of each path,
        // unless the input bound it: the path then takes that relationship.
        // Its property map and WHERE hold for every relationship of the path,
        // so the search checks them.
        let bound_edge = rel.variable.as_ref().filter(|name| bound.contains(*name));
        let candidate = match (&rel.variable, bound_edge) {
            (Some(name), None) => name.clone(),
            _ => self.unnamed_element(),
        };
        let mut conditions = Vec::new();
        if let Some(name) = bound_edge {
            conditions.push(LogicalExpression::Binary {
                left: Box::new(LogicalExpression::Id(candidate.clone())),
                op: BinaryOp::Eq,
                right: Box::new(LogicalExpression::Id(name.clone())),
            });
        }
        if !rel.properties.is_empty() {
            conditions.push(self.build_property_predicate(&candidate, &rel.properties)?);
        }
        if let Some(where_expr) = &rel.where_clause {
            conditions.push(self.translate_expression(where_expr)?);
        }
        let edge_condition = conditions
            .into_iter()
            .reduce(|left, right| LogicalExpression::Binary {
                left: Box::new(left),
                op: BinaryOp::And,
                right: Box::new(right),
            })
            .map(|predicate| ShortestPathCondition {
                variable: candidate,
                predicate,
            });
        // The search checks it before anything the MATCH binds after the search
        if let Some(condition) = &edge_condition {
            let mut read = HashSet::new();
            condition_reads(&condition.predicate, &mut read);
            if let Some(name) = self.pattern_conditions.not_bound(&read, |name| {
                bound.contains(name)
                    || [&condition.variable, &source_var, &target_var]
                        .iter()
                        .any(|known| *known == name)
            }) {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Unsupported,
                    format!(
                        "a shortestPath with a relationship pattern that reads '{name}', which \
                         the MATCH binds after the search, is not supported"
                    ),
                )));
            }
        }
        let edge_variable = rel.variable.clone().filter(|_| bound_edge.is_none());
        // A shortest path of at least one relationship from a node to itself
        // is no path: a pattern uses a relationship once, so the walk back
        // over the one it came along does not count, and a shortest path
        // joins two ends rather than finding a cycle. The search does not
        // start for such a row.
        if min_hops >= 1 {
            plan = wrap_filter(
                plan,
                LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Id(source_var.clone())),
                    op: BinaryOp::Ne,
                    right: Box::new(LogicalExpression::Id(target_var.clone())),
                },
            );
        }

        plan = LogicalOperator::ShortestPath(ShortestPathOp {
            input: Box::new(plan),
            source_var,
            target_var,
            edge_types,
            direction,
            path_alias: path_alias.to_string(),
            selection,
            path_mode: PathMode::Walk,
            binds_target: false,
            min_hops,
            max_hops,
            edge_variable,
            quantified,
            edge_condition,
            steps: Vec::new(),
        });

        Ok(plan)
    }

    /// Translates the relationship pattern `rel` after `input`, with the
    /// path alias `path_alias` on its expand. Returns the plan and the hop it
    /// binds; with `name_edge` an anonymous relationship gets a variable, so
    /// that the hop names its edge.
    fn translate_relationship(
        &self,
        rel: &ast::RelationshipPattern,
        input: LogicalOperator,
        path_alias: Option<String>,
        name_edge: bool,
    ) -> Result<(LogicalOperator, crate::query::translators::common::PathHop)> {
        let from_variable = Self::get_last_variable(&input)?;
        // An edge with a property map needs a variable to filter on, even when
        // the pattern leaves it anonymous: `-[:T {w: 1}]->`, `-[*1..2 {w: 1}]->`.
        let edge_variable = rel
            .variable
            .clone()
            .or_else(|| (!rel.properties.is_empty() || name_edge).then(|| self.unnamed_element()));
        let edge_variable_for_filter = edge_variable.clone();
        let edge_types = rel.types.clone();
        let to_variable = rel
            .target
            .variable
            .clone()
            .unwrap_or_else(|| self.unnamed_element());

        let direction = match rel.direction {
            ast::Direction::Outgoing => ExpandDirection::Outgoing,
            ast::Direction::Incoming => ExpandDirection::Incoming,
            ast::Direction::Undirected => ExpandDirection::Both,
        };

        let (min_hops, max_hops) = hop_bounds(rel);
        // An empty range (`*3..1`, `*..0`) matches no path, as openCypher
        // defines it (TCK Match5, "empty interval"). The expand would read
        // its upper bound as its lower one, so it gets no rows to start
        // from and never walks.
        let input = if max_hops.is_some_and(|max| max < min_hops) {
            wrap_filter(input, LogicalExpression::Literal(Value::Bool(false)))
        } else {
            input
        };

        // A property map or an inline WHERE on a variable-length edge must
        // hold for every hop, so it is checked over the path's edges; that
        // needs a path column.
        let per_hop_properties =
            rel.length.is_some() && (!rel.properties.is_empty() || rel.where_clause.is_some());
        let path_alias = if per_hop_properties {
            path_alias.or_else(|| Some(self.unnamed_element()))
        } else {
            path_alias
        };
        let property_path = path_alias.clone();

        // Detect cycle pattern: (s)-[*]->(s) where source == target variable.
        // The expand must use a temporary target, then filter for equality.
        let is_cycle = to_variable == from_variable;
        let expand_target = if is_cycle {
            self.unnamed_element()
        } else {
            to_variable.clone()
        };

        let expand = LogicalOperator::Expand(ExpandOp {
            quantified: rel.length.is_some(),
            from_variable,
            to_variable: expand_target.clone(),
            edge_variable,
            direction,
            edge_types,
            min_hops,
            max_hops,
            input: Box::new(input),
            path_alias,
            // A variable-length relationship takes a relationship once
            // (openCypher 9, relationship uniqueness): its hops form a
            // trail, which ends on its own without the cap of a walk
            path_mode: if rel.length.is_some() {
                PathMode::Trail
            } else {
                PathMode::Walk
            },
        });

        // For cycle patterns, enforce that expanded target == original source
        let expand = if is_cycle {
            wrap_filter(
                expand,
                LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Variable(expand_target)),
                    op: BinaryOp::SameElement,
                    right: Box::new(LogicalExpression::Variable(to_variable.clone())),
                },
            )
        } else {
            expand
        };

        let mut result = match has_all_labels(&to_variable, &rel.target.labels) {
            Some(predicate) => wrap_filter(expand, predicate),
            None => expand,
        };

        // Apply property filters on the edge: -[r {since: 2020}]->
        if !rel.properties.is_empty()
            && let Some(ref ev) = edge_variable_for_filter
        {
            let predicate = match property_path.clone().filter(|_| per_hop_properties) {
                // `all(e IN edges(path) WHERE e.k = v ...)`: the edge column of a
                // variable-length expand only holds the last hop.
                Some(path) => {
                    let hop = self.next_anon_var();
                    crate::query::translators::common::every_edge_matches(
                        path,
                        hop.clone(),
                        self.build_property_predicate(&hop, &rel.properties)?,
                    )
                }
                None => self.build_property_predicate(ev, &rel.properties)?,
            };
            result = self.with_condition(result, predicate)?;
        }

        // Apply inline WHERE clause from relationship pattern: -[r WHERE expr]->.
        // On a variable-length edge it holds for each edge, its variable then
        // the one edge (as Neo4j 5 reads it): `all(r IN edges(path) WHERE
        // expr)`; after the pattern `r` is the list of the edges.
        if let Some(where_expr) = &rel.where_clause {
            let predicate = self.translate_expression(where_expr)?;
            let predicate = match (
                property_path.clone().filter(|_| per_hop_properties),
                &edge_variable_for_filter,
            ) {
                (Some(path), Some(edge)) => crate::query::translators::common::every_edge_matches(
                    path,
                    edge.clone(),
                    predicate,
                ),
                _ => predicate,
            };
            result = self.with_condition(result, predicate)?;
        }

        // Apply property filters on the target node: ()-[r]->(o {id: "X"})
        if !rel.target.properties.is_empty() {
            let predicate = self.build_property_predicate(&to_variable, &rel.target.properties)?;
            result = self.with_condition(result, predicate)?;
        }

        let hop = crate::query::translators::common::PathHop {
            edge: edge_variable_for_filter.unwrap_or_default(),
            target: to_variable,
            segment: property_path.filter(|_| rel.length.is_some()),
        };
        Ok((result, hop))
    }

    /// The variables `with`, the plan of a WITH that does not aggregate (a
    /// DISTINCT not yet put on it), reads its rows with and does not pass on.
    /// None where its input's variables are not known here.
    fn left_out_by(&self, with: &LogicalOperator) -> HashSet<String> {
        let imports = self.call_scope.borrow();
        let bound = super::common::with_input(with)
            .and_then(|input| input.bound_variables(imports.as_ref()));
        let columns = match self.with_columns.borrow().as_ref() {
            Some(columns) => Some(columns.iter().cloned().collect()),
            None => with.bound_variables(imports.as_ref()),
        };
        match (bound, columns) {
            (Some(bound), Some(columns)) => &bound - &columns,
            _ => HashSet::new(),
        }
    }

    /// Filters the rows by a WHERE. `left_out` holds the variables of a WITH
    /// before it that only an ORDER BY, SKIP or LIMIT still reads.
    ///
    /// # Errors
    ///
    /// A subquery or pattern that names a variable in `left_out`: it would be
    /// a new variable there, which matches rows the statement does not mean.
    fn translate_where(
        &self,
        where_clause: &ast::WhereClause,
        input: Option<LogicalOperator>,
        left_out: &HashSet<String>,
    ) -> Result<LogicalOperator> {
        let input = input.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "WHERE requires input",
            ))
        })?;
        let predicate = self.translate_predicate(&where_clause.predicate)?;
        if !left_out.is_empty() && super::common::has_subquery(&predicate) {
            let named = super::common::subquery_reads(&predicate).unwrap_or_else(|| {
                let mut names = HashSet::new();
                crate::query::planner::lpg::subquery::expression_names(&predicate, &mut names);
                names
            });
            if let Some(name) = named.intersection(left_out).min() {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    format!(
                        "Undefined variable '{name}': the WITH before this WHERE does not pass \
                         it on. Add it to the WITH, or put the WHERE before the ORDER BY, SKIP \
                         or LIMIT"
                    ),
                )));
            }
        }

        // When the input is a LeftJoin (from OPTIONAL MATCH), classify the
        // predicate so right-side references become join conditions rather
        // than post-filters (which would incorrectly eliminate NULL rows).
        if let LogicalOperator::LeftJoin(left_join) = input {
            Ok(build_left_join_with_predicates(
                left_join,
                Some(predicate),
                self.call_scope.borrow().as_ref(),
            ))
        } else {
            Ok(wrap_filter(input, predicate))
        }
    }

    fn translate_with(
        &self,
        with_clause: &ast::WithClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // WITH can work with or without prior input (e.g., standalone WITH [1,2,3] AS nums)
        // If there's no input, use Empty which produces a single row for projection evaluation
        let input = input.unwrap_or(LogicalOperator::Empty);

        if with_clause.items.iter().any(|item| {
            item.alias.is_none() && !matches!(item.expression, ast::Expression::Variable(_))
        }) {
            return Err(super::common::unaliased_with_expression());
        }

        // In a CALL body, the imports this WITH leaves out pass on too.
        let projected: Vec<(String, bool)> = with_clause
            .items
            .iter()
            .filter_map(|item| match (&item.alias, &item.expression) {
                (Some(alias), ast::Expression::Variable(name)) => {
                    Some((alias.clone(), alias == name))
                }
                (Some(alias), _) => Some((alias.clone(), false)),
                (None, ast::Expression::Variable(name)) => Some((name.clone(), true)),
                (None, _) => None,
            })
            .collect();

        let given: Vec<&String> = projected.iter().map(|(name, _)| name).collect();

        // Check if WITH contains aggregate functions (e.g. WITH collect(n) AS people)
        let has_aggregates = with_clause
            .items
            .iter()
            .any(|item| contains_aggregate(&item.expression));

        // WITH *: all variables pass through unchanged, with the items after
        // the `*` added. With an aggregate the `*` names the grouping keys.
        let star_items;
        let items = if !with_clause.is_wildcard {
            &with_clause.items
        } else if has_aggregates {
            star_items = self.star_items("WITH", &with_clause.items, &input)?;
            &star_items
        } else {
            self.call_imports.left_out(&projected);
            let mut plan = if with_clause.items.is_empty() {
                input
            } else {
                self.project_after_star("WITH", &with_clause.items, input)?
            };

            if let Some(where_clause) = &with_clause.where_clause {
                let predicate = self.with_names(&given, &where_clause.predicate)?;
                plan = wrap_filter(plan, self.lower_pattern_comprehensions(predicate));
            }

            if with_clause.distinct {
                plan = self.names.distinct_star(plan);
            }

            self.sort_scope.replace(Some(SortScope {
                clause: "WITH",
                aggregating: false,
                distinct: with_clause.distinct,
                items: None,
                keeps_input: false,
                left_out: HashSet::new(),
            }));
            return Ok(plan);
        };

        // The items still read the imports the WITH gives another value.
        let missing;
        let mut plan = if has_aggregates {
            let mut subqueries = SubqueryKeys::new(&self.names);
            let (mut aggregates, group_by, mut post_return) =
                self.extract_aggregates_and_groups_from_items(items, &mut subqueries)?;
            subqueries.name_aggregates_apart(
                &group_by,
                &mut post_return,
                &mut aggregates,
                &|place| is_aggregate_call(&items[place].expression),
                &|| input.bound_variables(self.call_scope.borrow().as_ref()),
            );
            let imports_read = super::common::resolve_implicitly_grouped(
                "WITH",
                &mut post_return,
                &group_by,
                &aggregates,
                &self.call_imports,
                &subqueries,
                || input.bound_variables(self.call_scope.borrow().as_ref()),
            )?;
            missing = self.call_imports.left_out(&projected);
            let input = self.lift_aggregate_pattern_comprehensions(
                input,
                &mut aggregates,
                subqueries.expressions_mut(),
            )?;
            let input = subqueries.below(input);

            let agg_op = super::common::with_imports(
                LogicalOperator::Aggregate(AggregateOp {
                    group_by,
                    aggregates,
                    input: Box::new(input),
                    having: None,
                }),
                imports_read,
                true,
            );

            let projections = post_return
                .into_iter()
                .map(|item| Projection {
                    expression: item.expression,
                    alias: item.alias,
                })
                .collect();
            LogicalOperator::Project(ProjectOp {
                projections,
                input: Box::new(agg_op),
                pass_through_input: false,
                group_variables: Vec::new(),
            })
        } else {
            missing = self.call_imports.left_out(&projected);
            let mut projections: Vec<Projection> = items
                .iter()
                .map(|item| {
                    Ok(Projection {
                        expression: self.translate_expression(&item.expression)?,
                        alias: item.alias.clone(),
                    })
                })
                .collect::<Result<_>>()?;
            let input = self.lift_pattern_comprehensions(
                input,
                projections.iter_mut().map(|p| &mut p.expression),
            )?;

            LogicalOperator::Project(ProjectOp {
                projections,
                input: Box::new(input),
                pass_through_input: false,
                group_variables: Vec::new(),
            })
        };
        plan = with_imports(plan, missing, has_aggregates);
        // Before its WHERE, which keeps some of them for itself.
        let left_out = if with_clause.distinct && !has_aggregates {
            self.left_out_by(&plan)
        } else {
            HashSet::new()
        };

        if let Some(where_clause) = &with_clause.where_clause {
            let predicate = self.with_names(&given, &where_clause.predicate)?;
            let predicate = self.lower_pattern_comprehensions(predicate);
            plan = if has_aggregates {
                super::common::check_condition_reads_projection(
                    &predicate,
                    &plan,
                    &self.call_imports,
                    self.call_scope.borrow().as_ref(),
                )?;
                wrap_filter(plan, predicate)
            } else {
                self.filter_keeping_input(plan, predicate, items, with_clause.distinct)?
            };
        }

        if with_clause.distinct {
            plan = wrap_distinct(plan);
        }

        self.sort_scope.replace(Some(SortScope {
            clause: "WITH",
            aggregating: has_aggregates,
            distinct: with_clause.distinct,
            items: Some(items.clone()),
            keeps_input: !has_aggregates && !with_clause.distinct,
            left_out,
        }));
        Ok(plan)
    }

    /// The items of a projection `*` followed by `items` that aggregates
    /// (`WITH *, count(*) AS c`): the variables of `input` in name order,
    /// then `items`. `clause` is `WITH` or `RETURN`, for messages.
    fn star_items(
        &self,
        clause: &str,
        items: &[ast::ProjectionItem],
        input: &LogicalOperator,
    ) -> Result<Vec<ast::ProjectionItem>> {
        let Some(bound) = input.bound_variables(self.call_scope.borrow().as_ref()) else {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                format!(
                    "{clause} * with an aggregate cannot tell which variables are in scope \
                     here: name them"
                ),
            )));
        };
        let repeated = input.repeated_columns(self.call_scope.borrow().as_ref());
        super::common::check_no_repeated_column(clause, &repeated)?;
        let mut names: Vec<String> = bound
            .iter()
            .filter(|name| self.names.is_in_star(name))
            .cloned()
            .collect();
        names.sort_unstable();
        for item in items {
            star_item_name(clause, item, Some(&bound))?;
        }
        Ok(names
            .into_iter()
            .map(|name| ast::ProjectionItem {
                expression: ast::Expression::Variable(name),
                alias: None,
                span: None,
            })
            .chain(items.iter().cloned())
            .collect())
    }

    /// `*` followed by `items` in a projection that does not aggregate
    /// (`WITH *, r.years AS y`): a projection that passes every column of
    /// `input` on and adds the items. `clause` is `WITH` or `RETURN`.
    fn project_after_star(
        &self,
        clause: &str,
        items: &[ast::ProjectionItem],
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let bound = input.bound_variables(self.call_scope.borrow().as_ref());
        let mut projections: Vec<Projection> = Vec::with_capacity(items.len());
        for item in items {
            let expression = self.translate_expression(&item.expression)?;
            let name = star_item_name(clause, item, bound.as_ref())?.unwrap_or_else(|| {
                crate::query::planner::common::expression_to_string(&expression)
            });
            if projections
                .iter()
                .any(|projection| projection.alias.as_deref() == Some(name.as_str()))
            {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    format!("{clause} *, ...: the column {name} is already one of the items"),
                )));
            }
            projections.push(Projection {
                expression,
                alias: Some(name),
            });
        }
        // Pattern comprehensions collect into columns of their own, which
        // the projection passes on with the others
        let input = self.lift_pattern_comprehensions(
            input,
            projections
                .iter_mut()
                .map(|projection| &mut projection.expression),
        )?;
        Ok(LogicalOperator::Project(ProjectOp {
            projections,
            input: Box::new(input),
            pass_through_input: true,
            group_variables: Vec::new(),
        }))
    }

    fn translate_unwind(
        &self,
        unwind_clause: &ast::UnwindClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // UNWIND can work with or without prior input
        // If there's no input, create an implicit single row (Empty with one result)
        let input = input.unwrap_or(LogicalOperator::Empty);

        let expression = self.translate_expression(&unwind_clause.expression)?;
        self.call_imports.end(&unwind_clause.variable);

        Ok(LogicalOperator::Unwind(UnwindOp {
            expression,
            variable: unwind_clause.variable.clone(),
            ordinality_var: None,
            offset_var: None,
            input: Box::new(input),
        }))
    }

    fn translate_merge_statement(&self, merge: &ast::MergeClause) -> Result<LogicalPlan> {
        let op = self.translate_merge(merge, None)?;
        Ok(LogicalPlan::new(no_result(op)))
    }

    fn translate_merge(
        &self,
        merge_clause: &ast::MergeClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let pattern = &merge_clause.pattern;
        check_created_names("MERGE", std::slice::from_ref(pattern), || {
            self.bound_before(input.as_ref())
        })?;

        // Check if this is a relationship (path) pattern
        let path = match pattern {
            ast::Pattern::Path(path) if !path.chain.is_empty() => Some(path),
            ast::Pattern::NamedPath { pattern: inner, .. } => match inner.as_ref() {
                ast::Pattern::Path(path) if !path.chain.is_empty() => Some(path),
                _ => None,
            },
            _ => None,
        };

        // The node MERGE operator sets properties of its own node only, by
        // key from a map literal: a `SET n = {...}` (which replaces every
        // property), a `SET n += m` of another map or a SET of another
        // variable goes through the whole-pattern plan, whose SET is the SET
        // clause's.
        let set_items = merge_clause
            .on_create
            .iter()
            .chain(&merge_clause.on_match)
            .flat_map(|set| &set.items);
        let node_variable = Self::pattern_start(pattern);
        let sets_like_a_clause = set_items.into_iter().any(|item| match item {
            ast::SetItem::AllProperties { .. } => true,
            ast::SetItem::MergeProperties {
                variable,
                properties,
            } => {
                Some(variable.as_str()) != node_variable
                    || !matches!(properties, ast::Expression::Map(_))
            }
            ast::SetItem::Property { variable, .. } | ast::SetItem::Labels { variable, .. } => {
                Some(variable.as_str()) != node_variable
            }
        });
        // A path variable is bound by the whole-pattern plan only, also on a
        // node alone
        let names_a_path = matches!(pattern, ast::Pattern::NamedPath { .. });
        if path.is_some() || names_a_path || sets_like_a_clause {
            return self.translate_merge_pattern(merge_clause, input);
        }
        let input = input.unwrap_or(LogicalOperator::Empty);

        // Node-only MERGE
        let node = match pattern {
            ast::Pattern::Node(n) => n,
            ast::Pattern::Path(path) => &path.start,
            ast::Pattern::NamedPath { pattern: inner, .. } => match inner.as_ref() {
                ast::Pattern::Node(n) => n,
                ast::Pattern::Path(path) => &path.start,
                _ => {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        "MERGE NamedPath must contain a node or path",
                    )));
                }
            },
        };

        let variable = node
            .variable
            .clone()
            .unwrap_or_else(|| self.unnamed_element());
        let labels: Vec<String> = node.labels.clone();

        let match_properties: Vec<(String, LogicalExpression)> = node
            .properties
            .iter()
            .map(|(k, v)| Ok((k.clone(), self.translate_expression(v)?)))
            .collect::<Result<Vec<_>>>()?;

        let (on_create, on_create_labels) = self.merge_actions(
            merge_clause.on_create.as_ref(),
            "ON CREATE",
            &variable,
            true,
        )?;
        let (on_match, on_match_labels) =
            self.merge_actions(merge_clause.on_match.as_ref(), "ON MATCH", &variable, true)?;

        Ok(LogicalOperator::Merge(MergeOp {
            index_hint: None,
            variable,
            labels,
            match_properties,
            on_create,
            on_match,
            on_create_labels,
            on_match_labels,
            input: Box::new(input),
        }))
    }

    /// Translates the MERGE of a pattern with relationships: for each input
    /// row it matches the whole pattern, or when nothing matches creates all
    /// of it, as openCypher defines MERGE. Variables bound before are reused,
    /// never created; every other node and relationship of the pattern is
    /// matched or created with the rest. `ON MATCH SET` runs on each match,
    /// `ON CREATE SET` on what was created.
    ///
    /// The plan is a correlated subquery over the bound variables, as
    /// `CALL (bound) { MATCH pattern ... RETURN new }` with an `OTHERWISE` of
    /// `CREATE pattern ... RETURN new`: both branches return the pattern's
    /// other variables, so the rows that follow see them either way.
    fn translate_merge_pattern(
        &self,
        merge_clause: &ast::MergeClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let semantic =
            |message: &str| Error::from(QueryError::new(QueryErrorKind::Semantic, message));
        // A node alone is a path of no relationships.
        let alone = |node: &ast::NodePattern| ast::PathPattern {
            start: node.clone(),
            chain: Vec::new(),
            span: None,
        };
        let (path_name, path) = match &merge_clause.pattern {
            ast::Pattern::Path(path) => (None, path.clone()),
            ast::Pattern::Node(node) => (None, alone(node)),
            ast::Pattern::NamedPath {
                name,
                path_function: None,
                pattern,
            } => match pattern.as_ref() {
                ast::Pattern::Path(path) => (Some(name.clone()), path.clone()),
                ast::Pattern::Node(node) => (Some(name.clone()), alone(node)),
                ast::Pattern::NamedPath { .. } => {
                    return Err(semantic("MERGE NamedPath must contain a path"));
                }
            },
            ast::Pattern::NamedPath { .. } => {
                return Err(semantic(
                    "MERGE cannot use shortestPath or allShortestPaths",
                ));
            }
        };
        for rel in &path.chain {
            match rel.types.as_slice() {
                [_] => {}
                [] => {
                    return Err(semantic(
                        "MERGE relationship pattern requires a relationship type",
                    ));
                }
                types => {
                    return Err(semantic(&format!(
                        "MERGE gives a relationship one type: :{} names alternatives, which only \
                         a pattern to match can have",
                        types.join("|")
                    )));
                }
            }
            if rel.length.is_some() {
                return Err(semantic(
                    "MERGE cannot merge a variable-length relationship",
                ));
            }
            if rel.where_clause.is_some() {
                return Err(semantic(
                    "MERGE cannot have a WHERE inside a relationship pattern",
                ));
            }
        }

        // Every element gets a name, so both branches return the same columns
        // and a match of several relationships gives a row each.
        let mut path = path;
        let name = |variable: &mut Option<String>| {
            variable
                .get_or_insert_with(|| self.unnamed_element())
                .clone()
        };
        let mut elements = vec![name(&mut path.start.variable)];
        for rel in &mut path.chain {
            elements.push(name(&mut rel.variable));
            elements.push(name(&mut rel.target.variable));
        }

        let mut outer_names = match &input {
            Some(outer) => outer
                .bound_variables(self.call_scope.borrow().as_ref())
                .ok_or_else(|| {
                    Error::from(QueryError::unsupported(
                        "MERGE cannot tell which variables the rows before it bind here; name \
                         them in a WITH before the MERGE",
                    ))
                })?,
            None => HashSet::new(),
        };
        // What the MERGE binds: the pattern's elements the row does not hold.
        let mut new: Vec<String> = Vec::new();
        for element in elements.into_iter().chain(path_name.clone()) {
            if !outer_names.contains(&element) && !new.contains(&element) {
                new.push(element);
            }
        }
        let input = super::common::hold_volatile_values(
            input.unwrap_or(LogicalOperator::Empty),
            &mut outer_names,
            merge_clause.on_create.is_some() || merge_clause.on_match.is_some(),
            std::iter::once(&mut path.start.properties).chain(
                (path.chain.iter_mut())
                    .flat_map(|rel| [&mut rel.properties, &mut rel.target.properties]),
            ),
            &self.names,
            ast::Expression::Variable,
            |value| self.translate_expression(value),
        )?;

        let named = |path: ast::PathPattern| match &path_name {
            Some(name) => ast::Pattern::NamedPath {
                name: name.clone(),
                path_function: None,
                pattern: Box::new(ast::Pattern::Path(path)),
            },
            None => ast::Pattern::Path(path),
        };
        // What the create branch claims (see
        // `claim_merge_pattern`): the nodes in path order, and each
        // relationship with whether it matches either way.
        let claim_nodes: Vec<String> = std::iter::once(&path.start)
            .chain(path.chain.iter().map(|rel| &rel.target))
            .filter_map(|node| node.variable.clone())
            .collect();
        let claim_relationships: Vec<(String, bool)> = path
            .chain
            .iter()
            .filter_map(|rel| {
                let either = rel.direction == ast::Direction::Undirected;
                rel.variable.clone().map(|variable| (variable, either))
            })
            .collect();
        // An undirected relationship is matched either way and created from
        // left to right.
        let mut created = path.clone();
        for rel in &mut created.chain {
            if rel.direction == ast::Direction::Undirected {
                rel.direction = ast::Direction::Outgoing;
            }
        }
        let returned = ast::Clause::Return(ast::ReturnClause {
            distinct: false,
            items: ast::ReturnItems::Explicit(
                new.iter()
                    .map(|variable| ast::ProjectionItem {
                        expression: ast::Expression::Variable(variable.clone()),
                        alias: None,
                        span: None,
                    })
                    .collect(),
            ),
            span: None,
        });
        let branch = |first: Vec<ast::Clause>, set: Option<&ast::SetClause>| ast::Query {
            clauses: first
                .into_iter()
                .chain(set.cloned().map(ast::Clause::Set))
                .chain(std::iter::once(returned.clone()))
                .collect(),
            span: None,
        };
        // A null in a MERGE pattern matches an absent or null property, as the MERGE operators
        // match it (an insert stores no null); a pattern's property map compares by equality,
        // which a null never meets, so those entries become conditions of the match.
        let (matching, null_keys) = merge_match_entries(path);
        let mut match_clauses = vec![ast::Clause::Match(ast::MatchClause {
            patterns: vec![named(matching)],
            span: None,
        })];
        if let Some(predicate) = null_keys {
            match_clauses.push(ast::Clause::Where(ast::WhereClause {
                predicate,
                span: None,
            }));
        }
        let matched = branch(match_clauses, merge_clause.on_match.as_ref());
        // CREATE binds no path: the path variable is matched through the
        // elements it just created, every one of them bound.
        let mut create_clauses = vec![ast::Clause::Create(ast::CreateClause {
            patterns: vec![ast::Pattern::Path(created.clone())],
            span: None,
        })];
        if path_name.is_some() {
            let mut bare = created;
            bare.start.labels.clear();
            bare.start.properties.clear();
            for rel in &mut bare.chain {
                rel.properties.clear();
                rel.target.labels.clear();
                rel.target.properties.clear();
            }
            create_clauses.push(ast::Clause::Match(ast::MatchClause {
                patterns: vec![named(bare)],
                span: None,
            }));
        }
        let create = branch(create_clauses, merge_clause.on_create.as_ref());

        // The branches see the whole row: the pattern's properties and the
        // SET items may read any variable bound before.
        let row = (!matches!(input, LogicalOperator::Empty)).then_some(&input);
        let has_input = row.is_some();
        let imports = [STAR.to_string()];
        let (matched, _) = self.translate_call_subquery_part(
            &matched,
            Some(&imports),
            row,
            Some(&outer_names),
            false,
        )?;
        let (create, _) = self.translate_call_subquery_part(
            &create,
            Some(&imports),
            row,
            Some(&outer_names),
            false,
        )?;
        let create = super::common::claim_merge_pattern(create, claim_nodes, &claim_relationships)?;
        Ok(LogicalOperator::Apply(ApplyOp {
            input: Box::new(input),
            subplan: Box::new(LogicalOperator::Otherwise(OtherwiseOp {
                left: Box::new(matched),
                right: Box::new(create),
            })),
            shared_variables: if has_input {
                imports.to_vec()
            } else {
                Vec::new()
            },
            optional: false,
            unit: false,
        }))
    }

    /// The SET items of an `ON CREATE` or `ON MATCH` (`clause`) of a MERGE
    /// that binds `variable`: the properties they set and the labels they add
    /// (`takes_labels` is false for a relationship, which has none). The
    /// MERGE applies them to the element it binds only, so an item it cannot
    /// apply is an error instead of a write to the wrong element or none.
    fn merge_actions(
        &self,
        set_clause: Option<&ast::SetClause>,
        clause: &str,
        variable: &str,
        takes_labels: bool,
    ) -> Result<(Vec<(String, LogicalExpression)>, Vec<String>)> {
        let error = |kind: QueryErrorKind, message: String| {
            Err(Error::from(QueryError::new(
                kind,
                format!("MERGE ... {clause} SET {message}"),
            )))
        };
        let unsupported = |message: String| error(QueryErrorKind::Unsupported, message);
        let mut properties = Vec::new();
        let mut labels: Vec<String> = Vec::new();
        for item in set_clause.map_or(&[][..], |set| &set.items) {
            let (ast::SetItem::Property {
                variable: item_variable,
                ..
            }
            | ast::SetItem::AllProperties {
                variable: item_variable,
                ..
            }
            | ast::SetItem::MergeProperties {
                variable: item_variable,
                ..
            }
            | ast::SetItem::Labels {
                variable: item_variable,
                ..
            }) = item;
            if item_variable != variable {
                return unsupported(format!(
                    "sets {item_variable}, but can only set the element the MERGE binds"
                ));
            }
            match item {
                ast::SetItem::Property {
                    property, value, ..
                } => {
                    properties.push((property.clone(), self.translate_expression(value)?));
                }
                // `n = {...}` and `n += {...}` with a map literal set its keys.
                ast::SetItem::AllProperties {
                    properties: prop_expr,
                    ..
                }
                | ast::SetItem::MergeProperties {
                    properties: prop_expr,
                    ..
                } => {
                    let ast::Expression::Map(pairs) = prop_expr else {
                        return unsupported(format!(
                            "{item_variable} = ... and {item_variable} += ... need a map literal \
                             here, such as {{name: 'Alix'}}"
                        ));
                    };
                    for (k, v) in pairs {
                        properties.push((k.clone(), self.translate_expression(v)?));
                    }
                }
                ast::SetItem::Labels { labels: added, .. } => {
                    if !takes_labels {
                        return error(
                            QueryErrorKind::Semantic,
                            format!(
                                "{item_variable}:{}: a relationship has no labels",
                                added.join(":")
                            ),
                        );
                    }
                    for label in added {
                        if !labels.contains(label) {
                            labels.push(label.clone());
                        }
                    }
                }
            }
        }
        Ok((properties, labels))
    }

    fn translate_return(
        &self,
        return_clause: &ast::ReturnClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // Standalone RETURN (e.g. RETURN 2 * 3) uses Empty as a single-row source
        let input = input.unwrap_or(LogicalOperator::Empty);

        // `RETURN *, items`: the items are added to what `*` returns, or
        // with an aggregate, `*` names the grouping keys
        let star_items;
        let (input, items) = match &return_clause.items {
            ast::ReturnItems::All => (input, None),
            ast::ReturnItems::Explicit(items) => (input, Some(items.as_slice())),
            ast::ReturnItems::AllAnd(items)
                if items
                    .iter()
                    .any(|item| contains_aggregate(&item.expression)) =>
            {
                star_items = self.star_items("RETURN", items, &input)?;
                (input, Some(star_items.as_slice()))
            }
            ast::ReturnItems::AllAnd(items) => {
                (self.project_after_star("RETURN", items, input)?, None)
            }
        };
        let aggregating = items.is_some_and(|items| {
            items
                .iter()
                .any(|item| contains_aggregate(&item.expression))
        });
        let plan = self.translate_return_items(items, return_clause.distinct, input)?;
        self.sort_scope.replace(Some(SortScope {
            clause: "RETURN",
            aggregating,
            distinct: return_clause.distinct,
            items: items.map(<[ast::ProjectionItem]>::to_vec),
            keeps_input: false,
            left_out: HashSet::new(),
        }));
        Ok(plan)
    }

    /// Translates the items of a RETURN (`None` for `*`) after `input`.
    fn translate_return_items(
        &self,
        items: Option<&[ast::ProjectionItem]>,
        distinct: bool,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        // Record alias-to-output-column mappings for ORDER BY alias resolution.
        // For non-aggregate RETURN, output columns use aliases directly.
        // For aggregate RETURN without post_return, group-by columns use
        // expression_to_string names, and aggregate columns use their aliases.
        self.return_aliases.borrow_mut().clear();

        // Check if RETURN contains aggregate functions
        let aggregate_items = items.filter(|items| {
            items
                .iter()
                .any(|item| contains_aggregate(&item.expression))
        });

        if let Some(items) = aggregate_items {
            // Extract aggregates and group-by expressions.
            // When a return item wraps an aggregate in a binary/unary expression
            // (e.g. `count(n) > 0 AS exists`), we decompose it into:
            //   1. An aggregate (`count(n)` with synthetic alias)
            //   2. A post-aggregate projection (`_agg_0 > 0 AS exists`)
            // With aliases (e.g. `n.city AS city`) the post-Return renames the
            // columns, which ORDER BY alias resolution and result naming need.
            let mut subqueries = SubqueryKeys::new(&self.names);
            let (mut aggregates, group_by, mut post_return) =
                self.extract_aggregates_and_groups_from_items(items, &mut subqueries)?;
            subqueries.name_aggregates_apart(
                &group_by,
                &mut post_return,
                &mut aggregates,
                &|place| is_aggregate_call(&items[place].expression),
                &|| input.bound_variables(self.call_scope.borrow().as_ref()),
            );
            let imports_read = super::common::resolve_implicitly_grouped(
                "RETURN",
                &mut post_return,
                &group_by,
                &aggregates,
                &self.call_imports,
                &subqueries,
                || input.bound_variables(self.call_scope.borrow().as_ref()),
            )?;
            let input = self.lift_aggregate_pattern_comprehensions(
                input,
                &mut aggregates,
                subqueries.expressions_mut(),
            )?;
            let input = subqueries.below(input);

            // Register aggregate output column names so ORDER BY can
            // reference them. Group-by columns use expression_to_string
            // format (e.g. "o.status"), aggregate columns use their alias.
            {
                let mut aliases = self.return_aliases.borrow_mut();
                for gb in &group_by {
                    let col = crate::query::planner::common::expression_to_string(gb);
                    aliases.insert(col.clone(), col);
                }
                for agg in &aggregates {
                    if let Some(ref alias) = agg.alias {
                        aliases.insert(alias.clone(), alias.clone());
                    }
                }
            }

            let agg_op = super::common::with_imports(
                LogicalOperator::Aggregate(AggregateOp {
                    group_by,
                    aggregates,
                    input: Box::new(input),
                    having: None,
                }),
                imports_read,
                true,
            );

            // Post-projection renames columns using aliases. Register
            // alias -> alias (identity) so ORDER BY resolves directly since
            // the Return outputs alias names.
            {
                let mut aliases = self.return_aliases.borrow_mut();
                for ri in &post_return {
                    if let Some(ref alias) = ri.alias {
                        let a = alias.clone();
                        aliases.insert(a.clone(), a);
                    }
                }
            }
            Ok(wrap_return(agg_op, post_return, distinct))
        } else {
            // Normal return without aggregates
            let items = match items {
                None => {
                    vec![ReturnItem {
                        expression: LogicalExpression::Variable(STAR.into()),
                        alias: None,
                    }]
                }
                Some(items) => items
                    .iter()
                    .map(|item| {
                        Ok(ReturnItem {
                            expression: self.translate_expression(&item.expression)?,
                            alias: item.alias.clone(),
                        })
                    })
                    .collect::<Result<_>>()?,
            };

            let mut items = items;
            let lifts =
                (items.iter()).any(|item| crate::query::plan::has_subquery(&item.expression));
            let input = self.lift_pattern_comprehensions(
                input,
                items.iter_mut().map(|item| &mut item.expression),
            )?;
            if lifts {
                self.names.note_returned(&items);
            }
            Ok(wrap_return(input, items, distinct))
        }
    }

    /// Extracts aggregate and group-by expressions from RETURN items.
    ///
    /// Returns `(aggregates, group_by, post_return)`. The Aggregate operator
    /// outputs its grouping keys first, then its aggregates, named by alias or
    /// [`aggregate_column_name`](crate::query::planner::common::aggregate_column_name).
    /// `post_return` holds one item per RETURN item, reading that output:
    /// the caller always chains it, so an item that wraps an aggregate
    /// (`count(n) > 0 AS exists`), an alias, the item order and the entity
    /// type of a grouping key come out as the items ask. The keys that have a
    /// subquery go to `subqueries`.
    fn extract_aggregates_and_groups_from_items(
        &self,
        items: &[ast::ProjectionItem],
        subqueries: &mut SubqueryKeys<'_>,
    ) -> Result<(Vec<AggregateExpr>, Vec<LogicalExpression>, Vec<ReturnItem>)> {
        let mut aggregates = Vec::new();
        let mut group_by = Vec::new();
        let mut post_return_items = Vec::new();
        let mut agg_counter: u32 = 0;

        for item in items {
            if let Some(mut agg_expr) = self.try_extract_aggregate(&item.expression, &item.alias)? {
                // Direct aggregate (e.g. `count(n) AS cnt`). An unaliased one is
                // named after its source text (`count(n)`); the name doubles as
                // the alias so the binder resolves the post-Return reference.
                let column = agg_expr.alias.clone().unwrap_or_else(|| {
                    crate::query::planner::common::aggregate_column_name(&agg_expr)
                });
                agg_expr.alias = Some(column.clone());
                let reads_as_zero = agg_expr.function == AggregateFunction::Sum;
                aggregates.push(agg_expr);
                if reads_as_zero {
                    post_return_items.push(ReturnItem {
                        expression: sum_of_no_values_is_zero(LogicalExpression::Variable(
                            column.clone(),
                        )),
                        alias: item.alias.clone().or(Some(column)),
                    });
                } else {
                    post_return_items.push(ReturnItem {
                        expression: LogicalExpression::Variable(column),
                        alias: item.alias.clone(),
                    });
                }
            } else if contains_aggregate(&item.expression) {
                // Wrapped aggregate (e.g. `count(n) > 0 AS exists`)

                // Extract all aggregates and build a substitute expression
                // with variable references replacing each aggregate.
                let substitute = self.extract_wrapped_aggregates(
                    &item.expression,
                    &mut agg_counter,
                    &mut aggregates,
                )?;
                subqueries.note_read(&substitute);
                // Unaliased, the column is named after the written expression
                // (`sum(n.v) + 1`), not the substitute (`_agg_0 + 1`).
                let alias = item.alias.clone().or_else(|| {
                    self.translate_expression(&item.expression)
                        .ok()
                        .map(heading)
                });
                post_return_items.push(ReturnItem {
                    expression: substitute,
                    alias,
                });
            } else {
                // Non-aggregate expression: group-by key. Keys come first in
                // the Aggregate's output; the post-return restores the item
                // order.
                let expr = self.translate_expression(&item.expression)?;
                let name = subqueries.column_name(item.alias.as_ref(), &expr);
                let key = subqueries.take(expr);
                // In the post-return, reference the Aggregate's output column
                // by its generated name. The Aggregate already extracts
                // property values, so we reference the column, not re-evaluate.
                post_return_items.push(ReturnItem {
                    expression: super::common::group_key_reference(&key),
                    alias: name,
                });
                group_by.push(key);
            }
        }

        // The post-return always runs: it reads the Aggregate's node and edge
        // ids back as nodes and edges (without it, `RETURN n, count(n)` gave
        // `n`'s id), and names and orders the columns as the items do.
        Ok((aggregates, group_by, post_return_items))
    }

    /// Extracts all aggregates from inside a wrapping expression, assigning
    /// each a synthetic alias (`_agg_{counter}`), and returns the expression
    /// with every aggregate replaced by a variable reference to its alias.
    ///
    /// For `count(n) > 0`:
    /// - pushes `count(n)` with alias `_agg_0` into `aggregates_out`
    /// - returns `Variable("_agg_0") > Literal(0)`
    ///
    /// For `sum(x) / count(x)`:
    /// - pushes `sum(x)` as `_agg_0` and `count(x)` as `_agg_1`
    /// - returns `Variable("_agg_0") / Variable("_agg_1")`
    fn extract_wrapped_aggregates(
        &self,
        expr: &ast::Expression,
        agg_counter: &mut u32,
        aggregates_out: &mut Vec<AggregateExpr>,
    ) -> Result<LogicalExpression> {
        let mut rewritten = expr.clone();
        self.substitute_aggregate_calls(
            &mut rewritten,
            agg_counter,
            aggregates_out,
            &[],
            AggregateSubstitutionMode::Scalar,
        )?;
        self.translate_expression(&rewritten)
    }

    /// Replaces aggregate calls before the normal expression translator handles
    /// their wrappers. Nested queries keep their own aggregation scope.
    fn substitute_aggregate_calls(
        &self,
        expr: &mut ast::Expression,
        agg_counter: &mut u32,
        aggregates_out: &mut Vec<AggregateExpr>,
        locals: &[String],
        mode: AggregateSubstitutionMode,
    ) -> Result<()> {
        if matches!(mode, AggregateSubstitutionMode::Scalar) && is_aggregate_call(expr) {
            // Visit local scopes in each argument without extracting an
            // aggregate nested inside this aggregate's argument.
            if let ast::Expression::FunctionCall { args, .. } = expr {
                for arg in args {
                    self.substitute_aggregate_calls(
                        arg,
                        agg_counter,
                        aggregates_out,
                        locals,
                        AggregateSubstitutionMode::Argument {
                            crosses_local_binding: !locals.is_empty(),
                        },
                    )?;
                }
            }
            while self.names.is_written(&format!("_agg_{agg_counter}")) {
                *agg_counter += 1;
            }
            let alias = format!("_agg_{agg_counter}");
            if let Some(aggregate) = self.try_extract_aggregate(expr, &Some(alias.clone()))? {
                let mut reads = HashSet::new();
                for argument in aggregate.expression.iter().chain(&aggregate.expression2) {
                    collect_expression_variables(argument, &mut reads);
                }
                if let Some(name) = locals.iter().find(|local| reads.contains(*local)) {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        format!("Aggregate cannot read locally bound variable '{name}'"),
                    )));
                }
                *agg_counter += 1;
                // The sum of no values is 0 in openCypher (see
                // `sum_of_no_values_is_zero`).
                *expr = if aggregate.function == AggregateFunction::Sum {
                    ast::Expression::FunctionCall {
                        name: "coalesce".to_string(),
                        args: vec![
                            ast::Expression::Variable(alias),
                            ast::Expression::Literal(ast::Literal::Integer(0)),
                        ],
                        distinct: false,
                    }
                } else {
                    ast::Expression::Variable(alias)
                };
                aggregates_out.push(aggregate);
                return Ok(());
            }
        }
        let mut substitute = |child: &mut ast::Expression| {
            self.substitute_aggregate_calls(child, agg_counter, aggregates_out, locals, mode)
        };
        match expr {
            ast::Expression::PropertyAccess { base, .. } => {
                substitute(base)?;
            }
            ast::Expression::FunctionCall { args, .. } | ast::Expression::List(args) => {
                for arg in args {
                    substitute(arg)?;
                }
            }
            ast::Expression::Binary { left, right, .. }
            | ast::Expression::IndexAccess {
                base: left,
                index: right,
            } => {
                substitute(left)?;
                substitute(right)?;
            }
            ast::Expression::Unary { operand, .. } => {
                substitute(operand)?;
            }
            ast::Expression::SliceAccess { base, start, end } => {
                substitute(base)?;
                for bound in [start, end].into_iter().flatten() {
                    substitute(bound)?;
                }
            }
            ast::Expression::Map(entries) => {
                for (_, value) in entries {
                    substitute(value)?;
                }
            }
            ast::Expression::Case {
                input,
                whens,
                else_clause,
            } => {
                if let Some(input) = input {
                    substitute(input)?;
                }
                for (condition, value) in whens {
                    substitute(condition)?;
                    substitute(value)?;
                }
                if let Some(value) = else_clause {
                    substitute(value)?;
                }
            }
            ast::Expression::ListComprehension {
                variable,
                list,
                filter,
                projection,
            } => {
                substitute(list)?;
                let mut locals = locals.to_vec();
                locals.push(variable.clone());
                for body in [filter, projection].into_iter().flatten() {
                    self.substitute_aggregate_calls(
                        body,
                        agg_counter,
                        aggregates_out,
                        &locals,
                        mode,
                    )?;
                }
            }
            ast::Expression::ListPredicate {
                variable,
                list,
                predicate,
                ..
            } => {
                substitute(list)?;
                let mut locals = locals.to_vec();
                locals.push(variable.clone());
                self.substitute_aggregate_calls(
                    predicate,
                    agg_counter,
                    aggregates_out,
                    &locals,
                    mode,
                )?;
            }
            ast::Expression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                substitute(initial)?;
                substitute(list)?;
                let mut locals = locals.to_vec();
                locals.push(accumulator.clone());
                locals.push(variable.clone());
                self.substitute_aggregate_calls(
                    expression,
                    agg_counter,
                    aggregates_out,
                    &locals,
                    mode,
                )?;
            }
            ast::Expression::MapProjection { entries, .. } => {
                for entry in entries {
                    if let ast::MapProjectionEntry::LiteralEntry(_, value) = entry {
                        substitute(value)?;
                    }
                }
            }
            ast::Expression::Exists(_)
            | ast::Expression::PatternPredicate(_)
            | ast::Expression::CountSubquery(_)
            | ast::Expression::PatternComprehension { .. } => {
                if matches!(
                    mode,
                    AggregateSubstitutionMode::Argument {
                        crosses_local_binding: true
                    }
                ) {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Unsupported,
                        "Aggregate arguments containing a subquery cannot be lifted across a local binding",
                    )));
                }
            }
            ast::Expression::Variable(_)
            | ast::Expression::Literal(_)
            | ast::Expression::Parameter(_) => {}
        }
        Ok(())
    }

    /// Tries to extract an aggregate expression from an AST expression.
    fn try_extract_aggregate(
        &self,
        expr: &ast::Expression,
        alias: &Option<String>,
    ) -> Result<Option<AggregateExpr>> {
        match expr {
            ast::Expression::FunctionCall {
                name,
                args,
                distinct,
            } => {
                if let Some(function) = AggregateFunction::from_name(name) {
                    crate::query::functions::check_aggregate_call(name, function, args.len())?;
                    // count(*) has no argument
                    let expression = args
                        .first()
                        .map(|argument| self.translate_expression(argument))
                        .transpose()?;
                    // The percentile, as written; the planner evaluates it.
                    let percentile = if matches!(
                        function,
                        AggregateFunction::PercentileDisc | AggregateFunction::PercentileCont
                    ) && args.len() >= 2
                    {
                        Some(self.translate_expression(&args[1])?)
                    } else {
                        None
                    };
                    // The binary set functions (covar_samp(y, x), regr_slope(y, x),
                    // ...) read their independent value from the second argument.
                    let expression2 = if is_binary_set_function(function) && args.len() >= 2 {
                        Some(self.translate_expression(&args[1])?)
                    } else {
                        None
                    };
                    // listagg(x, s) and group_concat(x, s) join with `s`; without
                    // one, listagg joins with a comma and group_concat with a
                    // space, as in GQL and SQL/PGQ.
                    let separator = if function == AggregateFunction::GroupConcat {
                        match args.get(1) {
                            Some(ast::Expression::Literal(ast::Literal::String(separator))) => {
                                Some(separator.clone())
                            }
                            _ if name.eq_ignore_ascii_case("listagg") => Some(",".to_string()),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    // COUNT(expr) uses CountNonNull to skip NULLs;
                    // COUNT(*) uses Count to count all rows.
                    let function = if function == AggregateFunction::Count && expression.is_some() {
                        AggregateFunction::CountNonNull
                    } else {
                        function
                    };

                    Ok(Some(AggregateExpr {
                        function,
                        expression,
                        expression2,
                        distinct: *distinct,
                        alias: alias.clone(),
                        percentile,
                        separator,
                        keep_nulls: false,
                    }))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }

    /// Translates the ORDER BY after `input`, the rows of the WITH or RETURN
    /// that `scope` describes (`None` when no projection comes right before).
    /// As in openCypher 9 (ORDER BY), a key reads what the projection
    /// returns, and the variables of its input too unless the projection
    /// aggregates or is DISTINCT; an aggregate in a key needs an aggregating
    /// projection (TCK ReturnOrderBy2 [14], WithOrderBy2 [25]), and repeating
    /// a projected expression reads its column.
    fn translate_order_by(
        &self,
        order_by: &ast::OrderByClause,
        input: Option<LogicalOperator>,
        scope: Option<&SortScope>,
    ) -> Result<LogicalOperator> {
        let input = input.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "ORDER BY requires input",
            ))
        })?;

        if let Some(scope) = scope
            && !scope.aggregating
            && order_by
                .items
                .iter()
                .any(|item| contains_aggregate(&item.expression))
        {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "Invalid use of an aggregating function in ORDER BY: the {} it sorts does \
                     not aggregate",
                    scope.clause
                ),
            )));
        }

        // After an aggregating or DISTINCT projection only its columns are in
        // scope (TCK WithOrderBy4 [13], [14], ReturnOrderBy2 [13])
        let projected = match scope {
            Some(scope) if scope.aggregating || scope.distinct => scope
                .items
                .as_deref()
                .map(|items| self.projected_columns(items))
                .transpose()?,
            _ => None,
        };

        let keys: Vec<SortKey> = order_by
            .items
            .iter()
            .map(|item| {
                let expression = match (scope, &projected) {
                    (Some(scope), Some(columns)) => {
                        let resolved = self.translate_projected_sort_key(
                            &item.expression,
                            columns,
                            scope,
                            false,
                        )?;
                        check_reads_projection(
                            &resolved,
                            columns,
                            scope,
                            &input,
                            &self.call_imports,
                            self.call_scope.borrow().as_ref(),
                        )?;
                        if scope.aggregating {
                            resolved
                        } else {
                            self.translate_projected_sort_key(
                                &item.expression,
                                columns,
                                scope,
                                true,
                            )?
                        }
                    }
                    _ => self.translate_sort_key(&item.expression)?,
                };
                Ok(SortKey {
                    expression,
                    order: match item.direction {
                        ast::SortDirection::Asc => SortOrder::Ascending,
                        ast::SortDirection::Desc => SortOrder::Descending,
                    },
                    nulls: None,
                })
            })
            .collect::<Result<_>>()?;
        let aggregating = scope.is_some_and(|scope| scope.aggregating);
        let keys = crate::query::sort_by_column::read_new_columns(&input, keys, aggregating);

        if let Some(scope) = scope
            && scope.keeps_input
            && let Some(items) = &scope.items
        {
            return Self::sort_keeping_input(input, keys, items);
        }
        Ok(wrap_sort(input, keys))
    }

    /// Translates an ORDER BY key, reading a column of the RETURN before it
    /// for a variable or property its aliases or grouping keys name.
    fn translate_sort_key(&self, expression: &ast::Expression) -> Result<LogicalExpression> {
        let aliases = self.return_aliases.borrow();
        // Resolve alias references: if ORDER BY uses a variable
        // that matches a RETURN alias, substitute with the actual
        // output column name from the preceding RETURN/Aggregate.
        if let ast::Expression::Variable(name) = expression
            && let Some(col_name) = aliases.get(name)
        {
            return Ok(LogicalExpression::Variable(col_name.clone()));
        }
        // After aggregation, entity variables (o, c, d) no longer
        // exist. Rewrite o.status to Variable("o.status") which
        // matches the aggregate output column name.
        if let ast::Expression::PropertyAccess { base, property } = expression
            && let ast::Expression::Variable(var) = base.as_ref()
        {
            let col_dot = format!("{var}.{property}");
            if aliases.contains_key(&col_dot) {
                return Ok(LogicalExpression::Variable(col_dot));
            }
        }
        drop(aliases);
        self.translate_expression(expression)
    }

    /// The columns of a projection's `items` (see [`ProjectedColumn`]).
    fn projected_columns(&self, items: &[ast::ProjectionItem]) -> Result<Vec<ProjectedColumn>> {
        items
            .iter()
            .map(|item| {
                let (text, identity) = self.projection_text(&item.expression)?;
                let name = item.alias.clone().unwrap_or(text);
                Ok(ProjectedColumn {
                    identity,
                    name,
                    aliased: item.alias.is_some(),
                })
            })
            .collect()
    }

    /// The text of a projected expression: the name of its column when it
    /// has no alias (an aggregate's own name, `count(DISTINCT n)`), and what
    /// tells it from another one (see [`GeneratedNames::identity`]).
    fn projection_text(&self, expression: &ast::Expression) -> Result<(String, String)> {
        Ok(match self.try_extract_aggregate(expression, &None)? {
            Some(aggregate) => (
                crate::query::planner::common::aggregate_column_name(&aggregate),
                self.names.aggregate_identity(&aggregate),
            ),
            None => {
                let expression = self.translate_expression(expression)?;
                let identity = self.names.identity(&expression);
                (heading(expression), identity)
            }
        })
    }

    /// Translates an ORDER BY key after an aggregating or DISTINCT
    /// projection: an expression the projection returns, whole or inside
    /// the key (`max(a.age) + 1`), reads its column. An aggregate it does
    /// not return is an error: its groups are gone. `as_planned` gives the
    /// key the sort reads after a DISTINCT RETURN, where an unaliased item's
    /// column has no name the binder knows: the item's expression itself,
    /// which has the column's value; without it, each such expression reads
    /// its column, as the check of what the key reads needs.
    fn translate_projected_sort_key(
        &self,
        expression: &ast::Expression,
        columns: &[ProjectedColumn],
        scope: &SortScope,
        as_planned: bool,
    ) -> Result<LogicalExpression> {
        // A name is the column's before it is a variable another item reads
        // (`RETURN DISTINCT -m AS m, m AS o ORDER BY m`)
        if let ast::Expression::Variable(name) = expression
            && columns
                .iter()
                .any(|column| column.aliased && column.name == *name)
        {
            return Ok(LogicalExpression::Variable(name.clone()));
        }
        let (text, identity) = self.projection_text(expression)?;
        if let Some(column) = columns.iter().find(|column| column.identity == identity) {
            if as_planned && !column.aliased {
                return self.translate_expression(expression);
            }
            return Ok(LogicalExpression::Variable(column.name.clone()));
        }
        match expression {
            ast::Expression::Binary { left, op, right } => Ok(LogicalExpression::Binary {
                left: Box::new(
                    self.translate_projected_sort_key(left, columns, scope, as_planned)?,
                ),
                op: self.translate_binary_op(*op)?,
                right: Box::new(
                    self.translate_projected_sort_key(right, columns, scope, as_planned)?,
                ),
            }),
            ast::Expression::Unary { op, operand } => {
                let operand =
                    self.translate_projected_sort_key(operand, columns, scope, as_planned)?;
                Ok(LogicalExpression::Unary {
                    op: self.translate_unary_op(*op)?,
                    operand: Box::new(operand),
                })
            }
            ast::Expression::FunctionCall { name, args, .. }
                if !is_aggregate_function(name) && args.iter().any(contains_aggregate) =>
            {
                resolve_cypher_call(
                    name,
                    args.iter()
                        .map(|arg| {
                            self.translate_projected_sort_key(arg, columns, scope, as_planned)
                        })
                        .collect::<Result<_>>()?,
                )
            }
            other if contains_aggregate(other) => Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "Invalid use of an aggregating function in ORDER BY: {text} is not an \
                     aggregate the {} returns",
                    scope.clause
                ),
            ))),
            // A subquery the projection returns, in a call or a CASE
            other => {
                let expression = self.translate_expression(other)?;
                Ok(self.names.read_columns(expression, &|identity| {
                    let mut named = columns.iter().filter(|c| c.aliased || !as_planned);
                    let column = named.find(|column| column.identity == identity)?;
                    Some(column.name.clone())
                }))
            }
        }
    }

    /// Filters the rows of a WITH that neither aggregates nor is `WITH *` by
    /// `predicate`, which may read variables of its input the WITH does not
    /// project (openCypher's WHERE of a WITH): the projection keeps them for
    /// the filter. Without DISTINCT they stay for an ORDER BY, SKIP or LIMIT
    /// after it, and the next other clause drops them (see `with_columns`);
    /// with DISTINCT they go right after the filter, before the rows are
    /// compared. The WITH's columns are its projection's, the imports of a
    /// CALL body among them.
    ///
    /// # Errors
    ///
    /// A subquery in `predicate` (an `EXISTS`, a pattern comprehension) whose
    /// names cannot be told apart into the input's and its own: run on the
    /// projection alone, it would not see the input's.
    fn filter_keeping_input(
        &self,
        plan: LogicalOperator,
        predicate: LogicalExpression,
        items: &[ast::ProjectionItem],
        distinct: bool,
    ) -> Result<LogicalOperator> {
        let projected: Vec<String> = match &plan {
            LogicalOperator::Project(project) => project
                .projections
                .iter()
                .filter_map(
                    |projection| match (&projection.alias, &projection.expression) {
                        (Some(alias), _) => Some(alias.clone()),
                        (None, LogicalExpression::Variable(name)) => Some(name.clone()),
                        (None, _) => None,
                    },
                )
                .collect(),
            _ => Self::projected_names(items),
        };
        let mut read = HashSet::new();
        collect_expression_variables(&predicate, &mut read);
        // A subquery reads the input's variables it names, which the walk
        // above does not enter. Names it reads that the WITH projects need
        // nothing; any other is kept when the input binds it, and is the
        // subquery's own otherwise. A subquery whose names are not known
        // keeps every variable of the input: more columns, never a row it
        // should not see.
        if super::common::has_subquery(&predicate) {
            let outside: Option<Vec<String>> =
                super::common::subquery_reads(&predicate).map(|names| {
                    names
                        .into_iter()
                        .filter(|name| !projected.contains(name))
                        .collect()
                });
            if outside.as_ref().is_none_or(|outside| !outside.is_empty()) {
                let bound = match &plan {
                    LogicalOperator::Project(project) => project
                        .input
                        .bound_variables(self.call_scope.borrow().as_ref()),
                    _ => None,
                };
                let Some(bound) = bound else {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Unsupported,
                        "a subquery in the WHERE of this WITH cannot tell which variables of \
                         the input it reads: name them in the WITH",
                    )));
                };
                match outside {
                    Some(outside) => {
                        // No plan names the column of a CALL without YIELD
                        let held =
                            |name: &String| name.starts_with(HIDDEN_COLUMN) || bound.contains(name);
                        read.extend(outside.into_iter().filter(held));
                    }
                    None => {
                        read.extend(bound.into_iter().filter(|name| self.names.is_in_star(name)));
                    }
                }
            }
        }
        let mut kept: Vec<String> = read
            .into_iter()
            .filter(|name| !projected.contains(name))
            .collect();
        if kept.is_empty() {
            return Ok(wrap_filter(plan, predicate));
        }
        kept.sort_unstable();
        let (plan, kept_them) = super::common::keep_columns(plan, &kept);
        let plan = wrap_filter(plan, predicate);
        if !kept_them {
            return Ok(plan);
        }
        if distinct {
            return Ok(project_columns(plan, projected));
        }
        self.with_columns.replace(Some(projected));
        Ok(plan)
    }

    /// The columns a projection's `items` give: an alias, or a variable
    /// projected as itself.
    fn projected_names(items: &[ast::ProjectionItem]) -> Vec<String> {
        items
            .iter()
            .filter_map(|item| match (&item.alias, &item.expression) {
                (Some(alias), _) => Some(alias.clone()),
                (None, ast::Expression::Variable(name)) => Some(name.clone()),
                (None, _) => None,
            })
            .collect()
    }

    /// Sorts the rows of a WITH by `keys` that read variables of its input
    /// it does not project (`WITH a.name AS name ORDER BY a.age`): the
    /// projection keeps those variables for the sort, and a projection of
    /// its own `items` after the sort drops them again. A WITH of another
    /// shape sorts as it is, and planning reports the variables it lacks.
    fn sort_keeping_input(
        plan: LogicalOperator,
        keys: Vec<SortKey>,
        items: &[ast::ProjectionItem],
    ) -> Result<LogicalOperator> {
        super::common::sort_keeping_input(plan, keys, Self::projected_names(items))
    }

    fn translate_skip(
        &self,
        expr: &ast::Expression,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let input = input.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "SKIP requires input",
            ))
        })?;
        let count = self.eval_as_count_expr(expr)?;

        Ok(wrap_skip(input, count))
    }

    fn translate_limit(
        &self,
        expr: &ast::Expression,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let input = input.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "LIMIT requires input",
            ))
        })?;
        let count = self.eval_as_count_expr(expr)?;

        Ok(wrap_limit(input, count))
    }

    /// The variables bound before a clause on `input` (none without an
    /// input), or `None` when they are not known here.
    fn bound_before(&self, input: Option<&LogicalOperator>) -> Option<HashSet<String>> {
        match input {
            Some(input) => input.bound_variables(self.call_scope.borrow().as_ref()),
            None => Some(HashSet::new()),
        }
    }

    /// [`check_path_names`] for a MATCH or an OPTIONAL MATCH (`clause`) on `input`.
    fn check_match_paths(
        &self,
        clause: &str,
        patterns: &[ast::Pattern],
        input: Option<&LogicalOperator>,
    ) -> Result<()> {
        // Reading what the plan binds walks it, so only for a path.
        if !patterns.iter().any(names_a_path) {
            return Ok(());
        }
        let bound = input.and_then(|input| bound_names(input, self.call_scope.borrow().as_ref()));
        check_path_names(clause, patterns, bound.as_ref())
    }

    /// A CREATE right after another (`after_create`, no clause between them),
    /// where neither reads the graph, joins the other's operator: its
    /// elements follow the other's, in order. For each row that creates what
    /// the two clauses would, since a created element's properties read the
    /// row built so far either way, and keeps a chain of CREATE clauses from
    /// nesting a level per clause (see `limits`). A CREATE whose properties
    /// read the graph (`EXISTS`, `COUNT`, a pattern comprehension) reads what
    /// the clause before created, which joining would change, so neither is
    /// joined to the other.
    fn translate_create_clause(
        &self,
        create_clause: &ast::CreateClause,
        input: Option<LogicalOperator>,
        after_create: bool,
    ) -> Result<LogicalOperator> {
        check_created_names("CREATE", &create_clause.patterns, || {
            self.bound_before(input.as_ref())
        })?;
        let elements = self.create_elements(&create_clause.patterns)?;
        if elements.is_empty() {
            return input.ok_or_else(|| {
                Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    "Empty CREATE pattern",
                ))
            });
        }
        let joins = after_create && !create_reads_graph(create_clause);
        match input {
            // One operator, unless a write before the two has to finish before this one.
            Some(LogicalOperator::Create(mut previous))
                if joins
                    && previous.claim.is_none()
                    && (self.in_foreach.get()
                        || !previous.input.as_deref().is_some_and(|before| {
                            Touched::of_create(&elements).meets_pending(before)
                        })) =>
            {
                previous.elements.extend(elements);
                Ok(LogicalOperator::Create(previous))
            }
            mut input => {
                // `translate_clause` left the check to this one.
                if after_create && let Some(input) = &mut input {
                    crate::query::limits::check_partial_plan_depth(input)?;
                }
                self.write_clause(input, |input| {
                    Ok(LogicalOperator::Create(CreateOp {
                        elements,
                        input: input.map(Box::new),
                        claim: None,
                    }))
                })
            }
        }
    }

    /// The nodes and edges `patterns` create, in order: one [`CreateOp`] for
    /// the clause, however many patterns it has.
    fn create_elements(&self, patterns: &[ast::Pattern]) -> Result<Vec<CreateElement>> {
        let mut elements = Vec::new();
        for pattern in patterns {
            self.push_create_pattern(pattern, &mut elements)?;
        }
        Ok(elements)
    }

    fn push_create_pattern(
        &self,
        pattern: &ast::Pattern,
        elements: &mut Vec<CreateElement>,
    ) -> Result<()> {
        match pattern {
            ast::Pattern::Node(node) => {
                self.push_created_node(node, elements)?;
            }
            ast::Pattern::Path(path) => {
                // The node the next relationship of the chain starts at.
                let mut previous_variable = self.push_created_node(&path.start, elements)?;
                for rel in &path.chain {
                    if rel.direction == ast::Direction::Undirected {
                        return Err(Error::from(QueryError::new(
                            QueryErrorKind::Semantic,
                            "CREATE needs the direction of each relationship: write \
                             (a)-[:TYPE]->(b) or (a)<-[:TYPE]-(b)",
                        )));
                    }
                    let target_variable = self.push_created_node(&rel.target, elements)?;
                    // openCypher gives a created relationship exactly one type.
                    let edge_type = rel.types.first().cloned().ok_or_else(|| {
                        Error::from(QueryError::new(
                            QueryErrorKind::Semantic,
                            "CREATE needs the type of each relationship: write (a)-[:TYPE]->(b)",
                        ))
                    })?;
                    // `(a)<-[:T]-(b)` is a relationship from b to a.
                    let (from_variable, to_variable) = if rel.direction == ast::Direction::Incoming
                    {
                        (target_variable.clone(), previous_variable)
                    } else {
                        (previous_variable, target_variable.clone())
                    };
                    elements.push(CreateElement::Edge {
                        variable: rel.variable.clone(),
                        from_variable,
                        to_variable,
                        edge_type,
                        properties: self.create_properties(&rel.properties)?,
                    });
                    previous_variable = target_variable;
                }
            }
            ast::Pattern::NamedPath { pattern, .. } => {
                self.push_create_pattern(pattern, elements)?;
            }
        }
        Ok(())
    }

    /// Adds the node `node` creates, and returns its variable.
    fn push_created_node(
        &self,
        node: &ast::NodePattern,
        elements: &mut Vec<CreateElement>,
    ) -> Result<String> {
        let variable = node
            .variable
            .clone()
            .unwrap_or_else(|| self.unnamed_element());
        elements.push(CreateElement::Node {
            variable: variable.clone(),
            labels: node.labels.clone(),
            properties: self.create_properties(&node.properties)?,
        });
        Ok(variable)
    }

    fn create_properties(
        &self,
        properties: &[(String, ast::Expression)],
    ) -> Result<Vec<(String, LogicalExpression)>> {
        properties
            .iter()
            .map(|(k, v)| Ok((k.clone(), self.translate_expression(v)?)))
            .collect()
    }

    fn translate_create_statement(&self, create: &ast::CreateClause) -> Result<LogicalPlan> {
        let elements = self.create_elements(&create.patterns)?;
        if elements.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Empty CREATE",
            )));
        }
        let root = LogicalOperator::Create(CreateOp {
            elements,
            input: None,
            claim: None,
        });
        Ok(LogicalPlan::new(no_result(root)))
    }

    fn translate_delete(
        &self,
        delete_clause: &ast::DeleteClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        // Without a clause before it, nothing binds what DELETE names.
        let input = input.ok_or_else(|| {
            Error::from(match delete_clause.expressions.first() {
                Some(ast::Expression::Variable(variable)) => {
                    QueryError::invalid_reference(format!(
                        "Undefined variable '{variable}': DELETE needs a clause before it that \
                         binds it, such as MATCH"
                    ))
                }
                _ => QueryError::new(QueryErrorKind::Semantic, "DELETE requires input"),
            })
        })?;

        let variables = delete_clause
            .expressions
            .iter()
            .map(|expression| match expression {
                ast::Expression::Variable(variable) => Ok(variable.clone()),
                _ => Err(Error::from(QueryError::new(
                    QueryErrorKind::Unsupported,
                    "DELETE only supports variable expressions",
                ))),
            })
            .collect::<Result<Vec<_>>>()?;
        let plan = LogicalOperator::Delete(DeleteOp {
            variables,
            detach: delete_clause.detach,
            input: Box::new(input),
        });

        Ok(plan)
    }

    fn translate_set(
        &self,
        set_clause: &ast::SetClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let input = input.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "SET requires input",
            ))
        })?;

        let mut plan = input;

        // Group items by variable
        for item in &set_clause.items {
            match item {
                ast::SetItem::Property {
                    variable,
                    property,
                    value,
                } => {
                    // SET n.prop = value
                    let value_expr = self.translate_expression(value)?;
                    plan = push_set_property(plan, variable, property.clone(), value_expr);
                }
                ast::SetItem::AllProperties {
                    variable,
                    properties,
                } => {
                    // SET n = {...} or SET n = m
                    let value_expr = self.translate_expression(properties)?;
                    plan = LogicalOperator::SetProperty(SetPropertyOp {
                        variable: variable.clone(),
                        properties: vec![(STAR.to_string(), value_expr)],
                        replace: true,
                        input: Box::new(plan),
                    });
                }
                ast::SetItem::MergeProperties {
                    variable,
                    properties,
                } => {
                    // SET n += {...}
                    let value_expr = self.translate_expression(properties)?;
                    plan = LogicalOperator::SetProperty(SetPropertyOp {
                        variable: variable.clone(),
                        properties: vec![(STAR.to_string(), value_expr)],
                        replace: false,
                        input: Box::new(plan),
                    });
                }
                ast::SetItem::Labels { variable, labels } => {
                    // SET n:Label1:Label2 adds labels to the node
                    plan = LogicalOperator::AddLabel(AddLabelOp {
                        variable: variable.clone(),
                        labels: labels.clone(),
                        input: Box::new(plan),
                    });
                }
            }
        }

        Ok(plan)
    }

    fn translate_remove(
        &self,
        remove_clause: &ast::RemoveClause,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let input = input.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "REMOVE requires input",
            ))
        })?;

        let mut plan = input;

        // The properties first: a statement is checked on the state it leaves, so
        // `REMOVE n:Far, n.p` may drop the property only `Far` declares.
        for item in &remove_clause.items {
            if let ast::RemoveItem::Property { variable, property } = item {
                // REMOVE n.prop sets the property to null
                plan = push_set_property(
                    plan,
                    variable,
                    property.clone(),
                    LogicalExpression::Literal(Value::Null),
                );
            }
        }
        for item in &remove_clause.items {
            if let ast::RemoveItem::Labels { variable, labels } = item {
                // REMOVE n:Label removes labels from the node
                plan = LogicalOperator::RemoveLabel(RemoveLabelOp {
                    variable: variable.clone(),
                    labels: labels.clone(),
                    input: Box::new(plan),
                });
            }
        }

        Ok(plan)
    }

    fn translate_expression(&self, expr: &ast::Expression) -> Result<LogicalExpression> {
        match expr {
            ast::Expression::Literal(lit) => self.translate_literal(lit),
            ast::Expression::Variable(name) => Ok(LogicalExpression::Variable(name.clone())),
            ast::Expression::Parameter(name) => Ok(LogicalExpression::Parameter(name.clone())),
            ast::Expression::PropertyAccess { base, property } => {
                if let ast::Expression::Variable(var) = base.as_ref() {
                    Ok(LogicalExpression::Property {
                        variable: var.clone(),
                        property: property.clone(),
                    })
                } else {
                    // Key access into a map value: `n.meta.route` reads like
                    // `n.meta['route']`.
                    super::common::map_access(self.translate_expression(base)?, property)
                }
            }
            ast::Expression::IndexAccess { base, index } => {
                let base_expr = self.translate_expression(base)?;
                let index_expr = self.translate_expression(index)?;
                Ok(LogicalExpression::IndexAccess {
                    base: Box::new(base_expr),
                    index: Box::new(index_expr),
                })
            }
            ast::Expression::SliceAccess { base, start, end } => {
                let base_expr = self.translate_expression(base)?;
                let start_expr = start
                    .as_ref()
                    .map(|s| self.translate_expression(s))
                    .transpose()?
                    .map(Box::new);
                let end_expr = end
                    .as_ref()
                    .map(|e| self.translate_expression(e))
                    .transpose()?
                    .map(Box::new);
                Ok(LogicalExpression::SliceAccess {
                    base: Box::new(base_expr),
                    start: start_expr,
                    end: end_expr,
                })
            }
            ast::Expression::Binary { left, op, right } => {
                let left_expr = self.translate_expression(left)?;
                let right_expr = self.translate_expression(right)?;
                let binary_op = self.translate_binary_op(*op)?;

                Ok(LogicalExpression::Binary {
                    left: Box::new(left_expr),
                    op: binary_op,
                    right: Box::new(right_expr),
                })
            }
            ast::Expression::Unary { op, operand } => {
                let operand_expr = self.translate_expression(operand)?;
                let unary_op = self.translate_unary_op(*op)?;

                Ok(LogicalExpression::Unary {
                    op: unary_op,
                    operand: Box::new(operand_expr),
                })
            }
            ast::Expression::FunctionCall { name, args, .. } => {
                // `exists((p)-[:T]->())` is the pattern predicate itself
                // (openCypher 9, exists()): true when the pattern has a match
                // for the row. As a call it would test the predicate's value
                // for null, which is never null.
                if name.eq_ignore_ascii_case("exists")
                    && let [
                        pattern @ (ast::Expression::Exists(_)
                        | ast::Expression::PatternPredicate(_)),
                    ] = args.as_slice()
                {
                    return self.translate_expression(pattern);
                }

                // `length(p)` stays a function of the path value: the planner
                // reads the length column of a path the pattern binds, and
                // computes it from the value of any other path (one passed on
                // by a WITH, unwound from a list).
                let translated_args: Vec<LogicalExpression> = args
                    .iter()
                    .map(|a| self.translate_expression(a))
                    .collect::<Result<_>>()?;

                resolve_cypher_call(name, translated_args)
            }
            ast::Expression::List(items) => {
                let translated: Vec<LogicalExpression> = items
                    .iter()
                    .map(|i| self.translate_expression(i))
                    .collect::<Result<_>>()?;

                Ok(LogicalExpression::List(translated))
            }
            ast::Expression::Map(pairs) => {
                let translated: Vec<(String, LogicalExpression)> = pairs
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), self.translate_expression(v)?)))
                    .collect::<Result<_>>()?;
                Ok(LogicalExpression::Map(translated))
            }
            ast::Expression::Case {
                input,
                whens,
                else_clause,
            } => {
                let translated_operand = if let Some(op) = input {
                    Some(Box::new(self.translate_expression(op)?))
                } else {
                    None
                };

                let translated_when: Vec<(LogicalExpression, LogicalExpression)> = whens
                    .iter()
                    .map(|(when, then)| {
                        Ok((
                            self.translate_expression(when)?,
                            self.translate_expression(then)?,
                        ))
                    })
                    .collect::<Result<_>>()?;

                let translated_else = if let Some(el) = else_clause {
                    Some(Box::new(self.translate_expression(el)?))
                } else {
                    None
                };

                Ok(LogicalExpression::Case {
                    operand: translated_operand,
                    when_clauses: translated_when,
                    else_clause: translated_else,
                })
            }
            ast::Expression::ListComprehension {
                variable,
                list,
                filter,
                projection,
            } => {
                let list_expr = self.translate_expression(list)?;
                let filter_expr = filter
                    .as_ref()
                    .map(|f| self.with_names(&[variable], f))
                    .transpose()?
                    .map(Box::new);
                // If no projection, use the variable itself as the map expression
                let map_expr = if let Some(proj) = projection {
                    self.with_names(&[variable], proj)?
                } else {
                    LogicalExpression::Variable(variable.clone())
                };

                Ok(LogicalExpression::ListComprehension {
                    variable: variable.clone(),
                    list_expr: Box::new(list_expr),
                    filter_expr,
                    map_expr: Box::new(map_expr),
                })
            }
            ast::Expression::ListPredicate {
                kind,
                variable,
                list,
                predicate,
            } => {
                let ir_kind = match kind {
                    ast::ListPredicateKind::All => ListPredicateKind::All,
                    ast::ListPredicateKind::Any => ListPredicateKind::Any,
                    ast::ListPredicateKind::None => ListPredicateKind::None,
                    ast::ListPredicateKind::Single => ListPredicateKind::Single,
                };
                Ok(LogicalExpression::ListPredicate {
                    kind: ir_kind,
                    variable: variable.clone(),
                    list_expr: Box::new(self.translate_expression(list)?),
                    predicate: Box::new(self.with_names(&[variable], predicate)?),
                })
            }
            ast::Expression::PatternComprehension {
                pattern,
                where_clause,
                projection,
            } => {
                // Build a subplan from the pattern, which binds each
                // relationship once like the patterns of a MATCH
                let mut pattern_plan =
                    self.translate_comma_patterns(std::slice::from_ref(pattern.as_ref()), None)?;
                // The rewrite of the comprehension walks it recursively.
                crate::query::limits::check_partial_plan_depth(&mut pattern_plan)?;
                // Apply optional WHERE filter
                let subplan = if let Some(where_expr) = where_clause {
                    let pred = self.translate_predicate(where_expr)?;
                    wrap_filter(pattern_plan, pred)
                } else {
                    pattern_plan
                };
                let proj = self.translate_expression(projection)?;
                Ok(LogicalExpression::PatternComprehension {
                    subplan: Box::new(subplan),
                    projection: Box::new(proj),
                })
            }
            ast::Expression::MapProjection { base, entries } => {
                let ir_entries = entries
                    .iter()
                    .map(|entry| match entry {
                        ast::MapProjectionEntry::PropertySelector(name) => {
                            Ok(MapProjectionEntry::PropertySelector(name.clone()))
                        }
                        ast::MapProjectionEntry::LiteralEntry(key, expr) => {
                            let translated = self.translate_expression(expr)?;
                            Ok(MapProjectionEntry::LiteralEntry(key.clone(), translated))
                        }
                        ast::MapProjectionEntry::AllProperties => {
                            Ok(MapProjectionEntry::AllProperties)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(LogicalExpression::MapProjection {
                    base: base.clone(),
                    entries: ir_entries,
                })
            }
            ast::Expression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => Ok(LogicalExpression::Reduce {
                accumulator: accumulator.clone(),
                initial: Box::new(self.translate_expression(initial)?),
                variable: variable.clone(),
                list: Box::new(self.translate_expression(list)?),
                expression: Box::new(self.with_names(&[accumulator, variable], expression)?),
            }),
            ast::Expression::Exists(inner_query) => {
                let inner_plan = self.translate_exists_subquery(inner_query)?;
                Ok(LogicalExpression::ExistsSubquery(Box::new(inner_plan)))
            }
            ast::Expression::PatternPredicate(pattern) => {
                let inner_plan = self.translate_exists_subquery(&ast::Query {
                    clauses: vec![ast::Clause::Match(ast::MatchClause {
                        patterns: vec![pattern.as_ref().clone()],
                        span: None,
                    })],
                    span: None,
                })?;
                let inner_plan = self.reading_its_names(inner_plan);
                Ok(LogicalExpression::ExistsSubquery(Box::new(inner_plan)))
            }
            ast::Expression::CountSubquery(inner_query) => {
                let inner_plan = self.translate_exists_subquery(inner_query)?;
                Ok(LogicalExpression::CountSubquery(Box::new(inner_plan)))
            }
        }
    }

    /// Translates `body`, whose row holds `names` too: none of them is a column of a CALL
    /// without YIELD.
    fn with_names(&self, names: &[&String], body: &ast::Expression) -> Result<LogicalExpression> {
        let row = (self.after_call.borrow().as_ref())
            .map(|row| row.iter().chain(names.iter().copied()).cloned().collect());
        let outer = self.after_call.replace(row);
        let translated = self.translate_expression(body);
        self.after_call.replace(outer);
        translated
    }

    /// The plan of a bare pattern, which brings in no name: one that its row is not known to hold
    /// may be a column of a CALL without YIELD, so a condition that is always true reads that
    /// column by its [`HIDDEN_COLUMN`] name. It is null where the call has none.
    fn reading_its_names(&self, pattern: LogicalOperator) -> LogicalOperator {
        let names = pattern.bound_variables(None).unwrap_or_default();
        let row = self.after_call.borrow();
        let unknown = row.iter().flat_map(|row| &names - row);
        let unknown = unknown.filter(|name| !name.starts_with("_anon_"));
        unknown.fold(pattern, |pattern, name| {
            let column = LogicalExpression::Variable(format!("{HIDDEN_COLUMN}{name}"));
            let always = LogicalExpression::Unary {
                op: UnaryOp::IsNotNull,
                operand: Box::new(LogicalExpression::List(vec![column])),
            };
            wrap_filter(pattern, always)
        })
    }

    /// Translates the inner query of an EXISTS or COUNT subquery to a
    /// `LogicalOperator`.
    fn translate_exists_subquery(&self, query: &ast::Query) -> Result<LogicalOperator> {
        let mut plan: Option<LogicalOperator> = None;

        for clause in &query.clauses {
            match clause {
                ast::Clause::Match(m) => {
                    plan = Some(self.translate_match(m, plan)?);
                }
                ast::Clause::OptionalMatch(m) => {
                    plan = Some(self.translate_optional_match(m, plan)?);
                }
                ast::Clause::Where(w) => {
                    plan = Some(self.translate_where(w, plan, &HashSet::new())?);
                }
                _ => {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Unsupported,
                        "EXISTS and COUNT subqueries only support MATCH, OPTIONAL MATCH and WHERE clauses",
                    )));
                }
            }
            // The next clause, and the statement around the subquery, may walk
            // the plan.
            if let Some(plan) = &mut plan {
                crate::query::limits::check_partial_plan_depth(plan)?;
            }
        }

        plan.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "EXISTS subquery requires at least one MATCH clause",
            ))
        })
    }

    fn translate_literal(&self, lit: &ast::Literal) -> Result<LogicalExpression> {
        let value = match lit {
            ast::Literal::Null => Value::Null,
            ast::Literal::Bool(b) => Value::Bool(*b),
            ast::Literal::Integer(i) => Value::Int64(*i),
            ast::Literal::Float(f) => Value::Float64(*f),
            ast::Literal::String(s) => Value::from(s.as_str()),
        };
        Ok(LogicalExpression::Literal(value))
    }

    fn translate_binary_op(&self, op: ast::BinaryOp) -> Result<BinaryOp> {
        Ok(match op {
            ast::BinaryOp::Eq => BinaryOp::Eq,
            ast::BinaryOp::Ne => BinaryOp::Ne,
            ast::BinaryOp::Lt => BinaryOp::Lt,
            ast::BinaryOp::Le => BinaryOp::Le,
            ast::BinaryOp::Gt => BinaryOp::Gt,
            ast::BinaryOp::Ge => BinaryOp::Ge,
            ast::BinaryOp::And => BinaryOp::And,
            ast::BinaryOp::Or => BinaryOp::Or,
            ast::BinaryOp::Xor => BinaryOp::Xor,
            ast::BinaryOp::Add => BinaryOp::Add,
            ast::BinaryOp::Sub => BinaryOp::Sub,
            ast::BinaryOp::Mul => BinaryOp::Mul,
            ast::BinaryOp::Div => BinaryOp::Div,
            ast::BinaryOp::Mod => BinaryOp::Mod,
            ast::BinaryOp::Pow => BinaryOp::Pow,
            ast::BinaryOp::Concat => BinaryOp::Concat,
            ast::BinaryOp::StartsWith => BinaryOp::StartsWith,
            ast::BinaryOp::EndsWith => BinaryOp::EndsWith,
            ast::BinaryOp::Contains => BinaryOp::Contains,
            ast::BinaryOp::RegexMatch => BinaryOp::Regex,
            ast::BinaryOp::In => BinaryOp::In,
        })
    }

    fn translate_unary_op(&self, op: ast::UnaryOp) -> Result<UnaryOp> {
        Ok(match op {
            ast::UnaryOp::Not => UnaryOp::Not,
            ast::UnaryOp::Neg => UnaryOp::Neg,
            ast::UnaryOp::Pos => UnaryOp::Pos,
            ast::UnaryOp::IsNull => UnaryOp::IsNull,
            ast::UnaryOp::IsNotNull => UnaryOp::IsNotNull,
        })
    }

    /// The count of a SKIP or LIMIT: a parameter, filled in later, or a
    /// literal (a negative number with its sign), which takes the rule a
    /// parameter's value takes ([`CountExpr::count_of`]): a negative integer
    /// is the negative-limit error, any other non-integer an invalid value
    /// type.
    fn eval_as_count_expr(&self, expr: &ast::Expression) -> Result<CountExpr> {
        let literal = |literal: &ast::Literal, negate: bool| -> Option<Value> {
            Some(match (literal, negate) {
                (ast::Literal::Integer(i), false) => Value::Int64(*i),
                (ast::Literal::Integer(i), true) => Value::Int64(i.checked_neg()?),
                (ast::Literal::Float(f), false) => Value::Float64(*f),
                (ast::Literal::Float(f), true) => Value::Float64(-f),
                (ast::Literal::String(s), false) => Value::from(s.as_str()),
                (ast::Literal::Bool(b), false) => Value::Bool(*b),
                (ast::Literal::Null, false) => Value::Null,
                _ => return None,
            })
        };
        let value = match expr {
            ast::Expression::Parameter(name) => return Ok(CountExpr::Parameter(name.clone())),
            ast::Expression::Literal(written) => literal(written, false),
            ast::Expression::Unary {
                op: ast::UnaryOp::Neg,
                operand,
            } => match &**operand {
                ast::Expression::Literal(written) => literal(written, true),
                _ => None,
            },
            _ => None,
        };
        match value {
            Some(value) => Ok(CountExpr::Literal(CountExpr::count_of(&value)?)),
            None => Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                "Expected integer literal or parameter for SKIP/LIMIT",
            ))),
        }
    }

    fn get_last_variable(plan: &LogicalOperator) -> Result<String> {
        match plan {
            LogicalOperator::NodeScan(scan) => Ok(scan.variable.clone()),
            LogicalOperator::Expand(expand) => Ok(expand.to_variable.clone()),
            LogicalOperator::Filter(filter) => Self::get_last_variable(&filter.input),
            LogicalOperator::Project(project) => Self::get_last_variable(&project.input),
            _ => Err(Error::Internal(
                "Cannot get variable from operator".to_string(),
            )),
        }
    }

    // ========================================================================
    // Pattern comprehension rewrite helpers
    // ========================================================================

    /// Extracts the anchor (start) variable from a pattern subplan.
    ///
    /// Walks down the operator tree following the input chain to find
    /// the leaf `NodeScan`, returning its variable name. This is the
    /// variable that needs to be imported from the outer scope.
    fn extract_anchor_variable(op: &LogicalOperator) -> Option<String> {
        match op {
            LogicalOperator::NodeScan(scan) if scan.input.is_none() => Some(scan.variable.clone()),
            LogicalOperator::NodeScan(scan) => Self::extract_anchor_variable(scan.input.as_ref()?),
            LogicalOperator::Expand(expand) => Self::extract_anchor_variable(&expand.input),
            LogicalOperator::Filter(filter) => Self::extract_anchor_variable(&filter.input),
            _ => None,
        }
    }

    /// Starts a pattern subplan from the row it runs for, for correlated
    /// execution: the leaf `NodeScan` of `anchor` reads `row`
    /// (the row's variables the subplan uses). When the row binds `anchor`
    /// itself, the scan rebinds it as a node, as a `MATCH` after it does,
    /// and checks its label.
    fn import_row(op: LogicalOperator, anchor: &str, row: &LogicalOperator) -> LogicalOperator {
        match op {
            LogicalOperator::NodeScan(mut scan)
                if scan.variable == anchor && scan.input.is_none() =>
            {
                scan.input = Some(Box::new(row.clone()));
                LogicalOperator::NodeScan(scan)
            }
            LogicalOperator::Expand(mut expand) => {
                expand.input = Box::new(Self::import_row(*expand.input, anchor, row));
                LogicalOperator::Expand(expand)
            }
            LogicalOperator::Filter(mut filter) => {
                filter.input = Box::new(Self::import_row(*filter.input, anchor, row));
                LogicalOperator::Filter(filter)
            }
            other => other,
        }
    }

    /// The variables of the row that the pattern comprehension `subplan` and
    /// `projection` name, sorted: at either end of the pattern, in its
    /// property maps and WHERE, and in its projection. `outer` holds the
    /// row's variables; when they are not known here, all of them are imported
    /// (`*`).
    fn comprehension_imports(
        subplan: &LogicalOperator,
        projection: &LogicalExpression,
        outer: Option<&HashSet<String>>,
    ) -> Vec<String> {
        let Some(outer) = outer else {
            return vec![STAR.to_string()];
        };
        // Also those a subquery of the pattern or the item reads; every one
        // where a name may be out of sight.
        let named = subplan_variables(subplan)
            .and_then(|mut named| expression_names(projection, &mut named).then_some(named));
        let mut imports: Vec<String> = outer
            .iter()
            .filter(|name| named.as_ref().is_none_or(|named| named.contains(*name)))
            .cloned()
            .collect();
        imports.sort_unstable();
        imports
    }

    /// Rewrites the pattern comprehensions in the arguments and grouping keys
    /// (`keys`, the ones with a subquery) of an aggregation into `Apply`s over
    /// its input (see
    /// [`lift_pattern_comprehensions`](Self::lift_pattern_comprehensions)),
    /// so `sum(size([(b)-->(c) | c]))` aggregates their lists.
    fn lift_aggregate_pattern_comprehensions<'e>(
        &self,
        input: LogicalOperator,
        aggregates: &'e mut [AggregateExpr],
        keys: impl Iterator<Item = &'e mut LogicalExpression>,
    ) -> Result<LogicalOperator> {
        let expressions = aggregates
            .iter_mut()
            .flat_map(|aggregate| {
                [&mut aggregate.expression, &mut aggregate.expression2]
                    .into_iter()
                    .flatten()
            })
            .chain(keys);
        self.lift_pattern_comprehensions(input, expressions)
    }

    /// Rewrites the pattern comprehensions in `expressions` into `Apply`s over
    /// `input`, and each expression to read the column its list is in.
    ///
    /// That column has a name of its own, not the alias of its item: the other
    /// items run over it too, and there the alias is no name yet, or one of a
    /// subquery's own (`COUNT { (a)-[x]->() } AS n, [(a)-->(b) | b.name] AS x`).
    fn lift_pattern_comprehensions<'e>(
        &self,
        input: LogicalOperator,
        expressions: impl Iterator<Item = &'e mut LogicalExpression>,
    ) -> Result<LogicalOperator> {
        let mut lifted = Vec::new();
        for expression in expressions {
            self.take_pattern_comprehensions(expression, &mut lifted);
        }
        if lifted.is_empty() {
            return Ok(input);
        }
        self.collect_pattern_comprehensions(input, lifted)
    }

    /// Translates a `WHERE` predicate, its pattern comprehensions as `VALUE`
    /// subqueries (see [`Self::lower_pattern_comprehensions`]).
    fn translate_predicate(&self, predicate: &ast::Expression) -> Result<LogicalExpression> {
        let predicate = self.translate_expression(predicate)?;
        Ok(self.lower_pattern_comprehensions(predicate))
    }

    /// `expression` with each pattern comprehension as the `VALUE` subquery
    /// that collects its projection over its pattern, which the planner runs
    /// per row. Comprehension and predicate bodies are left alone, as in
    /// [`Self::take_pattern_comprehensions`].
    fn lower_pattern_comprehensions(&self, expression: LogicalExpression) -> LogicalExpression {
        match expression {
            LogicalExpression::PatternComprehension {
                subplan,
                projection,
            } => {
                let alias = self.next_anon_var();
                let collected = LogicalOperator::Aggregate(AggregateOp {
                    group_by: vec![],
                    aggregates: vec![AggregateExpr {
                        function: AggregateFunction::Collect,
                        expression: Some(self.lower_pattern_comprehensions(*projection)),
                        expression2: None,
                        distinct: false,
                        alias: Some(alias.clone()),
                        percentile: None,
                        separator: None,
                        keep_nulls: true,
                    }],
                    input: subplan,
                    having: None,
                });
                LogicalExpression::ValueSubquery(Box::new(LogicalOperator::Return(ReturnOp {
                    items: vec![ReturnItem {
                        expression: LogicalExpression::Variable(alias.clone()),
                        alias: Some(alias),
                    }],
                    distinct: false,
                    input: Box::new(collected),
                })))
            }
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => LogicalExpression::ListComprehension {
                variable,
                list_expr: Box::new(self.lower_pattern_comprehensions(*list_expr)),
                filter_expr,
                map_expr,
            },
            LogicalExpression::ListPredicate {
                kind,
                variable,
                list_expr,
                predicate,
            } => LogicalExpression::ListPredicate {
                kind,
                variable,
                list_expr: Box::new(self.lower_pattern_comprehensions(*list_expr)),
                predicate,
            },
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => LogicalExpression::Reduce {
                accumulator,
                initial: Box::new(self.lower_pattern_comprehensions(*initial)),
                variable,
                list: Box::new(self.lower_pattern_comprehensions(*list)),
                expression,
            },
            other => other.map_children(|child| self.lower_pattern_comprehensions(child)),
        }
    }

    /// Replaces each pattern comprehension in `expression` with a variable of
    /// its own and adds it to `lifted` to be collected into that variable.
    /// Comprehension and predicate bodies are left alone: they can read their
    /// own iteration variable.
    fn take_pattern_comprehensions(
        &self,
        expression: &mut LogicalExpression,
        lifted: &mut Vec<LiftedComprehension>,
    ) {
        match expression {
            LogicalExpression::PatternComprehension {
                subplan,
                projection,
            } => {
                let list = self.next_anon_var();
                lifted.push(LiftedComprehension {
                    list: list.clone(),
                    subplan: std::mem::replace(subplan.as_mut(), LogicalOperator::Empty),
                    projection: std::mem::replace(
                        projection.as_mut(),
                        LogicalExpression::Literal(Value::Null),
                    ),
                });
                *expression = LogicalExpression::Variable(list);
            }
            LogicalExpression::Binary { left, right, .. } => {
                self.take_pattern_comprehensions(left, lifted);
                self.take_pattern_comprehensions(right, lifted);
            }
            LogicalExpression::Unary { operand, .. } => {
                self.take_pattern_comprehensions(operand, lifted);
            }
            LogicalExpression::FunctionCall { args, .. } | LogicalExpression::List(args) => {
                for arg in args {
                    self.take_pattern_comprehensions(arg, lifted);
                }
            }
            LogicalExpression::Map(entries) => {
                for (_, value) in entries {
                    self.take_pattern_comprehensions(value, lifted);
                }
            }
            LogicalExpression::IndexAccess { base, index } => {
                self.take_pattern_comprehensions(base, lifted);
                self.take_pattern_comprehensions(index, lifted);
            }
            LogicalExpression::MapAccess { base, .. } => {
                self.take_pattern_comprehensions(base, lifted);
            }
            LogicalExpression::SliceAccess { base, start, end } => {
                self.take_pattern_comprehensions(base, lifted);
                for bound in [start, end].into_iter().flatten() {
                    self.take_pattern_comprehensions(bound, lifted);
                }
            }
            LogicalExpression::Case {
                operand,
                when_clauses,
                else_clause,
            } => {
                if let Some(operand) = operand {
                    self.take_pattern_comprehensions(operand, lifted);
                }
                for (condition, result) in when_clauses {
                    self.take_pattern_comprehensions(condition, lifted);
                    self.take_pattern_comprehensions(result, lifted);
                }
                if let Some(else_clause) = else_clause {
                    self.take_pattern_comprehensions(else_clause, lifted);
                }
            }
            LogicalExpression::ListComprehension { list_expr, .. }
            | LogicalExpression::ListPredicate { list_expr, .. } => {
                self.take_pattern_comprehensions(list_expr, lifted);
            }
            LogicalExpression::Reduce { initial, list, .. } => {
                self.take_pattern_comprehensions(initial, lifted);
                self.take_pattern_comprehensions(list, lifted);
            }
            LogicalExpression::MapProjection { entries, .. } => {
                for entry in entries {
                    if let MapProjectionEntry::LiteralEntry(_, value) = entry {
                        self.take_pattern_comprehensions(value, lifted);
                    }
                }
            }
            _ => {}
        }
    }

    /// Collects each pattern comprehension of `lifted` into its column, by an
    /// `Apply` over `input`:
    /// 1. Extracts the anchor variable from the subplan
    /// 2. Starts the subplan from the variables of the row it names (see
    ///    [`Self::comprehension_imports`] and [`Self::import_row`]), or from
    ///    its own scan when it names none
    /// 3. Wraps the subplan in `Aggregate(collect(projection) AS list)`
    /// 4. Wraps the current input in `Apply` that imports those variables
    fn collect_pattern_comprehensions(
        &self,
        input: LogicalOperator,
        lifted: Vec<LiftedComprehension>,
    ) -> Result<LogicalOperator> {
        // The variables of the row each comprehension runs for: those of the
        // input, not the lists collected before it. After a CALL without YIELD
        // they are not all known.
        let outer = (input.bound_variables(self.call_scope.borrow().as_ref()))
            .filter(|_| self.after_call.borrow().is_none());
        let mut current_input = input;

        for LiftedComprehension {
            list,
            subplan,
            projection,
        } in lifted
        {
            let anchor = Self::extract_anchor_variable(&subplan).ok_or_else(|| {
                Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    "Pattern comprehension must start with a node pattern",
                ))
            })?;
            let imports = Self::comprehension_imports(&subplan, &projection, outer.as_ref());
            let subplan = if imports.is_empty() {
                subplan
            } else {
                let row = LogicalOperator::ParameterScan(ParameterScanOp {
                    columns: imports.clone(),
                });
                let elements = PatternElements::of(&subplan).unproven_in(
                    &current_input,
                    self.call_scope.borrow().as_ref(),
                    &PatternElements::default(),
                );
                let row = if elements.is_empty() {
                    row
                } else {
                    elements.check(row)
                };
                Self::import_row(subplan, &anchor, &row)
            };
            let collected = LogicalOperator::Aggregate(AggregateOp {
                group_by: vec![],
                aggregates: vec![AggregateExpr {
                    function: AggregateFunction::Collect,
                    expression: Some(projection),
                    expression2: None,
                    distinct: false,
                    alias: Some(list),
                    percentile: None,
                    separator: None,
                    keep_nulls: true,
                }],
                input: Box::new(subplan),
                having: None,
            });
            current_input = LogicalOperator::Apply(ApplyOp {
                input: Box::new(current_input),
                subplan: Box::new(collected),
                shared_variables: imports,
                optional: false,
                unit: false,
            });
        }

        Ok(current_input)
    }
}

/// A pattern comprehension taken out of its expression (see
/// `CypherTranslator::take_pattern_comprehensions`).
struct LiftedComprehension {
    /// The column its list goes in, which the expression reads.
    list: String,
    subplan: LogicalOperator,
    projection: LogicalExpression,
}

/// Whether a query that ends with `clause` has no result (openCypher): an
/// update (`CREATE`, `MERGE`, `SET`, `REMOVE`, `DELETE`, `FOREACH`) or a unit
/// subquery `CALL` (one that returns rows cannot end a query). A procedure
/// `CALL` keeps its output.
fn ends_without_result(clause: &ast::Clause) -> bool {
    matches!(
        clause,
        ast::Clause::Create(_)
            | ast::Clause::Merge(_)
            | ast::Clause::Set(_)
            | ast::Clause::Remove(_)
            | ast::Clause::Delete(_)
            | ast::Clause::ForEach(_)
            | ast::Clause::CallSubquery { .. }
    )
}

/// Whether a `CALL` subquery's body ends with a `RETURN` (an `ORDER BY`,
/// `SKIP` or `LIMIT` may follow it): one without is a unit subquery, which
/// runs for its writes and returns no rows of its own.
fn returns_rows(body: &ast::Query) -> bool {
    body.clauses
        .iter()
        .any(|clause| matches!(clause, ast::Clause::Return(_)))
}

/// Whether `plan` is the call of a procedure alone (a `WHERE`, `ORDER BY`,
/// `SKIP` or `LIMIT` may follow its `YIELD`): its columns are then the ones the
/// procedure gives. A clause before the call or an imported variable adds more.
fn is_a_procedure_call(plan: &LogicalOperator) -> bool {
    match plan {
        LogicalOperator::CallProcedure(_) => true,
        LogicalOperator::Filter(filter) => is_a_procedure_call(&filter.input),
        LogicalOperator::Sort(sort) => is_a_procedure_call(&sort.input),
        LogicalOperator::Skip(skip) => is_a_procedure_call(&skip.input),
        LogicalOperator::Limit(limit) => is_a_procedure_call(&limit.input),
        _ => false,
    }
}

/// Whether `body` ends with the call of a procedure (a `WHERE`, `ORDER BY`,
/// `SKIP` or `LIMIT` may follow its `YIELD`).
fn ends_in_a_procedure(body: &ast::Query) -> bool {
    let last = body.clauses.iter().rfind(|clause| {
        !matches!(
            clause,
            ast::Clause::Where(_)
                | ast::Clause::OrderBy(_)
                | ast::Clause::Skip(_)
                | ast::Clause::Limit(_)
        )
    });
    matches!(last, Some(ast::Clause::Call(_)))
}

/// The node patterns of `pattern`, in order.
fn node_patterns(pattern: &ast::Pattern) -> Vec<&ast::NodePattern> {
    match pattern {
        ast::Pattern::Node(node) => vec![node],
        ast::Pattern::Path(path) => std::iter::once(&path.start)
            .chain(path.chain.iter().map(|rel| &rel.target))
            .collect(),
        ast::Pattern::NamedPath { pattern, .. } => node_patterns(pattern),
    }
}

/// The variables `pattern` names, in order: its path's, then each node's and
/// relationship's.
fn named_in_pattern(pattern: &ast::Pattern) -> Vec<&str> {
    let mut names = Vec::new();
    let mut path = pattern;
    if let ast::Pattern::NamedPath { name, pattern, .. } = pattern {
        names.push(name.as_str());
        path = pattern;
    }
    match path {
        ast::Pattern::Node(node) => names.extend(node.variable.as_deref()),
        ast::Pattern::Path(path) => {
            names.extend(path.start.variable.as_deref());
            for rel in &path.chain {
                names.extend(rel.variable.as_deref());
                names.extend(rel.target.variable.as_deref());
            }
        }
        ast::Pattern::NamedPath { .. } => {}
    }
    names
}

/// An error that names a variable already bound (openCypher's
/// VariableAlreadyBound).
fn already_bound(message: String) -> Error {
    Error::from(QueryError::new(QueryErrorKind::Semantic, message))
}

/// The relationship patterns of `pattern`, in order, as a slice.
fn chain_of(pattern: &ast::Pattern) -> &[ast::RelationshipPattern] {
    match pattern {
        ast::Pattern::Node(_) => &[],
        ast::Pattern::Path(path) => &path.chain,
        ast::Pattern::NamedPath { pattern, .. } => chain_of(pattern),
    }
}

/// Whether `pattern` names its path (`p = (a)-->(b)`).
fn names_a_path(pattern: &ast::Pattern) -> bool {
    matches!(pattern, ast::Pattern::NamedPath { .. })
}

/// Checks that each path of a clause has a name that no variable `bound` before
/// it has (`None` when they are not known here), nor another path of its
/// `patterns` (openCypher's VariableAlreadyBound). A path of a name given
/// before took its place, so a write after it changed what the clause before
/// matched.
fn check_path_names(
    clause: &str,
    patterns: &[ast::Pattern],
    bound: Option<&HashSet<String>>,
) -> Result<()> {
    let mut paths: HashSet<&str> = HashSet::new();
    for pattern in patterns {
        if let ast::Pattern::NamedPath { name, .. } = pattern
            && (!paths.insert(name) || bound.is_some_and(|bound| bound.contains(name)))
        {
            return Err(already_bound(format!(
                "Variable '{name}' is already bound, so {clause} cannot give its name to a path: \
                 give the path another name"
            )));
        }
    }
    Ok(())
}

/// Whether `pattern` names a variable: its path, a node or a relationship.
fn names_a_variable(pattern: &ast::Pattern) -> bool {
    match pattern {
        ast::Pattern::NamedPath { .. } => true,
        ast::Pattern::Node(node) => node.variable.is_some(),
        ast::Pattern::Path(path) => {
            path.start.variable.is_some()
                || path
                    .chain
                    .iter()
                    .any(|rel| rel.variable.is_some() || rel.target.variable.is_some())
        }
    }
}

/// Checks the patterns of a CREATE or a MERGE (`clause`) against the
/// variables bound before it (`bound`, called only when a pattern names a
/// variable; `None` when they are not known here) and in it: a bound node
/// takes no labels or properties (an empty `{}` included), a MERGE never
/// makes a bound node a pattern of its own (`MATCH (a) MERGE (a)`), a path is
/// new (see [`check_path_names`]), and so is a relationship, of one hop in a CREATE (openCypher's
/// VariableAlreadyBound and CreatingVarLength). `MATCH (a) CREATE (a)` makes
/// nothing and still runs, as in 0.6.3, until 0.7.0.
fn check_created_names(
    clause: &str,
    patterns: &[ast::Pattern],
    bound: impl FnOnce() -> Option<HashSet<String>>,
) -> Result<()> {
    // MERGE refuses a variable-length relationship where it plans it.
    if clause == "CREATE"
        && patterns
            .iter()
            .flat_map(chain_of)
            .any(|rel| rel.length.is_some())
    {
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!("{clause} cannot make a variable-length relationship: give it one hop"),
        )));
    }
    if !patterns.iter().any(names_a_variable) {
        return Ok(());
    }
    let bound = bound();
    check_path_names(clause, patterns, bound.as_ref())?;
    let Some(mut bound) = bound else {
        return Ok(());
    };
    for pattern in patterns {
        let lone = match pattern {
            ast::Pattern::Node(node) => Some(node),
            ast::Pattern::NamedPath { pattern, .. } => match pattern.as_ref() {
                ast::Pattern::Node(node) => Some(node),
                _ => None,
            },
            ast::Pattern::Path(_) => None,
        };
        if clause == "MERGE"
            && let Some(name) = lone.and_then(|node| node.variable.as_ref())
            && bound.contains(name)
        {
            return Err(already_bound(format!(
                "Variable '{name}' is already bound, so {clause} ({name}) would make nothing: \
                 {clause} a pattern that ends at it, or a node of another name"
            )));
        }
        for node in node_patterns(pattern) {
            let Some(name) = &node.variable else {
                continue;
            };
            if bound.contains(name) && (!node.labels.is_empty() || node.has_property_map) {
                return Err(already_bound(format!(
                    "Variable '{name}' is already bound, so {clause} cannot give it labels or \
                     properties: set them with SET {name}:Label or SET {name}.key = value"
                )));
            }
        }
        for rel in chain_of(pattern) {
            if let Some(name) = &rel.variable
                && bound.contains(name)
            {
                return Err(already_bound(format!(
                    "Variable '{name}' is already bound, so {clause} cannot make a relationship \
                     of that name"
                )));
            }
        }
        bound.extend(named_in_pattern(pattern).into_iter().map(str::to_string));
    }
    Ok(())
}

/// At most how many levels `clause` adds to the plan before it, by the
/// operators its translation puts there, or `None` when that takes a measure
/// of the plan: for a clause with a subquery or a comprehension, and for each
/// kind not named here. It only has to be no less than what the
/// clause adds, which a debug build asserts after each clause. Not inlined:
/// `translate_clause` recurses through CALL and FOREACH bodies.
#[inline(never)]
fn levels_added(clause: &ast::Clause) -> Option<DepthBound> {
    let bound = |operators, expression| {
        Some(DepthBound {
            operators,
            expression,
        })
    };
    let items_levels =
        |items: &[ast::ProjectionItem]| deepest(items.iter().map(|item| &item.expression));
    // The aggregation under the projection, and in the body of a CALL a join
    // with the imports above each.
    let aggregation = |items: &[ast::ProjectionItem]| {
        let aggregates = items
            .iter()
            .any(|item| contains_aggregate(&item.expression));
        if aggregates { 3 } else { 0 }
    };
    match clause {
        // In the body of a CALL its rows are checked (see `on_checked_rows`).
        ast::Clause::Match(clause) => match_levels(clause).map(|depth| depth.after(bound(1, 4))),
        // The join, whose condition takes the parts of the filters below it
        // that read earlier rows. Parts of an AND joined again, balanced, may
        // nest deeper than it did, but no deeper than twice; those of several
        // filters no more than by one level each.
        ast::Clause::OptionalMatch(clause) => match_levels(clause).map(|depth| DepthBound {
            operators: depth.operators + 1,
            expression: 2 * depth.expression,
        }),
        // After an OPTIONAL MATCH its conditions join those of the join, which
        // nest deeper by it: no more than by its own levels.
        ast::Clause::Where(clause) => {
            let levels = expression_levels(&clause.predicate)?;
            bound(levels + 1, levels + 1)
        }
        ast::Clause::Unwind(unwind) => bound(1, expression_levels(&unwind.expression)?),
        ast::Clause::With(with) => {
            // The filter, and with DISTINCT a projection to the columns of
            // the WITH.
            let (filter, predicate) = match &with.where_clause {
                Some(clause) => (1, expression_levels(&clause.predicate)?),
                None => (0, 0),
            };
            let distinct = if with.distinct { 1 + filter } else { 0 };
            bound(
                1 + aggregation(&with.items) + filter + distinct,
                items_levels(&with.items)?.max(predicate),
            )
        }
        ast::Clause::Return(ret) => match &ret.items {
            ast::ReturnItems::All => bound(1, 1),
            ast::ReturnItems::AllAnd(items) | ast::ReturnItems::Explicit(items) => {
                bound(2 + aggregation(items), items_levels(items)?.max(1))
            }
        },
        // The sort, and a projection that drops what only the keys read.
        ast::Clause::OrderBy(order_by) => bound(
            2,
            deepest(order_by.items.iter().map(|item| &item.expression))?,
        ),
        ast::Clause::Skip(_) | ast::Clause::Limit(_) => bound(1, 0),
        ast::Clause::Merge(merge) => {
            // One operator for a node alone that sets its own properties; any
            // other MERGE is a subquery of two branches.
            let ast::Pattern::Node(node) = &merge.pattern else {
                return None;
            };
            let sets = [&merge.on_create, &merge.on_match].into_iter().flatten();
            let levels = sets
                .flat_map(|set| &set.items)
                .try_fold(1, |levels, item| {
                    let ast::SetItem::Property {
                        variable, value, ..
                    } = item
                    else {
                        return None;
                    };
                    (Some(variable) == node.variable.as_ref())
                        .then(|| expression_levels(value))
                        .flatten()
                        .map(|value| levels.max(value))
                })?;
            let values = deepest(node.properties.iter().map(|(_, value)| value))?;
            bound(1, levels.max(values))
        }
        ast::Clause::Create(_)
        | ast::Clause::Delete(_)
        | ast::Clause::Set(_)
        | ast::Clause::Remove(_)
        | ast::Clause::Call(_)
        | ast::Clause::CallSubquery { .. }
        | ast::Clause::ForEach(_)
        | ast::Clause::LoadCsv(_) => None,
    }
}

/// [`levels_added`] for the patterns of a MATCH.
fn match_levels(clause: &ast::MatchClause) -> Option<DepthBound> {
    // A join of two patterns is one level over the deeper: no more than
    // their sum.
    let depth = clause
        .patterns
        .iter()
        .try_fold(DepthBound::default(), |depth, pattern| {
            Some(depth.after(Some(pattern_levels(pattern)?)))
        })?;
    let relationships: usize = clause.patterns.iter().map(|p| chain_of(p).len()).sum();
    // The filter that compares the relationships, pair by pair or as one list.
    let compared = (relationships > 1).then_some(DepthBound {
        operators: 1,
        expression: relationships + 8,
    });
    Some(depth.after(Some(compared.unwrap_or_default())))
}

/// [`levels_added`] for a pattern of a MATCH; `None` for a named path as well.
fn pattern_levels(pattern: &ast::Pattern) -> Option<DepthBound> {
    // A filter on the labels but `read`, those a scan reads, and one on the
    // properties: each joins a comparison per label or entry.
    let filters = |node: &ast::NodePattern, read: usize| {
        let labels = node.labels.len().saturating_sub(read);
        let entries = node.properties.len();
        let values = deepest(node.properties.iter().map(|(_, value)| value))?;
        Some(DepthBound {
            operators: labels.min(1) + entries.min(1),
            expression: (labels + 2).max(entries + values + 1),
        })
    };
    let start = |node: &ast::NodePattern| {
        let scan = DepthBound {
            operators: 1,
            expression: 0,
        };
        Some(scan.after(Some(filters(node, 1)?)))
    };
    match pattern {
        ast::Pattern::Node(node) => start(node),
        ast::Pattern::Path(path) => {
            path.chain
                .iter()
                .try_fold(start(&path.start)?, |depth, rel| {
                    let values = deepest(
                        (rel.properties.iter().map(|(_, value)| value))
                            .chain(rel.where_clause.as_ref()),
                    )?;
                    // The expand, and a filter for each of an empty range, a cycle,
                    // the properties and the WHERE; the last two may hold for every
                    // relationship of a path.
                    let expand = DepthBound {
                        operators: 5,
                        expression: rel.properties.len() + values + 4,
                    };
                    let target = filters(&rel.target, 0)?;
                    Some(depth.after(Some(expand)).after(Some(target)))
                })
        }
        ast::Pattern::NamedPath { .. } => None,
    }
}

/// The levels of the deepest of `expressions`, see [`expression_levels`].
fn deepest<'a>(mut expressions: impl Iterator<Item = &'a ast::Expression>) -> Option<usize> {
    expressions.try_fold(0, |levels, expression| {
        Some(levels.max(expression_levels(expression)?))
    })
}

/// At most how many levels the translated `expression` nests, or `None` for a
/// kind whose translation holds a plan or has more levels than it is written
/// with.
fn expression_levels(expression: &ast::Expression) -> Option<usize> {
    let below = match expression {
        ast::Expression::Literal(_)
        | ast::Expression::Variable(_)
        | ast::Expression::Parameter(_) => 0,
        ast::Expression::PropertyAccess { base, .. } => expression_levels(base)?,
        ast::Expression::Unary { operand, .. } => expression_levels(operand)?,
        ast::Expression::Binary { left, right, .. } => {
            expression_levels(left)?.max(expression_levels(right)?)
        }
        ast::Expression::List(items) | ast::Expression::FunctionCall { args: items, .. } => {
            deepest(items.iter())?
        }
        ast::Expression::Map(entries) => deepest(entries.iter().map(|(_, value)| value))?,
        _ => return None,
    };
    Some(below + 1)
}

/// Checks that no expression of a clause takes a pattern's size: a pattern is
/// a condition, not a value (openCypher's UnexpectedSyntax, TCK List6 [6]). A
/// pattern used as a value otherwise (TCK Pattern1 [22] to [24]) gives its
/// truth value, as in 0.6.3, until 0.7.0.
fn check_patterns_in_values(clause: &ast::Clause) -> Result<()> {
    if takes_a_pattern_size(clause) {
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            "A pattern is a condition, not a value: test it in a WHERE, with exists(...), or \
             count its matches with COUNT { MATCH ... }",
        )));
    }
    Ok(())
}

/// Whether an expression of `clause` takes a pattern's size. Every clause is
/// named, so a new one must say where its expressions are.
fn takes_a_pattern_size(clause: &ast::Clause) -> bool {
    let in_set = |set: &ast::SetClause| {
        set.items.iter().any(|item| match item {
            ast::SetItem::Property { value, .. } => sizes_a_pattern(value),
            ast::SetItem::AllProperties { properties, .. }
            | ast::SetItem::MergeProperties { properties, .. } => sizes_a_pattern(properties),
            ast::SetItem::Labels { .. } => false,
        })
    };
    match clause {
        ast::Clause::Match(clause) | ast::Clause::OptionalMatch(clause) => {
            clause.patterns.iter().any(pattern_takes_a_size)
        }
        ast::Clause::Create(clause) => clause.patterns.iter().any(pattern_takes_a_size),
        ast::Clause::Merge(merge) => {
            pattern_takes_a_size(&merge.pattern)
                || merge.on_create.as_ref().is_some_and(in_set)
                || merge.on_match.as_ref().is_some_and(in_set)
        }
        ast::Clause::Where(clause) => sizes_a_pattern(&clause.predicate),
        ast::Clause::With(with) => {
            with.items
                .iter()
                .any(|item| sizes_a_pattern(&item.expression))
                || with
                    .where_clause
                    .as_ref()
                    .is_some_and(|clause| sizes_a_pattern(&clause.predicate))
        }
        ast::Clause::Return(ret) => match &ret.items {
            ast::ReturnItems::All => false,
            ast::ReturnItems::AllAnd(items) | ast::ReturnItems::Explicit(items) => {
                items.iter().any(|item| sizes_a_pattern(&item.expression))
            }
        },
        ast::Clause::OrderBy(order) => order
            .items
            .iter()
            .any(|item| sizes_a_pattern(&item.expression)),
        ast::Clause::Unwind(unwind) => sizes_a_pattern(&unwind.expression),
        ast::Clause::Skip(expression) | ast::Clause::Limit(expression) => {
            sizes_a_pattern(expression)
        }
        ast::Clause::Delete(delete) => delete.expressions.iter().any(sizes_a_pattern),
        ast::Clause::Set(set) => in_set(set),
        ast::Clause::Call(call) => call.arguments.iter().any(sizes_a_pattern),
        // The body of a FOREACH and a subquery are checked clause by clause
        // as they are translated.
        ast::Clause::ForEach(each) => sizes_a_pattern(&each.list),
        ast::Clause::CallSubquery { .. } | ast::Clause::Remove(_) | ast::Clause::LoadCsv(_) => {
            false
        }
    }
}

/// Whether a property map or a relationship's WHERE in `pattern` takes a
/// pattern's size.
fn pattern_takes_a_size(pattern: &ast::Pattern) -> bool {
    let node = |node: &ast::NodePattern| {
        node.properties
            .iter()
            .any(|(_, value)| sizes_a_pattern(value))
    };
    match pattern {
        ast::Pattern::Node(start) => node(start),
        ast::Pattern::Path(path) => {
            node(&path.start)
                || path.chain.iter().any(|relationship| {
                    relationship
                        .properties
                        .iter()
                        .any(|(_, value)| sizes_a_pattern(value))
                        || relationship
                            .where_clause
                            .as_ref()
                            .is_some_and(sizes_a_pattern)
                        || node(&relationship.target)
                })
        }
        ast::Pattern::NamedPath { pattern, .. } => pattern_takes_a_size(pattern),
    }
}

/// Whether `expression` takes the size of a pattern, `size((n)-->())`. It
/// does not go into an EXISTS or COUNT subquery, which is checked as a query.
fn sizes_a_pattern(expression: &ast::Expression) -> bool {
    match expression {
        ast::Expression::FunctionCall { name, args, .. } => {
            (name.eq_ignore_ascii_case("size")
                && matches!(args.as_slice(), [ast::Expression::PatternPredicate(_)]))
                || args.iter().any(sizes_a_pattern)
        }
        ast::Expression::Literal(_)
        | ast::Expression::Variable(_)
        | ast::Expression::Parameter(_)
        | ast::Expression::Exists(_)
        | ast::Expression::CountSubquery(_)
        | ast::Expression::PatternPredicate(_) => false,
        ast::Expression::PropertyAccess { base, .. } => sizes_a_pattern(base),
        ast::Expression::IndexAccess { base, index } => {
            sizes_a_pattern(base) || sizes_a_pattern(index)
        }
        ast::Expression::SliceAccess { base, start, end } => {
            sizes_a_pattern(base)
                || [start, end]
                    .into_iter()
                    .flatten()
                    .any(|bound| sizes_a_pattern(bound))
        }
        ast::Expression::Binary { left, right, .. } => {
            sizes_a_pattern(left) || sizes_a_pattern(right)
        }
        ast::Expression::Unary { operand, .. } => sizes_a_pattern(operand),
        ast::Expression::List(items) => items.iter().any(sizes_a_pattern),
        ast::Expression::Map(entries) => entries.iter().any(|(_, value)| sizes_a_pattern(value)),
        ast::Expression::ListComprehension {
            list,
            filter,
            projection,
            ..
        } => {
            sizes_a_pattern(list)
                || filter.iter().any(|filter| sizes_a_pattern(filter))
                || projection.iter().any(|projection| sizes_a_pattern(projection))
        }
        ast::Expression::PatternComprehension {
            where_clause,
            projection,
            ..
        } => {
            where_clause.iter().any(|filter| sizes_a_pattern(filter))
                || sizes_a_pattern(projection)
        }
        ast::Expression::Case {
            input,
            whens,
            else_clause,
        } => {
            input.iter().any(|input| sizes_a_pattern(input))
                || whens
                    .iter()
                    .any(|(when, then)| sizes_a_pattern(when) || sizes_a_pattern(then))
                || else_clause.iter().any(|other| sizes_a_pattern(other))
        }
        ast::Expression::ListPredicate {
            list, predicate, ..
        } => sizes_a_pattern(list) || sizes_a_pattern(predicate),
        ast::Expression::MapProjection { entries, .. } => entries.iter().any(|entry| {
            matches!(entry, ast::MapProjectionEntry::LiteralEntry(_, value) if sizes_a_pattern(value))
        }),
        ast::Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => sizes_a_pattern(initial) || sizes_a_pattern(list) || sizes_a_pattern(expression),
    }
}

/// The relationship patterns of `pattern`, in order, to change.
fn relationship_patterns_mut(pattern: &mut ast::Pattern) -> Vec<&mut ast::RelationshipPattern> {
    match pattern {
        ast::Pattern::Node(_) => Vec::new(),
        ast::Pattern::Path(path) => path.chain.iter_mut().collect(),
        ast::Pattern::NamedPath { pattern, .. } => relationship_patterns_mut(pattern),
    }
}

/// The labels of a node pattern after the first. A `NodeScan` checks the first
/// label; the others still have to be checked with a filter.
fn extra_labels(node: &ast::NodePattern) -> &[String] {
    node.labels.get(1..).unwrap_or_default()
}

/// The minimum and maximum number of hops (`None` = unbounded) a relationship
/// pattern matches: `[*]` is one or more, and no `*` is exactly one hop.
fn hop_bounds(rel: &ast::RelationshipPattern) -> (u32, Option<u32>) {
    match &rel.length {
        Some(range) => (range.min.unwrap_or(1), range.max),
        None => (1, Some(1)),
    }
}

/// Checks that the ORDER BY key `key`, translated after an aggregating or
/// DISTINCT projection (`scope`, the end of `plan`), reads only the
/// projection's `columns`.
fn check_reads_projection(
    key: &LogicalExpression,
    columns: &[ProjectedColumn],
    scope: &SortScope,
    plan: &LogicalOperator,
    imports: &CallImports,
    call_scope: Option<&HashSet<String>>,
) -> Result<()> {
    let names: Vec<&str> = columns.iter().map(|column| column.name.as_str()).collect();
    super::common::check_sort_reads_projection(
        key,
        &names,
        scope.clause,
        scope.aggregating,
        || super::common::variables_at_sort(plan, scope.clause, scope.aggregating, call_scope),
        imports,
    )
}

/// The column name of `item`, an item after `*` in a WITH or RETURN
/// (`clause`): its alias or variable, or `None` for an expression without an
/// alias, which is named after its text. A name that `*` passes on already
/// (one of `bound`, the input's variables when they are known) is an error:
/// two columns would have it.
fn star_item_name(
    clause: &str,
    item: &ast::ProjectionItem,
    bound: Option<&HashSet<String>>,
) -> Result<Option<String>> {
    let name = match (&item.alias, &item.expression) {
        (Some(alias), _) => alias.clone(),
        (None, ast::Expression::Variable(name)) => name.clone(),
        (None, _) => return Ok(None),
    };
    if bound.is_some_and(|bound| bound.contains(&name)) {
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!("{clause} *, {name}: {name} is already one of the variables * passes on"),
        )));
    }
    Ok(Some(name))
}

/// Whether a property expression of the patterns of `create` reads the graph
/// (see [`reads_graph`]).
fn create_reads_graph(create: &ast::CreateClause) -> bool {
    fn node_reads(node: &ast::NodePattern) -> bool {
        node.properties.iter().any(|(_, value)| reads_graph(value))
    }
    fn pattern_reads(pattern: &ast::Pattern) -> bool {
        match pattern {
            ast::Pattern::Node(node) => node_reads(node),
            ast::Pattern::Path(path) => {
                node_reads(&path.start)
                    || path.chain.iter().any(|rel| {
                        rel.properties.iter().any(|(_, value)| reads_graph(value))
                            || node_reads(&rel.target)
                    })
            }
            ast::Pattern::NamedPath { pattern, .. } => pattern_reads(pattern),
        }
    }
    create.patterns.iter().any(pattern_reads)
}

/// Checks if an AST expression reads the graph: an `EXISTS` or `COUNT`
/// subquery, a pattern comprehension or a pattern predicate in it.
fn reads_graph(expr: &ast::Expression) -> bool {
    match expr {
        ast::Expression::Exists(_)
        | ast::Expression::CountSubquery(_)
        | ast::Expression::PatternComprehension { .. }
        | ast::Expression::PatternPredicate(_) => true,
        ast::Expression::FunctionCall { args, .. } | ast::Expression::List(args) => {
            args.iter().any(reads_graph)
        }
        ast::Expression::Binary { left, right, .. }
        | ast::Expression::IndexAccess {
            base: left,
            index: right,
        } => reads_graph(left) || reads_graph(right),
        ast::Expression::Unary { operand, .. } => reads_graph(operand),
        ast::Expression::PropertyAccess { base, .. } => reads_graph(base),
        ast::Expression::SliceAccess { base, start, end } => {
            reads_graph(base)
                || start.as_deref().is_some_and(reads_graph)
                || end.as_deref().is_some_and(reads_graph)
        }
        ast::Expression::Case {
            input,
            whens,
            else_clause,
        } => {
            input.as_deref().is_some_and(reads_graph)
                || whens.iter().any(|(w, t)| reads_graph(w) || reads_graph(t))
                || else_clause.as_deref().is_some_and(reads_graph)
        }
        ast::Expression::Map(entries) => entries.iter().any(|(_, value)| reads_graph(value)),
        ast::Expression::ListComprehension {
            list,
            filter,
            projection,
            ..
        } => {
            reads_graph(list)
                || filter.as_deref().is_some_and(reads_graph)
                || projection.as_deref().is_some_and(reads_graph)
        }
        ast::Expression::ListPredicate {
            list, predicate, ..
        } => reads_graph(list) || reads_graph(predicate),
        ast::Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => reads_graph(initial) || reads_graph(list) || reads_graph(expression),
        ast::Expression::MapProjection { entries, .. } => entries.iter().any(|entry| match entry {
            ast::MapProjectionEntry::LiteralEntry(_, value) => reads_graph(value),
            ast::MapProjectionEntry::PropertySelector(_)
            | ast::MapProjectionEntry::AllProperties => false,
        }),
        ast::Expression::Literal(_)
        | ast::Expression::Variable(_)
        | ast::Expression::Parameter(_) => false,
    }
}

/// The column name of an item without an alias: its text, with the `*` of a
/// `count(*)` in it (`count(*) + 1`), which has no argument here.
fn heading(expression: LogicalExpression) -> String {
    fn with_star(mut expression: LogicalExpression) -> LogicalExpression {
        if let LogicalExpression::FunctionCall {
            name,
            args,
            distinct: false,
            ..
        } = &mut expression
            && args.is_empty()
            && name == "count"
        {
            args.push(LogicalExpression::Variable("*".to_string()));
            return expression;
        }
        expression.map_children(with_star)
    }
    crate::query::planner::common::expression_to_string(&with_star(expression))
}

/// Checks if an AST expression is an aggregate function call itself.
fn is_aggregate_call(expr: &ast::Expression) -> bool {
    matches!(expr, ast::Expression::FunctionCall { name, .. } if is_aggregate_function(name))
}

/// Checks if an AST expression contains an aggregate function call.
fn contains_aggregate(expr: &ast::Expression) -> bool {
    match expr {
        ast::Expression::FunctionCall { name, args, .. } => {
            is_aggregate_function(name) || args.iter().any(contains_aggregate)
        }
        ast::Expression::Binary { left, right, .. }
        | ast::Expression::IndexAccess {
            base: left,
            index: right,
        } => contains_aggregate(left) || contains_aggregate(right),
        ast::Expression::Unary { operand, .. } => contains_aggregate(operand),
        ast::Expression::PropertyAccess { base, .. } => contains_aggregate(base),
        ast::Expression::SliceAccess { base, start, end } => {
            contains_aggregate(base)
                || start.as_deref().is_some_and(contains_aggregate)
                || end.as_deref().is_some_and(contains_aggregate)
        }
        ast::Expression::Case {
            input,
            whens,
            else_clause,
        } => {
            input.as_deref().is_some_and(contains_aggregate)
                || whens
                    .iter()
                    .any(|(w, t)| contains_aggregate(w) || contains_aggregate(t))
                || else_clause.as_deref().is_some_and(contains_aggregate)
        }
        ast::Expression::List(items) => items.iter().any(contains_aggregate),
        ast::Expression::Map(entries) => entries.iter().any(|(_, value)| contains_aggregate(value)),
        ast::Expression::ListComprehension {
            list,
            filter,
            projection,
            ..
        } => {
            contains_aggregate(list)
                || filter.as_deref().is_some_and(contains_aggregate)
                || projection.as_deref().is_some_and(contains_aggregate)
        }
        ast::Expression::ListPredicate {
            list, predicate, ..
        } => contains_aggregate(list) || contains_aggregate(predicate),
        ast::Expression::Reduce {
            initial,
            list,
            expression,
            ..
        } => {
            contains_aggregate(initial)
                || contains_aggregate(list)
                || contains_aggregate(expression)
        }
        ast::Expression::MapProjection { entries, .. } => entries.iter().any(|entry| match entry {
            ast::MapProjectionEntry::LiteralEntry(_, value) => contains_aggregate(value),
            ast::MapProjectionEntry::PropertySelector(_)
            | ast::MapProjectionEntry::AllProperties => false,
        }),
        ast::Expression::Literal(_)
        | ast::Expression::Variable(_)
        | ast::Expression::Parameter(_)
        | ast::Expression::Exists(_)
        | ast::Expression::PatternPredicate(_)
        | ast::Expression::CountSubquery(_)
        | ast::Expression::PatternComprehension { .. } => false,
    }
}

/// The call for `name(args)` in Cypher, as [`resolve_call`] builds it, except
/// that openCypher's temporal constructors are its own functions: they read
/// its text forms (`date('2015-W30-2')`), and its `datetime()` and `time()`
/// are zoned: they keep the input's offset, and are at +00:00 without one
/// (`localdatetime()` and `localtime()` are the local ones, as GQL's
/// `datetime` and `time` are).
fn resolve_cypher_call(name: &str, args: Vec<LogicalExpression>) -> Result<LogicalExpression> {
    let constructor = [
        ("date", BuiltinFunction::OpenCypherDate),
        ("localtime", BuiltinFunction::OpenCypherLocalTime),
        ("time", BuiltinFunction::OpenCypherTime),
        ("localdatetime", BuiltinFunction::OpenCypherLocalDatetime),
        ("datetime", BuiltinFunction::OpenCypherDatetime),
        ("duration", BuiltinFunction::OpenCypherDuration),
    ]
    .into_iter()
    .find(|(constructor, _)| name.eq_ignore_ascii_case(constructor));
    let Some((_, function)) = constructor else {
        return resolve_call(name, args, false);
    };
    let mut call = resolve_call(function.name(), args, false)?;
    if let LogicalExpression::FunctionCall { name: called, .. } = &mut call {
        *called = name.to_string();
    }
    Ok(call)
}

/// The column of a `sum`, read as openCypher reads it: the sum of no values
/// (no rows, or only nulls) is 0, where GQL and SQL give null, so the column
/// reads as `coalesce(column, 0)`.
fn sum_of_no_values_is_zero(column: LogicalExpression) -> LogicalExpression {
    LogicalExpression::builtin(
        BuiltinFunction::Coalesce,
        vec![column, LogicalExpression::Literal(Value::Int64(0))],
    )
}

/// The match branch of a path MERGE: `path` keeping the entries of its property maps whose
/// value is a literal other than null, and the condition for each other entry, all of them
/// joined by `AND` (`None` when there are none). An insert stores no null, so the match takes
/// an element whose key is absent or null for a null value: `x.k IS NULL` for a literal null,
/// and `x.k = v OR (v IS NULL AND x.k IS NULL)` for a value known only as the statement runs
/// (a parameter, a computed value). A literal value stays an entry of the pattern, which an
/// index on the key serves. Every element of `path` has a name. GQL's MERGE reads its entries
/// the same way.
fn merge_match_entries(mut path: ast::PathPattern) -> (ast::PathPattern, Option<ast::Expression>) {
    let mut conditions = Vec::new();
    let mut take = |variable: Option<&String>, properties: &mut Vec<(String, ast::Expression)>| {
        let Some(variable) = variable else {
            return;
        };
        properties.retain(|(key, value)| {
            let property = || ast::Expression::PropertyAccess {
                base: Box::new(ast::Expression::Variable(variable.clone())),
                property: key.clone(),
            };
            let is_null = |operand: ast::Expression| ast::Expression::Unary {
                op: ast::UnaryOp::IsNull,
                operand: Box::new(operand),
            };
            let binary = |left: ast::Expression, op: ast::BinaryOp, right: ast::Expression| {
                ast::Expression::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                }
            };
            match value {
                ast::Expression::Literal(ast::Literal::Null) => {
                    conditions.push(is_null(property()));
                }
                ast::Expression::Literal(_) => return true,
                value => conditions.push(binary(
                    binary(property(), ast::BinaryOp::Eq, value.clone()),
                    ast::BinaryOp::Or,
                    binary(
                        is_null(value.clone()),
                        ast::BinaryOp::And,
                        is_null(property()),
                    ),
                )),
            }
            false
        });
    };
    take(path.start.variable.as_ref(), &mut path.start.properties);
    for rel in &mut path.chain {
        take(rel.variable.as_ref(), &mut rel.properties);
        take(rel.target.variable.as_ref(), &mut rel.target.properties);
    }
    let predicate = conditions
        .into_iter()
        .reduce(|left, right| ast::Expression::Binary {
            left: Box::new(left),
            op: ast::BinaryOp::And,
            right: Box::new(right),
        });
    (path, predicate)
}

/// `input` projected to `columns`, each read by its name: what a WITH passes
/// on after the variables its WHERE or ORDER BY needed are dropped.
fn project_columns(input: LogicalOperator, columns: Vec<String>) -> LogicalOperator {
    LogicalOperator::Project(ProjectOp {
        projections: columns
            .into_iter()
            .map(|name| Projection {
                expression: LogicalExpression::Variable(name),
                alias: None,
            })
            .collect(),
        input: Box::new(input),
        pass_through_input: false,
        group_variables: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::limits::MAX_PLAN_DEPTH;
    use crate::query::plan::{FilterOp, LimitOp, SkipOp, SortOp};

    /// [`super::translate`] under the default parse limits.
    fn translate(query: &str) -> Result<LogicalPlan> {
        super::translate(
            query,
            &grafeo_adapters::query::limits::ParseLimits::default(),
        )
    }

    /// The plan of a query that ends with an update, under the `RETURN` of
    /// no items that gives it no result.
    fn without_result(plan: &LogicalPlan) -> &LogicalOperator {
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!(
                "a query ending with an update has no result: {:?}",
                plan.root
            );
        };
        assert!(ret.items.is_empty(), "no columns: {ret:?}");
        &ret.input
    }

    // === Plan depth ===

    /// Translates `query` clause by clause and checks after each that the plan
    /// nests no deeper than its bound says. Whether the last one has a bound.
    fn last_clause_is_bounded(query: &str) -> bool {
        let ast::Statement::Query(parsed) = cypher::parse(query).unwrap() else {
            panic!("not a query: {query}");
        };
        let translator = CypherTranslator::new(query);
        let mut plan = None;
        for clause in &parsed.clauses {
            let translated = translator.translate_clause(clause, plan).unwrap();
            let bound = translator.plan_depth.get();
            let bound = bound.operators.saturating_add(bound.expression);
            let depth = DepthBound::UNKNOWN.check(&mut translated.clone()).unwrap();
            assert!(
                depth.operators <= bound,
                "{} levels, at most {bound} expected, after {clause:?} of {query}",
                depth.operators
            );
            plan = Some(translated);
        }
        levels_added(parsed.clauses.last().unwrap()).is_some()
    }

    /// `clause`, `count` times, each `#` in it the number of the time.
    fn numbered(clause: &str, count: usize) -> String {
        (0..count)
            .map(|number| clause.replace('#', &number.to_string()) + " ")
            .collect()
    }

    /// Each kind of expression, 18 levels of it, as the deepest part of each
    /// clause that takes one: a level too few per expression shows.
    #[test]
    fn the_depth_bound_holds_for_each_expression_in_each_clause() {
        let kinds = [
            "(@ AND true)",
            "(true OR @)",
            "(@ XOR n.b)",
            "(@ = 1)",
            "(@ <> 1)",
            "(1 < @)",
            "(@ + 1)",
            "(2 ^ @)",
            "(@ IN [1, 2])",
            "(1 IN [@])",
            "(@ STARTS WITH 'a')",
            "(@ =~ 'a')",
            "(NOT @)",
            "(-@)",
            "(@ IS NULL)",
            "(@ IS NOT NULL)",
            "[@]",
            "[1, [2, @]]",
            "{k: @}",
            "{k: @}.k",
            "coalesce(@, $p)",
            "coalesce(@, n).k",
            "toString(@)",
            "date(@)",
            "size([@])",
        ];
        let clauses = [
            "MATCH (n) WHERE @",
            "MATCH (n) OPTIONAL MATCH (n)-[r]->(m) WHERE @",
            "MATCH (n) MATCH (m {k: @})",
            "MATCH (n) MATCH (m:A:B {j: 1, k: @})-[r:R {k: @}]->(o:A:B {k: @})",
            "MATCH (n) MATCH (n)-[r:R WHERE @]->(n)",
            "MATCH (n) MATCH (n)-[r:R*1..2 {k: @}]->(m)",
            "MATCH (n) MATCH (n)-[r:R*3..1 {j: 1, k: @}]->(m)",
            "MATCH (n) OPTIONAL MATCH (n)-[r:R {k: @}]->(m:A {k: @, j: n.v})",
            "MATCH (n) OPTIONAL MATCH (m)-[r:R WHERE @ AND ((n.a AND n.b) AND (n.c AND n.d))]->(o)",
            "MATCH (n) OPTIONAL MATCH (m {k: @}) WHERE @ AND ((n.a AND n.b) AND (n.c AND m.d))",
            "MATCH (n) MERGE (m:A {k: @})",
            "MATCH (n) MERGE (m) ON CREATE SET m.k = @ ON MATCH SET m.j = 1, m.k = @",
            "MATCH (n) WITH count(@) AS x",
            "MATCH (n) WITH DISTINCT @ AS x, sum(n.v) + 1 AS y WHERE y > 1",
            "MATCH (n) WITH n.v AS x ORDER BY @",
            "MATCH (n) WITH n.v AS x WHERE n.j = 1 ORDER BY 1, @",
            "MATCH (n) RETURN @ AS x, coalesce(sum(@), 1) AS y",
            "MATCH (n) RETURN n ORDER BY @",
            "MATCH (n) UNWIND @ AS x",
            "MATCH (n) WITH n, @ AS x",
            "MATCH (n) WITH DISTINCT n, @ AS x WHERE @",
            "MATCH (n) WITH *, @ AS x WHERE @",
            "MATCH (n) WITH 1 AS x WHERE @ UNWIND [1] AS y",
            "MATCH (n) RETURN @ AS x",
            "MATCH (n) RETURN DISTINCT @ AS x",
            "MATCH (n) RETURN *, @ AS x",
        ];
        for kind in kinds {
            let nested = (0..18).fold("n.v".to_string(), |below, _| kind.replace('@', &below));
            for clause in clauses {
                let query = clause.replace('@', &nested);
                assert!(last_clause_is_bounded(&query), "no bound: {query}");
            }
        }
    }

    /// Each kind of clause and pattern several times, so that an operator too
    /// few per clause, hop or pattern shows.
    #[test]
    fn the_depth_bound_holds_for_each_clause_and_pattern() {
        let hops = "-[:R {k: 1}]->(:A:B {k: 1})".repeat(8);
        // The most a hop adds. One in a clause has no filter that compares
        // the relationships, whose own bound would hide an operator too few.
        let fullest = "-[:R*3..1 {k: 1} WHERE n.k = 1]->(n:A:B {k: 1})";
        let cycles = fullest.repeat(6);
        let disjoint = ", (:A:B {k: 1})".repeat(8);
        let shared = ", (n)-[:R]->(:A)".repeat(8);
        let labels = ":L".repeat(40);
        let entries = (0..40)
            .map(|key| format!("k{key}: 1"))
            .collect::<Vec<_>>()
            .join(", ");
        for (first, repeated, count) in [
            ("MATCH (n)", format!("MATCH (n:A:B {{k: 1}}){hops}"), 2),
            ("MATCH (n)", format!("MATCH (n){cycles}"), 2),
            ("MATCH (n)", format!("MATCH (n){fullest}"), 14),
            ("MATCH (n)", format!("MATCH (n){disjoint}"), 3),
            ("", format!("MATCH (n){shared}"), 1),
            ("MATCH (n)", format!("MATCH (n){shared}"), 3),
            ("", format!("MATCH (n{labels} {{{entries}}})"), 9),
            ("", "MATCH (n)".to_string(), 40),
            ("", "UNWIND [1] AS x".to_string(), 1),
            ("UNWIND [1] AS n", "UNWIND [n] AS x".to_string(), 40),
            ("", "WITH 1 AS n".to_string(), 40),
            ("", "WITH *".to_string(), 1),
            ("MATCH (n)", "WITH * WHERE n.k = 1".to_string(), 40),
            (
                "MATCH (n)",
                "MATCH (m) WITH DISTINCT n WHERE n.k = 1".to_string(),
                20,
            ),
            (
                "MATCH (n)",
                "MATCH (m) WITH n WHERE m.k = 1".to_string(),
                20,
            ),
            (
                "MATCH (n) OPTIONAL MATCH (n)-->(m)",
                "WHERE m.k = 1 AND n.k = 1".to_string(),
                1,
            ),
            (
                "MATCH (n)",
                "OPTIONAL MATCH (:C)-[:R]->(:A:B {k: n.v})".to_string(),
                16,
            ),
            (
                "MATCH (n)",
                "OPTIONAL MATCH (m {k: n.v}) WHERE m.k = 1 AND n.k = 1".to_string(),
                16,
            ),
            ("", "OPTIONAL MATCH (m)".to_string(), 40),
            ("", "MERGE (n#)".to_string(), 40),
            (
                "",
                "MERGE (n#:A {k: 1}) ON CREATE SET n#.v = 1".to_string(),
                40,
            ),
            ("MATCH (n)", "WITH n ORDER BY n.v".to_string(), 40),
            ("MATCH (n)", "MATCH (m) WITH n ORDER BY m.v".to_string(), 25),
            (
                "MATCH (n)",
                "MATCH (m) WITH n WHERE m.v = 1 ORDER BY m.v SKIP 1 MATCH (o)".to_string(),
                12,
            ),
            ("MATCH (n)", "WITH n, count(*) AS c".to_string(), 40),
            (
                "MATCH (n)",
                "WITH DISTINCT n, sum(n.v) AS c WHERE c > 1".to_string(),
                25,
            ),
            ("", "RETURN count(*) AS c".to_string(), 1),
            ("MATCH (n)", "RETURN *, sum(n.v) AS c".to_string(), 1),
            ("MATCH (n)", "RETURN *".to_string(), 1),
            ("", "RETURN 1 AS x".to_string(), 1),
            ("MATCH (n) RETURN n", "SKIP 1".to_string(), 1),
            ("MATCH (n) RETURN n", "LIMIT 1".to_string(), 1),
        ] {
            for count in 1..=count {
                let query = format!("{first} {}", numbered(&repeated, count));
                assert!(last_clause_is_bounded(&query), "no bound: {query}");
            }
        }
    }

    /// A projection to the columns of a WITH whose WHERE reads others comes
    /// with the next clause, after the plan was measured.
    #[test]
    fn the_depth_bound_holds_for_a_projection_after_the_measure() {
        for next in [
            "MATCH (m)",
            "MATCH (m), (x)",
            "OPTIONAL MATCH (m)",
            "UNWIND [1] AS y",
            "WITH *",
            "WITH x",
            "WITH count(*) AS y",
            "MERGE (m)",
            "RETURN *",
            "RETURN x",
        ] {
            for before in 100..=MAX_PLAN_DEPTH - 6 {
                let query = format!(
                    "{} MATCH (n) WITH 1 AS x WHERE n.v = 1 {next}",
                    "MATCH (n) ".repeat(before)
                );
                assert!(last_clause_is_bounded(&query), "no bound: {query}");
            }
        }
    }

    /// In the body of a CALL the imports a clause leaves out pass on: beside
    /// an aggregate, by a join.
    #[test]
    fn the_depth_bound_holds_for_the_imports_of_a_call_body() {
        for clause in [
            "WITH m",
            "WITH m, count(*) AS c",
            "WITH m, count(*) + n.v AS c",
            "WITH DISTINCT m, sum(n.v) + n.v AS c WHERE c > 1",
            "WITH m ORDER BY n.v",
            "OPTIONAL MATCH (n)-->(m)",
            "MERGE (n#)",
        ] {
            for count in 1..=12 {
                let query = format!(
                    "MATCH (n) CALL (n) {{ MATCH (m) {} RETURN count(*) + n.v AS r }} RETURN r",
                    numbered(clause, count)
                );
                assert!(last_clause_is_bounded(&query), "no bound: {query}");
            }
        }
    }

    // === Basic MATCH Tests ===

    #[test]
    fn test_translate_simple_match() {
        let plan = translate("MATCH (n:Person) RETURN n").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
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

    #[test]
    fn test_translate_dotted_map_key_access() {
        let return_expression = |query: &str| {
            let plan = translate(query).unwrap();
            let LogicalOperator::Return(ret) = &plan.root else {
                panic!("Expected Return");
            };
            format!("{:?}", ret.items[0].expression)
        };
        let meta = LogicalExpression::Property {
            variable: "n".to_string(),
            property: "meta".to_string(),
        };
        let key = |base: LogicalExpression, key: &str| LogicalExpression::MapAccess {
            base: Box::new(base),
            key: key.to_string(),
        };
        // `n.meta.route` reads key `route` of the map in `n.meta`, and chains.
        assert_eq!(
            return_expression("MATCH (n) RETURN n.meta.route"),
            format!("{:?}", key(meta.clone(), "route"))
        );
        assert_eq!(
            return_expression("MATCH (n) RETURN n.meta.a.b"),
            format!("{:?}", key(key(meta, "a"), "b"))
        );
        // A node that a function returns is read like a node variable.
        assert_eq!(
            return_expression("MATCH ()-[r]->() RETURN startNode(r).name"),
            format!(
                "{:?}",
                key(
                    LogicalExpression::FunctionCall {
                        callee: crate::query::plan::Callee::named("startNode"),
                        name: "startNode".to_string(),
                        args: vec![LogicalExpression::Variable("r".to_string())],
                        distinct: false,
                    },
                    "name"
                )
            )
        );
        // A string is neither a map nor a node.
        let err = translate("MATCH (n) RETURN toUpper(n.name).x").unwrap_err();
        assert!(err.to_string().contains("not a map value"), "{err}");
    }

    #[test]
    fn test_translate_match_with_where() {
        let plan = translate("MATCH (n:Person) WHERE n.age > 30 RETURN n").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::Filter(filter) = ret.input.as_ref() {
                if let LogicalExpression::Binary { op, .. } = &filter.predicate {
                    assert_eq!(*op, BinaryOp::Gt);
                }
            } else {
                panic!("Expected Filter");
            }
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_match_return_distinct() {
        let plan = translate("MATCH (n:Person) RETURN DISTINCT n.name").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert!(ret.distinct);
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_match_return_all() {
        let plan = translate("MATCH (n:Person) RETURN *").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            if let LogicalExpression::Variable(v) = &ret.items[0].expression {
                assert_eq!(v, STAR);
            }
        } else {
            panic!("Expected Return");
        }
    }

    // === Path Pattern Tests ===

    #[test]
    fn test_translate_outgoing_relationship() {
        let plan = translate("MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b").unwrap();

        // Find the Expand operator
        fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
            match op {
                LogicalOperator::Expand(e) => Some(e),
                LogicalOperator::Return(r) => find_expand(&r.input),
                LogicalOperator::Filter(f) => find_expand(&f.input),
                _ => None,
            }
        }

        let expand = find_expand(&plan.root).expect("Expected Expand");
        assert_eq!(expand.direction, ExpandDirection::Outgoing);
        assert_eq!(expand.edge_types, vec!["KNOWS".to_string()]);
    }

    #[test]
    fn test_translate_incoming_relationship() {
        let plan = translate("MATCH (a:Person)<-[:KNOWS]-(b:Person) RETURN a, b").unwrap();

        fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
            match op {
                LogicalOperator::Expand(e) => Some(e),
                LogicalOperator::Return(r) => find_expand(&r.input),
                LogicalOperator::Filter(f) => find_expand(&f.input),
                _ => None,
            }
        }

        let expand = find_expand(&plan.root).expect("Expected Expand");
        assert_eq!(expand.direction, ExpandDirection::Incoming);
    }

    #[test]
    fn test_translate_variable_length_path() {
        let plan = translate("MATCH (a:Person)-[:KNOWS*1..3]->(b:Person) RETURN a, b").unwrap();

        fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
            match op {
                LogicalOperator::Expand(e) => Some(e),
                LogicalOperator::Return(r) => find_expand(&r.input),
                LogicalOperator::Filter(f) => find_expand(&f.input),
                _ => None,
            }
        }

        let expand = find_expand(&plan.root).expect("Expected Expand");
        assert_eq!(expand.min_hops, 1);
        assert_eq!(expand.max_hops, Some(3));
    }

    // === Mutation Tests ===

    #[test]
    fn test_translate_create_node() {
        let plan = translate("CREATE (n:Person {name: 'Alix'})").unwrap();

        let LogicalOperator::Create(create) = without_result(&plan) else {
            panic!("Expected Create, got {:?}", without_result(&plan));
        };
        let [
            CreateElement::Node {
                variable,
                labels,
                properties,
            },
        ] = create.elements.as_slice()
        else {
            panic!("Expected one node, got {:?}", create.elements);
        };
        assert_eq!(variable, "n");
        assert_eq!(labels, &vec!["Person".to_string()]);
        assert_eq!(properties.len(), 1);
        assert_eq!(properties[0].0, "name");
    }

    #[test]
    fn test_translate_create_path() {
        let plan = translate("CREATE (a:Person)-[:KNOWS]->(b:Person)").unwrap();

        // Both nodes, then the edge between them, in one Create.
        let LogicalOperator::Create(create) = without_result(&plan) else {
            panic!("Expected Create, got {:?}", without_result(&plan));
        };
        let [
            CreateElement::Node { variable: a, .. },
            CreateElement::Node { variable: b, .. },
            CreateElement::Edge {
                from_variable,
                to_variable,
                edge_type,
                ..
            },
        ] = create.elements.as_slice()
        else {
            panic!("Expected two nodes and an edge, got {:?}", create.elements);
        };
        assert_eq!((a.as_str(), b.as_str()), ("a", "b"));
        assert_eq!((from_variable, to_variable), (a, b));
        assert_eq!(edge_type, "KNOWS");
    }

    #[test]
    fn test_translate_delete_node() {
        let plan = translate("MATCH (n:Person) DELETE n").unwrap();

        if let LogicalOperator::Delete(delete) = without_result(&plan) {
            assert_eq!(delete.variables, ["n"]);
            if let LogicalOperator::NodeScan(scan) = delete.input.as_ref() {
                assert_eq!(scan.variable, "n");
                assert_eq!(scan.label, Some("Person".into()));
            } else {
                panic!("Expected NodeScan input");
            }
        } else {
            panic!("Expected Delete, got {:?}", without_result(&plan));
        }
    }

    #[test]
    fn test_translate_set_property() {
        let plan = translate("MATCH (n:Person) SET n.name = 'Gus' RETURN n").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::SetProperty(set) = ret.input.as_ref() {
                assert_eq!(set.variable, "n");
                assert_eq!(set.properties.len(), 1);
                assert_eq!(set.properties[0].0, "name");
                assert!(!set.replace);
            } else {
                panic!("Expected SetProperty");
            }
        } else {
            panic!("Expected Return, got {:?}", plan.root);
        }
    }

    #[test]
    fn test_translate_set_multiple_properties() {
        let plan = translate(
            "MATCH (n:Person) SET n.name = 'Alix', n.age = 30, n.next = n.age + 1, n.city = $city \
             RETURN n",
        )
        .unwrap();

        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return");
        };
        // Constants set on one node share an operator, in order; a value
        // that reads the node gets its own, so it reads the earlier writes,
        // and the constant after it another.
        let LogicalOperator::SetProperty(city) = ret.input.as_ref() else {
            panic!("Expected SetProperty");
        };
        let LogicalOperator::SetProperty(next) = city.input.as_ref() else {
            panic!("Expected SetProperty below");
        };
        let LogicalOperator::SetProperty(constants) = next.input.as_ref() else {
            panic!("Expected SetProperty below");
        };
        let names = |set: &SetPropertyOp| -> Vec<String> {
            set.properties
                .iter()
                .map(|(name, _)| name.clone())
                .collect()
        };
        assert_eq!(names(constants), ["name", "age"]);
        assert_eq!(names(next), ["next"]);
        assert_eq!(names(city), ["city"]);
        assert!(matches!(
            constants.input.as_ref(),
            LogicalOperator::Filter(_) | LogicalOperator::NodeScan(_)
        ));
    }

    #[test]
    fn test_translate_remove_property() {
        let plan = translate("MATCH (n:Person) REMOVE n.name RETURN n").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::SetProperty(set) = ret.input.as_ref() {
                // REMOVE property is translated to SET property = null
                assert_eq!(set.variable, "n");
                assert_eq!(set.properties.len(), 1);
                assert_eq!(set.properties[0].0, "name");
                // Value should be Null
                if let LogicalExpression::Literal(Value::Null) = &set.properties[0].1 {
                    // OK
                } else {
                    panic!("Expected Null value for REMOVE");
                }
            } else {
                panic!("Expected SetProperty");
            }
        } else {
            panic!("Expected Return, got {:?}", plan.root);
        }
    }

    #[test]
    fn test_translate_remove_label() {
        let plan = translate("MATCH (n:Person:Admin) REMOVE n:Admin RETURN n").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::RemoveLabel(remove) = ret.input.as_ref() {
                assert_eq!(remove.variable, "n");
                assert_eq!(remove.labels, vec!["Admin".to_string()]);
            } else {
                panic!("Expected RemoveLabel");
            }
        } else {
            panic!("Expected Return, got {:?}", plan.root);
        }
    }

    // === WITH, UNWIND, ORDER BY, SKIP, LIMIT Tests ===

    #[test]
    fn test_translate_with_clause() {
        let plan = translate("MATCH (n:Person) WITH n.name AS name RETURN name").unwrap();

        // Find Project operator
        fn find_project(op: &LogicalOperator) -> Option<&ProjectOp> {
            match op {
                LogicalOperator::Project(p) => Some(p),
                LogicalOperator::Return(r) => find_project(&r.input),
                LogicalOperator::Filter(f) => find_project(&f.input),
                _ => None,
            }
        }

        let project = find_project(&plan.root).expect("Expected Project");
        assert_eq!(project.projections.len(), 1);
        assert_eq!(project.projections[0].alias.as_deref(), Some("name"));
    }

    #[test]
    fn test_translate_with_distinct() {
        let plan = translate("MATCH (n:Person) WITH DISTINCT n.city AS city RETURN city").unwrap();

        // Find Distinct operator
        fn find_distinct(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Distinct(_) => true,
                LogicalOperator::Return(r) => find_distinct(&r.input),
                LogicalOperator::Project(p) => find_distinct(&p.input),
                LogicalOperator::Filter(f) => find_distinct(&f.input),
                _ => false,
            }
        }

        assert!(find_distinct(&plan.root));
    }

    #[test]
    fn test_translate_unwind() {
        let plan = translate("UNWIND [1, 2, 3] AS x RETURN x").unwrap();

        // Find Unwind operator
        fn find_unwind(op: &LogicalOperator) -> Option<&UnwindOp> {
            match op {
                LogicalOperator::Unwind(u) => Some(u),
                LogicalOperator::Return(r) => find_unwind(&r.input),
                _ => None,
            }
        }

        let unwind = find_unwind(&plan.root).expect("Expected Unwind");
        assert_eq!(unwind.variable, "x");
    }

    #[test]
    fn test_translate_order_by() {
        let plan = translate("MATCH (n:Person) RETURN n ORDER BY n.name").unwrap();

        fn find_sort(op: &LogicalOperator) -> Option<&SortOp> {
            match op {
                LogicalOperator::Sort(s) => Some(s),
                LogicalOperator::Return(r) => find_sort(&r.input),
                _ => None,
            }
        }

        let sort = find_sort(&plan.root).expect("Expected Sort");
        assert_eq!(sort.keys.len(), 1);
        assert_eq!(sort.keys[0].order, SortOrder::Ascending);
    }

    #[test]
    fn test_translate_order_by_desc() {
        let plan = translate("MATCH (n:Person) RETURN n ORDER BY n.age DESC").unwrap();

        fn find_sort(op: &LogicalOperator) -> Option<&SortOp> {
            match op {
                LogicalOperator::Sort(s) => Some(s),
                LogicalOperator::Return(r) => find_sort(&r.input),
                _ => None,
            }
        }

        let sort = find_sort(&plan.root).expect("Expected Sort");
        assert_eq!(sort.keys[0].order, SortOrder::Descending);
    }

    #[test]
    fn test_translate_limit() {
        let plan = translate("MATCH (n:Person) RETURN n LIMIT 10").unwrap();

        fn find_limit(op: &LogicalOperator) -> Option<&LimitOp> {
            match op {
                LogicalOperator::Limit(l) => Some(l),
                LogicalOperator::Return(r) => find_limit(&r.input),
                _ => None,
            }
        }

        let limit = find_limit(&plan.root).expect("Expected Limit");
        assert_eq!(limit.count, 10);
    }

    #[test]
    fn test_translate_skip() {
        let plan = translate("MATCH (n:Person) RETURN n SKIP 5").unwrap();

        fn find_skip(op: &LogicalOperator) -> Option<&SkipOp> {
            match op {
                LogicalOperator::Skip(s) => Some(s),
                LogicalOperator::Return(r) => find_skip(&r.input),
                LogicalOperator::Limit(l) => find_skip(&l.input),
                _ => None,
            }
        }

        let skip = find_skip(&plan.root).expect("Expected Skip");
        assert_eq!(skip.count, 5);
    }

    // === MERGE Tests ===

    #[test]
    fn test_translate_merge() {
        let plan = translate("MERGE (n:Person {name: 'Alix'})").unwrap();

        if let LogicalOperator::Merge(merge) = without_result(&plan) {
            assert_eq!(merge.variable, "n");
            assert_eq!(merge.labels, vec!["Person".to_string()]);
            assert_eq!(merge.match_properties.len(), 1);
            assert_eq!(merge.match_properties[0].0, "name");
        } else {
            panic!("Expected Merge, got {:?}", without_result(&plan));
        }
    }

    #[test]
    fn test_translate_merge_on_create() {
        let plan =
            translate("MERGE (n:Person {name: 'Alix'}) ON CREATE SET n.created = true").unwrap();

        if let LogicalOperator::Merge(merge) = without_result(&plan) {
            assert_eq!(merge.on_create.len(), 1);
            assert_eq!(merge.on_create[0].0, "created");
        } else {
            panic!("Expected Merge, got {:?}", without_result(&plan));
        }
    }

    // === Expression Tests ===

    #[test]
    fn test_translate_list_expression() {
        // Cypher requires MATCH before RETURN, so use UNWIND to test list
        let plan = translate("UNWIND [1, 2, 3] AS x RETURN x").unwrap();

        fn find_unwind(op: &LogicalOperator) -> Option<&UnwindOp> {
            match op {
                LogicalOperator::Unwind(u) => Some(u),
                LogicalOperator::Return(r) => find_unwind(&r.input),
                _ => None,
            }
        }

        let unwind = find_unwind(&plan.root).expect("Expected Unwind");
        if let LogicalExpression::List(items) = &unwind.expression {
            assert_eq!(items.len(), 3);
        } else {
            panic!("Expected List expression");
        }
    }

    #[test]
    fn test_translate_map_expression() {
        // Test map in CREATE with properties
        let plan = translate("CREATE (n:Person {name: 'Alix', age: 30})").unwrap();

        if let LogicalOperator::Create(create) = without_result(&plan) {
            assert_eq!(create.elements[0].properties().len(), 2);
        } else {
            panic!("Expected Create");
        }
    }

    #[test]
    fn test_translate_function_call() {
        // Use toUpper which is a simple function
        let plan = translate("MATCH (n:Person) RETURN toUpper(n.name)").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalExpression::FunctionCall { name, args, .. } = &ret.items[0].expression {
                assert_eq!(name.to_lowercase(), "toupper");
                assert_eq!(args.len(), 1);
            } else {
                panic!("Expected FunctionCall, got {:?}", ret.items[0].expression);
            }
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_case_expression() {
        let plan =
            translate("MATCH (n:Person) RETURN CASE WHEN n.age > 18 THEN 'adult' ELSE 'minor' END")
                .unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalExpression::Case {
                when_clauses,
                else_clause,
                ..
            } = &ret.items[0].expression
            {
                assert_eq!(when_clauses.len(), 1);
                assert!(else_clause.is_some());
            } else {
                panic!("Expected Case expression");
            }
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_parameter() {
        let plan = translate("MATCH (n:Person) WHERE n.name = $name RETURN n").unwrap();

        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        if let LogicalExpression::Binary { right, .. } = &filter.predicate {
            if let LogicalExpression::Parameter(p) = right.as_ref() {
                assert_eq!(p, "name");
            } else {
                panic!("Expected Parameter");
            }
        }
    }

    // === Error Handling Tests ===

    #[test]
    fn test_translate_binary_op_all() {
        let translator = CypherTranslator::new("");

        // Test all supported binary ops
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Eq).unwrap(),
            BinaryOp::Eq
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Ne).unwrap(),
            BinaryOp::Ne
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Lt).unwrap(),
            BinaryOp::Lt
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Le).unwrap(),
            BinaryOp::Le
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Gt).unwrap(),
            BinaryOp::Gt
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Ge).unwrap(),
            BinaryOp::Ge
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::And).unwrap(),
            BinaryOp::And
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Or).unwrap(),
            BinaryOp::Or
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Xor).unwrap(),
            BinaryOp::Xor
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Add).unwrap(),
            BinaryOp::Add
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Sub).unwrap(),
            BinaryOp::Sub
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Mul).unwrap(),
            BinaryOp::Mul
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Div).unwrap(),
            BinaryOp::Div
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Mod).unwrap(),
            BinaryOp::Mod
        );
    }

    #[test]
    fn test_translate_unary_op_all() {
        let translator = CypherTranslator::new("");

        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::Not).unwrap(),
            UnaryOp::Not
        );
        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::Neg).unwrap(),
            UnaryOp::Neg
        );
        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::IsNull).unwrap(),
            UnaryOp::IsNull
        );
        assert_eq!(
            translator
                .translate_unary_op(ast::UnaryOp::IsNotNull)
                .unwrap(),
            UnaryOp::IsNotNull
        );
    }

    #[test]
    fn test_translate_literal_types() {
        let translator = CypherTranslator::new("");

        // Test all literal types
        let null_lit = translator.translate_literal(&ast::Literal::Null).unwrap();
        assert!(matches!(null_lit, LogicalExpression::Literal(Value::Null)));

        let bool_lit = translator
            .translate_literal(&ast::Literal::Bool(true))
            .unwrap();
        assert!(matches!(
            bool_lit,
            LogicalExpression::Literal(Value::Bool(true))
        ));

        let int_lit = translator
            .translate_literal(&ast::Literal::Integer(42))
            .unwrap();
        assert!(matches!(
            int_lit,
            LogicalExpression::Literal(Value::Int64(42))
        ));

        let float_lit = translator
            .translate_literal(&ast::Literal::Float(std::f64::consts::PI))
            .unwrap();
        if let LogicalExpression::Literal(Value::Float64(f)) = float_lit {
            assert!((f - std::f64::consts::PI).abs() < 0.001);
        } else {
            panic!("Expected Float64");
        }
    }

    #[test]
    fn test_translate_multiple_match_clauses() {
        // Two independent MATCH clauses should produce a valid plan
        let plan = translate(
            "MATCH (a:Person) WHERE a.name = 'Alix' MATCH (b:Person) WHERE b.name = 'Gus' RETURN a.name, b.name",
        )
        .unwrap();

        // The plan should have a Return at the root
        assert!(matches!(&plan.root, LogicalOperator::Return(_)));
    }

    #[test]
    fn test_translate_merge_with_relationship() {
        // MERGE with a relationship pattern matches the whole pattern, or
        // else creates it: an Apply over an Otherwise of the two
        let plan =
            translate("MATCH (a {id: 'x'}), (b {id: 'y'}) MERGE (a)-[r:KNOWS]->(b) RETURN r")
                .unwrap();
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return at root");
        };
        let LogicalOperator::Apply(apply) = ret.input.as_ref() else {
            panic!("Expected Apply, got: {:?}", ret.input);
        };
        assert!(
            matches!(apply.subplan.as_ref(), LogicalOperator::Otherwise(_)),
            "Expected Otherwise, got: {:?}",
            apply.subplan
        );
    }

    #[test]
    fn test_translate_aggregate_count() {
        let plan = translate("MATCH (n:Person) RETURN count(n)").unwrap();
        // Should produce an Aggregate operator
        fn has_aggregate(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Aggregate(_) => true,
                LogicalOperator::Return(ret) => has_aggregate(&ret.input),
                _ => false,
            }
        }
        assert!(has_aggregate(&plan.root), "Expected Aggregate operator");
    }

    #[test]
    fn test_translate_case_inside_aggregate() {
        // sum(CASE WHEN n.type = 'x' THEN 1 ELSE 0 END) should be detected as aggregate
        let plan = translate(
            "MATCH (n:Person) RETURN sum(CASE WHEN n.type = 'source' THEN 1 ELSE 0 END) AS cnt",
        )
        .unwrap();
        fn has_aggregate(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Aggregate(_) => true,
                LogicalOperator::Return(ret) => has_aggregate(&ret.input),
                _ => false,
            }
        }
        assert!(
            has_aggregate(&plan.root),
            "Expected Aggregate operator for CASE inside aggregate"
        );
    }

    #[test]
    fn test_translate_case_wrapping_aggregate() {
        // CASE WHEN count(*) > 0 should also be detected as containing an aggregate
        let plan = translate(
            "MATCH (n:Person) RETURN CASE WHEN count(*) > 0 THEN 'yes' ELSE 'no' END AS result",
        )
        .unwrap();
        fn has_aggregate(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Aggregate(_) => true,
                LogicalOperator::Return(ret) => has_aggregate(&ret.input),
                _ => false,
            }
        }
        assert!(
            has_aggregate(&plan.root),
            "Expected Aggregate operator for CASE wrapping aggregate"
        );
    }

    #[test]
    fn test_translate_union_all() {
        let plan =
            translate("MATCH (n:Person) RETURN n.name UNION ALL MATCH (m:Animal) RETURN m.name")
                .unwrap();
        assert!(
            matches!(&plan.root, LogicalOperator::Union(_)),
            "Expected Union at root, got {:?}",
            std::mem::discriminant(&plan.root)
        );
    }

    #[test]
    fn test_translate_union_without_all_applies_distinct() {
        let plan = translate("MATCH (n:Person) RETURN n.name UNION MATCH (m:Animal) RETURN m.name")
            .unwrap();
        // UNION (without ALL) should wrap the result in Distinct
        assert!(
            matches!(&plan.root, LogicalOperator::Distinct(_)),
            "Expected Distinct at root for UNION without ALL, got {:?}",
            std::mem::discriminant(&plan.root)
        );
        if let LogicalOperator::Distinct(distinct) = &plan.root {
            assert!(
                matches!(distinct.input.as_ref(), LogicalOperator::Union(_)),
                "Expected Union inside Distinct"
            );
        }
    }

    #[test]
    fn test_translate_call_procedure() {
        let plan = translate("CALL db.labels()").unwrap();
        assert!(
            matches!(&plan.root, LogicalOperator::CallProcedure(_)),
            "Expected CallProcedure, got {:?}",
            std::mem::discriminant(&plan.root)
        );
        if let LogicalOperator::CallProcedure(call) = &plan.root {
            assert_eq!(call.name, vec!["db", "labels"]);
            assert!(call.arguments.is_empty());
            assert!(call.yield_items.is_none());
        }
    }

    #[test]
    fn test_translate_call_with_args_and_yield() {
        let plan = translate("CALL db.index.fulltext('Person', 'name') YIELD status").unwrap();
        if let LogicalOperator::CallProcedure(call) = &plan.root {
            assert_eq!(call.name, vec!["db", "index", "fulltext"]);
            assert_eq!(call.arguments.len(), 2);
            assert!(call.yield_items.is_some());
            let yields = call.yield_items.as_ref().unwrap();
            assert_eq!(yields.len(), 1);
            assert_eq!(yields[0].field_name, "status");
        } else {
            panic!("Expected CallProcedure");
        }
    }

    // === EXISTS Subquery Tests ===

    #[test]
    fn test_translate_exists_subquery() {
        let plan =
            translate("MATCH (n:Person) WHERE EXISTS { MATCH (n)-[:KNOWS]->() } RETURN n").unwrap();

        // Plan should be Return -> Filter -> NodeScan
        // with the Filter predicate being ExistsSubquery
        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::Filter(filter) = ret.input.as_ref() {
                assert!(
                    matches!(&filter.predicate, LogicalExpression::ExistsSubquery(_)),
                    "Expected ExistsSubquery predicate, got {:?}",
                    filter.predicate
                );
            } else {
                panic!("Expected Filter, got {:?}", ret.input);
            }
        } else {
            panic!("Expected Return");
        }
    }

    // === Map Projection Tests ===

    #[test]
    fn test_translate_map_projection() {
        let plan = translate("MATCH (p:Person) RETURN p { .name, .age }").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            if let LogicalExpression::MapProjection { base, entries } = &ret.items[0].expression {
                assert_eq!(base, "p");
                assert_eq!(entries.len(), 2);
                assert!(
                    matches!(&entries[0], MapProjectionEntry::PropertySelector(s) if s == "name")
                );
                assert!(
                    matches!(&entries[1], MapProjectionEntry::PropertySelector(s) if s == "age")
                );
            } else {
                panic!(
                    "Expected MapProjection expression, got {:?}",
                    ret.items[0].expression
                );
            }
        } else {
            panic!("Expected Return");
        }
    }

    // === reduce() Tests ===

    #[test]
    fn test_translate_reduce() {
        let plan = translate("MATCH (n) RETURN reduce(acc = 0, x IN [1,2,3] | acc + x)").unwrap();

        // Walk past possible Aggregate wrapping to find the Reduce expression
        fn find_reduce_expr(op: &LogicalOperator) -> Option<&LogicalExpression> {
            match op {
                LogicalOperator::Return(ret) => {
                    for item in &ret.items {
                        if matches!(&item.expression, LogicalExpression::Reduce { .. }) {
                            return Some(&item.expression);
                        }
                    }
                    find_reduce_expr(&ret.input)
                }
                LogicalOperator::Aggregate(agg) => {
                    // Check group_by expressions
                    for expr in &agg.group_by {
                        if matches!(expr, LogicalExpression::Reduce { .. }) {
                            return Some(expr);
                        }
                    }
                    find_reduce_expr(&agg.input)
                }
                _ => None,
            }
        }

        let reduce_expr =
            find_reduce_expr(&plan.root).expect("Expected Reduce expression in the plan");

        if let LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } = reduce_expr
        {
            assert_eq!(accumulator, "acc");
            assert!(matches!(
                initial.as_ref(),
                LogicalExpression::Literal(Value::Int64(0))
            ));
            assert_eq!(variable, "x");
            // The list should be a List of 3 items
            if let LogicalExpression::List(items) = list.as_ref() {
                assert_eq!(items.len(), 3);
            } else {
                panic!("Expected List for reduce iteration, got {:?}", list);
            }
            // The body should be acc + x (Binary Add)
            if let LogicalExpression::Binary { op, .. } = expression.as_ref() {
                assert_eq!(*op, BinaryOp::Add);
            } else {
                panic!("Expected Binary Add in reduce body, got {:?}", expression);
            }
        } else {
            panic!("Expected Reduce, got {:?}", reduce_expr);
        }
    }

    // === Pattern Comprehension Tests ===

    #[test]
    fn test_translate_pattern_comprehension() {
        let plan = translate("MATCH (p:Person) RETURN [(p)-[:KNOWS]->(f) | f.name]").unwrap();

        // After rewrite: Return -> Apply -> NodeScan
        // The PatternComprehension is rewritten to Apply + Aggregate(Collect) + ParameterScan
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            // Expression should now be a Variable reference (not PatternComprehension)
            assert!(
                matches!(&ret.items[0].expression, LogicalExpression::Variable(_)),
                "Expected Variable after rewrite, got {:?}",
                ret.items[0].expression
            );
            // The input should be an Apply operator
            if let LogicalOperator::Apply(apply) = ret.input.as_ref() {
                assert_eq!(apply.shared_variables, vec!["p".to_string()]);
                // Inner plan should be Aggregate(Collect)
                if let LogicalOperator::Aggregate(agg) = apply.subplan.as_ref() {
                    assert_eq!(agg.aggregates.len(), 1);
                    assert_eq!(agg.aggregates[0].function, AggregateFunction::Collect);
                    // The Expand starts from a NodeScan of `p` over the row's
                    // ParameterScan, which rebinds `p` as a node, as a MATCH does
                    let scan = anchor_scan(&agg.input)
                        .unwrap_or_else(|| panic!("Expected a NodeScan, got {:?}", agg.input));
                    assert_eq!(scan.variable, "p");
                    assert_eq!(scan.label, None);
                    assert!(
                        matches!(
                            scan.input.as_deref(),
                            Some(LogicalOperator::ParameterScan(param)) if param.columns == ["p"]
                        ),
                        "Expected the NodeScan over ParameterScan([p]), got {:?}",
                        scan.input
                    );
                } else {
                    panic!(
                        "Expected Aggregate in Apply subplan, got {:?}",
                        apply.subplan
                    );
                }
            } else {
                panic!("Expected Apply as Return input, got {:?}", ret.input);
            }
        } else {
            panic!("Expected Return");
        }
    }

    /// The leaf `NodeScan` of a pattern subplan, under its expands and filters.
    fn anchor_scan(op: &LogicalOperator) -> Option<&NodeScanOp> {
        match op {
            LogicalOperator::NodeScan(scan) => Some(scan),
            LogicalOperator::Expand(expand) => anchor_scan(&expand.input),
            LogicalOperator::Filter(filter) => anchor_scan(&filter.input),
            LogicalOperator::Aggregate(aggregate) => anchor_scan(&aggregate.input),
            LogicalOperator::Apply(apply) => anchor_scan(&apply.subplan),
            LogicalOperator::Return(ret) => anchor_scan(&ret.input),
            _ => None,
        }
    }

    #[test]
    fn test_translate_pattern_comprehension_keeps_the_anchor_label() {
        let plan = translate("MATCH (p) RETURN [(p:Person)-[:KNOWS]->(f) | f.name]").unwrap();
        let scan = anchor_scan(&plan.root).expect("a NodeScan in the comprehension");
        assert_eq!(scan.variable, "p");
        assert_eq!(scan.label.as_deref(), Some("Person"));
        assert!(matches!(
            scan.input.as_deref(),
            Some(LogicalOperator::ParameterScan(_))
        ));
    }

    // === COUNT Subquery Tests ===

    #[test]
    fn test_translate_count_subquery() {
        let plan =
            translate("MATCH (p:Person) RETURN COUNT { MATCH (p)-[:KNOWS]->() } AS cnt").unwrap();

        // The COUNT subquery should appear as a CountSubquery expression
        fn find_count_subquery(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Return(ret) => {
                    ret.items
                        .iter()
                        .any(|item| matches!(&item.expression, LogicalExpression::CountSubquery(_)))
                        || find_count_subquery(&ret.input)
                }
                LogicalOperator::Aggregate(agg) => {
                    agg.group_by
                        .iter()
                        .any(|expr| matches!(expr, LogicalExpression::CountSubquery(_)))
                        || find_count_subquery(&agg.input)
                }
                _ => false,
            }
        }

        assert!(
            find_count_subquery(&plan.root),
            "Expected CountSubquery in the plan, got {:?}",
            plan.root
        );
    }

    // === CALL Subquery Tests ===

    #[test]
    fn test_translate_call_subquery() {
        let plan = translate(
            "MATCH (p:Person) CALL { WITH p MATCH (p)-[:KNOWS]->(f) RETURN count(f) AS cnt } RETURN p.name, cnt",
        )
        .unwrap();

        // The plan should have an Apply operator for the CALL subquery
        fn find_apply(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Apply(_) => true,
                LogicalOperator::Return(ret) => find_apply(&ret.input),
                LogicalOperator::Filter(f) => find_apply(&f.input),
                LogicalOperator::Sort(s) => find_apply(&s.input),
                _ => false,
            }
        }

        assert!(
            find_apply(&plan.root),
            "Expected Apply operator for CALL subquery"
        );

        // Verify the final RETURN has two items
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(
                ret.items.len(),
                2,
                "Expected 2 return items (p.name and cnt)"
            );
        } else {
            panic!("Expected Return at root");
        }
    }

    // === FOREACH Tests ===

    #[test]
    fn test_translate_foreach() {
        let plan = translate("MATCH (n:Person) FOREACH (x IN [1,2,3] | SET n.x = 1)").unwrap();

        // FOREACH translates to a unit Apply over the MATCH, importing every
        // variable of the row: its subplan unwinds the list from the row and
        // runs the SET once per item.
        let LogicalOperator::Apply(apply) = without_result(&plan) else {
            panic!(
                "expected a unit Apply at the root, got {:?}",
                without_result(&plan)
            );
        };
        assert!(apply.unit, "FOREACH passes each row on once");
        assert!(!apply.optional);
        assert_eq!(apply.shared_variables, [STAR]);
        assert!(matches!(&*apply.input, LogicalOperator::NodeScan(_)));
        let LogicalOperator::SetProperty(set) = &*apply.subplan else {
            panic!("expected the SET in the subplan, got {:?}", apply.subplan);
        };
        let LogicalOperator::Unwind(unwind) = &*set.input else {
            panic!("expected the Unwind below the SET, got {:?}", set.input);
        };
        assert_eq!(unwind.variable, "x");
        assert!(matches!(
            &*unwind.input,
            LogicalOperator::ParameterScan(scan) if scan.columns == [STAR]
        ));
    }

    // === Basic Query Translation Tests ===

    #[test]
    fn test_translate_match_with_multiple_labels() {
        // Multi-label node patterns
        let plan = translate("MATCH (n:Person:Employee) RETURN n").unwrap();
        assert!(matches!(&plan.root, LogicalOperator::Return(_)));
    }

    #[test]
    fn test_translate_standalone_return() {
        // RETURN without MATCH (pure expression evaluation)
        let plan = translate("RETURN 2 * 3").unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            // The expression should be a Binary Mul of 2 * 3
            if let LogicalExpression::Binary { op, left, right } = &ret.items[0].expression {
                assert_eq!(*op, BinaryOp::Mul);
                assert!(matches!(
                    left.as_ref(),
                    LogicalExpression::Literal(Value::Int64(2))
                ));
                assert!(matches!(
                    right.as_ref(),
                    LogicalExpression::Literal(Value::Int64(3))
                ));
            } else {
                panic!("Expected Binary expression");
            }
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_undirected_relationship() {
        let plan = translate("MATCH (a:Person)-[:FRIEND]-(b:Person) RETURN a, b").unwrap();

        fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
            match op {
                LogicalOperator::Expand(e) => Some(e),
                LogicalOperator::Return(r) => find_expand(&r.input),
                LogicalOperator::Filter(f) => find_expand(&f.input),
                _ => None,
            }
        }

        let expand = find_expand(&plan.root).expect("Expected Expand");
        assert_eq!(expand.direction, ExpandDirection::Both);
        assert_eq!(expand.edge_types, vec!["FRIEND".to_string()]);
    }

    #[test]
    fn test_translate_match_with_return_alias() {
        let plan = translate("MATCH (n:Person) RETURN n.name AS personName").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            assert_eq!(ret.items[0].alias.as_deref(), Some("personName"));
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_multiple_return_items() {
        let plan = translate("MATCH (n:Person) RETURN n.name, n.age, n.city").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 3);
        } else {
            panic!("Expected Return");
        }
    }

    #[test]
    fn test_translate_list_predicate_all() {
        let plan = translate("MATCH (n) WHERE all(x IN [1,2,3] WHERE x > 0) RETURN n").unwrap();

        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        assert!(
            matches!(
                &filter.predicate,
                LogicalExpression::ListPredicate {
                    kind: ListPredicateKind::All,
                    ..
                }
            ),
            "Expected ListPredicate(All), got {:?}",
            filter.predicate
        );
    }

    #[test]
    fn test_translate_list_comprehension() {
        let plan = translate("MATCH (n) RETURN [x IN [1,2,3] WHERE x > 1 | x * 2]").unwrap();

        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            assert!(
                matches!(
                    &ret.items[0].expression,
                    LogicalExpression::ListComprehension { .. }
                ),
                "Expected ListComprehension, got {:?}",
                ret.items[0].expression
            );
        } else {
            panic!("Expected Return");
        }
    }
}
