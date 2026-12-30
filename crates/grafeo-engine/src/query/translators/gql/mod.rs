//! GQL to LogicalPlan translator.
//!
//! Translates GQL AST to the common logical plan representation.

mod aggregate;
mod expression;
mod focus;
mod pattern;
mod row_names;
mod sort;

use std::collections::{HashMap, HashSet};

use self::row_names::RowNames;
use super::common::{
    CallImports, GeneratedNames, SubqueryKeys, add_write_clause, build_left_join_with_predicates,
    call_imports, check_branch_columns, check_names_left_out, collect_expression_variables,
    combine_with_and, comma_part_join_variables, comma_part_reads_earlier_rows, concatenation,
    condition_reads, expand_subquery_return_star, grouped_subquery_reads, has_all_labels,
    is_aggregate_function, is_binary_set_function, join_and_conjuncts, no_result, on_checked_rows,
    optional_join, push_set_property, split_conjuncts, subquery_reads, with_imports, wrap_distinct,
    wrap_filter, wrap_limit, wrap_return, wrap_skip, wrap_sort,
};
use super::pattern_conditions::PatternConditions;
use crate::query::group_variables;
use crate::query::optimizer::{bound_names, cannot_raise, held_in_place, same, stays_in_place};
use crate::query::plan::{
    self as plan, AddLabelOp, AggregateExpr, AggregateFunction, AggregateOp, ApplyOp, BinaryOp,
    CallProcedureOp, Callee, CountExpr, CreateElement, CreateOp, DeleteOp, DistinctColumns,
    DistinctOp, EntityKind, ExceptOp, ExpandDirection, ExpandOp, HorizontalAggregateOp,
    IntersectOp, JoinCondition, JoinOp, JoinType, LoadDataFormat, LoadDataOp, LogicalExpression,
    LogicalOperator, LogicalPlan, MapProjectionEntry, MergeOp, NodeScanOp, NullsOrdering,
    OtherwiseOp, ParameterScanOp, PathMode, ProcedureYield, ProjectOp, Projection, RemoveLabelOp,
    ReturnItem, ReturnOp, SetPropertyOp, ShortestPathCondition, ShortestPathOp, ShortestPathStep,
    SortKey, SortOrder, UnaryOp, UnionOp, UnwindOp,
};
#[cfg(test)]
use crate::query::plan::{FilterOp, LimitOp, SkipOp};
use crate::query::planner::lpg::subquery::expression_names;
use crate::query::sort_by_column::{hiding_columns, read_new_columns, reads_a_hiding_column};
use grafeo_adapters::query::gql::{self, ast};
use grafeo_common::types::{STAR, Value};
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_core::execution::operators::Volatility;
use grafeo_core::execution::operators::value_utils::EqualAcrossKinds;

/// Result of translating a GQL query: either a logical plan, session command, or schema command.
#[derive(Debug)]
#[non_exhaustive]
pub enum GqlTranslationResult {
    /// A query plan to execute (or EXPLAIN if `plan.explain` is true).
    Plan(LogicalPlan),
    /// A session or transaction command (not a query plan).
    SessionCommand(ast::SessionCommand),
    /// A schema DDL command (CREATE/DROP TYPE, INDEX, CONSTRAINT).
    SchemaCommand(ast::SchemaStatement),
}

/// Translates a GQL query string to a logical plan.
///
/// Session/transaction commands (USE GRAPH, COMMIT, etc.) return an error.
/// Use [`translate_full`] to handle both plans and session commands.
///
/// # Errors
///
/// Returns an error if the query cannot be parsed or translated.
pub fn translate(
    query: &str,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<LogicalPlan> {
    match translate_full(query, limits)? {
        GqlTranslationResult::Plan(plan) => Ok(plan),
        GqlTranslationResult::SessionCommand(_) => Err(Error::from(QueryError::new(
            QueryErrorKind::Unsupported,
            "Session commands cannot be executed as queries",
        ))),
        GqlTranslationResult::SchemaCommand(_) => Err(Error::from(QueryError::new(
            QueryErrorKind::Unsupported,
            "Schema DDL commands cannot be executed as queries",
        ))),
    }
}

/// Translates a GQL query string, returning either a logical plan or session command.
///
/// # Errors
///
/// Returns an error if the query cannot be parsed or translated.
pub fn translate_full(
    query: &str,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<GqlTranslationResult> {
    let statement = gql::parse_with(query, limits)?;
    // The graph a `USE g` focuses the statement on, which it reads and
    // writes in place of the session's current graph.
    let graph = focus::statement_graph(&statement)?;
    let mut translator = GqlTranslator::new(query);
    let mut translated = translator.translate_statement_full(&statement);
    // The name a condition was refused for may be one of the rows around it
    if translated.is_err() && translator.pattern_conditions.refused_a_name() {
        translator = GqlTranslator::new(query);
        translator.row_names = RowNames::kept();
        translated = translator.translate_statement_full(&statement);
    }
    match translated? {
        GqlTranslationResult::Plan(mut plan) => {
            plan.graph = graph;
            plan.warnings = translator.warnings.get();
            plan.written_names = translator.names.into_written();
            let plan = crate::query::limits::check_plan_depth(plan)?;
            if translator.makes_lists.get() {
                group_variables::check(&plan.root, false)?;
            }
            Ok(GqlTranslationResult::Plan(plan))
        }
        other => Ok(other),
    }
}

/// Translator from GQL AST to LogicalPlan.
struct GqlTranslator {
    /// Edge variables from variable-length expand patterns (group-list variables),
    /// each bound to the list of its path's edges, with the path alias of the
    /// pattern: `None` for one edge pattern of several of a path search, whose
    /// run has no path of its own. An aggregate over one is computed per row
    /// (see `take_horizontal_aggregates`).
    group_list_variables: std::cell::RefCell<HashMap<String, Option<String>>>,
    /// A reserved lexical temporary, stable when a group key is translated again.
    let_values_name: std::cell::OnceCell<String>,
    /// The variables of the row the `CALL` subquery being translated runs
    /// for (`None` outside one, or when they are not known): what a nested
    /// subquery's `RETURN *` leaves out.
    call_scope: std::cell::RefCell<Option<HashSet<String>>>,
    /// The names made up for anonymous elements and helper columns.
    names: GeneratedNames,
    /// The variables the `CALL` body being translated imports, which a
    /// `WITH` in it passes on whether it names them or not.
    call_imports: CallImports,
    /// The conditions in the patterns of the MATCH being translated.
    pattern_conditions: PatternConditions,
    /// Whether the body being translated is that of a `CALL` without a scope
    /// clause, whose paths are its own (see `free_path_names`).
    in_bare_call: std::cell::Cell<bool>,
    /// What the WITH just translated projects, for an ORDER BY statement
    /// right after it (see `sort`); `None` after any other clause.
    sort_scope: std::cell::RefCell<Option<sort::SortScope>>,
    /// Whether a path function of a quantified edge's variable reads the
    /// path that edge walks (`nodes(k)` of `-[k]->{1,3}`), as SQL/PGQ reads
    /// it (see [`GqlTranslator::group_path_call`]).
    group_variables_as_paths: bool,
    /// Whether a pattern binds a name to the list of the elements it repeats.
    makes_lists: std::cell::Cell<bool>,
    /// The variables of the rows that the OPTIONAL MATCH being translated joins,
    /// which its own plan does not have (see [`Self::translate_repeated`]).
    optional_rows: std::cell::RefCell<HashSet<String>>,
    /// What the rows around the clause being translated bind.
    row_names: RowNames,
    /// The warnings the translation found, which the plan carries.
    warnings: std::cell::Cell<grafeo_common::utils::warning::WarningSet>,
}

/// The rows a query passes to the one after `NEXT`: its final `RETURN` as a
/// `WITH` (a projection), under its `ORDER BY`, `SKIP` and `LIMIT`. An
/// unaliased item is a column named after it; `RETURN *` passes every column
/// on. The rows are ordered before the projection where every `ORDER BY` key can
/// be read there (see [`keys_before_return`]); otherwise the sort keeps its
/// `RETURN`, and the planner reads the keys as at the end of a statement. A plan
/// that ends otherwise (an aggregation) passes its rows on as they are.
fn return_as_with(plan: LogicalOperator, names: &GeneratedNames) -> LogicalOperator {
    match plan {
        LogicalOperator::Return(ret) => {
            if ret.is_star() {
                return if ret.distinct {
                    names.distinct_star(*ret.input)
                } else {
                    *ret.input
                };
            }
            let projections = ret
                .items
                .into_iter()
                .map(|item| Projection {
                    alias: column_alias(&item),
                    expression: item.expression,
                })
                .collect();
            let project = LogicalOperator::Project(ProjectOp {
                projections,
                input: ret.input,
                pass_through_input: false,
                group_variables: Vec::new(),
            });
            if ret.distinct {
                wrap_distinct(project)
            } else {
                project
            }
        }
        LogicalOperator::Sort(mut sort) => {
            // A subquery reads no variable that a DISTINCT leaves out
            let asks = (sort.keys.iter()).any(|key| plan::has_subquery(&key.expression));
            match *sort.input {
                LogicalOperator::Return(mut ret) if !(ret.is_star() || ret.distinct && asks) => {
                    match keys_before_return(&sort.keys, &ret) {
                        Some(keys) => {
                            sort.keys = keys;
                            sort.input = ret.input;
                            let ret = ReturnOp {
                                input: Box::new(LogicalOperator::Sort(sort)),
                                ..ret
                            };
                            return_as_with(LogicalOperator::Return(ret), names)
                        }
                        // The projection above ends the scope of what the RETURN leaves out
                        None => {
                            let mut projections = Vec::with_capacity(ret.items.len());
                            for item in &mut ret.items {
                                item.alias = column_alias(item);
                                projections.push(Projection {
                                    expression: match &item.alias {
                                        Some(alias) => LogicalExpression::Variable(alias.clone()),
                                        None => item.expression.clone(),
                                    },
                                    alias: None,
                                });
                            }
                            sort.input = Box::new(LogicalOperator::Return(ret));
                            sort.passes_on = true;
                            LogicalOperator::Project(ProjectOp {
                                projections,
                                input: Box::new(LogicalOperator::Sort(sort)),
                                pass_through_input: false,
                                group_variables: Vec::new(),
                            })
                        }
                    }
                }
                input => {
                    let input = return_as_with(input, names);
                    if asks {
                        sort.keys = read_new_columns(&input, sort.keys, false);
                    }
                    sort.input = Box::new(input);
                    LogicalOperator::Sort(sort)
                }
            }
        }
        LogicalOperator::Skip(mut skip) => {
            let input = std::mem::replace(&mut skip.input, Box::new(LogicalOperator::Empty));
            cut_rows(return_as_with(*input, names), |input| {
                skip.input = input;
                LogicalOperator::Skip(skip)
            })
        }
        LogicalOperator::Limit(mut limit) => {
            let input = std::mem::replace(&mut limit.input, Box::new(LogicalOperator::Empty));
            cut_rows(return_as_with(*input, names), |input| {
                limit.input = input;
                LogicalOperator::Limit(limit)
            })
        }
        LogicalOperator::Distinct(mut distinct) => {
            distinct.input = Box::new(return_as_with(*distinct.input, names));
            LogicalOperator::Distinct(distinct)
        }
        other => other,
    }
}

/// `cut`, a SKIP or a LIMIT, over the rows of `plan`: below the projection that
/// only names the columns of a sorted `RETURN`, since a LIMIT right over a sort
/// is a top-k.
fn cut_rows(
    plan: LogicalOperator,
    cut: impl FnOnce(Box<LogicalOperator>) -> LogicalOperator,
) -> LogicalOperator {
    fn sorts_a_return(plan: &LogicalOperator) -> bool {
        match plan {
            LogicalOperator::Sort(sort) => sort.passes_on,
            LogicalOperator::Skip(skip) => sorts_a_return(&skip.input),
            _ => false,
        }
    }
    match plan {
        LogicalOperator::Project(mut project) if sorts_a_return(&project.input) => {
            project.input = Box::new(cut(project.input));
            LogicalOperator::Project(project)
        }
        plan => cut(Box::new(plan)),
    }
}

/// The alias under which `item` of a `RETURN` is a column of a projection: its
/// own, or for an expression without one its text. A variable needs none.
fn column_alias(item: &ReturnItem) -> Option<String> {
    match (&item.alias, &item.expression) {
        (Some(alias), _) => Some(alias.clone()),
        (None, LogicalExpression::Variable(_)) => None,
        (None, expression) => Some(crate::query::planner::common::expression_to_string(
            expression,
        )),
    }
}

/// Inline simultaneous bindings only when substitution preserves lexical scope
/// and evaluation count. Unsafe substitutions retain their lexical bindings.
fn try_inline_let_bindings(
    expr: LogicalExpression,
    bindings: &[(String, LogicalExpression)],
) -> Option<LogicalExpression> {
    inline_let_expression(expr, bindings, &HashSet::new(), false)
}

fn inline_let_expression(
    expr: LogicalExpression,
    bindings: &[(String, LogicalExpression)],
    bound: &HashSet<String>,
    duplicated: bool,
) -> Option<LogicalExpression> {
    let rewrite = |expr| inline_let_expression(expr, bindings, bound, duplicated);
    let rename = |name: String| match rewrite(LogicalExpression::Variable(name))? {
        LogicalExpression::Variable(name) => Some(name),
        _ => None,
    };
    Some(match expr {
        LogicalExpression::Variable(name) => {
            if let Some((_, value)) = bindings
                .iter()
                .find(|(binding, _)| binding == &name && !bound.contains(binding))
            {
                // Only a replacement is duplicated. An unrelated return alias
                // or an existing volatile sort key need not block substitution.
                // Do not apply this LET's bindings to an enclosing-scope value.
                inline_let_expression(value.clone(), &[], &HashSet::new(), true)?;
                let mut free = HashSet::new();
                collect_expression_variables(value, &mut free);
                if !free.is_disjoint(bound) {
                    return None;
                }
                value.clone()
            } else {
                LogicalExpression::Variable(name)
            }
        }
        LogicalExpression::Literal(_) | LogicalExpression::Parameter(_) => expr,
        LogicalExpression::Property { variable, property } => LogicalExpression::Property {
            variable: rename(variable)?,
            property,
        },
        LogicalExpression::Labels(name) => LogicalExpression::Labels(rename(name)?),
        LogicalExpression::Type(name) => LogicalExpression::Type(rename(name)?),
        LogicalExpression::Id(name) => LogicalExpression::Id(rename(name)?),
        LogicalExpression::Binary { left, op, right } => LogicalExpression::Binary {
            left: Box::new(rewrite(*left)?),
            op,
            right: Box::new(rewrite(*right)?),
        },
        LogicalExpression::Unary { op, operand } => LogicalExpression::Unary {
            op,
            operand: Box::new(rewrite(*operand)?),
        },
        LogicalExpression::FunctionCall {
            callee,
            name,
            args,
            distinct,
        } => {
            if duplicated
                && matches!(callee, Callee::Builtin(function)
                if function.volatility(args.len()) == Volatility::Volatile)
            {
                return None;
            }
            LogicalExpression::FunctionCall {
                callee,
                name,
                distinct,
                args: args.into_iter().map(rewrite).collect::<Option<_>>()?,
            }
        }
        LogicalExpression::SparqlCall { name, args } => LogicalExpression::SparqlCall {
            name,
            args: args.into_iter().map(rewrite).collect::<Option<_>>()?,
        },
        LogicalExpression::List(items) => {
            LogicalExpression::List(items.into_iter().map(rewrite).collect::<Option<_>>()?)
        }
        LogicalExpression::Map(entries) => LogicalExpression::Map(
            entries
                .into_iter()
                .map(|(key, value)| Some((key, rewrite(value)?)))
                .collect::<Option<_>>()?,
        ),
        LogicalExpression::IndexAccess { base, index } => LogicalExpression::IndexAccess {
            base: Box::new(rewrite(*base)?),
            index: Box::new(rewrite(*index)?),
        },
        LogicalExpression::MapAccess { base, key } => LogicalExpression::MapAccess {
            base: Box::new(rewrite(*base)?),
            key,
        },
        LogicalExpression::SliceAccess { base, start, end } => LogicalExpression::SliceAccess {
            base: Box::new(rewrite(*base)?),
            start: match start {
                Some(expr) => Some(Box::new(rewrite(*expr)?)),
                None => None,
            },
            end: match end {
                Some(expr) => Some(Box::new(rewrite(*expr)?)),
                None => None,
            },
        },
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => LogicalExpression::Case {
            operand: match operand {
                Some(expr) => Some(Box::new(rewrite(*expr)?)),
                None => None,
            },
            when_clauses: when_clauses
                .into_iter()
                .map(|(when, then)| Some((rewrite(when)?, rewrite(then)?)))
                .collect::<Option<_>>()?,
            else_clause: match else_clause {
                Some(expr) => Some(Box::new(rewrite(*expr)?)),
                None => None,
            },
        },
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => {
            let list_expr = Box::new(rewrite(*list_expr)?);
            let mut local = bound.clone();
            local.insert(variable.clone());
            let rewrite_body = |expr| inline_let_expression(expr, bindings, &local, duplicated);
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr: match filter_expr {
                    Some(expr) => Some(Box::new(rewrite_body(*expr)?)),
                    None => None,
                },
                map_expr: Box::new(rewrite_body(*map_expr)?),
            }
        }
        LogicalExpression::ListPredicate {
            kind,
            variable,
            list_expr,
            predicate,
        } => {
            let list_expr = Box::new(rewrite(*list_expr)?);
            let mut local = bound.clone();
            local.insert(variable.clone());
            LogicalExpression::ListPredicate {
                kind,
                variable,
                list_expr,
                predicate: Box::new(inline_let_expression(
                    *predicate, bindings, &local, duplicated,
                )?),
            }
        }
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => {
            let initial = Box::new(rewrite(*initial)?);
            let list = Box::new(rewrite(*list)?);
            let mut local = bound.clone();
            local.insert(accumulator.clone());
            local.insert(variable.clone());
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression: Box::new(inline_let_expression(
                    *expression,
                    bindings,
                    &local,
                    duplicated,
                )?),
            }
        }
        LogicalExpression::MapProjection { base, entries } => LogicalExpression::MapProjection {
            base: rename(base)?,
            entries: entries
                .into_iter()
                .map(|entry| {
                    Some(match entry {
                        MapProjectionEntry::LiteralEntry(key, value) => {
                            MapProjectionEntry::LiteralEntry(key, rewrite(value)?)
                        }
                        MapProjectionEntry::PropertySelector(_)
                        | MapProjectionEntry::AllProperties => entry,
                    })
                })
                .collect::<Option<_>>()?,
        },
        // These plans own scopes and may correlate with a LET binding. Keep
        // lexical names intact instead of guessing at their free variables.
        LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::PatternComprehension { .. } => return None,
    })
}

/// The sort `keys` of a `RETURN` rewritten to read the `RETURN`'s input: each
/// alias replaced by its expression (a property of an alias that is a
/// variable by that variable's property). `None` when a key cannot be read
/// there: it reads a column that hides a variable of the input, so that the name
/// alone does not tell the two apart, it reads what only the record of a returned
/// node or edge has (`m._id`), the alias of a volatile item (whose value would be
/// another one there) or an alias in a subquery, or it still reads an alias, such
/// as one inside a `CASE`, or a property of an alias that is not a variable. A
/// `DISTINCT` has fewer rows than its input.
fn keys_before_return(keys: &[SortKey], ret: &ReturnOp) -> Option<Vec<SortKey>> {
    if ret.distinct || plan::reads_a_record(keys, ret) {
        return None;
    }
    let hiding = hiding_columns(ret);
    let aliases: Vec<(String, LogicalExpression)> = ret
        .items
        .iter()
        .filter_map(|item| {
            let alias = item.alias.as_ref()?;
            // `p AS p` is `p` on both sides
            let same =
                matches!(&item.expression, LogicalExpression::Variable(name) if name == alias);
            (!same).then(|| (alias.clone(), item.expression.clone()))
        })
        .collect();
    let is_alias = |name: &String| aliases.iter().any(|(alias, _)| alias == name);
    let volatile: Vec<&String> = aliases
        .iter()
        .filter(|(_, item)| {
            crate::query::optimizer::stays_in_place(item) && !plan::has_subquery(item)
        })
        .map(|(alias, _)| alias)
        .collect();
    keys.iter()
        .map(|key| {
            let mut read = HashSet::new();
            collect_expression_variables(&key.expression, &mut read);
            let in_subqueries = subquery_reads(&key.expression)?;
            // The second is the name of an item without an alias over an aggregate
            if hiding.iter().any(|name| read.contains(*name))
                || reads_a_hiding_column(ret, key)
                || volatile.iter().any(|name| read.contains(*name))
                || in_subqueries.iter().any(is_alias)
            {
                return None;
            }
            let expression =
                GqlTranslator::substitute_return_aliases(key.expression.clone(), &aliases);
            read.clear();
            collect_expression_variables(&expression, &mut read);
            (!read.iter().any(is_alias)).then(|| SortKey {
                expression,
                ..key.clone()
            })
        })
        .collect()
}

/// The sort key of an `ORDER BY` item that sorts on `expression`.
///
/// Without `NULLS FIRST` or `NULLS LAST`, GQL puts nulls last in both
/// directions. ISO/IEC 39075 leaves this default to the implementation, as SQL
/// does; nulls last both ways is what Microsoft Fabric's GQL documents. Cypher
/// keeps openCypher's order, where null is the largest value (see
/// `physical_null_order`).
fn sort_key(item: &ast::OrderByItem, expression: LogicalExpression) -> SortKey {
    SortKey {
        expression,
        order: match item.order {
            ast::SortOrder::Asc => SortOrder::Ascending,
            ast::SortOrder::Desc => SortOrder::Descending,
        },
        nulls: Some(match item.nulls {
            Some(ast::NullsOrdering::First) => NullsOrdering::First,
            Some(ast::NullsOrdering::Last) | None => NullsOrdering::Last,
        }),
    }
}

/// Whether a statement's plan ends without a result: in a `RETURN` of no
/// items (see `no_result`), as a write without `RETURN` and `FINISH` do.
fn ends_without_a_result(plan: &LogicalOperator) -> bool {
    matches!(plan, LogicalOperator::Return(ret) if ret.items.is_empty())
}

/// Whether a query ends with a result: a `RETURN` with items or `RETURN *`.
/// A `CALL` body without one (no `RETURN`, or `FINISH`) runs for its writes
/// and passes each row on once, as it came in.
fn returns_rows(query: &ast::QueryStatement) -> bool {
    let result = &query.return_clause;
    !result.is_finish && (result.is_wildcard || !result.items.is_empty())
}

/// Combines two queries with a set operator, or with `NEXT` (the right one
/// runs for each row of the left one; a right side that is a query or a lone
/// write reads the left one's rows instead, see `translate_composite_query`).
fn combine_queries(
    op: ast::CompositeOp,
    left: LogicalOperator,
    right: LogicalOperator,
) -> Result<LogicalOperator> {
    Ok(match op {
        ast::CompositeOp::Union | ast::CompositeOp::UnionAll => {
            let inputs = vec![left, right];
            check_branch_columns("UNION", &inputs)?;
            let union_op = LogicalOperator::Union(UnionOp { inputs });
            if op == ast::CompositeOp::UnionAll {
                union_op
            } else {
                wrap_distinct(union_op)
            }
        }
        ast::CompositeOp::Except | ast::CompositeOp::ExceptAll => {
            let branches = [left, right];
            check_branch_columns("EXCEPT", &branches)?;
            let [left, right] = branches;
            LogicalOperator::Except(ExceptOp {
                left: Box::new(left),
                right: Box::new(right),
                all: matches!(op, ast::CompositeOp::ExceptAll),
            })
        }
        ast::CompositeOp::Intersect | ast::CompositeOp::IntersectAll => {
            let branches = [left, right];
            check_branch_columns("INTERSECT", &branches)?;
            let [left, right] = branches;
            LogicalOperator::Intersect(IntersectOp {
                left: Box::new(left),
                right: Box::new(right),
                all: matches!(op, ast::CompositeOp::IntersectAll),
            })
        }
        ast::CompositeOp::Otherwise => {
            let branches = [left, right];
            check_branch_columns("OTHERWISE", &branches)?;
            let [left, right] = branches;
            LogicalOperator::Otherwise(OtherwiseOp {
                left: Box::new(left),
                right: Box::new(right),
            })
        }
        // NEXT (linear composition): output of left feeds as input to right.
        // Translate as Apply: for each row from left, execute right with bound variables.
        ast::CompositeOp::Next => LogicalOperator::Apply(ApplyOp {
            input: Box::new(left),
            subplan: Box::new(right),
            shared_variables: Vec::new(),
            optional: false,
            unit: false,
        }),
    })
}

/// `statement` without the `USE` it is focused by: the graph is the plan's
/// (see `focus`).
fn unfocused(statement: &ast::Statement) -> &ast::Statement {
    match statement {
        ast::Statement::Use { statement, .. } => unfocused(statement),
        other => other,
    }
}

/// The graph pattern of a SQL/PGQ `GRAPH_TABLE`, translated as GQL
/// translates it: SQL/PGQ takes its graph patterns from GQL (ISO/IEC
/// 9075-16), so its `MATCH`, `OPTIONAL MATCH` and the expressions over their
/// variables have GQL's semantics, search prefixes, path variables and
/// quantified paths included.
#[cfg(feature = "sql-pgq")]
pub(crate) struct GraphPatternTranslator(GqlTranslator);

#[cfg(feature = "sql-pgq")]
impl GraphPatternTranslator {
    /// A translator for the statement `query`, whose text the generated
    /// names skip.
    pub(crate) fn new(query: &str) -> Self {
        Self(GqlTranslator {
            group_variables_as_paths: true,
            ..GqlTranslator::new(query)
        })
    }

    /// Whether a condition was refused for a name it reads.
    pub(crate) fn refused_a_name(&self) -> bool {
        self.0.pattern_conditions.refused_a_name()
    }

    /// Keeps the names of the rows around each clause from here on (see [`RowNames`]).
    pub(crate) fn keep_row_names(&mut self) {
        self.0.row_names = RowNames::kept();
    }

    /// The plan of `first`, then of each of `optional`, joined to the rows
    /// before it as GQL joins an `OPTIONAL MATCH`.
    pub(crate) fn translate_matches(
        &self,
        first: &ast::MatchClause,
        optional: &[ast::MatchClause],
    ) -> Result<LogicalOperator> {
        self.0
            .next_clause_reads(&LogicalOperator::Empty, Some(first));
        let mut plan = self.0.translate_match(first)?;
        for clause in optional {
            // The clause walks the plan below it: stop before that is too deep.
            crate::query::limits::check_partial_plan_depth(&mut plan)?;
            self.0.next_clause_reads(&plan, Some(clause));
            plan = self.0.translate_optional_match(clause, plan)?;
        }
        Ok(plan)
    }

    /// Whether a pattern translated so far binds a name to the list of the
    /// elements it repeats.
    pub(crate) fn makes_lists(&self) -> bool {
        self.0.makes_lists.get()
    }

    /// `expr`, over the variables of the graph pattern.
    pub(crate) fn translate_expression(&self, expr: &ast::Expression) -> Result<LogicalExpression> {
        self.0.translate_expression(expr)
    }

    /// The call `name(args)` when it is a path function of a quantified
    /// edge's variable (see [`GqlTranslator::group_path_call`]).
    pub(crate) fn group_path_call(
        &self,
        name: &str,
        args: &[ast::Expression],
        distinct: bool,
    ) -> Option<Result<LogicalExpression>> {
        self.0.group_path_call(name, args, distinct)
    }
}

impl GqlTranslator {
    /// A translator for the statement `query`, whose text the generated
    /// names skip.
    fn new(query: &str) -> Self {
        Self {
            group_list_variables: std::cell::RefCell::new(HashMap::new()),
            let_values_name: std::cell::OnceCell::new(),
            call_scope: std::cell::RefCell::new(None),
            names: GeneratedNames::new(query),
            call_imports: CallImports::default(),
            pattern_conditions: PatternConditions::default(),
            in_bare_call: std::cell::Cell::new(false),
            sort_scope: std::cell::RefCell::new(None),
            group_variables_as_paths: false,
            makes_lists: std::cell::Cell::default(),
            optional_rows: std::cell::RefCell::default(),
            row_names: RowNames::default(),
            warnings: std::cell::Cell::default(),
        }
    }

    /// Records that the statement wrote a form `warning` names.
    fn warn(&self, warning: grafeo_common::utils::warning::Warning) {
        let mut warnings = self.warnings.get();
        warnings.insert(warning);
        self.warnings.set(warnings);
    }

    /// A name for a node or an edge that a pattern leaves unnamed, one the
    /// statement does not spell.
    fn anonymous_name(&self) -> String {
        self.names.next_unnamed("_anon_")
    }

    fn translate_statement_full(&self, stmt: &ast::Statement) -> Result<GqlTranslationResult> {
        match stmt {
            ast::Statement::SessionCommand(cmd) => {
                Ok(GqlTranslationResult::SessionCommand(cmd.clone()))
            }
            ast::Statement::Schema(schema) => {
                Ok(GqlTranslationResult::SchemaCommand(schema.clone()))
            }
            ast::Statement::Explain(inner) => {
                let mut plan = self.translate_statement(inner)?;
                plan.explain = true;
                Ok(GqlTranslationResult::Plan(plan))
            }
            ast::Statement::Profile(inner) => {
                let mut plan = self.translate_statement(inner)?;
                plan.profile = true;
                Ok(GqlTranslationResult::Plan(plan))
            }
            other => self
                .translate_statement(other)
                .map(GqlTranslationResult::Plan),
        }
    }

    fn translate_statement(&self, stmt: &ast::Statement) -> Result<LogicalPlan> {
        match stmt {
            ast::Statement::Query(query) => self.translate_query(query),
            ast::Statement::DataModification(dm) => {
                self.translate_data_modification(dm, LogicalOperator::Empty)
            }
            ast::Statement::Schema(_) => Err(Error::Internal(
                "Schema DDL commands are handled before query planning".to_string(),
            )),
            ast::Statement::Call(call) => Ok(LogicalPlan::new(
                self.translate_call(call, LogicalOperator::Empty)?,
            )),
            ast::Statement::CompositeQuery { left, op, right } => {
                self.translate_composite_query(left, *op, right)
            }
            // A command inside a statement, such as `RETURN 1 AS x NEXT COMMIT`.
            ast::Statement::SessionCommand(_) => Err(Error::from(QueryError::semantic(
                "a transaction or session command cannot be part of another statement, such as \
                 a NEXT chain: run it as a statement of its own",
            ))),
            ast::Statement::Explain(inner) | ast::Statement::Profile(inner) => {
                self.translate_statement(inner)
            }
            // The graph is the plan's (see `focus`).
            ast::Statement::Use { statement, .. } => self.translate_statement(statement),
        }
    }

    fn translate_composite_query(
        &self,
        left: &ast::Statement,
        op: ast::CompositeOp,
        right: &ast::Statement,
    ) -> Result<LogicalPlan> {
        let left_plan = self.translate_statement(left)?;
        // NEXT: the statement after it reads the rows the one before returns,
        // as a query reads the rows of a WITH; a lone INSERT or DELETE writes
        // for each. A procedure call that clauses follow is a query (its
        // RETURN reads the whole table); a lone one runs for each row and
        // returns its working table, the incoming columns and its own
        // (ISO/IEC 39075 15.1 GR 3 and 4). After one without a
        // result (no RETURN, or FINISH) it reads one empty row, as at the
        // start of a statement: the one before runs once, for its writes,
        // and nothing it binds is a variable after it.
        if op == ast::CompositeOp::Next {
            let input = if ends_without_a_result(&left_plan.root) {
                LogicalOperator::Apply(ApplyOp {
                    input: Box::new(LogicalOperator::Empty),
                    subplan: Box::new(left_plan.root),
                    shared_variables: Vec::new(),
                    optional: false,
                    unit: true,
                })
            } else {
                return_as_with(left_plan.root, &self.names)
            };
            return match unfocused(right) {
                ast::Statement::Query(right_query) => self.translate_query_from(right_query, input),
                ast::Statement::DataModification(dm) => self.translate_data_modification(dm, input),
                ast::Statement::Call(call) => {
                    Ok(LogicalPlan::new(self.translate_call(call, input)?))
                }
                other => {
                    let right_plan = self.translate_statement(other)?;
                    Ok(LogicalPlan::new(combine_queries(
                        op,
                        input,
                        right_plan.root,
                    )?))
                }
            };
        }
        let right_plan = self.translate_statement(right)?;
        Ok(LogicalPlan::new(combine_queries(
            op,
            left_plan.root,
            right_plan.root,
        )?))
    }

    /// The rows of `rows`, each with those of the procedure `call` that meet the WHERE after its
    /// YIELD. A WHERE that names a variable of `rows` is asked of the joined rows; any other of
    /// the procedure's alone, once for all rows.
    fn translate_call(
        &self,
        call: &ast::CallStatement,
        rows: LogicalOperator,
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
            // A standalone CALL has nothing bound before it.
            ProcedureYield::check_names(items, &Default::default())?;
        }

        let mut plan = LogicalOperator::CallProcedure(CallProcedureOp::new(
            call.procedure_name.clone(),
            arguments,
            yield_items,
        ));

        let mut condition = (call.where_clause.as_ref())
            .map(|clause| self.translate_expression(&clause.expression))
            .transpose()?;
        let no_name = Some(Vec::new());
        if let Some(own) = condition.take_if(|c| self.names_of_rows_in(c, &rows) == no_name) {
            plan = wrap_filter(plan, own);
        }
        if !matches!(rows, LogicalOperator::Empty) {
            plan = LogicalOperator::Apply(ApplyOp {
                input: Box::new(rows),
                subplan: Box::new(plan),
                shared_variables: Vec::new(),
                optional: false,
                unit: false,
            });
        }
        Ok(match condition {
            Some(condition) => wrap_filter(plan, condition),
            None => plan,
        })
    }

    /// The variables of `rows` that `condition` names, also in its subqueries, or `None` where
    /// they are not known here.
    fn names_of_rows_in(
        &self,
        condition: &LogicalExpression,
        rows: &LogicalOperator,
    ) -> Option<Vec<String>> {
        let mut named = HashSet::new();
        let known = expression_names(condition, &mut named);
        let bound = rows.bound_variables(self.call_scope.borrow().as_ref())?;
        let mut names: Vec<String> = named.intersection(&bound).cloned().collect();
        names.sort_unstable();
        known.then_some(names)
    }

    fn translate_query(&self, query: &ast::QueryStatement) -> Result<LogicalPlan> {
        self.within_bare_call(false, || {
            self.call_imports.outside(|| {
                self.row_names
                    .in_subquery(|| self.translate_query_from(query, LogicalOperator::Empty))
            })
        })
    }

    /// Notes what the next clause reads, the rows of `plan`, and what it binds, if it is a
    /// MATCH (see [`RowNames`]).
    fn next_clause_reads(&self, plan: &LogicalOperator, clause: Option<&ast::MatchClause>) {
        let scope = self.call_scope.borrow();
        self.row_names.go_on(plan, scope.as_ref(), || {
            let mut elements = HashSet::new();
            if let Some(clause) = clause {
                Self::collect_pattern_variables(&clause.patterns, &mut elements);
            }
            elements
        });
    }

    /// Runs `translate` for a body that is that of a `CALL` without a scope
    /// clause or not (see `in_bare_call`), and goes on as the body around it.
    fn within_bare_call<T>(&self, bare: bool, translate: impl FnOnce() -> T) -> T {
        let enclosing = self.in_bare_call.replace(bare);
        let translated = translate();
        self.in_bare_call.set(enclosing);
        translated
    }

    /// The rows of `input`, which bind `bound`, without the names that `clause`
    /// gives a path of its own: in a `CALL` without a scope clause the first
    /// path of that name is another one than that of its row, as in an `EXISTS`,
    /// and ends the import. An OPTIONAL MATCH joins on the row's.
    fn free_path_names(
        &self,
        clause: &ast::MatchClause,
        input: Option<LogicalOperator>,
        bound: &mut HashSet<String>,
    ) -> Option<LogicalOperator> {
        if clause.optional || !self.in_bare_call.get() {
            return input;
        }
        let before = bound.len();
        for name in clause.patterns.iter().flat_map(pattern::path_names) {
            if self.call_imports.contains(&name) {
                self.call_imports.end(&name);
                bound.remove(&name);
            }
        }
        if bound.len() == before {
            return input;
        }
        let mut kept: Vec<&String> = bound.iter().collect();
        grafeo_common::utils::sorting::sort_rarely_by(&mut kept, Ord::cmp);
        let mut projections: Vec<Projection> = kept
            .into_iter()
            .map(|name| Projection {
                expression: LogicalExpression::Variable(name.clone()),
                alias: Some(name.clone()),
            })
            .collect();
        if projections.is_empty() {
            // The rows still count.
            projections.push(Projection {
                expression: LogicalExpression::Literal(Value::Int64(1)),
                alias: Some(self.anonymous_name()),
            });
        }
        input.map(|input| {
            LogicalOperator::Project(ProjectOp {
                projections,
                input: Box::new(input),
                pass_through_input: false,
                group_variables: Vec::new(),
            })
        })
    }

    /// Translates `query` on the rows of `input`: `Empty` for a query of its
    /// own, the outer row's variables for a `CALL` subquery.
    fn translate_query_from(
        &self,
        query: &ast::QueryStatement,
        input: LogicalOperator,
    ) -> Result<LogicalPlan> {
        let mut plan = input;
        // The columns of the last WITH, when its rows still hold others that its WHERE read: only
        // an ORDER BY and page statement right after it gets those too
        let mut with_columns = None;

        // Each clause reads the rows of the ones before it, in source order
        // (ISO GQL's linear statement: a WHERE or FILTER, an ORDER BY or a
        // LIMIT applies where it stands). A query without ordered clauses (a
        // subquery, SELECT ... FROM) has its parts in the per-kind fields.
        if !query.ordered_clauses.is_empty() {
            // Whether the clause before is an OPTIONAL MATCH, whose graph
            // pattern a WHERE right after it belongs to
            let mut after_optional_match = false;
            let mut after_with = false;
            // What the last WITH leaves out, while only its ORDER BY, page and WHERE follow
            let mut left_out = HashSet::new();
            for clause in &query.ordered_clauses {
                // A clause may walk the plan below it recursively (the
                // variables it binds): stop before that is too deep.
                crate::query::limits::check_partial_plan_depth(&mut plan)?;
                if !matches!(clause, ast::QueryClause::OrderByAndPage(_)) {
                    plan = with_its_columns(plan, with_columns.take());
                }
                self.next_clause_reads(
                    &plan,
                    match clause {
                        ast::QueryClause::Match(found) => Some(found),
                        _ => None,
                    },
                );
                // What the clause before projected, if it was a WITH: an
                // ORDER BY right after it sorts that. Only a WITH sets it, and
                // a LET right after one hands it on.
                let sort_scope = self.sort_scope.take();
                let mut handed_on = None;
                match clause {
                    ast::QueryClause::OrderByAndPage(_) => {}
                    ast::QueryClause::Filter(filter) if !filter.filter => {}
                    _ => left_out.clear(),
                }
                match clause {
                    ast::QueryClause::Match(match_clause) if match_clause.optional => {
                        plan = self.translate_optional_match(match_clause, plan)?;
                    }
                    ast::QueryClause::Match(match_clause) => {
                        let rows = (!matches!(plan, LogicalOperator::Empty)).then_some(plan);
                        plan = (self.call_imports).matching(rows, &self.call_scope, |rows| {
                            self.translate_match_with_input(match_clause, rows)
                        })?;
                    }
                    ast::QueryClause::Unwind(unwind_clause)
                    | ast::QueryClause::For(unwind_clause) => {
                        plan = self.translate_unwind(unwind_clause, plan)?;
                    }
                    ast::QueryClause::Create(create_clause) => {
                        plan = add_write_clause(plan, &self.names, &self.call_scope, |plan| {
                            self.translate_insert(&create_clause.patterns, plan)
                        })?;
                    }
                    ast::QueryClause::Delete(delete_clause) => {
                        plan = add_write_clause(plan, &self.names, &self.call_scope, |plan| {
                            self.translate_delete_targets(
                                &delete_clause.targets,
                                delete_clause.detach,
                                plan,
                            )
                        })?;
                    }
                    ast::QueryClause::Set(set_clause) => {
                        plan = add_write_clause(plan, &self.names, &self.call_scope, |plan| {
                            self.apply_set(plan, set_clause)
                        })?;
                    }
                    ast::QueryClause::Merge(merge_clause) => {
                        plan = self.translate_merge(merge_clause, plan)?;
                    }
                    ast::QueryClause::Let(bindings) => {
                        plan = self.translate_let(bindings, plan)?;
                        if let Some(scope) = sort_scope.filter(|_| after_with) {
                            handed_on = self.sort_scope_after_let(scope, bindings)?;
                        }
                    }
                    ast::QueryClause::Remove(remove_clause) => {
                        plan = add_write_clause(plan, &self.names, &self.call_scope, |plan| {
                            Ok(Self::apply_remove(plan, remove_clause))
                        })?;
                    }
                    ast::QueryClause::With(with_clause) => {
                        (plan, with_columns, left_out) = self.apply_with(plan, with_clause)?;
                    }
                    ast::QueryClause::InlineCall {
                        subquery,
                        combined,
                        optional,
                        scope,
                    } => {
                        let mut scope = scope.clone();
                        // An OPTIONAL CALL of a procedure, whose `RETURN *` the parser adds, runs
                        // once, unless its WHERE names a variable of the row
                        if let [ast::QueryClause::CallProcedure(call)] =
                            subquery.ordered_clauses.as_slice()
                            && subquery.span == call.span
                            && let Some(clause) = &call.where_clause
                        {
                            let condition = self.translate_expression(&clause.expression)?;
                            scope = self.names_of_rows_in(&condition, &plan);
                        }
                        plan = self.translate_inline_call(
                            subquery,
                            combined,
                            plan,
                            *optional,
                            scope.as_deref(),
                        )?;
                    }
                    ast::QueryClause::CallProcedure(call_stmt) => {
                        plan = self.translate_call(call_stmt, plan)?;
                    }
                    ast::QueryClause::LoadData(load_clause) => {
                        let load = Self::translate_load_data(load_clause);
                        if matches!(plan, LogicalOperator::Empty) {
                            plan = LogicalOperator::LoadData(load);
                        } else {
                            self.call_imports.end(&load.variable);
                            let row = plan.bound_variables(self.call_scope.borrow().as_ref());
                            plan = self.names.with_loaded_rows(plan, row.as_ref(), load);
                        }
                    }
                    // A WHERE right after an OPTIONAL MATCH is part of it and
                    // keeps the rows without a match; a FILTER, and a WHERE
                    // anywhere else, filters the rows so far.
                    ast::QueryClause::Filter(filter) if after_optional_match => {
                        plan = self.apply_statement_where(plan, filter, true)?;
                    }
                    ast::QueryClause::Filter(filter) => {
                        let predicate = self.translate_expression(&filter.expression)?;
                        check_names_left_out(&predicate, &left_out)?;
                        plan = wrap_filter(plan, predicate);
                    }
                    ast::QueryClause::OrderByAndPage(page) => {
                        plan = self.apply_order_by_and_page(
                            plan,
                            page,
                            sort_scope.as_ref(),
                            with_columns.clone(),
                        )?;
                    }
                    // The statement's graph, which `focus` checked is the
                    // one every part reads.
                    ast::QueryClause::Use(_) => {}
                }
                after_with = matches!(clause, ast::QueryClause::With(_));
                if !after_with {
                    self.sort_scope.replace(handed_on);
                }
                after_optional_match =
                    matches!(clause, ast::QueryClause::Match(found) if found.optional);
            }
            // The RETURN comes next, so an ORDER BY that starts the part after
            // a NEXT sorts the columns of that, not those of the last WITH.
            self.sort_scope.replace(None);
        } else {
            // Legacy path: process MATCH, then UNWIND, then MERGE separately
            for match_clause in &query.match_clauses {
                // As above: stop before the plan is too deep to walk.
                crate::query::limits::check_partial_plan_depth(&mut plan)?;
                self.next_clause_reads(&plan, Some(match_clause));
                plan = self.translate_match_clause(match_clause, plan)?;
            }

            for unwind_clause in &query.unwind_clauses {
                plan = self.translate_unwind(unwind_clause, plan)?;
            }

            for merge_clause in &query.merge_clauses {
                plan = self.translate_merge(merge_clause, plan)?;
            }

            if let Some(where_clause) = &query.where_clause {
                self.next_clause_reads(&plan, None);
                let after_optional_match = query.unwind_clauses.is_empty()
                    && query.merge_clauses.is_empty()
                    && query.match_clauses.last().is_some_and(|last| last.optional);
                plan = self.apply_statement_where(plan, where_clause, after_optional_match)?;
            }
        }

        // Legacy path: handle SET/REMOVE/CREATE/DELETE from individual fields.
        // When ordered_clauses is used, these are already processed above.
        if query.ordered_clauses.is_empty() {
            for set_clause in &query.set_clauses {
                plan = self.apply_set(plan, set_clause)?;
            }

            for create_clause in &query.create_clauses {
                plan = self.translate_create_patterns(&create_clause.patterns, plan)?;
            }

            for delete_clause in &query.delete_clauses {
                plan = self.translate_delete_targets(
                    &delete_clause.targets,
                    delete_clause.detach,
                    plan,
                )?;
            }
        }

        // REMOVE clauses not among the ordered clauses (statements built
        // without them) apply here, after the rest.
        if !query
            .ordered_clauses
            .iter()
            .any(|clause| matches!(clause, ast::QueryClause::Remove(_)))
        {
            for remove_clause in &query.remove_clauses {
                plan = Self::apply_remove(plan, remove_clause);
            }
        }

        // WITH clauses not among the ordered clauses (statements built
        // without them) apply here, after the rest.
        if !query
            .ordered_clauses
            .iter()
            .any(|clause| matches!(clause, ast::QueryClause::With(_)))
        {
            for with_clause in &query.with_clauses {
                plan = with_its_columns(plan, with_columns);
                (plan, with_columns, _) = self.apply_with(plan, with_clause)?;
            }
        }

        plan = with_its_columns(plan, with_columns);

        // FINISH: the statement has no result (ISO GQL's omitted result: no
        // rows and no columns); the input runs to its end for its writes. A
        // NEXT after it reads one empty row, as after a write without RETURN
        // (see `translate_composite_query`).
        if query.return_clause.is_finish {
            return Ok(LogicalPlan::new(no_result(wrap_limit(plan, 0))));
        }

        self.next_clause_reads(&plan, None);
        // Aggregates over a group variable are computed per row first: the
        // items read their columns (see `take_horizontal_aggregates`)
        let aggregate::WithoutHorizontalAggregates {
            items: return_items,
            order_by: return_order_by,
            having: having_condition,
            plan: horizontal_plan,
        } = self.take_horizontal_aggregates(
            &query.return_clause.items,
            query.return_clause.order_by.as_ref(),
            query
                .having_clause
                .as_ref()
                .map(|having| &having.expression),
            plan,
        )?;
        plan = horizontal_plan;

        // Check if RETURN contains aggregate functions
        let has_aggregates = !query.return_clause.is_wildcard
            && return_items
                .iter()
                .any(|item| contains_aggregate(&item.expression));

        // GROUP BY makes one row per group (ISO/IEC 39075:2024 <group by
        // clause>), and so does HAVING, also when the RETURN list has no
        // aggregate.
        let groups_rows = !query.return_clause.is_wildcard
            && (!query.return_clause.group_by.is_empty() || query.having_clause.is_some());
        // An aggregate in HAVING is computed per group like the ones of the
        // RETURN list, in a column of its own that the result leaves out.
        let having_aggregates = having_condition.as_ref().is_some_and(contains_aggregate);

        if has_aggregates || groups_rows {
            // Extract aggregate and group-by expressions.
            // When a return item wraps an aggregate in a binary/unary expression
            // (e.g. `count(n) > 0 AS exists`), we decompose it into:
            //   1. An aggregate (`count(n)` with synthetic alias)
            //   2. A post-aggregate projection (`_agg_0 > 0 AS exists`)
            // The post-Return also leaves out the columns of HAVING's
            // aggregates.
            let mut subqueries = SubqueryKeys::new(&self.names);
            subqueries.explicit = !query.return_clause.group_by.is_empty();
            let (mut aggregates, auto_group_by, mut post_return) =
                self.extract_aggregates_and_groups(&return_items, &mut plan, &mut subqueries)?;

            // Use explicit GROUP BY if provided, otherwise use auto-detected
            let (group_by, mut imports_read) = if query.return_clause.group_by.is_empty() {
                subqueries.name_aggregates_apart(
                    &auto_group_by,
                    &mut post_return,
                    &mut aggregates,
                    &|place| aggregate::is_aggregate_call(&return_items[place].expression),
                    &|| plan.bound_variables(self.call_scope.borrow().as_ref()),
                );
                let imports_read = super::common::resolve_implicitly_grouped(
                    "RETURN",
                    &mut post_return,
                    &auto_group_by,
                    &aggregates,
                    &self.call_imports,
                    &subqueries,
                    || plan.bound_variables(self.call_scope.borrow().as_ref()),
                )?;
                (auto_group_by, imports_read)
            } else {
                let keys = self.translate_group_by(
                    &query.return_clause.group_by,
                    &return_items,
                    &plan,
                    &mut subqueries,
                )?;
                subqueries.keep(&keys);
                subqueries.name_aggregates_apart(
                    &keys,
                    &mut post_return,
                    &mut aggregates,
                    &|place| aggregate::is_aggregate_call(&return_items[place].expression),
                    &|| plan.bound_variables(self.call_scope.borrow().as_ref()),
                );
                let imports_read = self.resolve_grouped_items(
                    &return_items,
                    &mut post_return,
                    &keys,
                    &aggregates,
                    &subqueries,
                    &plan,
                )?;
                (keys, imports_read)
            };

            // HAVING's aggregates are numbered after the `_agg_N` ones of the
            // RETURN list (which skip the names the statement spells, so the
            // next number follows the highest, not the count).
            let mut having_counter = aggregates
                .iter()
                .filter_map(|aggregate| {
                    aggregate
                        .alias
                        .as_deref()?
                        .strip_prefix("_agg_")?
                        .parse::<u32>()
                        .ok()
                })
                .max()
                .map_or(0, |highest| highest.saturating_add(1));

            // Translate HAVING clause if present; its aggregates become
            // columns of the Aggregate (see `having_aggregates`), and its
            // grouping keys and RETURN aliases read the Aggregate's output.
            let having_scope = aggregate::HavingScope::new(&group_by, Some(&post_return));
            let having = match &having_condition {
                Some(condition) if having_aggregates => Some(self.extract_wrapped_aggregates(
                    condition,
                    &mut having_counter,
                    &mut aggregates,
                    &mut plan,
                )?),
                Some(condition) => Some(self.translate_expression(condition)?),
                None => None,
            };
            let mut having = having.map(|having| having_scope.resolve(subqueries.resolve(having)));
            // A condition that reads an import filters after the import is back.
            let mut having_with_imports = None;
            if let Some(condition) = &having {
                let read = self.check_having_subqueries(
                    condition,
                    &group_by,
                    &aggregates,
                    &subqueries,
                    &plan,
                )?;
                if !read.is_empty() {
                    having_with_imports = having.take();
                }
                for name in read {
                    if !imports_read.contains(&name) {
                        imports_read.push(name);
                    }
                }
            }
            plan = subqueries.below(plan);

            let mut agg_op = super::common::with_imports(
                LogicalOperator::Aggregate(AggregateOp {
                    group_by,
                    aggregates,
                    input: Box::new(plan),
                    having,
                }),
                imports_read,
                true,
            );
            if let Some(condition) = having_with_imports {
                agg_op = wrap_filter(agg_op, condition);
            }

            plan = wrap_return(agg_op, post_return, query.return_clause.distinct);

            // Apply ORDER BY for aggregate queries.
            // Sort keys that reference a property on a match variable (e.g. a.species)
            // are rewritten to a flat variable reference when that property matches
            // an aggregate output column, since the entity variable no longer exists
            // after aggregation.
            if let Some(order_by) = &return_order_by {
                let keys =
                    self.projected_sort_keys(order_by, &return_items, "RETURN", true, Some(&plan))?;
                let keys = read_new_columns(&plan, keys, true);
                plan = wrap_sort(plan, keys);
            }
        } else {
            // With DISTINCT, ORDER BY reads only what the RETURN returns (see
            // `sort`).
            let distinct_keys = match &return_order_by {
                Some(order_by)
                    if query.return_clause.distinct && !query.return_clause.is_wildcard =>
                {
                    Some(self.projected_sort_keys(
                        order_by,
                        &return_items,
                        "RETURN",
                        false,
                        None,
                    )?)
                }
                _ => None,
            };
            // Apply RETURN first (closest to input), then Sort wraps it.
            // This ensures RETURN aliases are visible to ORDER BY in the binder.
            let return_items = if query.return_clause.is_wildcard {
                // RETURN *: emit a wildcard marker that the planner expands
                vec![ReturnItem {
                    expression: LogicalExpression::Variable(STAR.into()),
                    alias: None,
                }]
            } else {
                return_items
                    .iter()
                    .map(|item| {
                        Ok(ReturnItem {
                            expression: self.translate_expression(&item.expression)?,
                            alias: item.alias.clone(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
            };

            plan = wrap_return(plan, return_items, query.return_clause.distinct);

            // Apply ORDER BY (wraps Return so aliases are visible)
            if let Some(order_by) = &return_order_by {
                let keys = match distinct_keys {
                    Some(keys) => keys,
                    None => order_by
                        .items
                        .iter()
                        .map(|item| {
                            Ok(sort_key(item, self.translate_expression(&item.expression)?))
                        })
                        .collect::<Result<Vec<_>>>()?,
                };
                plan = wrap_sort(plan, keys);
            }
        }

        if let Some(skip_expr) = &query.return_clause.skip {
            plan = wrap_skip(plan, Self::eval_as_count_expr(skip_expr)?);
        }

        if let Some(limit_expr) = &query.return_clause.limit {
            plan = wrap_limit(plan, Self::eval_as_count_expr(limit_expr)?);
        }

        Ok(LogicalPlan::new(plan))
    }

    /// The count of a SKIP, OFFSET or LIMIT: a parameter, filled in later, or
    /// a literal (a negative number with its sign), which takes the rule a
    /// parameter's value takes ([`CountExpr::count_of`]): a negative integer
    /// is the negative-limit error, any other non-integer an invalid value
    /// type.
    fn eval_as_count_expr(expr: &ast::Expression) -> Result<CountExpr> {
        let value = match expr {
            ast::Expression::Parameter(name) => return Ok(CountExpr::Parameter(name.clone())),
            ast::Expression::Literal(literal) => Self::count_literal(literal, false),
            ast::Expression::Unary {
                op: ast::UnaryOp::Neg,
                operand,
            } => match &**operand {
                ast::Expression::Literal(literal) => Self::count_literal(literal, true),
                _ => None,
            },
            _ => None,
        };
        match value {
            Some(value) => Ok(CountExpr::Literal(CountExpr::count_of(&value)?)),
            None => Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Expected integer literal or parameter for SKIP/LIMIT",
            ))),
        }
    }

    /// The value of a literal a count is written as, negated with `negate`;
    /// `None` for one a count cannot be written as (a typed date, ...).
    fn count_literal(literal: &ast::Literal, negate: bool) -> Option<Value> {
        Some(match (literal, negate) {
            (ast::Literal::Integer(i), false) => Value::Int64(*i),
            (ast::Literal::Integer(i), true) => Value::Int64(i.checked_neg()?),
            (ast::Literal::Float(f), false) => Value::Float64(*f),
            (ast::Literal::Float(f), true) => Value::Float64(-f),
            (ast::Literal::Decimal(d), false) => Value::Decimal(*d),
            (ast::Literal::Decimal(d), true) => Value::Decimal(d.neg()),
            (ast::Literal::String(s), false) => Value::from(s.as_str()),
            (ast::Literal::Bool(b), false) => Value::Bool(*b),
            (ast::Literal::Null, false) => Value::Null,
            _ => return None,
        })
    }

    // Preserve ORDER BY's existing alias rewrite and sort placement. Return
    // aliases belong to a projection; they are not lexical LET bindings.
    fn substitute_return_aliases(
        expr: LogicalExpression,
        bindings: &[(String, LogicalExpression)],
    ) -> LogicalExpression {
        match expr {
            LogicalExpression::Variable(ref name) => {
                for (bind_name, bind_expr) in bindings {
                    if bind_name == name {
                        return bind_expr.clone();
                    }
                }
                expr
            }
            // A property of a binding that is a variable reads that
            // variable's property.
            LogicalExpression::Property {
                ref variable,
                ref property,
            } => match bindings.iter().find(|(name, _)| name == variable) {
                Some((_, LogicalExpression::Variable(target))) => LogicalExpression::Property {
                    variable: target.clone(),
                    property: property.clone(),
                },
                _ => expr,
            },
            LogicalExpression::Binary { left, op, right } => LogicalExpression::Binary {
                left: Box::new(Self::substitute_return_aliases(*left, bindings)),
                op,
                right: Box::new(Self::substitute_return_aliases(*right, bindings)),
            },
            LogicalExpression::Unary { op, operand } => LogicalExpression::Unary {
                op,
                operand: Box::new(Self::substitute_return_aliases(*operand, bindings)),
            },
            LogicalExpression::FunctionCall {
                callee,
                name,
                args,
                distinct,
            } => LogicalExpression::FunctionCall {
                callee,
                name,
                args: args
                    .into_iter()
                    .map(|a| Self::substitute_return_aliases(a, bindings))
                    .collect(),
                distinct,
            },
            other => other,
        }
    }

    /// Share LET semantics between scalar expressions and extracted aggregates.
    fn substitute_let_bindings(
        &self,
        body: LogicalExpression,
        bindings: &[(String, LogicalExpression)],
    ) -> Result<LogicalExpression> {
        if let Some(inlined) = try_inline_let_bindings(body.clone(), bindings) {
            return Ok(inlined);
        }
        // A lexical binding avoids capture and evaluates each value once.
        // Retain the written name so correlated subplans see the same scope.
        let scalar = |variable, value, body| LogicalExpression::IndexAccess {
            base: Box::new(LogicalExpression::ListComprehension {
                variable,
                list_expr: Box::new(LogicalExpression::List(vec![value])),
                filter_expr: None,
                map_expr: Box::new(body),
            }),
            index: Box::new(LogicalExpression::Literal(Value::Int64(0))),
        };
        if let [(name, value)] = bindings {
            return Ok(scalar(name.clone(), value.clone(), body));
        }
        if bindings.is_empty() {
            return Ok(body);
        }
        // Evaluate every value in the enclosing scope, before any names bind.
        // Each fallback closes over its own temporary. Reusing the reserved
        // name is safe in nested scopes and keeps GROUP BY expression identity
        // stable across repeated translations of the same written expression.
        let values_name = self
            .let_values_name
            .get_or_init(|| self.names.next("_let_values_"))
            .clone();
        let values = bindings.iter().map(|(_, value)| value.clone()).collect();
        let mut body = body;
        for (index, (name, _)) in bindings.iter().enumerate().rev() {
            let index = i64::try_from(index).map_err(|_| {
                Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    "Too many LET bindings",
                ))
            })?;
            let value = LogicalExpression::IndexAccess {
                base: Box::new(LogicalExpression::Variable(values_name.clone())),
                index: Box::new(LogicalExpression::Literal(Value::Int64(index))),
            };
            body = scalar(name.clone(), value, body);
        }
        Ok(scalar(values_name, LogicalExpression::List(values), body))
    }

    /// The variables a pattern names.
    fn pattern_variables(pattern: &ast::Pattern) -> HashSet<String> {
        let mut names = HashSet::new();
        Self::each_pattern_variable(pattern, &mut |name, _| {
            names.insert(name.clone());
        });
        names
    }

    /// The variables a pattern names, in its order, one it names twice twice.
    fn ordered_pattern_variables(pattern: &ast::Pattern) -> Vec<String> {
        let mut names = Vec::new();
        Self::each_pattern_variable(pattern, &mut |name, _| names.push(name.clone()));
        names
    }

    /// The variables a pattern names, in its order, each with what it names:
    /// a node, an edge or (`None`) a path.
    fn pattern_variable_kinds(pattern: &ast::Pattern) -> Vec<(String, Option<EntityKind>)> {
        let mut kinds = Vec::new();
        Self::each_pattern_variable(pattern, &mut |name, kind| {
            kinds.push((name.clone(), kind));
        });
        kinds
    }

    /// The nodes and edges a pattern names, in its order, each once.
    fn element_variables(pattern: &ast::Pattern) -> Vec<(String, EntityKind)> {
        let mut elements: Vec<(String, EntityKind)> = Vec::new();
        Self::each_pattern_variable(pattern, &mut |name, kind| {
            if let Some(kind) = kind
                && !elements.iter().any(|(known, _)| known == name)
            {
                elements.push((name.clone(), kind));
            }
        });
        elements
    }

    /// Calls `found` with each variable a pattern names, in its order, and what
    /// it names: a node, an edge or (`None`) a path.
    fn each_pattern_variable(
        pattern: &ast::Pattern,
        found: &mut impl FnMut(&String, Option<EntityKind>),
    ) {
        const NODE: Option<EntityKind> = Some(EntityKind::Node);
        match pattern {
            ast::Pattern::Node(node) => {
                if let Some(name) = &node.variable {
                    found(name, NODE);
                }
            }
            ast::Pattern::Path(path) => {
                if let Some(name) = &path.source.variable {
                    found(name, NODE);
                }
                for edge in &path.edges {
                    if let Some(name) = &edge.variable {
                        found(name, Some(EntityKind::Edge));
                    }
                    if let Some(name) = &edge.target.variable {
                        found(name, NODE);
                    }
                }
            }
            ast::Pattern::Quantified {
                pattern,
                subpath_var,
                anchors,
                ..
            } => {
                if let Some(name) = subpath_var {
                    found(name, None);
                }
                for name in anchors.variables() {
                    found(name, NODE);
                }
                Self::each_pattern_variable(pattern, found);
            }
            ast::Pattern::Union(patterns) | ast::Pattern::MultisetUnion(patterns) => {
                for side in patterns {
                    Self::each_pattern_variable(side, found);
                }
            }
        }
    }

    /// Refuses a name that is a node in one place of `sides`, those of a pattern
    /// union or a repeated part alone, and an edge in another (ISO/IEC 39075:2024
    /// 16.4).
    fn check_one_kind_per_name(sides: &[ast::Pattern]) -> Result<()> {
        let mut kinds: HashMap<String, EntityKind> = HashMap::new();
        for (name, kind) in sides.iter().flat_map(Self::pattern_variable_kinds) {
            let Some(kind) = kind else { continue };
            let conflict = match (*kinds.entry(name.clone()).or_insert(kind), kind) {
                (EntityKind::Node, EntityKind::Edge) => "is a node, so it cannot also be an edge",
                (EntityKind::Edge, EntityKind::Node) => "is an edge, so it cannot also be a node",
                _ => continue,
            };
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!("Variable '{name}' {conflict}"),
            )));
        }
        Ok(())
    }

    /// The variables that are lists outside the pattern, one item for each
    /// repetition (group variables, ISO/IEC 39075:2024 16.7), each with what
    /// its items are.
    fn list_variables(pattern: &ast::Pattern) -> HashMap<String, EntityKind> {
        match pattern {
            ast::Pattern::Node(_) => HashMap::new(),
            ast::Pattern::Path(path) => path
                .edges
                .iter()
                .filter(|edge| edge.min_hops.is_some() || edge.max_hops.is_some())
                .filter_map(|edge| Some((edge.variable.clone()?, EntityKind::Edge)))
                .collect(),
            ast::Pattern::Quantified {
                pattern,
                quantifier: None,
                ..
            } => Self::list_variables(pattern),
            ast::Pattern::Quantified { pattern, .. } => {
                Self::element_variables(pattern).into_iter().collect()
            }
            ast::Pattern::Union(patterns) | ast::Pattern::MultisetUnion(patterns) => {
                patterns.iter().flat_map(Self::list_variables).collect()
            }
        }
    }

    /// The variable of the node a pattern starts from, if it names one.
    fn pattern_start(pattern: &ast::Pattern) -> Option<&str> {
        match pattern {
            ast::Pattern::Node(node) => node.variable.as_deref(),
            ast::Pattern::Path(path) => path.source.variable.as_deref(),
            ast::Pattern::Quantified { .. }
            | ast::Pattern::Union(_)
            | ast::Pattern::MultisetUnion(_) => None,
        }
    }

    /// Translates a MATCH clause with an optional initial input.
    ///
    /// When `initial_input` is provided (e.g. from a preceding UNWIND), the
    /// first pattern's NodeScan receives it as input. This creates a nested
    /// loop join that keeps prior variables (like UNWIND variables) in scope
    /// so that property filters like `{id: x}` can reference them.
    ///
    /// When multiple comma-separated patterns share variables, creates proper
    /// `JoinOp` operators with equality conditions instead of cross products;
    /// the variables of the input count as shared too (see
    /// [`comma_part_join_variables`]).
    fn translate_match_with_input(
        &self,
        match_clause: &ast::MatchClause,
        initial_input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let patterns = &match_clause.patterns;
        let names: Vec<HashSet<String>> = patterns
            .iter()
            .map(|part| Self::pattern_variables(&part.pattern))
            .collect();
        // A path is an element that a condition may name, but none that joins parts.
        let parts = pattern::hold_conditions(match_clause).then(|| {
            let mut elements = names.clone();
            for (elements, part) in elements.iter_mut().zip(patterns) {
                elements.extend(part.alias.clone());
            }
            elements
        });
        self.pattern_conditions.within(parts, || {
            self.translate_match_patterns(match_clause, names, initial_input)
        })
    }

    /// The patterns of [`Self::translate_match_with_input`], with the variables
    /// that each names.
    fn translate_match_patterns(
        &self,
        match_clause: &ast::MatchClause,
        mut pattern_vars: Vec<HashSet<String>>,
        initial_input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        pattern::check_bounded_patterns(match_clause)?;
        pattern::check_path_names(match_clause)?;
        // The match mode and the path mode are independent (ISO/IEC
        // 39075:2024 16.4 and 16.6): REPEATABLE ELEMENTS, the default, keeps
        // the path mode. DIFFERENT EDGES binds no edge twice in the whole
        // graph pattern, which a filter over every edge checks below (each
        // edge pattern then needs a variable); a path that repeats an edge
        // can never match, so its expands and searches may stop at a
        // repeated edge.
        let different_edges = match_clause.match_mode == Some(ast::MatchMode::DifferentEdges);
        // The path mode of a pattern: its own, else the clause's. Under
        // DIFFERENT EDGES, of the clause or kept by the pattern (`KEEP
        // DIFFERENT EDGES`), a walk is searched as a trail: a path that
        // repeats an edge never matches, and on a cycle a walk never ends.
        let path_mode_of = |aliased: &ast::AliasedPattern| {
            let mode = match aliased.path_mode.or(match_clause.path_mode) {
                Some(ast::PathMode::Walk) | None => PathMode::Walk,
                Some(ast::PathMode::Trail) => PathMode::Trail,
                Some(ast::PathMode::Simple) => PathMode::Simple,
                Some(ast::PathMode::Acyclic) => PathMode::Acyclic,
            };
            let keeps_different_edges = match aliased.keep {
                Some(keep) => keep == ast::MatchMode::DifferentEdges,
                None => different_edges,
            };
            if keeps_different_edges && mode == PathMode::Walk {
                PathMode::Trail
            } else {
                mode
            }
        };
        let keeps_different_edges =
            |pattern: &ast::AliasedPattern| pattern.keep == Some(ast::MatchMode::DifferentEdges);
        let named_edges;
        let match_clause =
            if different_edges || match_clause.patterns.iter().any(keeps_different_edges) {
                named_edges = pattern::with_named_edges(match_clause, &self.names);
                pattern_vars = (named_edges.patterns.iter())
                    .map(|part| Self::pattern_variables(&part.pattern))
                    .collect();
                &named_edges
            } else {
                match_clause
            };

        // The selection of a selective pattern (ISO/IEC 39075:2024 16.6): its
        // own search prefix, else the clause's; `ALL` selects nothing. A
        // lone node pattern has one path in each partition, itself.
        let selection_of = |aliased: &ast::AliasedPattern| {
            if let Some(path_function) = aliased.path_function {
                return Some(match path_function {
                    ast::PathFunction::ShortestPath => plan::PathSelection::Shortest(1),
                    ast::PathFunction::AllShortestPaths => plan::PathSelection::ShortestGroups(1),
                });
            }
            if matches!(aliased.pattern, ast::Pattern::Node(_)) {
                return None;
            }
            match aliased
                .search_prefix
                .as_ref()
                .or(match_clause.search_prefix.as_ref())?
            {
                ast::PathSearchPrefix::All => None,
                ast::PathSearchPrefix::Any => Some(plan::PathSelection::Any(1)),
                ast::PathSearchPrefix::AnyK(count) => Some(plan::PathSelection::Any(*count)),
                ast::PathSearchPrefix::AnyShortest => Some(plan::PathSelection::Shortest(1)),
                ast::PathSearchPrefix::AllShortest => Some(plan::PathSelection::ShortestGroups(1)),
                ast::PathSearchPrefix::ShortestK(count) => {
                    Some(plan::PathSelection::Shortest(*count))
                }
                ast::PathSearchPrefix::ShortestKGroups(count) => {
                    Some(plan::PathSelection::ShortestGroups(*count))
                }
            }
        };

        // The variables the input binds, those of the outer row for a
        // subquery's `WITH *` included (none when they are not known here)
        let mut input_vars = initial_input
            .as_ref()
            .and_then(|input| bound_names(input, self.call_scope.borrow().as_ref()))
            .unwrap_or_default();
        let mut plan = self.free_path_names(match_clause, initial_input, &mut input_vars);
        pattern::check_subpath_names(match_clause, || Some(input_vars.clone()))?;
        let mut bound_vars: HashSet<String> = HashSet::new();
        // A path of a name the rows before bind is the same path as theirs
        // (ISO/IEC 39075:2024 16.3 GR 6): it gets a name of its own here, which
        // a filter compares with theirs.
        let mut joined_paths: Vec<LogicalExpression> = Vec::new();

        for (index, aliased_pattern) in match_clause.patterns.iter().enumerate() {
            // A part may walk the parts before it recursively (the variables
            // they bind): stop before they are too deep. The filters of an
            // OPTIONAL MATCH still move to its join, so they do not count.
            if let Some(before) = &mut plan {
                crate::query::limits::check_optional_patterns_depth(before)?;
            }
            let path_name = aliased_pattern.alias.as_ref().map(|name| {
                if !input_vars.contains(name) {
                    return name.clone();
                }
                let path = self.names.next(plan::JOINED_PATH);
                joined_paths.push(LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Variable(name.clone())),
                    op: BinaryOp::Eq,
                    right: Box::new(LogicalExpression::Variable(path.clone())),
                });
                path
            });
            let current_vars = &pattern_vars[index];
            let mut shared = comma_part_join_variables(
                current_vars,
                Self::pattern_start(&aliased_pattern.pattern),
                &bound_vars,
                &input_vars,
            );

            let selection = selection_of(aliased_pattern);
            let path_mode = path_mode_of(aliased_pattern);

            // A path search through an edge, or a node between its edge
            // patterns, bound before is limited to it, so it goes on from the
            // rows that bind it: searched on its own and joined after, it would
            // pick its paths without it.
            let earlier: HashSet<String> = bound_vars.union(&input_vars).cloned().collect();
            if selection.is_some()
                && let ast::Pattern::Path(path) = &aliased_pattern.pattern
                && path
                    .edges
                    .iter()
                    .filter_map(|edge| edge.variable.as_ref())
                    .chain(
                        path.edges
                            .iter()
                            .rev()
                            .skip(1)
                            .filter_map(|edge| edge.target.variable.as_ref()),
                    )
                    .any(|name| earlier.contains(name))
            {
                shared.clear();
            }

            // The part, going on from `pattern_input` when there is one.
            let translate_part = |pattern_input: Option<LogicalOperator>| {
                if let Some(selection) = selection {
                    self.translate_path_search(
                        &aliased_pattern.pattern,
                        path_name.as_deref(),
                        PathSearch {
                            selection,
                            path_mode,
                        },
                        pattern_input,
                        &earlier,
                    )
                } else {
                    self.translate_pattern_with_alias(
                        &aliased_pattern.pattern,
                        pattern_input,
                        path_name.as_deref(),
                        path_mode,
                    )
                }
            };

            // Determine the input for this pattern: if shared variables exist,
            // translate independently and join; otherwise go on from the rows
            // before (a cross product, or an expand from the bound start). A
            // part that reads a value of those rows goes on from them too.
            let pattern_input = if shared.is_empty() { plan.take() } else { None };
            let waiting = self.pattern_conditions.waiting();
            let mut pattern_plan = self
                .pattern_conditions
                .part(current_vars, || translate_part(pattern_input))?;
            if !shared.is_empty()
                && comma_part_reads_earlier_rows(
                    &pattern_plan,
                    current_vars,
                    &bound_vars,
                    &input_vars,
                )
            {
                shared.clear();
                self.pattern_conditions.forget_after(waiting);
                pattern_plan = self
                    .pattern_conditions
                    .part(current_vars, || translate_part(plan.take()))?;
            }

            if !shared.is_empty() {
                // Join on shared variables
                let left = plan
                    .take()
                    .expect("bound_vars non-empty implies plan exists");
                let conditions = shared
                    .iter()
                    .map(|var| JoinCondition {
                        left: LogicalExpression::Variable(var.clone()),
                        right: LogicalExpression::Variable(var.clone()),
                    })
                    .collect();
                plan = Some(LogicalOperator::Join(JoinOp {
                    left: Box::new(left),
                    right: Box::new(pattern_plan),
                    join_type: JoinType::Inner,
                    conditions,
                }));
            } else {
                plan = Some(pattern_plan);
            }

            bound_vars.extend(current_vars.iter().cloned());
        }

        let mut result = plan.ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Empty MATCH clause",
            ))
        })?;
        for same_path in joined_paths {
            result = wrap_filter(result, same_path);
        }

        // DIFFERENT EDGES: no two edge patterns of the clause bind the same
        // edge. KEEP DIFFERENT EDGES asks the same of the edge patterns of one
        // path pattern.
        if different_edges {
            let patterns: Vec<&ast::Pattern> =
                match_clause.patterns.iter().map(|p| &p.pattern).collect();
            if let Some(predicate) = pattern::different_edges(&patterns)? {
                result = wrap_filter(result, predicate);
            }
        }
        for aliased in match_clause
            .patterns
            .iter()
            .filter(|p| keeps_different_edges(p))
        {
            if let Some(predicate) = pattern::different_edges(&[&aliased.pattern])? {
                result = wrap_filter(result, predicate);
            }
        }

        Ok(result)
    }

    /// Translates an UNWIND or a FOR on the rows of `input`.
    fn translate_unwind(
        &self,
        unwind: &ast::UnwindClause,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let expression = self.translate_expression(&unwind.expression)?;
        for name in std::iter::once(&unwind.alias)
            .chain(&unwind.ordinality_var)
            .chain(&unwind.offset_var)
        {
            self.call_imports.end(name);
        }
        Ok(LogicalOperator::Unwind(UnwindOp {
            expression,
            variable: unwind.alias.clone(),
            ordinality_var: unwind.ordinality_var.clone(),
            offset_var: unwind.offset_var.clone(),
            input: Box::new(input),
        }))
    }

    /// Translates a LET on the rows of `plan`. `LET a = e1, b = e2` is
    /// `LET a = e1 LET b = e2` (ISO GQL, let statement): a definition reads the
    /// ones before it. The definitions up to one that does, or that gives a
    /// name again, are one Project that adds their columns, so a long LET is
    /// no deeper a plan than a short one.
    fn translate_let(
        &self,
        bindings: &[(String, ast::Expression)],
        mut plan: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let add = |plan, projections| {
            LogicalOperator::Project(ProjectOp {
                projections,
                input: Box::new(plan),
                pass_through_input: true,
                group_variables: Vec::new(),
            })
        };
        let mut projections: Vec<Projection> = Vec::new();
        let mut given: HashSet<&str> = HashSet::new();
        let mut levels: usize = 0;
        for (name, expression) in bindings {
            let expression = self.translate_expression(expression)?;
            let reads_a_given_name = || {
                let mut read = HashSet::new();
                collect_expression_variables(&expression, &mut read);
                subquery_reads(&expression).is_none_or(|in_subqueries| {
                    (read.iter().chain(&in_subqueries)).any(|read| given.contains(read.as_str()))
                })
            };
            if !given.is_empty() && (given.contains(name.as_str()) || reads_a_given_name()) {
                plan = add(plan, std::mem::take(&mut projections));
                // The check walks the whole plan, and the next clause or the
                // end of the statement makes it too: here it only stops a long
                // chain.
                levels += 1;
                if levels.is_multiple_of(16) {
                    crate::query::limits::check_partial_plan_depth(&mut plan)?;
                }
                given.clear();
            }
            self.call_imports.end(name);
            given.insert(name);
            projections.push(Projection {
                expression,
                alias: Some(name.clone()),
            });
        }
        Ok(add(plan, projections))
    }

    /// Translates a `LoadDataClause` to a `LoadData` logical operator.
    fn translate_load_data(load: &ast::LoadDataClause) -> LoadDataOp {
        let format = match load.format {
            ast::LoadFormat::Csv => LoadDataFormat::Csv,
            ast::LoadFormat::Jsonl => LoadDataFormat::Jsonl,
            ast::LoadFormat::Parquet => LoadDataFormat::Parquet,
        };
        LoadDataOp {
            format,
            with_headers: load.with_headers,
            path: load.path.clone(),
            variable: load.variable.clone(),
            field_terminator: load.field_terminator,
        }
    }

    /// Applies a SET clause to `plan`: its property and map items, then its
    /// labels.
    ///
    /// The property and map items go in the order written, so a property item
    /// after a map item on the same variable holds (`SET n = {id: 9}, n.name
    /// = 'x'`). The one exception keeps a value the standard computes before
    /// any write (ISO/IEC 39075:2024 13.3 GR 6): where such an item stands
    /// only on other variables and reads the graph (`SET a = {n: 7}, b.prev =
    /// a.n`), the property items go first.
    fn apply_set(
        &self,
        mut plan: LogicalOperator,
        set_clause: &ast::SetClause,
    ) -> Result<LogicalOperator> {
        use crate::query::planner::lpg::after_write::reads_the_graph;

        let mut writes = Vec::with_capacity(set_clause.items.len());
        let mut variables_of_maps = HashSet::new();
        let mut follows_its_map = false;
        let mut reads_after_a_map = false;
        for item in &set_clause.items {
            let value = match item {
                ast::SetItem::Property(assignment) => {
                    let value = self.translate_expression(&assignment.value)?;
                    follows_its_map |= variables_of_maps.contains(assignment.variable.as_str());
                    reads_after_a_map |= !variables_of_maps.is_empty() && reads_the_graph(&value);
                    value
                }
                ast::SetItem::Map(map) => {
                    variables_of_maps.insert(map.variable.as_str());
                    self.translate_expression(&map.map_expr)?
                }
                ast::SetItem::Labels(_) => continue,
            };
            writes.push((item, value));
        }
        if reads_after_a_map && !follows_its_map {
            let is_map = |(item, _): &(&ast::SetItem, _)| matches!(item, ast::SetItem::Map(_));
            let (maps, others) = writes.into_iter().partition(is_map);
            writes = others;
            writes.extend::<Vec<_>>(maps);
        }
        for (item, value) in writes {
            plan = match item {
                ast::SetItem::Property(assignment) => push_set_property(
                    plan,
                    &assignment.variable,
                    assignment.property.clone(),
                    value,
                ),
                ast::SetItem::Map(map) => LogicalOperator::SetProperty(SetPropertyOp {
                    variable: map.variable.clone(),
                    properties: vec![(STAR.to_string(), value)],
                    replace: map.replace,
                    input: Box::new(plan),
                }),
                ast::SetItem::Labels(_) => plan,
            };
        }
        for item in &set_clause.items {
            if let ast::SetItem::Labels(label_op) = item {
                plan = LogicalOperator::AddLabel(AddLabelOp {
                    variable: label_op.variable.clone(),
                    labels: label_op.labels.clone(),
                    input: Box::new(plan),
                });
            }
        }
        Ok(plan)
    }

    /// Applies a REMOVE clause to `plan`: its label removals, then its
    /// property removals.
    fn apply_remove(
        mut plan: LogicalOperator,
        remove_clause: &ast::RemoveClause,
    ) -> LogicalOperator {
        // The properties first: a statement is checked on the state it leaves (ISO/IEC 39075:2024
        // 13.4), so `REMOVE n:Far, n.p` may drop the property only `Far` declares.
        for (variable, property) in &remove_clause.property_removals {
            plan = LogicalOperator::SetProperty(SetPropertyOp {
                variable: variable.clone(),
                properties: vec![(property.clone(), LogicalExpression::Literal(Value::Null))],
                replace: false,
                input: Box::new(plan),
            });
        }
        for label_op in &remove_clause.label_operations {
            plan = LogicalOperator::RemoveLabel(RemoveLabelOp {
                variable: label_op.variable.clone(),
                labels: label_op.labels.clone(),
                input: Box::new(plan),
            });
        }
        plan
    }

    /// Applies a WITH clause to `plan`: its projection (or aggregation), the
    /// LET bindings attached to it, its WHERE and DISTINCT. The clauses after
    /// it read the rows it passes on. With it come the WITH's columns, when its
    /// rows still hold others for an ORDER BY, and the variables it leaves out,
    /// for one that does not aggregate.
    fn apply_with(
        &self,
        mut plan: LogicalOperator,
        with_clause: &ast::WithClause,
    ) -> Result<(LogicalOperator, Option<Vec<String>>, HashSet<String>)> {
        // Whether the WITH groups its rows by aggregates; its WHERE is then
        // split around the Aggregate
        let mut has_aggregates = false;
        let mut with_columns = None;
        let mut left_out = HashSet::new();
        if !with_clause.is_wildcard {
            if with_clause.items.iter().any(|item| {
                item.alias.is_none() && !matches!(item.expression, ast::Expression::Variable(_))
            }) {
                return Err(super::common::unaliased_with_expression());
            }

            // Aggregates over a group variable are computed per row first
            // (see `take_horizontal_aggregates`)
            let aggregate::WithoutHorizontalAggregates {
                items,
                plan: horizontal_plan,
                ..
            } = self.take_horizontal_aggregates(&with_clause.items, None, None, plan)?;
            plan = horizontal_plan;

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

            // Check if WITH contains aggregate functions (e.g. WITH count(n) AS cnt)
            has_aggregates = items
                .iter()
                .any(|item| contains_aggregate(&item.expression));

            // What an ORDER BY right after this WITH reads: its items.
            self.sort_scope.replace(Some(sort::SortScope {
                aggregating: has_aggregates,
                distinct: with_clause.distinct,
                items: items.clone(),
            }));

            if has_aggregates {
                let mut subqueries = SubqueryKeys::new(&self.names);
                let (mut aggregates, auto_group_by, mut post_return) =
                    self.extract_aggregates_and_groups(&items, &mut plan, &mut subqueries)?;
                subqueries.name_aggregates_apart(
                    &auto_group_by,
                    &mut post_return,
                    &mut aggregates,
                    &|place| aggregate::is_aggregate_call(&items[place].expression),
                    &|| plan.bound_variables(self.call_scope.borrow().as_ref()),
                );
                let imports_read = super::common::resolve_implicitly_grouped(
                    "WITH",
                    &mut post_return,
                    &auto_group_by,
                    &aggregates,
                    &self.call_imports,
                    &subqueries,
                    || plan.bound_variables(self.call_scope.borrow().as_ref()),
                )?;
                // From here on, not before: the items still read the imports
                // the WITH gives another value.
                let missing = self.call_imports.left_out(&projected);
                plan = subqueries.below(plan);

                // The WHERE reads the WITH's columns, so it filters above the
                // Project that names them. A conjunct over an aggregate stays
                // with the aggregation if all it reads means the same there: an
                // aggregate or grouping variable the WITH passes on as it is, or
                // a grouping variable whose name no column takes (`WITH h AS g,
                // count(*) AS c WHERE h.k < c`, kept until 0.7.0).
                let output: Vec<&String> = aggregates
                    .iter()
                    .filter_map(|aggregate| aggregate.alias.as_ref())
                    .collect();
                let passed_on = |name: &str| {
                    post_return.iter().any(|item| {
                        matches!(&item.expression, LogicalExpression::Variable(v) if v == name)
                            && item.alias.as_deref().is_none_or(|alias| alias == name)
                    })
                };
                let left_out = |name: &String| {
                    projected.iter().all(|(column, _)| column != name) && !missing.contains(name)
                };
                let same_below: HashSet<String> = auto_group_by
                    .iter()
                    .filter_map(|key| match key {
                        LogicalExpression::Variable(name) => Some(name),
                        _ => None,
                    })
                    .chain(output.iter().copied())
                    .filter(|name| passed_on(name) || left_out(name))
                    .cloned()
                    .collect();
                let (having, post_agg_filter) =
                    if let Some(where_clause) = &with_clause.where_clause {
                        let pred = self.translate_expression(&where_clause.expression)?;
                        let (having_parts, filter_parts): (Vec<_>, Vec<_>) =
                            split_conjuncts(pred).into_iter().partition(|part| {
                                let mut read = HashSet::new();
                                collect_expression_variables(part, &mut read);
                                output.iter().any(|name| read.contains(*name))
                                    && read.is_subset(&same_below)
                                    && !crate::query::plan::has_subquery(part)
                            });
                        (
                            join_and_conjuncts(having_parts),
                            join_and_conjuncts(filter_parts),
                        )
                    } else {
                        (None, None)
                    };

                plan = super::common::with_imports(
                    LogicalOperator::Aggregate(AggregateOp {
                        group_by: auto_group_by,
                        aggregates,
                        input: Box::new(plan),
                        having,
                    }),
                    imports_read,
                    true,
                );

                // Apply post-aggregate projection if aggregates were wrapped
                // in expressions (e.g. WITH count(n) + 1 AS cnt_plus_one)
                let post_projections: Vec<Projection> = post_return
                    .into_iter()
                    .map(|item| Projection {
                        expression: item.expression,
                        alias: item.alias,
                    })
                    .collect();
                plan = LogicalOperator::Project(ProjectOp {
                    projections: post_projections,
                    input: Box::new(plan),
                    pass_through_input: false,
                    group_variables: Vec::new(),
                });
                plan = with_imports(plan, missing, true);

                // The rest of the WHERE
                if let Some(filter_pred) = post_agg_filter {
                    super::common::check_condition_reads_projection(
                        &filter_pred,
                        &plan,
                        &self.call_imports,
                        self.call_scope.borrow().as_ref(),
                    )?;
                    plan = wrap_filter(plan, filter_pred);
                }
            } else {
                let bound = bound_names(&plan, self.call_scope.borrow().as_ref());
                let missing = self.call_imports.left_out(&projected);
                let projections: Vec<Projection> = items
                    .iter()
                    .map(|item| {
                        Ok(Projection {
                            expression: self.translate_expression(&item.expression)?,
                            alias: item.alias.clone(),
                        })
                    })
                    .collect::<Result<_>>()?;

                plan = with_imports(
                    LogicalOperator::Project(ProjectOp {
                        projections,
                        input: Box::new(plan),
                        pass_through_input: false,
                        group_variables: Vec::new(),
                    }),
                    missing,
                    false,
                );
                let columns = plan.bound_variables(self.call_scope.borrow().as_ref());
                if let (Some(bound), Some(columns)) = (bound, columns) {
                    left_out = &bound - &columns;
                }
            }
        }
        // WITH * skips projection: all variables pass through unchanged

        // Apply WHERE filter if present in WITH clause.
        // For aggregate WITH clauses, the WHERE was already split into
        // HAVING + post-aggregate filter above, so skip here.
        if let Some(where_clause) = &with_clause.where_clause
            && !has_aggregates
        {
            let predicate = self.translate_expression(&where_clause.expression)?;
            if with_clause.is_wildcard {
                plan = wrap_filter(plan, predicate);
            } else {
                (plan, with_columns) = super::common::filter_keeping_input(
                    plan,
                    predicate,
                    with_clause.distinct,
                    self.call_scope.borrow().as_ref(),
                    &self.names,
                );
            }
        }

        // Handle DISTINCT
        if with_clause.distinct {
            plan = if with_clause.is_wildcard {
                self.names.distinct_star(plan)
            } else {
                wrap_distinct(plan)
            };
        }
        Ok((plan, with_columns, left_out))
    }

    /// Applies an `<order by and page statement>` before the result statement
    /// to `plan`: its ORDER BY, then its OFFSET, then its LIMIT. The clauses
    /// after it read only the rows it keeps, in its order. `with_columns` are
    /// the columns of a WITH before it whose WHERE keeps others too.
    fn apply_order_by_and_page(
        &self,
        mut plan: LogicalOperator,
        page: &ast::OrderByAndPage,
        after_with: Option<&sort::SortScope>,
        with_columns: Option<Vec<String>>,
    ) -> Result<LogicalOperator> {
        if let Some(order_by) = &page.order_by {
            plan = match after_with {
                // After a WITH, as openCypher's ORDER BY reads (see `sort`):
                // a WITH that neither aggregates nor is DISTINCT keeps the
                // input variables a key reads for the sort.
                Some(scope) => {
                    let keys = self.sort_keys_after_with(order_by, scope, &plan)?;
                    let keys = read_new_columns(&plan, keys, scope.aggregating);
                    if scope.aggregating || scope.distinct {
                        wrap_sort(plan, keys)
                    } else {
                        super::common::sort_keeping_input(plan, keys, with_columns)
                    }
                }
                None => {
                    let keys = order_by
                        .items
                        .iter()
                        .map(|item| self.translate_sort_key(item))
                        .collect::<Result<Vec<_>>>()?;
                    let keys = read_new_columns(&plan, keys, false);
                    wrap_sort(plan, keys)
                }
            };
        }
        if let Some(offset) = &page.offset {
            plan = wrap_skip(plan, Self::eval_as_count_expr(offset)?);
        }
        if let Some(limit) = &page.limit {
            plan = wrap_limit(plan, Self::eval_as_count_expr(limit)?);
        }
        Ok(plan)
    }

    /// Translates one ORDER BY item to a sort key: nulls last unless it says
    /// NULLS FIRST, as every GQL ORDER BY sorts (see `sort_key`).
    fn translate_sort_key(&self, item: &ast::OrderByItem) -> Result<SortKey> {
        Ok(sort_key(item, self.translate_expression(&item.expression)?))
    }

    /// Translates `CALL { subquery }` to an `Apply` that runs the subquery for
    /// each row of `outer`. As in GQL, the subquery sees the outer row's
    /// variables: all of them, or the ones its variable scope clause names
    /// (`CALL (a, b) { ... }`; none for `CALL () { ... }`). It starts from a
    /// `ParameterScan` of them, which the planner fills for each row through
    /// `ParameterState`. They stay in scope for the whole body: a `WITH` in
    /// it passes them on whether it names them or not (see [`CallImports`]).
    fn translate_inline_call(
        &self,
        subquery: &ast::QueryStatement,
        combined: &[(ast::CompositeOp, ast::QueryStatement)],
        outer: LogicalOperator,
        optional: bool,
        scope: Option<&[String]>,
    ) -> Result<LogicalOperator> {
        // A CALL that comes first has no outer row to see: it runs once, on
        // one empty row (`Empty`). A scope clause there names variables the
        // binder reports as undefined.
        let shared_variables: Vec<String> = match scope {
            Some(names) => names.to_vec(),
            None if matches!(outer, LogicalOperator::Empty) => Vec::new(),
            None => vec![STAR.to_string()],
        };
        let input = if shared_variables.is_empty() {
            LogicalOperator::Empty
        } else {
            LogicalOperator::ParameterScan(ParameterScanOp {
                columns: shared_variables.clone(),
            })
        };
        // The outer row's variables: what a `RETURN *` of the subquery leaves
        // out, and the scope of a CALL nested in it.
        let outer_names = bound_names(&outer, self.call_scope.borrow().as_ref());
        let enclosing = self.call_scope.replace(outer_names.clone());
        let imports = call_imports(&shared_variables, outer_names.as_ref());
        let compared = combined.iter().any(|(op, _)| {
            !matches!(
                op,
                ast::CompositeOp::UnionAll | ast::CompositeOp::Otherwise | ast::CompositeOp::Next
            )
        });
        // Each query combined in the body starts from the same outer row,
        // with the same imports.
        let translate_part = |part: &ast::QueryStatement| -> Result<LogicalOperator> {
            let plan = self
                .within_bare_call(scope.is_none(), || {
                    self.call_imports.within(imports.clone(), Some(&outer), || {
                        self.row_names
                            .in_call(|| self.translate_query_from(part, input.clone()))
                    })
                })?
                .root;
            // An uncorrelated procedure body has only the procedure's result
            // columns. Pass those on directly: their default names may not be
            // known until planning, and YIELD aliases keep their order and
            // spelling, also when they start with an underscore.
            let procedure_result = match &plan {
                LogicalOperator::Return(ret) => match ret.input.as_ref() {
                    LogicalOperator::CallProcedure(_) => true,
                    LogicalOperator::Filter(filter) => {
                        matches!(filter.input.as_ref(), LogicalOperator::CallProcedure(_))
                    }
                    _ => false,
                },
                _ => false,
            };
            match plan {
                LogicalOperator::Return(ret)
                    if imports.is_empty()
                        && procedure_result
                        && !ret.distinct
                        && matches!(ret.items.as_slice(), [item]
                            if item.alias.is_none()
                                && item.expression.is_star()) =>
                {
                    Ok(*ret.input)
                }
                mut plan => {
                    expand_subquery_return_star(
                        &mut plan,
                        outer_names.as_ref(),
                        &self.names,
                        compared,
                    )?;
                    Ok(plan)
                }
            }
        };
        let inner = translate_part(subquery).and_then(|first| {
            combined.iter().try_fold(first, |plan, (op, part)| {
                combine_queries(*op, plan, translate_part(part)?)
            })
        });
        self.call_scope.replace(enclosing);
        let inner_plan = inner?;
        // A body that ends without a result (no RETURN, or FINISH) runs for
        // its writes and passes each row on once, as it came in.
        let last = combined.last().map_or(subquery, |(_, part)| part);
        Ok(LogicalOperator::Apply(ApplyOp {
            input: Box::new(outer),
            subplan: Box::new(inner_plan),
            shared_variables,
            optional,
            unit: !returns_rows(last),
        }))
    }

    fn translate_match(&self, match_clause: &ast::MatchClause) -> Result<LogicalOperator> {
        self.translate_match_with_input(match_clause, None)
    }

    /// Translates a MATCH or an OPTIONAL MATCH on the rows of `plan` (`Empty`
    /// for the first clause): it goes on from them, so a variable in two
    /// clauses is the same node or edge.
    fn translate_match_clause(
        &self,
        clause: &ast::MatchClause,
        plan: LogicalOperator,
    ) -> Result<LogicalOperator> {
        if clause.optional {
            self.translate_optional_match(clause, plan)
        } else {
            let rows = (!matches!(plan, LogicalOperator::Empty)).then_some(plan);
            self.translate_match_with_input(clause, rows)
        }
    }

    /// Translates an OPTIONAL MATCH on the rows of `rows`: each with its
    /// matches, or once with nulls for the names the clause binds. A clause
    /// with a union of path patterns runs for each row, as `OPTIONAL CALL
    /// { MATCH ... RETURN ... }` (ISO/IEC 39075:2024 14.4): its sides need not
    /// all bind the names of the row, which a join would compare.
    fn translate_optional_match(
        &self,
        clause: &ast::MatchClause,
        rows: LogicalOperator,
    ) -> Result<LogicalOperator> {
        fn holds_union(pattern: &ast::Pattern) -> bool {
            match pattern {
                ast::Pattern::Node(_) | ast::Pattern::Path(_) => false,
                ast::Pattern::Quantified { pattern, .. } => holds_union(pattern),
                ast::Pattern::Union(_) | ast::Pattern::MultisetUnion(_) => true,
            }
        }
        fn repeats(pattern: &ast::Pattern) -> bool {
            matches!(pattern, ast::Pattern::Quantified { pattern, quantifier, .. }
                if quantifier.is_some() || repeats(pattern))
        }
        if !clause
            .patterns
            .iter()
            .any(|part| holds_union(&part.pattern))
        {
            pattern::check_subpath_names(clause, || {
                rows.bound_variables(self.call_scope.borrow().as_ref())
            })?;
            let bound = if clause.patterns.iter().any(|part| repeats(&part.pattern)) {
                rows.bound_variables(self.call_scope.borrow().as_ref())
            } else {
                None
            };
            let around = self.optional_rows.replace(bound.unwrap_or_default());
            let matches = self.translate_match(clause);
            self.optional_rows.replace(around);
            return optional_join(rows, matches?, self.call_scope.borrow().as_ref());
        }
        let plan = self.for_each_row(Some(rows), |start, bound| {
            let mut plan = match start.cloned() {
                Some(start) => on_checked_rows(
                    start,
                    &self.call_scope,
                    &plan::PatternElements::default(),
                    |start| self.translate_match_with_input(clause, start),
                ),
                None => self.translate_match_with_input(clause, None),
            }?;
            crate::query::limits::check_partial_plan_depth(&mut plan)?;
            let holds = plan.bound_variables(self.call_scope.borrow().as_ref());
            let mut names: Vec<String> = Vec::new();
            for name in clause.patterns.iter().flat_map(|part| {
                part.alias
                    .iter()
                    .cloned()
                    .chain(Self::ordered_pattern_variables(&part.pattern))
            }) {
                if !bound.contains(&name)
                    && !names.contains(&name)
                    && holds.as_ref().is_none_or(|holds| holds.contains(&name))
                {
                    names.push(name);
                }
            }
            Ok((plan, names))
        })?;
        match plan {
            LogicalOperator::Apply(mut apply) => {
                apply.optional = true;
                Ok(LogicalOperator::Apply(apply))
            }
            _ => Err(Error::Internal(
                "a pattern over the rows before it translates to an Apply".to_string(),
            )),
        }
    }

    /// Applies the WHERE or FILTER of the statement to `plan`.
    ///
    /// After an OPTIONAL MATCH (`after_optional_match`) a WHERE is part of
    /// its graph pattern (ISO/IEC 39075:2024 16.4): it decides which matches
    /// count and keeps every row of the clauses before it, so its conjuncts go
    /// into the optional side or the join condition (see
    /// [`build_left_join_with_predicates`]), or into the subquery of one with
    /// a union (see [`Self::translate_optional_match`]). A FILTER, and a WHERE after any
    /// other clause, filters the rows, also those of a MATCH whose questioned
    /// edge (`->?`) is a left join of its own.
    fn apply_statement_where(
        &self,
        plan: LogicalOperator,
        where_clause: &ast::WhereClause,
        after_optional_match: bool,
    ) -> Result<LogicalOperator> {
        let predicate = self.translate_expression(&where_clause.expression)?;
        if !after_optional_match || where_clause.filter {
            return Ok(wrap_filter(plan, predicate));
        }
        Ok(match plan {
            LogicalOperator::LeftJoin(left_join) => build_left_join_with_predicates(
                left_join,
                Some(predicate),
                self.call_scope.borrow().as_ref(),
            ),
            LogicalOperator::Apply(mut apply) => {
                if let LogicalOperator::Return(ret) = apply.subplan.as_mut() {
                    let matches = std::mem::replace(ret.input.as_mut(), LogicalOperator::Empty);
                    *ret.input = wrap_filter(matches, predicate);
                }
                LogicalOperator::Apply(apply)
            }
            plan => wrap_filter(plan, predicate),
        })
    }

    /// Translates a selective path pattern (a path search prefix other than
    /// `ALL`, or `shortestPath`) into a path search: for each input row and
    /// each pair of endpoints, the paths of `search.selection` among those
    /// of `search.path_mode` (ISO/IEC 39075:2024 16.6). The path pattern is
    /// a chain of edge patterns, fixed and quantified: a path's length counts
    /// the edges of all of them. The conditions of its edge patterns, and of
    /// the node patterns between them, hold during the search, before the
    /// selection.
    ///
    /// `ANY` searches from the source to every node it reaches, unless the
    /// target is bound already (by the input rows, or as the source): one
    /// search per source, instead of one per pair of a source and a node.
    fn translate_path_search(
        &self,
        pattern: &ast::Pattern,
        alias: Option<&str>,
        search: PathSearch,
        input: Option<LogicalOperator>,
        bound: &HashSet<String>,
    ) -> Result<LogicalOperator> {
        // A chain of edge patterns between node patterns
        let any = matches!(search.selection, plan::PathSelection::Any(_));
        let what = if any { "an ANY" } else { "a shortest" };
        let unsupported =
            |message: String| Error::from(QueryError::new(QueryErrorKind::Unsupported, message));
        let path = match pattern {
            ast::Pattern::Path(path) => path,
            // `shortestPath((a))`: a prefix over a lone node does not search
            ast::Pattern::Node(_) => {
                return Err(unsupported(format!(
                    "{what} path search over a lone node pattern is not supported"
                )));
            }
            _ => {
                return Err(unsupported(format!(
                    "{what} path search over a parenthesized or alternated path pattern is \
                     not supported"
                )));
            }
        };
        let (Some(edge), Some(last)) = (path.edges.first(), path.edges.last()) else {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!("{what} path search needs an edge pattern between two nodes"),
            )));
        };
        // The search counts the edge patterns of its states in 16 bits
        if path.edges.len() > usize::from(u16::MAX) {
            return Err(unsupported(format!(
                "{what} path search over more than {} edge patterns is not supported",
                u16::MAX
            )));
        }
        // `->?` takes zero or one edge, which the search does not read: it
        // would take exactly one and leave out the paths without it
        if path.edges.iter().any(|edge| edge.questioned) {
            return Err(unsupported(format!(
                "{what} path search over a questioned edge pattern (`?`) is not supported"
            )));
        }

        // The search finds the paths between the endpoints, so they are not
        // expanded between: the source is scanned, and the target too unless
        // the search binds it. An anonymous endpoint gets a variable the
        // search can name.
        let named = |node: &ast::NodePattern| {
            let mut node = node.clone();
            node.variable.get_or_insert_with(|| self.anonymous_name());
            node
        };
        let (source_node, target_node) = (named(&path.source), named(&last.target));
        let source_var = source_node.variable.clone().unwrap_or_default();
        let target_var = target_node.variable.clone().unwrap_or_default();

        // The variables the search binds for each path inside it: of the
        // nodes between the edge patterns and of the edges. Each binds once
        // per path, so a name twice among them would need the search to
        // compare two places of one path, and a condition that reads one
        // reads a place of a path not found yet.
        let ends: HashSet<&String> = [&source_var, &target_var].into_iter().collect();
        let inner_nodes = path.edges[..path.edges.len() - 1]
            .iter()
            .filter_map(|edge| edge.target.variable.as_ref())
            .filter(|name| !bound.contains(*name) && !ends.contains(name));
        let inner_edges = path
            .edges
            .iter()
            .filter_map(|edge| edge.variable.as_ref())
            .filter(|name| !bound.contains(*name));
        let mut inner: HashSet<&String> = HashSet::new();
        for name in inner_nodes.chain(inner_edges) {
            if !inner.insert(name) {
                return Err(unsupported(format!(
                    "{what} path search that binds '{name}' at two places of its path pattern \
                     is not supported"
                )));
            }
        }

        // A condition of an end holds for all paths between two ends, or for
        // none, so it cannot read what differs between them. One of the last
        // node that reads one edge or one node of the path is a condition of
        // that element, and moves there (see `split_end_conditions`)
        let alias_name = alias.map(String::from);
        let edges_named = |name: &String| {
            let name = name.clone();
            path.edges
                .iter()
                .filter(move |edge| edge.variable.as_ref() == Some(&name))
        };
        let quantified =
            |edge: &ast::EdgePattern| edge.min_hops.is_some() || edge.max_hops.is_some();
        let own: HashMap<_, _> = inner
            .iter()
            .copied()
            .chain(&alias_name)
            .map(|name| {
                let in_the_edge = edges_named(name)
                    .any(|edge| !quantified(edge))
                    .then(|| format!("the condition in the edge pattern, `-[{name} WHERE ...]->`"));
                // One path per pair of ends is what DISTINCT ends are
                let without_the_search = (search.selection == plan::PathSelection::Any(1))
                    .then(|| "the pattern without ANY, with RETURN DISTINCT".to_string());
                let instead: Vec<_> = in_the_edge.into_iter().chain(without_the_search).collect();
                let instead = if instead.is_empty() {
                    String::new()
                } else {
                    format!(": write {}", instead.join(", or "))
                };
                let message = format!(
                    "{what} path search with a condition on an end that reads '{name}', which \
                     differs between its paths, is not supported{instead}"
                );
                (name.clone(), message)
            })
            .collect();
        let mut first = self.path_search_edge(edge, bound)?;
        let mut steps = Vec::with_capacity(path.edges.len() - 1);
        for (before, edge) in path.edges.iter().zip(&path.edges[1..]) {
            let (node_variable, node_condition) =
                self.path_search_node(&before.target, bound, &ends)?;
            let step = self.path_search_edge(edge, bound)?;
            steps.push(ShortestPathStep {
                node_variable,
                node_condition,
                edge_types: edge.types.clone(),
                direction: step.direction,
                min_hops: step.min_hops,
                max_hops: step.max_hops,
                edge_variable: step.edge_variable,
                quantified: step.quantified,
                edge_condition: step.condition,
            });
        }

        let end = self.split_end_conditions(
            &target_node,
            |name| {
                let element = inner.contains(&name);
                (element || alias_name.as_ref() == Some(name))
                    .then(|| element && !edges_named(name).any(quantified))
            },
            what,
        )?;
        for (name, predicate) in end.moved {
            let condition = if first.edge_variable.as_ref() == Some(&name) {
                &mut first.condition
            } else {
                steps
                    .iter_mut()
                    .find_map(|step| {
                        if step.node_variable.as_ref() == Some(&name) {
                            Some(&mut step.node_condition)
                        } else if step.edge_variable.as_ref() == Some(&name) {
                            Some(&mut step.edge_condition)
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| {
                        Error::Internal(format!("'{name}' is no element of its path search"))
                    })?
            };
            let own = condition.take().map(|own| own.predicate);
            *condition =
                join_and_conjuncts(own.into_iter().chain([predicate]).collect()).map(|predicate| {
                    ShortestPathCondition {
                        variable: name,
                        predicate,
                    }
                });
        }

        // A condition reads its own candidate and the input row, not another
        // place of the path. ANY searches to every node, unless the target is
        // bound (by the input rows or as the source), a node between the edge
        // patterns is the target, or a condition reads it, which the search to
        // every node has not bound yet. Only the condition of the last edge
        // may, where that is one edge: the target is the node it leads to
        let mut reads_target = false;
        let (last_quantified, last_condition) = steps
            .last()
            .map_or((first.quantified, &first.condition), |step| {
                (step.quantified, &step.edge_condition)
            });
        let last_condition = last_condition
            .as_ref()
            .filter(|condition| !last_quantified && !plan::has_subquery(&condition.predicate));
        let conditions = first.condition.iter().chain(
            steps
                .iter()
                .flat_map(|step| step.node_condition.iter().chain(&step.edge_condition)),
        );
        for condition in conditions {
            let mut read = HashSet::new();
            let known = condition_reads(&condition.predicate, &mut read);
            reads_target |= (!known || read.contains(&target_var))
                && !last_condition.is_some_and(|last| std::ptr::eq(last, condition));
            if let Some(name) = read
                .iter()
                .find(|name| **name != condition.variable && inner.contains(name))
            {
                return Err(unsupported(format!(
                    "{what} path search with an element pattern that reads '{name}', another \
                     element of its path pattern, is not supported"
                )));
            }
            // An element of another path pattern of the MATCH, bound after
            // the search
            if let Some(name) = self.pattern_conditions.not_bound(&read, |name| {
                bound.contains(name)
                    || name == condition.variable
                    || ends.iter().any(|end| *end == name)
            }) {
                return Err(unsupported(format!(
                    "{what} path search with an element pattern that reads '{name}', which the \
                     MATCH binds after the search, is not supported"
                )));
            }
        }
        let target_inside = path.edges[..path.edges.len() - 1]
            .iter()
            .any(|edge| edge.target.variable.as_ref() == Some(&target_var));
        let binds_target = any
            && target_var != source_var
            && !(input.is_some() && bound.contains(&target_var))
            && !reads_target
            && !target_inside;
        let translate_target = |input| {
            self.pattern_conditions.refusing(&own, || {
                let target = self.translate_node_pattern(&end.node, Some(input))?;
                end.before
                    .iter()
                    .cloned()
                    .try_fold(target, |plan, condition| {
                        self.with_condition(plan, condition)
                    })
            })
        };
        let source_plan = self
            .pattern_conditions
            .refusing(&own, || self.translate_node_pattern(&source_node, input))?;
        let search_input = if binds_target {
            source_plan
        } else {
            translate_target(source_plan)?
        };

        let path_alias = alias.map_or_else(|| self.names.next_unnamed("_anon_path_"), String::from);
        // A sum over the edges of a quantified edge pattern (`sum(e.w)`) reads
        // its edge column; the path is the edge's own only when it is the one
        // edge pattern
        let own_path = steps.is_empty().then(|| path_alias.clone());
        let groups = std::iter::once((first.quantified, &first.edge_variable)).chain(
            steps
                .iter()
                .map(|step| (step.quantified, &step.edge_variable)),
        );
        for (quantified, name) in groups {
            if quantified && let Some(name) = name {
                self.makes_lists.set(true);
                self.group_list_variables
                    .borrow_mut()
                    .insert(name.clone(), own_path.clone());
            }
        }

        let search = LogicalOperator::ShortestPath(ShortestPathOp {
            input: Box::new(search_input),
            source_var,
            target_var,
            edge_types: edge.types.clone(),
            direction: first.direction,
            path_alias,
            selection: search.selection,
            path_mode: search.path_mode,
            binds_target,
            min_hops: first.min_hops,
            max_hops: first.max_hops,
            edge_variable: first.edge_variable,
            quantified: first.quantified,
            edge_condition: first.condition,
            steps,
        });
        // The target's labels, properties and WHERE hold for each node the
        // search binds: they read the target alone, so they keep or drop
        // whole partitions, after the selection as before it
        let target_conditions = !end.node.labels.is_empty()
            || end.node.label_expression.is_some()
            || !end.before.is_empty();
        let search = if binds_target && target_conditions {
            translate_target(search)?
        } else {
            search
        };
        self.pattern_conditions.refusing(&own, || {
            end.after.into_iter().try_fold(search, |plan, condition| {
                self.with_condition(plan, condition)
            })
        })
    }

    /// The property map and the `WHERE` of `node`, the last node of a path
    /// search, split into the conditions that hold for a pair of ends and those
    /// of one element inside the path: a part that reads one is a condition of
    /// that element, `(d)-[e]->(b WHERE e.w = 4)` is
    /// `(d)-[e WHERE e.w = 4]->(b)` (ISO/IEC 39075:2024 16.7 and 16.6: the
    /// condition is the pattern's, and the selection takes its paths).
    ///
    /// `inside` is `None` for a name of no element inside the path, and whether
    /// a condition can move to it for one that is. A part that reads one it
    /// cannot move to, or more than one, stays: it is refused where the node is
    /// translated.
    ///
    /// What may raise an error runs after the parts written before it. SQL/PGQ
    /// also raises for a comparison of two kinds of values, which this does not
    /// count: such a part would tie most conditions of a node together.
    ///
    /// # Errors
    ///
    /// Returns an error for a part that may raise and has no place after those
    /// before it.
    fn split_end_conditions(
        &self,
        node: &ast::NodePattern,
        inside: impl Fn(&String) -> Option<bool>,
        what: &str,
    ) -> Result<EndConditions> {
        let mut node = node.clone();
        let variable = node.variable.clone().unwrap_or_default();
        let properties = std::mem::take(&mut node.properties);
        let mut whole = Vec::new();
        if !properties.is_empty() {
            whole.push(self.build_property_predicate(&variable, &properties)?);
        }
        if let Some(condition) = node.where_clause.take() {
            whole.push(self.translate_expression(&condition)?);
        }

        /// Where a part runs.
        #[derive(Clone, PartialEq)]
        enum Place {
            End,
            /// On the ends, after the search.
            After,
            Element(String),
        }
        let parts: Vec<_> = whole.iter().cloned().flat_map(split_conjuncts).collect();
        let mut places = Vec::with_capacity(parts.len());
        // Whether a part can go where another needs it to
        let mut free = Vec::with_capacity(parts.len());
        for part in &parts {
            let mut read = HashSet::new();
            condition_reads(part, &mut read);
            let mut read = read.into_iter().filter(|name| inside(name).is_some());
            let (place, moves) = match (read.next(), read.next()) {
                _ if plan::has_subquery(part) => (Place::End, false),
                (None, _) => (Place::End, true),
                (Some(name), None) if inside(&name) == Some(true) => (Place::Element(name), false),
                _ => (Place::End, false),
            };
            places.push(place);
            free.push(moves);
        }
        if places.iter().all(|place| *place == Place::End) {
            return Ok(EndConditions {
                node,
                before: whole,
                moved: Vec::new(),
                after: Vec::new(),
            });
        }

        // The last part of an element that may raise: it takes along what is
        // written before it, which the end keeps too
        let mut last_raising = None;
        for (index, part) in parts.iter().enumerate() {
            if cannot_raise(part, EqualAcrossKinds::False) {
                continue;
            }
            let before = &places[..index];
            let Place::Element(name) = &places[index] else {
                if before.iter().any(|place| *place != Place::End) {
                    places[index] = Place::After;
                }
                continue;
            };
            for (free, place) in free.iter().zip(before) {
                if !free && *place != places[index] {
                    return Err(Error::from(QueryError::unsupported(format!(
                        "{what} path search with a condition on its last node that reads '{name}' \
                         and may fail, after one that is not checked there, is not supported: \
                         write each condition in the pattern of the element it reads"
                    ))));
                }
            }
            last_raising = Some((index, name.clone()));
        }

        let mut end = EndConditions {
            before: Vec::new(),
            moved: Vec::new(),
            after: Vec::new(),
            node,
        };
        if let Some((_, name)) = &last_raising {
            let labels = has_all_labels(&variable, &end.node.labels)
                .into_iter()
                .chain(
                    end.node
                        .label_expression
                        .as_ref()
                        .map(|labels| Self::translate_label_expression(&variable, labels)),
                );
            end.moved.extend(labels.map(|label| (name.clone(), label)));
        }
        for (index, (part, place)) in parts.into_iter().zip(places).enumerate() {
            if let Place::Element(name) = place {
                end.moved.push((name, part));
                continue;
            }
            if let Some((last, name)) = &last_raising
                && index < *last
            {
                end.moved.push((name.clone(), part.clone()));
            }
            if place == Place::After {
                end.after.push(part);
            } else {
                end.before.push(part);
            }
        }
        Ok(end)
    }

    /// An edge pattern of a path search (see
    /// [`translate_path_search`](Self::translate_path_search)): its
    /// direction, its quantifier, the variable that binds its edges, and the
    /// condition each of its edges meets.
    fn path_search_edge(
        &self,
        edge: &ast::EdgePattern,
        bound: &HashSet<String>,
    ) -> Result<PathSearchEdge> {
        let direction = match edge.direction {
            ast::EdgeDirection::Outgoing => ExpandDirection::Outgoing,
            ast::EdgeDirection::Incoming => ExpandDirection::Incoming,
            ast::EdgeDirection::Undirected => ExpandDirection::Both,
        };
        // The path must fit the edge's quantifier: `->+` needs at least
        // one hop, and an edge without one is a single hop.
        let (min_hops, max_hops) = pattern::edge_hop_bounds(edge);
        let quantified = edge.min_hops.is_some() || edge.max_hops.is_some();

        // The edge variable binds the edges of each path, unless a pattern
        // before bound it: the path then takes that edge, which the search
        // checks for each edge like the edge pattern's own conditions
        let bound_edge = edge.variable.as_ref().filter(|name| bound.contains(*name));
        if let (Some(name), true) = (bound_edge, quantified) {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "'{name}' is bound to one edge before, so a quantified edge pattern cannot \
                     bind it to a list of edges"
                ),
            )));
        }
        let candidate = match (&edge.variable, bound_edge) {
            (Some(name), None) => name.clone(),
            _ => self.anonymous_name(),
        };
        let mut conditions = Vec::new();
        if let Some(name) = bound_edge {
            conditions.push(same(&candidate, name.clone()));
        }
        if !edge.properties.is_empty() {
            conditions.push(self.build_property_predicate(&candidate, &edge.properties)?);
        }
        if let Some(where_expr) = &edge.where_clause {
            conditions.push(self.translate_expression(where_expr)?);
        }
        Ok(PathSearchEdge {
            direction,
            min_hops,
            max_hops,
            quantified,
            edge_variable: edge.variable.clone().filter(|_| bound_edge.is_none()),
            condition: join_and_conjuncts(conditions).map(|predicate| ShortestPathCondition {
                variable: candidate,
                predicate,
            }),
        })
    }

    /// A node pattern between two edge patterns of a path search: the
    /// variable that binds its node, unless one of `bound` or `ends` (the
    /// search's endpoints) has it, and its labels, property map and `WHERE`
    /// as the condition its node meets, with the equality to the node of a
    /// variable bound before.
    fn path_search_node(
        &self,
        node: &ast::NodePattern,
        bound: &HashSet<String>,
        ends: &HashSet<&String>,
    ) -> Result<(Option<String>, Option<ShortestPathCondition>)> {
        let bound_node = node
            .variable
            .as_ref()
            .filter(|name| bound.contains(*name) || ends.contains(name));
        let candidate = match (&node.variable, bound_node) {
            (Some(name), None) => name.clone(),
            _ => self.anonymous_name(),
        };
        let mut conditions = Vec::new();
        if let Some(name) = bound_node {
            conditions.push(same(&candidate, name.clone()));
        }
        conditions.extend(has_all_labels(&candidate, &node.labels));
        if let Some(label_expression) = &node.label_expression {
            conditions.push(Self::translate_label_expression(
                &candidate,
                label_expression,
            ));
        }
        if !node.properties.is_empty() {
            conditions.push(self.build_property_predicate(&candidate, &node.properties)?);
        }
        if let Some(where_expr) = &node.where_clause {
            conditions.push(self.translate_expression(where_expr)?);
        }
        Ok((
            node.variable.clone().filter(|_| bound_node.is_none()),
            join_and_conjuncts(conditions).map(|predicate| ShortestPathCondition {
                variable: candidate,
                predicate,
            }),
        ))
    }

    /// The most repetitions a quantified path pattern of more than one edge
    /// is unrolled to (see [`translate_quantified_path`](Self::translate_quantified_path)):
    /// its plan holds one chain per count, so it grows with the upper bound.
    pub(crate) const MAX_UNROLLED_REPETITIONS: u32 = 16;

    /// A quantified path pattern of more than one edge,
    /// `(s)((a)-[e]->(m)-[f]->(b) WHERE ...){m,n}(t)` (G047 to G050): for each
    /// count from `m` to `n`, one chain of the pattern repeated that many
    /// times, the rows of all of them together (`UNION ALL`). Each repetition
    /// starts at the last node of the one before (both `b` and `a`). The
    /// `WHERE`, and each element's own, holds for each repetition on its
    /// variables. Outside the pattern each inner variable is the list of its
    /// values, one per repetition (a group variable, ISO/IEC 39075:2024
    /// 16.7); the nodes written beside it are single nodes. No repetition
    /// gives the first node as the last, with empty lists. A pattern without
    /// an upper bound, or of more than [`Self::MAX_UNROLLED_REPETITIONS`], is
    /// refused: a repeat operator would take it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the parts of the quantified pattern and of its translation"
    )]
    fn translate_quantified_path(
        &self,
        path: &ast::PathPattern,
        (min, max): (u32, Option<u32>),
        where_clause: Option<&ast::Expression>,
        anchors: &ast::QuantifiedAnchors,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        let unsupported = |what: String| {
            Error::from(QueryError::unsupported(format!(
                "a quantified path pattern of more than one edge {what}"
            )))
        };
        let Some(max) = max else {
            return Err(unsupported(
                "needs an upper bound, as in {1,3}: repeating it without one is not supported yet"
                    .to_string(),
            ));
        };
        if max > Self::MAX_UNROLLED_REPETITIONS {
            return Err(unsupported(format!(
                "allows at most {} repetitions",
                Self::MAX_UNROLLED_REPETITIONS
            )));
        }
        let segment = Segment::of(path);
        let translated = |condition, own: Option<&ast::EdgePattern>| {
            let condition = self.translate_expression(condition)?;
            // Only an edge's own condition reads it one at a time
            let own = own.and_then(|edge| edge.variable.as_deref());
            let lists = segment.lists().filter(|name| Some(*name) != own);
            group_variables::check_condition(&condition, lists, self.group_variables_as_paths)?;
            Ok::<_, Error>(condition)
        };
        let condition = segment
            .conditions(where_clause)
            .into_iter()
            .map(|condition| translated(condition, None))
            .collect::<Result<Vec<_>>>()?;
        let condition = LogicalExpression::conjunction(condition);
        let of_edges = segment
            .edge_conditions
            .iter()
            .map(|(index, condition)| {
                let edge = &segment.edges[*index];
                Ok((*index, edge, translated(condition, Some(edge))?))
            })
            .collect::<Result<Vec<_>>>()?;
        for condition in condition.iter().chain(of_edges.iter().map(|(.., it)| it)) {
            self.pattern_conditions.check(condition)?;
        }
        // The names of the segment are lists, so the first and the last node
        // have a name only from the node beside it.
        let end = |anchor: &Option<ast::NodePattern>, node: &ast::NodePattern| {
            let node = without_name(node);
            match anchor {
                Some(anchor) => joined_node(anchor, &node),
                None => node,
            }
        };
        let mut first = end(&anchors.source, &segment.source);
        let mut last = end(&anchors.target, &segment.target);
        let named = [&first, &last].map(|node| node.variable.clone());
        let first_name = first
            .variable
            .get_or_insert_with(|| self.names.next_unnamed("_rep_"))
            .clone();
        let last_name = last
            .variable
            .get_or_insert_with(|| self.names.next_unnamed("_rep_"))
            .clone();
        let groups = segment.variables();
        // A union lines its inputs up by position: every chain gives the
        // same columns, in one order.
        let mut columns: Vec<String> = Vec::new();
        for name in named
            .into_iter()
            .chain([path_alias.map(String::from)])
            .flatten()
        {
            if !columns.contains(&name) {
                columns.push(name);
            }
        }

        self.for_each_row(input, |start, bound| {
            let mut branches = Vec::new();
            for count in min..=max {
                let (plan, repetitions) = if count == 0 {
                    let last_is_bound = bound.contains(&last_name);
                    let mut plan = self.translate_no_repetition(
                        anchors,
                        &first_name,
                        (!last_is_bound).then_some(&last_name),
                        start.cloned(),
                        path_alias,
                    )?;
                    // The last node is the first
                    if last_name != first_name {
                        plan = Self::also_named(plan, &first_name, &last_name);
                    }
                    (plan, Vec::new())
                } else {
                    let (chain, repetitions) = self.unrolled_chain(&segment, count, &first, &last);
                    let mut plan = self.translate_path_pattern_with_alias(
                        &chain,
                        start.cloned(),
                        path_alias,
                        path_mode,
                    )?;
                    let edges = chain.edges.chunks(segment.edges.len());
                    for (names, edges) in repetitions.iter().zip(edges) {
                        for (index, edge, condition) in &of_edges {
                            let column = edges[*index].variable.as_deref().unwrap_or_default();
                            let condition = condition.clone();
                            let holds = self.holds_for_each_edge(edge, column, names, condition);
                            plan = wrap_filter(plan, holds);
                        }
                        if let Some(same) = segment.one_element_per_name(names) {
                            plan = wrap_filter(plan, same);
                        }
                        if let Some(condition) = &condition {
                            let bind = self.binding_of(condition);
                            plan = wrap_filter(plan, bind(names.clone(), condition.clone()));
                        }
                    }
                    (plan, repetitions)
                };
                let mut projections: Vec<Projection> = columns
                    .iter()
                    .filter(|column| !bound.contains(*column))
                    .map(|column| Projection {
                        expression: LogicalExpression::Variable(column.clone()),
                        alias: Some(column.clone()),
                    })
                    .collect();
                for (group, _) in &groups {
                    let values = repetitions
                        .iter()
                        .filter_map(|names| {
                            names
                                .iter()
                                .find(|(name, _)| name == group)
                                .map(|(_, column)| LogicalExpression::Variable(column.clone()))
                        })
                        .collect();
                    projections.push(Projection {
                        expression: match segment.quantified(group) {
                            Some(edge) if edge.questioned => self.list_of_present(values),
                            // A list per repetition, joined end to end
                            Some(_) => concatenation(values),
                            None => LogicalExpression::List(values),
                        },
                        alias: Some(group.clone()),
                    });
                }
                branches.push(LogicalOperator::Project(ProjectOp {
                    projections,
                    input: Box::new(plan),
                    pass_through_input: false,
                    group_variables: groups.clone(),
                }));
            }
            let plan = if branches.len() == 1 {
                branches.remove(0)
            } else {
                LogicalOperator::Union(UnionOp { inputs: branches })
            };
            let returned = columns
                .iter()
                .filter(|name| !bound.contains(*name))
                .chain(groups.iter().map(|(name, _)| name));
            Ok((plan, returned.cloned().collect()))
        })
    }

    /// What comparing two kinds does in the language this translates for: SQL/PGQ raises.
    fn across_kinds(&self) -> EqualAcrossKinds {
        if self.group_variables_as_paths {
            EqualAcrossKinds::Raises
        } else {
            EqualAcrossKinds::False
        }
    }

    /// How `condition`, written in a repeated part, reads the part's names. One that may raise
    /// reads them all, and so waits for every named element: the rest of the part may still drop
    /// the row.
    fn binding_of(
        &self,
        condition: &LogicalExpression,
    ) -> fn(Vec<(String, String)>, LogicalExpression) -> LogicalExpression {
        if cannot_raise(condition, self.across_kinds()) {
            bound_as
        } else {
            bound_as_all
        }
    }

    /// The own `WHERE` of `edge`, an edge of a repeated part with a quantifier of its own or a
    /// questioned one: that `condition` holds for each edge it has in the repetition with the
    /// columns `names`, where `column` is the edge's.
    fn holds_for_each_edge(
        &self,
        edge: &ast::EdgePattern,
        column: &str,
        names: &[(String, String)],
        condition: LogicalExpression,
    ) -> LogicalExpression {
        let mut names = names.to_vec();
        let bind = self.binding_of(&condition);
        if edge.questioned {
            let no_edge = LogicalExpression::Unary {
                op: UnaryOp::IsNull,
                operand: Box::new(LogicalExpression::Variable(column.to_string())),
            };
            return LogicalExpression::Binary {
                left: Box::new(no_edge),
                op: BinaryOp::Or,
                right: Box::new(bind(names, condition)),
            };
        }
        let name = edge.variable.as_deref().unwrap_or(column);
        names.retain(|(other, _)| other != name);
        let each = LogicalExpression::ListPredicate {
            kind: crate::query::plan::ListPredicateKind::All,
            variable: name.to_string(),
            list_expr: Box::new(self.list_of_edges(column)),
            predicate: Box::new(condition),
        };
        bind(names, each)
    }

    /// The path of a repeated part without a repetition: the one node `first`,
    /// which meets what the nodes beside the part ask, and nothing of what the
    /// part asks of its own. `last` is a second name of that node, for the
    /// conditions that read it.
    fn translate_no_repetition(
        &self,
        anchors: &ast::QuantifiedAnchors,
        first: &str,
        last: Option<&String>,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
    ) -> Result<LogicalOperator> {
        let mut node = match (&anchors.source, &anchors.target) {
            (Some(source), Some(target)) => joined_node(source, target),
            (Some(node), None) | (None, Some(node)) => node.clone(),
            (None, None) => ast::NodePattern::default(),
        };
        node.variable = Some(first.to_string());
        let properties = std::mem::take(&mut node.properties);
        let where_clause = node.where_clause.take();
        let mut conditions = Vec::new();
        if !properties.is_empty() {
            conditions.push(self.build_property_predicate(first, &properties)?);
        }
        if let Some(condition) = &where_clause {
            conditions.push(self.translate_expression(condition)?);
        }

        let mut plan = self.translate_node_pattern(&node, input)?;
        for condition in conditions {
            let condition = match last {
                Some(last) if last != first => {
                    bound_as(vec![(last.clone(), first.to_string())], condition)
                }
                _ => condition,
            };
            plan = self.with_condition(plan, condition)?;
        }
        Ok(match path_alias {
            Some(alias) => super::common::bind_whole_path(plan, alias, first, &[]),
            None => plan,
        })
    }

    /// The rows `build` gives for each row of `input` (once, without one),
    /// with the columns it names, none of which the input binds. The input is
    /// planned once, so a write in it runs once, however often `build` uses
    /// the rows it gets: the row's variables, which it gets too.
    fn for_each_row(
        &self,
        input: Option<LogicalOperator>,
        build: impl FnOnce(
            Option<&LogicalOperator>,
            &HashSet<String>,
        ) -> Result<(LogicalOperator, Vec<String>)>,
    ) -> Result<LogicalOperator> {
        let returned = |columns: Vec<String>| -> Vec<(LogicalExpression, String)> {
            if columns.is_empty() {
                // The rows still count.
                let one = LogicalExpression::Literal(Value::Int64(1));
                return vec![(one, self.names.next("_anon_"))];
            }
            columns
                .into_iter()
                .map(|name| (LogicalExpression::Variable(name.clone()), name))
                .collect()
        };
        let Some(mut input) = input else {
            let (plan, columns) = self.with_paths_of(build(None, &HashSet::new())?);
            let given = plan.bound_variables(None);
            if !columns.is_empty() && given == Some(columns.iter().cloned().collect()) {
                return Ok(plan);
            }
            return Ok(LogicalOperator::Project(ProjectOp {
                projections: returned(columns)
                    .into_iter()
                    .map(|(expression, name)| Projection {
                        expression,
                        alias: Some(name),
                    })
                    .collect(),
                input: Box::new(plan),
                pass_through_input: false,
                group_variables: Vec::new(),
            }));
        };
        crate::query::limits::check_partial_plan_depth(&mut input)?;
        let bound = input
            .bound_variables(self.call_scope.borrow().as_ref())
            .ok_or_else(|| {
                Error::from(QueryError::unsupported(
                    "a union of path patterns or a quantified path pattern of more than one edge \
                     cannot tell which variables the rows before it bind here; name them in a \
                     RETURN ... NEXT or a WITH before it",
                ))
            })?;
        let imports: Vec<String> = if bound.is_empty() {
            Vec::new()
        } else {
            vec![STAR.to_string()]
        };
        let row = (!bound.is_empty()).then(|| {
            LogicalOperator::ParameterScan(ParameterScanOp {
                columns: imports.clone(),
            })
        });
        let enclosing = self.call_scope.replace(Some(bound.clone()));
        let built = build(row.as_ref(), &bound);
        self.call_scope.replace(enclosing);
        let (plan, columns) = self.with_paths_of(built?);
        Ok(LogicalOperator::Apply(ApplyOp {
            input: Box::new(input),
            subplan: Box::new(LogicalOperator::Return(ReturnOp {
                items: returned(columns)
                    .into_iter()
                    .map(|(expression, name)| ReturnItem {
                        expression,
                        alias: Some(name),
                    })
                    .collect(),
                distinct: false,
                input: Box::new(plan),
            })),
            shared_variables: imports,
            optional: false,
            unit: false,
        }))
    }

    /// The rows and columns of `built`, where the path of a quantified edge
    /// is forgotten that is not one of the columns any more.
    fn with_paths_of(
        &self,
        built: (LogicalOperator, Vec<String>),
    ) -> (LogicalOperator, Vec<String>) {
        for (name, path) in self.group_list_variables.borrow_mut().iter_mut() {
            if built.1.contains(name) {
                path.take_if(|path| !built.1.contains(path));
            }
        }
        built
    }

    /// A union of path patterns: the matches of every side for each row of
    /// `input`, combined by name, null for a name a side does not bind. A name
    /// that is a list on one side is one on every side (ISO/IEC 39075:2024
    /// 16.7). With `set` (`|`) the matches of one row are a set (16.4): of
    /// those that are the same path, every node and edge in order, with the
    /// same names, one is kept. `|+|` keeps all.
    fn translate_pattern_union(
        &self,
        sides: &[ast::Pattern],
        set: bool,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        Self::check_one_kind_per_name(sides)?;
        let path = path_alias
            .map(String::from)
            .or_else(|| set.then(|| self.names.next("_union_path_")));
        self.for_each_row(input, |start, bound| {
            let mut names: Vec<String> = Vec::new();
            let mut plans = Vec::with_capacity(sides.len());
            let others: HashSet<String> = sides.iter().flat_map(Self::pattern_variables).collect();
            for side in sides {
                let elements = Self::pattern_variables(side);
                let own = elements.clone();
                let known = |name: &str| {
                    own.contains(name)
                        || bound.contains(name)
                        || path_alias == Some(name)
                        || self.row_names.hold(name)
                };
                let mut plan = self.pattern_conditions.side(
                    "one side of a union of path patterns",
                    elements,
                    known,
                    &others,
                    || {
                        self.translate_pattern_with_alias(
                            side,
                            start.cloned(),
                            path.as_deref(),
                            path_mode,
                        )
                    },
                )?;
                crate::query::limits::check_partial_plan_depth(&mut plan)?;
                let holds = plan.bound_variables(self.call_scope.borrow().as_ref());
                let mut binds = Self::ordered_pattern_variables(side);
                binds.retain(|name| {
                    !bound.contains(name)
                        && self.names.spelled(name)
                        && holds.as_ref().is_none_or(|holds| holds.contains(name))
                });
                for name in &binds {
                    if !names.contains(name) {
                        names.push(name.clone());
                    }
                }
                plans.push((plan, binds, Self::list_variables(side)));
            }
            let kind = |name: &String| plans.iter().find_map(|(_, _, lists)| lists.get(name));
            let lists: Vec<(String, EntityKind)> = names
                .iter()
                .filter_map(|name| Some((name.clone(), *kind(name)?)))
                .collect();
            let is_list = |name: &String| lists.iter().any(|(list, _)| list == name);
            let inputs = plans
                .into_iter()
                .map(|(plan, binds, own_lists)| {
                    let projections = names
                        .iter()
                        .map(|name| {
                            let value = LogicalExpression::Variable(name.clone());
                            let expression = if !binds.contains(name) {
                                LogicalExpression::Literal(Value::Null)
                            } else if is_list(name) && !own_lists.contains_key(name) {
                                LogicalExpression::List(vec![value])
                            } else {
                                value
                            };
                            Projection {
                                expression,
                                alias: Some(name.clone()),
                            }
                        })
                        .chain(path.iter().map(|path| Projection {
                            expression: LogicalExpression::Variable(path.clone()),
                            alias: Some(path.clone()),
                        }))
                        .collect();
                    LogicalOperator::Project(ProjectOp {
                        projections,
                        input: Box::new(plan),
                        pass_through_input: false,
                        group_variables: lists.clone(),
                    })
                })
                .collect();
            let mut plan = LogicalOperator::Union(UnionOp { inputs });
            if set {
                plan = LogicalOperator::Distinct(DistinctOp {
                    input: Box::new(plan),
                    columns: DistinctColumns::All,
                });
            }
            names.extend(path_alias.map(String::from));
            Ok((plan, names))
        })
    }

    /// The path of `segment` repeated `count` times (at least once) from
    /// `first` to `last`, both named, and per repetition the column of each
    /// of its variables (see [`bound_as`]). Each inner variable gets a column
    /// of its own in each repetition; the nodes between two repetitions are
    /// `segment.target` joined with `segment.source`.
    fn unrolled_chain(
        &self,
        segment: &Segment,
        count: u32,
        first: &ast::NodePattern,
        last: &ast::NodePattern,
    ) -> (ast::PathPattern, Vec<Vec<(String, String)>>) {
        let mut source_column = first.variable.clone();
        let mut edges = Vec::new();
        let mut repetitions = Vec::new();
        for repetition in 0..count {
            let mut names = Vec::new();
            if let (Some(name), Some(column)) = (&segment.source.variable, &source_column) {
                names.push((name.clone(), column.clone()));
            }
            for (index, inner) in segment.edges.iter().enumerate() {
                let mut edge = inner.clone();
                let asked = segment.edge_conditions.iter().any(|(of, _)| *of == index);
                if inner.variable.is_some() || asked {
                    let fresh = self.names.next("_rep_");
                    names.extend(inner.variable.clone().map(|name| (name, fresh.clone())));
                    edge.variable = Some(fresh);
                }
                if index + 1 < segment.edges.len() {
                    if let Some(name) = &inner.target.variable {
                        let fresh = self.names.next("_rep_");
                        names.push((name.clone(), fresh.clone()));
                        edge.target.variable = Some(fresh);
                    }
                } else {
                    let target = if repetition + 1 == count {
                        last.clone()
                    } else {
                        let mut joint = joined_node(&segment.target, &segment.source);
                        joint.variable = Some(self.names.next("_rep_"));
                        joint
                    };
                    if let (Some(name), Some(column)) = (&segment.target.variable, &target.variable)
                    {
                        names.push((name.clone(), column.clone()));
                    }
                    source_column.clone_from(&target.variable);
                    edge.target = target;
                }
                edges.push(edge);
            }
            repetitions.push(names);
        }
        let chain = ast::PathPattern {
            source: first.clone(),
            edges,
            span: None,
        };
        (chain, repetitions)
    }

    /// A pattern with a quantifier: one edge without a quantifier of its own
    /// is a variable-length edge, any other path is repeated as a whole.
    #[allow(
        clippy::too_many_arguments,
        reason = "the parts of the quantified pattern and of its translation"
    )]
    fn translate_repeated_pattern(
        &self,
        pattern: &ast::Pattern,
        repetitions: (u32, Option<u32>),
        where_clause: Option<&ast::Expression>,
        anchors: &ast::QuantifiedAnchors,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        match pattern {
            ast::Pattern::Path(path) if is_one_edge(path) => self.translate_quantified_edge(
                path,
                repetitions,
                where_clause,
                anchors,
                input,
                path_alias,
                path_mode,
            ),
            ast::Pattern::Path(path) => self.translate_quantified_path(
                path,
                repetitions,
                where_clause,
                anchors,
                input,
                path_alias,
                path_mode,
            ),
            _ => Err(Error::from(QueryError::unsupported(
                "a quantifier on a union or a lone node pattern, or a second name for a node \
                 beside a parenthesized node pattern, is not supported yet",
            ))),
        }
    }

    /// A quantified path pattern of one edge, `((a)-[e]->(b) WHERE ...){m,n}`
    /// (G050): a variable-length edge of `m` to `n` hops. What the pattern
    /// asks of its nodes and its edge, and its `WHERE`, hold for each step
    /// (ISO/IEC 39075:2024 16.7), not once for the whole path (see
    /// [`Self::step_conditions`]). A condition on the step's edge is the
    /// edge's own `WHERE`, checked on each edge during the search; one on the
    /// step's nodes is checked over each step of the path (see
    /// [`every_step_matches`](crate::query::translators::common::every_step_matches)),
    /// and one with a subquery that names no element of the step, which is the
    /// same for every step, once per path. Outside the pattern the names of its
    /// nodes and its edge are lists, one item per step; the first and the last
    /// node have a name only from the node written beside the pattern.
    #[allow(
        clippy::too_many_arguments,
        reason = "the parts of the quantified pattern and of its translation"
    )]
    fn translate_quantified_edge(
        &self,
        path: &ast::PathPattern,
        (min, max): (u32, Option<u32>),
        where_clause: Option<&ast::Expression>,
        anchors: &ast::QuantifiedAnchors,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        use crate::query::translators::common::every_step_matches;

        let nodes = [&path.source, &path.edges[0].target].map(|node| node.variable.clone());
        let edge_name = path.edges[0].variable.clone();
        let Step {
            mut path,
            variables: step,
            conditions,
        } = self.step_conditions(path, (min, max), where_clause)?;
        let mut on_the_edge = None;
        // What is checked after the search, in the order it is written: whether it
        // names an element of the step, and the condition
        let mut after: Vec<(bool, LogicalExpression)> = Vec::new();
        for condition in conditions {
            // What may raise does not overtake a condition written before it
            if condition.in_the_search
                && !step.a_node_in(&condition.reads)
                && (after.is_empty() || cannot_raise(&condition.checks, EqualAcrossKinds::Raises))
            {
                on_the_edge = Some(match on_the_edge {
                    Some(before) => both(before, condition.written),
                    None => condition.written,
                });
                continue;
            }
            self.pattern_conditions.check(&condition.checks)?;
            let of_the_step = step.any_in(&condition.reads);
            match after.pop() {
                Some((of_a_step, before)) if of_a_step == of_the_step => {
                    after.push((
                        of_the_step,
                        combine_with_and(vec![before, condition.checks])?,
                    ));
                }
                before => {
                    after.extend(before);
                    after.push((of_the_step, condition.checks));
                }
            }
        }

        // The path runs from the first node (the source anchor joined with
        // the step's source) to the last (the step's target joined with the
        // target anchor). The step's own names are lists outside it.
        path.source.variable = None;
        path.edges[0].target.variable = None;
        if let Some(anchor) = &anchors.source {
            path.source = joined_node(anchor, &path.source);
        }
        let edge = &mut path.edges[0];
        if let Some(anchor) = &anchors.target {
            edge.target = joined_node(anchor, &edge.target);
        }
        edge.min_hops = Some(min);
        edge.max_hops = max;
        if on_the_edge.is_some() {
            edge.variable.clone_from(&step.edge);
        }
        edge.where_clause = on_the_edge;
        // The steps are read from the path, which needs a name.
        let by_path = after
            .iter()
            .any(|(of_the_step, _)| *of_the_step || min == 0)
            || nodes.iter().any(Option::is_some);
        let path_alias = path_alias
            .map(String::from)
            .or_else(|| by_path.then(|| self.names.next_unnamed("_step_path_")));
        let mut plan =
            self.translate_path_pattern_with_alias(&path, input, path_alias.as_deref(), path_mode)?;
        let path_alias = path_alias.unwrap_or_default();
        for (of_the_step, condition) in after {
            let condition = if of_the_step {
                let mut read = HashSet::new();
                condition_reads(&condition, &mut read);
                every_step_matches(
                    &path_alias,
                    self.names.next("_step_"),
                    step.clone().only(&read),
                    condition,
                )
            } else if min == 0 {
                // A path of no step has to meet nothing
                LogicalExpression::Binary {
                    left: Box::new(has_no_step(&path_alias)),
                    op: BinaryOp::Or,
                    right: Box::new(condition),
                }
            } else {
                condition
            };
            plan = wrap_filter(plan, condition);
        }
        Ok(with_node_lists(plan, &path_alias, nodes, edge_name))
    }

    /// What `path`, the one edge of a quantified pattern of `min` to `max`
    /// steps, asks of each step, `where_clause` last.
    ///
    /// The labels and the properties of a node are conditions on the end of
    /// the edge, which the search can check. An undirected edge does not say
    /// at which end a step starts, so there they are conditions on the node,
    /// unless both nodes ask for the same labels and nothing more.
    ///
    /// Where a path has a step, the path keeps the labels and the properties
    /// of its first and its last node too, for the lookup. They are all the
    /// nodes of a path of one step, which asks each once.
    fn step_conditions(
        &self,
        path: &ast::PathPattern,
        (min, max): (u32, Option<u32>),
        where_clause: Option<&ast::Expression>,
    ) -> Result<Step> {
        let mut path = path.clone();
        let edge = &mut path.edges[0];
        let edge_as_list = edge.variable.clone().filter(|_| has_a_quantifier(edge));
        let undirected = edge.direction == ast::EdgeDirection::Undirected;
        let (source, target) = (&mut path.source, &mut edge.target);
        let alike =
            source.labels == target.labels && source.label_expression == target.label_expression;
        let by_edge =
            !undirected || (alike && source.properties.is_empty() && target.properties.is_empty());
        let one_node = source.variable.is_some() && source.variable == target.variable;
        let one_step = (min, max) == (1, Some(1));

        let named =
            |variable: &Option<String>| variable.clone().or_else(|| Some(self.anonymous_name()));
        let step = crate::query::translators::common::StepVariables {
            source: named(&source.variable),
            edge: named(&edge.variable),
            target: named(&target.variable),
        };
        let end = |function: &str| ast::Expression::FunctionCall {
            name: function.to_string(),
            args: step
                .edge
                .iter()
                .cloned()
                .map(ast::Expression::Variable)
                .collect(),
            distinct: false,
        };
        let (from, to) = if edge.direction == ast::EdgeDirection::Incoming {
            (end("endNode"), end("startNode"))
        } else {
            (end("startNode"), end("endNode"))
        };
        let condition = |written: ast::Expression| -> Result<StepCondition> {
            let checks = self.translate_expression(&written)?;
            let mut reads = HashSet::new();
            if !condition_reads(&checks, &mut reads) {
                // It may read any of them
                reads.extend(
                    [&step.source, &step.edge, &step.target]
                        .into_iter()
                        .flatten()
                        .cloned(),
                );
            }
            Ok(StepCondition {
                in_the_search: !plan::has_subquery(&checks),
                written,
                checks,
                reads,
            })
        };
        // For the conditions beside the edge's own
        let of_the_part = |written: ast::Expression| -> Result<StepCondition> {
            let mut condition = condition(written)?;
            if let Some(edge) = &edge_as_list {
                let (checks, changed) =
                    group_variables::with_edge_as_list(condition.checks, edge, &self.names);
                if changed {
                    condition.written = self.stand_in(checks.clone());
                }
                condition.checks = checks;
            }
            Ok(condition)
        };

        let mut conditions = Vec::new();
        if one_node {
            conditions.push(condition(equal(from.clone(), to.clone()))?);
        }
        let node_asks = |node: &mut ast::NodePattern,
                         name: &Option<String>,
                         end: &ast::Expression,
                         labels_at: &[&ast::Expression]|
         -> Result<Vec<StepCondition>> {
            let itself = ast::Expression::Variable(name.clone().unwrap_or_default());
            let mut asked = Vec::new();
            let labels_at: &[&ast::Expression] = match (one_step, by_edge) {
                (true, _) => &[],
                (false, true) => labels_at,
                (false, false) => &[&itself],
            };
            for element in labels_at {
                for labels in label_conditions(node, element) {
                    asked.push(condition(labels)?);
                }
            }
            if min == 0 {
                node.labels.clear();
                node.label_expression = None;
            }
            for (key, value) in std::mem::take(&mut node.properties) {
                let value = condition(value)?;
                // Evaluated again on the first or the last node: what gives
                // the same value there and raises nothing
                let looked_up = matches!(
                    value.written,
                    ast::Expression::Literal(_)
                        | ast::Expression::Parameter(_)
                        | ast::Expression::Variable(_)
                        | ast::Expression::PropertyAccess { .. }
                ) && !step.any_in(&value.reads);
                if min > 0 && looked_up {
                    let kept = self.standing_for(value.written.clone(), &value.checks);
                    node.properties.push((key.clone(), kept));
                    if one_step {
                        continue;
                    }
                }
                let element = if by_edge && !step.a_node_in(&value.reads) {
                    end
                } else {
                    &itself
                };
                let mut equals = condition(property_of(element, &key))?;
                equals.reads.extend(value.reads);
                asked.push(StepCondition {
                    in_the_search: value.in_the_search,
                    written: equal(equals.written, value.written),
                    checks: LogicalExpression::Binary {
                        left: Box::new(equals.checks),
                        op: BinaryOp::Eq,
                        right: Box::new(value.checks),
                    },
                    reads: equals.reads,
                });
            }
            if let Some(written) = node.where_clause.take() {
                asked.push(of_the_part(written)?);
            }
            Ok(asked)
        };

        // Where both nodes ask for the same labels, the node a step reaches is
        // the one the next step starts from, and the first has them by itself
        let source_labels_at: &[&ast::Expression] = if alike && (undirected || min > 0) {
            &[]
        } else {
            &[&from]
        };
        let target_labels_at: &[&ast::Expression] = if undirected { &[&to, &from] } else { &[&to] };
        conditions.extend(node_asks(source, &step.source, &from, source_labels_at)?);
        let edge_name = ast::Expression::Variable(step.edge.clone().unwrap_or_default());
        for (key, value) in std::mem::take(&mut edge.properties) {
            conditions.push(condition(equal(property_of(&edge_name, &key), value))?);
        }
        if let Some(written) = edge.where_clause.take() {
            conditions.push(condition(written)?);
        }
        conditions.extend(node_asks(target, &step.target, &to, target_labels_at)?);
        if let Some(written) = where_clause {
            let mut last = of_the_part(written.clone())?;
            // A name that is null here is not one the search knows
            last.in_the_search &= !self.pattern_conditions.is_null(&last.reads);
            last.checks = self.pattern_conditions.with_nulls(last.checks)?;
            conditions.push(last);
        }
        Ok(Step {
            path,
            variables: step,
            conditions,
        })
    }

    /// `plan`, a pattern in parentheses, with its `WHERE` (see
    /// [`PatternConditions::with_nulls`]).
    fn with_pattern_where(
        &self,
        plan: LogicalOperator,
        condition: LogicalExpression,
    ) -> Result<LogicalOperator> {
        // What may raise waits for the whole pattern, which may still drop the row. Any other goes
        // where its names are bound, to an index or a scan, or stays anyway
        let parts = split_conjuncts(self.pattern_conditions.with_nulls(condition)?).into_iter();
        let parts = parts.map(|part| {
            if cannot_raise(&part, self.across_kinds()) || stays_in_place(&part) {
                part
            } else {
                held_in_place(part)
            }
        });
        self.with_condition(plan, combine_with_and(parts.collect())?)
    }

    /// [`Self::with_pattern_where`] for a pattern whose one edge, named `edge`, has `{1}` of its
    /// own: a list in the rows, and in the `WHERE` where only a list can stand, but its one edge
    /// in every other place there. That edge gets a column of its own, which the engine reads faster
    /// than the list.
    fn with_where_on_one_edge(
        &self,
        mut plan: LogicalOperator,
        written: LogicalExpression,
        edge: &str,
    ) -> Result<LogicalOperator> {
        let mut read = HashSet::new();
        if condition_reads(&written, &mut read) && !read.contains(edge) {
            return self.with_pattern_where(plan, written);
        }
        // Asked before the edge gets its column, which no condition moves past beside one on it
        let (first, rest): (Vec<_>, _) = split_conjuncts(written).into_iter().partition(|part| {
            let mut read = HashSet::new();
            let known = condition_reads(part, &mut read);
            known && !read.contains(edge) && cannot_raise(part, self.across_kinds())
        });
        if !first.is_empty() {
            plan = self.with_pattern_where(plan, combine_with_and(first)?)?;
        }
        let column = self.names.next("_rep_");
        let plan = LogicalOperator::Project(ProjectOp {
            projections: vec![Projection {
                expression: LogicalExpression::IndexAccess {
                    base: Box::new(self.list_of_edges(edge)),
                    index: Box::new(LogicalExpression::Literal(Value::Int64(0))),
                },
                alias: Some(column.clone()),
            }],
            input: Box::new(plan),
            pass_through_input: true,
            group_variables: Vec::new(),
        });
        let edge_column = [(
            edge.to_string(),
            LogicalExpression::Variable(column.clone()),
        )];
        let parts = rest.into_iter().map(|part| {
            let (part, _) = group_variables::with_edge_as_list(part, edge, &self.names);
            try_inline_let_bindings(part.clone(), &edge_column)
                .unwrap_or_else(|| bound_as(vec![(edge.to_string(), column.clone())], part))
        });
        self.with_pattern_where(plan, combine_with_and(parts.collect())?)
    }

    /// The edges of `column`, that of an edge with a quantifier of its own.
    fn list_of_edges(&self, column: &str) -> LogicalExpression {
        let path = self.group_list_variables.borrow().get(column).cloned();
        match path.flatten() {
            Some(path) => LogicalExpression::builtin(
                plan::BuiltinFunction::Edges,
                vec![LogicalExpression::Variable(path)],
            ),
            None => LogicalExpression::Variable(column.to_string()),
        }
    }

    fn translate_pattern_with_alias(
        &self,
        pattern: &ast::Pattern,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        match pattern {
            ast::Pattern::Node(node) => {
                let Some(alias) = path_alias else {
                    return self.translate_node_pattern(node, input);
                };
                // A node is a path without edges.
                let mut node = node.clone();
                let name = node
                    .variable
                    .get_or_insert_with(|| self.anonymous_name())
                    .clone();
                let plan = self.translate_node_pattern(&node, input)?;
                Ok(super::common::bind_whole_path(plan, alias, &name, &[]))
            }
            ast::Pattern::Path(path) => {
                self.translate_path_pattern_with_alias(path, input, path_alias, path_mode)
            }
            ast::Pattern::Quantified {
                pattern,
                quantifier,
                subpath_var,
                path_mode: inner_path_mode,
                where_clause,
                anchors,
            } => {
                // G049: Inner path mode overrides the outer path mode if set.
                let effective_mode = inner_path_mode.as_ref().map_or(path_mode, |m| match m {
                    ast::PathMode::Walk => PathMode::Walk,
                    ast::PathMode::Trail => PathMode::Trail,
                    ast::PathMode::Simple => PathMode::Simple,
                    ast::PathMode::Acyclic => PathMode::Acyclic,
                });

                // G048: the pattern's own path variable. An outer one, too, is
                // the same path, copied below.
                let effective_alias = subpath_var.as_deref().or(path_alias);
                let copied_to = path_alias.filter(|_| subpath_var.is_some());

                let plan = match (quantifier, as_written(pattern, anchors)) {
                    (None, Some(written)) => self.translate_as_written(
                        written,
                        where_clause.as_ref(),
                        input,
                        effective_alias,
                        effective_mode,
                    )?,
                    _ => {
                        let mut own = Self::pattern_variables(pattern);
                        own.extend(anchors.variables().chain(subpath_var).cloned());
                        own.extend(path_alias.map(String::from));
                        self.translate_repeated(
                            RepeatedPart {
                                pattern,
                                repetitions: quantifier.unwrap_or((1, Some(1))),
                                where_clause: where_clause.as_ref(),
                                anchors,
                                own,
                            },
                            input,
                            effective_alias,
                            effective_mode,
                        )?
                    }
                };
                Ok(match (copied_to, subpath_var) {
                    (Some(outer), Some(inner)) => LogicalOperator::Project(ProjectOp {
                        projections: vec![
                            // Tells a path a pattern binds from one a LET gives
                            Projection {
                                expression: LogicalExpression::builtin(
                                    plan::BuiltinFunction::Nodes,
                                    vec![LogicalExpression::Variable(inner.clone())],
                                ),
                                alias: Some(format!("_path_nodes_{outer}")),
                            },
                            Projection {
                                expression: LogicalExpression::Variable(inner.clone()),
                                alias: Some(outer.to_string()),
                            },
                        ],
                        input: Box::new(plan),
                        pass_through_input: true,
                        group_variables: Vec::new(),
                    }),
                    _ => plan,
                })
            }
            ast::Pattern::Union(sides) => {
                self.translate_pattern_union(sides, true, input, path_alias, path_mode)
            }
            ast::Pattern::MultisetUnion(sides) => {
                self.translate_pattern_union(sides, false, input, path_alias, path_mode)
            }
        }
    }

    /// The rows of `written`, a parenthesized pattern that is there once.
    fn translate_as_written(
        &self,
        mut written: AsWritten,
        where_clause: Option<&ast::Expression>,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        let mut where_clause = where_clause.cloned();
        if let (Some(condition), ast::Pattern::Path(path)) = (&where_clause, &mut written.pattern) {
            if is_one_edge(path) {
                let edge = &mut path.edges[0];
                if let Some(name) = &edge.variable {
                    let translated = self.translate_expression(condition)?;
                    // In SQL/PGQ `nodes(r)` of a repeated edge is known only after its pattern
                    if !(self.group_variables_as_paths && has_a_quantifier(edge)) {
                        where_clause = Some(self.standing_for(condition.clone(), &translated));
                    }
                    let (condition, as_list) =
                        group_variables::with_edge_as_list(translated, name, &self.names);
                    let mut read = HashSet::new();
                    // One that reads only the edge is the edge's, unless it may raise on a row that
                    // a node after the parentheses drops: it drops its rows before the far node's
                    // own `WHERE`, which may raise, also where it is null
                    if !(as_list && has_a_quantifier(edge))
                        && condition_reads(&condition, &mut read)
                        && read.iter().eq([name])
                        && (written.after.is_none()
                            || cannot_raise(&condition, self.across_kinds()))
                    {
                        let own = edge.where_clause.take().into_iter();
                        edge.where_clause = own.chain(where_clause.take()).reduce(both);
                    }
                }
            } else if path.edges.len() > 1 {
                // The own `WHERE` of an element may raise too, and comes after this one
                let mut own = Vec::from_iter(path.source.where_clause.take());
                for edge in &mut path.edges {
                    let of_one = !may_have_no_or_more_edges(edge);
                    own.extend(edge.where_clause.take_if(|_| of_one));
                    own.extend(edge.target.where_clause.take());
                }
                where_clause = where_clause.into_iter().chain(own).reduce(both);
            }
        }
        let input = match &written.before {
            Some((node, first)) => Some(self.node_before(node, first, input)?),
            None => input,
        };
        let mut plan =
            self.translate_pattern_with_alias(&written.pattern, input, path_alias, path_mode)?;
        if let Some((node, last)) = &written.after {
            if let Some(name) = &node.variable {
                plan = Self::also_named(plan, last, name);
            }
            plan = self.translate_node_pattern(node, Some(plan))?;
        }
        if let Some(condition) = &where_clause {
            let condition = self.translate_expression(condition)?;
            plan = match repeated_once(&written.pattern) {
                Some(edge) => self.with_where_on_one_edge(plan, condition, edge)?,
                None => self.with_pattern_where(plan, condition)?,
            };
        }
        Ok(plan)
    }

    /// The rows of `part`, a parenthesized pattern with a quantifier, whose
    /// names are lists outside it, one item per repetition (group variables,
    /// ISO/IEC 39075:2024 16.7).
    fn translate_repeated(
        &self,
        part: RepeatedPart<'_>,
        input: Option<LogicalOperator>,
        path_alias: Option<&str>,
        path_mode: PathMode,
    ) -> Result<LogicalOperator> {
        let RepeatedPart {
            pattern,
            repetitions,
            where_clause,
            anchors,
            own,
        } = part;
        Self::check_one_kind_per_name(std::slice::from_ref(pattern))?;
        if let ast::Pattern::Path(path) = pattern {
            // Nor does one edge of a repetition join with a list of edges there
            let lists = Self::list_variables(pattern);
            let both = path
                .edges
                .iter()
                .filter(|edge| !has_a_quantifier(edge))
                .filter_map(|edge| edge.variable.as_deref())
                .find(|name| lists.contains_key(*name));
            if let Some(name) = both {
                return Err(group_variables::named_elsewhere(name, EntityKind::Edge));
            }
        }
        // Its conditions hold for each repetition: they read its own names and
        // those of the rows before it, which may have any name where their
        // names are not known.
        let bound = match &input {
            Some(plan) => plan.bound_variables(self.call_scope.borrow().as_ref()),
            None => Some(HashSet::new()),
        };
        let known = |name: &str| {
            own.contains(name)
                || bound.as_ref().is_none_or(|bound| bound.contains(name))
                || self.row_names.hold(name)
        };
        let groups = Self::element_variables(pattern);
        self.makes_lists
            .set(self.makes_lists.get() || !groups.is_empty());
        let one_edge = matches!(pattern, ast::Pattern::Path(path) if is_one_edge(path));
        let before = |name: &str| {
            bound.as_ref().is_some_and(|bound| bound.contains(name))
                || self.optional_rows.borrow().contains(name)
        };
        // A list joins with nothing (16.4, Syntax Rule 3), but for the edges of
        // a single repeated edge, which are compared with those bound before.
        if let Some((name, kind)) = groups.iter().find(|(name, kind)| {
            anchors.variables().any(|anchor| anchor == name)
                || (before(name) && !(one_edge && *kind == EntityKind::Edge))
        }) {
            return Err(group_variables::named_elsewhere(name, *kind));
        }

        // The nodes beside it are not repeated: a condition of one that names a
        // later element waits for it.
        let mut anchors = anchors.clone();
        let mut later = Vec::new();
        for node in [&mut anchors.source, &mut anchors.target]
            .into_iter()
            .flatten()
        {
            later.extend(self.take_later_conditions(node, bound.as_ref(), &groups)?);
        }
        // A pattern that is there once is a plain one. One with names is so only
        // where nothing else repeats it (a union, a lone node): the lists of one
        // on top of it keep a search from the end that a row has already.
        let once = (repetitions == (1, Some(1))
            && bound.is_some()
            && (groups.is_empty() || !matches!(pattern, ast::Pattern::Path(_))))
        .then(|| as_written(pattern, &anchors))
        .flatten();
        let elements = if once.is_some() {
            own.clone()
        } else {
            HashSet::new()
        };
        let is_once = once.is_some();
        let mut plan = self.pattern_conditions.side(
            "a parenthesized path pattern",
            elements,
            known,
            &HashSet::new(),
            || match once {
                Some(written) => {
                    self.translate_as_written(written, where_clause, input, path_alias, path_mode)
                }
                None => self.translate_repeated_pattern(
                    pattern,
                    repetitions,
                    where_clause,
                    &anchors,
                    input,
                    path_alias,
                    path_mode,
                ),
            },
        )?;
        if is_once {
            plan = self.with_lists_of_one(plan, pattern, groups);
        }
        later
            .into_iter()
            .try_fold(plan, |plan, condition| self.with_condition(plan, condition))
    }

    /// The rows of `pattern`, repeated once, where each of `groups` is the list
    /// of the one element it names. One that is a list already stays that list.
    fn with_lists_of_one(
        &self,
        plan: LogicalOperator,
        pattern: &ast::Pattern,
        groups: Vec<(String, EntityKind)>,
    ) -> LogicalOperator {
        let lists = Self::list_variables(pattern);
        // The other side of a union binds what this one does not
        let may_be_null = !matches!(pattern, ast::Pattern::Node(_));
        let projections: Vec<_> = groups
            .iter()
            .filter(|(name, _)| !lists.contains_key(name))
            .map(|(name, _)| {
                let one = vec![LogicalExpression::Variable(name.clone())];
                Projection {
                    expression: if may_be_null {
                        self.list_of_present(one)
                    } else {
                        LogicalExpression::List(one)
                    },
                    alias: Some(name.clone()),
                }
            })
            .collect();
        if projections.is_empty() {
            return plan;
        }
        LogicalOperator::Project(ProjectOp {
            projections,
            input: Box::new(plan),
            pass_through_input: true,
            group_variables: groups,
        })
    }

    /// The list of those of `elements` that are there: `[v IN [...] WHERE v IS
    /// NOT NULL]`.
    fn list_of_present(&self, elements: Vec<LogicalExpression>) -> LogicalExpression {
        let name = self.names.next("_element_");
        let element = Box::new(LogicalExpression::Variable(name.clone()));
        LogicalExpression::ListComprehension {
            variable: name,
            list_expr: Box::new(LogicalExpression::List(elements)),
            filter_expr: Some(Box::new(LogicalExpression::Unary {
                op: UnaryOp::IsNotNull,
                operand: element.clone(),
            })),
            map_expr: element,
        }
    }

    /// The rows of `node`, written before a parenthesized pattern whose first
    /// node has another name, `first`: both names hold that node.
    fn node_before(
        &self,
        node: &ast::NodePattern,
        first: &str,
        input: Option<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let Some(name) = &node.variable else {
            return self.translate_node_pattern(node, input);
        };
        // The row has the node by its second name already: look at that one
        let input = match input {
            Some(rows)
                if rows
                    .bound_variables(self.call_scope.borrow().as_ref())
                    .is_some_and(|bound| bound.contains(first) && !bound.contains(name)) =>
            {
                return self
                    .translate_node_pattern(node, Some(Self::also_named(rows, first, name)));
            }
            input => input,
        };
        Ok(Self::also_named(
            self.translate_node_pattern(node, input)?,
            name,
            first,
        ))
    }

    /// `plan` with `name` for the node `held` holds too: a walk of no edges from
    /// it. A walk is compared with a node `name` holds already, in `plan` or in
    /// rows around it that are not known here; a new column would hide that node.
    fn also_named(plan: LogicalOperator, held: &str, name: &str) -> LogicalOperator {
        LogicalOperator::Expand(ExpandOp {
            from_variable: held.to_string(),
            to_variable: name.to_string(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: Vec::new(),
            min_hops: 0,
            max_hops: Some(0),
            input: Box::new(plan),
            path_alias: None,
            path_mode: PathMode::Walk,
            quantified: true,
        })
    }

    /// Takes the conditions of `node`, which stands beside a repeated pattern,
    /// that hold a subquery naming an element the MATCH binds elsewhere:
    /// neither `node` nor one of the names `bound` before it.
    ///
    /// # Errors
    ///
    /// Returns an error when one reads a name of `groups`, the lists of the
    /// pattern, which are there once the whole pattern is.
    fn take_later_conditions(
        &self,
        node: &mut ast::NodePattern,
        bound: Option<&HashSet<String>>,
        groups: &[(String, EntityKind)],
    ) -> Result<Vec<LogicalExpression>> {
        let own = node.variable.clone();
        let later = |condition: &LogicalExpression| {
            let mut names = HashSet::new();
            condition_reads(condition, &mut names);
            if let Some((name, kind)) = groups.iter().find(|(name, _)| names.contains(name)) {
                let in_sql = self.group_variables_as_paths;
                return Err(group_variables::is_a_list(name, *kind, in_sql));
            }
            let at_hand = |name: &str| {
                own.as_deref() == Some(name) || bound.is_none_or(|bound| bound.contains(name))
            };
            Ok(plan::has_subquery(condition)
                && self.pattern_conditions.not_bound(&names, at_hand).is_some())
        };
        let mut taken = Vec::new();
        for (key, value) in std::mem::take(&mut node.properties) {
            let translated = self.translate_expression(&value)?;
            let value = self.standing_for(value, &translated);
            if later(&translated)? {
                let name = node
                    .variable
                    .get_or_insert_with(|| self.anonymous_name())
                    .clone();
                taken.push(self.build_property_predicate(&name, &[(key, value)])?);
            } else {
                node.properties.push((key, value));
            }
        }
        if let Some(written) = node.where_clause.take() {
            let condition = self.translate_expression(&written)?;
            if later(&condition)? {
                taken.push(condition);
            } else {
                node.where_clause = Some(self.standing_for(written, &condition));
            }
        }
        Ok(taken)
    }

    /// What to write in a pattern for `written`, which is `translated`: with a
    /// subquery a parameter that stands for the translation, since a subquery
    /// may hold such a pattern again, and to translate each twice doubles the
    /// work per level. The statement does not spell its name.
    fn standing_for(
        &self,
        written: ast::Expression,
        translated: &LogicalExpression,
    ) -> ast::Expression {
        if !plan::has_subquery(translated) {
            return written;
        }
        self.stand_in(translated.clone())
    }

    /// The parameter that stands for `translated` in a pattern.
    fn stand_in(&self, translated: LogicalExpression) -> ast::Expression {
        ast::Expression::Parameter(self.names.stand_in(translated))
    }

    /// Translates a data-modifying statement of one clause (a lone `INSERT`
    /// or `DELETE`) on the rows of `input`: `Empty` for a statement of its
    /// own, the rows the statement before a `NEXT` passes on. It has no
    /// `RETURN` or `FINISH`, so it has no result (an omitted result, ISO/IEC
    /// 39075:2024 13.1; see `no_result`): it returned the last node an INSERT
    /// created.
    fn translate_data_modification(
        &self,
        dm: &ast::DataModificationStatement,
        input: LogicalOperator,
    ) -> Result<LogicalPlan> {
        let plan = add_write_clause(input, &self.names, &self.call_scope, |input| match dm {
            ast::DataModificationStatement::Insert(insert) => {
                self.translate_insert(&insert.patterns, input)
            }
            ast::DataModificationStatement::Delete(delete) => self.translate_delete(delete, input),
            ast::DataModificationStatement::Set(set) => self.translate_set(set, input),
        })?;
        Ok(LogicalPlan::new(no_result(plan)))
    }

    /// Translates a lone DELETE on the rows of `input`. Its targets read the
    /// variables those rows bind: one that starts its statement (`Empty`)
    /// has none, so the binder refuses `DELETE w` (it scanned the graph for
    /// `w` and deleted every node).
    fn translate_delete(
        &self,
        delete: &ast::DeleteStatement,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        if delete.targets.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "DELETE requires at least one target",
            )));
        }
        self.translate_delete_targets(&delete.targets, delete.detach, input)
    }

    /// Translates a list of delete targets into one delete operator. The
    /// targets that are expressions (GD04) are projected below it into
    /// synthetic variables, so each is evaluated before anything is deleted.
    fn translate_delete_targets(
        &self,
        targets: &[ast::DeleteTarget],
        detach: bool,
        mut plan: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let mut variables = Vec::with_capacity(targets.len());
        let mut projections = Vec::new();
        for (i, target) in targets.iter().enumerate() {
            match target {
                ast::DeleteTarget::Variable(name) => variables.push(name.clone()),
                ast::DeleteTarget::Expression(expr) => {
                    let synthetic_var = format!("__delete_expr_{i}");
                    projections.push(Projection {
                        expression: self.translate_expression(expr)?,
                        alias: Some(synthetic_var.clone()),
                    });
                    variables.push(synthetic_var);
                }
            }
        }
        if !projections.is_empty() {
            plan = LogicalOperator::Project(ProjectOp {
                projections,
                input: Box::new(plan),
                pass_through_input: true,
                group_variables: Vec::new(),
            });
        }
        Ok(LogicalOperator::Delete(DeleteOp {
            variables,
            detach,
            input: Box::new(plan),
        }))
    }

    /// Translates a lone SET on the rows of `input`, whose variables its
    /// assignments read (the parser makes none; a SET is a clause of a
    /// query).
    fn translate_set(
        &self,
        set: &ast::SetStatement,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        if set.assignments.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "SET requires at least one assignment",
            )));
        }

        // Group assignments by variable
        let first_assignment = &set.assignments[0];
        let var = &first_assignment.variable;

        // Build property assignments for this variable
        let properties: Vec<(String, LogicalExpression)> = set
            .assignments
            .iter()
            .filter(|a| &a.variable == var)
            .map(|a| Ok((a.property.clone(), self.translate_expression(&a.value)?)))
            .collect::<Result<_>>()?;

        Ok(LogicalOperator::SetProperty(SetPropertyOp {
            variable: var.clone(),
            properties,
            replace: false,
            input: Box::new(input),
        }))
    }

    /// Translates the patterns of an INSERT on the rows of `input`: `Empty`
    /// when the INSERT starts its statement.
    fn translate_insert(
        &self,
        patterns: &[ast::Pattern],
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        if matches!(input, LogicalOperator::Empty) {
            self.insert_chain(patterns)
        } else {
            self.translate_create_patterns(patterns, input)
        }
    }

    /// Builds the [`CreateOp`] of an INSERT that starts a statement (no input
    /// rows): a standalone INSERT, or the first INSERT clause of a query such
    /// as `INSERT (a) INSERT (b) RETURN a, b`.
    fn insert_chain(&self, patterns: &[ast::Pattern]) -> Result<LogicalOperator> {
        if patterns.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Empty INSERT statement",
            )));
        }

        let mut elements = Vec::new();
        // With no input rows, a variable is bound only if this INSERT created
        // it earlier: `INSERT (a:A), (a)-[:T]->(b)` creates `a` once and `b`.
        let mut bound: HashSet<String> = HashSet::new();

        for pattern in patterns {
            match pattern {
                ast::Pattern::Node(node) => {
                    let (variable, is_new) =
                        pattern::insert_endpoint(node, &mut bound, true, &self.names)?;
                    if is_new {
                        elements.push(self.created_node(&variable, node)?);
                    }
                }
                ast::Pattern::Path(path) => {
                    let (source_var, is_new) =
                        pattern::insert_endpoint(&path.source, &mut bound, true, &self.names)?;
                    if is_new {
                        elements.push(self.created_node(&source_var, &path.source)?);
                    }

                    let mut current_src = source_var;
                    for edge in &path.edges {
                        let (target_var, is_new) =
                            pattern::insert_endpoint(&edge.target, &mut bound, true, &self.names)?;
                        if is_new {
                            elements.push(self.created_node(&target_var, &edge.target)?);
                        }

                        let (from, to) = match edge.direction {
                            ast::EdgeDirection::Incoming => (target_var.clone(), current_src),
                            _ => (current_src, target_var.clone()),
                        };
                        elements.push(self.created_edge(edge, from, to)?);
                        current_src = target_var;
                    }
                }
                ast::Pattern::Quantified { .. }
                | ast::Pattern::Union(_)
                | ast::Pattern::MultisetUnion(_) => {
                    return Err(Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        "INSERT does not support quantified or union patterns",
                    )));
                }
            }
        }

        if elements.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "INSERT must create at least one node",
            )));
        }
        Ok(LogicalOperator::Create(CreateOp {
            elements,
            input: None,
            claim: None,
        }))
    }

    /// Translates a subquery to a logical operator (without Return).
    ///
    /// The WHERE clause belongs to the last MATCH: after an OPTIONAL MATCH it
    /// keeps every row before it, as in the statement (see
    /// [`Self::apply_statement_where`]).
    ///
    /// When a WHERE after any other MATCH references variables that the
    /// patterns of the body do not define, a `ParameterScan` join is added so
    /// the filter planner can set up correlated execution via `ApplyOperator`.
    fn translate_subquery_to_operator(
        &self,
        query: &ast::QueryStatement,
    ) -> Result<LogicalOperator> {
        self.pattern_conditions.in_body(|| {
            self.row_names
                .in_subquery(|| self.translate_subquery_body(query))
        })
    }

    fn translate_subquery_body(&self, query: &ast::QueryStatement) -> Result<LogicalOperator> {
        // Collect variables defined by inner MATCH patterns
        let mut inner_defined = std::collections::HashSet::new();
        let mut plan = self.within_bare_call(false, || {
            let mut plan = LogicalOperator::Empty;
            for match_clause in &query.match_clauses {
                Self::collect_pattern_variables(&match_clause.patterns, &mut inner_defined);
                self.next_clause_reads(&plan, Some(match_clause));
                plan = self.translate_match_clause(match_clause, plan)?;
                // The next clause, and the statement around the subquery, may walk
                // the plan.
                crate::query::limits::check_partial_plan_depth(&mut plan)?;
            }
            Ok::<_, Error>(plan)
        })?;

        if let Some(where_clause) = &query.where_clause {
            self.next_clause_reads(&plan, None);
            if query.match_clauses.last().is_some_and(|last| last.optional) {
                return self.apply_statement_where(plan, where_clause, true);
            }

            // Detect outer variable references in WHERE
            let mut referenced = std::collections::HashSet::new();
            Self::collect_ast_expression_variables(&where_clause.expression, &mut referenced);
            let outer_refs: Vec<String> = referenced.difference(&inner_defined).cloned().collect();

            // If there are outer references, add ParameterScan for correlation
            if !outer_refs.is_empty() {
                plan = LogicalOperator::Join(JoinOp {
                    left: Box::new(LogicalOperator::ParameterScan(ParameterScanOp {
                        columns: outer_refs,
                    })),
                    right: Box::new(plan),
                    join_type: JoinType::Cross,
                    conditions: vec![],
                });
            }

            let predicate = self.translate_expression(&where_clause.expression)?;
            plan = wrap_filter(plan, predicate);
        }

        Ok(plan)
    }

    /// If the RETURN clause is a single `count()` aggregate of at most one
    /// argument that always gives one row, returns that argument (`None` for
    /// `count(*)`) and whether it is counted DISTINCT.
    fn count_aggregate_return(ret: &ast::ReturnClause) -> Option<(Option<&ast::Expression>, bool)> {
        let [item] = ret.items.as_slice() else {
            return None;
        };
        // A GROUP BY counts each group, and a SKIP or a LIMIT may leave no row.
        let keeps_the_row = matches!(
            ret.skip,
            None | Some(ast::Expression::Literal(ast::Literal::Integer(0)))
        ) && matches!(
            ret.limit,
            None | Some(ast::Expression::Literal(ast::Literal::Integer(1..)))
        );
        if !ret.group_by.is_empty() || !keeps_the_row {
            return None;
        }
        match &item.expression {
            ast::Expression::FunctionCall {
                name,
                args,
                distinct,
            } if AggregateFunction::from_name(name) == Some(AggregateFunction::Count)
                && args.len() <= 1 =>
            {
                Some((args.first(), *distinct))
            }
            _ => None,
        }
    }

    /// Collects variable names defined by match patterns (nodes, edges and paths).
    fn collect_pattern_variables(
        patterns: &[ast::AliasedPattern],
        vars: &mut std::collections::HashSet<String>,
    ) {
        for aliased in patterns {
            vars.extend(pattern::path_names(aliased));
            Self::collect_pattern_vars_inner(&aliased.pattern, vars);
        }
    }

    /// Recursively collects variables from a single Pattern enum.
    fn collect_pattern_vars_inner(
        pattern: &ast::Pattern,
        vars: &mut std::collections::HashSet<String>,
    ) {
        match pattern {
            ast::Pattern::Node(node) => {
                if let Some(v) = &node.variable {
                    vars.insert(v.clone());
                }
            }
            ast::Pattern::Path(path) => {
                if let Some(v) = &path.source.variable {
                    vars.insert(v.clone());
                }
                for edge in &path.edges {
                    if let Some(v) = &edge.variable {
                        vars.insert(v.clone());
                    }
                    if let Some(v) = &edge.target.variable {
                        vars.insert(v.clone());
                    }
                }
            }
            ast::Pattern::Quantified {
                pattern: inner,
                anchors,
                ..
            } => {
                vars.extend(anchors.variables().cloned());
                Self::collect_pattern_vars_inner(inner, vars);
            }
            ast::Pattern::Union(patterns) | ast::Pattern::MultisetUnion(patterns) => {
                for p in patterns {
                    Self::collect_pattern_vars_inner(p, vars);
                }
            }
        }
    }

    /// Collects all variable names referenced in an AST expression (for property access).
    fn collect_ast_expression_variables(
        expr: &ast::Expression,
        vars: &mut std::collections::HashSet<String>,
    ) {
        match expr {
            ast::Expression::PropertyAccess { variable, .. } => {
                vars.insert(variable.clone());
            }
            ast::Expression::Variable(name) => {
                vars.insert(name.clone());
            }
            ast::Expression::Binary { left, right, .. } => {
                Self::collect_ast_expression_variables(left, vars);
                Self::collect_ast_expression_variables(right, vars);
            }
            ast::Expression::Unary { operand, .. } => {
                Self::collect_ast_expression_variables(operand, vars);
            }
            ast::Expression::FunctionCall { args, .. } => {
                for arg in args {
                    Self::collect_ast_expression_variables(arg, vars);
                }
            }
            _ => {}
        }
    }
}

/// The selection and path mode of a selective path pattern (see
/// `GqlTranslator::translate_path_search`).
#[derive(Debug, Clone, Copy)]
struct PathSearch {
    /// Which paths of each pair of endpoints the search keeps.
    selection: plan::PathSelection,
    /// The paths the search follows.
    path_mode: PathMode,
}

/// The conditions of the last node of a path search, by where they run (see
/// `GqlTranslator::split_end_conditions`).
struct EndConditions {
    /// The node pattern with its labels alone.
    node: ast::NodePattern,
    /// Those of the node, wherever it is bound.
    before: Vec<LogicalExpression>,
    /// Those of an edge or a node inside the path, with its name, in the order
    /// they are written.
    moved: Vec<(String, LogicalExpression)>,
    /// Those of the ends that run after the search.
    after: Vec<LogicalExpression>,
}

/// An edge pattern of a path search, as its search reads it (see
/// `GqlTranslator::path_search_edge`).
struct PathSearchEdge {
    direction: ExpandDirection,
    min_hops: u32,
    max_hops: Option<u32>,
    quantified: bool,
    /// The variable that binds the edges of each path, unless one bound
    /// before has it.
    edge_variable: Option<String>,
    condition: Option<ShortestPathCondition>,
}

use aggregate::contains_aggregate;

/// The rows of `plan`, those of a WITH, with only its `columns` where they hold more.
fn with_its_columns(plan: LogicalOperator, columns: Option<Vec<String>>) -> LogicalOperator {
    match columns {
        Some(columns) => super::common::project_columns(plan, columns),
        None => plan,
    }
}

/// The one edge of a repeated pattern (see
/// `GqlTranslator::translate_quantified_edge`), and what it asks of each step.
struct Step {
    /// The path, without what the steps are asked.
    path: ast::PathPattern,
    /// The names the conditions have for the step's elements.
    variables: super::common::StepVariables,
    /// What each step has to meet, in the order it is written.
    conditions: Vec<StepCondition>,
}

/// A condition on a step, as written and as translated: once, since a subquery
/// in it may hold such a pattern again.
struct StepCondition {
    written: ast::Expression,
    checks: LogicalExpression,
    /// The names it reads, or its subqueries name.
    reads: HashSet<String>,
    /// Whether the search can check it.
    in_the_search: bool,
}

/// The repeated part of a quantified path pattern of more than one edge,
/// with the conditions that name its variables taken out of its elements:
/// each repetition checks them on its own variables (see
/// `GqlTranslator::translate_quantified_path`).
struct Segment {
    source: ast::NodePattern,
    edges: Vec<ast::EdgePattern>,
    target: ast::NodePattern,
    /// The element `WHERE` clauses, taken out.
    element_conditions: Vec<ast::Expression>,
    /// Those of the edges with a quantifier of their own and of the questioned ones, which hold
    /// for each edge there is, each with the place of its edge.
    edge_conditions: Vec<(usize, ast::Expression)>,
}

impl Segment {
    fn of(path: &ast::PathPattern) -> Self {
        let mut element_conditions = Vec::new();
        let mut edge_conditions = Vec::new();
        let mut source = path.source.clone();
        element_conditions.extend(source.where_clause.take());
        let mut edges = path.edges.clone();
        for (index, edge) in edges.iter_mut().enumerate() {
            let own = edge.where_clause.take();
            if may_have_no_or_more_edges(edge) {
                edge_conditions.extend(own.map(|condition| (index, condition)));
            } else {
                element_conditions.extend(own);
            }
            element_conditions.extend(edge.target.where_clause.take());
        }
        let target = edges
            .last()
            .map_or_else(|| source.clone(), |edge| edge.target.clone());
        Self {
            source,
            edges,
            target,
            element_conditions,
            edge_conditions,
        }
    }

    /// The names of the edges that are lists in one repetition.
    fn lists(&self) -> impl Iterator<Item = &str> {
        self.edges
            .iter()
            .filter(|edge| has_a_quantifier(edge))
            .filter_map(|edge| edge.variable.as_deref())
    }

    /// The pattern's `WHERE` and the conditions of the nodes and of the single edges.
    fn conditions<'a>(
        &'a self,
        where_clause: Option<&'a ast::Expression>,
    ) -> Vec<&'a ast::Expression> {
        where_clause
            .into_iter()
            .chain(&self.element_conditions)
            .collect()
    }

    /// The edge named `name` that is a list or may be null in one repetition: one
    /// with a quantifier of its own, or a questioned one (`->?`).
    fn quantified(&self, name: &str) -> Option<&ast::EdgePattern> {
        self.edges
            .iter()
            .find(|edge| edge.variable.as_deref() == Some(name) && may_have_no_or_more_edges(edge))
    }

    /// Of a repetition with the columns `names`: that every place of a name holds one
    /// element, or one list of edges where the edge has a quantifier of its own.
    fn one_element_per_name(&self, names: &[(String, String)]) -> Option<LogicalExpression> {
        let is_list = |name: &str| self.quantified(name).is_some_and(|edge| !edge.questioned);
        let same = names
            .iter()
            .enumerate()
            .filter_map(|(place, (name, column))| {
                let (_, first) = names[..place].iter().find(|(other, _)| other == name)?;
                (first != column).then(|| LogicalExpression::Binary {
                    left: Box::new(LogicalExpression::Variable(column.clone())),
                    op: if is_list(name) {
                        BinaryOp::Eq
                    } else {
                        BinaryOp::SameElement
                    },
                    right: Box::new(LogicalExpression::Variable(first.clone())),
                })
            });
        LogicalExpression::conjunction(same)
    }

    /// The elements the segment names, in pattern order, each once.
    fn variables(&self) -> Vec<(String, EntityKind)> {
        GqlTranslator::element_variables(&ast::Pattern::Path(ast::PathPattern {
            source: self.source.clone(),
            edges: self.edges.clone(),
            span: None,
        }))
    }
}

/// A parenthesized pattern with a quantifier (see
/// `GqlTranslator::translate_repeated`).
struct RepeatedPart<'a> {
    pattern: &'a ast::Pattern,
    repetitions: (u32, Option<u32>),
    where_clause: Option<&'a ast::Expression>,
    anchors: &'a ast::QuantifiedAnchors,
    /// The names of the pattern, of the nodes beside it and of its path.
    own: HashSet<String>,
}

/// Whether `edge` has a quantifier of its own, `{1}` included, which makes it a list.
fn has_a_quantifier(edge: &ast::EdgePattern) -> bool {
    edge.min_hops.is_some() || edge.max_hops.is_some()
}

/// Whether `edge` has a quantifier of its own or is a questioned one (`->?`).
fn may_have_no_or_more_edges(edge: &ast::EdgePattern) -> bool {
    edge.questioned || has_a_quantifier(edge)
}

/// The name of the one edge of `pattern`, when it has `{1}` of its own.
fn repeated_once(pattern: &ast::Pattern) -> Option<&str> {
    match pattern {
        ast::Pattern::Path(path) if is_one_edge(path) && has_a_quantifier(&path.edges[0]) => {
            path.edges[0].variable.as_deref()
        }
        _ => None,
    }
}

/// Whether `path` is exactly one edge.
fn is_one_edge(path: &ast::PathPattern) -> bool {
    matches!(path.edges.as_slice(), [edge] if pattern::edge_hop_bounds(edge) == (1, Some(1)))
}

/// `node`, anonymous.
fn without_name(node: &ast::NodePattern) -> ast::NodePattern {
    ast::NodePattern {
        variable: None,
        ..node.clone()
    }
}

/// The rows of `plan`, which walks the steps of `path`, with the lists of the
/// nodes the steps start from and lead to under their names (`nodes`): all but
/// the last node of the path, and all but the first. A name of both is the
/// first list, which is the second then. `edge` is the name of the step's edge,
/// whose list the rows have.
fn with_node_lists(
    plan: LogicalOperator,
    path: &str,
    nodes: [Option<String>; 2],
    edge: Option<String>,
) -> LogicalOperator {
    let of_path = |function: plan::BuiltinFunction| {
        let path = LogicalExpression::Variable(path.to_string());
        LogicalExpression::builtin(function, vec![path])
    };
    let slice = |start: Option<LogicalExpression>, end: Option<LogicalExpression>| {
        LogicalExpression::SliceAccess {
            base: Box::new(of_path(plan::BuiltinFunction::Nodes)),
            start: start.map(Box::new),
            end: end.map(Box::new),
        }
    };
    let [source, target] = nodes;
    let target = target.filter(|target| source.as_ref() != Some(target));
    if source.is_none() && target.is_none() {
        return plan;
    }
    let steps = LogicalExpression::builtin(
        plan::BuiltinFunction::Size,
        vec![of_path(plan::BuiltinFunction::Edges)],
    );
    let one = LogicalExpression::Literal(Value::Int64(1));
    let lists = [
        source.map(|name| (name, slice(None, Some(steps)))),
        target.map(|name| (name, slice(Some(one), None))),
    ];
    let (names, projections): (Vec<_>, Vec<_>) = lists
        .into_iter()
        .flatten()
        .map(|(name, list)| {
            let projection = Projection {
                expression: list,
                alias: Some(name.clone()),
            };
            ((name, EntityKind::Node), projection)
        })
        .unzip();
    LogicalOperator::Project(ProjectOp {
        projections,
        input: Box::new(plan),
        pass_through_input: true,
        group_variables: names
            .into_iter()
            .chain(edge.map(|edge| (edge, EntityKind::Edge)))
            .collect(),
    })
}

/// The pattern that a parenthesized one that is there once stands for (see
/// [`as_written`]). A node written beside it with a name of its own, for a
/// first or a last node that has another, stands apart, with that other name:
/// a node pattern holds one.
struct AsWritten {
    pattern: ast::Pattern,
    before: Option<(ast::NodePattern, String)>,
    after: Option<(ast::NodePattern, String)>,
}

/// The pattern that a parenthesized one that is there once stands for, with the
/// nodes written beside it joined with its first and last node (ISO/IEC
/// 39075:2024 16.7, Syntax Rule 22). `None` for a union with a node beside it.
fn as_written(pattern: &ast::Pattern, anchors: &ast::QuantifiedAnchors) -> Option<AsWritten> {
    let mut pattern = pattern.clone();
    let join = |anchor: &Option<ast::NodePattern>, node: &mut ast::NodePattern| {
        let anchor = anchor.as_ref()?;
        match (&anchor.variable, &node.variable) {
            (Some(outer), Some(inner)) if outer != inner => Some((anchor.clone(), inner.clone())),
            _ => {
                *node = joined_node(anchor, node);
                None
            }
        }
    };
    let (before, after) = match &mut pattern {
        ast::Pattern::Node(node) => (join(&anchors.source, node), join(&anchors.target, node)),
        ast::Pattern::Path(path) => (
            join(&anchors.source, &mut path.source),
            path.edges
                .last_mut()
                .and_then(|edge| join(&anchors.target, &mut edge.target)),
        ),
        _ if anchors.source.is_none() && anchors.target.is_none() => (None, None),
        _ => return None,
    };
    Some(AsWritten {
        pattern,
        before,
        after,
    })
}

/// The `AND` of two conditions, `first` checked first.
fn both(first: ast::Expression, second: ast::Expression) -> ast::Expression {
    ast::Expression::Binary {
        left: Box::new(first),
        op: ast::BinaryOp::And,
        right: Box::new(second),
    }
}

/// Whether `path` has no edge.
fn has_no_step(path: &str) -> LogicalExpression {
    let edges = LogicalExpression::builtin(
        plan::BuiltinFunction::Edges,
        vec![LogicalExpression::Variable(path.to_string())],
    );
    LogicalExpression::Binary {
        left: Box::new(LogicalExpression::builtin(
            plan::BuiltinFunction::Size,
            vec![edges],
        )),
        op: BinaryOp::Eq,
        right: Box::new(LogicalExpression::Literal(Value::Int64(0))),
    }
}

/// `left = right`.
fn equal(left: ast::Expression, right: ast::Expression) -> ast::Expression {
    ast::Expression::Binary {
        left: Box::new(left),
        op: ast::BinaryOp::Eq,
        right: Box::new(right),
    }
}

/// The property `key` of `element`, a variable or an expression.
fn property_of(element: &ast::Expression, key: &str) -> ast::Expression {
    match element {
        ast::Expression::Variable(variable) => ast::Expression::PropertyAccess {
            variable: variable.clone(),
            property: key.to_string(),
        },
        element => ast::Expression::MapAccess {
            base: Box::new(element.clone()),
            key: key.to_string(),
        },
    }
}

/// What the labels of `node` ask of `element`, as conditions.
fn label_conditions(node: &ast::NodePattern, element: &ast::Expression) -> Vec<ast::Expression> {
    fn condition(labels: &ast::LabelExpression, element: &ast::Expression) -> ast::Expression {
        use ast::{BinaryOp, Expression, LabelExpression, Literal};
        let call = |name: &str, args: Vec<Expression>| Expression::FunctionCall {
            name: name.to_string(),
            args,
            distinct: false,
        };
        let join = |operands: &[LabelExpression], op: BinaryOp, none: bool| {
            operands
                .iter()
                .map(|operand| condition(operand, element))
                .reduce(|left, right| Expression::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                })
                .unwrap_or(Expression::Literal(Literal::Bool(none)))
        };
        match labels {
            LabelExpression::Label(name) => call(
                "hasLabel",
                vec![
                    element.clone(),
                    Expression::Literal(Literal::String(name.clone())),
                ],
            ),
            LabelExpression::Conjunction(operands) => join(operands, BinaryOp::And, true),
            LabelExpression::Disjunction(operands) => join(operands, BinaryOp::Or, false),
            LabelExpression::Negation(inner) => Expression::Unary {
                op: ast::UnaryOp::Not,
                operand: Box::new(condition(inner, element)),
            },
            LabelExpression::Parenthesized(inner) => condition(inner, element),
            // Any label: a node without one does not match
            LabelExpression::Wildcard => Expression::Binary {
                left: Box::new(call("size", vec![call("labels", vec![element.clone()])])),
                op: BinaryOp::Gt,
                right: Box::new(Expression::Literal(Literal::Integer(0))),
            },
        }
    }
    node.labels
        .iter()
        .map(|label| condition(&ast::LabelExpression::Label(label.clone()), element))
        .chain(
            node.label_expression
                .iter()
                .map(|labels| condition(labels, element)),
        )
        .collect()
}

/// One node of two juxtaposed node patterns (G047): the variable of the
/// first that has one, the labels, properties and `WHERE` of both.
fn joined_node(first: &ast::NodePattern, second: &ast::NodePattern) -> ast::NodePattern {
    let mut node = first.clone();
    node.variable = first.variable.clone().or_else(|| second.variable.clone());
    for label in &second.labels {
        if !node.labels.contains(label) {
            node.labels.push(label.clone());
        }
    }
    node.label_expression = match (node.label_expression.take(), &second.label_expression) {
        (Some(left), Some(right)) => {
            Some(ast::LabelExpression::Conjunction(vec![left, right.clone()]))
        }
        (left, right) => left.or_else(|| right.clone()),
    };
    // A node pattern has its labels in one of the two forms
    if !node.labels.is_empty()
        && let Some(expression) = node.label_expression.take()
    {
        let labels = node.labels.drain(..).map(ast::LabelExpression::Label);
        node.label_expression = Some(ast::LabelExpression::Conjunction(
            labels.chain([expression]).collect(),
        ));
    }
    node.properties.extend(second.properties.iter().cloned());
    node.where_clause = match (node.where_clause.take(), &second.where_clause) {
        (Some(left), Some(right)) => Some(both(left, right.clone())),
        (left, right) => left.or_else(|| right.clone()),
    };
    node
}

/// [`bound_as_all`] for the names that `predicate` reads.
fn bound_as(mut names: Vec<(String, String)>, predicate: LogicalExpression) -> LogicalExpression {
    let mut read = HashSet::new();
    let all_known = condition_reads(&predicate, &mut read);
    names.retain(|(name, _)| !all_known || read.contains(name));
    bound_as_all(names, predicate)
}

/// `predicate` with each name of `names` bound to its column, `all(name IN
/// [column] WHERE ...)` per name: a condition written on one repetition's
/// variables reads that repetition's columns.
fn bound_as_all(names: Vec<(String, String)>, predicate: LogicalExpression) -> LogicalExpression {
    names
        .into_iter()
        .rev()
        .fold(predicate, |predicate, (name, column)| {
            LogicalExpression::ListPredicate {
                kind: crate::query::plan::ListPredicateKind::All,
                variable: name,
                list_expr: Box::new(LogicalExpression::List(vec![LogicalExpression::Variable(
                    column,
                )])),
                predicate: Box::new(predicate),
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// [`super::translate`] under the default parse limits.
    fn translate(query: &str) -> Result<LogicalPlan> {
        super::translate(
            query,
            &grafeo_adapters::query::limits::ParseLimits::default(),
        )
    }

    /// A condition that may raise runs after the one written before it, which waits for the
    /// end of the patterns, as the two do in a `WHERE`.
    #[test]
    fn a_condition_that_may_raise_waits_behind_one_that_waits() {
        for (edge, waits) in [("1 / (e.w - 6) < 9", true), ("e.w IS NOT NULL", false)] {
            let query = format!(
                "MATCH (d WHERE EXISTS {{ MATCH (a:P) }})<-[e:R WHERE {edge}]-(a) RETURN d"
            );
            let LogicalOperator::Return(returned) = translate(&query).unwrap().root else {
                panic!("{query}: no RETURN");
            };
            let LogicalOperator::Filter(last) = *returned.input else {
                panic!("{query}: no condition on the rows");
            };
            assert_eq!(plan::has_subquery(&last.predicate), !waits, "{query}");
        }
    }

    /// [`super::translate_full`] under the default parse limits.
    fn translate_full(query: &str) -> Result<GqlTranslationResult> {
        super::translate_full(
            query,
            &grafeo_adapters::query::limits::ParseLimits::default(),
        )
    }

    /// The names made up for a statement count its translated patterns: each level of nesting adds
    /// the same number when its condition is translated once, and doubles it when twice.
    #[test]
    fn a_subquery_in_a_repeated_pattern_is_translated_once_per_level() {
        let made_up = |form: &str, levels: usize| -> u32 {
            let query = (0..levels).fold("MATCH (a)-[:R]->()".to_string(), |body, _| {
                form.replace("BODY", &body)
            }) + " RETURN a.k";
            let statement = gql::parse_with(
                &query,
                &grafeo_adapters::query::limits::ParseLimits::default(),
            )
            .unwrap();
            let translator = GqlTranslator::new(&query);
            translator.translate_statement_full(&statement).unwrap();
            translator.names.next("_")[1..].parse().unwrap()
        };
        for form in [
            // On the node beside the pattern
            "MATCH (a WHERE EXISTS { BODY })((x)-[:R]->(y)){2}",
            "MATCH (a {k: COUNT { BODY }})((x)-[:R]->(y)){2}",
            "MATCH (a WHERE EXISTS { BODY })((x)-[:R]->(y)-[:R]->(z)){1,2}",
            "MATCH (s)((x)-[:R]->(y)){2}(a WHERE EXISTS { BODY })",
            // On a node of the step
            "MATCH ((a WHERE EXISTS { BODY })-[:R]->(b)){1,1}",
            "MATCH ((a {k: COUNT { BODY }})-[:R]->(b)){1,1}",
            "MATCH ((b)-[:R]->(a WHERE EXISTS { BODY })){1,1}",
            "MATCH ((a WHERE EXISTS { BODY })-[:R]->(b)){1,2}",
            "MATCH ((a {k: COUNT { BODY }})-[:R]->(b)){1,2}",
            // On its edge, and the WHERE of the pattern
            "MATCH ((a)-[e:R WHERE EXISTS { BODY }]->(b)){1,2}",
            "MATCH ((a)-[e:R]->(b) WHERE EXISTS { BODY }){1,2}",
            // The WHERE of parentheses without a quantifier, around one edge
            "MATCH ((a)-[e:R]->(b) WHERE EXISTS { BODY })",
            "MATCH ((a)-[e:R]->{1}(b) WHERE EXISTS { BODY })",
            "MATCH ((a)-[e:R]->(b WHERE b.k > 0) WHERE e.w > 0 AND EXISTS { BODY })",
        ] {
            let (two, four, eight) = (made_up(form, 2), made_up(form, 4), made_up(form, 8));
            assert_eq!(
                eight - four,
                2 * (four - two),
                "{form}: {two}, {four}, {eight}"
            );
        }
    }

    // === Basic MATCH Tests ===

    #[test]
    fn test_translate_simple_match() {
        let query = "MATCH (n:Person) RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 1);
            assert!(!ret.distinct);
        } else {
            panic!("Expected Return operator");
        }
    }

    #[test]
    fn test_translate_match_with_where() {
        let query = "MATCH (n:Person) WHERE n.age > 30 RETURN n.name";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            // Should have Filter as input
            if let LogicalOperator::Filter(filter) = ret.input.as_ref() {
                if let LogicalExpression::Binary { op, .. } = &filter.predicate {
                    assert_eq!(*op, BinaryOp::Gt);
                } else {
                    panic!("Expected binary expression");
                }
            } else {
                panic!("Expected Filter operator");
            }
        } else {
            panic!("Expected Return operator");
        }
    }

    #[test]
    fn test_translate_match_without_label() {
        let query = "MATCH (n) RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::NodeScan(scan) = ret.input.as_ref() {
                assert!(scan.label.is_none());
            } else {
                panic!("Expected NodeScan operator");
            }
        } else {
            panic!("Expected Return operator");
        }
    }

    #[test]
    fn test_translate_match_distinct() {
        let query = "MATCH (n:Person) RETURN DISTINCT n.name";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            assert!(ret.distinct);
        } else {
            panic!("Expected Return operator");
        }
    }

    // === Filter and Predicate Tests ===

    #[test]
    fn test_translate_filter_equality() {
        let query = "MATCH (n:Person) WHERE n.name = 'Alix' RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        // Navigate to find Filter
        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        if let LogicalExpression::Binary { op, .. } = &filter.predicate {
            assert_eq!(*op, BinaryOp::Eq);
        }
    }

    #[test]
    fn test_translate_filter_and() {
        let query = "MATCH (n:Person) WHERE n.age > 20 AND n.age < 40 RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        if let LogicalExpression::Binary { op, .. } = &filter.predicate {
            assert_eq!(*op, BinaryOp::And);
        }
    }

    #[test]
    fn test_translate_filter_or() {
        let query = "MATCH (n:Person) WHERE n.name = 'Alix' OR n.name = 'Gus' RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        if let LogicalExpression::Binary { op, .. } = &filter.predicate {
            assert_eq!(*op, BinaryOp::Or);
        }
    }

    #[test]
    fn test_translate_filter_not() {
        let query = "MATCH (n:Person) WHERE NOT n.active RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        if let LogicalExpression::Unary { op, .. } = &filter.predicate {
            assert_eq!(*op, UnaryOp::Not);
        }
    }

    // === Path Pattern / Join Tests ===

    #[test]
    fn test_translate_path_pattern() {
        let query = "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a, b";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        // Find Expand operator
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
    fn test_translate_incoming_path() {
        let query = "MATCH (a:Person)<-[:KNOWS]-(b:Person) RETURN a, b";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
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
    fn test_translate_undirected_path() {
        let query = "MATCH (a:Person)-[:KNOWS]-(b:Person) RETURN a, b";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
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
    }

    // === Aggregation Tests ===

    #[test]
    fn test_translate_count_aggregate() {
        let query = "MATCH (n:Person) RETURN COUNT(n)";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        let agg = aggregate_under_return(&plan);
        assert_eq!(agg.aggregates.len(), 1);
        // COUNT(expr) uses CountNonNull to ensure we fetch values for DISTINCT support
        assert_eq!(agg.aggregates[0].function, AggregateFunction::CountNonNull);
    }

    /// The Aggregate an aggregating RETURN plans, under the Return that reads
    /// its output (nodes and edges included).
    fn aggregate_under_return(plan: &LogicalPlan) -> &AggregateOp {
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return operator, got {:?}", plan.root);
        };
        let LogicalOperator::Aggregate(agg) = ret.input.as_ref() else {
            panic!("Expected Aggregate under the Return, got {:?}", ret.input);
        };
        agg
    }

    #[test]
    fn test_translate_sum_aggregate() {
        let query = "MATCH (n:Person) RETURN SUM(n.age)";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        let agg = aggregate_under_return(&plan);
        assert_eq!(agg.aggregates.len(), 1);
        assert_eq!(agg.aggregates[0].function, AggregateFunction::Sum);
    }

    #[test]
    fn test_translate_group_by_aggregate() {
        let query = "MATCH (n:Person) RETURN n.city, COUNT(n)";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        let agg = aggregate_under_return(&plan);
        assert_eq!(agg.group_by.len(), 1); // n.city
        assert_eq!(agg.aggregates.len(), 1); // COUNT(n)
    }

    // === Ordering and Pagination Tests ===

    #[test]
    fn test_translate_order_by() {
        let query = "MATCH (n:Person) RETURN n ORDER BY n.name";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        // Sort wraps Return so that RETURN aliases are visible to ORDER BY
        if let LogicalOperator::Sort(sort) = &plan.root {
            assert_eq!(sort.keys.len(), 1);
            assert_eq!(sort.keys[0].order, SortOrder::Ascending);
            if let LogicalOperator::Return(_ret) = sort.input.as_ref() {
                // Return is the inner operator, as expected
            } else {
                panic!("Expected Return operator inside Sort");
            }
        } else {
            panic!("Expected Sort operator");
        }
    }

    #[test]
    fn test_translate_limit() {
        let query = "MATCH (n:Person) RETURN n LIMIT 10";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        // Find Limit
        fn find_limit(op: &LogicalOperator) -> Option<&LimitOp> {
            match op {
                LogicalOperator::Limit(l) => Some(l),
                LogicalOperator::Return(r) => find_limit(&r.input),
                LogicalOperator::Sort(s) => find_limit(&s.input),
                _ => None,
            }
        }

        let limit = find_limit(&plan.root).expect("Expected Limit");
        assert_eq!(limit.count, 10);
    }

    #[test]
    fn test_translate_skip() {
        let query = "MATCH (n:Person) RETURN n SKIP 5";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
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

    // === Mutation Tests ===

    #[test]
    fn test_translate_insert_node() {
        let query = "INSERT (n:Person {name: 'Alix', age: 30})";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        // Find the Create that creates the node
        fn find_create(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Create(create) => matches!(
                    create.elements.as_slice(),
                    [CreateElement::Node { variable, labels, .. }]
                        if variable == "n" && labels == &["Person"]
                ),
                LogicalOperator::Return(r) => find_create(&r.input),
                _ => false,
            }
        }

        assert!(find_create(&plan.root));
    }

    #[test]
    fn test_translate_insert_of_many_patterns_is_one_create() {
        let patterns: Vec<String> = (0..1_000)
            .map(|i| format!("(:Person {{v: {i}}})-[:KNOWS]->(:Person)"))
            .collect();
        let plan = translate(&format!("INSERT {}", patterns.join(", "))).unwrap();
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("a Return over the Create: {:?}", plan.root)
        };
        let LogicalOperator::Create(create) = ret.input.as_ref() else {
            panic!("one Create for every pattern: {:?}", ret.input)
        };
        assert!(create.input.is_none());
        assert_eq!(
            create.elements.len(),
            3_000,
            "two nodes and an edge per pattern"
        );
        let CreateElement::Edge {
            from_variable,
            to_variable,
            ..
        } = &create.elements[2]
        else {
            panic!("the edge after its endpoints")
        };
        assert_eq!(
            create.variables().take(2).collect::<Vec<_>>(),
            [from_variable, to_variable]
        );
    }

    #[test]
    fn test_translate_delete() {
        let query = "DELETE n";
        let result = translate(query);
        assert!(result.is_ok());

        // A lone DELETE has no result: a RETURN of no items over the write.
        let plan = result.unwrap();
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return, got {:?}", plan.root);
        };
        assert!(ret.items.is_empty(), "no columns: {ret:?}");
        if let LogicalOperator::Delete(del) = ret.input.as_ref() {
            assert_eq!(del.variables, ["n"]);
        } else {
            panic!("Expected Delete operator");
        }
    }

    #[test]
    fn test_translate_set() {
        // SET is not a standalone statement in GQL, test the translator method directly
        let translator = GqlTranslator::new("");
        let set_stmt = ast::SetStatement {
            assignments: vec![ast::PropertyAssignment {
                variable: "n".to_string(),
                property: "name".to_string(),
                value: ast::Expression::Literal(ast::Literal::String("Gus".to_string())),
            }],
            span: None,
        };

        let plan = translator
            .translate_data_modification(
                &ast::DataModificationStatement::Set(set_stmt),
                LogicalOperator::Empty,
            )
            .unwrap();

        // A lone SET has no result: a RETURN of no items over the write.
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return, got {:?}", plan.root);
        };
        assert!(ret.items.is_empty(), "no columns: {ret:?}");
        if let LogicalOperator::SetProperty(set) = ret.input.as_ref() {
            assert_eq!(set.variable, "n");
            assert_eq!(set.properties.len(), 1);
            assert_eq!(set.properties[0].0, "name");
        } else {
            panic!("Expected SetProperty operator");
        }
    }

    // === Expression Translation Tests ===

    #[test]
    fn test_translate_literals() {
        let query = "MATCH (n) WHERE n.count = 42 AND n.active = true AND n.rate = 3.14 RETURN n";
        let result = translate(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_translate_parameter() {
        let query = "MATCH (n:Person) WHERE n.name = $name RETURN n";
        let result = translate(query);
        assert!(result.is_ok());

        let plan = result.unwrap();
        fn find_filter(op: &LogicalOperator) -> Option<&FilterOp> {
            match op {
                LogicalOperator::Filter(f) => Some(f),
                LogicalOperator::Return(r) => find_filter(&r.input),
                _ => None,
            }
        }

        let filter = find_filter(&plan.root).expect("Expected Filter");
        if let LogicalExpression::Binary { right, .. } = &filter.predicate {
            if let LogicalExpression::Parameter(name) = right.as_ref() {
                assert_eq!(name, "name");
            } else {
                panic!("Expected Parameter");
            }
        }
    }

    // === Error Handling Tests ===

    #[test]
    fn test_translate_empty_delete_error() {
        // Create translator directly to test empty delete
        let translator = GqlTranslator::new("");
        let delete = ast::DeleteStatement {
            targets: vec![],
            detach: false,
            span: None,
        };
        let result = translator.translate_delete(&delete, LogicalOperator::Empty);
        assert!(result.is_err());
    }

    #[test]
    fn test_translate_empty_set_error() {
        let translator = GqlTranslator::new("");
        let set = ast::SetStatement {
            assignments: vec![],
            span: None,
        };
        let result = translator.translate_set(&set, LogicalOperator::Empty);
        assert!(result.is_err());
    }

    #[test]
    fn test_translate_empty_insert_error() {
        let translator = GqlTranslator::new("");
        let insert = ast::InsertStatement {
            patterns: vec![],
            span: None,
        };
        let result = translator.translate_insert(&insert.patterns, LogicalOperator::Empty);
        assert!(result.is_err());
    }

    // === Helper Function Tests ===

    #[test]
    fn test_is_aggregate_function() {
        assert!(is_aggregate_function("COUNT"));
        assert!(is_aggregate_function("count"));
        assert!(is_aggregate_function("SUM"));
        assert!(is_aggregate_function("AVG"));
        assert!(is_aggregate_function("MIN"));
        assert!(is_aggregate_function("MAX"));
        assert!(is_aggregate_function("COLLECT"));
        assert!(!is_aggregate_function("UPPER"));
        assert!(!is_aggregate_function("RANDOM"));
    }

    #[test]
    fn test_aggregate_from_name() {
        assert_eq!(
            AggregateFunction::from_name("COUNT"),
            Some(AggregateFunction::Count)
        );
        assert_eq!(
            AggregateFunction::from_name("sum"),
            Some(AggregateFunction::Sum)
        );
        assert_eq!(
            AggregateFunction::from_name("Avg"),
            Some(AggregateFunction::Avg)
        );
        assert_eq!(
            AggregateFunction::from_name("min"),
            Some(AggregateFunction::Min)
        );
        assert_eq!(
            AggregateFunction::from_name("MAX"),
            Some(AggregateFunction::Max)
        );
        assert_eq!(
            AggregateFunction::from_name("collect"),
            Some(AggregateFunction::Collect)
        );
        assert_eq!(AggregateFunction::from_name("UNKNOWN"), None);
    }

    #[test]
    fn test_contains_aggregate() {
        let count_expr = ast::Expression::FunctionCall {
            name: "COUNT".to_string(),
            args: vec![],
            distinct: false,
        };
        assert!(contains_aggregate(&count_expr));

        let upper_expr = ast::Expression::FunctionCall {
            name: "UPPER".to_string(),
            args: vec![],
            distinct: false,
        };
        assert!(!contains_aggregate(&upper_expr));

        let var_expr = ast::Expression::Variable("n".to_string());
        assert!(!contains_aggregate(&var_expr));
    }

    #[test]
    fn test_binary_op_translation() {
        let translator = GqlTranslator::new("");

        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Eq),
            BinaryOp::Eq
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Ne),
            BinaryOp::Ne
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Lt),
            BinaryOp::Lt
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Le),
            BinaryOp::Le
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Gt),
            BinaryOp::Gt
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Ge),
            BinaryOp::Ge
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::And),
            BinaryOp::And
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Or),
            BinaryOp::Or
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Add),
            BinaryOp::Add
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Sub),
            BinaryOp::Sub
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Mul),
            BinaryOp::Mul
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Div),
            BinaryOp::Div
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Mod),
            BinaryOp::Mod
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::Like),
            BinaryOp::Like
        );
        assert_eq!(
            translator.translate_binary_op(ast::BinaryOp::In),
            BinaryOp::In
        );
    }

    #[test]
    fn test_unary_op_translation() {
        let translator = GqlTranslator::new("");

        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::Not),
            UnaryOp::Not
        );
        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::Neg),
            UnaryOp::Neg
        );
        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::IsNull),
            UnaryOp::IsNull
        );
        assert_eq!(
            translator.translate_unary_op(ast::UnaryOp::IsNotNull),
            UnaryOp::IsNotNull
        );
    }

    // === ShortestPath Tests ===

    #[test]
    fn test_translate_shortest_path() {
        let query = "MATCH p = shortestPath((a:Person)-[:KNOWS]->(b:Person)) RETURN p";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "shortestPath should translate: {:?}",
            result.err()
        );
        let plan = result.unwrap();

        fn find_shortest_path(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::ShortestPath(_) => true,
                LogicalOperator::Return(r) => find_shortest_path(&r.input),
                _ => false,
            }
        }
        assert!(
            find_shortest_path(&plan.root),
            "Plan should contain ShortestPath operator"
        );
    }

    #[test]
    fn test_translate_all_shortest_paths() {
        let query = "MATCH p = allShortestPaths((a)-[:ROAD]-(b)) RETURN p";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "allShortestPaths should translate: {:?}",
            result.err()
        );
    }

    // === CASE expression ===

    #[test]
    fn test_translate_case_expression() {
        let query = "MATCH (n:Person) RETURN CASE WHEN n.age > 18 THEN 'adult' ELSE 'minor' END AS category";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "CASE expression should translate: {:?}",
            result.err()
        );
    }

    // === UNWIND ===

    #[test]
    fn test_translate_unwind() {
        let query = "UNWIND [1, 2, 3] AS x RETURN x";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "UNWIND should translate: {:?}",
            result.err()
        );
        let plan = result.unwrap();

        fn find_unwind(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Unwind(_) => true,
                LogicalOperator::Return(r) => find_unwind(&r.input),
                _ => false,
            }
        }
        assert!(find_unwind(&plan.root), "Plan should contain Unwind");
    }

    // === MERGE ===

    #[test]
    fn test_translate_merge() {
        let query = "MERGE (n:Person {name: 'Alix'}) RETURN n";
        let result = translate(query);
        assert!(result.is_ok(), "MERGE should translate: {:?}", result.err());
        let plan = result.unwrap();

        fn find_merge(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Merge(_) => true,
                LogicalOperator::Return(r) => find_merge(&r.input),
                _ => false,
            }
        }
        assert!(find_merge(&plan.root), "Plan should contain Merge");
    }

    #[test]
    fn test_translate_merge_with_on_create() {
        let query = "MERGE (n:Person {name: 'Alix'}) ON CREATE SET n.created = true RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "MERGE ON CREATE should translate: {:?}",
            result.err()
        );
    }

    // === WITH clause ===

    #[test]
    fn test_translate_with_clause() {
        let query = "MATCH (n:Person) WITH n.name AS name WHERE name = 'Alix' RETURN name";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "WITH clause should translate: {:?}",
            result.err()
        );
    }

    // === Label operations ===

    #[test]
    fn test_translate_add_label() {
        let query = "MATCH (n:Person) SET n:Employee RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "SET label should translate: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_translate_remove_label() {
        let query = "MATCH (n:Person) REMOVE n:Employee RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "REMOVE label should translate: {:?}",
            result.err()
        );
    }

    // === Multiple aggregates ===

    #[test]
    fn test_translate_multiple_aggregates() {
        let query = "MATCH (n:Person) RETURN count(n) AS cnt, sum(n.age) AS total_age, avg(n.age) AS avg_age";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Multiple aggregates should translate: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_translate_group_by_with_having_like_filter() {
        // Use WHERE after aggregation (emulating HAVING)
        let query = "MATCH (n:Person) RETURN n.city AS city, count(n) AS cnt ORDER BY cnt DESC";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "GROUP BY with ORDER BY should translate: {:?}",
            result.err()
        );
    }

    // === GqlTranslationResult enum Tests ===

    #[test]
    fn test_translate_full_returns_plan_for_query() {
        let query = "MATCH (n:Person) RETURN n";
        let result = translate_full(query);
        assert!(
            result.is_ok(),
            "translate_full should succeed: {:?}",
            result.err()
        );
        assert!(
            matches!(result.unwrap(), GqlTranslationResult::Plan(_)),
            "translate_full should return Plan for a query"
        );
    }

    #[test]
    fn test_translate_full_returns_session_command() {
        let query = "COMMIT";
        let result = translate_full(query);
        assert!(
            result.is_ok(),
            "translate_full should succeed for COMMIT: {:?}",
            result.err()
        );
        assert!(
            matches!(result.unwrap(), GqlTranslationResult::SessionCommand(_)),
            "translate_full should return SessionCommand for COMMIT"
        );
    }

    // === translate() vs session commands ===

    #[test]
    fn test_translate_returns_ok_for_query() {
        let query = "MATCH (n) RETURN n";
        let result = translate(query);
        assert!(result.is_ok(), "translate should succeed for a query");
    }

    #[test]
    fn test_translate_returns_err_for_session_command() {
        let query = "COMMIT";
        let result = translate(query);
        assert!(
            result.is_err(),
            "translate should return Err for session commands"
        );
    }

    // === Set Operations ===

    #[test]
    fn test_translate_except() {
        let query = "MATCH (n:Person) RETURN n EXCEPT MATCH (n:Employee) RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "EXCEPT should translate: {:?}",
            result.err()
        );

        let plan = result.unwrap();
        assert!(
            matches!(plan.root, LogicalOperator::Except(_)),
            "Expected Except operator, got {:?}",
            plan.root
        );
    }

    #[test]
    fn test_translate_intersect() {
        let query = "MATCH (n:Person) RETURN n INTERSECT MATCH (n:Employee) RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "INTERSECT should translate: {:?}",
            result.err()
        );

        let plan = result.unwrap();
        assert!(
            matches!(plan.root, LogicalOperator::Intersect(_)),
            "Expected Intersect operator, got {:?}",
            plan.root
        );
    }

    #[test]
    fn test_translate_otherwise() {
        let query = "MATCH (n:Person) RETURN n OTHERWISE MATCH (n:Employee) RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "OTHERWISE should translate: {:?}",
            result.err()
        );

        let plan = result.unwrap();
        assert!(
            matches!(plan.root, LogicalOperator::Otherwise(_)),
            "Expected Otherwise operator, got {:?}",
            plan.root
        );
    }

    // === FINISH ===

    #[test]
    fn test_translate_finish() {
        let query = "MATCH (n:Person) FINISH";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "FINISH should translate: {:?}",
            result.err()
        );

        let plan = result.unwrap();
        // FINISH is a statement without a result (a RETURN of no items) over
        // a Limit(0)
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!(
                "Expected a RETURN of no items for FINISH, got {:?}",
                plan.root
            );
        };
        assert!(ret.items.is_empty(), "FINISH returns no columns");
        if let LogicalOperator::Limit(limit) = ret.input.as_ref() {
            assert_eq!(limit.count, 0, "FINISH should produce Limit(0)");
        } else {
            panic!("Expected Limit operator for FINISH, got {:?}", ret.input);
        }
    }

    // === Element WHERE on nodes ===

    #[test]
    fn test_translate_element_where_on_node() {
        let query = "MATCH (n:Person WHERE n.age > 30) RETURN n";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Element WHERE should translate: {:?}",
            result.err()
        );

        let plan = result.unwrap();
        // Walk the plan to find a Filter with a > predicate
        fn find_gt_filter(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        *op == BinaryOp::Gt || find_gt_filter(&f.input)
                    } else {
                        find_gt_filter(&f.input)
                    }
                }
                LogicalOperator::Return(r) => find_gt_filter(&r.input),
                _ => false,
            }
        }
        assert!(
            find_gt_filter(&plan.root),
            "Expected a Filter with Gt predicate from element WHERE clause"
        );
    }

    // === NULLIF desugaring ===

    #[test]
    fn test_translate_nullif_desugaring() {
        let query = "MATCH (n:Person) RETURN nullif(n.age, 0) AS age";
        let result = translate(query);
        assert!(
            result.is_ok(),
            "NULLIF should translate: {:?}",
            result.err()
        );

        let plan = result.unwrap();
        // NULLIF(x, y) desugars to CASE WHEN x = y THEN NULL ELSE x END.
        // The Return operator should contain a Case expression.
        fn find_case_in_return(op: &LogicalOperator) -> bool {
            if let LogicalOperator::Return(ret) = op {
                ret.items
                    .iter()
                    .any(|item| matches!(item.expression, LogicalExpression::Case { .. }))
            } else {
                false
            }
        }
        assert!(
            find_case_in_return(&plan.root),
            "Expected NULLIF to desugar into a CASE expression in RETURN"
        );
    }
}
