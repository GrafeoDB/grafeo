//! SQL/PGQ AST to Logical Plan translator.
//!
//! Translates parsed SQL/PGQ `GRAPH_TABLE` queries into the common logical plan
//! representation. The `GRAPH_TABLE`'s `MATCH` and `OPTIONAL MATCH` and the
//! expressions over their variables are translated as GQL translates them
//! (see `GraphPatternTranslator` in the GQL translator): SQL/PGQ takes its
//! graph patterns from GQL.

use hashbrown::HashMap;
use std::collections::HashSet;

use super::common::{
    HavingScope, check_branch_columns, collect_expression_variables, is_aggregate_function,
    is_binary_set_function, name_aggregates_apart, wrap_filter, wrap_limit, wrap_return, wrap_skip,
    wrap_sort,
};
use crate::query::functions::resolve_call;
use crate::query::plan::{
    AggregateExpr, AggregateFunction, AggregateOp, BinaryOp, CallProcedureOp, CountExpr,
    CreatePropertyGraphOp, DistinctColumns, DistinctOp, DropPropertyGraphOp, ExceptOp, IntersectOp,
    LogicalExpression, LogicalOperator, LogicalPlan, ProcedureYield, PropertyGraphColumn,
    PropertyGraphEdgeTable, PropertyGraphNodeTable, ReturnItem, SortKey, SortOp, SortOrder,
    UnaryOp, UnionOp,
};
use crate::query::sort_by_column::reads_a_hiding_column;
use grafeo_adapters::query::sql_pgq::{self, ast};
use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};

/// The expression of each of `columns` by its name.
fn expressions_by_name(columns: &ast::ColumnsClause) -> HashMap<&str, &ast::Expression> {
    let columns = columns.items.iter();
    columns
        .map(|column| (column.alias.as_str(), &column.expression))
        .collect()
}

/// Translates a SQL/PGQ query string to a logical plan.
///
/// Supports an `EXPLAIN` or `EXPLAIN ANALYZE` prefix (case-insensitive)
/// to request plan-only or profiled execution.
///
/// # Errors
///
/// Returns an error if parsing fails or the AST contains unsupported constructs.
pub fn translate(
    query: &str,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<LogicalPlan> {
    // The statement's length is its text's, the `EXPLAIN` included.
    limits.check_query(query)?;
    let trimmed = query.trim_start();
    let (explain, profile, actual_query) = if trimmed
        .get(..7)
        .is_some_and(|s| s.eq_ignore_ascii_case("EXPLAIN"))
        && trimmed
            .as_bytes()
            .get(7)
            .is_some_and(u8::is_ascii_whitespace)
    {
        let rest = trimmed[7..].trim_start();
        if rest
            .get(..7)
            .is_some_and(|s| s.eq_ignore_ascii_case("ANALYZE"))
            && rest.as_bytes().get(7).is_some_and(u8::is_ascii_whitespace)
        {
            (false, true, rest[7..].trim_start())
        } else {
            (true, false, rest)
        }
    } else {
        (false, false, query)
    };

    let statement = sql_pgq::parse_with(actual_query, limits)?;
    let mut translator = SqlPgqTranslator::new(actual_query);
    let mut translated = translator.translate_statement(&statement);
    // As for GQL: the name a condition was refused for may be one of the rows around it
    if translated.is_err() && translator.graph.refused_a_name() {
        translator = SqlPgqTranslator::new(actual_query);
        translator.graph.keep_row_names();
        translated = translator.translate_statement(&statement);
    }
    let mut plan = crate::query::limits::check_plan_depth(translated?)?;
    if translator.graph.makes_lists() {
        crate::query::group_variables::check(&plan.root, true)?;
    }
    plan.explain = explain;
    plan.profile = profile;
    plan.graph = statement_graph(&statement)?;
    // A bad OFFSET or LIMIT count names the clause the query wrote.
    plan.count_clauses = crate::query::plan::CountClauses::OffsetLimit;
    Ok(plan)
}

/// The graph a statement's `GRAPH_TABLE` names (`GRAPH_TABLE (g MATCH ...)`),
/// which it reads in place of the session's current graph: `None` when it
/// names none.
///
/// # Errors
///
/// Unsupported when the two sides of a set operation read different graphs.
fn statement_graph(statement: &ast::Statement) -> Result<Option<String>> {
    match statement {
        ast::Statement::Select(select) => Ok(select.graph_table.graph_name.clone()),
        ast::Statement::SetOperation(set_op) => {
            let left = &set_op.left.graph_table.graph_name;
            let right = &set_op.right.graph_table.graph_name;
            if left != right {
                return Err(Error::from(QueryError::unsupported(
                    "a set operation reads one graph: the GRAPH_TABLE of each side names another graph",
                )));
            }
            Ok(left.clone())
        }
        ast::Statement::CreatePropertyGraph(_)
        | ast::Statement::DropPropertyGraph(_)
        | ast::Statement::Call(_) => Ok(None),
    }
}

/// SQL/PGQ AST to logical plan translator.
struct SqlPgqTranslator {
    /// The `GRAPH_TABLE`'s graph pattern, translated as GQL translates it.
    graph: super::gql::GraphPatternTranslator,
}

impl SqlPgqTranslator {
    /// A translator for the statement `query`, whose text the generated
    /// names skip.
    fn new(query: &str) -> Self {
        Self {
            graph: super::gql::GraphPatternTranslator::new(query),
        }
    }

    fn translate_statement(&self, stmt: &ast::Statement) -> Result<LogicalPlan> {
        match stmt {
            ast::Statement::Select(select) => self.translate_select(select),
            ast::Statement::SetOperation(set_op) => self.translate_set_operation(set_op),
            ast::Statement::CreatePropertyGraph(cpg) => self.translate_create_property_graph(cpg),
            ast::Statement::DropPropertyGraph(drop) => Ok(LogicalPlan::new(
                LogicalOperator::DropPropertyGraph(DropPropertyGraphOp {
                    name: drop.name.clone(),
                    if_exists: drop.if_exists,
                }),
            )),
            ast::Statement::Call(call) => self.translate_call(call),
        }
    }

    fn translate_set_operation(&self, set_op: &ast::SetOperationStatement) -> Result<LogicalPlan> {
        let left_plan = self.translate_select(&set_op.left)?;
        let right_plan = self.translate_select(&set_op.right)?;
        let name = match set_op.operation {
            ast::SetOperationKind::Union => "UNION",
            ast::SetOperationKind::Intersect => "INTERSECT",
            ast::SetOperationKind::Except => "EXCEPT",
        };
        check_branch_columns(name, &[left_plan.root.clone(), right_plan.root.clone()])?;

        let root = match set_op.operation {
            ast::SetOperationKind::Union => {
                let union_op = LogicalOperator::Union(UnionOp {
                    inputs: vec![left_plan.root, right_plan.root],
                });
                // UNION (without ALL) deduplicates
                if set_op.all {
                    union_op
                } else {
                    LogicalOperator::Distinct(DistinctOp {
                        input: Box::new(union_op),
                        columns: DistinctColumns::All,
                    })
                }
            }
            ast::SetOperationKind::Intersect => LogicalOperator::Intersect(IntersectOp {
                left: Box::new(left_plan.root),
                right: Box::new(right_plan.root),
                all: set_op.all,
            }),
            ast::SetOperationKind::Except => LogicalOperator::Except(ExceptOp {
                left: Box::new(left_plan.root),
                right: Box::new(right_plan.root),
                all: set_op.all,
            }),
        };

        Ok(LogicalPlan::new(root))
    }

    fn translate_select(&self, select: &ast::SelectStatement) -> Result<LogicalPlan> {
        // The columns above a sort of them
        let mut named;
        // Build the column alias → original expression map for resolving SQL references.
        // SQL WHERE/ORDER BY reference output column aliases (e.g., `g.age`), which must
        // be resolved back to graph expressions (e.g., `a.age`) for the binder/planner.
        let mut columns = &select.graph_table.columns;
        let mut column_map = expressions_by_name(columns);
        let table_alias = select.table_alias.as_deref();

        // Plan structure, from the top:
        // - a plain SELECT: Return → Limit → Skip → Sort → Filter → NodeScan/Expand
        // - with DISTINCT: Limit → Skip → Distinct → Return → Sort → Filter → ...
        // - with an aggregate or GROUP BY:
        //   Limit → Skip → Distinct? → Sort → Return → Aggregate → Return (COLUMNS) → Filter → ...
        //
        // SQL WHERE and ORDER BY operate on output column aliases, but the binder/planner
        // need graph-level expressions. We resolve aliases back to graph expressions and
        // place Filter/Sort *below* the Return (COLUMNS) projection.
        //
        // For aggregate queries, ORDER BY is deferred to after the Aggregate operator
        // so that aggregate output aliases (e.g., `cnt`) are available for sorting.

        // Detect whether the outer SELECT has aggregates (needed to defer
        // ORDER BY), also inside an item's expression (`COUNT(*) + 1`).
        let is_aggregate_query = match &select.select_list {
            ast::SelectList::Columns(items) => {
                items
                    .iter()
                    .any(|item| first_aggregate(&item.expression).is_some())
                    || select.group_by.is_some()
            }
            ast::SelectList::All => select.group_by.is_some(),
        };

        // 1. Translate the MATCH
        // and each OPTIONAL MATCH, as GQL translates them (SQL/PGQ's graph
        // pattern is GQL's).
        let mut plan = self.graph.translate_matches(
            &select.graph_table.match_clause,
            &select.graph_table.optional_matches,
        )?;

        // 1c. Translate WHERE inside GRAPH_TABLE (operates on graph-level variables)
        if let Some(inner_where) = &select.graph_table.where_clause {
            let predicate = self.graph.translate_expression(inner_where)?;
            plan = wrap_filter(plan, predicate);
        }

        // 2. Translate SQL-level WHERE → Filter (below Return)
        if let Some(where_expr) = &select.where_clause {
            let predicate = self.translate_sql_expression(where_expr, table_alias, &column_map)?;
            plan = wrap_filter(plan, predicate);
        }

        // 3. Translate ORDER BY → Sort (below Return, unless aggregate query)
        // For aggregate queries, ORDER BY is deferred to step 7b so that
        // aggregate output aliases are available for resolution.
        if !is_aggregate_query && let Some(order_by) = &select.order_by {
            // A key that names an output column of the select list is that
            // column's expression: ORDER BY resolves against the select list
            // first (ISO/IEC 9075-2 <sort specification list>), so the alias
            // wins over a COLUMNS column of the same name.
            let output_column = |key: &ast::Expression| match (key, &select.select_list) {
                (ast::Expression::Variable(name), ast::SelectList::Columns(items)) => items
                    .iter()
                    .find(|item| item.alias.as_deref() == Some(name.as_str()))
                    .map(|item| &item.expression),
                _ => None,
            };
            let keys = |columns: &HashMap<&str, &ast::Expression>| -> Result<Vec<SortKey>> {
                let keys = order_by.iter().map(|item| {
                    Ok(SortKey {
                        expression: self.translate_sql_expression(
                            output_column(&item.expression).unwrap_or(&item.expression),
                            table_alias,
                            columns,
                        )?,
                        order: match item.direction {
                            ast::SortDirection::Asc => SortOrder::Ascending,
                            ast::SortDirection::Desc => SortOrder::Descending,
                        },
                        nulls: None,
                    })
                });
                keys.collect()
            };
            // A key that reads something of a column named like a variable (`COLUMNS (p.u AS p))
            // ORDER BY p.k`) sorts the columns, which hide the variables
            named = columns.clone();
            for column in &mut named.items {
                column.expression = ast::Expression::Variable(column.alias.clone());
            }
            let by_name = expressions_by_name(&named);
            let of_the_columns = keys(&by_name)?;
            let LogicalOperator::Return(ret) = self.translate_columns(columns, plan)? else {
                unreachable!("the COLUMNS are a RETURN")
            };
            plan = if (of_the_columns.iter()).any(|key| reads_a_hiding_column(&ret, key)) {
                (columns, column_map) = (&named, by_name);
                LogicalOperator::Sort(SortOp {
                    keys: of_the_columns,
                    input: Box::new(LogicalOperator::Return(ret)),
                    passes_on: true,
                })
            } else {
                wrap_sort(*ret.input, keys(&column_map)?)
            };
        }

        // 4-5. OFFSET and LIMIT cut the rows of the query (ISO/IEC 9075-2
        // <query expression>): the rows after GROUP BY, HAVING, DISTINCT and
        // ORDER BY. Without grouping or DISTINCT the projection keeps one row
        // per input row, so the cut can go below it, right above the Sort,
        // where the planner can fuse the two into a top-k. With grouping or
        // DISTINCT it goes last (step 9): a cut before them would split
        // groups and drop rows that DISTINCT keeps.
        let cut_below_projection = !is_aggregate_query && !select.distinct;
        if cut_below_projection {
            plan = wrap_offset_and_limit(plan, select)?;
        }

        // 6-7. Translate COLUMNS + outer SELECT list into a single projection.
        Self::reject_column_aggregates(&select.graph_table.columns)?;
        //
        // The outer SELECT may contain aggregates, computed expressions (CASE),
        // column subsets, or just `SELECT *`. We merge the outer SELECT with
        // COLUMNS so that the planner sees a single Return operating on
        // graph-level variables, avoiding double-Return scalar/node confusion.
        if let ast::SelectList::Columns(items) = &select.select_list {
            let has_aggregates = items
                .iter()
                .any(|item| first_aggregate(&item.expression).is_some());

            if has_aggregates || select.group_by.is_some() {
                // Aggregate path: first project COLUMNS, then aggregate on top.
                plan = self.translate_columns(&select.graph_table.columns, plan)?;

                // Above the COLUMNS projection the rows hold its columns, and
                // a column `c` of `GRAPH_TABLE (...) AS g` is `c` and `g.c`
                // alike (ISO/IEC 9075-2 <column reference>), in GROUP BY, in
                // the select list, in an aggregate's argument and in HAVING.
                let mut aggregates = Vec::new();
                let mut group_by = Vec::new();
                let mut key_columns = HashSet::new();
                let mut add_key = |group_by: &mut Vec<LogicalExpression>,
                                   key: LogicalExpression| {
                    let column = crate::query::planner::common::expression_to_string(&key);
                    if key_columns.insert(column.clone()) {
                        group_by.push(key);
                    }
                    column
                };
                if let Some(gb_exprs) = &select.group_by {
                    for gb_expr in gb_exprs {
                        add_key(
                            &mut group_by,
                            self.translate_expression(gb_expr, table_alias)?,
                        );
                    }
                }
                // The keys the GROUP BY lists: what a non-aggregate SELECT
                // item may read (a part of it that is a key reads the key).
                let grouping_scope = HavingScope::new(&group_by, None);
                let grouping_keys: HashSet<String> = group_by
                    .iter()
                    .map(crate::query::planner::common::expression_to_string)
                    .collect();

                // The Aggregate outputs each key in a column named after its
                // expression and each aggregate in a column named after its
                // alias (or its text): the Return above it reads those and
                // names them after the SELECT alias, or else the column's name
                // (`gender` for `g.gender`, `count(*)` for `COUNT(*)`).
                // A grouping key a SELECT item reads (an item, or a part of
                // one outside its aggregates). With an explicit GROUP BY it
                // reads grouping keys only (ISO/IEC 9075-2: it is
                // functionally dependent on them), a key itself, an
                // expression of keys or a constant; reading another column,
                // it would split the groups the GROUP BY makes.
                let check_key = |key: &LogicalExpression| -> Result<()> {
                    if select.group_by.is_none() {
                        return Ok(());
                    }
                    let mut read = HashSet::new();
                    collect_expression_variables(&grouping_scope.resolve(key.clone()), &mut read);
                    match read
                        .iter()
                        .filter(|name| !grouping_keys.contains(*name))
                        .min()
                    {
                        Some(column) => Err(Error::from(QueryError::new(
                            QueryErrorKind::Semantic,
                            format!(
                                "SELECT item {} reads {column}, which is neither \
                                 in GROUP BY nor in an aggregate: add it to GROUP \
                                 BY or aggregate it",
                                crate::query::planner::common::expression_to_string(key)
                            ),
                        ))),
                        None => Ok(()),
                    }
                };
                let mut return_items = Vec::with_capacity(items.len());
                for item in items {
                    let column = match &item.expression {
                        ast::Expression::FunctionCall {
                            name,
                            args,
                            distinct,
                        } if is_aggregate_function(name) => {
                            let agg_fn = AggregateFunction::from_name(name).expect(
                                "aggregate function validated by is_aggregate_function guard",
                            );
                            let mut aggregate = self.translate_aggregate(
                                name,
                                agg_fn,
                                args,
                                *distinct,
                                item.alias.clone(),
                                table_alias,
                            )?;
                            let column = aggregate.alias.clone().unwrap_or_else(|| {
                                crate::query::planner::common::aggregate_column_name(&aggregate)
                            });
                            aggregate.alias = Some(column.clone());
                            aggregates.push(aggregate);
                            column
                        }
                        // An expression over aggregates (`COUNT(*) + 1`,
                        // `ABS(MIN(x))`, a CASE over them): its aggregates
                        // join the Aggregate under their text, and every
                        // other part of it is a grouping key or a constant.
                        expression if first_aggregate(expression).is_some() => {
                            let over = self.translate_over_aggregates(
                                expression,
                                table_alias,
                                &mut aggregates,
                                &|aggregate, _| {
                                    crate::query::planner::common::aggregate_column_name(aggregate)
                                },
                                &mut |part| {
                                    let key = self.translate_expression(part, table_alias)?;
                                    let mut read = HashSet::new();
                                    collect_expression_variables(&key, &mut read);
                                    if read.is_empty() {
                                        return Ok(key);
                                    }
                                    check_key(&key)?;
                                    Ok(LogicalExpression::Variable(add_key(&mut group_by, key)))
                                },
                            )?;
                            let name = crate::query::planner::common::expression_to_string(&over);
                            return_items.push(ReturnItem {
                                expression: over,
                                alias: Some(item.alias.clone().unwrap_or(name)),
                            });
                            continue;
                        }
                        // A non-aggregate SELECT item is a grouping key (see
                        // `check_key`).
                        _ => {
                            let key = self.translate_expression(&item.expression, table_alias)?;
                            check_key(&key)?;
                            add_key(&mut group_by, key)
                        }
                    };
                    return_items.push(ReturnItem {
                        expression: LogicalExpression::Variable(column.clone()),
                        alias: Some(item.alias.clone().unwrap_or(column)),
                    });
                }

                // `SELECT age AS y, COUNT(*) AS age`: the key has the column `age`.
                let is_key = |column: &str| key_columns.contains(column);
                name_aggregates_apart(
                    &mut return_items,
                    &mut aggregates,
                    &|place| {
                        matches!(&items[place].expression,
                            ast::Expression::FunctionCall { name, .. } if is_aggregate_function(name))
                    },
                    &is_key,
                    &is_key,
                );

                // Translate HAVING clause, extracting any inline aggregate
                // calls (e.g. COUNT(*) > 0) into the aggregates list so the
                // Aggregate operator can evaluate them.
                let having = if let Some(having_expr) = &select.having {
                    Some(self.translate_over_aggregates(
                        having_expr,
                        table_alias,
                        &mut aggregates,
                        &|_, index| format!("_having_agg_{index}"),
                        &mut |part| self.translate_expression(part, table_alias),
                    )?)
                } else {
                    None
                };

                plan = LogicalOperator::Aggregate(AggregateOp {
                    group_by,
                    aggregates,
                    input: Box::new(plan),
                    having,
                });
                plan = wrap_return(plan, return_items, false);
            } else {
                // Non-aggregate outer SELECT: merge with COLUMNS into a single Return.
                // Translate each outer SELECT item by resolving column aliases back to
                // their graph-level expressions (from the COLUMNS clause), producing a
                // single Return that operates directly on graph variables.
                let return_items: Vec<ReturnItem> = items
                    .iter()
                    .map(|item| {
                        let expr = self.translate_sql_expression(
                            &item.expression,
                            table_alias,
                            &column_map,
                        )?;
                        let alias = item.alias.clone().or_else(|| {
                            // Derive alias from the expression: use the column alias
                            // for bare variable references, the property name for
                            // table-qualified references.
                            match &item.expression {
                                ast::Expression::Variable(name) => Some(name.clone()),
                                ast::Expression::PropertyAccess { variable, property }
                                    if table_alias.is_some_and(|a| a == variable) =>
                                {
                                    Some(property.clone())
                                }
                                _ => None,
                            }
                        });
                        Ok(ReturnItem {
                            expression: expr,
                            alias,
                        })
                    })
                    .collect::<Result<_>>()?;
                plan = wrap_return(plan, return_items, false);
            }
        } else {
            // SELECT * or no explicit outer SELECT: just use COLUMNS directly
            plan = self.translate_columns(columns, plan)?;
        }

        // 7b. Deferred ORDER BY for aggregate queries.
        // Applied after Aggregate so that output aliases (e.g., `cnt`) are resolvable.
        if is_aggregate_query && let Some(order_by) = &select.order_by {
            let (returned, group_by, pattern) = match &plan {
                LogicalOperator::Return(ret) => match ret.input.as_ref() {
                    LogicalOperator::Aggregate(aggregate) => (
                        ret.items.as_slice(),
                        aggregate.group_by.as_slice(),
                        match aggregate.input.as_ref() {
                            LogicalOperator::Return(columns) if aggregate.group_by.is_empty() => {
                                columns.input.bound_variables(None)
                            }
                            _ => None,
                        },
                    ),
                    _ => (&[][..], &[][..], None),
                },
                _ => (&[][..], &[][..], None),
            };
            let is_returned = |name: &str| {
                returned
                    .iter()
                    .any(|item| item.alias.as_deref() == Some(name))
            };
            // The SELECT's name for the group column `name`: the sort reads what is returned
            let returned_as = |name: String| {
                returned
                    .iter()
                    .find(|item| {
                        matches!(&item.expression, LogicalExpression::Variable(v) if *v == name)
                    })
                    .and_then(|item| item.alias.clone())
                    .or_else(|| (!is_returned(&name)).then_some(name))
            };
            // The grouping key that is `variable.property`, or the COLUMNS column of it,
            // unless another column has the variable's name, which the key means then.
            let grouped_column = |variable: &str, property: &str| {
                let another = column_map.get(variable).is_some_and(
                    |column| !matches!(column, ast::Expression::Variable(name) if name == variable),
                );
                group_by.iter().find_map(|key| match key {
                    LogicalExpression::Property {
                        variable: v,
                        property: p,
                    } if v == variable && p == property => {
                        Some(crate::query::planner::common::expression_to_string(key))
                    }
                    LogicalExpression::Variable(column)
                        if !another
                            && matches!(column_map.get(column.as_str()),
                                Some(ast::Expression::PropertyAccess { variable: v, property: p })
                                    if v == variable && p == property) =>
                    {
                        Some(column.clone())
                    }
                    _ => None,
                })
            };
            // Without groups there is one row, in order by any property of the pattern
            let orders_one_row = |key: &LogicalExpression| {
                group_by.is_empty()
                    && matches!(key, LogicalExpression::Property { variable, .. }
                        if pattern.as_ref().is_some_and(|names| names.contains(variable)))
            };
            let keys: Vec<SortKey> = order_by
                .iter()
                .map(|item| {
                    // After aggregation, ORDER BY references the output columns
                    // (e.g., `cnt`, `source`, `g.source`). We must NOT resolve
                    // through column_map because that maps back to graph-level
                    // expressions (e.g., `a.name`) which no longer exist after
                    // the Aggregate operator. A key that repeats a grouped
                    // column's property (`a.name` of `COLUMNS (a.name AS who)`)
                    // reads that column.
                    let mut expression =
                        self.translate_expression(&item.expression, table_alias)?;
                    let column = match &expression {
                        LogicalExpression::Property { variable, property } => {
                            grouped_column(variable, property)
                        }
                        LogicalExpression::Variable(name) if !is_returned(name) => {
                            Some(name.clone())
                        }
                        _ => None,
                    };
                    if let Some(name) = column.and_then(returned_as) {
                        expression = LogicalExpression::Variable(name);
                    }
                    Ok(SortKey {
                        expression,
                        order: match item.direction {
                            ast::SortDirection::Asc => SortOrder::Ascending,
                            ast::SortDirection::Desc => SortOrder::Descending,
                        },
                        nulls: None,
                    })
                })
                .filter(|key: &Result<SortKey>| {
                    !key.as_ref()
                        .is_ok_and(|key| orders_one_row(&key.expression))
                })
                .collect::<Result<_>>()?;

            if !keys.is_empty() {
                plan = wrap_sort(plan, keys);
            }
        }

        // 8. SELECT DISTINCT → wrap with Distinct operator (it keeps the
        // order of the sorted rows)
        if select.distinct {
            plan = LogicalOperator::Distinct(DistinctOp {
                input: Box::new(plan),
                columns: DistinctColumns::All,
            });
        }

        // 9. OFFSET and LIMIT of a grouping or DISTINCT query (see step 4-5)
        if !cut_below_projection {
            plan = wrap_offset_and_limit(plan, select)?;
        }

        Ok(LogicalPlan::new(plan))
    }

    // ==================== CALL Translation ====================

    fn translate_call(&self, query: &ast::CallQuery) -> Result<LogicalPlan> {
        let call = &query.call;
        let arguments = call
            .arguments
            .iter()
            .map(|a| self.translate_expression(a, None))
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

        // Apply WHERE filter on yielded rows
        if let Some(where_clause) = &call.where_clause {
            let predicate = self.translate_expression(&where_clause.expression, None)?;
            plan = wrap_filter(plan, predicate);
        }

        if let Some(order_by) = &query.order_by {
            let keys = order_by
                .items
                .iter()
                .map(|item| {
                    Ok(SortKey {
                        expression: self.translate_expression(&item.expression, None)?,
                        order: match item.order {
                            ast::GqlSortOrder::Asc => SortOrder::Ascending,
                            ast::GqlSortOrder::Desc => SortOrder::Descending,
                        },
                        nulls: None,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            plan = wrap_sort(plan, keys);
        }
        // A LIMIT counts as a SELECT's does: a number, or a parameter filled in before planning.
        if let Some(limit) = &query.limit {
            plan = wrap_limit(plan, row_count(limit, "LIMIT")?);
        }

        Ok(LogicalPlan::new(plan))
    }

    // ==================== MATCH Translation ====================

    // ==================== COLUMNS Translation ====================

    /// Refuses an aggregate in a column of COLUMNS: COLUMNS gives a row per
    /// match and cannot aggregate them, which the outer SELECT does (`SELECT
    /// COUNT(*) FROM GRAPH_TABLE (...)`). Checked before the outer SELECT is
    /// translated, as a SELECT that names columns merges COLUMNS into its own
    /// projection (where the aggregate got the GQL hint about RETURN and
    /// WITH); a column with an aggregate returned null on every row before.
    ///
    /// # Errors
    ///
    /// A semantic error (42000) that names the aggregate and the column.
    fn reject_column_aggregates(columns: &ast::ColumnsClause) -> Result<()> {
        for col in &columns.items {
            if let Some(aggregate) = first_aggregate(&col.expression) {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Semantic,
                    format!(
                        "aggregate {aggregate} in the COLUMNS of GRAPH_TABLE (column \
                         '{}'): COLUMNS gives one row per match and cannot aggregate the \
                         matches; aggregate in the outer SELECT instead, as in \
                         SELECT {aggregate}(...) FROM GRAPH_TABLE (...)",
                        col.alias
                    ),
                )));
            }
        }
        Ok(())
    }

    /// Translates the COLUMNS of `GRAPH_TABLE`: one row per match of its
    /// pattern (the caller ran [`Self::reject_column_aggregates`]).
    fn translate_columns(
        &self,
        columns: &ast::ColumnsClause,
        input: LogicalOperator,
    ) -> Result<LogicalOperator> {
        let items: Vec<ReturnItem> = columns
            .items
            .iter()
            .map(|col| {
                Ok(ReturnItem {
                    expression: self.translate_expression(&col.expression, None)?,
                    alias: Some(col.alias.clone()),
                })
            })
            .collect::<Result<_>>()?;

        Ok(wrap_return(input, items, false))
    }

    // ==================== Expression Translation ====================

    /// Translates an aggregate call `name(args)` of `function`: its value
    /// (none for `COUNT(*)`), the independent value of a binary set function
    /// (`COVAR_SAMP(y, x)`, ISO/IEC 9075-2 <binary set function>), the
    /// percentile of `PERCENTILE_DISC(x, p)` and `PERCENTILE_CONT(x, p)`, and
    /// the separator of `LISTAGG(x, s)` (`,` by default) and
    /// `GROUP_CONCAT(x, s)`, as the GQL translator reads them. The arguments
    /// read the COLUMNS of `GRAPH_TABLE (...) AS table_alias`, qualified
    /// (`AVG(g.birthday)`) or not.
    fn translate_aggregate(
        &self,
        name: &str,
        function: AggregateFunction,
        args: &[ast::Expression],
        distinct: bool,
        alias: Option<String>,
        table_alias: Option<&str>,
    ) -> Result<AggregateExpr> {
        crate::query::functions::check_aggregate_call(name, function, args.len())?;
        let expression = match args.first() {
            None => None,
            Some(argument) => Some(self.translate_expression(argument, table_alias)?),
        };
        // COUNT(expr) should skip NULLs, unlike COUNT(*)
        let function = if function == AggregateFunction::Count && expression.is_some() {
            AggregateFunction::CountNonNull
        } else {
            function
        };
        let second = args.get(1);
        let expression2 = if is_binary_set_function(function) {
            second
                .map(|argument| self.translate_expression(argument, table_alias))
                .transpose()?
        } else {
            None
        };
        let percentile = matches!(
            function,
            AggregateFunction::PercentileDisc | AggregateFunction::PercentileCont
        )
        .then(|| second.map(|argument| self.translate_expression(argument, table_alias)))
        .flatten()
        .transpose()?;
        let separator = if function == AggregateFunction::GroupConcat {
            match second {
                Some(ast::Expression::Literal(ast::Literal::String(separator))) => {
                    Some(separator.clone())
                }
                _ if name.eq_ignore_ascii_case("LISTAGG") => Some(",".to_string()),
                _ => None,
            }
        } else {
            None
        };
        Ok(AggregateExpr {
            function,
            expression,
            expression2,
            distinct,
            alias,
            percentile,
            separator,
            keep_nulls: false,
        })
    }

    /// Translates `expr`, which may call aggregates anywhere inside it (under
    /// an operator, as a function's argument, in a CASE or a list), for the
    /// rows the Aggregate gives (ISO/IEC 9075-2: a <value expression> over
    /// <set function specification>s, in the select list and in HAVING).
    /// Each aggregate call joins `aggregates` under the column `name` gives
    /// it (a call already there under that name is reused) and reads that
    /// column; a part without an aggregate is translated by `leaf`.
    ///
    /// For HAVING, `COUNT(*) > 0` becomes `Variable("_having_agg_0") > 0`, and
    /// the rest reads the output of the Aggregate: its keys, named after the
    /// COLUMNS they are (`gender` or `g.gender`), and its aggregates, named
    /// after their aliases (`cnt`). It extracted aggregates under operators
    /// only, and so refused `ABS(MIN(x))` and a CASE over aggregates.
    fn translate_over_aggregates(
        &self,
        expr: &ast::Expression,
        table_alias: Option<&str>,
        aggregates: &mut Vec<AggregateExpr>,
        name: &dyn Fn(&AggregateExpr, usize) -> String,
        leaf: &mut dyn FnMut(&ast::Expression) -> Result<LogicalExpression>,
    ) -> Result<LogicalExpression> {
        if first_aggregate(expr).is_none() {
            return leaf(expr);
        }
        match expr {
            ast::Expression::FunctionCall {
                name: function,
                args,
                distinct,
            } if is_aggregate_function(function) => {
                let agg_fn = AggregateFunction::from_name(function)
                    .expect("validated by is_aggregate_function");
                let mut aggregate =
                    self.translate_aggregate(function, agg_fn, args, *distinct, None, table_alias)?;
                let column = name(&aggregate, aggregates.len());
                if !aggregates
                    .iter()
                    .any(|known| known.alias.as_deref() == Some(column.as_str()))
                {
                    aggregate.alias = Some(column.clone());
                    aggregates.push(aggregate);
                }
                Ok(LogicalExpression::Variable(column))
            }
            ast::Expression::FunctionCall {
                name: function,
                args,
                distinct,
            } => {
                let mut translated = Vec::with_capacity(args.len());
                for arg in args {
                    translated.push(self.translate_over_aggregates(
                        arg,
                        table_alias,
                        aggregates,
                        name,
                        leaf,
                    )?);
                }
                resolve_call(function, translated, *distinct)
            }
            ast::Expression::Binary { left, op, right } => {
                let left =
                    self.translate_over_aggregates(left, table_alias, aggregates, name, leaf)?;
                let right =
                    self.translate_over_aggregates(right, table_alias, aggregates, name, leaf)?;
                Ok(LogicalExpression::Binary {
                    left: Box::new(left),
                    op: self.translate_binary_op(*op)?,
                    right: Box::new(right),
                })
            }
            ast::Expression::Unary { op, operand } => {
                let operand =
                    self.translate_over_aggregates(operand, table_alias, aggregates, name, leaf)?;
                Ok(LogicalExpression::Unary {
                    op: self.translate_unary_op(*op)?,
                    operand: Box::new(operand),
                })
            }
            ast::Expression::Case {
                input,
                whens,
                else_clause,
            } => {
                let operand = match input {
                    Some(input) => Some(Box::new(self.translate_over_aggregates(
                        input,
                        table_alias,
                        aggregates,
                        name,
                        leaf,
                    )?)),
                    None => None,
                };
                let mut when_clauses = Vec::with_capacity(whens.len());
                for (condition, result) in whens {
                    when_clauses.push((
                        self.translate_over_aggregates(
                            condition,
                            table_alias,
                            aggregates,
                            name,
                            leaf,
                        )?,
                        self.translate_over_aggregates(
                            result,
                            table_alias,
                            aggregates,
                            name,
                            leaf,
                        )?,
                    ));
                }
                let else_clause = match else_clause {
                    Some(otherwise) => Some(Box::new(self.translate_over_aggregates(
                        otherwise,
                        table_alias,
                        aggregates,
                        name,
                        leaf,
                    )?)),
                    None => None,
                };
                Ok(LogicalExpression::Case {
                    operand,
                    when_clauses,
                    else_clause,
                })
            }
            ast::Expression::List(items) => {
                let mut translated = Vec::with_capacity(items.len());
                for item in items {
                    translated.push(self.translate_over_aggregates(
                        item,
                        table_alias,
                        aggregates,
                        name,
                        leaf,
                    )?);
                }
                Ok(LogicalExpression::List(translated))
            }
            // `first_aggregate` finds aggregates in the kinds above only.
            _ => leaf(expr),
        }
    }

    /// Translates a SQL-level expression (WHERE, ORDER BY) that references output columns.
    ///
    /// When the expression references `g.age` (table alias + column name), this resolves
    /// the column alias back to the original graph expression from the COLUMNS clause
    /// (e.g., `n.age`). This ensures the binder can validate the expression.
    fn translate_sql_expression(
        &self,
        expr: &ast::Expression,
        table_alias: Option<&str>,
        column_map: &hashbrown::HashMap<&str, &ast::Expression>,
    ) -> Result<LogicalExpression> {
        match expr {
            ast::Expression::Literal(lit) => self.translate_literal(lit),
            ast::Expression::Variable(name) => {
                // Check if this variable name is a column alias
                if let Some(original_expr) = column_map.get(name.as_str()) {
                    return self.translate_expression(original_expr, None);
                }
                Ok(LogicalExpression::Variable(name.clone()))
            }
            ast::Expression::Parameter(name) => Ok(LogicalExpression::Parameter(name.clone())),
            ast::Expression::PropertyAccess { variable, property } => {
                // If `variable` is the table alias, resolve `property` as a column alias
                if let Some(alias) = table_alias
                    && variable == alias
                {
                    if let Some(original_expr) = column_map.get(property.as_str()) {
                        return self.translate_expression(original_expr, None);
                    }
                    // Column not found in COLUMNS clause - use as variable reference
                    return Ok(LogicalExpression::Variable(property.clone()));
                }
                Ok(LogicalExpression::Property {
                    variable: variable.clone(),
                    property: property.clone(),
                })
            }
            ast::Expression::Binary { left, op, right } => {
                let left_expr = self.translate_sql_expression(left, table_alias, column_map)?;
                let right_expr = self.translate_sql_expression(right, table_alias, column_map)?;
                let binary_op = self.translate_binary_op(*op)?;
                Ok(LogicalExpression::Binary {
                    left: Box::new(left_expr),
                    op: binary_op,
                    right: Box::new(right_expr),
                })
            }
            ast::Expression::Unary { op, operand } => {
                let operand_expr =
                    self.translate_sql_expression(operand, table_alias, column_map)?;
                let unary_op = self.translate_unary_op(*op)?;
                Ok(LogicalExpression::Unary {
                    op: unary_op,
                    operand: Box::new(operand_expr),
                })
            }
            ast::Expression::FunctionCall {
                name,
                args,
                distinct,
            } => {
                if let Some(call) = self.graph.group_path_call(name, args, *distinct) {
                    return call;
                }

                let translated_args: Vec<LogicalExpression> = args
                    .iter()
                    .map(|a| self.translate_sql_expression(a, table_alias, column_map))
                    .collect::<Result<_>>()?;
                resolve_call(name, translated_args, *distinct)
            }
            ast::Expression::Case {
                input,
                whens,
                else_clause,
            } => {
                let operand = input
                    .as_ref()
                    .map(|e| self.translate_sql_expression(e, table_alias, column_map))
                    .transpose()?
                    .map(Box::new);

                let when_clauses: Vec<(LogicalExpression, LogicalExpression)> = whens
                    .iter()
                    .map(|(w, t)| {
                        Ok((
                            self.translate_sql_expression(w, table_alias, column_map)?,
                            self.translate_sql_expression(t, table_alias, column_map)?,
                        ))
                    })
                    .collect::<Result<_>>()?;

                let else_result = else_clause
                    .as_ref()
                    .map(|e| self.translate_sql_expression(e, table_alias, column_map))
                    .transpose()?
                    .map(Box::new);

                Ok(LogicalExpression::Case {
                    operand,
                    when_clauses,
                    else_clause: else_result,
                })
            }
            _ => self.translate_expression(expr, table_alias),
        }
    }

    /// Translates a GQL AST expression to a logical expression.
    ///
    /// Used for COLUMNS clause expressions (graph-level, no table alias resolution).
    fn translate_expression(
        &self,
        expr: &ast::Expression,
        table_alias: Option<&str>,
    ) -> Result<LogicalExpression> {
        match expr {
            ast::Expression::Literal(lit) => self.translate_literal(lit),
            ast::Expression::Variable(name) => Ok(LogicalExpression::Variable(name.clone())),
            ast::Expression::Parameter(name) => Ok(LogicalExpression::Parameter(name.clone())),
            ast::Expression::PropertyAccess { variable, property } => {
                // Check if the variable is a table alias (SQL qualification).
                if let Some(alias) = table_alias
                    && variable == alias
                {
                    return Ok(LogicalExpression::Variable(property.clone()));
                }
                // Otherwise it's a graph property access (e.g., `a.name` inside COLUMNS)
                Ok(LogicalExpression::Property {
                    variable: variable.clone(),
                    property: property.clone(),
                })
            }
            ast::Expression::Binary { left, op, right } => {
                let left_expr = self.translate_expression(left, table_alias)?;
                let right_expr = self.translate_expression(right, table_alias)?;
                let binary_op = self.translate_binary_op(*op)?;

                Ok(LogicalExpression::Binary {
                    left: Box::new(left_expr),
                    op: binary_op,
                    right: Box::new(right_expr),
                })
            }
            ast::Expression::Unary { op, operand } => {
                let operand_expr = self.translate_expression(operand, table_alias)?;
                let unary_op = self.translate_unary_op(*op)?;

                Ok(LogicalExpression::Unary {
                    op: unary_op,
                    operand: Box::new(operand_expr),
                })
            }
            ast::Expression::FunctionCall {
                name,
                args,
                distinct,
            } => {
                if let Some(call) = self.graph.group_path_call(name, args, *distinct) {
                    return call;
                }

                let translated_args: Vec<LogicalExpression> = args
                    .iter()
                    .map(|a| self.translate_expression(a, table_alias))
                    .collect::<Result<_>>()?;

                resolve_call(name, translated_args, *distinct)
            }
            ast::Expression::List(items) => {
                let translated: Vec<LogicalExpression> = items
                    .iter()
                    .map(|i| self.translate_expression(i, table_alias))
                    .collect::<Result<_>>()?;

                Ok(LogicalExpression::List(translated))
            }
            ast::Expression::Case {
                input,
                whens,
                else_clause,
            } => {
                let operand = input
                    .as_ref()
                    .map(|e| self.translate_expression(e, table_alias))
                    .transpose()?
                    .map(Box::new);

                let when_clauses: Vec<(LogicalExpression, LogicalExpression)> = whens
                    .iter()
                    .map(|(w, t)| {
                        Ok((
                            self.translate_expression(w, table_alias)?,
                            self.translate_expression(t, table_alias)?,
                        ))
                    })
                    .collect::<Result<_>>()?;

                let else_result = else_clause
                    .as_ref()
                    .map(|e| self.translate_expression(e, table_alias))
                    .transpose()?
                    .map(Box::new);

                Ok(LogicalExpression::Case {
                    operand,
                    when_clauses,
                    else_clause: else_result,
                })
            }
            ast::Expression::Map(entries) => {
                let entries = entries
                    .iter()
                    .map(|(k, v)| Ok((k.clone(), self.translate_expression(v, table_alias)?)))
                    .collect::<Result<Vec<_>>>()?;
                Ok(LogicalExpression::Map(entries))
            }
            ast::Expression::ExistsSubquery { .. } => Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                "EXISTS subquery not supported in SQL/PGQ",
            ))),
            ast::Expression::CountSubquery { .. } => Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                "COUNT subquery not supported in SQL/PGQ",
            ))),
            ast::Expression::ValueSubquery { .. } => Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                "VALUE subquery not supported in SQL/PGQ",
            ))),
            ast::Expression::IndexAccess { base, index } => {
                let base_expr = self.translate_expression(base, table_alias)?;
                let index_expr = self.translate_expression(index, table_alias)?;
                Ok(LogicalExpression::IndexAccess {
                    base: Box::new(base_expr),
                    index: Box::new(index_expr),
                })
            }
            ast::Expression::MapAccess { base, key } => {
                super::common::map_access(self.translate_expression(base, table_alias)?, key)
            }
            ast::Expression::SliceAccess { base, start, end } => {
                let base_expr = self.translate_expression(base, table_alias)?;
                let start_expr = start
                    .as_ref()
                    .map(|s| self.translate_expression(s, table_alias))
                    .transpose()?
                    .map(Box::new);
                let end_expr = end
                    .as_ref()
                    .map(|e| self.translate_expression(e, table_alias))
                    .transpose()?
                    .map(Box::new);
                Ok(LogicalExpression::SliceAccess {
                    base: Box::new(base_expr),
                    start: start_expr,
                    end: end_expr,
                })
            }
            ast::Expression::LetIn { .. }
            | ast::Expression::ListComprehension { .. }
            | ast::Expression::ListPredicate { .. }
            | ast::Expression::Reduce { .. } => Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                "This expression type is not supported in SQL/PGQ",
            ))),
        }
    }

    fn translate_literal(&self, lit: &ast::Literal) -> Result<LogicalExpression> {
        let value = match lit {
            ast::Literal::Null => Value::Null,
            ast::Literal::Bool(b) => Value::Bool(*b),
            ast::Literal::Integer(i) => Value::Int64(*i),
            ast::Literal::Float(f) => Value::Float64(*f),
            ast::Literal::Decimal(d) => Value::Decimal(*d),
            ast::Literal::String(s) => Value::from(s.as_str()),
            // SQL/PGQ's own expressions have none of these; those in the
            // pattern of a GRAPH_TABLE go through GQL's translator.
            ast::Literal::Date(_)
            | ast::Literal::Time(_)
            | ast::Literal::Duration(_)
            | ast::Literal::Datetime(_)
            | ast::Literal::ZonedDatetime(_)
            | ast::Literal::ZonedTime(_) => {
                return Err(Error::Internal(format!(
                    "a temporal literal in a parsed SQL/PGQ statement: {lit:?}"
                )));
            }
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
            ast::BinaryOp::Like => BinaryOp::Like,
            ast::BinaryOp::In => BinaryOp::In,
            ast::BinaryOp::StartsWith => BinaryOp::StartsWith,
            ast::BinaryOp::EndsWith => BinaryOp::EndsWith,
            ast::BinaryOp::Contains => BinaryOp::Contains,
            // The SQL/PGQ parser has no `=~`; the AST it shares with GQL does.
            ast::BinaryOp::RegexMatch => BinaryOp::Regex,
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

    // ==================== DDL Translation ====================

    /// A node table becomes a node type, an edge table an edge type between
    /// the node types its two `REFERENCES` columns name; the session declares
    /// them, a closed graph type of them and the graph.
    fn translate_create_property_graph(
        &self,
        cpg: &ast::CreatePropertyGraphStatement,
    ) -> Result<LogicalPlan> {
        let semantic =
            |message: String| Error::from(QueryError::new(QueryErrorKind::Semantic, message));
        let mut tables: HashSet<&str> = HashSet::new();
        for name in cpg
            .node_tables
            .iter()
            .map(|t| t.name.as_str())
            .chain(cpg.edge_tables.iter().map(|t| t.name.as_str()))
        {
            if !tables.insert(name) {
                return Err(semantic(format!(
                    "Table '{name}' is defined twice in property graph '{}'",
                    cpg.name
                )));
            }
        }
        let columns = |table: &str, columns: &[ast::ColumnDefinition]| {
            let mut names = HashSet::new();
            columns
                .iter()
                .map(|column| {
                    if !names.insert(column.name.as_str()) {
                        return Err(semantic(format!(
                            "Column '{}' is defined twice in table '{table}'",
                            column.name
                        )));
                    }
                    Ok(PropertyGraphColumn {
                        name: column.name.clone(),
                        data_type: property_type(&column.data_type),
                        primary_key: column.primary_key,
                        references: column.references.is_some(),
                    })
                })
                .collect::<Result<Vec<_>>>()
        };

        let mut node_tables = Vec::new();
        for table in &cpg.node_tables {
            if let Some(column) = table.columns.iter().find(|c| c.references.is_some()) {
                return Err(semantic(format!(
                    "Node table '{}': column '{}' references a table, which only the source \
                     and the target of an edge table do",
                    table.name, column.name
                )));
            }
            node_tables.push(PropertyGraphNodeTable {
                name: table.name.clone(),
                columns: columns(&table.name, &table.columns)?,
            });
        }

        let node_table = |name: &str| cpg.node_tables.iter().find(|t| t.name == name);
        let mut edge_tables = Vec::new();
        for table in &cpg.edge_tables {
            let references: Vec<_> = table
                .columns
                .iter()
                .filter_map(|c| c.references.as_ref().map(|r| (c, r)))
                .collect();
            if references.len() != 2 {
                return Err(semantic(format!(
                    "Edge table '{}' needs two columns that reference node tables, its source \
                     and its target (REFERENCES table(column)); it has {}",
                    table.name,
                    references.len()
                )));
            }
            for (column, reference) in &references {
                let Some(target) = node_table(&reference.table) else {
                    return Err(Error::from(QueryError::invalid_reference(format!(
                        "Edge table '{}': column '{}' references '{}', which is no node table \
                         of property graph '{}'",
                        table.name, column.name, reference.table, cpg.name
                    ))));
                };
                if !target.columns.iter().any(|c| c.name == reference.column) {
                    return Err(Error::from(QueryError::invalid_reference(format!(
                        "Edge table '{}': column '{}' references '{}({})', a column node table \
                         '{}' does not have",
                        table.name, column.name, reference.table, reference.column, reference.table
                    ))));
                }
            }
            if let Some(column) = table.columns.iter().find(|c| c.primary_key) {
                return Err(Error::from(QueryError::unsupported(format!(
                    "Edge table '{}': a PRIMARY KEY on an edge table (column '{}') is not \
                     supported; an edge is identified by its endpoints",
                    table.name, column.name
                ))));
            }
            edge_tables.push(PropertyGraphEdgeTable {
                name: table.name.clone(),
                columns: columns(&table.name, &table.columns)?,
                source_table: references[0].1.table.clone(),
                target_table: references[1].1.table.clone(),
            });
        }

        Ok(LogicalPlan::new(LogicalOperator::CreatePropertyGraph(
            CreatePropertyGraphOp {
                name: cpg.name.clone(),
                or_replace: cpg.or_replace,
                if_not_exists: cpg.if_not_exists,
                node_tables,
                edge_tables,
            },
        )))
    }
}

/// The property type of a column of SQL type `data_type`. Grafeo has one
/// integer, one float and an unbounded string, so `INT` is an `INT64`,
/// `FLOAT` a `FLOAT64` and `VARCHAR(n)` a `STRING`, its length not checked.
fn property_type(data_type: &ast::SqlDataType) -> crate::catalog::PropertyDataType {
    use crate::catalog::PropertyDataType;

    match data_type {
        ast::SqlDataType::Bigint | ast::SqlDataType::Int => PropertyDataType::Int64,
        ast::SqlDataType::Varchar(_) => PropertyDataType::String,
        ast::SqlDataType::Boolean => PropertyDataType::Bool,
        ast::SqlDataType::Float | ast::SqlDataType::Double => PropertyDataType::Float64,
        ast::SqlDataType::Timestamp => PropertyDataType::Timestamp,
        ast::SqlDataType::Decimal(decimal_type) => PropertyDataType::Decimal(*decimal_type),
        ast::SqlDataType::Date => PropertyDataType::Date,
        ast::SqlDataType::Time => PropertyDataType::Time,
    }
}

/// Wraps `plan` in the OFFSET (a Skip) and then the LIMIT of `select`.
///
/// # Errors
///
/// Returns an error when a count does not fit in `usize`.
fn wrap_offset_and_limit(
    mut plan: LogicalOperator,
    select: &ast::SelectStatement,
) -> Result<LogicalOperator> {
    if let Some(offset) = &select.offset {
        plan = wrap_skip(plan, row_count(offset, "OFFSET")?);
    }
    if let Some(limit) = &select.limit {
        plan = wrap_limit(plan, row_count(limit, "LIMIT")?);
    }
    Ok(plan)
}

/// The count of an `OFFSET` or `LIMIT` (`clause`): a number this platform can count, or a
/// parameter, which planning fills in and checks (see `CountExpr`).
fn row_count(value: &ast::RowCount, clause: &str) -> Result<CountExpr> {
    match value {
        ast::RowCount::Literal(value) => {
            usize::try_from(*value)
                .map(CountExpr::Literal)
                .map_err(|_| {
                    Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        format!("{clause} {value} is larger than this platform can count"),
                    ))
                })
        }
        ast::RowCount::Parameter(name) => Ok(CountExpr::Parameter(name.clone())),
    }
}

/// The name of the first aggregate function `expr` calls, as written.
fn first_aggregate(expr: &ast::Expression) -> Option<&str> {
    match expr {
        ast::Expression::FunctionCall { name, args, .. } => {
            if is_aggregate_function(name) {
                Some(name)
            } else {
                args.iter().find_map(first_aggregate)
            }
        }
        ast::Expression::Binary { left, right, .. } => {
            first_aggregate(left).or_else(|| first_aggregate(right))
        }
        ast::Expression::Unary { operand, .. } => first_aggregate(operand),
        ast::Expression::Case {
            input,
            whens,
            else_clause,
        } => input
            .as_deref()
            .and_then(first_aggregate)
            .or_else(|| {
                whens.iter().find_map(|(condition, result)| {
                    first_aggregate(condition).or_else(|| first_aggregate(result))
                })
            })
            .or_else(|| else_clause.as_deref().and_then(first_aggregate)),
        ast::Expression::List(items) => items.iter().find_map(first_aggregate),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::plan::{BuiltinFunction, ExpandDirection, ExpandOp};

    /// [`super::translate`] under the default parse limits.
    fn translate(query: &str) -> Result<LogicalPlan> {
        super::translate(
            query,
            &grafeo_adapters::query::limits::ParseLimits::default(),
        )
    }

    #[test]
    fn test_translate_basic_node_query() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (n:Person)
                COLUMNS (n.name AS name)
            )",
        )
        .unwrap();

        // Return → NodeScan
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return, got {:?}", plan.root);
        };
        assert_eq!(ret.items.len(), 1);
        assert_eq!(ret.items[0].alias.as_deref(), Some("name"));

        let LogicalOperator::NodeScan(scan) = ret.input.as_ref() else {
            panic!("Expected NodeScan");
        };
        assert_eq!(scan.variable, "n");
        assert_eq!(scan.label.as_deref(), Some("Person"));
    }

    #[test]
    fn test_translate_relationship_pattern() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person)-[e:KNOWS]->(b:Person)
                COLUMNS (a.name AS person, b.name AS friend)
            )",
        )
        .unwrap();

        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return");
        };
        assert_eq!(ret.items.len(), 2);
    }

    #[test]
    fn test_translate_where_with_table_alias() {
        let plan = translate(
            "SELECT g.person FROM GRAPH_TABLE (
                MATCH (a:Person)
                COLUMNS (a.name AS person)
            ) AS g
            WHERE g.person = 'Alix'",
        )
        .unwrap();

        // Return → Filter → NodeScan (Filter is below Return)
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return at top, got {:?}", plan.root);
        };
        let LogicalOperator::Filter(filter) = ret.input.as_ref() else {
            panic!("Expected Filter below Return");
        };
        // g.person should resolve back to the original COLUMNS expression: a.name
        let LogicalExpression::Binary { left, op, right } = &filter.predicate else {
            panic!("Expected Binary predicate");
        };
        assert_eq!(*op, BinaryOp::Eq);
        assert!(
            matches!(left.as_ref(), LogicalExpression::Property { variable, property } if variable == "a" && property == "name")
        );
        assert!(
            matches!(right.as_ref(), LogicalExpression::Literal(Value::String(s)) if s.as_str() == "Alix")
        );
    }

    #[test]
    fn test_translate_order_limit_offset() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (n:Person)
                COLUMNS (n.name AS name, n.age AS age)
            )
            ORDER BY n.age DESC
            LIMIT 10
            OFFSET 5",
        )
        .unwrap();

        // Return → Limit → Skip → Sort → NodeScan
        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return at top");
        };

        let LogicalOperator::Limit(limit) = ret.input.as_ref() else {
            panic!("Expected Limit below Return");
        };
        assert_eq!(limit.count, 10);

        let LogicalOperator::Skip(skip) = limit.input.as_ref() else {
            panic!("Expected Skip");
        };
        assert_eq!(skip.count, 5);

        let LogicalOperator::Sort(sort) = skip.input.as_ref() else {
            panic!("Expected Sort");
        };
        assert_eq!(sort.keys.len(), 1);
        assert_eq!(sort.keys[0].order, SortOrder::Descending);
    }

    #[test]
    fn test_translate_incoming_edge() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person)<-[:FOLLOWS]-(b:User)
                COLUMNS (a.name AS person)
            )",
        )
        .unwrap();

        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return");
        };
        // Drill into the input to find the Expand
        fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
            match op {
                LogicalOperator::Expand(e) => Some(e),
                LogicalOperator::Filter(f) => find_expand(&f.input),
                LogicalOperator::Return(r) => find_expand(&r.input),
                _ => None,
            }
        }
        let expand = find_expand(ret.input.as_ref()).expect("Expected Expand");
        assert_eq!(expand.direction, ExpandDirection::Incoming);
    }

    #[test]
    fn test_translate_multiple_columns() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person)-[e:KNOWS]->(b:Person)
                COLUMNS (a.name AS person, e.since AS year, b.name AS friend)
            )",
        )
        .unwrap();

        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return");
        };
        assert_eq!(ret.items.len(), 3);
        assert_eq!(ret.items[0].alias.as_deref(), Some("person"));
        assert_eq!(ret.items[1].alias.as_deref(), Some("year"));
        assert_eq!(ret.items[2].alias.as_deref(), Some("friend"));
    }

    #[test]
    fn test_translate_error_on_empty_query() {
        let result = translate("SELECT FROM");
        assert!(result.is_err());
    }

    /// The first Expand in `op`, depth first.
    fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
        if let LogicalOperator::Expand(expand) = op {
            return Some(expand);
        }
        op.children().into_iter().find_map(find_expand)
    }

    #[test]
    fn test_translate_variable_length_with_path_alias() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (src:Person)-[p:KNOWS*1..5]->(dst:Person)
                COLUMNS (src.name AS source, LENGTH(p) AS distance, dst.name AS target)
            )",
        )
        .unwrap();

        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return at top");
        };
        assert_eq!(ret.items.len(), 3);
        assert_eq!(ret.items[0].alias.as_deref(), Some("source"));
        assert_eq!(ret.items[1].alias.as_deref(), Some("distance"));
        assert_eq!(ret.items[2].alias.as_deref(), Some("target"));

        // The expand keeps its path under a name of its own, and LENGTH(p)
        // reads that path: p is the edge's group variable, not a path.
        let expand = find_expand(&plan.root).expect("Expected Expand");
        assert_eq!(expand.min_hops, 1);
        assert_eq!(expand.max_hops, Some(5));
        let path = expand
            .path_alias
            .clone()
            .expect("the expand keeps its path");
        let LogicalExpression::FunctionCall { args, .. } = &ret.items[1].expression else {
            panic!("LENGTH(p) is a call: {:?}", ret.items[1].expression);
        };
        assert!(
            matches!(args.as_slice(), [LogicalExpression::Variable(v)] if *v == path),
            "LENGTH(p) reads {path}: {args:?}"
        );
    }

    #[test]
    fn test_translate_nodes_and_edges_path_functions() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (src:Person)-[p:KNOWS*1..3]->(dst:Person)
                COLUMNS (NODES(p) AS path_nodes, EDGES(p) AS path_edges)
            )",
        )
        .unwrap();

        let LogicalOperator::Return(ret) = &plan.root else {
            panic!("Expected Return");
        };
        assert_eq!(ret.items.len(), 2);
        let path = find_expand(&plan.root)
            .and_then(|expand| expand.path_alias.clone())
            .expect("the expand keeps its path");

        use crate::query::plan::Callee;

        for (item, function) in ret
            .items
            .iter()
            .zip([BuiltinFunction::Nodes, BuiltinFunction::Edges])
        {
            let LogicalExpression::FunctionCall { callee, args, .. } = &item.expression else {
                panic!("path components keep their typed calls");
            };
            assert_eq!(*callee, Callee::Builtin(function));
            assert!(
                matches!(args.as_slice(), [LogicalExpression::Variable(v)] if *v == path),
                "{function:?} reads {path}: {args:?}"
            );
        }
    }

    // === Outer Aggregate Tests ===

    #[test]
    fn test_translate_outer_aggregate_count() {
        use crate::query::plan::AggregateFunction;

        let plan = translate(
            "SELECT COUNT(*) AS total FROM GRAPH_TABLE (
                MATCH (n:Person)
                COLUMNS (n.name AS name)
            ) AS g",
        )
        .unwrap();

        // The outer SELECT COUNT(*) should produce an Aggregate wrapping the
        // GRAPH_TABLE result. Walk the tree to find it.
        fn find_aggregate(op: &LogicalOperator) -> Option<&AggregateOp> {
            match op {
                LogicalOperator::Aggregate(a) => Some(a),
                LogicalOperator::Return(r) => find_aggregate(&r.input),
                LogicalOperator::Filter(f) => find_aggregate(&f.input),
                LogicalOperator::Limit(l) => find_aggregate(&l.input),
                LogicalOperator::Skip(s) => find_aggregate(&s.input),
                _ => None,
            }
        }
        let agg = find_aggregate(&plan.root).expect("Expected Aggregate operator for COUNT(*)");
        assert_eq!(agg.aggregates.len(), 1, "Should have exactly one aggregate");
        assert!(
            matches!(agg.aggregates[0].function, AggregateFunction::Count),
            "Aggregate function should be Count"
        );
        // COUNT(*) has no expression (None)
        assert!(
            agg.aggregates[0].expression.is_none(),
            "COUNT(*) should have None expression"
        );
    }

    // === Undirected Edge Tests ===

    #[test]
    fn test_translate_undirected_edge() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person)-[:KNOWS]-(b:Person)
                COLUMNS (a.name AS from_name, b.name AS to_name)
            )",
        )
        .unwrap();
        // Should parse without error; undirected produces Both direction
        fn find_expand(op: &LogicalOperator) -> Option<&ExpandOp> {
            match op {
                LogicalOperator::Expand(e) => Some(e),
                LogicalOperator::Filter(f) => find_expand(&f.input),
                LogicalOperator::Return(r) => find_expand(&r.input),
                LogicalOperator::Project(p) => find_expand(&p.input),
                _ => None,
            }
        }
        let expand = find_expand(&plan.root).expect("Expected Expand for undirected edge");
        assert_eq!(expand.direction, ExpandDirection::Both);
    }

    // === Node Property Filter Tests ===

    #[test]
    fn test_translate_node_property_filter() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (n:Person {age: 30})
                COLUMNS (n.name AS name)
            )",
        )
        .unwrap();
        // Inline property filter should produce a Filter operator
        fn has_filter(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Filter(_) => true,
                LogicalOperator::Return(r) => has_filter(&r.input),
                LogicalOperator::Project(p) => has_filter(&p.input),
                _ => false,
            }
        }
        assert!(
            has_filter(&plan.root),
            "Property filter should produce Filter"
        );
    }

    // === CALL Statement Tests ===

    #[test]
    fn test_translate_call_statement() {
        // SQL/PGQ CALL uses ORDER BY directly (no RETURN keyword)
        let plan = translate("CALL db.labels() YIELD label ORDER BY label").unwrap();
        fn find_call(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::CallProcedure(_) => true,
                LogicalOperator::Sort(s) => find_call(&s.input),
                LogicalOperator::Filter(f) => find_call(&f.input),
                _ => false,
            }
        }
        assert!(find_call(&plan.root), "CALL should produce CallProcedure");
    }

    #[test]
    fn test_translate_call_with_where() {
        let plan = translate("CALL db.labels() YIELD label WHERE label <> 'Internal'").unwrap();
        fn find_filter(op: &LogicalOperator) -> bool {
            matches!(op, LogicalOperator::Filter(_))
        }
        assert!(find_filter(&plan.root), "CALL WHERE should produce Filter");
    }

    // === Aggregate Function Tests ===

    #[test]
    fn test_translate_outer_aggregate_sum() {
        use crate::query::plan::AggregateFunction;

        let plan = translate(
            "SELECT SUM(g.score) AS total FROM GRAPH_TABLE (
                MATCH (n:Person)
                COLUMNS (n.score AS score)
            ) AS g",
        )
        .unwrap();

        fn find_aggregate(op: &LogicalOperator) -> Option<&AggregateOp> {
            match op {
                LogicalOperator::Aggregate(a) => Some(a),
                LogicalOperator::Return(r) => find_aggregate(&r.input),
                LogicalOperator::Filter(f) => find_aggregate(&f.input),
                _ => None,
            }
        }
        let agg = find_aggregate(&plan.root).expect("Expected Aggregate for SUM");
        assert_eq!(agg.aggregates.len(), 1);
        assert!(matches!(agg.aggregates[0].function, AggregateFunction::Sum));
    }

    #[test]
    fn test_translate_outer_aggregate_avg_min_max() {
        use crate::query::plan::AggregateFunction;

        for (func, expected) in [
            ("AVG", AggregateFunction::Avg),
            ("MIN", AggregateFunction::Min),
            ("MAX", AggregateFunction::Max),
        ] {
            let query = format!(
                "SELECT {}(g.val) AS result FROM GRAPH_TABLE (
                    MATCH (n:Item)
                    COLUMNS (n.value AS val)
                ) AS g",
                func
            );
            let plan = translate(&query).unwrap();

            fn find_agg(op: &LogicalOperator) -> Option<&AggregateOp> {
                match op {
                    LogicalOperator::Aggregate(a) => Some(a),
                    LogicalOperator::Return(r) => find_agg(&r.input),
                    LogicalOperator::Filter(f) => find_agg(&f.input),
                    _ => None,
                }
            }
            let agg =
                find_agg(&plan.root).unwrap_or_else(|| panic!("Expected Aggregate for {func}"));
            assert!(
                agg.aggregates[0].function == expected,
                "{func} should produce {expected:?}"
            );
        }
    }

    // === Multiple MATCH Patterns ===

    #[test]
    fn test_translate_multiple_patterns() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person), (b:Company)
                COLUMNS (a.name AS person, b.name AS company)
            )",
        )
        .unwrap();
        // Multiple patterns produce nested NodeScans (second scan has input from first)
        fn count_node_scans(op: &LogicalOperator) -> usize {
            match op {
                LogicalOperator::NodeScan(scan) => {
                    1 + scan.input.as_ref().map_or(0, |i| count_node_scans(i))
                }
                LogicalOperator::Filter(f) => count_node_scans(&f.input),
                LogicalOperator::Return(r) => count_node_scans(&r.input),
                _ => 0,
            }
        }
        assert!(
            count_node_scans(&plan.root) >= 2,
            "Multiple patterns should produce at least 2 NodeScans"
        );
    }

    // === Parameter Tests ===

    #[test]
    fn test_translate_parameter_in_outer_where() {
        // Parameters go in the outer SELECT WHERE, not inside GRAPH_TABLE
        let plan = translate(
            "SELECT g.name FROM GRAPH_TABLE (
                MATCH (n:Person)
                COLUMNS (n.name AS name)
            ) AS g WHERE g.name = $name",
        )
        .unwrap();
        fn find_param(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Filter(f) => {
                    matches!(&f.predicate, LogicalExpression::Binary { right, .. }
                        if matches!(right.as_ref(), LogicalExpression::Parameter(_)))
                }
                LogicalOperator::Return(r) => find_param(&r.input),
                _ => false,
            }
        }
        assert!(
            find_param(&plan.root),
            "Parameter should appear in outer WHERE filter"
        );
    }

    // === Multiple COLUMNS with Expressions ===

    #[test]
    fn test_translate_three_columns_with_edge() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (a:Person)-[e:KNOWS]->(b:Person)
                COLUMNS (a.name AS from_name, b.name AS to_name, e.since AS since)
            )",
        )
        .unwrap();
        // Find the return and check 3 items
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 3, "Should have 3 return items");
        } else {
            panic!("Expected Return as root operator");
        }
    }

    // === Node Property Filter ===

    #[test]
    fn test_translate_node_inline_property() {
        let plan = translate(
            "SELECT * FROM GRAPH_TABLE (
                MATCH (n:Person {age: 30})
                COLUMNS (n.name AS name)
            )",
        )
        .unwrap();
        fn has_filter(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Filter(_) => true,
                LogicalOperator::Return(r) => has_filter(&r.input),
                LogicalOperator::Project(p) => has_filter(&p.input),
                _ => false,
            }
        }
        assert!(
            has_filter(&plan.root),
            "Inline property should produce Filter"
        );
    }

    // === CALL with LIMIT ===

    #[test]
    fn test_translate_call_with_limit() {
        let plan = translate("CALL db.labels() YIELD label LIMIT 5").unwrap();
        fn find_limit(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Limit(_) => true,
                LogicalOperator::Sort(s) => find_limit(&s.input),
                _ => false,
            }
        }
        assert!(find_limit(&plan.root), "CALL LIMIT should produce Limit");
    }

    // === CALL with multiple YIELD items ===

    #[test]
    fn test_translate_call_multiple_yields() {
        let plan = translate("CALL db.stats() YIELD name, value").unwrap();
        fn find_call(op: &LogicalOperator) -> Option<&CallProcedureOp> {
            match op {
                LogicalOperator::CallProcedure(c) => Some(c),
                LogicalOperator::Filter(f) => find_call(&f.input),
                _ => None,
            }
        }
        let call = find_call(&plan.root).expect("Expected CallProcedure");
        let yields = call.yield_items.as_ref().expect("Expected yield items");
        assert_eq!(yields.len(), 2, "Should have 2 yield items");
        assert_eq!(yields[0].field_name, "name");
        assert_eq!(yields[1].field_name, "value");
    }

    // === EXPLAIN/PROFILE tests ===

    #[test]
    fn test_explain_prefix_sets_explain_flag() {
        let plan = translate(
            "EXPLAIN SELECT * FROM GRAPH_TABLE (MATCH (n:Person) COLUMNS (n.name AS name))",
        )
        .unwrap();
        assert!(plan.explain, "EXPLAIN prefix should set explain flag");
        assert!(!plan.profile, "EXPLAIN should not set profile flag");
    }

    #[test]
    fn test_explain_analyze_sets_profile_flag() {
        let plan = translate(
            "EXPLAIN ANALYZE SELECT * FROM GRAPH_TABLE (MATCH (n:Person) COLUMNS (n.name AS name))",
        )
        .unwrap();
        assert!(!plan.explain, "EXPLAIN ANALYZE should not set explain flag");
        assert!(plan.profile, "EXPLAIN ANALYZE should set profile flag");
    }

    #[test]
    fn test_no_explain_prefix_normal_query() {
        let plan =
            translate("SELECT * FROM GRAPH_TABLE (MATCH (n:Person) COLUMNS (n.name AS name))")
                .unwrap();
        assert!(!plan.explain);
        assert!(!plan.profile);
    }
}
