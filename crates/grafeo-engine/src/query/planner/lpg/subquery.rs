//! `EXISTS` and `COUNT` subqueries planned per row of their input.
//!
//! The edge check (`FilterExpression::ExistsSubquery` and `CountSubquery`)
//! answers a subquery that one edge from a node of the row decides. Every
//! other one runs as a correlated `Apply`: the subquery's plan starts from a
//! row of the outer variables it uses, so its patterns continue from the
//! outer nodes and edges and its expressions read the outer values, and an
//! aggregate counts its rows (for `EXISTS`, up to one). The count becomes a
//! column of the row that the expression reads in place of the subquery.
//! Below a write, every subquery runs so, after the whole input is read: it
//! then sees what all the rows wrote, also those after its own.

use std::collections::{HashMap, HashSet};

use super::join::subquery_output;
use super::{Arc, Error, LogicalExpression, LogicalOperator, Operator, Result, Value};
use crate::query::limits::{Node, expression_children};
use crate::query::optimizer::{named_paths, path_columns};
use crate::query::plan::{
    AggregateExpr, AggregateFunction, AggregateOp, BinaryOp, FilterOp, HIDDEN_COLUMN, JoinOp,
    LimitOp, MapProjectionEntry, ParameterScanOp, PatternElements, ProjectOp, Projection,
    ReturnItem, add_all, always_bound, collect_expression_variables,
};
use crate::query::planner::common::output_column_name;
use grafeo_common::types::{LogicalType, STAR};
use grafeo_common::utils::error::{QueryError, QueryErrorKind};
use grafeo_core::execution::operators::{
    ApplyOperator, ElementCheckOperator, EntityValue, ExpressionPredicate, JoinType,
    NestedLoopJoinOperator, ParameterState, Steps,
};
use grafeo_core::graph::GraphStore;

impl super::Planner {
    /// Whether `expression` has an `EXISTS` or `COUNT` subquery that the edge
    /// check cannot answer (outside a list comprehension, list predicate or
    /// `reduce`, whose subqueries read the item variable). With the row's
    /// `columns`, also one that shares no variable with the row (see
    /// [`Self::edge_check_answers`]). Below a write (`input_writes`), any
    /// subquery: the edge check runs as each row arrives, before the rows
    /// after it have written.
    pub(super) fn has_subquery_to_lift(
        &self,
        expression: &LogicalExpression,
        columns: Option<&[String]>,
        input_writes: bool,
    ) -> bool {
        let mut expression = expression.clone();
        let mut found = false;
        let _ = visit_subqueries(&mut expression, &mut |subquery| {
            found |= input_writes || !self.edge_check_answers(subquery, columns);
            Ok(())
        });
        found
    }

    /// Plans every `EXISTS` and `COUNT` subquery in `expression` that the edge
    /// check cannot answer as a correlated `Apply`, a step over the rows of
    /// `steps`, which adds a column with its count to `columns`. Returns the
    /// expression with each such subquery replaced by a read of that column
    /// (`> 0` for `EXISTS`). `input_writes`: whether the input's
    /// plan writes, which lifts every subquery (see
    /// [`Self::has_subquery_to_lift`] and [`Self::plan_counted_subquery`]).
    pub(super) fn lift_subqueries(
        &self,
        expression: &LogicalExpression,
        steps: &mut Steps,
        columns: &mut Vec<String>,
        input_writes: bool,
    ) -> Result<LogicalExpression> {
        self.check_names_beside_calls(expression, columns)?;
        let mut expression = expression.clone();
        visit_guarded_subqueries(&mut expression, None, &mut |subquery, guard| {
            if !input_writes && self.edge_check_answers(subquery, Some(columns)) {
                return Ok(());
            }
            let column = self.next_subquery_column(columns);
            let mut row = None;
            if self.names_beside_calls.borrow().is_some() {
                for name in names_in_subqueries(subquery, &unbound_reads).unwrap_or_default() {
                    let name = column_read(&name);
                    let hidden = format!("{HIDDEN_COLUMN}{name}");
                    if !columns.contains(&name)
                        && let Some(at) = columns.iter().position(|c| *c == hidden)
                    {
                        self.set_column_entity(&name, None);
                        row.get_or_insert_with(|| columns.clone())[at] = name;
                    }
                }
            }
            let run = PerRow {
                outer_columns: row.as_deref().unwrap_or(columns),
                column: &column,
                input_writes,
                guard,
            };
            if let LogicalExpression::ValueSubquery(subplan) = subquery {
                self.without_profiling(|| {
                    self.plan_value_subquery(run, steps, subplan.as_ref().clone())
                })?;
                columns.push(column.clone());
                *subquery = LogicalExpression::Variable(column);
                return Ok(());
            }
            let (subplan, exists) = match subquery {
                LogicalExpression::ExistsSubquery(subplan) => (subplan.as_ref().clone(), true),
                LogicalExpression::CountSubquery(subplan) => (subplan.as_ref().clone(), false),
                _ => return Ok(()),
            };
            self.without_profiling(|| self.plan_counted_subquery(run, steps, subplan, exists))?;
            columns.push(column.clone());
            let count = LogicalExpression::Variable(column);
            *subquery = if exists {
                LogicalExpression::Binary {
                    left: Box::new(count),
                    op: BinaryOp::Gt,
                    right: Box::new(LogicalExpression::Literal(Value::Int64(0))),
                }
            } else {
                count
            };
            Ok(())
        })?;
        Ok(expression)
    }

    /// Refuses a name `expression` reads, itself or in a subquery, after a `CALL`
    /// without `YIELD` when the row's `columns` have none. It would be null: the
    /// binder does not know what the procedure gives, so it lets every name through.
    /// Only a subquery reads a [`HIDDEN_COLUMN`] (see [`Self::lift_subqueries`]).
    pub(super) fn check_names_beside_calls(
        &self,
        expression: &LogicalExpression,
        columns: &[String],
    ) -> Result<()> {
        if self.names_beside_calls.borrow().is_none() {
            return Ok(());
        }
        let anew = names_in_subqueries(expression, &bound_anew).unwrap_or_default();
        Self::check_pattern_names(anew, columns)?;
        let mut read = names_in_subqueries(expression, &unbound_reads).unwrap_or_default();
        let rows = self.rows_below.borrow();
        let dropped = read.iter().filter_map(|name| {
            let (mark, name) = name.split_at(name.rfind('\u{3}')? + 1);
            let is = |c: &String| c.strip_prefix(HIDDEN_COLUMN).unwrap_or(c) == name;
            let here = columns.iter().any(is);
            // A condition that went below its WITH stands on those rows itself
            let lost = match rows.get(mark) {
                Some(row) => !here && row.iter().any(is),
                None => here != mark.ends_with("\u{2}\u{3}"),
            };
            lost.then(|| name.to_string())
        });
        let dropped = dropped.min();
        read.retain(|name| !columns.contains(&format!("{HIDDEN_COLUMN}{name}")));
        collect_own_variables(expression, &mut read);
        let known = |name: &String| {
            name == STAR || name.starts_with(HIDDEN_COLUMN) || columns.contains(name)
        };
        let unknown = read.iter().filter(|name| !known(name));
        (unknown.chain(&dropped).min()).map_or(Ok(()), |name| {
            let message = format!("Undefined variable '{name}'");
            Err(QueryError::invalid_reference(message).into())
        })
    }

    /// Refuses a new variable, one of `names`, in the pattern of a subquery with the name of a
    /// [`HIDDEN_COLUMN`]: it would match any element, not the one the procedure gives.
    pub(super) fn check_pattern_names(
        mut names: HashSet<String>,
        columns: &[String],
    ) -> Result<()> {
        names.retain(|name| columns.contains(&format!("{HIDDEN_COLUMN}{name}")));
        let name = names.iter().filter(|name| !columns.contains(name)).min();
        name.map_or(Ok(()), |name| {
            let message = format!(
                "The pattern of a subquery names '{name}', a column of a CALL without YIELD: write \
                 YIELD {name} to read the column there, or YIELD {name} AS other for a new variable"
            );
            Err(QueryError::invalid_reference(message).into())
        })
    }

    /// Lifts the subqueries of `RETURN` items (see [`Self::lift_subqueries`]),
    /// each item keeping its column name. `None` when no item has one.
    pub(super) fn lift_return_items(
        &self,
        items: &[ReturnItem],
        input: Box<dyn Operator>,
        mut columns: Vec<String>,
        input_writes: bool,
    ) -> Result<(Option<Vec<ReturnItem>>, Box<dyn Operator>, Vec<String>)> {
        (items.iter())
            .try_for_each(|item| self.check_names_beside_calls(&item.expression, &columns))?;
        if !items
            .iter()
            .any(|item| self.has_subquery_to_lift(&item.expression, Some(&columns), input_writes))
        {
            return Ok((None, input, columns));
        }
        let mut steps = Steps::over(input);
        let mut lifted = Vec::with_capacity(items.len());
        for item in items {
            let alias = Some(output_column_name(item.alias.as_deref(), &item.expression));
            let expression =
                self.lift_subqueries(&item.expression, &mut steps, &mut columns, input_writes)?;
            lifted.push(ReturnItem { expression, alias });
        }
        Ok((Some(lifted), steps.into_operator(), columns))
    }

    /// Lifts the subqueries of `WITH` and `LET` projections (see
    /// [`Self::lift_subqueries`]), each keeping its column name. `None` when
    /// no projection has one.
    pub(super) fn lift_projections(
        &self,
        projections: &[Projection],
        input: Box<dyn Operator>,
        mut columns: Vec<String>,
        input_writes: bool,
    ) -> Result<(Option<Vec<Projection>>, Box<dyn Operator>, Vec<String>)> {
        (projections.iter())
            .try_for_each(|item| self.check_names_beside_calls(&item.expression, &columns))?;
        if !projections.iter().any(|projection| {
            self.has_subquery_to_lift(&projection.expression, Some(&columns), input_writes)
        }) {
            return Ok((None, input, columns));
        }
        let mut steps = Steps::over(input);
        let mut lifted = Vec::with_capacity(projections.len());
        for projection in projections {
            let alias = Some(output_column_name(
                projection.alias.as_deref(),
                &projection.expression,
            ));
            let expression = self.lift_subqueries(
                &projection.expression,
                &mut steps,
                &mut columns,
                input_writes,
            )?;
            lifted.push(Projection { expression, alias });
        }
        Ok((Some(lifted), steps.into_operator(), columns))
    }

    /// Whether the edge check answers this `EXISTS` or `COUNT` subquery: one
    /// edge (or, for `EXISTS`, one path of one edge type) from a node, which
    /// `extract_exists_pattern` recognizes. `COUNT` counts single edges only.
    /// With the row's `columns`, the pattern must also share a node or edge
    /// with the row: one that shares none has one answer for all rows, which
    /// the edge check would find again for each row by walking every edge.
    fn edge_check_answers(&self, subquery: &LogicalExpression, columns: Option<&[String]>) -> bool {
        if !self
            .rules
            .has(crate::query::optimizer::PlannerRule::ExistsEdgeCheck)
        {
            return false;
        }
        let check = match subquery {
            LogicalExpression::ExistsSubquery(subplan) => self.extract_exists_pattern(subplan),
            LogicalExpression::CountSubquery(subplan) => {
                self.extract_exists_pattern(subplan).and_then(|check| {
                    if check.one_edge {
                        Ok(check)
                    } else {
                        Err(Error::Internal("COUNT over more than one edge".to_string()))
                    }
                })
            }
            // A VALUE subquery always runs as a subquery of its own.
            LogicalExpression::ValueSubquery(_) => return false,
            _ => return true,
        };
        check.is_ok_and(|check| {
            columns.is_none_or(|columns| {
                columns.iter().any(|column| {
                    *column == check.start_var
                        || *column == check.end_var
                        || check.edge_var.as_ref() == Some(column)
                })
            })
        })
    }

    /// A name for the column of a lifted subquery, unique in the query and
    /// not one of the row's `columns` (a variable may be named so).
    fn next_subquery_column(&self, columns: &[String]) -> String {
        loop {
            let n = self.subquery_counter.get();
            self.subquery_counter.set(n + 1);
            let name = format!("__subquery_{n}");
            if !columns.contains(&name) {
                return name;
            }
        }
    }

    /// Plans `subplan` once per row of `steps`, counting its rows (up to one
    /// when `exists`), as a correlated `Apply` that adds the count as `column`.
    /// A subquery that shares nothing with the row is counted once and joined
    /// to every row. Below a write (`input_writes`) it is counted after all
    /// the rows are read, so the count sees what they wrote.
    fn plan_counted_subquery(
        &self,
        run: PerRow<'_>,
        steps: &mut Steps,
        subplan: LogicalOperator,
        exists: bool,
    ) -> Result<()> {
        let elements = PatternElements::of(&subplan);
        let (seeded, shared, _) = seed_with_row(run.outer_columns, subplan)?;
        let counted_input = if exists {
            LogicalOperator::Limit(LimitOp {
                count: 1.into(),
                input: Box::new(seeded),
            })
        } else {
            seeded
        };
        let counted = LogicalOperator::Aggregate(AggregateOp {
            group_by: Vec::new(),
            aggregates: vec![AggregateExpr {
                function: AggregateFunction::Count,
                expression: None,
                expression2: None,
                distinct: false,
                alias: Some(run.column.to_string()),
                percentile: None,
                separator: None,
                keep_nulls: false,
            }],
            input: Box::new(counted_input),
            having: None,
        });
        let added = AddedColumn {
            logical_type: LogicalType::Int64,
            optional: false,
            skipped: Value::Int64(0),
        };
        self.join_per_row(run, steps, &counted, shared, &elements, &added)
    }

    /// Plans a `VALUE` subquery once per row of `steps`: the value of the one
    /// column its first row returns, or null when it returns no row, added
    /// as `column` (see [`Self::plan_counted_subquery`] for the rest). A node
    /// or an edge stays one, as with a `CALL` (see [`subquery_output`]).
    fn plan_value_subquery(
        &self,
        run: PerRow<'_>,
        steps: &mut Steps,
        subplan: LogicalOperator,
    ) -> Result<()> {
        let returned = returned_column(&subplan).ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "A VALUE subquery returns one column",
            ))
        })?;
        // Seeded while its RETURN is one: the name it gives (`RETURN x AS a`) is
        // no variable of the row, whatever the row calls its own
        let elements = PatternElements::of(&subplan);
        let (seeded, shared, _) = seed_with_row(run.outer_columns, subplan)?;
        let valued = if let LogicalOperator::Return(ret) = &seeded
            && let [item] = ret.items.as_slice()
            && let LogicalOperator::Aggregate(aggregate) = ret.input.as_ref()
            && let ([], [only], None) = (
                aggregate.group_by.as_slice(),
                aggregate.aggregates.as_slice(),
                &aggregate.having,
            )
            && matches!(&item.expression, LogicalExpression::Variable(name)
                if only.alias.as_ref() == Some(name))
        {
            // An aggregate over all rows gives one row: it is the column itself
            let mut aggregate = aggregate.clone();
            aggregate.aggregates[0].alias = Some(run.column.to_string());
            LogicalOperator::Aggregate(aggregate)
        } else {
            let output = subquery_output(&seeded).unwrap_or(seeded);
            LogicalOperator::Project(ProjectOp {
                projections: vec![Projection {
                    expression: LogicalExpression::Variable(returned),
                    alias: Some(run.column.to_string()),
                }],
                input: Box::new(LogicalOperator::Limit(LimitOp {
                    count: 1.into(),
                    input: Box::new(output),
                })),
                pass_through_input: false,
                group_variables: Vec::new(),
            })
        };
        let added = AddedColumn {
            logical_type: LogicalType::Any,
            optional: true,
            skipped: Value::Null,
        };
        self.join_per_row(run, steps, &valued, shared, &elements, &added)
    }

    /// Joins `inner`, which gives the `added` column and at most one row, to
    /// each row of `steps`, with the `shared` columns of the row as its
    /// parameters (with nothing shared it runs once). Below a write it runs
    /// after all the rows are read, so it sees what they wrote. A row the
    /// guard rejects does not run it.
    fn join_per_row(
        &self,
        run: PerRow<'_>,
        steps: &mut Steps,
        inner: &LogicalOperator,
        shared: Vec<String>,
        elements: &PatternElements,
        added: &AddedColumn,
    ) -> Result<()> {
        let PerRow {
            outer_columns,
            input_writes,
            guard,
            ..
        } = run;
        // After a write the subquery reads the store as the write left it.
        if shared.is_empty() {
            let (inner, _) = self.plan_beside(outer_columns, || {
                self.plan_for_a_row(None, input_writes, inner)
            })?;
            let mut schema = self.derive_schema_from_columns(outer_columns);
            schema.push(added.logical_type.clone());
            let join_type = if added.optional {
                JoinType::Left
            } else {
                JoinType::Cross
            };
            return steps.add(input_writes, |outer| {
                let mut join = NestedLoopJoinOperator::new(outer, inner, None, join_type, schema);
                if input_writes {
                    join = join.with_left_first();
                }
                Ok(Box::new(join))
            });
        }

        let state = Arc::new(ParameterState::new(shared.clone()));
        let indices: Vec<usize> = shared
            .iter()
            .filter_map(|name| outer_columns.iter().position(|column| column == name))
            .collect();
        let (inner, _) = self.plan_beside(outer_columns, || {
            self.plan_for_a_row(Some(&state), input_writes, inner)
        })?;
        let asked = guard;
        let guard = self.row_guard(guard, outer_columns)?;
        steps.add(input_writes, |outer| {
            let outer = self.check_elements(outer, outer_columns, elements, asked)?;
            let mut apply = ApplyOperator::new_correlated(outer, inner, state, indices);
            if added.optional {
                apply = apply.with_optional(1);
            }
            if let Some(guard) = guard {
                apply = apply.with_guard(Box::new(guard), vec![added.skipped.clone()]);
            }
            if input_writes {
                apply = apply.with_outer_first();
            }
            Ok(Box::new(apply))
        })
    }

    /// The positions among `columns` of the `elements` that are not known to be nodes (first),
    /// edges or lists of edges, or `None` when all are.
    fn unproven(&self, columns: &[String], elements: &PatternElements) -> Option<[Vec<usize>; 3]> {
        let unproven = |names: &[String], is_known: fn(&EntityValue) -> bool| -> Vec<usize> {
            (columns.iter().enumerate())
                .filter(|(_, column)| names.contains(column))
                .filter(|(_, column)| !self.column_entity(column).is_some_and(|k| is_known(&k)))
                .map(|(index, _)| index)
                .collect()
        };
        let nodes = unproven(&elements.nodes, |kind| matches!(kind, EntityValue::Node));
        let edges = unproven(&elements.edges, |kind| matches!(kind, EntityValue::Edge));
        let edge_lists = unproven(&elements.edge_lists, |kind| {
            matches!(kind, EntityValue::Edges)
        });
        let all = [nodes, edges, edge_lists];
        all.iter().any(|columns| !columns.is_empty()).then_some(all)
    }

    /// `rows` with the given `columns`, each row checked to hold a node, an edge or a null where
    /// a subquery's or an optional pattern uses it as one, before the pattern can end without
    /// reading it (see [`ElementCheckOperator`]). A row that the `guard` rejects does not run
    /// the subquery, so it is not checked. What the plan knows to be right is not checked.
    pub(super) fn check_elements(
        &self,
        rows: Box<dyn Operator>,
        columns: &[String],
        elements: &PatternElements,
        guard: Option<&LogicalExpression>,
    ) -> Result<Box<dyn Operator>> {
        let Some([nodes, edges, edge_lists]) = self.unproven(columns, elements) else {
            return Ok(rows);
        };
        let check = ElementCheckOperator::new(rows, nodes, edges, edge_lists);
        Ok(match self.row_guard(guard, columns)? {
            Some(guard) => Box::new(check.with_guard(Box::new(guard))),
            None => Box::new(check),
        })
    }

    /// The guard (see [`visit_guarded_subqueries`]) as a predicate over the
    /// outer row, when every variable it reads is known and a column of it.
    fn row_guard(
        &self,
        guard: Option<&LogicalExpression>,
        outer_columns: &[String],
    ) -> Result<Option<ExpressionPredicate>> {
        let Some(guard) = guard else {
            return Ok(None);
        };
        let mut names = HashSet::new();
        if !expression_names(guard, &mut names)
            || !names.iter().all(|name| outer_columns.contains(name))
        {
            return Ok(None);
        }
        let variable_columns: HashMap<String, usize> = outer_columns
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();
        Ok(Some(
            ExpressionPredicate::new(
                self.convert_predicate(guard)?,
                variable_columns,
                Arc::clone(&self.store) as Arc<dyn GraphStore>,
                self.read_view(),
            )
            .with_session_context(self.session_context.clone()),
        ))
    }
}

/// The column a subquery planned per row adds to each row.
struct AddedColumn {
    /// Its type.
    logical_type: LogicalType,
    /// Whether a row the subquery gives no row keeps a null (`VALUE`); a
    /// count always gives one.
    optional: bool,
    /// Its value in a row the guard rejects: what the subquery would give.
    skipped: Value,
}

/// The outer variables `subplan` uses (those it names, as far as they are
/// columns of the row; all of them when it has an operator whose names are
/// not known here), and `subplan` seeded with them. A pattern through a node
/// or edge of the outer row matches that node or edge, as a later MATCH does:
/// with the parameters at its start, the variables they bring are bound, and
/// the cycle pass turns a pattern variable bound again into a check that it
/// is the same. Also the variables that pass made, which mean nothing outside
/// the subplan.
pub(super) fn seed_with_row(
    outer_columns: &[String],
    subplan: LogicalOperator,
) -> Result<(LogicalOperator, Vec<String>, HashSet<String>)> {
    let shared: Vec<String> = match subplan_variables(&subplan) {
        Some(names) => outer_columns
            .iter()
            .filter(|column| names.contains(*column))
            .cloned()
            .collect(),
        None => outer_columns
            .iter()
            .filter(|column| !column.starts_with("__"))
            .cloned()
            .collect(),
    };
    let mut seeded = subplan;
    let parameters = ParameterScanOp {
        columns: shared.clone(),
    };
    if !shared.is_empty() && !seed_with_parameters(&mut seeded, &parameters) {
        return Err(Error::Internal(
            "Unsupported subquery: no pattern to start from the outer row".to_string(),
        ));
    }
    let row = shared.iter().cloned().collect();
    let seeded = crate::query::optimizer::place_conditions(seeded, Some(&row));
    let (closed, made) = crate::query::optimizer::close_cycles(seeded, outer_columns);
    Ok((closed, shared, made))
}

/// The name of the one column a subquery's final `RETURN` gives (under its
/// `ORDER BY`, `SKIP`, `LIMIT` and `DISTINCT`, and in every part of a
/// `UNION`), or `None` for another plan or several columns.
fn returned_column(plan: &LogicalOperator) -> Option<String> {
    match plan {
        LogicalOperator::Union(union) => {
            let mut names = union.inputs.iter().map(returned_column);
            let first = names.next()??;
            names
                .all(|name| name.as_ref() == Some(&first))
                .then_some(first)
        }
        LogicalOperator::Return(ret) => match ret.items.as_slice() {
            [item] => Some(output_column_name(item.alias.as_deref(), &item.expression)),
            _ => None,
        },
        LogicalOperator::Sort(op) => returned_column(&op.input),
        LogicalOperator::Limit(op) => returned_column(&op.input),
        LogicalOperator::Skip(op) => returned_column(&op.input),
        LogicalOperator::Distinct(op) => returned_column(&op.input),
        _ => None,
    }
}

/// Where a lifted subquery runs: once per row (whose columns are
/// `outer_columns`), adding `column`; after all the rows are read when the
/// input writes (`input_writes`); and not for a row its `guard` rejects (see
/// [`visit_guarded_subqueries`]).
struct PerRow<'a> {
    outer_columns: &'a [String],
    column: &'a str,
    input_writes: bool,
    guard: Option<&'a LogicalExpression>,
}

/// Calls `f` on every subquery of `expression` (`EXISTS`, `COUNT` and
/// `VALUE`), outside in.
pub(crate) fn visit_subqueries(
    expression: &mut LogicalExpression,
    f: &mut dyn FnMut(&mut LogicalExpression) -> Result<()>,
) -> Result<()> {
    visit_guarded_subqueries(expression, None, &mut |subquery, _| f(subquery))
}

/// Calls `f` on every subquery of `expression`, as [`visit_subqueries`] does,
/// with the guard it may run under: the conjunction of "is not false" tests
/// of the subquery-free members of each `AND` chain it sits in. When one of
/// them is false, the chain is false whatever the subquery gives, in any
/// context (`OR`, `NOT`, `CASE`), so a row the guard rejects need not run
/// it. A null member passes: `NOT (null AND x)` depends on `x`.
pub(crate) fn visit_guarded_subqueries(
    expression: &mut LogicalExpression,
    guard: Option<&LogicalExpression>,
    f: &mut dyn FnMut(&mut LogicalExpression, Option<&LogicalExpression>) -> Result<()>,
) -> Result<()> {
    match expression {
        LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_) => f(expression, guard),
        LogicalExpression::Binary {
            op: BinaryOp::And, ..
        } => visit_and_chain(expression, guard, f),
        LogicalExpression::Binary { left, right, .. } => {
            visit_guarded_subqueries(left, guard, f)?;
            visit_guarded_subqueries(right, guard, f)
        }
        LogicalExpression::Unary { operand, .. } => visit_guarded_subqueries(operand, guard, f),
        LogicalExpression::FunctionCall { args, .. }
        | LogicalExpression::SparqlCall { args, .. }
        | LogicalExpression::List(args) => args
            .iter_mut()
            .try_for_each(|arg| visit_guarded_subqueries(arg, guard, f)),
        LogicalExpression::Map(entries) => entries
            .iter_mut()
            .try_for_each(|(_, value)| visit_guarded_subqueries(value, guard, f)),
        LogicalExpression::IndexAccess { base, index } => {
            visit_guarded_subqueries(base, guard, f)?;
            visit_guarded_subqueries(index, guard, f)
        }
        LogicalExpression::MapAccess { base, .. } => visit_guarded_subqueries(base, guard, f),
        LogicalExpression::SliceAccess { base, start, end } => {
            visit_guarded_subqueries(base, guard, f)?;
            if let Some(start) = start {
                visit_guarded_subqueries(start, guard, f)?;
            }
            if let Some(end) = end {
                visit_guarded_subqueries(end, guard, f)?;
            }
            Ok(())
        }
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            if let Some(operand) = operand {
                visit_guarded_subqueries(operand, guard, f)?;
            }
            for (condition, result) in when_clauses {
                visit_guarded_subqueries(condition, guard, f)?;
                visit_guarded_subqueries(result, guard, f)?;
            }
            if let Some(else_clause) = else_clause {
                visit_guarded_subqueries(else_clause, guard, f)?;
            }
            Ok(())
        }
        LogicalExpression::ListComprehension { list_expr, .. }
        | LogicalExpression::ListPredicate { list_expr, .. } => {
            visit_guarded_subqueries(list_expr, guard, f)
        }
        LogicalExpression::Reduce { initial, list, .. } => {
            visit_guarded_subqueries(initial, guard, f)?;
            visit_guarded_subqueries(list, guard, f)
        }
        LogicalExpression::MapProjection { entries, .. } => {
            entries.iter_mut().try_for_each(|entry| match entry {
                MapProjectionEntry::LiteralEntry(_, value) => {
                    visit_guarded_subqueries(value, guard, f)
                }
                MapProjectionEntry::PropertySelector(_) | MapProjectionEntry::AllProperties => {
                    Ok(())
                }
            })
        }
        LogicalExpression::Literal(_)
        | LogicalExpression::Variable(_)
        | LogicalExpression::Property { .. }
        | LogicalExpression::Parameter(_)
        | LogicalExpression::Labels(_)
        | LogicalExpression::Type(_)
        | LogicalExpression::Id(_)
        | LogicalExpression::PatternComprehension { .. } => Ok(()),
    }
}

/// [`visit_guarded_subqueries`] of an `AND` chain: each member that holds a
/// subquery with the guard plus the tests of the subquery-free members.
fn visit_and_chain(
    chain: &mut LogicalExpression,
    guard: Option<&LogicalExpression>,
    f: &mut dyn FnMut(&mut LogicalExpression, Option<&LogicalExpression>) -> Result<()>,
) -> Result<()> {
    let mut members = Vec::new();
    and_chain_mut(chain, &mut members);
    let (with_subqueries, plain): (Vec<_>, Vec<_>) =
        members.into_iter().partition(|member| has_subquery(member));
    if with_subqueries.is_empty() {
        return Ok(());
    }
    let tests = plain.into_iter().map(|member| is_not_false(member.clone()));
    let guard = LogicalExpression::conjunction(guard.cloned().into_iter().chain(tests));
    with_subqueries
        .into_iter()
        .try_for_each(|member| visit_guarded_subqueries(member, guard.as_ref(), f))
}

/// The members of the `AND` chain `expression`, in order, to change them.
fn and_chain_mut<'a>(
    expression: &'a mut LogicalExpression,
    out: &mut Vec<&'a mut LogicalExpression>,
) {
    match expression {
        LogicalExpression::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            and_chain_mut(left, out);
            and_chain_mut(right, out);
        }
        member => out.push(member),
    }
}

/// Whether `expression` holds a subquery.
fn has_subquery(expression: &LogicalExpression) -> bool {
    let mut found = false;
    let mut probe = expression.clone();
    let _ = visit_subqueries(&mut probe, &mut |_| {
        found = true;
        Ok(())
    });
    found
}

/// `expression IS NOT FALSE`: false only when `expression` is false.
fn is_not_false(expression: LogicalExpression) -> LogicalExpression {
    LogicalExpression::Case {
        operand: None,
        when_clauses: vec![(
            LogicalExpression::Binary {
                left: Box::new(expression),
                op: BinaryOp::Eq,
                right: Box::new(LogicalExpression::Literal(Value::Bool(false))),
            },
            LogicalExpression::Literal(Value::Bool(false)),
        )],
        else_clause: Some(Box::new(LogicalExpression::Literal(Value::Bool(true)))),
    }
}

/// Puts `parameters` under the first pattern of `plan`, as the input of its
/// leftmost node or edge scan, so the scan continues from the outer row (a
/// scan of an outer variable reuses its value). A parameter scan the
/// translator joined with the pattern (a join without a condition, which would
/// pair every outer row with every match) gives way to the pattern, seeded the
/// same way; one on its own is replaced. Every side of a union starts from the
/// outer row. Returns false when the plan has no scan to start from.
fn seed_with_parameters(plan: &mut LogicalOperator, parameters: &ParameterScanOp) -> bool {
    if let LogicalOperator::Join(join) = plan
        && (matches!(*join.left, LogicalOperator::ParameterScan(_))
            || matches!(*join.right, LogicalOperator::ParameterScan(_)))
    {
        let pattern = if matches!(*join.left, LogicalOperator::ParameterScan(_)) {
            std::mem::replace(&mut *join.right, LogicalOperator::Empty)
        } else {
            std::mem::replace(&mut *join.left, LogicalOperator::Empty)
        };
        *plan = pattern;
        return seed_with_parameters(plan, parameters);
    }
    match plan {
        // The one empty row a subquery that starts with OPTIONAL MATCH
        // starts from becomes the outer row.
        LogicalOperator::ParameterScan(_) | LogicalOperator::Empty => {
            *plan = LogicalOperator::ParameterScan(parameters.clone());
            true
        }
        LogicalOperator::NodeScan(scan) => match &mut scan.input {
            Some(input) => seed_with_parameters(input, parameters),
            None => {
                scan.input = Some(Box::new(LogicalOperator::ParameterScan(parameters.clone())));
                true
            }
        },
        LogicalOperator::EdgeScan(scan) => match &mut scan.input {
            Some(input) => seed_with_parameters(input, parameters),
            None => {
                scan.input = Some(Box::new(LogicalOperator::ParameterScan(parameters.clone())));
                true
            }
        },
        LogicalOperator::Expand(expand) => seed_with_parameters(&mut expand.input, parameters),
        LogicalOperator::ShortestPath(path) => seed_with_parameters(&mut path.input, parameters),
        LogicalOperator::Filter(filter) => seed_with_parameters(&mut filter.input, parameters),
        LogicalOperator::Project(project) => {
            keep_parameters(project, parameters);
            seed_with_parameters(&mut project.input, parameters)
        }
        LogicalOperator::Return(ret) => seed_with_parameters(&mut ret.input, parameters),
        LogicalOperator::Aggregate(aggregate) => {
            seed_with_parameters(&mut aggregate.input, parameters)
        }
        LogicalOperator::Limit(limit) => seed_with_parameters(&mut limit.input, parameters),
        LogicalOperator::Skip(skip) => seed_with_parameters(&mut skip.input, parameters),
        LogicalOperator::Sort(sort) => seed_with_parameters(&mut sort.input, parameters),
        LogicalOperator::Distinct(distinct) => {
            seed_with_parameters(&mut distinct.input, parameters)
        }
        LogicalOperator::Bind(bind) => seed_with_parameters(&mut bind.input, parameters),
        LogicalOperator::Join(join) => {
            start_right_side(join, parameters) && seed_with_parameters(&mut join.left, parameters)
        }
        // A part of a pattern that goes on from the rows before it, and so from the outer row
        // they start from.
        LogicalOperator::Apply(apply) if apply.shared_variables == [STAR] => {
            seed_with_parameters(&mut apply.input, parameters)
        }
        LogicalOperator::LeftJoin(join) => seed_with_parameters(&mut join.left, parameters),
        LogicalOperator::AntiJoin(join) => seed_with_parameters(&mut join.left, parameters),
        LogicalOperator::SubqueryJoin(join) => seed_with_parameters(&mut join.left, parameters),
        LogicalOperator::Unwind(unwind) => {
            if matches!(*unwind.input, LogicalOperator::Empty) {
                *unwind.input = LogicalOperator::ParameterScan(parameters.clone());
                true
            } else {
                seed_with_parameters(&mut unwind.input, parameters)
            }
        }
        LogicalOperator::Union(union) => union
            .inputs
            .iter_mut()
            .all(|side| seed_with_parameters(side, parameters)),
        _ => false,
    }
}

/// Starts the right side of `join` from the outer row too, where it names a column of that row
/// which not each of its own rows binds: a condition in a union or a repeated part behind a
/// comma stays below the join, where the name was null. Any other right side is left as it is.
/// What the left side binds is not taken from the row. Returns false when the right side has no
/// scan to start from.
///
/// Not inlined: [`seed_with_parameters`] calls itself once per level of the plan.
#[inline(never)]
fn start_right_side(join: &mut JoinOp, parameters: &ParameterScanOp) -> bool {
    let named = subplan_variables(&join.right);
    let left = join.left.bound_variables(None).unwrap_or_default();
    let columns: Vec<String> = (parameters.columns.iter())
        .filter(|name| named.as_ref().is_none_or(|named| named.contains(*name)))
        .filter(|name| !left.contains(*name))
        .cloned()
        .collect();
    let bound = always_bound(&join.right).unwrap_or_default();
    columns.iter().all(|name| bound.contains(name))
        || seed_with_parameters(&mut join.right, &ParameterScanOp { columns })
}

/// Lets the `parameters`, columns of the outer row, through `project`, which gives
/// the columns of a union of patterns or of a repeated one: what comes after it reads
/// them too. A side of a union that does not bind such a name holds the row's value
/// for it, not null, and a node a side gives that name must be the row's.
///
/// Not inlined: [`seed_with_parameters`] calls itself once per level of the plan.
#[inline(never)]
fn keep_parameters(project: &mut ProjectOp, parameters: &ParameterScanOp) {
    if project.pass_through_input {
        return;
    }
    for name in &parameters.columns {
        let row = LogicalExpression::Variable(name.clone());
        let given = project.projections.iter_mut().find(|projection| {
            output_column_name(projection.alias.as_deref(), &projection.expression) == *name
        });
        let Some(given) = given else {
            project.projections.push(Projection {
                expression: row,
                alias: Some(name.clone()),
            });
            continue;
        };
        match &given.expression {
            LogicalExpression::Literal(Value::Null) => given.expression = row,
            LogicalExpression::Variable(node) if node != name => {
                let input = std::mem::replace(&mut *project.input, LogicalOperator::Empty);
                *project.input = LogicalOperator::Filter(FilterOp {
                    predicate: LogicalExpression::Binary {
                        left: Box::new(given.expression.clone()),
                        op: BinaryOp::SameElement,
                        right: Box::new(row.clone()),
                    },
                    input: Box::new(input),
                    pushdown_hint: None,
                });
                given.expression = row;
            }
            _ => {}
        }
    }
}

/// Whether a subquery reads a value of the outer row other than through a
/// node or edge its patterns share with it: a variable its expressions use
/// that its patterns do not bind (`{id: s.id}`, `WHERE x.id = s.id`, an
/// `UNWIND` variable, a parameter scan of outer variables). Such a subquery
/// runs per row; one tied to the row by shared pattern variables alone can be
/// a semi-join on them. One that starts with OPTIONAL MATCH is not tied by
/// its patterns (its row of nulls binds none of them), so it runs per row too,
/// and so does one that binds a name of the row in some of its rows only, or that reads one
/// where it does not have it yet (see [`reads_before_it_binds`]).
///
/// `outer` holds the names of the row (`None`: not known, any name may be one).
pub(super) fn reads_outer_values(
    subplan: &LogicalOperator,
    outer: Option<&HashSet<String>>,
) -> bool {
    if starts_with_optional_match(subplan) {
        return true;
    }
    let Some(used) = subplan_variables(subplan) else {
        return true;
    };
    let mut bound = HashSet::new();
    bound_names(subplan, &mut bound);
    if used.iter().any(|name| !bound.contains(name)) {
        return true;
    }
    if reads_before_it_binds(subplan, outer) {
        return true;
    }
    let mut partly = HashSet::new();
    partly_bound_names(subplan, &mut partly);
    partly
        .iter()
        .any(|name| used.contains(name) && outer.is_none_or(|outer| outer.contains(name)))
}

/// Whether a union of patterns or a repeated part in `plan` reads a name of the row (`outer`)
/// that the pattern binds only after it, as `(d)` in `(c) (()-->() WHERE d.k = 2){1,2} (e), (d)`:
/// a condition does not leave such a part, so it needs the row's value there. Any other is
/// moved to where the name is bound (see `optimizer::place_conditions`).
pub(super) fn reads_before_it_binds(
    plan: &LogicalOperator,
    outer: Option<&HashSet<String>>,
) -> bool {
    let keeps_conditions = match plan {
        LogicalOperator::Union(_) => true,
        LogicalOperator::Project(project) => !project.pass_through_input,
        _ => false,
    };
    if keeps_conditions {
        return unbound_reads(plan).is_none_or(|names| {
            (names.iter()).any(|name| outer.is_none_or(|outer| outer.contains(name)))
        });
    }
    (plan.each_child()).any(|child| reads_before_it_binds(child, outer))
}

/// The names the patterns of `plan` bind in some of its rows and leave null in
/// others: those only an OPTIONAL MATCH binds, and those a side of a union of
/// patterns lacks (its projection gives them as null). A row without a value is
/// tied to no outer row, so a join on the name would miss it.
fn partly_bound_names(plan: &LogicalOperator, names: &mut HashSet<String>) {
    match plan {
        LogicalOperator::LeftJoin(join) => {
            let (mut kept, mut optional) = (HashSet::new(), HashSet::new());
            bound_names(&join.left, &mut kept);
            bound_names(&join.right, &mut optional);
            names.extend(optional.into_iter().filter(|name| !kept.contains(name)));
        }
        LogicalOperator::Project(project) => {
            let nulls = project.projections.iter().filter(|projection| {
                matches!(
                    projection.expression,
                    LogicalExpression::Literal(Value::Null)
                )
            });
            names.extend(nulls.filter_map(|projection| projection.alias.clone()));
        }
        _ => {}
    }
    for child in plan.children() {
        partly_bound_names(child, names);
    }
}

/// The variables the subqueries and pattern comprehensions of `expression`
/// name (see [`subplan_variables`]), or `None` when one names what is not known
/// here. In the body of a list comprehension, a list predicate or a `reduce`
/// the names those bind are their own.
pub(crate) fn subquery_reads(expression: &LogicalExpression) -> Option<HashSet<String>> {
    names_in_subqueries(expression, &subplan_variables)
}

/// The names the expressions of `plan` read that nothing in `plan` binds. A
/// name that a subquery or a comprehension in one binds is its own. `None`
/// when one names what is not known here.
pub(crate) fn unbound_reads(plan: &LogicalOperator) -> Option<HashSet<String>> {
    fn read(plan: &LogicalOperator, names: &mut HashSet<String>) -> Option<()> {
        for expression in plan.expressions() {
            add_all(names, names_in_subqueries(expression, &unbound_reads)?);
            collect_own_variables(expression, names);
        }
        (plan.children().into_iter()).try_for_each(|child| read(child, names))
    }

    subplan_variables(plan)?;
    let mut names = HashSet::new();
    read(plan, &mut names)?;
    let mut bound = HashSet::new();
    bound_names(plan, &mut bound);
    let mut paths = Vec::new();
    named_paths(plan, &mut paths);
    bound.extend(paths.iter().flat_map(|path| path_columns(path)));
    names.retain(|name| !bound.contains(name));
    Some(names)
}

/// The name of the column that a subquery reads by `name`, also behind [`HIDDEN_COLUMN`] and the
/// mark of a WITH that passes it on.
fn column_read(name: &str) -> String {
    let name = name.rsplit('\u{3}').next().unwrap_or_default();
    name.replace(HIDDEN_COLUMN, "")
}

/// The names of `plan`, a subquery, that its patterns bind and it does not read as a column too:
/// one that it does read is that column in its patterns as well.
fn bound_anew(plan: &LogicalOperator) -> Option<HashSet<String>> {
    let read: HashSet<_> = (unbound_reads(plan)?.iter().map(|name| column_read(name))).collect();
    let (names, lists) = subplan_reads(plan)?;
    Some(&(&names | &lists) - &read)
}

/// [`subquery_reads`], with `in_plan` giving the names of a subquery's plan.
pub(crate) fn names_in_subqueries(
    expression: &LogicalExpression,
    in_plan: &dyn Fn(&LogicalOperator) -> Option<HashSet<String>>,
) -> Option<HashSet<String>> {
    /// Adds the names in `expression` to `names`, and clears `known` when it
    /// has some that are not known.
    fn read(
        expression: &LogicalExpression,
        in_plan: &dyn Fn(&LogicalOperator) -> Option<HashSet<String>>,
        names: &mut HashSet<String>,
        known: &mut bool,
    ) {
        let mut own = HashSet::new();
        match expression {
            LogicalExpression::ExistsSubquery(plan)
            | LogicalExpression::CountSubquery(plan)
            | LogicalExpression::ValueSubquery(plan) => match in_plan(plan) {
                Some(read) => own = read,
                None => *known = false,
            },
            LogicalExpression::PatternComprehension {
                subplan,
                projection,
            } => match in_plan(subplan) {
                Some(in_pattern) => {
                    own = in_pattern;
                    let mut projected = HashSet::new();
                    collect_own_variables(projection, &mut projected);
                    read(projection, in_plan, &mut projected, known);
                    // `in_plan` has decided on the names of the pattern.
                    let pattern = subplan_variables(subplan).unwrap_or_default();
                    projected.retain(|name| !pattern.contains(name));
                    add_all(&mut own, projected);
                }
                None => *known = false,
            },
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => {
                read(map_expr, in_plan, &mut own, known);
                if let Some(filter) = filter_expr {
                    read(filter, in_plan, &mut own, known);
                }
                own.remove(variable);
                read(list_expr, in_plan, names, known);
            }
            LogicalExpression::ListPredicate {
                variable,
                list_expr,
                predicate,
                ..
            } => {
                read(predicate, in_plan, &mut own, known);
                own.remove(variable);
                read(list_expr, in_plan, names, known);
            }
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                read(expression, in_plan, &mut own, known);
                own.remove(accumulator);
                own.remove(variable);
                read(initial, in_plan, names, known);
                read(list, in_plan, names, known);
            }
            other => expression_children(other, &mut |child| {
                if let Node::Expression(child) = child {
                    read(child, in_plan, names, known);
                }
            }),
        }
        add_all(names, own);
    }

    if !crate::query::plan::has_subquery(expression) {
        return Some(HashSet::new());
    }
    let mut names = HashSet::new();
    let mut known = true;
    read(expression, in_plan, &mut names, &mut known);
    known.then_some(names)
}

/// Adds to `names` every name `plan` gives a variable at any place, in its subqueries too.
/// `false` when an operator does not tell its names.
pub(crate) fn names_given(plan: &LogicalOperator, names: &mut HashSet<String>) -> bool {
    let Some(bound) = plan.bound_variables(Some(&HashSet::new())) else {
        return false;
    };
    names.extend(bound);
    names_given_in_subqueries(plan, names)
        && plan
            .children()
            .into_iter()
            .all(|child| names_given(child, names))
}

/// [`names_given`] of the bodies in the expressions of `plan` itself. The columns a body takes from
/// its row are not names it gives: a misspelled one is among them.
fn names_given_in_subqueries(plan: &LogicalOperator, names: &mut HashSet<String>) -> bool {
    fn given(body: &LogicalOperator, names: &mut HashSet<String>) -> bool {
        names_given_in_subqueries(body, names)
            && body.children().into_iter().all(|child| given(child, names))
    }
    let mut known = true;
    for expression in plan.expressions() {
        if !crate::query::plan::has_subquery(expression) {
            continue;
        }
        let _ = visit_subqueries(&mut expression.clone(), &mut |subquery| {
            if let LogicalExpression::ExistsSubquery(body)
            | LogicalExpression::CountSubquery(body)
            | LogicalExpression::ValueSubquery(body) = subquery
            {
                bound_names(body, names);
                known &= subplan_variables(body).is_some() && given(body, names);
            }
            Ok(())
        });
    }
    known
}

/// Whether `plan` starts with an OPTIONAL MATCH: a left join of one empty row.
fn starts_with_optional_match(plan: &LogicalOperator) -> bool {
    match plan {
        LogicalOperator::LeftJoin(join) => {
            matches!(join.left.as_ref(), LogicalOperator::Empty)
                || starts_with_optional_match(&join.left)
        }
        LogicalOperator::Join(join) => starts_with_optional_match(&join.left),
        LogicalOperator::SubqueryJoin(join) => starts_with_optional_match(&join.left),
        LogicalOperator::Filter(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Project(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Return(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Aggregate(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Limit(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Skip(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Sort(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Distinct(op) => starts_with_optional_match(&op.input),
        LogicalOperator::Expand(op) => starts_with_optional_match(&op.input),
        LogicalOperator::NodeScan(op) => {
            op.input.as_deref().is_some_and(starts_with_optional_match)
        }
        LogicalOperator::EdgeScan(op) => {
            op.input.as_deref().is_some_and(starts_with_optional_match)
        }
        _ => false,
    }
}

/// The names `plan` binds itself: its pattern variables, projection and
/// aggregate aliases, and the variables of `UNWIND` and `LET`.
pub(crate) fn bound_names(plan: &LogicalOperator, names: &mut HashSet<String>) {
    match plan {
        LogicalOperator::NodeScan(scan) => {
            names.insert(scan.variable.clone());
        }
        LogicalOperator::EdgeScan(scan) => {
            names.insert(scan.variable.clone());
        }
        LogicalOperator::Expand(expand) => {
            names.insert(expand.from_variable.clone());
            names.insert(expand.to_variable.clone());
            names.extend(expand.edge_variable.iter().cloned());
            names.extend(expand.path_alias.iter().cloned());
        }
        LogicalOperator::ShortestPath(path) => {
            names.insert(path.source_var.clone());
            names.insert(path.target_var.clone());
            names.insert(path.path_alias.clone());
            names.extend(path.element_variables().cloned());
        }
        LogicalOperator::Project(project) => {
            names.extend(project.projections.iter().filter_map(|p| p.alias.clone()));
        }
        LogicalOperator::Return(ret) => {
            names.extend(ret.items.iter().filter_map(|item| item.alias.clone()));
        }
        // A group key only reads a name: one the subquery binds is bound by
        // its pattern, and one from the outer row stays an outer value.
        LogicalOperator::Aggregate(aggregate) => {
            names.extend(aggregate.aggregates.iter().filter_map(|a| a.alias.clone()));
        }
        LogicalOperator::Unwind(unwind) => {
            names.insert(unwind.variable.clone());
            names.extend(unwind.ordinality_var.iter().cloned());
            names.extend(unwind.offset_var.iter().cloned());
        }
        LogicalOperator::Bind(bind) => {
            names.insert(bind.variable.clone());
        }
        _ => {}
    }
    for child in plan.children() {
        bound_names(child, names);
    }
}

/// Every variable name `plan`, the body of a subquery, binds or reads, also in
/// the subqueries of its expressions; `None` when it has an operator this does
/// not look into. Not the paths its patterns name: each is the body's own, also
/// when the row has a path of that name, and no name the two share.
pub(crate) fn subplan_variables(plan: &LogicalOperator) -> Option<HashSet<String>> {
    let mut names = HashSet::new();
    if !plan_names(plan, &mut names) {
        return None;
    }
    let mut paths = Vec::new();
    crate::query::optimizer::named_paths(plan, &mut paths);
    for path in &paths {
        names.remove(path);
    }
    Some(names)
}

/// Adds the [`subplan_variables`] of `body`, a subquery in a plan; false when
/// they are not known.
///
/// Not inlined: [`expression_names`] calls itself once per level of the expression.
#[inline(never)]
fn body_names(body: &LogicalOperator, names: &mut HashSet<String>) -> bool {
    subplan_variables(body)
        .map(|own| crate::query::plan::add_all(names, own))
        .is_some()
}

/// [`subplan_variables`] without the names `plan` gives a column of its own:
/// an alias of a `RETURN`, a `WITH` or an aggregate that nothing below it
/// names. What names it above (an `ORDER BY`, a `HAVING`) reads that column. An
/// alias in one part leaves the name out for all of `plan`, which can be a name
/// too few and never one too many. Then the lists that repeated parts of several edges give.
pub(crate) fn subplan_reads(plan: &LogicalOperator) -> Option<(HashSet<String>, HashSet<String>)> {
    fn given(plan: &LogicalOperator, names: &mut HashSet<String>, lists: &mut HashSet<String>) {
        let mut below = HashSet::new();
        let (aliases, known): (Vec<&String>, bool) = match plan {
            LogicalOperator::Return(ret) => (
                ret.items.iter().filter_map(|i| i.alias.as_ref()).collect(),
                plan_names(plan, &mut below),
            ),
            LogicalOperator::Project(project) => (
                (project.projections.iter())
                    .filter_map(|p| p.alias.as_ref())
                    .collect(),
                plan_names(plan, &mut below),
            ),
            LogicalOperator::Aggregate(aggregate) => {
                let mut without_having = aggregate.clone();
                without_having.having = None;
                (
                    (aggregate.aggregates.iter())
                        .filter_map(|a| a.alias.as_ref())
                        .collect(),
                    plan_names(&LogicalOperator::Aggregate(without_having), &mut below),
                )
            }
            _ => (Vec::new(), false),
        };
        if let LogicalOperator::Project(part) = plan {
            let several = (part.group_variables.iter()).filter(|_| !part.pass_through_input);
            lists.extend(several.map(|(name, _)| name.clone()));
        }
        if known {
            let own = aliases.into_iter().filter(|alias| !below.contains(*alias));
            names.extend(own.cloned());
        }
        for expression in plan.expressions() {
            let mut expression = expression.clone();
            let _ = visit_subqueries(&mut expression, &mut |subquery| {
                if let LogicalExpression::ExistsSubquery(plan)
                | LogicalExpression::CountSubquery(plan)
                | LogicalExpression::ValueSubquery(plan) = subquery
                {
                    given(plan, names, lists);
                }
                Ok(())
            });
        }
        for child in plan.children() {
            given(child, names, lists);
        }
    }

    let mut read = subplan_variables(plan)?;
    let (mut own, mut lists) = (HashSet::new(), HashSet::new());
    given(plan, &mut own, &mut lists);
    read.retain(|name| !own.contains(name));
    Some((read, lists))
}

fn plan_names(plan: &LogicalOperator, names: &mut HashSet<String>) -> bool {
    match plan {
        LogicalOperator::NodeScan(scan) => {
            names.insert(scan.variable.clone());
            scan.input
                .as_deref()
                .is_none_or(|input| plan_names(input, names))
        }
        LogicalOperator::EdgeScan(scan) => {
            names.insert(scan.variable.clone());
            scan.input
                .as_deref()
                .is_none_or(|input| plan_names(input, names))
        }
        LogicalOperator::Expand(expand) => {
            names.insert(expand.from_variable.clone());
            names.insert(expand.to_variable.clone());
            names.extend(expand.edge_variable.iter().cloned());
            names.extend(expand.path_alias.iter().cloned());
            plan_names(&expand.input, names)
        }
        LogicalOperator::ShortestPath(path) => {
            names.insert(path.source_var.clone());
            names.insert(path.target_var.clone());
            names.insert(path.path_alias.clone());
            names.extend(path.element_variables().cloned());
            path.conditions()
                .all(|condition| expression_names(&condition.predicate, names))
                && plan_names(&path.input, names)
        }
        LogicalOperator::Filter(filter) => {
            expression_names(&filter.predicate, names) && plan_names(&filter.input, names)
        }
        LogicalOperator::Project(project) => {
            project
                .projections
                .iter()
                .all(|projection| expression_names(&projection.expression, names))
                && plan_names(&project.input, names)
        }
        LogicalOperator::Return(ret) => {
            ret.items
                .iter()
                .all(|item| expression_names(&item.expression, names))
                && plan_names(&ret.input, names)
        }
        LogicalOperator::Aggregate(aggregate) => {
            aggregate
                .group_by
                .iter()
                .all(|key| expression_names(key, names))
                && aggregate.aggregates.iter().all(|aggregate| {
                    aggregate
                        .expression
                        .iter()
                        .chain(&aggregate.expression2)
                        .all(|expression| expression_names(expression, names))
                })
                && aggregate
                    .having
                    .as_ref()
                    .is_none_or(|having| expression_names(having, names))
                && plan_names(&aggregate.input, names)
        }
        LogicalOperator::Sort(sort) => {
            sort.keys
                .iter()
                .all(|key| expression_names(&key.expression, names))
                && plan_names(&sort.input, names)
        }
        LogicalOperator::Limit(limit) => plan_names(&limit.input, names),
        LogicalOperator::Skip(skip) => plan_names(&skip.input, names),
        LogicalOperator::Distinct(distinct) => plan_names(&distinct.input, names),
        LogicalOperator::Unwind(unwind) => {
            names.insert(unwind.variable.clone());
            expression_names(&unwind.expression, names) && plan_names(&unwind.input, names)
        }
        LogicalOperator::Bind(bind) => {
            names.insert(bind.variable.clone());
            expression_names(&bind.expression, names) && plan_names(&bind.input, names)
        }
        LogicalOperator::Join(join) => {
            join.conditions.iter().all(|condition| {
                expression_names(&condition.left, names)
                    && expression_names(&condition.right, names)
            }) && plan_names(&join.left, names)
                && plan_names(&join.right, names)
        }
        LogicalOperator::LeftJoin(join) => {
            join.condition
                .as_ref()
                .is_none_or(|condition| expression_names(condition, names))
                && plan_names(&join.left, names)
                && plan_names(&join.right, names)
        }
        LogicalOperator::AntiJoin(join) => {
            plan_names(&join.left, names) && plan_names(&join.right, names)
        }
        LogicalOperator::SubqueryJoin(join) => {
            names.extend(
                join.sides
                    .iter()
                    .flat_map(|side| side.shared.iter().cloned()),
            );
            names.extend(join.marks().map(str::to_string));
            plan_names(&join.left, names)
                && join.sides.iter().all(|side| body_names(&side.plan, names))
        }
        LogicalOperator::Apply(apply) => {
            names.extend(apply.shared_variables.iter().cloned());
            plan_names(&apply.input, names) && plan_names(&apply.subplan, names)
        }
        LogicalOperator::ParameterScan(scan) => {
            names.extend(scan.columns.iter().cloned());
            true
        }
        LogicalOperator::Union(union) => union.inputs.iter().all(|input| plan_names(input, names)),
        LogicalOperator::Empty => true,
        _ => false,
    }
}

/// Adds the names that `expression` reads of the rows around it: its own, and those that its
/// subqueries read and do not bind. A name that a subquery binds is a variable of its own, also
/// where a later clause binds the same name, unless `row` has it: the names of the rows before
/// the pattern that `expression` stands in, which every subquery in it sees.
pub(crate) fn names_read(
    expression: &LogicalExpression,
    row: Option<&HashSet<String>>,
    names: &mut HashSet<String>,
) {
    if !crate::query::plan::has_subquery(expression) {
        collect_expression_variables(expression, names);
        return;
    }
    // The projection of a pattern comprehension reads what its pattern binds.
    collect_own_variables(expression, names);
    let mut named = HashSet::new();
    // Where a subquery names more than is known here, the ones known are read all the same.
    expression_names(expression, &mut named);
    let mut bound = HashSet::new();
    crate::query::limits::names_bound_inside(expression, &mut bound);
    named.retain(|name| !bound.contains(name) || row.is_some_and(|row| row.contains(name)));
    add_all(names, named);
}

/// [`collect_expression_variables`], without what the pattern comprehensions of `expression` read.
fn collect_own_variables(expression: &LogicalExpression, names: &mut HashSet<String>) {
    fn holds_comprehension(expression: &LogicalExpression) -> bool {
        let mut holds = matches!(expression, LogicalExpression::PatternComprehension { .. });
        expression_children(expression, &mut |child| {
            if let Node::Expression(child) = child {
                holds = holds || holds_comprehension(child);
            }
        });
        holds
    }
    if holds_comprehension(expression) {
        collect_expression_variables(&without_comprehensions(expression.clone()), names);
    } else {
        collect_expression_variables(expression, names);
    }
}

/// `expression` with null for each pattern comprehension.
fn without_comprehensions(expression: LogicalExpression) -> LogicalExpression {
    match expression {
        LogicalExpression::PatternComprehension { .. } => LogicalExpression::Literal(Value::Null),
        other => other.map_children(without_comprehensions),
    }
}

/// Adds every name `expression` names, those in its subqueries included; false when a subquery
/// has an operator this does not look into. The variable of a list expression (the `x` of
/// `any(x IN list WHERE x = 1)`) is its own, not a name.
pub(crate) fn expression_names(
    expression: &LogicalExpression,
    names: &mut HashSet<String>,
) -> bool {
    match expression {
        LogicalExpression::Variable(name)
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name) => {
            names.insert(name.clone());
            true
        }
        LogicalExpression::Property { variable, .. } => {
            names.insert(variable.clone());
            true
        }
        LogicalExpression::Literal(_) | LogicalExpression::Parameter(_) => true,
        LogicalExpression::Binary { left, right, .. } => {
            expression_names(left, names) && expression_names(right, names)
        }
        LogicalExpression::Unary { operand, .. } => expression_names(operand, names),
        LogicalExpression::FunctionCall { args, .. }
        | LogicalExpression::SparqlCall { args, .. }
        | LogicalExpression::List(args) => args.iter().all(|arg| expression_names(arg, names)),
        LogicalExpression::Map(entries) => entries
            .iter()
            .all(|(_, value)| expression_names(value, names)),
        LogicalExpression::IndexAccess { base, index } => {
            expression_names(base, names) && expression_names(index, names)
        }
        LogicalExpression::MapAccess { base, .. } => expression_names(base, names),
        LogicalExpression::SliceAccess { base, start, end } => {
            expression_names(base, names)
                && start.as_deref().is_none_or(|e| expression_names(e, names))
                && end.as_deref().is_none_or(|e| expression_names(e, names))
        }
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand
                .as_deref()
                .is_none_or(|e| expression_names(e, names))
                && when_clauses.iter().all(|(condition, result)| {
                    expression_names(condition, names) && expression_names(result, names)
                })
                && else_clause
                    .as_deref()
                    .is_none_or(|e| expression_names(e, names))
        }
        // The names these bind are their own in their bodies.
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => {
            let each = filter_expr.as_deref().into_iter().chain([&**map_expr]);
            expression_names(list_expr, names) && names_but(&[variable], each, names)
        }
        LogicalExpression::ListPredicate {
            variable,
            list_expr,
            predicate,
            ..
        } => expression_names(list_expr, names) && names_but(&[variable], [&**predicate], names),
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => {
            expression_names(initial, names)
                && expression_names(list, names)
                && names_but(&[accumulator, variable], [&**expression], names)
        }
        LogicalExpression::MapProjection { base, entries } => {
            names.insert(base.clone());
            entries.iter().all(|entry| match entry {
                MapProjectionEntry::LiteralEntry(_, value) => expression_names(value, names),
                MapProjectionEntry::PropertySelector(_) | MapProjectionEntry::AllProperties => true,
            })
        }
        LogicalExpression::ExistsSubquery(subplan)
        | LogicalExpression::CountSubquery(subplan)
        | LogicalExpression::ValueSubquery(subplan) => body_names(subplan, names),
        LogicalExpression::PatternComprehension {
            subplan,
            projection,
        } => plan_names(subplan, names) && expression_names(projection, names),
    }
}

/// [`expression_names`] of `expressions` without `own`, the variables they have of their own.
///
/// Not inlined: [`expression_names`] calls itself once per level of the expression.
#[inline(never)]
fn names_but<'a>(
    own: &[&String],
    expressions: impl IntoIterator<Item = &'a LogicalExpression>,
    names: &mut HashSet<String>,
) -> bool {
    let mut named = HashSet::new();
    let known = expressions
        .into_iter()
        .all(|expression| expression_names(expression, &mut named));
    named.retain(|name| !own.contains(&name));
    add_all(names, named);
    known
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::plan::{AggregateExpr, AggregateFunction, AggregateOp, NodeScanOp};

    /// The variable of a list expression is not a name where it holds: it is one
    /// in the list itself, which is read outside it.
    #[test]
    fn a_variable_of_a_list_expression_is_not_a_name() {
        let variable = |name: &str| Box::new(LogicalExpression::Variable(name.into()));
        let both = || {
            Box::new(LogicalExpression::List(vec![
                *variable("x"),
                *variable("sum"),
                *variable("row"),
            ]))
        };
        let names = |expression: LogicalExpression| {
            let mut names = HashSet::new();
            assert!(expression_names(&expression, &mut names));
            let mut names: Vec<_> = names.into_iter().collect();
            names.sort_unstable();
            names
        };
        let comprehension = |list: &str| LogicalExpression::ListComprehension {
            variable: "x".into(),
            list_expr: variable(list),
            filter_expr: Some(both()),
            map_expr: both(),
        };
        assert_eq!(names(comprehension("list")), ["list", "row", "sum"]);
        assert_eq!(names(comprehension("x")), ["row", "sum", "x"]);
        assert_eq!(
            names(LogicalExpression::ListPredicate {
                kind: crate::query::plan::ListPredicateKind::Any,
                variable: "x".into(),
                list_expr: variable("list"),
                predicate: both(),
            }),
            ["list", "row", "sum"]
        );
        assert_eq!(
            names(LogicalExpression::Reduce {
                accumulator: "sum".into(),
                initial: variable("start"),
                variable: "x".into(),
                list: variable("list"),
                expression: both(),
            }),
            ["list", "row", "start"]
        );
    }

    /// What a body with an operator that is not looked into (here a `CALL`) reads
    /// is not known, also below another body: the `x` it yields is no read.
    #[test]
    fn the_reads_of_a_body_with_an_unknown_operator_are_not_known() {
        use crate::query::plan::{CallProcedureOp, CallWrites, ReturnOp};

        let returned = |expression, input| {
            LogicalOperator::Return(ReturnOp {
                items: vec![ReturnItem {
                    expression,
                    alias: None,
                }],
                distinct: false,
                input: Box::new(input),
            })
        };
        let body = |input| returned(LogicalExpression::Variable("x".into()), input);
        let above = |body| {
            let exists = LogicalExpression::ExistsSubquery(Box::new(body));
            returned(exists, LogicalOperator::Empty)
        };
        let call = || {
            LogicalOperator::CallProcedure(CallProcedureOp {
                name: vec!["mine".into()],
                arguments: Vec::new(),
                yield_items: None,
                writes: CallWrites::Nothing,
            })
        };
        assert_eq!(unbound_reads(&body(call())), None);
        assert_eq!(unbound_reads(&above(body(call()))), None);

        let read = Some(HashSet::from(["x".to_string()]));
        let empty = || LogicalOperator::Empty;
        assert_eq!(unbound_reads(&body(empty())), read);
        assert_eq!(unbound_reads(&above(body(empty()))), read);
    }

    /// A subquery grouping by a name its patterns do not bind (here `k`, an
    /// outer `UNWIND` variable) reads that outer value, so it runs per row;
    /// grouping by its own pattern variable does not.
    #[test]
    fn a_group_key_from_the_outer_row_is_an_outer_value() {
        let grouped_by = |key: &str| {
            LogicalOperator::Aggregate(AggregateOp {
                group_by: vec![LogicalExpression::Variable(key.into())],
                aggregates: vec![AggregateExpr {
                    function: AggregateFunction::Count,
                    expression: Some(LogicalExpression::Variable("p".into())),
                    expression2: None,
                    distinct: false,
                    alias: Some("c".into()),
                    percentile: None,
                    separator: None,
                    keep_nulls: false,
                }],
                input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "p".into(),
                    label: None,
                    input: None,
                })),
                having: None,
            })
        };
        assert!(reads_outer_values(&grouped_by("k"), None));
        assert!(!reads_outer_values(&grouped_by("p"), None));
    }

    /// A VALUE subquery returns the one column of its RETURN, also through
    /// ordering and in every part of a UNION (which must agree).
    #[test]
    fn the_returned_column_of_a_value_subquery() {
        use crate::query::plan::{ReturnOp, UnionOp};

        let returning = |alias: &str| {
            LogicalOperator::Return(ReturnOp {
                items: vec![ReturnItem {
                    expression: LogicalExpression::Variable("f".into()),
                    alias: Some(alias.into()),
                }],
                distinct: false,
                input: Box::new(LogicalOperator::Empty),
            })
        };
        let union = |a: &str, b: &str| {
            LogicalOperator::Union(UnionOp {
                inputs: vec![returning(a), returning(b)],
            })
        };
        assert_eq!(returned_column(&returning("n")), Some("n".to_string()));
        assert_eq!(returned_column(&union("n", "n")), Some("n".to_string()));
        assert_eq!(returned_column(&union("n", "m")), None);
    }

    /// A name only the optional part binds, or one a side of a union gives as
    /// null, ties no row of the body to the outer row: such a body runs per row
    /// when that row has the name, and stays a join when it is the body's own.
    #[test]
    fn a_name_bound_in_part_runs_per_row_when_the_row_has_it() {
        use crate::query::plan::{LeftJoinOp, UnionOp};

        let node = |variable: &str| {
            LogicalOperator::NodeScan(NodeScanOp {
                variable: variable.into(),
                label: None,
                input: None,
            })
        };
        let optional = LogicalOperator::LeftJoin(LeftJoinOp {
            left: Box::new(node("b")),
            right: Box::new(node("a")),
            condition: None,
        });
        let side = |value: LogicalExpression, input| {
            LogicalOperator::Project(ProjectOp {
                projections: vec![Projection {
                    expression: value,
                    alias: Some("a".into()),
                }],
                input: Box::new(input),
                pass_through_input: false,
                group_variables: Vec::new(),
            })
        };
        let bound = side(LogicalExpression::Variable("a".into()), node("a"));
        let null = side(LogicalExpression::Literal(Value::Null), node("b"));
        let union = |inputs| LogicalOperator::Union(UnionOp { inputs });
        let row = |name: &str| HashSet::from([name.to_string()]);
        for body in [&optional, &union(vec![bound.clone(), null])] {
            assert!(reads_outer_values(body, Some(&row("a"))));
            assert!(!reads_outer_values(body, Some(&row("z"))));
            assert!(reads_outer_values(body, None));
        }
        assert!(!reads_outer_values(&optional, Some(&row("b"))));
        let every_side = union(vec![bound.clone(), bound]);
        assert!(!reads_outer_values(&every_side, Some(&row("a"))));
    }

    /// The right side of a join starts from the outer row where it reads a name of that row
    /// and does not bind it. Any other keeps its plan, and gets only the names it uses.
    #[test]
    fn the_right_side_of_a_join_starts_from_the_row_only_where_it_reads_it() {
        use crate::query::plan::{JoinCondition, JoinType};

        let variable = |name: &str| LogicalExpression::Variable(name.into());
        let node = |name: &str| {
            Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: name.into(),
                label: None,
                input: None,
            }))
        };
        let reading = |name: &str, input| {
            LogicalOperator::Filter(FilterOp {
                predicate: LogicalExpression::Unary {
                    op: crate::query::plan::UnaryOp::IsNotNull,
                    operand: Box::new(variable(name)),
                },
                input,
                pushdown_hint: None,
            })
        };
        let row = ParameterScanOp {
            columns: vec!["d".into(), "e".into()],
        };
        let started = |left: LogicalOperator, right: LogicalOperator| {
            let mut body = LogicalOperator::Join(JoinOp {
                left: Box::new(left),
                right: Box::new(right),
                join_type: JoinType::Inner,
                conditions: vec![JoinCondition {
                    left: variable("c"),
                    right: variable("c"),
                }],
            });
            assert!(seed_with_parameters(&mut body, &row));
            let LogicalOperator::Join(join) = body else {
                panic!("not a join: {body:?}");
            };
            let columns = |mut side: &LogicalOperator| loop {
                side = match side {
                    LogicalOperator::Filter(filter) => &filter.input,
                    LogicalOperator::NodeScan(NodeScanOp {
                        input: Some(input), ..
                    }) => input,
                    LogicalOperator::ParameterScan(scan) => return Some(scan.columns.clone()),
                    _ => return None,
                }
            };
            (columns(&join.left), columns(&join.right))
        };
        let both = Some(row.columns.clone());
        assert_eq!(started(*node("c"), *node("c")), (both.clone(), None));
        assert_eq!(
            started(reading("d", node("c")), *node("c")),
            (both.clone(), None)
        );
        assert_eq!(
            started(*node("c"), reading("d", node("c"))),
            (both.clone(), Some(vec!["d".into()]))
        );
        // Bound on the right: the join compares it. On the left: not the row's to give
        assert_eq!(
            started(*node("c"), reading("d", node("d"))),
            (both.clone(), None)
        );
        assert_eq!(started(*node("d"), reading("d", node("c"))), (both, None));
    }

    /// A subquery that starts with OPTIONAL MATCH runs per row (its row of
    /// nulls binds no shared variable), also under a node or edge scan.
    #[test]
    fn a_subquery_that_starts_with_optional_match_runs_per_row() {
        use crate::query::plan::{EdgeScanOp, LeftJoinOp};

        let optional = || {
            Box::new(LogicalOperator::LeftJoin(LeftJoinOp {
                left: Box::new(LogicalOperator::Empty),
                right: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                    variable: "p".into(),
                    label: None,
                    input: None,
                })),
                condition: None,
            }))
        };
        let under_a_node_scan = LogicalOperator::NodeScan(NodeScanOp {
            variable: "q".into(),
            label: None,
            input: Some(optional()),
        });
        let under_an_edge_scan = LogicalOperator::EdgeScan(EdgeScanOp {
            variable: "r".into(),
            edge_types: Vec::new(),
            input: Some(optional()),
        });
        assert!(reads_outer_values(&optional(), None));
        assert!(reads_outer_values(&under_a_node_scan, None));
        assert!(reads_outer_values(&under_an_edge_scan, None));
    }
}
