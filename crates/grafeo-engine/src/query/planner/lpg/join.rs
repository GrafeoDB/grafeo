//! Join, union, and distinct planning.

use super::{
    ApplyOp, ApplyOperator, DistinctOp, Error, ExceptOp, HashJoinOperator, IntersectOp, JoinOp,
    JoinType, LeapfrogJoinOperator, LogicalExpression, LogicalOperator, MultiWayJoinOp, Operator,
    OtherwiseOp, ParameterScanOperator, PhysicalJoinType, ProjectExpr, ProjectOperator, Result,
    UnionOp, Value, common, resolved_column_name,
};
use crate::query::plan::{
    BuiltinFunction, DelimScanOp, LimitOp, ParameterScanOp, ProjectOp, Projection, ReturnItem,
    ReturnOp, SkipOp, SortKey, SortOp, SubqueryJoinOp, SubquerySide, SubqueryTest,
};
use grafeo_common::types::LogicalType;
use grafeo_core::execution::operators::{DelimBuffer, DelimReplayOperator, Steps};

impl super::Planner {
    /// Plans a JOIN operator.
    ///
    /// When join conditions reference shared variables, deduplicates the output
    /// columns by projecting out the right-side copies (whose values are equal
    /// to the left-side copies due to the join condition).
    pub(super) fn plan_join(&self, join: &JoinOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (left_op, left_columns) = self.plan_operator(&join.left)?;
        // After a write the right side reads the store as the write left it.
        let left_writes = super::after_write::right_side_runs_after_a_write(&join.left);
        let plan_right = || self.plan_after_a_write(left_writes, &join.right);
        let (right_op, right_columns) = match join.join_type {
            JoinType::Semi | JoinType::Anti => self.plan_aside(plan_right)?,
            _ => self.plan_beside(&left_columns, plan_right)?,
        };

        // One name is one element: a pattern that binds a name the other side has must meet
        // it there (`close_cycles`), else a write after it changes what no match gave.
        debug_assert!(
            left_columns
                .iter()
                .filter(|column| right_columns.contains(column))
                .all(|shared| {
                    let is_it = |side: &LogicalExpression| {
                        matches!(side, LogicalExpression::Variable(name) if name == shared)
                    };
                    join.conditions
                        .iter()
                        .any(|condition| is_it(&condition.left) && is_it(&condition.right))
                }),
            "a join of {left_columns:?} with {right_columns:?} does not compare each name both have"
        );

        // Full column list before deduplication (HashJoin produces all columns)
        let mut all_columns = left_columns.clone();
        all_columns.extend(right_columns.clone());

        // Convert join type
        let physical_join_type = match join.join_type {
            JoinType::Inner => PhysicalJoinType::Inner,
            JoinType::Left => PhysicalJoinType::Left,
            JoinType::Right => PhysicalJoinType::Right,
            JoinType::Full => PhysicalJoinType::Full,
            JoinType::Cross => PhysicalJoinType::Cross,
            JoinType::Semi => PhysicalJoinType::Semi,
            JoinType::Anti => PhysicalJoinType::Anti,
        };

        // Build key columns from join conditions
        let (probe_keys, build_keys): (Vec<usize>, Vec<usize>) = if join.conditions.is_empty() {
            // Cross join - no keys
            (vec![], vec![])
        } else {
            join.conditions
                .iter()
                .filter_map(|cond| {
                    // Try to extract column indices from expressions
                    let left_idx = self.expression_to_column(&cond.left, &left_columns).ok()?;
                    let right_idx = self
                        .expression_to_column(&cond.right, &right_columns)
                        .ok()?;
                    Some((left_idx, right_idx))
                })
                .unzip()
        };

        let output_schema = self.derive_schema_from_columns(&all_columns);

        let mut hash_join = HashJoinOperator::new(
            left_op,
            right_op,
            probe_keys,
            build_keys,
            physical_join_type,
            output_schema,
        );
        // After a write (`... CREATE ... WITH h MATCH (h)-[:R]->(q), (q)<-[:R]-(g)`)
        // the left side is read first, so that the right side sees what every
        // left row wrote; the hash join reads its right side first otherwise.
        if left_writes {
            hash_join = hash_join.with_probe_first();
        }
        let join_op: Box<dyn Operator> = Box::new(hash_join);

        // Deduplicate shared variable columns: right-side columns that also
        // appear on the left are redundant (the join guarantees equality).
        // Skip deduplication for CROSS joins (no equality guarantee).
        // For RIGHT/FULL joins, use COALESCE to prefer the non-NULL side.
        if matches!(join.join_type, JoinType::Cross) || join.conditions.is_empty() {
            return Ok((join_op, all_columns));
        }
        let needs_coalesce = matches!(join.join_type, JoinType::Right | JoinType::Full);

        let left_count = left_columns.len();
        let mut proj_exprs: Vec<ProjectExpr> = Vec::new();
        let mut deduped_columns: Vec<String> = Vec::new();
        let mut has_duplicates = false;

        for (li, col_name) in left_columns.iter().enumerate() {
            if needs_coalesce {
                if let Some(ri) = right_columns.iter().position(|c| c == col_name) {
                    proj_exprs.push(ProjectExpr::Coalesce {
                        first: li,
                        second: left_count + ri,
                    });
                    has_duplicates = true;
                } else {
                    proj_exprs.push(ProjectExpr::Column(li));
                }
            } else {
                proj_exprs.push(ProjectExpr::Column(li));
            }
            deduped_columns.push(col_name.clone());
        }

        for (ri, col_name) in right_columns.iter().enumerate() {
            if !deduped_columns.contains(col_name) {
                proj_exprs.push(ProjectExpr::Column(left_count + ri));
                deduped_columns.push(col_name.clone());
            } else {
                has_duplicates = true;
            }
        }

        if !has_duplicates {
            return Ok((join_op, deduped_columns));
        }

        let proj_schema = self.derive_schema_from_columns(&deduped_columns);
        let operator: Box<dyn Operator> =
            Box::new(ProjectOperator::new(join_op, proj_exprs, proj_schema));

        Ok((operator, deduped_columns))
    }

    /// Plans a multi-way leapfrog join (WCOJ) operator.
    ///
    /// Materializes each input into a sorted trie and uses `LeapfrogJoinOperator`
    /// for worst-case optimal intersection.
    pub(super) fn plan_multi_way_join(
        &self,
        mwj: &MultiWayJoinOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // Plan each input, collecting operators and their column lists
        let mut input_ops: Vec<Box<dyn Operator>> = Vec::with_capacity(mwj.inputs.len());
        let mut input_columns: Vec<Vec<String>> = Vec::with_capacity(mwj.inputs.len());

        for input in &mwj.inputs {
            let (op, cols) =
                self.plan_beside(&input_columns.concat(), || self.plan_operator(input))?;
            input_ops.push(op);
            input_columns.push(cols);
        }

        debug_assert!(
            input_columns.iter().enumerate().all(|(input, columns)| {
                columns.iter().all(|name| {
                    mwj.shared_variables.contains(name)
                        || !input_columns[..input]
                            .iter()
                            .any(|other| other.contains(name))
                })
            }),
            "a join of {input_columns:?} on {:?} does not compare each name two inputs have",
            mwj.shared_variables
        );

        // For each input, find the column indices of the shared variables (join keys)
        let mut join_key_indices: Vec<Vec<usize>> = Vec::with_capacity(mwj.inputs.len());
        for cols in &input_columns {
            let mut key_indices = Vec::new();
            for shared_var in &mwj.shared_variables {
                if let Some(idx) = cols.iter().position(|c| c == shared_var) {
                    key_indices.push(idx);
                }
            }
            join_key_indices.push(key_indices);
        }

        // Build combined output columns: shared variables first (deduplicated),
        // then remaining columns from each input
        let mut output_columns: Vec<String> = mwj.shared_variables.clone();
        let mut output_column_mapping: Vec<(usize, usize)> = Vec::new();

        // Map shared variables from the first input that has them
        for shared_var in &mwj.shared_variables {
            let mut found = false;
            for (input_idx, cols) in input_columns.iter().enumerate() {
                if let Some(col_idx) = cols.iter().position(|c| c == shared_var) {
                    output_column_mapping.push((input_idx, col_idx));
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(Error::Internal(format!(
                    "Shared variable '{}' not found in any input",
                    shared_var
                )));
            }
        }

        // Add non-shared columns from each input
        for (input_idx, cols) in input_columns.iter().enumerate() {
            for (col_idx, col_name) in cols.iter().enumerate() {
                if !mwj.shared_variables.contains(col_name) {
                    output_columns.push(col_name.clone());
                    output_column_mapping.push((input_idx, col_idx));
                }
            }
        }

        let output_schema = self.derive_schema_from_columns(&output_columns);

        let operator: Box<dyn Operator> = Box::new(LeapfrogJoinOperator::new(
            input_ops,
            join_key_indices,
            output_schema,
            output_column_mapping,
        ));

        Ok((operator, output_columns))
    }

    /// Extracts a column index from an expression.
    pub(super) fn expression_to_column(
        &self,
        expr: &LogicalExpression,
        columns: &[String],
    ) -> Result<usize> {
        match expr {
            LogicalExpression::Variable(name) => columns
                .iter()
                .position(|c| c == name)
                .ok_or_else(|| Error::Internal(format!("Variable '{}' not found", name))),
            _ => Err(Error::Internal(
                "Only variables supported in join conditions".to_string(),
            )),
        }
    }

    /// Plans a UNION operator.
    ///
    /// Branches are combined by position and the output takes the widest
    /// branch; narrower branches are padded with NULL so every chunk has the
    /// same width. User-written Cypher/GQL UNIONNs are checked for matching
    /// columns in the translators, so padding only applies to internal unions.
    pub(super) fn plan_union(&self, union: &UnionOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let planned = self.plan_branches(&union.inputs)?;

        // Pad narrower branches with NULL up to the widest branch.
        let mut unified_columns: Vec<String> = Vec::new();
        for (_, cols) in &planned {
            for (i, col) in cols.iter().enumerate() {
                if i == unified_columns.len() {
                    unified_columns.push(col.clone());
                }
            }
        }

        let unified_schema = self.derive_schema_from_columns(&unified_columns);
        let width = unified_columns.len();

        // Null-pad each narrower branch's trailing positions so the core
        // UnionOperator never forwards a short chunk. A full-width branch passes
        // through unwrapped (positional union keeps its values in place; the
        // output column names are taken from `unified_columns`).
        let inputs: Vec<Box<dyn Operator>> = planned
            .into_iter()
            .map(|(op, cols)| {
                if cols.len() == width {
                    return op;
                }
                let projections: Vec<ProjectExpr> = (0..width)
                    .map(|i| {
                        if i < cols.len() {
                            ProjectExpr::Column(i)
                        } else {
                            ProjectExpr::Constant(Value::Null)
                        }
                    })
                    .collect();
                Box::new(ProjectOperator::new(
                    op,
                    projections,
                    unified_schema.clone(),
                )) as Box<dyn Operator>
            })
            .collect();

        common::build_union(inputs, unified_columns, unified_schema)
    }

    /// Plans a DISTINCT operator.
    pub(super) fn plan_distinct(
        &self,
        distinct: &DistinctOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (input_op, columns) = self.plan_operator(&distinct.input)?;
        Ok(common::build_distinct(
            input_op,
            columns,
            distinct.columns.as_deref(),
            self.session_context.temporal_comparison,
        ))
    }

    /// Plans an EXCEPT operator.
    pub(super) fn plan_except(
        &self,
        except: &ExceptOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let mut planned = self.plan_branches([except.left.as_ref(), except.right.as_ref()])?;
        let (right_op, _) = planned.pop().expect("two branches planned");
        let (left_op, columns) = planned.pop().expect("two branches planned");
        Ok(common::build_except(
            left_op,
            right_op,
            columns,
            except.all,
            self.session_context.temporal_comparison,
        ))
    }

    /// Plans an INTERSECT operator.
    pub(super) fn plan_intersect(
        &self,
        intersect: &IntersectOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let mut planned =
            self.plan_branches([intersect.left.as_ref(), intersect.right.as_ref()])?;
        let (right_op, _) = planned.pop().expect("two branches planned");
        let (left_op, columns) = planned.pop().expect("two branches planned");
        Ok(common::build_intersect(
            left_op,
            right_op,
            columns,
            intersect.all,
            self.session_context.temporal_comparison,
        ))
    }

    /// Plans an OTHERWISE operator.
    pub(super) fn plan_otherwise(
        &self,
        otherwise: &OtherwiseOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let mut planned =
            self.plan_branches([otherwise.left.as_ref(), otherwise.right.as_ref()])?;
        let (right_op, _) = planned.pop().expect("two branches planned");
        let (left_op, columns) = planned.pop().expect("two branches planned");
        Ok(common::build_otherwise(left_op, right_op, columns))
    }

    /// Plans the joins of a filter with its decorrelated subqueries (see
    /// `optimizer::delim`), in a loop: each side is a step over the rows the
    /// side before it keeps (see [`Steps`]).
    pub(super) fn plan_subquery_join(
        &self,
        join: &SubqueryJoinOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (rows, mut columns) = self.plan_operator(&join.left)?;
        let mut steps = Steps::over(rows);
        // PROFILE has a line per side when there are more; one alone is the
        // operator's own.
        let listed = join.sides.len() > 1 && self.profiling.get();
        for side in &join.sides {
            steps.add(true, |rows| {
                let step = self.plan_subquery_side(side, rows, &mut columns)?;
                Ok::<_, Error>(if listed {
                    self.profiled(step, side.display_label())
                } else {
                    step
                })
            })?;
        }
        Ok((steps.into_operator(), columns))
    }

    /// The join of `rows` with one decorrelated subquery: the rows are read
    /// once into a [`DelimBuffer`], the subquery starts from their distinct
    /// values of the shared columns (its `DelimScan`), and the join keeps the
    /// rows whose values the subquery gives (`EXISTS`) or does not (`NOT
    /// EXISTS`), or keeps them all and adds whether it does to `columns`.
    fn plan_subquery_side(
        &self,
        side: &SubquerySide,
        rows: Box<dyn Operator>,
        columns: &mut Vec<String>,
    ) -> Result<Box<dyn Operator>> {
        let keys_among = |columns: &[String]| {
            side.shared
                .iter()
                .map(|name| {
                    columns
                        .iter()
                        .position(|column| column == name)
                        .ok_or_else(|| {
                            Error::Internal(format!("a delim join without the column '{name}'"))
                        })
                })
                .collect::<Result<Vec<_>>>()
        };
        let probe_keys = keys_among(columns)?;
        let buffer = DelimBuffer::new(rows, probe_keys.clone());
        self.delim_buffers
            .borrow_mut()
            .push((std::sync::Arc::clone(&buffer), self.column_kinds()));
        let subquery = self.plan_aside(|| self.plan_operator(&side.plan));
        self.delim_buffers.borrow_mut().pop();
        let (subquery, subquery_columns) = subquery?;
        let build_keys = keys_among(&subquery_columns)?;
        let mut schema = self.derive_schema_from_columns(columns);
        let join_type = match &side.test {
            SubqueryTest::Exists => PhysicalJoinType::Semi,
            SubqueryTest::NotExists => PhysicalJoinType::Anti,
            SubqueryTest::Mark(column) => {
                schema.push(LogicalType::Bool);
                columns.push(column.clone());
                self.set_column_entity(column, None);
                PhysicalJoinType::Mark
            }
        };
        Ok(Box::new(
            HashJoinOperator::new(
                Box::new(DelimReplayOperator::new(buffer)),
                subquery,
                probe_keys,
                build_keys,
                join_type,
                schema,
            )
            .with_row_keys(),
        ))
    }

    /// Plans the `DelimScan` of the innermost delim join being planned.
    pub(super) fn plan_delim_scan(
        &self,
        scan: &DelimScanOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (buffer, kinds) = self
            .delim_buffers
            .borrow()
            .last()
            .cloned()
            .ok_or_else(|| Error::Internal("a DelimScan outside a delim join".to_string()))?;
        self.set_kinds_of(&scan.columns, kinds);
        Ok((
            Box::new(grafeo_core::execution::operators::DelimValuesOperator::new(
                buffer,
            )),
            scan.columns.clone(),
        ))
    }

    /// Plans the scan that starts a correlated subquery from the outer row.
    /// The state holds what the Apply imports (`*` expanded to the outer
    /// columns in `plan_apply`); a scan that names some of them (a `UNION`
    /// branch that imports less than another) passes on only those, so the
    /// others stay free names in its plan.
    pub(super) fn plan_parameter_scan(
        &self,
        scan: &ParameterScanOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let super::CorrelatedRow { state, kinds } =
            self.correlated_row.borrow().clone().ok_or_else(|| {
                Error::Internal("ParameterScan without correlated Apply context".to_string())
            })?;
        let columns = state.columns.clone();
        self.set_kinds_of(&columns, kinds);
        let operator: Box<dyn Operator> = Box::new(ParameterScanOperator::new(state));
        if scan.columns.iter().any(|name| name == "*") || scan.columns == columns {
            return Ok((operator, columns));
        }
        let projections = scan
            .columns
            .iter()
            .map(|name| {
                columns
                    .iter()
                    .position(|column| column == name)
                    .map(ProjectExpr::Column)
                    .ok_or_else(|| {
                        Error::Internal(format!(
                            "variable '{name}' is not imported by the enclosing Apply"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let types = vec![LogicalType::Any; projections.len()];
        Ok((
            Box::new(ProjectOperator::new(operator, projections, types)),
            scan.columns.clone(),
        ))
    }

    /// Plans an APPLY (lateral join) operator.
    ///
    /// When `shared_variables` is non-empty, creates a correlated Apply that
    /// injects outer row values into the inner plan via [`ParameterState`].
    /// Below a write, the Apply reads its whole input before the subquery
    /// runs, so that the subquery sees what all the rows wrote (as a scan
    /// after a write does, see `plan_node_scan`). So it does when a later row
    /// could read what the subquery writes for an earlier one (see
    /// [`reads_its_rows_first`](super::after_write::reads_its_rows_first)); the
    /// subquery itself sees what it wrote for the rows before. A unit Apply
    /// (`FOREACH`, see [`ApplyOp::unit`]) passes its input's rows on with their
    /// own columns only.
    pub(super) fn plan_apply(&self, apply: &ApplyOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // A subquery that comes first runs once, on one empty row.
        let (outer_op, outer_columns) = self.plan_input(&apply.input)?;
        // An input a clause read whole already is not read again (see
        // `after_write`).
        let input_writes = super::after_write::writes_pending(&apply.input);
        let rows_first =
            self.reads_rows_first(|| super::after_write::body_reads_its_rows_first(apply));
        let outer_op = if rows_first {
            self.read_whole(outer_op)
        } else {
            outer_op
        };
        // After a write the subquery reads the store as the write left it.
        let after_a_write = super::after_write::subquery_runs_after_a_write(apply);
        let output = subquery_output(&apply.subplan, true);
        let subplan = output.as_ref().unwrap_or(&apply.subplan);
        // A call of a procedure that returns nothing keeps each row once.
        let unit = apply.unit || self.calls_a_void_procedure(subplan);
        let configure = |mut op: ApplyOperator, inner_col_count: usize| {
            if apply.optional {
                op = op.with_optional(inner_col_count);
            }
            if unit {
                op = op.with_unit();
            }
            if input_writes && !rows_first {
                op = op.with_outer_first();
            }
            op
        };

        // A unit subplan's columns are dropped: the outer row's own (an
        // imported node among them) keep what they are.
        let plan_inner = |state: Option<&std::sync::Arc<_>>, outer_columns: &[String]| {
            let plan = || self.plan_for_a_row(state, after_a_write, subplan);
            if unit {
                return self.plan_aside(plan);
            }
            let (inner_op, inner_columns) = self.plan_beside(outer_columns, plan)?;
            // Any other subquery materializes values (PropertyAccess,
            // NodeResolve, aggregates, etc.), so its output columns are scalar,
            // but a list collected from nodes or edges stays one.
            if output.is_none() {
                for column in &inner_columns {
                    if !self.entity_list_columns.borrow().contains_key(column) {
                        self.set_column_entity(column, None);
                    }
                }
            }
            Ok((inner_op, inner_columns))
        };

        if apply.shared_variables.is_empty() {
            // Uncorrelated Apply
            let (inner_op, inner_columns) = plan_inner(None, &outer_columns)?;
            let inner_col_count = inner_columns.len();
            let mut columns = outer_columns;
            if !unit {
                columns.extend(inner_columns);
            }
            let op = configure(ApplyOperator::new(outer_op, inner_op), inner_col_count);
            return Ok((Box::new(op), columns));
        }

        // Expand wildcard: WITH * imports all outer-scope variables
        let shared_vars = if apply.shared_variables.len() == 1 && apply.shared_variables[0] == "*" {
            outer_columns.clone()
        } else {
            apply.shared_variables.clone()
        };

        // Correlated Apply: create shared ParameterState
        let param_state = std::sync::Arc::new(
            grafeo_core::execution::operators::ParameterState::new(shared_vars.clone()),
        );

        // Find column indices for the shared variables in outer columns (the
        // binder has checked that the outer query has them)
        let param_col_indices: Vec<usize> = shared_vars
            .iter()
            .map(|var| {
                outer_columns.iter().position(|c| c == var).ok_or_else(|| {
                    Error::Internal(format!(
                        "variable '{var}' imported into CALL is not a column of the outer query"
                    ))
                })
            })
            .collect::<Result<_>>()?;

        let (inner_op, inner_columns) = plan_inner(Some(&param_state), &outer_columns)?;

        // Build correlated Apply
        let mut columns = outer_columns;
        let inner_col_count = inner_columns.len();
        if !unit {
            columns.extend(inner_columns);
        }
        let op = configure(
            ApplyOperator::new_correlated(outer_op, inner_op, param_state, param_col_indices),
            inner_col_count,
        );
        Ok((Box::new(op), columns))
    }
}

/// The plan of a subquery whose `RETURN` passes its values on as `WITH` does:
/// nodes and edges stay references, so the outer query can match from them,
/// compare them and take their ids, and resolves them when it returns them.
/// An `ORDER BY`, `SKIP`, `LIMIT` or `DISTINCT` after the `RETURN` stays on
/// top; an `ORDER BY` may read what the `RETURN` leaves out, so the sort plans
/// the `RETURN` itself (see [`SortOp::passes_on`]). `of_a_call` says that it is the
/// body of a `CALL { }` (see [`key_of_a_call`]). `None` when no `RETURN` ends the
/// subquery.
pub(super) fn subquery_output(
    subplan: &LogicalOperator,
    of_a_call: bool,
) -> Option<LogicalOperator> {
    match subplan {
        LogicalOperator::Return(ret) => Some(return_as_projection(ret)),
        LogicalOperator::Sort(sort) => Some(LogicalOperator::Sort(SortOp {
            keys: match sort.input.as_ref() {
                LogicalOperator::Return(ret) if of_a_call => sort
                    .keys
                    .iter()
                    .map(|key| key_of_a_call(key, ret))
                    .collect(),
                _ => sort.keys.clone(),
            },
            input: if matches!(sort.input.as_ref(), LogicalOperator::Return(_)) {
                sort.input.clone()
            } else {
                Box::new(subquery_output(&sort.input, of_a_call)?)
            },
            passes_on: true,
        })),
        LogicalOperator::Limit(limit) => Some(LogicalOperator::Limit(LimitOp {
            count: limit.count.clone(),
            input: Box::new(subquery_output(&limit.input, of_a_call)?),
        })),
        LogicalOperator::Skip(skip) => Some(LogicalOperator::Skip(SkipOp {
            count: skip.count.clone(),
            input: Box::new(subquery_output(&skip.input, of_a_call)?),
        })),
        LogicalOperator::Distinct(distinct) => Some(LogicalOperator::Distinct(DistinctOp {
            input: Box::new(subquery_output(&distinct.input, of_a_call)?),
            columns: distinct.columns.clone(),
        })),
        // A UNION of such subqueries passes on what each branch returns.
        LogicalOperator::Union(union) => Some(LogicalOperator::Union(UnionOp {
            inputs: branch_outputs(&union.inputs, of_a_call)?,
        })),
        // So does an OTHERWISE (a MERGE's match, or else its create).
        LogicalOperator::Otherwise(otherwise) => {
            let (left, right) = side_outputs(&otherwise.left, &otherwise.right, of_a_call)?;
            Some(LogicalOperator::Otherwise(OtherwiseOp { left, right }))
        }
        // An EXCEPT or INTERSECT of such subqueries passes on what its left branch returns,
        // comparing the elements themselves.
        LogicalOperator::Except(except) => {
            let (left, right) = side_outputs(&except.left, &except.right, of_a_call)?;
            Some(LogicalOperator::Except(ExceptOp {
                left,
                right,
                all: except.all,
            }))
        }
        LogicalOperator::Intersect(intersect) => {
            let (left, right) = side_outputs(&intersect.left, &intersect.right, of_a_call)?;
            Some(LogicalOperator::Intersect(IntersectOp {
                left,
                right,
                all: intersect.all,
            }))
        }
        _ => None,
    }
}

/// The branches of a set operation, each as [`subquery_output`] gives it, and one
/// without a `RETURN` (the call of a procedure) as it is. `None` when no branch has one.
fn branch_outputs<'a>(
    branches: impl IntoIterator<Item = &'a LogicalOperator>,
    of_a_call: bool,
) -> Option<Vec<LogicalOperator>> {
    let mut found = false;
    let outputs = branches
        .into_iter()
        .map(|branch| {
            let output = subquery_output(branch, of_a_call);
            found |= output.is_some();
            output.unwrap_or_else(|| branch.clone())
        })
        .collect();
    found.then_some(outputs)
}

/// [`branch_outputs`] of a set operation with two sides.
fn side_outputs(
    left: &LogicalOperator,
    right: &LogicalOperator,
    of_a_call: bool,
) -> Option<(Box<LogicalOperator>, Box<LogicalOperator>)> {
    let mut sides = branch_outputs([left, right], of_a_call)?
        .into_iter()
        .map(Box::new);
    Some((sides.next()?, sides.next()?))
}

/// `key` of the `ORDER BY` over `ret`, the `RETURN` of a `CALL { }` body. Beside a column `p` that
/// hides the variable `p`, a plain `p.k` reads the column whatever it holds, as after a `WITH`; the
/// `RETURN` of a statement leaves it to the variable where the column may have no properties. A
/// computed key reads the column in both, so the plain one becomes such a key. After DISTINCT a key
/// that repeats an item is that item.
fn key_of_a_call(key: &SortKey, ret: &ReturnOp) -> SortKey {
    let mut key = key.clone();
    if let LogicalExpression::Property { variable, .. } = &key.expression
        && super::project::gives_anew(&ret.items, variable)
        && !(ret.distinct && ret.items.iter().any(|item| repeats(&key.expression, item)))
        && (ret.input.bound_variables(None)).is_none_or(|bound| bound.contains(variable))
    {
        key.expression =
            LogicalExpression::builtin(BuiltinFunction::Coalesce, vec![key.expression.clone()]);
    }
    key
}

/// Whether `item` is the property that `key` reads.
fn repeats(key: &LogicalExpression, item: &ReturnItem) -> bool {
    resolved_column_name(key) == resolved_column_name(&item.expression)
}

/// A `RETURN` as the projection that passes its values on.
fn return_as_projection(ret: &ReturnOp) -> LogicalOperator {
    let project = LogicalOperator::Project(ProjectOp {
        projections: ret
            .items
            .iter()
            .map(|item| Projection {
                expression: item.expression.clone(),
                alias: item.alias.clone(),
            })
            .collect(),
        input: ret.input.clone(),
        pass_through_input: false,
    });
    if ret.distinct {
        LogicalOperator::Distinct(DistinctOp {
            input: Box::new(project),
            columns: None,
        })
    } else {
        project
    }
}
