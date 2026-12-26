//! Join, union, and distinct planning.

use super::{
    ApplyOp, ApplyOperator, DistinctOp, Error, ExceptOp, HashJoinOperator, IntersectOp, JoinOp,
    JoinType, LeapfrogJoinOperator, LogicalExpression, LogicalOperator, MultiWayJoinOp, Operator,
    OtherwiseOp, ParameterScanOperator, PhysicalJoinType, ProjectExpr, ProjectOperator, Result,
    UnionOp, Value, common,
};
use crate::query::plan::{
    DelimScanOp, LimitOp, MarkJoinOp, ParameterScanOp, ProjectOp, Projection, ReturnOp, SkipOp,
    SortKey, SortOp,
};
use grafeo_common::types::LogicalType;

impl super::Planner {
    /// Plans a JOIN operator.
    ///
    /// When join conditions reference shared variables, deduplicates the output
    /// columns by projecting out the right-side copies (whose values are equal
    /// to the left-side copies due to the join condition).
    pub(super) fn plan_join(&self, join: &JoinOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        if matches!(join.join_type, JoinType::Semi | JoinType::Anti)
            && let Some(shared) = delim_columns(&join.right)
        {
            return self.plan_delim_join(join, shared);
        }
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

    /// Plans the scan that starts a correlated subquery from the outer row.
    /// The state holds what the Apply imports (`*` expanded to the outer
    /// columns in `plan_apply`); a scan that names some of them (a `UNION`
    /// branch that imports less than another) passes on only those, so the
    /// others stay free names in its plan.
    /// Plans a semi or anti join whose right side is a decorrelated subquery
    /// (see `optimizer::delim`): the left input is read once into a
    /// [`DelimBuffer`](grafeo_core::execution::operators::DelimBuffer), the
    /// right side starts from its distinct values of the `shared` columns
    /// (its `DelimScan`), and the join keeps the left rows whose values the
    /// right side gives (semi) or does not (anti).
    fn plan_delim_join(
        &self,
        join: &JoinOp,
        shared: &[String],
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let sides = self.plan_delim_sides(&join.left, &join.right, shared)?;
        let join_type = if join.join_type == JoinType::Anti {
            PhysicalJoinType::Anti
        } else {
            PhysicalJoinType::Semi
        };
        let schema = self.derive_schema_from_columns(&sides.left_columns);
        let operator: Box<dyn Operator> = Box::new(HashJoinOperator::new(
            sides.rows,
            sides.subquery,
            sides.probe_keys,
            sides.build_keys,
            join_type,
            schema,
        ));
        Ok((operator, sides.left_columns))
    }

    /// Plans a mark join (see [`MarkJoinOp`]): the delim join of
    /// [`Self::plan_delim_join`], which keeps every left row and adds
    /// whether the subquery matched it as `column`.
    pub(super) fn plan_mark_join(
        &self,
        mark: &MarkJoinOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let sides = self.plan_delim_sides(&mark.left, &mark.right, &mark.shared)?;
        let mut schema = self.derive_schema_from_columns(&sides.left_columns);
        schema.push(LogicalType::Bool);
        let mut columns = sides.left_columns;
        columns.push(mark.column.clone());
        self.set_column_entity(&mark.column, None);
        let operator: Box<dyn Operator> = Box::new(HashJoinOperator::new(
            sides.rows,
            sides.subquery,
            sides.probe_keys,
            sides.build_keys,
            PhysicalJoinType::Mark,
            schema,
        ));
        Ok((operator, columns))
    }

    /// The two sides of a delim join: `left` read once into a
    /// [`DelimBuffer`](grafeo_core::execution::operators::DelimBuffer) and
    /// replayed, and `right` planned with its `DelimScan` reading the
    /// buffer's distinct values of the `shared` columns.
    fn plan_delim_sides(
        &self,
        left: &LogicalOperator,
        right: &LogicalOperator,
        shared: &[String],
    ) -> Result<DelimSides> {
        use grafeo_core::execution::operators::{DelimBuffer, DelimReplayOperator};

        let (left_op, left_columns) = self.plan_operator(left)?;
        let position = |columns: &[String], name: &String| {
            columns
                .iter()
                .position(|column| column == name)
                .ok_or_else(|| Error::Internal(format!("a delim join without the column '{name}'")))
        };
        let probe_keys = shared
            .iter()
            .map(|name| position(&left_columns, name))
            .collect::<Result<Vec<_>>>()?;
        let buffer = DelimBuffer::new(left_op, probe_keys.clone());
        self.delim_buffers
            .borrow_mut()
            .push((std::sync::Arc::clone(&buffer), self.column_kinds()));
        let right = self.plan_aside(|| self.plan_operator(right));
        self.delim_buffers.borrow_mut().pop();
        let (subquery, right_columns) = right?;
        let build_keys = shared
            .iter()
            .map(|name| position(&right_columns, name))
            .collect::<Result<Vec<_>>>()?;
        Ok(DelimSides {
            rows: Box::new(DelimReplayOperator::new(buffer)),
            left_columns,
            subquery,
            probe_keys,
            build_keys,
        })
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
        // A procedure that is not built in writes only in a statement that may.
        let rows_first = self
            .reads_rows_first(|| super::after_write::body_reads_its_rows_first(apply))
            && (apply.subplan.has_mutations() || self.recording.is_some());
        let outer_op = if rows_first {
            self.read_whole(outer_op)
        } else {
            outer_op
        };
        // After a write the subquery reads the store as the write left it.
        let after_a_write = super::after_write::subquery_runs_after_a_write(apply);
        let output = subquery_output(&apply.subplan);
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
/// top. `None` when the subquery does not end in such a `RETURN`, or when its
/// `ORDER BY` reads a variable the `RETURN` leaves out (only the `RETURN`'s
/// own planning keeps those for the sort).
fn subquery_output(subplan: &LogicalOperator) -> Option<LogicalOperator> {
    match subplan {
        LogicalOperator::Return(ret) => return_as_projection(ret),
        LogicalOperator::Sort(sort) => {
            if let LogicalOperator::Return(ret) = sort.input.as_ref()
                && !sort_reads_only_returned(&sort.keys, ret)
            {
                return None;
            }
            Some(LogicalOperator::Sort(SortOp {
                keys: sort.keys.clone(),
                input: Box::new(subquery_output(&sort.input)?),
            }))
        }
        LogicalOperator::Limit(limit) => Some(LogicalOperator::Limit(LimitOp {
            count: limit.count.clone(),
            input: Box::new(subquery_output(&limit.input)?),
        })),
        LogicalOperator::Skip(skip) => Some(LogicalOperator::Skip(SkipOp {
            count: skip.count.clone(),
            input: Box::new(subquery_output(&skip.input)?),
        })),
        LogicalOperator::Distinct(distinct) => Some(LogicalOperator::Distinct(DistinctOp {
            input: Box::new(subquery_output(&distinct.input)?),
            columns: distinct.columns.clone(),
        })),
        // A UNION of such subqueries passes on what each branch returns.
        LogicalOperator::Union(union) => Some(LogicalOperator::Union(UnionOp {
            inputs: union
                .inputs
                .iter()
                .map(subquery_output)
                .collect::<Option<_>>()?,
        })),
        // So does an OTHERWISE (a MERGE's match, or else its create).
        LogicalOperator::Otherwise(otherwise) => Some(LogicalOperator::Otherwise(OtherwiseOp {
            left: Box::new(subquery_output(&otherwise.left)?),
            right: Box::new(subquery_output(&otherwise.right)?),
        })),
        // An EXCEPT or INTERSECT of such subqueries passes on what its left branch returns,
        // comparing the elements themselves.
        LogicalOperator::Except(except) => Some(LogicalOperator::Except(ExceptOp {
            left: Box::new(subquery_output(&except.left)?),
            right: Box::new(subquery_output(&except.right)?),
            all: except.all,
        })),
        LogicalOperator::Intersect(intersect) => Some(LogicalOperator::Intersect(IntersectOp {
            left: Box::new(subquery_output(&intersect.left)?),
            right: Box::new(subquery_output(&intersect.right)?),
            all: intersect.all,
        })),
        _ => None,
    }
}

/// Whether every variable the sort `keys` read is a column `ret` returns.
fn sort_reads_only_returned(keys: &[SortKey], ret: &ReturnOp) -> bool {
    let returned: Vec<&str> = ret
        .items
        .iter()
        .filter_map(|item| match (&item.alias, &item.expression) {
            (Some(alias), _) => Some(alias.as_str()),
            (None, LogicalExpression::Variable(name)) => Some(name.as_str()),
            _ => None,
        })
        .collect();
    let mut read = Vec::new();
    for key in keys {
        super::project::collect_vars(&key.expression, &mut read);
    }
    read.iter().all(|name| returned.contains(&name.as_str()))
}

/// A `RETURN` as the projection that passes its values on.
fn return_as_projection(ret: &ReturnOp) -> Option<LogicalOperator> {
    if ret
        .items
        .iter()
        .any(|item| matches!(&item.expression, LogicalExpression::Variable(name) if name == "*"))
    {
        return None;
    }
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
    Some(if ret.distinct {
        LogicalOperator::Distinct(DistinctOp {
            input: Box::new(project),
            columns: None,
        })
    } else {
        project
    })
}

/// The planned sides of a delim join (see `Planner::plan_delim_sides`).
struct DelimSides {
    /// The left rows, replayed from the buffer.
    rows: Box<dyn Operator>,
    /// Their columns.
    left_columns: Vec<String>,
    /// The subquery, from the buffer's distinct values.
    subquery: Box<dyn Operator>,
    /// The shared columns among the rows' columns.
    probe_keys: Vec<usize>,
    /// The shared columns among the subquery's columns.
    build_keys: Vec<usize>,
}

/// The columns of the `DelimScan` in `plan`, the right side of a delim join,
/// when it has one.
fn delim_columns(plan: &LogicalOperator) -> Option<&[String]> {
    if let LogicalOperator::DelimScan(scan) = plan {
        return Some(&scan.columns);
    }
    plan.children().into_iter().find_map(delim_columns)
}
