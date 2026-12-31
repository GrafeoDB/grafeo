//! Mutation planning (CREATE, DELETE, SET, MERGE, CALL, labels).

use super::{
    AddLabelOp, AddLabelOperator, AntiJoinOp, Arc, CreateEdgeOp, CreateElement, CreateNodeOp,
    CreateOp, CreateOperator, CreateStep, DeleteOp, DeleteOperator, Direction, EagerOperator,
    EntityValue, Error, ExpandDirection, ExpressionPredicate, HashMap, LeftJoinOp,
    LogicalExpression, LogicalOperator, LogicalType, MergeConfig, MergeOp, MergeOperator,
    MergeRelationshipConfig, MergeRelationshipOp, MergeRelationshipOperator, Operator, ProjectExpr,
    ProjectOperator, PropertySource, RemoveLabelOp, RemoveLabelOperator, Result, SetPropertyOp,
    SetPropertyOperator, ShortestPathOp, ShortestPathOperator, UnaryOp, UnwindOp, UnwindOperator,
    Value,
};
use super::{CallProcedureOp, StaticResultOperator};
use crate::query::plan::PatternClaim;
use crate::query::plan::{
    Callee, PathMode, PathSelection, PatternElements, ShortestPathCondition,
    collect_expression_variables,
};
use grafeo_common::utils::error::{QueryError, QueryErrorKind};
use grafeo_core::execution::DataChunk;
use grafeo_core::execution::operators::merge_claim::{ClaimDirection, ClaimSource};
use grafeo_core::execution::operators::{BuiltinFunction, FilterExpression, Volatility};
use grafeo_core::execution::operators::{
    ExecutionPathMode, ExecutionPathSelection, ExecutionPathStep, JoinCondition, JoinedRowCondition,
};
use std::collections::HashSet;

impl super::Planner {
    /// Plans a CREATE NODE operator (Gremlin `addV`, a GraphQL mutation): a
    /// [`CreateOperator`] of one node, as for a [`CreateOp`].
    pub(super) fn plan_create_node(
        &self,
        create: &CreateNodeOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let node = CreateElement::Node {
            variable: create.variable.clone(),
            labels: create.labels.clone(),
            properties: create.properties.clone(),
        };
        self.plan_creation(create.input.as_deref(), std::slice::from_ref(&node), None)
    }

    /// Plans a CREATE EDGE operator: a [`CreateOperator`] of one edge.
    pub(super) fn plan_create_edge(
        &self,
        create: &CreateEdgeOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let edge = CreateElement::Edge {
            variable: create.variable.clone(),
            from_variable: create.from_variable.clone(),
            to_variable: create.to_variable.clone(),
            edge_type: create.edge_type.clone(),
            properties: create.properties.clone(),
        };
        self.plan_creation(Some(&create.input), std::slice::from_ref(&edge), None)
    }

    /// Plans the [`CreateOp`] of an INSERT or CREATE clause, or of a MERGE's
    /// create branch with its claim: one [`CreateOperator`] that creates
    /// every node and edge for each row.
    pub(super) fn plan_create(
        &self,
        create: &CreateOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        self.plan_creation(
            create.input.as_deref(),
            &create.elements,
            create.claim.as_deref(),
        )
    }

    /// Plans a [`CreateOperator`] that creates `elements` for each row of
    /// `input`. The input is planned in this small frame and the operator
    /// built in another: a chain of creations (Gremlin `addV` steps) plans
    /// each one below the next (see `crate::query::limits`).
    fn plan_creation(
        &self,
        input: Option<&LogicalOperator>,
        elements: &[CreateElement],
        claim: Option<&PatternClaim>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let input = match input {
            Some(input) => Some(self.plan_write_input(input, Vec::new())?),
            None => None,
        };
        self.build_creation(input, elements, claim)
    }

    /// Builds the [`CreateOperator`] of `elements` over the planned `input`;
    /// a clause that starts the statement (no input) runs once, for a single
    /// row. With a MERGE's `claim`, the operator claims the pattern it created.
    #[inline(never)]
    fn build_creation(
        &self,
        input: Option<(Box<dyn Operator>, Vec<String>)>,
        elements: &[CreateElement],
        claim: Option<&PatternClaim>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let has_input = input.is_some();
        let (input_op, mut columns) = input.unwrap_or_else(|| (single_row_input(), Vec::new()));
        let input_width = columns.len();
        // Where each variable is: its first column, as for a single edge.
        let mut positions: HashMap<String, usize> = HashMap::new();
        for (position, column) in columns.iter().enumerate() {
            positions.entry(column.clone()).or_insert(position);
        }
        let column_of = |positions: &HashMap<String, usize>, variable: &str, role: &str| {
            positions
                .get(variable)
                .copied()
                .ok_or_else(|| Error::Internal(format!("{role} variable '{variable}' not found")))
        };

        let mut steps = Vec::with_capacity(elements.len());
        // For a claim only: the step each element became, by element (a
        // plain CREATE fills nothing here).
        let mut element_steps: Vec<(usize, usize)> = Vec::new();
        for (index, element) in elements.iter().enumerate() {
            match element {
                CreateElement::Node {
                    variable,
                    labels,
                    properties,
                } => {
                    // A bare variable of the input rows refers to their node
                    // (e.g. from MATCH): nothing to create.
                    if labels.is_empty()
                        && properties.is_empty()
                        && positions.contains_key(variable)
                    {
                        continue;
                    }
                    let properties = self.row_property_sources(properties, &columns)?;
                    positions.entry(variable.clone()).or_insert(columns.len());
                    columns.push(variable.clone());
                    if claim.is_some() {
                        element_steps.push((index, steps.len()));
                    }
                    steps.push(CreateStep::node(labels.clone(), properties));
                }
                CreateElement::Edge {
                    variable,
                    from_variable,
                    to_variable,
                    edge_type,
                    properties,
                } => {
                    let from_column = column_of(&positions, from_variable, "Source")?;
                    let to_column = column_of(&positions, to_variable, "Target")?;
                    let properties = self.row_property_sources(properties, &columns)?;
                    if claim.is_some() {
                        element_steps.push((index, steps.len()));
                    }
                    if let Some(variable) = variable {
                        positions.entry(variable.clone()).or_insert(columns.len());
                        columns.push(variable.clone());
                        self.set_column_entity(variable, Some(EntityValue::Edge));
                    }
                    steps.push(CreateStep::edge(
                        from_column,
                        to_column,
                        edge_type.clone(),
                        properties,
                        variable.is_some(),
                    ));
                }
            }
        }

        // Nothing to create (only nodes of the input rows): the rows as they
        // are.
        if steps.is_empty() && has_input {
            return Ok((input_op, columns));
        }
        let mut operator = CreateOperator::new(self.graph_writer()?, input_op, input_width, steps)
            .with_search_store(Arc::clone(&self.store))
            .with_session_context(self.session_context.clone());
        if let Some(claim) = claim {
            let input = &columns[..input_width];
            let sources = claim_sources(claim, elements, input, &element_steps)?;
            // The values that read an element the MERGE creates
            let mut unclaimed = HashSet::new();
            for &(element, step) in &element_steps {
                for (place, (_, value)) in elements[element].properties().iter().enumerate() {
                    let mut read = HashSet::new();
                    let known = super::subquery::expression_names(value, &mut read);
                    if !known || read.iter().any(|name| !input.contains(name)) {
                        unclaimed.insert((step, place));
                    }
                }
            }
            operator = operator.with_claim(sources, unclaimed);
        }
        Ok((Box::new(operator), columns))
    }

    /// Plans a DELETE clause: the operator passes its rows on, so a later
    /// clause can read the deleted variables (`DETACH DELETE n RETURN
    /// count(n)`).
    pub(super) fn plan_delete(
        &self,
        delete: &DeleteOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // It then reads its whole input itself.
        let at_the_end = super::after_write::deletes_at_the_end(delete);
        let (input_op, columns) = if at_the_end {
            self.plan_operator(&delete.input)?
        } else {
            self.plan_write_input(
                &delete.input,
                delete.variables.iter().map(String::as_str).collect(),
            )?
        };
        let deleted = delete
            .variables
            .iter()
            .map(|variable| {
                columns.iter().position(|c| c == variable).ok_or_else(|| {
                    Error::Internal(format!("Variable '{variable}' not found for delete"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let output_schema = self.derive_schema_from_columns(&columns);
        let mut operator = DeleteOperator::new(
            self.graph_writer()?,
            input_op,
            deleted,
            output_schema,
            delete.detach,
        );
        if at_the_end {
            operator = operator.deleting_at_the_end();
        }
        if !self.only_deletes() {
            operator = operator.refusing_past_the_limit();
        }
        Ok((Box::new(operator), columns))
    }

    /// Plans a LEFT JOIN operator (for OPTIONAL MATCH).
    pub(super) fn plan_left_join(
        &self,
        left_join: &LeftJoinOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // An OPTIONAL MATCH that comes first matches from one empty row.
        let (left_op, left_columns) = self.plan_input(&left_join.left)?;
        let elements = PatternElements::of(&left_join.right);
        let left_op = self.check_elements(left_op, &left_columns, &elements, None)?;
        // After a write the right side reads the store as the write left it.
        let left_writes = super::after_write::right_side_runs_after_a_write(&left_join.left);
        #[cfg(any(feature = "gql", feature = "cypher"))]
        {
            use crate::query::translators::common;

            let left_vars = left_columns.iter().cloned().collect();
            let right_vars = left_join.right.bound_variables(None).unwrap_or_default();
            // A shortest edge condition must read the earlier row during
            // search. A subquery condition likewise runs before deciding
            // whether that row has an optional match, not above the join.
            let reads_earlier = common::comma_part_reads_earlier_rows(
                &left_join.right,
                &right_vars,
                &left_vars,
                &std::collections::HashSet::new(),
            );
            if reads_earlier
                || super::subquery::reads_before_it_binds(&left_join.right, Some(&left_vars))
                || left_join
                    .condition
                    .as_ref()
                    .is_some_and(common::has_subquery)
                || starts_from_the_left_row(&left_join.right, &left_vars)
                // A left variable can hold a reference (an item of a list
                // that mixes nodes and edges): the pattern starts from it,
                // which refuses an edge where a node belongs.
                || (self.references.get()
                    && right_vars
                        .iter()
                        .any(|v| left_vars.contains(v) && self.scalar_columns.borrow().contains(v)))
            {
                return self.plan_optional_per_row(left_join, left_op, left_columns, left_writes);
            }
        }
        let (right_op, right_columns) = self.plan_beside(&left_columns, || {
            self.plan_after_a_write(left_writes, &left_join.right)
        })?;
        let left_types = self.derive_schema_from_columns(&left_columns);
        let right_types = self.derive_schema_from_columns(&right_columns);

        // A condition that reads both sides (the WHERE of an OPTIONAL MATCH on a
        // variable bound before it) decides which pairs are matches, so a left
        // row none of whose pairs pass it keeps nulls. It reads the joined row:
        // the left columns, then the right ones (a name both sides have reads
        // the left one).
        let residual = match &left_join.condition {
            Some(condition) => {
                let row = [left_columns.as_slice(), &right_columns].concat();
                self.check_names_beside_calls(condition, &row)?;
                let filter_expr = self.convert_expression(condition)?;
                let mut variable_columns: HashMap<String, usize> = HashMap::new();
                for (i, name) in row.into_iter().enumerate() {
                    variable_columns.entry(name).or_insert(i);
                }
                let predicate = ExpressionPredicate::new(
                    filter_expr,
                    variable_columns,
                    Arc::clone(&self.store),
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone());
                let condition: Box<dyn JoinCondition> =
                    Box::new(JoinedRowCondition::new(Box::new(predicate)));
                Some(condition)
            }
            None => None,
        };
        // After a write (`... CREATE ... WITH i OPTIONAL MATCH (t {k: 301 - i})`)
        // the left side is read first, so that the right side sees what every
        // left row wrote; the hash join reads its right side first otherwise.
        let (join_op, join_columns, _join_types) = super::common::build_left_join(
            left_op,
            right_op,
            &left_columns,
            &right_columns,
            &left_types,
            &right_types,
            |mut join| {
                if let Some(residual) = residual {
                    join = join.with_residual(residual);
                }
                if left_writes {
                    join = join.with_probe_first();
                }
                join
            },
        );

        Ok((join_op, join_columns))
    }

    /// The optional pattern once per left row, with its values available
    /// during shortest-path search and while evaluating subquery predicates.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    fn plan_optional_per_row(
        &self,
        left_join: &LeftJoinOp,
        left_op: Box<dyn Operator>,
        left_columns: Vec<String>,
        left_writes: bool,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        use crate::query::plan::FilterOp;
        use grafeo_core::execution::operators::{ApplyOperator, ParameterState};

        // The ordinary filter planner can run both the one-edge EXISTS
        // check and lifted subqueries before Apply emits nulls. Include the
        // condition before seeding: it can read an earlier value that the
        // right pattern itself does not name.
        let inner = match &left_join.condition {
            Some(condition) => LogicalOperator::Filter(FilterOp {
                predicate: condition.clone(),
                input: left_join.right.clone(),
                pushdown_hint: None,
            }),
            None => left_join.right.as_ref().clone(),
        };
        let (inner, shared, made) = super::subquery::seed_with_row(&left_columns, inner)?;
        let state = if shared.is_empty() {
            None
        } else {
            Some(Arc::new(ParameterState::new(shared.clone())))
        };
        let indices = shared
            .iter()
            .map(|name| {
                left_columns
                    .iter()
                    .position(|column| column == name)
                    .ok_or_else(|| {
                        Error::Internal(format!(
                            "optional pattern imports '{name}', which is not a column of its left row"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        // Seeding adds parameter scans and may add cycle filters. Their
        // profile entries do not correspond to the original logical RHS.
        // Measure this whole correlated subplan instead, retaining the
        // original left/join/RETURN entries and their distinct row counts.
        let profiling = self.profiling.replace(false);
        let planned = self.plan_beside(&left_columns, || {
            self.plan_for_a_row(state.as_ref(), left_writes, &inner)
        });
        self.profiling.set(profiling);
        let (mut right_op, right_columns) = planned?;
        if let Some(condition) = &left_join.condition {
            let row = [left_columns.as_slice(), &right_columns].concat();
            self.check_names_beside_calls(condition, &row)?;
        }
        if profiling {
            use crate::query::profile::ProfileEntry;

            // Preserve one entry per original logical node in postorder.
            // Descendants are explicitly absorbed, with their work measured
            // by the real wrapper around the complete physical subplan.
            fn absorb_descendants(plan: &LogicalOperator, entries: &mut Vec<ProfileEntry>) {
                for child in plan.children() {
                    absorb_descendants(child, entries);
                    entries.push(ProfileEntry::absorbed("Pattern", child.display_label()));
                }
            }

            let mut entries = self.profile_entries.borrow_mut();
            absorb_descendants(&left_join.right, &mut entries);
            let (entry, stats) =
                ProfileEntry::new("CorrelatedSubplan", left_join.right.display_label());
            entries.push(entry);
            right_op = Box::new(grafeo_core::execution::ProfiledOperator::new(
                right_op, stats,
            ));
        }
        let mut apply = match state {
            Some(state) => ApplyOperator::new_correlated(left_op, right_op, state, indices),
            None => ApplyOperator::new(left_op, right_op),
        }
        .with_optional(right_columns.len());
        if left_writes {
            apply = apply.with_outer_first();
        }

        // As for the hash left join, keep left columns, then only right
        // columns not already on the left, and none the cycle checks of this
        // subplan made: a later join would take one for a variable of its own
        // side with that name. Use the planned columns, including
        // hidden path lengths and edge/node lists; do not materialize node
        // and edge references or register the subplan's outputs as scalars.
        let mut columns = left_columns.clone();
        let mut keep: Vec<usize> = (0..left_columns.len()).collect();
        let mut types = self.derive_schema_from_columns(&left_columns);
        let right_types = self.derive_schema_from_columns(&right_columns);
        for (index, name) in right_columns.iter().enumerate() {
            if !left_columns.contains(name) && !made.contains(name) {
                keep.push(left_columns.len() + index);
                columns.push(name.clone());
                types.push(right_types[index].clone());
            }
        }
        let operator: Box<dyn Operator> = Box::new(apply);
        if keep.len() == left_columns.len() + right_columns.len() {
            Ok((operator, columns))
        } else {
            let projections = keep.into_iter().map(ProjectExpr::Column).collect();
            Ok((
                Box::new(ProjectOperator::new(operator, projections, types)),
                columns,
            ))
        }
    }

    /// Plans an ANTI JOIN operator (for WHERE NOT EXISTS patterns).
    pub(super) fn plan_anti_join(
        &self,
        anti_join: &AntiJoinOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (left_op, left_columns) = self.plan_operator(&anti_join.left)?;
        let (right_op, right_columns) = self.plan_aside(|| self.plan_operator(&anti_join.right))?;
        let schema = self.derive_schema_from_columns(&left_columns);
        Ok(super::common::build_anti_join(
            left_op,
            right_op,
            left_columns,
            &right_columns,
            schema,
        ))
    }

    /// Plans an unwind operator.
    pub(super) fn plan_unwind(
        &self,
        unwind: &UnwindOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // An UNWIND of `range(start, stop[, step])` computes only the bounds,
        // as a list, and the operator makes the integers as it unwinds them
        // (see `UnwindOperator::range_bounds`): the range can be far longer
        // than a list in memory.
        let range_bounds = match &unwind.expression {
            LogicalExpression::FunctionCall {
                callee: Callee::Builtin(BuiltinFunction::Range),
                args,
                ..
            } if (2..=3).contains(&args.len()) => Some(LogicalExpression::List(args.clone())),
            _ => None,
        };
        let list_expression = range_bounds.as_ref().unwrap_or(&unwind.expression);

        // An UNWIND that comes first unwinds a list it computes once, in a
        // column of its own on the one empty row (see `plan_input`).
        let unwinds_a_constant = matches!(&*unwind.input, LogicalOperator::Empty);
        let (input_op, input_columns): (Box<dyn Operator>, Vec<String>) = if unwinds_a_constant {
            let literal_list = self.convert_expression(list_expression)?;
            let (single_row_op, _) = self.plan_input(&unwind.input)?;
            let project_op: Box<dyn Operator> = Box::new(
                ProjectOperator::with_store(
                    single_row_op,
                    vec![ProjectExpr::Expression {
                        expr: literal_list,
                        variable_columns: HashMap::new(),
                    }],
                    vec![LogicalType::Any],
                    Arc::clone(&self.store),
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone()),
            );
            (project_op, vec!["__list__".to_string()])
        } else {
            let (op, columns) = self.plan_operator(&unwind.input)?;
            // A list that reads the graph after a write (`SET n.list = ...
            // UNWIND n.list AS x`) reads what the whole write left.
            if super::after_write::unwind_reads(unwind) {
                (read_first_after_a_write(op, &unwind.input), columns)
            } else {
                (op, columns)
            }
        };

        // The list is a column of the input (the one row of a constant list, or
        // a variable), or an expression evaluated per row in a column of its
        // own: a literal, a property, `range(1, n.k)`, `nodes(p)`, ...
        let list_col_idx = if unwinds_a_constant {
            Some(0)
        } else {
            match &unwind.expression {
                LogicalExpression::Variable(var) => input_columns.iter().position(|c| c == var),
                _ => None,
            }
        };

        let (final_input_op, final_input_columns, col_idx) = if let Some(idx) = list_col_idx {
            (input_op, input_columns, idx)
        } else {
            // Wrap input in a ProjectOperator that adds the list as an extra column
            self.check_names_beside_calls(list_expression, &input_columns)?;
            let literal_list = self.convert_expression(list_expression)?;
            let mut proj_exprs: Vec<ProjectExpr> =
                (0..input_columns.len()).map(ProjectExpr::Column).collect();
            let var_cols: HashMap<String, usize> = input_columns
                .iter()
                .enumerate()
                .map(|(i, c)| (c.clone(), i))
                .collect();
            proj_exprs.push(ProjectExpr::Expression {
                expr: literal_list,
                variable_columns: var_cols,
            });
            let mut proj_schema = self.derive_schema_from_columns(&input_columns);
            proj_schema.push(LogicalType::Any);
            let project_op: Box<dyn Operator> = Box::new(
                ProjectOperator::with_store(
                    input_op,
                    proj_exprs,
                    proj_schema,
                    Arc::clone(&self.store),
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone()),
            );
            let list_col = input_columns.len();
            let mut cols = input_columns;
            cols.push("__unwind_list__".to_string());
            (project_op, cols, list_col)
        };

        // Build output columns: all input columns plus the new variable
        let mut columns = final_input_columns.clone();
        columns.push(unwind.variable.clone());

        // The items of a node or edge list (a collected list, `nodes(p)`,
        // `relationships(p)`, a list literal of nodes, ...) are nodes or
        // edges, so a property read takes the right entity, and the items of
        // a list of maps or paths with nodes in them keep them; the items of
        // any other list are values. A list whose items differ (`[n, 1]`,
        // `[a, r, b]`) gives values: one column holds one kind, so its nodes
        // and edges go out as references, which keep their kind.
        let item = self
            .entity_value(&unwind.expression)
            .as_ref()
            .and_then(EntityValue::item);

        // Build output schema
        let mut output_schema = self.derive_schema_from_columns(&final_input_columns);
        output_schema.push(
            item.as_ref()
                .map_or(LogicalType::Any, EntityValue::logical_type),
        );
        self.set_column_entity(&unwind.variable, item);

        // Add ORDINALITY column (1-based index) if requested
        let emit_ordinality = unwind.ordinality_var.is_some();
        if let Some(ref ord_var) = unwind.ordinality_var {
            columns.push(ord_var.clone());
            output_schema.push(LogicalType::Int64);
            self.set_column_entity(ord_var, None);
        }

        // Add OFFSET column (0-based index) if requested
        let emit_offset = unwind.offset_var.is_some();
        if let Some(ref off_var) = unwind.offset_var {
            columns.push(off_var.clone());
            output_schema.push(LogicalType::Int64);
            self.set_column_entity(off_var, None);
        }

        let unwind_op = UnwindOperator::new(
            final_input_op,
            col_idx,
            unwind.variable.clone(),
            output_schema,
            emit_ordinality,
            emit_offset,
        );
        // A variable that holds the list stays in scope, so the rows pass the
        // list on; a list computed for the UNWIND alone (a constant, or an
        // expression in a column of its own) stays out of them.
        let list_is_a_variable = !unwinds_a_constant && list_col_idx.is_some();
        let unwind_op = if list_is_a_variable {
            unwind_op
        } else {
            unwind_op.without_the_list()
        };
        let unwind_op = if range_bounds.is_some() {
            unwind_op.range_bounds()
        } else {
            unwind_op
        };
        // Under a write that sees what its own earlier rows wrote (a MERGE,
        // a CALL or FOREACH that writes), a row is read after the rows before
        // it wrote, so the rows go one at a time. Every other statement gets
        // them in full chunks: a CREATE, SET, REMOVE or DELETE reads its
        // whole input first and takes its rows one at a time just below
        // itself (see `plan_write_input`).
        let operator: Box<dyn Operator> =
            Box::new(if self.statement_writes.get().is_none_or(|w| w.per_row) {
                unwind_op.row_at_a_time()
            } else {
                unwind_op
            });

        Ok(self.without_replaced(operator, columns, final_input_columns.len()))
    }

    /// Plans a MERGE operator.
    pub(super) fn plan_merge(&self, merge: &MergeOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // A MERGE that comes first runs once without an input, or on the one
        // empty row when it computes a property (below).
        let starts_the_query = matches!(merge.input.as_ref(), LogicalOperator::Empty);
        let (mut input_op, mut columns) = if starts_the_query {
            (None, Vec::new())
        } else {
            let (op, cols) = self.plan_operator(&merge.input)?;
            let first =
                self.reads_rows_first(|| super::after_write::merge_reads_its_rows_first(merge));
            (
                Some(self.read_before_merging(op, &merge.input, first)),
                cols,
            )
        };

        // Match properties cannot reference the MERGE variable (ISO §15.5).
        // Computed values (`toString(i)`) are evaluated per input row.
        let match_properties = self.row_property_sources(&merge.match_properties, &columns)?;
        if starts_the_query {
            if has_computed_source(&match_properties) {
                input_op = Some(self.plan_input(&merge.input)?.0);
            } else {
                // PROFILE walks `Empty` too, which no operator reads here.
                self.record_absorbed_scan_entry("Empty", &merge.input);
            }
        }

        // ON CREATE / ON MATCH expressions are evaluated against an augmented row
        // that includes the merged node. Build the action-scope columns now so
        // `coalesce(n.x, 0)` and similar expressions can resolve `n`.
        let mut action_scope_columns = columns.clone();
        action_scope_columns.push(merge.variable.clone());

        let on_create_properties: Vec<(String, PropertySource)> = merge
            .on_create
            .iter()
            .map(|(name, expr)| {
                let source = self.merge_action_property_source(expr, &action_scope_columns)?;
                Ok::<_, Error>((name.clone(), source))
            })
            .collect::<Result<Vec<_>>>()?;

        let on_match_properties: Vec<(String, PropertySource)> = merge
            .on_match
            .iter()
            .map(|(name, expr)| {
                let source = self.merge_action_property_source(expr, &action_scope_columns)?;
                Ok::<_, Error>((name.clone(), source))
            })
            .collect::<Result<Vec<_>>>()?;

        // Detect if the merge variable is already bound from the input.
        // If so, record its column index for NULL-reference checking at runtime.
        let bound_variable_column = columns.iter().position(|c| c == &merge.variable);

        // Column index for the merged node ID in the output
        let output_column = columns.len();
        columns.push(merge.variable.clone());

        // Build output schema: type-aware pass-through for input columns,
        // Node for the newly-added merge variable column.
        let input_cols = &columns[..output_column];
        let mut output_schema = self.derive_schema_from_columns(input_cols);
        output_schema.push(LogicalType::Node);

        let merge_op = MergeOperator::new(
            self.graph_writer()?,
            input_op,
            MergeConfig {
                variable: merge.variable.clone(),
                labels: merge.labels.clone(),
                match_properties,
                on_create_properties,
                on_match_properties,
                on_create_labels: merge.on_create_labels.clone(),
                on_match_labels: merge.on_match_labels.clone(),
                output_schema,
                output_column,
                bound_variable_column,
            },
        )
        .with_search_store(Arc::clone(&self.store))
        .with_session_context(self.session_context.clone());

        let operator: Box<dyn Operator> = Box::new(merge_op);

        Ok((operator, columns))
    }

    /// Plans a MERGE RELATIONSHIP operator.
    pub(super) fn plan_merge_relationship(
        &self,
        merge_rel: &MergeRelationshipOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // No translator makes this operator; the browser package goes without it.
        if cfg!(target_arch = "wasm32") {
            return Err(Error::Internal(
                "MERGE of a relationship has no plan".into(),
            ));
        }
        let (input_op, mut columns) = self.plan_operator(&merge_rel.input)?;
        let first = self
            .reads_rows_first(|| super::after_write::edge_merge_reads_its_rows_first(merge_rel));
        let input_op = self.read_before_merging(input_op, &merge_rel.input, first);

        // Find source and target node columns
        let source_column = columns
            .iter()
            .position(|c| c == &merge_rel.source_variable)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "Source variable '{}' not found for MERGE relationship",
                    merge_rel.source_variable
                ))
            })?;

        let target_column = columns
            .iter()
            .position(|c| c == &merge_rel.target_variable)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "Target variable '{}' not found for MERGE relationship",
                    merge_rel.target_variable
                ))
            })?;

        // Convert match properties to PropertySource (supports variables from
        // input); computed values are evaluated per input row.
        let match_properties = self.row_property_sources(&merge_rel.match_properties, &columns)?;

        // ON CREATE / ON MATCH SET on a MERGE relationship may reference the
        // edge variable itself: build an augmented scope that includes it.
        let mut action_scope_columns = columns.clone();
        action_scope_columns.push(merge_rel.variable.clone());

        let on_create_properties: Vec<(String, PropertySource)> = merge_rel
            .on_create
            .iter()
            .map(|(name, expr)| {
                let source = self.merge_action_property_source(expr, &action_scope_columns)?;
                Ok::<_, Error>((name.clone(), source))
            })
            .collect::<Result<Vec<_>>>()?;

        let on_match_properties: Vec<(String, PropertySource)> = merge_rel
            .on_match
            .iter()
            .map(|(name, expr)| {
                let source = self.merge_action_property_source(expr, &action_scope_columns)?;
                Ok::<_, Error>((name.clone(), source))
            })
            .collect::<Result<Vec<_>>>()?;

        // Add the edge variable to output columns and track it as an edge
        let edge_output_column = columns.len();
        columns.push(merge_rel.variable.clone());
        self.set_column_entity(&merge_rel.variable, Some(EntityValue::Edge));

        // Build output schema: type-aware pass-through for input columns,
        // Edge for the newly-added merge relationship column.
        let input_cols = &columns[..edge_output_column];
        let mut output_schema = self.derive_schema_from_columns(input_cols);
        output_schema.push(LogicalType::Edge);

        let config = MergeRelationshipConfig {
            source_column,
            target_column,
            source_variable: merge_rel.source_variable.clone(),
            target_variable: merge_rel.target_variable.clone(),
            undirected: merge_rel.undirected,
            edge_type: merge_rel.edge_type.clone(),
            match_properties,
            on_create_properties,
            on_match_properties,
            output_schema,
            edge_output_column,
        };

        let merge_rel_op = MergeRelationshipOperator::new(self.graph_writer()?, input_op, config)
            .with_search_store(Arc::clone(&self.store))
            .with_session_context(self.session_context.clone());

        let operator: Box<dyn Operator> = Box::new(merge_rel_op);

        Ok((operator, columns))
    }

    /// Plans a SHORTEST PATH operator.
    pub(super) fn plan_shortest_path(
        &self,
        sp: &ShortestPathOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // Plan the input operator
        let (input_op, mut columns) = self.plan_operator(&sp.input)?;

        // Find source and target node columns
        let source_column = columns
            .iter()
            .position(|c| c == &sp.source_var)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "Source variable '{}' not found for shortestPath",
                    sp.source_var
                ))
            })?;

        // A search that binds the target has none in its input
        let target_column = if sp.binds_target {
            None
        } else {
            let column = columns
                .iter()
                .position(|c| c == &sp.target_var)
                .ok_or_else(|| {
                    Error::Internal(format!(
                        "Target variable '{}' not found for shortestPath",
                        sp.target_var
                    ))
                })?;
            Some(column)
        };

        // Convert direction
        let direction_of = |direction: ExpandDirection| match direction {
            ExpandDirection::Outgoing => Direction::Outgoing,
            ExpandDirection::Incoming => Direction::Incoming,
            ExpandDirection::Both => Direction::Both,
        };
        let direction = direction_of(sp.direction);
        // ANY k keeps the k shortest paths, which are k paths of the pair
        let selection = match sp.selection {
            PathSelection::Any(count) | PathSelection::Shortest(count) => {
                ExecutionPathSelection::Shortest(count)
            }
            PathSelection::ShortestGroups(count) => ExecutionPathSelection::ShortestGroups(count),
        };
        let path_mode = match sp.path_mode {
            PathMode::Walk => ExecutionPathMode::Walk,
            PathMode::Trail => ExecutionPathMode::Trail,
            PathMode::Simple => ExecutionPathMode::Simple,
            PathMode::Acyclic => ExecutionPathMode::Acyclic,
        };

        // Create the shortest path operator: it walks the edges this query
        // sees, its transaction's uncommitted ones included, as an expand does.
        let operator = match target_column {
            Some(target_column) => ShortestPathOperator::new(
                Arc::clone(&self.store),
                input_op,
                source_column,
                target_column,
                self.stored_edge_types(&sp.edge_types)?,
                direction,
                self.read_view(),
            ),
            None => ShortestPathOperator::from_source(
                Arc::clone(&self.store),
                input_op,
                source_column,
                self.stored_edge_types(&sp.edge_types)?,
                direction,
                self.read_view(),
            ),
        };
        let mut operator = operator
            .with_selection(selection)
            .with_path_mode(path_mode)
            .with_hop_bounds(sp.min_hops, sp.max_hops)
            .with_read_counter(self.read_counter())
            .with_memory_budget(self.path_search_budget)
            .with_path_expansions(self.path_expansions())
            .with_path_output();

        // A condition reads a row of the input columns, the candidate edge
        // after them, then the candidate node of a node check. The target of a
        // search to every node is in that column for the condition of the last
        // edge: no other reads it there
        let input_columns = columns.len();
        let last_condition = sp
            .steps
            .last()
            .map_or(&sp.edge_condition, |step| &step.edge_condition);
        let reads_target = sp.binds_target
            && last_condition.as_ref().is_some_and(|condition| {
                let mut read = std::collections::HashSet::new();
                collect_expression_variables(&condition.predicate, &mut read);
                read.contains(&sp.target_var)
            });
        if reads_target {
            operator = operator.with_target_in_last_condition();
        }
        let predicate = |condition: &ShortestPathCondition, column: usize| -> Result<_> {
            let mut variable_columns: HashMap<String, usize> = columns
                .iter()
                .enumerate()
                .map(|(i, name)| (name.clone(), i))
                .collect();
            if reads_target {
                variable_columns.insert(sp.target_var.clone(), input_columns + 1);
            }
            variable_columns.insert(condition.variable.clone(), column);
            let predicate = ExpressionPredicate::new(
                self.convert_predicate(&condition.predicate)?,
                variable_columns,
                Arc::clone(&self.store),
                self.read_view(),
            )
            .with_session_context(self.session_context.clone());
            Ok(Box::new(predicate))
        };
        if let Some(condition) = &sp.edge_condition {
            operator = operator.with_edge_condition(predicate(condition, input_columns)?);
        }
        let mut steps = Vec::with_capacity(sp.steps.len());
        for step in &sp.steps {
            let mut planned = ExecutionPathStep::new(
                self.stored_edge_types(&step.edge_types)?,
                direction_of(step.direction),
            )
            .with_hop_bounds(step.min_hops, step.max_hops);
            if let Some(condition) = &step.node_condition {
                planned = planned.with_node_check(predicate(condition, input_columns + 1)?);
            }
            if let Some(condition) = &step.edge_condition {
                planned = planned.with_edge_condition(predicate(condition, input_columns)?);
            }
            steps.push(planned);
        }

        // The target the search binds comes before the length
        if sp.binds_target {
            columns.push(sp.target_var.clone());
        }

        // Add path length column with the expected naming convention
        // The translator expects _path_length_{alias} format for length(p) calls
        let path_col_name = format!("_path_length_{}", sp.path_alias);
        columns.push(path_col_name.clone());

        // Mark path length as scalar so plan_return uses LogicalType::Any, not Node
        self.set_column_entity(&path_col_name, None);

        // The edge variable: the list of the path's edges for a quantified
        // edge pattern (a group variable, as a variable-length expand binds
        // it), the path's one edge otherwise
        let edge_column = |edge_variable: &String, quantified: bool| {
            let edge_column = self.register_edge_column(&Some(edge_variable.clone()));
            if quantified {
                self.set_column_entity(&edge_column, Some(EntityValue::Edges));
                self.group_list_variables
                    .borrow_mut()
                    .insert(edge_column.clone());
            }
            edge_column
        };
        if let Some(edge_variable) = &sp.edge_variable {
            operator = operator.with_edge_output(sp.quantified);
            columns.push(edge_column(edge_variable, sp.quantified));
        }
        // The edge patterns after the first: the node each starts at, then its
        // edges, for those with a variable
        for (step, mut planned) in sp.steps.iter().zip(steps) {
            if let Some(node_variable) = &step.node_variable {
                planned = planned.with_node_output();
                self.set_column_entity(node_variable, Some(EntityValue::Node));
                columns.push(node_variable.clone());
            }
            if let Some(edge_variable) = &step.edge_variable {
                planned = planned.with_edge_output(step.quantified);
                columns.push(edge_column(edge_variable, step.quantified));
            }
            operator = operator.with_step(planned);
        }

        // The path's nodes, edges and the path itself, as a variable-length
        // expand writes them for a named path; the path holds node and edge
        // ids, which RETURN gives as nodes and edges.
        for column in [
            format!("_path_nodes_{}", sp.path_alias),
            format!("_path_edges_{}", sp.path_alias),
        ] {
            self.set_column_entity(&column, None);
            columns.push(column);
        }
        self.set_column_entity(&sp.path_alias, Some(EntityValue::Nested(LogicalType::Path)));
        columns.push(sp.path_alias.clone());

        Ok((Box::new(operator), columns))
    }

    /// Plans a CALL procedure operator.
    pub(super) fn plan_call_procedure(
        &self,
        call: &CallProcedureOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        if super::load::is_load(call) {
            return self.plan_load_call(call);
        }
        use crate::procedures;

        let registry = procedures::registry();

        // Special case: grafeo.procedures() lists all procedures
        let resolved_name = call.name.join(".");
        if resolved_name == "grafeo.procedures" || resolved_name == "procedures" {
            let result = procedures::procedures_listing(registry, &self.procedures);
            return self.plan_static_result(result, &call.yield_items);
        }

        // Check user-defined procedures first (requires GQL for body re-parsing)
        #[cfg(stored_procedures)]
        if let Some(catalog) = &self.catalog
            && let Some(proc_def) = catalog.get_procedure(&call.stored_name())
        {
            return self.plan_user_procedure(call, &proc_def);
        }

        // Look up the procedure: a built-in one, else one registered on the database's
        // configuration, by its whole name
        let builtin = registry.get(&call.name);
        let registered = builtin.is_none();
        let procedure = builtin.or_else(|| self.procedures.get(&call.name));
        let procedure = procedure.ok_or_else(|| {
            let name = call.name.join(".");
            // A procedure that builds with more features have is no misspelling: the error
            // names the feature that brings it.
            grafeo_common::utils::error::Error::from(
                match procedures::missing_feature(&call.name) {
                    Some(feature) => grafeo_common::utils::error::QueryError::unsupported(format!(
                        "procedure '{name}' is not in this build: it needs the `{feature}` feature"
                    )),
                    None => grafeo_common::utils::error::QueryError::invalid_reference(format!(
                        "unknown procedure '{name}'; CALL grafeo.procedures() lists the procedures"
                    )),
                },
            )
        })?;

        // Evaluate the arguments, constants all, to the procedure's parameters
        let values = self.procedure_argument_values(
            &resolved_name,
            &call.arguments,
            procedure.parameters(),
        )?;
        let params =
            procedures::evaluate_arguments(&resolved_name, &values, procedure.parameters())?;

        // Canonical column names for this call (user-facing names, for the
        // shape these arguments give). A YIELD item is checked against them now, before the
        // procedure runs: a misspelt column is a mistake in the query text, not something a
        // long run should end on.
        let canonical_columns = procedure.output_columns_for(&params);
        if let Some(items) = &call.yield_items
            && let Some(item) = items
                .iter()
                .find(|item| !canonical_columns.contains(&item.field_name))
        {
            return Err(procedures::no_such_yield_column(
                &item.field_name,
                &canonical_columns,
            ));
        }

        // Determine output columns from YIELD or procedure defaults
        let yield_columns = call.yield_items.as_ref().map(|items| {
            items
                .iter()
                .map(|item| (item.field_name.clone(), item.alias.clone()))
                .collect::<Vec<_>>()
        });

        let output_columns = if let Some(yield_cols) = &yield_columns {
            yield_cols
                .iter()
                .map(|(name, alias)| alias.clone().unwrap_or_else(|| name.clone()))
                .collect()
        } else {
            canonical_columns.clone()
        };

        let mut op = crate::query::executor::procedure_call::ProcedureCallOperator::new(
            self.procedure_store(&params)?,
            procedure,
            params,
            yield_columns,
            canonical_columns,
            self.read_view(),
        )
        .with_warnings(self.warnings());
        if let Some(lpg_store) = self.lpg_store.as_ref() {
            op = op.with_lpg_store(Arc::clone(lpg_store));
        }
        // A registered procedure's result is checked against the columns it declares.
        if registered {
            op = op.with_shape_check();
        }
        let operator: Box<dyn Operator> = Box::new(op);

        // Procedure outputs are scalar values, not node/edge IDs
        for col in &output_columns {
            self.set_column_entity(col, None);
        }

        Ok((operator, output_columns))
    }

    /// The values of a procedure call's arguments, each a constant (see
    /// [`constant_argument`](Self::constant_argument)). One map argument
    /// keeps its keys: it names the parameters (see
    /// [`evaluate_arguments`](crate::procedures::evaluate_arguments)).
    pub(super) fn procedure_argument_values(
        &self,
        procedure: &str,
        arguments: &[LogicalExpression],
        param_defs: &[grafeo_adapters::plugins::ParameterDef],
    ) -> Result<Vec<Value>> {
        if let [LogicalExpression::Map(entries)] = arguments {
            let mut named = std::collections::BTreeMap::new();
            for (key, expression) in entries {
                let value = self.constant_argument(procedure, key, expression)?;
                named.insert(grafeo_common::types::PropertyKey::new(key.as_str()), value);
            }
            return Ok(vec![Value::Map(Arc::new(named))]);
        }
        arguments
            .iter()
            .enumerate()
            .map(|(index, expression)| {
                let name = crate::procedures::argument_name(param_defs, index);
                self.constant_argument(procedure, &name, expression)
            })
            .collect()
    }

    /// The value of `expression`, argument `argument` of `procedure`: a
    /// literal, a parameter (filled in before planning) or an expression of
    /// them, such as `$d / 2` or `[1.0, 0.0 + 0.0]`.
    ///
    /// # Errors
    ///
    /// A procedure runs once, before any row, so an argument that reads a row
    /// (a variable an earlier clause binds) or the graph (a subquery) is an
    /// error, as is a parameter nobody supplied. An expression that gives no
    /// value is a null, which takes an optional parameter's default.
    fn constant_argument(
        &self,
        procedure: &str,
        argument: &str,
        expression: &LogicalExpression,
    ) -> Result<Value> {
        let reads = match first_non_constant(expression, &mut Vec::new()) {
            None => None,
            Some(NonConstant::Row(variable)) => Some(format!("the variable '{variable}'")),
            Some(NonConstant::Graph) => Some("the graph (a subquery or a pattern)".to_string()),
            Some(NonConstant::Parameter(name)) => {
                return Err(Error::from(QueryError::invalid_reference(format!(
                    "Missing parameter: ${name}"
                ))));
            }
        };
        if let Some(reads) = reads {
            return Err(Error::from(QueryError::unsupported(format!(
                "Argument '{argument}' of {procedure} reads {reads}: a procedure argument must \
                 be a constant (a literal, a parameter or an expression of them)"
            ))));
        }
        if let LogicalExpression::Literal(value) = expression {
            return Ok(value.clone());
        }
        let evaluator = ExpressionPredicate::new(
            self.convert_expression(expression)?,
            HashMap::new(),
            Arc::clone(&self.store),
            self.read_view(),
        )
        .with_session_context(self.session_context.clone());
        // An expression that gives no value (`null + 1`, `head([])`) is a null, as a literal null
        // is: an argument means its value, however it is written.
        Ok(evaluator
            .eval_at(&grafeo_core::execution::DataChunk::empty(), 0)
            .map_err(|error| {
                naming_the_argument(
                    crate::query::executor::convert_operator_error(error),
                    argument,
                    procedure,
                )
            })?
            .unwrap_or(Value::Null))
    }

    /// The store a procedure reads: the projection its `projection` argument
    /// names (`CALL grafeo.pagerank({projection: 'p'})`), else the planner's
    /// store, the selected graph. Projection names are database-wide.
    fn procedure_store(
        &self,
        params: &grafeo_adapters::plugins::Parameters,
    ) -> Result<Arc<dyn grafeo_core::graph::GraphStore>> {
        let Some(name) = params.get_string("projection") else {
            return Ok(Arc::clone(&self.store));
        };
        if let Some(projection) = self
            .projections
            .as_ref()
            .and_then(|projections| projections.read().get(name).cloned())
        {
            return Ok(projection as Arc<dyn grafeo_core::graph::GraphStore>);
        }
        Err(Error::from(QueryError::invalid_reference(format!(
            "Projection '{name}' does not exist"
        ))))
    }

    /// Plans a static result set (e.g., from `grafeo.procedures()`).
    pub(super) fn plan_static_result(
        &self,
        result: grafeo_adapters::plugins::AlgorithmResult,
        yield_items: &Option<Vec<crate::query::plan::ProcedureYield>>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // Determine output columns and column indices
        let (output_columns, column_indices) = if let Some(items) = yield_items {
            let mut cols = Vec::new();
            let mut indices = Vec::new();
            for item in items {
                let idx = result
                    .columns
                    .iter()
                    .position(|c| c == &item.field_name)
                    .ok_or_else(|| {
                        crate::procedures::no_such_yield_column(&item.field_name, &result.columns)
                    })?;
                indices.push(idx);
                cols.push(
                    item.alias
                        .clone()
                        .unwrap_or_else(|| item.field_name.clone()),
                );
            }
            (cols, indices)
        } else {
            let indices: Vec<usize> = (0..result.columns.len()).collect();
            (result.columns.clone(), indices)
        };

        let operator = Box::new(StaticResultOperator {
            rows: result.rows,
            column_indices,
            row_index: 0,
        });

        // Static result outputs are scalar values, not node/edge IDs
        for col in &output_columns {
            self.set_column_entity(col, None);
        }

        Ok((operator, output_columns))
    }

    /// Whether `plan` calls a stored procedure that returns nothing
    /// (`RETURNS ()`): called in a query, it keeps each row once.
    pub(super) fn calls_a_void_procedure(&self, plan: &LogicalOperator) -> bool {
        #[cfg(stored_procedures)]
        if let LogicalOperator::CallProcedure(call) = plan
            && let Some(catalog) = &self.catalog
            && let Some(procedure) = catalog.get_procedure(&call.stored_name())
        {
            return procedure.returns.is_empty();
        }
        let _ = plan;
        false
    }

    /// Plans a user-defined procedure call.
    #[cfg(stored_procedures)]
    fn plan_user_procedure(
        &self,
        call: &CallProcedureOp,
        proc_def: &crate::catalog::ProcedureDefinition,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        use crate::query::executor::user_procedure::{
            ProcedureContext, UserProcedureOperator, bind_body,
        };

        // Validate argument count
        if call.arguments.len() != proc_def.params.len() {
            return Err(grafeo_common::utils::error::Error::from(
                grafeo_common::utils::error::QueryError::semantic(format!(
                    "procedure '{}' takes {} arguments, the call gives {}",
                    proc_def.name,
                    proc_def.params.len(),
                    call.arguments.len()
                )),
            ));
        }

        // Build parameter map: param_name -> value, each argument a constant
        let mut param_map = std::collections::HashMap::new();
        for (param, argument) in proc_def.params.iter().zip(&call.arguments) {
            let value = self.constant_argument(&proc_def.name, &param.0, argument)?;
            let value = bind_argument(&proc_def.name, &param.0, &param.1, value)?;
            param_map.insert(param.0.clone(), value);
        }

        // Determine output columns
        let output_columns: Vec<String> = if let Some(yield_items) = &call.yield_items {
            yield_items
                .iter()
                .map(|item| {
                    item.alias
                        .clone()
                        .unwrap_or_else(|| item.field_name.clone())
                })
                .collect()
        } else {
            proc_def.returns.iter().map(|r| r.0.clone()).collect()
        };

        let yield_columns = call.yield_items.as_ref().map(|items| {
            items
                .iter()
                .map(|item| item.field_name.clone())
                .collect::<Vec<_>>()
        });

        let session = self.session_planning.as_ref().ok_or_else(|| {
            Error::from(grafeo_common::utils::error::QueryError::unsupported(
                format!(
                    "a stored procedure call needs a session (procedure '{}')",
                    proc_def.name
                ),
            ))
        })?;
        // The body is parsed under the limits of the session that calls it.
        let (mut plan, known_writes) = bind_body(
            &proc_def.name,
            &proc_def.body,
            &param_map,
            session.catalog(),
            &session.parse_limits(),
            session.known_writes(),
        )?;
        session.check_body_access(&plan.root)?;
        // The statement, taken from the cache as another session replaced the
        // procedure, was planned to read: it would lose writes.
        if !call.writes() && plan.root.has_mutations() {
            return Err(Error::Transaction(
                grafeo_common::utils::error::TransactionError::WriteConflict(format!(
                    "on procedure '{}': it changed while the statement was planned; \
                     retry the statement",
                    proc_def.name
                )),
            ));
        }
        // The nodes and edges of a body on this graph stay those for the
        // calling statement, as an inline CALL's do. A body on another graph
        // gives records: its ids name other nodes here.
        if plan.graph.is_none() {
            // A body without a result gives no rows, and its RETURN without items says so.
            if !proc_def.returns.is_empty()
                && let Some(output) = super::join::subquery_output(&plan.root)
            {
                plan.root = output;
            }
            self.references.set(true);
        }
        // The body runs as the same statement run directly: on the graph its
        // `USE` names, checked here before anything runs, else on the
        // calling statement's, in its transaction.
        let planning = session.for_body(
            &proc_def.name,
            &self.session_context,
            plan.graph.as_deref(),
            plan.root.writes_its_graph(),
            known_writes,
        )?;
        let operator = Box::new(UserProcedureOperator::new(
            plan,
            &proc_def.returns,
            yield_columns,
            ProcedureContext {
                planning,
                write_counter: self.write_counter(),
                read_counter: self.read_counter(),
                path_expansions: self.path_expansions(),
            },
        ));

        // Procedure outputs are values, not node/edge IDs: a node or an edge
        // among them is a reference, which says so itself.
        for col in &output_columns {
            self.set_column_entity(col, None);
        }

        Ok((operator, output_columns))
    }

    /// Plans an ADD LABEL operator.
    pub(super) fn plan_add_label(
        &self,
        add_label: &AddLabelOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (input_op, columns) =
            self.plan_write_input(&add_label.input, vec![&add_label.variable])?;

        // Find the node column
        let node_column = columns
            .iter()
            .position(|c| c == &add_label.variable)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "Variable '{}' not found for ADD LABEL",
                    add_label.variable
                ))
            })?;

        // Preserve input columns (like SetPropertyOperator) and append update count
        let mut output_schema = self.derive_schema_from_columns(&columns);
        output_schema.push(LogicalType::Int64);
        let mut output_columns = columns.clone();
        output_columns.push("labels_added".to_string());

        let op = AddLabelOperator::new(
            self.graph_writer()?,
            input_op,
            node_column,
            add_label.labels.clone(),
            output_schema,
        );

        Ok((Box::new(op), output_columns))
    }

    /// Plans a REMOVE LABEL operator.
    pub(super) fn plan_remove_label(
        &self,
        remove_label: &RemoveLabelOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (input_op, columns) =
            self.plan_write_input(&remove_label.input, vec![&remove_label.variable])?;

        // Find the node column
        let node_column = columns
            .iter()
            .position(|c| c == &remove_label.variable)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "Variable '{}' not found for REMOVE LABEL",
                    remove_label.variable
                ))
            })?;

        // Preserve input columns (like SetPropertyOperator) and append update count
        let mut output_schema = self.derive_schema_from_columns(&columns);
        output_schema.push(LogicalType::Int64);
        let mut output_columns = columns.clone();
        output_columns.push("labels_removed".to_string());

        let op = RemoveLabelOperator::new(
            self.graph_writer()?,
            input_op,
            node_column,
            remove_label.labels.clone(),
            output_schema,
        );

        Ok((Box::new(op), output_columns))
    }

    /// Plans a SET PROPERTY operator.
    pub(super) fn plan_set_property(
        &self,
        set_prop: &SetPropertyOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (input_op, columns) =
            self.plan_write_input(&set_prop.input, vec![&set_prop.variable])?;

        // Find the entity column (node or edge variable)
        let entity_column = columns
            .iter()
            .position(|c| c == &set_prop.variable)
            .ok_or_else(|| {
                Error::Internal(format!(
                    "Variable '{}' not found for SET",
                    set_prop.variable
                ))
            })?;

        // Convert properties to PropertySource (supports constants, variables, and
        // complex expressions like `c.value + 1`). Expressions that cannot be resolved
        // to a simple PropertySource are pre-computed via a projection operator.
        let mut properties: Vec<(String, PropertySource)> = Vec::new();
        let mut projection_exprs: Vec<ProjectExpr> = Vec::new();
        let mut projection_columns: Vec<String> = columns.clone();

        // Start with pass-through for all existing columns
        for i in 0..columns.len() {
            projection_exprs.push(ProjectExpr::Column(i));
        }

        let mut needs_projection = false;

        for (name, expr) in &set_prop.properties {
            self.check_names_beside_calls(expr, &columns)?;
            // `SET x = e` and `SET x += e` with a node or relationship `e`
            // set `e`'s properties: `e` reaches the write as its id.
            let properties_of;
            let expr = if name == grafeo_core::execution::operators::MAP_ASSIGNMENT
                && matches!(
                    self.held_entity(expr),
                    Some(EntityValue::Node | EntityValue::Edge)
                ) {
                properties_of =
                    LogicalExpression::builtin(BuiltinFunction::Properties, vec![expr.clone()]);
                &properties_of
            } else {
                expr
            };
            let source = match self.expression_to_property_source(expr, &columns) {
                Ok(s) => s,
                Err(_) => {
                    // Fallback: try constant folding for complex expressions
                    // (e.g., vector([1,2,3]), date('2024-01-01')).
                    if let Some(v) = self.try_fold_expression(expr) {
                        PropertySource::Constant(v)
                    } else {
                        // Complex runtime expression (e.g., c.value + 1): add a
                        // projection column that evaluates it, then SET from that column.
                        match self.convert_expression(expr) {
                            Ok(filter_expr) => {
                                let col_idx = projection_columns.len();
                                let col_name = format!("__set_expr_{name}");
                                let variable_columns: HashMap<String, usize> = columns
                                    .iter()
                                    .enumerate()
                                    .map(|(i, c)| (c.clone(), i))
                                    .collect();
                                projection_exprs.push(ProjectExpr::Expression {
                                    expr: filter_expr,
                                    variable_columns,
                                });
                                projection_columns.push(col_name);
                                needs_projection = true;
                                PropertySource::Column(col_idx)
                            }
                            // An error the query is to blame for, such as a call
                            // to an unknown function, is the error.
                            Err(error @ Error::Query(_)) => return Err(error),
                            Err(_) => {
                                return Err(Error::Internal(format!(
                                    "Cannot resolve SET expression for property '{name}': \
                                     variable not in scope or unsupported expression"
                                )));
                            }
                        }
                    }
                }
            };
            properties.push((name.clone(), source));
        }

        // If any SET expression needed runtime evaluation, wrap input in a projection.
        let actual_input: Box<dyn Operator> = if needs_projection {
            let proj_schema = self.derive_schema_from_columns(&projection_columns);
            Box::new(
                ProjectOperator::with_store(
                    input_op,
                    projection_exprs,
                    proj_schema,
                    Arc::clone(&self.store),
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone()),
            )
        } else {
            input_op
        };

        // Output schema: type-aware pass-through for input columns.
        let output_schema = self.derive_schema_from_columns(&columns);
        let output_columns = columns.clone();

        let operator = SetPropertyOperator::new(
            self.graph_writer()?,
            actual_input,
            entity_column,
            properties,
            output_schema,
        )
        .with_replace(set_prop.replace);

        Ok((Box::new(operator), output_columns))
    }

    /// Lowers an ON CREATE / ON MATCH SET expression for a MERGE clause.
    ///
    /// Resolution order:
    /// 1. Simple lowering against the augmented action scope (input columns +
    ///    the MERGE variable). Catches literals, plain variable refs, and
    ///    direct property access.
    /// 2. Constant folding for plan-time-evaluable expressions like
    ///    `vector([1,2,3])` or `date('2024-01-01')`.
    /// 3. Fall back to a runtime [`PropertySource::Expression`] carrying the
    ///    converted [`FilterExpression`] and the variable-column map. The
    ///    operator builds an augmented row containing the merged node/edge
    ///    and evaluates the expression via [`ExpressionPredicate`].
    pub(super) fn merge_action_property_source(
        &self,
        expr: &LogicalExpression,
        action_scope_columns: &[String],
    ) -> Result<PropertySource> {
        self.check_names_beside_calls(expr, action_scope_columns)?;
        if let Ok(source) = self.expression_to_property_source(expr, action_scope_columns) {
            return Ok(source);
        }
        if let Some(value) = self.try_fold_expression(expr) {
            return Ok(PropertySource::Constant(value));
        }
        let filter_expr = self.convert_expression(expr)?;
        // When the merge variable is already bound from input, it appears
        // twice in `action_scope_columns`. Collecting via `HashMap::insert`
        // keeps the LAST occurrence, which is the appended column matching
        // the operator's augmented row position. Do not switch to a
        // first-wins collector here.
        let variable_columns: HashMap<String, usize> = action_scope_columns
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();
        Ok(PropertySource::Expression {
            expr: Box::new(filter_expr),
            variable_columns,
        })
    }

    /// Lowers the property map of a CREATE, INSERT or MERGE pattern against
    /// the input `columns`.
    ///
    /// Tries a direct source (literal, variable, property access), then
    /// constant folding, then a runtime [`PropertySource::Expression`] that
    /// the operator evaluates per input row. Computed values such as
    /// `toString(i)` used to fail with an internal error in CREATE, and
    /// silently became NULL in MERGE.
    pub(super) fn row_property_sources(
        &self,
        properties: &[(String, LogicalExpression)],
        columns: &[String],
    ) -> Result<Vec<(String, PropertySource)>> {
        properties
            .iter()
            .map(|(name, expr)| {
                self.check_names_beside_calls(expr, columns)?;
                let source = self.row_property_source(expr, columns).map_err(|e| {
                    Error::from(QueryError::new(
                        QueryErrorKind::Semantic,
                        format!("Cannot evaluate the value of property '{name}': {e}"),
                    ))
                })?;
                Ok((name.clone(), source))
            })
            .collect()
    }

    fn row_property_source(
        &self,
        expr: &LogicalExpression,
        columns: &[String],
    ) -> Result<PropertySource> {
        if let Ok(source) = self.expression_to_property_source(expr, columns) {
            return Ok(source);
        }
        if let Some(value) = self.try_fold_expression(expr) {
            return Ok(PropertySource::Constant(value));
        }
        let filter_expr = self.convert_expression(expr)?;
        // Last occurrence wins, matching `expression_to_property_source`.
        let variable_columns: HashMap<String, usize> = columns
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();
        Ok(PropertySource::Expression {
            expr: Box::new(filter_expr),
            variable_columns,
        })
    }

    /// Converts a logical expression to a PropertySource.
    ///
    /// Variable resolution uses `rposition` rather than `position` so that
    /// when `columns` legitimately contains a duplicated variable name,
    /// references resolve to the most recently added (innermost / latest)
    /// column. The MERGE planner relies on this for ON CREATE / ON MATCH
    /// expressions whose action scope appends the merge variable on top of
    /// an input that may already bind it: the appended column is the one
    /// the operator's augmented row populates with the merged node/edge id,
    /// and resolving to the earlier bound copy would read the pre-merge
    /// (potentially stale) value instead. For unique columns the two are
    /// equivalent.
    pub(super) fn expression_to_property_source(
        &self,
        expr: &LogicalExpression,
        columns: &[String],
    ) -> Result<PropertySource> {
        match expr {
            LogicalExpression::Literal(value) => Ok(PropertySource::Constant(value.clone())),
            LogicalExpression::Variable(name) => {
                let col_idx = columns.iter().rposition(|c| c == name).ok_or_else(|| {
                    Error::Internal(format!("Variable '{}' not found for property source", name))
                })?;
                Ok(PropertySource::Column(col_idx))
            }
            LogicalExpression::Property { variable, property } => {
                let col_idx = columns.iter().rposition(|c| c == variable).ok_or_else(|| {
                    Error::Internal(format!(
                        "Variable '{}' not found for property access '{}.{}'",
                        variable, variable, property
                    ))
                })?;
                Ok(PropertySource::PropertyAccess {
                    column: col_idx,
                    property: property.clone(),
                })
            }
            LogicalExpression::Parameter(name) => {
                // Parameters should be resolved before planning
                // For now, treat as a placeholder
                Ok(PropertySource::Constant(
                    grafeo_common::types::Value::String(format!("${}", name).into()),
                ))
            }
            _ => {
                if let Some(value) = self.try_fold_expression(expr) {
                    Ok(PropertySource::Constant(value))
                } else {
                    Err(Error::Internal(format!(
                        "Unsupported expression type for property source: {:?}",
                        expr
                    )))
                }
            }
        }
    }

    /// Tries to evaluate a constant expression at plan time.
    ///
    /// Recursively folds literals, unary operators, lists, maps and calls of
    /// built-in functions that are not Volatile (`vector([1, 2])`,
    /// `date('2026-10-17')`, `date()`) into concrete values. Returns `None` if
    /// the expression contains non-constant parts (variables, property
    /// accesses, `rand()`, etc.).
    pub(super) fn try_fold_expression(&self, expr: &LogicalExpression) -> Option<Value> {
        match expr {
            LogicalExpression::Literal(v) => Some(v.clone()),
            LogicalExpression::List(items) => {
                let values: Option<Vec<Value>> = items
                    .iter()
                    .map(|item| self.try_fold_expression(item))
                    .collect();
                Some(Value::List(values?.into()))
            }
            // A call that is not Volatile, of constants: the evaluator computes
            // it once, as it would for every row. A call it answers with no
            // value stays a per-row expression.
            LogicalExpression::FunctionCall {
                callee: Callee::Builtin(function),
                args,
                ..
            } if function.volatility(args.len()) != Volatility::Volatile => {
                let args = args
                    .iter()
                    .map(|arg| self.try_fold_expression(arg).map(FilterExpression::Literal))
                    .collect::<Option<Vec<_>>>()?;
                let call = FilterExpression::FunctionCall {
                    function: *function,
                    args,
                };
                // A call that fails is left to run with the statement, which
                // reports its error.
                ExpressionPredicate::new(
                    call,
                    HashMap::new(),
                    Arc::clone(&self.store),
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone())
                .eval_at(&DataChunk::empty(), 0)
                .ok()
                .flatten()
            }
            LogicalExpression::Map(entries) => {
                let folded = entries
                    .iter()
                    .map(|(k, v)| {
                        let key = grafeo_common::types::PropertyKey::new(k.as_str());
                        self.try_fold_expression(v).map(|value| (key, value))
                    })
                    .collect::<Option<Vec<_>>>()?;
                let map = grafeo_common::types::map_of_entries(folded);
                Some(Value::Map(std::sync::Arc::new(map)))
            }
            LogicalExpression::Unary { op, operand } => {
                let value = self.try_fold_expression(operand)?;
                match op {
                    UnaryOp::Neg => match value {
                        // The smallest integer has no negation: the
                        // evaluator fails it as out of range
                        Value::Int64(n) => n.checked_neg().map(Value::Int64),
                        Value::Float64(f) => Some(Value::Float64(-f)),
                        _ => None,
                    },
                    UnaryOp::Pos => match value {
                        Value::Int64(_) | Value::Float64(_) | Value::Decimal(_) => Some(value),
                        _ => None,
                    },
                    UnaryOp::Not => match value {
                        Value::Bool(b) => Some(Value::Bool(!b)),
                        _ => None,
                    },
                    UnaryOp::IsNull
                    | UnaryOp::IsNotNull
                    | UnaryOp::IsNode
                    | UnaryOp::HoldsElements => None,
                }
            }
            _ => None,
        }
    }
}

/// The argument `value` bound to the parameter `parameter` of the type
/// `type_name` of `procedure`, as a property of that type stores it
/// ([`PropertyDataType::convert`](grafeo_common::types::PropertyDataType::convert),
/// ISO's store assignment): a null or a value of that type as it is, an
/// integer for a `FLOAT` when the float is exact, a number for a `DECIMAL`, a
/// zoned datetime for a `DATETIME` as its instant. A `POINT` takes a point or
/// a null, and any other type name the catalog does not know takes any value.
///
/// # Errors
///
/// A semantic error (42) for a value the type does not take.
#[cfg(stored_procedures)]
fn bind_argument(procedure: &str, parameter: &str, type_name: &str, value: Value) -> Result<Value> {
    let not_of_type = |value: &Value| {
        Error::from(QueryError::semantic(format!(
            "argument '{parameter}' of procedure '{procedure}' is {}, not {type_name}",
            value.type_name()
        )))
    };
    // No property type, so the catalog does not know the name
    if type_name.eq_ignore_ascii_case("POINT") {
        return match value {
            Value::Null | Value::Point(_) => Ok(value),
            other => Err(not_of_type(&other)),
        };
    }
    let Some(declared) = grafeo_common::types::PropertyDataType::from_known_type_name(type_name)
    else {
        return Ok(value);
    };
    if declared.matches(&value) {
        return Ok(value);
    }
    declared.convert(&value).ok_or_else(|| not_of_type(&value))
}

/// Whether any property value must be computed per input row.
fn has_computed_source(properties: &[(String, PropertySource)]) -> bool {
    properties
        .iter()
        .any(|(_, source)| !matches!(source, PropertySource::Constant(_)))
}

/// A one-row input, so a CREATE or MERGE without a MATCH still has a row to
/// evaluate computed property values against.
fn single_row_input() -> Box<dyn Operator> {
    Box::new(grafeo_core::execution::operators::single_row::SingleRowOperator::new())
}

/// The planned input `op` of a clause that reads after a write (see
/// [`after_write`](super::after_write)), read whole before the first row
/// comes out while its plan `input` still writes as its rows come out: a
/// MERGE after a write (`UNWIND ... CREATE (:P {k: i}) WITH i MERGE (:P {k:
/// 301 - i})`) then finds what every row of the earlier clauses wrote, not
/// only what the rows before its own did, as a MATCH there does (see
/// `plan_node_scan`), and a RETURN after a SET reads what the whole SET left.
/// An input read whole already (by a MATCH after the write) is not read again.
/// The MERGE itself still runs row by row, so a row sees what the MERGE
/// created for the rows before it.
pub(super) fn read_first_after_a_write(
    op: Box<dyn Operator>,
    input: &LogicalOperator,
) -> Box<dyn Operator> {
    if super::after_write::writes_pending(input) {
        Box::new(EagerOperator::new(op))
    } else {
        op
    }
}

impl super::Planner {
    /// Plans an `Eager`: its input, read whole before the first row comes out.
    pub(super) fn plan_eager(
        &self,
        eager: &crate::query::plan::EagerOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (op, columns) = self.plan_operator(&eager.input)?;
        Ok((Box::new(self.eager_step()(op)), columns))
    }

    /// Whether every write of the statement being planned is a delete (see
    /// [`writes_only_deletes`](super::value_join::writes_only_deletes)).
    fn only_deletes(&self) -> bool {
        self.statement_writes
            .get()
            .is_some_and(|writes| writes.only_deletes)
    }

    /// The step that reads a write's input whole: in a statement made only of
    /// deletes its rows pass the memory limit, so a full database can still
    /// delete (#450); otherwise they are refused past it.
    fn eager_step(&self) -> fn(Box<dyn Operator>) -> EagerOperator {
        if self.only_deletes() {
            EagerOperator::forced
        } else {
            EagerOperator::new
        }
    }

    /// The planned input `op` of a `MERGE`, read whole before its first row
    /// when a later row could read what the `MERGE` wrote (`first`, see
    /// [`reads_its_rows_first`](super::after_write::reads_its_rows_first)), or
    /// when it still writes itself (see [`read_first_after_a_write`]).
    fn read_before_merging(
        &self,
        op: Box<dyn Operator>,
        input: &LogicalOperator,
        first: bool,
    ) -> Box<dyn Operator> {
        if first {
            self.read_whole(op)
        } else {
            read_first_after_a_write(op, input)
        }
    }

    /// Whether a write takes its rows only once they are all read: what `asked`
    /// says, which is not asked where the optimizer found that no write of the
    /// plan does (see
    /// [`no_rows_first`](crate::query::plan::LogicalPlan::no_rows_first)).
    pub(super) fn reads_rows_first(&self, asked: impl FnOnce() -> bool) -> bool {
        if self.no_rows_first.get() {
            debug_assert!(!asked(), "a write of the plan needs its rows first");
            return false;
        }
        asked()
    }

    /// `op`, read whole before its first row comes out (see
    /// [`eager_step`](Self::eager_step)).
    pub(super) fn read_whole(&self, op: Box<dyn Operator>) -> Box<dyn Operator> {
        Box::new(self.eager_step()(op))
    }

    /// Plans `input`, the input of a write (a `CREATE`, or a `SET`, `REMOVE`,
    /// `DELETE` or label change of the variables `changed`), read whole before
    /// the write's first row when a later row could read what the write did
    /// (see [`reads_its_rows_first`](super::after_write::reads_its_rows_first):
    /// a join, an expand or a lookup per row would match the changed rows again
    /// or not at all, #677, and a property read above an `UNWIND` would have
    /// the new value), then given to the write one row at a time: the rows of a
    /// statement apply one after the other, so each row's values (`SET p.n =
    /// coalesce(p.n, 0) + x`, computed in a projection above this input) and
    /// each write of a chain (`SET n.b = n.a, n.a = x` plans two) see what the
    /// rows before it wrote. Everything below runs in full chunks. An `input`
    /// that is itself such a write is planned as it is: its rows come one at a
    /// time already, and nothing may come between the two writes, so where one
    /// of the chain needs its rows first, the lowest reads them. The top write
    /// decides that for the chain and leaves the answer in `chain_rows_first`.
    fn plan_write_input(
        &self,
        input: &LogicalOperator,
        changed: Vec<&str>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let first = self.chain_rows_first.take().unwrap_or_else(|| {
            self.reads_rows_first(|| super::after_write::chain_reads_its_rows_first(changed, input))
        });
        if super::after_write::writes_row_by_row(input) {
            self.chain_rows_first.set(Some(first));
            let planned = self.plan_operator(input);
            // A CREATE that starts the statement has no input to take it for.
            self.chain_rows_first.set(None);
            return planned;
        }
        // A write in the body of a subquery runs again for the next row
        let before_the_writes = first
            && !input.has_mutations()
            && self.statement_writes.get().is_some_and(|w| !w.per_row);
        let outer = self.before_the_writes.replace(before_the_writes);
        let planned = self.plan_operator(input);
        self.before_the_writes.set(outer);
        let (op, columns) = planned?;
        let op = if first { self.read_whole(op) } else { op };
        Ok((
            Box::new(grafeo_core::execution::operators::OneRowAtATimeOperator::new(op)),
            columns,
        ))
    }
}

/// What keeps an expression from being a constant.
enum NonConstant {
    /// It reads this variable of the row.
    Row(String),
    /// It reads the graph: a subquery or a pattern.
    Graph,
    /// It reads this parameter, which nobody supplied.
    Parameter(String),
}

/// The first part of `expression` that keeps it from being a constant, if
/// any. The variables a list comprehension, a list predicate or a reduce
/// binds (`local`) are not row variables: `[x IN [1, 2] | x * 2]` is a
/// constant.
fn first_non_constant(
    expression: &LogicalExpression,
    local: &mut Vec<String>,
) -> Option<NonConstant> {
    let row = |name: &String, local: &[String]| {
        (!local.contains(name)).then(|| NonConstant::Row(name.clone()))
    };
    match expression {
        LogicalExpression::Literal(_) => None,
        LogicalExpression::Parameter(name) => Some(NonConstant::Parameter(name.clone())),
        LogicalExpression::Variable(name)
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name)
        | LogicalExpression::Property { variable: name, .. } => row(name, local),
        LogicalExpression::MapProjection { base, entries } => row(base, local).or_else(|| {
            entries.iter().find_map(|entry| match entry {
                crate::query::plan::MapProjectionEntry::LiteralEntry(_, value) => {
                    first_non_constant(value, local)
                }
                _ => None,
            })
        }),
        LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::PatternComprehension { .. } => Some(NonConstant::Graph),
        LogicalExpression::Binary { left, right, .. } => {
            first_non_constant(left, local).or_else(|| first_non_constant(right, local))
        }
        LogicalExpression::Unary { operand, .. } => first_non_constant(operand, local),
        LogicalExpression::FunctionCall { args: items, .. }
        | LogicalExpression::SparqlCall { args: items, .. }
        | LogicalExpression::List(items) => items
            .iter()
            .find_map(|item| first_non_constant(item, local)),
        LogicalExpression::Map(entries) => entries
            .iter()
            .find_map(|(_, value)| first_non_constant(value, local)),
        LogicalExpression::IndexAccess { base, index } => {
            first_non_constant(base, local).or_else(|| first_non_constant(index, local))
        }
        LogicalExpression::MapAccess { base, .. } => first_non_constant(base, local),
        LogicalExpression::SliceAccess { base, start, end } => first_non_constant(base, local)
            .or_else(|| {
                [start, end]
                    .into_iter()
                    .flatten()
                    .find_map(|bound| first_non_constant(bound, local))
            }),
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => operand
            .iter()
            .chain(else_clause)
            .find_map(|part| first_non_constant(part, local))
            .or_else(|| {
                when_clauses.iter().find_map(|(condition, result)| {
                    first_non_constant(condition, local)
                        .or_else(|| first_non_constant(result, local))
                })
            }),
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => first_non_constant(list_expr, local).or_else(|| {
            local.push(variable.clone());
            let found = filter_expr
                .iter()
                .chain(std::iter::once(map_expr))
                .find_map(|part| first_non_constant(part, local));
            local.pop();
            found
        }),
        LogicalExpression::ListPredicate {
            variable,
            list_expr,
            predicate,
            ..
        } => first_non_constant(list_expr, local).or_else(|| {
            local.push(variable.clone());
            let found = first_non_constant(predicate, local);
            local.pop();
            found
        }),
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => first_non_constant(initial, local)
            .or_else(|| first_non_constant(list, local))
            .or_else(|| {
                local.push(accumulator.clone());
                local.push(variable.clone());
                let found = first_non_constant(expression, local);
                local.truncate(local.len() - 2);
                found
            }),
    }
}

/// Whether the optional side `right` of a left join only looks out from
/// nodes its left rows bind: a shortest path with an end there (a search per
/// pair of ends, which a hash join would run for every pair in the graph, as
/// LDBC's IC13 does), or a pattern whose every node is bound on the left
/// (`(a)-[k:KNOWS]-(p)` with both bound: a look at `a`'s edges, which a hash
/// join would answer by expanding every edge of the type). Planned per left
/// row, it reads only what those rows reach. A pattern that binds a node of
/// its own keeps the hash join, which reads the graph once for any number of
/// rows.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn starts_from_the_left_row(
    right: &LogicalOperator,
    left_vars: &std::collections::HashSet<String>,
) -> bool {
    fn walk(
        op: &LogicalOperator,
        left_vars: &std::collections::HashSet<String>,
        found: &mut (bool, bool, bool),
    ) -> bool {
        let (shortest, expands, all_bound) = found;
        match op {
            LogicalOperator::ShortestPath(path) => {
                *shortest |=
                    left_vars.contains(&path.source_var) || left_vars.contains(&path.target_var);
            }
            LogicalOperator::Expand(expand) => {
                *expands = true;
                *all_bound &= left_vars.contains(&expand.from_variable)
                    && left_vars.contains(&expand.to_variable);
            }
            LogicalOperator::NodeScan(scan) => *all_bound &= left_vars.contains(&scan.variable),
            LogicalOperator::Filter(_) => {}
            _ => return false,
        }
        op.children()
            .into_iter()
            .all(|child| walk(child, left_vars, found))
    }
    let mut found = (false, false, true);
    walk(right, left_vars, &mut found) && (found.0 || (found.1 && found.2))
}

/// `error`, an argument's evaluation error, with the argument and the
/// procedure named after its message; its kind, and so its GQLSTATUS,
/// stays as it was.
fn naming_the_argument(error: Error, argument: &str, procedure: &str) -> Error {
    let prefix = |message: &str| format!("{message} (argument '{argument}' of {procedure})");
    match error {
        Error::Query(mut query) => {
            query.message = prefix(&query.message);
            Error::Query(query)
        }
        Error::InvalidValue(message) => Error::InvalidValue(prefix(&message)),
        other => other,
    }
}

/// Where the elements of the MERGE pattern `claim` are for the operator that
/// creates `elements` (see [`CreateOperator::with_claim`]), in path order: a
/// node the input rows hold (one of `input_columns`) by its column, a new node
/// by the step of the first element that creates it, a relationship by its
/// element's step (`element_steps`, the step each element became) and its
/// direction along the path: from the node before it, against it, or either
/// way.
///
/// # Errors
///
/// An internal error when a node or relationship of the claim is not among
/// the elements, or a relationship's endpoint is not the node before it.
fn claim_sources(
    claim: &PatternClaim,
    elements: &[CreateElement],
    input_columns: &[String],
    element_steps: &[(usize, usize)],
) -> Result<Vec<ClaimSource>> {
    let internal = |what: String| Error::Internal(format!("a MERGE claim {what}"));
    let node = |variable: &str| {
        if let Some(column) = input_columns.iter().position(|name| name == variable) {
            Ok(ClaimSource::Bound(column))
        } else if let Some(&(_, step)) = element_steps.iter().find(|(index, _)| {
            matches!(&elements[*index], CreateElement::Node { variable: name, .. } if name == variable)
        }) {
            Ok(ClaimSource::Node(step))
        } else {
            Err(internal(format!(
                "names the node {variable}, which nothing holds"
            )))
        }
    };
    let Some(first) = claim.nodes.first() else {
        return Err(internal("has no node".to_string()));
    };
    if claim.nodes.len() != claim.relationships.len() + 1 {
        return Err(internal(format!(
            "has {} nodes for {} relationships",
            claim.nodes.len(),
            claim.relationships.len()
        )));
    }
    let mut sources = vec![node(first)?];
    for (position, &(index, either)) in claim.relationships.iter().enumerate() {
        let (
            Some(CreateElement::Edge {
                from_variable,
                to_variable,
                ..
            }),
            Some(&(_, step)),
        ) = (
            elements.get(index),
            element_steps.iter().find(|(element, _)| *element == index),
        )
        else {
            return Err(internal(format!(
                "names element {index}, not a relationship"
            )));
        };
        let left = &claim.nodes[position];
        if from_variable != left && to_variable != left {
            return Err(internal(format!(
                "reads relationship {index} from {left}, which it does not touch"
            )));
        }
        let direction = if either {
            ClaimDirection::Either
        } else if from_variable == left {
            ClaimDirection::Out
        } else {
            ClaimDirection::In
        };
        sources.push(ClaimSource::Relationship { step, direction });
        sources.push(node(&claim.nodes[position + 1])?);
    }
    Ok(sources)
}
