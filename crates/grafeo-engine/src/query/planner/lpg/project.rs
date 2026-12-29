//! Projection, RETURN, sort, limit, and skip planning.

use std::collections::BTreeSet;

use grafeo_common::collections::GrafeoSet;
use grafeo_common::types::Value;
use grafeo_core::execution::operators::{EntityValue, FunctionGroup, LimitOperator, Steps};

use super::subquery::{names_in_subqueries, subquery_reads, unbound_reads};
use super::{
    Arc, Error, FilterExpression, GraphStore, HashMap, LimitOp, LogicalExpression, LogicalOperator,
    LogicalType, Operator, PhysicalSortKey, ProjectExpr, ProjectOperator, Result, ReturnOp, SkipOp,
    SortDirection, SortOp, SortOperator, SortOrder, common, output_column_name,
    resolved_column_name, value_to_logical_type,
};
use crate::query::plan::{
    BinaryOp, BuiltinFunction, Callee, DistinctColumns, HIDDEN_COLUMN, ReturnItem, UnaryOp,
    is_in_star, reads_a_record, shown_name,
};

impl super::Planner {
    /// Plans a RETURN clause.
    pub(super) fn plan_return(&self, ret: &ReturnOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // A standalone RETURN (`RETURN 2 * 3 AS product`) reads one empty row.
        let (input_op, input_columns) = self.plan_input(&ret.input)?;
        if ret.items.is_empty() {
            return Ok(Self::plan_no_result(input_op));
        }
        self.plan_return_with_input(ret, input_op, input_columns)
    }

    /// Plans the end of a statement without a result (a `RETURN` of no
    /// items: no `RETURN` in GQL or Cypher, or GQL's `FINISH`; see
    /// `common::no_result`): its input runs to its end for its writes, and
    /// it returns no rows and no columns.
    fn plan_no_result(input_op: Box<dyn Operator>) -> (Box<dyn Operator>, Vec<String>) {
        let operator = LimitOperator::new(input_op, 0).running_its_input_to_the_end();
        (Box::new(operator), Vec::new())
    }

    /// Plans a RETURN operator with an already-planned input operator.
    pub(super) fn plan_return_with_input(
        &self,
        ret: &ReturnOp,
        input_op: Box<dyn Operator>,
        input_columns: Vec<String>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        self.plan_return_over(ret, input_op, input_columns, None)
    }

    /// Plans a RETURN over `input_op`. With `records`, for a sort above it:
    /// its columns keep their nodes and edges as ids and references, and
    /// `records` gets the projections that make their records after the sort
    /// (see [`Self::leave_records`]).
    fn plan_return_over(
        &self,
        ret: &ReturnOp,
        input_op: Box<dyn Operator>,
        input_columns: Vec<String>,
        records: Option<&mut Vec<ProjectExpr>>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (operator, columns) =
            self.plan_return_projection(ret, input_op, input_columns, records)?;

        // Apply DISTINCT if requested
        if ret.distinct {
            Ok(common::build_distinct(
                operator,
                columns,
                &DistinctColumns::All,
                &BTreeSet::new(),
                self.session_context.temporal_comparison,
            ))
        } else {
            Ok((operator, columns))
        }
    }

    /// Plans the projection part of a RETURN clause (without DISTINCT).
    fn plan_return_projection(
        &self,
        ret: &ReturnOp,
        input_op: Box<dyn Operator>,
        input_columns: Vec<String>,
        records: Option<&mut Vec<ProjectExpr>>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let expanded_items =
            expand_return_star(&ret.items, &input_columns, &self.written_names.borrow());
        let items = expanded_items.as_deref().unwrap_or(&ret.items);
        // EXISTS and COUNT subqueries the edge check cannot answer run per row
        // first (see `subquery.rs`); the items read their counts.
        let (lifted_items, input_op, input_columns) =
            self.lift_return_items(items, input_op, input_columns, ret.input.has_mutations())?;
        // After a write (`... SET h.c = i RETURN h.c`) every row reads what
        // the whole write left (see `after_write`). Subqueries lifted after a
        // write read the whole input first already.
        let input_op = if lifted_items.is_none() && super::after_write::return_reads(ret) {
            super::mutation::read_first_after_a_write(input_op, &ret.input)
        } else {
            input_op
        };
        let items = lifted_items.as_deref().unwrap_or(items);

        // Build variable to column index mapping
        let variable_columns: HashMap<String, usize> = input_columns
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();

        // Extract column names from return items
        let columns: Vec<String> = items
            .iter()
            .map(|item| output_column_name(item.alias.as_deref(), &item.expression))
            .collect();

        // Check if we need a project operator (for property access or expression evaluation)
        let needs_project = items
            .iter()
            .any(|item| !matches!(&item.expression, LogicalExpression::Variable(_)));

        if needs_project {
            // Build project expressions
            let mut projections = Vec::with_capacity(items.len());
            let mut output_types = Vec::with_capacity(items.len());

            for item in items {
                match &item.expression {
                    LogicalExpression::Variable(name) => {
                        let col_idx = *variable_columns.get(name).ok_or_else(|| {
                            Error::Internal(format!("Variable '{}' not found in input", name))
                        })?;
                        // Path detail variables and UNWIND/FOR scalar variables pass through as-is
                        if let Some(kind) = self.entity_list_columns.borrow().get(name).cloned() {
                            projections.push(ProjectExpr::Entities {
                                expr: FilterExpression::Variable(name.clone()),
                                variable_columns: variable_columns.clone(),
                                kind,
                            });
                            output_types.push(LogicalType::Any);
                        } else if name.starts_with("_path_nodes_")
                            || name.starts_with("_path_edges_")
                            || name.starts_with("_path_length_")
                            || self.scalar_columns.borrow().contains(name)
                        {
                            projections.push(ProjectExpr::Column(col_idx));
                            output_types.push(LogicalType::Any);
                        } else if self.edge_columns.borrow().contains(name) {
                            projections.push(ProjectExpr::EdgeResolve { column: col_idx });
                            output_types.push(LogicalType::Any);
                        } else {
                            projections.push(ProjectExpr::NodeResolve { column: col_idx });
                            output_types.push(LogicalType::Any);
                        }
                    }
                    LogicalExpression::Property { variable, property } => {
                        let col_idx = *variable_columns.get(variable).ok_or_else(|| {
                            Error::Internal(format!("Variable '{}' not found in input", variable))
                        })?;
                        // A key of a map that holds a node or edge there
                        // (`x.msg` of `{msg: m}`) returns the node or edge.
                        if self.entity_value(&item.expression).is_some() {
                            projections.push(
                                self.expression_projection(&item.expression, &variable_columns)?,
                            );
                        } else {
                            projections.push(ProjectExpr::PropertyAccess {
                                column: col_idx,
                                property: property.clone(),
                            });
                        }
                        // Property could be any type - use Any/Generic to preserve type
                        output_types.push(LogicalType::Any);
                    }
                    LogicalExpression::Literal(value) => {
                        projections.push(ProjectExpr::Constant(value.clone()));
                        output_types.push(value_to_logical_type(value));
                    }
                    LogicalExpression::FunctionCall {
                        callee, name, args, ..
                    } => {
                        // Handle built-in functions
                        match callee {
                            Callee::Builtin(BuiltinFunction::Type) => {
                                // type(r) returns the edge type string
                                if args.len() != 1 {
                                    return Err(grafeo_common::utils::error::Error::from(
                                        grafeo_common::utils::error::QueryError::semantic(
                                            "type() takes exactly one argument",
                                        ),
                                    ));
                                }
                                if let LogicalExpression::Variable(var_name) = &args[0] {
                                    let col_idx =
                                        *variable_columns.get(var_name).ok_or_else(|| {
                                            Error::Internal(format!(
                                                "Variable '{}' not found in input",
                                                var_name
                                            ))
                                        })?;
                                    projections.push(ProjectExpr::EdgeType { column: col_idx });
                                    output_types.push(LogicalType::String);
                                } else {
                                    // An edge taken from a list or a map
                                    // (`type(head(rs))`, `type(x.e)`): the
                                    // evaluator finds the edge.
                                    projections.push(self.expression_projection(
                                        &item.expression,
                                        &variable_columns,
                                    )?);
                                    output_types.push(LogicalType::Any);
                                }
                            }
                            // `length`, `size` and `cardinality` are one function.
                            Callee::Builtin(BuiltinFunction::Size) => {
                                // length(p) returns the path length for path variables,
                                // or delegates to the expression evaluator for other
                                // arguments (e.g. length(a.name) on strings/lists).
                                if args.len() != 1 {
                                    return Err(grafeo_common::utils::error::Error::from(
                                        grafeo_common::utils::error::QueryError::semantic(
                                            "length() takes exactly one argument",
                                        ),
                                    ));
                                }
                                // The length column of a path its pattern
                                // binds; any other path (passed on by a
                                // WITH, unwound from a list), string or list
                                // is measured by the expression evaluator.
                                let path_column = match &args[0] {
                                    LogicalExpression::Variable(var_name) => {
                                        variable_columns.get(&format!("_path_length_{var_name}"))
                                    }
                                    _ => None,
                                };
                                if let Some(col_idx) = path_column {
                                    projections.push(ProjectExpr::Column(*col_idx));
                                    output_types.push(LogicalType::Int64);
                                } else {
                                    let filter_expr = self.convert_expression(&item.expression)?;
                                    projections.push(ProjectExpr::Expression {
                                        expr: filter_expr,
                                        variable_columns: variable_columns.clone(),
                                    });
                                    output_types.push(LogicalType::Any);
                                }
                            }
                            Callee::Builtin(BuiltinFunction::Nodes | BuiltinFunction::Edges) => {
                                // nodes(p) / edges(p) / relationships(p) returns path components
                                if args.len() != 1 {
                                    return Err(grafeo_common::utils::error::Error::from(
                                        grafeo_common::utils::error::QueryError::semantic(format!(
                                            "{name}() takes exactly one argument"
                                        )),
                                    ));
                                }
                                if let LogicalExpression::Variable(var_name) = &args[0] {
                                    // Read the path's internal column, and return
                                    // its items as node or edge maps.
                                    let (suffix, kind) =
                                        if *callee == Callee::Builtin(BuiltinFunction::Nodes) {
                                            ("nodes", EntityValue::Nodes)
                                        } else {
                                            ("edges", EntityValue::Edges)
                                        };
                                    let path_col = format!("_path_{suffix}_{var_name}");
                                    let column = if variable_columns.contains_key(&path_col) {
                                        path_col
                                    } else if variable_columns.contains_key(var_name) {
                                        var_name.clone()
                                    } else {
                                        return Err(Error::Internal(format!(
                                            "Variable '{var_name}' not found in input",
                                        )));
                                    };
                                    let expr = if column == *var_name {
                                        self.convert_expression(&item.expression)?
                                    } else {
                                        FilterExpression::Variable(column)
                                    };
                                    projections.push(ProjectExpr::Entities {
                                        expr,
                                        variable_columns: variable_columns.clone(),
                                        kind,
                                    });
                                    output_types.push(LogicalType::Any);
                                } else {
                                    // Any other path value (`nodes(null)`,
                                    // `nodes(head(ps))`): the evaluator reads it.
                                    projections.push(self.expression_projection(
                                        &item.expression,
                                        &variable_columns,
                                    )?);
                                    output_types.push(LogicalType::Any);
                                }
                            }
                            // For other functions (head, tail, size, etc.), use expression evaluation.
                            // As a special case, if this is a vector/text score function and the
                            // scan already projected a score column, reference that column directly
                            // instead of recomputing the distance/score.
                            _ => {
                                if let Some(score_col) =
                                    self.find_projected_score(&item.expression, &input_columns)
                                {
                                    let col_idx =
                                        *variable_columns.get(&score_col).ok_or_else(|| {
                                            Error::Internal(format!(
                                                "Score column '{}' not found in input",
                                                score_col
                                            ))
                                        })?;
                                    projections.push(ProjectExpr::Column(col_idx));
                                    output_types.push(LogicalType::Any);
                                } else {
                                    projections.push(self.expression_projection(
                                        &item.expression,
                                        &variable_columns,
                                    )?);
                                    output_types.push(LogicalType::Any);
                                }
                            }
                        }
                    }
                    LogicalExpression::Case { .. }
                    | LogicalExpression::Binary { .. }
                    | LogicalExpression::Unary { .. }
                    | LogicalExpression::List(_)
                    | LogicalExpression::Map(_)
                    | LogicalExpression::IndexAccess { .. }
                    | LogicalExpression::MapAccess { .. }
                    | LogicalExpression::SliceAccess { .. }
                    | LogicalExpression::CountSubquery(_)
                    | LogicalExpression::ValueSubquery(_)
                    | LogicalExpression::MapProjection { .. }
                    | LogicalExpression::Reduce { .. }
                    | LogicalExpression::PatternComprehension { .. }
                    | LogicalExpression::ListComprehension { .. }
                    | LogicalExpression::ListPredicate { .. }
                    | LogicalExpression::ExistsSubquery(_) => {
                        // Convert complex expressions to FilterExpression for evaluation
                        projections
                            .push(self.expression_projection(&item.expression, &variable_columns)?);
                        output_types.push(LogicalType::Any);
                    }
                    _ => {
                        return Err(Error::Internal(format!(
                            "Unsupported RETURN expression: {:?}",
                            item.expression
                        )));
                    }
                }
            }

            let before_a_sort = records.is_some();
            self.leave_records(&columns, &mut projections, &mut output_types, records);
            let operator = ProjectOperator::with_store(
                input_op,
                projections,
                output_types,
                Arc::clone(&self.store) as Arc<dyn GraphStore>,
                self.read_view(),
            )
            .with_session_context(self.session_context.clone());
            let operator = if before_a_sort {
                operator
            } else {
                self.returning(operator)
            };
            Ok((Box::new(operator), columns))
        } else {
            // Simple case: all return items are bare variables
            // Emit resolve variants for entity variables
            let mut projections = Vec::with_capacity(items.len());
            let mut output_types = Vec::with_capacity(items.len());

            for item in items {
                if let LogicalExpression::Variable(name) = &item.expression {
                    let col_idx = *variable_columns.get(name).ok_or_else(|| {
                        Error::Internal(format!("Variable '{}' not found in input", name))
                    })?;
                    if let Some(kind) = self.entity_list_columns.borrow().get(name).cloned() {
                        projections.push(ProjectExpr::Entities {
                            expr: FilterExpression::Variable(name.clone()),
                            variable_columns: variable_columns.clone(),
                            kind,
                        });
                        output_types.push(LogicalType::Any);
                    } else if self.scalar_columns.borrow().contains(name) {
                        projections.push(ProjectExpr::Column(col_idx));
                        output_types.push(LogicalType::Any);
                    } else if self.edge_columns.borrow().contains(name) {
                        projections.push(ProjectExpr::EdgeResolve { column: col_idx });
                        output_types.push(LogicalType::Any);
                    } else {
                        projections.push(ProjectExpr::NodeResolve { column: col_idx });
                        output_types.push(LogicalType::Any);
                    }
                }
            }

            let before_a_sort = records.is_some();
            self.leave_records(&columns, &mut projections, &mut output_types, records);

            // Skip ProjectOperator only when all projections are plain Column pass-throughs
            // (i.e., only scalar variables with no reordering). NodeResolve/EdgeResolve
            // always require a ProjectOperator with store access, and so does a
            // value that can hold a node or edge reference.
            if (before_a_sort || !self.references.get())
                && projections.len() == input_columns.len()
                && passes_through(&projections)
            {
                // No reordering or resolution needed
                Ok((input_op, columns))
            } else {
                let operator = ProjectOperator::with_store(
                    input_op,
                    projections,
                    output_types,
                    Arc::clone(&self.store) as Arc<dyn GraphStore>,
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone());
                let operator = if before_a_sort {
                    operator
                } else {
                    self.returning(operator)
                };
                Ok((Box::new(operator), columns))
            }
        }
    }

    /// Ends the planning of a RETURN's `projections`, which give `columns`.
    /// Without `records` they make the records themselves, and the columns
    /// are values from then on (an enclosing Apply must not read them as node
    /// or edge ids). With `records` each projection that makes one is split:
    /// what it reads stays below the sort, a column of the kind it has, and
    /// `records` gets the projection that makes the record from that column;
    /// it stays empty while every column passes through.
    fn leave_records(
        &self,
        columns: &[String],
        projections: &mut [ProjectExpr],
        output_types: &mut [LogicalType],
        records: Option<&mut Vec<ProjectExpr>>,
    ) {
        let Some(records) = records else {
            for column in columns {
                self.set_column_entity(column, None);
            }
            return;
        };
        for (index, (column, projection)) in columns.iter().zip(projections).enumerate() {
            let (record, kind) = match projection {
                ProjectExpr::NodeResolve { column: node } => {
                    *projection = ProjectExpr::Column(*node);
                    (
                        ProjectExpr::NodeResolve { column: index },
                        Some(EntityValue::Node),
                    )
                }
                ProjectExpr::EdgeResolve { column: edge } => {
                    *projection = ProjectExpr::Column(*edge);
                    (
                        ProjectExpr::EdgeResolve { column: index },
                        Some(EntityValue::Edge),
                    )
                }
                ProjectExpr::Entities {
                    expr,
                    variable_columns,
                    kind,
                } => {
                    let kind = kind.clone();
                    output_types[index] = kind.logical_type();
                    *projection = ProjectExpr::Expression {
                        expr: expr.clone(),
                        variable_columns: variable_columns.clone(),
                    };
                    let record = ProjectExpr::Entities {
                        expr: FilterExpression::Variable(column.clone()),
                        variable_columns: HashMap::from([(column.clone(), index)]),
                        kind: kind.clone(),
                    };
                    (record, Some(kind))
                }
                _ => (ProjectExpr::Column(index), None),
            };
            // Columns that pass through make no records until one does.
            let passes = matches!(record, ProjectExpr::Column(c) if c == index);
            if !(passes && records.is_empty()) {
                if records.is_empty() {
                    records.extend((0..index).map(ProjectExpr::Column));
                }
                records.push(record);
            }
            self.set_column_entity(column, kind);
        }
    }

    /// The `records` of a RETURN's `columns` (see [`Self::leave_records`])
    /// over `sorted`, its sorted rows.
    fn records_over(
        &self,
        sorted: Box<dyn Operator>,
        columns: &[String],
        mut records: Vec<ProjectExpr>,
    ) -> Box<dyn Operator> {
        // The columns added for the sort come last, and it has dropped them.
        records.truncate(columns.len());
        for column in columns {
            // A column below the sort that passed through is a value already.
            if !self.scalar_columns.borrow().contains(column.as_str()) {
                self.set_column_entity(column, None);
            }
        }
        if !self.references.get() && passes_through(&records) {
            return sorted;
        }
        if records.is_empty() {
            records.extend((0..columns.len()).map(ProjectExpr::Column));
        }
        let types = vec![LogicalType::Any; records.len()];
        Box::new(
            self.returning(
                ProjectOperator::with_store(
                    sorted,
                    records,
                    types,
                    Arc::clone(&self.store) as Arc<dyn GraphStore>,
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone())
                .finishing_a_sort(),
            ),
        )
    }

    /// `project`, a RETURN's projection, resolving node and edge references
    /// when a value of the query can hold one (see [`Self::references`]).
    fn returning(&self, project: ProjectOperator) -> ProjectOperator {
        if self.references.get() {
            project.resolving_references()
        } else {
            project
        }
    }

    /// Plans a project operator (for WITH clause).
    pub(super) fn plan_project(
        &self,
        project: &crate::query::plan::ProjectOp,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // A standalone WITH (`WITH [1, 2, 3] AS nums`) projects one empty row.
        let (input_op, input_columns) = self.plan_input(&project.input)?;
        self.project_over(project, input_op, input_columns)
    }

    /// Plans `project` over its planned input, `input_op` with `input_columns`.
    pub(super) fn project_over(
        &self,
        project: &crate::query::plan::ProjectOp,
        input_op: Box<dyn Operator>,
        input_columns: Vec<String>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // The mark a WITH leaves for the bare patterns above it
        if let [item] = project.projections.as_slice()
            && let LogicalExpression::Variable(name) = &item.expression
            && name.ends_with('\u{3}')
        {
            (self.rows_below.borrow_mut()).insert(name.clone(), input_columns.clone());
            return Ok((input_op, input_columns));
        }
        // The `RETURN *` of a CALL body whose names the translation does not know.
        let star = matches!(project.projections.as_slice(),
            [item] if item.expression.is_star())
        .then(|| {
            star_columns(&input_columns, &self.written_names.borrow())
                .map(|(expression, alias)| crate::query::plan::Projection { expression, alias })
                .collect::<Vec<_>>()
        });
        let given = star.as_deref().unwrap_or(&project.projections);
        // EXISTS and COUNT subqueries the edge check cannot answer run per row
        // first (see `subquery.rs`); the projections read their counts.
        let (lifted_projections, input_op, input_columns) = self.lift_projections(
            given,
            input_op,
            input_columns,
            project.input.has_mutations(),
        )?;
        // After a write (`... SET h.c = i WITH h.c AS c`) every row reads
        // what the whole write left (see `after_write`); a WITH of variables
        // only passes the rows on. Subqueries lifted after a write read the
        // whole input first already.
        let input_op =
            if lifted_projections.is_none() && super::after_write::projection_reads(project) {
                super::mutation::read_first_after_a_write(input_op, &project.input)
            } else {
                input_op
            };
        let project_projections = lifted_projections.as_deref().unwrap_or(given);

        // Build variable to column index mapping
        let variable_columns: HashMap<String, usize> = input_columns
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();

        // Build projections and new column names
        let capacity = if project.pass_through_input {
            input_columns.len() + project.projections.len()
        } else {
            project.projections.len()
        };
        let mut projections = Vec::with_capacity(capacity);
        let mut output_types = Vec::with_capacity(capacity);
        let mut output_columns = Vec::with_capacity(capacity);
        // What the projected columns hold, recorded once every item is
        // planned: an item may give the name of a variable that another one
        // still reads (`WITH a AS b, b AS a`).
        let mut kinds = Vec::with_capacity(project_projections.len());

        // When pass_through_input is set (e.g. LET clause), first pass through
        // all existing input columns so they remain accessible to downstream
        // operators. The explicit projections are then appended as new columns,
        // which replace input columns of the same name (`LET n = ...`).
        if project.pass_through_input {
            for (idx, col_name) in input_columns.iter().enumerate() {
                projections.push(ProjectExpr::Column(idx));
                output_types.push(LogicalType::Any);
                output_columns.push(col_name.clone());
            }
        }

        for projection in project_projections {
            let col_name = output_column_name(projection.alias.as_deref(), &projection.expression);

            match &projection.expression {
                // A name in a bare pattern above that is no column of a call
                LogicalExpression::Variable(name)
                    if name.starts_with(HIDDEN_COLUMN) && !variable_columns.contains_key(name) =>
                {
                    continue;
                }
                LogicalExpression::Variable(name) => {
                    let col_idx = *variable_columns.get(name).ok_or_else(|| {
                        Error::Internal(format!("Variable '{}' not found in input", name))
                    })?;
                    projections.push(ProjectExpr::Column(col_idx));
                    // Use Any for scalar variables so string/numeric values
                    // are not coerced to NodeId by the typed vector push.
                    let kind = self.column_entity(name);
                    output_types.push(
                        kind.as_ref()
                            .map_or(LogicalType::Any, EntityValue::logical_type),
                    );
                    kinds.push(kind);
                }
                LogicalExpression::Property { variable, property } => {
                    let col_idx = *variable_columns.get(variable).ok_or_else(|| {
                        Error::Internal(format!("Variable '{}' not found in input", variable))
                    })?;
                    projections.push(ProjectExpr::PropertyAccess {
                        column: col_idx,
                        property: property.clone(),
                    });
                    // A key of a map that holds a node or edge there (`x.msg`
                    // of `{msg: m}`) is that node or edge; any other property
                    // access produces a scalar value.
                    let kind = self.entity_value(&projection.expression);
                    output_types.push(
                        kind.as_ref()
                            .map_or(LogicalType::Any, |kind| kind.logical_type()),
                    );
                    kinds.push(kind);
                }
                LogicalExpression::Literal(value) => {
                    projections.push(ProjectExpr::Constant(value.clone()));
                    output_types.push(value_to_logical_type(value));
                    // Literals are scalar values
                    kinds.push(None);
                }
                _ => {
                    // For complex expressions, use full expression evaluation
                    let filter_expr = self.convert_expression(&projection.expression)?;
                    projections.push(ProjectExpr::Expression {
                        expr: filter_expr,
                        variable_columns: variable_columns.clone(),
                    });
                    // A node or edge list stays one, so a later list
                    // comprehension sees nodes or edges and RETURN maps; one
                    // item of such a list (`head(r)`, `last(nodes(p))`) stays
                    // a node or an edge, like a pattern variable; a map, list
                    // literal or path keeps the nodes and edges in it. Other
                    // expression results are scalar values.
                    let kind = self.entity_value(&projection.expression);
                    output_types.push(
                        kind.as_ref()
                            .map_or(LogicalType::Any, EntityValue::logical_type),
                    );
                    kinds.push(kind);
                }
            }

            output_columns.push(col_name);
        }
        let projected = &output_columns[output_columns.len() - kinds.len()..];
        for (column, kind) in projected.iter().zip(kinds) {
            self.set_column_entity(column, kind);
        }
        // The column of a CALL without YIELD that a WITH keeps: a hidden `n` for a bare pattern above
        // it, which the row may hold as `n`, and by the mark any in the row around a body
        let hidden = |name: &String| name.starts_with(HIDDEN_COLUMN).then(|| name.clone());
        let marks: Vec<String> = (project.projections.iter())
            .filter_map(|item| match &item.expression {
                LogicalExpression::Variable(name) => hidden(name),
                _ => None,
            })
            .collect();
        let named = (marks.iter()).filter_map(|name| name.strip_prefix(HIDDEN_COLUMN));
        for column in (named.map(String::from)).chain(self.call_columns_around(&marks)) {
            if let Some(&index) = variable_columns.get(&column)
                && !output_columns.contains(&column)
            {
                projections.push(ProjectExpr::Column(index));
                output_types.push(LogicalType::Any);
                output_columns.push(column);
            }
        }

        let operator = Box::new(
            ProjectOperator::with_store(
                input_op,
                projections,
                output_types,
                Arc::clone(&self.store) as Arc<dyn GraphStore>,
                self.read_view(),
            )
            .with_session_context(self.session_context.clone()),
        );

        if !project.pass_through_input {
            return Ok((operator, output_columns));
        }
        Ok(self.without_replaced(operator, output_columns, input_columns.len()))
    }

    /// The rows of `operator`, whose `columns` are a row it passes on and,
    /// from the column `first_new` on, the ones a clause adds (`UNWIND`, `FOR`,
    /// `LET`). A name the clause gives again means the new value from there on,
    /// so every column the row had of that name goes, with what `length(p)`,
    /// `nodes(p)` and `edges(p)` read of a path: a row never holds two columns
    /// of one name, as a later clause would read either. Not inlined: its
    /// callers are on the stack once per level of the plan.
    #[inline(never)]
    pub(super) fn without_replaced(
        &self,
        operator: Box<dyn Operator>,
        columns: Vec<String>,
        first_new: usize,
    ) -> (Box<dyn Operator>, Vec<String>) {
        let (passed_on, given) = columns.split_at(first_new);
        let replaced = |column: &String| {
            given.contains(column)
                || column.starts_with("_path_") && is_read_of_a_path(column, given)
        };
        // A chain of clauses compares each name with all before it, and most
        // clauses give a new one.
        if !passed_on.iter().any(replaced) {
            return (operator, columns);
        }
        let kept: Vec<usize> = (0..columns.len())
            .filter(|&idx| idx >= first_new || !replaced(&columns[idx]))
            .collect();
        let columns: Vec<String> = kept.iter().map(|&idx| columns[idx].clone()).collect();
        let operator = ProjectOperator::with_store(
            operator,
            kept.into_iter().map(ProjectExpr::Column).collect(),
            self.derive_schema_from_columns(&columns),
            Arc::clone(&self.store) as Arc<dyn GraphStore>,
            self.read_view(),
        );
        (Box::new(operator), columns)
    }

    /// The projection of a RETURN expression: node and edge maps when it
    /// yields nodes or edges (see [`entity_value`](Self::entity_value)),
    /// otherwise the value, whose node and edge references the RETURN
    /// resolves by themselves (see [`Self::references`]).
    fn expression_projection(
        &self,
        expression: &LogicalExpression,
        variable_columns: &HashMap<String, usize>,
    ) -> Result<ProjectExpr> {
        let expr = self.convert_expression(expression)?;
        let variable_columns = variable_columns.clone();
        Ok(match self.entity_value(expression) {
            Some(kind) => ProjectExpr::Entities {
                expr,
                variable_columns,
                kind,
            },
            None => ProjectExpr::Expression {
                expr,
                variable_columns,
            },
        })
    }

    /// What `expression` yields when that is a node, an edge, a list of them
    /// or a value with them inside (as ids): `relationships(p)`, `nodes(p)`,
    /// `startNode(r)`, `endNode(r)`, a whole path, list columns (the variable
    /// of a variable-length edge pattern) and columns that hold such values,
    /// a list or map literal with a node or edge in it (`[n, 1]`, `{msg:
    /// m}`), also through `reverse`, `tail` and slices, one item of a list
    /// (`head`, `last`, `[i]`) and one key of a map (`x.msg`).
    ///
    /// A bare node or edge variable is not counted here (callers treat a
    /// variable on its own), but a list or map literal counts one in it.
    pub(super) fn entity_value(&self, expression: &LogicalExpression) -> Option<EntityValue> {
        self.entity_value_in(expression, &[])
    }

    /// [`entity_value`](Self::entity_value) inside list comprehensions and
    /// `reduce`s, whose variables `locals` names with what each holds; they
    /// hide columns of the same name. A list comprehension holds a list of
    /// what its projection holds, `CASE` and `coalesce` what all their
    /// results hold (a null literal aside), `+` and `||` of lists a list of
    /// the items both sides hold, and `reduce` what its accumulator holds
    /// through every step.
    fn entity_value_in(
        &self,
        expression: &LogicalExpression,
        locals: &[(&str, Option<EntityValue>)],
    ) -> Option<EntityValue> {
        match expression {
            LogicalExpression::Variable(name) => match local(locals, name) {
                // A bare node or edge is not counted here, as for a column.
                Some(kind) => kind
                    .clone()
                    .filter(|kind| !matches!(kind, EntityValue::Node | EntityValue::Edge)),
                None => self.entity_list_columns.borrow().get(name).cloned(),
            },
            LogicalExpression::Property { variable, property } => match local(locals, variable) {
                Some(kind) => kind.as_ref()?.field(property),
                None => self
                    .entity_list_columns
                    .borrow()
                    .get(variable)
                    .and_then(|kind| kind.field(property)),
            },
            LogicalExpression::MapAccess { base, key } => {
                self.entity_value_in(base, locals)?.field(key)
            }
            LogicalExpression::FunctionCall {
                callee: Callee::Builtin(function),
                args,
                ..
            } => match (function, args.as_slice()) {
                (BuiltinFunction::Edges, [_]) => Some(EntityValue::Edges),
                (BuiltinFunction::Nodes, [_]) => Some(EntityValue::Nodes),
                (BuiltinFunction::StartNode | BuiltinFunction::EndNode, [_]) => {
                    Some(EntityValue::Node)
                }
                // The path of a path pattern with more than one edge
                // pattern (see `translators::common::whole_path`).
                (BuiltinFunction::Path, [_, _]) => Some(EntityValue::Nested(LogicalType::Path)),
                (BuiltinFunction::Reverse, [inner]) => {
                    self.entity_value_in(inner, locals)?.reversed()
                }
                (BuiltinFunction::Tail, [inner]) => {
                    self.entity_value_in(inner, locals)?.slice(Some(1), None)
                }
                (BuiltinFunction::Head, [inner]) => self.entity_value_in(inner, locals)?.item_at(0),
                (BuiltinFunction::Last, [inner]) => {
                    self.entity_value_in(inner, locals)?.item_at(-1)
                }
                (BuiltinFunction::Coalesce, args) => self.common_entity(args.iter(), locals),
                _ => None,
            },
            LogicalExpression::IndexAccess { base, index } => {
                let base = self.entity_value_in(base, locals)?;
                match index.as_ref() {
                    LogicalExpression::Literal(Value::Int64(position)) => base.item_at(*position),
                    LogicalExpression::Literal(Value::String(key)) => base.field(key),
                    _ => base.item(),
                }
            }
            LogicalExpression::SliceAccess { base, start, end } => {
                // A bound the query gives as a number (`Some(Some(i))`) or
                // leaves out (`Some(None)`); `None` when it is not known
                // before the query runs.
                let bound = |bound: &Option<Box<LogicalExpression>>| match bound.as_deref() {
                    Some(LogicalExpression::Literal(Value::Int64(i))) => Some(Some(*i)),
                    None => Some(None),
                    _ => None,
                };
                let base = self.entity_value_in(base, locals)?;
                match (bound(start), bound(end)) {
                    (Some(start), Some(end)) => base.slice(start, end),
                    // Bounds known only when the query runs: the items'
                    // common kind, if they share one.
                    _ => base.item().map(|item| item.list()),
                }
            }
            LogicalExpression::List(items) => EntityValue::list_of(
                &items
                    .iter()
                    .map(|item| self.held_entity_in(item, locals))
                    .collect::<Vec<_>>(),
            ),
            LogicalExpression::Map(pairs) => EntityValue::map_of(
                &pairs
                    .iter()
                    .map(|(key, value)| (key.clone(), self.held_entity_in(value, locals)))
                    .collect::<Vec<_>>(),
            ),
            LogicalExpression::MapProjection { entries, .. } => EntityValue::map_of(
                &entries
                    .iter()
                    .filter_map(|entry| match entry {
                        crate::query::plan::MapProjectionEntry::LiteralEntry(key, value) => {
                            Some((key.clone(), self.held_entity_in(value, locals)))
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
            ),
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                map_expr,
                ..
            } => {
                let item = self
                    .entity_value_in(list_expr, locals)
                    .and_then(|list| list.item());
                let locals = [locals, &[(variable.as_str(), item)]].concat();
                Some(self.held_entity_in(map_expr, &locals)?.list())
            }
            LogicalExpression::Case {
                when_clauses,
                else_clause,
                ..
            } => self.common_entity(
                when_clauses
                    .iter()
                    .map(|(_, result)| result)
                    .chain(else_clause.as_deref()),
                locals,
            ),
            LogicalExpression::Binary {
                left,
                op: op @ (BinaryOp::Add | BinaryOp::Concat),
                right,
            } => {
                // openCypher's `+` appends a side that is no list; GQL's does not.
                let appends =
                    *op == BinaryOp::Add && self.session_context.language.follows_opencypher();
                self.concatenated_entity(left, right, appends, locals)
            }
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                let item = self
                    .entity_value_in(list, locals)
                    .and_then(|list| list.item());
                // The accumulator holds `kind` when it starts with it and
                // every step keeps it.
                let kept = |kind: Option<EntityValue>| {
                    let locals = [
                        locals,
                        &[
                            (accumulator.as_str(), kind.clone()),
                            (variable.as_str(), item.clone()),
                        ],
                    ]
                    .concat();
                    (self.held_entity_in(expression, &locals) == kind)
                        .then_some(kind)
                        .flatten()
                };
                match initial.as_ref() {
                    // An empty list that collects the items: `acc + [x]`.
                    LogicalExpression::List(items) if items.is_empty() => {
                        kept(item.clone().map(|item| item.list()))
                    }
                    initial => kept(self.held_entity_in(initial, locals)),
                }
            }
            _ => None,
        }
    }

    /// What a value put into a list or map literal, a group key or `collect`
    /// holds: a node or edge variable is a node or an edge (see
    /// [`column_entity`](Self::column_entity)), anything else holds what
    /// [`entity_value`](Self::entity_value) says.
    pub(super) fn held_entity(&self, expression: &LogicalExpression) -> Option<EntityValue> {
        self.held_entity_in(expression, &[])
    }

    /// [`held_entity`](Self::held_entity) with the `locals` of
    /// [`entity_value_in`](Self::entity_value_in).
    fn held_entity_in(
        &self,
        expression: &LogicalExpression,
        locals: &[(&str, Option<EntityValue>)],
    ) -> Option<EntityValue> {
        match expression {
            LogicalExpression::Variable(name) => {
                local(locals, name).map_or_else(|| self.column_entity(name), Clone::clone)
            }
            other => self.entity_value_in(other, locals),
        }
    }

    /// Whether `items` give the name `name` to another value than the variable `name`, one that is
    /// certain to have `property`: a key `a.p` reads the column of `b AS a` and nothing else.
    fn a_column_has(&self, items: &[ReturnItem], name: &str, property: &str) -> bool {
        items.iter().any(|item| {
            item.alias.as_deref() == Some(name)
                && !matches!(&item.expression, LogicalExpression::Variable(v) if v == name)
                && self.has_property(&item.expression, property)
        })
    }

    /// Whether every one of `items` with the name `name` gives [plain](Self::is_plain) values.
    fn holds_plain_values(&self, items: &[ReturnItem], name: &str) -> bool {
        (items.iter())
            .filter(|item| item.alias.as_deref() == Some(name))
            .all(|item| self.is_plain(&item.expression))
    }

    /// Whether `value` is certain to be a text, a number, a boolean or a null in every row, which
    /// have no properties: a property of which the store holds one of these kinds alone, in every
    /// version a reader can see (no answer after a write of the statement), and what operators,
    /// functions, `coalesce` and `CASE` make of such values.
    fn is_plain(&self, value: &LogicalExpression) -> bool {
        use grafeo_core::execution::operators::value_utils::ValueKinds;

        match value {
            LogicalExpression::Literal(value) => matches!(
                value,
                Value::Null
                    | Value::Bool(_)
                    | Value::Int64(_)
                    | Value::Float64(_)
                    | Value::Decimal(_)
                    | Value::String(_)
            ),
            LogicalExpression::Property { variable, property } => {
                let nodes = match self.column_entity(variable) {
                    Some(EntityValue::Node) => true,
                    Some(EntityValue::Edge) => false,
                    _ => return false,
                };
                let booleans = ValueKinds::of(&Value::Bool(true));
                self.reads_the_store_as_planned()
                    && [ValueKinds::STRINGS, ValueKinds::NUMBERS, booleans]
                        .into_iter()
                        .any(|kind| {
                            self.store.column_holds_only_kind(nodes, property, kind) == Some(true)
                        })
            }
            LogicalExpression::Unary { op, operand } => match op {
                UnaryOp::Neg | UnaryOp::Pos => self.is_plain(operand),
                UnaryOp::Not
                | UnaryOp::IsNull
                | UnaryOp::IsNotNull
                | UnaryOp::IsNode
                | UnaryOp::HoldsElements => true,
            },
            LogicalExpression::Binary { left, op, right } => match op {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Mod
                | BinaryOp::Pow
                | BinaryOp::Concat => self.is_plain(left) && self.is_plain(right),
                _ => true,
            },
            LogicalExpression::Case {
                when_clauses,
                else_clause,
                ..
            } => (when_clauses.iter().map(|(_, result)| result))
                .chain(else_clause.as_deref())
                .all(|result| self.is_plain(result)),
            LogicalExpression::FunctionCall {
                callee: Callee::Builtin(function),
                args,
                ..
            } => match (function, function.group()) {
                (BuiltinFunction::Split, _) => false,
                (_, FunctionGroup::String | FunctionGroup::Numeric) => true,
                (BuiltinFunction::Coalesce, _) => args.iter().all(|arg| self.is_plain(arg)),
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether computing `item` over a row raises on none: a value, a property of a node or an
    /// edge, and the string functions of those (null of what is no text).
    fn raises_on_no_row(&self, item: &LogicalExpression) -> bool {
        match item {
            LogicalExpression::Variable(_)
            | LogicalExpression::Literal(_)
            | LogicalExpression::Parameter(_) => true,
            LogicalExpression::Property { variable, .. } => matches!(
                self.column_entity(variable),
                Some(EntityValue::Node | EntityValue::Edge)
            ),
            call => string_call(call)
                .is_some_and(|args| args.iter().all(|arg| self.raises_on_no_row(arg))),
        }
    }

    /// Whether `ret`, which `sort` sorts by keys that read no column of it, can be made of the
    /// sorted rows, so a LIMIT reads its properties for the rows it keeps: every key is a property
    /// of a variable of its input, whose `columns` are given, and no item can raise, as an error
    /// must not go with a row the LIMIT drops. Not in a statement that writes: a write after NEXT
    /// runs while the sorted rows come out, and would change what they still read. Only for a key
    /// whose variable a column hides: the optimizer moves the others, without the store's answer
    /// (`project_after_top_k`).
    fn returns_what_the_sort_keeps(
        &self,
        sort: &SortOp,
        ret: &ReturnOp,
        columns: &[String],
    ) -> bool {
        // PROFILE shows the RETURN below the sort.
        !self.profiling.get()
            && !ret.distinct
            && (self.statement_writes.get()).is_some_and(|statement| !statement.writes)
            && sort.keys.iter().all(|key| {
                matches!(&key.expression, LogicalExpression::Property { variable, .. }
                    if columns.contains(variable))
            })
            && sort.keys.iter().any(|key| {
                matches!(&key.expression, LogicalExpression::Property { variable, .. }
                    if gives_anew(&ret.items, variable))
            })
            && (ret.items.iter()).any(|item| {
                matches!(
                    item.expression,
                    LogicalExpression::Property { .. } | LogicalExpression::FunctionCall { .. }
                )
            })
            && (ret.items.iter()).all(|item| self.raises_on_no_row(&item.expression))
    }

    /// Whether `value` is certain to be a node, an edge or a map with `property` (or null instead
    /// of one). Of several results (`CASE`, `coalesce`) each is. A node or an edge counts without
    /// the property too: null is what it has.
    fn has_property(&self, value: &LogicalExpression, property: &str) -> bool {
        use crate::query::plan::MapProjectionEntry as Entry;
        let each = |results: &mut dyn Iterator<Item = &LogicalExpression>| {
            let null = |result: &&LogicalExpression| {
                matches!(result, LogicalExpression::Literal(Value::Null))
            };
            let mut results = results.filter(|result| !null(result)).peekable();
            results.peek().is_some() && results.all(|result| self.has_property(result, property))
        };
        match value {
            LogicalExpression::Map(pairs) => pairs.iter().any(|(key, _)| key == property),
            LogicalExpression::MapProjection { entries, .. } => {
                entries.iter().any(|entry| match entry {
                    Entry::PropertySelector(key) | Entry::LiteralEntry(key, _) => key == property,
                    Entry::AllProperties => true,
                })
            }
            LogicalExpression::Case {
                when_clauses,
                else_clause,
                ..
            } => each(
                &mut when_clauses
                    .iter()
                    .map(|(_, result)| result)
                    .chain(else_clause.as_deref()),
            ),
            LogicalExpression::FunctionCall {
                callee: Callee::Builtin(BuiltinFunction::Coalesce | BuiltinFunction::Properties),
                args,
                ..
            } => each(&mut args.iter()),
            other => match self.held_entity(other) {
                Some(EntityValue::Node | EntityValue::Edge) => true,
                Some(EntityValue::Nested(LogicalType::Struct(fields))) => {
                    fields.iter().any(|(key, _)| key == property)
                }
                _ => false,
            },
        }
    }

    /// What every one of `results` holds, the null literal aside (`CASE`,
    /// `coalesce`), or `None` when they differ or hold no node or edge.
    fn common_entity<'e>(
        &self,
        results: impl Iterator<Item = &'e LogicalExpression>,
        locals: &[(&str, Option<EntityValue>)],
    ) -> Option<EntityValue> {
        let mut common = None;
        for result in results {
            if matches!(result, LogicalExpression::Literal(Value::Null)) {
                continue;
            }
            let kind = self.held_entity_in(result, locals)?;
            if common.get_or_insert_with(|| kind.clone()) != &kind {
                return None;
            }
        }
        common
    }

    /// What `left + right` (or `left || right`) holds when it joins lists:
    /// when the query fixes the length of both sides (list literals, values
    /// with one type per item, such as another such join, and when the join
    /// `appends` a side that is no list (openCypher's `+`), a literal or a
    /// node or edge),
    /// what each item holds, in order; otherwise a list of the items both
    /// sides hold, a side that is not a list being one item and an empty list
    /// literal holding nothing. `None` when no side is a list or the items
    /// differ.
    fn concatenated_entity(
        &self,
        left: &LogicalExpression,
        right: &LogicalExpression,
        appends: bool,
        locals: &[(&str, Option<EntityValue>)],
    ) -> Option<EntityValue> {
        // What a side holds, read once (a chain reads every level below it
        // through here): a list literal's items too, whose kind is the one
        // the list of them has.
        let held = |side: &LogicalExpression| match side {
            LogicalExpression::List(items) => {
                let items: Vec<Option<EntityValue>> = items
                    .iter()
                    .map(|item| self.held_entity_in(item, locals))
                    .collect();
                (EntityValue::list_of(&items), Some(items))
            }
            other => (self.held_entity_in(other, locals), None),
        };
        let (left_kind, left_items) = held(left);
        let (right_kind, right_items) = held(right);
        // Of a side of a fixed length: whether it is a list, and what each of
        // its items holds.
        let fixed = |side: &LogicalExpression,
                     kind: &Option<EntityValue>,
                     items: Option<Vec<Option<EntityValue>>>|
         -> Option<(bool, Vec<Option<EntityValue>>)> {
            if let Some(items) = items {
                return Some((true, items));
            }
            if appends
                && matches!(side, LogicalExpression::Literal(value) if !matches!(value, Value::List(_)))
            {
                return Some((false, vec![None]));
            }
            let kind = kind.as_ref()?;
            match kind.logical_type() {
                LogicalType::Tuple(types) => {
                    Some((true, types.iter().map(EntityValue::of_type).collect()))
                }
                LogicalType::Node | LogicalType::Edge if appends => {
                    Some((false, vec![Some(kind.clone())]))
                }
                _ => None,
            }
        };
        if let (Some((left_list, mut items)), Some((right_list, right_items))) = (
            fixed(left, &left_kind, left_items),
            fixed(right, &right_kind, right_items),
        ) && (left_list || right_list)
        {
            items.extend(right_items);
            return EntityValue::list_of(&items);
        }
        // Per side: whether it is a list, and what its items hold (`None`
        // for the empty list literal).
        let side = |side: &LogicalExpression,
                    kind: Option<EntityValue>|
         -> Option<(bool, Option<EntityValue>)> {
            if matches!(side, LogicalExpression::List(items) if items.is_empty()) {
                return Some((true, None));
            }
            let kind = kind?;
            match kind.logical_type() {
                LogicalType::List(_) | LogicalType::Tuple(_) => Some((true, Some(kind.item()?))),
                _ => Some((false, Some(kind))),
            }
        };
        let (left_list, left_item) = side(left, left_kind)?;
        let (right_list, right_item) = side(right, right_kind)?;
        let item = match (left_item, right_item) {
            (Some(left), Some(right)) if left == right => left,
            (Some(item), None) | (None, Some(item)) => item,
            _ => return None,
        };
        (left_list || right_list).then(|| item.list())
    }

    /// Plans a LIMIT operator.
    ///
    /// A literal LIMIT over an ORDER BY runs as one top-k. The vector or text
    /// index rewrite ([`Self::try_topk_rewrite`]) comes first, as it skips the
    /// input scan; it stays off under PROFILE, which it would leave without an
    /// entry for each logical operator. Otherwise [`Self::plan_sort`] plans
    /// the sort as a top-k of the limit, for any input it can sort; PROFILE
    /// shows it on the LIMIT's line, naming the ORDER BY it took in.
    pub(super) fn plan_limit(&self, limit: &LimitOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        if let LogicalOperator::Sort(sort) = limit.input.as_ref() {
            if !self.profiling.get()
                && let Some(result) = self.try_topk_rewrite(sort, &limit.count)?
            {
                return Ok(result);
            }
            if let crate::query::plan::CountExpr::Literal(k) = limit.count
                && takes_top_k(k)
            {
                let planned = self.plan_sort(sort, Some(k))?;
                if self.profiling.get() {
                    self.profile_entries.borrow_mut().push(
                        crate::query::profile::ProfileEntry::absorbed(
                            "Sort",
                            limit.input.display_label(),
                        ),
                    );
                }
                return Ok(planned);
            }
        }

        let count = limit.count.value();
        let (input_op, columns) =
            self.below_limit(limit, count, || self.plan_operator(&limit.input))?;
        Ok(limit_over(limit, count, input_op, columns))
    }

    /// `plan_input`, the planning of `limit`'s input, with the limit's `count` as a hint to
    /// the range scan its input filter becomes: the filter takes the hint (`plan_filter`), so no
    /// scan further down sees it.
    ///
    /// Phase 4e LIMIT pushdown: when this LIMIT sits directly above a
    /// Filter, push the count as a hint into leaf scan operators
    /// (currently `RangeScanOperator`). The outer `LimitOperator`
    /// wrapper still enforces correctness; the hint is purely an
    /// optimization that bounds the inner materialization step.
    ///
    /// Only fires when the input is `Filter` directly: any
    /// intermediate operator (Sort, Skip, Project, Distinct) needs
    /// full materialization and would produce wrong results if its
    /// child were truncated. Save-and-restore via `Cell::replace` so
    /// nested LIMITs don't leak hints across scopes.
    pub(super) fn below_limit<T>(
        &self,
        limit: &LimitOp,
        count: usize,
        plan_input: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let saved_hint = matches!(limit.input.as_ref(), LogicalOperator::Filter(_))
            .then(|| self.limit_hint.replace(Some(count)));
        let planned = plan_input();
        if let Some(previous) = saved_hint {
            self.limit_hint.set(previous);
        }
        planned
    }

    /// Plans a SKIP operator.
    pub(super) fn plan_skip(&self, skip: &SkipOp) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (input_op, columns) = self.plan_operator(&skip.input)?;
        Ok(crate::query::planner::common::build_skip(
            input_op,
            columns,
            skip.count.value(),
        ))
    }

    /// Plans a SORT (ORDER BY) operator.
    ///
    /// When Sort wraps a Return (e.g. `RETURN p.name ORDER BY p.age`), ORDER BY
    /// may reference entity variables that Return has already projected away. In
    /// that case we inject a property projection BEFORE the Return so the sort
    /// key is available in the output columns.
    ///
    /// With `top_k`, the sort keeps only its first `top_k` rows, as one
    /// top-k (a LIMIT above it, see [`Self::plan_limit`]).
    pub(super) fn plan_sort(
        &self,
        sort: &SortOp,
        top_k: Option<usize>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let (input_op, input_columns) = self.plan_input(sort_input(sort))?;
        self.sort_over(sort, top_k, input_op, input_columns)
    }

    /// Whether `items` give a node or an edge the new name `name` (`b AS a` or
    /// `coalesce(b, null) AS a` for `a`).
    fn gives_element_anew(&self, items: &[ReturnItem], name: &str) -> bool {
        items.iter().any(|item| {
            item.alias.as_deref() == Some(name)
                && !matches!(&item.expression, LogicalExpression::Variable(v) if v == name)
                && matches!(
                    self.held_entity(&item.expression),
                    Some(EntityValue::Node | EntityValue::Edge)
                )
        })
    }

    /// The operators of `sort` over `inner_op`, which is [`sort_input`]'s plan: the RETURN's
    /// input when it sorts a RETURN, the sort's input otherwise.
    ///
    /// A RETURN's nodes and edges are sorted as ids and references, and their records are made
    /// of the sorted rows: a sort of the records would compare maps, and give a column one type.
    ///
    /// A key of a `RETURN DISTINCT` that is computed beside its items is a column of its DISTINCT,
    /// so a result comes once for each value of the key. Where that can be more than one, a second
    /// DISTINCT over the sorted rows keeps the first of each.
    pub(super) fn sort_over(
        &self,
        sort: &SortOp,
        top_k: Option<usize>,
        inner_op: Box<dyn Operator>,
        inner_columns: Vec<String>,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        // Check if we need pre-Return property/entity projections. This is
        // necessary when ORDER BY references a variable (e.g. p.age, labels(n))
        // that is not included in the RETURN clause.
        let needs_pre_return = sort_needs_augmenting_projection(sort);
        // The plain keys `a.p` that read a column `a` alone, not the variable of that name. Asked
        // before the Return is planned: its columns take the names of its input's.
        let of_a_column: Vec<(&str, &str)> = match sort.input.as_ref() {
            LogicalOperator::Return(ret) => sort
                .keys
                .iter()
                .filter_map(|key| match &key.expression {
                    LogicalExpression::Property { variable, property }
                        if self.a_column_has(&ret.items, variable, property) =>
                    {
                        Some((variable.as_str(), property.as_str()))
                    }
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        };
        // Whether a plain key `a.p` reads a column `a` first, and then the variable that it hides:
        // where the column may have no `p`, all its keys tie and the variable sorts the rows. After
        // DISTINCT a key that repeats an item is that item. A column of texts or of numbers alone
        // has no `p` in any row, and the second key costs a copy of every row.
        let by_column_first = |key: &LogicalExpression| match (key, sort.input.as_ref()) {
            (LogicalExpression::Property { variable, property }, LogicalOperator::Return(ret)) => {
                inner_columns.contains(variable)
                    && gives_anew(&ret.items, variable)
                    && !of_a_column.contains(&(variable.as_str(), property.as_str()))
                    && !(ret.distinct && repeats_an_item(key, &ret.items))
                    && (sort.input.has_mutations()
                        || !self.holds_plain_values(&ret.items, variable))
            }
            _ => false,
        };
        let by_column_first: Vec<bool> = (sort.keys.iter())
            .map(|key| by_column_first(&key.expression))
            .collect();

        if let LogicalOperator::Return(ret) = sort.input.as_ref()
            && top_k.is_some()
            && of_a_column.is_empty()
            && !by_column_first.contains(&true)
            && self.returns_what_the_sort_keeps(sort, ret, &inner_columns)
        {
            let of_the_input = SortOp {
                keys: sort.keys.clone(),
                input: Box::new(LogicalOperator::Empty),
                passes_on: false,
            };
            let (sorted, columns) =
                self.sort_over(&of_the_input, top_k, inner_op, inner_columns)?;
            // A query around it reads the nodes and edges themselves.
            let mut records = sort.passes_on.then(Vec::new);
            return self.plan_return_over(ret, sorted, columns, records.as_mut());
        }

        // Number of extra sort-key columns appended after Return items
        let mut sort_extra_count: usize = 0;
        let mut repeats_results = false;
        // What makes the RETURN's records after the sort, unless a key reads
        // a name that only the record has.
        let mut records = match sort.input.as_ref() {
            LogicalOperator::Return(ret) if sort.passes_on || !reads_a_record(&sort.keys, ret) => {
                Some(Vec::new())
            }
            _ => None,
        };

        let (input_op, mut input_columns) = if needs_pre_return {
            // The Return's input is planned; build a combined projection that
            // outputs both RETURN items and ORDER BY sort-key properties.
            let LogicalOperator::Return(ret) = sort.input.as_ref() else {
                unreachable!()
            };
            let inner_vars: HashMap<String, usize> = inner_columns
                .iter()
                .enumerate()
                .map(|(i, n)| (n.clone(), i))
                .collect();

            // Build augmented Return items: original items plus ORDER BY
            // expressions that reference variables available in the Match but
            // not in the Return. This includes both property accesses and
            // complex expressions (labels(n)[0], type(r), etc.). `RETURN *`
            // is expanded first: `*` is only expanded when it is the sole item.
            let return_items =
                expand_return_star(&ret.items, &inner_columns, &self.written_names.borrow())
                    .unwrap_or_else(|| ret.items.clone());
            // A result has one value of what is computed from a node or an edge it returns, and of
            // no other variable: DISTINCT takes 1 and 1.0 as one, and `toString` does not.
            let fixed = |name: &str| {
                returns(&return_items, name)
                    && matches!(
                        self.column_entity(name),
                        Some(EntityValue::Node | EntityValue::Edge)
                    )
            };
            let mut augmented_items = return_items.clone();
            let mut extra_columns = Vec::new();
            let mut seen: GrafeoSet<String> = GrafeoSet::default();
            for key in &sort.keys {
                match &key.expression {
                    LogicalExpression::Variable(variable) => {
                        // ORDER BY referencing a WITH-clause alias that the
                        // outer RETURN drops: e.g. `WITH x AS s ... RETURN x
                        // ORDER BY s`. The Variable is in inner_vars (Return's
                        // input columns) but not in ret.items, so without a
                        // passthrough Sort sees a missing column at runtime.
                        if !inner_vars.contains_key(variable) {
                            continue;
                        }
                        if gives(&return_items, variable) {
                            continue;
                        }
                        if seen.insert(variable.clone()) {
                            repeats_results |= !returns(&return_items, variable);
                            augmented_items.push(ReturnItem {
                                expression: key.expression.clone(),
                                alias: Some(variable.clone()),
                            });
                            extra_columns.push(variable.clone());
                        }
                    }
                    LogicalExpression::Property { variable, property } => {
                        // A column of that name with the property is read after the Return,
                        // not the variable it hides (`RETURN b AS a ORDER BY a.name`).
                        if !inner_vars.contains_key(variable)
                            || of_a_column.contains(&(variable.as_str(), property.as_str()))
                        {
                            continue;
                        }
                        // Skip if the Return already materializes this exact
                        // property access (possibly under an alias). E.g.
                        // RETURN caller.name AS caller ORDER BY caller.name
                        // already has caller.name in the Return items.
                        let already_in_return = return_items.iter().any(|item| {
                            matches!(
                                &item.expression,
                                LogicalExpression::Property {
                                    variable: v,
                                    property: p,
                                } if v == variable && p == property
                            )
                        });
                        if already_in_return {
                            continue;
                        }
                        let col_name = resolved_column_name(&key.expression);
                        if seen.insert(col_name.clone()) {
                            repeats_results |= !fixed(variable);
                            augmented_items.push(ReturnItem {
                                expression: key.expression.clone(),
                                alias: Some(col_name.clone()),
                            });
                            extra_columns.push(col_name);
                        }
                    }
                    expr => {
                        // A key that reads a column the Return makes is computed
                        // after it, and the variables it reads beside that column
                        // are carried there (`RETURN 1 AS k ORDER BY x + k`).
                        // A subquery's pattern reads a node or edge under a
                        // new name, and its expressions any column.
                        let mut read = Vec::new();
                        collect_vars(expr, &mut read);
                        let names = subquery_reads(expr).unwrap_or_default();
                        let outside = names_in_subqueries(expr, &unbound_reads).unwrap_or_default();
                        if read
                            .iter()
                            .chain(&outside)
                            .any(|name| gives_anew(&return_items, name))
                            || names
                                .iter()
                                .any(|name| self.gives_element_anew(&return_items, name))
                        {
                            read.extend(names);
                            grafeo_common::utils::sorting::sort_rarely_by(&mut read, Ord::cmp);
                            for name in read {
                                if inner_vars.contains_key(&name)
                                    && !gives(&return_items, &name)
                                    && seen.insert(name.clone())
                                {
                                    repeats_results |= !returns(&return_items, &name);
                                    augmented_items.push(ReturnItem {
                                        expression: LogicalExpression::Variable(name.clone()),
                                        alias: Some(name.clone()),
                                    });
                                    extra_columns.push(name);
                                }
                            }
                            continue;
                        }
                        let col_name = resolved_column_name(expr);
                        if seen.insert(col_name.clone()) {
                            repeats_results |= varies_beside(expr, &return_items, |name| {
                                !inner_vars.contains_key(name) || fixed(name)
                            });
                            augmented_items.push(ReturnItem {
                                expression: expr.clone(),
                                alias: Some(col_name.clone()),
                            });
                            extra_columns.push(col_name);
                        }
                    }
                }
            }

            let augmented_ret = crate::query::plan::ReturnOp {
                items: augmented_items,
                distinct: ret.distinct,
                input: ret.input.clone(),
            };

            // Plan the augmented Return with the original inner operator.
            // Route through `maybe_profile` so that under PROFILE, this fused
            // physical op contributes a ProfileEntry attributed to the
            // logical `Return` node. `build_profile_tree` walks the logical
            // tree and otherwise panics with a count mismatch at the
            // ancestor (typically Limit) once entries run out.
            let (op, columns) = self.maybe_profile(
                self.plan_return_over(&augmented_ret, inner_op, inner_columns, records.as_mut()),
                sort.input.as_ref(),
            )?;
            sort_extra_count = extra_columns.len();
            repeats_results &= ret.distinct;
            (op, columns)
        } else {
            let (op, columns) = match sort.input.as_ref() {
                LogicalOperator::Return(ret) => self.maybe_profile(
                    self.plan_return_over(ret, inner_op, inner_columns, records.as_mut()),
                    sort.input.as_ref(),
                )?,
                _ => (inner_op, inner_columns),
            };
            // Sort keys that read the graph after a write (`... SET h.c = i
            // WITH h ORDER BY h.c`) read what the whole write left (see
            // `after_write`); the augmented RETURN above reads its input
            // whole itself.
            if super::after_write::sort_reads(sort) {
                (
                    super::mutation::read_first_after_a_write(op, &sort.input),
                    columns,
                )
            } else {
                (op, columns)
            }
        };

        // The subqueries of a key that is computed here run per row first (see
        // `subquery.rs`); the key reads their columns.
        let writes = sort.input.has_mutations();
        let mut steps = Steps::over(input_op);
        let mut lifted_keys = Vec::with_capacity(sort.keys.len());
        for key in &sort.keys {
            if input_columns.contains(&resolved_column_name(&key.expression)) {
                lifted_keys.push(None);
                continue;
            }
            let by_reference = match sort.input.as_ref() {
                LogicalOperator::Return(ret)
                    if sort.passes_on && reads_a_record(std::slice::from_ref(key), ret) =>
                {
                    let names: Vec<&str> = ret
                        .items
                        .iter()
                        .filter_map(|item| item.alias.as_deref())
                        .collect();
                    Some(read_by_reference(key.expression.clone(), &names))
                }
                _ => None,
            };
            let expression = by_reference.as_ref().unwrap_or(&key.expression);
            if !self.has_subquery_to_lift(expression, Some(&input_columns), writes) {
                lifted_keys.push(by_reference);
                continue;
            }
            let width = input_columns.len();
            let lifted =
                self.lift_subqueries(expression, &mut steps, &mut input_columns, writes)?;
            sort_extra_count += input_columns.len() - width;
            lifted_keys.push(Some(lifted));
        }
        let mut input_op = steps.into_operator();

        // Build variable to column index mapping
        let mut variable_columns: HashMap<String, usize> = input_columns
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i))
            .collect();

        // A key `a.p` of a column `a` is that column's property and not the item `a.p AS x`,
        // except after DISTINCT.
        let distinct = matches!(sort.input.as_ref(), LogicalOperator::Return(ret) if ret.distinct);
        register_return_properties(
            sort.input.as_ref(),
            &mut variable_columns,
            |item, variable, property| {
                item.alias.is_some() && !distinct && of_a_column.contains(&(variable, property))
            },
        );

        // Collect extra projections in a single ordered list so that column
        // index assignment matches the order they are added to the ProjectOperator.
        enum SortExtraProjection {
            Property {
                variable: String,
                property: String,
                col_name: String,
            },
            Expression {
                filter_expr: FilterExpression,
                col_name: String,
            },
        }
        let mut extra_projections: Vec<SortExtraProjection> = Vec::new();
        let mut next_col_idx = input_columns.len();

        for ((key, lifted), &by_column_first) in
            sort.keys.iter().zip(&lifted_keys).zip(&by_column_first)
        {
            if by_column_first {
                let col_name = column_key_name(&key.expression);
                if !variable_columns.contains_key(&col_name) {
                    extra_projections.push(SortExtraProjection::Expression {
                        filter_expr: self.convert_expression(&key.expression)?,
                        col_name: col_name.clone(),
                    });
                    variable_columns.insert(col_name, next_col_idx);
                    next_col_idx += 1;
                }
            }
            match &key.expression {
                LogicalExpression::Property { variable, property } if lifted.is_none() => {
                    let col_name = resolved_column_name(&key.expression);
                    if !variable_columns.contains_key(&col_name) {
                        extra_projections.push(SortExtraProjection::Property {
                            variable: variable.clone(),
                            property: property.clone(),
                            col_name: col_name.clone(),
                        });
                        variable_columns.insert(col_name, next_col_idx);
                        next_col_idx += 1;
                    }
                }
                LogicalExpression::Variable(_) => {
                    // Already in variable_columns
                }
                _ => {
                    // Complex expression (Labels, Type, FunctionCall, IndexAccess, etc.)
                    // If this is a vector/text score function and the scan already projected
                    // a score column, register a direct alias so resolve_sort_expression
                    // picks it up without injecting a new projection.
                    let col_name = resolved_column_name(&key.expression);
                    if let Some(score_col) =
                        self.find_projected_score(&key.expression, &input_columns)
                    {
                        if !variable_columns.contains_key(&col_name)
                            && let Some(&existing_idx) = variable_columns.get(&score_col)
                        {
                            variable_columns.insert(col_name, existing_idx);
                        }
                    } else if let Some(LogicalExpression::Variable(column)) = lifted {
                        // A subquery alone: its column is the key.
                        if let Some(&index) = variable_columns.get(column) {
                            variable_columns.insert(col_name, index);
                        }
                    } else if !variable_columns.contains_key(&col_name) {
                        let filter_expr =
                            self.convert_expression(lifted.as_ref().unwrap_or(&key.expression))?;
                        extra_projections.push(SortExtraProjection::Expression {
                            filter_expr,
                            col_name: col_name.clone(),
                        });
                        variable_columns.insert(col_name, next_col_idx);
                        next_col_idx += 1;
                    }
                }
            }
        }

        let extra_projection_count = extra_projections.len();

        // Track output columns
        let mut output_columns = input_columns.clone();

        // If we have extra projections, add a projection to materialize them
        if !extra_projections.is_empty() {
            let mut projections = Vec::new();
            let mut output_types = Vec::new();

            // Pass through existing columns with correct types. Using Any
            // (Generic vectors) preserves all value kinds: strings, maps,
            // node IDs, edge IDs. PropertyAccess handles Generic vectors
            // via get_node_id()/get_edge_id() fallback paths.
            let pass_through_types = self.derive_schema_from_columns(&input_columns);
            for (i, _) in input_columns.iter().enumerate() {
                projections.push(ProjectExpr::Column(i));
                output_types.push(pass_through_types[i].clone());
            }

            // Add extra projections in the same order as index assignment
            for proj in &extra_projections {
                match proj {
                    SortExtraProjection::Property {
                        variable,
                        property,
                        col_name,
                    } => {
                        let source_col = *variable_columns.get(variable).ok_or_else(|| {
                            Error::Internal(format!(
                                "Variable '{variable}' not found for ORDER BY {variable}.{property}"
                            ))
                        })?;
                        projections.push(ProjectExpr::PropertyAccess {
                            column: source_col,
                            property: property.clone(),
                        });
                        output_types.push(LogicalType::Any);
                        output_columns.push(col_name.clone());
                    }
                    SortExtraProjection::Expression {
                        filter_expr,
                        col_name,
                    } => {
                        projections.push(ProjectExpr::Expression {
                            expr: filter_expr.clone(),
                            variable_columns: variable_columns.clone(),
                        });
                        output_types.push(LogicalType::Any);
                        output_columns.push(col_name.clone());
                    }
                }
            }

            input_op = Box::new(
                ProjectOperator::with_store(
                    input_op,
                    projections,
                    output_types,
                    Arc::clone(&self.store) as Arc<dyn GraphStore>,
                    self.read_view(),
                )
                .with_session_context(self.session_context.clone()),
            );
        }

        // Convert logical sort keys to physical sort keys
        let mut physical_keys = Vec::with_capacity(sort.keys.len());
        for (key, &by_column_first) in sort.keys.iter().zip(&by_column_first) {
            let of_the_column = by_column_first
                .then(|| variable_columns.get(&column_key_name(&key.expression)))
                .flatten()
                .copied();
            let col_idx =
                self.resolve_sort_expression_with_properties(&key.expression, &variable_columns)?;
            for column in of_the_column.into_iter().chain([col_idx]) {
                physical_keys.push(PhysicalSortKey {
                    column,
                    direction: match key.order {
                        SortOrder::Ascending => SortDirection::Ascending,
                        SortOrder::Descending => SortDirection::Descending,
                    },
                    null_order: common::physical_null_order(key),
                });
            }
        }

        // The sort drops the columns added for ORDER BY, which come last: the
        // pre-Return projections (sort_extra_count) and every projection added
        // after it (properties of a RETURN alias such as `e.w` in
        // `RETURN r AS e ORDER BY e.w`, and complex expressions like
        // labels(n)[0] or type(r)). It keeps the other columns' types: a
        // projection here would make them `Any`, and an edge ID in an `Any`
        // column reads its properties from the node with that ID.
        let total_extra = sort_extra_count + extra_projection_count;
        let keep_count = (total_extra > 0).then(|| output_columns.len() - total_extra);
        if let Some(keep_count) = keep_count {
            output_columns.truncate(keep_count);
        }
        let temporal = self.session_context.temporal_comparison;
        // The first `k` rows can be fewer results, so the limit comes after the second DISTINCT.
        let (top_k, limit) = if repeats_results {
            (None, top_k)
        } else {
            (top_k, None)
        };
        let operator: Box<dyn Operator> = match top_k {
            Some(k) => {
                let mut top = grafeo_core::execution::operators::TopKOperator::new(
                    input_op,
                    physical_keys,
                    k,
                )
                .with_temporal(temporal);
                if let Some(keep_count) = keep_count {
                    top = top.with_output_width(keep_count);
                }
                Box::new(top)
            }
            None => {
                let mut sort = SortOperator::new(input_op, physical_keys).with_temporal(temporal);
                if let Some(keep_count) = keep_count {
                    sort = sort.with_output_width(keep_count);
                }
                Box::new(sort)
            }
        };
        let operator = if repeats_results {
            common::build_distinct(
                operator,
                Vec::new(),
                &DistinctColumns::All,
                &BTreeSet::new(),
                temporal,
            )
            .0
        } else {
            operator
        };
        let operator: Box<dyn Operator> = match limit {
            Some(count) => Box::new(LimitOperator::new(operator, count)),
            None => operator,
        };
        let operator = match records {
            // A query around it reads the nodes and edges themselves.
            _ if sort.passes_on => operator,
            Some(records) => self.records_over(operator, &output_columns, records),
            None => operator,
        };
        Ok((operator, output_columns))
    }

    /// Resolves a sort expression to a column index, using projected property columns.
    pub(super) fn resolve_sort_expression_with_properties(
        &self,
        expr: &LogicalExpression,
        variable_columns: &HashMap<String, usize>,
    ) -> Result<usize> {
        crate::query::planner::common::resolve_expression_to_column(
            expr,
            variable_columns,
            " for ORDER BY",
        )
    }

    /// Derives a schema from column names using the planner's type tracking.
    ///
    /// Defaults to `Any` (safe for all value types: scalars, maps, property
    /// projections, etc.). Columns tracked in `edge_columns` get `Edge` for
    /// compact `Vec<EdgeId>` storage while they hold edge IDs, not once a
    /// RETURN has made them records (it marks them scalar): a record in an
    /// `Edge` column would be stored as edge 0. Mutation operators that add
    /// new entity-ID columns (CREATE, MERGE) should append `Node`/`Edge`
    /// explicitly after calling this for pass-through columns.
    pub(super) fn derive_schema_from_columns(&self, columns: &[String]) -> Vec<LogicalType> {
        let edges = self.edge_columns.borrow();
        let scalars = self.scalar_columns.borrow();
        columns
            .iter()
            .map(|name| {
                // A RETURN marks its outputs scalar: an edge it returns is a
                // record from then on, not an edge ID.
                if edges.contains(name) && !scalars.contains(name) {
                    LogicalType::Edge
                } else {
                    LogicalType::Any
                }
            })
            .collect()
    }

    /// Attempts to rewrite Limit-above-Sort on a vector/text scoring function
    /// into a direct index scan that returns results in order.
    ///
    /// Called from `plan_limit` when its input is a `Sort`. The expected plan
    /// shape is `Limit(k) -> Sort(score_fn DESC) -> NodeScan(label)`, optionally
    /// with a `Return(var)` between Sort and NodeScan (`find_node_scan` walks
    /// through it). The sort key must be the score function call directly: an
    /// alias like `... AS rank` followed by `ORDER BY rank` is not currently
    /// resolved, so the rewrite is skipped in that case.
    ///
    /// Caveats:
    ///
    /// - **Physical-only**. The logical plan tree is unchanged, so EXPLAIN still
    ///   prints `Limit/Sort/Return/NodeScan`. PROFILE walks the logical tree and
    ///   would mismatch the (smaller) physical entry count; the caller in
    ///   `plan_limit` skips this rewrite when `self.profiling` is set.
    /// - **Bare scan only**. The rewrite produces a physical operator whose
    ///   columns are `[NodeId, score]`. If the original tree had a `Return` or
    ///   `Project` between Sort and NodeScan (which GQL emits for any RETURN
    ///   clause), substituting the rewrite drops that projection: output rows
    ///   would contain raw `Int64` NodeIds instead of resolved nodes / mapped
    ///   columns. To stay correct we therefore require `sort.input` to be a bare
    ///   NodeScan with no wrapping. In practice that means the rewrite never
    ///   fires from GQL today; it remains in place for future planner shapes
    ///   (e.g. an internal rewrite that hoists the projection above Limit).
    ///
    /// Both caveats disappear if the rewrite is lifted into the logical
    /// optimization phase so the two trees stay in sync.
    fn try_topk_rewrite(
        &self,
        sort: &SortOp,
        count: &crate::query::plan::CountExpr,
    ) -> Result<Option<(Box<dyn Operator>, Vec<String>)>> {
        if sort.keys.len() != 1 {
            return Ok(None);
        }
        let sort_key = &sort.keys[0];

        // All remaining work is index-specific; skip when no index feature is compiled in.
        #[cfg(any(feature = "vector-index", feature = "text-index"))]
        {
            let crate::query::plan::CountExpr::Literal(k) = count else {
                return Ok(None);
            };
            let k = *k;

            // Bare-scan-only guard (see docstring): refuse to fire when there
            // is any wrapping between Sort and NodeScan, since the rewrite
            // would silently drop it.
            let LogicalOperator::NodeScan(scan) = sort.input.as_ref() else {
                return Ok(None);
            };
            let scan_var = scan.variable.clone();
            let Some(ref label) = scan.label else {
                return Ok(None);
            };

            match &sort_key.expression {
                #[cfg(feature = "vector-index")]
                LogicalExpression::FunctionCall {
                    callee:
                        Callee::Builtin(
                            function @ (BuiltinFunction::CosineSimilarity
                            | BuiltinFunction::EuclideanDistance
                            | BuiltinFunction::DotProduct
                            | BuiltinFunction::ManhattanDistance),
                        ),
                    args,
                    ..
                } => self.try_vector_topk(*function, args, k, &scan_var, label, sort_key),
                #[cfg(feature = "text-index")]
                LogicalExpression::FunctionCall {
                    callee: Callee::Builtin(BuiltinFunction::TextScore),
                    args,
                    ..
                } => self.try_text_topk(args, k, &scan_var, label, sort_key),
                _ => Ok(None),
            }
        }

        #[cfg(not(any(feature = "vector-index", feature = "text-index")))]
        {
            let _ = (sort_key, count);
            Ok(None)
        }
    }

    #[cfg(feature = "vector-index")]
    fn try_vector_topk(
        &self,
        function: BuiltinFunction,
        args: &[LogicalExpression],
        k: usize,
        scan_var: &str,
        label: &str,
        sort_key: &crate::query::plan::SortKey,
    ) -> Result<Option<(Box<dyn Operator>, Vec<String>)>> {
        if args.len() != 2 {
            return Ok(None);
        }

        // Determine metric and expected sort direction
        let (metric, is_similarity) = match function {
            BuiltinFunction::CosineSimilarity => (super::VectorMetric::Cosine, true),
            BuiltinFunction::DotProduct => (super::VectorMetric::DotProduct, true),
            BuiltinFunction::EuclideanDistance => (super::VectorMetric::Euclidean, false),
            BuiltinFunction::ManhattanDistance => (super::VectorMetric::Manhattan, false),
            _ => return Ok(None),
        };

        // Similarity needs DESC, distance needs ASC
        let expected_order = if is_similarity {
            SortOrder::Descending
        } else {
            SortOrder::Ascending
        };
        if sort_key.order != expected_order {
            return Ok(None); // Wrong direction: can't use index
        }

        // Extract property and query vector
        let (property, query_vector) =
            if let LogicalExpression::Property { variable, property } = &args[0] {
                if variable != scan_var {
                    return Ok(None);
                }
                (property.clone(), args[1].clone())
            } else if let LogicalExpression::Property { variable, property } = &args[1] {
                if variable != scan_var {
                    return Ok(None);
                }
                (property.clone(), args[0].clone())
            } else {
                return Ok(None);
            };

        // Check for vector index
        if !self.store.has_vector_index(label, &property) {
            return Ok(None);
        }

        // Top-K rewrite needs a resolvable query vector. Fall through
        // otherwise so the standard Sort + Filter path evaluates per-row.
        if self.resolve_vector_literal(&query_vector).is_err() {
            return Ok(None);
        }

        let vector_scan = super::VectorScanOp {
            variable: scan_var.to_string(),
            index_name: Some(format!("{}:{}", label, property)),
            property,
            label: Some(label.to_string()),
            query_vector,
            k: Some(k),
            metric: Some(metric),
            min_similarity: None,
            max_distance: None,
            input: None,
        };

        self.plan_operator(&LogicalOperator::VectorScan(vector_scan))
            .map(Some)
    }

    #[cfg(feature = "text-index")]
    fn try_text_topk(
        &self,
        args: &[LogicalExpression],
        k: usize,
        scan_var: &str,
        label: &str,
        sort_key: &crate::query::plan::SortKey,
    ) -> Result<Option<(Box<dyn Operator>, Vec<String>)>> {
        if args.len() != 2 {
            return Ok(None);
        }

        // text_score needs DESC order
        if sort_key.order != SortOrder::Descending {
            return Ok(None);
        }

        // First arg must be property access on the scan variable
        let LogicalExpression::Property { variable, property } = &args[0] else {
            return Ok(None);
        };
        if variable != scan_var {
            return Ok(None);
        }

        // Check for text index (required)
        if !self.store.has_text_index(label, property) {
            return Ok(None); // Silently skip: error will come from text pushdown if used
        }

        let text_scan = super::TextScanOp {
            variable: scan_var.to_string(),
            property: property.clone(),
            label: label.to_string(),
            query: args[1].clone(),
            k: Some(k),
            threshold: None,
            score_column: Some(text_score_column_name(scan_var, property, &args[1])),
        };

        self.plan_operator(&LogicalOperator::TextScan(text_scan))
            .map(Some)
    }

    /// Checks if a logical expression matches a projected score column.
    ///
    /// When `TextScan` already computed a BM25 score and projected it as
    /// `_tscore_{var}`, a `text_score` call with the same arguments can
    /// reference the projected column instead of recomputing the score.
    ///
    /// A vector function never reuses the `VectorScan`'s column: it holds the
    /// index's distance (for cosine `1 - similarity`, for a dot product its
    /// negation), not the function's value, so `RETURN` and `ORDER BY` of
    /// `cosine_similarity(...)` evaluate the function per row, as without an
    /// index, and give the same values and order on every path.
    ///
    /// Returns the column name to reference, or `None` if no reuse is possible.
    pub(super) fn find_projected_score(
        &self,
        expr: &LogicalExpression,
        columns: &[String],
    ) -> Option<String> {
        #[cfg(not(feature = "text-index"))]
        {
            let _ = (expr, columns);
            None
        }

        #[cfg(feature = "text-index")]
        {
            let LogicalExpression::FunctionCall {
                callee: Callee::Builtin(BuiltinFunction::TextScore),
                args,
                ..
            } = expr
            else {
                return None;
            };
            let ([LogicalExpression::Property { variable, property }, query]
            | [query, LogicalExpression::Property { variable, property }]) = args.as_slice()
            else {
                return None;
            };
            let score_col = text_score_column_name(variable, property, query);
            columns.contains(&score_col).then_some(score_col)
        }
    }
}

/// Whether `column` holds what `length(p)`, `nodes(p)` or `edges(p)` reads of a path that
/// `given` names. Not inlined: a chain of clauses checks every column against each clause,
/// and few start with `_path_`.
#[inline(never)]
fn is_read_of_a_path(column: &str, given: &[String]) -> bool {
    ["_path_length_", "_path_nodes_", "_path_edges_"]
        .iter()
        .filter_map(|prefix| column.strip_prefix(prefix))
        .any(|path| given.iter().any(|name| name == path))
}

/// The items of `RETURN *`: every input column the query names, of whose
/// words `written` has the ones that start with `_` (see [`is_in_star`]).
/// `None` for any other RETURN: `*` is expanded only when it is the only item.
fn expand_return_star(
    items: &[ReturnItem],
    input_columns: &[String],
    written: &BTreeSet<String>,
) -> Option<Vec<ReturnItem>> {
    let [item] = items else {
        return None;
    };
    if !item.expression.is_star() {
        return None;
    }
    Some(
        star_columns(input_columns, written)
            .map(|(expression, alias)| ReturnItem { expression, alias })
            .collect(),
    )
}

/// What a `*` over `columns` gives: each column [`is_in_star`] takes, with an
/// alias where its name is not the one it shows (see [`shown_name`]).
fn star_columns(
    columns: &[String],
    written: &BTreeSet<String>,
) -> impl Iterator<Item = (LogicalExpression, Option<String>)> {
    columns.iter().filter_map(|column| {
        let name = shown_name(column, columns).filter(|name| is_in_star(name, written))?;
        let alias = (name != column).then(|| name.to_string());
        Some((LogicalExpression::Variable(column.clone()), alias))
    })
}

/// Registers the resolver's name of `v.p` (see `resolved_column_name`) for the `v.p`
/// items of a `Return`, so ORDER BY keys, and the groups and aggregates over the `COLUMNS` of
/// SQL/PGQ, find the column the Return already produced (named `v.p` or its alias). Not for an
/// item whose `v` is `another` value above the Return (`RETURN a.p AS x, b AS a ORDER BY a.p`).
pub(super) fn register_return_properties(
    input: &LogicalOperator,
    variable_columns: &mut HashMap<String, usize>,
    another: impl Fn(&ReturnItem, &str, &str) -> bool,
) {
    let LogicalOperator::Return(ret) = input else {
        return;
    };
    for item in &ret.items {
        if let LogicalExpression::Property { variable, property } = &item.expression
            && !another(item, variable, property)
        {
            let sort_col_name = resolved_column_name(&item.expression);
            if variable_columns.contains_key(&sort_col_name) {
                continue;
            }
            let output_name = output_column_name(item.alias.as_deref(), &item.expression);
            if let Some(&col_idx) = variable_columns.get(&output_name) {
                variable_columns.insert(sort_col_name, col_idx);
            }
        }
    }
}

/// Stand-in reported by [`collect_vars`] for a subquery: never the name of a
/// RETURN item, so sorting by a subquery always takes the augmenting projection.
const OPAQUE_SUBQUERY_VARIABLE: &str = "\0subquery";

/// Collects variable references from an expression tree.
///
/// Walks `expr` and pushes every referenced variable name into `out`. Used by
/// `sort_needs_augmenting_projection` and `plan_sort`'s pre-return projection
/// logic to determine whether ORDER BY references variables that the RETURN
/// clause has dropped.
pub(super) fn collect_vars(expr: &LogicalExpression, out: &mut Vec<String>) {
    match expr {
        LogicalExpression::Variable(v)
        | LogicalExpression::Property { variable: v, .. }
        | LogicalExpression::Labels(v)
        | LogicalExpression::Type(v)
        | LogicalExpression::Id(v) => out.push(v.clone()),
        LogicalExpression::FunctionCall { args, .. }
        | LogicalExpression::SparqlCall { args, .. } => {
            for a in args {
                collect_vars(a, out);
            }
        }
        LogicalExpression::IndexAccess { base, index } => {
            collect_vars(base, out);
            collect_vars(index, out);
        }
        LogicalExpression::MapAccess { base, .. } => collect_vars(base, out),
        LogicalExpression::SliceAccess { base, start, end } => {
            collect_vars(base, out);
            for bound in [start, end].into_iter().flatten() {
                collect_vars(bound, out);
            }
        }
        LogicalExpression::List(items) => {
            for item in items {
                collect_vars(item, out);
            }
        }
        LogicalExpression::Map(entries) => {
            for (_, value) in entries {
                collect_vars(value, out);
            }
        }
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => {
            collect_vars(list_expr, out);
            let mut inner = Vec::new();
            if let Some(filter) = filter_expr {
                collect_vars(filter, &mut inner);
            }
            collect_vars(map_expr, &mut inner);
            // The iteration variable is bound locally, never a RETURN column.
            out.extend(inner.into_iter().filter(|v| v != variable));
        }
        LogicalExpression::ListPredicate {
            variable,
            list_expr,
            predicate,
            ..
        } => {
            collect_vars(list_expr, out);
            let mut inner = Vec::new();
            collect_vars(predicate, &mut inner);
            out.extend(inner.into_iter().filter(|v| v != variable));
        }
        LogicalExpression::Binary { left, right, .. } => {
            collect_vars(left, out);
            collect_vars(right, out);
        }
        LogicalExpression::Unary { operand, .. } => collect_vars(operand, out),
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            if let Some(o) = operand {
                collect_vars(o, out);
            }
            for (when, then) in when_clauses {
                collect_vars(when, out);
                collect_vars(then, out);
            }
            if let Some(e) = else_clause {
                collect_vars(e, out);
            }
        }
        LogicalExpression::MapProjection { base, entries } => {
            out.push(base.clone());
            for entry in entries {
                if let crate::query::plan::MapProjectionEntry::LiteralEntry(_, value) = entry {
                    collect_vars(value, out);
                }
            }
        }
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => {
            collect_vars(initial, out);
            collect_vars(list, out);
            let mut inner = Vec::new();
            collect_vars(expression, &mut inner);
            out.extend(
                inner
                    .into_iter()
                    .filter(|v| v != accumulator && v != variable),
            );
        }
        // A subquery can reference outer variables anywhere in its plan (in
        // predicates too, not only as scan variables), so treat it as opaque:
        // report a name no RETURN item can have, which always takes the
        // augmenting projection. That costs one hidden column at most.
        LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::PatternComprehension { .. } => {
            out.push(OPAQUE_SUBQUERY_VARIABLE.to_string());
        }
        LogicalExpression::Literal(_) | LogicalExpression::Parameter(_) => {}
    }
}

/// Whether a LIMIT of `count` over an ORDER BY runs as one top-k; `LIMIT 0` keeps the sort and
/// an empty limit.
pub(super) fn takes_top_k(count: usize) -> bool {
    count > 0
}

/// The operators of `limit`, cutting its input at `count` rows, over `input_op`, its input's
/// plan.
///
/// After a write the LIMIT cuts the rows, not the write: the whole input is read first, so the
/// rows after the limit are written too (see `after_write`). A LIMIT over any write reads its
/// input to the end, also a `LIMIT 0` (GQL's `FINISH`), which would otherwise read none of it.
pub(super) fn limit_over(
    limit: &LimitOp,
    count: usize,
    input_op: Box<dyn Operator>,
    columns: Vec<String>,
) -> (Box<dyn Operator>, Vec<String>) {
    let input_op = super::mutation::read_first_after_a_write(input_op, &limit.input);
    if limit.input.has_mutations() {
        let operator = LimitOperator::new(input_op, count).running_its_input_to_the_end();
        return (Box::new(operator), columns);
    }
    common::build_limit(input_op, columns, count)
}

/// The operator a sort's operators are built over: the RETURN's input when it sorts a RETURN,
/// whose projection the sort plans itself, the sort's input otherwise.
pub(super) fn sort_input(sort: &SortOp) -> &LogicalOperator {
    match sort.input.as_ref() {
        LogicalOperator::Return(ret) => &ret.input,
        input => input,
    }
}

/// The arguments of the string function that `expression` calls.
fn string_call(expression: &LogicalExpression) -> Option<&[LogicalExpression]> {
    match expression {
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(function),
            args,
            ..
        } if function.group() == FunctionGroup::String => Some(args),
        _ => None,
    }
}

/// Whether `projections` give the first columns of their input as they are.
fn passes_through(projections: &[ProjectExpr]) -> bool {
    projections
        .iter()
        .enumerate()
        .all(|(index, projection)| matches!(projection, ProjectExpr::Column(c) if *c == index))
}

/// `key`, a sort key over the columns a RETURN gives, with what only the record of a node or an
/// edge has (`m._id` for `n AS m`) read from the node or edge itself: a body passes that on, and no
/// record. `names` are the columns with an alias. A property of that name that it has comes first,
/// as after the body; a value that is no node or edge has no id, so it stays null.
fn read_by_reference(key: LogicalExpression, names: &[&str]) -> LogicalExpression {
    // The item of a list hides the column of its name in what is read for each item, not in the
    // list itself
    fn beside<'n>(names: &[&'n str], hidden: &[&str]) -> Vec<&'n str> {
        let seen = names.iter().filter(|name| !hidden.contains(name));
        seen.copied().collect()
    }
    let over =
        |child: Box<LogicalExpression>, names: &[&str]| Box::new(read_by_reference(*child, names));
    match key {
        LogicalExpression::Property { variable, property }
            if names.contains(&variable.as_str()) =>
        {
            let id_of = |end| {
                let edge = LogicalExpression::Variable(variable.clone());
                let node = LogicalExpression::builtin(end, vec![edge]);
                LogicalExpression::builtin(BuiltinFunction::Id, vec![node])
            };
            let value = match property.as_str() {
                "_id" => Some(LogicalExpression::Id(variable.clone())),
                "_labels" => Some(LogicalExpression::Labels(variable.clone())),
                "_type" => Some(LogicalExpression::Type(variable.clone())),
                "_source" => Some(id_of(BuiltinFunction::StartNode)),
                "_target" => Some(id_of(BuiltinFunction::EndNode)),
                _ => None,
            };
            let own = LogicalExpression::Property { variable, property };
            match value {
                Some(value) => {
                    LogicalExpression::builtin(BuiltinFunction::Coalesce, vec![own, value])
                }
                None => own,
            }
        }
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => {
            let inner = beside(names, &[&variable]);
            LogicalExpression::ListComprehension {
                list_expr: over(list_expr, names),
                filter_expr: filter_expr.map(|filter| over(filter, &inner)),
                map_expr: over(map_expr, &inner),
                variable,
            }
        }
        LogicalExpression::ListPredicate {
            kind,
            variable,
            list_expr,
            predicate,
        } => {
            let inner = beside(names, &[&variable]);
            LogicalExpression::ListPredicate {
                kind,
                list_expr: over(list_expr, names),
                predicate: over(predicate, &inner),
                variable,
            }
        }
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => {
            let inner = beside(names, &[&accumulator, &variable]);
            LogicalExpression::Reduce {
                initial: over(initial, names),
                list: over(list, names),
                expression: over(expression, &inner),
                accumulator,
                variable,
            }
        }
        nested => nested.map_children(|child| read_by_reference(child, names)),
    }
}

/// Whether `items` give a column `name`: by an alias, or the variable itself.
fn gives(items: &[ReturnItem], name: &str) -> bool {
    items.iter().any(|item| match &item.alias {
        Some(alias) => alias == name,
        None => matches!(&item.expression, LogicalExpression::Variable(v) if v == name),
    })
}

/// Whether `items` give a column `name` that is not the variable of that name
/// (`b AS a` for `a`; not `a` or `a AS a`).
fn gives_anew(items: &[ReturnItem], name: &str) -> bool {
    items.iter().any(|item| {
        item.alias.as_deref() == Some(name)
            && !matches!(&item.expression, LogicalExpression::Variable(v) if v == name)
    })
}

/// Whether `items` have the expression `key`, under any name.
fn repeats_an_item(key: &LogicalExpression, items: &[ReturnItem]) -> bool {
    let column = resolved_column_name(key);
    (items.iter()).any(|item| resolved_column_name(&item.expression) == column)
}

/// The name of what the plain key `a.p` reads of a column `a`, beside [`resolved_column_name`]'s of
/// the variable's `p`.
fn column_key_name(key: &LogicalExpression) -> String {
    format!("{}\0of the column", resolved_column_name(key))
}

/// Whether a row of `items` can have more than one value of `key`, a sort key computed beside them
/// from the RETURN's input: one that reads a variable which is not `fixed` by the row, a volatile
/// function or a subquery (which may do either). A key that repeats an item has that item's value.
fn varies_beside(
    key: &LogicalExpression,
    items: &[ReturnItem],
    fixed: impl Fn(&str) -> bool,
) -> bool {
    if crate::query::optimizer::stays_in_place(key) {
        return true;
    }
    if repeats_an_item(key, items) {
        return false;
    }
    let mut read = Vec::new();
    collect_vars(key, &mut read);
    !read.iter().all(|name| fixed(name))
}

/// Whether one of `items` is the variable `name`, under any name.
fn returns(items: &[ReturnItem], name: &str) -> bool {
    items
        .iter()
        .any(|item| matches!(&item.expression, LogicalExpression::Variable(v) if v == name))
}

/// True if `sort` requires injecting extra projection columns before sorting.
///
/// Mirrors the logic at the top of `plan_sort`: when the sort input is a
/// `Return` and any sort key is not fully materialised by that Return, the
/// planner must augment the Return with extra columns so the sort key is
/// available at compare time.
///
/// Two cases trigger augmenting:
/// - Sort key `Property { v, p }` where Return does not explicitly project
///   that property (e.g. `RETURN n ORDER BY n.title`: "n" is in Return, and
///   returning a full node is not enough).
/// - Sort key whose expression references a variable `v` that Return gives no
///   column of that name: one it leaves out or renames (`RETURN v AS w`). It
///   covers wrapped references like `CASE n.tier ...`, `n.s[1..]` or
///   `[x IN n.s | x * 2]`.
///
/// Used by `plan_sort`, which then injects the augmenting projection.
pub(super) fn sort_needs_augmenting_projection(sort: &SortOp) -> bool {
    let LogicalOperator::Return(ret) = sort.input.as_ref() else {
        return false;
    };
    sort.keys.iter().any(|key| match &key.expression {
        LogicalExpression::Property { variable, property } => {
            // Sort key is v.p. Return satisfies it only if it explicitly
            // projects Property{v,p}. Returning Variable(v) as a full node
            // is not sufficient: the sort column does not exist in
            // the output, so augmenting is needed.
            !ret.items.iter().any(|item| {
                matches!(
                    &item.expression,
                    LogicalExpression::Property { variable: v, property: p }
                    if v == variable && p == property
                )
            })
        }
        _ => {
            let mut vars = Vec::new();
            collect_vars(&key.expression, &mut vars);
            vars.iter().any(|variable| !gives(&ret.items, variable))
        }
    })
}

// Score-column naming. The hash of the query expression is part of the name so
// that two scoring calls with different query arguments (e.g. $q1 vs $q2) on
// the same (variable, property) never collide. Producer and consumer sites
// must go through these helpers, otherwise `find_projected_score` could hand
// back a score that was computed against a different query.
#[cfg(any(feature = "vector-index", feature = "text-index"))]
pub(super) fn score_query_hash(query: &LogicalExpression) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    format!("{:?}", query).hash(&mut h);
    h.finish()
}

#[cfg(feature = "vector-index")]
pub(super) fn vector_score_column_name(
    metric_tag: &str,
    property: &str,
    variable: &str,
    query: &LogicalExpression,
) -> String {
    format!(
        "_vscore_{}_{}_{}_{:x}",
        metric_tag,
        property,
        variable,
        score_query_hash(query)
    )
}

#[cfg(feature = "text-index")]
pub(super) fn text_score_column_name(
    variable: &str,
    property: &str,
    query: &LogicalExpression,
) -> String {
    format!(
        "_tscore_{}_{}_{:x}",
        property,
        variable,
        score_query_hash(query)
    )
}

#[cfg(all(test, feature = "vector-index"))]
mod tests {
    use super::super::{Arc, GraphStore, LogicalExpression, Planner, Value};
    use crate::query::plan::{BinaryOp, Callee, ReturnItem, UnaryOp};
    use grafeo_common::types::Date;
    use grafeo_core::graph::rowgroup::RowGroupStore;

    fn planner() -> Planner {
        Planner::new(
            Arc::new(RowGroupStore::new()) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        )
    }

    /// A key over a returned property reads the variable alone when the store holds texts, numbers
    /// or booleans alone of it, not after a write of the statement. So does one over what operators
    /// and functions make of those, but none over what can be a list, a map or a date.
    #[test]
    fn texts_and_numbers_of_the_store_are_plain_values() {
        let store = Arc::new(RowGroupStore::new());
        let mia = store.create_node(&["P"]);
        let gus = store.create_node(&["P"]);
        for (property, of_mia, of_gus) in [
            ("text", Value::from("a"), Value::from("b")),
            ("number", Value::Int64(1), Value::Float64(2.5)),
            ("both", Value::Int64(1), Value::from("b")),
            ("flag", Value::Bool(true), Value::Bool(false)),
            ("day", Value::Date(Date::from_days(1)), Value::Null),
            ("list", Value::List(Arc::new([])), Value::Null),
            ("map", Value::from("a"), Value::Map(Arc::default())),
        ] {
            store.set_node_property(mia, property, of_mia);
            store.set_node_property(gus, property, of_gus);
        }
        let planner = Planner::new(
            Arc::clone(&store) as Arc<dyn GraphStore>,
            grafeo_common::types::EpochId::LATEST,
        );
        planner.set_column_entity("number", None);
        let property = |variable: &str, property: &str| LogicalExpression::Property {
            variable: variable.to_string(),
            property: property.to_string(),
        };
        let plain = |expressions: Vec<LogicalExpression>| {
            let items: Vec<ReturnItem> = expressions
                .into_iter()
                .map(|expression| ReturnItem {
                    expression,
                    alias: Some("p".to_string()),
                })
                .collect();
            planner.holds_plain_values(&items, "p")
        };
        for (name, expected) in [
            ("text", true),
            ("number", true),
            ("nowhere", true),
            ("both", false),
            ("flag", true),
            ("day", false),
            ("list", false),
            ("map", false),
        ] {
            assert_eq!(plain(vec![property("p", name)]), expected, "{name}");
        }
        assert!(!plain(vec![property("number", "text")]), "of a value");
        assert!(!plain(vec![property("p", "text"), property("p", "map")]));
        let call = |name: &str, args: &[&LogicalExpression]| LogicalExpression::FunctionCall {
            callee: Callee::named(name),
            name: name.to_string(),
            args: args.iter().copied().cloned().collect(),
            distinct: false,
        };
        let binary = |op, right: &LogicalExpression| LogicalExpression::Binary {
            left: Box::new(property("p", "number")),
            op,
            right: Box::new(right.clone()),
        };
        let unary = |op, operand: &LogicalExpression| LogicalExpression::Unary {
            op,
            operand: Box::new(operand.clone()),
        };
        let case = |result: &LogicalExpression, otherwise: Option<&LogicalExpression>| {
            LogicalExpression::Case {
                operand: None,
                when_clauses: vec![(property("p", "flag"), result.clone())],
                else_clause: otherwise.map(|result| Box::new(result.clone())),
            }
        };
        let (text, map) = (&property("p", "text"), &property("p", "map"));
        let one = &LogicalExpression::Literal(Value::Int64(1));
        let of_maps = &LogicalExpression::Literal(Value::Map(Arc::default()));
        for (value, expected) in [
            (one.clone(), true),
            (of_maps.clone(), false),
            (LogicalExpression::Variable("p".into()), false),
            (LogicalExpression::Parameter("a".into()), false),
            (LogicalExpression::Map(Vec::new()), false),
            (call("toUpper", &[map]), true),
            (call("char_length", &[map]), true),
            (call("abs", &[map]), true),
            (call("split", &[text, text]), false),
            (call("properties", &[map]), false),
            (call("head", &[map]), false),
            (call("date", &[text]), false),
            (call("coalesce", &[text, one]), true),
            (call("coalesce", &[text, map]), false),
            (binary(BinaryOp::Add, one), true),
            (binary(BinaryOp::Add, &property("p", "day")), false),
            (binary(BinaryOp::Concat, &property("p", "list")), false),
            (binary(BinaryOp::Eq, map), true),
            (unary(UnaryOp::Neg, one), true),
            (unary(UnaryOp::Neg, map), false),
            (unary(UnaryOp::IsNull, map), true),
            (case(text, None), true),
            (case(text, Some(one)), true),
            (case(map, Some(one)), false),
            (case(text, Some(map)), false),
        ] {
            assert_eq!(plain(vec![value.clone()]), expected, "{value:?}");
        }
        assert!(!plain(vec![call("toUpper", &[map]), map.clone()]));
        planner.after_a_write.set(true);
        assert!(!plain(vec![property("p", "text")]), "after a write");
        assert!(plain(vec![call("toUpper", &[map])]), "of any value");
        assert!(!plain(vec![binary(BinaryOp::Add, one)]), "after a write");
    }

    /// A vector function never reuses the `VectorScan`'s score column, in
    /// any spelling: the column holds the index's distance (1 - similarity
    /// for cosine, the negated dot product), not the function's value.
    #[test]
    fn a_vector_function_never_reuses_the_scan_column() {
        let planner = planner();
        let query = LogicalExpression::List(vec![
            LogicalExpression::Literal(Value::Float64(1.0)),
            LogicalExpression::Literal(Value::Float64(0.0)),
        ]);
        for (spelling, tag) in [
            ("cosine_similarity", "cos"),
            ("COSINE_SIMILARITY", "cos"),
            ("Euclidean_Distance", "euc"),
            ("DOT_PRODUCT", "dot"),
            ("manhattan_DISTANCE", "man"),
        ] {
            let call = LogicalExpression::FunctionCall {
                callee: Callee::named(spelling),
                name: spelling.to_string(),
                args: vec![
                    LogicalExpression::Property {
                        variable: "d".to_string(),
                        property: "embedding".to_string(),
                    },
                    query.clone(),
                ],
                distinct: false,
            };
            let column = super::vector_score_column_name(tag, "embedding", "d", &query);
            assert_eq!(
                planner.find_projected_score(&call, std::slice::from_ref(&column)),
                None,
                "{spelling}"
            );
        }
    }

    /// `text_score` still reuses the column the text scan projects, with its
    /// arguments in either order, and only when the column is there.
    #[cfg(feature = "text-index")]
    #[test]
    fn a_text_score_reuses_its_projected_column() {
        let planner = planner();
        let query = LogicalExpression::Literal(Value::from("canals"));
        let property = LogicalExpression::Property {
            variable: "d".to_string(),
            property: "body".to_string(),
        };
        let column = super::text_score_column_name("d", "body", &query);
        for args in [
            vec![property.clone(), query.clone()],
            vec![query.clone(), property.clone()],
        ] {
            let call = LogicalExpression::FunctionCall {
                callee: Callee::named("text_score"),
                name: "text_score".to_string(),
                args,
                distinct: false,
            };
            assert_eq!(
                planner.find_projected_score(&call, std::slice::from_ref(&column)),
                Some(column.clone())
            );
            assert_eq!(planner.find_projected_score(&call, &[]), None);
        }
    }
}

/// What the innermost of `locals` named `name` holds (`None` inside for a
/// plain value), or `None` when no local has the name.
fn local<'a>(
    locals: &'a [(&str, Option<EntityValue>)],
    name: &str,
) -> Option<&'a Option<EntityValue>> {
    locals
        .iter()
        .rev()
        .find(|(local, _)| *local == name)
        .map(|(_, kind)| kind)
}
