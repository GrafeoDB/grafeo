//! GraphQL to LogicalPlan translator.
//!
//! Translates GraphQL queries to the common logical plan representation for LPG.
//!
//! # Mapping Strategy
//!
//! GraphQL's hierarchical selection model maps to LPG traversals:
//! - Root fields → NodeScan (field name is the type/label)
//! - Field arguments → Filter predicates
//! - Nested selections → Expand (field name is relationship type)
//! - Scalar fields → Return projections
//! - Type conditions → null for a node of another type

use super::common::{
    VarGen, capitalize_first, no_result, wrap_filter, wrap_limit, wrap_return, wrap_skip, wrap_sort,
};
use super::graphql_selections::{Column, Conditions, Selected, Selections, is_type};
use crate::query::limits::check_partial_plan_depth;
use crate::query::plan::{
    AggregateExpr, AggregateFunction, AggregateOp, BinaryOp, CountExpr, CreateNodeOp, DeleteOp,
    ExpandDirection, ExpandOp, LogicalExpression, LogicalOperator, LogicalPlan, NodeScanOp,
    PathMode, ProjectOp, Projection, ReturnItem, SetPropertyOp, SortKey, SortOrder, UnionOp,
};
use grafeo_adapters::query::graphql::{self, ast};
use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Translates a GraphQL query string to a logical plan.
///
/// Supports an `EXPLAIN` or `EXPLAIN ANALYZE` prefix (case-insensitive,
/// non-standard extension) to request plan-only or profiled execution.
///
/// # Errors
///
/// Returns an error if the query cannot be parsed or translated.
pub fn translate(
    query: &str,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<LogicalPlan> {
    translate_with_params(query, &HashMap::new(), limits)
}

/// [`translate`] for a query whose variables have the values `params`. They decide
/// `@skip` and `@include`, whether `_in` is an operator and whether a limit, an order or a
/// `where` is given, so the plan holds for these values only. Elsewhere it names its
/// parameters, whose defaults are in its `default_params`.
///
/// # Errors
///
/// As [`translate`].
pub fn translate_with_params(
    query: &str,
    params: &HashMap<String, grafeo_common::types::Value>,
    limits: &grafeo_adapters::query::limits::ParseLimits,
) -> Result<LogicalPlan> {
    // The statement's length is its text's, the `EXPLAIN` included.
    limits.check_query(query)?;
    let (explain, profile, actual_query) = explain_prefix(query);

    let doc = graphql::parse_with(actual_query, limits)?;
    let translator = GraphQLTranslator {
        var_gen: VarGen::new(),
        selections: Selections::of(&doc, params, limits)?,
    };
    let mut plan = translator.translate_operation()?;
    plan.default_params = translator.selections.defaults();
    let mut plan = crate::query::limits::check_plan_depth(plan)?;
    plan.explain = explain;
    plan.profile = profile;
    Ok(plan)
}

/// The `EXPLAIN` or `EXPLAIN ANALYZE` prefix of a GraphQL query (case-insensitive, a
/// non-standard extension): `(explain, profile, the query after the prefix)`.
pub(crate) fn explain_prefix(query: &str) -> (bool, bool, &str) {
    let word = |text: &str, word: &str| {
        text.get(..word.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(word))
            && text
                .as_bytes()
                .get(word.len())
                .is_some_and(u8::is_ascii_whitespace)
    };
    let trimmed = query.trim_start();
    if !word(trimmed, "EXPLAIN") {
        return (false, false, query);
    }
    let rest = trimmed[7..].trim_start();
    if word(rest, "ANALYZE") {
        (false, true, rest[7..].trim_start())
    } else {
        (true, false, rest)
    }
}

/// Mutation type for GraphQL mutations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MutationType {
    Create,
    Update,
    Delete,
}

/// Extracted special arguments from a field.
struct ExtractedArgs<'a> {
    /// Pagination: first (limit)
    first: Option<CountExpr>,
    /// Pagination: skip (offset)
    skip: Option<CountExpr>,
    /// Sort keys from orderBy
    order_by: Option<Vec<SortKey>>,
    /// Remaining filter arguments
    filters: Vec<&'a ast::Argument>,
}

/// A root field: what it reads, the columns it returns and how its rows are ordered and
/// cut.
struct RootField {
    input: LogicalOperator,
    columns: Vec<Column>,
    order_by: Option<Vec<SortKey>>,
    skip: Option<CountExpr>,
    first: Option<CountExpr>,
}

/// Translator from GraphQL AST to LogicalPlan.
struct GraphQLTranslator<'d> {
    /// Generator for anonymous variable names.
    var_gen: VarGen,
    /// The operation and what its selection sets stand for.
    selections: Selections<'d>,
}

impl<'d> GraphQLTranslator<'d> {
    fn translate_operation(&self) -> Result<LogicalPlan> {
        match self.selections.operation.operation {
            ast::OperationType::Query => self.translate_query(),
            ast::OperationType::Mutation => self.translate_mutation(),
            ast::OperationType::Subscription => Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                "Subscriptions are not supported",
            ))),
        }
    }

    fn translate_query(&self) -> Result<LogicalPlan> {
        // Translate each root field independently. One whose directives leave no column
        // has no rows.
        let mut fields = Vec::new();
        let mut columns = Vec::new();
        for selected in self.selections.root()? {
            let mut root = self.translate_root_field(&selected)?;
            if !root.columns.is_empty() {
                columns.push(std::mem::take(&mut root.columns));
                fields.push(root);
            }
        }
        self.selections.line_up(&mut columns)?;
        let mut plans: Vec<LogicalOperator> = fields
            .into_iter()
            .zip(columns)
            .map(|(root, columns)| {
                let mut plan = wrap_return(root.input, return_items(columns), false);
                // Ordering first, then skip, then the limit
                if let Some(keys) = root.order_by {
                    plan = wrap_sort(plan, keys);
                }
                if let Some(count) = root.skip {
                    plan = wrap_skip(plan, count);
                }
                if let Some(count) = root.first {
                    plan = wrap_limit(plan, count);
                }
                plan
            })
            .collect();

        // If there is only one root field, use it directly; otherwise union them
        Ok(LogicalPlan::new(match plans.len() {
            0 => no_result(LogicalOperator::Empty),
            1 => plans.remove(0),
            _ => LogicalOperator::Union(UnionOp { inputs: plans }),
        }))
    }

    fn translate_mutation(&self) -> Result<LogicalPlan> {
        let root_fields = self.selections.root()?;
        let selected = match root_fields.as_slice() {
            [] => return Ok(LogicalPlan::new(no_result(LogicalOperator::Empty))),
            [selected] => selected,
            [first, second, ..] => {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Unsupported,
                    format!(
                        "a mutation with several fields ('{}', '{}', ...) is not supported: send \
                         one mutation per field, in one transaction if they belong together",
                        first.name(),
                        second.name()
                    ),
                )));
            }
        };
        let field = selected.field;

        // Parse mutation type from field name
        let (mutation_type, type_name) = self.parse_mutation_name(&field.name)?;

        match mutation_type {
            MutationType::Create => self.translate_create_mutation(selected, &type_name),
            MutationType::Update => self.translate_update_mutation(selected, &type_name),
            MutationType::Delete => {
                // A delete returns no fields, but a directive without a value is an error.
                self.selections.select(&selected.selections)?;
                self.translate_delete_mutation(field, &type_name)
            }
        }
    }

    fn parse_mutation_name(&self, name: &str) -> Result<(MutationType, String)> {
        if let Some(type_name) = name.strip_prefix("create") {
            Ok((MutationType::Create, type_name.to_string()))
        } else if let Some(type_name) = name.strip_prefix("update") {
            Ok((MutationType::Update, type_name.to_string()))
        } else if let Some(type_name) = name.strip_prefix("delete") {
            Ok((MutationType::Delete, type_name.to_string()))
        } else {
            Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "Unknown mutation: {}. Expected createX, updateX, or deleteX",
                    name
                ),
            )))
        }
    }

    fn translate_create_mutation(
        &self,
        selected: &Selected<'d>,
        type_name: &str,
    ) -> Result<LogicalPlan> {
        let field = selected.field;
        let var = self.var_gen.next();

        // Convert arguments to properties
        let properties: Vec<(String, LogicalExpression)> = field
            .arguments
            .iter()
            .map(|arg| (arg.name.clone(), input_value_to_expression(&arg.value)))
            .collect();

        let plan = LogicalOperator::CreateNode(CreateNodeOp {
            variable: var.clone(),
            labels: vec![capitalize_first(type_name)],
            properties,
            input: None,
        });

        // The created node's selected properties, or the node. A selection that directives
        // leave empty returns nothing.
        let fields = self.selections.select(&selected.selections)?;
        let label = capitalize_first(type_name);
        let (plan, columns) = self.translate_selection(selected, &fields, plan, &var, &label)?;
        Ok(LogicalPlan::new(wrap_return(
            plan,
            return_items(columns),
            false,
        )))
    }

    fn translate_update_mutation(
        &self,
        selected: &Selected<'d>,
        type_name: &str,
    ) -> Result<LogicalPlan> {
        let field = selected.field;
        let var = self.var_gen.next();

        // Need at least 2 arguments: one for filter, one for update
        if field.arguments.len() < 2 {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Update mutation requires a filter argument and at least one property to update",
            )));
        }

        // The node's id says which nodes change, or else the first argument
        let filter = field.arguments.iter().find(|arg| arg.name == "id");
        let filter = filter.unwrap_or(&field.arguments[0]);
        // A `where` does not: an object of conditions would be written, or match nobody.
        if let Some(conditions) = field.arguments.iter().find(|arg| {
            is_filter(&arg.name)
                && match arg.value {
                    ast::InputValue::Object(_) => true,
                    ast::InputValue::Variable(_) => arg.name == filter.name,
                    _ => false,
                }
        }) {
            return Err(unsupported(format!(
                "'{0}' does not filter an update: 'id' or the first argument says which nodes \
                 change, and the others are written. A property named '{0}' can be written from a \
                 variable",
                conditions.name
            )));
        }
        let filter_predicate = equals(&var, &filter.name, &filter.value);

        // Collect properties to update (all arguments except the filter argument)
        let properties: Vec<(String, LogicalExpression)> = field
            .arguments
            .iter()
            .filter(|arg| arg.name != filter.name)
            .map(|arg| (arg.name.clone(), input_value_to_expression(&arg.value)))
            .collect();

        if properties.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Update mutation requires at least one property to update",
            )));
        }

        // Start with a node scan for the type
        let mut plan = LogicalOperator::NodeScan(NodeScanOp {
            variable: var.clone(),
            label: Some(capitalize_first(type_name)),
            input: None,
        });

        // Apply filter
        plan = wrap_filter(plan, filter_predicate);

        // Set the properties
        plan = LogicalOperator::SetProperty(SetPropertyOp {
            variable: var.clone(),
            properties,
            replace: false, // Merge properties, don't replace all
            input: Box::new(plan),
        });

        // The updated node's selected properties, or the node. A selection that directives
        // leave empty returns nothing.
        let fields = self.selections.select(&selected.selections)?;
        let label = capitalize_first(type_name);
        let (plan, columns) = self.translate_selection(selected, &fields, plan, &var, &label)?;
        Ok(LogicalPlan::new(wrap_return(
            plan,
            return_items(columns),
            false,
        )))
    }

    fn translate_delete_mutation(
        &self,
        field: &ast::Field,
        type_name: &str,
    ) -> Result<LogicalPlan> {
        let var = self.var_gen.next();

        let conditions = self.delete_conditions(&field.arguments, &var)?;
        let Some(filter_predicate) = LogicalExpression::conjunction(conditions) else {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                "Delete mutation requires a filter argument (id or property)",
            )));
        };

        // First scan for the node
        let mut plan = LogicalOperator::NodeScan(NodeScanOp {
            variable: var.clone(),
            label: Some(capitalize_first(type_name)),
            input: None,
        });

        // Apply filter
        plan = wrap_filter(plan, filter_predicate);

        // Delete the node (GraphQL mutations are like DETACH DELETE)
        plan = LogicalOperator::Delete(DeleteOp {
            variables: vec![var],
            detach: true,
            input: Box::new(plan),
        });

        Ok(LogicalPlan::new(plan))
    }

    /// The conditions on the nodes `var` that a delete with `arguments` deletes. Each
    /// argument is one, but `id` is the node's, and an operator stands in a `where`.
    ///
    /// # Errors
    ///
    /// For an argument that would delete other nodes than it seems to, and for a variable
    /// without a value.
    fn delete_conditions(
        &self,
        arguments: &[ast::Argument],
        var: &str,
    ) -> Result<Vec<LogicalExpression>> {
        let limits = |name: &str| matches!(name, "first" | "limit" | "skip" | "offset" | "orderBy");
        // A null limit or `where` is not given.
        let mut given = Vec::new();
        for argument in arguments {
            let optional = limits(&argument.name) || is_filter(&argument.name);
            if !(optional && self.is_null(&argument.value)?) {
                given.push(argument);
            }
        }
        // Alone, a name that means something beside other arguments is a property.
        if let [only] = given[..]
            && (!is_filter(&only.name)
                || !matches!(
                    only.value,
                    ast::InputValue::Object(_) | ast::InputValue::Variable(_)
                ))
        {
            return Ok(vec![equals(var, &only.name, &only.value)]);
        }
        let mut conditions = Vec::new();
        for ast::Argument { name, value } in given {
            if limits(name) {
                return Err(unsupported(format!(
                    "'{name}' does not limit a delete, which deletes every node its other \
                     arguments match"
                )));
            }
            if !is_filter(name) {
                if self.parse_field_operator(name, value).1 != BinaryOp::Eq {
                    return Err(unsupported(format!(
                        "'{name}' beside another argument of a delete: write the comparison in a \
                         'where', as in 'where: {{{name}: ...}}'"
                    )));
                }
                conditions.push(equals(var, name, value));
                continue;
            }
            for (name, value) in self.filter_entries(name, value)? {
                if self.parse_field_operator(name, value).0 == "id" {
                    return Err(unsupported(format!(
                        "'{name}' in a delete: only the argument 'id: ...' filters on the node's id"
                    )));
                }
                conditions.push(self.condition(var, name, value));
            }
        }
        Ok(conditions)
    }

    /// Whether `value` is null, in this call when it is a variable.
    ///
    /// # Errors
    ///
    /// When it is a variable without a value.
    fn is_null(&self, value: &ast::InputValue) -> Result<bool> {
        match value {
            ast::InputValue::Null => Ok(true),
            ast::InputValue::Variable(name) => match self.selections.variable(name) {
                Some(value) => Ok(matches!(value, Value::Null)),
                None => Err(Error::from(QueryError::new(
                    QueryErrorKind::InvalidReference,
                    format!("Missing parameter: ${name}"),
                ))),
            },
            _ => Ok(false),
        }
    }

    fn translate_root_field(&self, selected: &Selected<'d>) -> Result<RootField> {
        // Check for aggregate root field patterns:
        //   { personCount }               -> COUNT(*) over Person
        //   { personAggregate { sum_age } } -> SUM(age) over Person
        let fields = self.selections.select(&selected.selections)?;
        if let Some((input, columns)) = self.try_translate_aggregate_root(selected, &fields)? {
            return Ok(RootField {
                input,
                columns,
                order_by: None,
                skip: None,
                first: None,
            });
        }

        // Root field name is the type/label to scan
        let field = selected.field;
        let label = capitalize_first(&field.name);
        // No alias of a field can be this name, and hide the node from the `orderBy`
        let var = format!("{}.", self.var_gen.next());

        // Start with a node scan using the field name as the label
        let mut plan = LogicalOperator::NodeScan(NodeScanOp {
            variable: var.clone(),
            label: Some(label.clone()),
            input: None,
        });

        // Extract special arguments (pagination, orderBy) from regular filters
        let extracted = self.extract_special_args(&field.arguments, &var);

        // Apply filters (excluding pagination and orderBy)
        plan = self.filtered(plan, &extracted.filters, &var)?;

        let (input, columns) = self.translate_selection(selected, &fields, plan, &var, &label)?;
        // One row of aggregates has no order, and no node to order it by.
        let only_aggregates = !fields.is_empty()
            && fields
                .iter()
                .all(|field| parse_aggregate(field.field).is_some());
        // The keys of an object in a variable have no order of their own.
        if !only_aggregates
            && field.arguments.iter().any(|arg| {
                arg.name == "orderBy"
                    && matches!(&arg.value, ast::InputValue::Variable(name)
                        if matches!(self.selections.variable(name), Some(Value::Map(_))))
            })
        {
            return Err(unsupported(
                "'orderBy' takes the order written out, such as 'orderBy: {age: DESC}', and not \
                 from a variable"
                    .to_string(),
            ));
        }
        Ok(RootField {
            input,
            columns,
            order_by: extracted.order_by.filter(|_| !only_aggregates),
            skip: extracted.skip,
            first: extracted.first,
        })
    }

    /// The aggregate a root field asks for by its name, if it does: `<type>Count`, or
    /// `<type>Aggregate` with aggregates selected.
    fn try_translate_aggregate_root(
        &self,
        selected: &Selected<'d>,
        fields: &[Selected<'d>],
    ) -> Result<Option<(LogicalOperator, Vec<Column>)>> {
        let field = selected.field;
        // A page or an order of the one row has no effect.
        let scan = |variable: &str, label: &str| {
            let nodes = LogicalOperator::NodeScan(NodeScanOp {
                variable: variable.to_string(),
                label: Some(label.to_string()),
                input: None,
            });
            let filters = self
                .extract_special_args(&field.arguments, variable)
                .filters;
            self.filtered(nodes, &filters, variable)
        };

        // Pattern 1: <Type>Count (no selection set) -> COUNT(*)
        if let Some(type_name) = field.name.strip_suffix("Count")
            && !type_name.is_empty()
            && field.selection_set.is_none()
        {
            let input = scan(&self.var_gen.next(), &capitalize_first(type_name))?;
            let count = aggregate(AggregateFunction::Count, None, selected.name());
            return Ok(Some(aggregate_over(input, vec![count])));
        }

        // Pattern 2: <Type>Aggregate { sum_<prop>, avg_<prop>, ... }
        if let Some(type_name) = field.name.strip_suffix("Aggregate")
            && !type_name.is_empty()
            && field.selection_set.is_some()
        {
            let label = capitalize_first(type_name);
            let var = self.var_gen.next();
            let mut fields = fields.to_vec();
            fields.retain(|field| parse_aggregate(field.field).is_some());
            return self.try_translate_aggregates(&fields, scan(&var, &label)?, &var, &label);
        }

        Ok(None)
    }

    /// One row of aggregates over the rows of `input`, when all of `fields` name one.
    fn try_translate_aggregates(
        &self,
        fields: &[Selected<'d>],
        input: LogicalOperator,
        var: &str,
        label: &str,
    ) -> Result<Option<(LogicalOperator, Vec<Column>)>> {
        let functions: Option<Vec<_>> = fields
            .iter()
            .map(|field| parse_aggregate(field.field))
            .collect();
        let Some(functions) = functions.filter(|functions| !functions.is_empty()) else {
            return Ok(None);
        };
        let mut shared = Vec::new();
        let (input, conditions) =
            self.apply_conditions(fields, input, var, Some(label), &mut shared)?;
        let input = with_columns(input, shared);
        let aggregates = fields
            .iter()
            .zip(functions)
            .zip(conditions)
            .map(|((field, (function, property)), condition)| {
                let value = property.map(|property| LogicalExpression::Property {
                    variable: var.to_string(),
                    property,
                });
                match (condition, function, value) {
                    // The rows of the type, counted by a value only they have.
                    (Some(condition), AggregateFunction::Count, None) => {
                        let one = LogicalExpression::Literal(1_i64.into());
                        let value = Some(only_where(Some(condition), one));
                        aggregate(AggregateFunction::CountNonNull, value, field.name())
                    }
                    (condition, function, value) => {
                        let value = value.map(|value| only_where(condition, value));
                        aggregate(function, value, field.name())
                    }
                }
            })
            .collect();
        Ok(Some(aggregate_over(input, aggregates)))
    }

    /// What `selected`, a root field over the nodes `var` with the label `label`, returns
    /// of them: the `fields` of its selection, or the whole node when it has none.
    fn translate_selection(
        &self,
        selected: &Selected<'d>,
        fields: &[Selected<'d>],
        input: LogicalOperator,
        var: &str,
        label: &str,
    ) -> Result<(LogicalOperator, Vec<Column>)> {
        if selected.selections.is_empty() {
            let node = LogicalExpression::Variable(var.to_string());
            return Ok((input, vec![(node, selected.field.alias.clone())]));
        }
        if let Some(aggregates) =
            self.try_translate_aggregates(fields, input.clone(), var, label)?
        {
            return Ok(aggregates);
        }
        let mut shared = Vec::new();
        let (plan, columns) =
            self.translate_fields(fields, input, var, Some(label), &mut shared)?;
        Ok((with_columns(plan, shared), columns))
    }

    fn extract_special_args<'a>(&self, args: &'a [ast::Argument], var: &str) -> ExtractedArgs<'a> {
        let mut first = None;
        let mut skip = None;
        let mut order_by = None;
        let mut filters = Vec::new();

        for arg in args {
            match arg.name.as_str() {
                "first" | "limit" => match &arg.value {
                    ast::InputValue::Int(n) => {
                        // reason: GraphQL first/limit values are non-negative in practice
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let count = *n as usize;
                        first = Some(CountExpr::Literal(count));
                    }
                    ast::InputValue::Variable(name) if !self.selections.is_null(name) => {
                        first = Some(CountExpr::Parameter(name.clone()));
                    }
                    _ => {}
                },
                "skip" | "offset" => match &arg.value {
                    ast::InputValue::Int(n) => {
                        // reason: GraphQL skip/offset values are non-negative in practice
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let count = *n as usize;
                        skip = Some(CountExpr::Literal(count));
                    }
                    ast::InputValue::Variable(name) if !self.selections.is_null(name) => {
                        skip = Some(CountExpr::Parameter(name.clone()));
                    }
                    _ => {}
                },
                "orderBy" => {
                    if let ast::InputValue::Object(fields) = &arg.value {
                        let keys: Vec<SortKey> = fields
                            .iter()
                            .map(|(field, dir)| {
                                let order = match dir {
                                    ast::InputValue::Enum(s) if s == "DESC" => {
                                        SortOrder::Descending
                                    }
                                    _ => SortOrder::Ascending,
                                };
                                SortKey {
                                    expression: LogicalExpression::Property {
                                        variable: var.to_string(),
                                        property: field.clone(),
                                    },
                                    order,
                                    nulls: None,
                                }
                            })
                            .collect();
                        order_by = Some(keys);
                    }
                }
                _ => filters.push(arg),
            }
        }

        ExtractedArgs {
            first,
            skip,
            order_by,
            filters,
        }
    }

    /// The columns `fields` give of the nodes `current_var`, which have the label `label`
    /// when it is given, and the plan that reads them from `input`. They read the columns
    /// this adds to `shared` as well (see [`apply_conditions`](Self::apply_conditions)).
    fn translate_fields(
        &self,
        fields: &[Selected<'d>],
        input: LogicalOperator,
        current_var: &str,
        label: Option<&str>,
        shared: &mut Vec<Projection>,
    ) -> Result<(LogicalOperator, Vec<Column>)> {
        let (mut plan, conditions) =
            self.apply_conditions(fields, input, current_var, label, shared)?;
        let mut columns = Vec::new();
        for (selected, condition) in fields.iter().zip(conditions) {
            if selected.selections.is_empty() {
                // Scalar field
                let property = LogicalExpression::Property {
                    variable: current_var.to_string(),
                    property: selected.field.name.clone(),
                };
                let name = Some(selected.name().clone());
                columns.push((only_where(condition, property), name));
            } else {
                // Relationship: its columns are named `<field>_<column>`
                let (new_plan, nested) =
                    self.translate_relationship(selected, plan, current_var, shared)?;
                plan = new_plan;
                columns.extend(nested.into_iter().map(|(expression, name)| {
                    let name = name.map(|name| format!("{}_{name}", selected.name()));
                    (expression, name)
                }));
            }
        }
        Ok((plan, columns))
    }

    /// Follows the relationship `selected` names from `from_var`: the plan, and the
    /// columns of the nodes it leads to.
    fn translate_relationship(
        &self,
        selected: &Selected<'d>,
        input: LogicalOperator,
        from_var: &str,
        shared: &mut Vec<Projection>,
    ) -> Result<(LogicalOperator, Vec<Column>)> {
        let field = selected.field;
        let to_var = self.var_gen.next();

        // The field name is the edge type: preserve original case to match how edges are stored
        let mut plan = LogicalOperator::Expand(ExpandOp {
            quantified: false,
            from_variable: from_var.to_string(),
            to_variable: to_var.clone(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: vec![field.name.clone()],
            min_hops: 1,
            max_hops: Some(1),
            input: Box::new(input),
            path_alias: None,
            path_mode: PathMode::Walk,
        });
        // A fragment with a relationship under two names doubles them at each level.
        check_partial_plan_depth(&mut plan)?;

        // Apply argument filters
        let filters: Vec<_> = field.arguments.iter().collect();
        plan = self.filtered(plan, &filters, &to_var)?;

        let fields = self.selections.select(&selected.selections)?;
        self.translate_fields(&fields, plan, &to_var, None, shared)
    }

    /// Whether the node `variable` is of all of `types`; `None` when there are none.
    ///
    /// # Errors
    ///
    /// When the tests are longer than a statement may be.
    fn has_types(&self, types: &[&str], variable: &str) -> Result<Option<LogicalExpression>> {
        let mut tests = Vec::new();
        for name in types {
            let mut labels = vec![(*name).to_string()];
            let capitalized = capitalize_first(name);
            if capitalized != *name {
                labels.push(capitalized);
            }
            for label in &labels {
                // As long as `'A' IN labels(n) AND `.
                self.selections.take(20 + label.len())?;
            }
            let labels = labels.into_iter().map(|label| LogicalExpression::Binary {
                left: Box::new(LogicalExpression::Literal(label.into())),
                op: BinaryOp::In,
                right: Box::new(LogicalExpression::Labels(variable.to_string())),
            });
            tests.extend(LogicalExpression::disjunction(labels));
        }
        Ok(LogicalExpression::conjunction(tests))
    }

    /// Whether the node `variable` is of all types of one of `each`.
    fn has_one_of(&self, each: &[Vec<&str>], variable: &str) -> Result<Option<LogicalExpression>> {
        let mut tests = Vec::new();
        for types in each {
            tests.extend(self.has_types(types, variable)?);
        }
        Ok(LogicalExpression::disjunction(tests))
    }

    /// Applies the type conditions around `fields` to the nodes `variable`, which have the
    /// label `label` when it is given. A condition leaves out fields, not rows: this returns
    /// the plan and per field the condition its value is null without, `None` for a field
    /// every row has. The plan filters the rows where that loses nothing:
    ///
    /// - a relationship's conditions are part of its match, as is having one at all;
    /// - without a relationship, a row in which none of the fields is selected goes.
    ///
    /// A condition of several fields is a column in `shared`, which the plan has to compute
    /// before the fields are read (see [`with_columns`]): a copy in each would hold a test
    /// per type and field.
    ///
    /// # Errors
    ///
    /// When one relationship stands under different conditions, and when the conditions are
    /// longer than a statement may be.
    fn apply_conditions(
        &self,
        fields: &[Selected<'_>],
        input: LogicalOperator,
        variable: &str,
        label: Option<&str>,
        shared: &mut Vec<Projection>,
    ) -> Result<(LogicalOperator, Vec<Option<LogicalExpression>>)> {
        /// The entries of `conditions`, each without the types that hold anyway, once.
        fn open<'d>(
            conditions: &[Conditions<'d>],
            label: Option<&str>,
            held: &HashSet<&'d str>,
        ) -> Vec<Vec<&'d str>> {
            let holds =
                |name: &str| held.contains(name) || label.is_some_and(|label| is_type(name, label));
            let mut seen = HashSet::new();
            conditions
                .iter()
                .map(|types| types.iter().copied().filter(|name| !holds(name)).collect())
                .filter(|types: &Vec<_>| seen.insert(types.clone()))
                .collect()
        }
        /// A condition, the number of its fields, and its column once it has one.
        struct Condition<'d> {
            each: Vec<Vec<&'d str>>,
            fields: usize,
            column: Option<String>,
        }

        let mut held = HashSet::new();
        let mut filters = Vec::new();
        let mut has_relationship = false;
        for relationship in fields.iter().filter(|field| !field.selections.is_empty()) {
            has_relationship = true;
            let [types] = &open(&relationship.conditions, label, &HashSet::new())[..] else {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Unsupported,
                    format!(
                        "'{}' is selected under different type conditions, which is not supported \
                         for a relationship: give each its own alias",
                        relationship.name()
                    ),
                )));
            };
            let types: Vec<_> = types
                .iter()
                .copied()
                .filter(|name| held.insert(*name))
                .collect();
            filters.extend(self.has_types(&types, variable)?);
        }
        if !has_relationship {
            let mut seen = HashSet::new();
            let each: Vec<Vec<&str>> = fields
                .iter()
                .flat_map(|field| open(&field.conditions, label, &held))
                .filter(|types| seen.insert(types.clone()))
                .collect();
            if let [types] = &each[..] {
                filters.extend(self.has_types(types, variable)?);
                held.extend(types);
            } else if !each.iter().any(Vec::is_empty) {
                filters.extend(self.has_one_of(&each, variable)?);
            }
        }

        // The different conditions, and per field which one it has.
        let mut different: Vec<Condition<'_>> = Vec::new();
        let mut places = HashMap::new();
        let mut of_fields = Vec::with_capacity(fields.len());
        for field in fields {
            let each = open(&field.conditions, label, &held);
            if each.iter().any(Vec::is_empty) {
                of_fields.push(None);
                continue;
            }
            let key: BTreeSet<_> = each.iter().cloned().collect();
            let place = *places.entry(key).or_insert(different.len());
            match different.get_mut(place) {
                Some(condition) => condition.fields += 1,
                None => different.push(Condition {
                    each,
                    fields: 1,
                    column: None,
                }),
            }
            of_fields.push(Some(place));
        }
        let mut conditions = Vec::with_capacity(fields.len());
        for place in of_fields {
            let Some(place) = place else {
                conditions.push(None);
                continue;
            };
            let condition = &mut different[place];
            if condition.fields > 1 && condition.column.is_none() {
                let name = self.var_gen.next();
                let test = self.has_one_of(&condition.each, variable)?;
                shared.extend(test.map(|expression| Projection {
                    expression,
                    alias: Some(name.clone()),
                }));
                condition.column = Some(name);
            }
            conditions.push(match &condition.column {
                Some(name) => Some(LogicalExpression::Variable(name.clone())),
                None => self.has_one_of(&condition.each, variable)?,
            });
        }
        let plan = match LogicalExpression::conjunction(filters) {
            Some(filter) => wrap_filter(input, filter),
            None => input,
        };
        Ok((plan, conditions))
    }

    /// The rows of `plan` whose node `var` meets every one of `arguments`:
    /// - Direct arguments: `name: "Alix"` → `name = "Alix"`
    /// - Where clause: `where: { age_gt: 30 }` → `age > 30`
    /// - Operator suffixes: `_gt`, `_gte`, `_lt`, `_lte`, `_ne`, `_contains`, `_starts_with`, `_ends_with`, `_in`
    fn filtered(
        &self,
        plan: LogicalOperator,
        arguments: &[&ast::Argument],
        var: &str,
    ) -> Result<LogicalOperator> {
        let mut conditions = Vec::new();
        for argument in arguments {
            let entries = self
                .filter_entries(&argument.name, &argument.value)?
                .into_iter();
            conditions.extend(entries.map(|(name, value)| self.condition(var, name, value)));
        }
        Ok(match LogicalExpression::conjunction(conditions) {
            Some(filter) => wrap_filter(plan, filter),
            None => plan,
        })
    }

    /// The condition `name: value` on the node `var`, whose name may end in an operator.
    fn condition(&self, var: &str, name: &str, value: &ast::InputValue) -> LogicalExpression {
        let (property, op) = self.parse_field_operator(name, value);
        LogicalExpression::Binary {
            left: Box::new(LogicalExpression::Property {
                variable: var.to_string(),
                property: property.to_string(),
            }),
            op,
            right: Box::new(input_value_to_expression(value)),
        }
    }

    /// The conditions in the argument `name: value`, each a name and a value: those in the
    /// object of a `where` or `filter`, or the argument itself. A null `where` has none, also
    /// from a variable without a value.
    ///
    /// # Errors
    ///
    /// When a `where` or `filter` is not an object that shows its conditions.
    fn filter_entries<'a>(
        &self,
        name: &'a str,
        value: &'a ast::InputValue,
    ) -> Result<Vec<(&'a str, &'a ast::InputValue)>> {
        match value {
            value if !is_filter(name) => Ok(vec![(name, value)]),
            ast::InputValue::Object(fields) => Ok(fields
                .iter()
                .map(|(name, value)| (name.as_str(), value))
                .collect()),
            ast::InputValue::Null => Ok(Vec::new()),
            ast::InputValue::Variable(variable)
                if matches!(self.selections.variable(variable), None | Some(Value::Null)) =>
            {
                Ok(Vec::new())
            }
            _ => Err(unsupported(format!(
                "'{name}' takes an object with the conditions written out, such as \
                 '{name}: {{age_gt: $age}}'"
            ))),
        }
    }

    /// The property and the operator that a filter named `field` with `value` stands for.
    fn parse_field_operator<'a>(
        &self,
        field: &'a str,
        value: &ast::InputValue,
    ) -> (&'a str, BinaryOp) {
        // Check suffixes in order of length (longest first to avoid partial matches)
        let suffixes = [
            ("_starts_with", BinaryOp::StartsWith),
            ("_ends_with", BinaryOp::EndsWith),
            ("_contains", BinaryOp::Contains),
            ("_gte", BinaryOp::Ge),
            ("_lte", BinaryOp::Le),
            ("_gt", BinaryOp::Gt),
            ("_lt", BinaryOp::Lt),
            ("_ne", BinaryOp::Ne),
            ("_in", BinaryOp::In),
        ];
        // What is no list has no members: `opt_in: true` names a property.
        let is_list = |value: &ast::InputValue| match value {
            ast::InputValue::List(_) => true,
            ast::InputValue::Variable(name) => matches!(
                self.selections.variable(name),
                Some(Value::List(_) | Value::Vector(_))
            ),
            _ => false,
        };
        for (suffix, op) in suffixes {
            if let Some(property) = field.strip_suffix(suffix)
                && (op != BinaryOp::In || is_list(value))
            {
                return (property, op);
            }
        }
        (field, BinaryOp::Eq)
    }
}

/// Whether the node `var` has the id `value`, or else the property `name` with it.
fn equals(var: &str, name: &str, value: &ast::InputValue) -> LogicalExpression {
    let left = if name == "id" {
        LogicalExpression::Id(var.to_string())
    } else {
        LogicalExpression::Property {
            variable: var.to_string(),
            property: name.to_string(),
        }
    };
    LogicalExpression::Binary {
        left: Box::new(left),
        op: BinaryOp::Eq,
        right: Box::new(input_value_to_expression(value)),
    }
}

/// Converts an `InputValue` to a `LogicalExpression`.
///
/// Variable references (`$name`) are translated to `LogicalExpression::Parameter`
/// so the executor can substitute the actual value from the parameter map, also inside
/// a list or an object.
fn input_value_to_expression(input: &ast::InputValue) -> LogicalExpression {
    match input {
        ast::InputValue::Variable(name) => LogicalExpression::Parameter(name.clone()),
        ast::InputValue::List(items) if input.has_variable() => {
            LogicalExpression::List(items.iter().map(input_value_to_expression).collect())
        }
        ast::InputValue::Object(fields) if input.has_variable() => LogicalExpression::Map(
            fields
                .iter()
                .map(|(name, value)| (name.clone(), input_value_to_expression(value)))
                .collect(),
        ),
        _ => LogicalExpression::Literal(input.to_value()),
    }
}

fn unsupported(message: String) -> Error {
    Error::from(QueryError::new(QueryErrorKind::Unsupported, message))
}

/// Whether an argument named `name` holds an object of conditions.
fn is_filter(name: &str) -> bool {
    matches!(name, "where" | "filter")
}

/// The items that return `columns`.
fn return_items(columns: Vec<Column>) -> Vec<ReturnItem> {
    columns
        .into_iter()
        .map(|(expression, alias)| ReturnItem { expression, alias })
        .collect()
}

/// `value` where `condition` holds and null elsewhere; `value` without one.
fn only_where(condition: Option<LogicalExpression>, value: LogicalExpression) -> LogicalExpression {
    match condition {
        Some(condition) => LogicalExpression::Case {
            operand: None,
            when_clauses: vec![(condition, value)],
            else_clause: None,
        },
        None => value,
    }
}

/// `plan` with `columns` added to each row; `plan` without any.
fn with_columns(plan: LogicalOperator, columns: Vec<Projection>) -> LogicalOperator {
    if columns.is_empty() {
        return plan;
    }
    LogicalOperator::Project(ProjectOp {
        projections: columns,
        input: Box::new(plan),
        pass_through_input: true,
        group_variables: Vec::new(),
    })
}

/// `function` of `value` under the name `name`.
fn aggregate(
    function: AggregateFunction,
    value: Option<LogicalExpression>,
    name: &str,
) -> AggregateExpr {
    AggregateExpr {
        function,
        expression: value,
        expression2: None,
        distinct: false,
        alias: Some(name.to_string()),
        percentile: None,
        separator: None,
        keep_nulls: false,
    }
}

/// One row with `aggregates` over all rows of `input`, and its columns.
fn aggregate_over(
    input: LogicalOperator,
    aggregates: Vec<AggregateExpr>,
) -> (LogicalOperator, Vec<Column>) {
    let columns = aggregates
        .iter()
        .filter_map(|aggregate| aggregate.alias.clone())
        .map(|name| (LogicalExpression::Variable(name.clone()), Some(name)))
        .collect();
    let plan = LogicalOperator::Aggregate(AggregateOp {
        group_by: Vec::new(),
        aggregates,
        input: Box::new(input),
        having: None,
    });
    (plan, columns)
}

/// The aggregate `field` names, with the property it is over.
fn parse_aggregate(field: &ast::Field) -> Option<(AggregateFunction, Option<String>)> {
    parse_aggregate_field(&field.name, &field.arguments)
}

fn parse_aggregate_field(
    name: &str,
    arguments: &[ast::Argument],
) -> Option<(AggregateFunction, Option<String>)> {
    // Underscore-prefixed style with argument: _sum(field: age)
    let field_arg = arguments
        .iter()
        .find(|a| a.name == "field")
        .and_then(|a| match &a.value {
            ast::InputValue::Enum(s) | ast::InputValue::String(s) => Some(s.clone()),
            _ => None,
        });

    match name {
        "_count" | "count" => Some((AggregateFunction::Count, None)),
        "_sum" => Some((AggregateFunction::Sum, field_arg)),
        "_avg" => Some((AggregateFunction::Avg, field_arg)),
        "_min" => Some((AggregateFunction::Min, field_arg)),
        "_max" => Some((AggregateFunction::Max, field_arg)),
        _ => {
            // Prefix style: sum_<prop>, avg_<prop>, min_<prop>, max_<prop>
            let prefixes: &[(&str, AggregateFunction)] = &[
                ("sum_", AggregateFunction::Sum),
                ("avg_", AggregateFunction::Avg),
                ("min_", AggregateFunction::Min),
                ("max_", AggregateFunction::Max),
                ("count_", AggregateFunction::CountNonNull),
            ];
            for (prefix, func) in prefixes {
                if let Some(prop) = name.strip_prefix(prefix)
                    && !prop.is_empty()
                {
                    return Some((*func, Some(prop.to_string())));
                }
            }
            None
        }
    }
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

    #[test]
    fn test_translate_simple_query() {
        let query = r#"
            query {
                user {
                    id
                    name
                }
            }
        "#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items.len(), 2);
        } else {
            panic!("Expected Return operator");
        }
    }

    #[test]
    fn test_translate_with_argument() {
        let query = r#"
            query {
                user(id: 123) {
                    name
                }
            }
        "#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();
        // Should have NodeScan -> Filter -> Return
        if let LogicalOperator::Return(ret) = &plan.root {
            if let LogicalOperator::Filter(filter) = ret.input.as_ref() {
                // Filter should check id = 123
                if let LogicalExpression::Binary { op, .. } = &filter.predicate {
                    assert_eq!(*op, BinaryOp::Eq);
                }
            } else {
                panic!("Expected Filter operator");
            }
        } else {
            panic!("Expected Return operator");
        }
    }

    #[test]
    fn test_translate_nested_fields() {
        let query = r#"
            query {
                user {
                    name
                    friends {
                        name
                    }
                }
            }
        "#;
        let result = translate(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_translate_with_alias() {
        let query = r#"
            query {
                user {
                    userName: name
                }
            }
        "#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();
        if let LogicalOperator::Return(ret) = &plan.root {
            assert_eq!(ret.items[0].alias, Some("userName".to_string()));
        }
    }

    // ==================== Pagination Tests ====================

    #[test]
    fn test_pagination_first() {
        let query = r#"{ user(first: 10) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should contain Limit with count 10
        fn find_limit(op: &LogicalOperator) -> Option<usize> {
            match op {
                LogicalOperator::Limit(l) => Some(l.count.value()),
                LogicalOperator::Return(r) => find_limit(&r.input),
                LogicalOperator::Filter(f) => find_limit(&f.input),
                LogicalOperator::Sort(s) => find_limit(&s.input),
                LogicalOperator::Skip(s) => find_limit(&s.input),
                _ => None,
            }
        }
        assert_eq!(find_limit(&plan.root), Some(10));
    }

    #[test]
    fn test_pagination_skip() {
        let query = r#"{ user(skip: 5) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should contain Skip with count 5
        fn find_skip(op: &LogicalOperator) -> Option<usize> {
            match op {
                LogicalOperator::Skip(s) => Some(s.count.value()),
                LogicalOperator::Return(r) => find_skip(&r.input),
                LogicalOperator::Filter(f) => find_skip(&f.input),
                LogicalOperator::Limit(l) => find_skip(&l.input),
                _ => None,
            }
        }
        assert_eq!(find_skip(&plan.root), Some(5));
    }

    #[test]
    fn test_pagination_first_and_skip() {
        let query = r#"{ user(first: 10, skip: 5) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should have Limit(Skip(...))
        if let LogicalOperator::Limit(limit) = &plan.root {
            assert_eq!(limit.count, 10);
            if let LogicalOperator::Skip(skip) = limit.input.as_ref() {
                assert_eq!(skip.count, 5);
            } else {
                panic!("Expected Skip inside Limit");
            }
        } else {
            panic!("Expected Limit at root");
        }
    }

    // ==================== Ordering Tests ====================

    #[test]
    fn test_order_by_single() {
        let query = r#"{ user(orderBy: { name: ASC }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should contain Sort
        fn find_sort(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Sort(_) => true,
                LogicalOperator::Return(r) => find_sort(&r.input),
                LogicalOperator::Limit(l) => find_sort(&l.input),
                LogicalOperator::Skip(s) => find_sort(&s.input),
                _ => false,
            }
        }
        assert!(find_sort(&plan.root));
    }

    #[test]
    fn test_order_by_desc() {
        let query = r#"{ user(orderBy: { age: DESC }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_sort_order(op: &LogicalOperator) -> Option<SortOrder> {
            match op {
                LogicalOperator::Sort(s) => s.keys.first().map(|k| k.order),
                LogicalOperator::Return(r) => find_sort_order(&r.input),
                LogicalOperator::Limit(l) => find_sort_order(&l.input),
                _ => None,
            }
        }
        assert_eq!(find_sort_order(&plan.root), Some(SortOrder::Descending));
    }

    // ==================== Where Operator Tests ====================

    #[test]
    fn test_where_gt() {
        let query = r#"{ user(where: { age_gt: 30 }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                LogicalOperator::Sort(s) => find_filter_op(&s.input),
                LogicalOperator::Limit(l) => find_filter_op(&l.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::Gt));
    }

    #[test]
    fn test_where_contains() {
        let query = r#"{ user(where: { name_contains: "Ali" }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::Contains));
    }

    #[test]
    fn test_where_multiple_operators() {
        let query = r#"{ user(where: { age_gte: 18, age_lte: 65 }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should have Filter with AND predicate
        fn find_and(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        *op == BinaryOp::And
                    } else {
                        false
                    }
                }
                LogicalOperator::Return(r) => find_and(&r.input),
                _ => false,
            }
        }
        assert!(find_and(&plan.root));
    }

    // ==================== Mutation Tests ====================

    #[test]
    fn test_create_mutation() {
        let query = r#"mutation { createUser(name: "Alix", age: 30) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should contain CreateNode
        fn find_create(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::CreateNode(_) => true,
                LogicalOperator::Return(r) => find_create(&r.input),
                _ => false,
            }
        }
        assert!(find_create(&plan.root));
    }

    #[test]
    fn test_create_mutation_labels() {
        let query = r#"mutation { createPerson(name: "Gus") { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Label should be "Person" (capitalized)
        fn find_label(op: &LogicalOperator) -> Option<String> {
            match op {
                LogicalOperator::CreateNode(c) => c.labels.first().cloned(),
                LogicalOperator::Return(r) => find_label(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_label(&plan.root), Some("Person".to_string()));
    }

    #[test]
    fn test_delete_mutation() {
        let query = r#"mutation { deleteUser(id: 123) }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        // Should contain Delete
        fn find_delete(op: &LogicalOperator) -> bool {
            matches!(op, LogicalOperator::Delete(_))
        }
        assert!(find_delete(&plan.root));
    }

    #[test]
    fn test_delete_mutation_by_property() {
        // Delete mutations can use any property as filter, not just id
        let query = r#"mutation { deleteUser(name: "Alix") }"#;
        let result = translate(query);
        assert!(result.is_ok());
    }

    #[test]
    fn test_delete_mutation_requires_filter() {
        // Delete mutations require at least one filter argument
        let query = r#"mutation { deleteUser }"#;
        let result = translate(query);
        assert!(result.is_err());
    }

    #[test]
    fn test_unknown_mutation() {
        let query = r#"mutation { doSomething(name: "test") { id } }"#;
        let result = translate(query);
        // Should fail because mutation name doesn't start with create/update/delete
        assert!(result.is_err());
    }

    #[test]
    fn test_subscription_not_supported() {
        let query = r#"subscription { userCreated { id } }"#;
        let result = translate(query);
        assert!(result.is_err());
    }

    // ==================== Update Mutation Tests ====================

    #[test]
    fn test_update_mutation() {
        let query = r#"mutation { updateUser(id: 123, name: "Alix") { name } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Update mutation should work: {:?}",
            result.err()
        );
        let plan = result.unwrap();

        // Should contain SetProperty
        fn find_set_property(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::SetProperty(_) => true,
                LogicalOperator::Return(r) => find_set_property(&r.input),
                _ => false,
            }
        }
        assert!(
            find_set_property(&plan.root),
            "Update should produce SetProperty"
        );
    }

    #[test]
    fn test_update_mutation_requires_filter_and_property() {
        // Only one argument - need at least 2 (filter + property to update)
        let query = r#"mutation { updateUser(name: "Alix") { name } }"#;
        let result = translate(query);
        assert!(result.is_err(), "Update with only 1 argument should fail");
    }

    #[test]
    fn test_update_mutation_without_selection_set() {
        // Update without specifying which fields to return
        let query = r#"mutation { updateUser(id: 1, name: "Gus") }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Update without selection set should work: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_update_mutation_property_filter() {
        // When no id, first argument becomes filter
        let query = r#"mutation { updateUser(email: "alix@test.com", name: "Alix") { name } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Update with property filter should work: {:?}",
            result.err()
        );
    }

    // ==================== Where Operator Suffix Tests ====================

    #[test]
    fn test_where_ne() {
        let query = r#"{ user(where: { status_ne: "deleted" }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::Ne));
    }

    #[test]
    fn test_where_starts_with() {
        let query = r#"{ user(where: { email_starts_with: "admin" }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::StartsWith));
    }

    #[test]
    fn test_where_ends_with() {
        let query = r#"{ user(where: { email_ends_with: ".com" }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::EndsWith));
    }

    #[test]
    fn test_where_in() {
        let query = r#"{ user(where: { status_in: ["active", "pending"] }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::In));
    }

    #[test]
    fn test_where_lt_and_lte() {
        let query = r#"{ user(where: { age_lt: 18 }) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());

        let query2 = r#"{ user(where: { age_lte: 65 }) { name } }"#;
        let result2 = translate(query2);
        assert!(result2.is_ok());
    }

    // ==================== Pagination + Ordering Combined ====================

    #[test]
    fn test_pagination_with_order_by() {
        let query = r#"{ user(first: 10, skip: 5, orderBy: { name: ASC }) { name } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Pagination with order should work: {:?}",
            result.err()
        );
    }

    #[test]
    fn test_order_by_with_multiple_fields() {
        let query = r#"{ user(orderBy: { name: ASC, age: DESC }) { name age } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Multiple orderBy fields should work: {:?}",
            result.err()
        );
    }

    // ==================== Direct Argument Range Filter Tests ====================

    #[test]
    fn test_direct_arg_range_gt() {
        // Direct argument (not wrapped in "where") should parse operator suffixes
        let query = r#"{ user(age_gt: 30) { name } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Direct arg with _gt suffix should work: {:?}",
            result.err()
        );
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<(BinaryOp, String)> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, left, .. } = &f.predicate
                        && let LogicalExpression::Property { property, .. } = left.as_ref()
                    {
                        return Some((*op, property.clone()));
                    }
                    None
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        let (op, prop) = find_filter_op(&plan.root).expect("Should have filter");
        assert_eq!(op, BinaryOp::Gt, "Should use Gt operator, not Eq");
        assert_eq!(prop, "age", "Should strip _gt suffix from property name");
    }

    #[test]
    fn test_direct_arg_range_lt() {
        let query = r#"{ user(age_lt: 18) { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::Lt));
    }

    #[test]
    fn test_direct_arg_compound_range() {
        // Two direct args with range suffixes should produce AND
        let query = r#"{ user(age_gt: 20, age_lt: 40) { name } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Compound range direct args should work: {:?}",
            result.err()
        );
        let plan = result.unwrap();

        fn find_and_with_ops(op: &LogicalOperator) -> Option<(BinaryOp, BinaryOp)> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary {
                        op: BinaryOp::And,
                        left,
                        right,
                    } = &f.predicate
                    {
                        let left_op = if let LogicalExpression::Binary { op, .. } = left.as_ref() {
                            Some(*op)
                        } else {
                            None
                        };
                        let right_op = if let LogicalExpression::Binary { op, .. } = right.as_ref()
                        {
                            Some(*op)
                        } else {
                            None
                        };
                        if let (Some(l), Some(r)) = (left_op, right_op) {
                            return Some((l, r));
                        }
                    }
                    None
                }
                LogicalOperator::Return(r) => find_and_with_ops(&r.input),
                _ => None,
            }
        }
        let (l, r) = find_and_with_ops(&plan.root).expect("Should have AND with two range ops");
        assert_eq!(l, BinaryOp::Gt);
        assert_eq!(r, BinaryOp::Lt);
    }

    #[test]
    fn test_direct_arg_equality_unchanged() {
        // Plain direct args (no suffix) should still use Eq
        let query = r#"{ user(name: "Alix") { age } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::Eq));
    }

    #[test]
    fn test_direct_arg_contains_suffix() {
        let query = r#"{ user(name_contains: "li") { name } }"#;
        let result = translate(query);
        assert!(result.is_ok());
        let plan = result.unwrap();

        fn find_filter_op(op: &LogicalOperator) -> Option<BinaryOp> {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate {
                        Some(*op)
                    } else {
                        None
                    }
                }
                LogicalOperator::Return(r) => find_filter_op(&r.input),
                _ => None,
            }
        }
        assert_eq!(find_filter_op(&plan.root), Some(BinaryOp::Contains));
    }

    #[test]
    fn test_nested_field_with_range_filter() {
        // Nested field args should also parse operator suffixes
        let query = r#"{ user { name friends(age_gt: 30) { name } } }"#;
        let result = translate(query);
        assert!(
            result.is_ok(),
            "Nested field with _gt suffix should work: {:?}",
            result.err()
        );
    }

    // ==================== Inline Fragment Tests ====================

    #[test]
    fn test_inline_fragment_type_condition() {
        // A Filter with a BinaryOp::In that checks the type against the labels.
        fn find_in_filter(op: &LogicalOperator) -> bool {
            match op {
                LogicalOperator::Filter(f) => {
                    if let LogicalExpression::Binary { op, .. } = &f.predicate
                        && *op == BinaryOp::In
                    {
                        return true;
                    }
                    find_in_filter(&f.input)
                }
                LogicalOperator::Return(r) => find_in_filter(&r.input),
                LogicalOperator::Limit(l) => find_in_filter(&l.input),
                LogicalOperator::Skip(s) => find_in_filter(&s.input),
                _ => false,
            }
        }
        let filters = |query: &str| find_in_filter(&translate(query).unwrap().root);
        assert!(filters("{ person { ... on Employee { name } } }"));
        // Every row scanned has this label.
        assert!(!filters("{ person { ... on Person { name } } }"));
    }

    /// The label tests in the plan of `query`, and whether it adds a column to its rows.
    fn label_tests(query: &str) -> (usize, bool) {
        let plan = format!("{:?}", translate(query).unwrap().root);
        (plan.matches("Labels(").count(), plan.contains("Project("))
    }

    /// 50 types around many fields: a copy per field took gigabytes.
    #[test]
    fn a_type_condition_of_many_fields_is_in_the_plan_once() {
        let query = |fields: usize| {
            let types = (0..50)
                .map(|i| format!("... on T{i} {{ "))
                .collect::<Vec<_>>()
                .concat();
            let fields = (0..fields)
                .map(|i| format!("f{i} "))
                .collect::<Vec<_>>()
                .concat();
            format!("{{ person {{ name {types}{fields}{} }} }}", "}".repeat(50))
        };
        assert_eq!(label_tests(&query(2)), (50, true));
        assert_eq!(label_tests(&query(400)), (50, true));
        // One field keeps its condition, and so do fields under different ones.
        assert_eq!(label_tests(&query(1)), (50, false));
        let two = "{ person { name ... on Employee { age } ... on Manager { level } } }";
        assert_eq!(label_tests(two), (2, false));
        // The same types around two fields, opened in another order.
        let both = "{ person { name ... on A { x } ... on B { x y } ... on A { y } } }";
        assert_eq!(label_tests(both), (2, true));
    }

    // === EXPLAIN/PROFILE tests ===

    #[test]
    fn test_explain_prefix_sets_explain_flag() {
        let plan = translate("EXPLAIN { person { name } }").unwrap();
        assert!(plan.explain, "EXPLAIN prefix should set explain flag");
        assert!(!plan.profile, "EXPLAIN should not set profile flag");
    }

    #[test]
    fn test_explain_analyze_sets_profile_flag() {
        let plan = translate("EXPLAIN ANALYZE { person { name } }").unwrap();
        assert!(!plan.explain, "EXPLAIN ANALYZE should not set explain flag");
        assert!(plan.profile, "EXPLAIN ANALYZE should set profile flag");
    }

    #[test]
    fn test_no_explain_prefix_normal_query() {
        let plan = translate("{ person { name } }").unwrap();
        assert!(!plan.explain);
        assert!(!plan.profile);
    }
}
