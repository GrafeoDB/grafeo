//! Aggregate extraction from RETURN items.

#[allow(clippy::wildcard_imports)]
use super::*;
pub(super) use crate::query::translators::common::HavingScope;

// Shared liveness belongs to the lexical binding, including nested scopes.
#[derive(Clone)]
struct AggregateLetBinding {
    name: String,
    value: ast::Expression,
    // Values read the enclosing scope, before simultaneous names bind.
    outer_scope: Option<usize>,
    local_origin: Option<String>,
    used: std::rc::Rc<std::cell::Cell<bool>>,
}

// Keep original simultaneous frames for the shared logical LET inliner.
// Only input values that cannot be duplicated need a cached projection.
struct AggregateInputScope {
    bindings: Vec<(String, LogicalExpression)>,
    projected: std::cell::RefCell<HashMap<String, String>>,
}

struct AggregateExtraction<'a> {
    counter: &'a mut u32,
    aggregates: &'a mut Vec<AggregateExpr>,
    input: &'a mut LogicalOperator,
    let_scopes: Vec<AggregateInputScope>,
}

#[derive(Clone, Copy)]
enum AggregateSubstitutionMode {
    Scalar,
    Argument { crosses_local_binding: bool },
}

impl GqlTranslator {
    /// Takes the horizontal aggregates out of `items` (a RETURN or WITH list),
    /// the keys of its `order_by` and its `having` condition.
    ///
    /// An aggregate over a property of a group variable, as `sum(e.w)` for
    /// the edges `e` of a quantified edge pattern, is computed for each row
    /// over the variable's list (horizontal aggregation, ISO/IEC 39075:2024
    /// 20.9 <aggregate function>; a group variable, 16.7): not over the rows.
    /// Each one becomes a [`HorizontalAggregateOp`] on `plan`, into a column
    /// of its own that the returned items read instead, so the items keep a
    /// regular aggregate only where they have one beside it, and group by
    /// the horizontal ones then. An item that changes keeps the name it had:
    /// its alias, or its text (`sum(e.w)`). The keys of `order_by` and the
    /// `having` condition read the same columns (`ORDER BY sum(e.w)`,
    /// `HAVING max(sum(e.w)) > 100`).
    ///
    /// # Errors
    ///
    /// Returns an error for a binary set function (`covar_samp(e.w, e.v)`)
    /// over a group variable, which is not supported.
    pub(super) fn take_horizontal_aggregates(
        &self,
        items: &[ast::ReturnItem],
        order_by: Option<&ast::OrderByClause>,
        having: Option<&ast::Expression>,
        mut plan: LogicalOperator,
    ) -> Result<WithoutHorizontalAggregates> {
        if self.group_list_variables.borrow().is_empty() {
            return Ok(WithoutHorizontalAggregates {
                items: items.to_vec(),
                order_by: order_by.cloned(),
                having: having.cloned(),
                plan,
            });
        }
        // The column of each horizontal aggregate, by its text, so the same
        // aggregate twice is computed once
        let mut columns: HashMap<String, String> = HashMap::new();
        let mut taken = Vec::with_capacity(items.len());
        for item in items {
            let mut expression = item.expression.clone();
            if !self.substitute_horizontal(&mut expression, &mut plan, &mut columns)? {
                taken.push(item.clone());
                continue;
            }
            let alias = match &item.alias {
                Some(alias) => alias.clone(),
                None => match self.try_extract_aggregate(&item.expression, &None)? {
                    Some(aggregate) => {
                        crate::query::planner::common::aggregate_column_name(&aggregate)
                    }
                    None => crate::query::planner::common::expression_to_string(
                        &self.translate_expression(&item.expression)?,
                    ),
                },
            };
            taken.push(ast::ReturnItem {
                expression,
                alias: Some(alias),
                span: item.span,
            });
        }
        // A key that is a returned aggregate reads the item's column (the
        // result names it after the item), any other one the aggregate's own
        let returned: HashMap<String, String> = taken
            .iter()
            .filter_map(|item| match (&item.expression, &item.alias) {
                (ast::Expression::Variable(column), Some(alias)) => {
                    Some((column.clone(), alias.clone()))
                }
                _ => None,
            })
            .collect();
        let order_by = order_by
            .map(|clause| {
                let mut clause = clause.clone();
                for key in &mut clause.items {
                    self.substitute_horizontal(&mut key.expression, &mut plan, &mut columns)?;
                    if let ast::Expression::Variable(column) = &key.expression
                        && let Some(alias) = returned.get(column)
                    {
                        key.expression = ast::Expression::Variable(alias.clone());
                    }
                }
                Ok::<_, Error>(clause)
            })
            .transpose()?;
        let having = having
            .map(|condition| {
                let mut condition = condition.clone();
                self.substitute_horizontal(&mut condition, &mut plan, &mut columns)?;
                Ok::<_, Error>(condition)
            })
            .transpose()?;
        Ok(WithoutHorizontalAggregates {
            items: taken,
            order_by,
            having,
            plan,
        })
    }

    /// Replaces each horizontal aggregate in `expr` (see
    /// [`take_horizontal_aggregates`](Self::take_horizontal_aggregates)) by
    /// the column a [`HorizontalAggregateOp`] on `plan` computes it into.
    /// Returns whether `expr` changed.
    fn substitute_horizontal(
        &self,
        expr: &mut ast::Expression,
        plan: &mut LogicalOperator,
        columns: &mut HashMap<String, String>,
    ) -> Result<bool> {
        self.substitute_horizontal_in_scope(expr, plan, columns, &[])
    }

    /// Horizontal aggregates read the group variable in their lexical scope.
    /// Local binders shadow it; LET aliases may name the same group variable.
    fn substitute_horizontal_in_scope(
        &self,
        expr: &mut ast::Expression,
        plan: &mut LogicalOperator,
        columns: &mut HashMap<String, String>,
        bindings: &[(String, Option<String>)],
    ) -> Result<bool> {
        let group_variable = match &*expr {
            ast::Expression::FunctionCall { name, args, .. } if is_aggregate_function(name) => {
                match args.first() {
                    Some(ast::Expression::PropertyAccess { variable, property }) => {
                        let variable = bindings
                            .iter()
                            .rev()
                            .find(|(name, _)| name == variable)
                            .map_or_else(|| Some(variable.clone()), |(_, target)| target.clone());
                        variable
                            .filter(|variable| {
                                self.group_list_variables.borrow().contains_key(variable)
                                    && binds_edge_list(plan, variable)
                            })
                            .map(|variable| (variable, property.clone()))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some((list_column, property)) = group_variable {
            // Canonicalize a LET alias before deduplicating the aggregate, so
            // two local aliases with the same name cannot share a wrong column.
            let mut canonical = expr.clone();
            if let ast::Expression::FunctionCall { args, .. } = &mut canonical
                && let Some(ast::Expression::PropertyAccess { variable, .. }) = args.first_mut()
            {
                variable.clone_from(&list_column);
            }
            let Some(aggregate) = self.try_extract_aggregate(&canonical, &None)? else {
                return Ok(false);
            };
            if aggregate.expression2.is_some() {
                return Err(Error::from(QueryError::new(
                    QueryErrorKind::Unsupported,
                    format!(
                        "a binary set function over the group variable '{list_column}' is not \
                         supported"
                    ),
                )));
            }
            let text = crate::query::planner::common::aggregate_column_name(&aggregate);
            let column = match columns.get(&text) {
                Some(column) => column.clone(),
                None => {
                    let column = self.names.next("_horizontal_");
                    let input = std::mem::replace(plan, LogicalOperator::Empty);
                    *plan = LogicalOperator::HorizontalAggregate(HorizontalAggregateOp {
                        list_column,
                        entity_kind: EntityKind::Edge,
                        function: aggregate.function,
                        distinct: aggregate.distinct,
                        percentile: aggregate.percentile,
                        separator: aggregate.separator,
                        property,
                        alias: column.clone(),
                        input: Box::new(input),
                    });
                    columns.insert(text, column.clone());
                    column
                }
            };
            *expr = ast::Expression::Variable(column);
            return Ok(true);
        }
        let mut changed = false;
        let mut substitute = |child: &mut ast::Expression| {
            self.substitute_horizontal_in_scope(child, plan, columns, bindings)
        };
        match expr {
            ast::Expression::FunctionCall { args, .. } | ast::Expression::List(args) => {
                for arg in args {
                    changed |= substitute(arg)?;
                }
            }
            ast::Expression::Binary { left, right, .. }
            | ast::Expression::IndexAccess {
                base: left,
                index: right,
            } => {
                changed |= substitute(left)?;
                changed |= substitute(right)?;
            }
            ast::Expression::Unary { operand, .. } => {
                changed |= substitute(operand)?;
            }
            ast::Expression::MapAccess { base, .. } => {
                changed |= substitute(base)?;
            }
            ast::Expression::SliceAccess { base, start, end } => {
                changed |= substitute(base)?;
                for bound in [start, end].into_iter().flatten() {
                    changed |= substitute(bound)?;
                }
            }
            ast::Expression::Map(entries) => {
                for (_, value) in entries {
                    changed |= substitute(value)?;
                }
            }
            ast::Expression::Case {
                input,
                whens,
                else_clause,
            } => {
                if let Some(input) = input {
                    changed |= substitute(input)?;
                }
                for (condition, result) in whens {
                    changed |= substitute(condition)?;
                    changed |= substitute(result)?;
                }
                if let Some(else_clause) = else_clause {
                    changed |= substitute(else_clause)?;
                }
            }
            ast::Expression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => {
                changed |= substitute(list_expr)?;
                let mut bindings = bindings.to_vec();
                bindings.push((variable.clone(), None));
                if let Some(filter) = filter_expr {
                    changed |=
                        self.substitute_horizontal_in_scope(filter, plan, columns, &bindings)?;
                }
                changed |=
                    self.substitute_horizontal_in_scope(map_expr, plan, columns, &bindings)?;
            }
            ast::Expression::ListPredicate {
                variable,
                list_expr,
                predicate,
                ..
            } => {
                changed |= substitute(list_expr)?;
                let mut bindings = bindings.to_vec();
                bindings.push((variable.clone(), None));
                changed |=
                    self.substitute_horizontal_in_scope(predicate, plan, columns, &bindings)?;
            }
            ast::Expression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                changed |= substitute(initial)?;
                changed |= substitute(list)?;
                let mut bindings = bindings.to_vec();
                bindings.push((accumulator.clone(), None));
                bindings.push((variable.clone(), None));
                changed |=
                    self.substitute_horizontal_in_scope(expression, plan, columns, &bindings)?;
            }
            ast::Expression::LetIn {
                bindings: let_bindings,
                body,
            } => {
                for (_, value) in let_bindings.iter_mut() {
                    changed |= substitute(value)?;
                }
                // Each binding reads the enclosing scope, just as the normal
                // expression translator does, rather than preceding bindings.
                let mut body_bindings = bindings.to_vec();
                for (name, value) in let_bindings {
                    let target = match value {
                        ast::Expression::Variable(variable) => bindings
                            .iter()
                            .rev()
                            .find(|(name, _)| name.as_str() == variable.as_str())
                            .map_or_else(|| Some(variable.clone()), |(_, target)| target.clone()),
                        _ => None,
                    };
                    body_bindings.push((name.clone(), target));
                }
                changed |=
                    self.substitute_horizontal_in_scope(body, plan, columns, &body_bindings)?;
            }
            ast::Expression::Literal(_)
            | ast::Expression::Variable(_)
            | ast::Expression::Parameter(_)
            | ast::Expression::PropertyAccess { .. }
            | ast::Expression::ExistsSubquery { .. }
            | ast::Expression::CountSubquery { .. }
            | ast::Expression::ValueSubquery { .. } => {}
        }
        Ok(changed)
    }

    /// Extracts aggregate and group-by expressions from RETURN items.
    ///
    /// Returns `(aggregates, group_by, post_return)`. The Aggregate operator
    /// outputs its grouping keys first, then its aggregates, named by alias or
    /// [`aggregate_column_name`](crate::query::planner::common::aggregate_column_name).
    /// `post_return` reads that output as the items ask for, always: it reads
    /// node and edge ids back as nodes and edges (without it, `RETURN n,
    /// count(n)` gave `n`'s id), unwraps a wrapped aggregate (`count(n) > 0 AS
    /// exists`), renames, restores the item order, and leaves out GROUP BY keys
    /// that are not returned. The keys that have a subquery go to
    /// `subqueries`.
    pub(super) fn extract_aggregates_and_groups(
        &self,
        items: &[ast::ReturnItem],
        input: &mut LogicalOperator,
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
                aggregates.push(agg_expr);
                post_return_items.push(ReturnItem {
                    expression: LogicalExpression::Variable(column),
                    alias: item.alias.clone(),
                });
            } else if contains_aggregate(&item.expression) {
                // Wrapped aggregate (e.g. `count(n) > 0 AS exists`,
                // or `sum(a) + count(b)` with multiple aggregates).

                let substitute = self.extract_wrapped_aggregates(
                    &item.expression,
                    &mut agg_counter,
                    &mut aggregates,
                    input,
                )?;
                // Unaliased, the column is named after the written expression
                // (`sum(n.v) + 1`), not the substitute (`_agg_0 + 1`).
                let alias = item.alias.clone().or_else(|| {
                    self.translate_expression(&item.expression)
                        .ok()
                        .map(|expr| crate::query::planner::common::expression_to_string(&expr))
                });
                post_return_items.push(ReturnItem {
                    expression: substitute,
                    alias,
                });
            } else {
                // Non-aggregate expression: group-by key.
                // The Aggregate operator names its output columns using
                // expression_to_string, so the post-Return must reference
                // those column names (not the raw property expression).
                // Keys come first in the Aggregate's output; the post-Return
                // restores the item order.
                let expr = self.translate_expression(&item.expression)?;
                let name = subqueries.column_name(item.alias.as_ref(), &expr);
                let key = subqueries.take(expr);
                post_return_items.push(ReturnItem {
                    expression: crate::query::translators::common::group_key_reference(&key),
                    alias: name,
                });
                group_by.push(key);
            }
        }

        Ok((aggregates, group_by, post_return_items))
    }

    /// The grouping keys of the explicit `GROUP BY` `group_by` of the RETURN
    /// list `items`, whose rows come from `plan`.
    ///
    /// In ISO GQL a grouping element is a name: `<grouping element> ::=
    /// <binding variable reference>` (ISO/IEC 39075:2024 <group by clause>).
    /// Grafeo also takes an expression over the incoming variables (`GROUP BY
    /// c.name`), as Microsoft Fabric does. A name that is the alias of a
    /// RETURN item groups by that item's value (`RETURN c.id AS cityId ...
    /// GROUP BY cityId`, Fabric's documented example), also where an incoming
    /// variable has that name (14.11 SR 10 a, GR 3 a); any other name, and
    /// every expression, reads the incoming variables. A key that repeats an
    /// earlier one is left out, and one that has a subquery goes to
    /// `subqueries`.
    ///
    /// # Errors
    ///
    /// Returns a semantic error for the alias of an aggregate (it is computed
    /// per group, so it is no key), for an alias that also names an incoming
    /// variable which another RETURN item reads (that item would read the
    /// group's value there; one that is a key by its own alias has its value
    /// per row, before the grouping), and for an alias inside an expression (an
    /// alias stands for its item's value only on its own).
    pub(super) fn translate_group_by(
        &self,
        group_by: &[ast::Expression],
        items: &[ast::ReturnItem],
        plan: &LogicalOperator,
        subqueries: &mut SubqueryKeys<'_>,
    ) -> Result<Vec<LogicalExpression>> {
        let incoming = plan.bound_variables(None);
        let is_incoming = |name: &str| incoming.as_ref().is_some_and(|names| names.contains(name));
        // The item an alias names, unless the item returns the variable of
        // that name (`RETURN c AS c`), which reads the same either way.
        let aliased = |name: &str| {
            items.iter().find(|item| {
                item.alias.as_deref() == Some(name)
                    && !matches!(&item.expression, ast::Expression::Variable(v) if v == name)
            })
        };
        // Whether an item reads the variable `name`, also in a subquery (one that
        // cannot be read here may).
        let reads = |item: &ast::ReturnItem, name: &str| -> Result<bool> {
            let expression = self.translate_expression(&item.expression)?;
            let mut names = HashSet::new();
            collect_expression_variables(&expression, &mut names);
            Ok(names.contains(name)
                || super::super::common::subquery_reads(&expression)
                    .is_none_or(|names| names.contains(name)))
        };
        let is_key = |item: &ast::ReturnItem| {
            group_by.iter().any(|key| {
                matches!(key, ast::Expression::Variable(name) if item.alias.as_ref() == Some(name))
            })
        };
        let mut keys = Vec::new();
        let mut key_texts = HashSet::new();
        for element in group_by {
            let key = match element {
                ast::Expression::Variable(name) => match aliased(name) {
                    Some(item) if contains_aggregate(&item.expression) => {
                        return Err(grouping_error(format!(
                            "GROUP BY {name}: '{name}' is the alias of an aggregate, which is \
                             computed per group, so it cannot be a grouping key"
                        )));
                    }
                    Some(item) => {
                        if is_incoming(name) {
                            for other in items.iter().filter(|other| !is_key(other)) {
                                if reads(other, name)? {
                                    return Err(grouping_error(format!(
                                        "GROUP BY {name} is ambiguous: it groups by the RETURN \
                                         item with the alias '{name}', and another RETURN item \
                                         reads the variable '{name}' of the grouped rows; give \
                                         the first item another alias"
                                    )));
                                }
                            }
                        }
                        self.translate_expression(&item.expression)?
                    }
                    None => self.translate_expression(element)?,
                },
                _ => {
                    let key = self.translate_expression(element)?;
                    let mut names = HashSet::new();
                    collect_expression_variables(&key, &mut names);
                    if let Some(alias) = names
                        .iter()
                        .filter(|name| aliased(name).is_some() && !is_incoming(name))
                        .min()
                    {
                        return Err(grouping_error(format!(
                            "GROUP BY {}: '{alias}' is an alias of the RETURN list, which a \
                             grouping key names only on its own (GROUP BY {alias})",
                            crate::query::planner::common::expression_to_string(&key)
                        )));
                    }
                    key
                }
            };
            let key = subqueries.take(key);
            if key_texts.insert(crate::query::planner::common::expression_to_string(&key)) {
                keys.push(key);
            }
        }
        Ok(keys)
    }

    /// Makes the items of the RETURN list `items`, grouped by the explicit
    /// `keys`, read the output of the Aggregate. `post_return` holds what
    /// [`extract_aggregates_and_groups`](Self::extract_aggregates_and_groups)
    /// made of them (one item each, in order), and `aggregates` are their
    /// aggregates; `subqueries` are the keys that have a subquery, and `plan`
    /// gives the grouped rows.
    ///
    /// The result has one row per group, so an item may read the grouping
    /// keys, the aggregates and constants, which have one value per group:
    /// a key itself (`p.name` for `GROUP BY p.name`, or through its alias),
    /// an expression over the keys (`p.name` or `upper(p.name)` for `GROUP BY
    /// p`, `count(*) + p.age`), as Neo4j's Cypher 25 `GROUP BY` and SQL's
    /// functionally dependent columns do, or a constant (`3 AS three`). Each
    /// such item is rewritten to read the key columns. A `CALL` body's import
    /// has one value per call, so an item may read it too: this returns the
    /// imports the items read, which the Aggregate's output must have back
    /// (see `with_imports`) before the items read it.
    ///
    /// # Errors
    ///
    /// Returns a semantic error naming the first item that reads another
    /// variable of the grouped rows outside an aggregate: it has a value per
    /// grouped row, not per group.
    pub(super) fn resolve_grouped_items(
        &self,
        items: &[ast::ReturnItem],
        post_return: &mut [ReturnItem],
        keys: &[LogicalExpression],
        aggregates: &[AggregateExpr],
        subqueries: &SubqueryKeys<'_>,
        plan: &LogicalOperator,
    ) -> Result<Vec<String>> {
        let scope = HavingScope::new(keys, None);
        let key_texts: Vec<String> = keys
            .iter()
            .map(crate::query::planner::common::expression_to_string)
            .collect();
        let aggregate_columns: HashSet<&str> = aggregates
            .iter()
            .filter_map(|aggregate| aggregate.alias.as_deref())
            .collect();
        let kept = |name: &str| {
            key_texts.iter().any(|key| key == name) || self.call_imports.contains(name)
        };
        let mut imports_read = Vec::new();
        for (item, returned) in items.iter().zip(post_return.iter_mut()) {
            // A key or a direct aggregate already reads its column.
            if let LogicalExpression::Variable(column) = &returned.expression
                && (key_texts.contains(column) || aggregate_columns.contains(column.as_str()))
            {
                continue;
            }
            // A wrapped aggregate reads its aggregates' columns already.
            let expression = if contains_aggregate(&item.expression) {
                returned.expression.clone()
            } else {
                let expression = self.translate_expression(&item.expression)?;
                returned.alias.get_or_insert_with(|| {
                    crate::query::planner::common::expression_to_string(&expression)
                });
                expression
            };
            let resolved = scope.resolve(subqueries.resolve(expression));
            let mut names = grouped_subquery_reads(&resolved, &kept, || {
                plan.bound_variables(self.call_scope.borrow().as_ref())
            });
            collect_expression_variables(&resolved, &mut names);
            let mut read: Vec<&String> = names
                .iter()
                .filter(|name| self.call_imports.contains(name) && !imports_read.contains(*name))
                .collect();
            read.sort();
            imports_read.extend(read.into_iter().cloned());
            if let Some(name) = names
                .iter()
                .filter(|name| {
                    !key_texts.contains(*name)
                        && !aggregate_columns.contains(name.as_str())
                        && !self.call_imports.contains(name)
                })
                .min()
            {
                let written = self.translate_expression(&item.expression).map_or_else(
                    |_| returned.alias.clone().unwrap_or_default(),
                    |expression| crate::query::planner::common::expression_to_string(&expression),
                );
                // An aggregate's text drops its `*` (`count()`): name such an
                // item by its alias.
                let item_text = match &item.alias {
                    Some(alias) if contains_aggregate(&item.expression) => alias.clone(),
                    Some(alias) => format!("{written} AS {alias}"),
                    None => written,
                };
                return Err(grouping_error(format!(
                    "RETURN item {item_text} reads {name}, which is not a grouping key: with \
                     GROUP BY {}, a RETURN item may read the grouping keys, aggregates and \
                     constants, which have one value per group; add {name} to GROUP BY or \
                     aggregate it{}",
                    subqueries.texts(keys),
                    if crate::query::plan::has_subquery(&resolved) {
                        " (a subquery is a grouping key when GROUP BY repeats it with the \
                         same names, or has its alias)"
                    } else {
                        ""
                    }
                )));
            }
            returned.expression = resolved;
        }
        Ok(imports_read)
    }

    /// Checks that the subqueries of the `HAVING` condition `having`, which
    /// reads the output of the Aggregate of the rows of `plan` by `keys`,
    /// read no variable of those rows that is not a grouping key, and gives
    /// the imports of a `CALL` body the condition reads that are no column of
    /// that output, whose `aggregates` these are: it must have them back (see
    /// `with_imports`) before the condition reads them.
    ///
    /// # Errors
    ///
    /// Returns a semantic error naming such a variable: it has a value per
    /// grouped row, not per group.
    pub(super) fn check_having_subqueries(
        &self,
        having: &LogicalExpression,
        keys: &[LogicalExpression],
        aggregates: &[AggregateExpr],
        subqueries: &SubqueryKeys<'_>,
        plan: &LogicalOperator,
    ) -> Result<Vec<String>> {
        let is_key = |name: &str| {
            keys.iter()
                .any(|key| crate::query::planner::common::expression_to_string(key) == name)
        };
        let is_aggregate = |name: &str| {
            aggregates
                .iter()
                .any(|aggregate| aggregate.alias.as_deref() == Some(name))
        };
        let kept =
            |name: &str| is_key(name) || is_aggregate(name) || self.call_imports.contains(name);
        let mut names = grouped_subquery_reads(having, &kept, || {
            plan.bound_variables(self.call_scope.borrow().as_ref())
        });
        if let Some(name) = names.iter().filter(|name| !kept(name)).min() {
            return Err(grouping_error(format!(
                "HAVING reads {name}, which is not a grouping key: the grouping keys are \
                 ({}), and HAVING may read only them, aggregates and constants, which have one \
                 value per group; add {name} to GROUP BY or aggregate it",
                subqueries.texts(keys)
            )));
        }
        collect_expression_variables(having, &mut names);
        let mut imports: Vec<String> = names
            .into_iter()
            .filter(|name| self.call_imports.contains(name) && !is_key(name) && !is_aggregate(name))
            .collect();
        imports.sort();
        Ok(imports)
    }

    /// Extracts all aggregates from a wrapping expression, assigning each a
    /// unique synthetic alias via `agg_counter`. Extracted aggregates are
    /// pushed to `aggregates_out`. Returns the substituted expression with
    /// aggregate positions replaced by variable references.
    pub(super) fn extract_wrapped_aggregates(
        &self,
        expr: &ast::Expression,
        agg_counter: &mut u32,
        aggregates_out: &mut Vec<AggregateExpr>,
        input: &mut LogicalOperator,
    ) -> Result<LogicalExpression> {
        let mut rewritten = expr.clone();
        self.substitute_aggregate_calls(
            &mut rewritten,
            &mut AggregateExtraction {
                counter: agg_counter,
                aggregates: aggregates_out,
                input,
                let_scopes: Vec::new(),
            },
            &[],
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
        extraction: &mut AggregateExtraction<'_>,
        bindings: &[AggregateLetBinding],
        locals: &[(String, String)],
        mode: AggregateSubstitutionMode,
    ) -> Result<()> {
        let take_aggregates = matches!(mode, AggregateSubstitutionMode::Scalar);
        if take_aggregates
            && matches!(expr, ast::Expression::FunctionCall { name, .. } if is_aggregate_function(name))
        {
            if let ast::Expression::FunctionCall { args, .. } = expr {
                for arg in args {
                    if let Some(name) = self.aggregate_local_origin(arg, bindings, locals)? {
                        return Err(Error::from(QueryError::new(
                            QueryErrorKind::Semantic,
                            format!("Aggregate cannot read locally bound variable '{name}'"),
                        )));
                    }
                    // Validate lexical origins before normalizing the logical
                    // input with the shared scalar LET inliner.
                    self.substitute_aggregate_calls(
                        arg,
                        extraction,
                        bindings,
                        locals,
                        AggregateSubstitutionMode::Argument {
                            crosses_local_binding: !locals.is_empty() || !bindings.is_empty(),
                        },
                    )?;
                }
            }
            while self
                .names
                .is_written(&format!("_agg_{}", extraction.counter))
            {
                *extraction.counter += 1;
            }
            let alias = format!("_agg_{}", extraction.counter);
            if let Some(mut aggregate) = self.try_extract_aggregate(expr, &Some(alias.clone()))? {
                for argument in aggregate
                    .expression
                    .iter_mut()
                    .chain(&mut aggregate.expression2)
                {
                    *argument = self.resolve_aggregate_input(
                        argument.clone(),
                        &extraction.let_scopes,
                        extraction.input,
                    )?;
                }
                *extraction.counter += 1;
                extraction.aggregates.push(aggregate);
                *expr = ast::Expression::Variable(alias);
                return Ok(());
            }
        }
        let mut substitute = |child: &mut ast::Expression| {
            self.substitute_aggregate_calls(child, extraction, bindings, locals, mode)
        };
        match expr {
            ast::Expression::Variable(name)
            | ast::Expression::PropertyAccess { variable: name, .. } => {
                if let Some(binding) = bindings.iter().rev().find(|binding| binding.name == *name) {
                    if take_aggregates {
                        binding.used.set(true);
                    } else if let Some(outer_scope) = binding.outer_scope {
                        // Validate opaque dependencies before a projected input
                        // can hide them. Do not substitute aliases in the AST.
                        self.substitute_aggregate_calls(
                            &mut binding.value.clone(),
                            extraction,
                            &bindings[..outer_scope],
                            locals,
                            mode,
                        )?;
                    }
                }
            }
            ast::Expression::MapAccess { base, .. } => {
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
                list_expr,
                filter_expr,
                map_expr,
            } => {
                substitute(list_expr)?;
                let mut bindings = bindings.to_vec();
                let mut locals = locals.to_vec();
                *variable = self.aggregate_local_binding(variable, &mut bindings, &mut locals);
                if let Some(filter) = filter_expr {
                    self.substitute_aggregate_calls(filter, extraction, &bindings, &locals, mode)?;
                }
                self.substitute_aggregate_calls(map_expr, extraction, &bindings, &locals, mode)?;
            }
            ast::Expression::ListPredicate {
                variable,
                list_expr,
                predicate,
                ..
            } => {
                substitute(list_expr)?;
                let mut bindings = bindings.to_vec();
                let mut locals = locals.to_vec();
                *variable = self.aggregate_local_binding(variable, &mut bindings, &mut locals);
                self.substitute_aggregate_calls(predicate, extraction, &bindings, &locals, mode)?;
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
                let mut bindings = bindings.to_vec();
                let mut locals = locals.to_vec();
                *accumulator =
                    self.aggregate_local_binding(accumulator, &mut bindings, &mut locals);
                *variable = self.aggregate_local_binding(variable, &mut bindings, &mut locals);
                self.substitute_aggregate_calls(expression, extraction, &bindings, &locals, mode)?;
            }
            ast::Expression::LetIn {
                bindings: let_bindings,
                body,
            } => {
                // Evaluate every value in the enclosing scope, before any of
                // this LET's names bind. Aggregate input aliases additionally
                // record whether that value originated in a local scope.
                let used_before: Vec<_> =
                    bindings.iter().map(|binding| binding.used.get()).collect();
                let mut lexical = Vec::with_capacity(let_bindings.len());
                for (name, value) in let_bindings.iter_mut() {
                    self.substitute_aggregate_calls(value, extraction, bindings, locals, mode)?;
                    lexical.push(AggregateLetBinding {
                        name: name.clone(),
                        value: value.clone(),
                        outer_scope: Some(bindings.len()),
                        local_origin: self.aggregate_local_origin(value, bindings, locals)?,
                        used: std::rc::Rc::new(std::cell::Cell::new(false)),
                    });
                }
                // A value of a binding used only by an aggregate does not
                // itself become a scalar read of an enclosing LET binding.
                for (binding, used) in bindings.iter().zip(used_before) {
                    binding.used.set(used);
                }
                extraction.let_scopes.push(AggregateInputScope {
                    bindings: lexical
                        .iter()
                        .map(|binding| {
                            Ok((
                                binding.name.clone(),
                                self.translate_expression(&binding.value)?,
                            ))
                        })
                        .collect::<Result<_>>()?,
                    projected: std::cell::RefCell::new(HashMap::new()),
                });
                let mut enclosing = bindings.to_vec();
                enclosing.extend(lexical.iter().cloned());
                self.substitute_aggregate_calls(body, extraction, &enclosing, locals, mode)?;
                extraction.let_scopes.pop();
                if take_aggregates {
                    // A binding read only by an extracted aggregate is no longer
                    // a scalar input: retaining it could read an ungrouped column.
                    lexical.retain(|binding| binding.used.get());
                    for binding in &mut lexical {
                        self.substitute_aggregate_calls(
                            &mut binding.value,
                            extraction,
                            bindings,
                            locals,
                            mode,
                        )?;
                    }
                    *let_bindings = lexical
                        .into_iter()
                        .map(|binding| (binding.name, binding.value))
                        .collect();
                }
            }
            ast::Expression::ExistsSubquery { .. }
            | ast::Expression::CountSubquery { .. }
            | ast::Expression::ValueSubquery { .. } => {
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
                // The nested query owns its scope. Keep enclosing scalar LET
                // values available without attempting to rename its query AST.
                if take_aggregates {
                    for binding in bindings {
                        binding.used.set(true);
                    }
                }
            }
            ast::Expression::Literal(_) | ast::Expression::Parameter(_) => {}
        }
        Ok(())
    }

    /// Resolve input aliases with the scalar LET inliner. Volatile or opaque
    /// values are projected once per binding, before the Aggregate, so distinct
    /// argument expressions share one evaluation and retain lexical scope.
    fn resolve_aggregate_input(
        &self,
        mut expression: LogicalExpression,
        scopes: &[AggregateInputScope],
        input: &mut LogicalOperator,
    ) -> Result<LogicalExpression> {
        for (index, scope) in scopes.iter().enumerate().rev() {
            let mut reads = HashSet::new();
            collect_expression_variables(&expression, &mut reads);
            let mut bindings: Vec<_> = scope
                .bindings
                .iter()
                .filter(|(name, _)| reads.contains(name))
                .cloned()
                .collect();
            for (name, value) in &mut bindings {
                if !reads.contains(name)
                    || inline_let_expression(value.clone(), &[], &HashSet::new(), true).is_some()
                {
                    continue;
                }
                let cached = scope.projected.borrow().get(name).cloned();
                let alias = match cached {
                    Some(alias) => alias,
                    None => {
                        // A simultaneous value excludes its own frame. Earlier
                        // frames reuse their caches, including volatile aliases.
                        let value =
                            self.resolve_aggregate_input(value.clone(), &scopes[..index], input)?;
                        let alias = self.names.next("_aggregate_input_");
                        let previous = std::mem::replace(input, LogicalOperator::Empty);
                        *input = LogicalOperator::Project(ProjectOp {
                            projections: vec![Projection {
                                expression: value,
                                alias: Some(alias.clone()),
                            }],
                            pass_through_input: true,
                            input: Box::new(previous),
                        });
                        scope
                            .projected
                            .borrow_mut()
                            .insert(name.clone(), alias.clone());
                        alias
                    }
                };
                *value = LogicalExpression::Variable(alias);
            }
            expression = self.substitute_let_bindings(expression, &bindings)?;
        }
        Ok(expression)
    }

    /// Resolve an argument's original lexical origin before expanding aliases.
    /// The normal variable collector removes names bound inside the argument.
    fn aggregate_local_origin(
        &self,
        expr: &ast::Expression,
        bindings: &[AggregateLetBinding],
        locals: &[(String, String)],
    ) -> Result<Option<String>> {
        let mut reads = HashSet::new();
        collect_expression_variables(&self.translate_expression(expr)?, &mut reads);
        let mut reads: Vec<_> = reads.into_iter().collect();
        reads.sort();
        for name in reads {
            if let Some(binding) = bindings.iter().rev().find(|binding| binding.name == name) {
                if let Some(origin) = &binding.local_origin {
                    return Ok(Some(origin.clone()));
                }
            } else if let Some((original, _)) = locals.iter().find(|(_, local)| *local == name) {
                return Ok(Some(original.clone()));
            }
        }
        Ok(None)
    }

    fn aggregate_local_binding(
        &self,
        name: &str,
        bindings: &mut Vec<AggregateLetBinding>,
        locals: &mut Vec<(String, String)>,
    ) -> String {
        let name = name.to_string();
        bindings.push(AggregateLetBinding {
            name: name.clone(),
            value: ast::Expression::Variable(name.clone()),
            outer_scope: None,
            local_origin: Some(name.clone()),
            used: std::rc::Rc::new(std::cell::Cell::new(false)),
        });
        locals.push((name.clone(), name.clone()));
        name
    }

    /// Tries to extract an aggregate expression from an AST expression.
    pub(super) fn try_extract_aggregate(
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
                if let Some(func) = AggregateFunction::from_name(name) {
                    crate::query::functions::check_aggregate_call(name, func, args.len())?;
                    let agg_expr = if args.is_empty() {
                        // COUNT(*) case
                        AggregateExpr {
                            function: func,
                            expression: None,
                            expression2: None,
                            distinct: *distinct,
                            alias: alias.clone(),
                            percentile: None,
                            separator: None,
                            keep_nulls: false,
                        }
                    } else {
                        // COUNT(x), SUM(x), etc.
                        // For COUNT with an expression, use CountNonNull to ensure we fetch values
                        let actual_func = if func == AggregateFunction::Count {
                            AggregateFunction::CountNonNull
                        } else {
                            func
                        };
                        // The percentile, as written; the planner evaluates it.
                        let percentile = if matches!(
                            actual_func,
                            AggregateFunction::PercentileDisc | AggregateFunction::PercentileCont
                        ) && args.len() >= 2
                        {
                            Some(self.translate_expression(&args[1])?)
                        } else {
                            None
                        };
                        // Extract second argument for binary set functions
                        let expression2 = if is_binary_set_function(actual_func) && args.len() >= 2
                        {
                            Some(self.translate_expression(&args[1])?)
                        } else {
                            None
                        };
                        // Extract separator for LISTAGG / GROUP_CONCAT
                        let upper_name = name.to_uppercase();
                        let separator = if actual_func == AggregateFunction::GroupConcat {
                            if args.len() >= 2 {
                                // Second argument is the separator string
                                if let ast::Expression::Literal(ast::Literal::String(s)) = &args[1]
                                {
                                    Some(s.clone())
                                } else if upper_name == "LISTAGG" {
                                    Some(",".to_string())
                                } else {
                                    None // GROUP_CONCAT default (space) handled in AggregateState
                                }
                            } else if upper_name == "LISTAGG" {
                                Some(",".to_string()) // ISO GQL default for LISTAGG
                            } else {
                                None // GROUP_CONCAT default (space) handled in AggregateState
                            }
                        } else {
                            None
                        };
                        AggregateExpr {
                            function: actual_func,
                            expression: Some(self.translate_expression(&args[0])?),
                            expression2,
                            distinct: *distinct,
                            alias: alias.clone(),
                            percentile,
                            separator,
                            keep_nulls: false,
                        }
                    };
                    Ok(Some(agg_expr))
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }
}

/// A semantic error of a grouping query (see `translate_group_by`).
fn grouping_error(message: String) -> Error {
    Error::from(QueryError::new(QueryErrorKind::Semantic, message))
}

/// Whether the rows of `plan` hold `variable` as the edge list of a quantified
/// edge pattern (a group variable): the nearest clause that binds the name is
/// such a pattern, or passes its list on unchanged (`WITH b, e`). A later
/// pattern, UNWIND or WITH that binds the name to something else hides it.
fn binds_edge_list(plan: &LogicalOperator, variable: &str) -> bool {
    let named = |name: &Option<String>| name.as_deref() == Some(variable);
    match plan {
        LogicalOperator::Expand(expand) if named(&expand.edge_variable) => {
            !expand.binds_one_edge()
        }
        LogicalOperator::ShortestPath(search) if named(&search.edge_variable) => {
            search.quantified
        }
        LogicalOperator::ShortestPath(search)
            if search.steps.iter().any(|step| named(&step.edge_variable)) =>
        {
            search
                .steps
                .iter()
                .any(|step| named(&step.edge_variable) && step.quantified)
        }
        LogicalOperator::Project(project) => {
            match project
                .projections
                .iter()
                .find(|projection| match (&projection.alias, &projection.expression) {
                    (Some(alias), _) => alias == variable,
                    (None, LogicalExpression::Variable(name)) => name == variable,
                    _ => false,
                }) {
                Some(projection) => {
                    matches!(&projection.expression, LogicalExpression::Variable(name) if name == variable)
                        && binds_edge_list(&project.input, variable)
                }
                None => project.pass_through_input && binds_edge_list(&project.input, variable),
            }
        }
        LogicalOperator::Return(ret) => ret.items.iter().any(|item| {
            matches!(&item.expression, LogicalExpression::Variable(name) if name == variable || name == "*")
                && item.alias.as_deref().is_none_or(|alias| alias == variable)
        }) && binds_edge_list(&ret.input, variable),
        LogicalOperator::Aggregate(aggregate) => {
            aggregate.group_by.iter().any(
                |key| matches!(key, LogicalExpression::Variable(name) if name == variable),
            ) && binds_edge_list(&aggregate.input, variable)
        }
        LogicalOperator::NodeScan(scan) if scan.variable == variable => false,
        LogicalOperator::Unwind(unwind) if unwind.variable == variable => false,
        LogicalOperator::Bind(bind) if bind.variable == variable => false,
        other => other
            .children()
            .into_iter()
            .any(|child| binds_edge_list(child, variable)),
    }
}

/// A RETURN or WITH clause whose horizontal aggregates are computed by its
/// input `plan` (see `GqlTranslator::take_horizontal_aggregates`): its
/// items, ORDER BY and HAVING read their columns instead.
pub(super) struct WithoutHorizontalAggregates {
    /// The items of the clause.
    pub(super) items: Vec<ast::ReturnItem>,
    /// The ORDER BY of the clause.
    pub(super) order_by: Option<ast::OrderByClause>,
    /// The HAVING condition of the clause.
    pub(super) having: Option<ast::Expression>,
    /// The input of the clause, with the horizontal aggregates.
    pub(super) plan: LogicalOperator,
}

/// Checks if an AST expression contains an aggregate function call.
pub(super) fn contains_aggregate(expr: &ast::Expression) -> bool {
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
        ast::Expression::MapAccess { base, .. } => contains_aggregate(base),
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
            list_expr,
            filter_expr,
            map_expr,
            ..
        } => {
            contains_aggregate(list_expr)
                || filter_expr.as_deref().is_some_and(contains_aggregate)
                || contains_aggregate(map_expr)
        }
        ast::Expression::ListPredicate {
            list_expr,
            predicate,
            ..
        } => contains_aggregate(list_expr) || contains_aggregate(predicate),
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
        ast::Expression::LetIn { bindings, body } => {
            bindings.iter().any(|(_, value)| contains_aggregate(value)) || contains_aggregate(body)
        }
        ast::Expression::Literal(_)
        | ast::Expression::Variable(_)
        | ast::Expression::Parameter(_)
        | ast::Expression::PropertyAccess { .. }
        | ast::Expression::ExistsSubquery { .. }
        | ast::Expression::CountSubquery { .. }
        | ast::Expression::ValueSubquery { .. } => false,
    }
}
