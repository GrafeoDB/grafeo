//! What an ORDER BY after a WITH or an aggregating RETURN reads.
//!
//! As openCypher's ORDER BY does (and Grafeo's Cypher, see `SortScope` in
//! translators/cypher.rs): after a WITH that neither aggregates nor is
//! DISTINCT, a sort key reads the WITH's columns and the variables of its
//! input; after an aggregating or DISTINCT one, and after an aggregating
//! RETURN, only the clause's columns, where a key that repeats a returned
//! expression (`max(a.age)`, `a.name`) reads its column.

use super::GqlTranslator;
use super::aggregate::contains_aggregate;
use crate::query::functions::resolve_call;
use crate::query::plan::{LogicalExpression, LogicalOperator, SortKey};
use crate::query::sort_by_column::read_columns_first;
use crate::query::translators::common::{
    ProjectedColumn, check_sort_reads_projection, collect_expression_variables,
    is_aggregate_function, subquery_reads, variables_at_sort,
};
use grafeo_adapters::query::gql::ast;
use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use std::collections::HashSet;

/// What a WITH projects, for the ORDER BY statement right after it.
pub(super) struct SortScope {
    /// Whether the WITH aggregates rows.
    pub(super) aggregating: bool,
    /// Whether the WITH is DISTINCT.
    pub(super) distinct: bool,
    /// The items it projects, after its horizontal aggregates are taken out.
    pub(super) items: Vec<ast::ReturnItem>,
}

impl GqlTranslator {
    /// The sort keys of `order_by` after the WITH of `scope`, which `plan` ends
    /// with: plain keys after
    /// one that neither aggregates nor is DISTINCT (the caller keeps the input
    /// variables they read, see `common::sort_keeping_input`), keys that read
    /// its columns after one that does.
    ///
    /// # Errors
    ///
    /// Returns a semantic error for a key that reads a variable or an
    /// aggregate the WITH does not return.
    pub(super) fn sort_keys_after_with(
        &self,
        order_by: &ast::OrderByClause,
        scope: &SortScope,
        plan: &LogicalOperator,
    ) -> Result<Vec<SortKey>> {
        if scope.aggregating || scope.distinct {
            return self.projected_sort_keys(
                order_by,
                &scope.items,
                "WITH",
                scope.aggregating,
                Some(plan),
            );
        }
        order_by
            .items
            .iter()
            .map(|item| self.translate_sort_key(item))
            .collect()
    }

    /// What an ORDER BY reads after the LET of `bindings`, which stands right
    /// after the WITH of `scope`: the names the LET gives and, where the WITH
    /// aggregates or is DISTINCT, its items still. An item whose column has a
    /// new value goes, and one whose expression reads a name with a new value
    /// has only its own name left.
    pub(super) fn sort_scope_after_let(
        &self,
        scope: SortScope,
        bindings: &[(String, ast::Expression)],
    ) -> Result<Option<SortScope>> {
        if !scope.aggregating && !scope.distinct {
            return Ok(None);
        }
        let variable = |name: &str| ast::ReturnItem {
            expression: ast::Expression::Variable(name.to_string()),
            alias: None,
            span: None,
        };
        let given = |name: &String| bindings.iter().any(|(given, _)| given == name);
        let mut items = Vec::with_capacity(scope.items.len() + bindings.len());
        for item in scope.items {
            if item.alias.as_ref().is_some_and(given) {
                continue;
            }
            let expression = self.translate_expression(&item.expression)?;
            let mut read = HashSet::new();
            collect_expression_variables(&expression, &mut read);
            let still_means_it = !read.iter().any(given)
                && subquery_reads(&expression).is_some_and(|read| !read.iter().any(given));
            if still_means_it {
                items.push(item);
            } else if let Some(alias) = &item.alias {
                items.push(variable(alias));
            }
        }
        items.extend(bindings.iter().map(|(name, _)| variable(name)));
        Ok(Some(SortScope { items, ..scope }))
    }

    /// The sort keys of `order_by` after a RETURN or WITH (`clause`) of
    /// `items` that aggregates (`aggregating`) or is DISTINCT: an expression
    /// the clause returns, whole or inside the key (`max(a.age) + 1`), reads
    /// its column. `plan` ends with the clause, `None` before a RETURN that
    /// does not aggregate: its sort still has every variable.
    ///
    /// # Errors
    ///
    /// Returns a semantic error for an aggregate the projection does not
    /// return (its groups are gone) and for a key that reads a variable it
    /// does not return.
    pub(super) fn projected_sort_keys(
        &self,
        order_by: &ast::OrderByClause,
        items: &[ast::ReturnItem],
        clause: &str,
        aggregating: bool,
        plan: Option<&LogicalOperator>,
    ) -> Result<Vec<SortKey>> {
        let mut columns = items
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
            .collect::<Result<Vec<_>>>()?;
        let read = |item: &ast::ReturnItem| {
            if contains_aggregate(&item.expression) {
                return Ok(LogicalExpression::Literal(Value::Null));
            }
            self.translate_expression(&item.expression)
        };
        read_columns_first(
            &mut columns,
            &items.iter().map(read).collect::<Result<Vec<_>>>()?,
        );
        let names: Vec<&str> = columns.iter().map(|column| column.name.as_str()).collect();
        order_by
            .items
            .iter()
            .map(|item| {
                let expression =
                    self.translate_projected_sort_key(&item.expression, &columns, clause, false)?;
                check_sort_reads_projection(
                    &expression,
                    &names,
                    clause,
                    aggregating,
                    || {
                        variables_at_sort(
                            plan?,
                            clause,
                            aggregating,
                            self.call_scope.borrow().as_ref(),
                        )
                    },
                    &self.call_imports,
                )?;
                if aggregating {
                    return Ok(super::sort_key(item, expression));
                }
                let planned =
                    self.translate_projected_sort_key(&item.expression, &columns, clause, true)?;
                Ok(super::sort_key(item, planned))
            })
            .collect()
    }

    /// The text of a projected expression: the name of its column when it
    /// has no alias (an aggregate's own name, `count(DISTINCT n)`), and what
    /// tells it from another one (see `GeneratedNames::identity`).
    fn projection_text(&self, expression: &ast::Expression) -> Result<(String, String)> {
        Ok(match self.try_extract_aggregate(expression, &None)? {
            Some(aggregate) => (
                crate::query::planner::common::aggregate_column_name(&aggregate),
                self.names.aggregate_identity(&aggregate),
            ),
            None => {
                let expression = self.translate_expression(expression)?;
                (
                    crate::query::planner::common::expression_to_string(&expression),
                    self.names.identity(&expression),
                )
            }
        })
    }

    /// Translates an ORDER BY key after a projection (see
    /// [`projected_sort_keys`](Self::projected_sort_keys)). `as_planned`
    /// gives the key the sort reads after a DISTINCT RETURN, where an
    /// unaliased item's column has no name the binder knows: the item's
    /// expression itself, which has the column's value; without it, each such
    /// expression reads its column, as the check of what the key reads needs.
    fn translate_projected_sort_key(
        &self,
        expression: &ast::Expression,
        columns: &[ProjectedColumn],
        clause: &str,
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
                    self.translate_projected_sort_key(left, columns, clause, as_planned)?,
                ),
                op: self.translate_binary_op(*op),
                right: Box::new(
                    self.translate_projected_sort_key(right, columns, clause, as_planned)?,
                ),
            }),
            ast::Expression::Unary { op, operand } => {
                let operand =
                    self.translate_projected_sort_key(operand, columns, clause, as_planned)?;
                Ok(LogicalExpression::Unary {
                    op: self.translate_unary_op(*op),
                    operand: Box::new(operand),
                })
            }
            ast::Expression::FunctionCall {
                name,
                args,
                distinct,
            } if !is_aggregate_function(name) && args.iter().any(contains_aggregate) => {
                resolve_call(
                    name,
                    args.iter()
                        .map(|arg| {
                            self.translate_projected_sort_key(arg, columns, clause, as_planned)
                        })
                        .collect::<Result<_>>()?,
                    *distinct,
                )
            }
            other if contains_aggregate(other) => Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "Invalid use of an aggregating function in ORDER BY: {text} is not an \
                     aggregate the {clause} returns"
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
}
