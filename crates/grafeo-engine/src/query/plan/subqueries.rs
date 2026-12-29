//! The plans an expression's subqueries hold, which the SPARQL translator and both planners
//! read.

use grafeo_common::types::Value;

use super::{LogicalExpression, LogicalOperator};

/// The plans of the `EXISTS` tests in `expression`, at any depth.
pub(crate) fn exists_plans(expression: &LogicalExpression) -> Vec<LogicalOperator> {
    fn found(expression: LogicalExpression, plans: &mut Vec<LogicalOperator>) -> LogicalExpression {
        match expression {
            LogicalExpression::ExistsSubquery(plan) => {
                plans.push(*plan);
                LogicalExpression::Literal(Value::Null)
            }
            other => other.map_children(|child| found(child, plans)),
        }
    }
    let mut plans = Vec::new();
    found(expression.clone(), &mut plans);
    plans
}

/// The bodies of the `EXISTS`, `COUNT` and `VALUE` subqueries in `expression`, but not those in
/// a list expression, which has variables of its own.
pub(crate) fn bodies(expression: &LogicalExpression) -> Vec<LogicalOperator> {
    fn found(expression: LogicalExpression, plans: &mut Vec<LogicalOperator>) -> LogicalExpression {
        match expression {
            LogicalExpression::ExistsSubquery(plan)
            | LogicalExpression::CountSubquery(plan)
            | LogicalExpression::ValueSubquery(plan) => {
                plans.push(*plan);
                LogicalExpression::Literal(Value::Null)
            }
            LogicalExpression::ListComprehension { .. }
            | LogicalExpression::ListPredicate { .. }
            | LogicalExpression::PatternComprehension { .. }
            | LogicalExpression::Reduce { .. } => LogicalExpression::Literal(Value::Null),
            other => other.map_children(|child| found(child, plans)),
        }
    }
    let mut plans = Vec::new();
    found(expression.clone(), &mut plans);
    plans
}
