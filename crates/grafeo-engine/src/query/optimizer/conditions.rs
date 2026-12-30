//! Runs each condition of a pattern where every name it reads is bound.
//!
//! The property map or element `WHERE` of a node stands right above the scan of that node, but
//! may read what the pattern binds later: the `p` of `(x {k: p.k})-[:R]->(p)`. There it read null,
//! and the pattern matched nothing (or, for `p.k IS NULL`, everything): an `OPTIONAL MATCH` gave
//! null for each row, and a `NOT EXISTS` was true for each.

use std::collections::HashSet;

use grafeo_core::execution::operators::value_utils::EqualAcrossKinds;

use super::cycles::calls_without_yield;
use super::delim::holds_triples;
use super::{any_operator, cannot_raise};
use crate::query::limits::{Node, expression_children};
use crate::query::plan::{
    EdgeScanOp, FilterOp, JoinType, LogicalExpression, LogicalOperator, NodeScanOp, add_all,
    has_subquery,
};
use crate::query::planner::lpg::subquery::names_read;

/// The names of the row that a plan runs for, as the body of a subquery does.
#[derive(Clone, Copy)]
struct Row<'a> {
    names: Option<&'a HashSet<String>>,
    /// Whether every subquery in a condition of the plan sees them. Not in the body of a `CALL`:
    /// each `WITH` there passes on the imports it leaves out, so one that the plan does not bind
    /// where the condition stands has ended, as its name got a new value (`WITH 7 AS t`).
    seen: bool,
}

impl<'a> Row<'a> {
    /// The names a subquery sees that the plan around it does not bind.
    fn seen(self) -> Option<&'a HashSet<String>> {
        self.names.filter(|_| self.seen)
    }

    /// The row of the right side of a join: what its subqueries see, `beside`, if known.
    fn or_beside(self, beside: Option<&'a HashSet<String>>) -> Self {
        beside.map_or(self, |names| Self {
            names: Some(names),
            seen: true,
        })
    }
}

/// `op` with each filter that reads a name not bound below it moved above the expand, the path
/// search, the node or edge scan, or the inner or cross join that binds it. A filter that reads only what is bound
/// below it stays, and so does one below any other operator. `row` holds the names of the row
/// that `op` runs for, as the body of a subquery does.
///
/// A name that a subquery of the condition binds is not one it reads (see [`names_read`]): in
/// `MATCH (a) WHERE EXISTS { MATCH (a)-->(b) } MATCH (a)-->(b)` the two `b` are two variables.
pub(crate) fn place_conditions(
    op: LogicalOperator,
    row: Option<&HashSet<String>>,
) -> LogicalOperator {
    let row = Row {
        names: row,
        seen: true,
    };
    place(op, row, &mut HashSet::new())
}

/// Whether `op` holds a filter that may read what the operators right below it do not bind,
/// without which [`place_conditions`] gives `op` back as it is.
pub(crate) fn holds_conditions(op: &LogicalOperator) -> bool {
    any_operator(op, &|op| {
        matches!(op, LogicalOperator::Filter(filter)
            if !reads_only(&filter.predicate, &|name| bound_by_pattern(&filter.input, name)))
    })
}

/// [`place_conditions`], with the names `waiting` filters below read and nothing below bound.
fn place(op: LogicalOperator, row: Row<'_>, waiting: &mut HashSet<String>) -> LogicalOperator {
    if let LogicalOperator::Apply(mut apply) = op {
        apply.input = Box::new(place(*apply.input, row, waiting));
        let imported = if apply
            .shared_variables
            .iter()
            .any(|name| name == grafeo_common::types::STAR)
        {
            apply.input.bound_variables(row.names)
        } else {
            Some(apply.shared_variables.iter().cloned().collect())
        };
        let imports = Row {
            names: imported.as_ref(),
            seen: false,
        };
        apply.subplan = Box::new(place(*apply.subplan, imports, &mut HashSet::new()));
        return LogicalOperator::Apply(apply);
    }
    let op = match op {
        LogicalOperator::Join(mut join) => {
            join.left = Box::new(place(*join.left, row, waiting));
            let seen = seen_beside(&join.left, &join.right, row);
            join.right = Box::new(place(*join.right, row.or_beside(seen.as_ref()), waiting));
            LogicalOperator::Join(join)
        }
        LogicalOperator::LeftJoin(mut join) => {
            join.left = Box::new(place(*join.left, row, waiting));
            let seen = seen_beside(&join.left, &join.right, row);
            join.right = Box::new(place(*join.right, row.or_beside(seen.as_ref()), waiting));
            LogicalOperator::LeftJoin(join)
        }
        op => op.map_children(|child| place(child, row, waiting)),
    };
    match op {
        LogicalOperator::Filter(filter) => {
            wait_for_names(&filter, row, waiting);
            LogicalOperator::Filter(filter)
        }
        op if waiting.is_empty() => op,
        op => below_conditions(op, row, waiting),
    }
}

/// The names that a subquery in a condition of `right` sees: those of `row` and of `left`, the rows
/// or patterns written before it. `None` when `right` has no such condition, or for names not known.
///
/// Not inlined: [`place`] calls itself once per level of the plan.
#[inline(never)]
fn seen_beside(
    left: &LogicalOperator,
    right: &LogicalOperator,
    row: Row<'_>,
) -> Option<HashSet<String>> {
    let holds_subquery = |op: &LogicalOperator| matches!(op, LogicalOperator::Filter(filter) if has_subquery(&filter.predicate));
    if !any_operator(right, &holds_subquery) {
        return None;
    }
    let mut seen = left.bound_variables(row.names)?;
    if let Some(names) = row.seen() {
        add_all(&mut seen, names.clone());
    }
    Some(seen)
}

/// Adds the names that `filter` reads and its input does not bind to `waiting`.
///
/// Not inlined: [`place`] calls itself once per level of the plan.
#[inline(never)]
fn wait_for_names(filter: &FilterOp, row: Row<'_>, waiting: &mut HashSet<String>) {
    let mut names = HashSet::new();
    names_read(&filter.predicate, row.seen(), &mut names);
    // Most filters read what the operators right below them bind.
    names.retain(|name| !bound_by_pattern(&filter.input, name));
    if !names.is_empty()
        && let Some(bound) = filter.input.bound_variables(row.names)
    {
        names.retain(|name| !bound.contains(name));
        add_all(waiting, names);
    }
}

/// Whether `is_it` holds for every name that `expression` reads; false for one with a subquery.
pub(crate) fn reads_only(expression: &LogicalExpression, is_it: &dyn Fn(&str) -> bool) -> bool {
    let mut only = match expression {
        LogicalExpression::Variable(name)
        | LogicalExpression::Property { variable: name, .. }
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name)
        | LogicalExpression::MapProjection { base: name, .. } => is_it(name),
        _ => true,
    };
    expression_children(expression, &mut |child| {
        only &= matches!(child, Node::Expression(child) if reads_only(child, is_it));
    });
    only
}

/// Whether a scan or an expand at the top of `op` binds `name`.
pub(crate) fn bound_by_pattern(mut op: &LogicalOperator, name: &str) -> bool {
    loop {
        op = match op {
            LogicalOperator::Filter(filter) => &filter.input,
            LogicalOperator::Expand(expand) => {
                if expand.to_variable == name || expand.edge_variable.as_deref() == Some(name) {
                    return true;
                }
                &expand.input
            }
            LogicalOperator::NodeScan(scan) => match &scan.input {
                Some(input) if scan.variable != name => input,
                _ => return scan.variable == name,
            },
            _ => return false,
        };
    }
}

/// `op` below the filters of its inputs that read a name it binds.
///
/// Not inlined: [`place`] calls itself once per level of the plan.
#[inline(never)]
fn below_conditions(
    mut op: LogicalOperator,
    row: Row<'_>,
    waiting: &HashSet<String>,
) -> LogicalOperator {
    let mut taken = Vec::new();
    match &mut op {
        LogicalOperator::Expand(expand) => {
            let names = [Some(&expand.to_variable), expand.edge_variable.as_ref()]
                .into_iter()
                .chain([expand.path_alias.as_ref()])
                .flatten();
            let names = names_first_bound(names, &expand.input, row, waiting);
            take_filters(&mut expand.input, &names, row, &mut taken);
        }
        LogicalOperator::NodeScan(NodeScanOp {
            variable,
            input: Some(input),
            ..
        })
        | LogicalOperator::EdgeScan(EdgeScanOp {
            variable,
            input: Some(input),
            ..
        }) => {
            let names = names_first_bound([&*variable], input, row, waiting);
            take_filters(input, &names, row, &mut taken);
        }
        // The condition reads the two ends, so it holds for all the paths the
        // search selects between them, or for none.
        LogicalOperator::ShortestPath(path) if path.binds_target => {
            let names = names_first_bound([&path.target_var], &path.input, row, waiting);
            take_filters(&mut path.input, &names, row, &mut taken);
        }
        LogicalOperator::Join(join)
            if matches!(join.join_type, JoinType::Inner | JoinType::Cross) =>
        {
            let (Some(left), Some(right)) = (
                join.left.bound_variables(row.names),
                join.right.bound_variables(row.names),
            ) else {
                return op;
            };
            let seen = seen_beside(&join.left, &join.right, row);
            // In SPARQL a filter reads the variables of its own group only.
            for (side, other, row) in [
                (&mut join.left, &right, row),
                (&mut join.right, &left, row.or_beside(seen.as_ref())),
            ] {
                let names = names_first_bound(other, side, row, waiting);
                if !names.is_empty() && !holds_triples(side) {
                    take_filters(side, &names, row, &mut taken);
                }
            }
        }
        _ => {}
    }
    taken.into_iter().fold(op, |input, predicate| {
        LogicalOperator::Filter(FilterOp {
            predicate,
            input: Box::new(input),
            pushdown_hint: None,
        })
    })
}

/// Those of `names` that a filter waits for and `input` does not bind: none when what it binds is
/// not known, as below a call without `YIELD`, whose column the filter may read.
fn names_first_bound<'a>(
    names: impl IntoIterator<Item = &'a String>,
    input: &LogicalOperator,
    row: Row<'_>,
    waiting: &HashSet<String>,
) -> HashSet<String> {
    let mut names: HashSet<String> = names
        .into_iter()
        .filter(|name| waiting.contains(*name))
        .cloned()
        .collect();
    if !names.is_empty() {
        match (input.bound_variables(row.names)).filter(|_| !calls_without_yield(input)) {
            Some(bound) => names.retain(|name| !bound.contains(name)),
            None => names.clear(),
        }
    }
    names
}

/// Takes the filters that read one of `names` out of `op`. A filter above one it takes that may
/// raise goes with it, so that it still runs after it. `taken` gets them in the order they run;
/// returns whether it took any.
fn take_filters(
    op: &mut LogicalOperator,
    names: &HashSet<String>,
    row: Row<'_>,
    taken: &mut Vec<LogicalExpression>,
) -> bool {
    if names.is_empty() {
        return false;
    }
    match op {
        LogicalOperator::Filter(filter) => {
            let below = take_filters(&mut filter.input, names, row, taken);
            let mut read = HashSet::new();
            names_read(&filter.predicate, row.seen(), &mut read);
            if read.is_disjoint(names)
                && (!below || cannot_raise(&filter.predicate, EqualAcrossKinds::Raises))
            {
                return below;
            }
            let input = std::mem::replace(&mut *filter.input, LogicalOperator::Empty);
            if let LogicalOperator::Filter(filter) = std::mem::replace(op, input) {
                taken.push(filter.predicate);
            }
            true
        }
        LogicalOperator::Expand(expand) => take_filters(&mut expand.input, names, row, taken),
        LogicalOperator::ShortestPath(path) => take_filters(&mut path.input, names, row, taken),
        // The columns of a named path.
        LogicalOperator::Project(project) if project.pass_through_input => {
            take_filters(&mut project.input, names, row, taken)
        }
        LogicalOperator::NodeScan(NodeScanOp {
            input: Some(input), ..
        })
        | LogicalOperator::EdgeScan(EdgeScanOp {
            input: Some(input), ..
        }) => take_filters(input, names, row, taken),
        LogicalOperator::Join(join)
            if matches!(join.join_type, JoinType::Inner | JoinType::Cross) =>
        {
            let seen = seen_beside(&join.left, &join.right, row);
            let left = take_filters(&mut join.left, names, row, taken);
            take_filters(&mut join.right, names, row.or_beside(seen.as_ref()), taken) || left
        }
        _ => false,
    }
}
