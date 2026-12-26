//! Patterns that come back to a node or an edge their input already binds, and joins of two
//! sides that bind the same one.

use std::collections::HashSet;

use grafeo_common::collections::GrafeoSet;

use crate::query::plan::{
    BinaryOp, CreateElement, FilterOp, JoinCondition, JoinOp, JoinType, LogicalExpression,
    LogicalOperator, NodeScanOp, UnaryOp, always_bound,
};

/// Rewrites every expand that binds a variable its input already binds: a
/// target node, such as the last hop of `(a)-->(b)-->(a)` or of
/// `MATCH (a)-->(b) MATCH (b)-->(a)`, or an edge, such as `r` in
/// `MATCH ()-[r]->() MATCH (x)-[r]->(y)`. The expand binds a fresh variable
/// instead, under a filter that it is the same node or edge. Binding the
/// variable itself again would return every path of that shape instead of
/// the ones through the bound node or edge. A join compares each name both its
/// sides bind (see [`compare_shared_names`]).
pub(crate) fn close_cycles(op: LogicalOperator) -> LogicalOperator {
    let mut fresh = FreshNames::for_plan(&op);
    close(op, &mut fresh, None)
}

/// [`close_cycles`], with the names of the plan, which [`FreshNames::made`] tells the
/// variables made for its checks of: nothing but those checks reads them, unlike a name
/// the query wrote.
pub(super) fn close_cycles_naming(op: LogicalOperator) -> (LogicalOperator, FreshNames) {
    let mut fresh = FreshNames::for_plan(&op);
    let closed = close(op, &mut fresh, None);
    (closed, fresh)
}

/// Names for the fresh variables, `_cycle_end_N` for a node and
/// `_bound_edge_N` for an edge, skipping the ones the plan already uses: a
/// user may name a variable `_cycle_end_0` too.
pub(super) struct FreshNames {
    taken: GrafeoSet<String>,
    next: usize,
    /// The names it has given.
    made: HashSet<String>,
}

impl FreshNames {
    /// The names it has given.
    pub(super) fn made(&self) -> &HashSet<String> {
        &self.made
    }

    /// Names for a plan that follows no edge, whose search makes none.
    pub(super) fn none() -> Self {
        Self {
            taken: GrafeoSet::default(),
            next: 0,
            made: HashSet::new(),
        }
    }

    /// Names that no variable of `op` has.
    pub(super) fn for_plan(op: &LogicalOperator) -> Self {
        let mut taken = GrafeoSet::default();
        plan_names(op, &mut taken);
        Self {
            taken,
            next: 0,
            made: HashSet::new(),
        }
    }

    pub(super) fn next(&mut self, prefix: &str) -> String {
        loop {
            let name = format!("{prefix}_{}", self.next);
            self.next += 1;
            if !self.taken.contains(&name) {
                self.made.insert(name.clone());
                return name;
            }
        }
    }
}

/// Rewrites `op` and every operator below it. `imports` holds the variables
/// of the row a subquery runs for, the ones `CALL { WITH * ... }` imports.
fn close(
    op: LogicalOperator,
    fresh: &mut FreshNames,
    imports: Option<&HashSet<String>>,
) -> LogicalOperator {
    if let LogicalOperator::Apply(mut apply) = op {
        apply.input = Box::new(close(*apply.input, fresh, imports));
        let outer = apply.input.bound_variables(imports);
        apply.subplan = Box::new(close(*apply.subplan, fresh, outer.as_ref()));
        return LogicalOperator::Apply(apply);
    }
    let mut expand = match op.map_children(|child| close(child, fresh, imports)) {
        LogicalOperator::Expand(expand) => expand,
        LogicalOperator::Join(mut join) => {
            compare_shared_names(&mut join, imports);
            return LogicalOperator::Join(join);
        }
        other => return other,
    };
    let Some(bound) = expand.input.bound_variables(imports) else {
        return LogicalOperator::Expand(expand);
    };
    // A null never is the same element: a row that holds one is dropped before the scan
    // it would run (pushdown moves the check there, see `scanned_per_row`). A variable the
    // scan's input binds in every row, such as a node of an earlier MATCH, needs no check.
    let per_row = scanned_per_row(&expand.input).and_then(|scan| {
        let input = scan.input.as_deref()?;
        let columns = super::bound_columns(input)?;
        Some((
            scan.variable.clone(),
            columns,
            always_bound(input).unwrap_or_default(),
        ))
    });
    let mut nulls = Vec::new();
    let mut check_null = |name: &String| {
        if per_row.as_ref().is_some_and(|(scanned, columns, proven)| {
            name != scanned && columns.contains(name) && !proven.contains(name)
        }) {
            nulls.push(LogicalExpression::Unary {
                op: UnaryOp::IsNotNull,
                operand: Box::new(LogicalExpression::Variable(name.clone())),
            });
        }
    };
    let mut checks = Vec::new();
    if bound.contains(&expand.to_variable) {
        let target = std::mem::replace(&mut expand.to_variable, fresh.next("_cycle_end"));
        check_null(&target);
        checks.push(same(&expand.to_variable, target));
    }
    // A variable-length hop binds a list of edges, which compares as a list.
    let edge_list = !expand.binds_one_edge();
    if let Some(edge) = &mut expand.edge_variable
        && bound.contains(edge.as_str())
    {
        let bound_edge = std::mem::replace(edge, fresh.next("_bound_edge"));
        check_null(&bound_edge);
        checks.push(LogicalExpression::Binary {
            left: Box::new(LogicalExpression::Variable(edge.clone())),
            op: if edge_list {
                BinaryOp::Eq
            } else {
                BinaryOp::SameElement
            },
            right: Box::new(LogicalExpression::Variable(bound_edge)),
        });
    }
    checks.append(&mut nulls);
    let Some(predicate) = checks
        .into_iter()
        .reduce(|left, right| LogicalExpression::Binary {
            left: Box::new(left),
            op: BinaryOp::And,
            right: Box::new(right),
        })
    else {
        return LogicalOperator::Expand(expand);
    };
    LogicalOperator::Filter(FilterOp {
        predicate,
        input: Box::new(LogicalOperator::Expand(expand)),
        pushdown_hint: None,
    })
}

/// Gives an inner or cross join a condition for each name both sides bind that has none.
/// The translator writes one for the names two patterns share, but does not know the row a
/// subquery starts from: in `COUNT { MATCH (u)-->(t), (t)-->(i) }` the row's `i` comes in
/// with the first pattern, and the second one binds it again.
///
/// Not inlined: [`close`] calls itself once per level of the plan.
#[inline(never)]
fn compare_shared_names(join: &mut JoinOp, imports: Option<&HashSet<String>>) {
    if !matches!(join.join_type, JoinType::Inner | JoinType::Cross) {
        return;
    }
    let (Some(left), Some(right)) = (
        join.left.bound_variables(imports),
        join.right.bound_variables(imports),
    ) else {
        return;
    };
    let compared = |name: &String| {
        join.conditions.iter().any(|condition| {
            matches!(&condition.left, LogicalExpression::Variable(left) if left == name)
        })
    };
    let mut shared: Vec<String> = left
        .intersection(&right)
        .filter(|name| !compared(name))
        .cloned()
        .collect();
    if shared.is_empty() {
        return;
    }
    shared.sort();
    join.join_type = JoinType::Inner;
    join.conditions
        .extend(shared.into_iter().map(|name| JoinCondition {
            left: LogicalExpression::Variable(name.clone()),
            right: LogicalExpression::Variable(name),
        }));
}

/// The node scan that `op` runs, below expands and filters only; it runs once per row of
/// its input, if it has one. Pushdown moves a filter on the input's columns into that input
/// (see `bound_columns`).
fn scanned_per_row(op: &LogicalOperator) -> Option<&NodeScanOp> {
    match op {
        LogicalOperator::Expand(expand) => scanned_per_row(&expand.input),
        LogicalOperator::Filter(filter) => scanned_per_row(&filter.input),
        LogicalOperator::NodeScan(scan) => Some(scan),
        _ => None,
    }
}

/// The fresh variable is the node bound before ([`BinaryOp::SameElement`]): a value bound
/// there is refused, never read as the id of a node.
pub(super) fn same(fresh: &str, bound: String) -> LogicalExpression {
    LogicalExpression::Binary {
        left: Box::new(LogicalExpression::Variable(fresh.to_string())),
        op: BinaryOp::SameElement,
        right: Box::new(LogicalExpression::Variable(bound)),
    }
}

/// Adds every name that `op` or an operator below it binds.
fn plan_names(op: &LogicalOperator, names: &mut GrafeoSet<String>) {
    plan_names_starting_with(op, "", names);
}

/// Adds the names that `op` or an operator below it binds and that start with `prefix`.
pub(crate) fn plan_names_starting_with(
    op: &LogicalOperator,
    prefix: &str,
    names: &mut GrafeoSet<String>,
) {
    let bound: Vec<&String> = match op {
        LogicalOperator::NodeScan(scan) => vec![&scan.variable],
        LogicalOperator::EdgeScan(scan) => vec![&scan.variable],
        LogicalOperator::Expand(expand) => [&expand.from_variable, &expand.to_variable]
            .into_iter()
            .chain(&expand.edge_variable)
            .chain(&expand.path_alias)
            .collect(),
        LogicalOperator::Project(project) => project
            .projections
            .iter()
            .filter_map(|projection| projection.alias.as_ref())
            .collect(),
        LogicalOperator::Aggregate(aggregate) => aggregate
            .aggregates
            .iter()
            .filter_map(|aggregate| aggregate.alias.as_ref())
            .collect(),
        LogicalOperator::HorizontalAggregate(aggregate) => {
            vec![&aggregate.list_column, &aggregate.alias]
        }
        LogicalOperator::Return(ret) => ret
            .items
            .iter()
            .filter_map(|item| item.alias.as_ref())
            .collect(),
        LogicalOperator::CreateNode(create) => vec![&create.variable],
        LogicalOperator::CreateEdge(create) => [&create.from_variable, &create.to_variable]
            .into_iter()
            .chain(&create.variable)
            .collect(),
        LogicalOperator::Create(create) => create
            .elements
            .iter()
            .flat_map(|element| match element {
                CreateElement::Node { variable, .. } => vec![variable],
                CreateElement::Edge {
                    variable,
                    from_variable,
                    to_variable,
                    ..
                } => [from_variable, to_variable]
                    .into_iter()
                    .chain(variable)
                    .collect(),
            })
            .collect(),
        LogicalOperator::Merge(merge) => vec![&merge.variable],
        LogicalOperator::MergeRelationship(merge) => vec![
            &merge.variable,
            &merge.source_variable,
            &merge.target_variable,
        ],
        LogicalOperator::Bind(bind) => vec![&bind.variable],
        LogicalOperator::Unwind(unwind) => std::iter::once(&unwind.variable)
            .chain(&unwind.ordinality_var)
            .chain(&unwind.offset_var)
            .collect(),
        LogicalOperator::MapCollect(collect) => {
            vec![&collect.key_var, &collect.value_var, &collect.alias]
        }
        LogicalOperator::ShortestPath(path) => {
            [&path.source_var, &path.target_var, &path.path_alias]
                .into_iter()
                .chain(path.element_variables())
                .collect()
        }
        LogicalOperator::VectorScan(scan) => vec![&scan.variable],
        LogicalOperator::VectorJoin(join) => std::iter::once(&join.right_variable)
            .chain(&join.score_variable)
            .collect(),
        LogicalOperator::TextScan(scan) => std::iter::once(&scan.variable)
            .chain(&scan.score_column)
            .collect(),
        LogicalOperator::ParameterScan(scan) => scan.columns.iter().collect(),
        LogicalOperator::CallProcedure(call) => call
            .yield_items
            .iter()
            .flatten()
            .map(|item| item.alias.as_ref().unwrap_or(&item.field_name))
            .collect(),
        LogicalOperator::LoadData(load) => vec![&load.variable],
        _ => Vec::new(),
    };
    let taken = bound.into_iter().filter(|name| name.starts_with(prefix));
    names.extend(taken.cloned());
    for child in op.children() {
        plan_names_starting_with(child, prefix, names);
    }
}
