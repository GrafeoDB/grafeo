//! Patterns that come back to a node or an edge their input already binds, and joins of two
//! sides that bind the same one.

use std::collections::HashSet;

use grafeo_common::collections::GrafeoSet;

use super::closing_hops::binds_a_node;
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
/// sides bind (see [`compare_shared_names`]). `rows` are the columns of the rows
/// the plan runs for or joins: no fresh variable has the name of one. Gives the
/// fresh variables too, which mean nothing outside the plan.
pub(crate) fn close_cycles(
    op: LogicalOperator,
    rows: &[String],
) -> (LogicalOperator, HashSet<String>) {
    let mut fresh = FreshNames::for_plan(&op);
    fresh.taken.extend(rows.iter().cloned());
    let closed = close(op, &mut fresh, None);
    (closed, fresh.made)
}

/// Whether `op` is one pattern that names each node and edge once, which [`close_cycles`]
/// gives back as it is.
pub(crate) fn names_each_once(op: &LogicalOperator) -> bool {
    let mut names: Vec<&String> = Vec::new();
    let mut at = op;
    loop {
        match at {
            LogicalOperator::Filter(filter) => at = &filter.input,
            LogicalOperator::Expand(expand) => {
                let binds = [&expand.to_variable]
                    .into_iter()
                    .chain(&expand.edge_variable)
                    .chain(&expand.path_alias);
                for name in binds {
                    if names.contains(&name) {
                        return false;
                    }
                    names.push(name);
                }
                at = &expand.input;
            }
            LogicalOperator::NodeScan(scan) => {
                return scan.input.is_none() && !names.contains(&&scan.variable);
            }
            _ => return false,
        }
    }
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
    /// The names of the clause being closed that a hop above starts from or a path above joins.
    starts: Vec<String>,
    /// The end of the path above, whose scan stands over that of its start.
    path_end: Option<String>,
    /// Whether a scan of the plan has an input: the two above are for those alone.
    scans_rows: bool,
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
            starts: Vec::new(),
            path_end: None,
            scans_rows: false,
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
            starts: Vec::new(),
            path_end: None,
            scans_rows: super::any_operator(
                op,
                &|op| matches!(op, LogicalOperator::NodeScan(scan) if scan.input.is_some()),
            ),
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

/// The names the rows of `op` hold (see [`LogicalOperator::bound_variables`]), but for the
/// columns of a procedure called without `YIELD`, which are not known here: a pattern that
/// uses another pattern's name again is compared with it all the same.
pub(crate) fn bound_names(
    op: &LogicalOperator,
    imports: Option<&HashSet<String>>,
) -> Option<HashSet<String>> {
    op.bound_variables(imports)
        .or_else(|| without_call_columns(op)?.bound_variables(imports))
}

/// `op` with no columns for its procedures called without `YIELD`; `None` when it has none.
pub(crate) fn without_call_columns(op: &LogicalOperator) -> Option<LogicalOperator> {
    fn without_columns(op: LogicalOperator) -> LogicalOperator {
        match op {
            LogicalOperator::CallProcedure(mut call) => {
                call.yield_items.get_or_insert_default();
                LogicalOperator::CallProcedure(call)
            }
            op => op.map_children(without_columns),
        }
    }
    calls_without_yield(op).then(|| without_columns(op.clone()))
}

/// Whether a procedure is called without `YIELD` in `op`: its rows have columns that
/// [`LogicalOperator::bound_variables`] does not name where another clause stands before the call.
pub(super) fn calls_without_yield(op: &LogicalOperator) -> bool {
    super::any_operator(
        op,
        &|op| matches!(op, LogicalOperator::CallProcedure(call) if call.yield_items.is_none()),
    )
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
        let outer = bound_names(&apply.input, imports);
        apply.subplan = Box::new(close(*apply.subplan, fresh, outer.as_ref()));
        return LogicalOperator::Apply(apply);
    }
    // Below a scan is another clause, but for the end of a path.
    let above = match &op {
        LogicalOperator::NodeScan(scan) => (fresh.path_end.take().as_ref() != Some(&scan.variable))
            .then(|| std::mem::take(&mut fresh.starts)),
        _ => None,
    };
    let known = fresh.starts.len();
    match &op {
        _ if !fresh.scans_rows => {}
        LogicalOperator::Expand(expand) => fresh.starts.push(expand.from_variable.clone()),
        LogicalOperator::ShortestPath(path) => {
            fresh.starts.push(path.source_var.clone());
            fresh.starts.push(path.target_var.clone());
            fresh.path_end = Some(path.target_var.clone());
        }
        _ => {}
    }
    let op = match op {
        // No row starts at a null, so the scan needs no check of its own.
        LogicalOperator::Expand(mut expand)
            if matches!(expand.input.as_ref(), LogicalOperator::NodeScan(scan)
                if scan.variable == expand.from_variable) =>
        {
            let above = std::mem::take(&mut fresh.starts);
            expand.input = Box::new(
                expand
                    .input
                    .map_children(|child| close(child, fresh, imports)),
            );
            fresh.starts = above;
            LogicalOperator::Expand(expand)
        }
        op => op.map_children(|child| close(child, fresh, imports)),
    };
    fresh.starts.truncate(known);
    if let Some(above) = above {
        fresh.starts = above;
    }
    let mut expand = match op {
        LogicalOperator::NodeScan(scan) => {
            let is_a_start = fresh.starts.contains(&scan.variable);
            return always_a_node(scan, is_a_start, imports);
        }
        LogicalOperator::Expand(expand) => expand,
        LogicalOperator::Join(mut join) => {
            compare_shared_names(&mut join, imports);
            return LogicalOperator::Join(join);
        }
        other => return other,
    };
    let Some(bound) = bound_names(&expand.input, imports) else {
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

/// `scan` under a check that its name holds a node, where its input binds the name and may
/// bind a null, a value or an edge: such a scan reads nothing (a label it asks for is checked on
/// its own), and `MATCH (b)` drops the row of a `b` that an `OPTIONAL MATCH` left null, as
/// `MATCH (b:N)` does. When a hop starts from the name or a path joins it (`is_a_start`), a value
/// stays for that to refuse.
fn always_a_node(
    scan: NodeScanOp,
    is_a_start: bool,
    imports: Option<&HashSet<String>>,
) -> LogicalOperator {
    let may_be_another = scan.label.is_none()
        && scan.input.as_deref().is_some_and(|input| {
            bound_names(input, imports).is_none_or(|bound| bound.contains(&scan.variable))
                && !(always_bound(input).is_some_and(|proven| proven.contains(&scan.variable))
                    && (is_a_start || binds_a_node(input, &scan.variable)))
        });
    let node = LogicalExpression::Variable(scan.variable.clone());
    let scan = LogicalOperator::NodeScan(scan);
    if may_be_another {
        let test = if is_a_start {
            UnaryOp::IsNotNull
        } else {
            UnaryOp::IsNode
        };
        passing(test, node, scan)
    } else {
        scan
    }
}

/// The rows of `input` whose `element` passes `test`.
pub(super) fn passing(
    test: UnaryOp,
    element: LogicalExpression,
    input: LogicalOperator,
) -> LogicalOperator {
    LogicalOperator::Filter(FilterOp {
        predicate: LogicalExpression::Unary {
            op: test,
            operand: Box::new(element),
        },
        input: Box::new(input),
        pushdown_hint: None,
    })
}

/// Gives an inner or cross join a condition for each name both sides bind that has none.
/// The translator writes one for the names two patterns share, but does not know the row a
/// subquery starts from: in `COUNT { MATCH (u)-->(t), (t)-->(i) }` the row's `i` comes in
/// with the first pattern, and the second one binds it again. A name that both sides have
/// from that row is the same on both (see [`given_by_the_row`]).
///
/// Not inlined: [`close`] calls itself once per level of the plan.
#[inline(never)]
fn compare_shared_names(join: &mut JoinOp, imports: Option<&HashSet<String>>) {
    if !matches!(join.join_type, JoinType::Inner | JoinType::Cross) {
        return;
    }
    let (Some(left), Some(right)) = (
        bound_names(&join.left, imports),
        bound_names(&join.right, imports),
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
    if !shared.is_empty() {
        let from_the_row = given_by_the_row(join);
        shared.retain(|name| !from_the_row.contains(name));
    }
    if shared.is_empty() {
        return;
    }
    shared.sort_unstable();
    join.join_type = JoinType::Inner;
    join.conditions
        .extend(shared.into_iter().map(|name| JoinCondition {
            left: LogicalExpression::Variable(name.clone()),
            right: LogicalExpression::Variable(name),
        }));
}

/// The names that both sides of `join` have from the row a subquery runs for: one value, also
/// where it is null, which a join on it would match with nothing.
pub(crate) fn given_by_the_row(join: &JoinOp) -> HashSet<String> {
    fn add(op: &LogicalOperator, names: &mut HashSet<String>) {
        match op {
            LogicalOperator::ParameterScan(scan) => names.extend(scan.columns.iter().cloned()),
            // The row of its subplan is another one.
            LogicalOperator::Apply(apply) => add(&apply.input, names),
            op => op
                .children()
                .into_iter()
                .for_each(|child| add(child, names)),
        }
    }
    let (mut left, mut right) = (HashSet::new(), HashSet::new());
    add(&join.right, &mut right);
    if !right.is_empty() {
        add(&join.left, &mut left);
    }
    right.retain(|name| left.contains(name));
    right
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

/// The fresh variable is the node or edge bound before ([`BinaryOp::SameElement`]): a value
/// bound there is refused, never read as the id of one.
pub(crate) fn same(fresh: &str, bound: String) -> LogicalExpression {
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
    for child in op.each_child() {
        plan_names_starting_with(child, prefix, names);
    }
}

#[cfg(all(test, feature = "gql"))]
mod tests {
    use super::*;

    /// A pattern that names each element once needs no check, so [`close_cycles`] gives it
    /// back as it is; one that comes back to an element gets its check.
    #[test]
    fn a_pattern_that_names_each_element_once_is_closed_already() {
        for (pattern, once) in [
            ("(n)", true),
            ("(n:N)-[:E]->(m)", true),
            ("(n)-[r:E]->(m)<-[s:E]-(k:N) WHERE r.v = 1", true),
            ("p = (n)-[:E]->(m)", true),
            ("(n)<-[:E]-()-[:E]->(n)", false),
            ("(n)-[:E]->(m)-[:E]->(k)-[:E]->(m)", false),
            ("(n)-[r:E]->(m) MATCH (k)-[r:E]->(l)", false),
        ] {
            let query = format!("MATCH {pattern} RETURN 1 AS one");
            let plan = crate::query::translators::gql::translate(
                &query,
                &grafeo_adapters::query::limits::ParseLimits::default(),
            )
            .unwrap();
            let LogicalOperator::Return(ret) = plan.root else {
                panic!("{query}: no RETURN");
            };
            let body = *ret.input;
            assert_eq!(names_each_once(&body), once, "{query}: {body:?}");
            let (closed, made) = close_cycles(body.clone(), &[]);
            let unchanged = format!("{closed:?}") == format!("{body:?}");
            assert_eq!(unchanged && made.is_empty(), once, "{query}: {closed:?}");
        }
    }
}
