//! A list that a repeated pattern makes of its elements is built only when something reads it.
//!
//! In `MATCH (a) ((x)-[e:R]->(y)){1,3} (b) RETURN b` the lists `x`, `e` and `y` would cost a path
//! and three lists per row, and the names keep the expand from running as a reachability search,
//! and an `EXISTS` from running once over its distinct rows. A name is dropped only when nothing
//! else in the whole plan spells it, so a name used twice keeps its list.

use std::collections::{HashMap, HashSet};

use grafeo_common::types::{STAR, Value};

use super::cycles::calls_without_yield;
use crate::query::group_variables::Uses;
use crate::query::limits::{
    Node, expression_children, expression_children_mut, names_bound_inside, operator_expressions,
    operator_expressions_mut,
};
use crate::query::plan::{
    ApplyOp, BuiltinFunction, Callee, DistinctColumns, DistinctOp, LogicalExpression,
    LogicalOperator, ParameterScanOp, ProjectOp, ReturnItem, collect_expression_variables,
    has_subquery,
};

/// `root` without the lists, the edge variables of repeated edges and the names of paths that
/// nothing in it reads. The rows of `root` are the result, all of whose columns are read; a
/// statement without a result, such as a write without a RETURN, ends in a RETURN of no items.
/// Also whether `root` has a condition on the items of a list, without which it has no
/// [`paths_of_conditions`].
pub(super) fn drop_unread_lists(mut root: LogicalOperator) -> (LogicalOperator, bool) {
    let (lists, conditions) = holds_lists(&root);
    // A list that goes may have been the only reader of a path
    while lists && let Some(unread) = Unread::in_plan(&root) {
        unread.drop_from(&mut root);
    }
    (root, conditions)
}

/// Calls `visit` with each operator below `root`, those of subqueries included, and
/// whether all columns of its rows are read, and with each expression.
fn walk<'a>(root: Node<'a>, all_read: bool, visit: &mut impl FnMut(Node<'a>, bool) -> bool) {
    // Room for a small plan
    let mut pending = Vec::with_capacity(16);
    pending.push((root, all_read));
    while let Some((node, all_read)) = pending.pop() {
        if !visit(node, all_read) {
            return;
        }
        match node {
            Node::Operator(op) => {
                let below = reads_all_below(op, all_read);
                pending.extend(op.each_child().map(|child| (Node::Operator(child), below)));
                operator_expressions(op, &mut |expression| {
                    pending.push((Node::Expression(expression), false));
                });
            }
            Node::Expression(expression) => {
                // The value of a VALUE subquery is what it returns; the others read their rows
                // by name, or count them
                let value = matches!(expression, LogicalExpression::ValueSubquery(_));
                expression_children(expression, &mut |child| pending.push((child, value)));
            }
        }
    }
}

/// Whether all columns of the rows below `op` are read, when those of its own are (`all_read`).
fn reads_all_below(op: &LogicalOperator, all_read: bool) -> bool {
    match op {
        LogicalOperator::Return(_) | LogicalOperator::Aggregate(_) => false,
        LogicalOperator::Project(project) => all_read && project.pass_through_input,
        LogicalOperator::Distinct(distinct) => {
            all_read
                || !matches!(&distinct.columns, DistinctColumns::Only(names) if !names.is_empty())
        }
        // The branches agree by position: only the ones a pattern makes, which are alike, lose
        // a column together
        LogicalOperator::Union(union) => {
            all_read
                || !union
                    .inputs
                    .iter()
                    .all(|input| matches!(input, LogicalOperator::Project(_)))
        }
        LogicalOperator::Except(_)
        | LogicalOperator::Intersect(_)
        | LogicalOperator::Otherwise(_) => true,
        _ => all_read,
    }
}

/// Whether the plan has a list this pass may drop, and whether it has a condition on the items of
/// a list.
fn holds_lists(root: &LogicalOperator) -> (bool, bool) {
    let (mut lists, mut conditions) = (false, false);
    walk(Node::Operator(root), true, &mut |node, _| {
        match node {
            Node::Operator(LogicalOperator::Project(project)) => {
                lists |= !project.group_variables.is_empty();
            }
            Node::Operator(LogicalOperator::Expand(expand)) => {
                lists |= expand.quantified && expand.edge_variable.is_some();
            }
            Node::Expression(LogicalExpression::ListPredicate { .. }) => conditions = true,
            _ => {}
        }
        !(lists && conditions)
    });
    (lists, conditions)
}

/// The paths of repeated edges in the plan `root` that only conditions on each edge read
/// (`all(e IN edges(p) WHERE ...)`), with how many there are. An expand that checks them all as it
/// searches needs no columns for its path.
pub(super) fn paths_of_conditions(root: &LogicalOperator) -> HashMap<String, usize> {
    let mut checks: HashMap<&str, usize> = HashMap::new();
    walk(Node::Operator(root), true, &mut |node, _| {
        if let Node::Expression(LogicalExpression::ListPredicate { list_expr, .. }) = node
            && let LogicalExpression::FunctionCall { callee, args, .. } = &**list_expr
            && *callee == Callee::Builtin(BuiltinFunction::Edges)
            && let [LogicalExpression::Variable(path)] = args.as_slice()
        {
            *checks.entry(path).or_default() += 1;
        }
        true
    });
    // Most plans have none, and their names need no count
    if checks.is_empty() {
        return HashMap::new();
    }
    let mut spelled: HashMap<&str, usize> = HashMap::new();
    let mut paths = HashSet::new();
    let mut known = true;
    walk(Node::Operator(root), true, &mut |node, all_read| {
        let mut spell = |name| *spelled.entry(name).or_default() += 1;
        known &= match node {
            Node::Operator(op) => {
                if let LogicalOperator::Expand(expand) = op
                    && !all_read
                {
                    paths.extend(expand.path_alias.as_deref());
                }
                names_of(op, &mut spell)
            }
            Node::Expression(expression) => names_in(expression, &mut spell),
        };
        known
    });
    (checks.into_iter())
        .filter(|(path, count)| {
            known && paths.contains(path) && spelled.get(path) == Some(&(1 + count))
        })
        .map(|(path, count)| (path.to_string(), count))
        .collect()
}

/// The names of a plan that nothing reads.
#[derive(Default)]
struct Unread {
    /// Lists that projections make.
    lists: HashSet<String>,
    /// Edge variables of repeated edges.
    edges: HashSet<String>,
    /// Paths of repeated edges.
    paths: HashSet<String>,
    /// Whether the lists of longer parts keep their names, for a constant: beside a CALL without
    /// YIELD the planner refuses such a name in a subquery.
    keep_names: bool,
}

impl Unread {
    /// Those of the plan `root`, `None` without one, or when an operator in it is not known here.
    fn in_plan(root: &LogicalOperator) -> Option<Self> {
        let mut spelled: HashMap<&str, usize> = HashMap::new();
        // How often a name is spelled without reading a list or an edge: by the operators that
        // make it, or pass it on, where nothing reads all columns ...
        let mut own: HashMap<&str, usize> = HashMap::new();
        // ... and by conditions that bind it themselves
        let mut bound_there: HashMap<&str, usize> = HashMap::new();
        let mut made = HashSet::new();
        let mut edges = HashSet::new();
        let mut paths = HashSet::new();
        let keep = calls_without_yield(root);
        let mut known = true;
        walk(Node::Operator(root), true, &mut |node, all_read| {
            match node {
                Node::Operator(op) => {
                    known &= names_of(op, &mut |name| *spelled.entry(name).or_default() += 1);
                    match op {
                        LogicalOperator::Project(project) if !all_read => {
                            for (name, _) in &project.group_variables {
                                made.insert(name.as_str());
                                *own.entry(name).or_default() += spelled_by(project, name);
                            }
                        }
                        LogicalOperator::Return(ret) if !all_read && !ret.distinct => {
                            for name in ret.items.iter().filter_map(passed_on) {
                                *own.entry(name).or_default() += 2;
                            }
                        }
                        LogicalOperator::Filter(filter) if !has_subquery(&filter.predicate) => {
                            let (mut bound, mut read) = (HashSet::new(), HashSet::new());
                            names_bound_inside(&filter.predicate, &mut bound);
                            collect_expression_variables(&filter.predicate, &mut read);
                            bound.retain(|name| !read.contains(name));
                            walk(
                                Node::Expression(&filter.predicate),
                                false,
                                &mut |node, _| {
                                    let Node::Expression(inner) = node else {
                                        return true;
                                    };
                                    names_in(inner, &mut |name| {
                                        if bound.contains(name) {
                                            *bound_there.entry(name).or_default() += 1;
                                        }
                                    })
                                },
                            );
                        }
                        LogicalOperator::Expand(expand) if expand.quantified && !all_read => {
                            edges.extend(expand.edge_variable.as_deref().filter(|_| !keep));
                            paths.extend(expand.path_alias.as_deref());
                        }
                        _ => {}
                    }
                }
                Node::Expression(expression) => {
                    known &= names_in(expression, &mut |name| {
                        *spelled.entry(name).or_default() += 1;
                    });
                }
            }
            known
        });
        if !known {
            return None;
        }
        let bound_there = |name: &str| bound_there.get(name).copied().unwrap_or_default();
        let once = |names: HashSet<&str>| -> HashSet<String> {
            names
                .into_iter()
                .filter(|name| spelled.get(name) == Some(&(1 + bound_there(name))))
                .map(str::to_string)
                .collect()
        };
        let unread = Self {
            lists: own
                .iter()
                .filter(|(name, count)| {
                    made.contains(*name)
                        && spelled.get(*name) == Some(&(*count + bound_there(name)))
                })
                .map(|(name, _)| (*name).to_string())
                .collect(),
            edges: once(edges),
            paths: once(paths),
            keep_names: keep,
        };
        (!(unread.lists.is_empty() && unread.edges.is_empty() && unread.paths.is_empty()))
            .then_some(unread)
    }

    /// Takes the names out of the plan `op`.
    fn drop_from(&self, op: &mut LogicalOperator) {
        match op {
            LogicalOperator::Project(part) if self.keep_names && !part.pass_through_input => {
                for list in &mut part.projections {
                    if (list.alias.as_ref()).is_some_and(|name| self.lists.contains(name)) {
                        list.expression = LogicalExpression::Literal(Value::Bool(true));
                    }
                }
            }
            LogicalOperator::Project(project) => {
                let lists = &self.lists;
                let dropped = |name: Option<&String>| name.is_some_and(|name| lists.contains(name));
                if !project.pass_through_input
                    && project
                        .projections
                        .iter()
                        .all(|projection| dropped(projection.alias.as_ref()))
                {
                    // The rows still count, and the branches of a union stay alike
                    project.projections.truncate(1);
                    if let Some(first) = project.projections.first_mut() {
                        first.expression = LogicalExpression::Literal(Value::Bool(true));
                    }
                } else {
                    project
                        .projections
                        .retain(|projection| !dropped(projection.alias.as_ref()));
                }
                project
                    .group_variables
                    .retain(|(name, _)| !lists.contains(name) && !self.edges.contains(name));
            }
            LogicalOperator::Return(ret) => {
                let dropped = |item: &ReturnItem| {
                    passed_on(item).is_some_and(|name| self.lists.contains(name))
                };
                if ret.items.iter().all(dropped) {
                    ret.items.truncate(1);
                    if let Some(first) = ret.items.first_mut() {
                        first.expression = LogicalExpression::Literal(Value::Bool(true));
                    }
                } else {
                    ret.items.retain(|item| !dropped(item));
                }
            }
            LogicalOperator::Expand(expand) => {
                expand
                    .edge_variable
                    .take_if(|edge| self.edges.contains(edge.as_str()));
                expand
                    .path_alias
                    .take_if(|path| self.paths.contains(path.as_str()));
            }
            _ => {}
        }
        let children = std::mem::replace(op, LogicalOperator::Empty);
        *op = children.map_children(|mut child| {
            self.drop_from(&mut child);
            child
        });
        operator_expressions_mut(op, &mut |expression| self.drop_from_expression(expression));
        // A projection that only added lists
        if let LogicalOperator::Project(project) = op
            && project.pass_through_input
            && project.projections.is_empty()
        {
            *op = std::mem::replace(&mut *project.input, LogicalOperator::Empty);
        }
    }

    /// Takes the names out of the subqueries of `expression`.
    fn drop_from_expression(&self, expression: &mut LogicalExpression) {
        expression_children_mut(
            expression,
            &mut |child| self.drop_from_expression(child),
            &mut |body| self.drop_from(body),
        );
    }
}

/// How often `project` spells `name` to give that column, or to pass it on: another value of it
/// that reads the name counts for a reader, and so does the constant that is left of a list.
fn spelled_by(project: &ProjectOp, name: &str) -> usize {
    project
        .projections
        .iter()
        .filter(|projection| projection.alias.as_deref() == Some(name))
        .map(|projection| match &projection.expression {
            LogicalExpression::Literal(Value::Bool(true)) => 0,
            expression => 1 + usize::from(is_variable(expression, name)),
        })
        .sum()
}

/// The variable that `item` returns under its own name.
fn passed_on(item: &ReturnItem) -> Option<&str> {
    let name = item.alias.as_deref()?;
    is_variable(&item.expression, name).then_some(name)
}

/// Whether `expression` is the variable `name`.
fn is_variable(expression: &LogicalExpression, name: &str) -> bool {
    matches!(expression, LogicalExpression::Variable(variable) if variable == name)
}

/// Calls `spell` with each name that `op` spells itself, outside its expressions. False for an
/// operator that reads names it does not spell. A subquery that imports all (`*`) is none: what
/// it reads of them it spells, and the others are the same in all its rows.
fn names_of<'a>(op: &'a LogicalOperator, spell: &mut impl FnMut(&'a str)) -> bool {
    let uses = Uses::of(op);
    uses.elements.into_iter().for_each(&mut *spell);
    uses.binds.into_iter().for_each(|(name, _)| spell(name));
    let mut each = |names: &'a [String]| names.iter().for_each(|name| spell(name));
    match op {
        LogicalOperator::Project(project) => project
            .projections
            .iter()
            .filter_map(|projection| projection.alias.as_deref())
            .for_each(spell),
        LogicalOperator::Return(ret) => ret
            .items
            .iter()
            .filter_map(|item| item.alias.as_deref())
            .for_each(spell),
        LogicalOperator::Aggregate(aggregate) => aggregate
            .aggregates
            .iter()
            .filter_map(|aggregate| aggregate.alias.as_deref())
            .for_each(spell),
        LogicalOperator::Apply(ApplyOp {
            shared_variables: columns,
            ..
        })
        | LogicalOperator::ParameterScan(ParameterScanOp { columns }) => each(columns),
        LogicalOperator::DelimScan(scan) => each(&scan.columns),
        LogicalOperator::Distinct(DistinctOp {
            columns: DistinctColumns::Only(columns),
            ..
        }) => each(columns),
        // Every column is read (see `reads_all_below`)
        LogicalOperator::Distinct(_) => {}
        LogicalOperator::HorizontalAggregate(aggregate) => spell(&aggregate.list_column),
        LogicalOperator::MapCollect(collect) => {
            spell(&collect.key_var);
            spell(&collect.value_var);
        }
        // They compare the names both sides have
        LogicalOperator::AntiJoin(_)
        | LogicalOperator::SubqueryJoin(_)
        | LogicalOperator::MultiWayJoin(_)
        // Patterns of triples
        | LogicalOperator::InNamedGraph(_)
        | LogicalOperator::TripleScan(_)
        | LogicalOperator::PropertyPath(_)
        | LogicalOperator::NamedGraphs(_)
        | LogicalOperator::Construct(_)
        | LogicalOperator::InsertTriple(_)
        | LogicalOperator::DeleteTriple(_)
        | LogicalOperator::Modify(_)
        | LogicalOperator::ClearGraph(_)
        | LogicalOperator::CreateGraph(_)
        | LogicalOperator::DropGraph(_)
        | LogicalOperator::LoadGraph(_)
        | LogicalOperator::CopyGraph(_)
        | LogicalOperator::MoveGraph(_)
        | LogicalOperator::AddGraph(_) => return false,
        // All their names are in `Uses`, or in their expressions
        LogicalOperator::NodeScan(_)
        | LogicalOperator::EdgeScan(_)
        | LogicalOperator::Expand(_)
        | LogicalOperator::ShortestPath(_)
        | LogicalOperator::Filter(_)
        | LogicalOperator::Join(_)
        | LogicalOperator::LeftJoin(_)
        | LogicalOperator::Sort(_)
        | LogicalOperator::Limit(_)
        | LogicalOperator::Skip(_)
        | LogicalOperator::Eager(_)
        | LogicalOperator::Union(_)
        | LogicalOperator::Except(_)
        | LogicalOperator::Intersect(_)
        | LogicalOperator::Otherwise(_)
        | LogicalOperator::Unwind(_)
        | LogicalOperator::Bind(_)
        | LogicalOperator::CreateNode(_)
        | LogicalOperator::CreateEdge(_)
        | LogicalOperator::Create(_)
        | LogicalOperator::Merge(_)
        | LogicalOperator::MergeRelationship(_)
        | LogicalOperator::SetProperty(_)
        | LogicalOperator::AddLabel(_)
        | LogicalOperator::RemoveLabel(_)
        | LogicalOperator::Delete(_)
        | LogicalOperator::VectorScan(_)
        | LogicalOperator::VectorJoin(_)
        | LogicalOperator::TextScan(_)
        | LogicalOperator::LoadData(_)
        | LogicalOperator::CallProcedure(_)
        | LogicalOperator::RowValues(_)
        | LogicalOperator::CreatePropertyGraph(_)
        | LogicalOperator::DropPropertyGraph(_)
        | LogicalOperator::Empty => {}
    }
    true
}

/// Calls `spell` with each name that `expression` spells itself, and for a column of a path also
/// with the path's. False for `*`, which reads every name.
fn names_in<'a>(expression: &'a LogicalExpression, spell: &mut impl FnMut(&'a str)) -> bool {
    match expression {
        LogicalExpression::Variable(name) => {
            if name == STAR {
                return false;
            }
            spell(name);
            for column in ["_path_length_", "_path_nodes_", "_path_edges_"] {
                if let Some(path) = name.strip_prefix(column) {
                    spell(path);
                }
            }
        }
        LogicalExpression::Property { variable: name, .. }
        | LogicalExpression::MapProjection { base: name, .. }
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name)
        | LogicalExpression::ListComprehension { variable: name, .. }
        | LogicalExpression::ListPredicate { variable: name, .. } => spell(name),
        LogicalExpression::Reduce {
            accumulator,
            variable,
            ..
        } => {
            spell(accumulator);
            spell(variable);
        }
        LogicalExpression::Literal(_)
        | LogicalExpression::Parameter(_)
        | LogicalExpression::Binary { .. }
        | LogicalExpression::Unary { .. }
        | LogicalExpression::FunctionCall { .. }
        | LogicalExpression::SparqlCall { .. }
        | LogicalExpression::List(_)
        | LogicalExpression::Map(_)
        | LogicalExpression::MapAccess { .. }
        | LogicalExpression::IndexAccess { .. }
        | LogicalExpression::SliceAccess { .. }
        | LogicalExpression::Case { .. }
        | LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::PatternComprehension { .. } => {}
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{drop_unread_lists, holds_lists, paths_of_conditions};
    use crate::query::optimizer::Optimizer;
    use crate::query::plan::LogicalPlan;

    fn translated(query: &str) -> LogicalPlan {
        crate::query::translators::gql::translate(
            query,
            &grafeo_adapters::query::limits::ParseLimits::default(),
        )
        .unwrap_or_else(|error| panic!("{query}: {error}"))
    }

    /// The first walk says whether the plan has a condition on the items of a list, whichever of
    /// the two it meets first, a list or a condition; the lists that nothing reads go, and the
    /// optimized plan names the paths that only conditions read, as a walk over it finds them.
    #[test]
    fn one_walk_finds_the_lists_and_the_conditions_on_their_items() {
        // The query, whether it has such a condition, whether a list stays, and the paths
        for (query, condition, list, paths) in [
            ("RETURN $x AS v", false, false, 0),
            (
                "MATCH (a:P)-[e:R]->(b) WHERE e.w > 0 RETURN b.k AS k",
                false,
                false,
                0,
            ),
            (
                "MATCH (a:P) WHERE any(x IN a.l WHERE x > 1) RETURN a.k AS k",
                true,
                false,
                0,
            ),
            (
                "MATCH (a:P) ((x)-[e:R]->(y)){1,3} (b) RETURN b.k AS k",
                false,
                false,
                0,
            ),
            (
                "MATCH (a:P) ((x)-[e:R]->(y)){1,3} (b) RETURN size(x) AS n",
                false,
                true,
                0,
            ),
            // The condition is below the lists of the part ...
            (
                "MATCH (a:P) ((x)-[e:R WHERE e.w > 0]->(y)){1,3} (b) RETURN b.k AS k",
                true,
                false,
                1,
            ),
            (
                "MATCH (a:P) ((x)-[e:R WHERE e.w > 0]->(y)){1,3} (b) RETURN size(x) AS n",
                true,
                true,
                0,
            ),
            // ... or above them
            (
                "MATCH p = (a:P) ((x)-[f:R]->(y)){1,3} (b) \
                 WHERE all(e IN edges(p) WHERE e.w > 0) RETURN b.k AS k",
                true,
                false,
                1,
            ),
            (
                "MATCH p = (a:P) ((x)-[f:R]->(y)){1,3} (b) \
                 WHERE all(e IN edges(p) WHERE e.w > 0) RETURN length(p) AS n",
                true,
                false,
                0,
            ),
            // In a subquery alone
            (
                "MATCH (a:P) RETURN COUNT { MATCH p = (a) ((x)-[f:R]->(y)){1,3} (b) \
                 WHERE all(e IN edges(p) WHERE e.w > 0) } AS n",
                true,
                false,
                1,
            ),
        ] {
            let (root, found) = drop_unread_lists(translated(query).root);
            assert_eq!(found, condition, "{query}: a condition on a list's items");
            assert_eq!(holds_lists(&root).0, list, "{query}: a list that stays");
            let plan = Optimizer::new().optimize(translated(query)).unwrap();
            assert_eq!(
                plan.paths_of_conditions,
                paths_of_conditions(&plan.root),
                "{query}"
            );
            assert_eq!(plan.paths_of_conditions.len(), paths, "{query}: {plan:?}");
        }
    }
}
