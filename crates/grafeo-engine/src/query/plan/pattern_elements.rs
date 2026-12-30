//! The names the patterns of a subquery use as nodes and as edges, which a value of the rows
//! around it must not hold.

#[cfg(any(feature = "gql", feature = "cypher"))]
use std::{cell::LazyCell, collections::HashSet};

#[cfg(any(feature = "gql", feature = "cypher"))]
use super::FilterOp;
use super::{BinaryOp, LogicalExpression, LogicalOperator, UnaryOp};
#[cfg(any(feature = "gql", feature = "cypher"))]
use crate::query::optimizer::{binds_a_node, bound_names};
#[cfg(any(feature = "gql", feature = "cypher"))]
use crate::query::planner::lpg::filter::{BindingKind, binding_kind};

/// What the patterns of a plan use the names of the rows around it as.
#[derive(Debug, Clone, Default)]
pub struct PatternElements {
    /// The names used as nodes.
    pub nodes: Vec<String>,
    /// The names used as edges.
    pub edges: Vec<String>,
    /// The names used as the list of edges of a longer edge.
    pub edge_lists: Vec<String>,
}

/// What a pattern uses a name as: one of the lists of [`PatternElements`].
#[derive(Clone, Copy)]
enum Use {
    Node,
    Edge,
    EdgeList,
}

impl PatternElements {
    /// Of the body of an `EXISTS`, `COUNT` or `VALUE`, the pattern of an `OPTIONAL MATCH`, or a
    /// clause down to its [`check`](Self::check).
    pub(crate) fn of(body: &LogicalOperator) -> Self {
        let mut elements = Self::default();
        elements.read(body);
        elements
    }

    /// Whether the patterns use no name.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    pub(crate) fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty() && self.edge_lists.is_empty()
    }

    /// Whether the patterns use `name`.
    pub(crate) fn uses_name(&self, name: &String) -> bool {
        [&self.nodes, &self.edges, &self.edge_lists]
            .iter()
            .any(|names| names.contains(name))
    }

    /// The ones of `names` that the patterns of `outer` have matched, each as what it is.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    pub(crate) fn matched_in(outer: &LogicalOperator, names: &[String]) -> Self {
        let (nodes, others): (Vec<_>, Vec<_>) =
            (names.iter().cloned()).partition(|name| binds_a_node(outer, name));
        let is_edge = |name: &String| binding_kind(outer, name) == Some(BindingKind::Edge);
        let edges = others.into_iter().filter(is_edge).collect();
        Self {
            nodes,
            edges,
            ..Self::default()
        }
    }

    /// Without the names that a pattern of `input` has matched as what they are used as, and
    /// those that `input`, over a row with the names `row`, does not have. Where `input` is that
    /// row itself, its patterns are those that found `matched`.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    pub(crate) fn unproven_in(
        mut self,
        input: &LogicalOperator,
        row: Option<&HashSet<String>>,
        matched: &Self,
    ) -> Self {
        let is_row = matches!(input, LogicalOperator::ParameterScan(_));
        let names = LazyCell::new(|| bound_names(input, row));
        let has = |name: &String| names.as_ref().is_none_or(|names| names.contains(name));
        self.nodes.retain(|name| {
            !(binds_a_node(input, name) || is_row && matched.nodes.contains(name)) && has(name)
        });
        let is_edge = |name: &String| binding_kind(input, name) == Some(BindingKind::Edge);
        self.edges
            .retain(|name| !(is_edge(name) || is_row && matched.edges.contains(name)) && has(name));
        // One edge is no list of edges, whatever has matched it.
        self.edge_lists.retain(has);
        self
    }

    /// `rows` with each one checked to hold these elements, or nulls (22G12). The check is a
    /// filter with a condition that no language writes, so that every condition on one of the
    /// names stays on its side of it.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    pub(crate) fn check(&self, rows: LogicalOperator) -> LogicalOperator {
        let list = |names: &[String]| {
            LogicalExpression::List(
                (names.iter())
                    .map(|name| LogicalExpression::Variable(name.clone()))
                    .collect(),
            )
        };
        LogicalOperator::Filter(FilterOp {
            predicate: LogicalExpression::Unary {
                op: UnaryOp::HoldsElements,
                operand: Box::new(LogicalExpression::List(vec![
                    list(&self.nodes),
                    list(&self.edges),
                    list(&self.edge_lists),
                ])),
            },
            input: Box::new(rows),
            pushdown_hint: None,
        })
    }

    /// What the condition `predicate` checks, when it is a [`check`](Self::check).
    pub(crate) fn checked_by(predicate: &LogicalExpression) -> Option<Self> {
        let LogicalExpression::Unary {
            op: UnaryOp::HoldsElements,
            operand,
        } = predicate
        else {
            return None;
        };
        let names = |at: usize| match operand.as_ref() {
            LogicalExpression::List(lists) => match lists.get(at) {
                Some(LogicalExpression::List(names)) => (names.iter())
                    .filter_map(|name| match name {
                        LogicalExpression::Variable(name) => Some(name.clone()),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        Some(Self {
            nodes: names(0),
            edges: names(1),
            edge_lists: names(2),
        })
    }

    /// Adds the names that the patterns of `op` and of what is below it use, down to a check: the
    /// clause above that one has its own.
    fn read(&mut self, op: &LogicalOperator) {
        match op {
            LogicalOperator::Filter(filter) if Self::checked_by(&filter.predicate).is_some() => {
                return;
            }
            // The body of a `CALL` has its checks at its clauses.
            LogicalOperator::Apply(apply) if Self::has_check(&apply.subplan) => {
                return self.read(&apply.input);
            }
            // Its subqueries are checked with the rows they get.
            LogicalOperator::SubqueryJoin(join) => return self.read(&join.left),
            _ => {}
        }
        for child in op.each_child() {
            self.read(child);
        }
        match op {
            LogicalOperator::NodeScan(scan) => self.add(&scan.variable, Use::Node),
            LogicalOperator::EdgeScan(scan) => self.add(&scan.variable, Use::Edge),
            LogicalOperator::Expand(expand) => {
                self.add(&expand.from_variable, Use::Node);
                self.add(&expand.to_variable, Use::Node);
                self.add_edge(expand.edge_variable.as_ref(), !expand.binds_one_edge());
            }
            LogicalOperator::ShortestPath(path) => {
                self.add(&path.source_var, Use::Node);
                self.add(&path.target_var, Use::Node);
                self.add_edge(path.edge_variable.as_ref(), path.quantified);
                if let Some(condition) = &path.edge_condition {
                    self.read_checks(&condition.predicate, Some(Use::Edge));
                }
                for step in &path.steps {
                    if let Some(node) = &step.node_variable {
                        self.add(node, Use::Node);
                    }
                    if let Some(condition) = &step.node_condition {
                        self.read_checks(&condition.predicate, Some(Use::Node));
                    }
                    self.add_edge(step.edge_variable.as_ref(), step.quantified);
                    if let Some(condition) = &step.edge_condition {
                        self.read_checks(&condition.predicate, Some(Use::Edge));
                    }
                }
            }
            LogicalOperator::Filter(filter) => self.read_checks(&filter.predicate, None),
            _ => {}
        }
    }

    /// Whether a clause of `plan` starts at a check.
    fn has_check(plan: &LogicalOperator) -> bool {
        matches!(plan, LogicalOperator::Filter(filter) if Self::checked_by(&filter.predicate).is_some())
            || plan.each_child().into_iter().any(Self::has_check)
    }

    fn add(&mut self, name: &str, as_a: Use) {
        let names = match as_a {
            Use::Node => &mut self.nodes,
            Use::Edge => &mut self.edges,
            Use::EdgeList => &mut self.edge_lists,
        };
        if !names.iter().any(|known| known == name) {
            names.push(name.to_string());
        }
    }

    /// Adds the name of an edge pattern, when it has one: a list of edges when `is_a_list`.
    fn add_edge(&mut self, name: Option<&String>, is_a_list: bool) {
        if let Some(name) = name {
            self.add(name, if is_a_list { Use::EdgeList } else { Use::Edge });
        }
    }

    /// Adds the names that `predicate` checks to be the element a pattern has found (see
    /// `optimizer::cycles`): the pattern has a name of its own there, which finds what `found_a`
    /// says, or what the pattern uses that name as.
    fn read_checks(&mut self, predicate: &LogicalExpression, found_a: Option<Use>) {
        let LogicalExpression::Binary { left, op, right } = predicate else {
            return;
        };
        match (op, left.as_ref(), right.as_ref()) {
            (BinaryOp::And, left, right) => {
                self.read_checks(left, found_a);
                self.read_checks(right, found_a);
            }
            (
                BinaryOp::SameElement,
                LogicalExpression::Variable(found),
                LogicalExpression::Variable(name),
            ) => {
                let used_as = found_a
                    .or_else(|| self.edges.contains(found).then_some(Use::Edge))
                    .or_else(|| self.nodes.contains(found).then_some(Use::Node));
                if let Some(used_as) = used_as {
                    self.add(name, used_as);
                }
            }
            _ => {}
        }
    }
}

#[cfg(all(test, any(feature = "gql", feature = "cypher")))]
mod tests {
    use super::*;
    use crate::query::plan::ParameterScanOp;

    /// A name is proven only as what the rows around a body have matched it as, and only on
    /// that row itself.
    #[test]
    fn a_matched_name_is_proven_as_its_own_kind_on_its_row_only() {
        let row = LogicalOperator::ParameterScan(ParameterScanOp {
            columns: vec!["n".to_string(), "e".to_string()],
        });
        let used = |nodes: &[&str], edges: &[&str]| PatternElements {
            nodes: nodes.iter().map(ToString::to_string).collect(),
            edges: edges.iter().map(ToString::to_string).collect(),
            ..PatternElements::default()
        };
        let matched = used(&["n"], &["e"]);
        let unproven = |elements: PatternElements, input: &LogicalOperator| {
            let left = elements.unproven_in(input, None, &matched);
            (left.nodes, left.edges)
        };
        assert_eq!(unproven(used(&["n"], &["e"]), &row), (vec![], vec![]));
        let swapped = (vec!["e".to_string()], vec!["n".to_string()]);
        assert_eq!(unproven(used(&["e"], &["n"]), &row), swapped);
        let below = PatternElements::default().check(row);
        let both = (vec!["n".to_string()], vec!["e".to_string()]);
        assert_eq!(unproven(used(&["n"], &["e"]), &below), both);
    }
}
