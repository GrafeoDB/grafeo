//! The variables a plan binds in every row it produces, none of them null.
//!
//! Two SPARQL solutions are compatible when they agree on the variables both
//! bind (SPARQL 1.1 sec 18.3): a variable one side may leave unbound (the
//! right side of an OPTIONAL, one UNION branch, a BIND whose expression can
//! fail) agrees with any value. A join hashes on the shared variables both
//! sides always bind and checks the others per pair. The check that a bound
//! element is not null (`optimizer::cycles`) leaves out the variables proven
//! here.
//!
//! For an operator this does not know the answer is `None`, which each caller
//! reads its own way: a SPARQL join takes the variables as always bound, the
//! null check as possibly null.

use std::borrow::Borrow;
use std::collections::HashSet;
#[cfg(feature = "triple-store")]
use std::sync::Arc;

#[cfg(feature = "triple-store")]
use grafeo_common::collections::GrafeoMap;

use super::{LogicalExpression, LogicalOperator, NamedGraph, TripleComponent, add_all};

/// The variables every row of `op` binds, or `None` for an operator this does
/// not know.
pub(crate) fn always_bound(op: &LogicalOperator) -> Option<HashSet<String>> {
    bound_from(op, &mut always_bound, std::convert::identity)
}

/// [`always_bound`] of every operator of one plan, each built once from its
/// inputs' answers: a planner that asks for many subtrees (the SPARQL join
/// planning, per lookup it tries) reads them here instead of walking each
/// subtree again. Operators are keyed by address, so the sets must not outlive
/// the plan they were built from: a planner builds them per planning call. An
/// operator outside the plan (one the planner builds) is answered directly, and
/// so is every operator of a small plan, which costs less than the sets.
#[cfg(feature = "triple-store")]
#[derive(Debug, Default)]
pub(crate) struct BoundSets(GrafeoMap<usize, Option<Arc<HashSet<String>>>>);

#[cfg(feature = "triple-store")]
impl BoundSets {
    /// The most operators of a plan that is answered without its sets.
    const SMALL_PLAN: usize = 16;

    /// The sets of every operator of the plan below `root`, `root` included.
    pub(crate) fn of(root: &LogicalOperator) -> Self {
        let mut sets = Self::default();
        if room_after(root, Self::SMALL_PLAN).is_none() {
            sets.record(root);
        }
        sets
    }

    /// Records `op` after its inputs, so its set is built from theirs.
    fn record(&mut self, op: &LogicalOperator) {
        for child in op.children() {
            self.record(child);
        }
        let answer = match unchanged_from(op) {
            Some(input) => self.get(input),
            None => bound_from(
                op,
                &mut |input: &LogicalOperator| self.get(input),
                Arc::unwrap_or_clone,
            )
            .map(Arc::new),
        };
        self.0.insert(std::ptr::from_ref(op).addr(), answer);
    }

    /// [`always_bound`] of `op`.
    pub(crate) fn get(&self, op: &LogicalOperator) -> Option<Arc<HashSet<String>>> {
        match self.0.get(&std::ptr::from_ref(op).addr()) {
            Some(answer) => answer.clone(),
            None => always_bound(op).map(Arc::new),
        }
    }
}

/// What is left of `room` after the operators of `op`, or `None` when they are more.
#[cfg(feature = "triple-store")]
fn room_after(op: &LogicalOperator, room: usize) -> Option<usize> {
    op.each_child()
        .try_fold(room.checked_sub(1)?, |room, child| room_after(child, room))
}

/// The input whose always-bound variables are exactly `op`'s, for an operator
/// that only drops, orders or extends that input's rows with columns it may
/// leave unbound.
fn unchanged_from(op: &LogicalOperator) -> Option<&LogicalOperator> {
    match op {
        LogicalOperator::Filter(filter) => Some(&filter.input),
        LogicalOperator::Limit(limit) => Some(&limit.input),
        LogicalOperator::Skip(skip) => Some(&skip.input),
        LogicalOperator::Sort(sort) => Some(&sort.input),
        LogicalOperator::Distinct(distinct) => Some(&distinct.input),
        LogicalOperator::LeftJoin(join) => Some(&join.left),
        LogicalOperator::AntiJoin(join) => Some(&join.left),
        _ => None,
    }
}

/// What `op` always binds, from what its inputs bind: `of` answers an input,
/// `owned` makes an answer a set `op` may change.
fn bound_from<S: Borrow<HashSet<String>>>(
    op: &LogicalOperator,
    of: &mut impl FnMut(&LogicalOperator) -> Option<S>,
    owned: impl Fn(S) -> HashSet<String>,
) -> Option<HashSet<String>> {
    if let Some(input) = unchanged_from(op) {
        return of(input).map(owned);
    }
    Some(match op {
        LogicalOperator::TripleScan(scan) => {
            let mut bound = match &scan.input {
                Some(input) => owned(of(input)?),
                None => HashSet::new(),
            };
            let components = [&scan.subject, &scan.predicate, &scan.object];
            bound.extend(variables(components.into_iter().chain(&scan.graph)));
            bound
        }
        LogicalOperator::NodeScan(scan) => {
            let mut bound = match &scan.input {
                Some(input) => owned(of(input)?),
                None => HashSet::new(),
            };
            bound.insert(scan.variable.clone());
            bound
        }
        LogicalOperator::EdgeScan(scan) => {
            let mut bound = match &scan.input {
                Some(input) => owned(of(input)?),
                None => HashSet::new(),
            };
            bound.insert(scan.variable.clone());
            bound
        }
        LogicalOperator::Expand(expand) => {
            let mut bound = owned(of(&expand.input)?);
            bound.insert(expand.to_variable.clone());
            // A path of zero hops (`->?`, `*0..`) binds its edge as null.
            if expand.min_hops >= 1 {
                bound.extend(
                    expand
                        .edge_variable
                        .iter()
                        .chain(&expand.path_alias)
                        .cloned(),
                );
            }
            bound
        }
        LogicalOperator::PropertyPath(path) => {
            variables([&path.subject, &path.object].into_iter().chain(&path.graph)).collect()
        }
        LogicalOperator::Join(join) => {
            let mut bound = HashSet::new();
            for side in join.passed_on() {
                add_all(&mut bound, owned(of(side)?));
            }
            bound
        }
        LogicalOperator::MultiWayJoin(join) => {
            let mut bound = HashSet::new();
            for input in &join.inputs {
                add_all(&mut bound, owned(of(input)?));
            }
            bound
        }
        LogicalOperator::SubqueryJoin(join) => {
            let mut bound = owned(of(&join.left)?);
            bound.extend(join.marks().map(str::to_string));
            bound
        }
        LogicalOperator::Union(union) => {
            let mut branches = union.inputs.iter();
            let Some(first) = branches.next() else {
                return Some(HashSet::new());
            };
            let mut bound = owned(of(first)?);
            for branch in branches {
                let other = of(branch)?;
                let other: &HashSet<String> = other.borrow();
                bound.retain(|variable| other.contains(variable));
            }
            bound
        }
        LogicalOperator::Bind(bind) => {
            let mut bound = owned(of(&bind.input)?);
            if matches!(&bind.expression, LogicalExpression::Literal(value) if !value.is_null()) {
                bound.insert(bind.variable.clone());
            }
            bound
        }
        LogicalOperator::Project(project) => {
            let input = of(&project.input)?;
            let input: &HashSet<String> = input.borrow();
            let mut bound = if project.pass_through_input {
                input.clone()
            } else {
                HashSet::new()
            };
            // A name given again is the new value's, which may be null.
            for name in project.projections.iter().filter_map(|p| p.alias.as_ref()) {
                bound.remove(name);
            }
            for projection in &project.projections {
                if let Some(name) = renamed(&projection.expression, &projection.alias, input) {
                    bound.insert(name);
                }
            }
            bound
        }
        LogicalOperator::Return(ret) => {
            let input = of(&ret.input)?;
            let input: &HashSet<String> = input.borrow();
            ret.items
                .iter()
                .filter_map(|item| renamed(&item.expression, &item.alias, input))
                .collect()
        }
        LogicalOperator::Aggregate(aggregate) => {
            let input = of(&aggregate.input)?;
            let input: &HashSet<String> = input.borrow();
            aggregate
                .group_by
                .iter()
                .filter_map(|key| match key {
                    LogicalExpression::Variable(name) if input.contains(name) => Some(name.clone()),
                    _ => None,
                })
                .collect()
        }
        LogicalOperator::NamedGraphs(graphs) => HashSet::from([graphs.variable.clone()]),
        LogicalOperator::RowValues(values) => values.names.iter().cloned().collect(),
        LogicalOperator::InNamedGraph(graph) => {
            let mut bound = owned(of(&graph.input)?);
            if let NamedGraph::Variable(variable) = &graph.graph {
                bound.insert(variable.clone());
            }
            bound
        }
        LogicalOperator::Empty => HashSet::new(),
        _ => return None,
    })
}

/// The variables among `components`.
fn variables<'a>(
    components: impl Iterator<Item = &'a TripleComponent>,
) -> impl Iterator<Item = String> {
    components.filter_map(|component| match component {
        TripleComponent::Variable(name) => Some(name.clone()),
        _ => None,
    })
}

/// The output name of a projected variable that `input` always binds.
fn renamed(
    expression: &LogicalExpression,
    alias: &Option<String>,
    input: &HashSet<String>,
) -> Option<String> {
    match expression {
        LogicalExpression::Variable(name) if input.contains(name) => {
            Some(alias.clone().unwrap_or_else(|| name.clone()))
        }
        _ => None,
    }
}
