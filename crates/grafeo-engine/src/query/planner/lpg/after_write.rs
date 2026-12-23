//! Clauses that read after a write in the same statement.
//!
//! A clause reads the whole clause before it, as ISO GQL and openCypher
//! define a statement, but the planner passes rows on one at a time: in
//! `UNWIND range(1, 4) AS i MERGE (h:Hub) SET h.c = i RETURN h.c` the `RETURN`
//! of the row `i` would read `h.c` before the rows after it set it. So the
//! planner reads the whole writing input of a clause first where the clause
//! reads the graph (a `RETURN`, a `WITH` or `LET` that reads a property, a
//! `WHERE`, `ORDER BY`, aggregate or `UNWIND` that does), where it cuts the
//! rows short (`LIMIT`, which would leave the later rows unwritten), and for a
//! `MERGE` ([`reads_after_the_write`]; the planner puts an eager step before
//! them with `read_first_after_a_write`). A `MATCH`, `OPTIONAL MATCH` and
//! `CALL` after a write read their input first on their own (see
//! `plan_node_scan`, `plan_left_join` and `plan_apply`).
//!
//! One write gets one eager step: [`writes_pending`] tells whether the rows
//! of an input can still come out while it writes, which is no longer so
//! above a clause that read it whole. A clause that passes the rows on
//! without reading the graph (`WITH h, i`) leaves that to the clause after
//! it. EXPLAIN marks the clauses [`reads_after_the_write`] picks with
//! [`MARKER`] (see [`clauses_after_a_write`]).
//!
//! Two write clauses in a row finish one after the other too (#808), but most
//! cannot see each other, and then their rows go through both one at a time.
//! Where a clause ends only the translator knows, as one `SET` may be several
//! operators, so it puts an [`Eager`](LogicalOperator::Eager) between two
//! clauses that touch what the other reads or writes ([`Touched`]).
//!
//! The right side of a join and a subquery read the store, not the rows of
//! the write, so they see the write only if they read the store when they
//! run: the planner looks nothing up for them while planning (see
//! [`right_side_runs_after_a_write`] and [`subquery_runs_after_a_write`]).

use grafeo_core::execution::operators::Operator;

#[cfg(any(feature = "gql", feature = "cypher", test))]
use std::collections::{HashMap, HashSet};

use super::Result;
use crate::query::plan::{
    AggregateOp, ApplyOp, DeleteOp, LogicalExpression, LogicalOperator, ProjectOp, ReturnOp,
    SortOp, UnwindOp,
};
#[cfg(any(feature = "gql", feature = "cypher", test))]
use crate::query::plan::{BuiltinFunction, Callee, CreateElement};

/// What EXPLAIN adds to a clause the planner reads after a write (see
/// [`reads_after_the_write`]).
pub(crate) const MARKER: &str = "[after the write]";

/// Whether the rows of `op` can come out while its plan still writes: a
/// write passes each row on as it writes it, and so does an operator above
/// it that passes the rows on without reading the graph (a `WITH` of
/// variables, a filter on values, `SKIP`, an expand from a node of the row,
/// which reads only what the rows before its own wrote). An aggregate, a
/// sort, and a clause that reads after the write ([`reads_after_the_write`])
/// read their whole input before their first row, and so do a `MATCH` and a
/// `CALL` whose input writes (`plan_node_scan`, `plan_apply`) and a join (an
/// `OPTIONAL MATCH` too), which reads its whole right side for its hash
/// table and a writing left side first (`plan_join`, `plan_left_join`):
/// above them every write below is done. Anything else that writes counts
/// as pending.
pub(crate) fn writes_pending(op: &LogicalOperator) -> bool {
    match op {
        LogicalOperator::CreateNode(_)
        | LogicalOperator::CreateEdge(_)
        | LogicalOperator::Create(_)
        | LogicalOperator::SetProperty(_)
        | LogicalOperator::AddLabel(_)
        | LogicalOperator::RemoveLabel(_)
        | LogicalOperator::Merge(_)
        | LogicalOperator::MergeRelationship(_) => true,
        LogicalOperator::Delete(delete) => !deletes_at_the_end(delete),
        LogicalOperator::Return(ret) => !return_reads(ret) && writes_pending(&ret.input),
        LogicalOperator::Project(project) => {
            !projection_reads(project) && writes_pending(&project.input)
        }
        LogicalOperator::Filter(filter) => {
            !reads_the_graph(&filter.predicate) && writes_pending(&filter.input)
        }
        LogicalOperator::Unwind(unwind) => !unwind_reads(unwind) && writes_pending(&unwind.input),
        LogicalOperator::Skip(skip) => writes_pending(&skip.input),
        LogicalOperator::Distinct(distinct) => writes_pending(&distinct.input),
        LogicalOperator::Expand(expand) => writes_pending(&expand.input),
        LogicalOperator::ShortestPath(path) => writes_pending(&path.input),
        LogicalOperator::Aggregate(_)
        | LogicalOperator::Sort(_)
        | LogicalOperator::Limit(_)
        | LogicalOperator::Eager(_)
        | LogicalOperator::NodeScan(_)
        | LogicalOperator::LeftJoin(_)
        | LogicalOperator::Join(_) => false,
        LogicalOperator::Apply(apply) => apply.subplan.has_mutations(),
        other => other.has_mutations(),
    }
}

/// Whether `delete` reads all of its rows before it deletes anything. A node
/// is refused for an edge the clause leaves, and that is known only once
/// every row has named what it deletes (ISO/IEC 39075 13.5). It deletes row
/// by row where no edge it names can be one of a node it names: with
/// `DETACH`, and when its variables are all nodes or all edges.
pub(crate) fn deletes_at_the_end(delete: &DeleteOp) -> bool {
    let mut kinds = delete
        .variables
        .iter()
        .map(|variable| super::filter::binding_kind(&delete.input, variable));
    let first = kinds.next().flatten();
    !delete.detach && (first.is_none() || kinds.any(|kind| kind != first))
}

/// Whether the rows of `op`, the input of a write, come from one pass over
/// the store, each row read before the write could change what it reads
/// (#677): row-local operators (a filter, a projection, an `UNWIND`, `SKIP`,
/// `LIMIT`, `DISTINCT`) over one scan that starts the statement, a file or no
/// input; an aggregate or a sort, which read their whole input before their
/// first row; and another write, whose own input is read whole first
/// when it is not one pass. A join, an expand, a scan or a lookup per input
/// row, a subquery in an expression, a `MERGE` and anything else read the
/// store again after the write's first rows, and would see them: a
/// statement reads the graph as it was when it started (ISO/IEC
/// 39075:2024 and openCypher), so their rows are read whole first (see
/// `Planner::read_before_writing`).
pub(crate) fn read_in_one_pass(op: &LogicalOperator) -> bool {
    use crate::query::plan::has_subquery;
    match op {
        LogicalOperator::Empty | LogicalOperator::LoadData(_) => true,
        LogicalOperator::NodeScan(scan) => scan.input.is_none(),
        LogicalOperator::EdgeScan(scan) => scan.input.is_none(),
        LogicalOperator::Filter(filter) => {
            !has_subquery(&filter.predicate) && read_in_one_pass(&filter.input)
        }
        LogicalOperator::Project(project) => {
            !project
                .projections
                .iter()
                .any(|projection| has_subquery(&projection.expression))
                && read_in_one_pass(&project.input)
        }
        LogicalOperator::Return(ret) => {
            !ret.items.iter().any(|item| has_subquery(&item.expression))
                && read_in_one_pass(&ret.input)
        }
        LogicalOperator::Unwind(unwind) => {
            !has_subquery(&unwind.expression) && read_in_one_pass(&unwind.input)
        }
        LogicalOperator::Skip(skip) => read_in_one_pass(&skip.input),
        LogicalOperator::Limit(limit) => read_in_one_pass(&limit.input),
        LogicalOperator::Distinct(distinct) => read_in_one_pass(&distinct.input),
        LogicalOperator::Aggregate(_)
        | LogicalOperator::Sort(_)
        | LogicalOperator::Eager(_)
        | LogicalOperator::CreateNode(_)
        | LogicalOperator::CreateEdge(_)
        | LogicalOperator::Create(_)
        | LogicalOperator::Delete(_)
        | LogicalOperator::SetProperty(_)
        | LogicalOperator::AddLabel(_)
        | LogicalOperator::RemoveLabel(_) => true,
        _ => false,
    }
}

/// Whether the planner reads the whole input of the clause `op` before the
/// clause runs, because the input still writes as its rows come out
/// ([`writes_pending`]) and the clause reads the graph, cuts the rows short
/// or merges: a `RETURN` with items, a `WITH` (`Project`), `WHERE`, `ORDER
/// BY`, aggregate or `UNWIND` that reads the graph ([`reads_the_graph`]), a
/// `LIMIT` and a `MERGE`.
pub(crate) fn reads_after_the_write(op: &LogicalOperator) -> bool {
    let (reads, input) = match op {
        LogicalOperator::Return(ret) => (return_reads(ret), &ret.input),
        LogicalOperator::Project(project) => (projection_reads(project), &project.input),
        LogicalOperator::Filter(filter) => (reads_the_graph(&filter.predicate), &filter.input),
        LogicalOperator::Aggregate(aggregate) => (aggregate_reads(aggregate), &aggregate.input),
        LogicalOperator::Sort(sort) => (sort_reads(sort), &sort.input),
        LogicalOperator::Unwind(unwind) => (unwind_reads(unwind), &unwind.input),
        LogicalOperator::Limit(limit) => (true, &limit.input),
        LogicalOperator::Merge(merge) => (true, &merge.input),
        LogicalOperator::MergeRelationship(merge) => (true, &merge.input),
        _ => return false,
    };
    reads && writes_pending(input)
}

/// Whether the right side of a join or an `OPTIONAL MATCH` with this `left`
/// side runs after a write of the statement: when the left side writes,
/// which the join reads whole first (see `plan_join` and `plan_left_join`).
/// The right side does not read the left side's rows, so it reads the store
/// as the write left it only if it reads the store when it runs (see
/// [`Planner::reads_the_store_as_planned`](super::Planner::reads_the_store_as_planned)):
/// `MATCH (h:Hub) SET h.c = 4 WITH h OPTIONAL MATCH (t:Hub {c: 4})` finds
/// the hub, which no lookup before the `SET` finds.
pub(crate) fn right_side_runs_after_a_write(left: &LogicalOperator) -> bool {
    left.has_mutations()
}

/// Whether the subquery of `apply` runs after a write of the statement: when
/// its input writes (read whole first, see `plan_apply`), or when it writes
/// itself, as it runs again for the next row after the write of the row
/// before (see [`right_side_runs_after_a_write`]).
pub(crate) fn subquery_runs_after_a_write(apply: &ApplyOp) -> bool {
    apply.input.has_mutations() || apply.subplan.has_mutations()
}

impl super::Planner {
    /// Plans `op`, which runs after a write of its statement when
    /// `after_a_write` (or when the operator being planned does): then
    /// nothing in its plan is decided by what the planner reads of the store
    /// while planning (see [`Self::reads_the_store_as_planned`]).
    pub(super) fn plan_after_a_write(
        &self,
        after_a_write: bool,
        op: &LogicalOperator,
    ) -> Result<(Box<dyn Operator>, Vec<String>)> {
        let enclosing = self.after_a_write.get();
        self.after_a_write.set(enclosing || after_a_write);
        let planned = self.plan_operator(op);
        self.after_a_write.set(enclosing);
        planned
    }

    /// Whether the operator being planned reads the store as it is while the
    /// plan is built: not when it runs after a write of its statement (the
    /// right side of a join, see [`right_side_runs_after_a_write`], and a
    /// subquery, see [`subquery_runs_after_a_write`], or one per row after a
    /// write, see `lift_subqueries`). What the planner reads of the store
    /// itself, instead of an operator that reads it when it runs (the nodes
    /// of an index or label-first lookup, the zone maps), needs it.
    pub(super) fn reads_the_store_as_planned(&self) -> bool {
        !self.after_a_write.get()
    }
}

/// The clauses in `root` the planner reads after a write (see
/// [`reads_after_the_write`]), for EXPLAIN to mark. The subplan of an Apply
/// (a `CALL` subquery) is not searched: the planner plans its `RETURN` as a
/// projection that passes nodes on unread.
pub(crate) fn clauses_after_a_write(root: &LogicalOperator) -> Vec<&LogicalOperator> {
    let mut found = Vec::new();
    collect(root, &mut found);
    found
}

/// Adds the clauses at and below `op` the planner reads after a write.
fn collect<'a>(op: &'a LogicalOperator, found: &mut Vec<&'a LogicalOperator>) {
    if reads_after_the_write(op) {
        found.push(op);
    }
    match op {
        LogicalOperator::Apply(apply) => collect(&apply.input, found),
        _ => {
            for child in op.children() {
                collect(child, found);
            }
        }
    }
}

/// Whether a `RETURN` reads the graph: any item does, since a node or edge
/// it returns is read when the row is returned.
pub(crate) fn return_reads(ret: &ReturnOp) -> bool {
    !ret.items.is_empty()
}

/// Whether a `WITH` or `LET` reads the graph (a variable passes on as it
/// is, a node or edge as its ID).
pub(crate) fn projection_reads(project: &ProjectOp) -> bool {
    project
        .projections
        .iter()
        .any(|projection| reads_the_graph(&projection.expression))
}

/// Whether an aggregate reads the graph when a row arrives: a group key or
/// an aggregated value does (`collect(n)` collects the node's ID).
pub(crate) fn aggregate_reads(aggregate: &AggregateOp) -> bool {
    aggregate.group_by.iter().any(reads_the_graph)
        || aggregate.aggregates.iter().any(|expr| {
            expr.expression
                .iter()
                .chain(&expr.expression2)
                .any(reads_the_graph)
        })
}

/// Whether an `ORDER BY` reads the graph: a sort key does.
pub(crate) fn sort_reads(sort: &SortOp) -> bool {
    sort.keys.iter().any(|key| reads_the_graph(&key.expression))
}

/// Whether an `UNWIND` reads the graph: its list does.
pub(crate) fn unwind_reads(unwind: &UnwindOp) -> bool {
    reads_the_graph(&unwind.expression)
}

/// Whether evaluating `expression` may read the graph: a property, labels,
/// a type, a subquery or pattern, a map projection, an index or key into a
/// value that may be a node (`n['name']`), any function. Values, parameters,
/// variables (a node or edge as its ID), `id()` and operators over them do
/// not.
pub(crate) fn reads_the_graph(expression: &LogicalExpression) -> bool {
    match expression {
        LogicalExpression::Literal(_)
        | LogicalExpression::Parameter(_)
        | LogicalExpression::Variable(_)
        | LogicalExpression::Id(_) => false,
        LogicalExpression::Binary { left, right, .. } => {
            reads_the_graph(left) || reads_the_graph(right)
        }
        LogicalExpression::Unary { operand, .. } => reads_the_graph(operand),
        LogicalExpression::List(items) => items.iter().any(reads_the_graph),
        LogicalExpression::Map(entries) => entries.iter().any(|(_, value)| reads_the_graph(value)),
        LogicalExpression::Case {
            operand,
            when_clauses,
            else_clause,
        } => {
            operand.as_deref().is_some_and(reads_the_graph)
                || when_clauses
                    .iter()
                    .any(|(when, then)| reads_the_graph(when) || reads_the_graph(then))
                || else_clause.as_deref().is_some_and(reads_the_graph)
        }
        _ => true,
    }
}

/// The entities a property is set on or labels change on, by variable: `None`
/// for one whose name stands for another entity in the clauses above.
#[cfg(any(feature = "gql", feature = "cypher", test))]
type Entities<'a> = HashSet<Option<&'a str>>;

/// What write clauses read and write. Two that [touch](Self::meets) give
/// another result row by row than one after the other.
#[cfg(any(feature = "gql", feature = "cypher", test))]
#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is a fact of its own that one rule of `meets` reads"
)]
pub(crate) struct Touched<'a> {
    /// The properties read, whatever they are read from.
    reads: HashSet<&'a str>,
    /// Whether any property may be read.
    reads_every_property: bool,
    /// Whether nodes, edges or labels are looked at.
    reads_structure: bool,
    /// The properties set, with the entities: `None` for every property.
    sets: HashMap<Option<&'a str>, Entities<'a>>,
    /// Whether the properties set depend on the row (`SET a += m`).
    sets_differ_by_row: bool,
    /// The nodes whose labels change.
    labels: Entities<'a>,
    /// Whether nodes, edges or labels are made or changed.
    writes_structure: bool,
    /// Whether nodes or edges are deleted.
    deletes: bool,
}

#[cfg(any(feature = "gql", feature = "cypher", test))]
impl<'a> Touched<'a> {
    /// What the operators of one write clause touch.
    pub(crate) fn of_clause(operators: impl IntoIterator<Item = &'a LogicalOperator>) -> Self {
        let mut touched = Self::default();
        for op in operators {
            touched.add(op, Some);
        }
        touched
    }

    /// What a `CREATE` of `elements` touches.
    #[cfg(feature = "cypher")]
    pub(crate) fn of_create(elements: &'a [CreateElement]) -> Self {
        let mut touched = Self::default();
        touched.add_create(elements);
        touched
    }

    /// Whether this, what a clause touches, meets a write that still runs when
    /// `input`, its input, gives its first rows ([`writes_pending`]). An input
    /// that is not one pass ([`read_in_one_pass`]) is read whole before the
    /// clause by the planner, so nothing runs then.
    pub(crate) fn meets_pending(&self, input: &LogicalOperator) -> bool {
        self.meets(&Touched::of_pending(input))
    }

    /// What the writes touch that still run when `op` gives its first rows.
    fn of_pending(mut op: &'a LogicalOperator) -> Self {
        let mut touched = Self::default();
        // The variables that stand for the same entity down here as above
        // `op`, once a projection left some out.
        let mut kept: Option<HashSet<&str>> = None;
        // The names a pass-through projection gives above: down here each is
        // another variable's.
        let mut given: HashSet<&str> = HashSet::new();
        while writes_pending(op) && read_in_one_pass(op) {
            match op {
                // They drop rows, so a write above is no longer the last one to
                // reach an entity, whatever its variable.
                LogicalOperator::Filter(_)
                | LogicalOperator::Skip(_)
                | LogicalOperator::Distinct(_)
                | LogicalOperator::Unwind(_) => kept = Some(HashSet::new()),
                LogicalOperator::Project(project) if project.pass_through_input => given
                    .extend((project.projections.iter()).filter_map(|item| item.alias.as_deref())),
                LogicalOperator::Project(project) => {
                    kept = Some(
                        project
                            .projections
                            .iter()
                            .filter_map(|projection| match &projection.expression {
                                LogicalExpression::Variable(name)
                                    if projection
                                        .alias
                                        .as_ref()
                                        .is_none_or(|alias| alias == name) =>
                                {
                                    Some(name.as_str())
                                }
                                _ => None,
                            })
                            .filter(|name| kept.as_ref().is_none_or(|kept| kept.contains(name)))
                            .collect(),
                    );
                }
                write => touched.add(write, |name| {
                    (!given.contains(name) && kept.as_ref().is_none_or(|kept| kept.contains(name)))
                        .then_some(name)
                }),
            }
            let Some(input) = op.children().first().copied() else {
                break;
            };
            op = input;
        }
        touched
    }

    /// Whether this touches `earlier`: one reads what the other writes, one
    /// deletes and the other writes, or both set a property or change labels,
    /// unless this one is always the last to: through the same variable, and
    /// the same properties in each row.
    fn meets(&self, earlier: &Self) -> bool {
        let elsewhere = |one: &Entities<'_>, two: &Entities<'_>| {
            one.iter()
                .any(|entity| two.iter().any(|other| entity.is_none() || other != entity))
        };
        let sets_the_same = self.sets.iter().any(|(property, entities)| match property {
            None => earlier
                .sets
                .values()
                .any(|others| elsewhere(entities, others)),
            property => [earlier.sets.get(property), earlier.sets.get(&None)]
                .into_iter()
                .flatten()
                .any(|others| elsewhere(entities, others)),
        });
        (self.deletes && earlier.writes())
            || (earlier.deletes && self.writes())
            || self.reads_what_is_written(earlier)
            || earlier.reads_what_is_written(self)
            || sets_the_same
            || (self.sets_differ_by_row && !earlier.sets.is_empty())
            || elsewhere(&self.labels, &earlier.labels)
    }

    fn writes(&self) -> bool {
        self.writes_structure || self.deletes || !self.sets.is_empty()
    }

    fn reads_what_is_written(&self, other: &Self) -> bool {
        (self.reads_structure && other.writes_structure)
            || other.sets.keys().any(|property| {
                self.reads_every_property
                    || match property {
                        Some(property) => self.reads.contains(property),
                        None => !self.reads.is_empty(),
                    }
            })
    }

    /// Adds what `op`, an operator of a write clause, touches; `entity` gives
    /// what its variables stand for above.
    fn add(&mut self, op: &'a LogicalOperator, entity: impl Fn(&'a str) -> Option<&'a str>) {
        match op {
            LogicalOperator::Create(create) => self.add_create(&create.elements),
            LogicalOperator::CreateNode(create) => self.add_created(&create.properties),
            LogicalOperator::CreateEdge(create) => self.add_created(&create.properties),
            LogicalOperator::SetProperty(set) => {
                let entity = entity(&set.variable);
                self.sets_differ_by_row |= !set.replace
                    && set.properties.iter().any(|(property, value)| {
                        property == "*"
                            && !matches!(
                                value,
                                LogicalExpression::Map(_) | LogicalExpression::Parameter(_)
                            )
                    });
                let mut sets = |property: Option<&'a str>| {
                    self.sets.entry(property).or_default().insert(entity);
                };
                // `SET a = m` also takes the properties away that `m` lacks.
                if set.replace {
                    sets(None);
                }
                for (property, value) in &set.properties {
                    match value {
                        _ if property != "*" => sets(Some(property)),
                        LogicalExpression::Map(entries) => {
                            for (key, _) in entries {
                                sets(Some(key));
                            }
                        }
                        _ => sets(None),
                    }
                }
                for (property, value) in &set.properties {
                    // `SET a = b` reads every property of `b`.
                    self.add_read(value, property == "*");
                }
            }
            LogicalOperator::AddLabel(add) => {
                self.writes_structure = true;
                self.labels.insert(entity(&add.variable));
            }
            LogicalOperator::RemoveLabel(remove) => {
                self.writes_structure = true;
                self.labels.insert(entity(&remove.variable));
            }
            // The expression whose value a `DELETE` deletes.
            LogicalOperator::Project(project) => {
                for projection in &project.projections {
                    self.add_read(&projection.expression, false);
                }
            }
            // A `DELETE`, which touches every write; so does what is not
            // looked into here.
            _ => self.deletes = true,
        }
    }

    fn add_create(&mut self, elements: &'a [CreateElement]) {
        for element in elements {
            self.add_created(element.properties());
        }
    }

    /// A node or edge made with `properties`. They are no write of a
    /// property: no other row holds the node or edge yet.
    fn add_created(&mut self, properties: &'a [(String, LogicalExpression)]) {
        self.writes_structure = true;
        for (_, value) in properties {
            self.add_read(value, false);
        }
    }

    /// Adds what evaluating `expression` may read: each property by its name,
    /// whatever it is read from. A node or edge as a value is its ID, unless
    /// it is `looked_into`: handed to a function or a `SET a = b`, which may
    /// read all of it.
    fn add_read(&mut self, expression: &'a LogicalExpression, looked_into: bool) {
        match expression {
            LogicalExpression::Literal(_)
            | LogicalExpression::Parameter(_)
            | LogicalExpression::Id(_)
            | LogicalExpression::Type(_) => {}
            LogicalExpression::Variable(_) => {
                if looked_into {
                    self.add_every_read();
                }
            }
            LogicalExpression::Property { property, .. } => {
                self.reads.insert(property);
            }
            LogicalExpression::MapAccess { base, key } => {
                self.reads.insert(key);
                self.add_read(base, looked_into);
            }
            LogicalExpression::Binary { left, right, .. } => {
                self.add_read(left, looked_into);
                self.add_read(right, looked_into);
            }
            LogicalExpression::Unary { operand, .. } => self.add_read(operand, looked_into),
            LogicalExpression::List(items) => {
                for item in items {
                    self.add_read(item, looked_into);
                }
            }
            LogicalExpression::Map(entries) => {
                for (_, value) in entries {
                    self.add_read(value, looked_into);
                }
            }
            LogicalExpression::SliceAccess { base, start, end } => {
                for part in [Some(base), start.as_ref(), end.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    self.add_read(part, looked_into);
                }
            }
            LogicalExpression::Case {
                operand,
                when_clauses,
                else_clause,
            } => {
                for part in operand.iter().chain(else_clause) {
                    self.add_read(part, looked_into);
                }
                for (when, then) in when_clauses {
                    self.add_read(when, looked_into);
                    self.add_read(then, looked_into);
                }
            }
            LogicalExpression::ListComprehension {
                list_expr,
                filter_expr,
                map_expr,
                ..
            } => {
                for part in [list_expr, map_expr].into_iter().chain(filter_expr) {
                    self.add_read(part, looked_into);
                }
            }
            LogicalExpression::ListPredicate {
                list_expr,
                predicate,
                ..
            } => {
                self.add_read(list_expr, looked_into);
                self.add_read(predicate, looked_into);
            }
            LogicalExpression::Reduce {
                initial,
                list,
                expression,
                ..
            } => {
                for part in [initial, list, expression] {
                    self.add_read(part, looked_into);
                }
            }
            LogicalExpression::FunctionCall { callee, args, .. } => match callee {
                Callee::Builtin(
                    BuiltinFunction::Id | BuiltinFunction::ElementId | BuiltinFunction::Type,
                ) => {
                    for argument in args {
                        self.add_read(argument, false);
                    }
                }
                // They read an index, which any write may change.
                Callee::Builtin(BuiltinFunction::TextScore | BuiltinFunction::TextMatch)
                | Callee::Aggregate(_) => self.add_every_read(),
                Callee::Builtin(_) => {
                    for argument in args {
                        self.add_read(argument, true);
                    }
                }
            },
            LogicalExpression::Labels(_)
            | LogicalExpression::IndexAccess { .. }
            | LogicalExpression::MapProjection { .. }
            | LogicalExpression::SparqlCall { .. }
            | LogicalExpression::ExistsSubquery(_)
            | LogicalExpression::CountSubquery(_)
            | LogicalExpression::ValueSubquery(_)
            | LogicalExpression::PatternComprehension { .. } => self.add_every_read(),
        }
    }

    fn add_every_read(&mut self) {
        self.reads_every_property = true;
        self.reads_structure = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::plan::{
        AggregateExpr, AggregateFunction, ApplyOp, BinaryOp, CreateNodeOp, ExpandDirection,
        ExpandOp, FilterOp, JoinOp, JoinType, LeftJoinOp, LimitOp, MergeOp, NodeScanOp, PathMode,
        Projection, ReturnItem, SetPropertyOp,
    };
    use grafeo_common::types::Value;

    fn variable(name: &str) -> LogicalExpression {
        LogicalExpression::Variable(name.to_string())
    }

    fn property(variable: &str, name: &str) -> LogicalExpression {
        LogicalExpression::Property {
            variable: variable.to_string(),
            property: name.to_string(),
        }
    }

    /// `UNWIND`-like rows, then `SET h.c = i`: a write.
    fn set() -> LogicalOperator {
        LogicalOperator::SetProperty(SetPropertyOp {
            variable: "h".to_string(),
            properties: vec![("c".to_string(), variable("i"))],
            replace: false,
            input: Box::new(LogicalOperator::CreateNode(CreateNodeOp {
                variable: "h".to_string(),
                labels: vec!["Hub".to_string()],
                properties: Vec::new(),
                input: None,
            })),
        })
    }

    /// A node scan of `variable` with no input: a read.
    fn scan(variable: &str) -> LogicalOperator {
        LogicalOperator::NodeScan(NodeScanOp {
            variable: variable.to_string(),
            label: None,
            input: None,
        })
    }

    fn project(projections: Vec<LogicalExpression>, input: LogicalOperator) -> LogicalOperator {
        LogicalOperator::Project(ProjectOp {
            projections: projections
                .into_iter()
                .map(|expression| Projection {
                    expression,
                    alias: None,
                })
                .collect(),
            input: Box::new(input),
            pass_through_input: false,
        })
    }

    fn filter(predicate: LogicalExpression, input: LogicalOperator) -> LogicalOperator {
        LogicalOperator::Filter(FilterOp {
            predicate,
            input: Box::new(input),
            pushdown_hint: None,
        })
    }

    fn ret(items: Vec<LogicalExpression>, input: LogicalOperator) -> LogicalOperator {
        LogicalOperator::Return(ReturnOp {
            items: items
                .into_iter()
                .map(|expression| ReturnItem {
                    expression,
                    alias: None,
                })
                .collect(),
            distinct: false,
            input: Box::new(input),
        })
    }

    /// `count(*)` over `input`.
    fn count_star(input: LogicalOperator) -> LogicalOperator {
        aggregate(AggregateFunction::Count, None, input)
    }

    /// `sum(expression)` over `input`.
    fn sum(expression: LogicalExpression, input: LogicalOperator) -> LogicalOperator {
        aggregate(AggregateFunction::Sum, Some(expression), input)
    }

    fn aggregate(
        function: AggregateFunction,
        expression: Option<LogicalExpression>,
        input: LogicalOperator,
    ) -> LogicalOperator {
        LogicalOperator::Aggregate(AggregateOp {
            group_by: Vec::new(),
            aggregates: vec![AggregateExpr {
                function,
                expression,
                expression2: None,
                distinct: false,
                alias: Some("total".to_string()),
                percentile: None,
                separator: None,
                keep_nulls: false,
            }],
            input: Box::new(input),
            having: None,
        })
    }

    #[test]
    fn values_variables_and_ids_read_nothing() {
        for expression in [
            LogicalExpression::Literal(Value::Int64(3)),
            LogicalExpression::Parameter("p".to_string()),
            variable("n"),
            LogicalExpression::Id("n".to_string()),
            LogicalExpression::Binary {
                left: Box::new(variable("i")),
                op: BinaryOp::Add,
                right: Box::new(LogicalExpression::Literal(Value::Int64(19))),
            },
            LogicalExpression::List(vec![variable("i"), variable("n")]),
        ] {
            assert!(!reads_the_graph(&expression), "{expression:?}");
        }
        for expression in [
            property("h", "c"),
            LogicalExpression::Labels("n".to_string()),
            LogicalExpression::Binary {
                left: Box::new(property("h", "c")),
                op: BinaryOp::Eq,
                right: Box::new(LogicalExpression::Literal(Value::Int64(4))),
            },
            LogicalExpression::FunctionCall {
                callee: crate::query::plan::Callee::named("toString"),
                name: "toString".to_string(),
                args: vec![variable("i")],
                distinct: false,
            },
            LogicalExpression::IndexAccess {
                base: Box::new(variable("n")),
                index: Box::new(LogicalExpression::Literal("name".into())),
            },
        ] {
            assert!(reads_the_graph(&expression), "{expression:?}");
        }
    }

    /// A clause that reads the graph right after a write is read after it,
    /// and above it nothing writes any more; a `WITH` of variables passes
    /// the pending write on to the clause after it.
    #[test]
    fn the_first_clause_that_reads_takes_the_write() {
        let with_variables = project(vec![variable("h"), variable("i")], set());
        assert!(writes_pending(&with_variables));
        assert!(!reads_after_the_write(&with_variables));

        let returned = ret(vec![variable("i"), property("h", "c")], with_variables);
        assert!(reads_after_the_write(&returned));
        assert!(!writes_pending(&returned));

        let filtered = filter(property("h", "c"), set());
        assert!(reads_after_the_write(&filtered));
        let returned_after_filter = ret(vec![property("h", "c")], filtered);
        assert!(
            !reads_after_the_write(&returned_after_filter),
            "one eager step per write"
        );

        // A filter on values reads nothing: the `RETURN` after it does.
        let on_values = filter(variable("i"), set());
        assert!(!reads_after_the_write(&on_values));
        assert!(reads_after_the_write(&ret(vec![variable("i")], on_values)));
    }

    #[test]
    fn an_aggregate_reads_after_the_write_when_its_values_read_the_graph() {
        assert!(reads_after_the_write(&sum(property("h", "c"), set())));
        assert!(!reads_after_the_write(&count_star(set())));
        assert!(!reads_after_the_write(&sum(variable("i"), set())));
        assert!(
            !writes_pending(&count_star(set())),
            "an aggregate reads its whole input first"
        );
    }

    /// A `DELETE` that may name a node and one of its edges reads its rows
    /// first, so nothing above it is read after it; one that cannot passes
    /// its rows on as it deletes them.
    #[test]
    fn a_delete_of_a_node_and_an_edge_is_done_before_its_first_row() {
        let one_edge = |quantified, min_hops| {
            LogicalOperator::Expand(ExpandOp {
                from_variable: "a".to_string(),
                to_variable: "b".to_string(),
                edge_variable: Some("r".to_string()),
                direction: ExpandDirection::Outgoing,
                edge_types: Vec::new(),
                min_hops,
                max_hops: Some(1),
                input: Box::new(scan("a")),
                path_alias: None,
                path_mode: PathMode::Walk,
                quantified,
            })
        };
        let matched = || one_edge(false, 1);
        for (variables, detach, input, at_the_end) in [
            (vec!["a"], false, matched(), false),
            (vec!["a", "b"], false, matched(), false),
            (vec!["r"], false, matched(), false),
            (vec!["r", "r"], false, matched(), false),
            (vec!["a", "r"], false, matched(), true),
            (vec!["r", "b"], false, matched(), true),
            (vec!["a", "r"], true, matched(), false),
            // An edge list and an edge that may be null are not one edge.
            (vec!["r"], false, one_edge(true, 1), true),
            (vec!["r"], false, one_edge(false, 0), true),
            // What a `WITH` or a write passes on can be either.
            (
                vec!["h"],
                false,
                project(vec![variable("h")], scan("h")),
                true,
            ),
            (vec!["h"], false, set(), true),
        ] {
            let what = format!("DELETE {variables:?}, detach {detach}");
            let delete = DeleteOp {
                variables: variables.into_iter().map(String::from).collect(),
                detach,
                input: Box::new(input),
            };
            assert_eq!(deletes_at_the_end(&delete), at_the_end, "{what}");
            let delete = LogicalOperator::Delete(delete);
            assert_eq!(writes_pending(&delete), !at_the_end, "{what}");
        }
    }

    /// A `LIMIT` and a `MERGE` read after a write whatever they read: one
    /// would cut the write short, the other merges what it wrote.
    #[test]
    fn a_limit_and_a_merge_read_after_the_write() {
        let limited = LogicalOperator::Limit(LimitOp {
            count: 1.into(),
            input: Box::new(project(vec![variable("i")], set())),
        });
        assert!(reads_after_the_write(&limited));
        let merged = LogicalOperator::Merge(MergeOp {
            index_hint: None,
            variable: "t".to_string(),
            labels: vec!["P".to_string()],
            match_properties: Vec::new(),
            on_create: Vec::new(),
            on_match: Vec::new(),
            on_create_labels: Vec::new(),
            on_match_labels: Vec::new(),
            input: Box::new(project(vec![variable("i")], set())),
        });
        assert!(reads_after_the_write(&merged));
        assert!(writes_pending(&merged), "a MERGE writes as it goes");
    }

    /// A `MATCH`, an `OPTIONAL MATCH` and a `CALL` read their writing input
    /// first on their own, so a `MERGE` or `RETURN` after them is not read
    /// again; a `CALL` that writes writes per row.
    #[test]
    fn a_pattern_or_call_after_a_write_reads_it_whole() {
        let matched = LogicalOperator::Expand(ExpandOp {
            from_variable: "a".to_string(),
            to_variable: "b".to_string(),
            edge_variable: None,
            direction: ExpandDirection::Outgoing,
            edge_types: Vec::new(),
            min_hops: 1,
            max_hops: Some(1),
            input: Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: "a".to_string(),
                label: None,
                input: Some(Box::new(project(vec![variable("i")], set()))),
            })),
            path_alias: None,
            path_mode: PathMode::Walk,
            quantified: false,
        });
        assert!(!writes_pending(&matched));
        assert!(!reads_after_the_write(&ret(
            vec![property("b", "c")],
            matched
        )));

        let optional = LogicalOperator::LeftJoin(LeftJoinOp {
            left: Box::new(set()),
            right: Box::new(scan("t")),
            condition: None,
        });
        assert!(!writes_pending(&optional));

        let reading_call = LogicalOperator::Apply(ApplyOp {
            input: Box::new(set()),
            subplan: Box::new(scan("t")),
            shared_variables: Vec::new(),
            optional: false,
            unit: false,
        });
        assert!(!writes_pending(&reading_call));
        let writing_call = LogicalOperator::Apply(ApplyOp {
            input: Box::new(scan("s")),
            subplan: Box::new(set()),
            shared_variables: Vec::new(),
            optional: false,
            unit: true,
        });
        assert!(writes_pending(&writing_call));
    }

    /// A join reads its whole right side (the hash table) before its first
    /// row, and its whole left side first when that one writes (`plan_join`,
    /// `plan_left_join`): above a join no write below it is pending,
    /// whichever side writes, so the `RETURN` above it is not read again and
    /// EXPLAIN marks nothing.
    #[test]
    fn above_a_join_no_write_is_pending() {
        for (left, right) in [(set(), scan("t")), (scan("t"), set())] {
            let inner = LogicalOperator::Join(JoinOp {
                left: Box::new(left.clone()),
                right: Box::new(right.clone()),
                join_type: JoinType::Inner,
                conditions: Vec::new(),
            });
            let optional = LogicalOperator::LeftJoin(LeftJoinOp {
                left: Box::new(left),
                right: Box::new(right),
                condition: None,
            });
            for join in [inner, optional] {
                assert!(!writes_pending(&join), "{join:?}");
                let returned = ret(vec![property("h", "c")], join);
                assert!(!reads_after_the_write(&returned), "{returned:?}");
                assert!(clauses_after_a_write(&returned).is_empty(), "{returned:?}");
            }
        }
    }

    /// A statement that only reads has no pending write anywhere, so no
    /// clause of it is read after a write.
    #[test]
    fn a_statement_that_only_reads_has_no_clause_after_a_write() {
        let root = LogicalOperator::Limit(LimitOp {
            count: 3.into(),
            input: Box::new(ret(
                vec![variable("n"), property("n", "c")],
                filter(property("n", "c"), scan("n")),
            )),
        });
        assert!(clauses_after_a_write(&root).is_empty());
        assert!(!writes_pending(&root));
    }

    /// EXPLAIN marks the clauses of the statement, not those of a `CALL`
    /// subquery's body.
    #[test]
    fn the_clauses_of_a_subquery_body_are_not_listed() {
        let body = ret(vec![property("h", "c")], set());
        let root = ret(
            vec![variable("i")],
            LogicalOperator::Apply(ApplyOp {
                input: Box::new(set()),
                subplan: Box::new(body),
                shared_variables: Vec::new(),
                optional: false,
                unit: false,
            }),
        );
        let found = clauses_after_a_write(&root);
        assert_eq!(found.len(), 1);
        assert!(
            matches!(
                found[0],
                LogicalOperator::Return(ret)
                    if matches!(&ret.items[0].expression, LogicalExpression::Variable(name) if name == "i")
            ),
            "the statement's own RETURN: {found:?}"
        );
    }
}
