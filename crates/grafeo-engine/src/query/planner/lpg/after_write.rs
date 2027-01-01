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
//! A write must not reach the rows that are still to come either: what the
//! clauses before it read, they read before it runs. Where a later row could
//! read what the write did for an earlier one, the planner reads the rows whole
//! before the write ([`reads_its_rows_first`], marked with [`ROWS_FIRST`]).
//!
//! The right side of a join and a subquery read the store, not the rows of
//! the write, so they see the write only if they read the store when they
//! run: the planner looks nothing up for them while planning (see
//! [`right_side_runs_after_a_write`] and [`subquery_runs_after_a_write`]).

use grafeo_core::execution::operators::Operator;

#[cfg(any(feature = "gql", feature = "cypher", test))]
use std::collections::HashMap;
use std::collections::HashSet;

use super::Result;
use crate::query::limits::{Node, expression_children};
use crate::query::plan::{
    AggregateOp, ApplyOp, CreateElement, CreateOp, DeleteOp, LogicalExpression, LogicalOperator,
    MergeOp, MergeRelationshipOp, ProjectOp, ReturnOp, SortOp, UnwindOp,
};
use crate::query::plan::{BuiltinFunction, Callee, collect_expression_variables, has_subquery};
#[cfg(any(feature = "gql", feature = "cypher", test))]
use grafeo_common::types::STAR;

/// What EXPLAIN adds to a clause the planner reads after a write (see
/// [`reads_after_the_write`]).
pub(crate) const MARKER: &str = "[after the write]";

/// What EXPLAIN adds to a write the planner gives its rows only once they are
/// all read (see [`reads_its_rows_first`]).
pub(crate) const ROWS_FIRST: &str = "[rows first]";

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
/// the store (#677): row-local operators (a filter, a projection, an `UNWIND`,
/// `SKIP`, `LIMIT`, `DISTINCT`) over one scan that starts the statement, a
/// file, the row of a subquery or no input; an aggregate or a sort, which read
/// their whole input before their first row; and another write, whose own input
/// is read whole first when it is not one pass. A join, an expand, a scan or a
/// lookup per input row, a subquery in an expression, a text score (it weighs
/// every text of its index, those just written too), a `MERGE` and anything
/// else read the store again after the write's first rows, and would see them: a
/// statement reads the graph as it was when it started (ISO/IEC 39075:2024 and
/// openCypher), so their rows are read whole first (see
/// [`reads_its_rows_first`]).
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn read_in_one_pass(op: &LogicalOperator) -> bool {
    Rows::of(op).is_some()
}

/// The rows of one pass (see [`read_in_one_pass`]), as they come to a write:
/// what of the store they still read while it runs.
struct Rows<'a> {
    /// Whether they can hold nodes or edges: not those of a file or of no
    /// input, whose `row.email` is the entry of a map.
    elements: bool,
    /// While a scan of the store still gives them, the names of the nodes and
    /// edges each of which only one row of the scan has: what it binds, and
    /// what a `CREATE` above it made for the row.
    scan: Option<Vec<&'a str>>,
    /// Whether one node or edge can be in several of them.
    repeated: bool,
    /// Whether an expression reads the graph once they are repeated: a chunk
    /// of rows after the write of a row before.
    read_late: bool,
}

impl<'a> Rows<'a> {
    /// The rows of no input or a file (`elements` false), or the one row a
    /// subquery runs for.
    fn starting(elements: bool) -> Self {
        Self {
            elements,
            scan: None,
            repeated: false,
            read_late: false,
        }
    }

    fn scanned(variable: &'a str) -> Self {
        Self {
            scan: Some(vec![variable]),
            ..Self::starting(true)
        }
    }

    /// Rows that were all read before the first of them comes out.
    fn held(elements: bool) -> Self {
        Self {
            repeated: true,
            ..Self::starting(elements)
        }
    }

    /// The rows after an expression that reads the graph if `reads`.
    fn read(mut self, reads: bool) -> Self {
        self.read_late |= reads && self.elements && self.repeated;
        self
    }

    /// The rows with the columns `outputs` alone (expression and alias), or
    /// with them beside their own, whose names they replace.
    fn projected(
        mut self,
        outputs: impl Iterator<Item = (&'a LogicalExpression, Option<&'a str>)>,
        beside: bool,
    ) -> Self {
        if let Some(own) = &mut self.scan {
            let mut named = Vec::new();
            let mut rest = if beside { own.clone() } else { Vec::new() };
            for (expression, alias) in outputs {
                let from = match expression {
                    LogicalExpression::Variable(name) => Some(name.as_str()),
                    _ => None,
                };
                let given = alias.or(from);
                rest.retain(|name| Some(*name) != given);
                if from.is_some_and(|name| own.contains(&name)) {
                    named.extend(given);
                }
            }
            named.append(&mut rest);
            *own = named;
        }
        self
    }

    /// The rows of `op`, unless they are not read in one pass.
    fn of(op: &'a LogicalOperator) -> Option<Self> {
        if !is_a_write(op)
            && !matches!(
                op,
                LogicalOperator::Aggregate(AggregateOp { having: None, .. })
                    | LogicalOperator::Sort(_)
            )
            && op
                .expressions()
                .into_iter()
                .any(|expression| has_subquery(expression) || scores_a_text(expression, &|_| true))
        {
            return None;
        }
        // An input that is not one pass is read whole by what reads it whole.
        let held = |input: &'a LogicalOperator| {
            Self::held(Self::of(input).is_none_or(|rows| rows.elements))
        };
        match op {
            LogicalOperator::Empty | LogicalOperator::LoadData(_) => Some(Self::starting(false)),
            LogicalOperator::ParameterScan(_) => Some(Self::starting(true)),
            LogicalOperator::NodeScan(scan) if scan.input.is_none() => {
                Some(Self::scanned(&scan.variable))
            }
            LogicalOperator::EdgeScan(scan) if scan.input.is_none() => {
                Some(Self::scanned(&scan.variable))
            }
            LogicalOperator::Filter(filter) => {
                Some(Self::of(&filter.input)?.read(reads_the_graph(&filter.predicate)))
            }
            LogicalOperator::Project(project) => {
                let outputs = project
                    .projections
                    .iter()
                    .map(|output| (&output.expression, output.alias.as_deref()));
                Some(
                    Self::of(&project.input)?
                        .read(projection_reads(project))
                        .projected(outputs, project.pass_through_input),
                )
            }
            LogicalOperator::Return(ret) => {
                let outputs = ret
                    .items
                    .iter()
                    .map(|item| (&item.expression, item.alias.as_deref()));
                Some(
                    Self::of(&ret.input)?
                        .read(return_reads(ret))
                        .projected(outputs, false),
                )
            }
            LogicalOperator::Unwind(unwind) => {
                let mut rows = Self::of(&unwind.input)?.read(unwind_reads(unwind));
                rows.repeated = true;
                if let Some(own) = &mut rows.scan {
                    let given = [&unwind.ordinality_var, &unwind.offset_var];
                    own.retain(|name| {
                        *name != unwind.variable
                            && given.iter().all(|given| given.as_deref() != Some(*name))
                    });
                }
                Some(rows)
            }
            LogicalOperator::Skip(skip) => Self::of(&skip.input),
            LogicalOperator::Limit(limit) => Self::of(&limit.input),
            LogicalOperator::Distinct(distinct) => Self::of(&distinct.input),
            LogicalOperator::Aggregate(aggregate) => {
                Some(held(&aggregate.input).read(aggregate.having.iter().any(reads_the_graph)))
            }
            LogicalOperator::Sort(sort) => Some(held(&sort.input)),
            LogicalOperator::Eager(eager) => Some(held(&eager.input)),
            LogicalOperator::Delete(delete) if deletes_at_the_end(delete) => {
                Some(held(&delete.input))
            }
            // Rows a write changes hold elements.
            write if writes_row_by_row(write) => {
                Some(Chain::of(write).rows().unwrap_or_else(|| Self::held(true)))
            }
            _ => None,
        }
    }

    /// Adds what `write` makes for each row.
    fn add_made(&mut self, write: &'a LogicalOperator) {
        let mut made = |variable: &'a str| {
            self.elements = true;
            if let Some(own) = &mut self.scan {
                own.push(variable);
            }
        };
        match write {
            LogicalOperator::CreateNode(create) => made(&create.variable),
            LogicalOperator::CreateEdge(create) => create.variable.iter().for_each(|v| made(v)),
            LogicalOperator::Create(create) => {
                let bound = bound_before(create, None);
                create
                    .elements
                    .iter()
                    .filter(|element| makes(element, bound.as_ref()) == Some(true))
                    .filter_map(created_variable)
                    .for_each(made);
            }
            _ => {}
        }
    }
}

/// Whether `op` is a write that takes and passes on its rows one at a time, the
/// ones `plan_write_input` plans: every write but a `MERGE` and a `DELETE` that
/// [deletes at the end](deletes_at_the_end).
///
/// An operator that needs its rows one at a time puts a `OneRowAtATimeOperator`
/// on its own input, and never relies on what the operator below happens to
/// give: a step in between may give full chunks again. The one exception is a
/// write right above such a write, as nothing comes between the two (see
/// [`Chain`]).
pub(super) fn writes_row_by_row(op: &LogicalOperator) -> bool {
    is_a_write(op) && !matches!(op, LogicalOperator::Delete(delete) if deletes_at_the_end(delete))
}

/// Writes right above each other, which pass on their rows one at a time
/// ([`writes_row_by_row`]): each row goes through all of them before the next
/// one starts. So `SET p.a = p.a + i, q.b = q.b + p.a`, which is two writes,
/// adds the `p.a` of its own row, also where `q` is `p`. Two clauses that would
/// see that have an [`Eager`](LogicalOperator::Eager) between them, which ends
/// the chain.
///
/// Where one write of a chain needs its rows read first, they are read under
/// the lowest one: between two of them the lower would run for all the rows
/// before the upper runs for one.
struct Chain<'a> {
    /// From the top down.
    writes: Vec<&'a LogicalOperator>,
    /// What the lowest write reads: nothing for a `CREATE` that starts the
    /// statement.
    input: Option<&'a LogicalOperator>,
}

impl<'a> Chain<'a> {
    /// The chain with its top at `op`: without writes when `op` is none.
    fn of(op: &'a LogicalOperator) -> Self {
        let mut chain = Self {
            writes: Vec::new(),
            input: Some(op),
        };
        while let Some(write) = chain.input
            && writes_row_by_row(write)
        {
            chain.writes.push(write);
            chain.input = write.each_child().next();
        }
        chain
    }

    /// The rows the chain passes on, `None` when it needs them read first.
    fn rows(&self) -> Option<Rows<'a>> {
        let mut rows = match self.input {
            Some(input) => Rows::of(input)?,
            None => Rows::starting(false),
        };
        for write in self.writes.iter().rev() {
            if Changes::to(changed_variables(write)).reach(&rows) {
                return None;
            }
            rows.add_made(write);
        }
        Some(rows)
    }
}

/// Whether `op` is a `CREATE`, `SET`, `REMOVE` or `DELETE`, or a label change:
/// every write but a `MERGE`.
fn is_a_write(op: &LogicalOperator) -> bool {
    matches!(
        op,
        LogicalOperator::CreateNode(_)
            | LogicalOperator::CreateEdge(_)
            | LogicalOperator::Create(_)
            | LogicalOperator::Delete(_)
            | LogicalOperator::SetProperty(_)
            | LogicalOperator::AddLabel(_)
            | LogicalOperator::RemoveLabel(_)
    )
}

fn created_variable(element: &CreateElement) -> Option<&str> {
    match element {
        CreateElement::Node { variable, .. } => Some(variable),
        CreateElement::Edge { variable, .. } => variable.as_deref(),
    }
}

/// Whether `element` is a node without labels and properties, which may be one
/// of the row that the pattern only names (`CREATE (n)-[:R]->(:X)`, see
/// `build_creation`).
fn is_bare(element: &CreateElement) -> bool {
    matches!(element, CreateElement::Node { labels, properties, .. }
        if labels.is_empty() && properties.is_empty())
}

/// The variables of the rows `create` runs on, `None` when they are not
/// known; no variable where it has no [bare](is_bare) node, which alone needs
/// them (see [`makes`]). `row` holds the variables a subquery's `create` runs
/// for.
fn bound_before(create: &CreateOp, row: Option<&HashSet<String>>) -> Option<HashSet<String>> {
    match &create.input {
        Some(input) if create.elements.iter().any(is_bare) => input.bound_variables(row),
        _ => Some(HashSet::new()),
    }
}

/// Whether a `CREATE` makes `element`, or only names a node of the row, whose
/// variables are `bound` (see [`bound_before`]): `None` when that is not known.
fn makes(element: &CreateElement, bound: Option<&HashSet<String>>) -> Option<bool> {
    match element {
        CreateElement::Node { variable, .. } if is_bare(element) => {
            bound.map(|bound| !bound.contains(variable))
        }
        _ => Some(true),
    }
}

/// What a write changes of the nodes and edges its rows may read. Those it
/// makes are none: no row before had them.
#[derive(Default)]
struct Changes<'a> {
    /// The variables of its rows it changes or deletes the element of.
    own: Vec<&'a str>,
    /// Whether it can change an element no variable of its rows names.
    any: bool,
}

impl<'a> Changes<'a> {
    fn to(own: Vec<&'a str>) -> Self {
        Self { own, any: false }
    }

    /// Whether the rows of `input` are read whole before this change (see
    /// [`reads_its_rows_first`]).
    fn needs_the_rows_of(&self, input: &LogicalOperator) -> bool {
        Rows::of(input).is_none_or(|rows| self.reach(&rows))
    }

    /// Whether a later row of `rows` can read what an earlier one changed.
    fn reach(&self, rows: &Rows<'_>) -> bool {
        let changes = self.any || !self.own.is_empty();
        let elsewhere = |own: &Vec<&str>| self.any || self.own.iter().any(|v| !own.contains(v));
        (rows.read_late && changes) || rows.scan.as_ref().is_some_and(elsewhere)
    }

    /// Adds what the writes at and below `op` change, in the body a `CALL`,
    /// `FOREACH` or `MERGE` of a path runs for each row (`row`: its variables,
    /// `None` when they are not known).
    fn add_body(&mut self, op: &'a LogicalOperator, row: Option<&HashSet<String>>) {
        if let LogicalOperator::Apply(apply) = op {
            let mut inner = Self::default();
            inner.add_body(&apply.subplan, apply.input.bound_variables(row).as_ref());
            self.any |= inner.any;
            for name in inner.own {
                self.add(name, &apply.input, row);
            }
            self.add_body(&apply.input, row);
        } else {
            self.any |= changes_any(op);
            for input in op.each_child() {
                for name in changed_variables(op) {
                    self.add(name, input, row);
                }
                self.add_body(input, row);
            }
        }
    }

    /// Adds a change of the variable `name` of the rows of `input`.
    fn add(&mut self, name: &'a str, input: &'a LogicalOperator, row: Option<&HashSet<String>>) {
        match Origin::of(name, input, row) {
            Origin::Made => {}
            Origin::Row(name) => self.own.push(name),
            Origin::Edge | Origin::Value | Origin::Unknown => self.any = true,
        }
    }
}

/// The variables a `SET`, `REMOVE` or `DELETE` changes the element of.
fn changed_variables(op: &LogicalOperator) -> Vec<&str> {
    match op {
        LogicalOperator::SetProperty(set) => vec![&set.variable],
        LogicalOperator::AddLabel(add) => vec![&add.variable],
        LogicalOperator::RemoveLabel(remove) => vec![&remove.variable],
        LogicalOperator::Delete(delete) => delete.variables.iter().map(String::as_str).collect(),
        _ => Vec::new(),
    }
}

/// Whether `op` itself, not an operator below it, can change an element that
/// is no variable of its rows: a `MERGE` with `ON MATCH`, a procedure that
/// writes, and any write this module does not look into.
fn changes_any(op: &LogicalOperator) -> bool {
    match op {
        LogicalOperator::Merge(merge) => changes_a_node(merge),
        LogicalOperator::MergeRelationship(merge) => !merge.on_match.is_empty(),
        // The operators of most bodies, which the walk below need not ask.
        LogicalOperator::ParameterScan(_)
        | LogicalOperator::NodeScan(_)
        | LogicalOperator::Expand(_)
        | LogicalOperator::Filter(_)
        | LogicalOperator::Project(_)
        | LogicalOperator::Return(_)
        | LogicalOperator::Join(_)
        | LogicalOperator::Otherwise(_) => false,
        op if is_a_write(op) => false,
        op => op.has_mutations() && !op.each_child().any(LogicalOperator::has_mutations),
    }
}

/// Where a variable in the body of a subquery comes from.
enum Origin<'a> {
    /// The body made it for this row.
    Made,
    /// It is this variable of the row the body runs for.
    Row(&'a str),
    /// It is an edge the body's pattern matched, or its `MERGE` merged.
    Edge,
    /// It is a value of a list without elements, or of a file.
    Value,
    /// Anything else.
    Unknown,
}

impl<'a> Origin<'a> {
    /// Follows `name` down from the rows of `op` to where it is bound, in a
    /// body that runs for the variables `row`.
    fn of(mut name: &'a str, mut op: &'a LogicalOperator, row: Option<&HashSet<String>>) -> Self {
        /// The name below a projection of the output `name`, `None` for a
        /// value. A name it does not output is the input's own when it
        /// `passes_on` those.
        fn below<'a>(
            name: &'a str,
            mut outputs: impl Iterator<Item = (&'a LogicalExpression, Option<&'a str>)>,
            passes_on: bool,
        ) -> Option<&'a str> {
            let found = outputs.find(|(expression, alias)| match (alias, expression) {
                (Some(alias), _) => *alias == name,
                (None, LogicalExpression::Variable(variable)) => variable == name,
                _ => false,
            });
            match found {
                Some((LogicalExpression::Variable(variable), _)) => Some(variable.as_str()),
                Some(_) => None,
                None => passes_on.then_some(name),
            }
        }

        loop {
            let input = match op {
                LogicalOperator::ParameterScan(_) => return Self::Row(name),
                LogicalOperator::CreateNode(create) if create.variable == name => {
                    return Self::Made;
                }
                LogicalOperator::CreateEdge(create) if create.variable.as_deref() == Some(name) => {
                    return Self::Made;
                }
                LogicalOperator::Create(create)
                    if create
                        .elements
                        .iter()
                        .find(|element| created_variable(element) == Some(name))
                        .is_some_and(|element| {
                            makes(element, bound_before(create, row).as_ref()) == Some(true)
                        }) =>
                {
                    return Self::Made;
                }
                LogicalOperator::Expand(expand)
                    if expand.edge_variable.as_deref() == Some(name) && !expand.quantified =>
                {
                    return Self::Edge;
                }
                LogicalOperator::Expand(expand)
                    if expand.edge_variable.as_deref() != Some(name)
                        && expand.to_variable != name
                        && expand.path_alias.as_deref() != Some(name) =>
                {
                    Some(&*expand.input)
                }
                LogicalOperator::MergeRelationship(merge) if merge.variable == name => {
                    return Self::Edge;
                }
                LogicalOperator::MergeRelationship(merge) => Some(&*merge.input),
                LogicalOperator::Merge(merge) if merge.variable != name => Some(&*merge.input),
                LogicalOperator::NodeScan(scan) if scan.variable != name => scan.input.as_deref(),
                LogicalOperator::Project(project) => {
                    let outputs = project
                        .projections
                        .iter()
                        .map(|output| (&output.expression, output.alias.as_deref()));
                    match below(name, outputs, project.pass_through_input) {
                        Some(variable) => name = variable,
                        None => return Self::Unknown,
                    }
                    Some(&*project.input)
                }
                LogicalOperator::Return(ret) => {
                    let outputs = ret
                        .items
                        .iter()
                        .map(|item| (&item.expression, item.alias.as_deref()));
                    match below(name, outputs, false) {
                        Some(variable) => name = variable,
                        None => return Self::Unknown,
                    }
                    Some(&*ret.input)
                }
                LogicalOperator::Unwind(unwind)
                    if unwind.variable != name
                        && unwind.ordinality_var.as_deref() != Some(name)
                        && unwind.offset_var.as_deref() != Some(name) =>
                {
                    Some(&*unwind.input)
                }
                LogicalOperator::Unwind(unwind) => {
                    let mut read = HashSet::new();
                    collect_expression_variables(&unwind.expression, &mut read);
                    let is_value = |name: &String| {
                        matches!(Origin::of(name, &unwind.input, row), Origin::Value)
                    };
                    let values = unwind.variable != name
                        || !has_subquery(&unwind.expression) && read.iter().all(is_value);
                    return if values { Self::Value } else { Self::Unknown };
                }
                LogicalOperator::LoadData(load) if load.variable == name => return Self::Value,
                // A `MERGE` of a path in a `FOREACH`: its first branch matches
                // the pattern, the other makes it.
                LogicalOperator::Apply(apply) => {
                    let LogicalOperator::Otherwise(merge) = &*apply.subplan else {
                        return Self::Unknown;
                    };
                    let row = apply.input.bound_variables(row);
                    let origin = |branch| Self::of(name, branch, row.as_ref());
                    return match (origin(&merge.left), origin(&merge.right)) {
                        (Self::Edge, Self::Made) => Self::Edge,
                        _ => Self::Unknown,
                    };
                }
                LogicalOperator::Filter(_)
                | LogicalOperator::Skip(_)
                | LogicalOperator::Limit(_)
                | LogicalOperator::Distinct(_)
                | LogicalOperator::Sort(_)
                | LogicalOperator::Eager(_) => op.each_child().next(),
                write if is_a_write(write) => write.each_child().next(),
                _ => None,
            };
            let Some(input) = input else {
                return Self::Unknown;
            };
            op = input;
        }
    }
}

/// Whether the planner reads the whole input of the write `op` before the
/// write's first row, so that no row reads what the write did for a row
/// before it (ISO/IEC 39075:2024 and openCypher: a clause reads the graph as
/// the clause before it left it). It does
///
/// - when the input is not read in one pass ([`read_in_one_pass`]), whatever
///   the write does;
/// - when the write changes elements and an expression reads the graph above
///   an `UNWIND`, a sort, an aggregate or another such step, where one
///   element can be in several rows: `UNWIND range(1, 3) AS i WITH n, i,
///   n.age AS p SET n.age = 100`;
/// - when a scan still gives the rows and the write can change an element
///   other than the row's own, which the scan reaches later: a `MERGE` with
///   `ON MATCH`, or a `CALL` or `FOREACH` that finds what it changes.
///
/// A write that only makes elements changes none. The step goes right under
/// the write, or under the lowest of a [chain](Chain) of them, which still runs
/// row by row: its values, and the body of a `CALL` or `FOREACH`, see what it
/// did for the rows before.
///
/// A `MERGE`, and a `CALL` or `FOREACH`, that writes only edges it merges or
/// makes and nodes it makes takes its rows as they come where the input reads no
/// edge and scans no label those nodes get: the bulk load of edges between nodes
/// a lookup finds (`UNWIND $rows AS row MATCH (a {id: row.a}) MATCH (b {id:
/// row.b}) MERGE (a)-[r:R]->(b) ON MATCH SET r.n = row.n`) keeps no rows.
///
/// The translators ask [`read_in_one_pass`] alone (see
/// [`Touched::meets_pending`]): the optimizer may still move what reads late.
fn reads_its_rows_first(op: &LogicalOperator) -> bool {
    match op {
        LogicalOperator::Merge(merge) => merge_reads_its_rows_first(merge),
        LogicalOperator::MergeRelationship(merge) => edge_merge_reads_its_rows_first(merge),
        LogicalOperator::Apply(apply) => body_reads_its_rows_first(apply),
        write if writes_row_by_row(write) => Chain::of(write).rows().is_none(),
        _ => false,
    }
}

/// [`reads_its_rows_first`] of a [chain](Chain) whose top is a `CREATE` (no
/// `changed` variable), or a `SET`, `REMOVE` or `DELETE` of the elements of the
/// variables `changed`, above `input`.
pub(super) fn chain_reads_its_rows_first(changed: Vec<&str>, input: &LogicalOperator) -> bool {
    let rows = Chain::of(input).rows();
    rows.is_none_or(|rows| Changes::to(changed).reach(&rows))
}

/// Whether `root` writes, and no write of it [reads its rows
/// first](reads_its_rows_first), those in the body of a subquery included.
pub(crate) fn writes_without_their_rows_first(root: &LogicalOperator) -> bool {
    root.has_mutations() && {
        let mut found = Vec::new();
        find_rows_first(root, true, &mut found);
        found.is_empty()
    }
}

/// [`reads_its_rows_first`] of a `MERGE` of a node.
pub(crate) fn merge_reads_its_rows_first(merge: &MergeOp) -> bool {
    let changes = Changes {
        own: Vec::new(),
        any: changes_a_node(merge),
    };
    let labels = merge.labels.iter().chain(&merge.on_create_labels);
    let made = MadeNodes(Some(labels.map(String::as_str).collect()));
    changes.needs_the_rows_of(&merge.input) && (changes.any || !made.are_not_read_by(&merge.input))
}

/// [`reads_its_rows_first`] of a `MERGE` of an edge between two nodes of the
/// row.
pub(crate) fn edge_merge_reads_its_rows_first(merge: &MergeRelationshipOp) -> bool {
    let changes = Changes {
        own: Vec::new(),
        any: !merge.on_match.is_empty(),
    };
    !MadeNodes::default().are_not_read_by(&merge.input) && changes.needs_the_rows_of(&merge.input)
}

/// [`reads_its_rows_first`] of a `CALL`, a `FOREACH` or a `MERGE` of a path,
/// which runs its body for each row.
pub(crate) fn body_reads_its_rows_first(apply: &ApplyOp) -> bool {
    if !apply.subplan.has_mutations() {
        return false;
    }
    // First with the names of the row not known, which every run of a small
    // Cypher `MERGE` of an edge between two nodes looked up by label passes: a
    // scan without one could read a node that may be the row's.
    if MadeNodes(Some(Vec::new())).are_not_read_by(&apply.input) && makes_unread_nodes(apply, None)
    {
        return false;
    }
    let row = apply.input.bound_variables(None);
    if row.is_some() && makes_unread_nodes(apply, row.as_ref()) {
        return false;
    }
    let mut changes = Changes::default();
    changes.add_body(&apply.subplan, row.as_ref());
    changes.needs_the_rows_of(&apply.input)
}

/// Whether the body of `apply` writes only nodes and edges it made, and no
/// row can read them. `row` holds the variables of the rows; `None` says that
/// they are not known (an empty set would say that the body made the row's own
/// nodes), and then this passes no body that it would not pass with them.
fn makes_unread_nodes(apply: &ApplyOp, row: Option<&HashSet<String>>) -> bool {
    let mut made = MadeNodes::default();
    made.add(&apply.subplan, row) && made.are_not_read_by(&apply.input)
}

/// Whether a `MERGE` of a node changes one it matches.
fn changes_a_node(merge: &MergeOp) -> bool {
    !merge.on_match.is_empty() || !merge.on_match_labels.is_empty()
}

/// The labels of the nodes a write makes, `None` while it makes none.
#[derive(Default)]
struct MadeNodes<'a>(Option<Vec<&'a str>>);

impl<'a> MadeNodes<'a> {
    /// Adds the nodes made at and below `op`, in a body that runs for the
    /// variables `row`; false when it writes anything but those and edges it
    /// made or matched. While `row` is not known, a node that may be the row's
    /// counts as made.
    fn add(&mut self, op: &'a LogicalOperator, row: Option<&HashSet<String>>) -> bool {
        if let LogicalOperator::Apply(apply) = op {
            return self.add(&apply.input, row)
                && self.add(&apply.subplan, apply.input.bound_variables(row).as_ref());
        }
        let input = op.each_child().next();
        let mut node = |labels: &'a [String]| {
            self.0
                .get_or_insert_default()
                .extend(labels.iter().map(String::as_str));
        };
        let only = match op {
            LogicalOperator::Create(create) => {
                let bound = row.and_then(|_| bound_before(create, row));
                for element in &create.elements {
                    if let CreateElement::Node { labels, .. } = element
                        && makes(element, bound.as_ref()) != Some(false)
                    {
                        node(labels);
                    }
                }
                true
            }
            LogicalOperator::CreateNode(create) => {
                node(&create.labels);
                true
            }
            // An edge MERGE sets properties of its edge alone.
            LogicalOperator::CreateEdge(_) | LogicalOperator::MergeRelationship(_) => true,
            LogicalOperator::Merge(merge) => {
                node(&merge.labels);
                node(&merge.on_create_labels);
                !changes_a_node(merge)
            }
            LogicalOperator::SetProperty(set) => input.is_some_and(|input| {
                matches!(
                    Origin::of(&set.variable, input, row),
                    Origin::Made | Origin::Edge
                )
            }),
            LogicalOperator::AddLabel(add) => {
                node(&add.labels);
                input.is_some_and(|input| {
                    matches!(Origin::of(&add.variable, input, row), Origin::Made)
                })
            }
            op => !is_a_write(op) && !changes_any(op),
        };
        only && op.each_child().all(|input| self.add(input, row))
    }

    /// Whether `op`, the input of the write, reads neither an edge nor a
    /// label of these nodes.
    fn are_not_read_by(&self, op: &LogicalOperator) -> bool {
        let reads_neither = match op {
            // Every run of a small write asks this of its lookups.
            LogicalOperator::NodeScan(scan) => {
                return self.0.as_ref().is_none_or(|labels| {
                    scan.label
                        .as_deref()
                        .is_some_and(|label| !labels.contains(&label))
                }) && (scan.input.as_deref())
                    .is_none_or(|input| self.are_not_read_by(input));
            }
            LogicalOperator::Filter(filter) => {
                return !has_subquery(&filter.predicate) && self.are_not_read_by(&filter.input);
            }
            LogicalOperator::Empty
            | LogicalOperator::LoadData(_)
            | LogicalOperator::Project(_)
            | LogicalOperator::Return(_)
            | LogicalOperator::Unwind(_)
            | LogicalOperator::Skip(_)
            | LogicalOperator::Limit(_)
            | LogicalOperator::Distinct(_)
            | LogicalOperator::Aggregate(_)
            | LogicalOperator::Sort(_)
            | LogicalOperator::Eager(_)
            | LogicalOperator::Join(_)
            | LogicalOperator::SubqueryJoin(_)
            | LogicalOperator::LeftJoin(_) => true,
            _ => false,
        };
        reads_neither
            && !op.expressions().into_iter().any(has_subquery)
            && op.each_child().all(|input| self.are_not_read_by(input))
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
    collect(root, reads_after_the_write, &mut found);
    found
}

/// The writes in `root` the planner gives their rows once they are all read
/// (see [`reads_its_rows_first`]; of a [chain](Chain) the lowest, which takes
/// them for all of it), for EXPLAIN to mark; the subplan of an Apply
/// is not searched, as in [`clauses_after_a_write`].
pub(crate) fn writes_with_their_rows_first(root: &LogicalOperator) -> Vec<&LogicalOperator> {
    let mut found = Vec::new();
    find_rows_first(root, false, &mut found);
    found
}

/// Adds the writes at and below `op` whose input is read whole first (see
/// [`reads_its_rows_first`]): of a [chain](Chain) the lowest, once. With
/// `bodies` those in the subplan of an Apply too.
fn find_rows_first<'a>(
    op: &'a LogicalOperator,
    bodies: bool,
    found: &mut Vec<&'a LogicalOperator>,
) {
    let chain = Chain::of(op);
    if let Some(lowest) = chain.writes.last() {
        if chain.rows().is_none() {
            found.push(lowest);
        }
        if let Some(input) = chain.input {
            find_rows_first(input, bodies, found);
        }
        return;
    }
    if reads_its_rows_first(op) {
        found.push(op);
    }
    match op {
        LogicalOperator::Apply(apply) if !bodies => find_rows_first(&apply.input, bodies, found),
        _ => {
            for child in op.each_child() {
                find_rows_first(child, bodies, found);
            }
        }
    }
}

/// Adds the operators at and below `op` that `wanted` picks.
fn collect<'a>(
    op: &'a LogicalOperator,
    wanted: fn(&LogicalOperator) -> bool,
    found: &mut Vec<&'a LogicalOperator>,
) {
    if wanted(op) {
        found.push(op);
    }
    match op {
        LogicalOperator::Apply(apply) => collect(&apply.input, wanted, found),
        _ => {
            for child in op.each_child() {
                collect(child, wanted, found);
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

/// Whether `expression` scores a text of a property `which` names, which weighs
/// it against all the others of its index. A `text_match` reads the text of its
/// own node alone.
pub(crate) fn scores_a_text(expression: &LogicalExpression, which: &dyn Fn(&str) -> bool) -> bool {
    let mut pending = vec![expression];
    while let Some(expression) = pending.pop() {
        if let LogicalExpression::FunctionCall {
            callee: Callee::Builtin(BuiltinFunction::TextScore),
            args,
            ..
        } = expression
            && !matches!(args.first(), Some(LogicalExpression::Property { property, .. })
                if !which(property))
        {
            return true;
        }
        expression_children(expression, &mut |child| {
            if let Node::Expression(child) = child {
                pending.push(child);
            }
        });
    }
    false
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
    /// The properties of the nodes and edges made.
    makes: HashSet<&'a str>,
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
            let Some(input) = op.each_child().next() else {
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

    /// Whether this may change which texts of the property `name` an index holds.
    pub(crate) fn changes_texts_of(&self, name: &str) -> bool {
        !self.labels.is_empty()
            || self.makes.contains(name)
            || [None, Some(name)]
                .iter()
                .any(|set| self.sets.contains_key(set))
    }

    /// Whether `part` of a value of this clause, a `SET` over the rows of `input`, is read for
    /// every row before the clause (ISO/IEC 39075:2024 13.3): it may read what the clause writes,
    /// through variables the clause has no item on, one of which may hold an element another row
    /// writes. A value computed from such parts stays, as some rows may skip it
    /// (`CASE WHEN a.k > 0 THEN 1 / b.k END`): only what looks into an element moves, and
    /// neither a property nor `date(b.s)` holds one (`b.list[0]`, `date(b.s).year`).
    pub(crate) fn reads_before(
        &self,
        part: &LogicalExpression,
        input: &LogicalOperator,
        row: Option<&HashSet<String>>,
    ) -> bool {
        use BuiltinFunction::{Keys, Properties, PropertyValues};
        use LogicalExpression::{
            Binary, Case, IndexAccess, List, Map, MapAccess, SliceAccess, Unary, Variable,
        };
        use grafeo_core::execution::operators::FunctionGroup::{GraphElement, Path, Text};
        let mut root = part;
        while let IndexAccess { base, .. } | MapAccess { base, .. } = root {
            root = base;
        }
        let is_read = match (root.called(), part) {
            (Some(function), _) => {
                matches!(function, Keys | Properties | PropertyValues)
                    || matches!(function.group(), GraphElement | Path | Text)
            }
            (_, Binary { .. } | Unary { .. } | Case { .. } | List(_) | Map(_)) => false,
            (_, SliceAccess { .. }) => false,
            _ => matches!(root, Variable(_)) || std::ptr::eq(root, part),
        };
        let (mut reads, mut names) = (Touched::default(), HashSet::new());
        reads.add_read(part, false);
        collect_expression_variables(part, &mut names);
        let is_written = |name: &String| {
            let mut written = self.sets.values().chain([&self.labels]);
            written.any(|entities| entities.contains(&Some(name.as_str())))
        };
        let is_shared =
            |name: &String| !matches!(Origin::of(name, input, row), Origin::Value | Origin::Made);
        is_read
            && !has_subquery(part)
            && !scores_a_text(part, &|_| true)
            && reads.reads_what_is_written(self)
            && !names.iter().any(is_written)
            && names.iter().any(is_shared)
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
                        property == STAR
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
                        _ if property != STAR => sets(Some(property)),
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
                    self.add_read(value, property == STAR);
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
        for (property, value) in properties {
            self.makes.insert(property);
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
        ExpandOp, FilterOp, JoinOp, JoinType, LeftJoinOp, LimitOp, LoadDataFormat, LoadDataOp,
        NodeScanOp, PathMode, Projection, ReturnItem, SetPropertyOp,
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
            group_variables: Vec::new(),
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

    /// The rows of a file hold maps, no nodes or edges, so nothing in them
    /// changes: a load keeps no rows before a `MERGE` with `ON MATCH`, where
    /// the same clauses over a repeated node do.
    #[test]
    fn a_merge_keeps_no_rows_of_a_file() {
        let load = LogicalOperator::LoadData(LoadDataOp {
            format: LoadDataFormat::Csv,
            with_headers: true,
            path: "people.csv".to_string(),
            variable: "row".to_string(),
            field_terminator: None,
        });
        for (rows, first) in [(load, false), (scan("row"), true)] {
            let repeated = LogicalOperator::Unwind(UnwindOp {
                expression: LogicalExpression::Parameter("list".to_string()),
                variable: "i".to_string(),
                ordinality_var: None,
                offset_var: None,
                input: Box::new(rows),
            });
            let merge = LogicalOperator::Merge(MergeOp {
                variable: "p".to_string(),
                labels: vec!["Person".to_string()],
                match_properties: vec![("id".to_string(), property("row", "id"))],
                on_create: Vec::new(),
                on_match: vec![("email".to_string(), property("row", "email"))],
                on_create_labels: Vec::new(),
                on_match_labels: Vec::new(),
                index_hint: None,
                input: Box::new(filter(property("row", "email"), repeated)),
            });
            assert_eq!(reads_its_rows_first(&merge), first, "{merge:?}");
        }
    }

    /// A name that a `LET`, `UNWIND` or `FOR` gives again is not the scan's node
    /// any more, so a change of it may meet a row still to come; the scan's node
    /// keeps its rows apart under any name.
    #[test]
    fn a_name_given_again_is_not_the_node_of_the_scan() {
        let other = || LogicalExpression::Parameter("p".to_string());
        let given = |items: [(LogicalExpression, &str); 2]| {
            LogicalOperator::Project(ProjectOp {
                projections: items
                    .into_iter()
                    .map(|(expression, alias)| Projection {
                        expression,
                        alias: Some(alias.to_string()),
                    })
                    .collect(),
                input: Box::new(scan("n")),
                pass_through_input: true,
                group_variables: Vec::new(),
            })
        };
        let unwound = |variable: &str, ordinality: Option<&str>, offset: Option<&str>| {
            LogicalOperator::Unwind(UnwindOp {
                expression: other(),
                variable: variable.to_string(),
                ordinality_var: ordinality.map(str::to_string),
                offset_var: offset.map(str::to_string),
                input: Box::new(scan("n")),
            })
        };
        for (rows, scanned, others) in [
            (given([(variable("n"), "m"), (other(), "n")]), "m", "n"),
            (given([(other(), "n"), (variable("n"), "m")]), "m", "n"),
            (given([(variable("n"), "n"), (other(), "m")]), "n", "m"),
            (unwound("m", Some("o"), Some("f")), "n", "m"),
        ] {
            let first = |name| chain_reads_its_rows_first(vec![name], &rows);
            assert!(!first(scanned), "{scanned} of {rows:?}");
            assert!(first(others), "{others} of {rows:?}");
        }
        for rows in [
            unwound("n", None, None),
            unwound("m", Some("n"), None),
            unwound("m", None, Some("n")),
        ] {
            assert!(chain_reads_its_rows_first(vec!["n"], &rows), "{rows:?}");
        }
    }

    /// The optimizer notes on the plan that no write needs its rows first only
    /// where none does, in the body of a subquery either. A plan the optimizer
    /// did not see is not marked.
    #[cfg(feature = "cypher")]
    #[test]
    fn the_optimizer_marks_a_plan_whose_writes_take_their_rows_as_they_come() {
        const TWICE: &str = "MATCH (a:P) UNWIND [1, 2] AS i";
        for (statement, marked) in [
            ("CREATE (:P {k: 1})", true),
            ("MATCH (a:P) SET a.k = 1, a.n = a.k", true),
            ("MATCH (a:P {k: 1}), (b:P {k: 2}) MERGE (a)-[:R]->(b)", true),
            (&format!("{TWICE} SET a.n = i"), true),
            (&format!("{TWICE} WITH a, a.n AS n SET a.n = n"), false),
            (
                &format!("{TWICE} UNWIND [a] AS b SET a.n = i, b.m = i"),
                false,
            ),
            (&format!("{TWICE} FOREACH (x IN [1] | SET a.n = x)"), true),
            (
                "MATCH (a:P) CALL { WITH a UNWIND [1, 2] AS i WITH a, a.n AS n SET a.n = n }",
                false,
            ),
            // Nothing to decide, and rows not known to come in one pass.
            ("MATCH (a:P) RETURN a.k", false),
            ("MATCH (a:P) CALL mine(a.k) YIELD n SET a.n = n", false),
        ] {
            let plan = crate::query::translators::cypher::translate(
                statement,
                &grafeo_adapters::query::limits::ParseLimits::default(),
            )
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
            assert!(!plan.no_rows_first, "{statement}");
            let plan = crate::query::optimizer::Optimizer::new()
                .optimize(plan)
                .unwrap();
            assert_eq!(plan.no_rows_first, marked, "{statement}");
        }
    }

    /// Runs `check` on every operator of the Cypher `statement` that runs a body
    /// for each row.
    #[cfg(feature = "cypher")]
    fn for_each_body(statement: &str, check: &mut dyn FnMut(&ApplyOp)) {
        fn walk(op: &LogicalOperator, check: &mut dyn FnMut(&ApplyOp)) {
            if let LogicalOperator::Apply(apply) = op {
                check(apply);
            }
            for input in op.children() {
                walk(input, check);
            }
        }
        let plan = crate::query::translators::cypher::translate(
            statement,
            &grafeo_adapters::query::limits::ParseLimits::default(),
        )
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
        walk(&plan.root, check);
    }

    /// The names of the row are asked for where a node of the pattern can be
    /// one that an earlier clause made, or bound without a label.
    #[cfg(feature = "cypher")]
    #[test]
    fn a_merge_that_reads_a_node_of_an_earlier_clause_asks_for_the_names_of_the_row() {
        for (statement, asks) in [
            ("MATCH (a:P), (b:P) MERGE (a)-[:R]->(b)", false),
            ("CREATE (a:P) WITH a MATCH (b:P) MERGE (a)-[:R]->(b)", true),
            ("MERGE (a:P) WITH a MATCH (b:P) MERGE (a)-[:R]->(b)", true),
            ("MATCH (a), (b:P) MERGE (a)-[:R]->(b)", true),
            ("MATCH (a:P)-[:R]->(b:P) MERGE (b)-[:R]->(a)", true),
        ] {
            let mut bodies = 0;
            for_each_body(statement, &mut |apply| {
                bodies += 1;
                assert_eq!(!makes_unread_nodes(apply, None), asks, "{statement}");
            });
            assert_eq!(bodies, 1, "{statement}");
        }
    }

    /// With the names of the row not known, the check passes no body that it
    /// does not pass with them, so asking that first changes no decision; with
    /// an empty set it would.
    #[cfg(feature = "cypher")]
    #[test]
    fn a_body_passes_without_the_names_of_the_row_only_if_it_does_with_them() {
        let inputs = [
            "MATCH (a:P {k: 1}), (b:P {k: 2})",
            "MATCH (a:P), (b)",
            "MATCH (a), (b)",
            "MATCH (a:X), (b:P)",
            "MATCH (a:P)-[:R]->(b:P)",
            "UNWIND [1, 2] AS i MATCH (a:P {k: i}), (b:P)",
            "CREATE (a:P) WITH a MATCH (b:P)",
            "CREATE (a:P) WITH a MATCH (b)",
            "MERGE (a:P {k: 1}) WITH a MATCH (a)-[:R]->(b:P)",
        ];
        let bodies = [
            "CREATE (a)-[:R]->(b)",
            "CREATE (a)-[:R]->(m)",
            "CREATE (a)-[:R]->(m:X)",
            "CREATE (a)-[:R]->(b) SET a.v = 1",
            "CREATE (a)-[:R]->(m:X) SET m.v = 1",
            "CREATE (a)-[:R]->(m) SET m.v = 1",
            "CREATE (a)-[:R]->(m) SET m:P",
            "CREATE (a)-[r:R]->(m:X) SET r.v = 1",
            "MERGE (a)-[r:R]->(b) SET r.v = 1",
            "MERGE (a)-[r:R]->(m:X) SET m.v = 1",
            "SET a.v = 1",
            "CREATE (m:X) DELETE b",
            "FOREACH (y IN [1] | CREATE (a)-[:R]->(b))",
            "FOREACH (y IN [1] | CREATE (a)-[:R]->(m) SET a.v = 1)",
            "FOREACH (y IN [1] | MERGE (a)-[r:R]->(b) SET r.v = 1)",
        ];
        let statements = inputs.iter().flat_map(|input| {
            bodies
                .iter()
                .flat_map(move |body| {
                    [
                        format!("{input} FOREACH (x IN [1] | {body})"),
                        format!("{input} CALL {{ WITH a, b {body} }}"),
                        format!("{input} CALL {{ WITH * {body} }}"),
                    ]
                })
                .chain([
                    format!("{input} MERGE (a)-[:R]->(b)"),
                    format!("{input} MERGE (a)-[:R]->(m)-[:R]->(b)"),
                    format!("{input} MERGE (a)-[r:R]->(b) ON CREATE SET a.v = 1"),
                    format!("{input} MERGE (a)-[r:R]->(b) ON MATCH SET r.v = 1"),
                ])
        });
        let (mut passed, mut only_with_the_names, mut only_with_none) = (0, 0, 0);
        for statement in statements {
            for_each_body(&statement, &mut |apply| {
                let row = apply.input.bound_variables(None);
                let with_the_names = makes_unread_nodes(apply, row.as_ref());
                let without = makes_unread_nodes(apply, None);
                assert!(with_the_names || !without, "{statement}");
                let mut changes = Changes::default();
                changes.add_body(&apply.subplan, row.as_ref());
                assert_eq!(
                    body_reads_its_rows_first(apply),
                    apply.subplan.has_mutations()
                        && !with_the_names
                        && changes.needs_the_rows_of(&apply.input),
                    "{statement}"
                );
                passed += usize::from(without);
                only_with_the_names += usize::from(with_the_names && !without);
                let none = HashSet::new();
                only_with_none += usize::from(
                    !with_the_names && row.is_some() && makes_unread_nodes(apply, Some(&none)),
                );
            });
        }
        // Each answer occurs, or the statements above test nothing.
        assert!(passed > 0 && only_with_the_names > 0 && only_with_none > 0);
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
