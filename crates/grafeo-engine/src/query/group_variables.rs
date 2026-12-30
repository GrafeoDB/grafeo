//! The names a repeated GQL pattern binds to lists, and what a statement may
//! not do with them.
//!
//! Outside `((x)-[e]->(y)){1,3}` each of `x`, `e` and `y` is the list of the
//! elements it names, one per repetition (group variables, ISO/IEC 39075:2024
//! 16.7), while an element is needed for a property or a label, for a write and
//! to go on from in a pattern. Such a use is null, or a new node, when nobody
//! refuses it. The plan of a GQL or SQL/PGQ statement says which names are such
//! lists: a [`ProjectOp`] by its `group_variables`, an expand by its quantifier.
//! In Cypher, whose `[e*1..3]` makes the same expand, `e` is an ordinary list,
//! so its plans are not checked.

use std::collections::HashSet;

use grafeo_common::collections::GrafeoMap;
use grafeo_common::types::{STAR, Value};
use grafeo_common::utils::error::{Error, QueryError, Result};

use super::limits::{Node, expression_children, operator_expressions};
use super::optimizer::stays_in_place;
use super::plan::{
    AggregateFunction, AggregateOp, ApplyOp, BinaryOp, BuiltinFunction, Callee, CreateElement,
    EntityKind, LogicalExpression, LogicalOperator, ProjectOp, ReturnOp, ShortestPathOp,
    joined_path,
};
use super::translators::common::{GeneratedNames, collect_expression_variables};

/// The error of a use of `name`, a list of a repeated pattern, that needs one
/// of its elements. SQL/PGQ (`in_sql`) has no item of a list or property of a
/// value in its `COLUMNS`.
pub(crate) fn is_a_list(name: &str, kind: EntityKind, in_sql: bool) -> Error {
    let (element, beside) = match kind {
        EntityKind::Node => (
            "node",
            ", or name the first or the last node beside the pattern, as in (first) \
             ((x)-[:R]->(y)){1,3} (last)",
        ),
        EntityKind::Edge => ("edge", ""),
    };
    let read = if in_sql {
        format!(
            "return the list ({name}) or the properties of one of them \
             (properties(head({name})) or properties(last({name})))"
        )
    } else {
        format!("read one of them ({name}[0].name) or all ([v IN {name} | v.name])")
    };
    Error::from(QueryError::semantic(format!(
        "Variable '{name}' is a list here, with one {element} for each repetition of its pattern: \
         {read}{beside}"
    )))
}

/// The error of a repeated pattern with the name `name` that something else
/// binds as well: its list joins with nothing (ISO/IEC 39075:2024 16.4, Syntax
/// Rule 3).
pub(crate) fn named_elsewhere(name: &str, kind: EntityKind) -> Error {
    Error::from(QueryError::semantic(match kind {
        EntityKind::Node => format!(
            "Variable '{name}' is in a repeated pattern, which makes it a list, and is bound \
             outside it too: write the one node beside the pattern, as in ({name}) \
             (()-[:R]->(y)){{1,3}} (), or give the name inside it another one"
        ),
        EntityKind::Edge => format!(
            "Variable '{name}' is in a repeated pattern, which makes it a list, and is bound \
             outside it too: give the name inside it another one, as in -[{name}s:R]->{{1,3}}, and \
             ask for the one edge '{name}' outside it with WHERE {name} IN {name}s"
        ),
    }))
}

/// The error of an aggregate over `name`, a list of the nodes of a repeated
/// pattern: over a list of edges it counts the rows, or collects their lists,
/// and that would change with the standard's reading, one value per element.
fn aggregates_a_list(name: &str) -> Error {
    Error::from(QueryError::semantic(format!(
        "Variable '{name}' is a list here, with one node for each repetition of its pattern: \
         size({name}) counts its nodes; for one value over all rows, aggregate its last node, as in \
         avg({name}[-1].v), or a node named beside the pattern, as in ((x)-[:R]->(y)){{1,3}} (last)"
    )))
}

/// Refuses a statement whose plan uses a list of a repeated pattern as one of
/// its elements, or binds its name a second time.
///
/// # Errors
///
/// The semantic error of the first such use, with the ways out that SQL/PGQ
/// (`in_sql`) or GQL has.
pub(crate) fn check(plan: &LogicalOperator, in_sql: bool) -> Result<()> {
    let scope = Scope {
        in_sql,
        ..Scope::default()
    };
    names_of(plan, &scope).map(|_| ())
}

/// Refuses `condition`, which stands in a repeated pattern, where it reads one of `lists` as one
/// edge: the edges there that have a quantifier of their own.
///
/// # Errors
///
/// As [`check`].
pub(crate) fn check_condition<'a>(
    condition: &LogicalExpression,
    lists: impl Iterator<Item = &'a str>,
    in_sql: bool,
) -> Result<()> {
    let row: Row = lists
        .map(|name| (name.to_string(), Held::List(EntityKind::Edge)))
        .collect();
    let scope = Scope {
        rows: [Some(&row), None],
        outer: None,
        in_sql,
    };
    check_expression(condition, &scope)
}

/// `condition`, the `WHERE` of a part whose one edge, named `edge`, has `{1}` of its own: with
/// `[edge]` where only a list can stand, and whether there was such a place. In every other place
/// the name stays the edge.
pub(crate) fn with_edge_as_list(
    condition: LogicalExpression,
    edge: &str,
    names: &GeneratedNames,
) -> (LogicalExpression, bool) {
    let mut found = false;
    let condition = edge_as_list(condition, edge, names, &mut found);
    (condition, found)
}

fn edge_as_list(
    mut expression: LogicalExpression,
    edge: &str,
    names: &GeneratedNames,
    found: &mut bool,
) -> LogicalExpression {
    let mut list = |place: &mut LogicalExpression| {
        if variable_of(place) == Some(edge) {
            *place = LogicalExpression::List(vec![LogicalExpression::Variable(edge.to_string())]);
            *found = true;
        }
    };
    match &mut expression {
        LogicalExpression::FunctionCall {
            callee:
                Callee::Builtin(
                    BuiltinFunction::Size
                    | BuiltinFunction::Head
                    | BuiltinFunction::Last
                    | BuiltinFunction::Tail
                    | BuiltinFunction::Reverse,
                ),
            args,
            ..
        } => args.iter_mut().for_each(list),
        // `e['w']` is a property, `e[0]` an item, and any other index is what its value says
        LogicalExpression::IndexAccess { base, index } => match &**index {
            LogicalExpression::Literal(Value::String(_)) => {}
            LogicalExpression::Literal(_) => list(base),
            _ if variable_of(base) == Some(edge) => {
                let property = (**base).clone();
                list(base);
                let item = std::mem::replace(&mut **base, LogicalExpression::Literal(Value::Null));
                // Bound where it must run once, or may hold another such index: the work would
                // double with each
                let mut read = HashSet::new();
                collect_expression_variables(index, &mut read);
                let bound =
                    (stays_in_place(index) || read.contains(edge)).then(|| names.next("_index_"));
                let written = (**index).clone();
                if let Some(name) = &bound {
                    **index = LogicalExpression::Variable(name.clone());
                }
                // Null for what is no text
                let is_text = LogicalExpression::Binary {
                    left: index.clone(),
                    op: BinaryOp::StartsWith,
                    right: Box::new(LogicalExpression::Literal(Value::from(""))),
                };
                **base = LogicalExpression::Case {
                    operand: None,
                    when_clauses: vec![(is_text, property)],
                    else_clause: Some(Box::new(item)),
                };
                if let Some(variable) = bound {
                    let first = Box::new(LogicalExpression::Literal(Value::Int64(0)));
                    let by_value = LogicalExpression::IndexAccess {
                        base: base.clone(),
                        index: std::mem::replace(index, first),
                    };
                    **base = LogicalExpression::ListComprehension {
                        variable,
                        list_expr: Box::new(LogicalExpression::List(vec![written])),
                        filter_expr: None,
                        map_expr: Box::new(by_value),
                    };
                }
            }
            _ => {}
        },
        LogicalExpression::SliceAccess { base: place, .. }
        | LogicalExpression::ListComprehension {
            list_expr: place, ..
        }
        | LogicalExpression::ListPredicate {
            list_expr: place, ..
        }
        | LogicalExpression::Reduce { list: place, .. }
        | LogicalExpression::Binary {
            op: BinaryOp::In,
            right: place,
            ..
        } => list(place),
        LogicalExpression::Binary {
            op: BinaryOp::Concat,
            left,
            right,
        } => {
            list(left);
            list(right);
        }
        _ => {}
    }
    in_children_that_see(expression, edge, |child| {
        edge_as_list(child, edge, names, found)
    })
}

/// `expression` with `inside` applied to each child in which `name` is the one around it: a name
/// bound inside the expression hides it.
fn in_children_that_see(
    expression: LogicalExpression,
    name: &str,
    mut inside: impl FnMut(LogicalExpression) -> LogicalExpression,
) -> LogicalExpression {
    match expression {
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } if variable == name => LogicalExpression::ListComprehension {
            variable,
            list_expr: Box::new(inside(*list_expr)),
            filter_expr,
            map_expr,
        },
        LogicalExpression::ListPredicate {
            kind,
            variable,
            list_expr,
            predicate,
        } if variable == name => LogicalExpression::ListPredicate {
            kind,
            variable,
            list_expr: Box::new(inside(*list_expr)),
            predicate,
        },
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } if accumulator == name || variable == name => LogicalExpression::Reduce {
            accumulator,
            initial: Box::new(inside(*initial)),
            variable,
            list: Box::new(inside(*list)),
            expression,
        },
        other => other.map_children(inside),
    }
}

/// What `variable` is a list of in the rows of `plan`, when it is one of a
/// repeated pattern: the nearest clause that binds the name is such a pattern,
/// or passes its list on unchanged (`WITH b, e`). A later pattern, UNWIND or
/// WITH that binds the name to something else hides it.
pub(crate) fn list_in(plan: &LogicalOperator, variable: &str) -> Option<EntityKind> {
    match plan {
        LogicalOperator::Expand(expand) if expand.edge_variable.as_deref() == Some(variable) => {
            (!expand.binds_one_edge()).then_some(EntityKind::Edge)
        }
        LogicalOperator::ShortestPath(search)
            if edges_of(search).any(|(name, _)| name == variable) =>
        {
            edges_of(search)
                .any(|(name, quantified)| name == variable && quantified)
                .then_some(EntityKind::Edge)
        }
        LogicalOperator::Project(project) => {
            let mark = project
                .group_variables
                .iter()
                .find(|(name, _)| name == variable);
            if let Some((_, kind)) = mark {
                return Some(*kind);
            }
            let columns = project.projections.iter();
            match column_of(columns.map(|p| (p.alias.as_ref(), &p.expression)), variable) {
                Some(column) => list_in(&project.input, variable_of(column)?),
                None if project.pass_through_input => list_in(&project.input, variable),
                None => None,
            }
        }
        LogicalOperator::Return(ret) => {
            let columns = ret.items.iter();
            match column_of(
                columns.map(|item| (item.alias.as_ref(), &item.expression)),
                variable,
            ) {
                Some(column) => list_in(&ret.input, variable_of(column)?),
                None if ret.is_star() => list_in(&ret.input, variable),
                None => None,
            }
        }
        LogicalOperator::Aggregate(aggregate) => {
            let grouped = aggregate
                .group_by
                .iter()
                .any(|key| matches!(key, LogicalExpression::Variable(name) if name == variable));
            grouped
                .then(|| list_in(&aggregate.input, variable))
                .flatten()
        }
        LogicalOperator::NodeScan(scan) if scan.variable == variable => None,
        LogicalOperator::Unwind(unwind) if unwind.variable == variable => None,
        LogicalOperator::Bind(bind) if bind.variable == variable => None,
        other => other
            .each_child()
            .find_map(|child| list_in(child, variable)),
    }
}

/// The edge variables of `search`, each with whether its pattern repeats.
fn edges_of(search: &ShortestPathOp) -> impl Iterator<Item = (&str, bool)> {
    std::iter::once((&search.edge_variable, search.quantified))
        .chain(
            search
                .steps
                .iter()
                .map(|step| (&step.edge_variable, step.quantified)),
        )
        .filter_map(|(name, quantified)| Some((name.as_deref()?, quantified)))
}

/// The expression of the column `variable` among `columns`, each with its alias:
/// one without an alias has the name of the variable it passes on.
fn column_of<'a>(
    mut columns: impl Iterator<Item = (Option<&'a String>, &'a LogicalExpression)>,
    variable: &str,
) -> Option<&'a LogicalExpression> {
    let (_, expression) = columns.find(|(alias, expression)| {
        let name = alias
            .map(String::as_str)
            .or_else(|| variable_of(expression));
        name == Some(variable)
    })?;
    Some(expression)
}

/// The variable `expression` is, if it is nothing more.
fn variable_of(expression: &LogicalExpression) -> Option<&str> {
    match expression {
        LogicalExpression::Variable(name) => Some(name),
        _ => None,
    }
}

/// What a name holds, as far as a repeated pattern asks.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Held {
    /// The list a repeated pattern makes of its elements.
    List(EntityKind),
    /// One edge, or none (`->?`), which equals no list of edges.
    OneEdge,
    /// Anything else, or a value not known here.
    Other,
}

impl Held {
    fn list(self) -> Option<EntityKind> {
        match self {
            Self::List(kind) => Some(kind),
            Self::OneEdge | Self::Other => None,
        }
    }
}

/// Names, each with what it holds.
type Row = GrafeoMap<String, Held>;

/// The names of an operator's rows.
#[derive(Default)]
struct Names {
    row: Row,
    /// Those of the rows a clause returned others for, which only the sort keys
    /// above it may still read: to everything else a dropped name is free.
    below: Row,
}

/// The names an expression can read: of the row, then of the rows around it.
#[derive(Default, Clone, Copy)]
struct Scope<'a> {
    rows: [Option<&'a Row>; 2],
    outer: Option<&'a Scope<'a>>,
    /// Whether the statement is SQL/PGQ, for the errors.
    in_sql: bool,
}

impl<'a> Scope<'a> {
    fn of(names: &'a Names, outer: &'a Scope<'a>) -> Self {
        Self {
            rows: [Some(&names.row), None],
            outer: Some(outer),
            in_sql: outer.in_sql,
        }
    }

    /// The scope inside an expression that binds the names of `local`.
    fn inside(&'a self, local: &'a Row) -> Self {
        Self {
            rows: [Some(local), None],
            outer: Some(self),
            in_sql: self.in_sql,
        }
    }

    /// The nearest row that has `name`.
    fn row_with(&self, name: &str) -> Option<&'a Row> {
        self.rows
            .into_iter()
            .flatten()
            .find(|row| row.contains_key(name))
            .or_else(|| self.outer?.row_with(name))
    }

    fn held(&self, name: &str) -> Held {
        self.row_with(name)
            .map_or(Held::Other, |row| held_in(row, name))
    }

    /// What `name` is a list of, if it is one of a repeated pattern.
    fn list(&self, name: &str) -> Option<EntityKind> {
        self.held(name).list()
    }

    /// Refuses `name` where one node or edge is needed.
    fn one_element(&self, name: &str) -> Result<()> {
        match self.list(name) {
            Some(kind) => Err(is_a_list(name, kind, self.in_sql)),
            None => Ok(()),
        }
    }
}

/// What `name` holds in `row`.
fn held_in(row: &Row, name: &str) -> Held {
    row.get(name).copied().unwrap_or(Held::Other)
}

/// The names of the rows of `op`, which runs for a row with those of `outer`,
/// once what `op` and the operators below it do with them is checked.
fn names_of(op: &LogicalOperator, outer: &Scope<'_>) -> Result<Names> {
    let names = match op {
        LogicalOperator::Join(join) => {
            joined(names_of(&join.left, outer)?, names_of(&join.right, outer)?)?
        }
        LogicalOperator::LeftJoin(join) => {
            joined(names_of(&join.left, outer)?, names_of(&join.right, outer)?)?
        }
        LogicalOperator::Apply(apply) => names_of_apply(apply, outer)?,
        LogicalOperator::ParameterScan(scan) => Names {
            row: imported(&scan.columns, outer),
            below: Row::default(),
        },
        _ => {
            let mut children = op.each_child();
            let mut names = match children.next() {
                Some(child) => names_of(child, outer)?,
                None => Names::default(),
            };
            for child in children {
                let other = names_of(child, outer)?;
                // The branches of a UNION return the same names, each a list
                // when it is one in every branch
                if matches!(
                    op,
                    LogicalOperator::Union(_) | LogicalOperator::Otherwise(_)
                ) {
                    for (name, held) in &mut names.row {
                        match (*held, held_in(&other.row, name)) {
                            (Held::List(_), Held::List(_)) | (Held::OneEdge, Held::OneEdge) => {}
                            _ => *held = Held::Other,
                        }
                    }
                }
            }
            names
        }
    };
    let mut scope = Scope::of(&names, outer);
    if matches!(op, LogicalOperator::Sort(_)) {
        scope.rows[1] = Some(&names.below);
    }
    let uses = Uses::of(op);
    uses.elements
        .iter()
        .try_for_each(|name| scope.one_element(name))?;
    check_expressions(op, &scope)?;
    match op {
        LogicalOperator::Project(project) => names_of_project(project, names, outer),
        LogicalOperator::Return(ret) => Ok(names_of_return(ret, names)),
        LogicalOperator::Aggregate(aggregate) => Ok(names_of_aggregate(aggregate, names)),
        LogicalOperator::Sort(_)
        | LogicalOperator::Limit(_)
        | LogicalOperator::Skip(_)
        | LogicalOperator::Distinct(_) => Ok(names),
        _ => {
            for (name, held) in &uses.binds {
                if let Held::List(kind) = held
                    && scope.held(name) == Held::OneEdge
                {
                    return Err(named_elsewhere(name, *kind));
                }
            }
            let mut row = if uses.keeps_input {
                names.row
            } else {
                Row::default()
            };
            row.extend(
                uses.binds
                    .into_iter()
                    .map(|(name, held)| (name.to_string(), held)),
            );
            Ok(Names {
                row,
                below: Row::default(),
            })
        }
    }
}

/// The names of the rows of a join, which compares the ones both sides have: a
/// list of nodes with nothing, one of edges with another list only.
fn joined(left: Names, right: Names) -> Result<Names> {
    let mut row = left.row;
    for (name, held) in right.row {
        match row.get_mut(&name) {
            Some(known) => {
                if [*known, held].contains(&Held::List(EntityKind::Node)) {
                    return Err(named_elsewhere(&name, EntityKind::Node));
                }
                match (*known, held) {
                    (Held::OneEdge, Held::List(kind)) | (Held::List(kind), Held::OneEdge) => {
                        return Err(named_elsewhere(&name, kind));
                    }
                    (Held::Other, held) => *known = held,
                    _ => {}
                }
            }
            None => {
                row.insert(name, held);
            }
        }
    }
    Ok(Names {
        row,
        below: Row::default(),
    })
}

/// The names of the rows of a subquery that runs for each row, with the row's.
fn names_of_apply(apply: &ApplyOp, outer: &Scope<'_>) -> Result<Names> {
    let input = names_of(&apply.input, outer)?;
    let imports = imported(&apply.shared_variables, &Scope::of(&input, outer));
    let nothing = Scope {
        in_sql: outer.in_sql,
        ..Scope::default()
    };
    let given = names_of(&apply.subplan, &nothing.inside(&imports))?;
    let mut row = input.row;
    if !apply.unit {
        for (name, held) in given.row {
            row.entry(name).or_insert(held);
        }
    }
    Ok(Names {
        row,
        below: Row::default(),
    })
}

/// The names of `columns`, all for `*`, as they are in `scope`.
fn imported(columns: &[String], scope: &Scope<'_>) -> Row {
    let mut row = Row::default();
    if columns.iter().any(|column| column == STAR) {
        let mut around = Some(scope);
        while let Some(scope) = around {
            for (name, held) in scope.rows.into_iter().flatten().flatten() {
                row.entry(name.clone()).or_insert(*held);
            }
            around = scope.outer;
        }
    }
    for column in columns {
        row.insert(column.clone(), scope.held(column));
    }
    row
}

/// The names of the rows `project` makes of rows with those of `input`.
fn names_of_project(project: &ProjectOp, input: Names, outer: &Scope<'_>) -> Result<Names> {
    let mut given = Row::default();
    for projection in &project.projections {
        let source = variable_of(&projection.expression);
        if let Some(name) = projection.alias.as_deref().or(source) {
            let held = source.map_or(Held::Other, |source| held_in(&input.row, source));
            given.insert(name.to_string(), held);
        }
    }
    let projected: Vec<bool> = project
        .group_variables
        .iter()
        .map(|(name, _)| given.contains_key(name))
        .collect();
    let mut names = if project.pass_through_input {
        let mut row = input.row;
        row.extend(given);
        Names {
            row,
            below: Row::default(),
        }
    } else {
        Names {
            row: given,
            below: input.row,
        }
    };
    for ((name, kind), projected) in project.group_variables.iter().zip(projected) {
        // An edge the pattern only passes on is compared with the outer one
        if (projected || *kind == EntityKind::Node) && outer.row_with(name).is_some() {
            return Err(named_elsewhere(name, *kind));
        }
        match names.row.get_mut(name) {
            Some(known) => *known = Held::List(*kind),
            None => {
                return Err(Error::Internal(format!(
                    "a projection marks '{name}' as a list, but its rows have no such column"
                )));
            }
        }
    }
    Ok(names)
}

/// The names of the rows `ret` returns of rows with those of `input`.
fn names_of_return(ret: &ReturnOp, input: Names) -> Names {
    let mut row = if ret.is_star() {
        input.row.clone()
    } else {
        Row::default()
    };
    for item in &ret.items {
        let source = variable_of(&item.expression).filter(|name| *name != STAR);
        if let Some(name) = item.alias.as_deref().or(source) {
            let held = source.map_or(Held::Other, |source| held_in(&input.row, source));
            row.insert(name.to_string(), held);
        }
    }
    Names {
        row,
        below: input.row,
    }
}

/// The names of the groups `aggregate` makes of rows with those of `input`.
fn names_of_aggregate(aggregate: &AggregateOp, input: Names) -> Names {
    let keys = aggregate.group_by.iter().filter_map(variable_of);
    let mut row: Row = keys
        .map(|name| (name.to_string(), held_in(&input.row, name)))
        .collect();
    let aliases = aggregate.aggregates.iter().filter_map(|a| a.alias.clone());
    row.extend(aliases.map(|alias| (alias, Held::Other)));
    Names {
        row,
        below: input.row,
    }
}

/// What an operator does with names itself.
#[derive(Default)]
pub(crate) struct Uses<'a> {
    /// The names it takes one node or edge from.
    pub(crate) elements: Vec<&'a str>,
    /// The names it adds to its input's, each with what it holds.
    pub(crate) binds: Vec<(&'a str, Held)>,
    /// Whether its rows have all the names of its input's, each as it is. An
    /// operator that renames or drops one has an arm in [`names_of`], or binds
    /// all the names of its rows here.
    keeps_input: bool,
}

impl<'a> Uses<'a> {
    /// What `op` does. Every operator has an arm, which ends in whether it
    /// keeps its input's names, so that a new one says it before it compiles.
    pub(crate) fn of(op: &'a LogicalOperator) -> Self {
        let mut uses = Self::default();
        uses.keeps_input = match op {
            LogicalOperator::NodeScan(scan) => {
                uses.element(&scan.variable);
                true
            }
            LogicalOperator::EdgeScan(scan) => {
                uses.edge(&scan.variable, Held::OneEdge);
                true
            }
            LogicalOperator::Expand(expand) => {
                uses.elements.push(&expand.from_variable);
                uses.element(&expand.to_variable);
                if let Some(edge) = &expand.edge_variable {
                    let held = if expand.binds_one_edge() {
                        Held::OneEdge
                    } else {
                        Held::List(EntityKind::Edge)
                    };
                    uses.edge(edge, held);
                }
                uses.values(&expand.path_alias);
                true
            }
            LogicalOperator::ShortestPath(search) => {
                uses.elements.push(&search.source_var);
                uses.element(&search.target_var);
                for node in search
                    .steps
                    .iter()
                    .filter_map(|step| step.node_variable.as_ref())
                {
                    uses.element(node);
                }
                for (edge, quantified) in edges_of(search) {
                    let held = if quantified {
                        Held::List(EntityKind::Edge)
                    } else {
                        Held::OneEdge
                    };
                    uses.edge(edge, held);
                }
                uses.values([&search.path_alias]);
                true
            }
            LogicalOperator::Filter(filter) => {
                uses.elements.extend(joined_path(&filter.predicate));
                true
            }
            LogicalOperator::CreateNode(create) => {
                uses.element(&create.variable);
                true
            }
            LogicalOperator::CreateEdge(create) => {
                uses.elements
                    .extend([create.from_variable.as_str(), &create.to_variable]);
                uses.new_edge(create.variable.as_deref());
                true
            }
            LogicalOperator::Create(create) => {
                for element in &create.elements {
                    match element {
                        CreateElement::Node { variable, .. } => uses.element(variable),
                        CreateElement::Edge {
                            variable,
                            from_variable,
                            to_variable,
                            ..
                        } => {
                            uses.elements.extend([from_variable.as_str(), to_variable]);
                            uses.new_edge(variable.as_deref());
                        }
                    }
                }
                true
            }
            LogicalOperator::Merge(merge) => {
                uses.element(&merge.variable);
                true
            }
            LogicalOperator::MergeRelationship(merge) => {
                uses.elements
                    .extend([merge.source_variable.as_str(), &merge.target_variable]);
                uses.edge(&merge.variable, Held::OneEdge);
                true
            }
            LogicalOperator::SetProperty(set) => {
                uses.elements.push(&set.variable);
                true
            }
            LogicalOperator::AddLabel(add) => {
                uses.elements.push(&add.variable);
                true
            }
            LogicalOperator::RemoveLabel(remove) => {
                uses.elements.push(&remove.variable);
                true
            }
            LogicalOperator::Delete(delete) => {
                uses.elements
                    .extend(delete.variables.iter().map(String::as_str));
                true
            }
            LogicalOperator::VectorScan(scan) => {
                uses.element(&scan.variable);
                true
            }
            LogicalOperator::VectorJoin(join) => {
                uses.elements.extend(join.left_vector_variable.as_deref());
                uses.element(&join.right_variable);
                uses.values(&join.score_variable);
                true
            }
            LogicalOperator::TextScan(scan) => {
                uses.element(&scan.variable);
                uses.values(&scan.score_column);
                true
            }
            LogicalOperator::Unwind(unwind) => {
                uses.values([&unwind.variable]);
                uses.values(&unwind.ordinality_var);
                uses.values(&unwind.offset_var);
                true
            }
            LogicalOperator::Bind(bind) => {
                uses.values([&bind.variable]);
                true
            }
            LogicalOperator::HorizontalAggregate(aggregate) => {
                uses.values([&aggregate.alias]);
                true
            }
            LogicalOperator::MapCollect(collect) => {
                uses.values([&collect.alias]);
                false
            }
            LogicalOperator::LoadData(load) => {
                uses.values([&load.variable]);
                true
            }
            LogicalOperator::CallProcedure(call) => {
                uses.values(
                    call.yield_items
                        .iter()
                        .flatten()
                        .map(|item| item.alias.as_ref().unwrap_or(&item.field_name)),
                );
                true
            }
            LogicalOperator::RowValues(values) => {
                uses.values(&values.names);
                true
            }
            LogicalOperator::Project(_)
            | LogicalOperator::Return(_)
            | LogicalOperator::Aggregate(_) => false,
            // Their names are those of their inputs, or what `names_of` says
            LogicalOperator::Join(_)
            | LogicalOperator::LeftJoin(_)
            | LogicalOperator::MultiWayJoin(_)
            | LogicalOperator::AntiJoin(_)
            | LogicalOperator::SubqueryJoin(_)
            | LogicalOperator::Apply(_)
            | LogicalOperator::ParameterScan(_)
            | LogicalOperator::DelimScan(_)
            | LogicalOperator::Sort(_)
            | LogicalOperator::Limit(_)
            | LogicalOperator::Skip(_)
            | LogicalOperator::Distinct(_)
            | LogicalOperator::Eager(_)
            | LogicalOperator::Union(_)
            | LogicalOperator::Except(_)
            | LogicalOperator::Intersect(_)
            | LogicalOperator::Otherwise(_)
            | LogicalOperator::Empty => true,
            // No statement with a repeated pattern has one of these
            LogicalOperator::InNamedGraph(_)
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
            | LogicalOperator::AddGraph(_)
            | LogicalOperator::CreatePropertyGraph(_)
            | LogicalOperator::DropPropertyGraph(_) => true,
        };
        uses
    }

    /// Binds `name` to one node, or compares it with the one it is.
    fn element(&mut self, name: &'a str) {
        self.elements.push(name);
        self.binds.push((name, Held::Other));
    }

    /// Binds `name` to an edge or a list of them, or compares it with what it is.
    fn edge(&mut self, name: &'a str, held: Held) {
        if held.list().is_none() {
            self.elements.push(name);
        }
        self.binds.push((name, held));
    }

    /// Binds `name`, if there is one, to an edge that is written.
    fn new_edge(&mut self, name: Option<&'a str>) {
        self.binds.extend(name.map(|name| (name, Held::OneEdge)));
    }

    /// Binds `names` to values of any other kind.
    fn values(&mut self, names: impl IntoIterator<Item = &'a String>) {
        self.binds
            .extend(names.into_iter().map(|name| (name.as_str(), Held::Other)));
    }
}

/// Checks the expressions `op` holds itself, over the names of `scope`.
fn check_expressions(op: &LogicalOperator, scope: &Scope<'_>) -> Result<()> {
    match op {
        // SQL aggregates the columns of GRAPH_TABLE, not the names of its pattern
        LogicalOperator::Aggregate(aggregate) if !scope.in_sql => {
            for expression in aggregate
                .aggregates
                .iter()
                // `count(y)` counts the rows, as over a list of edges
                .filter(|a| {
                    a.function != AggregateFunction::CountNonNull
                        || a.distinct
                        || !matches!(a.expression, Some(LogicalExpression::Variable(_)))
                })
                .flat_map(|a| a.expression.iter().chain(&a.expression2))
            {
                let name = match expression {
                    LogicalExpression::Property { variable, .. } => Some(variable.as_str()),
                    whole => variable_of(whole),
                };
                if let Some(name) = name
                    && scope.list(name) == Some(EntityKind::Node)
                {
                    return Err(aggregates_a_list(name));
                }
            }
        }
        // Its conditions read the candidate, which the rows do not have yet
        LogicalOperator::ShortestPath(search) => {
            return search.conditions().try_for_each(|condition| {
                let candidate = Row::from_iter([(condition.variable.clone(), Held::Other)]);
                check_expression(&condition.predicate, &scope.inside(&candidate))
            });
        }
        _ => {}
    }
    let mut result = Ok(());
    operator_expressions(op, &mut |expression| {
        if result.is_ok() {
            result = check_expression(expression, scope);
        }
    });
    result
}

/// Refuses a list of `scope` where `expression` reads one node or edge.
fn check_expression(expression: &LogicalExpression, scope: &Scope<'_>) -> Result<()> {
    match expression {
        LogicalExpression::Property { variable: name, .. }
        | LogicalExpression::MapProjection { base: name, .. }
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name) => scope.one_element(name)?,
        LogicalExpression::MapAccess { base, .. } => {
            if let Some(name) = variable_of(base) {
                scope.one_element(name)?;
            }
        }
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(function),
            args,
            ..
        } if takes_elements(*function, args.len()) => {
            for name in args.iter().filter_map(variable_of) {
                scope.one_element(name)?;
            }
        }
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => {
            check_expression(list_expr, scope)?;
            let item = Row::from_iter([(variable.clone(), Held::Other)]);
            let inside = scope.inside(&item);
            return filter_expr
                .as_deref()
                .into_iter()
                .chain([&**map_expr])
                .try_for_each(|expression| check_expression(expression, &inside));
        }
        LogicalExpression::ListPredicate {
            variable,
            list_expr,
            predicate,
            ..
        } => {
            check_expression(list_expr, scope)?;
            let item = Row::from_iter([(variable.clone(), Held::Other)]);
            return check_expression(predicate, &scope.inside(&item));
        }
        LogicalExpression::Reduce {
            accumulator,
            initial,
            variable,
            list,
            expression,
        } => {
            check_expression(initial, scope)?;
            check_expression(list, scope)?;
            let names = [accumulator, variable];
            let items = Row::from_iter(names.map(|name| (name.clone(), Held::Other)));
            return check_expression(expression, &scope.inside(&items));
        }
        LogicalExpression::PatternComprehension {
            subplan,
            projection,
        } => {
            let names = names_of(subplan, scope)?;
            return check_expression(projection, &Scope::of(&names, scope));
        }
        // They pass a list on, or read one as a list
        LogicalExpression::Literal(_)
        | LogicalExpression::Variable(_)
        | LogicalExpression::Parameter(_)
        | LogicalExpression::Binary { .. }
        | LogicalExpression::Unary { .. }
        | LogicalExpression::FunctionCall { .. }
        | LogicalExpression::SparqlCall { .. }
        | LogicalExpression::List(_)
        | LogicalExpression::Map(_)
        | LogicalExpression::IndexAccess { .. }
        | LogicalExpression::SliceAccess { .. }
        | LogicalExpression::Case { .. }
        | LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_) => {}
    }
    let mut result = Ok(());
    expression_children(expression, &mut |child| {
        if result.is_ok() {
            result = match child {
                Node::Operator(body) => names_of(body, scope).map(|_| ()),
                Node::Expression(child) => check_expression(child, scope),
            };
        }
    });
    result
}

/// Whether `function`, called with `arguments` arguments, reads each as one
/// node or edge. `ALL_DIFFERENT` of one argument takes a list.
fn takes_elements(function: BuiltinFunction, arguments: usize) -> bool {
    match function {
        BuiltinFunction::Id
        | BuiltinFunction::ElementId
        | BuiltinFunction::Labels
        | BuiltinFunction::Type
        | BuiltinFunction::StartNode
        | BuiltinFunction::EndNode
        | BuiltinFunction::PropertyExists
        | BuiltinFunction::HasLabel
        | BuiltinFunction::IsSource
        | BuiltinFunction::IsDestination
        | BuiltinFunction::IsDirected
        | BuiltinFunction::Keys
        | BuiltinFunction::Properties
        | BuiltinFunction::PropertyValues
        | BuiltinFunction::Same => true,
        BuiltinFunction::AllDifferent => arguments > 1,
        _ => false,
    }
}
