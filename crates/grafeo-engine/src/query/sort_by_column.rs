//! What a sort key reads where a new column hides a variable of the same name
//! (`WITH p.name AS p ORDER BY p.k`).
//!
//! The key reads the column. Where the column's value has nothing to read (a text, a number, a
//! list), the read would be null in every row and the rows would stay unsorted without a word: such
//! a key takes the item it repeats (`WITH p.name AS p, p.k AS m ORDER BY p.k`), or else is an error
//! when a row comes to it. A plain `p.k` after a `RETURN` that does not aggregate falls
//! back on the variable instead, which the planner does (see `Planner::sort_over`).

use super::plan::{
    AggregateOp, BinaryOp, Callee, LogicalExpression, LogicalOperator, MapProjectionEntry,
    ReturnOp, SortKey, UnaryOp, has_subquery,
};
use super::planner::common::{expression_to_string, resolved_column_name};
use grafeo_common::types::Value;
use grafeo_core::execution::operators::BuiltinFunction;

/// The columns of the clause that an `ORDER BY` sorts.
struct NewColumns<'p> {
    /// Those that hide a variable of the clause's input.
    hiding: Vec<&'p str>,
    /// The [`identity`] of each item with an alias, and its column.
    items: Vec<(String, &'p str)>,
    /// Whether the clause aggregates or is DISTINCT, so that a key reads nothing but its columns.
    only_columns: bool,
}

/// `keys`, which sort the rows of `plan`, as they read the new columns of its last clause: a WITH,
/// a RETURN, a LET or a FOR. `aggregates` says that the clause does.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn read_new_columns(
    plan: &LogicalOperator,
    mut keys: Vec<SortKey>,
    aggregates: bool,
) -> Vec<SortKey> {
    let only_columns = aggregates || is_distinct(plan);
    let of_a_return = matches!(plan, LogicalOperator::Return(_));
    let Some(columns) = NewColumns::of(plan, aggregates, only_columns) else {
        return keys;
    };
    for key in &mut keys {
        // The planner reads the plain key: the column's, and the variable's beside it.
        let plain = of_a_return && matches!(key.expression, LogicalExpression::Property { .. });
        if !plain || aggregates {
            columns.rewrite(key);
        }
    }
    keys
}

/// `key`, a plain key after the `RETURN` (`plan`) of a `CALL { }` body, which reads the column as
/// after a WITH.
pub(crate) fn read_new_column_in_a_call(plan: &LogicalOperator, key: &SortKey) -> SortKey {
    let mut key = key.clone();
    let distinct = is_distinct(plan);
    if matches!(key.expression, LogicalExpression::Property { .. })
        && !(distinct && returns_without_alias(plan, &key.expression))
        && let Some(columns) = NewColumns::of(plan, false, distinct)
    {
        columns.rewrite(&mut key);
    }
    key
}

/// The columns of `ret`, which does not aggregate, that hide a variable of its input: a sort key
/// that reads one needs the `RETURN` and its input to tell the two apart.
pub(crate) fn hiding_columns(ret: &ReturnOp) -> Vec<&str> {
    Clause::of_return(ret).hides(false)
}

/// The last clause of a plan that gives its rows columns.
struct Clause<'p> {
    /// What each column holds, where an expression says so, and its name, where it has an alias.
    items: Vec<(Option<&'p LogicalExpression>, Option<&'p str>)>,
    /// What the clause reads its rows from.
    input: &'p LogicalOperator,
    /// Whether it leaves the columns of its input beside its own, as a LET and a FOR do.
    adds: bool,
}

fn last_clause(plan: &LogicalOperator) -> Option<Clause<'_>> {
    match plan {
        // The lists of a repeated pattern are what its names hold, no columns of a clause: such a
        // projection has no item that the statement wrote
        LogicalOperator::Project(project) if !project.group_variables.is_empty() => None,
        LogicalOperator::Project(project) => Some(Clause {
            items: (project.projections.iter())
                .map(|item| (Some(&item.expression), item.alias.as_deref()))
                .collect(),
            input: &project.input,
            adds: project.pass_through_input,
        }),
        LogicalOperator::Return(ret) => Some(Clause::of_return(ret)),
        LogicalOperator::Unwind(unwind) => Some(Clause {
            items: std::iter::once(&unwind.variable)
                .chain(&unwind.ordinality_var)
                .chain(&unwind.offset_var)
                .map(|name| (None, Some(name.as_str())))
                .collect(),
            input: &unwind.input,
            adds: true,
        }),
        // A WHERE or FILTER and a DISTINCT leave the names as they are
        LogicalOperator::Filter(filter) => last_clause(&filter.input),
        LogicalOperator::Distinct(distinct) => last_clause(&distinct.input),
        // The imports of a CALL body beside the columns (see `with_imports`)
        LogicalOperator::Join(join)
            if matches!(join.right.as_ref(), LogicalOperator::ParameterScan(_)) =>
        {
            last_clause(&join.left)
        }
        _ => None,
    }
}

/// Whether the clause is DISTINCT.
fn is_distinct(plan: &LogicalOperator) -> bool {
    match plan {
        LogicalOperator::Return(ret) => ret.distinct,
        LogicalOperator::Distinct(_) => true,
        _ => false,
    }
}

/// Whether the clause has the item `key` without an alias.
fn returns_without_alias(plan: &LogicalOperator, key: &LogicalExpression) -> bool {
    let key = identity(key);
    last_clause(plan).is_some_and(|clause| {
        let mut items = clause.items.iter();
        items.any(|(item, alias)| alias.is_none() && item.is_some_and(|item| identity(item) == key))
    })
}

/// What tells `expression` from another one. The text does not: that of the variable `` `p.k` `` is
/// the property's. A pattern has made-up names, which differ each time it is written, so there the
/// text is all there is.
fn identity(expression: &LogicalExpression) -> String {
    if has_subquery(expression) {
        expression_to_string(expression)
    } else {
        resolved_column_name(expression)
    }
}

/// `item`, over an aggregation by `keys`, with each key's column as the key itself.
fn of_the_keys(item: LogicalExpression, keys: &[LogicalExpression]) -> LogicalExpression {
    match item {
        LogicalExpression::Variable(name) => (keys.iter())
            .find(|key| expression_to_string(key) == name)
            .cloned()
            .unwrap_or(LogicalExpression::Variable(name)),
        other => other.map_children(|child| of_the_keys(child, keys)),
    }
}

/// The aggregation under the items of a clause.
fn aggregation(plan: &LogicalOperator) -> Option<&AggregateOp> {
    match plan {
        LogicalOperator::Aggregate(aggregate) => Some(aggregate),
        LogicalOperator::Filter(filter) => aggregation(&filter.input),
        LogicalOperator::Project(project) => aggregation(&project.input),
        // The imports of a CALL body beside the groups
        LogicalOperator::Join(join) => aggregation(&join.left),
        _ => None,
    }
}

impl<'p> Clause<'p> {
    fn of_return(ret: &'p ReturnOp) -> Self {
        Self {
            items: (ret.items.iter())
                .map(|item| (Some(&item.expression), item.alias.as_deref()))
                .collect(),
            input: &ret.input,
            adds: false,
        }
    }

    /// The aggregation of a clause that `aggregates`. A LET after an aggregating WITH reads the
    /// WITH's columns, no variable before it.
    fn grouped(&self, aggregates: bool) -> Option<&'p AggregateOp> {
        (aggregates && !self.adds)
            .then(|| aggregation(self.input))
            .flatten()
    }

    /// The columns that hide a variable of the clause's input.
    fn hides(&self, aggregates: bool) -> Vec<&'p str> {
        let grouped = self.grouped(aggregates);
        // The item of `count(*) AS p` is the aggregate's column `p`, not the variable
        let is_aggregate = |name: &str| {
            grouped.is_some_and(|grouped| {
                let mut aggregates = grouped.aggregates.iter();
                aggregates.any(|aggregate| aggregate.alias.as_deref() == Some(name))
            })
        };
        let mut hiding: Vec<&str> = (self.items.iter())
            .filter_map(|&(item, alias)| {
                let alias = alias?;
                let same = matches!(item, Some(LogicalExpression::Variable(name)) if name == alias);
                (!same || is_aggregate(alias)).then_some(alias)
            })
            .collect();
        if hiding.is_empty() {
            return hiding;
        }
        let input = grouped.map_or(self.input, |grouped| &grouped.input);
        if let Some(bound) = input.bound_variables(None) {
            hiding.retain(|&name| bound.contains(name));
        }
        hiding
    }
}

impl<'p> NewColumns<'p> {
    /// The columns of the last clause of `plan`, or `None` when none hides a variable. Names that
    /// are not known count as variables: a key that has nothing to read helps no query.
    fn of(plan: &'p LogicalOperator, aggregates: bool, only_columns: bool) -> Option<Self> {
        let mut clause = last_clause(plan)?;
        loop {
            let hiding = clause.hides(aggregates);
            if !hiding.is_empty() {
                let keys = clause
                    .grouped(aggregates)
                    .map_or(&[][..], |grouped| grouped.group_by.as_slice());
                let items = clause
                    .items
                    .iter()
                    .filter_map(|&(item, alias)| {
                        Some((identity(&of_the_keys(item?.clone(), keys)), alias?))
                    })
                    .collect();
                return Some(Self {
                    hiding,
                    items,
                    only_columns,
                });
            }
            // One LET can be more than one projection
            if !clause.adds {
                return None;
            }
            clause = last_clause(clause.input).filter(|below| below.adds)?;
        }
    }

    fn rewrite(&self, key: &mut SortKey) {
        let expression =
            std::mem::replace(&mut key.expression, LogicalExpression::Literal(Value::Null));
        key.expression = self.read(expression, &[]);
    }

    /// `part` of a key, which stands where the names `local` (the items of a list) hide the columns.
    fn read(&self, part: LogicalExpression, local: &[&str]) -> LogicalExpression {
        let text = expression_to_string(&part);
        // The text of a subquery does not tell it from another one
        if local.is_empty()
            && !text.contains("{...}")
            && let own = identity(&part)
            && let Some((_, column)) = self.items.iter().find(|(item, _)| *item == own)
        {
            let mut gaps = Vec::new();
            self.gaps(&part, local, &mut gaps);
            let item = LogicalExpression::Variable((*column).to_string());
            return instead(gaps, item, part);
        }
        if let Some((column, gap)) = self.gap(&part, local) {
            let error = LogicalExpression::builtin(
                BuiltinFunction::SortKeyError,
                vec![LogicalExpression::Literal(Value::from(
                    self.message(&text, &column),
                ))],
            );
            return instead(vec![gap], error, self.inside(part, local));
        }
        self.inside(part, local)
    }

    /// `part` with each expression in it as [`Self::read`] gives it.
    fn inside(&self, part: LogicalExpression, local: &[&str]) -> LogicalExpression {
        match part {
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => {
                let inner = [local, &[variable.as_str()]].concat();
                LogicalExpression::ListComprehension {
                    list_expr: Box::new(self.read(*list_expr, local)),
                    filter_expr: filter_expr.map(|filter| Box::new(self.read(*filter, &inner))),
                    map_expr: Box::new(self.read(*map_expr, &inner)),
                    variable: variable.clone(),
                }
            }
            LogicalExpression::ListPredicate {
                kind,
                variable,
                list_expr,
                predicate,
            } => {
                let inner = [local, &[variable.as_str()]].concat();
                LogicalExpression::ListPredicate {
                    kind,
                    list_expr: Box::new(self.read(*list_expr, local)),
                    predicate: Box::new(self.read(*predicate, &inner)),
                    variable: variable.clone(),
                }
            }
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                let inner = [local, &[accumulator.as_str(), variable.as_str()]].concat();
                LogicalExpression::Reduce {
                    initial: Box::new(self.read(*initial, local)),
                    list: Box::new(self.read(*list, local)),
                    expression: Box::new(self.read(*expression, &inner)),
                    accumulator: accumulator.clone(),
                    variable: variable.clone(),
                }
            }
            // `p {.k}` reads `p.k`
            LogicalExpression::MapProjection { base, entries } => {
                let entries = entries
                    .into_iter()
                    .map(|entry| match entry {
                        MapProjectionEntry::PropertySelector(key) => {
                            let property = property(&base, &key);
                            MapProjectionEntry::LiteralEntry(key, self.read(property, local))
                        }
                        MapProjectionEntry::LiteralEntry(key, value) => {
                            MapProjectionEntry::LiteralEntry(key, self.read(value, local))
                        }
                        MapProjectionEntry::AllProperties => MapProjectionEntry::AllProperties,
                    })
                    .collect();
                LogicalExpression::MapProjection { base, entries }
            }
            other => other.map_children(|child| self.read(child, local)),
        }
    }

    /// The conditions under which a read in `part` finds nothing to read in a hiding column.
    fn gaps(&self, part: &LogicalExpression, local: &[&str], found: &mut Vec<LogicalExpression>) {
        if let Some((_, gap)) = self.gap(part, local) {
            found.push(gap);
        }
        match part {
            LogicalExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => {
                self.gaps(list_expr, local, found);
                let inner = [local, &[variable.as_str()]].concat();
                for expression in filter_expr.iter().chain([map_expr]) {
                    self.gaps(expression, &inner, found);
                }
            }
            LogicalExpression::ListPredicate {
                variable,
                list_expr,
                predicate,
                ..
            } => {
                self.gaps(list_expr, local, found);
                self.gaps(predicate, &[local, &[variable.as_str()]].concat(), found);
            }
            LogicalExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                self.gaps(initial, local, found);
                self.gaps(list, local, found);
                let inner = [local, &[accumulator.as_str(), variable.as_str()]].concat();
                self.gaps(expression, &inner, found);
            }
            LogicalExpression::MapProjection { base, entries } => {
                for entry in entries {
                    match entry {
                        MapProjectionEntry::PropertySelector(key) => {
                            self.gaps(&property(base, key), local, found);
                        }
                        MapProjectionEntry::LiteralEntry(_, value) => {
                            self.gaps(value, local, found);
                        }
                        MapProjectionEntry::AllProperties => {}
                    }
                }
            }
            other => {
                // The one walk that names every kind of expression takes it by value
                let _ = other.clone().map_children(|child| {
                    self.gaps(&child, local, found);
                    child
                });
            }
        }
    }

    /// When `read` reads something of a hiding column: the column, and the condition under which
    /// its value has nothing to read. A map, a node or an edge without the property has none, and
    /// null is null.
    fn gap(&self, read: &LogicalExpression, local: &[&str]) -> Option<(String, LogicalExpression)> {
        use LogicalExpression as Expression;
        let properties = |column: &str| {
            let value = Expression::Variable(column.to_string());
            Expression::builtin(BuiltinFunction::Properties, vec![value])
        };
        let (column, nothing) = match read {
            Expression::Property { variable, .. } => {
                let nothing = is_null(properties(variable));
                (variable, vec![is_null(read.clone()), nothing])
            }
            Expression::Id(variable)
            | Expression::Labels(variable)
            | Expression::Type(variable) => (variable, vec![is_null(read.clone())]),
            Expression::FunctionCall {
                callee:
                    Callee::Builtin(
                        BuiltinFunction::Id
                        | BuiltinFunction::Labels
                        | BuiltinFunction::Type
                        | BuiltinFunction::Keys
                        | BuiltinFunction::Properties,
                    ),
                args,
                ..
            } => match args.as_slice() {
                [Expression::Variable(variable)] => (variable, vec![is_null(read.clone())]),
                _ => return None,
            },
            Expression::MapProjection { base, entries }
                if entries
                    .iter()
                    .any(|entry| matches!(entry, MapProjectionEntry::AllProperties)) =>
            {
                (base, vec![is_null(properties(base))])
            }
            _ => return None,
        };
        if local.contains(&column.as_str()) || !self.hiding.contains(&column.as_str()) {
            return None;
        }
        let there = Expression::Unary {
            op: UnaryOp::IsNotNull,
            operand: Box::new(Expression::Variable(column.clone())),
        };
        let gap = Expression::balanced(BinaryOp::And, std::iter::once(there).chain(nothing))?;
        Some((column.clone(), gap))
    }

    /// The error of a key that reads `read` of a value in `column` that has nothing to read.
    fn message(&self, read: &str, column: &str) -> String {
        let way_out = if self.only_columns {
            format!(
                "return {read} under a name of its own and sort by that name, or give the column \
                 another name to sort by what it holds"
            )
        } else {
            "give the column another name".to_string()
        };
        format!(
            "ORDER BY {read} reads the column {column}, which hides the variable {column}, and a \
             value in it has none: {way_out}"
        )
    }
}

/// `variable.property`.
fn property(variable: &str, property: &str) -> LogicalExpression {
    LogicalExpression::Property {
        variable: variable.to_string(),
        property: property.to_string(),
    }
}

fn is_null(expression: LogicalExpression) -> LogicalExpression {
    LogicalExpression::Unary {
        op: UnaryOp::IsNull,
        operand: Box::new(expression),
    }
}

/// `other` where one of `gaps` holds, and `value` elsewhere.
fn instead(
    gaps: Vec<LogicalExpression>,
    other: LogicalExpression,
    value: LogicalExpression,
) -> LogicalExpression {
    match LogicalExpression::disjunction(gaps) {
        Some(gap) => LogicalExpression::Case {
            operand: None,
            when_clauses: vec![(gap, other)],
            else_clause: Some(Box::new(value)),
        },
        None => value,
    }
}
