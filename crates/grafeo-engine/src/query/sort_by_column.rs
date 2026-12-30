//! What a sort key reads where a new column hides a variable of the same name
//! (`WITH p.name AS p ORDER BY p.k`).
//!
//! The key reads the column. Where the column's value has nothing to read (a text, a number, a
//! list), the read would be null in every row and the rows would stay unsorted without a word: such
//! a key takes the item it repeats (`WITH p.name AS p, p.k AS m ORDER BY p.k`), or else is an error
//! when a row comes to it. A name that a RETURN gives is the column in the same way.

use super::optimizer::{binds_a_node, named_paths};
use super::plan::{
    AggregateOp, BinaryOp, Callee, LogicalExpression, LogicalOperator, MapProjectionEntry,
    PatternElements, ReturnOp, SortKey, UnaryOp, has_subquery,
};
use super::planner::common::{expression_to_string, output_column_name, resolved_column_name};
use super::planner::lpg::filter::binding_kind;
#[cfg(any(feature = "gql", feature = "cypher"))]
use super::translators::common::{ProjectedColumn, collect_expression_variables, subquery_reads};
use grafeo_common::types::Value;
use grafeo_core::execution::operators::{BuiltinFunction, FunctionGroup};
#[cfg(any(feature = "gql", feature = "cypher"))]
use std::collections::HashSet;

/// The columns of the clause that an `ORDER BY` sorts.
struct NewColumns<'p, 'f> {
    /// Those that hide a variable of the clause's input.
    hiding: Vec<&'p str>,
    /// The [`identity`] of each item, and its column.
    items: Vec<(String, String)>,
    /// Whether the clause aggregates or is DISTINCT, so that a key reads nothing but its columns.
    only_columns: bool,
    /// Those that hold a node, an edge or null in every row, which have no mistaken property.
    elements: Vec<&'p str>,
    /// The named paths of the clause's input.
    paths: Vec<String>,
    /// Whether a column is certain to hold nothing but texts, numbers, booleans and nulls.
    is_plain: &'f dyn Fn(&str) -> bool,
}

/// `keys`, which sort the rows of `plan`, as they read the new columns of its last clause: a WITH,
/// a LET, a FOR or an aggregating RETURN (`aggregates`). Those of another RETURN are the planner's
/// to read (see [`read_returned_columns`]).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn read_new_columns(
    plan: &LogicalOperator,
    mut keys: Vec<SortKey>,
    aggregates: bool,
) -> Vec<SortKey> {
    let only_columns = aggregates || matches!(plan, LogicalOperator::Distinct(_));
    if (aggregates || !matches!(plan, LogicalOperator::Return(_)))
        && let Some(clause) = last_clause(plan)
        && let Some(columns) = NewColumns::of(clause, aggregates, only_columns, &|_| false)
    {
        for key in &mut keys {
            columns.rewrite(key);
        }
    }
    keys
}

/// The columns of `ret` that hide one of its input's names, which are `given` where they are known,
/// and the `keys` of a sort as they read them. The keys over an aggregate do so already (see
/// [`read_new_columns`]), but for those that repeat an item without an alias: at the end of a
/// statement they are the item, and where the sort `passes_on` its rows they read the columns.
/// `is_plain` tells an item that has nothing but texts, numbers, booleans and nulls.
pub(crate) fn read_returned_columns<'r>(
    ret: &'r ReturnOp,
    keys: &[SortKey],
    passes_on: bool,
    given: Option<&[String]>,
    is_plain: &dyn Fn(&LogicalExpression) -> bool,
) -> (Vec<&'r str>, Vec<SortKey>) {
    let mut keys = keys.to_vec();
    if is_grouped(&ret.input) {
        if passes_on
            && let Some(grouped) = aggregation(&ret.input)
            && let Some(columns) = NewColumns::of(Clause::of_return(ret), true, true, &|_| false)
        {
            // Such an item is a group's key by its text here, and all else is read already
            let read = |item| columns.read(item, &[]);
            for key in &mut keys {
                key.expression = of_the_keys(key.expression.clone(), grouped, &read);
            }
        }
        return (hiding_columns(ret), keys);
    }
    let is_plain = |name: &str| {
        let mut items = ret.items.iter();
        items.any(|item| item.alias.as_deref() == Some(name) && is_plain(&item.expression))
    };
    let Some(mut columns) = NewColumns::of(Clause::of_return(ret), false, ret.distinct, &is_plain)
    else {
        return (Vec::new(), keys);
    };
    if let Some(given) = given {
        (columns.hiding).retain(|name| given.iter().any(|column| column == name));
    }
    let is_item = |key: &SortKey| {
        let own = as_property(&key.expression);
        let mut items = ret.items.iter().filter(|item| item.alias.is_none());
        !passes_on && own.is_some() && items.any(|item| as_property(&item.expression) == own)
    };
    for key in keys.iter_mut().filter(|key| !is_item(key)) {
        columns.rewrite(key);
    }
    (columns.hiding, keys)
}

/// Whether `key` reads something of a column of `ret` that hides a variable of its input
/// (`p.k + 0`, not `p`), also by the name that an aggregation gives it.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn reads_a_hiding_column(ret: &ReturnOp, key: &SortKey) -> bool {
    let hiding = hiding_columns(ret);
    let mut reads = Vec::new();
    let grouped = aggregation(&ret.input).filter(|_| is_grouped(&ret.input));
    let key = match grouped {
        Some(grouped) => of_the_keys(key.expression.clone(), grouped, &|item| item),
        None => key.expression.clone(),
    };
    if !hiding.is_empty() {
        collect_reads(&key, &[], &[], &mut reads);
    }
    let mut reads = reads.iter();
    reads.any(|read| read_of(read, &|name| hiding.contains(&name)).is_some())
}

/// The columns of `ret` that hide a variable of its input: a sort key that reads one needs the
/// `RETURN` and its input to tell the two apart.
pub(crate) fn hiding_columns(ret: &ReturnOp) -> Vec<&str> {
    Clause::of_return(ret).hides(is_grouped(&ret.input))
}

/// Leaves each key that repeats one of `items`, the `columns` of a DISTINCT or aggregating clause,
/// to [`read_new_columns`] where it reads the columns first: `b AS a, a.k AS x ORDER BY a.k` sorts
/// by the node in `a`. Of the pattern of a subquery that is so only where the column is another
/// variable. An item without an alias is left to [`read_returned_columns`].
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn read_columns_first(columns: &mut [ProjectedColumn], items: &[LogicalExpression]) {
    let aliased: Vec<Option<String>> = (columns.iter())
        .map(|column| column.aliased.then(|| column.name.clone()))
        .collect();
    let column = |name: &str| (aliased.iter()).position(|alias| alias.as_deref() == Some(name));
    // What a column of that name holds, unless that is the variable itself
    let new = |name: &str| {
        let item = &items[column(name)?];
        (!matches!(item, LogicalExpression::Variable(own) if own == name)).then_some(item)
    };
    let other = |name: &String| matches!(new(name), Some(LogicalExpression::Variable(_)));
    for (projected, item) in columns.iter_mut().zip(items) {
        let mut names = HashSet::new();
        collect_expression_variables(item, &mut names);
        if !projected.aliased || names.iter().any(|name| column(name).is_none()) {
            continue;
        }
        let mut reads = Vec::new();
        collect_reads(item, &[], &[], &mut reads);
        let in_patterns = subquery_reads(item).unwrap_or_default();
        if reads
            .iter()
            .any(|read| read_of(read, &|name| new(name).is_some()).is_some())
            || in_patterns.iter().any(other)
        {
            projected.identity.clear();
        }
    }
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

/// Whether a RETURN of the rows of `input` aggregates. A WITH that does has a projection between.
pub(crate) fn is_grouped(input: &LogicalOperator) -> bool {
    match input {
        LogicalOperator::Aggregate(_) => true,
        LogicalOperator::Filter(filter) => is_grouped(&filter.input),
        // The imports of a CALL body beside the groups
        LogicalOperator::Join(join) => is_grouped(&join.left),
        _ => false,
    }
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

/// `item`, over the aggregation `grouped`, with each key's column as `read` gives the key itself.
fn of_the_keys(
    item: LogicalExpression,
    grouped: &AggregateOp,
    read: &dyn Fn(LogicalExpression) -> LogicalExpression,
) -> LogicalExpression {
    match item {
        LogicalExpression::Variable(name) => {
            // A key that its text does not tell is computed below (see `SubqueryKeys`)
            let below = match &*grouped.input {
                LogicalOperator::Project(project) if name.starts_with("_key_") => {
                    let mut items = project.projections.iter();
                    items.find(|item| item.alias.as_ref() == Some(&name))
                }
                _ => None,
            };
            let mut keys = grouped.group_by.iter();
            below
                .map(|item| &item.expression)
                .or_else(|| keys.find(|key| expression_to_string(key) == name))
                .cloned()
                .map_or(LogicalExpression::Variable(name), read)
        }
        other => other.map_children(|child| of_the_keys(child, grouped, read)),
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

impl<'p, 'f> NewColumns<'p, 'f> {
    /// The columns of `clause`, or `None` when none hides a variable. Names that are not known
    /// count as variables: a key that has nothing to read helps no query.
    fn of(
        mut clause: Clause<'p>,
        aggregates: bool,
        only_columns: bool,
        is_plain: &'f dyn Fn(&str) -> bool,
    ) -> Option<Self> {
        loop {
            let hiding = clause.hides(aggregates);
            if !hiding.is_empty() {
                let grouped = clause.grouped(aggregates);
                // An item without an alias, unless a variable reads like it
                let unnamed = |item: &LogicalExpression| {
                    let name = output_column_name(None, item);
                    let input = grouped.map_or(clause.input, |grouped| &grouped.input);
                    let bound = input.bound_variables(None);
                    (!bound.is_some_and(|bound| bound.contains(&*name))).then_some(name)
                };
                let items = clause
                    .items
                    .iter()
                    .filter_map(|&(item, alias)| {
                        let name = alias.map(str::to_string).or_else(|| unnamed(item?))?;
                        let item = item?.clone();
                        let item = match grouped {
                            Some(grouped) => of_the_keys(item, grouped, &|item| item),
                            None => item,
                        };
                        Some((identity(&item), name))
                    })
                    .collect();
                let (input, mut elements, mut paths) = (clause.input, Vec::new(), Vec::new());
                named_paths(input, &mut paths);
                for (item, alias) in clause.items {
                    if let (Some(LogicalExpression::Variable(name)), Some(alias)) = (item, alias)
                        && (binds_a_node(input, name) || binding_kind(input, name).is_some())
                    {
                        elements.push(alias);
                    }
                }
                return Some(Self {
                    hiding,
                    items,
                    only_columns,
                    elements,
                    paths,
                    is_plain,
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
            let item = LogicalExpression::Variable(column.clone());
            return match gaps.into_iter().collect() {
                Some(gaps) => instead(gaps, item, part),
                None => item,
            };
        }
        let mut reads = vec![part.clone()];
        reads.extend(reads_in_subqueries(&part, &[]));
        // A value without a length gives null, as under another name, but where a path had one
        reads.retain(|read| length_of(read).is_none_or(|name| self.paths.contains(name)));
        let part = map_scoped(part, local, &mut |child, local| self.read(child, local));
        reads.iter().fold(part, |part, read| {
            let Some((columns, nothing)) = self.nothing(read, local) else {
                return part;
            };
            // A value that is there needs no check, unless `part` is more than the read
            let absent = identity(&is_null(part.clone()));
            let is_read = nothing.iter().any(|one| identity(one) == absent);
            // Null is null
            let there = columns.iter().map(|column| LogicalExpression::Unary {
                op: UnaryOp::IsNotNull,
                operand: Box::new(LogicalExpression::Variable((*column).to_string())),
            });
            let gap = LogicalExpression::balanced(BinaryOp::And, there.chain(nothing));
            let message = self.message(&expression_to_string(read), &columns.join(" or "));
            let (gap, error) = (gap.into_iter().collect(), sort_key_error(message));
            if is_read {
                let check = instead(gap, error, LogicalExpression::Literal(Value::Null));
                return LogicalExpression::builtin(BuiltinFunction::Coalesce, vec![part, check]);
            }
            instead(gap, error, part)
        })
    }

    /// The conditions under which a read in `part` finds nothing to read in a hiding column, also
    /// where that is null; `None` for a column that never has anything.
    fn gaps(
        &self,
        part: &LogicalExpression,
        local: &[&str],
        found: &mut Vec<Option<LogicalExpression>>,
    ) {
        if let Some((columns, nothing)) = self.nothing(part, local) {
            let plain =
                length_of(part).is_none() && columns.iter().any(|name| (self.is_plain)(name));
            let nothing = LogicalExpression::balanced(BinaryOp::And, nothing);
            found.push(nothing.filter(|_| !plain));
        }
        // The one walk that names every kind of expression takes it by value
        let _ = map_scoped(part.clone(), local, &mut |child, local| {
            self.gaps(&child, local, found);
            child
        });
    }

    /// The hiding columns that `read` reads something of, and what holds where a value there has
    /// nothing to read. A map, a node or an edge without the property is no such value.
    fn nothing<'r>(
        &self,
        read: &'r LogicalExpression,
        local: &[&str],
    ) -> Option<(Vec<&'r str>, Vec<LogicalExpression>)> {
        let of_an_element =
            as_property(read).is_some_and(|(name, _)| self.elements.contains(&name));
        let hides = |name: &str| self.hiding.contains(&name) && !local.contains(&name);
        read_of(read, &hides).filter(|_| !of_an_element)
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

/// The variable of a `size` or a `length`, which a text and a list have as well as a path.
fn length_of(read: &LogicalExpression) -> Option<&String> {
    let size = Callee::Builtin(BuiltinFunction::Size);
    match read {
        LogicalExpression::FunctionCall { callee, args, .. } if *callee == size => {
            match &args[..] {
                [LogicalExpression::Variable(name)] => Some(name),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `function` reads a node, an edge or a path. But for the length of a path, it finds
/// nothing in another value.
fn takes_an_element(function: BuiltinFunction) -> bool {
    use BuiltinFunction::{AllDifferent, Keys, Properties, PropertyValues, Same, Size};
    use FunctionGroup::{GraphElement, Path};
    matches!(function.group(), GraphElement | Path)
        || [AllDifferent, Keys, Properties, PropertyValues, Same, Size].contains(&function)
}

/// The property that `call`, a text function, looks up in an index (`text_score(p.k, 'a')`): it needs
/// the property itself, not its value.
pub(crate) fn text_property(call: &LogicalExpression) -> Option<(&str, &str)> {
    match call {
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(function),
            args,
            ..
        } if function.group() == FunctionGroup::Text => as_property(args.first()?),
        _ => None,
    }
}

/// The variables that `read` itself reads something of (`p.k`, `same(p, q)`), those that `hides`
/// names, and what holds where one of the values has nothing to read.
pub(crate) fn read_of<'r>(
    read: &'r LogicalExpression,
    hides: &dyn Fn(&str) -> bool,
) -> Option<(Vec<&'r str>, Vec<LogicalExpression>)> {
    use LogicalExpression as Expression;
    let properties = |column: &str| {
        let value = Expression::Variable(column.to_string());
        Expression::builtin(BuiltinFunction::Properties, vec![value])
    };
    let no_element = |column: &str| {
        let value = Expression::Variable(column.to_string());
        is_null(Expression::builtin(BuiltinFunction::Id, vec![value]))
    };
    if let Some((variable, _)) = text_property(read) {
        return hides(variable).then(|| (vec![variable], vec![no_element(variable)]));
    }
    // `p.k` for `p['k']` too, which is an error over a list
    if let Some((variable, name)) = as_property(read) {
        let read = is_null(property(variable, name));
        let nothing = vec![read, is_null(properties(variable)), no_element(variable)];
        return hides(variable).then(|| (vec![variable], nothing));
    }
    let (names, mut nothing): (Vec<&str>, Vec<_>) = match read {
        Expression::Id(variable) | Expression::Labels(variable) | Expression::Type(variable) => {
            (vec![variable.as_str()], vec![is_null(read.clone())])
        }
        Expression::FunctionCall {
            callee: Callee::Builtin(function),
            args,
            ..
        } if takes_an_element(*function) => {
            // The second argument of `property_exists` names a property
            let property = usize::from(*function == BuiltinFunction::PropertyExists);
            let elements = args.iter().take(args.len() - property);
            let names = elements.filter_map(|arg| match arg {
                Expression::Variable(name) if hides(name) => Some(name.as_str()),
                _ => None,
            });
            let names: Vec<&str> = names.collect();
            // `property_exists` and `isDirected` are false over another value, and a second
            // argument can be null too
            let nothing = if args.len() == 1 && *function != BuiltinFunction::IsDirected {
                is_null(read.clone())
            } else {
                Expression::balanced(BinaryOp::Or, names.iter().map(|name| no_element(name)))?
            };
            (names, vec![nothing])
        }
        Expression::MapProjection { base, entries }
            if entries
                .iter()
                .any(|entry| matches!(entry, MapProjectionEntry::AllProperties)) =>
        {
            (vec![base.as_str()], vec![is_null(properties(base))])
        }
        _ => return None,
    };
    // A deleted node or edge has an id and no properties: what is read of it is null, no mistake
    if let [name] = names[..] {
        let has_properties = Expression::Unary {
            op: UnaryOp::IsNotNull,
            operand: Box::new(properties(name)),
        };
        nothing.extend(Expression::disjunction([no_element(name), has_properties]));
    }
    let hidden = !names.is_empty() && names.iter().all(|name| hides(name));
    hidden.then_some((names, nothing))
}

/// What the subqueries in `part` read of a variable (`p.k`), at any depth, where the patterns around
/// `part` have the nodes and edges `outer`.
fn reads_in_subqueries(part: &LogicalExpression, outer: &[String]) -> Vec<LogicalExpression> {
    fn of_a_plan(plan: &LogicalOperator, elements: &[String], found: &mut Vec<LogicalExpression>) {
        for expression in plan.expressions() {
            collect_reads(expression, &[], elements, found);
        }
        for child in plan.children() {
            of_a_plan(child, elements, found);
        }
    }
    let mut found = Vec::new();
    if let LogicalExpression::ExistsSubquery(plan)
    | LogicalExpression::CountSubquery(plan)
    | LogicalExpression::ValueSubquery(plan)
    | LogicalExpression::PatternComprehension { subplan: plan, .. } = part
    {
        let own = PatternElements::of(plan);
        of_a_plan(plan, &[outer, &own.nodes, &own.edges].concat(), &mut found);
    }
    found
}

/// Each part of `expression` that reads something of a variable, but for the names `local`.
fn collect_reads(
    expression: &LogicalExpression,
    local: &[&str],
    elements: &[String],
    found: &mut Vec<LogicalExpression>,
) {
    if read_of(expression, &|name| !local.contains(&name)).is_some() {
        found.push(expression.clone());
    }
    // `z = c` with a node or an edge `z` of a pattern needs one in `c`, as `id(c)` does
    if let LogicalExpression::Binary { left, op, right } = expression {
        let right = match (op, &**right) {
            (BinaryOp::Eq | BinaryOp::Ne, one) => std::slice::from_ref(one),
            (BinaryOp::In, LogicalExpression::List(items)) => items,
            _ => &[],
        };
        let mut names = Vec::new();
        for side in right.iter().chain([&**left]) {
            if let LogicalExpression::Variable(name) = side {
                names.push(name);
            }
        }
        if names.iter().any(|name| elements.contains(name)) {
            names.retain(|name| !elements.contains(name) && !local.contains(&name.as_str()));
            found.extend(names.into_iter().cloned().map(LogicalExpression::Id));
        }
    }
    found.extend(reads_in_subqueries(expression, elements));
    let _ = map_scoped(expression.clone(), local, &mut |child, local| {
        collect_reads(&child, local, elements, found);
        child
    });
}

/// The variable and the name of the property that `p.k` or `p['k']` reads.
pub(crate) fn as_property(read: &LogicalExpression) -> Option<(&str, &str)> {
    match read {
        LogicalExpression::Property { variable, property } => Some((variable, property)),
        LogicalExpression::IndexAccess { base, index } => match (&**base, &**index) {
            (
                LogicalExpression::Variable(variable),
                LogicalExpression::Literal(Value::String(property)),
            ) => Some((variable, property)),
            _ => None,
        },
        _ => None,
    }
}

/// `part` with each expression in it as `read` gives it, which also gets the names that hide the
/// columns there: `local` and the items of a list.
pub(crate) fn map_scoped(
    part: LogicalExpression,
    local: &[&str],
    read: &mut dyn FnMut(LogicalExpression, &[&str]) -> LogicalExpression,
) -> LogicalExpression {
    let mut kept = text_property(&part).is_some();
    match part {
        LogicalExpression::ListComprehension {
            variable,
            list_expr,
            filter_expr,
            map_expr,
        } => {
            let inner = [local, &[variable.as_str()]].concat();
            LogicalExpression::ListComprehension {
                list_expr: Box::new(read(*list_expr, local)),
                filter_expr: filter_expr.map(|filter| Box::new(read(*filter, &inner))),
                map_expr: Box::new(read(*map_expr, &inner)),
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
                list_expr: Box::new(read(*list_expr, local)),
                predicate: Box::new(read(*predicate, &inner)),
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
                initial: Box::new(read(*initial, local)),
                list: Box::new(read(*list, local)),
                expression: Box::new(read(*expression, &inner)),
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
                        MapProjectionEntry::LiteralEntry(key, read(property, local))
                    }
                    MapProjectionEntry::LiteralEntry(key, value) => {
                        MapProjectionEntry::LiteralEntry(key, read(value, local))
                    }
                    MapProjectionEntry::AllProperties => MapProjectionEntry::AllProperties,
                })
                .collect();
            LogicalExpression::MapProjection { base, entries }
        }
        // The first argument of a text function stays as it is (see `text_property`)
        other => other.map_children(|child| {
            if std::mem::take(&mut kept) {
                child
            } else {
                read(child, local)
            }
        }),
    }
}

/// The error of a sort key, where a row comes to it.
fn sort_key_error(message: String) -> LogicalExpression {
    let message = LogicalExpression::Literal(Value::from(message));
    LogicalExpression::builtin(BuiltinFunction::SortKeyError, vec![message])
}

/// `variable.property`.
pub(crate) fn property(variable: &str, property: &str) -> LogicalExpression {
    LogicalExpression::Property {
        variable: variable.to_string(),
        property: property.to_string(),
    }
}

pub(crate) fn is_null(expression: LogicalExpression) -> LogicalExpression {
    LogicalExpression::Unary {
        op: UnaryOp::IsNull,
        operand: Box::new(expression),
    }
}

/// `other` where one of `gaps` holds, and `value` elsewhere.
pub(crate) fn instead(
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
