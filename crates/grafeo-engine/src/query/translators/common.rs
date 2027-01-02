//! Shared utilities for query language translators.
//!
//! Functions here are used by multiple translator modules (GQL, Cypher, etc.)
//! to avoid duplication of identical logic.

#[cfg(any(feature = "gql", feature = "cypher", test))]
use std::cell::RefCell;
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
use std::collections::{BTreeSet, HashSet};
#[cfg(any(feature = "graphql", feature = "gremlin", test))]
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(any(feature = "gql", feature = "cypher"))]
use crate::query::limits::{expression_children_mut, operator_expressions_mut};
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
use crate::query::plan::AggregateFunction;
#[cfg(any(feature = "gql", feature = "cypher", test))]
use crate::query::plan::{
    BinaryOp, EagerOp, JoinOp, JoinType, LeftJoinOp, ListPredicateKind, LoadDataOp,
    ParameterScanOp, ProjectOp, Projection, SetPropertyOp,
};
use crate::query::plan::{
    CountExpr, FilterOp, LimitOp, LogicalExpression, LogicalOperator, SkipOp, SortKey, SortOp,
};
#[cfg(any(feature = "gql", feature = "cypher"))]
use crate::query::plan::{CreateElement, CreateOp, DeleteOp, PatternElements};
#[cfg(any(feature = "gql", feature = "cypher", feature = "sparql", test))]
use crate::query::plan::{DistinctColumns, DistinctOp};
#[cfg(any(
    feature = "gql",
    feature = "cypher",
    feature = "gremlin",
    feature = "graphql",
    feature = "sql-pgq",
    test
))]
use crate::query::plan::{ReturnItem, ReturnOp};
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) use crate::query::planner::lpg::subquery::subquery_reads;
#[cfg(any(feature = "gql", feature = "cypher", test))]
use crate::query::planner::lpg::subquery::{names_in_subqueries, unbound_reads, visit_subqueries};
#[cfg(any(feature = "gql", feature = "cypher"))]
use crate::query::planner::lpg::{scan::label_checked, subquery::subplan_variables};
#[cfg(any(feature = "gql", feature = "cypher", test))]
use crate::query::sort_by_column::is_null;
#[cfg(any(feature = "gql", feature = "cypher", test))]
use grafeo_common::types::STAR;
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
use grafeo_common::types::Value;
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};

/// Expands the `RETURN *` that ends a `CALL` subquery into the variables the
/// subquery binds itself, in name order: the variables of the outer row
/// (`outer`) stay where they are, and the names the engine made up (see
/// [`GeneratedNames::is_in_star`]) are not returned. Fails when those
/// variables are not known, so that the subquery names what it returns, and
/// when two columns have one name and the rows are `compared` (by a set
/// operation, or the `DISTINCT` of the `RETURN`): without them rows that
/// differ would count as one.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn expand_subquery_return_star(
    subplan: &mut LogicalOperator,
    outer: Option<&HashSet<String>>,
    generated: &GeneratedNames,
    compared: bool,
) -> Result<()> {
    let Some(ret) = final_return_mut(subplan) else {
        return Ok(());
    };
    let [item] = ret.items.as_slice() else {
        return Ok(());
    };
    if !item.expression.is_star() {
        return Ok(());
    }
    let (Some(outer), Some(bound)) = (outer, ret.input.bound_variables(outer)) else {
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Unsupported,
            "RETURN * in this CALL subquery cannot tell which variables it binds: return them by name",
        )));
    };
    let repeated = ret.input.repeated_columns(Some(outer));
    if ret.distinct || compared {
        check_no_repeated_column("RETURN", &repeated)?;
    }
    let mut names: Vec<String> = bound
        .into_iter()
        .filter(|name| {
            generated.is_in_star(name) && !outer.contains(name) && !repeated.contains(name)
        })
        .collect();
    names.sort_unstable();
    ret.items = names
        .into_iter()
        .map(|name| ReturnItem {
            expression: LogicalExpression::Variable(name),
            alias: None,
        })
        .collect();
    Ok(())
}

/// An error for a `*` of `clause` whose rows are told apart by their columns
/// when two of them have one name (see [`LogicalOperator::repeated_columns`]).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn check_no_repeated_column(clause: &str, repeated: &HashSet<String>) -> Result<()> {
    match repeated.iter().min() {
        Some(name) => Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "duplicate column name '{name}' in {clause} *: its rows are compared by their \
                 columns, and nothing tells the two apart; give them distinct aliases in the \
                 CALL subqueries that return them"
            ),
        ))),
        None => Ok(()),
    }
}

/// The `RETURN` that ends `plan`, under the `ORDER BY`, `SKIP`, `LIMIT` or
/// `DISTINCT` that follow it.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn final_return_mut(plan: &mut LogicalOperator) -> Option<&mut ReturnOp> {
    match plan {
        LogicalOperator::Return(ret) => Some(ret),
        LogicalOperator::Sort(op) => final_return_mut(&mut op.input),
        LogicalOperator::Limit(op) => final_return_mut(&mut op.input),
        LogicalOperator::Skip(op) => final_return_mut(&mut op.input),
        LogicalOperator::Distinct(op) => final_return_mut(&mut op.input),
        _ => None,
    }
}

/// `input` with a column for each value in `maps`, the property maps of a MERGE of a path, that is
/// another one each time it is worked out (`rand()`). The entry reads the column instead, so the
/// match and the create of a row see one value. `row`, the names of the input, takes the columns'
/// names. A value that reads anything but the row, or reads the row when the MERGE `sets`
/// something, which the next row may read, stays where it is: only its random calls without an
/// argument get a column. `parameter` writes the parameter that stands for a value in the pattern.
///
/// # Errors
///
/// What `translate` gives for a value it cannot translate.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(super) fn hold_volatile_values<'a, E: 'a>(
    input: LogicalOperator,
    row: &mut HashSet<String>,
    sets: bool,
    maps: impl Iterator<Item = &'a mut Vec<(String, E)>>,
    names: &GeneratedNames,
    parameter: impl Fn(String) -> E,
    translate: impl Fn(&E) -> Result<LogicalExpression>,
) -> Result<LogicalOperator> {
    let mut projections = Vec::new();
    for (_, value) in maps.flatten() {
        let held = projections.len();
        let mut hold = |part: &mut LogicalExpression| {
            let mut read = HashSet::new();
            crate::query::plan::collect_expression_variables(part, &mut read);
            if crate::query::optimizer::stays_in_place(part)
                && !crate::query::plan::has_subquery(part)
                && read.is_subset(row)
                && (read.is_empty() || !sets)
            {
                let name = names.next("_held_");
                let expression = std::mem::replace(part, LogicalExpression::Variable(name.clone()));
                projections.push(Projection {
                    expression,
                    alias: Some(name),
                });
            }
        };
        let mut expression = translate(value)?;
        hold(&mut expression);
        each_volatile_call(&mut expression, &mut hold);
        if projections.len() > held {
            *value = parameter(names.stand_in(expression));
        }
    }
    if projections.is_empty() {
        return Ok(input);
    }
    row.extend(projections.iter().filter_map(|held| held.alias.clone()));
    Ok(LogicalOperator::Project(ProjectOp {
        projections,
        input: Box::new(input),
        pass_through_input: true,
        group_variables: Vec::new(),
    }))
}

/// Calls `take` with each call in `expression` of a function that gives another value each time,
/// but not in the body of a list, which works it out for each item, or in a subquery. Nor with one
/// that has an argument: it may raise, and stand in a branch that is not taken.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn each_volatile_call(
    expression: &mut LogicalExpression,
    take: &mut dyn FnMut(&mut LogicalExpression),
) {
    match expression {
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(function),
            args,
            ..
        } if args.is_empty()
            && function.volatility(0)
                == grafeo_core::execution::operators::Volatility::Volatile =>
        {
            take(expression);
        }
        LogicalExpression::ListComprehension { list_expr, .. }
        | LogicalExpression::ListPredicate { list_expr, .. } => each_volatile_call(list_expr, take),
        LogicalExpression::Reduce { initial, list, .. } => {
            each_volatile_call(initial, take);
            each_volatile_call(list, take);
        }
        LogicalExpression::PatternComprehension { .. } => {}
        _ => crate::query::limits::expression_children_mut(
            expression,
            &mut |child| each_volatile_call(child, take),
            &mut |_| {},
        ),
    }
}

/// Gives the one CREATE of `branch`, the create branch of a MERGE of a path,
/// the claim of the pattern it creates (see
/// [`PatternClaim`](crate::query::plan::PatternClaim)): `nodes`, the node
/// variables in path order, and per relationship in path order its variable
/// and whether it matches either way.
///
/// # Errors
///
/// An internal error unless the branch holds exactly one CREATE, and it
/// creates each relationship.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(super) fn claim_merge_pattern(
    branch: LogicalOperator,
    nodes: Vec<String>,
    relationships: &[(String, bool)],
) -> Result<LogicalOperator> {
    /// Sets `claim` on the CREATE below `op`.
    fn walk(op: LogicalOperator, claim: &crate::query::plan::PatternClaim) -> LogicalOperator {
        match op.map_children(|child| walk(child, claim)) {
            LogicalOperator::Create(mut create) => {
                create.claim = Some(std::sync::Arc::new(claim.clone()));
                LogicalOperator::Create(create)
            }
            other => other,
        }
    }
    let internal = |what: String| Error::Internal(format!("a MERGE's create branch {what}"));
    let mut creates = Vec::new();
    let mut pending = vec![&branch];
    while let Some(op) = pending.pop() {
        if let LogicalOperator::Create(create) = op {
            creates.push(create);
        }
        pending.extend(op.children());
    }
    let [create] = creates.as_slice() else {
        return Err(internal(format!(
            "holds {} CREATEs, not one",
            creates.len()
        )));
    };
    // The relationships' places among the CREATE's elements, by variable.
    let relationships = relationships
        .iter()
        .map(|(variable, either)| {
            create
                .elements
                .iter()
                .position(|element| {
                    matches!(
                        element,
                        crate::query::plan::CreateElement::Edge { variable: Some(name), .. }
                            if name == variable
                    )
                })
                .map(|index| (index, *either))
                .ok_or_else(|| internal(format!("creates no relationship {variable}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let claim = crate::query::plan::PatternClaim {
        nodes,
        relationships,
    };
    Ok(walk(branch, &claim))
}

/// The variables a `CALL` subquery imports (see [`call_imports`]) while its
/// body is translated: none outside one. They stay in scope for the whole
/// body: a `WITH` in it that leaves one out passes it on all the same
/// (openCypher: "a subsequent WITH within the subquery cannot descope an
/// imported variable"; in GQL they are fields of the body's incoming working
/// record, which a statement of the body does not drop). A `WITH` that binds
/// an import's name to anything but the import itself (`WITH 3 AS a`) makes
/// the name a variable of the body, and no longer an import.
#[derive(Debug, Default)]
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) struct CallImports {
    pub(crate) names: RefCell<Vec<String>>,
    /// In the body of a `CALL`, the imports that the rows around it have matched.
    matched: RefCell<Option<PatternElements>>,
}

#[cfg(any(feature = "gql", feature = "cypher"))]
impl CallImports {
    /// Runs `translate` with `imports` as the imports of the body it
    /// translates, and puts back the imports of the enclosing body
    /// afterwards.
    pub(crate) fn within<T>(
        &self,
        imports: Vec<String>,
        outer: Option<&LogicalOperator>,
        translate: impl FnOnce() -> T,
    ) -> T {
        let matched = outer.map_or_else(PatternElements::default, |outer| {
            PatternElements::matched_in(outer, &imports)
        });
        let enclosing = self.names.replace(imports);
        let outside = self.matched.replace(Some(matched));
        let translated = translate();
        self.names.replace(enclosing);
        self.matched.replace(outside);
        translated
    }

    /// Runs `translate` for a subquery that is no `CALL`: its rows are checked before it runs.
    #[cfg(feature = "gql")]
    pub(crate) fn outside<T>(&self, translate: impl FnOnce() -> T) -> T {
        let enclosing = self.matched.take();
        let translated = translate();
        self.matched.replace(enclosing);
        translated
    }

    /// Runs `translate`, which puts a `MATCH` on the rows of `input`. In the body of a `CALL`
    /// they are checked (see [`on_checked_rows`]).
    pub(crate) fn matching(
        &self,
        input: Option<LogicalOperator>,
        row: &RefCell<Option<HashSet<String>>>,
        translate: impl FnOnce(Option<LogicalOperator>) -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let matched = self.matched.borrow().clone();
        match (input, matched) {
            (Some(input), Some(matched)) => on_checked_rows(input, row, &matched, translate),
            (input, _) => translate(input),
        }
    }

    /// The imports a `WITH` that passes on `projected` leaves out, which it
    /// passes on as well. Each projected item is its name and whether it is
    /// the variable of that name itself (`WITH a`, `WITH a AS a`). An import
    /// the `WITH` binds to something else stops being one.
    pub(crate) fn left_out(&self, projected: &[(String, bool)]) -> Vec<String> {
        let mut imports = self.names.borrow_mut();
        imports.retain(|import| {
            projected
                .iter()
                .all(|(name, itself)| name != import || *itself)
        });
        imports
            .iter()
            .filter(|import| projected.iter().all(|(name, _)| name != *import))
            .cloned()
            .collect()
    }

    /// Ends the import `name`: a clause gives the name to a new value
    /// (`UNWIND`, `FOR`, `LET`, a path of a bare GQL `CALL`), as a `WITH` item
    /// does.
    pub(crate) fn end(&self, name: &str) {
        (self.names.borrow_mut()).retain(|import| import != name);
    }

    /// Notes `names`, which a clause of the body reads as its own, beside the mark for the columns
    /// of a CALL without YIELD (see [`HIDDEN_COLUMN`]): once a WITH leaves such a name out, it is
    /// not the column again.
    #[cfg(feature = "cypher")]
    pub(crate) fn hide(&self, names: &HashSet<String>) {
        if self.contains(&format!("{HIDDEN_COLUMN}\u{2}")) {
            let mut imports = self.names.borrow_mut();
            let own = |name: &&String| !(name.starts_with(HIDDEN_COLUMN) || imports.contains(name));
            let noted =
                (names.iter().filter(own)).map(|name| format!("{HIDDEN_COLUMN}\u{1}{name}"));
            let new: BTreeSet<_> = noted.filter(|name| !imports.contains(name)).collect();
            imports.extend(new);
        }
    }

    /// Whether `name` is an import of the body being translated.
    pub(crate) fn contains(&self, name: &str) -> bool {
        (self.names.borrow().iter()).any(|import| import == name)
    }
}

/// Runs `translate`, which puts a clause on the rows of `input`, with each of these rows checked
/// to hold an element or a null where the clause uses a name as a node or an edge: a value there
/// is an error, however little of the clause would come to it. A name that a clause before it has
/// matched needs no check. `row` has the names of the row that a `CALL` around it runs for, and
/// `matched` those that are matched there.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn on_checked_rows(
    input: LogicalOperator,
    row: &RefCell<Option<HashSet<String>>>,
    matched: &PatternElements,
    translate: impl FnOnce(Option<LogicalOperator>) -> Result<LogicalOperator>,
) -> Result<LogicalOperator> {
    /// Gives the check without names that `op` starts from the names of the clause.
    fn fill(
        op: LogicalOperator,
        clause: &PatternElements,
        row: Option<&HashSet<String>>,
        matched: &PatternElements,
    ) -> LogicalOperator {
        match op {
            LogicalOperator::Filter(filter)
                if PatternElements::checked_by(&filter.predicate)
                    .is_some_and(|names| names.is_empty()) =>
            {
                let mut unproven = clause.clone().unproven_in(&filter.input, row, matched);
                // One edge that a clause before it has matched matches nothing as a longer edge,
                // as in a plain `MATCH`. One of the row is refused.
                let own = PatternElements::matched_in(&filter.input, &unproven.edge_lists).edges;
                unproven.edge_lists.retain(|name| !own.contains(name));
                if unproven.is_empty() {
                    *filter.input
                } else {
                    unproven.check(*filter.input)
                }
            }
            op => op.map_children(|child| fill(child, clause, row, matched)),
        }
    }
    let plan = translate(Some(PatternElements::default().check(input)))?;
    let clause = PatternElements::of(&plan);
    Ok(fill(plan, &clause, row.borrow().as_ref(), matched))
}

#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
/// What a HAVING condition reads: the output of the Aggregate, whose columns
/// are the grouping keys (named by their text, `m.name`) and the aggregates.
/// A grouping key written in the condition reads its key column, and an
/// alias of the RETURN list reads what the result computes for it (`k` for
/// `m.name AS k`, `c` for `count(*) + 1 AS c`).
pub(crate) struct HavingScope {
    keys: HashSet<String>,
    aliases: std::collections::HashMap<String, LogicalExpression>,
}

#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
impl HavingScope {
    /// The scope of an Aggregate grouped by `group_by`, whose result
    /// `post_return` projects (if it projects one).
    pub(crate) fn new(group_by: &[LogicalExpression], post_return: Option<&[ReturnItem]>) -> Self {
        // A variable reads its column by its name (see `resolve`), so its text
        // is that of no key here: `` `a.name` `` is not the property `a.name`.
        let keys = group_by
            .iter()
            .filter(|key| !matches!(key, LogicalExpression::Variable(_)))
            .map(crate::query::planner::common::expression_to_string)
            .collect();
        let aliases = post_return
            .unwrap_or_default()
            .iter()
            .filter_map(|item| Some((item.alias.clone()?, item.expression.clone())))
            .collect();
        Self { keys, aliases }
    }

    /// `expr` reading the Aggregate's output (see [`HavingScope`]).
    pub(crate) fn resolve(&self, expr: LogicalExpression) -> LogicalExpression {
        if let LogicalExpression::Variable(name) = &expr {
            return self.aliases.get(name).cloned().unwrap_or(expr);
        }
        // A parameter has one value for the whole statement, so it reads
        // as itself also where it is a grouping key: filled in before
        // planning, its key column is named after its value, which a
        // reference by its text would not find (see `group_key_reference`).
        if let LogicalExpression::Parameter(_) = &expr {
            return expr;
        }
        let text = crate::query::planner::common::expression_to_string(&expr);
        if self.keys.contains(&text) {
            return LogicalExpression::Variable(text);
        }
        match expr {
            LogicalExpression::Binary { left, op, right } => LogicalExpression::Binary {
                left: Box::new(self.resolve(*left)),
                op,
                right: Box::new(self.resolve(*right)),
            },
            LogicalExpression::Unary { op, operand } => LogicalExpression::Unary {
                op,
                operand: Box::new(self.resolve(*operand)),
            },
            LogicalExpression::FunctionCall {
                callee,
                name,
                args,
                distinct,
            } => LogicalExpression::FunctionCall {
                callee,
                name,
                args: args.into_iter().map(|arg| self.resolve(arg)).collect(),
                distinct,
            },
            LogicalExpression::List(items) => {
                LogicalExpression::List(items.into_iter().map(|item| self.resolve(item)).collect())
            }
            LogicalExpression::Map(entries) => LogicalExpression::Map(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, self.resolve(value)))
                    .collect(),
            ),
            LogicalExpression::Case {
                operand,
                when_clauses,
                else_clause,
            } => LogicalExpression::Case {
                operand: operand.map(|operand| Box::new(self.resolve(*operand))),
                when_clauses: when_clauses
                    .into_iter()
                    .map(|(condition, result)| (self.resolve(condition), self.resolve(result)))
                    .collect(),
                else_clause: else_clause.map(|clause| Box::new(self.resolve(*clause))),
            },
            LogicalExpression::IndexAccess { base, index } => LogicalExpression::IndexAccess {
                base: Box::new(self.resolve(*base)),
                index: Box::new(self.resolve(*index)),
            },
            LogicalExpression::MapAccess { base, key } => LogicalExpression::MapAccess {
                base: Box::new(self.resolve(*base)),
                key,
            },
            LogicalExpression::SliceAccess { base, start, end } => LogicalExpression::SliceAccess {
                base: Box::new(self.resolve(*base)),
                start: start.map(|start| Box::new(self.resolve(*start))),
                end: end.map(|end| Box::new(self.resolve(*end))),
            },
            other => other,
        }
    }
}

/// The columns of an Aggregate that the text of an item cannot name.
///
/// A grouping key is one when it has a subquery, whose text (`COUNT {...}`) is
/// that of any other, or a part that reads like a quoted name of the statement
/// (`a.name` beside `` `a.name` ``): it is computed below the Aggregate into a
/// column of its own, which is the key. An aggregate is one when its alias is
/// the column of a key (see [`Self::name_aggregates_apart`]).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) struct SubqueryKeys<'a> {
    names: &'a GeneratedNames,
    keys: Vec<SubqueryKey>,
    /// Whether the clause has a `GROUP BY`, so that an item without an
    /// aggregate need not be a key.
    pub(crate) explicit: bool,
    /// The variables the items may read above the Aggregate (see
    /// [`Self::note_read`]), `None` when a subquery in one reads names that
    /// are not known here.
    read: Option<HashSet<String>>,
}

#[cfg(any(feature = "gql", feature = "cypher"))]
struct SubqueryKey {
    /// See [`GeneratedNames::identity`].
    identity: String,
    column: String,
    expression: LogicalExpression,
}

#[cfg(any(feature = "gql", feature = "cypher"))]
impl<'a> SubqueryKeys<'a> {
    pub(crate) fn new(names: &'a GeneratedNames) -> Self {
        Self {
            names,
            keys: Vec::new(),
            explicit: false,
            read: Some(HashSet::new()),
        }
    }

    /// Whether `key` is computed into a column of its own.
    fn takes(&self, key: &LogicalExpression) -> bool {
        !matches!(key, LogicalExpression::Variable(_)) && !self.names.told_by_text(key)
    }

    /// Notes that an item reads `expression` above the Aggregate.
    pub(crate) fn note_read(&mut self, expression: &LogicalExpression) {
        let Some(read) = &mut self.read else { return };
        collect_expression_variables(expression, read);
        match subquery_reads(expression) {
            Some(names) => read.extend(names),
            None => self.read = None,
        }
    }

    /// Gives each aggregate a made-up column where its own, named after its
    /// alias, is that of one of the grouping keys `keys` or a variable of the
    /// grouped rows that another item reads (`RETURN x AS y, count(*) AS x`).
    /// `items` and `aggregates` are those of the clause, `alone` says which
    /// items are an aggregate alone (a wrapped one has a made-up column
    /// already), and `bound` gives the variables of the rows: a name that is
    /// none of them is the aggregate's (`RETURN count(*) AS c, c + 1 AS d`).
    pub(crate) fn name_aggregates_apart(
        &self,
        keys: &[LogicalExpression],
        items: &mut [ReturnItem],
        aggregates: &mut [crate::query::plan::AggregateExpr],
        alone: &dyn Fn(usize) -> bool,
        bound: &dyn Fn() -> Option<HashSet<String>>,
    ) {
        let clashes = |column: &str| {
            keys.iter().any(|key| has_text(key, column))
                || self.read.as_ref().is_none_or(|read| read.contains(column))
                    && bound().is_some_and(|bound| bound.contains(column))
        };
        let written = |name: &str| self.names.is_written(name);
        name_aggregates_apart(items, aggregates, alone, &clashes, &written);
    }

    /// The grouping key for `key`: itself, or the column it is computed into
    /// when its text does not name it.
    pub(crate) fn take(&mut self, key: LogicalExpression) -> LogicalExpression {
        if self.explicit {
            self.note_read(&key);
        }
        if !self.takes(&key) {
            return key;
        }
        let identity = self.names.identity(&key);
        if let Some(taken) = self.keys.iter().find(|taken| taken.identity == identity) {
            return LogicalExpression::Variable(taken.column.clone());
        }
        self.column(key, identity)
    }

    /// A new column computed from `expression`, also when another one is computed from the same
    /// text: each `rand()` a clause writes is a number of its own. `identity` is empty where no
    /// other expression looks for the column.
    fn column(&mut self, expression: LogicalExpression, identity: String) -> LogicalExpression {
        let column = self.names.next("_key_");
        self.keys.push(SubqueryKey {
            identity,
            column: column.clone(),
            expression,
        });
        LogicalExpression::Variable(column)
    }

    /// Computes each part of `value` that `moves` picks into a column, the largest first. Where
    /// rows may skip a part (`skipped`), it moves only when it can not raise an error in them.
    fn take_parts(
        &mut self,
        value: &mut LogicalExpression,
        skipped: bool,
        moves: &dyn Fn(&LogicalExpression) -> bool,
    ) {
        use crate::query::optimizer::reads_a_value;
        use LogicalExpression::{Binary, Case, FunctionCall, Labels, Variable};
        // A function that `moves` picks gives null for what it can not read.
        let reads = |part: &LogicalExpression| {
            matches!(part, Labels(_) | Variable(_)) || reads_a_value(part)
        };
        let is_safe =
            reads(value) || matches!(value, FunctionCall { args, .. } if args.iter().all(reads));
        if (is_safe || !skipped) && moves(value) {
            *value = self.column(value.clone(), String::new());
        } else if !moves_whole(value) {
            let skipped = skipped
                || value.called() == Some(BuiltinFunction::Coalesce)
                || matches!(
                    value,
                    Case { .. }
                        | Binary {
                            op: BinaryOp::And | BinaryOp::Or,
                            ..
                        }
                );
            let mut take = |part: &mut _| self.take_parts(part, skipped, moves);
            expression_children_mut(value, &mut take, &mut |_| {});
        }
    }

    /// The name of the result's column for the item `key AS alias`: `None`
    /// where the key's own column gives it, which a column made up for a key
    /// does not.
    pub(crate) fn column_name(
        &self,
        alias: Option<&String>,
        key: &LogicalExpression,
    ) -> Option<String> {
        alias.cloned().or_else(|| {
            self.takes(key)
                .then(|| crate::query::planner::common::expression_to_string(key))
        })
    }

    /// `expression`, over the Aggregate's output, reading the columns of the
    /// keys it repeats (see [`GeneratedNames::read_columns`]).
    pub(crate) fn resolve(&self, expression: LogicalExpression) -> LogicalExpression {
        if self.keys.is_empty() {
            return expression;
        }
        self.names.read_columns(expression, &|identity| {
            let key = self.keys.iter().find(|key| key.identity == identity)?;
            Some(key.column.clone())
        })
    }

    /// The expressions the keys are computed from.
    #[cfg(feature = "cypher")]
    pub(crate) fn expressions_mut(&mut self) -> impl Iterator<Item = &mut LogicalExpression> {
        self.keys.iter_mut().map(|key| &mut key.expression)
    }

    /// The texts of the grouping keys `keys`, for messages.
    pub(crate) fn texts(&self, keys: &[LogicalExpression]) -> String {
        let texts: Vec<String> = keys
            .iter()
            .map(|key| {
                let taken = self.keys.iter().find(|taken| {
                    matches!(key, LogicalExpression::Variable(name) if *name == taken.column)
                });
                crate::query::planner::common::expression_to_string(
                    taken.map_or(key, |taken| &taken.expression),
                )
            })
            .collect();
        texts.join(", ")
    }

    /// Leaves out what was taken for an item that is no key of the explicit
    /// `GROUP BY` `group_by`: it is computed per group, or refused.
    #[cfg(feature = "gql")]
    pub(crate) fn keep(&mut self, group_by: &[LogicalExpression]) {
        self.keys.retain(|key| {
            group_by
                .iter()
                .any(|by| matches!(by, LogicalExpression::Variable(name) if *name == key.column))
        });
    }

    /// The rows of `input` with the columns of the keys.
    pub(crate) fn below(self, input: LogicalOperator) -> LogicalOperator {
        let projections: Vec<Projection> = self
            .keys
            .into_iter()
            .map(|key| Projection {
                expression: key.expression,
                alias: Some(key.column),
            })
            .collect();
        if projections.is_empty() {
            return input;
        }
        LogicalOperator::Project(crate::query::plan::ProjectOp {
            projections,
            input: Box::new(input),
            pass_through_input: true,
            group_variables: Vec::new(),
        })
    }
}

/// Whether `text` is the text of `key`, which is the name of its column.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
pub(crate) fn has_text(key: &LogicalExpression, text: &str) -> bool {
    match key {
        LogicalExpression::Variable(name) => name == text,
        _ => crate::query::planner::common::expression_to_string(key) == text,
    }
}

/// Gives the aggregate of each item that is one `alone` a made-up column where
/// its own `clashes` with another one, and the item the name the column had.
/// `written` says which names the statement has already.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
pub(crate) fn name_aggregates_apart(
    items: &mut [ReturnItem],
    aggregates: &mut [crate::query::plan::AggregateExpr],
    alone: &dyn Fn(usize) -> bool,
    clashes: &dyn Fn(&str) -> bool,
    written: &dyn Fn(&str) -> bool,
) {
    /// The aggregate's column, which the item reads as it is or, for Cypher's
    /// `sum`, in the call that gives 0 for no values.
    fn column(expression: &mut LogicalExpression) -> Option<&mut String> {
        match expression {
            LogicalExpression::Variable(name) => Some(name),
            LogicalExpression::FunctionCall { args, .. } => column(args.first_mut()?),
            _ => None,
        }
    }
    let mut number = 0_usize;
    for (place, item) in items.iter_mut().enumerate() {
        if !alone(place) {
            continue;
        }
        let Some(name) = column(&mut item.expression).filter(|name| clashes(name)) else {
            continue;
        };
        let has = |aggregate: &crate::query::plan::AggregateExpr, name: &str| {
            aggregate.alias.as_deref() == Some(name)
        };
        let Some(aggregate) = aggregates.iter().position(|other| has(other, name)) else {
            continue;
        };
        let own = loop {
            let own = format!("_agg_{number}");
            number += 1;
            if !written(&own) && !aggregates.iter().any(|other| has(other, &own)) {
                break own;
            }
        };
        aggregates[aggregate].alias = Some(own.clone());
        let clashing = std::mem::replace(name, own);
        item.alias.get_or_insert(clashing);
    }
}

/// The names the subqueries of `expression` read, of those that are left after
/// an aggregation or `DISTINCT` (`kept`: its columns, its grouping keys, the
/// imports of a `CALL` body) and of the variables of the rows before it
/// (`bound`), which the walk over its own variables does not list. Empty when
/// the variables, or the names in a subquery, are not known here.
///
/// A variable that is gone leaves its name free, so a subquery that reads a kept
/// name can bind it in a pattern of its own, and does not read it then. In one
/// that reads none, the pattern was meant to start at the variable.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn grouped_subquery_reads(
    expression: &LogicalExpression,
    kept: &dyn Fn(&str) -> bool,
    bound: impl FnOnce() -> Option<HashSet<String>>,
) -> HashSet<String> {
    use crate::query::planner::lpg::subquery::subplan_reads;

    if !has_subquery(expression) {
        return HashSet::new();
    }
    let read = names_in_subqueries(expression, &|plan| {
        let (mut read, _) = subplan_reads(plan)?;
        if read.iter().any(|name| kept(name)) {
            let unbound = unbound_reads(plan)?;
            read.retain(|name| kept(name) || unbound.contains(name));
        }
        Some(read)
    });
    let (Some(mut read), Some(bound)) = (read, bound()) else {
        return HashSet::new();
    };
    read.retain(|name| bound.contains(name) || kept(name));
    read
}

#[cfg(any(feature = "gql", feature = "cypher"))]
/// Makes the items of an implicitly grouped RETURN or WITH `clause` (one
/// without GROUP BY, whose grouping keys `keys` are its items without an
/// aggregate) read the output of the Aggregate, as `resolve_grouped_items`
/// of the GQL translator does for an explicit GROUP BY. `post_return` holds
/// one item per item of the clause, and `aggregates` are their aggregates.
///
/// An item that wraps an aggregate (`count(*) + p.age`) may read the keys,
/// the aggregates and constants, which have one value per group; a part of
/// it that is a key (`p.age` for the key `p.age`) reads the key column. A
/// `CALL` body's import has one value per call, so an item may read it too:
/// this returns the imports the items read, which the Aggregate's output
/// must have back (see [`with_imports`]) before the items read it.
///
/// `subqueries` are the columns made up for the clause, and `bound` gives the
/// variables of the grouped rows (see [`grouped_subquery_reads`]).
///
/// # Errors
///
/// Returns a semantic error naming the first item that reads another
/// variable of the grouped rows outside an aggregate: it has a value per
/// grouped row, not per group (openCypher's AmbiguousAggregationExpression).
pub(crate) fn resolve_implicitly_grouped(
    clause: &str,
    post_return: &mut [ReturnItem],
    keys: &[LogicalExpression],
    aggregates: &[crate::query::plan::AggregateExpr],
    imports: &CallImports,
    subqueries: &SubqueryKeys<'_>,
    bound: impl Fn() -> Option<HashSet<String>>,
) -> Result<Vec<String>> {
    let scope = HavingScope::new(keys, None);
    let key_texts: Vec<String> = keys
        .iter()
        .map(crate::query::planner::common::expression_to_string)
        .collect();
    let aggregate_columns: HashSet<&str> = aggregates
        .iter()
        .filter_map(|aggregate| aggregate.alias.as_deref())
        .collect();
    let kept = |name: &str| key_texts.iter().any(|key| key == name) || imports.contains(name);
    let mut imports_read = Vec::new();
    for returned in post_return {
        let resolved = scope.resolve(subqueries.resolve(returned.expression.clone()));
        let mut names = grouped_subquery_reads(&resolved, &kept, &bound);
        collect_expression_variables(&resolved, &mut names);
        let mut read: Vec<&String> = names
            .iter()
            .filter(|name| {
                !key_texts.contains(*name)
                    && !aggregate_columns.contains(name.as_str())
                    && imports.contains(name)
                    && !imports_read.contains(*name)
            })
            .collect();
        grafeo_common::utils::sorting::sort_rarely_by(&mut read, Ord::cmp);
        imports_read.extend(read.into_iter().cloned());
        if let Some(name) = names
            .iter()
            .filter(|name| {
                !key_texts.contains(*name)
                    && !aggregate_columns.contains(name.as_str())
                    && !imports.contains(name)
            })
            .min()
        {
            let item = returned.alias.clone().unwrap_or_else(|| {
                crate::query::planner::common::expression_to_string(&returned.expression)
            });
            let keys = if key_texts.is_empty() {
                "it has none".to_string()
            } else {
                subqueries.texts(keys)
            };
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Semantic,
                format!(
                    "{clause} item {item} reads {name} beside an aggregate, but {name} is not \
                     a grouping key: the grouping keys of a {clause} are its items without an \
                     aggregate ({keys}), and an item with an aggregate may read only them, \
                     aggregates and constants, which have one value per group; add {name} as \
                     an item of its own or aggregate it"
                ),
            )));
        }
        returned.expression = resolved;
    }
    Ok(imports_read)
}

/// The variables of a `CALL` subquery's outer row that it imports:
/// `shared_variables` (the `ApplyOp`'s), with `*` replaced by the variables of
/// the outer row, `outer`, in name order (none when they are not known here).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn call_imports(
    shared_variables: &[String],
    outer: Option<&HashSet<String>>,
) -> Vec<String> {
    if shared_variables.iter().any(|name| name == STAR) {
        let mut names: Vec<String> = outer.into_iter().flatten().cloned().collect();
        names.retain(|name| !name.starts_with(HIDDEN_COLUMN));
        names.sort_unstable();
        return names;
    }
    shared_variables.to_vec()
}

/// The rows of a `WITH` in a `CALL` body (`plan`, its projection, or its
/// aggregation when `aggregates`), with the imports it leaves out, `missing`
/// (see [`CallImports`]), beside its own columns. A projection passes them on
/// as items. An aggregation cannot group by them, since a count over no rows
/// would then be no row instead of one: its rows are joined with a scan of
/// the imported values (one row, the outer row's).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn with_imports(
    plan: LogicalOperator,
    missing: Vec<String>,
    aggregates: bool,
) -> LogicalOperator {
    if missing.is_empty() {
        return plan;
    }
    match plan {
        LogicalOperator::Project(mut project) if !aggregates && !project.pass_through_input => {
            project
                .projections
                .extend(missing.into_iter().map(|name| Projection {
                    expression: LogicalExpression::Variable(name),
                    alias: None,
                }));
            LogicalOperator::Project(project)
        }
        plan => LogicalOperator::Join(JoinOp {
            left: Box::new(plan),
            right: Box::new(LogicalOperator::ParameterScan(ParameterScanOp {
                columns: missing,
            })),
            join_type: JoinType::Cross,
            conditions: Vec::new(),
        }),
    }
}

/// What the item after an Aggregate reads for its grouping key `key`: the
/// Aggregate's output column, named after the key's text, or, for a key that
/// is a parameter alone, the parameter itself. A parameter is filled in with
/// its value before planning, which renames its column after the value
/// (`3`, not `$x`), so a reference by name would no longer find it; the value
/// is the same on every row of the group, so reading it again is the key.
#[cfg(feature = "gql")]
pub(crate) fn group_key_reference(key: &LogicalExpression) -> LogicalExpression {
    match key {
        LogicalExpression::Parameter(_) => key.clone(),
        _ => LogicalExpression::Variable(crate::query::planner::common::expression_to_string(key)),
    }
}

#[cfg(any(feature = "gql", feature = "cypher"))]
/// Adds the variables `kept` to the projection of a WITH (`plan`, maybe
/// under the filter of its WHERE), so that a sort after it reads them, and
/// says whether it did. A plan of another shape, or a WHERE that reads one
/// of them (where they are not in scope), comes back unchanged.
pub(crate) fn keep_columns(plan: LogicalOperator, kept: &[String]) -> (LogicalOperator, bool) {
    /// Whether the projection of a WITH (`plan`, maybe under the filter of
    /// its WHERE) gives a column `name`.
    fn projects(plan: &LogicalOperator, name: &str) -> bool {
        match plan {
            LogicalOperator::Project(project) => gives_column(&project.projections, name),
            LogicalOperator::Filter(filter) => projects(&filter.input, name),
            _ => false,
        }
    }

    /// Whether one of `projections` gives a column `name`.
    fn gives_column(projections: &[Projection], name: &str) -> bool {
        projections.iter().any(
            |projection| match (&projection.alias, &projection.expression) {
                (Some(alias), _) => alias == name,
                (None, LogicalExpression::Variable(variable)) => variable == name,
                (None, _) => false,
            },
        )
    }

    match plan {
        LogicalOperator::Project(mut project) if !project.pass_through_input => {
            // A name it projects already (an import a CALL body's WITH passes
            // on, a variable its WHERE keeps) is not projected twice.
            let added: Vec<Projection> = kept
                .iter()
                .filter(|name| !gives_column(&project.projections, name))
                .map(|name| Projection {
                    expression: LogicalExpression::Variable(name.clone()),
                    alias: None,
                })
                .collect();
            project.projections.extend(added);
            (LogicalOperator::Project(project), true)
        }
        LogicalOperator::Filter(mut filter) => {
            let mut read = HashSet::new();
            collect_expression_variables(&filter.predicate, &mut read);
            // A name the WHERE reads is in its scope only when the projection
            // below keeps it already (a Cypher WITH's WHERE, see
            // `filter_keeping_input`).
            if kept
                .iter()
                .any(|name| read.contains(name) && !projects(&filter.input, name))
            {
                return (LogicalOperator::Filter(filter), false);
            }
            let (input, kept_them) = keep_columns(*filter.input, kept);
            filter.input = Box::new(input);
            (LogicalOperator::Filter(filter), kept_them)
        }
        other => (other, false),
    }
}

/// What the projection of a WITH (`plan`, maybe under the filter of its WHERE)
/// reads its rows from, `None` where these may hold variables that no plan names.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn with_input(plan: &LogicalOperator) -> Option<&LogicalOperator> {
    match plan {
        LogicalOperator::Project(project) if may_hold_other_names(&project.input) => None,
        LogicalOperator::Project(project) => Some(&project.input),
        LogicalOperator::Filter(filter) => with_input(&filter.input),
        _ => None,
    }
}

/// Checks a WHERE after the ORDER BY, SKIP or LIMIT of a WITH that does not pass on `left_out`.
///
/// # Errors
///
/// A subquery or pattern that names a variable in `left_out`: it would be a new variable there,
/// which matches rows the statement does not mean.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn check_names_left_out(
    predicate: &LogicalExpression,
    left_out: &HashSet<String>,
) -> Result<()> {
    if left_out.is_empty() || !has_subquery(predicate) {
        return Ok(());
    }
    let named = subquery_reads(predicate).unwrap_or_else(|| {
        let mut names = HashSet::new();
        expression_names(predicate, &mut names);
        names
    });
    let shown = |name: &&String| !name.starts_with(HIDDEN_COLUMN);
    let name = named.intersection(left_out).filter(shown).min();
    name.map_or(Ok(()), |name| {
        Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "Undefined variable '{name}': the WITH before this WHERE does not pass it on. Add \
                 it to the WITH, or put the WHERE before the ORDER BY, SKIP or LIMIT"
            ),
        )))
    })
}

/// Lets the projection of a WITH (`plan`, as for [`with_input`]) pass on every
/// column of its input that it gives no new value.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn pass_on_the_input(plan: &mut LogicalOperator) {
    match plan {
        LogicalOperator::Project(project) => project.pass_through_input = true,
        LogicalOperator::Filter(filter) => pass_on_the_input(&mut filter.input),
        _ => {}
    }
}

/// The columns the projection of a WITH (`plan`, maybe under the filter of its WHERE) gives: its
/// items and, in a CALL body, the imports it passes on (see [`with_imports`]).
#[cfg(any(feature = "gql", feature = "cypher"))]
fn projected_columns(plan: &LogicalOperator) -> Vec<String> {
    match plan {
        LogicalOperator::Project(project) => project
            .projections
            .iter()
            .filter_map(
                |projection| match (&projection.alias, &projection.expression) {
                    (Some(alias), _) => Some(alias.clone()),
                    (None, LogicalExpression::Variable(name)) => Some(name.clone()),
                    (None, _) => None,
                },
            )
            .collect(),
        LogicalOperator::Filter(filter) => projected_columns(&filter.input),
        _ => Vec::new(),
    }
}

/// Filters the rows of a WITH that neither aggregates nor is `WITH *` (`plan`, its projection) by
/// `predicate`, which may read variables of its input the WITH does not project (openCypher's
/// WHERE of a WITH): the projection keeps them for the filter. With DISTINCT they go right after
/// it, before the rows are compared. Otherwise they stay for an ORDER BY, SKIP or LIMIT after it,
/// and the WITH's own columns come back too: the next other clause gets only those (see
/// [`project_columns`]). The imports of a CALL body are among them.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn filter_keeping_input(
    plan: LogicalOperator,
    predicate: LogicalExpression,
    distinct: bool,
    call_scope: Option<&HashSet<String>>,
    names: &GeneratedNames,
) -> (LogicalOperator, Option<Vec<String>>) {
    let projected = projected_columns(&plan);
    let mut read = HashSet::new();
    collect_expression_variables(&predicate, &mut read);
    // A subquery reads the input's variables it names, which the walk
    // above does not enter. Names it reads that the WITH projects need
    // nothing; any other is kept when the input binds it, and is the
    // subquery's own otherwise. A subquery whose names are not known, or
    // an input's, keeps every variable of the input: more columns, never a
    // row it should not see.
    let mut whole_input = false;
    if has_subquery(&predicate) {
        let outside: Option<Vec<String>> = subquery_reads(&predicate).map(|names| {
            names
                .into_iter()
                .filter(|name| !projected.contains(name))
                .collect()
        });
        if outside.as_ref().is_none_or(|outside| !outside.is_empty()) {
            let bound = with_input(&plan).and_then(|input| input.bound_variables(call_scope));
            whole_input = bound.is_none();
            let bound = bound.unwrap_or_default();
            match outside {
                Some(outside) => {
                    // No plan names the column of a CALL without YIELD
                    let held =
                        |name: &String| name.starts_with(HIDDEN_COLUMN) || bound.contains(name);
                    read.extend(outside.into_iter().filter(held));
                }
                None => {
                    read.extend(bound.into_iter().filter(|name| names.is_in_star(name)));
                }
            }
        }
    }
    let mut kept: Vec<String> = read
        .into_iter()
        .filter(|name| !projected.contains(name))
        .collect();
    if kept.is_empty() && !whole_input {
        return (wrap_filter(plan, predicate), None);
    }
    kept.sort_unstable();
    let (mut plan, kept_them) = keep_columns(plan, &kept);
    if whole_input {
        pass_on_the_input(&mut plan);
    }
    let plan = wrap_filter(plan, predicate);
    if !kept_them {
        return (plan, None);
    }
    if distinct {
        return (project_columns(plan, projected), None);
    }
    (plan, Some(projected))
}

/// `input` projected to `columns`, each read by its name: what a WITH passes
/// on after the variables its WHERE or ORDER BY needed are dropped.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn project_columns(input: LogicalOperator, columns: Vec<String>) -> LogicalOperator {
    LogicalOperator::Project(ProjectOp {
        projections: columns
            .into_iter()
            .map(|name| Projection {
                expression: LogicalExpression::Variable(name),
                alias: None,
            })
            .collect(),
        input: Box::new(input),
        pass_through_input: false,
        group_variables: Vec::new(),
    })
}

/// A `DELETE` of `items` on the rows of `input`. The items that are not
/// variables are projected below it into generated names, so each is evaluated
/// before anything is deleted.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn delete_items(
    items: Vec<LogicalExpression>,
    detach: bool,
    mut input: LogicalOperator,
) -> LogicalOperator {
    let mut projections = Vec::new();
    let variables = items
        .into_iter()
        .enumerate()
        .map(|(i, item)| match item {
            LogicalExpression::Variable(name) => name,
            expression => {
                let name = format!("__delete_expr_{i}");
                projections.push(Projection {
                    expression,
                    alias: Some(name.clone()),
                });
                name
            }
        })
        .collect();
    if !projections.is_empty() {
        input = LogicalOperator::Project(ProjectOp {
            projections,
            input: Box::new(input),
            pass_through_input: true,
            group_variables: Vec::new(),
        });
    }
    LogicalOperator::Delete(DeleteOp {
        variables,
        detach,
        input: Box::new(input),
    })
}

/// Sorts the rows of a WITH by `keys` that read variables of its input it
/// does not project (`WITH a.name AS name ORDER BY a.age`, as openCypher's
/// ORDER BY reads after a WITH that neither aggregates nor is DISTINCT): the
/// projection keeps those variables for the sort, and a projection of the
/// WITH's own columns after the sort drops them again. Those are the columns
/// of `plan`, the imports of a CALL body among them, or `with_columns` where a
/// WHERE keeps others too (see [`filter_keeping_input`]). A name in
/// a subquery of a key is one of the input's or the subquery's own; where that
/// is not known here, the whole input is kept. A WITH of another shape sorts
/// as it is, and planning reports the variables it lacks.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn sort_keeping_input(
    plan: LogicalOperator,
    keys: Vec<SortKey>,
    with_columns: Option<Vec<String>>,
) -> LogicalOperator {
    let projected = with_columns.unwrap_or_else(|| projected_columns(&plan));
    let mut read = HashSet::new();
    let mut named = HashSet::new();
    let mut known = true;
    for key in &keys {
        collect_expression_variables(&key.expression, &mut read);
        if has_subquery(&key.expression) {
            known &= expression_names(&key.expression, &mut named);
        }
    }
    named.retain(|name| !projected.contains(name));
    let bound = if named.is_empty() {
        Some(HashSet::new())
    } else {
        with_input(&plan).and_then(|input| input.bound_variables(None))
    };
    let whole_input = !known || bound.is_none();
    named.retain(|name| name.starts_with(HIDDEN_COLUMN) || bound.iter().any(|b| b.contains(name)));
    crate::query::plan::add_all(&mut read, named);
    let mut kept: Vec<String> = read
        .into_iter()
        .filter(|name| !projected.contains(name))
        .collect();
    if kept.is_empty() && !whole_input {
        return wrap_sort(plan, keys);
    }
    kept.sort_unstable();
    let (mut plan, kept_them) = keep_columns(plan, &kept);
    if !kept_them {
        return wrap_sort(plan, keys);
    }
    if whole_input {
        pass_on_the_input(&mut plan);
    }
    project_columns(wrap_sort(plan, keys), projected)
}

/// The variables of the rows a WITH or RETURN (`clause`, the end of `plan`)
/// projects, and those of them a subquery in its ORDER BY can still read: the
/// sort of a RETURN runs before the projection, so it has the grouping keys,
/// and every variable when the RETURN does not aggregate. `None` when nothing
/// is lost, or the variables are not known. `imports` is what an enclosing
/// `CALL` with `*` imports (see `LogicalOperator::bound_variables`).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn variables_at_sort(
    plan: &LogicalOperator,
    clause: &str,
    aggregating: bool,
    imports: Option<&HashSet<String>>,
) -> Option<(HashSet<String>, HashSet<String>)> {
    match plan {
        LogicalOperator::Aggregate(aggregate) if aggregating => {
            let keys = (aggregate.group_by.iter())
                .filter_map(|key| match key {
                    LogicalExpression::Variable(name) if clause == "RETURN" => Some(name.clone()),
                    _ => None,
                })
                .collect();
            Some((aggregate.input.bound_variables(imports)?, keys))
        }
        LogicalOperator::Return(_) if !aggregating => None,
        LogicalOperator::Project(project) if !aggregating => {
            Some((project.input.bound_variables(imports)?, HashSet::new()))
        }
        _ => (plan.children().into_iter())
            .find_map(|child| variables_at_sort(child, clause, aggregating, imports)),
    }
}

/// Checks that the ORDER BY key `key`, after a WITH or RETURN (`clause`)
/// that aggregates or (otherwise) is DISTINCT, reads only the clause's
/// columns, `columns`: after an aggregation the variables of its input are
/// gone, and with DISTINCT rows that differ only in one of them are one row,
/// so it has no single value to sort by (openCypher TCK ReturnOrderBy2, and
/// SQL's rule for SELECT DISTINCT). A subquery in the key may also read the
/// grouping keys that `variables` gives (see [`variables_at_sort`]), and not
/// the other variables: one that repeats a subquery the clause returns reads
/// its column already, and any other would not find them. An import of a CALL
/// body has one value for all rows.
///
/// # Errors
///
/// Returns a semantic error naming the first other variable it reads.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn check_sort_reads_projection(
    key: &LogicalExpression,
    columns: &[&str],
    clause: &str,
    aggregating: bool,
    variables: impl FnOnce() -> Option<(HashSet<String>, HashSet<String>)>,
    imports: &CallImports,
) -> Result<()> {
    let mut read = HashSet::new();
    collect_expression_variables(key, &mut read);
    let other = read
        .into_iter()
        .filter(|name| !columns.contains(&name.as_str()))
        .min();
    let Some(name) = other else {
        let Some((bound, keys)) = has_subquery(key).then(variables).flatten() else {
            return Ok(());
        };
        let kept =
            |name: &str| columns.contains(&name) || keys.contains(name) || imports.contains(name);
        let read = grouped_subquery_reads(key, &kept, || Some(bound));
        return match read.into_iter().filter(|name| !kept(name)).min() {
            None => Ok(()),
            Some(name) => Err(Error::from(QueryError::invalid_reference(format!(
                "ORDER BY has a subquery that reads '{name}', which the {clause} does not \
                 return: repeat a subquery of the {clause} with the same names, or sort by its \
                 alias; a variable of the subquery's own needs another name"
            )))),
        };
    };
    let message = if aggregating {
        format!(
            "Undefined variable '{name}': after an aggregating {clause}, ORDER BY reads only \
             what it returns"
        )
    } else {
        format!(
            "ORDER BY reads '{name}', which the {clause} DISTINCT does not return: with \
             DISTINCT, ORDER BY reads only what the {clause} returns, since rows that differ \
             only in '{name}' are one row; return it, or sort by a returned column"
        )
    };
    // The variable is out of scope: a name that resolves to nothing.
    Err(Error::from(QueryError::invalid_reference(message)))
}

/// Checks that the subqueries in the condition of a WHERE after a WITH that
/// aggregates (`plan`, its projection) read only the WITH's columns and the
/// imports of a CALL body. A variable that is gone leaves its name free: one a
/// subquery binds is a new variable.
///
/// # Errors
///
/// Returns a semantic error naming the first variable that is gone.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn check_condition_reads_projection(
    condition: &LogicalExpression,
    plan: &LogicalOperator,
    imports: &CallImports,
    call_scope: Option<&HashSet<String>>,
) -> Result<()> {
    if !has_subquery(condition) {
        return Ok(());
    }
    let variables = variables_at_sort(plan, "WITH", true, call_scope);
    let (Some(columns), Some((bound, _))) = (plan.bound_variables(call_scope), variables) else {
        return Ok(());
    };
    let read = names_in_subqueries(condition, &unbound_reads).unwrap_or_default();
    let gone =
        |name: &String| bound.contains(name) && !columns.contains(name) && !imports.contains(name);
    match read.into_iter().filter(gone).min() {
        None => Ok(()),
        Some(name) => Err(Error::from(QueryError::invalid_reference(format!(
            "WHERE has a subquery that reads '{name}', which the WITH does not return: return \
             it, or give the subquery an alias in the WITH and filter by that"
        )))),
    }
}

/// The error for a `WITH` item that is an expression without a name. As in
/// openCypher, later clauses refer to what a `WITH` passes on by name, and a
/// property read such as `n.name` does not keep `n`.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn unaliased_with_expression() -> Error {
    Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        "Expression in WITH must be aliased (use AS)",
    ))
}

// Whether a function name is an aggregate: one list with the translators'
// check of function calls.
#[cfg(any(test, feature = "gql", feature = "cypher", feature = "sql-pgq"))]
pub(crate) use crate::query::functions::is_aggregate_function;
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
use crate::query::plan::BuiltinFunction;
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
use crate::query::plan::Callee;

/// Returns true if the aggregate function is a binary set function (requires two arguments).
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn is_binary_set_function(func: AggregateFunction) -> bool {
    matches!(
        func,
        AggregateFunction::CovarSamp
            | AggregateFunction::CovarPop
            | AggregateFunction::Corr
            | AggregateFunction::RegrSlope
            | AggregateFunction::RegrIntercept
            | AggregateFunction::RegrR2
            | AggregateFunction::RegrCount
            | AggregateFunction::RegrSxx
            | AggregateFunction::RegrSyy
            | AggregateFunction::RegrSxy
            | AggregateFunction::RegrAvgx
            | AggregateFunction::RegrAvgy
    )
}

/// Capitalizes the first character of a string.
///
/// Used by GraphQL translators to convert field names to type names.
#[cfg(any(feature = "graphql", test))]
pub(crate) fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

/// Generates unique variable names with an atomic counter.
///
/// Replaces the duplicated `var_counter: AtomicU32` + `next_var()` pattern
/// used across multiple translators.
#[cfg(any(feature = "graphql", feature = "gremlin", test))]
pub(crate) struct VarGen {
    counter: AtomicU32,
}

#[cfg(any(feature = "graphql", feature = "gremlin", test))]
impl VarGen {
    /// Creates a new variable generator starting from 0.
    pub fn new() -> Self {
        Self {
            counter: AtomicU32::new(0),
        }
    }

    /// Returns the next unique variable name (e.g., `_v0`, `_v1`, ...).
    pub fn next(&self) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("_v{n}")
    }

    /// Returns the current counter value without incrementing.
    #[cfg(any(feature = "gremlin", test))]
    pub fn current(&self) -> u32 {
        self.counter.load(Ordering::Relaxed)
    }
}

/// Combines a non-empty vector of predicates into a single AND expression.
///
/// Returns an error if the input is empty. Used by `build_property_predicate`
/// in multiple translators.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn combine_with_and(predicates: Vec<LogicalExpression>) -> Result<LogicalExpression> {
    LogicalExpression::conjunction(predicates).ok_or_else(|| {
        Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            "Empty property predicate",
        ))
    })
}

/// `hasLabel(variable, label)` for every label, combined with AND, or `None`
/// when `labels` is empty. A node pattern with several labels requires all of
/// them, wherever the node appears in a pattern.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn has_all_labels(variable: &str, labels: &[String]) -> Option<LogicalExpression> {
    LogicalExpression::conjunction(labels.iter().map(|label| {
        LogicalExpression::builtin(
            BuiltinFunction::HasLabel,
            vec![
                LogicalExpression::Variable(variable.to_string()),
                LogicalExpression::Literal(Value::String(label.clone().into())),
            ],
        )
    }))
}

// ---------------------------------------------------------------------------
// Whole paths of path patterns
// ---------------------------------------------------------------------------

/// One hop of a path pattern as a translator binds it: the edge it takes and
/// the node it reaches.
#[cfg(any(feature = "gql", feature = "cypher"))]
#[derive(Debug, Clone)]
pub(crate) struct PathHop {
    /// The variable of the edge (of a single-hop edge pattern).
    pub edge: String,
    /// The variable of the node the hop ends at.
    pub target: String,
    /// For a variable-length edge pattern, the path alias of its expand: the
    /// `_path_nodes_` and `_path_edges_` columns of that alias hold the
    /// nodes and edges of the hop, and `edge` is not read.
    pub segment: Option<String>,
}

/// `[variable]`, or `[]` when `variable` is null: a questioned edge (`->?`)
/// binds null for the path without it. (A list literal keeps a null item, so
/// the null is tested here.)
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn element_list(variable: &str) -> LogicalExpression {
    let element = LogicalExpression::Variable(variable.to_string());
    LogicalExpression::Case {
        operand: None,
        when_clauses: vec![(
            is_null(element.clone()),
            LogicalExpression::List(Vec::new()),
        )],
        else_clause: Some(Box::new(LogicalExpression::List(vec![element]))),
    }
}

/// The nodes of the path that starts at `source` and takes `hops`,
/// as one list.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn path_nodes(source: &str, hops: &[PathHop]) -> LogicalExpression {
    let node = |name: &str| LogicalExpression::List(vec![LogicalExpression::Variable(name.into())]);
    let mut parts = vec![node(source)];
    for hop in hops {
        parts.push(match &hop.segment {
            // The first node of a segment is the last node of the hop before
            Some(segment) => LogicalExpression::builtin(
                BuiltinFunction::Tail,
                vec![LogicalExpression::Variable(format!(
                    "_path_nodes_{segment}"
                ))],
            ),
            None => node(&hop.target),
        });
    }
    concatenation(parts)
}

/// The edges of the path that takes `hops`, as one list.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn path_edges(hops: &[PathHop]) -> LogicalExpression {
    concatenation(
        hops.iter()
            .map(|hop| match &hop.segment {
                Some(segment) => LogicalExpression::Variable(format!("_path_edges_{segment}")),
                None => {
                    LogicalExpression::List(vec![LogicalExpression::Variable(hop.edge.clone())])
                }
            })
            .collect(),
    )
}

/// The lists `parts` joined into one (`a || b || ...`): with `||`, not the
/// `+` GQL deprecates for lists, so a path the statement names raises no
/// warning it did not write.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn concatenation(parts: Vec<LogicalExpression>) -> LogicalExpression {
    parts
        .into_iter()
        .reduce(|left, right| LogicalExpression::Binary {
            left: Box::new(left),
            op: BinaryOp::Concat,
            right: Box::new(right),
        })
        .unwrap_or(LogicalExpression::List(Vec::new()))
}

/// The path that starts at `source` and takes `hops`, as one path value.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn whole_path(source: &str, hops: &[PathHop]) -> LogicalExpression {
    LogicalExpression::builtin(
        BuiltinFunction::Path,
        vec![path_nodes(source, hops), path_edges(hops)],
    )
}

/// Binds the path variable `alias` to the whole path of a path pattern with
/// more than one edge pattern, which starts at `source` and takes `hops`: the
/// columns `length(p)`, `nodes(p)` and `edges(p)` read (`_path_length_p` and
/// so on) and the path value itself. An expand binds a path for its own edge
/// pattern only (ISO/IEC 39075:2024 16.7: a path variable binds the path of
/// the whole path pattern).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn bind_whole_path(
    plan: LogicalOperator,
    alias: &str,
    source: &str,
    hops: &[PathHop],
) -> LogicalOperator {
    let projection = |expression: LogicalExpression, name: String| crate::query::plan::Projection {
        expression,
        alias: Some(name),
    };
    LogicalOperator::Project(crate::query::plan::ProjectOp {
        projections: vec![
            projection(path_nodes(source, hops), format!("_path_nodes_{alias}")),
            projection(path_edges(hops), format!("_path_edges_{alias}")),
            projection(
                LogicalExpression::builtin(BuiltinFunction::Size, vec![path_edges(hops)]),
                format!("_path_length_{alias}"),
            ),
            projection(whole_path(source, hops), alias.to_string()),
        ],
        input: Box::new(plan),
        pass_through_input: true,
        group_variables: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Generated names
// ---------------------------------------------------------------------------

/// The names a translator makes up for one statement: for its anonymous
/// nodes and edges (`_anon_3`) and for helper columns. They are counted per
/// statement, so a statement gets the same names each time it is
/// translated, and none of them is a word the statement spells (see
/// [`written_names`]): a user variable named `_anon_0` stays the user's.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) struct GeneratedNames {
    /// The number the next name gets.
    next: std::cell::Cell<u32>,
    /// The words of the statement a generated name could be.
    written: BTreeSet<String>,
    /// The names made up for what a pattern leaves unnamed, which a `*` does
    /// not stand for.
    unnamed: std::cell::RefCell<BTreeSet<String>>,
    /// The columns of a `RETURN` whose name starts with a made-up one, which a
    /// `*` stands for all the same (see [`Self::note_returned`]).
    returned: std::cell::RefCell<BTreeSet<String>>,
    /// What the statement quotes that can read like an expression (see [`quoted_names`]).
    quoted: HashSet<String>,
    /// What was translated before the pattern it is written in, by the name of the parameter
    /// that stands for it there (see [`Self::stand_in`]).
    translated: std::cell::RefCell<std::collections::HashMap<String, LogicalExpression>>,
}

#[cfg(any(feature = "gql", feature = "cypher"))]
impl GeneratedNames {
    /// The names for the statement `query`.
    pub(crate) fn new(query: &str) -> Self {
        Self {
            next: std::cell::Cell::new(0),
            written: written_names(query),
            unnamed: std::cell::RefCell::default(),
            returned: std::cell::RefCell::default(),
            quoted: quoted_names(query),
            translated: std::cell::RefCell::default(),
        }
    }

    /// The name of a parameter that stands for `translated` in a pattern. The statement does not
    /// spell it.
    pub(crate) fn stand_in(&self, translated: LogicalExpression) -> String {
        let name = self.next("_translated_");
        (self.translated.borrow_mut()).insert(name.clone(), translated);
        name
    }

    /// The parameter `name`, or what it stands for (see [`Self::stand_in`]).
    pub(crate) fn parameter(&self, name: &str) -> LogicalExpression {
        let stands_for = self.translated.borrow().get(name).cloned();
        stands_for.unwrap_or_else(|| LogicalExpression::Parameter(name.to_string()))
    }

    /// Whether the text of `expression` tells it from another one of the
    /// statement: it has no subquery, no access to an operator's value (see
    /// [`accesses_an_operator`]), and no part of it reads like a quoted
    /// name (`` `a.name` `` and the property `a.name`). One in a string literal
    /// is no such part.
    pub(crate) fn told_by_text(&self, expression: &LogicalExpression) -> bool {
        if has_subquery(expression) || accesses_an_operator(expression) {
            return false;
        }
        if self.quoted.is_empty() {
            return true;
        }
        let text = crate::query::planner::common::expression_to_string(expression);
        !self.quoted.iter().any(|name| {
            text.match_indices(name.as_str())
                .any(|(at, _)| !text[..at].ends_with(['"', '\'']))
        })
    }

    /// Whether the statement spells `name`, so no translator made it up.
    pub(crate) fn spelled(&self, name: &str) -> bool {
        crate::query::plan::is_spelled(name, &self.written)
    }

    /// The different rows of `input`, by the columns a `*` stands for.
    pub(crate) fn distinct_star(&self, input: LogicalOperator) -> LogicalOperator {
        LogicalOperator::Distinct(DistinctOp {
            input: Box::new(input),
            columns: DistinctColumns::Star(self.unnamed.borrow().clone()),
        })
    }

    /// Whether a `*` stands for `name` (see
    /// [`is_in_star`](crate::query::plan::is_in_star)).
    pub(crate) fn is_in_star(&self, name: &str) -> bool {
        crate::query::plan::is_in_star(name, &self.written) || self.returned.borrow().contains(name)
    }

    /// Notes the columns of the `RETURN` of `items` that have no alias and
    /// start with a made-up name: a pattern comprehension is read from a
    /// column of its own, so `RETURN [(n)-->(m) | m.k][0]` gives `_anon_0[0]`.
    #[cfg(feature = "cypher")]
    pub(crate) fn note_returned(&self, items: &[ReturnItem]) {
        let named = items.iter().filter(|item| item.alias.is_none());
        self.returned.borrow_mut().extend(
            named
                .map(|item| {
                    crate::query::planner::common::output_column_name(None, &item.expression)
                })
                .filter(|name| name.starts_with('_')),
        );
    }

    /// The names that start with `_` and a `*` stands for: the words of the
    /// statement, and the columns noted by [`Self::note_returned`].
    pub(crate) fn into_written(self) -> BTreeSet<String> {
        let mut written = self.written;
        written.append(&mut self.returned.into_inner());
        written
    }

    /// The next name that starts with `prefix`, for a node, an edge or a path
    /// that a pattern leaves unnamed: a `*` does not stand for it. The name of
    /// a value comes from [`Self::next`].
    pub(crate) fn next_unnamed(&self, prefix: &str) -> String {
        let name = self.next(prefix);
        self.unnamed.borrow_mut().insert(name.clone());
        name
    }

    /// The next name that starts with `prefix`: `_anon_` gives `_anon_0`,
    /// then `_anon_1`, skipping the ones the statement spells.
    pub(crate) fn next(&self, prefix: &str) -> String {
        loop {
            let number = self.next.get();
            self.next.set(number + 1);
            let name = format!("{prefix}{number}");
            if !self.written.contains(&name) {
                return name;
            }
        }
    }

    /// What tells `expression` from another one of the statement. Its text
    /// does, unless it has a subquery (every one reads `COUNT {...}`) or reads
    /// like a quoted name (see [`Self::told_by_text`]): then its plan is
    /// added. The names made up in that plan are numbered as they
    /// appear, so a subquery written twice is the same both times (the
    /// `_agg_N` ones are numbered per clause, so they already are).
    pub(crate) fn identity(&self, expression: &LogicalExpression) -> String {
        let mut identity = crate::query::planner::common::expression_to_string(expression);
        if self.told_by_text(expression) {
            return identity;
        }
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        let plan = format!(" {expression:?}");
        let mut made_up: Vec<&str> = Vec::new();
        let mut rest = plan.as_str();
        while let Some(start) = rest.find(is_word) {
            identity.push_str(&rest[..start]);
            rest = &rest[start..];
            let (word, after) = rest.split_at(rest.find(|c| !is_word(c)).unwrap_or(rest.len()));
            rest = after;
            match word.rsplit_once('_') {
                Some((prefix, number))
                    if prefix != "_agg" && !self.spelled(word) && number.parse::<u32>().is_ok() =>
                {
                    let position = made_up.iter().position(|made| *made == number);
                    let position = position.unwrap_or_else(|| {
                        made_up.push(number);
                        made_up.len() - 1
                    });
                    identity.extend([prefix, "_", &position.to_string()]);
                }
                _ => identity.push_str(word),
            }
        }
        identity.push_str(rest);
        identity
    }

    /// `expression` with each part its text does not tell reading the column
    /// `column` gives for its [`Self::identity`]. The body of a comprehension
    /// is left alone: it can read a variable of its own that has the name of a
    /// gone one.
    pub(crate) fn read_columns(
        &self,
        expression: LogicalExpression,
        column: &dyn Fn(&str) -> Option<String>,
    ) -> LogicalExpression {
        if self.told_by_text(&expression) {
            return expression;
        }
        match column(&self.identity(&expression)) {
            Some(column) => LogicalExpression::Variable(column),
            None if matches!(
                expression,
                LogicalExpression::ListComprehension { .. }
                    | LogicalExpression::ListPredicate { .. }
                    | LogicalExpression::Reduce { .. }
            ) =>
            {
                expression
            }
            None => expression.map_children(|child| self.read_columns(child, column)),
        }
    }

    /// What tells `aggregate` from another one of the statement (see
    /// [`Self::identity`]).
    pub(crate) fn aggregate_identity(
        &self,
        aggregate: &crate::query::plan::AggregateExpr,
    ) -> String {
        let mut identity = crate::query::planner::common::aggregate_column_name(aggregate);
        for argument in aggregate.expression.iter().chain(&aggregate.expression2) {
            if !self.told_by_text(argument) {
                identity.push_str(&self.identity(argument));
            }
        }
        identity
    }

    /// Whether the statement spells `name`, so that a name made up another
    /// way (the aggregate columns) must skip it.
    pub(crate) fn is_written(&self, name: &str) -> bool {
        self.written.contains(name)
    }

    /// The rows of `plan`, each with every row `load` reads. `row` is the
    /// variables of `plan`, `None` when they are not known here. Where `plan`
    /// has, or may have, the load's variable already, the join takes a name of
    /// its own for the loaded row and a projection above it gives the row the
    /// name the clause says: a filter on one name could go to either side of
    /// the join.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    pub(crate) fn with_loaded_rows(
        &self,
        plan: LogicalOperator,
        row: Option<&HashSet<String>>,
        mut load: LoadDataOp,
    ) -> LogicalOperator {
        let again = (row.is_none_or(|row| row.contains(&load.variable))
            || may_hold_other_names(&plan))
        .then(|| {
            let own = self.next("_anon_");
            Projection {
                alias: Some(std::mem::replace(&mut load.variable, own.clone())),
                expression: LogicalExpression::Variable(own),
            }
        });
        let join = LogicalOperator::Join(JoinOp {
            left: Box::new(plan),
            right: Box::new(LogicalOperator::LoadData(load)),
            join_type: JoinType::Cross,
            conditions: vec![],
        });
        match again {
            Some(item) => LogicalOperator::Project(ProjectOp {
                projections: vec![item],
                input: Box::new(join),
                pass_through_input: true,
                group_variables: Vec::new(),
            }),
            None => join,
        }
    }
}

/// Whether the rows of `plan` may hold variables
/// [`LogicalOperator::bound_variables`] does not list: the columns of a
/// procedure, or those of the row a subquery with `*` runs for.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn may_hold_other_names(plan: &LogicalOperator) -> bool {
    match plan {
        LogicalOperator::CallProcedure(call) => call.yield_items.is_none(),
        LogicalOperator::Project(project) if !project.pass_through_input => false,
        LogicalOperator::Aggregate(_) => false,
        LogicalOperator::ParameterScan(scan) => scan.columns.iter().any(|column| column == STAR),
        LogicalOperator::Apply(apply) if apply.unit || !apply.added_columns().is_empty() => {
            may_hold_other_names(&apply.input)
        }
        _ => plan.children().into_iter().any(may_hold_other_names),
    }
}

/// Whether an index, a slice or a map access in `expression` stands on an operator. The text has no
/// parentheses there, so `(a + b)[0]` reads like `a + b[0]`.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn accesses_an_operator(expression: &LogicalExpression) -> bool {
    let mut found = matches!(
        expression,
        LogicalExpression::IndexAccess { base, .. }
            | LogicalExpression::SliceAccess { base, .. }
            | LogicalExpression::MapAccess { base, .. }
            if matches!(**base, LogicalExpression::Binary { .. } | LogicalExpression::Unary { .. })
    );
    crate::query::limits::expression_children(expression, &mut |child| {
        if let crate::query::limits::Node::Expression(child) = child {
            found = found || accesses_an_operator(child);
        }
    });
    found
}

/// What stands between two backticks or two double quotes in `query` and can read
/// like an expression (`` `a.name` ``): anything but a plain word that is not
/// the text of a literal (`` `1` ``, `` `true` ``). The rest (a string, the text
/// between two quoted names) only adds to what [`GeneratedNames::told_by_text`]
/// looks for.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn quoted_names(query: &str) -> HashSet<String> {
    ['`', '"']
        .into_iter()
        .flat_map(|quote| {
            let mut parts = query.split(quote).skip(1).collect::<Vec<_>>();
            parts.pop();
            parts
        })
        .filter(|name| {
            !name.chars().all(|c| c.is_alphanumeric() || c == '_')
                || name.starts_with(|c: char| c.is_ascii_digit())
                || ["true", "false", "NULL"].contains(name)
        })
        .map(str::to_string)
        .collect()
}

/// The words of `query` that start with `_`, which is how every name a
/// translator makes up starts (`_anon_3`): the statement's own variables and
/// aliases among them, wherever they appear, backquoted or not. A name in
/// double quotes can be written with an escape (`"\u005fa"` is `_a`), so the
/// words count as written and as read. A word in a string literal or a comment
/// is taken too, which only skips a name.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn written_names(query: &str) -> BTreeSet<String> {
    let read = query
        .contains('\\')
        .then(|| grafeo_adapters::query::keywords::unescape_string(query));
    [Some(query), read.as_deref()]
        .into_iter()
        .flatten()
        .flat_map(|text| text.split(|c: char| !(c.is_alphanumeric() || c == '_')))
        .filter(|word| word.starts_with('_'))
        .map(str::to_string)
        .collect()
}

// ---------------------------------------------------------------------------
// Edges a pattern binds once
// ---------------------------------------------------------------------------

/// An edge pattern of a graph pattern whose edges must all be different:
/// GQL's DIFFERENT EDGES (ISO/IEC 39075:2024 16.4) and every Cypher MATCH
/// (openCypher 9, relationship uniqueness). See [`different_edges`].
#[cfg(any(feature = "gql", feature = "cypher", test))]
#[derive(Debug, Clone)]
pub(crate) struct EdgeOccurrence {
    /// The variable the edge pattern binds.
    pub variable: String,
    /// Whether `variable` is a group variable: a quantified (variable-length)
    /// edge pattern binds it to the list of its edges.
    pub group: bool,
    /// The edge types the pattern allows, any type when empty.
    pub types: Vec<String>,
    /// Whether the pattern may match no edge, which leaves `variable` null:
    /// GQL's questioned edge (`->?`). A null edge binds no edge, so it differs
    /// from every other.
    pub may_be_null: bool,
}

#[cfg(any(feature = "gql", feature = "cypher", test))]
impl EdgeOccurrence {
    /// Whether this edge pattern and `other` can bind one edge: an edge has
    /// one type, so two patterns that allow no common type, in any letter case,
    /// never do.
    fn may_bind_the_edge_of(&self, other: &Self) -> bool {
        self.types.is_empty()
            || other.types.is_empty()
            || self.types.iter().any(|edge_type| {
                let same = |name: &String| name.eq_ignore_ascii_case(edge_type);
                other.types.iter().any(same)
            })
    }

    /// The edges the pattern binds, as a list. An edge that
    /// matched nothing (GQL's questioned edge, `->?`) is null and binds no
    /// edge: an empty list (see [`element_list`]).
    fn edge_list(&self) -> LogicalExpression {
        if self.group {
            LogicalExpression::Variable(self.variable.clone())
        } else {
            element_list(&self.variable)
        }
    }

    /// The condition that the single edges this pattern and `other` bind
    /// differ: `id(e1) <> id(e2)`, a comparison per row with no list built.
    /// A pattern that may leave its edge null (see [`Self::may_be_null`])
    /// also passes the row when it does, as an empty list would.
    fn differs_from(&self, other: &Self) -> LogicalExpression {
        let id = |edge: &Self| LogicalExpression::Id(edge.variable.clone());
        let differ = LogicalExpression::Binary {
            left: Box::new(id(self)),
            op: BinaryOp::Ne,
            right: Box::new(id(other)),
        };
        [self, other]
            .into_iter()
            .filter(|edge| edge.may_be_null)
            .fold(differ, |condition, edge| LogicalExpression::Binary {
                left: Box::new(condition),
                op: BinaryOp::Or,
                right: Box::new(is_null(id(edge))),
            })
    }
}

/// The edge patterns of `edges` (by index) that must be compared, in groups:
/// patterns that may bind one edge (directly or through other patterns) are
/// compared together, and a pattern no other one may share an edge with
/// needs no check. With `lone_groups`, a group variable on its own is still
/// checked, for an expand whose path may repeat an edge; without, its own
/// edges are known to differ (its expand matches trails).
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn edges_to_compare(edges: &[EdgeOccurrence], lone_groups: bool) -> Vec<Vec<usize>> {
    let mut grouped = vec![false; edges.len()];
    let mut groups = Vec::new();
    for start in 0..edges.len() {
        if grouped[start] {
            continue;
        }
        grouped[start] = true;
        // Every pattern that may share an edge with a member joins
        let mut members = vec![start];
        let mut next = 0;
        while let Some(&current) = members.get(next) {
            next += 1;
            for other in 0..edges.len() {
                if !grouped[other] && edges[current].may_bind_the_edge_of(&edges[other]) {
                    grouped[other] = true;
                    members.push(other);
                }
            }
        }
        if members.len() > 1 || (lone_groups && edges[start].group) {
            members.sort_unstable();
            groups.push(members);
        }
    }
    groups
}

/// The most single edge patterns [`different_edges`] compares pair by pair:
/// 28 comparisons, each cheaper than building a list per row.
#[cfg(any(feature = "gql", feature = "cypher", test))]
const PAIRWISE_EDGES: usize = 8;

/// The condition that the edges the patterns of each of `groups` (indices
/// into `edges`, see [`edges_to_compare`]) bind are all different, an edge
/// of a group variable included. `None` when there is no group.
///
/// A group of at most [`PAIRWISE_EDGES`] single edges compares each pair of
/// its patterns that may bind one edge, `id(e1) <> id(e2)` (see
/// [`EdgeOccurrence::differs_from`]): no list per row. A larger group, whose
/// pairs grow with the square of its size, and a group with a group
/// variable, which needs the list of its edges, check `all_different` over
/// the edges of all its patterns.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn different_edges(
    edges: &[EdgeOccurrence],
    groups: &[Vec<usize>],
) -> Option<LogicalExpression> {
    let mut checks = Vec::new();
    for members in groups {
        if members.len() > PAIRWISE_EDGES || members.iter().any(|&index| edges[index].group) {
            checks.push(LogicalExpression::builtin(
                BuiltinFunction::AllDifferent,
                vec![concatenation(
                    members
                        .iter()
                        .map(|&index| edges[index].edge_list())
                        .collect(),
                )],
            ));
            continue;
        }
        for (position, &first) in members.iter().enumerate() {
            for &second in &members[position + 1..] {
                if edges[first].may_bind_the_edge_of(&edges[second]) {
                    checks.push(edges[first].differs_from(&edges[second]));
                }
            }
        }
    }
    join_and_conjuncts(checks)
}

// ---------------------------------------------------------------------------
// MERGE
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Variable extraction
// ---------------------------------------------------------------------------

/// `all(hop IN edges(path) WHERE predicate)`: a property map or an element
/// pattern `WHERE` on a variable-length edge must hold for every edge of the
/// path. `hop` may be the edge pattern's own variable: inside the predicate it
/// is then the one edge, not the list of the path's edges.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn every_edge_matches(
    path: String,
    hop: String,
    predicate: LogicalExpression,
) -> LogicalExpression {
    LogicalExpression::ListPredicate {
        kind: crate::query::plan::ListPredicateKind::All,
        variable: hop,
        list_expr: Box::new(LogicalExpression::builtin(
            BuiltinFunction::Edges,
            vec![LogicalExpression::Variable(path)],
        )),
        predicate: Box::new(predicate),
    }
}

/// The variables of one step of a single-edge quantified path pattern
/// `((source)-[edge]->(target) WHERE ...){m,n}`, each the name the pattern
/// gives it (`None` for an anonymous element).
#[cfg(any(feature = "gql", test))]
#[derive(Clone)]
pub(crate) struct StepVariables {
    pub(crate) source: Option<String>,
    pub(crate) edge: Option<String>,
    pub(crate) target: Option<String>,
}

#[cfg(feature = "gql")]
impl StepVariables {
    /// Whether `read` holds the name of a node of the step.
    pub(crate) fn a_node_in(&self, read: &HashSet<String>) -> bool {
        [&self.source, &self.target]
            .into_iter()
            .flatten()
            .any(|name| read.contains(name))
    }

    /// Whether `read` holds a name of the step.
    pub(crate) fn any_in(&self, read: &HashSet<String>) -> bool {
        read.iter().any(|name| self.has(name))
    }

    /// Whether `name` is one of the step.
    pub(crate) fn has(&self, name: &str) -> bool {
        [&self.source, &self.edge, &self.target]
            .into_iter()
            .flatten()
            .any(|own| own == name)
    }

    /// The names that `read` holds.
    pub(crate) fn only(self, read: &HashSet<String>) -> Self {
        let of = |name: Option<String>| name.filter(|name| read.contains(name));
        Self {
            source: of(self.source),
            edge: of(self.edge),
            target: of(self.target),
        }
    }
}

/// `predicate` for every step of `path`, the path of a single-edge quantified
/// path pattern whose `WHERE` it is: inside the pattern its variables are one
/// step's (ISO/IEC 39075:2024 16.7), so step `index` binds the source to node
/// `index` of the path, the edge to its edge `index` and the target to node
/// `index + 1`, in the order the path is walked, which holds for every
/// direction. A path of no step meets it.
#[cfg(any(feature = "gql", test))]
pub(crate) fn every_step_matches(
    path: &str,
    index: String,
    step: StepVariables,
    predicate: LogicalExpression,
) -> LogicalExpression {
    let element = |list: BuiltinFunction, offset: i64| {
        let position = LogicalExpression::Variable(index.clone());
        let position = if offset == 0 {
            position
        } else {
            LogicalExpression::Binary {
                left: Box::new(position),
                op: BinaryOp::Add,
                right: Box::new(LogicalExpression::Literal(Value::Int64(offset))),
            }
        };
        LogicalExpression::List(vec![LogicalExpression::IndexAccess {
            base: Box::new(LogicalExpression::builtin(
                list,
                vec![LogicalExpression::Variable(path.to_string())],
            )),
            index: Box::new(position),
        }])
    };
    let mut predicate = predicate;
    for (variable, list, offset) in [
        (step.target, BuiltinFunction::Nodes, 1),
        (step.edge, BuiltinFunction::Edges, 0),
        (step.source, BuiltinFunction::Nodes, 0),
    ] {
        if let Some(variable) = variable {
            // One element bound under the step's name.
            predicate = LogicalExpression::ListPredicate {
                kind: crate::query::plan::ListPredicateKind::All,
                variable,
                list_expr: Box::new(element(list, offset)),
                predicate: Box::new(predicate),
            };
        }
    }
    let last_step = LogicalExpression::Binary {
        left: Box::new(LogicalExpression::builtin(
            BuiltinFunction::Size,
            vec![LogicalExpression::builtin(
                BuiltinFunction::Edges,
                vec![LogicalExpression::Variable(path.to_string())],
            )],
        )),
        op: BinaryOp::Sub,
        right: Box::new(LogicalExpression::Literal(Value::Int64(1))),
    };
    LogicalExpression::ListPredicate {
        kind: crate::query::plan::ListPredicateKind::All,
        variable: index,
        list_expr: Box::new(LogicalExpression::builtin(
            BuiltinFunction::Range,
            vec![LogicalExpression::Literal(Value::Int64(0)), last_step],
        )),
        predicate: Box::new(predicate),
    }
}

/// Dotted access `base.key` into a map value (`n.meta.route`), or into a node
/// or edge that is not a pattern variable (`startNode(r).name`,
/// `head(rs).w`, `x.msg.id` of `{msg: m}`), for the GQL and Cypher
/// translators. Aggregate bases such as `head(collect(n)).name` and
/// `collect(n)[0].name` are supported after the translator extracts the
/// aggregate and replaces it with a reference to its result.
///
/// # Errors
///
/// Returns an error when `base` cannot be a map, a node or an edge (for
/// example, a number or a string), or still contains an unresolved aggregate.
/// These bases cannot be evaluated as a property read at this stage.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn map_access(base: LogicalExpression, key: &str) -> Result<LogicalExpression> {
    if calls_an_aggregate(&base) {
        let base = crate::query::planner::common::expression_to_string(&base);
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "{base} reads an aggregate, so .{key} cannot read from it in the same clause: \
                 name it first (WITH {base} AS x) and read x.{key}"
            ),
        )));
    }
    if !can_be_map(&base) {
        let base = crate::query::planner::common::expression_to_string(&base);
        return Err(Error::from(QueryError::new(
            QueryErrorKind::Semantic,
            format!(
                "{base} is not a map value, a node or an edge, so .{key} cannot read from it: \
                 read .{key} of a node, an edge or a map value, or of a date, time or duration"
            ),
        )));
    }
    Ok(LogicalExpression::MapAccess {
        base: Box::new(base),
        key: key.to_string(),
    })
}

/// Whether an expression can evaluate to a map, a node, an edge or a point: a
/// variable, a parameter, a property, a map literal or projection, a `VALUE`
/// subquery, `reduce`, `properties(...)`, `startNode(r)` and `endNode(r)`,
/// `point(...)`, a temporal value ([`is_temporal`]), an item of a list that
/// can hold one, or a form that passes one of those on (see [`passed_on`]).
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
fn can_be_map(expr: &LogicalExpression) -> bool {
    match expr {
        LogicalExpression::Variable(_)
        | LogicalExpression::Parameter(_)
        | LogicalExpression::Property { .. }
        | LogicalExpression::Map(_)
        | LogicalExpression::MapProjection { .. }
        | LogicalExpression::MapAccess { .. }
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::Reduce { .. }
        | LogicalExpression::FunctionCall {
            callee:
                Callee::Builtin(
                    BuiltinFunction::Properties
                    | BuiltinFunction::StartNode
                    | BuiltinFunction::EndNode
                    | BuiltinFunction::Head
                    | BuiltinFunction::Last
                    | BuiltinFunction::Point,
                ),
            ..
        } => true,
        LogicalExpression::IndexAccess { base, .. } => can_hold_map(base),
        _ => is_temporal(expr) || passed_on(expr).into_iter().any(can_be_map),
    }
}

/// Whether an expression makes a date, a time, a datetime or a duration: a
/// call that gives one, or a sum or difference with such a call.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
fn is_temporal(expr: &LogicalExpression) -> bool {
    match expr {
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(function),
            ..
        } => matches!(
            function,
            BuiltinFunction::Date
                | BuiltinFunction::Time
                | BuiltinFunction::Datetime
                | BuiltinFunction::LocalTime
                | BuiltinFunction::LocalDatetime
                | BuiltinFunction::Duration
                | BuiltinFunction::ZonedDatetime
                | BuiltinFunction::ZonedTime
                | BuiltinFunction::OpenCypherDate
                | BuiltinFunction::OpenCypherLocalTime
                | BuiltinFunction::OpenCypherTime
                | BuiltinFunction::OpenCypherLocalDatetime
                | BuiltinFunction::OpenCypherDatetime
                | BuiltinFunction::OpenCypherDuration
                | BuiltinFunction::CurrentDate
                | BuiltinFunction::CurrentTime
                | BuiltinFunction::Now
                | BuiltinFunction::DateTrunc
                | BuiltinFunction::TruncateDate
                | BuiltinFunction::TruncateTime
                | BuiltinFunction::TruncateLocalTime
                | BuiltinFunction::TruncateDatetime
                | BuiltinFunction::TruncateLocalDatetime
                | BuiltinFunction::DurationBetween
                | BuiltinFunction::DurationInMonths
                | BuiltinFunction::DurationInDays
                | BuiltinFunction::DurationInSeconds
                | BuiltinFunction::DatetimeFromEpoch
                | BuiltinFunction::DatetimeFromEpochMillis
                | BuiltinFunction::DateTransaction
                | BuiltinFunction::DateStatement
                | BuiltinFunction::DateRealtime
                | BuiltinFunction::TimeTransaction
                | BuiltinFunction::TimeStatement
                | BuiltinFunction::TimeRealtime
                | BuiltinFunction::LocalTimeTransaction
                | BuiltinFunction::LocalTimeStatement
                | BuiltinFunction::LocalTimeRealtime
                | BuiltinFunction::DatetimeTransaction
                | BuiltinFunction::DatetimeStatement
                | BuiltinFunction::DatetimeRealtime
                | BuiltinFunction::LocalDatetimeTransaction
                | BuiltinFunction::LocalDatetimeStatement
                | BuiltinFunction::LocalDatetimeRealtime
        ),
        LogicalExpression::Binary {
            left,
            op: BinaryOp::Add | BinaryOp::Sub,
            right,
        } => is_temporal(left) || is_temporal(right),
        _ => false,
    }
}

/// Whether indexing an expression can give a map, a node or an edge: a list
/// literal, slice or comprehension, a function that returns such a list
/// (`nodes(p)`, `relationships(p)`, `tail` and `reverse`), a `+` or `||` with
/// one on either side, a form that passes one on, or a value that can be a
/// map or a list alike (a variable, a property).
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
fn can_hold_map(expr: &LogicalExpression) -> bool {
    match expr {
        LogicalExpression::List(_)
        | LogicalExpression::SliceAccess { .. }
        | LogicalExpression::ListComprehension { .. }
        | LogicalExpression::PatternComprehension { .. }
        | LogicalExpression::FunctionCall {
            callee:
                Callee::Builtin(
                    BuiltinFunction::Nodes
                    | BuiltinFunction::Edges
                    | BuiltinFunction::Tail
                    | BuiltinFunction::Reverse,
                ),
            ..
        } => true,
        LogicalExpression::Binary {
            left,
            op: BinaryOp::Add | BinaryOp::Concat,
            right,
        } => can_hold_map(left) || can_hold_map(right),
        // One walk per part: what can be a map can also hold one here.
        _ => match passed_on(expr) {
            parts if parts.is_empty() => can_be_map(expr),
            parts => parts.into_iter().any(can_hold_map),
        },
    }
}

/// The expressions one of which is the value of `expr` as it is: the branches
/// of a `CASE`, the arguments of `coalesce` and the first one of `nullif`.
/// Empty for every other expression.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
fn passed_on(expr: &LogicalExpression) -> Vec<&LogicalExpression> {
    match expr {
        LogicalExpression::Case {
            when_clauses,
            else_clause,
            ..
        } => when_clauses
            .iter()
            .map(|(_, then)| then)
            .chain(else_clause.as_deref())
            .collect(),
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(BuiltinFunction::Coalesce),
            args,
            ..
        } => args.iter().collect(),
        LogicalExpression::FunctionCall {
            callee: Callee::Builtin(BuiltinFunction::Nullif),
            args,
            ..
        } => args.iter().take(1).collect(),
        _ => Vec::new(),
    }
}

/// Whether an expression that [`map_access`] can read from calls an aggregate
/// function (`head(collect(n))`, `collect(n)[0]`, `(collect(n) || [m])[0]`).
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
fn calls_an_aggregate(expr: &LogicalExpression) -> bool {
    match expr {
        LogicalExpression::FunctionCall { callee, args, .. } => {
            matches!(callee, Callee::Aggregate(_)) || args.iter().any(calls_an_aggregate)
        }
        LogicalExpression::IndexAccess { base, index } => {
            calls_an_aggregate(base) || calls_an_aggregate(index)
        }
        LogicalExpression::MapAccess { base, .. } | LogicalExpression::SliceAccess { base, .. } => {
            calls_an_aggregate(base)
        }
        LogicalExpression::Binary { left, right, .. } => {
            calls_an_aggregate(left) || calls_an_aggregate(right)
        }
        LogicalExpression::List(items) => items.iter().any(calls_an_aggregate),
        LogicalExpression::Case { .. } => passed_on(expr).into_iter().any(calls_an_aggregate),
        _ => false,
    }
}

#[cfg(any(
    feature = "gql",
    feature = "cypher",
    feature = "sparql",
    feature = "sql-pgq",
    test
))]
pub(crate) use crate::query::plan::collect_expression_variables;

// ---------------------------------------------------------------------------
// OPTIONAL MATCH predicate classification
// ---------------------------------------------------------------------------

/// Splits a conjunctive predicate (AND-chain) into individual conjuncts.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn split_conjuncts(expr: LogicalExpression) -> Vec<LogicalExpression> {
    let mut result = Vec::new();
    split_conjuncts_recursive(expr, &mut result);
    result
}

#[cfg(any(feature = "gql", feature = "cypher", test))]
fn split_conjuncts_recursive(expr: LogicalExpression, out: &mut Vec<LogicalExpression>) {
    if let LogicalExpression::Binary {
        left,
        op: BinaryOp::And,
        right,
    } = expr
    {
        split_conjuncts_recursive(*left, out);
        split_conjuncts_recursive(*right, out);
    } else {
        out.push(expr);
    }
}

/// Result of classifying WHERE predicates for OPTIONAL MATCH.
///
/// The WHERE of an OPTIONAL MATCH is part of its pattern (ISO GQL,
/// openCypher): it decides which matches count and never removes a row of the
/// clauses before it, so each conjunct goes into the optional side or into
/// the join condition.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) struct ClassifiedPredicates {
    /// Conjuncts that read no variable only the left side binds (the optional
    /// side's own variables, the variables both sides share, or none): a
    /// filter on the right input of the LeftJoin.
    pub right_filters: Vec<LogicalExpression>,
    /// Conjuncts that read a variable only the left side binds, and those
    /// with a subquery whose reads are not known here, or that reads a name of
    /// neither side (a column of a `CALL` without `YIELD`): conditions of the
    /// LeftJoin, which decide the matches of each left row before a row
    /// without one keeps nulls (one with a subquery runs per left row, see
    /// `Planner::plan_left_join`).
    pub cross_filters: Vec<LogicalExpression>,
}

/// Classifies the conjuncts of the WHERE of an OPTIONAL MATCH by the
/// variables they read: `left_vars` are those of the rows the OPTIONAL MATCH
/// goes on from, `right_vars` those of its pattern (see
/// [`ClassifiedPredicates`]).
///
/// A conjunct with a subquery is placed by what its subqueries read too
/// (see [`subquery_reads`]): one that reads no variable only the left side
/// binds is a filter on the optional side, like any other such conjunct
/// (`OPTIONAL MATCH (n)-[:R]->(t) WHERE n.id = 6 OR EXISTS { MATCH
/// (n)-[:R]->(u) }` keeps every `n`, with nulls where none matches), which
/// runs once over the optional side's rows. Any other one (it reads a left
/// variable, or what it reads is not known) is a condition of the join,
/// which the planner runs per left row. No conjunct filters above the join.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn classify_optional_predicates(
    predicate: LogicalExpression,
    left_vars: &HashSet<String>,
    right_vars: &HashSet<String>,
) -> ClassifiedPredicates {
    let conjuncts = split_conjuncts(predicate);
    let mut right_filters = Vec::new();
    let mut cross_filters = Vec::new();

    for conjunct in conjuncts {
        let mut referenced = HashSet::new();
        collect_expression_variables(&conjunct, &mut referenced);

        let has_left_only_var = referenced
            .iter()
            .any(|v| left_vars.contains(v) && !right_vars.contains(v));

        if has_subquery(&conjunct)
            && let Some(read) = subquery_reads(&conjunct)
            && !referenced
                .iter()
                .chain(&read)
                .any(|v| left_vars.contains(v) && !right_vars.contains(v))
            && names_in_subqueries(&conjunct, &unbound_reads)
                .is_some_and(|free| free.is_subset(&(left_vars | right_vars)))
        {
            right_filters.push(conjunct);
        } else if has_subquery(&conjunct) || has_left_only_var {
            // `p.id IN xs`, `forum.id = x`, `x = 3`: the joined row has the
            // left side's value. A subquery that may read it runs on the
            // joined row too, inside the optional match.
            cross_filters.push(conjunct);
        } else {
            // `p.name = 'Gus'`, a condition on a variable both sides share
            // (`f.id = 3`, the optional side's `f` is the same node), or a
            // constant (`3 = 19`): a filter on the optional side's matches
            right_filters.push(conjunct);
        }
    }

    ClassifiedPredicates {
        right_filters,
        cross_filters,
    }
}

#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) use crate::query::plan::has_subquery;
#[cfg(any(feature = "gql", feature = "cypher"))]
use crate::query::{plan::HIDDEN_COLUMN, planner::lpg::subquery::expression_names};

/// Collects all variables produced by a logical operator's subtree.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn collect_operator_variables(op: &LogicalOperator, vars: &mut HashSet<String>) {
    match op {
        LogicalOperator::NodeScan(scan) => {
            vars.insert(scan.variable.clone());
            if let Some(input) = &scan.input {
                collect_operator_variables(input, vars);
            }
        }
        LogicalOperator::EdgeScan(scan) => {
            vars.insert(scan.variable.clone());
        }
        LogicalOperator::Expand(expand) => {
            vars.insert(expand.to_variable.clone());
            if let Some(edge_var) = &expand.edge_variable {
                vars.insert(edge_var.clone());
            }
            collect_operator_variables(&expand.input, vars);
        }
        LogicalOperator::Filter(filter) => {
            collect_operator_variables(&filter.input, vars);
        }
        LogicalOperator::Project(proj) => {
            for p in &proj.projections {
                // A variable passed on as it is (`WITH i`) keeps its name.
                match (&p.alias, &p.expression) {
                    (Some(name), _) | (None, LogicalExpression::Variable(name)) => {
                        vars.insert(name.clone());
                    }
                    (None, _) => {}
                }
            }
            collect_operator_variables(&proj.input, vars);
        }
        // A write passes its input's rows on, with the node or edge it
        // creates or merges (`UNWIND ... AS i CREATE (n) WITH i OPTIONAL
        // MATCH (t {k: i})` reads `i` through the write).
        LogicalOperator::CreateNode(create) => {
            vars.insert(create.variable.clone());
            if let Some(input) = &create.input {
                collect_operator_variables(input, vars);
            }
        }
        LogicalOperator::CreateEdge(create) => {
            if let Some(variable) = &create.variable {
                vars.insert(variable.clone());
            }
            collect_operator_variables(&create.input, vars);
        }
        LogicalOperator::Create(create) => {
            vars.extend(create.variables().map(str::to_string));
            if let Some(input) = &create.input {
                collect_operator_variables(input, vars);
            }
        }
        LogicalOperator::Merge(merge) => {
            vars.insert(merge.variable.clone());
            collect_operator_variables(&merge.input, vars);
        }
        LogicalOperator::MergeRelationship(merge) => {
            vars.insert(merge.variable.clone());
            collect_operator_variables(&merge.input, vars);
        }
        LogicalOperator::Eager(eager) => collect_operator_variables(&eager.input, vars),
        LogicalOperator::SetProperty(set) => collect_operator_variables(&set.input, vars),
        LogicalOperator::AddLabel(add) => collect_operator_variables(&add.input, vars),
        LogicalOperator::RemoveLabel(remove) => collect_operator_variables(&remove.input, vars),
        LogicalOperator::Delete(delete) => collect_operator_variables(&delete.input, vars),
        LogicalOperator::Join(join) => {
            collect_operator_variables(&join.left, vars);
            collect_operator_variables(&join.right, vars);
        }
        LogicalOperator::LeftJoin(lj) => {
            collect_operator_variables(&lj.left, vars);
            collect_operator_variables(&lj.right, vars);
        }
        LogicalOperator::Unwind(unwind) => {
            vars.insert(unwind.variable.clone());
            collect_operator_variables(&unwind.input, vars);
        }
        LogicalOperator::Bind(bind) => {
            vars.insert(bind.variable.clone());
            collect_operator_variables(&bind.input, vars);
        }
        LogicalOperator::Aggregate(agg) => {
            for expr in &agg.group_by {
                collect_expression_variables(expr, vars);
            }
            for agg_expr in &agg.aggregates {
                if let Some(alias) = &agg_expr.alias {
                    vars.insert(alias.clone());
                }
            }
            collect_operator_variables(&agg.input, vars);
        }
        LogicalOperator::Return(ret) => {
            collect_operator_variables(&ret.input, vars);
        }
        LogicalOperator::Limit(limit) => {
            collect_operator_variables(&limit.input, vars);
        }
        LogicalOperator::Skip(skip) => {
            collect_operator_variables(&skip.input, vars);
        }
        LogicalOperator::Sort(sort) => {
            collect_operator_variables(&sort.input, vars);
        }
        LogicalOperator::Distinct(distinct) => {
            collect_operator_variables(&distinct.input, vars);
        }
        _ => {
            // For other operators, do not recurse to avoid false positives.
            // The common cases (NodeScan, Expand, Filter, Join, LeftJoin,
            // Unwind, Project, Aggregate, Return, the writes) are covered
            // above.
        }
    }
}

/// The variables on which a comma-separated part of a MATCH (`part`, the
/// variables it names, starting from the node variable `start`) is joined to
/// the rows of the parts before it, in name order, or none when the part goes
/// on from those rows instead. `clause` holds the variables of the earlier
/// parts of the clause, `input` those of the rows the clause starts from (a
/// MATCH, UNWIND or subquery import before it).
///
/// A part goes on from the rows when it shares no variable with the earlier
/// parts, or when it starts from a variable of the input: its scan reuses the
/// bound start and expands from it, and an expand to a node or edge that is
/// bound already binds a fresh variable checked against it (`close_cycles`).
/// Any other part is matched on its own and joined on every variable it
/// shares with the earlier parts or with the input, so that a part like
/// `(a)<-[:R]-(b)` after `(b:C)` still meets the `a` of the input, unless it
/// reads a value of those rows (see [`comma_part_reads_earlier_rows`]).
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn comma_part_join_variables(
    part: &HashSet<String>,
    start: Option<&str>,
    clause: &HashSet<String>,
    input: &HashSet<String>,
) -> Vec<String> {
    if part.is_disjoint(clause) || start.is_some_and(|start| input.contains(start)) {
        return Vec::new();
    }
    let mut shared: Vec<String> = part
        .iter()
        .filter(|name| clause.contains(*name) || input.contains(*name))
        .cloned()
        .collect();
    shared.sort_unstable();
    shared
}

/// Whether `part`, a comma-separated part of a MATCH translated on its own
/// (as one joined to the parts before it is), reads in its filters (its
/// property maps and inline WHERE clauses) a variable that the earlier parts
/// (`clause`) or the input bind and the part itself (`part_vars`) does not:
/// an unwound value, or a node of another part, as in `UNWIND [3, 19] AS w
/// MATCH (b:City), (b)<-[:VISITED {w: w}]-(a)`. On its own the part has no
/// such value and matches nothing, so it goes on from the rows before it
/// instead, like a part that shares no variable with them. A subquery in a
/// filter reads what it names, and one whose names are not known here may
/// read any of them.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn comma_part_reads_earlier_rows(
    part: &LogicalOperator,
    part_vars: &HashSet<String>,
    clause: &HashSet<String>,
    input: &HashSet<String>,
) -> bool {
    let mut read = HashSet::new();
    let known = collect_filter_reads(part, &mut read);
    !known
        || read.iter().any(|name| {
            !part_vars.contains(name) && (clause.contains(name) || input.contains(name))
        })
}

/// Adds the variables the filters of `op`, and of every operator below it,
/// read: the edge conditions of shortest-path searches included. False when
/// one of them reads more than is known (see [`condition_reads`]).
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn collect_filter_reads(op: &LogicalOperator, read: &mut HashSet<String>) -> bool {
    let known = match op {
        LogicalOperator::Filter(filter) => condition_reads(&filter.predicate, read),
        LogicalOperator::ShortestPath(path) => path
            .conditions()
            .all(|condition| condition_reads(&condition.predicate, read)),
        _ => true,
    };
    known
        && op
            .children()
            .into_iter()
            .all(|child| collect_filter_reads(child, read))
}

/// Adds the variables that `condition`, which stands in a pattern, reads or
/// its subqueries name: the rows before the pattern are visible in them.
/// False when a subquery names more than is known.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn condition_reads(condition: &LogicalExpression, read: &mut HashSet<String>) -> bool {
    collect_expression_variables(condition, read);
    !has_subquery(condition)
        || crate::query::planner::lpg::subquery::expression_names(condition, read)
}

/// The variables the rows of `rows`, a side of the left join of an OPTIONAL
/// MATCH, hold (see [`LogicalOperator::bound_variables`]): a `WITH` holds
/// only what it projects, so a name it dropped that the OPTIONAL MATCH binds
/// again is the optional part's own (LDBC IC5's `WITH forum, collect(friend)
/// AS friends OPTIONAL MATCH (friend)<-...`), a subquery's import holds the
/// variables it imports (`imports` for `WITH *`), and a shortest path holds
/// its ends and its path. The columns of a procedure called without `YIELD`
/// are not among them. Where they are not known here, every variable bound
/// below `rows`.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn row_variables(rows: &LogicalOperator, imports: Option<&HashSet<String>>) -> HashSet<String> {
    crate::query::optimizer::bound_names(rows, imports).unwrap_or_else(|| {
        let mut vars = HashSet::new();
        collect_operator_variables(rows, &mut vars);
        vars
    })
}

/// The left join of an OPTIONAL MATCH: `right` matched for each row of
/// `left`, with nulls where it has no match. A filter in `right` that reads a
/// variable only `left` binds (GQL's `(c WHERE c.age > a.age)`, or a property
/// map that reads an imported value) is a condition of the join: it decides
/// which matches count, so it moves there. `imports` is what a subquery's
/// `WITH *` imports (see [`row_variables`]).
///
/// The caller has checked the depth of `left`, as before each clause that
/// walks the plan below it, and may have put one projection on it since: a
/// second measure per clause would take time that grows with the square of
/// their number.
///
/// # Errors
///
/// Returns the plan depth error when `right` is too deep to walk: one clause
/// may hold thousands of hops or comma-separated patterns.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn optional_join(
    left: LogicalOperator,
    mut right: LogicalOperator,
    imports: Option<&HashSet<String>>,
) -> Result<LogicalOperator> {
    use crate::query::limits::{MAX_PLAN_DEPTH, check_optional_patterns_depth, plan_depth};
    debug_assert!(
        plan_depth(&left, MAX_PLAN_DEPTH + 2, true) <= MAX_PLAN_DEPTH + 1,
        "the rows before an OPTIONAL MATCH are not checked"
    );
    check_optional_patterns_depth(&mut right)?;
    let left_vars = row_variables(&left, imports);
    let right_vars = row_variables(&right, imports);
    let mut moved = Vec::new();
    let right = take_left_reading_filters(right, &left_vars, &right_vars, &mut moved);
    Ok(LogicalOperator::LeftJoin(LeftJoinOp {
        left: Box::new(left),
        right: Box::new(right),
        condition: join_conjuncts(moved),
    }))
}

/// Removes from the filters of `plan` (down its pattern) the conjuncts that
/// read, also in a subquery, a variable `left_vars` has and `right_vars` does
/// not, adding them to `moved`. A pattern may have as many steps as a plan may
/// be deep, so only the patterns of a comma list each take a call.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn take_left_reading_filters(
    mut plan: LogicalOperator,
    left_vars: &HashSet<String>,
    right_vars: &HashSet<String>,
    moved: &mut Vec<LogicalExpression>,
) -> LogicalOperator {
    let first = moved.len();
    let mut above = Vec::new();
    while let Some(input) = pattern_input(&mut plan) {
        let input = std::mem::replace(input, LogicalOperator::Empty);
        above.push(std::mem::replace(&mut plan, input));
    }
    while let Some(mut op) = above.pop() {
        if let LogicalOperator::Filter(filter) = &mut op {
            let predicate = std::mem::replace(
                &mut filter.predicate,
                LogicalExpression::Literal(Value::Null),
            );
            let mut kept = Vec::new();
            for conjunct in split_and(predicate) {
                let mut read = HashSet::new();
                let known = condition_reads(&conjunct, &mut read);
                if !known
                    || read
                        .iter()
                        .any(|name| left_vars.contains(name) && !right_vars.contains(name))
                {
                    moved.push(conjunct);
                } else {
                    kept.push(conjunct);
                }
            }
            let Some(predicate) = join_conjuncts(kept) else {
                continue;
            };
            filter.predicate = predicate;
        }
        if let Some(input) = pattern_input(&mut op) {
            *input = plan;
        }
        match &mut op {
            LogicalOperator::Project(project) => {
                for conjunct in &mut moved[first..] {
                    read_below(conjunct, project);
                }
            }
            // The patterns of a comma list each have their filters.
            LogicalOperator::Join(join) => {
                let right = std::mem::replace(&mut *join.right, LogicalOperator::Empty);
                *join.right = take_left_reading_filters(right, left_vars, right_vars, moved);
            }
            _ => {}
        }
        plan = op;
    }
    plan
}

/// What the pattern whose last step is `op` had before that step: for the join
/// of a comma list, the patterns before the last. `None` where it starts.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn pattern_input(op: &mut LogicalOperator) -> Option<&mut LogicalOperator> {
    match op {
        LogicalOperator::Filter(filter) => Some(&mut filter.input),
        LogicalOperator::Expand(expand) => Some(&mut expand.input),
        LogicalOperator::NodeScan(scan) => scan.input.as_deref_mut(),
        // A shortest path from a node whose property map reads an earlier
        // value (`shortestPath((a {id: x})-[*]->(b))`) searches from every
        // candidate; the condition keeps the paths of the row's own.
        LogicalOperator::ShortestPath(path) => Some(&mut path.input),
        LogicalOperator::Project(project) if project.pass_through_input => Some(&mut project.input),
        LogicalOperator::Join(join) => Some(&mut join.left),
        _ => None,
    }
}

/// Makes `condition`, which stood below `project`, read the same values above
/// it: a name that `project` gives another value, as the list a repeated pattern
/// makes of its element, is read from a column that keeps the one below.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn read_below(condition: &mut LogicalExpression, project: &mut ProjectOp) {
    let mut read = HashSet::new();
    condition_reads(condition, &mut read);
    let bound = project.input.bound_variables(None).unwrap_or_default();
    let mut given: Vec<String> = project
        .projections
        .iter()
        .filter_map(|projection| projection.alias.clone())
        .filter(|name| read.contains(name) && bound.contains(name))
        .collect();
    given.sort_unstable();
    given.dedup();
    for name in given {
        // No statement can spell it
        let kept = format!("_below_\0{name}");
        if !project
            .projections
            .iter()
            .any(|projection| projection.alias.as_ref() == Some(&kept))
        {
            project.projections.push(Projection {
                expression: LogicalExpression::Variable(name.clone()),
                alias: Some(kept.clone()),
            });
        }
        let predicate = Box::new(std::mem::replace(
            condition,
            LogicalExpression::Literal(Value::Null),
        ));
        *condition = LogicalExpression::ListPredicate {
            kind: ListPredicateKind::All,
            variable: name,
            list_expr: Box::new(LogicalExpression::List(vec![LogicalExpression::Variable(
                kept,
            )])),
            predicate,
        };
    }
}

/// The conjuncts of `predicate` (`a AND b AND c` gives three).
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(super) fn split_and(predicate: LogicalExpression) -> Vec<LogicalExpression> {
    match predicate {
        LogicalExpression::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => {
            let mut conjuncts = split_and(*left);
            conjuncts.extend(split_and(*right));
            conjuncts
        }
        other => vec![other],
    }
}

/// The conjunction of `conjuncts`, `None` for none.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn join_conjuncts(conjuncts: Vec<LogicalExpression>) -> Option<LogicalExpression> {
    LogicalExpression::conjunction(conjuncts)
}

/// Builds a LeftJoin with properly classified WHERE predicates.
///
/// Given a WHERE predicate that follows an OPTIONAL MATCH (whose join is
/// `left_join`), this function:
/// 1. Collects the variables the rows of each side hold (`imports` is what a
///    subquery's `WITH *` imports, see [`row_variables`])
/// 2. Classifies the conjuncts (see [`classify_optional_predicates`])
/// 3. Pushes those that read no left-only variable as a Filter on the right
///    input
/// 4. Adds the others (a left-only variable, a subquery whose reads are not
///    known) to `LeftJoinOp.condition`, which decides which pairs of rows
///    are matches (a left row without one keeps nulls); no WHERE conjunct
///    filters above the join
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn build_left_join_with_predicates(
    left_join: LeftJoinOp,
    predicate: Option<LogicalExpression>,
    imports: Option<&HashSet<String>>,
) -> LogicalOperator {
    let LeftJoinOp {
        left,
        right,
        condition,
    } = left_join;
    let (left, right) = (*left, *right);
    let Some(predicate) = predicate else {
        return LogicalOperator::LeftJoin(LeftJoinOp {
            left: Box::new(left),
            right: Box::new(right),
            condition,
        });
    };

    // Collect variables from each side
    let left_vars = row_variables(&left, imports);
    let right_vars = row_variables(&right, imports);

    // Classify
    let classified = classify_optional_predicates(predicate, &left_vars, &right_vars);

    // Build right input with right-only filters pushed down
    let filtered_right = if classified.right_filters.is_empty() {
        right
    } else {
        let right_pred = LogicalExpression::conjunction(classified.right_filters)
            .expect("non-empty right_filters");
        wrap_filter(right, right_pred)
    };

    // The cross-side predicates join the condition the join had: together
    // they decide which pairs of rows are matches.
    let cross_condition = join_conjuncts(
        condition
            .into_iter()
            .chain(classified.cross_filters)
            .collect(),
    );

    LogicalOperator::LeftJoin(LeftJoinOp {
        left: Box::new(left),
        right: Box::new(filtered_right),
        condition: cross_condition,
    })
}

// ---------------------------------------------------------------------------
// Plan node builder helpers
// ---------------------------------------------------------------------------

/// Whether `value` is a literal or a parameter.
#[cfg(any(feature = "gql", feature = "cypher", test))]
fn is_constant(value: &LogicalExpression) -> bool {
    use LogicalExpression::{Literal, Parameter};
    matches!(value, Literal(_) | Parameter(_))
}

/// Adds `SET variable.property = value` on top of `plan`.
///
/// A constant value (a literal or a parameter) joins the [`SetPropertyOp`]
/// at the top when that one sets only constants on the same entity: the
/// values read nothing the earlier assignments write, so setting them
/// together is setting them one after the other, and a list of thousands of
/// assignments (`SET n.p0 = 0, n.p1 = 1, ...`) is one operator, not a chain
/// as long. Any other value gets an operator of its own.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn push_set_property(
    plan: LogicalOperator,
    variable: &str,
    property: String,
    value: LogicalExpression,
) -> LogicalOperator {
    match plan {
        LogicalOperator::SetProperty(mut set)
            if is_constant(&value)
                && set.variable == variable
                && !set.replace
                && set
                    .properties
                    .iter()
                    .all(|(name, value)| name != STAR && is_constant(value)) =>
        {
            set.properties.push((property, value));
            LogicalOperator::SetProperty(set)
        }
        plan => LogicalOperator::SetProperty(SetPropertyOp {
            variable: variable.to_string(),
            properties: vec![(property, value)],
            replace: false,
            input: Box::new(plan),
        }),
    }
}

/// Adds one `CREATE`, `INSERT`, `SET`, `REMOVE` or `DELETE` clause to `input`:
/// `translate` puts its operators on the plan it is given.
///
/// A clause starts when the write clauses before it are done for every row
/// (#808; ISO/IEC 39075:2024 13.1 and openCypher). The rows go through both
/// one at a time where neither clause can tell; otherwise an
/// [`Eager`](LogicalOperator::Eager) between them reads the rows whole. Only
/// the translator can place it: between two operators of one clause it would
/// change what `SET a.x = 1, a.y = a.x` gives.
///
/// Its subqueries and text scores run before it (see [`values_before_the_clause`]). `row` holds
/// the variables of the row a `CALL` body runs for.
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) fn add_write_clause(
    input: LogicalOperator,
    names: &GeneratedNames,
    row: &RefCell<Option<HashSet<String>>>,
    translate: impl FnOnce(LogicalOperator) -> Result<LogicalOperator>,
) -> Result<LogicalOperator> {
    use crate::query::planner::lpg::after_write::{Touched, writes_pending};

    let translate = |input| {
        let plan = translate(input)?;
        Ok(values_before_the_clause(plan, names, row.borrow().as_ref()))
    };
    if !writes_pending(&input) {
        return translate(input);
    }
    let mut plan = translate(LogicalOperator::Eager(EagerOp {
        input: Box::new(input),
    }))?;
    // The clause's own operators, top first, down to the step.
    let mut clause = Vec::new();
    let mut op = &plan;
    let before = loop {
        if let LogicalOperator::Eager(eager) = op {
            break &*eager.input;
        }
        clause.push(op);
        match op.children().as_slice() {
            &[input] => op = input,
            _ => return Ok(plan),
        }
    };
    let own = clause.len();
    if own > 0 && Touched::of_clause(clause).meets_pending(before) {
        return Ok(plan);
    }
    // Neither can tell: the step goes.
    let mut last = &mut plan;
    for _ in 1..own {
        let Some(input) = write_input_mut(last) else {
            return Err(Error::Internal(
                "a write clause with an operator that has no input".to_string(),
            ));
        };
        last = input;
    }
    let step = if own == 0 {
        Some(&mut *last)
    } else {
        write_input_mut(last)
    };
    let Some(LogicalOperator::Eager(eager)) = step else {
        return Err(Error::Internal(
            "a write clause that does not end at its input".to_string(),
        ));
    };
    let input = std::mem::replace(&mut *eager.input, LogicalOperator::Empty);
    if own == 0 {
        return Ok(input);
    }
    join_input(last, input);
    Ok(plan)
}

/// Whether no part of `expression` can be a column of its own: it gives a name to its parts,
/// takes the properties of an element, or weighs the text of the property it names.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn moves_whole(expression: &LogicalExpression) -> bool {
    use LogicalExpression::{
        ListComprehension, ListPredicate, MapProjection, PatternComprehension, Reduce,
    };
    expression.called().is_some_and(|function| {
        function.group() == grafeo_core::execution::operators::FunctionGroup::Text
    }) || matches!(
        expression,
        ListComprehension { .. }
            | ListPredicate { .. }
            | MapProjection { .. }
            | PatternComprehension { .. }
            | Reduce { .. }
    )
}

/// The clause `plan` with the subqueries of its values in columns below it, where it writes what
/// they may read: a `CREATE` or `INSERT` of an edge, a `SET` that adds a label too. Each value is
/// then what the graph gives before the clause, for every row (ISO/IEC 39075:2024 13.2, 13.3). A
/// value to create moves whole, with a comprehension around the subquery, unless it reads what the
/// clause creates; then the subqueries that do not are moved. In a `SET` an item may read what the
/// one before it wrote, so there a subquery moves only when labels are all it checks. Where a value
/// of it keeps one, in a comprehension, the labels it names are added last, once every row has its
/// values; the others stay, since a property may need them (a closed graph type). A count along
/// one edge from a node of the row, of a type the clause does not make, needs no column.
///
/// A `SET` runs row by row, so a value reads what the rows before wrote through a variable the
/// clause writes (`SET a.k = a.k + b.k` adds up). What it reads through other variables goes in
/// columns below the clause too (see [`Touched::reads_before`]).
///
/// A `text_score` weighs its text against all of an index. Where the clause changes one of those,
/// each score goes in a column right below the item that writes its value: every row is scored
/// before the item writes, after the items before it. The planner reads the rows whole for such a
/// column. Only the score moves, with a comprehension around it: the rest of the value still reads
/// what the rows before wrote.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn values_before_the_clause(
    mut plan: LogicalOperator,
    names: &GeneratedNames,
    row: Option<&HashSet<String>>,
) -> LogicalOperator {
    use crate::query::planner::lpg::after_write::{Touched, scores_a_text};

    fn checks_only_labels(plan: &LogicalOperator) -> bool {
        plan.expressions()
            .into_iter()
            .all(|check| label_checked(check).is_some())
            && plan.children().into_iter().all(checks_only_labels)
    }
    // The clause's own operators, top first, taken off its input.
    let mut items = Vec::new();
    while let LogicalOperator::Create(CreateOp { input: Some(_), .. })
    | LogicalOperator::SetProperty(_)
    | LogicalOperator::AddLabel(_) = plan
        && let Some(input) = write_input_mut(&mut plan)
    {
        let input = std::mem::replace(input, LogicalOperator::Empty);
        items.push(std::mem::replace(&mut plan, input));
    }
    let mut values = items.iter().flat_map(LogicalOperator::expressions);
    let clause = if !values.all(is_constant) {
        items.clone()
    } else {
        vec![]
    };
    let creates = matches!(clause.first(), Some(LogicalOperator::Create(_)));
    let bound = std::cell::LazyCell::new(|| plan.bound_variables(row).unwrap_or_default());
    let mut made: HashSet<String> = HashSet::new();
    let mut types = Vec::new();
    for op in &clause {
        let LogicalOperator::Create(create) = op else {
            continue;
        };
        let own = create.variables().filter(|name| !bound.contains(*name));
        made.extend(own.map(ToString::to_string));
        types.extend(create.elements.iter().filter_map(|element| match element {
            CreateElement::Edge { edge_type, .. } => Some(edge_type.to_lowercase()),
            CreateElement::Node { .. } => None,
        }));
    }
    let mut columns = SubqueryKeys::new(names);
    let touched = Touched::of_clause(&clause);
    if !creates {
        let before = |part: &LogicalExpression| touched.reads_before(part, &plan, row);
        for op in &mut items {
            if let LogicalOperator::SetProperty(set) = op {
                for (_, value) in set.properties.iter_mut().filter(|(name, _)| name == STAR) {
                    // A column of the element alone would be read when the item writes.
                    let of = |function| LogicalExpression::builtin(function, vec![value.clone()]);
                    let copy = of(BuiltinFunction::Properties);
                    if !matches!(value, LogicalExpression::Map(_)) && before(&copy) {
                        // What is no element is refused when the item writes; a deleted one has
                        // no properties.
                        let no_element = is_null(of(BuiltinFunction::Id));
                        let copy = LogicalExpression::Case {
                            operand: None,
                            when_clauses: vec![(no_element, value.clone())],
                            else_clause: Some(Box::new(copy)),
                        };
                        *value = columns.column(copy, String::new());
                    }
                }
            }
            operator_expressions_mut(op, &mut |value| columns.take_parts(value, false, &before));
        }
    }
    let apart = |names: HashSet<String>| names.is_disjoint(&made);
    let reads = |plan: &LogicalOperator| {
        (creates || checks_only_labels(plan)).then(|| subplan_variables(plan))?
    };
    let unchanged = |plan: &LogicalOperator| {
        matches!(plan, LogicalOperator::Expand(edge)
            if matches!(&*edge.input, LogicalOperator::NodeScan(from)
                if from.label.is_none() && from.input.is_none())
                && !edge.is_variable_length()
                && plan.bound_variables(None)?.intersection(&bound).eq([&edge.from_variable])
                && (types.is_empty() || !edge.edge_types.is_empty())
                && !edge.edge_types.iter().any(|name| types.contains(&name.to_lowercase())))
        .then(HashSet::new)
    };
    // The plans of the values that keep a subquery, as text. Each label such a subquery checks is a
    // literal of its own, so it stands there in quotes; a chance match moves a label for nothing.
    let mut kept = Vec::new();
    let mut take = |value: &mut LogicalExpression| {
        if !has_subquery(value) || names_in_subqueries(value, &unchanged).is_some() {
            return;
        }
        let mut read = HashSet::new();
        collect_expression_variables(value, &mut read);
        let whole = creates && apart(read);
        if whole && names_in_subqueries(value, &reads).is_some_and(apart) {
            *value = columns.column(value.clone(), String::new());
        } else {
            let _ = visit_subqueries(value, &mut |subquery| {
                if names_in_subqueries(subquery, &reads).is_some_and(apart) {
                    *subquery = columns.column(subquery.clone(), String::new());
                }
                Ok(())
            });
            if !creates && has_subquery(value) {
                kept.push(format!("{value:?}"));
            }
        }
    };
    let adds_a_label = |op: &LogicalOperator| matches!(op, LogicalOperator::AddLabel(_));
    if !types.is_empty() || clause.iter().any(adds_a_label) {
        for op in &mut items {
            operator_expressions_mut(op, &mut take);
        }
    }
    let plan = columns.below(plan);
    let named = |label: &String| {
        let quoted = format!("{label:?}");
        kept.iter().any(|value| value.contains(&quoted))
    };
    let (labels, items): (Vec<_>, Vec<_>) = items.into_iter().partition(
        |op| matches!(op, LogicalOperator::AddLabel(add) if add.labels.iter().any(named)),
    );
    let moves = |part: &LogicalExpression| {
        let mut read = HashSet::new();
        collect_expression_variables(part, &mut read);
        moves_whole(part)
            && scores_a_text(part, &|name| touched.changes_texts_of(name))
            && (made.is_empty() || read.is_disjoint(&made) && !has_subquery(part))
    };
    let plan = items.into_iter().rfold(plan, |input, mut op| {
        let mut columns = SubqueryKeys::new(names);
        operator_expressions_mut(&mut op, &mut |value| {
            columns.take_parts(value, false, &moves);
        });
        if let Some(place) = write_input_mut(&mut op) {
            *place = columns.below(input);
        }
        op
    });
    if labels.is_empty() {
        return plan;
    }
    let values = LogicalOperator::Eager(EagerOp {
        input: Box::new(plan),
    });
    labels.into_iter().rfold(values, |below, mut label| {
        join_input(&mut label, below);
        label
    })
}

/// The input of an operator of a write clause.
#[cfg(any(feature = "gql", feature = "cypher"))]
fn write_input_mut(op: &mut LogicalOperator) -> Option<&mut LogicalOperator> {
    match op {
        LogicalOperator::Create(op) => op.input.as_deref_mut(),
        LogicalOperator::SetProperty(op) => Some(&mut op.input),
        LogicalOperator::AddLabel(op) => Some(&mut op.input),
        LogicalOperator::RemoveLabel(op) => Some(&mut op.input),
        LogicalOperator::Delete(op) => Some(&mut op.input),
        LogicalOperator::Project(op) => Some(&mut op.input),
        _ => None,
    }
}

/// Gives `op`, the first operator of a write clause, its `input`. Constants
/// it sets join the ones the clause before set last, as within one clause
/// ([`push_set_property`]).
#[cfg(any(feature = "gql", feature = "cypher"))]
fn join_input(op: &mut LogicalOperator, input: LogicalOperator) {
    if let LogicalOperator::SetProperty(set) = op
        && !set.replace
        && set.properties.iter().all(|(name, _)| name != STAR)
    {
        let variable = std::mem::take(&mut set.variable);
        *op = std::mem::take(&mut set.properties)
            .into_iter()
            .fold(input, |plan, (property, value)| {
                push_set_property(plan, &variable, property, value)
            });
    } else if let Some(place) = write_input_mut(op) {
        *place = input;
    }
}

/// Wraps an operator with a filter predicate.
pub(crate) fn wrap_filter(input: LogicalOperator, predicate: LogicalExpression) -> LogicalOperator {
    LogicalOperator::Filter(FilterOp {
        predicate,
        input: Box::new(input),
        pushdown_hint: None,
    })
}

/// Wraps an operator with ORDER BY.
pub(crate) fn wrap_sort(input: LogicalOperator, keys: Vec<SortKey>) -> LogicalOperator {
    LogicalOperator::Sort(SortOp {
        keys,
        input: Box::new(input),
        passes_on: false,
    })
}

/// The column of a projected item and what an ORDER BY key that repeats the item's expression has
/// (the aggregate's own name for an aggregate).
#[cfg(any(feature = "gql", feature = "cypher"))]
pub(crate) struct ProjectedColumn {
    /// What tells its expression from another one.
    pub(crate) identity: String,
    pub(crate) name: String,
    /// Whether the item has an alias, which names its column.
    pub(crate) aliased: bool,
}

/// Wraps an operator with SKIP.
pub(crate) fn wrap_skip(input: LogicalOperator, count: impl Into<CountExpr>) -> LogicalOperator {
    LogicalOperator::Skip(SkipOp {
        count: count.into(),
        input: Box::new(input),
    })
}

/// Wraps an operator with LIMIT.
pub(crate) fn wrap_limit(input: LogicalOperator, count: impl Into<CountExpr>) -> LogicalOperator {
    LogicalOperator::Limit(LimitOp {
        count: count.into(),
        input: Box::new(input),
    })
}

/// Output columns of a query branch, looking through ORDER BY, SKIP, LIMIT and
/// DISTINCT down to its `RETURN`. Each entry is the explicit column name (an
/// alias or a bare variable), or `None` for an unaliased expression, whose name
/// is implementation-defined. Returns `None` when the branch does not end in a
/// `RETURN` or uses `RETURN *` (columns unknown before planning).
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn branch_output_columns(op: &LogicalOperator) -> Option<Vec<Option<String>>> {
    match op {
        LogicalOperator::Return(ret) => {
            if ret.is_star() {
                return None;
            }
            Some(
                ret.items
                    .iter()
                    .map(|item| match (&item.alias, &item.expression) {
                        (Some(alias), _) => Some(alias.clone()),
                        (None, LogicalExpression::Variable(name)) => Some(name.clone()),
                        (None, _) => None,
                    })
                    .collect(),
            )
        }
        // A RETURN made only of aggregates and grouping keys plans to a bare
        // Aggregate: grouping keys first, then aggregates.
        LogicalOperator::Aggregate(agg) => Some(
            agg.group_by
                .iter()
                .map(|key| match key {
                    LogicalExpression::Variable(name) => Some(name.clone()),
                    _ => None,
                })
                .chain(agg.aggregates.iter().map(|a| a.alias.clone()))
                .collect(),
        ),
        // A nested UNION (`a UNION b UNION c` parses left-deep) was checked when
        // it was built; it outputs its branches' shared columns.
        LogicalOperator::Union(union) => {
            let mut merged: Option<Vec<Option<String>>> = None;
            for columns in union.inputs.iter().filter_map(branch_output_columns) {
                match &mut merged {
                    None => merged = Some(columns),
                    Some(known) => {
                        for (slot, name) in known.iter_mut().zip(columns) {
                            if slot.is_none() {
                                *slot = name;
                            }
                        }
                    }
                }
            }
            merged
        }
        // A nested EXCEPT, INTERSECT or OTHERWISE was checked when it was
        // built; it outputs its branches' columns.
        LogicalOperator::Except(op) => {
            branch_output_columns(&op.left).or_else(|| branch_output_columns(&op.right))
        }
        LogicalOperator::Intersect(op) => {
            branch_output_columns(&op.left).or_else(|| branch_output_columns(&op.right))
        }
        LogicalOperator::Otherwise(op) => {
            branch_output_columns(&op.left).or_else(|| branch_output_columns(&op.right))
        }
        LogicalOperator::Sort(sort) => branch_output_columns(&sort.input),
        LogicalOperator::Limit(limit) => branch_output_columns(&limit.input),
        LogicalOperator::Skip(skip) => branch_output_columns(&skip.input),
        LogicalOperator::Distinct(distinct) => branch_output_columns(&distinct.input),
        LogicalOperator::Filter(filter) => branch_output_columns(&filter.input),
        // A procedure call a CALL body's `RETURN *` passes on: its YIELD
        // columns, by alias or name. Without YIELD its columns are the
        // procedure's, known only when it is planned.
        LogicalOperator::CallProcedure(call) => call.yield_items.as_ref().map(|items| {
            items
                .iter()
                .map(|item| {
                    Some(
                        item.alias
                            .clone()
                            .unwrap_or_else(|| item.field_name.clone()),
                    )
                })
                .collect()
        }),
        _ => None,
    }
}

/// Checks that the branches of a user-written set operation (`UNION`,
/// `EXCEPT`, `INTERSECT`, `OTHERWISE`, named by `operation`) are compatible, as
/// GQL (ISO/IEC 39075 14.2) and Cypher require: every branch returns the same
/// number of columns, and where both branches name a column explicitly (alias
/// or bare variable) the names match position by position.
///
/// Branches whose columns cannot be determined here (for example `RETURN *`)
/// are not checked.
///
/// # Errors
///
/// Returns a semantic error naming both column lists on the first mismatch.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn check_branch_columns(operation: &str, branches: &[LogicalOperator]) -> Result<()> {
    let mut expected: Option<Vec<Option<String>>> = None;
    for branch in branches {
        let Some(columns) = branch_output_columns(branch) else {
            continue;
        };
        let Some(first) = &expected else {
            expected = Some(columns);
            continue;
        };
        let names_conflict = first
            .iter()
            .zip(&columns)
            .any(|(a, b)| matches!((a, b), (Some(a), Some(b)) if a != b));
        if first.len() != columns.len() || names_conflict {
            return Err(branch_columns_differ(operation, first, &columns));
        }
    }
    Ok(())
}

/// The error for two branches of a set operation whose columns differ.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sql-pgq", test))]
pub(crate) fn branch_columns_differ(
    operation: &str,
    first: &[Option<String>],
    other: &[Option<String>],
) -> Error {
    let render = |columns: &[Option<String>]| -> String {
        columns
            .iter()
            .map(|c| c.as_deref().unwrap_or("<expression>"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    Error::from(QueryError::new(
        QueryErrorKind::Semantic,
        format!(
            "All {operation} branches must return the same columns in the same order: \
             [{}] vs [{}]",
            render(first),
            render(other)
        ),
    ))
}

/// Wraps an operator with DISTINCT.
#[cfg(any(feature = "gql", feature = "cypher", feature = "sparql", test))]
pub(crate) fn wrap_distinct(input: LogicalOperator) -> LogicalOperator {
    LogicalOperator::Distinct(DistinctOp {
        input: Box::new(input),
        columns: DistinctColumns::All,
    })
}

/// Joins a list of expressions with AND. Returns `None` for an empty list.
#[cfg(any(feature = "gql", feature = "cypher", test))]
pub(crate) fn join_and_conjuncts(parts: Vec<LogicalExpression>) -> Option<LogicalExpression> {
    LogicalExpression::conjunction(parts)
}

/// Wraps an operator with RETURN.
#[cfg(any(
    feature = "gql",
    feature = "cypher",
    feature = "gremlin",
    feature = "graphql",
    feature = "sql-pgq",
    test
))]
pub(crate) fn wrap_return(
    input: LogicalOperator,
    items: Vec<ReturnItem>,
    distinct: bool,
) -> LogicalOperator {
    LogicalOperator::Return(ReturnOp {
        items,
        distinct,
        input: Box::new(input),
    })
}

/// Ends a statement that has no result: one without a `RETURN` (openCypher,
/// ISO GQL), with GQL's `FINISH`, or that ends with Gremlin's `drop()`, and a
/// GraphQL operation whose directives leave no column. A
/// `RETURN` of no items, which the planner runs to the end of its input for
/// the writes and which returns no rows and no columns.
#[cfg(any(
    feature = "gql",
    feature = "cypher",
    feature = "gremlin",
    feature = "graphql",
    test
))]
pub(crate) fn no_result(input: LogicalOperator) -> LogicalOperator {
    wrap_return(input, Vec::new(), false)
}

/// The `hasLabel` predicate of a label expression on `variable`: `A|B` any
/// of them, `A&B` all, `!A` not, `%` any label (ISO/IEC 39075:2024 16.8, and
/// the label expressions of SQL/PGQ, which reads GQL's element patterns).
#[cfg(any(feature = "gql", feature = "sql-pgq"))]
pub(crate) fn label_expression_predicate(
    variable: &str,
    expr: &grafeo_adapters::query::gql::ast::LabelExpression,
) -> LogicalExpression {
    use grafeo_adapters::query::gql::ast::LabelExpression;
    match expr {
        LabelExpression::Label(name) => LogicalExpression::builtin(
            crate::query::plan::BuiltinFunction::HasLabel,
            vec![
                LogicalExpression::Variable(variable.to_string()),
                LogicalExpression::Literal(grafeo_common::types::Value::from(name.as_str())),
            ],
        ),
        LabelExpression::Conjunction(operands) => LogicalExpression::conjunction(
            operands
                .iter()
                .map(|operand| label_expression_predicate(variable, operand)),
        )
        .expect("conjunction has at least one operand"),
        LabelExpression::Disjunction(operands) => LogicalExpression::disjunction(
            operands
                .iter()
                .map(|operand| label_expression_predicate(variable, operand)),
        )
        .expect("disjunction has at least one operand"),
        LabelExpression::Parenthesized(inner) => label_expression_predicate(variable, inner),
        LabelExpression::Negation(inner) => LogicalExpression::Unary {
            op: crate::query::plan::UnaryOp::Not,
            operand: Box::new(label_expression_predicate(variable, inner)),
        },
        // Any label: true for an element with at least one, so an unlabeled
        // node does not match `(n:%)`.
        LabelExpression::Wildcard => LogicalExpression::Binary {
            left: Box::new(LogicalExpression::builtin(
                crate::query::plan::BuiltinFunction::Size,
                vec![LogicalExpression::builtin(
                    crate::query::plan::BuiltinFunction::Labels,
                    vec![LogicalExpression::Variable(variable.to_string())],
                )],
            )),
            op: crate::query::plan::BinaryOp::Gt,
            right: Box::new(LogicalExpression::Literal(
                grafeo_common::types::Value::Int64(0),
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use grafeo_common::types::Value;

    // --- edges_to_compare and GeneratedNames ---

    #[cfg(any(feature = "gql", feature = "cypher"))]
    fn edge(variable: &str, group: bool, types: &[&str]) -> EdgeOccurrence {
        EdgeOccurrence {
            variable: variable.to_string(),
            group,
            types: types
                .iter()
                .map(|edge_type| (*edge_type).to_string())
                .collect(),
            may_be_null: false,
        }
    }

    /// Edge patterns of types that share none never bind one edge, while an
    /// untyped one may bind the edge of any: it ties patterns of different
    /// types into one check.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    #[test]
    fn edge_patterns_are_compared_when_they_may_bind_one_edge() {
        let knows = edge("a", false, &["KNOWS"]);
        let likes = edge("b", false, &["LIKES"]);
        let any = edge("c", false, &[]);
        let either = edge("d", false, &["LIKES", "KNOWS"]);
        assert_eq!(
            edges_to_compare(&[knows.clone(), likes.clone()], true),
            Vec::<Vec<usize>>::new()
        );
        assert_eq!(
            edges_to_compare(&[knows.clone(), either], true),
            [vec![0, 1]]
        );
        assert_eq!(
            edges_to_compare(&[knows.clone(), likes.clone(), any], true),
            [vec![0, 1, 2]],
            "the untyped pattern may share an edge with both"
        );
        assert_eq!(
            edges_to_compare(&[knows.clone(), likes, knows.clone(), knows.clone()], true),
            [vec![0, 2, 3]]
        );
        let lower = edge("d", false, &["likes", "knows"]);
        assert_eq!(
            edges_to_compare(&[knows, lower], true),
            [vec![0, 1]],
            "types match in any letter case"
        );
    }

    /// A group variable on its own is checked only where its expand may
    /// repeat an edge.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    #[test]
    fn a_lone_group_is_checked_only_on_request() {
        let group = edge("g", true, &["KNOWS"]);
        let single = edge("s", false, &["LIKES"]);
        assert_eq!(
            edges_to_compare(&[group.clone(), single.clone()], true),
            [vec![0]]
        );
        assert_eq!(
            edges_to_compare(&[group, single], false),
            Vec::<Vec<usize>>::new()
        );
    }

    /// Single edges are compared pairwise, a questioned one (which may be
    /// null) passing the row when it is null; a group variable among them
    /// keeps the list of ids.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    #[test]
    fn single_edges_are_compared_pairwise() {
        let id = |variable: &str| LogicalExpression::Id(variable.to_string());
        let differ = |left: &str, right: &str| LogicalExpression::Binary {
            left: Box::new(id(left)),
            op: BinaryOp::Ne,
            right: Box::new(id(right)),
        };
        let (a, b) = (edge("a", false, &["KNOWS"]), edge("b", false, &[]));
        let text = |expression: Option<LogicalExpression>| format!("{expression:?}");
        assert_eq!(
            text(different_edges(&[a.clone(), b.clone()], &[vec![0, 1]])),
            text(Some(differ("a", "b")))
        );
        let questioned = EdgeOccurrence {
            may_be_null: true,
            ..b.clone()
        };
        assert_eq!(
            text(different_edges(&[a.clone(), questioned], &[vec![0, 1]])),
            text(Some(LogicalExpression::Binary {
                left: Box::new(differ("a", "b")),
                op: BinaryOp::Or,
                right: Box::new(is_null(id("b"))),
            }))
        );
        // Up to eight single edges, 28 comparisons; a ninth makes it a list.
        let chain = |size: usize| -> Vec<EdgeOccurrence> {
            (0..size)
                .map(|i| edge(&format!("e{i}"), false, &["KNOWS"]))
                .collect()
        };
        let pairwise = text(different_edges(
            &chain(PAIRWISE_EDGES),
            &[(0..PAIRWISE_EDGES).collect()],
        ));
        assert_eq!(pairwise.matches("op: Ne").count(), 28, "{pairwise}");
        assert!(!pairwise.contains("AllDifferent"), "{pairwise}");
        let listed = text(different_edges(
            &chain(PAIRWISE_EDGES + 1),
            &[(0..=PAIRWISE_EDGES).collect()],
        ));
        assert!(
            listed.contains("AllDifferent") && !listed.contains("op: Ne"),
            "{listed}"
        );
        let group = edge("g", true, &["KNOWS"]);
        assert!(matches!(
            different_edges(&[a, group], &[vec![0, 1]]),
            Some(LogicalExpression::FunctionCall {
                callee: Callee::Builtin(BuiltinFunction::AllDifferent),
                ..
            })
        ));
    }

    /// The names of a statement count from 0 and skip the words it spells.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    #[test]
    fn generated_names_skip_the_words_of_the_statement() {
        let names = GeneratedNames::new("MATCH (_anon_0)-->(`_anon_2`) RETURN '_anon_3'");
        let made: Vec<String> = (0..3).map(|_| names.next("_anon_")).collect();
        assert_eq!(made, ["_anon_1", "_anon_4", "_anon_5"]);
        assert_eq!(names.next("_path_"), "_path_6");

        let escaped = GeneratedNames::new(r#"LET "\u005fanon_0" = 5 MATCH ()"#);
        assert_eq!(escaped.next("_anon_"), "_anon_1");
    }

    /// A subquery written twice is one expression, whatever the names made up
    /// for it; another one is not, though its text is the same.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    #[test]
    fn an_identity_tells_subqueries_apart() {
        use crate::query::plan::NodeScanOp;

        let names = GeneratedNames::new("MATCH (n:_l_1:_l_2) RETURN `_v_7`, `_v_8`");
        let count = |variable: &str, label: &str| {
            LogicalExpression::CountSubquery(Box::new(LogicalOperator::NodeScan(NodeScanOp {
                variable: variable.into(),
                label: Some(label.into()),
                input: None,
            })))
        };
        let identity = |variable: &str, label: &str| names.identity(&count(variable, label));
        assert_eq!(identity("_anon_3", "A"), identity("_anon_12", "A"));
        assert_ne!(identity("_anon_3", "A"), identity("_anon_3", "B"));
        assert_ne!(identity("_anon_3", "A"), identity("_rep_3", "A"));
        // Words of the statement stay as they are.
        assert_ne!(identity("_anon_3", "_l_1"), identity("_anon_3", "_l_2"));
        assert_ne!(identity("_v_7", "A"), identity("_v_8", "A"));
        assert_ne!(identity("x_7", "A"), identity("x_8", "A"));
        // Two made-up names keep apart.
        let both = |left: &str, right: &str| {
            names.identity(&LogicalExpression::List(vec![
                count(left, "A"),
                count(right, "A"),
            ]))
        };
        assert_eq!(both("_anon_1", "_anon_2"), both("_anon_5", "_anon_4"));
        assert_ne!(both("_anon_1", "_anon_2"), both("_anon_5", "_anon_5"));
        assert_eq!(both("_agg_0", "_anon_0"), both("_agg_0", "_anon_3"));
        // Without a subquery the text is enough.
        let variable = LogicalExpression::Variable("n".into());
        assert_eq!(names.identity(&variable), "n");
    }

    /// A `*` stands for the names the statement writes, of any number of
    /// words, and never for a column the engine adds, whatever is written.
    #[cfg(any(feature = "gql", feature = "cypher"))]
    #[test]
    fn a_star_stands_for_the_names_of_the_statement() {
        let names = GeneratedNames::new("MATCH (_x)-->(`_a b`) RETURN * // _path_nodes_x _y");
        for name in ["x", "_x", "_a b", "_x.k", "_y"] {
            assert!(names.is_in_star(name), "{name}");
        }
        for name in ["_z", "_anon_0", "_xy", "_path_nodes_x"] {
            assert!(!names.is_in_star(name), "{name}");
        }
        assert!(names.spelled("_path_nodes_x"));
    }

    // --- capitalize_first ---

    #[test]
    fn capitalize_first_empty() {
        assert_eq!(capitalize_first(""), "");
    }

    #[test]
    fn capitalize_first_single_char() {
        assert_eq!(capitalize_first("a"), "A");
    }

    #[test]
    fn capitalize_first_already_upper() {
        assert_eq!(capitalize_first("Hello"), "Hello");
    }

    #[test]
    fn capitalize_first_lower() {
        assert_eq!(capitalize_first("person"), "Person");
    }

    // --- VarGen ---

    #[test]
    fn var_gen_starts_at_zero() {
        let vg = VarGen::new();
        assert_eq!(vg.current(), 0);
    }

    #[test]
    fn var_gen_increments() {
        let vg = VarGen::new();
        assert_eq!(vg.next(), "_v0");
        assert_eq!(vg.next(), "_v1");
        assert_eq!(vg.current(), 2);
    }

    // --- is_aggregate_function ---

    #[test]
    fn aggregate_functions_recognized() {
        for name in [
            "count",
            "COUNT",
            "sum",
            "avg",
            "min",
            "max",
            "collect",
            "stdev",
            "stddev",
            "stdevp",
            "stddevp",
            "stddev_samp",
            "STDDEV_POP",
            "variance",
            "VARIANCE",
            "var_samp",
            "VAR_POP",
            "percentile_disc",
            "percentiledisc",
            "percentile_cont",
            "percentilecont",
        ] {
            assert!(is_aggregate_function(name), "{name} should be aggregate");
        }
    }

    #[test]
    fn non_aggregate_functions_rejected() {
        for name in ["toString", "toUpper", "size", "rand", "abs", "coalesce", ""] {
            assert!(
                !is_aggregate_function(name),
                "{name} should not be aggregate"
            );
        }
    }

    // --- to_aggregate_function ---

    #[test]
    fn to_aggregate_all_variants() {
        assert!(matches!(
            AggregateFunction::from_name("count"),
            Some(AggregateFunction::Count)
        ));
        assert!(matches!(
            AggregateFunction::from_name("SUM"),
            Some(AggregateFunction::Sum)
        ));
        assert!(matches!(
            AggregateFunction::from_name("Avg"),
            Some(AggregateFunction::Avg)
        ));
        assert!(matches!(
            AggregateFunction::from_name("MIN"),
            Some(AggregateFunction::Min)
        ));
        assert!(matches!(
            AggregateFunction::from_name("max"),
            Some(AggregateFunction::Max)
        ));
        assert!(matches!(
            AggregateFunction::from_name("collect"),
            Some(AggregateFunction::Collect)
        ));
        assert!(matches!(
            AggregateFunction::from_name("stdev"),
            Some(AggregateFunction::StdDev)
        ));
        assert!(matches!(
            AggregateFunction::from_name("stddev"),
            Some(AggregateFunction::StdDev)
        ));
        assert!(matches!(
            AggregateFunction::from_name("stdevp"),
            Some(AggregateFunction::StdDevPop)
        ));
        assert!(matches!(
            AggregateFunction::from_name("stddevp"),
            Some(AggregateFunction::StdDevPop)
        ));
        assert!(matches!(
            AggregateFunction::from_name("stddev_samp"),
            Some(AggregateFunction::StdDev)
        ));
        assert!(matches!(
            AggregateFunction::from_name("STDDEV_POP"),
            Some(AggregateFunction::StdDevPop)
        ));
        assert!(matches!(
            AggregateFunction::from_name("variance"),
            Some(AggregateFunction::Variance)
        ));
        assert!(matches!(
            AggregateFunction::from_name("VAR_SAMP"),
            Some(AggregateFunction::Variance)
        ));
        assert!(matches!(
            AggregateFunction::from_name("VAR_POP"),
            Some(AggregateFunction::VariancePop)
        ));
        assert!(matches!(
            AggregateFunction::from_name("percentile_disc"),
            Some(AggregateFunction::PercentileDisc)
        ));
        assert!(matches!(
            AggregateFunction::from_name("percentiledisc"),
            Some(AggregateFunction::PercentileDisc)
        ));
        assert!(matches!(
            AggregateFunction::from_name("percentile_cont"),
            Some(AggregateFunction::PercentileCont)
        ));
        assert!(matches!(
            AggregateFunction::from_name("percentilecont"),
            Some(AggregateFunction::PercentileCont)
        ));
    }

    #[test]
    fn to_aggregate_unknown_returns_none() {
        assert!(AggregateFunction::from_name("unknown").is_none());
        assert!(AggregateFunction::from_name("").is_none());
        assert!(AggregateFunction::from_name("size").is_none());
    }

    // --- is_aggregate_function: bivariate / concat / sample ---

    #[test]
    fn aggregate_functions_bivariate_recognized() {
        for name in [
            "group_concat",
            "GROUPCONCAT",
            "listagg",
            "LISTAGG",
            "sample",
            "SAMPLE",
            "covar_samp",
            "COVAR_SAMP",
            "covar_pop",
            "COVAR_POP",
            "corr",
            "CORR",
            "regr_slope",
            "REGR_SLOPE",
            "regr_intercept",
            "REGR_INTERCEPT",
            "regr_r2",
            "REGR_R2",
            "regr_count",
            "REGR_COUNT",
            "regr_sxx",
            "REGR_SXX",
            "regr_syy",
            "REGR_SYY",
            "regr_sxy",
            "REGR_SXY",
            "regr_avgx",
            "REGR_AVGX",
            "regr_avgy",
            "REGR_AVGY",
        ] {
            assert!(is_aggregate_function(name), "{name} should be aggregate");
        }
    }

    // --- to_aggregate_function: bivariate variants ---

    #[test]
    fn to_aggregate_bivariate_variants() {
        assert!(matches!(
            AggregateFunction::from_name("group_concat"),
            Some(AggregateFunction::GroupConcat)
        ));
        assert!(matches!(
            AggregateFunction::from_name("GROUPCONCAT"),
            Some(AggregateFunction::GroupConcat)
        ));
        assert!(matches!(
            AggregateFunction::from_name("LISTAGG"),
            Some(AggregateFunction::GroupConcat)
        ));
        assert!(matches!(
            AggregateFunction::from_name("sample"),
            Some(AggregateFunction::Sample)
        ));
        assert!(matches!(
            AggregateFunction::from_name("COVAR_SAMP"),
            Some(AggregateFunction::CovarSamp)
        ));
        assert!(matches!(
            AggregateFunction::from_name("COVAR_POP"),
            Some(AggregateFunction::CovarPop)
        ));
        assert!(matches!(
            AggregateFunction::from_name("CORR"),
            Some(AggregateFunction::Corr)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_SLOPE"),
            Some(AggregateFunction::RegrSlope)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_INTERCEPT"),
            Some(AggregateFunction::RegrIntercept)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_R2"),
            Some(AggregateFunction::RegrR2)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_COUNT"),
            Some(AggregateFunction::RegrCount)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_SXX"),
            Some(AggregateFunction::RegrSxx)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_SYY"),
            Some(AggregateFunction::RegrSyy)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_SXY"),
            Some(AggregateFunction::RegrSxy)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_AVGX"),
            Some(AggregateFunction::RegrAvgx)
        ));
        assert!(matches!(
            AggregateFunction::from_name("REGR_AVGY"),
            Some(AggregateFunction::RegrAvgy)
        ));
    }

    // --- is_binary_set_function ---

    #[test]
    fn binary_set_functions_recognized() {
        let binary = [
            AggregateFunction::CovarSamp,
            AggregateFunction::CovarPop,
            AggregateFunction::Corr,
            AggregateFunction::RegrSlope,
            AggregateFunction::RegrIntercept,
            AggregateFunction::RegrR2,
            AggregateFunction::RegrCount,
            AggregateFunction::RegrSxx,
            AggregateFunction::RegrSyy,
            AggregateFunction::RegrSxy,
            AggregateFunction::RegrAvgx,
            AggregateFunction::RegrAvgy,
        ];
        for func in binary {
            assert!(is_binary_set_function(func), "{func:?} should be binary");
        }
    }

    #[test]
    fn non_binary_set_functions_rejected() {
        let non_binary = [
            AggregateFunction::Count,
            AggregateFunction::CountNonNull,
            AggregateFunction::Sum,
            AggregateFunction::Avg,
            AggregateFunction::Min,
            AggregateFunction::Max,
            AggregateFunction::Collect,
            AggregateFunction::StdDev,
            AggregateFunction::StdDevPop,
            AggregateFunction::Variance,
            AggregateFunction::VariancePop,
            AggregateFunction::PercentileDisc,
            AggregateFunction::PercentileCont,
            AggregateFunction::GroupConcat,
            AggregateFunction::Sample,
        ];
        for func in non_binary {
            assert!(
                !is_binary_set_function(func),
                "{func:?} should not be binary"
            );
        }
    }

    // --- combine_with_and ---

    #[test]
    fn combine_with_and_empty_returns_error() {
        let result = combine_with_and(vec![]);
        assert!(result.is_err());
    }

    #[test]
    fn combine_with_and_single_predicate() {
        let pred = LogicalExpression::Property {
            variable: "n".to_string(),
            property: "name".to_string(),
        };
        let result = combine_with_and(vec![pred.clone()]).unwrap();
        assert!(matches!(result, LogicalExpression::Property { .. }));
    }

    #[test]
    fn combine_with_and_two_predicates() {
        let p1 = LogicalExpression::Property {
            variable: "n".to_string(),
            property: "a".to_string(),
        };
        let p2 = LogicalExpression::Property {
            variable: "n".to_string(),
            property: "b".to_string(),
        };
        let result = combine_with_and(vec![p1, p2]).unwrap();
        assert!(matches!(
            result,
            LogicalExpression::Binary {
                op: BinaryOp::And,
                ..
            }
        ));
    }

    // --- split_conjuncts ---

    #[test]
    fn split_conjuncts_single() {
        let expr = LogicalExpression::Variable("x".into());
        let conjuncts = split_conjuncts(expr);
        assert_eq!(conjuncts.len(), 1);
    }

    #[test]
    fn split_conjuncts_nested_and() {
        // (a AND b) AND c -> [a, b, c]
        let a = LogicalExpression::Variable("a".into());
        let b = LogicalExpression::Variable("b".into());
        let c = LogicalExpression::Variable("c".into());
        let ab = LogicalExpression::Binary {
            left: Box::new(a),
            op: BinaryOp::And,
            right: Box::new(b),
        };
        let abc = LogicalExpression::Binary {
            left: Box::new(ab),
            op: BinaryOp::And,
            right: Box::new(c),
        };
        let conjuncts = split_conjuncts(abc);
        assert_eq!(conjuncts.len(), 3);
    }

    #[test]
    fn split_conjuncts_or_not_split() {
        // a OR b should NOT be split (only AND is split)
        let a = LogicalExpression::Variable("a".into());
        let b = LogicalExpression::Variable("b".into());
        let or_expr = LogicalExpression::Binary {
            left: Box::new(a),
            op: BinaryOp::Or,
            right: Box::new(b),
        };
        let conjuncts = split_conjuncts(or_expr);
        assert_eq!(conjuncts.len(), 1);
    }

    // --- classify_optional_predicates ---

    #[test]
    fn classify_left_only_predicate() {
        let left_vars: HashSet<String> = ["n".into()].into_iter().collect();
        let right_vars: HashSet<String> = ["m".into()].into_iter().collect();
        let pred = LogicalExpression::Property {
            variable: "n".into(),
            property: "age".into(),
        };

        // A condition on the rows before the OPTIONAL MATCH decides which
        // matches count: a join condition, never a filter of those rows
        let result = classify_optional_predicates(pred, &left_vars, &right_vars);
        assert_eq!(
            result.cross_filters.len(),
            1,
            "left-only should be a join condition"
        );
        assert!(result.right_filters.is_empty());
    }

    #[test]
    fn classify_shared_only_and_constant_predicates_as_right() {
        let left_vars: HashSet<String> = ["n".into()].into_iter().collect();
        let right_vars: HashSet<String> = ["n".into(), "m".into()].into_iter().collect();
        let shared = LogicalExpression::Property {
            variable: "n".into(),
            property: "active".into(),
        };
        let constant = LogicalExpression::Literal(Value::Bool(false));
        let combined = LogicalExpression::Binary {
            left: Box::new(shared),
            op: BinaryOp::And,
            right: Box::new(constant),
        };

        let result = classify_optional_predicates(combined, &left_vars, &right_vars);
        assert_eq!(result.right_filters.len(), 2, "both filter the matches");
        assert!(result.cross_filters.is_empty());
    }

    #[test]
    fn classify_right_only_predicate() {
        let left_vars: HashSet<String> = ["n".into()].into_iter().collect();
        let right_vars: HashSet<String> = ["m".into()].into_iter().collect();
        let pred = LogicalExpression::Property {
            variable: "m".into(),
            property: "age".into(),
        };

        let result = classify_optional_predicates(pred, &left_vars, &right_vars);
        assert_eq!(
            result.right_filters.len(),
            1,
            "right-only should be right-filter"
        );
    }

    #[test]
    fn classify_shared_variable_as_right() {
        // Variable `n` is in both left_vars and right_vars (shared).
        // A predicate on `m.age > n.age` has both m and n on right side,
        // so it should be classified as right-filter.
        let left_vars: HashSet<String> = ["n".into()].into_iter().collect();
        let right_vars: HashSet<String> = ["n".into(), "m".into()].into_iter().collect();
        let pred = LogicalExpression::Binary {
            left: Box::new(LogicalExpression::Property {
                variable: "m".into(),
                property: "age".into(),
            }),
            op: BinaryOp::Gt,
            right: Box::new(LogicalExpression::Property {
                variable: "n".into(),
                property: "age".into(),
            }),
        };

        let result = classify_optional_predicates(pred, &left_vars, &right_vars);
        assert_eq!(
            result.right_filters.len(),
            1,
            "shared variable predicate should be right-filter"
        );
    }

    #[test]
    fn classify_mixed_and_predicate() {
        // Both n.active and m.age read the optional side's variables.
        let left_vars: HashSet<String> = ["n".into()].into_iter().collect();
        let right_vars: HashSet<String> = ["n".into(), "m".into()].into_iter().collect();

        let left_pred = LogicalExpression::Property {
            variable: "n".into(),
            property: "active".into(),
        };
        let right_pred = LogicalExpression::Binary {
            left: Box::new(LogicalExpression::Property {
                variable: "m".into(),
                property: "age".into(),
            }),
            op: BinaryOp::Gt,
            right: Box::new(LogicalExpression::Literal(Value::Int64(30))),
        };
        let combined = LogicalExpression::Binary {
            left: Box::new(left_pred),
            op: BinaryOp::And,
            right: Box::new(right_pred),
        };

        let result = classify_optional_predicates(combined, &left_vars, &right_vars);

        assert_eq!(result.right_filters.len(), 2, "both filter the matches");
        assert!(result.cross_filters.is_empty());
    }

    // --- collect_expression_variables ---

    #[test]
    fn collect_vars_from_property() {
        let expr = LogicalExpression::Property {
            variable: "n".into(),
            property: "age".into(),
        };
        let mut vars = HashSet::new();
        collect_expression_variables(&expr, &mut vars);
        assert!(vars.contains("n"));
        assert_eq!(vars.len(), 1);
    }

    #[test]
    fn collect_vars_from_binary() {
        let expr = LogicalExpression::Binary {
            left: Box::new(LogicalExpression::Property {
                variable: "a".into(),
                property: "x".into(),
            }),
            op: BinaryOp::Gt,
            right: Box::new(LogicalExpression::Property {
                variable: "b".into(),
                property: "y".into(),
            }),
        };
        let mut vars = HashSet::new();
        collect_expression_variables(&expr, &mut vars);
        assert!(vars.contains("a"));
        assert!(vars.contains("b"));
        assert_eq!(vars.len(), 2);
    }

    #[test]
    fn collect_vars_from_function_call() {
        let expr = LogicalExpression::builtin(
            BuiltinFunction::Size,
            vec![LogicalExpression::Variable("list".into())],
        );
        let mut vars = HashSet::new();
        collect_expression_variables(&expr, &mut vars);
        assert!(vars.contains("list"));
    }

    #[test]
    fn collect_vars_from_literal_is_empty() {
        let expr = LogicalExpression::Literal(Value::Int64(42));
        let mut vars = HashSet::new();
        collect_expression_variables(&expr, &mut vars);
        assert!(vars.is_empty());
    }
}
