//! Where the conditions inside the patterns of a MATCH are put in its plan.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use grafeo_common::utils::error::{Error, QueryError, QueryErrorKind, Result};
use grafeo_core::execution::operators::value_utils::EqualAcrossKinds;

use super::common::{condition_reads, wrap_filter};
use crate::query::limits::{Node, expression_children};
use crate::query::optimizer::{cannot_raise, conditions::bound_by_pattern};
use crate::query::plan::{LogicalExpression, LogicalOperator, add_all, has_subquery};

/// The conditions inside the patterns of the MATCH being translated: a property
/// map or an element `WHERE`, translated where its element is. A name in one is
/// the element of that name of the MATCH, also one its patterns bind only later:
/// in `(d WHERE d.k < a.k)<-[:R]-(a)` and `(d WHERE EXISTS { MATCH (a:P) })<-[:R]-(a)`
/// the two `a` are one node, as they are when the condition is written in the
/// `WHERE` of the MATCH. So such a condition waits for the end of the patterns.
#[derive(Debug, Default)]
pub(crate) struct PatternConditions {
    /// The elements of the MATCH, without those only the comma-separated parts
    /// already translated bind. None where no condition may wait.
    elements: RefCell<HashSet<String>>,
    /// The names that a condition cannot read where it stands, nor wait for,
    /// each with the message that says so.
    refused: RefCell<HashMap<String, String>>,
    /// The elements that more than one of the comma-separated parts bind.
    shared: RefCell<HashSet<String>>,
    /// The elements that only another side of a union around the patterns
    /// binds, null in the rows of this side. No subquery may name one.
    elsewhere: RefCell<HashSet<String>>,
    /// The conditions that wait, in the order they are written.
    waiting: RefCell<Vec<LogicalExpression>>,
    /// The elements of the part being translated that a part before it has bound.
    again: RefCell<HashSet<String>>,
    /// Whether the patterns are in the body of a subquery (see [`Self::in_body`]).
    in_body: Cell<bool>,
    /// Whether a condition was refused for a name it reads.
    refused_a_name: Cell<bool>,
}

impl PatternConditions {
    /// Translates the body of an EXISTS, COUNT or VALUE, or a pattern comprehension. The row around
    /// it may bind a later element already, which is known when the body is planned: a condition
    /// without a subquery stays where it is until then (see `optimizer::place_conditions`).
    pub(crate) fn in_body<T>(&self, translate: impl FnOnce() -> T) -> T {
        let around = self.in_body.replace(true);
        let translated = translate();
        self.in_body.set(around);
        translated
    }

    /// Translates the patterns of a MATCH whose comma-separated parts bind the
    /// elements in `parts`, and puts the conditions that waited on their rows.
    pub(crate) fn within(
        &self,
        parts: impl IntoIterator<Item = HashSet<String>>,
        translate: impl FnOnce() -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let mut elements = HashSet::new();
        let mut shared = HashSet::new();
        for part in parts {
            shared.extend(part.intersection(&elements).cloned());
            add_all(&mut elements, part);
        }
        let shared = self.shared.replace(shared);
        let elsewhere = self.elsewhere.take();
        let refused = self.refused.take();
        let again = self.again.take();
        let translated = self.apart(elements, translate);
        self.again.replace(again);
        self.refused.replace(refused);
        self.elsewhere.replace(elsewhere);
        self.shared.replace(shared);
        translated
    }

    /// Translates `part`, a side of a union of patterns or a repeated pattern,
    /// which binds `elements`: its conditions hold for its own rows only, so
    /// they cannot read what the MATCH binds outside it, but for the names that
    /// `known` holds for: those of the part, and of the rows it goes on from.
    /// `others` are the elements of the other sides of the union: what the MATCH
    /// binds there only, a condition of this side cannot name at all.
    #[cfg(feature = "gql")]
    pub(crate) fn side(
        &self,
        part: &str,
        elements: HashSet<String>,
        known: impl Fn(&str) -> bool,
        others: &HashSet<String>,
        translate: impl FnOnce() -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let shared = self.shared.borrow();
        let (there, outside): (HashSet<_>, HashSet<_>) = (self.elements.borrow().iter())
            .chain(others)
            .filter(|name| !known(name))
            .cloned()
            .partition(|name| others.contains(name) && !shared.contains(name));
        drop(shared);
        let outside: HashMap<_, _> = outside
            .into_iter()
            .map(|name| {
                let message = format!(
                    "a condition in {part} that reads '{name}', which the MATCH binds outside it, \
                     is not supported"
                );
                (name, message)
            })
            .collect();
        let elsewhere = self
            .elsewhere
            .borrow()
            .iter()
            .cloned()
            .chain(there)
            .collect();
        let elsewhere = self.elsewhere.replace(elsewhere);
        let translated = self.refusing(&outside, || self.apart(elements, translate));
        self.elsewhere.replace(elsewhere);
        translated
    }

    /// `condition`, the `WHERE` of a pattern in parentheses, with what only
    /// another side of a union binds as null, which it is in the rows of this
    /// side: `all(a IN [NULL] WHERE ...)`.
    #[cfg(feature = "gql")]
    pub(crate) fn with_nulls(&self, condition: LogicalExpression) -> Result<LogicalExpression> {
        use super::common::{combine_with_and, split_and};
        use crate::query::plan::{ListPredicateKind, collect_expression_variables};
        use grafeo_common::types::Value;

        let elsewhere = self.elsewhere.borrow();
        if elsewhere.is_empty() {
            return Ok(condition);
        }
        let with_null = |part: LogicalExpression| {
            let mut read = HashSet::new();
            collect_expression_variables(&part, &mut read);
            let mut read: Vec<_> = read.intersection(&elsewhere).cloned().collect();
            grafeo_common::utils::sorting::sort_rarely_by(&mut read, Ord::cmp);
            read.into_iter()
                .fold(part, |part, name| LogicalExpression::ListPredicate {
                    kind: ListPredicateKind::All,
                    variable: name,
                    list_expr: Box::new(LogicalExpression::List(vec![LogicalExpression::Literal(
                        Value::Null,
                    )])),
                    predicate: Box::new(part),
                })
        };
        combine_with_and(split_and(condition).into_iter().map(with_null).collect())
    }

    /// Whether one of `names` is null here (see [`Self::with_nulls`]).
    #[cfg(feature = "gql")]
    pub(crate) fn is_null(&self, names: &HashSet<String>) -> bool {
        !self.elsewhere.borrow().is_disjoint(names)
    }

    /// Translates patterns whose conditions hold somewhere else than on the
    /// rows of the MATCH around them: only one that names one of `elements`
    /// waits, for the end of these patterns.
    pub(crate) fn apart(
        &self,
        elements: HashSet<String>,
        translate: impl FnOnce() -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let elements = self.elements.replace(elements);
        let waiting = self.waiting.take();
        let translated = translate();
        self.elements.replace(elements);
        let waiting = self.waiting.replace(waiting);
        Ok(waiting.into_iter().fold(translated?, wrap_filter))
    }

    /// Translates elements whose conditions may not read the names of
    /// `refused`, each with the message of the error.
    pub(crate) fn refusing(
        &self,
        refused: &HashMap<String, String>,
        translate: impl FnOnce() -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        if refused.is_empty() {
            return translate();
        }
        let mut names = self.refused.borrow().clone();
        names.extend(refused.clone());
        let before = self.refused.replace(names);
        let translated = translate();
        self.refused.replace(before);
        translated
    }

    /// Translates one of the comma-separated parts, which binds `names`. A
    /// name of the parts before it is known in it, but one that it binds as
    /// well is bound where the part binds it when the two are joined.
    pub(crate) fn part(
        &self,
        names: &HashSet<String>,
        translate: impl FnOnce() -> Result<LogicalOperator>,
    ) -> Result<LogicalOperator> {
        let again = names.difference(&self.elements.borrow()).cloned().collect();
        let again = self.again.replace(again);
        add_all(&mut self.elements.borrow_mut(), names.clone());
        let translated = translate();
        self.again.replace(again);
        let mut elements = self.elements.borrow_mut();
        for name in names {
            elements.remove(name);
        }
        translated
    }

    /// The conditions that wait, to go back to when a part is translated again.
    pub(crate) fn waiting(&self) -> usize {
        self.waiting.borrow().len()
    }

    /// Drops the conditions that came to wait since `count` of them did.
    pub(crate) fn forget_after(&self, count: usize) {
        self.waiting.borrow_mut().truncate(count);
    }

    /// Refuses a condition that reads a name it cannot know where it stands
    /// (see [`Self::side`] and [`Self::refusing`]), one with a subquery that
    /// names what only another side of a union binds, and one with a subquery
    /// whose names are not all known, which may read one.
    ///
    /// # Errors
    ///
    /// Returns an error when it does.
    pub(crate) fn check(&self, condition: &LogicalExpression) -> Result<()> {
        let refused = self.refused.borrow();
        let elsewhere = self.elsewhere.borrow();
        if !elsewhere.is_empty() && has_subquery(condition) {
            let mut names = HashSet::new();
            names_in_subqueries(condition.clone(), &mut names);
            if let Some(name) = first_named(&names, |name| elsewhere.contains(name)) {
                return Err(Error::from(QueryError::semantic(format!(
                    "a subquery in one side of a union of path patterns names '{name}', which \
                     only another side binds: use another name in the subquery"
                ))));
            }
        }
        if !refused.is_empty() || !elsewhere.is_empty() {
            let mut names = HashSet::new();
            let known = condition_reads(condition, &mut names);
            let message = match first_named(&names, |name| refused.contains_key(name)) {
                Some(name) => {
                    self.refused_a_name.set(true);
                    refused[name].clone()
                }
                None if known => return Ok(()),
                None => "a condition in a path search, a repeated pattern or one side of a union \
                         of path patterns with a subquery that calls a procedure or combines \
                         queries is not supported"
                    .to_string(),
            };
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Unsupported,
                message,
            )));
        }
        Ok(())
    }

    /// `plan` with `condition` on its rows, unless it waits: when it names an element that `plan`
    /// does not bind, or when it may raise an error and one written before it waits, which may keep
    /// the row from it. `imports` is what a `WITH *` in `plan` imports.
    ///
    /// # Errors
    ///
    /// Returns the error of [`Self::check`].
    pub(crate) fn place(
        &self,
        plan: LogicalOperator,
        condition: LogicalExpression,
        imports: Option<&HashSet<String>>,
    ) -> Result<LogicalOperator> {
        self.check(&condition)?;
        let waits = !self.elements.borrow().is_empty()
            && (self.reads_a_later_element(&plan, &condition, imports)
                || !self.waiting.borrow().is_empty()
                    && !cannot_raise(&condition, EqualAcrossKinds::Raises));
        Ok(if waits {
            self.waiting.borrow_mut().push(condition);
            plan
        } else {
            wrap_filter(plan, condition)
        })
    }

    /// Whether `condition` names an element of the MATCH that `plan` does not bind. One without a
    /// subquery reads an element that a part before has bound from the rows of that part.
    fn reads_a_later_element(
        &self,
        plan: &LogicalOperator,
        condition: &LogicalExpression,
        imports: Option<&HashSet<String>>,
    ) -> bool {
        let elements = self.elements.borrow();
        if !has_subquery(condition) {
            let again = self.again.borrow();
            let in_place = |name: &str| !elements.contains(name) || again.contains(name);
            // A set of all the names for each condition would be slow in a long pattern
            let bound = |name: &str| {
                bound_by_pattern(plan, name)
                    || (plan.bound_variables(imports)).is_none_or(|bound| bound.contains(name))
            };
            return !self.in_body.get()
                && !reads_only(condition, &|name| in_place(name) || bound(name));
        }
        let mut names = HashSet::new();
        let known = condition_reads(condition, &mut names);
        names.retain(|name| elements.contains(name));
        let bound = plan.bound_variables(imports).unwrap_or_default();
        !known || !names.is_subset(&bound)
    }

    /// Whether a condition was refused for a name it reads (see [`Self::check`]).
    #[cfg(feature = "gql")]
    pub(crate) fn refused_a_name(&self) -> bool {
        self.refused_a_name.get()
    }

    /// An element of the MATCH among `names` that is not in `bound`.
    pub(crate) fn not_bound<'a>(
        &self,
        names: &'a HashSet<String>,
        bound: impl Fn(&str) -> bool,
    ) -> Option<&'a String> {
        let elements = self.elements.borrow();
        first_named(names, |name| elements.contains(name) && !bound(name))
    }
}

/// Adds the names that the subqueries of `expression` name. An operator in one
/// that is not looked into hides names: [`condition_reads`] says whether one does.
fn names_in_subqueries(
    expression: LogicalExpression,
    names: &mut HashSet<String>,
) -> LogicalExpression {
    match expression {
        LogicalExpression::ExistsSubquery(_)
        | LogicalExpression::CountSubquery(_)
        | LogicalExpression::ValueSubquery(_)
        | LogicalExpression::PatternComprehension { .. } => {
            condition_reads(&expression, names);
            expression
        }
        expression => expression.map_children(|child| names_in_subqueries(child, names)),
    }
}

/// Whether `is_it` holds for every name that `expression`, which has no subquery, reads.
fn reads_only(expression: &LogicalExpression, is_it: &dyn Fn(&str) -> bool) -> bool {
    let mut only = match expression {
        LogicalExpression::Variable(name)
        | LogicalExpression::Property { variable: name, .. }
        | LogicalExpression::Labels(name)
        | LogicalExpression::Type(name)
        | LogicalExpression::Id(name)
        | LogicalExpression::MapProjection { base: name, .. } => is_it(name),
        _ => true,
    };
    expression_children(expression, &mut |child| {
        only &= matches!(child, Node::Expression(child) if reads_only(child, is_it));
    });
    only
}

/// The first of `names` in name order for which `is_it` holds, for a message.
fn first_named(names: &HashSet<String>, is_it: impl Fn(&str) -> bool) -> Option<&String> {
    names.iter().filter(|name| is_it(name)).min()
}
