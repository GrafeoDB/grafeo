//! What a GraphQL document selects, read by both GraphQL translators.
//!
//! [`Selections::select`] gives the fields a selection set stands for: named and inline
//! fragments are opened in place, `@skip` and `@include` decide with the values of their
//! variables, equal fields are one, and each field carries the type conditions of the
//! fragments around it. A translator loops over fields only.
//!
//! [`Selections::of`] first checks all the operation reaches. It refuses a fragment that
//! includes itself, which has no written-out form, and nesting deeper than a plan may
//! be. Opening fragments can still multiply the text (many fields that each spread one
//! long fragment) and the type conditions around a field, so what is written out in all is
//! held to the length of a statement.

use super::common::capitalize_first;
use crate::query::limits::{MAX_PLAN_DEPTH, plan_depth_error};
use crate::query::plan::LogicalExpression;
use grafeo_adapters::query::graphql::{self, ast};
use grafeo_adapters::query::limits::ParseLimits;
use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, LimitBound, QueryError, QueryErrorKind, Result};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// The types of the fragments around a field, outermost first, each once.
pub(super) type Conditions<'d> = Rc<[&'d str]>;

/// A field of a selection set whose fragments are opened.
#[derive(Clone)]
pub(super) struct Selected<'d> {
    /// The first of the equal fields.
    pub(super) field: &'d ast::Field,
    /// The selection sets of all of them; none for a field without selections.
    pub(super) selections: Vec<&'d ast::SelectionSet>,
    /// The conditions around each of them: the field is selected where all the types of
    /// one entry hold.
    pub(super) conditions: Vec<Conditions<'d>>,
}

impl Selected<'_> {
    /// The field's name in the result.
    pub(super) fn name(&self) -> &String {
        self.field.alias.as_ref().unwrap_or(&self.field.name)
    }
}

/// The operation of a document, with what its selection sets need to be read.
pub(super) struct Selections<'d> {
    pub(super) operation: &'d ast::OperationDefinition,
    fragments: HashMap<&'d str, &'d ast::FragmentDefinition>,
    params: &'d HashMap<String, Value>,
    /// The bytes that may still be written out.
    left: Cell<usize>,
    max_query_length: usize,
}

/// The fields collected of one selection set.
#[derive(Default)]
struct Collected<'d> {
    fields: Vec<Selected<'d>>,
    /// Where the first field of each name in the result is in `fields`; `None` when equal
    /// fields stay apart.
    named: Option<HashMap<&'d str, usize>>,
    /// The fragments opened so far, with the conditions around each.
    opened: HashSet<(&'d str, Conditions<'d>)>,
}

fn semantic(message: impl Into<String>) -> Error {
    Error::from(QueryError::new(QueryErrorKind::Semantic, message.into()))
}

/// The operation a document runs: its first.
fn operation_of(document: &ast::Document) -> Result<&ast::OperationDefinition> {
    document
        .definitions
        .iter()
        .find_map(|definition| match definition {
            ast::Definition::Operation(operation) => Some(operation),
            ast::Definition::Fragment(_) => None,
        })
        .ok_or_else(|| {
            Error::from(QueryError::new(
                QueryErrorKind::Syntax,
                "No operation found in document",
            ))
        })
}

/// Whether running `query` writes: it is a mutation, and no `EXPLAIN`.
///
/// # Errors
///
/// When the query cannot be parsed.
pub(crate) fn writes(query: &str, limits: &ParseLimits) -> Result<bool> {
    limits.check_query(query)?;
    let (explain, _, query) = super::graphql::explain_prefix(query);
    let document = graphql::parse_with(query, limits)?;
    let operation = operation_of(&document)?.operation;
    Ok(!explain && operation == ast::OperationType::Mutation)
}

impl<'d> Selections<'d> {
    /// Reads `document`, whose variables have the values `params` or else their defaults,
    /// and checks every fragment its operation reaches, whatever `@skip` and `@include`
    /// say.
    ///
    /// # Errors
    ///
    /// When there is no operation, when two different fragments have one name, when a fragment the
    /// operation reaches is not defined or includes itself, and when its fields and
    /// fragments nest deeper than [`MAX_PLAN_DEPTH`].
    pub(super) fn of(
        document: &'d ast::Document,
        params: &'d HashMap<String, Value>,
        limits: &ParseLimits,
    ) -> Result<Self> {
        let operation = operation_of(document)?;
        let mut fragments = HashMap::new();
        for definition in &document.definitions {
            if let ast::Definition::Fragment(fragment) = definition
                && fragments
                    .insert(fragment.name.as_str(), fragment)
                    .is_some_and(|other| other != fragment)
            {
                return Err(semantic(format!(
                    "fragment '{}' is defined twice, and not the same",
                    fragment.name
                )));
            }
        }
        let selections = Self {
            operation,
            fragments,
            params,
            left: Cell::new(limits.max_query_length),
            max_query_length: limits.max_query_length,
        };
        selections.height(&operation.selection_set, 1, &mut HashMap::new())?;
        Ok(selections)
    }

    /// The default values the operation declares for its variables.
    pub(super) fn defaults(&self) -> HashMap<String, Value> {
        self.operation
            .variables
            .iter()
            .filter_map(|variable| {
                let default = variable.default_value.clone()?;
                Some((variable.name.clone(), default))
            })
            .collect()
    }

    fn fragment(&self, name: &str) -> Result<&'d ast::FragmentDefinition> {
        self.fragments
            .get(name)
            .copied()
            .ok_or_else(|| semantic(format!("fragment '{name}' is not defined")))
    }

    /// How many levels `selection_set`, itself at level `depth`, nests. Each fragment is
    /// walked once: `heights` holds the height of one that has been, and `None` for one
    /// that is being walked.
    fn height(
        &self,
        selection_set: &'d ast::SelectionSet,
        depth: usize,
        heights: &mut HashMap<&'d str, Option<usize>>,
    ) -> Result<usize> {
        if depth > MAX_PLAN_DEPTH {
            return Err(plan_depth_error());
        }
        let mut height = 1;
        for selection in &selection_set.selections {
            let below = match selection {
                ast::Selection::Field(field) => match &field.selection_set {
                    Some(nested) => self.height(nested, depth + 1, heights)?,
                    None => 0,
                },
                ast::Selection::InlineFragment(inline) => {
                    self.height(&inline.selection_set, depth + 1, heights)?
                }
                ast::Selection::FragmentSpread(spread) => match heights.get(spread.name.as_str()) {
                    Some(Some(height)) if depth + height > MAX_PLAN_DEPTH => {
                        return Err(plan_depth_error());
                    }
                    Some(Some(height)) => *height,
                    Some(None) => {
                        return Err(semantic(format!(
                            "fragment '{}' includes itself, directly or through another fragment",
                            spread.name
                        )));
                    }
                    None => {
                        let fragment = self.fragment(&spread.name)?;
                        heights.insert(&fragment.name, None);
                        let height = self.height(&fragment.selection_set, depth + 1, heights)?;
                        heights.insert(&fragment.name, Some(height));
                        height
                    }
                },
            };
            height = height.max(below + 1);
        }
        Ok(height)
    }

    /// The fields of the operation itself, in order. Equal ones stay apart: each is a
    /// query of its own, whose rows follow those of the one before.
    ///
    /// # Errors
    ///
    /// As [`Self::select`], and when the selection set is empty or a fragment at the root
    /// is on another type than the operation's.
    pub(super) fn root(&self) -> Result<Vec<Selected<'d>>> {
        let selection_set = &self.operation.selection_set;
        if selection_set.selections.is_empty() {
            return Err(Error::from(QueryError::new(
                QueryErrorKind::Syntax,
                "Empty selection set",
            )));
        }
        let mut collected = Collected::default();
        self.collect(selection_set, &Rc::from([]), &mut collected)?;
        let root = match self.operation.operation {
            ast::OperationType::Query => "Query",
            ast::OperationType::Mutation => "Mutation",
            ast::OperationType::Subscription => "Subscription",
        };
        let types = collected.fields.iter().flat_map(|field| &field.conditions);
        if let Some(other) = types
            .flat_map(|types| types.iter())
            .find(|&&name| name != root)
        {
            return Err(semantic(format!(
                "a fragment on '{other}' is spread at the root, whose type is '{root}'"
            )));
        }
        Ok(collected.fields)
    }

    /// The fields `selection_sets`, those of equal fields, stand for, in order, without
    /// those `@skip` and `@include` leave out. Equal fields (the same name in the result,
    /// field and arguments) are one, where the first stands.
    ///
    /// # Errors
    ///
    /// When a directive has no boolean value, and when all that was written out so far is
    /// longer than a statement may be.
    pub(super) fn select(
        &self,
        selection_sets: &[&'d ast::SelectionSet],
    ) -> Result<Vec<Selected<'d>>> {
        let mut collected = Collected {
            named: Some(HashMap::new()),
            ..Collected::default()
        };
        for selection_set in selection_sets {
            self.collect(selection_set, &Rc::from([]), &mut collected)?;
        }
        Ok(collected.fields)
    }

    fn collect(
        &self,
        selection_set: &'d ast::SelectionSet,
        conditions: &Conditions<'d>,
        collected: &mut Collected<'d>,
    ) -> Result<()> {
        for selection in &selection_set.selections {
            self.write_out(selection, conditions)?;
            match selection {
                ast::Selection::Field(field) => {
                    if self.allows(&field.directives)? {
                        collected.add(field, conditions);
                    }
                }
                ast::Selection::FragmentSpread(spread) => {
                    if self.allows(&spread.directives)?
                        && collected
                            .opened
                            .insert((&spread.name, Rc::clone(conditions)))
                    {
                        let fragment = self.fragment(&spread.name)?;
                        let conditions = within(conditions, Some(&fragment.type_condition));
                        self.collect(&fragment.selection_set, &conditions, collected)?;
                    }
                }
                ast::Selection::InlineFragment(inline) => {
                    if self.allows(&inline.directives)? {
                        let conditions = within(conditions, inline.type_condition.as_deref());
                        self.collect(&inline.selection_set, &conditions, collected)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether `@skip(if: ...)` and `@include(if: ...)` among `directives` let the
    /// selection they are on through. Other directives say nothing.
    fn allows(&self, directives: &[ast::Directive]) -> Result<bool> {
        let mut allowed = true;
        for directive in directives {
            let lets_through = match directive.name.as_str() {
                "skip" => false,
                "include" => true,
                _ => continue,
            };
            let condition = directive
                .arguments
                .iter()
                .find(|argument| argument.name == "if")
                .ok_or_else(|| semantic(format!("@{} needs an argument 'if'", directive.name)))?;
            allowed &= self.boolean(&directive.name, &condition.value)? == lets_through;
        }
        Ok(allowed)
    }

    /// The value the variable `name` has in this call, or else its default.
    pub(super) fn variable(&self, name: &str) -> Option<&Value> {
        self.params.get(name).or_else(|| {
            let mut variables = self.operation.variables.iter();
            variables
                .find(|variable| variable.name == name)
                .and_then(|variable| variable.default_value.as_ref())
        })
    }

    /// Whether the variable `name` is null in this call.
    pub(super) fn is_null(&self, name: &str) -> bool {
        matches!(self.variable(name), Some(Value::Null))
    }

    /// The boolean `value` is, in the `if` of `@directive`.
    fn boolean(&self, directive: &str, value: &ast::InputValue) -> Result<bool> {
        let (value, given) = match value {
            ast::InputValue::Variable(name) => (self.variable(name).cloned(), format!("${name}")),
            literal => (Some(literal.to_value()), "its value".to_string()),
        };
        match value {
            Some(Value::Bool(value)) => Ok(value),
            Some(Value::Null) | None => Err(semantic(format!(
                "@{directive} needs true or false, and {given} has no value"
            ))),
            Some(_) => Err(semantic(format!(
                "@{directive} needs true or false, and {given} is another type"
            ))),
        }
    }

    /// Takes what `selection` writes out, without the selections inside it, off what may
    /// be: at most its text, and the `conditions` around it, as each field checks them.
    fn write_out(&self, selection: &ast::Selection, conditions: &Conditions) -> Result<()> {
        self.take(conditions.iter().map(|name| 1 + name.len()).sum())?;
        let length = 1 + match selection {
            ast::Selection::Field(field) => {
                field.name.len()
                    + field.alias.as_ref().map_or(0, String::len)
                    + field
                        .arguments
                        .iter()
                        .map(|argument| argument.name.len() + written_length(&argument.value))
                        .sum::<usize>()
            }
            ast::Selection::FragmentSpread(spread) => spread.name.len(),
            ast::Selection::InlineFragment(inline) => {
                inline.type_condition.as_ref().map_or(0, String::len)
            }
        };
        self.take(length)
    }

    /// Takes `length` bytes off what may still be written out.
    pub(super) fn take(&self, length: usize) -> Result<()> {
        let Some(left) = self.left.get().checked_sub(length) else {
            let bound = LimitBound::QueryLength;
            return Err(semantic(format!(
                "the statement with its fragments, type conditions and columns written out is \
                 longer than the {} of {} bytes: use them in fewer places, or raise it with {}",
                bound.name(),
                self.max_query_length,
                bound.setting()
            )));
        };
        self.left.set(left);
        Ok(())
    }
}

impl Selections<'_> {
    /// Gives the root fields `roots` the same columns, as their rows follow each other in
    /// one result: those of all of them in the order they first appear, null where one has
    /// no such column. Root fields that have the same columns already stay as they are.
    ///
    /// # Errors
    ///
    /// When the columns are longer than a statement may be.
    pub(super) fn line_up(&self, roots: &mut [Vec<Column>]) -> Result<()> {
        let have_same = |one: &Vec<Column>, other: &Vec<Column>| {
            one.len() == other.len() && one.iter().map(shown_name).eq(other.iter().map(shown_name))
        };
        if roots.windows(2).all(|pair| have_same(&pair[0], &pair[1])) {
            return Ok(());
        }
        // Every column once, with the name it gets: a whole node's is its variable.
        let mut all: Vec<(Option<String>, String)> = Vec::new();
        let mut seen = HashSet::new();
        for columns in &*roots {
            let mut own = HashSet::new();
            for column in columns {
                let name = &column.1;
                // Two of one name in one root field are the error they are on their own.
                if !own.insert(name) {
                    return Ok(());
                }
                if seen.insert(name.clone()) {
                    all.push((name.clone(), shown_name(column).to_string()));
                }
            }
        }
        let length: usize = all.iter().map(|(_, shown)| 1 + shown.len()).sum();
        for columns in roots {
            self.take(length)?;
            let mut own: HashMap<_, _> = columns
                .drain(..)
                .map(|(expression, name)| (name, expression))
                .collect();
            columns.extend(all.iter().map(|(name, shown)| {
                let null = LogicalExpression::Literal(Value::Null);
                (own.remove(name).unwrap_or(null), Some(shown.clone()))
            }));
        }
        Ok(())
    }
}

impl<'d> Collected<'d> {
    fn add(&mut self, field: &'d ast::Field, conditions: &Conditions<'d>) {
        if let Some(named) = &mut self.named {
            let name = field.alias.as_ref().unwrap_or(&field.name);
            let first = *named.entry(name).or_insert(self.fields.len());
            if let Some(first) = self.fields.get_mut(first)
                && are_equal(first.field, field)
            {
                first.selections.extend(&field.selection_set);
                first.conditions.push(Rc::clone(conditions));
                return;
            }
        }
        self.fields.push(Selected {
            field,
            selections: field.selection_set.iter().collect(),
            conditions: vec![Rc::clone(conditions)],
        });
    }
}

/// Whether two fields of one name in the result are the same field: with the same
/// arguments in any order, and both with selections or both without.
fn are_equal(one: &ast::Field, other: &ast::Field) -> bool {
    fn by_name(arguments: &[ast::Argument]) -> Vec<&ast::Argument> {
        let mut arguments: Vec<_> = arguments.iter().collect();
        grafeo_common::utils::sorting::sort_rarely_by(&mut arguments, |a, b| a.name.cmp(&b.name));
        arguments
    }
    one.name == other.name
        && one.selection_set.is_some() == other.selection_set.is_some()
        && by_name(&one.arguments) == by_name(&other.arguments)
}

/// The name a column has in the result: a whole node's is its variable.
fn shown_name((expression, name): &Column) -> &str {
    match (name, expression) {
        (Some(name), _) | (None, LogicalExpression::Variable(name)) => name,
        (None, _) => "",
    }
}

/// Whether a node of the label or class `label` is of type `name`: a type is written as
/// its label is, or with a small first letter, as a root field may be.
pub(super) fn is_type(name: &str, label: &str) -> bool {
    name == label || capitalize_first(name) == label
}

/// A column of a root field: what gives its value, and its name, `None` for the whole
/// node of a root field without an alias.
pub(super) type Column = (LogicalExpression, Option<String>);

/// `conditions` with `condition` after them, unless it is one of them.
fn within<'d>(conditions: &Rc<[&'d str]>, condition: Option<&'d str>) -> Rc<[&'d str]> {
    match condition {
        Some(condition) if !conditions.contains(&condition) => {
            conditions.iter().copied().chain([condition]).collect()
        }
        _ => Rc::clone(conditions),
    }
}

/// At most the bytes `value` has in the text, with the character that ends it.
fn written_length(value: &ast::InputValue) -> usize {
    1 + match value {
        ast::InputValue::Variable(text)
        | ast::InputValue::String(text)
        | ast::InputValue::Enum(text) => text.len(),
        ast::InputValue::List(items) => items.iter().map(written_length).sum(),
        ast::InputValue::Object(fields) => fields
            .iter()
            .map(|(name, value)| name.len() + written_length(value))
            .sum(),
        _ => 0,
    }
}
