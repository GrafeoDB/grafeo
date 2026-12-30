//! The names that the body of a subquery sees of the rows around it.

use std::cell::RefCell;
use std::collections::HashSet;

use crate::query::plan::{LogicalOperator, add_all};

/// The names of the rows that the clause being translated reads, with those of the rows around
/// the subquery it stands in: `b` in `MATCH (b) WHERE EXISTS { MATCH (a) (()-->() WHERE b.k = 3){2}
/// (c), (b) }`. A condition may read one also where its own MATCH binds the name only later: it is
/// the same element. They are kept for a statement whose translation refused such a condition
/// (`None` before that: every other statement would keep them for nothing).
#[derive(Debug, Default)]
pub(super) struct RowNames(RefCell<Option<Names>>);

#[derive(Debug, Default)]
struct Names {
    /// The names of the rows around the body.
    around: HashSet<String>,
    /// Those and the names the clauses before this one bind.
    rows: HashSet<String>,
    /// The elements of the MATCH being translated, which a subquery in one of its conditions sees.
    elements: HashSet<String>,
}

impl RowNames {
    /// Names that are kept from the start of the statement.
    pub(super) fn kept() -> Self {
        Self(RefCell::new(Some(Names::default())))
    }

    /// Whether the rows are known to bind `name`.
    pub(super) fn hold(&self, name: &str) -> bool {
        (self.0.borrow().as_ref()).is_some_and(|names| names.rows.contains(name))
    }

    /// Goes on with a clause that reads the rows of `plan` and binds `elements` in its patterns.
    pub(super) fn go_on(
        &self,
        plan: &LogicalOperator,
        imports: Option<&HashSet<String>>,
        elements: impl FnOnce() -> HashSet<String>,
    ) {
        if let Some(names) = &mut *self.0.borrow_mut() {
            names.rows.clone_from(&names.around);
            add_all(
                &mut names.rows,
                plan.bound_variables(imports).unwrap_or_default(),
            );
            names.elements = elements();
        }
    }

    /// Translates the body of an EXISTS, COUNT or VALUE, which sees every name there is here.
    pub(super) fn in_subquery<T>(&self, translate: impl FnOnce() -> T) -> T {
        let seen = self.0.borrow().as_ref().map(|names| {
            let around: HashSet<_> = names.rows.union(&names.elements).cloned().collect();
            Names {
                rows: around.clone(),
                around,
                elements: HashSet::new(),
            }
        });
        self.within(seen, translate)
    }

    /// Translates the body of a CALL, whose first clause reads the names it imports.
    pub(super) fn in_call<T>(&self, translate: impl FnOnce() -> T) -> T {
        let none = self.0.borrow().as_ref().map(|_| Names::default());
        self.within(none, translate)
    }

    fn within<T>(&self, names: Option<Names>, translate: impl FnOnce() -> T) -> T {
        let enclosing = self.0.replace(names);
        let translated = translate();
        self.0.replace(enclosing);
        translated
    }
}
