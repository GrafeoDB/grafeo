//! Where the statement this thread runs raises its warnings, for what it reaches without a handle
//! to them: a store, whose first use of an index may fail to build it and then reads without it.
//!
//! The scope also tells one statement from the next: what a statement told of
//! ([`WarningSink::has_told`]) it does not try again.

use std::cell::RefCell;
use std::sync::Arc;

use grafeo_common::utils::warning::WarningSink;

thread_local! {
    /// The warnings of the statement this thread runs, if it runs one (see [`enter`]).
    static WARNINGS: RefCell<Option<Arc<WarningSink>>> = const { RefCell::new(None) };
}

/// Sets where the statement this thread plans or runs raises its warnings until the returned
/// scope drops. A scope inside another keeps the outer one: what a statement runs (a procedure's
/// body) is part of it.
pub fn enter(warnings: Arc<WarningSink>) -> WarningScope {
    let entered = WARNINGS.with(|cell| {
        let mut current = cell.borrow_mut();
        let entered = current.is_none();
        if entered {
            *current = Some(warnings);
        }
        entered
    });
    WarningScope {
        entered,
        _not_send: std::marker::PhantomData,
    }
}

/// Where the statement this thread runs raises its warnings, also for a thread that works for it
/// (see [`enter`]); `None` outside a statement.
#[must_use]
pub fn current() -> Option<Arc<WarningSink>> {
    WARNINGS.with(|cell| cell.borrow().clone())
}

/// The warnings [`enter`] set, until it drops.
#[must_use = "the warnings hold only while the scope lives"]
pub struct WarningScope {
    /// Whether it set them, and so clears them: a scope inside another did not.
    entered: bool,
    /// It clears its own thread's, so it must not move to another.
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for WarningScope {
    fn drop(&mut self) {
        if self.entered {
            WARNINGS.with(|cell| cell.replace(None));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scope inside another keeps the outer warnings, and the outer one clears them.
    #[test]
    fn the_outer_statement_keeps_its_warnings() {
        assert!(current().is_none());
        let outer = Arc::new(WarningSink::new());
        {
            let _outer = enter(Arc::clone(&outer));
            {
                let _inner = enter(Arc::new(WarningSink::new()));
                assert!(Arc::ptr_eq(&current().unwrap(), &outer));
            }
            assert!(Arc::ptr_eq(&current().unwrap(), &outer), "after the inner");
        }
        assert!(current().is_none());
    }
}
