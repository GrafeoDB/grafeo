//! A smaller execution chunk size for tests, so results and errors at chunk
//! boundaries are tested on a few rows.
//!
//! Every place that sizes the chunks an operator hands on asks [`chunk_rows`]:
//! the size [`with_execution_chunk_size`] set on this thread, or its own. The
//! override is thread-local, so concurrent tests never see each other's size.
//! Always compiled: outside tests the override is never set, and reading it
//! costs one thread-local access per operator built, which carries the size.

use std::cell::Cell;

thread_local! {
    /// The size set by [`with_execution_chunk_size`] on this thread, if any.
    static ROWS: Cell<Option<usize>> = const { Cell::new(None) };
    /// The largest chunk [`allow`] let through under that size.
    static ALLOWED: Cell<usize> = const { Cell::new(0) };
}

/// The rows a chunk holds at most: the size [`with_execution_chunk_size`] set
/// on this thread, or `default` outside it.
#[must_use]
pub fn chunk_rows(default: usize) -> usize {
    ROWS.with(Cell::get).unwrap_or(default)
}

/// The most rows a chunk may hold while a size is set on this thread: that
/// size, or a larger chunk [`allow`] let through; `None` when none is set.
/// `PROFILE` checks each operator's chunks against it.
#[must_use]
pub fn largest_allowed() -> Option<usize> {
    let rows = ROWS.with(Cell::get)?;
    Some(rows.max(ALLOWED.with(Cell::get)))
}

/// Lets chunks of `rows` rows through until the size set now is restored: an
/// operator known to hand on larger chunks gave one, which others pass on.
pub fn allow(rows: usize) {
    ALLOWED.with(|allowed| allowed.set(allowed.get().max(rows)));
}

/// Puts the size and the allowance it holds back on this thread when dropped,
/// also during a panic.
struct Restore {
    rows: Option<usize>,
    allowed: usize,
}

impl Drop for Restore {
    fn drop(&mut self) {
        ROWS.with(|rows| rows.set(self.rows));
        ALLOWED.with(|allowed| allowed.set(self.allowed));
    }
}

/// Runs `f` with chunks of at most `rows` rows in every operator this thread
/// plans and runs, restoring the previous size afterwards, also when `f`
/// panics. An operator given a size of its own (a `with_chunk_capacity` call)
/// keeps it.
///
/// One statement per call where `PROFILE` checks the size: a larger chunk that
/// one statement is allowed to hand on stays allowed until `f` returns.
///
/// # Panics
///
/// When `rows` is 0: a chunk without room never ends a scan.
pub fn with_execution_chunk_size<T>(rows: usize, f: impl FnOnce() -> T) -> T {
    assert!(rows > 0, "an execution chunk holds at least one row");
    let _restore = Restore {
        rows: ROWS.with(|current| current.replace(Some(rows))),
        allowed: ALLOWED.with(|allowed| allowed.replace(0)),
    };
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_size_holds_inside_and_the_default_outside() {
        assert_eq!(chunk_rows(2048), 2048);
        let inside = with_execution_chunk_size(3, || (chunk_rows(2048), chunk_rows(1)));
        assert_eq!(
            inside,
            (3, 3),
            "the override wins over a larger and a smaller size"
        );
        assert_eq!(chunk_rows(2048), 2048);
    }

    #[test]
    fn an_inner_size_gives_way_to_the_outer_one() {
        with_execution_chunk_size(3, || {
            assert_eq!(with_execution_chunk_size(1, || chunk_rows(2048)), 1);
            assert_eq!(chunk_rows(2048), 3);
        });
    }

    #[test]
    fn an_allowance_ends_with_the_size_it_was_given_under() {
        assert_eq!(largest_allowed(), None);
        with_execution_chunk_size(3, || {
            allow(7);
            allow(5);
            assert_eq!(largest_allowed(), Some(7));
            assert_eq!(chunk_rows(2048), 3, "the size itself stays");
            with_execution_chunk_size(2, || assert_eq!(largest_allowed(), Some(2)));
            assert_eq!(largest_allowed(), Some(7));
        });
        with_execution_chunk_size(3, || assert_eq!(largest_allowed(), Some(3)));
    }

    #[test]
    fn a_panic_restores_the_size() {
        let panicked = std::panic::catch_unwind(|| {
            with_execution_chunk_size(2, || panic!("inside"));
        });
        assert!(panicked.is_err());
        assert_eq!(chunk_rows(2048), 2048);
    }

    #[test]
    fn another_thread_keeps_its_default() {
        with_execution_chunk_size(2, || {
            let other = std::thread::spawn(|| chunk_rows(2048)).join();
            assert_eq!(other.expect("the thread ends"), 2048);
        });
    }

    #[test]
    #[should_panic(expected = "at least one row")]
    fn a_size_of_zero_is_refused() {
        with_execution_chunk_size(0, || ());
    }
}
