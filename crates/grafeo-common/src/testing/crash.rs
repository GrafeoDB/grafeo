//! Crash injection for testing recovery paths.
//!
//! When the `testing-crash-injection` feature is enabled, [`maybe_crash`]
//! counts down a **thread-local** counter and panics when it reaches zero.
//! Tests use [`with_crash_at`] to run a closure that crashes at a
//! deterministic point, then verify that recovery produces a consistent state.
//!
//! [`maybe_fail`] is the same for errors: placed where a real I/O error could
//! occur, it returns an error at the count [`with_failure_at`] arms, so tests
//! can check how callers handle a failure there.
//!
//! Thread-local storage ensures that concurrent tests never interfere with
//! each other; only the thread that calls [`enable_crash_at`] (or
//! [`with_failure_at`]) is affected.
//!
//! When the feature is **disabled**, all functions compile to no-ops with zero
//! runtime overhead.
//!
//! An injected crash is a panic, and it unwinds: a database the closure owns
//! when it fires is dropped on the way out, and its `Drop` closes it (a
//! checkpoint, then the WAL removed), so what a test inspects afterwards is a
//! clean close, not the crash. A database outside the closure, which it only
//! borrows, stays open. A child process that stands in for a crash must not
//! unwind a database the closure owns: exit inside a panic hook
//! (`std::panic::set_hook` that prints the panic and calls
//! `std::process::exit`), or keep the database outside the closure and exit
//! without dropping it.
//!
//! # Example
//!
//! ```ignore
//! use grafeo_common::testing::crash::{with_crash_at, CrashResult};
//!
//! for point in 1..20 {
//!     let result = with_crash_at(point, || {
//!         // operations that call maybe_crash() internally
//!     });
//!     match result {
//!         CrashResult::Completed(value) => { /* ran to completion */ }
//!         CrashResult::Crashed => { /* verify recovery */ }
//!     }
//! }
//! ```

#[cfg(feature = "testing-crash-injection")]
mod inner {
    use std::cell::Cell;

    use crate::utils::error::{Error, Result};

    thread_local! {
        static CRASH_COUNTER: Cell<u64> = const { Cell::new(u64::MAX) };
        static CRASH_ENABLED: Cell<bool> = const { Cell::new(false) };
        /// The hook [`at_each_point`] set, with the token of its guard.
        static AT_EACH_POINT: std::cell::RefCell<Option<(u64, Box<dyn Fn(&'static str)>)>> =
            const { std::cell::RefCell::new(None) };
        static NEXT_HOOK_TOKEN: Cell<u64> = const { Cell::new(0) };
    }

    /// Runs `hook` at each [`maybe_crash`] point this thread reaches while
    /// injection is armed, before the point counts (and before it crashes):
    /// a test changes the state the code meets between its steps. Only
    /// affects the calling thread. A later call replaces the hook. The hook
    /// is removed when the returned guard drops (a panic included) or by
    /// [`disable_crash`], so it never reaches the next test on the thread.
    #[must_use = "the hook is removed when the guard drops"]
    pub fn at_each_point(hook: impl Fn(&'static str) + 'static) -> PointHook {
        let token = NEXT_HOOK_TOKEN.with(|next| {
            let token = next.get();
            next.set(token.wrapping_add(1));
            token
        });
        AT_EACH_POINT.with(|slot| *slot.borrow_mut() = Some((token, Box::new(hook))));
        PointHook(token, std::marker::PhantomData)
    }

    /// Removes the hook [`at_each_point`] set when dropped, unless a later
    /// call replaced it. Not `Send`: it clears the slot of the thread that
    /// set the hook.
    #[derive(Debug)]
    pub struct PointHook(u64, std::marker::PhantomData<*const ()>);

    impl Drop for PointHook {
        fn drop(&mut self) {
            // Not `with`: a thread that is ending may have dropped the slot.
            let _ = AT_EACH_POINT.try_with(|slot| {
                let mut slot = slot.borrow_mut();
                if slot.as_ref().is_some_and(|(token, _)| *token == self.0) {
                    *slot = None;
                }
            });
        }
    }

    /// Conditionally panic when the crash counter reaches zero.
    ///
    /// Insert this at interesting recovery boundaries (before/after WAL
    /// writes, flushes, checkpoints). When crash injection is disabled,
    /// this compiles to nothing.
    ///
    /// Uses thread-local state so concurrent tests don't interfere.
    ///
    /// # Panics
    ///
    /// Panics (intentionally) when crash injection is enabled and the counter reaches zero.
    #[inline]
    pub fn maybe_crash(point: &'static str) {
        CRASH_ENABLED.with(|enabled| {
            if !enabled.get() {
                return;
            }
            // Taken out while it runs, so a point it reaches does not run it again.
            if let Some((token, hook)) = AT_EACH_POINT.with(std::cell::RefCell::take) {
                hook(point);
                // Back unless it disabled injection or set another hook.
                if enabled.get() {
                    AT_EACH_POINT.with(|slot| {
                        slot.borrow_mut().get_or_insert((token, hook));
                    });
                }
            }
            CRASH_COUNTER.with(|counter| {
                let prev = counter.get();
                counter.set(prev.wrapping_sub(1));
                assert!(prev != 1, "crash injection at: {point}");
            });
        });
    }

    /// Enable crash injection to fire after `count` calls to [`maybe_crash`].
    ///
    /// Only affects the calling thread.
    pub fn enable_crash_at(count: u64) {
        CRASH_COUNTER.with(|c| c.set(count));
        CRASH_ENABLED.with(|e| e.set(true));
    }

    /// Disable crash injection (reset to no-op behavior).
    ///
    /// Only affects the calling thread.
    pub fn disable_crash() {
        AT_EACH_POINT.with(|slot| slot.borrow_mut().take());
        CRASH_ENABLED.with(|e| e.set(false));
        CRASH_COUNTER.with(|c| c.set(u64::MAX));
    }

    thread_local! {
        static FAILURE_COUNTER: Cell<u64> = const { Cell::new(u64::MAX) };
        static FAILURE_ENABLED: Cell<bool> = const { Cell::new(false) };
        static FAILURE_FIRED: std::cell::RefCell<Option<String>> =
            const { std::cell::RefCell::new(None) };
        /// The point [`with_failure_at_point`] fails at, instead of a count.
        static FAILURE_POINT: std::cell::RefCell<Option<String>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The point where the failure the last [`with_failure_at`] on this
    /// thread armed fired, or `None` when its count was not reached: a sweep
    /// over every count stops at the first count that fires nothing, even
    /// when a failure at an earlier count was handled and the call succeeded.
    #[must_use]
    pub fn fired_failure() -> Option<String> {
        FAILURE_FIRED.with(|fired| fired.borrow().clone())
    }

    /// Returns an error when the failure counter reaches zero.
    ///
    /// Insert this where a real I/O error could occur, next to
    /// [`maybe_crash`], so tests can make an operation fail there and check
    /// what the caller does with the error. It counts its own calls, not
    /// those of [`maybe_crash`], and fires once per [`with_failure_at`].
    ///
    /// # Errors
    ///
    /// Returns an I/O error naming `point` when injection is armed and the
    /// counter reaches zero.
    #[inline]
    pub fn maybe_fail(point: &str) -> Result<()> {
        if !FAILURE_ENABLED.with(Cell::get) {
            return Ok(());
        }
        let named = FAILURE_POINT.with(|named| {
            named
                .borrow()
                .as_ref()
                .map(|name| point.contains(name.as_str()))
        });
        if let Some(fires) = named {
            if !fires {
                return Ok(());
            }
            FAILURE_ENABLED.with(|enabled| enabled.set(false));
            FAILURE_FIRED.with(|fired| *fired.borrow_mut() = Some(point.to_string()));
            return Err(Error::Io(std::io::Error::other(format!(
                "injected failure at: {point}"
            ))));
        }
        let previous = FAILURE_COUNTER.with(|counter| {
            let previous = counter.get();
            counter.set(previous.wrapping_sub(1));
            previous
        });
        if previous == 1 {
            FAILURE_FIRED.with(|fired| *fired.borrow_mut() = Some(point.to_string()));
            return Err(Error::Io(std::io::Error::other(format!(
                "injected failure at: {point}"
            ))));
        }
        Ok(())
    }

    /// Runs `f` with failure injection armed: the `count`-th call to
    /// [`maybe_fail`] on this thread returns an error. Disarmed when `f`
    /// returns or panics.
    pub fn with_failure_at<T>(count: u64, f: impl FnOnce() -> T) -> T {
        /// Disarms failure injection when dropped, also during a panic.
        struct Disarm;
        impl Drop for Disarm {
            fn drop(&mut self) {
                FAILURE_ENABLED.with(|enabled| enabled.set(false));
                FAILURE_COUNTER.with(|counter| counter.set(u64::MAX));
            }
        }

        FAILURE_FIRED.with(|fired| *fired.borrow_mut() = None);
        FAILURE_COUNTER.with(|counter| counter.set(count));
        FAILURE_ENABLED.with(|enabled| enabled.set(true));
        let _disarm = Disarm;
        f()
    }

    /// Runs `f` with failure injection armed at a named point: the first
    /// call to [`maybe_fail`] on this thread whose point contains `name`
    /// returns an error, once, and the points before it pass. For a test
    /// that needs one stage to fail, where counting would first meet the
    /// points of another (a checkpoint passes the WAL's before its own).
    /// Disarmed when `f` returns or panics.
    pub fn with_failure_at_point<T>(name: &str, f: impl FnOnce() -> T) -> T {
        /// Disarms failure injection when dropped, also during a panic.
        struct Disarm;
        impl Drop for Disarm {
            fn drop(&mut self) {
                FAILURE_ENABLED.with(|enabled| enabled.set(false));
                FAILURE_POINT.with(|named| *named.borrow_mut() = None);
            }
        }

        FAILURE_FIRED.with(|fired| *fired.borrow_mut() = None);
        FAILURE_POINT.with(|named| *named.borrow_mut() = Some(name.to_string()));
        FAILURE_ENABLED.with(|enabled| enabled.set(true));
        let _disarm = Disarm;
        f()
    }
}

#[cfg(not(feature = "testing-crash-injection"))]
mod inner {
    use crate::utils::error::Result;

    /// No-op when crash injection is disabled.
    #[inline(always)]
    pub fn maybe_crash(_point: &'static str) {}

    /// No-op when crash injection is disabled.
    pub fn enable_crash_at(_count: u64) {}

    /// No-op when crash injection is disabled.
    pub fn disable_crash() {}

    /// No-op when crash injection is disabled: no point runs `hook`.
    #[must_use = "the hook is removed when the guard drops"]
    pub fn at_each_point(_hook: impl Fn(&'static str) + 'static) -> PointHook {
        PointHook(std::marker::PhantomData)
    }

    /// What [`at_each_point`] returns; nothing to remove without the feature.
    #[derive(Debug)]
    pub struct PointHook(std::marker::PhantomData<*const ()>);

    /// Always `Ok` when crash injection is disabled.
    ///
    /// # Errors
    ///
    /// Never returns an error without the `testing-crash-injection` feature.
    #[inline]
    pub fn maybe_fail(_point: &str) -> Result<()> {
        Ok(())
    }

    /// Runs `f`: without the feature nothing is armed.
    pub fn with_failure_at<T>(_count: u64, f: impl FnOnce() -> T) -> T {
        f()
    }

    /// Runs `f`: without the feature nothing is armed.
    pub fn with_failure_at_point<T>(_name: &str, f: impl FnOnce() -> T) -> T {
        f()
    }

    /// Without the feature no failure fires.
    #[must_use]
    pub fn fired_failure() -> Option<String> {
        None
    }
}

pub use inner::*;

/// Outcome of a crash-injected run.
#[non_exhaustive]
pub enum CrashResult<T> {
    /// The closure completed without crashing.
    Completed(T),
    /// A crash was injected (panic caught).
    Crashed,
}

/// Run `f` with crash injection armed to fire after `crash_after` calls to
/// [`maybe_crash`]. Returns [`CrashResult::Crashed`] if the injected panic
/// was caught, or [`CrashResult::Completed`] with the return value otherwise.
///
/// Crash injection is automatically disabled after the closure returns
/// (whether normally or via panic).
pub fn with_crash_at<F, T>(crash_after: u64, f: F) -> CrashResult<T>
where
    F: FnOnce() -> T + std::panic::UnwindSafe,
{
    enable_crash_at(crash_after);
    let result = std::panic::catch_unwind(f);
    disable_crash();

    match result {
        Ok(value) => CrashResult::Completed(value),
        Err(_) => CrashResult::Crashed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn crash_at_exact_count() {
        let result = with_crash_at(3, || {
            maybe_crash("point_1");
            maybe_crash("point_2");
            maybe_crash("point_3"); // should crash here
            42 // should not reach
        });
        assert!(matches!(result, CrashResult::Crashed));
    }

    #[test]
    fn completes_when_count_exceeds_calls() {
        let result = with_crash_at(100, || {
            maybe_crash("a");
            maybe_crash("b");
            42
        });
        match result {
            CrashResult::Completed(v) => assert_eq!(v, 42),
            CrashResult::Crashed => panic!("should not crash"),
        }
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn a_named_failure_passes_the_points_before_it_and_fires_once() {
        let outcome = with_failure_at_point("checkpoint:", || {
            [
                maybe_fail("wal:sync").is_ok(),
                maybe_fail("checkpoint:after_chunks").is_ok(),
                maybe_fail("checkpoint:after_header").is_ok(),
            ]
        });
        assert_eq!(outcome, [true, false, true]);
        assert_eq!(fired_failure().as_deref(), Some("checkpoint:after_chunks"));
        assert!(
            maybe_fail("checkpoint:after_chunks").is_ok(),
            "disarmed after the call"
        );

        let unmatched = with_failure_at_point("nowhere", || maybe_fail("wal:sync").is_ok());
        assert!(unmatched);
        assert_eq!(fired_failure(), None);
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn the_hook_runs_at_each_armed_point_until_disabled() {
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let record = std::rc::Rc::clone(&seen);
        let hook = at_each_point(move |point| record.borrow_mut().push(point));
        maybe_crash("before arming");
        let result = with_crash_at(2, || {
            maybe_crash("point_1");
            maybe_crash("point_2");
        });
        assert!(matches!(result, CrashResult::Crashed));
        maybe_crash("after");
        assert_eq!(
            *seen.borrow(),
            ["point_1", "point_2"],
            "armed points only, the crashing one included"
        );
        // A hook set again and dropped without arming leaves nothing behind.
        drop(hook);
        let record = std::rc::Rc::clone(&seen);
        drop(at_each_point(move |point| record.borrow_mut().push(point)));
        let _ = with_crash_at(1, || maybe_crash("later test"));
        assert_eq!(seen.borrow().len(), 2, "a dropped guard removed the hook");
        // A test that panics while its hook is set: the unwind removes it.
        let record = std::rc::Rc::clone(&seen);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _hook = at_each_point(move |point| record.borrow_mut().push(point));
            panic!("a test fails before it disables injection");
        }));
        assert!(unwound.is_err());
        let _ = with_crash_at(1, || maybe_crash("after the unwind"));
        assert_eq!(seen.borrow().len(), 2, "the unwind removed the hook");
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn an_older_guard_leaves_a_newer_hook_in_place() {
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let record = std::rc::Rc::clone(&seen);
        let older = at_each_point(move |point| record.borrow_mut().push(("older", point)));
        let record = std::rc::Rc::clone(&seen);
        let newer = at_each_point(move |point| record.borrow_mut().push(("newer", point)));
        drop(older);
        enable_crash_at(u64::MAX);
        maybe_crash("after the older guard");
        drop(newer);
        maybe_crash("after the newer guard");
        disable_crash();
        assert_eq!(
            *seen.borrow(),
            [("newer", "after the older guard")],
            "each guard removes its own hook only"
        );
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn a_hook_that_disables_injection_is_not_put_back() {
        let runs = std::rc::Rc::new(std::cell::Cell::new(0));
        let count = std::rc::Rc::clone(&runs);
        let _hook = at_each_point(move |_point| {
            count.set(count.get() + 1);
            disable_crash();
        });
        enable_crash_at(u64::MAX);
        maybe_crash("disables injection");
        enable_crash_at(u64::MAX);
        maybe_crash("armed again");
        disable_crash();
        assert_eq!(runs.get(), 1, "disable_crash removed the running hook");
    }

    /// The guard clears the slot of the thread that drops it, so it stays on
    /// the thread that set it: this fails to compile when `PointHook` is `Send`.
    #[test]
    fn the_point_hook_guard_is_not_send() {
        trait AmbiguousIfSend<A> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
        <PointHook as AmbiguousIfSend<_>>::check();
    }

    #[test]
    fn disabled_by_default() {
        // Without enabling, maybe_crash is a no-op
        maybe_crash("should_not_crash");
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn a_failure_is_injected_once_at_the_armed_count() {
        let outcomes = with_failure_at(2, || {
            [
                maybe_fail("point_1"),
                maybe_fail("point_2"),
                maybe_fail("point_3"),
            ]
        });
        assert!(outcomes[0].is_ok(), "the first call passes");
        let error = outcomes[1].as_ref().unwrap_err().to_string();
        assert!(
            error.contains("injected failure at: point_2"),
            "the error names the point: {error}"
        );
        assert!(outcomes[2].is_ok(), "the failure fires once");
    }

    /// The fired point is reported even when the caller handled the error, and a count past
    /// every point reports none.
    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn the_fired_failure_names_its_point_until_the_next_arming() {
        with_failure_at(2, || {
            let _ = maybe_fail("point_1");
            let _ = maybe_fail("point_2");
        });
        assert_eq!(fired_failure().as_deref(), Some("point_2"));
        with_failure_at(3, || {
            let _ = maybe_fail("point_1");
        });
        assert_eq!(fired_failure(), None, "the count was not reached");
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn crash_points_do_not_count_toward_a_failure() {
        let outcome = with_failure_at(1, || {
            maybe_crash("crash_point");
            maybe_fail("failure_point")
        });
        let error = outcome.unwrap_err().to_string();
        assert!(error.contains("failure_point"), "{error}");
    }

    #[test]
    fn no_failure_is_injected_outside_with_failure_at() {
        assert!(maybe_fail("unarmed").is_ok());
        with_failure_at(3, || {});
        assert!(
            maybe_fail("after").is_ok(),
            "disarmed once the closure returns"
        );
    }

    #[test]
    #[cfg(feature = "testing-crash-injection")]
    fn a_panic_in_the_closure_disarms_the_failure() {
        let result = std::panic::catch_unwind(|| with_failure_at(1, || panic!("Vincent")));
        assert!(result.is_err());
        assert!(maybe_fail("after the panic").is_ok());
    }

    #[test]
    #[cfg(not(feature = "testing-crash-injection"))]
    fn without_the_feature_no_failure_is_injected() {
        assert!(with_failure_at(1, || maybe_fail("point")).is_ok());
    }

    #[test]
    fn disable_resets_state() {
        enable_crash_at(2);
        disable_crash();
        // After disable, crash should not fire
        maybe_crash("a");
        maybe_crash("b");
        maybe_crash("c");
    }
}
