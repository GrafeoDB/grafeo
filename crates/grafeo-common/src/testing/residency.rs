//! Runs a test's code inside a load of the row-group store (#713): between a
//! part's fetch from the file and its install ([`before_next_install`]), so a
//! test can let a checkpoint move the part's chunks under the load.
//!
//! It also hides one graph's chunks from the next published image on this
//! thread ([`hide_from_next_publish`]), so a test can make a checkpoint's
//! remap miss a part on file.
//!
//! It also runs a test's code while a vector index restore decodes each piece
//! or stream it fetched ([`while_restores_decode`], #711), so a test can read
//! the memory account while the fetched bytes are held.
//!
//! With the `testing-residency` feature, [`run_before_install`] runs the hook
//! armed on the calling thread once, and [`run_while_restore_decodes`] runs
//! its hook until [`disarm_while_restores_decode`]. Hooks are thread-local, so
//! only a load or restore on the thread that armed one runs it. Without the
//! feature every function here is a no-op.

#[cfg(feature = "testing-residency")]
mod inner {
    use std::cell::RefCell;

    thread_local! {
        static BEFORE_INSTALL: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
        static HIDDEN_GRAPH: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
        static DECODING: RefCell<Option<Box<dyn FnMut(usize)>>> = const { RefCell::new(None) };
        /// How often a hook was armed or disarmed, so a run sees that its hook did either.
        static DECODING_CHANGES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// Hides the chunks of graph `graph_id` from the next image this thread
    /// publishes to the row-group store, once: its remap finds none of them.
    pub fn hide_from_next_publish(graph_id: u32) {
        HIDDEN_GRAPH.with(|hidden| hidden.set(Some(graph_id)));
    }

    /// The graph [`hide_from_next_publish`] hid, taken: `None` once used.
    #[must_use]
    pub fn take_hidden_graph() -> Option<u32> {
        HIDDEN_GRAPH.with(std::cell::Cell::take)
    }

    /// Arms `hook` to run once, in the next load on this thread, after it
    /// fetched a part's chunks and before it installs the part.
    pub fn before_next_install(hook: impl FnOnce() + 'static) {
        BEFORE_INSTALL.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Runs the [`before_next_install`] hook armed on this thread, if any.
    /// Called by a load between its fetch and its install.
    #[inline]
    pub fn run_before_install() {
        if let Some(hook) = BEFORE_INSTALL.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    /// Arms `hook` to run in every vector index restore on this thread, for
    /// each piece or stream it fetched while it holds the bytes, until
    /// [`disarm_while_restores_decode`]; `hook` takes their length. It may
    /// disarm or replace itself; a restore it starts does not run it again.
    pub fn while_restores_decode(hook: impl FnMut(usize) + 'static) {
        DECODING_CHANGES.set(DECODING_CHANGES.get().wrapping_add(1));
        DECODING.set(Some(Box::new(hook)));
    }

    /// Disarms the [`while_restores_decode`] hook of this thread.
    pub fn disarm_while_restores_decode() {
        DECODING_CHANGES.set(DECODING_CHANGES.get().wrapping_add(1));
        DECODING.set(None);
    }

    /// Runs the [`while_restores_decode`] hook armed on this thread, if any,
    /// with `length`, the bytes of the piece or stream the restore holds.
    #[inline]
    pub fn run_while_restore_decodes(length: usize) {
        // Taken out while it runs, so it can reach the slot itself.
        if let Some(mut hook) = DECODING.take() {
            let changes = DECODING_CHANGES.get();
            hook(length);
            // Back unless it disarmed or replaced itself.
            if DECODING_CHANGES.get() == changes {
                DECODING.set(Some(hook));
            }
        }
    }
}

#[cfg(not(feature = "testing-residency"))]
mod inner {
    /// No-op without the `testing-residency` feature.
    pub fn before_next_install(_hook: impl FnOnce() + 'static) {}

    /// No-op without the `testing-residency` feature.
    #[inline]
    pub fn run_before_install() {}

    /// No-op without the `testing-residency` feature.
    pub fn hide_from_next_publish(_graph_id: u32) {}

    /// No-op without the `testing-residency` feature.
    pub fn while_restores_decode(_hook: impl FnMut(usize) + 'static) {}

    /// No-op without the `testing-residency` feature.
    pub fn disarm_while_restores_decode() {}

    /// No-op without the `testing-residency` feature.
    #[inline]
    pub fn run_while_restore_decodes(_length: usize) {}

    /// `None` without the `testing-residency` feature.
    #[must_use]
    #[inline]
    pub fn take_hidden_graph() -> Option<u32> {
        None
    }
}

pub use inner::*;

#[cfg(all(test, feature = "testing-residency"))]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;

    /// What the hooks of a test saw, in order.
    fn log() -> (Rc<RefCell<Vec<String>>>, impl Fn(&str) + Clone + 'static) {
        let seen = Rc::new(RefCell::new(Vec::new()));
        let log = Rc::clone(&seen);
        (seen, move |entry: &str| {
            log.borrow_mut().push(entry.to_string());
        })
    }

    #[test]
    fn a_decode_hook_runs_for_each_piece_until_disarmed() {
        let (seen, log) = log();
        while_restores_decode(move |length| log(&length.to_string()));
        run_while_restore_decodes(1);
        run_while_restore_decodes(2);
        disarm_while_restores_decode();
        run_while_restore_decodes(3);
        assert_eq!(*seen.borrow(), ["1", "2"]);
    }

    #[test]
    fn a_decode_hook_can_disarm_itself() {
        let (seen, log) = log();
        while_restores_decode(move |length| {
            log(&length.to_string());
            disarm_while_restores_decode();
        });
        run_while_restore_decodes(1);
        run_while_restore_decodes(2);
        assert_eq!(*seen.borrow(), ["1"], "disarmed by its first run");
    }

    #[test]
    fn a_decode_hook_can_replace_itself() {
        let (seen, log) = log();
        while_restores_decode(move |length| {
            log(&format!("first {length}"));
            let log = log.clone();
            while_restores_decode(move |length| log(&format!("second {length}")));
        });
        for length in 1..=3 {
            run_while_restore_decodes(length);
        }
        disarm_while_restores_decode();
        assert_eq!(*seen.borrow(), ["first 1", "second 2", "second 3"]);
    }

    #[test]
    fn a_restore_inside_a_decode_hook_does_not_run_it_again() {
        let (seen, log) = log();
        while_restores_decode(move |length| {
            log(&length.to_string());
            run_while_restore_decodes(length + 10);
        });
        run_while_restore_decodes(1);
        run_while_restore_decodes(2);
        disarm_while_restores_decode();
        assert_eq!(*seen.borrow(), ["1", "2"], "armed for the next restore");
    }

    #[test]
    fn an_install_hook_can_arm_the_next_one() {
        let (seen, log) = log();
        before_next_install(move || {
            log("first");
            let log = log.clone();
            before_next_install(move || log("second"));
        });
        for _ in 0..3 {
            run_before_install();
        }
        assert_eq!(*seen.borrow(), ["first", "second"]);
    }
}
