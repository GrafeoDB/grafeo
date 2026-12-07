//! Runs a test's code inside a load of the row-group store (#713): between a
//! part's fetch from the file and its install ([`before_next_install`]), so a
//! test can let a checkpoint move the part's chunks under the load.
//!
//! It also hides one graph's chunks from the next published image on this
//! thread ([`hide_from_next_publish`]), so a test can make a checkpoint's
//! remap miss a part on file.
//!
//! With the `testing-residency` feature, [`run_before_install`] runs the hook
//! armed on the calling thread, once. Hooks are thread-local, so only a load
//! on the thread that armed one runs it. Without the feature both functions
//! are no-ops.

#[cfg(feature = "testing-residency")]
mod inner {
    use std::cell::RefCell;

    thread_local! {
        static BEFORE_INSTALL: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
        static HIDDEN_GRAPH: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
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

    /// `None` without the `testing-residency` feature.
    #[must_use]
    #[inline]
    pub fn take_hidden_graph() -> Option<u32> {
        None
    }
}

pub use inner::*;
