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
    /// [`disarm_while_restores_decode`]; `hook` takes their length.
    pub fn while_restores_decode(hook: impl FnMut(usize) + 'static) {
        DECODING.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    /// Disarms the [`while_restores_decode`] hook of this thread.
    pub fn disarm_while_restores_decode() {
        DECODING.with(|slot| *slot.borrow_mut() = None);
    }

    /// Runs the [`while_restores_decode`] hook armed on this thread, if any,
    /// with `length`, the bytes of the piece or stream the restore holds.
    #[inline]
    pub fn run_while_restore_decodes(length: usize) {
        DECODING.with(|slot| {
            if let Some(hook) = slot.borrow_mut().as_mut() {
                hook(length);
            }
        });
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
