//! The background reclamation of deleted rows for a database without a checkpoint thread
//! (#660): an in-memory database, or a file one with no automatic checkpoint.
//!
//! A collect leaves the data of deleted rows waiting; past half the reclamation bound the
//! store's ledger calls its waker once, and this thread reclaims every waiting row. The thread
//! starts the first time it is woken, so a database that never deletes that much runs none.
//! It is owned by the open database, joined by `close()` (and so by every drop), and the
//! ledger's waker holds it weakly. A file database with a checkpoint thread reclaims there
//! instead; wasm32 has no threads and reclaims a slice on each commit past half.

use std::sync::{Arc, Weak};
use std::thread::JoinHandle;

use grafeo_core::graph::rowgroup::{ReclaimBudget, ReclaimCause, RowGroupStore};
use parking_lot::{Condvar, Mutex};

/// The reclaim thread of a database, started the first time it is woken.
#[derive(Default)]
pub(super) struct ReclaimTask {
    lazy: Arc<Lazy>,
}

#[derive(Default)]
struct Lazy {
    wake: Mutex<Wake>,
    condvar: Condvar,
    /// The thread, once started; taken by `stop`.
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// What the thread waits for, under the lock it checks it with: a wake is never lost between
/// the check and the wait.
#[derive(Default)]
struct Wake {
    /// The store whose ledger passed half its bound.
    pending: Option<Weak<RowGroupStore>>,
    /// The thread is to exit, and wakes do nothing: `stop()` was called, and
    /// no [`waker`](ReclaimTask::waker) was taken since.
    shutdown: bool,
    /// The hold of `GrafeoDB::hold_reclaim_task`.
    #[cfg(feature = "testing-reclaim")]
    held: bool,
}

impl Lazy {
    /// Asks for a reclamation of `root`, starting the thread the first time.
    fn wake(self: &Arc<Self>, root: Weak<RowGroupStore>) {
        {
            let mut wake = self.wake.lock();
            if wake.shutdown {
                return;
            }
            wake.pending = Some(root);
        }
        self.condvar.notify_one();
        let mut thread = self.thread.lock();
        // A `stop` since the check above took no handle: start nothing.
        if thread.is_none() && !self.wake.lock().shutdown {
            let lazy = Arc::clone(self);
            *thread = Some(
                std::thread::Builder::new()
                    .name("grafeo-reclaim".to_string())
                    .spawn(move || lazy.run())
                    .expect("failed to spawn the reclaim thread"),
            );
        }
    }

    fn run(&self) {
        loop {
            let root = {
                let mut wake = self.wake.lock();
                loop {
                    if wake.shutdown {
                        return;
                    }
                    #[cfg(feature = "testing-reclaim")]
                    let held = wake.held;
                    #[cfg(not(feature = "testing-reclaim"))]
                    let held = false;
                    if !held && let Some(root) = wake.pending.take() {
                        break root;
                    }
                    self.condvar.wait(&mut wake);
                }
            };
            grafeo_common::testing::pause::maybe_pause("reclaim_task:before_reclaim");
            if let Some(root) = root.upgrade() {
                root.reclaim(ReclaimBudget::All, ReclaimCause::Task);
            }
        }
    }
}

impl ReclaimTask {
    /// What the ledger of `root` calls past half its bound; taking it makes a
    /// stopped task take wakes again (the checkpoint triggers were turned off).
    pub(super) fn waker(&self, root: &Arc<RowGroupStore>) -> Arc<dyn Fn() + Send + Sync> {
        self.lazy.wake.lock().shutdown = false;
        let lazy = Arc::downgrade(&self.lazy);
        let root = Arc::downgrade(root);
        Arc::new(move || {
            if let Some(lazy) = lazy.upgrade() {
                lazy.wake(Weak::clone(&root));
            }
        })
    }

    /// Stops the thread and joins it, after the reclamation it runs, if any; later wakes do
    /// nothing until a [`waker`](Self::waker) is taken again.
    pub(super) fn stop(&self) {
        self.lazy.wake.lock().shutdown = true;
        self.lazy.condvar.notify_all();
        let thread = self.lazy.thread.lock().take();
        // A thread that panicked has stopped as well.
        if let Some(thread) = thread {
            let _ = thread.join();
        }
    }

    /// Whether the thread was started.
    #[cfg(any(
        feature = "testing-reclaim",
        all(
            test,
            feature = "gql",
            feature = "grafeo-file",
            feature = "testing-crash-injection"
        )
    ))]
    pub(super) fn is_started(&self) -> bool {
        self.lazy.thread.lock().is_some()
    }

    /// Holds the thread before its next reclamation until the returned guard drops.
    #[cfg(feature = "testing-reclaim")]
    pub(super) fn hold(&self) -> Hold {
        self.lazy.wake.lock().held = true;
        Hold(Arc::clone(&self.lazy))
    }
}

impl Drop for ReclaimTask {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The hold of [`ReclaimTask::hold`]: the thread reclaims again once it drops.
#[cfg(feature = "testing-reclaim")]
pub(super) struct Hold(Arc<Lazy>);

#[cfg(feature = "testing-reclaim")]
impl Drop for Hold {
    fn drop(&mut self) {
        self.0.wake.lock().held = false;
        self.0.condvar.notify_all();
    }
}
