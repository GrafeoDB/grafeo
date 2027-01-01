//! A session as callers hold it: a slot the database's `close()` takes (#712).
//!
//! What a session holds of its database (its stores, catalog, logs and caches) lives in a
//! [`SessionInner`] inside a slot. The open database lists every slot it hands out, weakly,
//! and `close()` takes each one, so what the session held goes with the close however long the
//! caller keeps the [`Session`]; its later calls fail with `GRAFEO-T007`. A slot is made only by
//! [`Slots::register_session`], so none can escape the list.
//!
//! A session runs one call at a time (ISO/IEC 39075, 4.5.1): each takes the session's turn, which
//! the same thread can take again. Its fields hold the state of the running statement (its
//! transaction, graph and epoch), which another thread's call must not read.
//!
//! Lock order: a call takes the turn, then its slot's read guard, and holds both until it is done;
//! a pull of a stream in a transaction takes the turn, then the stream's lock. `close()` first takes
//! the database's open state and lets go of that lock, so no new statement starts; then it takes
//! each slot's write lock, which waits for the call in flight on that slot, if any; then it persists.
//! It never takes a turn, and a call never waits on the open state's lock. A caller's iterator is
//! collected before either lock is taken; a procedure runs under both.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Weak};

use grafeo_common::utils::error::{Error, Result, TransactionError};
use parking_lot::{
    Mutex, RecursiveRwLock, RecursiveRwLockReadGuard, RecursiveRwLockWriteGuard, ReentrantMutex,
    ReentrantMutexGuard,
};

use grafeo_core::execution::operators::Operator;
#[cfg(feature = "gql")]
use grafeo_core::execution::operators::OperatorResult;

use super::SessionInner;

/// A session's slot: `None` once `close()` took it.
type SessionSlot = RecursiveRwLock<Option<SessionInner>>;

/// The slots an open database handed out, listed weakly: a dropped session leaves only a dead
/// entry, swept as the list grows.
#[derive(Default)]
pub(crate) struct Slots {
    sessions: Mutex<Listed<SessionSlot>>,
    streams: Mutex<Listed<StreamSlot>>,
}

/// The listed slots of one kind, and the length at which the dead ones are swept next.
struct Listed<T> {
    slots: Vec<Weak<T>>,
    sweep_at: usize,
}

impl<T> Default for Listed<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            sweep_at: 0,
        }
    }
}

impl<T> Listed<T> {
    /// Lists `slot`, first sweeping the dead entries once the list has doubled since the last
    /// sweep.
    fn push(&mut self, slot: &Arc<T>) {
        if self.slots.len() >= self.sweep_at.max(FIRST_SWEEP) {
            self.slots.retain(|weak| weak.strong_count() > 0);
            self.sweep_at = 2 * self.slots.len();
        }
        self.slots.push(Arc::downgrade(slot));
    }
}

/// An open stream's operators: `None` once `close()` took them.
type StreamSlot = Mutex<Option<Box<dyn Operator>>>;

/// The operators of an open stream, in a slot the database's `close()` empties: what they
/// read (the stores, an operator's buffers) goes with the close, and the stream's next pull
/// fails with `GRAFEO-T007`. Made only by [`Slots::register_stream`].
#[cfg(feature = "gql")]
pub(crate) struct OperatorSlot {
    slot: Arc<StreamSlot>,
    /// The turn of the session whose transaction the stream reads: each pull takes it.
    pub(crate) turn: Option<Arc<ReentrantMutex<()>>>,
}

#[cfg(feature = "gql")]
impl OperatorSlot {
    /// The next chunk of the stream's operators; `None` once the database is closed.
    pub(crate) fn next(&self) -> Option<OperatorResult> {
        let _turn = self.turn.as_ref().map(|turn| turn.lock());
        self.slot.lock().as_mut().map(|operator| operator.next())
    }
}

/// The length below which the list is never swept.
const FIRST_SWEEP: usize = 64;

impl Slots {
    /// A session over `inner`, listed so `close()` takes it: the one way to make a session's
    /// slot.
    pub(crate) fn register_session(&self, inner: SessionInner) -> Session {
        let identity = Arc::clone(&inner.identity);
        let slot = Arc::new(RecursiveRwLock::new(Some(inner)));
        self.sessions.lock().push(&slot);
        Session {
            slot,
            turn: Arc::default(),
            identity,
        }
    }

    /// Takes every listed slot: each waits for the statement in flight on it, and what the
    /// session held drops (an open transaction rolls back). Called by `close()` once the open
    /// state is taken, so no slot is listed after it.
    pub(crate) fn revoke(&self) {
        let sessions = std::mem::take(&mut self.sessions.lock().slots);
        for weak in sessions {
            if let Some(slot) = weak.upgrade() {
                let taken = slot.write().take();
                drop(taken);
            }
        }
        // A stream's lock waits for the pull in flight on it.
        let streams = std::mem::take(&mut self.streams.lock().slots);
        for weak in streams {
            if let Some(slot) = weak.upgrade() {
                let taken = slot.lock().take();
                drop(taken);
            }
        }
    }

    /// A slot holding a stream's `operator`, listed so `close()` empties it: the one way to
    /// make an [`OperatorSlot`].
    #[cfg(feature = "gql")]
    pub(crate) fn register_stream(&self, operator: Box<dyn Operator>) -> OperatorSlot {
        let slot = Arc::new(Mutex::new(Some(operator)));
        self.streams.lock().push(&slot);
        OperatorSlot { slot, turn: None }
    }
}

/// Your handle to the database - execute queries and manage transactions.
///
/// Get one from [`GrafeoDB::session()`](crate::GrafeoDB::session). Each session
/// tracks its own transaction state, so you can have multiple concurrent
/// sessions without them interfering.
///
/// A session runs one call at a time: threads that share one wait for each other, so give each
/// thread its own. A [`Procedure`](crate::procedures::Procedure) may use the session that calls it,
/// but must not wait for another thread that uses that session: neither would ever go on.
pub struct Session {
    slot: Arc<SessionSlot>,
    /// Held by the call that runs (see the module's lock order).
    pub(super) turn: Arc<ReentrantMutex<()>>,
    /// Who the session runs as: not data of the database, so it answers after `close()`.
    pub(super) identity: Arc<crate::auth::Identity>,
}

impl Session {
    /// A session of a closed database: every call fails with `GRAFEO-T007`.
    pub(crate) fn closed() -> Self {
        Self {
            slot: Arc::new(RecursiveRwLock::new(None)),
            turn: Arc::default(),
            identity: Arc::new(crate::auth::Identity::anonymous()),
        }
    }

    /// The session's state for one call, in its turn; `GRAFEO-T007` once the database is closed.
    pub(crate) fn inner(&self) -> Result<impl Deref<Target = SessionInner>> {
        let turn = self.turn.lock();
        // Recursive: a call inside a call must not wait for a `close()` that waits for the outer.
        RecursiveRwLockReadGuard::try_map(self.slot.read(), Option::as_ref)
            .map(|state| InTurn { state, _turn: turn })
            .map_err(|_| closed())
    }

    /// [`inner`](Self::inner), for a call that changes the session.
    pub(crate) fn inner_mut(&self) -> Result<impl DerefMut<Target = SessionInner>> {
        let turn = self.turn.lock();
        RecursiveRwLockWriteGuard::try_map(self.slot.write(), Option::as_mut)
            .map(|state| InTurn { state, _turn: turn })
            .map_err(|_| closed())
    }
}

/// A session's state while a call holds the session's turn. The state is let go of first.
struct InTurn<'a, G> {
    state: G,
    _turn: ReentrantMutexGuard<'a, ()>,
}

impl<G: Deref> Deref for InTurn<'_, G> {
    type Target = G::Target;

    fn deref(&self) -> &G::Target {
        &self.state
    }
}

impl<G: DerefMut> DerefMut for InTurn<'_, G> {
    fn deref_mut(&mut self) -> &mut G::Target {
        &mut self.state
    }
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("closed", &self.slot.read().is_none())
            .finish_non_exhaustive()
    }
}

/// The closed-database error.
fn closed() -> Error {
    Error::Transaction(TransactionError::DatabaseClosed)
}
