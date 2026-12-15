//! A store's lock. A debug build counts the guards each thread holds, so the
//! eviction cycle can check that it never reclaims on a thread that holds one
//! (`reclaim`): a store's lock taken again by its own thread is never granted.

#[cfg(debug_assertions)]
use std::cell::Cell;
use std::ops::{Deref, DerefMut};

use parking_lot::{RwLock, RwLockReadGuard, RwLockUpgradableReadGuard, RwLockWriteGuard};

#[cfg(debug_assertions)]
thread_local! {
    /// The store guards this thread holds.
    static HELD: Cell<usize> = const { Cell::new(0) };
}

/// The store guards this thread holds (counted in a debug build only).
#[cfg(debug_assertions)]
pub(super) fn guards_held() -> usize {
    HELD.with(Cell::get)
}

/// A store's lock: a `parking_lot` lock whose guards a debug build counts.
#[derive(Default)]
pub(super) struct StoreLock<T>(RwLock<T>);

/// One counted guard.
struct Count;

impl Count {
    fn new() -> Self {
        #[cfg(debug_assertions)]
        HELD.with(|held| held.set(held.get() + 1));
        Self
    }
}

#[cfg(debug_assertions)]
impl Drop for Count {
    fn drop(&mut self) {
        HELD.with(|held| held.set(held.get() - 1));
    }
}

/// A guard of a [`StoreLock`].
pub(super) struct Held<G> {
    guard: G,
    _count: Count,
}

impl<G> Held<G> {
    fn new(guard: G) -> Self {
        Self {
            guard,
            _count: Count::new(),
        }
    }
}

impl<G: Deref> Deref for Held<G> {
    type Target = G::Target;

    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl<G: DerefMut> DerefMut for Held<G> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl<'a, T> Held<RwLockWriteGuard<'a, T>> {
    /// Releases the lock to the thread that waits longest for it.
    pub(super) fn unlock_fair(self) {
        RwLockWriteGuard::unlock_fair(self.guard);
    }

    /// The upgradable guard, without releasing the lock: reads go on, and no write comes in
    /// between.
    pub(super) fn step_down(self) -> Held<RwLockUpgradableReadGuard<'a, T>> {
        Held {
            guard: RwLockWriteGuard::downgrade_to_upgradable(self.guard),
            _count: self._count,
        }
    }
}

impl<'a, T> Held<RwLockUpgradableReadGuard<'a, T>> {
    /// The write guard, without releasing the lock.
    pub(super) fn upgrade(self) -> Held<RwLockWriteGuard<'a, T>> {
        Held {
            guard: RwLockUpgradableReadGuard::upgrade(self.guard),
            _count: self._count,
        }
    }
}

impl<T> StoreLock<T> {
    pub(super) fn read(&self) -> Held<RwLockReadGuard<'_, T>> {
        Held::new(self.0.read())
    }

    pub(super) fn write(&self) -> Held<RwLockWriteGuard<'_, T>> {
        Held::new(self.0.write())
    }

    pub(super) fn upgradable_read(&self) -> Held<RwLockUpgradableReadGuard<'_, T>> {
        Held::new(self.0.upgradable_read())
    }

    pub(super) fn into_inner(self) -> T {
        self.0.into_inner()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for StoreLock<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}
