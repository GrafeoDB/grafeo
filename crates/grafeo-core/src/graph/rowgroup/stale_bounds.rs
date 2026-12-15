//! A column bound with a stale side, rebuilt once a check needed it.
//!
//! A write that moves a column's extreme inward, or takes it out, leaves
//! that side of the bound stale: it prunes nothing until a collect rebuilds
//! it (`Hot::rebuild_stale_bound`). A collect runs after writes, so after
//! one such write and then only reads, none would come, and every range
//! past the old extreme would read the whole column again.
//!
//! So the check asks: one that a stale side kept from an answer notes it in
//! its store and in the ledger a root shares with its named graphs. The
//! engine looks at the ledger's note at each reader's end (one load) and
//! then calls [`RowGroupStore::collect_stale_bounds`], which drops what the
//! stores that asked keep of older values
//! ([`collect_kept`](RowGroupStore::collect_kept), no whole collect: a read
//! takes no row out), once the horizon reached the epoch of the request:
//! earlier, the side would stay stale. So the end of an older reader rebuilds
//! what was asked for while it ran, and a history window costs one such
//! collect per request, not one per commit.
//!
//! A row group with a stale side always lists a vector (`Inner::list`), so
//! the collect finds it: a write lists what it kept or stamped, and a replay
//! that keeps nothing lists the vector whose write left a side stale.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use grafeo_common::change::{DataOp, Table};
use grafeo_common::types::EpochId;

use super::{Inner, RowGroupStore, locate};

/// What a store notes about its stale bounds.
#[derive(Debug, Default)]
pub(super) struct StaleBounds {
    /// One past the store's epoch when a check first met a stale side since
    /// a collect last answered one, 0 with no request open. The first, not
    /// the last: checks between commits would keep moving it out of the
    /// horizon's reach.
    asked: AtomicU64,
    /// An undo ran since the last collect: it may leave a side stale without
    /// moving the horizon.
    undone: AtomicBool,
}

impl StaleBounds {
    /// Notes an undo, with the store's lock held.
    pub(super) fn note_undo(&self) {
        self.undone.store(true, Ordering::Release);
    }

    /// Notes a collect, of a store's older values at least, at `horizon`,
    /// with the store's lock held.
    pub(super) fn note_collect(&self, horizon: EpochId) {
        let _ = self
            .asked
            .try_update(Ordering::AcqRel, Ordering::Acquire, |asked| {
                (asked <= horizon.as_u64().saturating_add(1)).then_some(0)
            });
        self.undone.store(false, Ordering::Release);
    }

    /// The epoch of the open request, if any.
    fn asked(&self) -> Option<u64> {
        self.asked.load(Ordering::Acquire).checked_sub(1)
    }
}

impl Inner {
    /// The vector `op` wrote, when it wrote a value and its column's bound
    /// has a stale side now.
    pub(super) fn left_stale(&self, op: &DataOp) -> Option<(Table, u64)> {
        let (table, raw, key) =
            match op {
                DataOp::SetNodeProperty { id, key, .. }
                | DataOp::RemoveNodeProperty { id, key } => (Table::Nodes, id.as_u64(), key),
                DataOp::SetEdgeProperty { id, key, .. }
                | DataOp::RemoveEdgeProperty { id, key } => (Table::Edges, id.as_u64(), key),
                _ => return None,
            };
        let key = self.keys.get_id(key.as_str())?;
        let (group, _) = locate(raw);
        let columns = match table {
            Table::Nodes => &self.nodes.get(&group)?.columns,
            Table::Edges => &self.edges.get(&group)?.columns,
        };
        columns.has_stale_bound(key).then_some((table, raw))
    }
}

impl RowGroupStore {
    /// Notes that a stale side kept a check from an answer.
    pub(super) fn ask_for_bounds(&self) {
        self.stale_bounds
            .asked
            .compare_exchange(
                0,
                self.current_epoch().as_u64() + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .ok();
        self.ledger.stale_bound.store(true, Ordering::Release);
    }

    /// Whether a check of this store or a named graph of it met a stale side
    /// that [`collect_stale_bounds`](Self::collect_stale_bounds) has not
    /// seen to: for a look at each reader's end that holds no store.
    #[doc(hidden)]
    #[must_use]
    pub fn stale_bound_asked(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.ledger.stale_bound)
    }

    /// Drops the older values kept in this store and in each named graph of it
    /// where a check met a column bound with a stale side, at `horizon` (see
    /// [`collect_kept`](Self::collect_kept)), so the next check finds it
    /// rebuilt. Each only when that can rebuild it: the horizon reached the
    /// request's epoch and passed the store's floor, or an undo ran since the
    /// last collect. Otherwise the request stays open, and the end of the
    /// reader that holds the horizon back answers it. Returns how many stores
    /// it did so for.
    ///
    /// Called with no guard of a store held: a collect takes the lock.
    #[doc(hidden)]
    pub fn collect_stale_bounds(&self, horizon: EpochId) -> usize {
        #[cfg(debug_assertions)]
        debug_assert_eq!(
            super::lock::guards_held(),
            0,
            "a reader's end holds a store's lock"
        );
        // Taken before the stores' requests are read: a check meanwhile sets
        // it again.
        if !self.ledger.stale_bound.swap(false, Ordering::AcqRel) {
            return 0;
        }
        let graphs = self.listing_graphs();
        let mut collected = 0;
        for store in std::iter::once(self).chain(graphs.iter().map(|graph| &**graph)) {
            let bounds = &store.stale_bounds;
            let Some(asked) = bounds.asked().filter(|_| store.has_listed()) else {
                continue;
            };
            let reached = horizon.as_u64() >= asked && horizon > store.history_floor();
            if reached || bounds.undone.load(Ordering::Acquire) {
                store.collect_kept(horizon);
                collected += 1;
            }
            if bounds.asked().is_some() {
                self.ledger.stale_bound.store(true, Ordering::Release);
            }
        }
        collected
    }

    /// The row groups that hold a bound with a stale side and list no
    /// vector, which no collect would find: none, ever.
    #[cfg(test)]
    pub(crate) fn unlisted_stale_bounds(&self) -> Vec<(Table, u64)> {
        let inner = self.inner.read();
        let nodes = inner
            .nodes
            .iter()
            .filter(|(_, group)| group.listed == 0 && group.columns.any_stale_bound())
            .map(|(index, _)| (Table::Nodes, *index));
        let edges = inner
            .edges
            .iter()
            .filter(|(_, group)| group.listed == 0 && group.columns.any_stale_bound())
            .map(|(index, _)| (Table::Edges, *index));
        nodes.chain(edges).collect()
    }
}

#[cfg(test)]
mod tests;
