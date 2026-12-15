//! History on the row-group store: what time travel reads (H2c, the
//! time-travel design).
//!
//! History is the versions snapshot isolation keeps (`versions`, `updates`),
//! kept longer: the engine collects at the older of its read horizon and the
//! start of the database's retention window, so a reader at any epoch from
//! there on reads what was committed then, through the same reads at a view
//! as a transaction's snapshot. Nothing here forks a read path: this module
//! holds what the store needs besides.
//!
//! - Whether the database keeps history ([`set_keeps_history`]): replay then
//!   keeps what a replayed value or label write replaces, stamped at its
//!   group's epoch, as an immediate write keeps it, so a crash keeps the
//!   history the log holds. Without it replay keeps nothing, as before.
//! - The floor ([`history_floor`]): the oldest epoch the store answers reads
//!   at, the newest horizon it was collected at (a collect drops what a
//!   reader before its horizon would read), or the one a load restored its
//!   history from.
//! - The history calls `LpgStore` answers with `temporal`, with its names
//!   (`node_property_history`, `node_property_history_for_key`,
//!   `edge_property_history`, `get_node_property_at_epoch`, and the
//!   [`GraphStore`](crate::graph::GraphStore) calls `get_node_history` and
//!   `get_edge_history`), answered from the versions the store holds.
//!
//! A version's epoch is the commit that wrote it. The oldest version of a
//! row starts at the epoch its create committed when the store still knows
//! it, else at the floor: what the row held before is not retained.
//!
//! [`set_keeps_history`]: RowGroupStore::set_keeps_history
//! [`history_floor`]: RowGroupStore::history_floor

use std::sync::atomic::Ordering;

use grafeo_common::types::{EdgeId, EpochId, NodeId, PropertyKey, Value};

use grafeo_common::change::{Before, superseded_bytes};

use super::column::Columns;
use super::residency::Missing;
use super::{ABSENT, Inner, PENDING, ROWS_PER_GROUP, Read, RowGroupStore, RowVersion};
use crate::graph::lpg::{Edge, Node};
use grafeo_common::utils::error::Result;

/// Whether `stamp` is a commit epoch (not absent, not a transaction's).
fn committed(stamp: u64) -> bool {
    stamp != ABSENT && stamp & PENDING == 0
}

/// The epochs a row's versions span as the store holds them: the first
/// epoch it vouches for (its create's, or the floor), the last epoch a
/// reader sees the row at (`None`: it is not deleted by a commit), and the
/// delete's epoch. `None` for a row no commit created.
fn span(version: RowVersion, floor: u64) -> Option<(u64, Option<u64>)> {
    if !committed(version.created) {
        return None;
    }
    let start = version.created.max(floor);
    let deleted = committed(version.deleted).then_some(version.deleted);
    if deleted.is_some_and(|deleted| deleted <= start) {
        return None;
    }
    Some((start, deleted))
}

/// The commit epochs of the writes a chain keeps a row's earlier state of,
/// from `stamps`, that lie after `start` and before `end` (the delete):
/// the epochs a new version of the row began at.
fn boundaries(start: u64, end: Option<u64>, stamps: impl Iterator<Item = u64>) -> Vec<u64> {
    let mut epochs: Vec<u64> = std::iter::once(start)
        .chain(stamps.filter(|stamp| {
            committed(*stamp) && *stamp > start && end.is_none_or(|end| *stamp < end)
        }))
        .collect();
    epochs.sort_unstable();
    epochs.dedup();
    epochs
}

impl Inner {
    /// The versions of key `key` of a row of `columns` whose versions span
    /// `start` to `end` (see [`span`]): each epoch a commit wrote the key at
    /// with the value it wrote, a removal as `Value::Null`, oldest first.
    /// The value the row held at `start` comes first unless it had none.
    fn key_history(
        columns: &Columns,
        key: u32,
        row: usize,
        start: u64,
        end: Option<u64>,
    ) -> std::result::Result<Vec<(EpochId, Value)>, Missing> {
        let epochs = boundaries(start, end, columns.kept(key, row).map(|(stamp, _)| stamp));
        let mut versions = Vec::with_capacity(epochs.len());
        for epoch in epochs {
            match columns.get_at(key, row, Read::At(epoch))? {
                Some(value) => versions.push((EpochId::new(epoch), value)),
                None if epoch == start => {}
                None => versions.push((EpochId::new(epoch), Value::Null)),
            }
        }
        Ok(versions)
    }

    /// Every key's versions of a row of `columns` (see
    /// [`key_history`](Self::key_history)), keys by name ascending; a key
    /// with no version is left out.
    fn row_history(
        &self,
        columns: &Columns,
        row: usize,
        start: u64,
        end: Option<u64>,
    ) -> std::result::Result<Vec<(PropertyKey, Vec<(EpochId, Value)>)>, Missing> {
        let mut history: Vec<(PropertyKey, Vec<(EpochId, Value)>)> = Vec::new();
        for key in columns.keys() {
            let Some(name) = self.keys.get_name(key) else {
                continue;
            };
            let versions = Self::key_history(columns, key, row, start, end)?;
            if !versions.is_empty() {
                history.push((PropertyKey::new(name.as_str()), versions));
            }
        }
        history.sort_by(|(a, _), (b, _)| a.cmp(b));
        Ok(history)
    }
}

impl RowGroupStore {
    /// Sets whether the database keeps history (a retention window is set),
    /// for this store and its named graphs, and for the graphs created in it
    /// from now on: with it, replay keeps what a value or label write
    /// replaces, stamped at its group's epoch, so the versions a crash
    /// leaves in the log stay readable after the reopen; without, replay
    /// keeps nothing (no reader runs during recovery).
    pub fn set_keeps_history(&self, keeps: bool) {
        self.history.store(keeps, Ordering::Release);
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.set_keeps_history(keeps);
            }
        }
    }

    /// Whether the store keeps history (see
    /// [`set_keeps_history`](Self::set_keeps_history)).
    #[must_use]
    pub fn keeps_history(&self) -> bool {
        self.history.load(Ordering::Acquire)
    }

    /// The oldest epoch the store answers reads at: the newest horizon it
    /// was collected at, or the one its history was loaded from. A read at
    /// an earlier epoch may miss what a collect dropped, so the engine
    /// refuses it.
    #[must_use]
    pub fn history_floor(&self) -> EpochId {
        EpochId::new(self.floor.load(Ordering::Acquire))
    }

    /// Moves the floor of this store and its named graphs to `floor` when it
    /// is later (see [`history_floor`](Self::history_floor)): what a load
    /// does with the epoch the file's history starts at.
    pub fn set_history_floor(&self, floor: EpochId) {
        self.floor.fetch_max(floor.as_u64(), Ordering::AcqRel);
        self.collected_at
            .fetch_max(floor.as_u64(), Ordering::Relaxed);
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.set_history_floor(floor);
            }
        }
    }

    /// What this store and its named graphs keep of committed state that commits replaced, as
    /// `(epoch, bytes)` per replacing commit, unordered: the values and labels its update chains
    /// keep and the rows deletes took out, each measured as a transaction's before-image is
    /// ([`superseded_bytes`]). What a load restored and
    /// what replay kept alike: the history retention limit counts it once an open is done.
    ///
    /// # Errors
    ///
    /// Fails when a part it reads is on file and cannot be loaded.
    pub fn kept_superseded(&self) -> Result<Vec<(u64, usize)>> {
        let mut kept = self.read_with(Inner::kept_superseded)?;
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                kept.extend(graph.kept_superseded()?);
            }
        }
        Ok(kept)
    }

    /// Notes a collect at `horizon`: the floor moves to it.
    pub(super) fn note_floor(&self, horizon: EpochId) {
        self.floor.fetch_max(horizon.as_u64(), Ordering::AcqRel);
    }

    /// The value of `key` of node `id` as a reader at `epoch` sees it, as
    /// `LpgStore::get_node_property_at_epoch` returns it: `None` when the
    /// node had no such value then, or no reader at `epoch` sees the node.
    ///
    /// # Errors
    ///
    /// Fails when a part it reads is on file and cannot be loaded.
    pub fn get_node_property_at_epoch(
        &self,
        id: NodeId,
        key: &PropertyKey,
        epoch: EpochId,
    ) -> grafeo_common::utils::error::Result<Option<Value>> {
        self.read_with(|inner| inner.node_value_at(id.as_u64(), key.as_str(), Read::at(epoch)))
    }

    /// The versions of every property of node `id`, as
    /// `LpgStore::node_property_history` lists them: per key (by name,
    /// ascending) each epoch a commit wrote it at with the value it wrote,
    /// a removal as `Value::Null`, oldest first; the first version at the
    /// epoch the node was created, or at the floor when that is later (see
    /// the module docs). Empty for a node no commit created.
    ///
    /// # Errors
    ///
    /// A part of the node on file that the store cannot read (see
    /// `read_with`).
    pub fn node_property_history(
        &self,
        id: NodeId,
    ) -> Result<Vec<(PropertyKey, Vec<(EpochId, Value)>)>> {
        let floor = self.floor.load(Ordering::Acquire);
        self.read_with(|inner| {
            let Some((group, row)) = inner.node(id.as_u64())? else {
                return Ok(Vec::new());
            };
            let Some((start, end)) = span(group.version(row)?, floor) else {
                return Ok(Vec::new());
            };
            inner.row_history(&group.columns, row, start, end)
        })
    }

    /// The versions of property `key` of node `id` (see
    /// [`node_property_history`](Self::node_property_history)).
    ///
    /// # Errors
    ///
    /// As [`node_property_history`](Self::node_property_history).
    pub fn node_property_history_for_key(
        &self,
        id: NodeId,
        key: &str,
    ) -> Result<Vec<(EpochId, Value)>> {
        let floor = self.floor.load(Ordering::Acquire);
        self.read_with(|inner| {
            let (Some((group, row)), Some(key)) =
                (inner.node(id.as_u64())?, inner.keys.get_id(key))
            else {
                return Ok(Vec::new());
            };
            let Some((start, end)) = span(group.version(row)?, floor) else {
                return Ok(Vec::new());
            };
            Inner::key_history(&group.columns, key, row, start, end)
        })
    }

    /// The versions of every property of edge `id` (see
    /// [`node_property_history`](Self::node_property_history)).
    ///
    /// # Errors
    ///
    /// As [`node_property_history`](Self::node_property_history).
    pub fn edge_property_history(
        &self,
        id: EdgeId,
    ) -> Result<Vec<(PropertyKey, Vec<(EpochId, Value)>)>> {
        let floor = self.floor.load(Ordering::Acquire);
        self.read_with(|inner| {
            let Some((group, row)) = inner.edge(id.as_u64())? else {
                return Ok(Vec::new());
            };
            let Some((start, end)) = span(group.version(row)?, floor) else {
                return Ok(Vec::new());
            };
            inner.row_history(&group.columns, row, start, end)
        })
    }

    /// The versions of node `id`, newest first, as
    /// [`GraphStore::get_node_history`](crate::graph::GraphStore::get_node_history)
    /// lists them: each the epoch a commit made it at (the create, or a
    /// write of a value or a label), the epoch the next one or the delete
    /// ended it at (`None` for the version a reader sees now), and the node
    /// as a reader at its first epoch sees it.
    pub(super) fn node_versions(
        &self,
        id: NodeId,
    ) -> Result<Vec<(EpochId, Option<EpochId>, Node)>> {
        let floor = self.floor.load(Ordering::Acquire);
        self.read_with(|inner| {
            let Some((group, row)) = inner.node(id.as_u64())? else {
                return Ok(Vec::new());
            };
            let Some((start, end)) = span(group.version(row)?, floor) else {
                return Ok(Vec::new());
            };
            let stamps = group
                .columns
                .keys()
                .flat_map(|key| group.columns.kept(key, row).map(|(stamp, _)| stamp))
                .chain(
                    group
                        .label_updates
                        .kept_stamped(row)
                        .map(|(stamp, _)| stamp),
                );
            let epochs = boundaries(start, end, stamps);
            versions(&epochs, end, |epoch| {
                inner.read_node(id.as_u64(), Read::At(epoch))
            })
        })
    }

    /// The versions of edge `id`, newest first (see
    /// [`node_versions`](Self::node_versions)): a write of a value begins a
    /// version.
    pub(super) fn edge_versions(
        &self,
        id: EdgeId,
    ) -> Result<Vec<(EpochId, Option<EpochId>, Edge)>> {
        let floor = self.floor.load(Ordering::Acquire);
        self.read_with(|inner| {
            let Some((group, row)) = inner.edge(id.as_u64())? else {
                return Ok(Vec::new());
            };
            let Some((start, end)) = span(group.version(row)?, floor) else {
                return Ok(Vec::new());
            };
            let stamps = group
                .columns
                .keys()
                .flat_map(|key| group.columns.kept(key, row).map(|(stamp, _)| stamp));
            let epochs = boundaries(start, end, stamps);
            versions(&epochs, end, |epoch| {
                inner.read_edge(id.as_u64(), Read::At(epoch))
            })
        })
    }
}

/// The versions that begin at `epochs` (ascending) and the last of which
/// ends at `end`, newest first, each read at its first epoch by `read`.
fn versions<T>(
    epochs: &[u64],
    end: Option<u64>,
    read: impl Fn(u64) -> std::result::Result<Option<T>, Missing>,
) -> std::result::Result<Vec<(EpochId, Option<EpochId>, T)>, Missing> {
    let mut versions = Vec::with_capacity(epochs.len());
    for (index, epoch) in epochs.iter().enumerate() {
        let until = epochs.get(index + 1).copied().or(end).map(EpochId::new);
        if let Some(entity) = read(*epoch)? {
            versions.push((EpochId::new(*epoch), until, entity));
        }
    }
    versions.reverse();
    Ok(versions)
}

#[cfg(test)]
mod tests;

impl Inner {
    /// See [`RowGroupStore::kept_superseded`]: this graph's alone.
    fn kept_superseded(&self) -> std::result::Result<Vec<(u64, usize)>, Missing> {
        let mut kept = Vec::new();
        let mut add = |stamp: u64, before: Before| {
            if committed(stamp) {
                let bytes = superseded_bytes(&before);
                if bytes > 0 {
                    kept.push((stamp, bytes));
                }
            }
        };
        for (index, group) in self.node_groups() {
            for (_, stamp, value) in group.columns.stamped_kept() {
                add(stamp, Before::Value(value.clone()));
            }
            for (_, stamp, ids) in group.label_updates.stamped() {
                add(stamp, Before::Labels(self.label_names(ids)));
            }
            // Versions on file keep the deletes a history keeps too: they load. But only a group
            // read with its history has any in the file.
            if !group.versions.is_resident() && group.whole.is_none() {
                continue;
            }
            let versions = group.versions()?;
            for (row, deleted) in versions.deleted_rows() {
                // A row its own commit created replaced no committed state (the ledger counts
                // such a write as 0, and a checkpoint leaves the row out); replay rebuilds it.
                if deleted <= versions.get(row).created {
                    continue;
                }
                if let Some(image) = self.node_image(index * ROWS_PER_GROUP + row as u64)? {
                    add(deleted, Before::Node(Box::new(image)));
                }
            }
        }
        for (index, group) in self.edge_groups() {
            for (_, stamp, value) in group.columns.stamped_kept() {
                add(stamp, Before::Value(value.clone()));
            }
            if !group.versions.is_resident() && group.whole.is_none() {
                continue;
            }
            let versions = group.versions()?;
            for (row, deleted) in versions.deleted_rows() {
                // A row its own commit created replaced no committed state (the ledger counts
                // such a write as 0, and a checkpoint leaves the row out); replay rebuilds it.
                if deleted <= versions.get(row).created {
                    continue;
                }
                if let Some(image) = self.edge_image(index * ROWS_PER_GROUP + row as u64)? {
                    add(deleted, Before::Edge(Box::new(image)));
                }
            }
        }
        Ok(kept)
    }
}
