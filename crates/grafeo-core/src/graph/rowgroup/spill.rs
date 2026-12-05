//! Column spill (P8): a node property column leaves the heap under a memory
//! limit, as `LpgStore`'s spilled columns do, and comes back.
//!
//! A spill encodes each row group's column into cold chunks (`column`), a
//! vector of rows each, and hands their bytes to a [`ColumnSpill`]: the
//! engine writes them into a new spill file and maps it, so the store does
//! no file I/O. The column then holds cold chunks whose bytes are the
//! mapping's, and reads each row through the chunk's point view: queries,
//! vector search and the section writer of a checkpoint read the file, and
//! the column stays cold. A write to the column thaws it (#412 decision Q9):
//! the row group's column comes back into memory and lets go of its file. A
//! reload thaws every row group's column. The mapping goes, and with it the
//! file, when no chunk reads it any more: after a thaw, or when the store
//! is dropped.
//!
//! A row group's column with update chains is not spilled: a cold column
//! holds no chains, and the readers that must not see a write read the value
//! a chain kept. A collect that drops the chains lets the next spill take
//! it. A column whose chunks would have no point view (strings, values of
//! several kinds) is not spilled either: its first read would decode it
//! back onto the heap.
//!
//! A spill file is temporary: it holds a copy of what the column holds, and
//! a checkpoint writes the column's values into the database file as it
//! writes any column. After a crash the data comes from the database file
//! and its WAL, and the files a crash leaves are the engine's to remove.
//! Later (H3) the same chunks get block ids in the database file, which the
//! buffer manager reloads from there.

use bytes::Bytes;
use grafeo_common::types::PropertyKey;
use grafeo_common::utils::error::{Error, Result};
use parking_lot::RwLockUpgradableReadGuard;

use super::RowGroupStore;
use super::column::SpillPlan;

/// Where a spill writes a column's chunks: a file the engine writes and maps
/// (the store does no file I/O).
pub trait ColumnSpill: Send + Sync {
    /// Writes `bytes` into a new spill file and returns them as the file
    /// holds them, mapped. The returned bytes, and every slice of them, read
    /// the file until the last of them is dropped, which removes the file.
    ///
    /// # Errors
    ///
    /// Returns the error of creating, writing or mapping the file; nothing
    /// is left behind then.
    fn write(&self, bytes: &[u8]) -> std::io::Result<Bytes>;
}

/// The highest-numbered of `nodes` that holds a row.
fn append_group(nodes: &std::collections::BTreeMap<u64, super::NodeGroup>) -> Option<u64> {
    nodes
        .iter()
        .rev()
        // Versions on file hold rows, or they would have no chunks.
        .find(|(_, group)| {
            group
                .versions
                .get()
                .is_none_or(|versions| !versions.is_empty())
        })
        .map(|(number, _)| *number)
}

/// What a spill of a column did, over its row groups.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ColumnSpillReport {
    /// The row groups whose column went into a spill file of its own.
    pub spilled_groups: usize,
    /// The row groups whose column stayed in memory for its update chains.
    pub kept_with_chains: usize,
    /// The row groups whose column stayed in memory for a chunk without a
    /// point view.
    pub kept_unsupported: usize,
    /// The heap bytes the spilled columns held, less what their cold chunks
    /// hold on the heap (an estimate, as the store's memory figures are).
    pub freed_bytes: usize,
    /// The bytes written to spill files.
    pub file_bytes: usize,
}

impl RowGroupStore {
    /// Spills the node property column of `key` into files `spill` writes,
    /// a row group at a time (see the module docs): each row group's column
    /// that holds values, no update chains and only kinds with a point view
    /// goes into a file of its own, and reads from it from then on.
    ///
    /// Each row group is spilled under the store's upgradable lock, so no
    /// write changes the column between its encoding and the swap: the
    /// readers that hold the lock go on while its file is written, a writer
    /// waits for the file (and, the lock being fair, the readers after it
    /// wait too).
    ///
    /// # Errors
    ///
    /// Returns the error of writing a file (as [`Error::Io`]) or of encoding
    /// a value; the row groups spilled before it stay spilled, the others
    /// stay as they were. The report comes back either way, so a caller can
    /// count what the groups spilled before the error freed.
    pub fn spill_node_property_column(
        &self,
        key: &PropertyKey,
        spill: &dyn ColumnSpill,
    ) -> (ColumnSpillReport, Result<()>) {
        self.spill_node_property_column_of(key, spill, false)
    }

    /// [`spill_node_property_column`](Self::spill_node_property_column) of
    /// every row group but the newest ([`append_node_group`](Self::append_node_group)),
    /// which the next creates write into: spilling it would make the next
    /// write read the column back. What the memory limit spills (the vector
    /// consumer).
    ///
    /// # Errors
    ///
    /// As [`spill_node_property_column`](Self::spill_node_property_column).
    pub fn spill_node_property_column_but_newest(
        &self,
        key: &PropertyKey,
        spill: &dyn ColumnSpill,
    ) -> (ColumnSpillReport, Result<()>) {
        self.spill_node_property_column_of(key, spill, true)
    }

    /// The highest-numbered node row group that holds rows: where this
    /// store's next creates go. Each named graph has its own.
    #[must_use]
    pub fn append_node_group(&self) -> Option<u64> {
        append_group(&self.inner.read().nodes)
    }

    /// The spill of `key`'s column, the newest group's kept when
    /// `but_newest`. The report comes back with the error, so what the
    /// groups spilled before it still counts.
    fn spill_node_property_column_of(
        &self,
        key: &PropertyKey,
        spill: &dyn ColumnSpill,
        but_newest: bool,
    ) -> (ColumnSpillReport, Result<()>) {
        let mut report = ColumnSpillReport::default();
        let (key, groups) = {
            let inner = self.inner.read();
            let Some(key) = inner.keys.get_id(key.as_str()) else {
                return (report, Ok(()));
            };
            let newest = but_newest.then(|| append_group(&inner.nodes)).flatten();
            (
                key,
                inner
                    .nodes
                    .keys()
                    .copied()
                    .filter(|number| Some(*number) != newest)
                    .collect::<Vec<u64>>(),
            )
        };
        for number in groups {
            let inner = self.inner.upgradable_read();
            let Some(group) = inner.nodes.get(&number) else {
                continue;
            };
            let planned = match group.columns.plan_spill(key) {
                Ok(planned) => planned,
                Err(error) => return (report, Err(error)),
            };
            let chunks = match planned {
                SpillPlan::Nothing => continue,
                SpillPlan::Chained => {
                    report.kept_with_chains += 1;
                    continue;
                }
                SpillPlan::Unsupported => {
                    report.kept_unsupported += 1;
                    continue;
                }
                SpillPlan::Write(chunks) => chunks,
            };
            let mapped = match spill.write(&chunks.bytes) {
                Ok(mapped) => mapped,
                Err(error) => return (report, Err(Error::Io(error))),
            };
            let resident = chunks.resident;
            let file_bytes = chunks.bytes.len();
            let mut inner = RwLockUpgradableReadGuard::upgrade(inner);
            // Counted on its own: the writes' bracket closes first.
            inner.close_bracket();
            let thaws = inner.account.sink(grafeo_common::change::Table::Nodes);
            let Some(group) = inner.nodes.get_mut(&number) else {
                return (
                    report,
                    Err(Error::Internal("a spilled row group is gone".to_string())),
                );
            };
            let held = group.lines();
            let installed = group.columns.install_spill(key, chunks, &mapped, &thaws);
            let moved = group.lines();
            inner.account.moved(&held, &moved);
            inner.settle_tight();
            let after = match installed {
                Ok(after) => after,
                Err(error) => return (report, Err(error)),
            };
            report.spilled_groups += 1;
            report.file_bytes += file_bytes;
            report.freed_bytes += resident.saturating_sub(after);
        }
        (report, Ok(()))
    }

    /// The heap bytes a spill of the node property column of `key` would
    /// move to disk, over every row group: what
    /// [`spill_node_property_column`](Self::spill_node_property_column)
    /// frees, give or take the metadata of the chunks it keeps. A row
    /// group's column with update chains, or already spilled, counts none.
    #[must_use]
    pub fn node_property_column_spillable_bytes(&self, key: &PropertyKey) -> usize {
        self.spillable_bytes_of(key, false)
    }

    /// [`node_property_column_spillable_bytes`](Self::node_property_column_spillable_bytes)
    /// but the newest row group's: what
    /// [`spill_node_property_column_but_newest`](Self::spill_node_property_column_but_newest)
    /// frees.
    #[must_use]
    pub fn node_property_column_spillable_bytes_but_newest(&self, key: &PropertyKey) -> usize {
        self.spillable_bytes_of(key, true)
    }

    /// The spillable bytes of `key`'s column, the newest group's left out
    /// when `but_newest`.
    fn spillable_bytes_of(&self, key: &PropertyKey, but_newest: bool) -> usize {
        let inner = self.inner.read();
        let Some(key) = inner.keys.get_id(key.as_str()) else {
            return 0;
        };
        let newest = but_newest.then(|| append_group(&inner.nodes)).flatten();
        inner
            .nodes
            .iter()
            .filter(|(number, _)| Some(**number) != newest)
            .map(|(_, group)| group.columns.spillable_bytes(key))
            .sum()
    }

    /// Brings the spilled node property column of `key` back into memory in
    /// every row group, letting go of its files; returns whether a row group
    /// held it spilled.
    ///
    /// # Errors
    ///
    /// Returns a chunk's decode error; that row group's column then stays
    /// spilled, the ones reloaded before it stay reloaded.
    pub fn reload_node_property_column(&self, key: &PropertyKey) -> Result<bool> {
        let mut inner = self.inner.write();
        let Some(key) = inner.keys.get_id(key.as_str()) else {
            return Ok(false);
        };
        let mut reloaded = Ok(false);
        for group in inner.nodes.values_mut() {
            // A reload is a thaw, which the store's thaws count.
            match group.columns.reload(key) {
                Ok(was) => reloaded = reloaded.map(|before| before | was),
                Err(error) => {
                    reloaded = Err(error);
                    break;
                }
            }
        }
        inner.settle();
        reloaded
    }

    /// The keys of the node property columns some row group holds spilled,
    /// in key order.
    #[must_use]
    pub fn spilled_node_property_columns(&self) -> Vec<PropertyKey> {
        let inner = self.inner.read();
        let mut ids: Vec<u32> = inner
            .nodes
            .values()
            .flat_map(|group| group.columns.spilled_keys())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mut keys: Vec<PropertyKey> = ids
            .into_iter()
            .filter_map(|id| inner.keys.get_name(id))
            .map(|name| PropertyKey::new(name.as_str()))
            .collect();
        keys.sort_unstable();
        keys
    }
}

#[cfg(test)]
mod tests;
