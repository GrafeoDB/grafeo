//! The row-group store: one graph's nodes and edges as tables of row groups
//! (workstream H, masterplan X1 and 6.5), the store the engine holds its
//! graphs in (since 0.6.0, which deleted `LpgStore`).
//!
//! Row group `k` of a table holds the ids `[k * 65,536, (k + 1) * 65,536)`,
//! the rows of the file's row groups, and is created when its first row is.
//! In a row group:
//!
//! - each row's version: who created the row and who deleted it, each a
//!   transaction not committed yet or a commit epoch, kept per vector of
//!   2,048 rows and collapsed to one bit per row once no reader can tell
//!   the rows' versions apart (`versions`,
//!   [`RowGroupStore::collect`](crate::graph::rowgroup::RowGroupStore::collect));
//! - one column per property key: a typed vector with presence bits
//!   (`column`), holding each row's newest value;
//! - for nodes, one bitmap of rows per label (FD5 in memory) and the nodes'
//!   outgoing and incoming edges, each node's sorted by edge type and other
//!   node, with a hot delta for the edges added since (FD6 in memory,
//!   `adjacency`); a store built without backward edges
//!   ([`RowGroupStore::with_backward_edges`](crate::graph::rowgroup::RowGroupStore::with_backward_edges))
//!   keeps the outgoing ones only, and finds a node's incoming edges in the
//!   edge table instead;
//! - for edges, the source, target and type of each row;
//! - per column, and for the nodes' labels, update chains per vector of
//!   2,048 rows: what the rows held before the writes some readers must not
//!   see yet (`updates`, H2b).
//!
//! Every write is versioned: a create is seen by its transaction alone
//! until the commit, a delete takes effect at its commit epoch, and a reader
//! at an earlier epoch keeps what a later commit deleted. A value or label
//! write puts the newest value in place and keeps the one it replaced in an
//! undo node of its vector, stamped as a create is, so a reader that does
//! not see the write reads the kept value (#412, DuckDB's update chains).
//! Writes go through [`GraphBackend`] (`apply`), the read
//! traits read; one lock guards the store (H1a).
//!
//! A store is also a root of named graphs, each a store of its own
//! (`graphs`), each with its own property, text and
//! vector indexes, which the writes keep and the reads at a view recheck
//! (`index`). What the engine reads to report on a store, its memory by part
//! and every node and edge, is in `diagnostics`; the store's epoch and its
//! garbage collection over the named graphs in `epochs`, the collect itself
//! over the list of vectors with versions in `collect`. The rows the readers
//! of earlier formats, the snapshots and the copies of graph data load come
//! in through the replay writer (`load`, a
//! [`LoadTarget`](crate::graph::load::LoadTarget)), so the section reader
//! migrates the LPG sections of 0.5.x and of version 3 into a root. Under a
//! memory limit a node property column spills into files the engine writes
//! and maps, and reads from them without coming back onto the heap (`spill`).
//! A database that keeps history (a retention window) keeps the same
//! versions longer, and checkpoints them as `History` chunks; what time
//! travel needs besides, the history calls and the floor of what the store
//! answers, is in `history`.

mod account;
mod adjacency;
mod adjacency_chunk;
mod apply;
mod bitset;
mod checkpoint;
mod collect;
mod column;
mod compress;
mod degree_samples;
mod diagnostics;
mod epochs;
mod graphs;
mod history;
mod index;
mod key_column;
mod load;
mod lock;
mod missing_for;
mod part_load;
mod read;
mod reclaim;
mod remap;
mod residency;
pub mod section;
mod slots;
mod spill;
mod stale_bounds;
mod updates;
mod versions;
mod write;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use grafeo_common::change::{DataOp, EdgeImage, Labels, NodeImage, Properties, Table};
use grafeo_common::memory::buffer::BufferManager;
use grafeo_common::types::{
    EdgeId, EpochId, NodeId, PropertyKey, PropertyMap, ReadView, Value, sort_entries,
};
use grafeo_common::utils::hash::FxHashMap;
use smallvec::SmallVec;

use self::account::{LINES, Line, Lines, StoreAccount, add_lines};
use self::adjacency::{Adjacency, Adjacent};
use self::bitset::Bitset;
pub use self::checkpoint::CheckpointSnapshot;
use self::checkpoint::Marks;
use self::collect::vectors_where;
use self::column::Columns;
pub(crate) use self::column::{Bound, RangeWalk};
pub use self::compress::CompressReport;
pub use self::diagnostics::RowGroupMemory;
#[cfg(any(feature = "text-index", feature = "vector-index"))]
pub use self::index::IndexSearch;
pub use self::index::PROPERTY_INDEX_BYTES_PER_NODE;
#[cfg(feature = "text-index")]
pub use self::index::TEXT_INDEX_BYTES_PER_NODE;
#[cfg(feature = "vector-index")]
pub use self::index::{IndexNotice, OnIndexNotice, saved, vector_index_bytes_per_node};
pub use self::key_column::KeyColumnQuery;
#[cfg(feature = "testing-residency")]
pub use self::part_load::PartRefs;
#[cfg(any(test, feature = "testing-reclaim"))]
pub use self::reclaim::ReclaimCounts;
pub use self::reclaim::{ReclaimBudget, ReclaimCause, Reclaimable, Reclaimed};
pub use self::residency::ResidencyCounts;
use self::residency::{ChunkRefs, Missing, Part, PartKind};
pub use self::spill::{ColumnSpill, ColumnSpillReport};
use self::updates::Updates;
#[cfg(test)]
pub(crate) use self::versions::VECTOR_ROWS;
use self::versions::Versions;
use crate::graph::lpg::dictionary::NameDictionary;
use crate::graph::lpg::{Edge, Node};

/// The rows of a row group, as in the file (the section's `max_rows`).
pub const ROWS_PER_GROUP: u64 = 65_536;

/// A version stamp nothing holds: a row never created, or not deleted.
const ABSENT: u64 = u64::MAX;

/// The bit that marks a stamp as a transaction's, not committed yet; the
/// other bits hold its id. A stamp without it is a commit epoch.
const PENDING: u64 = 1 << 63;

/// The row group and row of an id.
fn locate(id: u64) -> (u64, usize) {
    (
        id / ROWS_PER_GROUP,
        usize::try_from(id % ROWS_PER_GROUP).expect("a row below 65,536"),
    )
}

/// Who reads: a transaction at its snapshot (its own pending versions
/// included), or a committed reader at an epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Read {
    Transaction { id: u64, snapshot: u64 },
    At(u64),
}

impl Read {
    /// Whether this reader sees what `stamp` made.
    fn sees(self, stamp: u64) -> bool {
        if stamp == ABSENT {
            return false;
        }
        if stamp & PENDING != 0 {
            return matches!(self, Self::Transaction { id, .. } if id == stamp & !PENDING);
        }
        match self {
            Self::Transaction { snapshot, .. } => stamp <= snapshot,
            Self::At(epoch) => stamp <= epoch,
        }
    }

    /// A transaction's reader.
    fn transaction(id: grafeo_common::types::TransactionId, snapshot: EpochId) -> Self {
        Self::Transaction {
            id: id.as_u64(),
            snapshot: snapshot.as_u64(),
        }
    }

    /// A committed reader at `epoch`.
    fn at(epoch: EpochId) -> Self {
        Self::At(epoch.as_u64())
    }

    /// The reader of a view.
    fn view(view: ReadView) -> Self {
        match view.transaction {
            Some(id) => Self::transaction(id, view.epoch),
            None => Self::at(view.epoch),
        }
    }
}

/// A row's version: who created it and who deleted it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowVersion {
    created: u64,
    deleted: u64,
}

impl RowVersion {
    /// No row.
    const NONE: Self = Self {
        created: ABSENT,
        deleted: ABSENT,
    };

    /// Whether `read` sees the row: it sees the create and not the delete.
    /// Counted as one visibility test, whichever path asks.
    fn visible(self, read: Read) -> bool {
        grafeo_common::work::count(grafeo_common::work::Work::VisibilityTest, 1);
        read.sees(self.created) && !read.sees(self.deleted)
    }
}

/// Grows `values` so `row` is in it: how an edge row group's ends and the
/// counts grow, whose capacity the account reads.
fn grow<T: Clone>(values: &mut Vec<T>, row: usize, filler: T) {
    if row >= values.len() {
        values.resize(row + 1, filler);
    }
}

/// The label ids a row held before a label write, ascending, as a label
/// chain keeps them: up to four in place, so the chain of a label write
/// keeps them without an allocation (a row rarely has more).
type LabelIds = SmallVec<[u32; 4]>;

/// The ids of the labels whose bitmaps hold `row`, ascending, as a label
/// chain keeps them. Called by a write, which loaded every label part of the
/// group first (`missing_for`).
fn kept_label_ids(labels: &FxHashMap<u32, Part<Bitset>>, row: usize) -> LabelIds {
    let mut ids: LabelIds = labels
        .iter()
        .filter(|(_, part)| part.get().is_some_and(|rows| rows.get(row)))
        .map(|(id, _)| *id)
        .collect();
    ids.sort_unstable();
    ids
}

/// A row group of the node table. Its parts (versions, label bitmaps,
/// adjacency) are in memory or on file (#713): the accessors give a part in
/// memory, or the [`Missing`] that names it.
#[derive(Debug)]
struct NodeGroup {
    /// Its key in the node table (see [`NodeGroup::new`]).
    index: u64,
    versions: Part<Versions>,
    /// The rows of each label, by label id: the rows' newest labels.
    labels: FxHashMap<u32, Part<Bitset>>,
    /// The label ids rows had before the label writes some readers must not
    /// see, ascending.
    label_updates: Updates<LabelIds>,
    columns: Columns,
    /// The rows' outgoing edges.
    outgoing: Part<Adjacency>,
    /// The rows' incoming edges.
    incoming: Part<Adjacency>,
    /// The vectors the store lists, a bit each (`collect`).
    listed: u32,
    /// The vectors a collect left without a row in any version, a bit each, until
    /// [`trim_emptied`](Self::trim_emptied) has looked at them: a part on file keeps them here.
    emptied: u32,
    /// What changed since the store's baseline image (`checkpoint`).
    marks: Marks,
    /// The heap bytes of the label bitmaps' words in memory, kept as the
    /// labels change (`account`).
    label_bytes: usize,
    /// For a group the file holds `History` chunks of: every chunk of it, as
    /// one part (`PartKind::Whole`); its other parts list none of their own.
    whole: Option<ChunkRefs>,
    /// The rows the file's metadata counts in the group, while its chunks are
    /// the ones an open knew without reading them: the load of its versions
    /// checks it. `None` once a checkpoint gave it other chunks.
    rows_on_file: Option<u32>,
    /// A checkpoint took its marks and has not published its image yet: its
    /// parts are not their chunks, so none is evicted (`checkpoint`).
    diverged: bool,
    /// The rows a collect took out of the versions whose data no
    /// reclamation took out yet (`reclaim`).
    dead: Bitset,
    /// Reclaimed rows a cold column still holds a value of (`reclaim`).
    parked: Bitset,
    /// The estimate the ledger holds for its dead rows (`reclaim`).
    dead_bytes: usize,
    /// The waiting dead edges whose entries leave its outgoing (first) and
    /// incoming (second) adjacency at their reclamation (`reclaim`).
    leaving: [u32; 2],
    /// The checkpoints that had taken the store's marks at its last park
    /// (`reclaim`): its parked rows are in no image once a later one is
    /// published, and it may go back to the file then.
    parked_at: u64,
}

/// `count` less `bytes`, for a count a part keeps of what it holds, which
/// never goes below what it takes out: saturating, so a drift can neither
/// panic under the store's lock nor wrap into a huge grant (a debug build
/// stops at it).
fn sub_count(count: usize, bytes: usize) -> usize {
    debug_assert!(bytes <= count, "a count drifted: {count} less {bytes}");
    count.saturating_sub(bytes)
}

/// A row group that knows its key in its table (see [`NodeGroup::new`]).
trait Indexed {
    fn index(&self) -> u64;
}

impl Indexed for NodeGroup {
    fn index(&self) -> u64 {
        self.index
    }
}

impl Indexed for EdgeGroup {
    fn index(&self) -> u64 {
        self.index
    }
}

/// The group at `index` of `groups`, its own index checked against the key:
/// a borrow of the map alone, beside other fields of the store.
#[inline]
fn group_in<G: Indexed>(groups: &BTreeMap<u64, G>, index: u64) -> Option<&G> {
    let group = groups.get(&index)?;
    debug_assert_eq!(group.index(), index, "a row group under another key");
    Some(group)
}

/// The heap bytes of a row group's entry in its table: its index, its struct
/// and the marks of its rows, counted whether it has any or not.
const fn table_entry_bytes<G>() -> usize {
    std::mem::size_of::<u64>() + std::mem::size_of::<G>() + checkpoint::ROW_MARKS_BYTES
}

/// The heap bytes of the map of a node row group's label bitmaps, without
/// their words: its whole table as hashbrown allocates it (buckets, padded
/// entries, control bytes), not its capacity times an entry's fields.
fn label_map_bytes(labels: &FxHashMap<u32, Part<Bitset>>) -> usize {
    labels.allocation_size()
}

impl NodeGroup {
    /// An empty row group at `index` of the node table: the one way to make
    /// one, so its index is never left out.
    fn new(index: u64) -> Self {
        Self {
            index,
            versions: Part::in_memory(Versions::default()),
            labels: FxHashMap::default(),
            label_updates: Updates::default(),
            columns: Columns::new(Table::Nodes, index),
            outgoing: Part::in_memory(Adjacency::default()),
            incoming: Part::in_memory(Adjacency::default()),
            listed: 0,
            emptied: 0,
            marks: Marks::default(),
            label_bytes: 0,
            whole: None,
            rows_on_file: None,
            diverged: false,
            dead: Bitset::default(),
            parked: Bitset::default(),
            dead_bytes: 0,
            leaving: [0; 2],
            parked_at: 0,
        }
    }

    /// Its columns; `None` while the group is on file and read as one, which
    /// says nothing of them.
    fn known_columns(&self) -> Option<&Columns> {
        (self.whole.is_none() || self.versions.is_resident()).then_some(&self.columns)
    }

    /// The [`Missing`] of its part `kind`.
    fn missing(&self, kind: PartKind) -> Missing {
        Missing::new(Table::Nodes, self.index, kind)
    }

    /// Whether every part is in memory: what a collect needs to take a row
    /// out whole.
    fn all_resident(&self) -> bool {
        self.versions.is_resident()
            && self.outgoing.is_resident()
            && self.incoming.is_resident()
            && self.labels.values().all(Part::is_resident)
            && self.columns.all_resident()
    }

    /// The rows' versions.
    #[inline]
    fn versions(&self) -> Result<&Versions, Missing> {
        self.versions
            .get()
            .ok_or_else(|| self.missing(PartKind::Versions))
    }

    /// The rows' versions, to change.
    #[inline]
    fn versions_mut(&mut self) -> Result<&mut Versions, Missing> {
        let missing = self.missing(PartKind::Versions);
        self.versions.get_mut().ok_or(missing)
    }

    /// The bitmap of label `label`: `Ok(None)` when no row of the group has
    /// it.
    #[inline]
    fn label(&self, label: u32) -> Result<Option<&Bitset>, Missing> {
        match self.labels.get(&label) {
            None => Ok(None),
            Some(part) => part
                .get()
                .map(Some)
                .ok_or_else(|| self.missing(PartKind::Label(label))),
        }
    }

    /// Every label bitmap with its label id, in the map's order: all in
    /// memory, or the first on file.
    fn label_bitmaps(&self) -> Result<impl Iterator<Item = (u32, &Bitset)>, Missing> {
        if let Some((&label, _)) = self.labels.iter().find(|(_, part)| !part.is_resident()) {
            return Err(self.missing(PartKind::Label(label)));
        }
        Ok(self
            .labels
            .iter()
            .filter_map(|(&label, part)| Some((label, part.get()?))))
    }

    /// The bitmap of label `label` to change, made when the group has none.
    fn label_mut(&mut self, label: u32) -> Result<&mut Bitset, Missing> {
        let missing = self.missing(PartKind::Label(label));
        self.labels
            .entry(label)
            .or_insert_with(|| Part::in_memory(Bitset::default()))
            .get_mut()
            .ok_or(missing)
    }

    /// What it holds, line by line, as the account counts it: a few loads
    /// per part, a part on file counting 0 (see `account`).
    fn lines(&self) -> Lines {
        let mut lines = [0; LINES];
        self.add_lines_to(&mut lines);
        lines
    }

    /// Adds [`lines`](Self::lines) to `lines`, in place.
    #[inline]
    fn add_lines_to(&self, lines: &mut Lines) {
        let columns = self.columns.counts();
        let mut add = |line: Line, bytes: usize| {
            lines[line.index()] = lines[line.index()].wrapping_add(bytes);
        };
        add(
            Line::NodeTables,
            table_entry_bytes::<Self>() + self.marks.heap_bytes(),
        );
        add(Line::NodeColumns, columns.hot);
        add(Line::NodeCold, columns.cold);
        add(Line::NodeColdChunks, columns.chunks);
        add(
            Line::NodeVersions,
            self.versions
                .get()
                .map_or(0, Versions::counted_bytes)
                .wrapping_add(columns.updates)
                .wrapping_add(self.label_updates.counted_bytes())
                .wrapping_add(self.waiting_bytes()),
        );
        add(
            Line::LabelBitmaps,
            self.label_bytes + label_map_bytes(&self.labels),
        );
        add(
            Line::Outgoing,
            self.outgoing.get().map_or(0, Adjacency::counted_bytes),
        );
        add(
            Line::Incoming,
            self.incoming.get().map_or(0, Adjacency::counted_bytes),
        );
    }

    /// What it holds, line by line, by a walk of its parts in memory: the
    /// oracle of [`lines`](Self::lines), and what a row group dropped whole
    /// takes out of the account.
    fn walk_lines(&self) -> Lines {
        let mut lines = [0; LINES];
        lines[Line::NodeTables.index()] = table_entry_bytes::<Self>() + self.marks.heap_bytes();
        lines[Line::NodeColumns.index()] = self.columns.hot_bytes();
        lines[Line::NodeCold.index()] = self.columns.cold_meta_bytes();
        lines[Line::NodeColdChunks.index()] = self.columns.cold_chunk_bytes();
        lines[Line::NodeVersions.index()] = self.versions.get().map_or(0, Versions::heap_bytes)
            + self.waiting_bytes()
            + self.columns.updates_bytes()
            + self.label_updates.heap_bytes(|ids| {
                if ids.spilled() {
                    ids.capacity() * std::mem::size_of::<u32>()
                } else {
                    0
                }
            });
        lines[Line::LabelBitmaps.index()] = self
            .labels
            .values()
            .filter_map(Part::get)
            .map(Bitset::heap_bytes)
            .sum::<usize>()
            + label_map_bytes(&self.labels);
        lines[Line::Outgoing.index()] = self.outgoing.get().map_or(0, Adjacency::heap_bytes);
        lines[Line::Incoming.index()] = self.incoming.get().map_or(0, Adjacency::heap_bytes);
        lines
    }

    /// Sets the counts its parts in memory keep to what they hold: after a
    /// load that built them without counting.
    fn retally(&mut self) {
        if let Some(versions) = self.versions.get_mut() {
            versions.retally();
        }
        self.columns.retally();
        for adjacency in [&mut self.outgoing, &mut self.incoming] {
            if let Some(adjacency) = adjacency.get_mut() {
                adjacency.retally();
            }
        }
        self.label_bytes = self.label_bytes_now();
    }

    /// The heap bytes its label bitmaps in memory hold now (`label_bytes`
    /// is kept to this as the labels change).
    fn label_bytes_now(&self) -> usize {
        self.labels
            .values()
            .filter_map(Part::get)
            .map(Bitset::heap_bytes)
            .sum()
    }

    /// Gives back the label bits and the presence bits past the last row that has them, once
    /// a reclamation cleared its rows (#450).
    fn shrink_marks(&mut self) {
        for rows in self.labels.values_mut().filter_map(Part::get_mut) {
            let before = rows.heap_bytes();
            rows.shrink();
            self.label_bytes = sub_count(self.label_bytes, before - rows.heap_bytes());
        }
        self.columns.shrink_bits();
    }

    /// Drops the bitmap of label `label`, for a label no row has.
    fn forget_label(&mut self, label: u32) {
        if let Some(rows) = self.labels.remove(&label)
            && let Some(rows) = rows.get()
        {
            self.label_bytes = sub_count(self.label_bytes, rows.heap_bytes());
        }
    }

    /// Sets (`add`) or clears row `row` in the bitmap of label `label`.
    fn put_label(&mut self, label: u32, row: usize, add: bool) -> Result<(), Missing> {
        let rows = self.label_mut(label)?;
        let before = rows.heap_bytes();
        rows.put(row, add);
        let grown = rows.heap_bytes().saturating_sub(before);
        self.label_bytes += grown;
        Ok(())
    }

    #[inline]
    fn version(&self, row: usize) -> Result<RowVersion, Missing> {
        Ok(self.versions()?.get(row))
    }

    /// [`trim_emptied`](Self::trim_emptied) over every vector of the group.
    fn trim_head(&mut self) -> Result<(), Missing> {
        self.emptied = u32::MAX;
        self.trim_emptied()
    }

    /// Gives back what the vectors noted as [`emptied`](Self::emptied)
    /// hold, wherever they are: each hot column's pages of them and both
    /// adjacencies' offsets of them. No reader sees a row there. Called by
    /// the collect, after the rows it collected are taken out: it costs what
    /// the collect emptied, not the rows that wait.
    fn trim_emptied(&mut self) -> Result<(), Missing> {
        // The lists of the rows the collect took out leave once they are
        // most of the lists, and the merge gives offsets only to the
        // vectors left with a list.
        self.adjacency_mut(true)?.merge_if_removed_dominate();
        self.adjacency_mut(false)?.merge_if_removed_dominate();
        // A waiting row keeps its vector's pages until its reclamation, which
        // trims the group.
        let versions = self.versions()?;
        let empty = vectors_where(self.emptied, |vector| {
            !versions.holds_rows(vector) && !self.waits_in(vector)
        });
        if empty != 0 {
            self.columns.free_pages(empty);
            self.adjacency_mut(true)?.free_pages(empty);
            self.adjacency_mut(false)?.free_pages(empty);
        }
        self.emptied = 0;
        Ok(())
    }

    /// The row's newest label ids, ascending.
    fn labels_of(&self, row: usize) -> Result<Vec<u32>, Missing> {
        let mut ids = Vec::with_capacity(self.labels.len().min(LABELS_RESERVED));
        for (&label, part) in &self.labels {
            let rows = part
                .get()
                .ok_or_else(|| self.missing(PartKind::Label(label)))?;
            if rows.get(row) {
                ids.push(label);
            }
        }
        ids.sort_unstable();
        Ok(ids)
    }

    /// The row's label ids as `read` sees them, ascending.
    fn labels_at(&self, row: usize, read: Read) -> Result<Vec<u32>, Missing> {
        if !self.label_updates.is_empty()
            && let Some(kept) = self.label_updates.saved(row, read)
        {
            return Ok(kept.to_vec());
        }
        self.labels_of(row)
    }

    /// The row's labels as `read` sees them as a bit mask (bit `i` for
    /// label id `i`), `Ok(None)` for a label id of 64 or more. Reads the
    /// label bitmaps without listing the ids.
    fn label_mask_at(&self, row: usize, read: Read) -> Result<Option<u64>, Missing> {
        let bit = |id: u32| (id < 64).then(|| 1_u64 << id);
        if !self.label_updates.is_empty()
            && let Some(kept) = self.label_updates.saved(row, read)
        {
            return Ok(kept.iter().try_fold(0, |mask, &id| Some(mask | bit(id)?)));
        }
        let mut mask = 0;
        for (&id, part) in &self.labels {
            let rows = part
                .get()
                .ok_or_else(|| self.missing(PartKind::Label(id)))?;
            if rows.get(row) {
                let Some(bit) = bit(id) else {
                    return Ok(None);
                };
                mask |= bit;
            }
        }
        Ok(Some(mask))
    }

    /// Whether the row has label id `label` as `read` sees it: `None` when
    /// the label's bitmap is on file, which [`label_missing`](Self::label_missing)
    /// names. It builds no [`Missing`], so the check stays a leaf that
    /// returns in one register (a hop count checks a label per edge).
    fn has_label_at(&self, row: usize, label: u32, read: Read) -> Option<bool> {
        if !self.label_updates.is_empty()
            && let Some(kept) = self.label_updates.saved(row, read)
        {
            return Some(kept.binary_search(&label).is_ok());
        }
        match self.labels.get(&label) {
            None => Some(false),
            Some(part) => part.get().map(|rows| rows.get(row)),
        }
    }

    /// The miss of label `label`'s bitmap: what a [`has_label_at`](Self::has_label_at)
    /// that answered `None` loads.
    #[cold]
    fn label_missing(&self, label: u32) -> Missing {
        self.missing(PartKind::Label(label))
    }

    /// Gives the row exactly the labels `ids`.
    fn set_labels(&mut self, row: usize, ids: &[u32]) -> Result<(), Missing> {
        if let Some((&label, _)) = self.labels.iter().find(|(_, part)| !part.is_resident()) {
            return Err(self.missing(PartKind::Label(label)));
        }
        let mut grown = 0;
        for (id, part) in &mut self.labels {
            if let Some(rows) = part.get_mut() {
                let before = rows.heap_bytes();
                rows.put(row, ids.contains(id));
                grown += rows.heap_bytes() - before;
            }
        }
        for id in ids {
            let rows = self.label_mut(*id)?;
            let before = rows.heap_bytes();
            rows.set(row);
            grown += rows.heap_bytes() - before;
        }
        self.label_bytes += grown;
        Ok(())
    }

    /// One direction of the group's adjacency.
    #[inline]
    fn adjacency(&self, outgoing: bool) -> Result<&Adjacency, Missing> {
        let part = if outgoing {
            &self.outgoing
        } else {
            &self.incoming
        };
        part.get()
            .ok_or_else(|| self.missing(PartKind::Adjacency { outgoing }))
    }

    fn adjacency_mut(&mut self, outgoing: bool) -> Result<&mut Adjacency, Missing> {
        let missing = self.missing(PartKind::Adjacency { outgoing });
        let part = if outgoing {
            &mut self.outgoing
        } else {
            &mut self.incoming
        };
        part.get_mut().ok_or(missing)
    }

    /// Takes a row whose create was never committed out whole: its version,
    /// labels, values and adjacency, and what the chains kept of them. No
    /// checkpoint wrote it, so its values and adjacency are in memory: a
    /// chunk on file holds nothing of it and stays there. A rollback must not
    /// wait for the file, nor fail with it.
    fn remove(&mut self, row: usize) -> Result<(), Missing> {
        self.versions_mut()?.remove(row);
        self.set_labels(row, &[])?;
        if !self.label_updates.is_empty() {
            self.label_updates.remove_row(row);
        }
        self.columns.clear_pending_row(row)?;
        for adjacency in [&mut self.outgoing, &mut self.incoming] {
            if let Some(adjacency) = adjacency.get_mut() {
                adjacency.clear(row);
            }
        }
        Ok(())
    }
}

/// The rows' ends and types of an edge group, from the vector of the
/// group's first row (see [`GroupRows`](slots::GroupRows)): one part.
#[derive(Debug, Default)]
struct EdgeEnds {
    src: slots::GroupRows<u64>,
    dst: slots::GroupRows<u64>,
    edge_type: slots::GroupRows<u32>,
}

impl EdgeEnds {
    /// The row's source, target and type id; the row exists.
    fn at(&self, row: usize) -> (u64, u64, u32) {
        (
            *self.src.at(row),
            *self.dst.at(row),
            *self.edge_type.at(row),
        )
    }

    /// The heap bytes of its rows' ends and types.
    fn heap_bytes(&self) -> usize {
        self.src.heap_bytes() + self.dst.heap_bytes() + self.edge_type.heap_bytes()
    }

    fn put(&mut self, row: usize, src: u64, dst: u64, edge_type: u32) {
        self.src.put(row, src, 0);
        self.dst.put(row, dst, 0);
        self.edge_type.put(row, edge_type, 0);
    }

    /// Gives back the pages of the vectors `vectors` names, a bit per vector.
    fn free_pages(&mut self, vectors: u32) {
        self.src.free_pages(vectors);
        self.dst.free_pages(vectors);
        self.edge_type.free_pages(vectors);
    }
}

/// A row group of the edge table. Its parts (versions, ends) are in memory
/// or on file (#713), as a node group's are.
#[derive(Debug)]
struct EdgeGroup {
    /// Its key in the edge table (see [`EdgeGroup::new`]).
    index: u64,
    versions: Part<Versions>,
    ends: Part<EdgeEnds>,
    columns: Columns,
    /// The vectors the store lists, a bit each (`collect`).
    listed: u32,
    /// The vectors a collect left without a row in any version, a bit each, until
    /// [`trim_emptied`](Self::trim_emptied) has looked at them: a part on file keeps them here.
    emptied: u32,
    /// What changed since the store's baseline image (`checkpoint`).
    marks: Marks,
    /// As [`NodeGroup`]'s: every chunk of a group with `History` chunks.
    whole: Option<ChunkRefs>,
    /// As [`NodeGroup`]'s.
    rows_on_file: Option<u32>,
    /// As [`NodeGroup`]'s.
    diverged: bool,
    /// As [`NodeGroup`]'s (`reclaim`).
    dead: Bitset,
    parked: Bitset,
    dead_bytes: usize,
    parked_at: u64,
}

impl EdgeGroup {
    /// An empty row group at `index` of the edge table: the one way to make
    /// one, so its index is never left out.
    fn new(index: u64) -> Self {
        Self {
            index,
            versions: Part::in_memory(Versions::default()),
            ends: Part::in_memory(EdgeEnds::default()),
            columns: Columns::new(Table::Edges, index),
            listed: 0,
            emptied: 0,
            marks: Marks::default(),
            whole: None,
            rows_on_file: None,
            diverged: false,
            dead: Bitset::default(),
            parked: Bitset::default(),
            dead_bytes: 0,
            parked_at: 0,
        }
    }

    /// Its columns; `None` while the group is on file and read as one, which
    /// says nothing of them.
    fn known_columns(&self) -> Option<&Columns> {
        (self.whole.is_none() || self.versions.is_resident()).then_some(&self.columns)
    }

    /// The [`Missing`] of its part `kind`.
    fn missing(&self, kind: PartKind) -> Missing {
        Missing::new(Table::Edges, self.index, kind)
    }

    /// Whether every part is in memory (see [`NodeGroup::all_resident`]).
    fn all_resident(&self) -> bool {
        self.versions.is_resident() && self.ends.is_resident() && self.columns.all_resident()
    }

    /// The rows' versions.
    #[inline]
    fn versions(&self) -> Result<&Versions, Missing> {
        self.versions
            .get()
            .ok_or_else(|| self.missing(PartKind::Versions))
    }

    /// The rows' versions, to change.
    #[inline]
    fn versions_mut(&mut self) -> Result<&mut Versions, Missing> {
        let missing = self.missing(PartKind::Versions);
        self.versions.get_mut().ok_or(missing)
    }

    /// The rows' ends and types, to change.
    fn ends_mut(&mut self) -> Result<&mut EdgeEnds, Missing> {
        let missing = self.missing(PartKind::Ends);
        self.ends.get_mut().ok_or(missing)
    }

    #[inline]
    fn version(&self, row: usize) -> Result<RowVersion, Missing> {
        Ok(self.versions()?.get(row))
    }

    /// The rows' ends and types.
    #[inline]
    fn all_ends(&self) -> Result<&EdgeEnds, Missing> {
        self.ends.get().ok_or_else(|| self.missing(PartKind::Ends))
    }

    /// The row's source, target and type id; the row exists.
    #[inline]
    fn ends(&self, row: usize) -> Result<(u64, u64, u32), Missing> {
        Ok(self.all_ends()?.at(row))
    }

    /// The heap bytes of its rows' ends and types in memory: the one figure
    /// of their size the walk and the account read.
    fn ends_bytes(&self) -> usize {
        self.ends.get().map_or(0, EdgeEnds::heap_bytes)
    }

    /// What it holds, line by line, as the account counts it (see
    /// [`NodeGroup::lines`]).
    fn lines(&self) -> Lines {
        let mut lines = [0; LINES];
        self.add_lines_to(&mut lines);
        lines
    }

    /// Adds [`lines`](Self::lines) to `lines`, in place.
    #[inline]
    fn add_lines_to(&self, lines: &mut Lines) {
        let columns = self.columns.counts();
        let mut add = |line: Line, bytes: usize| {
            lines[line.index()] = lines[line.index()].wrapping_add(bytes);
        };
        add(
            Line::EdgeTables,
            table_entry_bytes::<Self>() + self.ends_bytes() + self.marks.heap_bytes(),
        );
        add(Line::EdgeColumns, columns.hot);
        add(Line::EdgeCold, columns.cold);
        add(Line::EdgeColdChunks, columns.chunks);
        add(
            Line::EdgeVersions,
            self.versions
                .get()
                .map_or(0, Versions::counted_bytes)
                .wrapping_add(columns.updates)
                .wrapping_add(self.waiting_bytes()),
        );
    }

    /// What it holds, line by line, by a walk of its parts in memory (see
    /// [`NodeGroup::walk_lines`]).
    fn walk_lines(&self) -> Lines {
        let mut lines = [0; LINES];
        lines[Line::EdgeTables.index()] =
            table_entry_bytes::<Self>() + self.ends_bytes() + self.marks.heap_bytes();
        lines[Line::EdgeColumns.index()] = self.columns.hot_bytes();
        lines[Line::EdgeCold.index()] = self.columns.cold_meta_bytes();
        lines[Line::EdgeColdChunks.index()] = self.columns.cold_chunk_bytes();
        lines[Line::EdgeVersions.index()] = self.versions.get().map_or(0, Versions::heap_bytes)
            + self.waiting_bytes()
            + self.columns.updates_bytes();
        lines
    }

    /// Sets the counts its parts in memory keep to what they hold (see
    /// [`NodeGroup::retally`]).
    fn retally(&mut self) {
        if let Some(versions) = self.versions.get_mut() {
            versions.retally();
        }
        self.columns.retally();
    }

    fn set_ends(&mut self, row: usize, src: u64, dst: u64, edge_type: u32) -> Result<(), Missing> {
        self.ends_mut()?.put(row, src, dst, edge_type);
        Ok(())
    }

    /// [`trim_emptied`](Self::trim_emptied) over every vector of the group.
    fn trim_head(&mut self) -> Result<(), Missing> {
        self.emptied = u32::MAX;
        self.trim_emptied()
    }

    /// As [`NodeGroup::trim_emptied`], for its ends and its hot columns.
    fn trim_emptied(&mut self) -> Result<(), Missing> {
        // A waiting edge keeps its ends until its reclamation unlinks it and
        // trims the group.
        let versions = self.versions()?;
        let empty = vectors_where(self.emptied, |vector| {
            !versions.holds_rows(vector) && !self.waits_in(vector)
        });
        if empty != 0 {
            self.ends_mut()?.free_pages(empty);
            self.columns.free_pages(empty);
        }
        self.emptied = 0;
        Ok(())
    }

    /// As [`NodeGroup::remove`]; its adjacency is the ends' groups'.
    fn remove(&mut self, row: usize) -> Result<(), Missing> {
        self.versions_mut()?.remove(row);
        self.columns.clear_pending_row(row)
    }
}

/// The committed counts: nodes, edges, nodes per label id, edges per type
/// id. They move when a write is stamped, never at a transaction's write.
#[derive(Debug, Default, Clone)]
struct Counts {
    nodes: i64,
    edges: i64,
    labels: Vec<i64>,
    edge_types: Vec<i64>,
    /// What the planning generation compares the counts with (#674).
    plan: PlanCounts,
}

impl Counts {
    /// Moves label id `id`'s count by `delta`; returns the bytes its lists
    /// grew by (counted by the caller: rare, at a new label id).
    fn label(&mut self, id: u32, delta: i64) -> usize {
        let index = id as usize;
        let before = self.labels.capacity();
        grow(&mut self.labels, index, 0);
        self.labels[index] += delta;
        (self.labels.capacity() - before) * std::mem::size_of::<i64>() + self.plan.labels.note(id)
    }

    /// Moves edge type id `id`'s count by `delta`; returns the bytes its
    /// lists grew by.
    fn edge_type(&mut self, id: u32, delta: i64) -> usize {
        let index = id as usize;
        let before = self.edge_types.capacity();
        grow(&mut self.edge_types, index, 0);
        self.edge_types[index] += delta;
        (self.edge_types.capacity() - before) * std::mem::size_of::<i64>()
            + self.plan.edge_types.note(id)
    }

    /// Whether a count the writes since the last call moved went far enough
    /// from its anchor (see [`count_moved`]), resetting the anchor of each
    /// that did: O(the label and edge type ids they moved), which are
    /// forgotten.
    fn plan_statistics_moved(&mut self) -> bool {
        let plan = &mut self.plan;
        let mut any = anchor_moved(&mut plan.nodes, self.nodes);
        any |= anchor_moved(&mut plan.edges, self.edges);
        any |= plan.labels.moved(&self.labels);
        any |= plan.edge_types.moved(&self.edge_types);
        any
    }

    /// Takes the counts as they are as the anchors.
    fn anchor_plan_statistics(&mut self) {
        self.plan_statistics_moved();
        self.plan.nodes = self.nodes;
        self.plan.edges = self.edges;
        self.plan.labels.anchor(&self.labels);
        self.plan.edge_types.anchor(&self.edge_types);
    }
}

/// How far a count the planner reads moves before the plans made from it
/// are made again: by a factor of 2, and by at least this many rows (#674).
pub const PLAN_STATISTICS_MIN_ROWS: i64 = 1_000;

/// Whether a count moved from `anchor` to `count` far enough for the plans
/// made at the anchor to be made again: doubled or halved, by at least
/// [`PLAN_STATISTICS_MIN_ROWS`]; a count rising from 0 moves at that many.
fn count_moved(anchor: i64, count: i64) -> bool {
    count.abs_diff(anchor) >= PLAN_STATISTICS_MIN_ROWS.unsigned_abs()
        && (count >= anchor.saturating_mul(2) || count <= anchor / 2)
}

/// Whether `count` moved far enough from `anchor`, which then becomes it.
fn anchor_moved(anchor: &mut i64, count: i64) -> bool {
    let moved = count_moved(*anchor, count);
    if moved {
        *anchor = count;
    }
    moved
}

/// The value of each count the planner reads (total nodes and edges, each
/// label's nodes, each edge type's edges) at its last move: set when the
/// store opens or loads, reset where a count moves.
#[derive(Debug, Default, Clone)]
struct PlanCounts {
    nodes: i64,
    edges: i64,
    labels: PlanCountsById,
    edge_types: PlanCountsById,
}

/// The anchors of one kind of count by id, and the ids whose counts moved
/// since the last compare, each listed once: a mark per id keeps a bulk
/// write's per-row moves O(1). The anchors and marks grow with the counts,
/// so each has the counts' length.
#[derive(Debug, Default, Clone)]
struct PlanCountsById {
    anchors: Vec<i64>,
    marks: Vec<bool>,
    changed: Vec<u32>,
}

impl PlanCountsById {
    /// Notes that id `id`'s count moved; returns the bytes the lists grew
    /// by.
    fn note(&mut self, id: u32) -> usize {
        let index = id as usize;
        let before = self.heap_bytes();
        grow(&mut self.anchors, index, 0);
        grow(&mut self.marks, index, false);
        if !self.marks[index] {
            self.marks[index] = true;
            self.changed.push(id);
        }
        self.heap_bytes() - before
    }

    /// Whether the count of an id noted since the last call moved far
    /// enough from its anchor; the noted ids are forgotten.
    fn moved(&mut self, counts: &[i64]) -> bool {
        let mut any = false;
        for &id in &self.changed {
            let index = id as usize;
            self.marks[index] = false;
            any |= anchor_moved(&mut self.anchors[index], counts[index]);
        }
        self.changed.clear();
        any
    }

    /// Takes `counts` as the anchors.
    fn anchor(&mut self, counts: &[i64]) {
        for (anchor, &count) in self.anchors.iter_mut().zip(counts) {
            *anchor = count;
        }
    }

    /// The bytes the lists hold, as the account counts them.
    fn heap_bytes(&self) -> usize {
        self.anchors.capacity() * std::mem::size_of::<i64>()
            + self.marks.capacity()
            + self.changed.capacity() * std::mem::size_of::<u32>()
    }
}

/// Whether a store keeps each node's incoming edges, as `LpgStore`'s
/// backward adjacency (`backward_edges`): fixed when the store is built.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum IncomingEdges {
    /// Kept with each node, as the outgoing ones are.
    #[default]
    Kept,
    /// Not kept: a read of a node's incoming edges scans the edge table's
    /// targets (see [`Inner::incoming_by_scan`]).
    NotKept,
}

/// Everything the store's lock guards.
#[derive(Debug, Default)]
struct Inner {
    nodes: BTreeMap<u64, NodeGroup>,
    edges: BTreeMap<u64, EdgeGroup>,
    labels: NameDictionary,
    edge_types: NameDictionary,
    keys: NameDictionary,
    counts: Counts,
    /// The property, text and vector indexes (`index`).
    indexes: index::Indexes,
    /// The row groups with a listed vector (`collect`).
    listed: collect::Listed,
    /// The row groups with a waiting row (`reclaim`).
    waiting: reclaim::Waiting,
    /// Whether the nodes' incoming edges are kept.
    incoming_edges: IncomingEdges,
    /// The image of a database file the store's chunks were last written to
    /// or read from, which the marks of its row groups are relative to;
    /// `None`: the next checkpoint writes every chunk (`checkpoint`).
    baseline: Option<grafeo_common::storage::ImageId>,
    /// That image holds edges deleted after this epoch, as history; `None`:
    /// it holds none. A later epoch once the edges deleted up to it are marked
    /// ([`mark_left_history`](Self::mark_left_history)).
    image_history: Option<u64>,
    /// The epoch that image answers reads from: its history's start, or its
    /// own epoch when it holds none. 0 for one a load read: no reader is
    /// older.
    image_start: u64,
    /// How the edges of each type spread over the nodes in that image, for the
    /// planner while the adjacency is on file.
    saved_lists: section::SavedLists,
    /// What it holds, counted as it grows, and the grants that cover it
    /// (`account`).
    account: StoreAccount,
    /// The row groups the writes since the account last settled touched,
    /// with what they held before (`Bracket`).
    bracket: Bracket,
    /// How many parts only the file holds: with none, `missing_for` is one
    /// compare. Kept by the load and the eviction.
    on_file: usize,
    /// The checkpoints that took this store's marks, and the last of them
    /// whose image was published: a group parked after the published one
    /// took its marks stays in memory (a group's `parked_at`).
    marks_taken: u64,
    marks_published: u64,
}

/// How often a read loads the same part again before it reports a bug: an
/// eviction between the load and the read costs one more.
const READ_RELOADS: u32 = 64;

/// The most label ids a row's label list reserves room for up front: a row
/// holds few labels, however many its group has, and one with more grows.
const LABELS_RESERVED: usize = 8;

/// The most values a row's value list reserves room for up front: a row of a
/// wide, sparse group holds few of its group's columns, and one with more grows.
const VALUES_RESERVED: usize = 16;

#[cfg(test)]
thread_local! {
    /// What a test runs after each load of a read, before the read runs again.
    static AFTER_READ_LOAD: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

/// The row groups a bracket holds at most: an op touches three at most (an
/// edge's row group and its ends'), and the writes of one row or one
/// statement step keep to a few.
const BRACKET_GROUPS: usize = 4;

/// The ops a bracket takes before it closes: what an admission sees not yet
/// counted stays bounded (it keeps headroom for it, see `account`).
const BRACKET_OPS: u32 = 64;

/// What a debug build reads before a commit to check it after (see
/// `Inner::check_commit`).
#[cfg(debug_assertions)]
struct CommitCheck {
    groups: Vec<(bool, u64)>,
    before: Lines,
    counted: Lines,
}

/// One reading of the account around a run of writes: the row groups the
/// writes touched, each taken in at its first touch with what it held, and
/// what the indexes held when the run began (the other shared parts count
/// their growth where it happens). A commit, a rollback, a write stamped at
/// once, a full bracket or any other change of the store closes it: the
/// account adds what the parts hold then less what they held, once for the
/// run. So a transaction's writes cost the account a membership test each,
/// and its commit one reading of what they touched.
#[derive(Debug, Default)]
struct Bracket {
    /// Whether a run is open.
    open: bool,
    /// The row groups taken in, by table and index; the first `len` hold.
    groups: [Option<(Table, u64)>; BRACKET_GROUPS],
    len: usize,
    /// The ops of the run.
    ops: u32,
    /// What the indexes and the groups taken in held at their first touch.
    before: Lines,
    /// What they hold when the bracket closes.
    after: Lines,
}

impl Bracket {
    /// Whether it holds row group `index` of `table`.
    fn holds(&self, table: Table, index: u64) -> bool {
        self.groups[..self.len].contains(&Some((table, index)))
    }
}

/// The row groups an op may change, each once: up to two node row groups
/// (an edge's ends) and an edge row group.
#[derive(Debug, Clone, Copy)]
struct Touched {
    nodes: [Option<u64>; 2],
    edge: Option<u64>,
}

impl Touched {
    /// The row group of the node or edge `op` writes, and an edge's ends'.
    fn of(op: &DataOp) -> Self {
        let group = |id: u64| locate(id).0;
        let (nodes, edge) = match op {
            DataOp::CreateNode { id, .. }
            | DataOp::DeleteNode { id }
            | DataOp::SetNodeProperty { id, .. }
            | DataOp::RemoveNodeProperty { id, .. }
            | DataOp::AddNodeLabel { id, .. }
            | DataOp::RemoveNodeLabel { id, .. } => ([Some(group(id.as_u64())), None], None),
            DataOp::CreateEdge { id, src, dst, .. } => {
                let (src, dst) = (group(src.as_u64()), group(dst.as_u64()));
                (
                    [Some(src), (dst != src).then_some(dst)],
                    Some(group(id.as_u64())),
                )
            }
            DataOp::DeleteEdge { id }
            | DataOp::SetEdgeProperty { id, .. }
            | DataOp::RemoveEdgeProperty { id, .. } => ([None, None], Some(group(id.as_u64()))),
            DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. } => ([None, None], None),
        };
        Self { nodes, edge }
    }

    /// No row group: an op on the shared parts alone (an index, a
    /// dictionary).
    const fn none() -> Self {
        Self {
            nodes: [None, None],
            edge: None,
        }
    }
}

impl Inner {
    /// What the store holds outside its row groups, line by line, as the
    /// account counts it: its dictionaries and counts, its lists for the
    /// collect and its indexes.
    fn shared_lines(&self) -> Lines {
        let mut lines = [0; LINES];
        let (listed_nodes, listed_edges) = self.listed.heap_bytes();
        let (waiting_nodes, waiting_edges) = self.waiting.heap_bytes();
        lines[Line::NodeVersions.index()] = listed_nodes + waiting_nodes;
        lines[Line::EdgeVersions.index()] = listed_edges + waiting_edges;
        lines[Line::Labels.index()] = self.labels.counted_bytes()
            + self.counts.labels.capacity() * std::mem::size_of::<i64>()
            + self.counts.plan.labels.heap_bytes();
        lines[Line::EdgeTypes.index()] = self.edge_types.counted_bytes()
            + self.counts.edge_types.capacity() * std::mem::size_of::<i64>()
            + self.counts.plan.edge_types.heap_bytes()
            + self.saved_lists.heap_bytes();
        lines[Line::Keys.index()] = self.keys.counted_bytes();
        // Read even when no write does index work (`is_empty`): an index that waits for its first
        // use may have a save in progress, which holds bytes.
        let [property, text, vector] = self.indexes.counted_bytes();
        lines[Line::PropertyIndexes.index()] = property;
        lines[Line::TextIndexes.index()] = text;
        lines[Line::VectorIndexes.index()] = vector;
        lines
    }

    /// [`shared_lines`](Self::shared_lines) by a walk of every part.
    fn shared_walk_lines(&self) -> Lines {
        let mut lines = [0; LINES];
        let (listed_nodes, listed_edges) = self.listed.heap_bytes();
        let (waiting_nodes, waiting_edges) = self.waiting.heap_bytes();
        lines[Line::NodeVersions.index()] = listed_nodes + waiting_nodes;
        lines[Line::EdgeVersions.index()] = listed_edges + waiting_edges;
        lines[Line::Labels.index()] = self.labels.heap_bytes()
            + self.counts.labels.capacity() * std::mem::size_of::<i64>()
            + self.counts.plan.labels.heap_bytes();
        lines[Line::EdgeTypes.index()] = self.edge_types.heap_bytes()
            + self.counts.edge_types.capacity() * std::mem::size_of::<i64>()
            + self.counts.plan.edge_types.heap_bytes()
            + self.saved_lists.heap_bytes();
        lines[Line::Keys.index()] = self.keys.heap_bytes();
        let [property, text, vector] = self.indexes.walk_bytes();
        lines[Line::PropertyIndexes.index()] = property;
        lines[Line::TextIndexes.index()] = text;
        lines[Line::VectorIndexes.index()] = vector;
        lines
    }

    /// Everything the store holds, line by line, by a walk of every part:
    /// the account's oracle, and what a load counts.
    fn walk_lines(&self) -> Lines {
        let mut lines = self.shared_walk_lines();
        for group in self.nodes.values() {
            add_lines(&mut lines, &group.walk_lines());
        }
        for group in self.edges.values() {
            add_lines(&mut lines, &group.walk_lines());
        }
        lines
    }

    /// What `touched` and the store's shared parts hold, line by line, as
    /// the account counts it. Read before and after an op, the difference
    /// is what the op changed.
    fn lines_of(&self, touched: Touched) -> Lines {
        let mut lines = self.shared_lines();
        let Touched { nodes, edge } = touched;
        for index in nodes.into_iter().flatten() {
            if let Some(group) = self.node_group(index) {
                group.add_lines_to(&mut lines);
            }
        }
        if let Some(group) = edge.and_then(|index| self.edge_group(index)) {
            group.add_lines_to(&mut lines);
        }
        lines
    }

    /// Takes the row groups of `touched` into the bracket (see `Bracket`),
    /// opening it first: what an op does to them is counted when the bracket
    /// closes. A run of writes to the groups it holds costs a test of each
    /// against the few it holds; a bracket that cannot take them, or that
    /// took its ops, closes first.
    #[inline]
    fn touch(&mut self, touched: Touched) {
        let Touched { nodes, edge } = touched;
        if self.bracket.open
            && self.bracket.ops < BRACKET_OPS
            && nodes[0].is_none_or(|index| self.bracket.holds(Table::Nodes, index))
            && nodes[1].is_none_or(|index| self.bracket.holds(Table::Nodes, index))
            && edge.is_none_or(|index| self.bracket.holds(Table::Edges, index))
        {
            self.bracket.ops += 1;
            return;
        }
        self.touch_new(touched);
    }

    /// [`touch`](Self::touch) of row groups the bracket does not hold yet, or
    /// of a closed or full bracket.
    fn touch_new(&mut self, touched: Touched) {
        let Touched { nodes, edge } = touched;
        let wanted = [
            nodes[0].map(|index| (Table::Nodes, index)),
            nodes[1].map(|index| (Table::Nodes, index)),
            edge.map(|index| (Table::Edges, index)),
        ];
        let new = wanted
            .iter()
            .flatten()
            .filter(|(table, index)| !self.bracket.holds(*table, *index))
            .count();
        if self.bracket.ops >= BRACKET_OPS || self.bracket.len + new > BRACKET_GROUPS {
            self.close_bracket();
        }
        if !self.bracket.open {
            self.bracket.open = true;
            self.add_bracket_shared(true);
        }
        self.bracket.ops += 1;
        for (table, index) in wanted.into_iter().flatten() {
            if self.bracket.holds(table, index) {
                continue;
            }
            match table {
                Table::Nodes => {
                    if let Some(group) = group_in(&self.nodes, index) {
                        group.add_lines_to(&mut self.bracket.before);
                    }
                }
                Table::Edges => {
                    if let Some(group) = group_in(&self.edges, index) {
                        group.add_lines_to(&mut self.bracket.before);
                    }
                }
            }
            self.bracket.groups[self.bracket.len] = Some((table, index));
            self.bracket.len += 1;
        }
    }

    /// Adds to the bracket's reading (`before`) or to `self.bracket.after`
    /// what the shared parts a write may change behind the bracket's back
    /// hold: the indexes, when the store has any (writes keep them through
    /// shared references). The other shared parts (dictionaries, counts, the
    /// collect's lists) count their growth where it happens, so the bracket
    /// does not read them.
    #[inline]
    fn add_bracket_shared(&mut self, before: bool) {
        if self.indexes.is_empty() {
            return;
        }
        let [property, text, vector] = self.indexes.counted_bytes();
        let lines = if before {
            &mut self.bracket.before
        } else {
            &mut self.bracket.after
        };
        for (line, bytes) in [
            (Line::PropertyIndexes, property),
            (Line::TextIndexes, text),
            (Line::VectorIndexes, vector),
        ] {
            lines[line.index()] = lines[line.index()].wrapping_add(bytes);
        }
    }

    /// Closes the bracket (see `Bracket`): the account adds what the groups
    /// it took in (and the indexes) hold now, less what they held, and
    /// settles.
    fn close_bracket(&mut self) {
        if !self.bracket.open {
            return;
        }
        self.bracket.after = [0; LINES];
        self.add_bracket_shared(false);
        for &(table, index) in self.bracket.groups[..self.bracket.len].iter().flatten() {
            match table {
                Table::Nodes => {
                    if let Some(group) = group_in(&self.nodes, index) {
                        group.add_lines_to(&mut self.bracket.after);
                    }
                }
                Table::Edges => {
                    if let Some(group) = group_in(&self.edges, index) {
                        group.add_lines_to(&mut self.bracket.after);
                    }
                }
            }
        }
        let (before, after) = (self.bracket.before, self.bracket.after);
        self.account.moved(&before, &after);
        self.bracket = Bracket::default();
        self.account.settle();
    }

    /// Counts what `change` does to the parts `touched` names and to the
    /// shared parts, after closing the bracket.
    fn counting<R>(&mut self, touched: Touched, change: impl FnOnce(&mut Self) -> R) -> R {
        self.close_bracket();
        let before = self.lines_of(touched);
        let result = change(self);
        let after = self.lines_of(touched);
        self.account.moved(&before, &after);
        result
    }

    /// Counts everything the store holds again, by a walk: after a load, or
    /// a change of the whole store. The counts the parts keep start from
    /// what they hold.
    fn recount(&mut self) {
        // A walk counts every write: the open bracket goes with its reading.
        self.bracket = Bracket::default();
        for group in self.nodes.values_mut() {
            group.retally();
        }
        for group in self.edges.values_mut() {
            group.retally();
        }
        self.note_key_columns();
        let lines = self.walk_lines();
        self.account.reset(lines);
    }

    /// Notes the property keys each table has a column of, from its row
    /// groups: after a load, or after a collect dropped a row group.
    fn note_key_columns(&mut self) {
        let node_keys: Vec<u32> = self
            .nodes
            .values()
            .flat_map(|group| group.columns.keys())
            .collect();
        let edge_keys: Vec<u32> = self
            .edges
            .values()
            .flat_map(|group| group.columns.keys())
            .collect();
        self.account.set_key_columns(Table::Nodes, node_keys);
        self.account.set_key_columns(Table::Edges, edge_keys);
    }

    /// About what `op` thaws: the decoded bytes of the cold columns its
    /// values go to. Nothing to look up while the store holds no cold
    /// column.
    fn thaw_bytes(&self, op: &DataOp) -> usize {
        if !self.account.holds_cold() {
            return 0;
        }
        let of = |group: Option<&Columns>, key: &str| {
            group
                .zip(self.keys.get_id(key))
                .map_or(0, |(columns, key)| columns.thaw_bytes(key))
        };
        let nodes = |id: NodeId| {
            self.nodes
                .get(&locate(id.as_u64()).0)
                .map(|group| &group.columns)
        };
        let edges = |id: EdgeId| {
            self.edges
                .get(&locate(id.as_u64()).0)
                .map(|group| &group.columns)
        };
        match op {
            DataOp::CreateNode { id, properties, .. } => properties
                .iter()
                .map(|(key, _)| of(nodes(*id), key.as_str()))
                .sum(),
            DataOp::CreateEdge { id, properties, .. } => properties
                .iter()
                .map(|(key, _)| of(edges(*id), key.as_str()))
                .sum(),
            DataOp::SetNodeProperty { id, key, .. } | DataOp::RemoveNodeProperty { id, key } => {
                of(nodes(*id), key.as_str())
            }
            DataOp::SetEdgeProperty { id, key, .. } | DataOp::RemoveEdgeProperty { id, key } => {
                of(edges(*id), key.as_str())
            }
            _ => 0,
        }
    }

    /// What a commit of `entries` touches, read before it, for
    /// [`check_commit`](Self::check_commit): its row groups (each once), what
    /// they and the shared parts hold, and what the account counts.
    #[cfg(debug_assertions)]
    fn commit_check(&self, entries: &[&grafeo_common::change::Change]) -> CommitCheck {
        use grafeo_common::change::Change;

        let mut groups: Vec<(bool, u64)> = Vec::new();
        for change in entries {
            match change {
                Change::Data { op, .. } => {
                    let Touched { nodes, edge } = Touched::of(op);
                    groups.extend(nodes.into_iter().flatten().map(|index| (true, index)));
                    groups.extend(edge.map(|index| (false, index)));
                }
                // The row groups the bulk range spans.
                Change::Bulk(range) if !range.ids.is_empty() => {
                    let nodes = range.table == Table::Nodes;
                    let (first, last) = (locate(range.ids.start).0, locate(range.ids.end - 1).0);
                    groups.extend((first..=last).map(|index| (nodes, index)));
                }
                Change::Bulk(_) => {}
                Change::RdfGraph { .. } => {}
            }
        }
        groups.sort_unstable();
        groups.dedup();
        let before = self.commit_lines(&groups);
        CommitCheck {
            groups,
            before,
            counted: self.account.counted_lines(),
        }
    }

    /// What the row groups of a commit and the shared parts hold.
    #[cfg(debug_assertions)]
    fn commit_lines(&self, groups: &[(bool, u64)]) -> Lines {
        let mut lines = self.shared_lines();
        for &(nodes, index) in groups {
            if nodes {
                if let Some(group) = self.node_group(index) {
                    group.add_lines_to(&mut lines);
                }
            } else if let Some(group) = self.edge_group(index) {
                group.add_lines_to(&mut lines);
            }
        }
        lines
    }

    /// Checks that a commit counted exactly what a bracket around it would
    /// have: what its row groups and the shared parts moved by equals what
    /// the account moved by.
    #[cfg(debug_assertions)]
    fn check_commit(&self, check: &CommitCheck) {
        let after = self.commit_lines(&check.groups);
        let counted = self.account.counted_lines();
        for index in 0..LINES {
            let held = after[index].wrapping_sub(check.before[index]);
            let moved = counted[index].wrapping_sub(check.counted[index]);
            assert_eq!(
                held,
                moved,
                "a commit moved {:?} by {held} bytes and counted {moved}",
                account::line_at(index)
            );
        }
    }

    /// Settles the account after a change: its grants cover what it counts.
    /// Closes the bracket first.
    fn settle(&mut self) {
        self.close_bracket();
        self.account.settle();
    }

    /// Settles the account without hysteresis, after a spill or a
    /// compression: what it freed leaves the buffer manager's count.
    fn settle_tight(&mut self) {
        self.close_bracket();
        self.account.settle_tight();
    }

    /// Whether `op` may grow the index buffers: an edge's create (the
    /// adjacency), or a node's write while the store has an index.
    fn may_grow_indexes(&self, op: &DataOp) -> bool {
        match op {
            DataOp::CreateEdge { .. } => true,
            DataOp::CreateNode { .. }
            | DataOp::SetNodeProperty { .. }
            | DataOp::RemoveNodeProperty { .. }
            | DataOp::AddNodeLabel { .. }
            | DataOp::RemoveNodeLabel { .. } => !self.indexes.is_empty(),
            DataOp::DeleteNode { .. }
            | DataOp::DeleteEdge { .. }
            | DataOp::SetEdgeProperty { .. }
            | DataOp::RemoveEdgeProperty { .. }
            | DataOp::InsertTriple { .. }
            | DataOp::DeleteTriple { .. } => false,
        }
    }
}

impl Inner {
    /// The node group at `index`, its own index checked against the key.
    #[inline]
    fn node_group(&self, index: u64) -> Option<&NodeGroup> {
        group_in(&self.nodes, index)
    }

    /// The node group at `index`, to change.
    #[inline]
    fn node_group_mut(&mut self, index: u64) -> Option<&mut NodeGroup> {
        let group = self.nodes.get_mut(&index)?;
        debug_assert_eq!(group.index, index, "a node group under another key");
        Some(group)
    }

    /// The edge group at `index`, its own index checked against the key.
    #[inline]
    fn edge_group(&self, index: u64) -> Option<&EdgeGroup> {
        group_in(&self.edges, index)
    }

    /// The edge group at `index`, to change.
    #[inline]
    fn edge_group_mut(&mut self, index: u64) -> Option<&mut EdgeGroup> {
        let group = self.edges.get_mut(&index)?;
        debug_assert_eq!(group.index, index, "an edge group under another key");
        Some(group)
    }

    /// Every node group with its index, ascending, each index checked.
    fn node_groups(&self) -> impl Iterator<Item = (u64, &NodeGroup)> {
        self.nodes.iter().map(|(&index, group)| {
            debug_assert_eq!(group.index, index, "a node group under another key");
            (index, group)
        })
    }

    /// Every edge group with its index, ascending, each index checked.
    fn edge_groups(&self) -> impl Iterator<Item = (u64, &EdgeGroup)> {
        self.edges.iter().map(|(&index, group)| {
            debug_assert_eq!(group.index, index, "an edge group under another key");
            (index, group)
        })
    }

    /// The node's group and row, if the row exists.
    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn node(&self, id: u64) -> Result<Option<(&NodeGroup, usize)>, Missing> {
        let (index, row) = locate(id);
        let Some(group) = self.node_group(index) else {
            return Ok(None);
        };
        Ok(group.versions()?.exists(row).then_some((group, row)))
    }

    fn node_mut(&mut self, id: u64) -> Result<Option<(&mut NodeGroup, usize)>, Missing> {
        let (index, row) = locate(id);
        let Some(group) = self.node_group_mut(index) else {
            return Ok(None);
        };
        let exists = group.versions()?.exists(row);
        Ok(exists.then_some((group, row)))
    }

    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn edge(&self, id: u64) -> Result<Option<(&EdgeGroup, usize)>, Missing> {
        let (index, row) = locate(id);
        let Some(group) = self.edge_group(index) else {
            return Ok(None);
        };
        Ok(group.versions()?.exists(row).then_some((group, row)))
    }

    fn edge_mut(&mut self, id: u64) -> Result<Option<(&mut EdgeGroup, usize)>, Missing> {
        let (index, row) = locate(id);
        let Some(group) = self.edge_group_mut(index) else {
            return Ok(None);
        };
        let exists = group.versions()?.exists(row);
        Ok(exists.then_some((group, row)))
    }

    /// The node's group and row, if `read` sees the node: one lookup of
    /// its vector's versions, a bit test while the vector is flat.
    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn node_seen(&self, id: u64, read: Read) -> Result<Option<(&NodeGroup, usize)>, Missing> {
        grafeo_common::work::count(grafeo_common::work::Work::RowGroupLookup, 1);
        let (index, row) = locate(id);
        let Some(group) = self.node_group(index) else {
            return Ok(None);
        };
        Ok(group.versions()?.visible(row, read).then_some((group, row)))
    }

    /// The edge's group and row, if `read` sees the edge (see
    /// [`node_seen`](Self::node_seen)).
    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn edge_seen(&self, id: u64, read: Read) -> Result<Option<(&EdgeGroup, usize)>, Missing> {
        grafeo_common::work::count(grafeo_common::work::Work::RowGroupLookup, 1);
        let (index, row) = locate(id);
        let Some(group) = self.edge_group(index) else {
            return Ok(None);
        };
        Ok(group.versions()?.visible(row, read).then_some((group, row)))
    }

    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn node_visible(&self, id: u64, read: Read) -> Result<bool, Missing> {
        Ok(self.node_seen(id, read)?.is_some())
    }

    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn edge_visible(&self, id: u64, read: Read) -> Result<bool, Missing> {
        Ok(self.edge_seen(id, read)?.is_some())
    }

    /// The names of label ids, in their order.
    fn label_names(&self, ids: &[u32]) -> Labels {
        ids.iter()
            .filter_map(|id| self.labels.get_name(*id).cloned())
            .collect()
    }

    /// The newest values of a row's columns, sorted by key name. Reserves
    /// nothing: a delete keeps them as its image, counted by capacity.
    fn values(&self, columns: &Columns, row: usize) -> Result<Properties, Missing> {
        self.named(columns.row(row), 0)
    }

    /// The values of a row's columns as `read` sees them, sorted by key
    /// name.
    fn values_at(&self, columns: &Columns, row: usize, read: Read) -> Result<Properties, Missing> {
        self.named(columns.row_at(row, read), VALUES_RESERVED)
    }

    /// Values by key id as values by key name, sorted by it, with room for at
    /// most `room` of them up front; the first chunk on file stops it.
    fn named(
        &self,
        values: impl Iterator<Item = Result<(u32, Value), Missing>>,
        room: usize,
    ) -> Result<Properties, Missing> {
        let room = values.size_hint().1.unwrap_or(0).min(room);
        let mut named = Properties::with_capacity(room);
        for found in values {
            let (key, value) = found?;
            if let Some(name) = self.keys.get_name(key) {
                named.push((PropertyKey::new(name.clone()), value));
            }
        }
        sort_entries(&mut named);
        Ok(named)
    }

    /// The node's labels and values as they are now.
    fn node_image(&self, id: u64) -> Result<Option<NodeImage>, Missing> {
        let Some((group, row)) = self.node(id)? else {
            return Ok(None);
        };
        Ok(Some(NodeImage {
            labels: self.label_names(&group.labels_of(row)?),
            properties: self.values(&group.columns, row)?,
        }))
    }

    /// The edge's ends, type and values as they are now.
    fn edge_image(&self, id: u64) -> Result<Option<EdgeImage>, Missing> {
        let Some((group, row)) = self.edge(id)? else {
            return Ok(None);
        };
        let (src, dst, edge_type) = group.ends(row)?;
        let properties = self.values(&group.columns, row)?;
        Ok(self
            .edge_types
            .get_name(edge_type)
            .map(|edge_type| EdgeImage {
                src: NodeId::new(src),
                dst: NodeId::new(dst),
                edge_type: edge_type.clone(),
                properties,
                deleted_with: None,
            }))
    }

    /// The node as `read` sees it.
    fn read_node(&self, id: u64, read: Read) -> Result<Option<Node>, Missing> {
        let Some((group, row)) = self.node(id)? else {
            return Ok(None);
        };
        if !group.version(row)?.visible(read) {
            return Ok(None);
        }
        Ok(Some(Node {
            id: NodeId::new(id),
            labels: self.label_names(&group.labels_at(row, read)?),
            properties: PropertyMap::from_distinct(self.values_at(&group.columns, row, read)?),
        }))
    }

    /// The edge as `read` sees it.
    fn read_edge(&self, id: u64, read: Read) -> Result<Option<Edge>, Missing> {
        let Some((group, row)) = self.edge(id)? else {
            return Ok(None);
        };
        if !group.version(row)?.visible(read) {
            return Ok(None);
        }
        let (src, dst, edge_type) = group.ends(row)?;
        let properties = PropertyMap::from_distinct(self.values_at(&group.columns, row, read)?);
        Ok(self.edge_types.get_name(edge_type).map(|edge_type| Edge {
            id: EdgeId::new(id),
            src: NodeId::new(src),
            dst: NodeId::new(dst),
            edge_type: edge_type.clone(),
            properties,
        }))
    }

    /// Whether `read` sees an edge of node `id`, either way: without the
    /// incoming edges kept, its incoming ones by a scan of the edge table.
    fn sees_an_edge_of(&self, id: u64, read: Read) -> Result<bool, Missing> {
        let Some((group, row)) = self.node(id)? else {
            return Ok(false);
        };
        for adjacent in group.adjacency(true)?.of(row) {
            if self.edge_visible(adjacent.edge, read)? {
                return Ok(true);
            }
        }
        if self.keeps_incoming() {
            for adjacent in group.adjacency(false)?.of(row) {
                if self.edge_visible(adjacent.edge, read)? {
                    return Ok(true);
                }
            }
        } else {
            for adjacent in self.incoming_by_scan(id)? {
                if self.edge_visible(adjacent.edge, read)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether the nodes' incoming edges are kept.
    fn keeps_incoming(&self) -> bool {
        self.incoming_edges == IncomingEdges::Kept
    }

    /// The directions of adjacency the store keeps for an edge's two ends:
    /// (node, other node, outgoing) for its source, and for its target when
    /// the incoming edges are kept.
    fn kept_ends(&self, src: u64, dst: u64) -> impl Iterator<Item = (u64, u64, bool)> + use<> {
        let incoming = self.keeps_incoming();
        [(src, dst, true), (dst, src, false)]
            .into_iter()
            .filter(move |(_, _, outgoing)| *outgoing || incoming)
    }

    /// Node `node`'s incoming edges as the edge table holds them, by edge
    /// id: every edge row with that target not collected yet, deleted ones
    /// included, as the incoming adjacency would list them. A store that
    /// keeps no incoming edges reads them so (`LpgStore` without backward
    /// adjacency scans its edges alike): one pass over the target column of
    /// every edge row group.
    fn incoming_by_scan(&self, node: u64) -> Result<impl Iterator<Item = Adjacent> + '_, Missing> {
        // Every edge group's versions and ends in memory first, so the walk
        // below meets no part on file.
        for (_, group) in self.edge_groups() {
            group.versions()?;
            group.all_ends()?;
        }
        Ok(self.edge_groups().flat_map(move |(index, group)| {
            let versions = group.versions.get();
            let ends = group.ends.get();
            ends.into_iter().flat_map(move |ends| {
                ends.dst
                    .pages()
                    .flat_map(|(first, page)| {
                        page.iter()
                            .enumerate()
                            .map(move |(offset, dst)| (first + offset, dst))
                    })
                    .filter(move |(row, dst)| {
                        **dst == node && versions.is_some_and(|versions| versions.exists(*row))
                    })
                    .map(move |(row, _)| Adjacent {
                        edge_type: *ends.edge_type.at(row),
                        other: *ends.src.at(row),
                        edge: index * ROWS_PER_GROUP + row as u64,
                    })
            })
        }))
    }

    /// The label id of `name`, which every name a node had keeps (the
    /// dictionary forgets none).
    fn label_id(&self, name: &str) -> Option<u32> {
        self.labels.get_id(name)
    }
}

/// One graph's store of row groups.
#[derive(Debug, Default)]
pub struct RowGroupStore {
    inner: lock::StoreLock<Inner>,
    next_node_id: AtomicU64,
    next_edge_id: AtomicU64,
    /// The latest epoch a write was stamped at.
    epoch: AtomicU64,
    /// Whether the store lists a vector (`collect`): a collect while it
    /// lists none returns at once, without taking the lock.
    has_listed: AtomicBool,
    /// The writes stamped at once and the entries commits stamped since the
    /// last collect: each may have left a version that only a reader before
    /// its epoch needs (`collect`).
    settled: AtomicUsize,
    /// One past the horizon of the last collect when it left committed
    /// versions some reader at that horizon may still need, 0 when it left
    /// none (`collect`).
    held_at: AtomicU64,
    /// The newest horizon a collect ran at (`collect`).
    collected_at: AtomicU64,
    /// Its named graphs, its graph id, and whether it was dropped (`graphs`).
    graphs: graphs::Graphs,
    /// Whether a property index waits for its first use (`index::slots`): a lookup while none
    /// does takes no lock to learn it. Relaxed, as a lookup that misses one answers without it.
    has_declared: AtomicBool,
    /// Whether a text or vector index does. Relaxed: the last build clears it under the lock the
    /// search takes next.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    has_declared_search: AtomicBool,
    /// What it tells of its vector indexes (`index::slots`).
    #[cfg(feature = "vector-index")]
    index_notice: index::AttachedNotice,
    /// Whether a row group of the store holds a waiting row (`reclaim`): a
    /// reclamation of a store without one returns at once, without the lock.
    has_waiting: AtomicBool,
    /// What waits in the store and its named graphs, shared with them
    /// (`reclaim`).
    ledger: Arc<reclaim::ReclaimLedger>,
    /// Whether the database keeps history (a retention window, H2c): replay
    /// then keeps what it replaces as an immediate write does (`history`).
    history: AtomicBool,
    /// The oldest epoch the store answers reads at: the newest horizon it
    /// was collected at, or the one its history was loaded from (`history`).
    floor: AtomicU64,
    /// What its checks met of stale column bounds (`stale_bounds`).
    stale_bounds: stale_bounds::StaleBounds,
    /// The degrees it has sampled for the planner (`degree_samples`).
    degree_samples: degree_samples::DegreeSamples,
    /// The buffer manager its grants come from, once a database attaches
    /// one (`account`).
    memory: account::Attached,
    /// The database's planning generation, which a large move of a count
    /// moves, once a database attaches it.
    planning: std::sync::OnceLock<Arc<AtomicU64>>,
    /// Which store this is, for the edge type filters it resolves (`read`).
    identity: StoreIdentity,
    /// The database file its parts on file are read from, once a database
    /// attaches it (`part_load`); a store without one never has a part on
    /// file.
    files: residency::Files,
    /// Where its loads write the chunks of vector-indexed columns, once a
    /// database keeps them on disk (`spill`).
    kept_on_disk: spill::KeptOnDisk,
    /// What its loads did (`residency_counts`).
    residency: residency::ResidencyCounters,
    /// Whether a write put a point into it, or it was marked as a store that
    /// may hold one (`graphs`).
    points: AtomicBool,
}

/// A number no other row-group store of the process has: a filter one store
/// resolved is never read with another's ids. Not an address, which a store
/// made after a dropped one may reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StoreIdentity(pub(crate) u64);

impl Default for StoreIdentity {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// What a collect took out: rows, and the values and label sets kept for
/// older readers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Collected {
    rows: usize,
    values: usize,
    /// The rows it left waiting, and the estimate it added for them
    /// (`reclaim`).
    dead_rows: usize,
    dead_bytes: usize,
}

impl RowGroupStore {
    /// An empty store that keeps each node's incoming edges.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs `read` under the read lock (#713): a read that meets a part on
    /// file stops with its [`Missing`] before it returns anything, and runs
    /// again once that part is loaded. So `read` changes nothing outside
    /// itself, or puts it back as it was when it starts (a paged scan
    /// truncates its page, `node_ids_after`), or keeps the rows it has
    /// finished and goes on behind them (a batch read, `read_rest`): a
    /// finished row stays right, since the view it was read at is fixed.
    ///
    /// # Errors
    ///
    /// The load's error, or an internal error when the same part misses
    /// again after [`READ_RELOADS`] loads in a row.
    #[inline]
    fn read_with<T>(
        &self,
        mut read: impl FnMut(&Inner) -> Result<T, Missing>,
    ) -> grafeo_common::utils::error::Result<T> {
        // `read` is called in one place, so it inlines here; the lock is
        // released before a load, which one body does for every read.
        let mut again = (None, 0);
        loop {
            let tried = read(&self.inner.read());
            match tried {
                Ok(value) => return Ok(value),
                Err(missing) => self.reload(missing, &mut again)?,
            }
        }
    }

    /// [`read_with`](Self::read_with) for a read that can also fail on its
    /// own: its error is returned as it is.
    ///
    /// # Errors
    ///
    /// The read's own error, or those of `read_with`.
    #[inline]
    fn read_or_fail<T>(
        &self,
        mut read: impl FnMut(&Inner) -> Result<T, residency::ReadError>,
    ) -> grafeo_common::utils::error::Result<T> {
        let mut again = (None, 0);
        loop {
            let tried = read(&self.inner.read());
            match tried {
                Ok(value) => return Ok(value),
                Err(residency::ReadError::Failed(error)) => return Err(error),
                Err(residency::ReadError::OnFile(missing)) => self.reload(missing, &mut again)?,
            }
        }
    }

    /// Loads `missing`, which a read met on file, before the read runs
    /// again: the path every read shares, out of their way. `again` holds
    /// the read's last miss and how many times in a row it missed.
    ///
    /// # Errors
    ///
    /// The load's error, or an internal error when the same part misses
    /// again after [`READ_RELOADS`] loads in a row.
    #[cold]
    #[inline(never)]
    fn reload(
        &self,
        missing: Missing,
        again: &mut (Option<Missing>, u32),
    ) -> grafeo_common::utils::error::Result<()> {
        // The same part missed again right after its load: an eviction took
        // it meanwhile, which a read survives; one that never stops is a bug.
        *again = match *again {
            (Some(last), count) if last == missing => (Some(missing), count + 1),
            _ => (Some(missing), 1),
        };
        if again.1 > READ_RELOADS {
            return Err(grafeo_common::utils::error::Error::Internal(format!(
                "{missing}, again after {READ_RELOADS} loads"
            )));
        }
        self.load(missing, part_load::Room::Forced)?;
        #[cfg(test)]
        AFTER_READ_LOAD.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook();
            }
        });
        Ok(())
    }

    /// An empty store that keeps each node's incoming edges, or with
    /// `backward_edges` false keeps none, as `LpgStoreConfig::backward_edges`
    /// and the database's `Config::backward_edges` say: an edge is then in
    /// its source's adjacency only, a read of a node's incoming edges scans
    /// the edge table, [`has_backward_adjacency`](crate::graph::GraphStore::has_backward_adjacency)
    /// is false so a planner can avoid them, and a checkpoint writes no
    /// incoming adjacency. Its named graphs are built the same way.
    #[must_use]
    pub fn with_backward_edges(backward_edges: bool) -> Self {
        let store = Self::default();
        store.inner.write().incoming_edges = if backward_edges {
            IncomingEdges::Kept
        } else {
            IncomingEdges::NotKept
        };
        store
    }

    /// Takes the memory it holds from `manager` from now on: the grants of
    /// its account cover what it counts, and a write past the memory limit
    /// is refused (once admission refuses). A database attaches its buffer
    /// manager once, after building it; each named graph gets the root's.
    /// A store keeps the first manager it gets.
    pub fn attach_memory(&self, manager: Arc<BufferManager>) {
        if !self.memory.set(Arc::clone(&manager)) {
            return;
        }
        self.inner.write().account.attach(Arc::clone(&manager));
        self.degree_samples.attach(&manager);
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.attach_memory(Arc::clone(&manager));
            }
        }
    }

    /// Reads its parts on file, and those of its named graphs, from `files`,
    /// the database file it was read from. A store keeps the first it gets.
    pub fn attach_files(&self, files: Arc<dyn grafeo_common::storage::ChunkFetch>) {
        if self.files.0.set(Arc::clone(&files)).is_err() {
            return;
        }
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.attach_files(Arc::clone(&files));
            }
        }
    }

    /// The database file it reads its parts on file from, once attached.
    pub(super) fn files(&self) -> Option<&Arc<dyn grafeo_common::storage::ChunkFetch>> {
        self.files.0.get()
    }

    /// Moves `generation`, the database's planning generation, when a commit
    /// or a write moves a count the planner reads far enough (see
    /// [`PLAN_STATISTICS_MIN_ROWS`]): the plans cached from the old counts
    /// are made again. A database attaches it once; each named graph gets
    /// the root's. A store keeps the first it gets.
    pub fn attach_planning_generation(&self, generation: Arc<AtomicU64>) {
        if self.planning.set(Arc::clone(&generation)).is_err() {
            return;
        }
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.attach_planning_generation(Arc::clone(&generation));
            }
        }
    }

    /// Takes the counts as they are now as the planning anchors, of this
    /// store and its named graphs: what an open does once its loads and
    /// replay are done.
    pub fn anchor_plan_statistics(&self) {
        self.inner.write().counts.anchor_plan_statistics();
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.anchor_plan_statistics();
            }
        }
    }

    /// Moves the attached planning generation when `moved`.
    fn note_plan_statistics(&self, moved: bool) {
        if moved && let Some(generation) = self.planning.get() {
            generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// The planning generation, for a named graph built for this store.
    fn planning_generation(&self) -> Option<&Arc<AtomicU64>> {
        self.planning.get()
    }

    /// The nodes it counts at its latest epoch, without a scan: the figure
    /// of an index build's estimate.
    #[must_use]
    pub fn nodes_counted(&self) -> usize {
        usize::try_from(self.inner.read().counts.nodes.max(0)).unwrap_or(usize::MAX)
    }

    /// The buffer manager it takes its memory from, once attached.
    #[must_use]
    pub fn memory_manager(&self) -> Option<&Arc<BufferManager>> {
        self.memory.get()
    }

    /// Whether it keeps each node's incoming edges (see
    /// [`with_backward_edges`](Self::with_backward_edges)).
    #[must_use]
    pub fn keeps_backward_edges(&self) -> bool {
        self.inner.read().keeps_incoming()
    }

    /// The vectors of rows, nodes and edges, whose version info holds
    /// stamps (the others hold one bit per row).
    #[cfg(test)]
    pub(crate) fn stamped_vectors(&self) -> usize {
        let inner = self.inner.read();
        // Every part is in memory in the stores the tests read.
        inner
            .node_groups()
            .map(|(_, group)| group.versions().expect("in memory").stamped())
            .sum::<usize>()
            + inner
                .edge_groups()
                .map(|(_, group)| group.versions().expect("in memory").stamped())
                .sum::<usize>()
    }

    /// The label, edge type and property key dictionaries, each as its
    /// names with their ids (ids ascending) and its next id.
    #[cfg(test)]
    pub(crate) fn dictionaries(&self) -> [(Vec<(u32, String)>, u32); 3] {
        let inner = self.inner.read();
        let listed = |dictionary: &NameDictionary| {
            let names = dictionary
                .iter()
                .map(|(id, name)| (id, name.to_string()))
                .collect();
            (names, dictionary.next_id())
        };
        [
            listed(&inner.labels),
            listed(&inner.edge_types),
            listed(&inner.keys),
        ]
    }

    /// The undo nodes of the value and label chains, nodes and edges.
    #[cfg(test)]
    pub(crate) fn update_nodes(&self) -> usize {
        let inner = self.inner.read();
        inner
            .nodes
            .values()
            .map(|group| group.columns.update_nodes() + group.label_updates.nodes())
            .sum::<usize>()
            + inner
                .edges
                .values()
                .map(|group| group.columns.update_nodes())
                .sum::<usize>()
    }

    /// The reader at the store's current epoch.
    fn now(&self) -> Read {
        Read::At(self.epoch.load(Ordering::Acquire))
    }
}

#[cfg(test)]
mod tests {
    use super::{ABSENT, PENDING, Read, RowVersion, locate};

    /// A node read in a wide, sparse group reserves room for a few values and labels, not one
    /// per key or label of the group.
    #[test]
    fn a_read_in_a_wide_sparse_group_reserves_a_few_entries() {
        use grafeo_common::types::{PropertyKey, Value};

        let store = super::RowGroupStore::new();
        for i in 0..1_000_i64 {
            store.create_node_with_props(
                &[format!("Label{}", i % 100).as_str()],
                &[(PropertyKey::new(format!("key{i}")), Value::Int64(i))],
            );
        }
        let mia = store.create_node_with_props(
            &["Person"],
            &[
                (PropertyKey::new("name"), Value::from("Mia")),
                (PropertyKey::new("age"), Value::Int64(3)),
            ],
        );
        let inner = store.inner.read();
        let (group, row) = inner.node(mia.as_u64()).unwrap().unwrap();
        assert!(group.labels.len() > 100, "the group has many labels");
        let values = inner
            .values_at(&group.columns, row, super::Read::At(u64::MAX))
            .unwrap();
        assert_eq!(values.len(), 2);
        assert!(
            values.capacity() < 100,
            "{} values reserved for 2 of 1,002 keys",
            values.capacity()
        );
        let image = inner.node_image(mia.as_u64()).unwrap().unwrap();
        assert!(
            image.properties.capacity() < 8,
            "{} values reserved in the image of 2",
            image.properties.capacity()
        );
        let labels = group.labels_of(row).unwrap();
        assert_eq!(labels.len(), 1);
        assert!(
            labels.capacity() < 50,
            "{} labels reserved for 1 of 101",
            labels.capacity()
        );
    }

    /// A row `collect` takes out leaves no label, value or adjacency entry
    /// in its row group, nor does its edge.
    #[test]
    fn a_collected_row_leaves_nothing_behind() {
        use crate::graph::conformance::{Tx, people};

        let store = super::RowGroupStore::new();
        let people = people(&store).unwrap();
        let mut tx = Tx::begin(&store, 10);
        tx.delete_edge(people.gus_mia).unwrap();
        tx.delete_node(people.mia).unwrap();
        let epoch = tx.commit().unwrap();
        let (_, mia) = locate(people.mia.as_u64());
        let (_, gus) = locate(people.gus.as_u64());
        let (_, edge) = locate(people.gus_mia.as_u64());
        {
            let inner = store.inner.read();
            let nodes = &inner.nodes[&0];
            assert_eq!(
                nodes.labels_of(mia).unwrap().len(),
                1,
                "Mia is a Person until the collect"
            );
            assert_eq!(nodes.adjacency(true).unwrap().of(gus).count(), 1);
        }
        assert_eq!(store.collect(epoch), 2);
        let inner = store.inner.read();
        let nodes = &inner.nodes[&0];
        assert_eq!(nodes.labels_of(mia).unwrap(), Vec::<u32>::new());
        assert_eq!(
            nodes.columns.row(mia).count(),
            0,
            "no value of Mia's is left"
        );
        assert_eq!(nodes.adjacency(false).unwrap().of(mia).count(), 0);
        assert_eq!(
            nodes.adjacency(true).unwrap().of(gus).count(),
            0,
            "nor Gus's entry of the edge"
        );
        assert_eq!(
            inner.edges[&0].columns.row(edge).count(),
            0,
            "nor the edge's since"
        );
    }

    #[test]
    fn ids_map_to_their_row_group_and_row() {
        assert_eq!(locate(0), (0, 0));
        assert_eq!(locate(65_535), (0, 65_535));
        assert_eq!(locate(65_536), (1, 0));
        assert_eq!(locate((1 << 40) + 2), (1 << 24, 2));
    }

    #[test]
    fn a_reader_sees_committed_versions_up_to_its_epoch_and_its_own_pending_ones() {
        let transaction = 88;
        let committed = RowVersion {
            created: 3,
            deleted: ABSENT,
        };
        assert!(!committed.visible(Read::At(2)));
        assert!(committed.visible(Read::At(3)));
        let deleted_later = RowVersion {
            created: 3,
            deleted: 19,
        };
        assert!(deleted_later.visible(Read::At(18)) && !deleted_later.visible(Read::At(19)));
        let pending = RowVersion {
            created: PENDING | transaction,
            deleted: ABSENT,
        };
        assert!(pending.visible(Read::Transaction {
            id: 88,
            snapshot: 0
        }));
        assert!(!pending.visible(Read::Transaction {
            id: 7,
            snapshot: 1_000
        }));
        assert!(!pending.visible(Read::At(1_000)));
        let deleting = RowVersion {
            created: 3,
            deleted: PENDING | transaction,
        };
        assert!(!deleting.visible(Read::Transaction {
            id: 88,
            snapshot: 3
        }));
        assert!(deleting.visible(Read::Transaction { id: 7, snapshot: 3 }));
        assert!(
            deleting.visible(Read::At(3)),
            "a delete takes effect at its commit"
        );
        assert_eq!(RowVersion::NONE.created, ABSENT);
    }
}
