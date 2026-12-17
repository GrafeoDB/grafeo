//! Garbage collection over the list of vectors with versions (#412 S6).
//!
//! Every vector of 2,048 rows, of either table, that gains a version stamp
//! (a create or a delete) or an undo node of a value or label chain is
//! listed once in its store: a bit per vector in its row group, and the row
//! group once in the store's list. [`collect`](RowGroupStore::collect)
//! visits those vectors alone, and returns at once, without the lock, while
//! nothing is listed. A vector stays listed while something in it is above
//! the horizon (a stamp or an undo node not committed by then), and leaves
//! the list once it is flat with no chain.
//!
//! The list may hold more than that (a rollback or a read's
//! [`collect_kept`](RowGroupStore::collect_kept) emptied a vector since),
//! never less: every vector with a stamp or a chain is listed.
//! [`collect_all`](RowGroupStore::collect_all) walks every vector, for tests
//! and as a fallback, and lists exactly the vectors with versions left.
//!
//! An immediate write keeps what it replaces whatever readers there are, and
//! the engine asks for a collect after each immediate call and each commit
//! ([`collect_after_write`](RowGroupStore::collect_after_write)), which runs
//! only when it is due: once [`COLLECT_BOUND`] writes stamped at once and
//! entries stamped by commits came since the last collect, or once the
//! horizon passed the one at which the last collect left committed versions
//! (the reader that held them ended). Most writes skip it, and what no
//! reader needs stays bounded: past the versions a reader still needs, a
//! store holds what at most `COLLECT_BOUND` such writes and entries left, a
//! kept value or label set each and the stamps of at most one vector each
//! (up to about 32 KiB, for a vector whose rows two creators and more than
//! 32 deletes met).
//!
//! That collect also takes the rows deleted by the horizon out of the
//! versions, on the thread of the commit that asked for it, and costs what
//! the commits wrote: the vectors it visits are settled and collapsed by
//! their written rows. No reader sees such a row from then on; its data
//! (adjacency, values, labels, index entries other than its text) waits for
//! a reclamation (`reclaim`), which the collect runs itself when the waiting
//! rows are past the store's limit.
//!
//! A collect decides from the parts in memory and never fetches one
//! (#713). The kept values and labels of a row group go whatever of it is on
//! file, once the index entries they hold are out, and its stamps collapse
//! when its versions are in memory and no row goes. A row to take out
//! waits, listed, until every part of its group is in memory.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use grafeo_common::change::Table;
use grafeo_common::types::EpochId;
use grafeo_common::utils::hash::{FxHashMap, FxHashSet};

use super::account::{LINES, Line, Lines, add_lines};
use super::updates::VECTORS;
use super::versions::{VECTOR_ROWS, Versions};
use super::{Collected, EdgeGroup, Inner, NodeGroup, RowGroupStore, Touched, locate};

const _: () = assert!(
    VECTORS == u32::BITS as usize,
    "a bit per vector of a row group"
);

/// How many writes stamped at once and entries stamped by commits a store
/// takes before a collect after a write runs (see the module docs).
pub(crate) const COLLECT_BOUND: usize = 32;

/// The row groups with a listed vector, each once, per table.
#[derive(Debug, Default)]
pub(super) struct Listed {
    pub(super) nodes: Vec<u64>,
    pub(super) edges: Vec<u64>,
}

impl Listed {
    /// Whether no row group has a listed vector.
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty()
    }

    /// The heap bytes of its lists of node and of edge row groups.
    pub(super) fn heap_bytes(&self) -> (usize, usize) {
        (
            self.nodes.capacity() * std::mem::size_of::<u64>(),
            self.edges.capacity() * std::mem::size_of::<u64>(),
        )
    }
}

/// The bit of `row`'s vector in its row group's mask of listed vectors.
fn bit(row: usize) -> u32 {
    1 << (row / VECTOR_ROWS)
}

/// The vectors of `mask`, ascending.
fn vectors(mut mask: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let vector = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(vector)
    })
}

/// The vectors of `mask` for which `holds` answers true, a bit each.
pub(super) fn vectors_where(mask: u32, holds: impl Fn(usize) -> bool) -> u32 {
    vectors(mask)
        .filter(|vector| holds(*vector))
        .fold(0, |found, vector| found | 1 << vector)
}

/// The mask of the vectors of a row group `unsettled` says hold versions.
fn mask_of(unsettled: impl Fn(usize) -> bool) -> u32 {
    (0..VECTORS)
        .filter(|vector| unsettled(*vector))
        .fold(0, |mask, vector| mask | 1 << vector)
}

#[cfg(test)]
thread_local! {
    /// How many clears succeed before a test's forced failure (see
    /// `fail_clear_after`).
    static FAIL_CLEAR_AFTER: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Whether every clear fails (see `fail_every_clear`).
    static FAIL_EVERY_CLEAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A test makes the clear after `succeeding` more succeed fail, once.
#[cfg(test)]
fn fail_clear_after(succeeding: usize) {
    FAIL_CLEAR_AFTER.with(|cell| cell.set(Some(succeeding)));
}

/// A test makes every clear fail from now on, or none.
#[cfg(test)]
pub(super) fn fail_every_clear(fail: bool) {
    FAIL_EVERY_CLEAR.with(|cell| cell.set(fail));
}

/// Whether the next clear of a reclamation fails, as a test asked.
#[cfg(test)]
pub(super) fn forced_clear_failure() -> bool {
    if FAIL_EVERY_CLEAR.with(std::cell::Cell::get) {
        return true;
    }
    FAIL_CLEAR_AFTER.with(|cell| match cell.get() {
        Some(0) => {
            cell.set(None);
            true
        }
        Some(left) => {
            cell.set(Some(left - 1));
            false
        }
        None => false,
    })
}

/// Outside tests no clear is forced to fail.
#[cfg(not(test))]
#[inline]
pub(super) fn forced_clear_failure() -> bool {
    false
}

/// Keeps in `listed` the row groups that still list a vector, dropping from
/// `groups` the ones left without rows, as a load would not make them.
/// `parts` gives a group's versions, its mask and whether a row of it waits
/// (which keeps it), and `dropping` sees each group before it goes. In
/// place, so the list keeps its buffer from one collect to the next.
fn keep_listed<G>(
    groups: &mut BTreeMap<u64, G>,
    listed: &mut Vec<u64>,
    parts: impl Fn(&G) -> (Option<&Versions>, u32, bool),
    mut dropping: impl FnMut(&G),
) {
    listed.retain(|index| {
        let Some(group) = groups.get(index) else {
            return false;
        };
        let (versions, mask, waits) = parts(group);
        // Versions on file hold rows, or the group would not have chunks.
        if !waits && versions.is_some_and(Versions::is_empty) {
            dropping(group);
            groups.remove(index);
            false
        } else {
            mask != 0
        }
    });
}

impl NodeGroup {
    /// Whether vector `vector` holds versions: stamps, or a value or label
    /// chain.
    fn unsettled(&self, vector: usize) -> bool {
        self.versions
            .get()
            .is_some_and(|versions| versions.is_stamped(vector))
            || self.columns.has_chain(vector)
            || self.label_updates.has_chain(vector)
    }
}

impl EdgeGroup {
    /// Whether vector `vector` holds versions: stamps, or a value chain. A
    /// group read as one that is on file holds what it listed when it went: a
    /// checkpoint looks there for the edges that left the history.
    fn unsettled(&self, vector: usize) -> bool {
        let stamped = match self.versions.get() {
            Some(versions) => versions.is_stamped(vector),
            None => self.whole.is_some() && self.listed & (1 << vector) != 0,
        };
        stamped || self.columns.has_chain(vector)
    }
}

impl Inner {
    /// Lists the vector of row `raw` of `table`, a row whose group exists;
    /// returns whether the store listed nothing before.
    pub(super) fn list(&mut self, table: Table, raw: u64) -> bool {
        let was_empty = self.listed.is_empty();
        let (index, row) = locate(raw);
        let (mask, groups) = match table {
            Table::Nodes => (
                self.nodes.get_mut(&index).map(|group| &mut group.listed),
                &mut self.listed.nodes,
            ),
            Table::Edges => (
                self.edges.get_mut(&index).map(|group| &mut group.listed),
                &mut self.listed.edges,
            ),
        };
        let Some(mask) = mask else {
            return false;
        };
        let mut grown = 0;
        if *mask == 0 {
            let before = groups.capacity();
            groups.push(index);
            grown = (groups.capacity() - before) * std::mem::size_of::<u64>();
        }
        *mask |= bit(row);
        // Counted here, not by the writes' bracket: rare, once per row group
        // listed past the list's room.
        let line = match table {
            Table::Nodes => Line::NodeVersions,
            Table::Edges => Line::EdgeVersions,
        };
        self.account.grown(line, grown);
        was_empty && !self.listed.is_empty()
    }

    /// Collects the listed vectors at `horizon` (see
    /// [`RowGroupStore::collect`]) and keeps listed the ones that still hold
    /// versions.
    fn collect_listed(&mut self, horizon: u64) -> Collected {
        let mut nodes = std::mem::take(&mut self.listed.nodes);
        let mut edges = std::mem::take(&mut self.listed.edges);
        for groups in [&mut nodes, &mut edges] {
            groups.sort_unstable();
            groups.dedup();
        }
        // The index entries no reader at the horizon or later finds go
        // first, while the rows still hold what they were made from. A group
        // whose entries need a part on file keeps its chains for a later
        // collect.
        #[cfg(feature = "text-index")]
        self.unindex_deleted_text(horizon, &nodes);
        let waiting = self.unindex_collected(horizon, &nodes);
        // What the rows taken out hold is counted from these.
        let lines = self.account.counted_lines();
        let mut values = 0;
        let mut rows = 0;
        // The rows taken out of the versions, per row group: dead from now
        // on, their data left for a reclamation.
        let mut dead: Vec<(Table, u64, Vec<usize>)> = Vec::new();
        // The edges among them that the followed image holds as history: once
        // they are out, nothing here names the groups that hold them. The
        // edges that stay are the snapshot's to mark, so a collect costs what
        // it takes out, not what the history holds.
        let mut held_by_image = Vec::new();
        for index in &edges {
            let Some(group) = self.edges.get_mut(index) else {
                continue;
            };
            let resident = group.all_resident();
            let held = group.lines();
            let mut mask = group.listed;
            for vector in vectors(group.listed) {
                // A vector not settled by the horizon keeps its stamps. A row
                // to take out has its group in memory (see the nodes').
                if let Some(versions) = group.versions.get()
                    && let Some(gone) = versions.collapsible(vector, horizon, true)
                    && (resident || gone.is_empty())
                {
                    if let Some(from) = self.image_history {
                        for row in &gone {
                            if versions.get(*row).deleted > from
                                && let Ok((src, dst, _)) = group.ends(*row)
                            {
                                let id = index * super::ROWS_PER_GROUP + *row as u64;
                                held_by_image.push((id, (src, dst)));
                            }
                        }
                    }
                    if let Some(versions) = group.versions.get_mut() {
                        versions.apply_collapse(vector, &gone);
                    }
                    rows += gone.len();
                    if !gone.is_empty() {
                        dead.push((Table::Edges, *index, gone));
                    }
                }
                values += group.columns.collect_vector(vector, horizon);
                if !group.unsettled(vector) {
                    mask &= !(1 << vector);
                }
                if !group
                    .versions
                    .get()
                    .is_some_and(|versions| versions.holds_rows(vector))
                {
                    group.emptied |= 1 << vector;
                }
            }
            group.listed = mask;
            self.account.moved(&held, &group.lines());
        }
        for (id, ends) in held_by_image {
            self.mark_edge_and_ends(id, Some(ends));
        }
        for index in nodes.iter().filter(|index| !waiting.contains(*index)) {
            let Some(group) = self.nodes.get_mut(index) else {
                continue;
            };
            // A row to take out has its group in memory today (a delete loads every part of it,
            // and `evict_clean` keeps a listed group whole); should that break, the row waits.
            let resident = group.all_resident();
            let held = group.lines();
            let mut mask = group.listed;
            // Whether the collect changed the group: a row taken out, a kept
            // value dropped, or a vector settled.
            let mut changed = false;
            for vector in vectors(group.listed) {
                // A vector not settled by the horizon keeps its stamps.
                if let Some(gone) = group
                    .versions
                    .get()
                    .and_then(|versions| versions.collapsible(vector, horizon, true))
                    && (resident || gone.is_empty())
                    && let Some(versions) = group.versions.get_mut()
                {
                    versions.apply_collapse(vector, &gone);
                    rows += gone.len();
                    changed |= !gone.is_empty();
                    if !gone.is_empty() {
                        dead.push((Table::Nodes, *index, gone));
                    }
                }
                let dropped = group.columns.collect_vector(vector, horizon)
                    + group.label_updates.collect_vector(vector, horizon);
                values += dropped;
                changed |= dropped > 0;
                if !group.unsettled(vector) {
                    mask &= !(1 << vector);
                }
                if !group
                    .versions
                    .get()
                    .is_some_and(|versions| versions.holds_rows(vector))
                {
                    group.emptied |= 1 << vector;
                }
            }
            group.marks.settled |= changed || mask != group.listed;
            group.listed = mask;
            self.account.moved(&held, &group.lines());
        }
        let (dead_rows, dead_bytes) = self.note_dead(dead, &lines);
        // A rollback or the rows taken out may leave vectors without rows:
        // their pages go back, those of waiting rows' vectors aside.
        for index in &edges {
            // A group with a part on file keeps its head until a later
            // collect.
            if let Some(group) = self.edges.get_mut(index) {
                let held = group.lines();
                let _trimmed = group.trim_emptied();
                // Also after a trim a part on file stopped partway.
                self.account.moved(&held, &group.lines());
            }
        }
        for index in &nodes {
            // A group with a part on file keeps its head until a later
            // collect.
            if let Some(group) = self.nodes.get_mut(index) {
                let held = group.lines();
                let _trimmed = group.trim_emptied();
                // Also after a trim a part on file stopped partway.
                self.account.moved(&held, &group.lines());
            }
        }
        // A row group left without rows leaves the account with what it
        // holds, by its walk, and with its columns.
        let mut dropped: Lines = [0; LINES];
        let mut gone_columns: Vec<(Table, Vec<u32>)> = Vec::new();
        keep_listed(
            &mut self.edges,
            &mut edges,
            |group| (group.versions.get(), group.listed, group.has_waiting()),
            |group| {
                add_lines(&mut dropped, &group.walk_lines());
                gone_columns.push((Table::Edges, group.columns.keys().collect()));
            },
        );
        keep_listed(
            &mut self.nodes,
            &mut nodes,
            |group| (group.versions.get(), group.listed, group.has_waiting()),
            |group| {
                add_lines(&mut dropped, &group.walk_lines());
                gone_columns.push((Table::Nodes, group.columns.keys().collect()));
            },
        );
        if dropped != [0; LINES] {
            self.account.subtract(&dropped);
        }
        for (table, keys) in gone_columns {
            self.account.columns_gone(table, keys);
        }
        // Nothing was listed meanwhile: the collect holds the lock. A list
        // left empty gives its buffer back, so a store with nothing listed
        // holds no list.
        let kept = |list: Vec<u64>| if list.is_empty() { Vec::new() } else { list };
        self.listed.edges = kept(edges);
        self.listed.nodes = kept(nodes);
        Collected {
            rows,
            values,
            dead_rows,
            dead_bytes,
        }
    }

    /// Drops the values and label sets the listed vectors keep only for
    /// readers before `horizon` (see [`RowGroupStore::collect_kept`]). Every
    /// vector stays listed, one left without versions too.
    fn collect_kept(&mut self, horizon: u64) {
        // As in `collect_listed`.
        let waiting = self.unindex_collected(horizon, &self.listed.nodes);
        for index in &self.listed.edges {
            let Some(group) = self.edges.get_mut(index) else {
                continue;
            };
            let held = group.lines();
            for vector in vectors(group.listed) {
                group.columns.collect_vector(vector, horizon);
            }
            self.account.moved(&held, &group.lines());
        }
        for index in &self.listed.nodes {
            if waiting.contains(index) {
                continue;
            }
            let Some(group) = self.nodes.get_mut(index) else {
                continue;
            };
            let held = group.lines();
            for vector in vectors(group.listed) {
                let dropped = group.columns.collect_vector(vector, horizon)
                    + group.label_updates.collect_vector(vector, horizon);
                group.marks.settled |= dropped > 0;
            }
            self.account.moved(&held, &group.lines());
        }
    }

    /// What [`RowGroupStore::collect_all`] does: the collect of every vector
    /// at `horizon`, then the list built anew.
    fn collect_all(&mut self, horizon: u64) -> Collected {
        // It walks every row anyway. An edge on file waits there.
        self.mark_left_history(horizon);
        let every: Vec<u64> = self.nodes.keys().copied().collect();
        // As in `collect_listed`.
        #[cfg(feature = "text-index")]
        self.unindex_deleted_text(horizon, &every);
        let waiting = self.unindex_collected(horizon, &every);
        let lines = self.account.counted_lines();
        let mut values = 0;
        let mut rows = 0;
        let mut dead: Vec<(Table, u64, Vec<usize>)> = Vec::new();
        for (index, group) in &mut self.edges {
            let resident = group.all_resident();
            for vector in 0..group.versions.get().map_or(0, Versions::vector_count) {
                // A vector not settled by the horizon keeps its stamps.
                if let Some(gone) = group
                    .versions
                    .get()
                    .and_then(|versions| versions.collapsible(vector, horizon, false))
                    && (resident || gone.is_empty())
                    && let Some(versions) = group.versions.get_mut()
                {
                    versions.apply_collapse(vector, &gone);
                    rows += gone.len();
                    if !gone.is_empty() {
                        dead.push((Table::Edges, *index, gone));
                    }
                }
            }
            values += group.columns.collect(horizon);
        }
        for (index, group) in &mut self.nodes {
            if waiting.contains(index) {
                continue;
            }
            let resident = group.all_resident();
            let unsettled = mask_of(|vector| group.unsettled(vector));
            let mut changed = false;
            for vector in 0..group.versions.get().map_or(0, Versions::vector_count) {
                // A vector not settled by the horizon keeps its stamps.
                if let Some(gone) = group
                    .versions
                    .get()
                    .and_then(|versions| versions.collapsible(vector, horizon, false))
                    && (resident || gone.is_empty())
                    && let Some(versions) = group.versions.get_mut()
                {
                    versions.apply_collapse(vector, &gone);
                    rows += gone.len();
                    changed |= !gone.is_empty();
                    if !gone.is_empty() {
                        dead.push((Table::Nodes, *index, gone));
                    }
                }
            }
            let mut dropped = group.columns.collect(horizon);
            if !group.label_updates.is_empty() {
                dropped += group.label_updates.collect(horizon);
            }
            values += dropped;
            group.marks.settled |=
                changed || dropped > 0 || mask_of(|vector| group.unsettled(vector)) != unsettled;
        }
        let (dead_rows, dead_bytes) = self.note_dead(dead, &lines);
        // A row group without rows, waiting ones included, goes whole, as a
        // load would not make it; the others give back the pages of their
        // vectors without rows.
        self.edges.retain(|_, group| {
            group.has_waiting() || !group.versions.get().is_some_and(Versions::is_empty)
        });
        self.nodes.retain(|_, group| {
            group.has_waiting() || !group.versions.get().is_some_and(Versions::is_empty)
        });
        // A part on file keeps its pages until it loads.
        for group in self.edges.values_mut() {
            let _trimmed = group.trim_head();
        }
        for group in self.nodes.values_mut() {
            let _trimmed = group.trim_head();
        }
        self.relist();
        Collected {
            rows,
            values,
            dead_rows,
            dead_bytes,
        }
    }

    /// Lists exactly the vectors that hold versions.
    pub(super) fn relist(&mut self) {
        self.listed = Listed::default();
        for (index, group) in &mut self.nodes {
            group.listed = mask_of(|vector| group.unsettled(vector));
            if group.listed != 0 {
                self.listed.nodes.push(*index);
            }
        }
        for (index, group) in &mut self.edges {
            group.listed = mask_of(|vector| group.unsettled(vector));
            if group.listed != 0 {
                self.listed.edges.push(*index);
            }
        }
    }

    /// Lists the vectors of one row group read back whole (#713), its mask
    /// before the read `before`: a group joins the list when its mask leaves
    /// 0, as [`list`](Self::list) adds one.
    pub(super) fn relist_group(&mut self, nodes: bool, index: u64, before: u32) {
        let (mask, groups) = if nodes {
            (
                self.nodes.get_mut(&index).map(|group| {
                    group.listed = mask_of(|vector| group.unsettled(vector));
                    group.listed
                }),
                &mut self.listed.nodes,
            )
        } else {
            (
                self.edges.get_mut(&index).map(|group| {
                    group.listed = mask_of(|vector| group.unsettled(vector));
                    group.listed
                }),
                &mut self.listed.edges,
            )
        };
        if before == 0 && mask.is_some_and(|mask| mask != 0) {
            let room = groups.capacity();
            groups.push(index);
            let grown = (groups.capacity() - room) * std::mem::size_of::<u64>();
            let line = if nodes {
                Line::NodeVersions
            } else {
                Line::EdgeVersions
            };
            self.account.grown(line, grown);
        }
    }

    /// Takes the adjacency entries of the reclaimed edge rows `edges` out
    /// of their nodes' rows; the edge rows still hold their ends.
    pub(super) fn unlink_edges(&mut self, edges: &[u64]) {
        let line = |outgoing: bool| {
            if outgoing {
                Line::Outgoing
            } else {
                Line::Incoming
            }
        };
        // The adjacencies the edges leave, each merged once at the end when
        // their removed edges are most of their lists.
        let mut touched: FxHashSet<(u64, bool)> = FxHashSet::default();
        // The edges each row's list loses, so a row is walked once however
        // many of its edges go.
        let mut by_row: FxHashMap<(u64, bool, usize), Vec<u64>> = FxHashMap::default();
        for edge in edges {
            let (group, row) = locate(*edge);
            // The reclaimed edge's group is in memory: the reclamation took
            // only such groups.
            let Some(Ok((src, dst, _))) = self.edge_group(group).map(|group| group.ends(row))
            else {
                continue;
            };
            for (node, _, outgoing) in self.kept_ends(src, dst) {
                let (index, row) = locate(node);
                if let Some(group) = self.nodes.get_mut(&index) {
                    let leaving = &mut group.leaving[usize::from(!outgoing)];
                    *leaving = leaving.saturating_sub(1);
                }
                by_row
                    .entry((index, outgoing, row))
                    .or_default()
                    .push(*edge);
            }
        }
        for ((index, outgoing, row), edges) in by_row {
            // An adjacency on file keeps the entries until it loads: no
            // reader sees the edges.
            if let Some(Ok(adjacency)) = self
                .nodes
                .get_mut(&index)
                .map(|group| group.adjacency_mut(outgoing))
            {
                let held = adjacency.counted_bytes();
                adjacency.remove_dead_from_row(row, &edges);
                self.account
                    .moved_line(line(outgoing), held, adjacency.counted_bytes());
                touched.insert((index, outgoing));
            }
        }
        for (index, outgoing) in touched {
            // A list a checkpoint gathered and has not published yet is
            // marked, so its image is not read as the list's.
            if let Some(group) = self.nodes.get_mut(&index)
                && group.diverged
            {
                let held = group.lines();
                group.marks.mark_adjacency(outgoing);
                self.account.moved(&held, &group.lines());
            }
            if let Some(Ok(adjacency)) = self
                .nodes
                .get_mut(&index)
                .map(|group| group.adjacency_mut(outgoing))
            {
                let held = adjacency.counted_bytes();
                adjacency.merge_if_removed_dominate();
                self.account
                    .moved_line(line(outgoing), held, adjacency.counted_bytes());
            }
        }
    }

    /// The node row groups with a listed vector, each with its index: the
    /// only ones a stamp or a chain can be in.
    #[cfg(any(feature = "text-index", feature = "vector-index"))]
    pub(super) fn listed_node_groups(&self) -> impl Iterator<Item = (u64, &NodeGroup)> + '_ {
        self.listed
            .nodes
            .iter()
            .filter_map(|index| Some((*index, self.nodes.get(index)?)))
    }
}

impl RowGroupStore {
    /// Collects what no reader at `horizon` or later can see any more, in
    /// the vectors the store lists (see the module docs): the version info
    /// of each vector whose creates and deletes are all committed at or
    /// before `horizon` collapses to one bit per row, the rows deleted by
    /// then are taken out with their values, labels, adjacency and index
    /// entries, and the undo nodes of value and label writes committed by
    /// then go, with the chains they leave empty; a row group left without
    /// rows goes whole. A vector still holding versions stays listed for
    /// the next collect. With nothing listed, it returns at once.
    ///
    /// `horizon` is the oldest epoch a reader still reads at (the engine's
    /// collect horizon: open and committing snapshots, pinned reads, the
    /// published epoch, and the start of the retention window of a database
    /// that keeps history): a reader before it may lose rows it saw, so the
    /// store's [history floor](Self::history_floor) moves to it. Returns
    /// the rows taken out.
    ///
    /// This store alone: [`gc_versions`](Self::gc_versions) collects its
    /// named graphs too.
    pub fn collect(&self, horizon: EpochId) -> usize {
        self.collect_versions(horizon).rows
    }

    /// What [`collect`](Self::collect) does, walking every vector of the
    /// store instead of the listed ones, and listing anew the vectors that
    /// still hold versions: for tests, and as a fallback should the list
    /// ever miss a vector. Returns the rows taken out.
    #[doc(hidden)]
    pub fn collect_all(&self, horizon: EpochId) -> usize {
        let mut inner = self.inner.write();
        let collected = inner.collect_all(horizon.as_u64());
        // Every vector was walked: the account is counted again with them.
        inner.recount();
        self.collected(&inner, horizon);
        self.add_waiting(&mut inner, collected.dead_rows, collected.dead_bytes);
        drop(inner);
        self.reclaim_past_limit();
        collected.rows
    }

    /// What [`collect`](Self::collect) does; returns what it took out.
    pub(super) fn collect_versions(&self, horizon: EpochId) -> Collected {
        if !self.has_listed() {
            // A row an earlier reclamation could not finish (a part on file)
            // waits with nothing listed: each collect tries it again.
            self.reclaim_past_limit();
            return Collected::default();
        }
        let mut inner = self.inner.write();
        let collected = inner.counting(Touched::none(), |inner| {
            inner.collect_listed(horizon.as_u64())
        });
        inner.settle();
        self.collected(&inner, horizon);
        self.add_waiting(&mut inner, collected.dead_rows, collected.dead_bytes);
        drop(inner);
        self.reclaim_past_limit();
        collected
    }

    /// The part of a [`collect`](Self::collect) that a read may ask for
    /// (`stale_bounds`): drops the values and label sets the listed vectors
    /// keep only for readers before `horizon`, with the property index
    /// entries only those held, and so rebuilds the stale bounds of the
    /// columns left without a kept value. The history floor moves to
    /// `horizon`.
    ///
    /// The rest stays for the next collect after a write, which comes when it
    /// would have and takes out what it would have: no row goes, and no text,
    /// so a filter changes no later search's scores.
    pub(super) fn collect_kept(&self, horizon: EpochId) {
        let mut inner = self.inner.write();
        inner.counting(Touched::none(), |inner| {
            inner.collect_kept(horizon.as_u64());
        });
        inner.settle();
        self.note_floor(horizon);
        self.stale_bounds.note_collect(horizon);
    }

    /// Loads what a collect at `horizon` needs to take out every row deleted
    /// by then, in this store and every named graph it holds: each part of a
    /// listed group holding one, and the parts a deleted node's removal from
    /// a vector index reads. A collect decides from the parts in memory and
    /// never fetches (#713), so a row it would take out waits while one is on
    /// file; `compact()`, which promises the deleted values leave, runs this
    /// first. The loads may pass the memory limit, since a compaction gives
    /// memory back. Without a part on file it is one compare per store.
    ///
    /// # Errors
    ///
    /// A load's: a failed read of the file.
    pub fn load_for_collect(&self, horizon: EpochId) -> grafeo_common::utils::error::Result<()> {
        self.read_or_fail(|inner| match inner.missing_for_collect(horizon.as_u64()) {
            Some(missing) => Err(missing.into()),
            None => Ok(()),
        })?;
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.load_for_collect(horizon)?;
            }
        }
        Ok(())
    }

    /// Notes what a collect at `horizon` left, with the lock held: whether
    /// anything is listed, and whether a reader at the horizon may still
    /// need a committed version (something is listed and the horizon is
    /// before the store's epoch, so a commit after it may have left one);
    /// the count toward the next collect after a write starts again; the
    /// floor of the history the store answers reads at moves to the
    /// horizon.
    fn collected(&self, inner: &Inner, horizon: EpochId) {
        self.note_floor(horizon);
        self.collected_at
            .fetch_max(horizon.as_u64(), Ordering::Relaxed);
        let listed = !inner.listed.is_empty();
        self.has_listed.store(listed, Ordering::Release);
        let held = listed && horizon < self.current_epoch();
        self.held_at.store(
            if held { horizon.as_u64() + 1 } else { 0 },
            Ordering::Relaxed,
        );
        self.settled.store(0, Ordering::Relaxed);
        self.stale_bounds.note_collect(horizon);
    }

    /// The collect the engine asks for after each immediate call and each
    /// commit, at its read horizon: a [`collect`](Self::collect) when one is
    /// due (see the module docs), nothing otherwise. Returns the rows taken
    /// out and the kept values and label sets dropped.
    ///
    /// This store alone: [`gc_versions_after_write`](Self::gc_versions_after_write)
    /// covers its named graphs too.
    pub fn collect_after_write(&self, horizon: EpochId) -> usize {
        if !self.collect_due(horizon) {
            return 0;
        }
        let collected = self.collect_versions(horizon);
        collected.rows + collected.values
    }

    /// Whether a collect after a write at `horizon` runs: something is
    /// listed, and [`COLLECT_BOUND`] writes and entries came since the last
    /// collect while the horizon moved past the last collect's (every
    /// version a write since made is newer than that horizon, so a collect
    /// at it again drops nothing: a retention window that holds the horizon
    /// back does not rescan the chains every few writes), or the horizon
    /// passed the one at which the last collect left committed versions. It
    /// does not ask the history floor, which a read's
    /// [`collect_kept`](Self::collect_kept) also moves. Read without the
    /// lock: a write counted meanwhile waits for the next call.
    pub(super) fn collect_due(&self, horizon: EpochId) -> bool {
        if !self.has_listed() {
            return false;
        }
        let held_at = self.held_at.load(Ordering::Relaxed);
        (self.settled.load(Ordering::Relaxed) >= COLLECT_BOUND
            && horizon.as_u64() > self.collected_at.load(Ordering::Relaxed))
            || (held_at != 0 && horizon.as_u64() >= held_at)
    }

    /// Counts `count` writes stamped at once or entries stamped by a commit
    /// toward the next collect after a write; called with the lock held.
    pub(super) fn note_settled(&self, count: usize) {
        self.settled.fetch_add(count, Ordering::Relaxed);
    }

    /// Whether the store lists a vector: a collect has work for it.
    pub(super) fn has_listed(&self) -> bool {
        self.has_listed.load(Ordering::Acquire)
    }

    /// Notes that the store lists a vector, after a write listed the first.
    pub(super) fn note_listed(&self) {
        self.has_listed.store(true, Ordering::Release);
    }

    /// The vectors the store lists, by table and first row id, ascending.
    #[cfg(test)]
    pub(crate) fn listed_vectors(&self) -> Vec<(Table, u64)> {
        let inner = self.inner.read();
        let mut listed = Vec::new();
        for (table, groups) in [
            (Table::Nodes, &inner.listed.nodes),
            (Table::Edges, &inner.listed.edges),
        ] {
            for index in groups {
                let mask = match table {
                    Table::Nodes => inner.nodes.get(index).map(|group| group.listed),
                    Table::Edges => inner.edges.get(index).map(|group| group.listed),
                };
                for vector in vectors(mask.unwrap_or(0)) {
                    listed.push((
                        table,
                        index * super::ROWS_PER_GROUP + (vector * VECTOR_ROWS) as u64,
                    ));
                }
            }
        }
        listed.sort_unstable_by_key(|(table, first)| (matches!(table, Table::Edges), *first));
        listed.dedup();
        listed
    }

    /// The vectors that hold versions (stamps or a chain), by table and
    /// first row id, ascending: found by walking every vector.
    #[cfg(test)]
    pub(crate) fn vectors_with_versions(&self) -> Vec<(Table, u64)> {
        let inner = self.inner.read();
        let mut found = Vec::new();
        for (index, group) in &inner.nodes {
            for vector in vectors(mask_of(|vector| group.unsettled(vector))) {
                found.push((
                    Table::Nodes,
                    index * super::ROWS_PER_GROUP + (vector * VECTOR_ROWS) as u64,
                ));
            }
        }
        for (index, group) in &inner.edges {
            for vector in vectors(mask_of(|vector| group.unsettled(vector))) {
                found.push((
                    Table::Edges,
                    index * super::ROWS_PER_GROUP + (vector * VECTOR_ROWS) as u64,
                ));
            }
        }
        found
    }

    /// What the store holds, written out in an order of its own (the hash
    /// maps of two stores list alike entries in different orders): per row
    /// group the versions, labels, chains, columns, the adjacency of its
    /// rows and its listed vectors, then the counts and the list. Two
    /// stores that hold the same write the same.
    #[cfg(test)]
    pub(crate) fn state(&self) -> String {
        use std::fmt::Write;

        let inner = self.inner.read();
        let mut out = String::new();
        // Every part is in memory in the stores the tests compare.
        for (index, group) in inner.node_groups() {
            let versions = group.versions().expect("in memory");
            let mut labels: Vec<_> = group.label_bitmaps().expect("in memory").collect();
            labels.sort_unstable_by_key(|(id, _)| *id);
            let (outgoing, incoming) = (
                group.adjacency(true).expect("in memory"),
                group.adjacency(false).expect("in memory"),
            );
            let adjacency: Vec<_> = versions
                .rows()
                .map(|(row, _)| {
                    let mut out: Vec<_> = outgoing.of(row).collect();
                    let mut into: Vec<_> = incoming.of(row).collect();
                    out.sort_unstable();
                    into.sort_unstable();
                    (row, out, into)
                })
                .collect();
            writeln!(
                out,
                "node group {index}: {versions:?} {labels:?} {:?} {:?} {adjacency:?} {:b}",
                group.label_updates,
                group.columns.canonical(),
                group.listed
            )
            .expect("a string takes it");
        }
        for (index, group) in inner.edge_groups() {
            let ends = group.all_ends().expect("in memory");
            writeln!(
                out,
                "edge group {index}: {:?} {:?} {:?} {:?} {:?} {:b}",
                group.versions().expect("in memory"),
                ends.src,
                ends.dst,
                ends.edge_type,
                group.columns.canonical(),
                group.listed
            )
            .expect("a string takes it");
        }
        writeln!(out, "{:?} {:?}", inner.counts, inner.listed).expect("a string takes it");
        out
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use grafeo_common::change::{ChangeMark, DataOp, Table};
    use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, PropertyKey, ReadView, Value};

    use crate::graph::apply::{Applied, GraphBackend, Writer};
    use crate::graph::conformance::{
        Image, Reader, Rng, Tx, apply_all, image, labels, next_epoch, properties,
    };
    use crate::graph::rowgroup::{ROWS_PER_GROUP, RowGroupStore, VECTOR_ROWS};
    use crate::graph::traits::GraphStore;

    use super::{COLLECT_BOUND, fail_clear_after, fail_every_clear};

    /// No vector, as `listed_vectors` lists them.
    const NOTHING: [(Table, u64); 0] = [];

    /// The first row id of the vector of row `raw`.
    fn vector_of(raw: u64) -> u64 {
        raw - raw % VECTOR_ROWS as u64
    }

    /// An immediate write of `op` at the store's next epoch.
    fn immediate(store: &RowGroupStore, op: &DataOp) -> Result<Applied, String> {
        store
            .apply(
                op,
                Writer::Immediate {
                    epoch: next_epoch(store),
                    before_images: true,
                },
            )
            .map_err(|error| error.to_string())
    }

    /// People at node rows in two vectors of row group 0 and one of row
    /// group 1, replayed: Alix, Gus and Vincent.
    fn spread_people(store: &RowGroupStore) -> [NodeId; 3] {
        let reserved = store
            .reserve_node_ids(ROWS_PER_GROUP + 3 * VECTOR_ROWS as u64)
            .unwrap();
        assert_eq!(reserved.start, 0);
        let ids = [
            NodeId::new(5),
            NodeId::new(VECTOR_ROWS as u64 + 1),
            NodeId::new(ROWS_PER_GROUP + 2 * VECTOR_ROWS as u64 + 7),
        ];
        let ops: Vec<DataOp> = ids
            .iter()
            .zip(["Alix", "Gus", "Vincent"])
            .map(|(id, name)| DataOp::CreateNode {
                id: *id,
                labels: labels(&["Person"]),
                properties: properties(&[("name", Value::from(name)), ("age", Value::Int64(30))]),
            })
            .collect();
        apply_all(
            store,
            &ops,
            Writer::Replay {
                epoch: next_epoch(store),
            },
        )
        .unwrap();
        ids
    }

    /// Alix and Gus, two rows of the first vector, named and indexed by
    /// name, then deleted at once.
    fn two_deleted(store: &RowGroupStore) -> [NodeId; 2] {
        let ids = [NodeId::new(5), NodeId::new(6)];
        store.reserve_node_ids(7).unwrap();
        let ops: Vec<DataOp> = ids
            .iter()
            .zip(["Alix", "Gus"])
            .map(|(id, name)| DataOp::CreateNode {
                id: *id,
                labels: labels(&["Person"]),
                properties: properties(&[("name", Value::from(name))]),
            })
            .collect();
        apply_all(
            store,
            &ops,
            Writer::Replay {
                epoch: next_epoch(store),
            },
        )
        .unwrap();
        store.create_property_index("name").unwrap();
        for id in ids {
            immediate(store, &DataOp::DeleteNode { id }).unwrap();
        }
        ids
    }

    /// The values of `ids` the store still holds, and the ids its name
    /// index still finds. A group left without rows is gone, with its
    /// values.
    fn left(store: &RowGroupStore, ids: [NodeId; 2]) -> (Vec<Value>, Vec<NodeId>) {
        let inner = store.inner.read();
        let key = inner.keys.get_id("name").unwrap();
        let values = inner.nodes.get(&0).map_or_else(Vec::new, |group| {
            ids.iter()
                .filter_map(|id| {
                    let row = usize::try_from(id.as_u64()).unwrap();
                    group.columns.get(key, row).unwrap()
                })
                .collect()
        });
        drop(inner);
        let indexed = ["Alix", "Gus"]
            .iter()
            .flat_map(|name| {
                store
                    .property_index_entries("name", &Value::from(*name))
                    .unwrap()
                    .unwrap_or_default()
            })
            .collect();
        (values, indexed)
    }

    /// A reclamation whose every clear fails ends: a slice that took no row
    /// out stops it, and the rows wait for the next one.
    #[test]
    fn a_reclamation_whose_every_clear_fails_ends() {
        use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

        let store = RowGroupStore::new();
        store.set_reclaim_limit(usize::MAX);
        // More rows than a slice takes.
        let ids: Vec<NodeId> = (0..4_097).map(NodeId::new).collect();
        store.reserve_node_ids(4_097).unwrap();
        let ops: Vec<DataOp> = ids
            .iter()
            .map(|&id| DataOp::CreateNode {
                id,
                labels: labels(&["Person"]),
                properties: properties(&[("name", Value::from("Dinesh"))]),
            })
            .collect();
        apply_all(
            &store,
            &ops,
            Writer::Replay {
                epoch: next_epoch(&store),
            },
        )
        .unwrap();
        let mut tx = Tx::begin(&store, 10);
        for &id in &ids {
            tx.delete_node(id).unwrap();
        }
        let deleted = tx.commit().unwrap();
        store.collect(deleted);
        assert_eq!(store.waiting_rows(), (4_097, 0));

        fail_every_clear(true);
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        fail_every_clear(false);
        assert_eq!(store.waiting_rows(), (4_097, 0), "no clear took a row out");
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_eq!(store.waiting_rows(), (0, 0));
    }

    /// A collect takes both deleted rows out of the versions and leaves them
    /// waiting; a reclamation whose clear of the second fails keeps that row
    /// waiting with its values, and the next takes it out (its entry again,
    /// which changes nothing). No index finds either. For the listed collect
    /// and the whole one.
    #[test]
    fn a_failed_clear_keeps_the_row_waiting_for_the_next_reclamation() {
        use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

        for whole in [false, true] {
            let store = RowGroupStore::new();
            store.set_reclaim_limit(usize::MAX);
            let ids = two_deleted(&store);
            if whole {
                store.collect_all(store.current_epoch());
            } else {
                store.collect(store.current_epoch());
            }
            assert_eq!(store.listed_vectors(), NOTHING, "whole {whole}: collapsed");
            assert_eq!(store.waiting_rows(), (2, 0), "whole {whole}");

            fail_clear_after(1);
            store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
            assert_eq!(store.waiting_rows(), (1, 0), "whole {whole}: Gus waits");
            assert_eq!(
                left(&store, ids),
                (vec![Value::from("Gus")], Vec::new()),
                "whole {whole}: Gus's clear failed, his entry went"
            );

            store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
            assert_eq!(store.waiting_rows(), (0, 0), "whole {whole}");
            assert_eq!(
                left(&store, ids),
                (Vec::new(), Vec::new()),
                "whole {whole}: both cleared, indexed nowhere"
            );
        }
    }

    /// A row deleted in a group with a part on file waits, listed and
    /// stamped, with its values and index entries: a collect decides from the
    /// parts in memory (#713). Once the part is back, the next collect takes
    /// the rows out. No public path reaches this state (a delete loads every
    /// part of its group, and `evict_clean` keeps a listed group whole), so
    /// the test puts the label part on file itself. For the listed collect
    /// and the whole one.
    #[test]
    fn a_deleted_row_waits_listed_while_a_part_of_its_group_is_on_file() {
        use grafeo_common::storage::section::{ChunkMeta, ChunkPlace};

        use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};

        let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
            meta: ChunkMeta::meta(),
            place: ChunkPlace {
                offset: 4096,
                length: 8,
                crc: 1,
            },
        }];
        for whole in [false, true] {
            let store = RowGroupStore::new();
            let ids = two_deleted(&store);
            let collect = |store: &RowGroupStore| {
                if whole {
                    store.collect_all(store.current_epoch())
                } else {
                    store.collect(store.current_epoch())
                }
            };
            let (label, bits) = {
                let mut inner = store.inner.write();
                let group = inner.nodes.get_mut(&0).unwrap();
                let (&label, part) = group.labels.iter_mut().next().unwrap();
                part.set_refs(refs.clone());
                (label, part.evict().unwrap())
            };
            assert_eq!(collect(&store), 0, "whole {whole}: no row goes");
            assert_eq!(
                store.listed_vectors(),
                [(Table::Nodes, 0)],
                "whole {whole}: the vector stays listed"
            );
            assert!(
                store.inner.read().nodes[&0]
                    .versions()
                    .unwrap()
                    .is_stamped(0),
                "whole {whole}: the vector stays stamped"
            );
            assert_eq!(
                left(&store, ids),
                (vec![Value::from("Alix"), Value::from("Gus")], ids.to_vec()),
                "whole {whole}: nothing cleared or unindexed"
            );

            let installed = store
                .inner
                .write()
                .nodes
                .get_mut(&0)
                .unwrap()
                .labels
                .get_mut(&label)
                .unwrap()
                .install(&refs, bits);
            assert_eq!(installed, Installed::Done);
            assert_eq!(
                collect(&store),
                2,
                "whole {whole}: the rows go once it is back"
            );
            assert_eq!(store.listed_vectors(), NOTHING, "whole {whole}");
            assert_eq!(left(&store, ids), (Vec::new(), Vec::new()), "whole {whole}");
        }
    }

    /// The third vector of row group 0, where [`spread_people`] puts no one.
    const THIRD: u64 = 2 * VECTOR_ROWS as u64;

    /// A transaction that creates Mia in the third vector, with an edge from
    /// Alix to her in the third vector of the edges, each with a value.
    fn mia_joins(store: &RowGroupStore, alix: NodeId) -> Tx<'_, RowGroupStore> {
        let mia = NodeId::new(THIRD + 3);
        store.reserve_edge_ids(THIRD + 4).unwrap();
        let mut tx = Tx::begin(store, 10);
        tx.change(DataOp::CreateNode {
            id: mia,
            labels: labels(&["Person"]),
            properties: properties(&[("age", Value::Int64(31))]),
        })
        .unwrap();
        tx.change(DataOp::CreateEdge {
            id: EdgeId::new(THIRD + 3),
            src: alix,
            dst: mia,
            edge_type: ArcStr::from("KNOWS"),
            properties: properties(&[("since", Value::Int64(2_024))]),
        })
        .unwrap();
        tx
    }

    /// The bytes of pages the third vector of row group 0 of `table` still
    /// holds, which the call frees: 0 once the store gave them back.
    fn third_pages(store: &RowGroupStore, table: Table) -> usize {
        let third = 1 << 2;
        let mut inner = store.inner.write();
        match table {
            Table::Nodes => {
                let group = inner.nodes.get_mut(&0).unwrap();
                group.columns.free_pages(third)
                    + group.adjacency_mut(true).unwrap().free_pages(third)
                    + group.adjacency_mut(false).unwrap().free_pages(third)
            }
            Table::Edges => {
                let group = inner.edges.get_mut(&0).unwrap();
                let before = group.ends_bytes();
                group.ends_mut().unwrap().free_pages(third);
                group.columns.free_pages(third) + before - group.ends_bytes()
            }
        }
    }

    /// What the store counts it holds is what a walk of its parts finds.
    fn account_is_the_walk(store: &RowGroupStore) {
        assert_eq!(
            format!("{:?}", store.counted_breakdown()),
            format!("{:?}", store.memory_breakdown())
        );
    }

    /// An edge between Alix and Gus, in the first vector of the edges, so a
    /// rollback of another leaves their row group.
    fn alix_knows_gus(store: &RowGroupStore, people: [NodeId; 3]) {
        store.reserve_edge_ids(1).unwrap();
        immediate(
            store,
            &DataOp::CreateEdge {
                id: EdgeId::new(0),
                src: people[0],
                dst: people[1],
                edge_type: ArcStr::from("KNOWS"),
                properties: properties(&[("since", Value::Int64(2_020))]),
            },
        )
        .unwrap();
    }

    /// A vector a rollback leaves without rows keeps its pages until the
    /// next collect, which gives them back: it trims what it emptied.
    #[test]
    fn a_collect_gives_back_the_pages_of_a_vector_a_rollback_emptied() {
        for table in [Table::Nodes, Table::Edges] {
            for collected in [false, true] {
                let store = RowGroupStore::new();
                let people = spread_people(&store);
                alix_knows_gus(&store, people);
                mia_joins(&store, people[0]).roll_back().unwrap();
                if collected {
                    store.collect(store.current_epoch());
                    account_is_the_walk(&store);
                }
                assert_eq!(
                    third_pages(&store, table) == 0,
                    collected,
                    "{table:?}, collected {collected}"
                );
            }
        }
    }

    /// A vector whose rows are all deleted keeps its pages while they wait,
    /// and its reclamation gives them back.
    #[test]
    fn a_reclamation_gives_back_the_pages_of_a_vector_deletes_emptied() {
        use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause};

        for table in [Table::Nodes, Table::Edges] {
            for reclaimed in [false, true] {
                let store = RowGroupStore::new();
                store.set_reclaim_limit(usize::MAX);
                let people = spread_people(&store);
                alix_knows_gus(&store, people);
                mia_joins(&store, people[0]).commit().unwrap();
                let mut tx = Tx::begin(&store, 11);
                tx.delete_edge(EdgeId::new(THIRD + 3)).unwrap();
                tx.delete_node(NodeId::new(THIRD + 3)).unwrap();
                tx.commit().unwrap();
                store.collect(store.current_epoch());
                assert_eq!(store.waiting_rows(), (1, 1));
                if reclaimed {
                    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
                    account_is_the_walk(&store);
                }
                assert_eq!(
                    third_pages(&store, table) == 0,
                    reclaimed,
                    "{table:?}, reclaimed {reclaimed}"
                );
            }
        }
    }

    /// A collect that empties a vector of a group with a part on file leaves
    /// its pages and notes it; the first collect of the group once the part
    /// is back gives them back, though it empties nothing itself. No public
    /// path reaches this state, so the test puts the part on file itself.
    #[test]
    fn pages_a_part_on_file_kept_go_at_a_later_collect() {
        use grafeo_common::storage::section::{ChunkMeta, ChunkPlace};

        use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};

        let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
            meta: ChunkMeta::meta(),
            place: ChunkPlace {
                offset: 4096,
                length: 8,
                crc: 1,
            },
        }];
        for table in [Table::Nodes, Table::Edges] {
            for again in [false, true] {
                let store = RowGroupStore::new();
                let people = spread_people(&store);
                alix_knows_gus(&store, people);
                store.collect(store.current_epoch());
                mia_joins(&store, people[0]).roll_back().unwrap();

                // The part a trim needs, taken out and put back.
                let mut inner = store.inner.write();
                let (adjacency, ends) = match table {
                    Table::Nodes => {
                        let part = &mut inner.nodes.get_mut(&0).unwrap().outgoing;
                        part.set_refs(refs.clone());
                        (part.evict(), None)
                    }
                    Table::Edges => {
                        let part = &mut inner.edges.get_mut(&0).unwrap().ends;
                        part.set_refs(refs.clone());
                        (None, part.evict())
                    }
                };
                assert!(adjacency.is_some() || ends.is_some());
                drop(inner);
                store.collect(store.current_epoch());
                let mut inner = store.inner.write();
                if let Some(adjacency) = adjacency {
                    let part = &mut inner.nodes.get_mut(&0).unwrap().outgoing;
                    assert_eq!(part.install(&refs, adjacency), Installed::Done);
                }
                if let Some(ends) = ends {
                    let part = &mut inner.edges.get_mut(&0).unwrap().ends;
                    assert_eq!(part.install(&refs, ends), Installed::Done);
                }
                drop(inner);

                // A write of another vector of the group lists it again.
                if again {
                    let op = match table {
                        Table::Nodes => DataOp::SetNodeProperty {
                            id: people[0],
                            key: PropertyKey::new("age"),
                            value: Value::Int64(32),
                        },
                        Table::Edges => DataOp::SetEdgeProperty {
                            id: EdgeId::new(0),
                            key: PropertyKey::new("since"),
                            value: Value::Int64(2_021),
                        },
                    };
                    immediate(&store, &op).unwrap();
                    store.collect(store.current_epoch());
                    account_is_the_walk(&store);
                }
                assert_eq!(
                    third_pages(&store, table) == 0,
                    again,
                    "{table:?}, collected again {again}"
                );
            }
        }
    }

    /// Each kind of write lists the vector of the row it writes, once; a
    /// replayed value write keeps nothing and lists nothing; a collect
    /// leaves listed exactly the vectors that still hold versions, and a
    /// rollback's vector leaves the list at the next collect.
    #[test]
    fn the_list_holds_exactly_the_vectors_the_writes_touched() {
        let store = RowGroupStore::new();
        let [alix, gus, vincent] = spread_people(&store);
        assert_eq!(
            store.listed_vectors(),
            [
                (Table::Nodes, 0),
                (Table::Nodes, VECTOR_ROWS as u64),
                (Table::Nodes, vector_of(vincent.as_u64())),
            ],
            "replay stamps the vectors it creates rows in"
        );
        store.collect(store.current_epoch());
        assert_eq!(store.listed_vectors(), NOTHING);

        // A replayed value write keeps nothing, and lists its vector only
        // when it leaves a side of the column's bound stale.
        for (key, listed) in [("shoe", &NOTHING[..]), ("age", &[(Table::Nodes, 0)][..])] {
            let replayed = DataOp::SetNodeProperty {
                id: alix,
                key: PropertyKey::new(key),
                value: Value::Int64(31),
            };
            apply_all(
                &store,
                &[replayed],
                Writer::Replay {
                    epoch: next_epoch(&store),
                },
            )
            .unwrap();
            assert_eq!(store.listed_vectors(), listed, "{key}");
            assert_eq!(store.update_nodes(), 0, "{key}: replay keeps nothing");
        }
        store.collect(store.current_epoch());
        assert_eq!(store.listed_vectors(), NOTHING);

        // An immediate value write, twice on the same vector: listed once.
        for age in [32, 33] {
            immediate(
                &store,
                &DataOp::SetNodeProperty {
                    id: alix,
                    key: PropertyKey::new("age"),
                    value: Value::Int64(age),
                },
            )
            .unwrap();
        }
        // A transaction's label write, open.
        let mut tx = Tx::begin(&store, 10);
        tx.add_label(gus, "Traveller").unwrap();
        // An immediate edge create.
        let edge = EdgeId::new(store.reserve_edge_ids(1).unwrap().start);
        immediate(
            &store,
            &DataOp::CreateEdge {
                id: edge,
                src: alix,
                dst: vincent,
                edge_type: ArcStr::from("KNOWS"),
                properties: Vec::new(),
            },
        )
        .unwrap();
        let touched = vec![
            (Table::Nodes, 0),
            (Table::Nodes, VECTOR_ROWS as u64),
            (Table::Edges, 0),
        ];
        assert_eq!(store.listed_vectors(), touched);
        assert_eq!(store.vectors_with_versions(), touched);

        // The collect while the transaction is open keeps its vector.
        store.collect(store.current_epoch());
        assert_eq!(
            store.listed_vectors(),
            [(Table::Nodes, VECTOR_ROWS as u64)],
            "the open transaction's"
        );
        assert_eq!(store.vectors_with_versions(), store.listed_vectors());

        // A rollback leaves the vector listed until the next collect.
        tx.roll_back().unwrap();
        let mut tx = Tx::begin(&store, 11);
        tx.set_node(vincent, "age", Value::Int64(40)).unwrap();
        tx.roll_back().unwrap();
        assert_eq!(
            store.listed_vectors(),
            [
                (Table::Nodes, VECTOR_ROWS as u64),
                (Table::Nodes, vector_of(vincent.as_u64())),
            ]
        );
        assert_eq!(store.vectors_with_versions(), NOTHING, "both undone");
        assert_eq!(store.collect(store.current_epoch()), 0);
        assert_eq!(store.listed_vectors(), NOTHING);
    }

    /// Writes each of `people`'s age once more, 30, as an immediate write,
    /// and collects: the first write of a key in a row group marks it for the
    /// next checkpoint, which the memory counts once per key and group, so
    /// the memory is flat from then on.
    fn mark_ages(store: &RowGroupStore, people: &[NodeId; 3]) {
        for id in people {
            let op = DataOp::SetNodeProperty {
                id: *id,
                key: PropertyKey::new("age"),
                value: Value::Int64(30),
            };
            immediate(store, &op).unwrap();
        }
        store.collect(store.current_epoch());
    }

    /// With no reader older than each write, immediate writes of an
    /// indexed value, each collected right after, leave the store's memory
    /// and its index as they were after the first write of the key in each
    /// row group: nothing is listed, no chain is left.
    #[test]
    fn memory_returns_to_flat_after_each_write_when_no_reader_is_older() {
        let store = RowGroupStore::new();
        store.create_property_index("age").unwrap();
        let people = spread_people(&store);
        store.collect(store.current_epoch());
        mark_ages(&store, &people);
        let bytes = store.heap_bytes();
        for round in 0..1_000_i64 {
            let id = people[usize::try_from(round).unwrap() % people.len()];
            let op = DataOp::SetNodeProperty {
                id,
                key: PropertyKey::new("age"),
                value: Value::Int64(30 + round % 2),
            };
            immediate(&store, &op).unwrap();
            store.collect(store.current_epoch());
            assert_eq!(store.update_nodes(), 0, "round {round}");
        }
        // Every person holds 30 or 31 now: the index holds those two.
        assert_eq!(store.property_index_len("age"), Some(2));
        assert_eq!(store.listed_vectors(), NOTHING);
        assert_eq!(store.heap_bytes(), bytes, "the memory is flat");
    }

    /// Alix, Gus or Vincent (by `write`) turns `30 + write % 2`, as an
    /// immediate write; returns whom it wrote.
    fn age_write(store: &RowGroupStore, people: &[NodeId; 3], write: usize) -> NodeId {
        let id = people[write % people.len()];
        let op = DataOp::SetNodeProperty {
            id,
            key: PropertyKey::new("age"),
            value: Value::Int64(30 + i64::try_from(write % 2).unwrap()),
        };
        assert!(matches!(
            immediate(store, &op).unwrap(),
            Applied::Changed { .. }
        ));
        id
    }

    /// With no reader older than the writes, the collect after each write
    /// lets the first `COLLECT_BOUND - 1` writes keep what they replaced and
    /// runs at the bound: the store's memory and its index return to flat
    /// (after the first write of the key in each row group, see
    /// `mark_ages`), nothing is listed, and the count starts again.
    #[test]
    fn a_collect_after_a_write_runs_at_the_bound_and_memory_returns_to_flat() {
        let store = RowGroupStore::new();
        store.create_property_index("age").unwrap();
        let people = spread_people(&store);
        store.collect(store.current_epoch());
        mark_ages(&store, &people);
        let bytes = store.heap_bytes();
        let mut write = 0;
        for round in 0..3 {
            for count in 1..=COLLECT_BOUND {
                write += 1;
                age_write(&store, &people, write);
                let dropped = store.collect_after_write(store.current_epoch());
                let what = format!("round {round}, write {count}");
                if count < COLLECT_BOUND {
                    assert_eq!(dropped, 0, "{what}: not due");
                    assert_eq!(store.update_nodes(), count, "{what}: each kept");
                } else {
                    assert_eq!(dropped, COLLECT_BOUND, "{what}: every kept value");
                    assert_eq!(store.update_nodes(), 0, "{what}");
                    assert_eq!(store.listed_vectors(), NOTHING, "{what}");
                    assert_eq!(store.heap_bytes(), bytes, "{what}: the memory is flat");
                }
            }
        }
        // Every person holds 30 or 31 now: the index holds those two.
        assert_eq!(store.property_index_len("age"), Some(2));
    }

    /// A reader before the writes holds the collect back: the collect at
    /// the bound runs at its horizon and keeps what it reads, the writes
    /// after it skip the collect while the horizon stays, and the first
    /// write once the reader ended collects everything, far from the bound
    /// (the memory flat after the first write of the key in each row group,
    /// see `mark_ages`).
    #[test]
    fn an_older_reader_keeps_its_values_and_its_end_starts_the_next_collect() {
        let store = RowGroupStore::new();
        let people = spread_people(&store);
        store.collect(store.current_epoch());
        mark_ages(&store, &people);
        let bytes = store.heap_bytes();
        let pinned = store.current_epoch();
        let ages_at = |view: ReadView| -> Vec<Option<Value>> {
            people
                .iter()
                .map(|id| store.node_property(*id, "age", view).unwrap())
                .collect()
        };
        let seen = ages_at(ReadView::committed(pinned));
        assert_eq!(seen, vec![Some(Value::Int64(30)); 3]);
        for write in 1..=COLLECT_BOUND {
            age_write(&store, &people, write);
            assert_eq!(store.collect_after_write(pinned), 0, "write {write}");
        }
        assert_eq!(store.update_nodes(), COLLECT_BOUND, "the reader needs each");
        assert_eq!(
            ages_at(ReadView::committed(pinned)),
            seen,
            "the pinned reader"
        );
        let newest = ages_at(ReadView::committed(store.current_epoch()));
        age_write(&store, &people, COLLECT_BOUND + 1);
        assert_eq!(store.collect_after_write(pinned), 0, "still pinned");
        assert_eq!(store.update_nodes(), COLLECT_BOUND + 1);

        // The reader ends: the horizon moves to the newest write.
        age_write(&store, &people, COLLECT_BOUND + 2);
        assert_eq!(
            store.collect_after_write(store.current_epoch()),
            COLLECT_BOUND + 2,
            "the collect the reader held back"
        );
        assert_eq!(store.update_nodes(), 0);
        assert_eq!(store.listed_vectors(), NOTHING);
        assert_eq!(store.heap_bytes(), bytes, "the memory is flat");
        assert_ne!(newest, seen, "the writes changed what a new reader reads");
    }

    /// A commit counts the entries it stamped toward the next collect after
    /// a write: a small transaction's commit leaves its kept values, one of
    /// `COLLECT_BOUND` writes makes the collect after it run, also when a
    /// collect ran while it was open and kept its pending writes.
    #[test]
    fn a_commit_counts_its_entries_toward_the_next_collect() {
        let store = RowGroupStore::new();
        let [alix, gus, vincent] = spread_people(&store);
        store.collect(store.current_epoch());
        let mut tx = Tx::begin(&store, 10);
        tx.set_node(alix, "age", Value::Int64(40)).unwrap();
        let epoch = tx.commit().unwrap();
        assert_eq!(store.collect_after_write(epoch), 0, "one entry");
        assert_eq!(store.update_nodes(), 1);

        let mut tx = Tx::begin(&store, 11);
        for write in 0..COLLECT_BOUND {
            let id = [alix, gus, vincent][write % 3];
            let age = 50 + i64::try_from(write).unwrap();
            tx.set_node(id, "age", Value::Int64(age)).unwrap();
        }
        // A collect while it is open keeps its writes and counts afresh.
        store.collect(store.current_epoch());
        assert_eq!(store.update_nodes(), 3, "a node per vector it wrote");
        let epoch = tx.commit().unwrap();
        assert_eq!(
            store.collect_after_write(epoch),
            3,
            "the values its writes kept"
        );
        assert_eq!(store.update_nodes(), 0);
        assert_eq!(store.listed_vectors(), NOTHING);
    }

    /// One writer of the lockstep test: the same transaction on both
    /// stores, holding the rows of one partition (ids modulo 3), as the
    /// claims let one writer at a time write a row.
    struct Open<'s> {
        a: Tx<'s, RowGroupStore>,
        b: Tx<'s, RowGroupStore>,
        part: u64,
        marks: Vec<(ChangeMark, ChangeMark)>,
    }

    /// The partition of row `raw`.
    fn part(raw: u64) -> u64 {
        raw % 3
    }

    /// A fresh id, reserved alike on both stores; now and then after a
    /// jump, so the rows spread over vectors and row groups.
    fn fresh(a: &RowGroupStore, b: &RowGroupStore, rng: &mut Rng, nodes: bool) -> u64 {
        let jump = match rng.below(12) {
            0 => VECTOR_ROWS as u64,
            1 if rng.below(8) == 0 => ROWS_PER_GROUP,
            _ => 1,
        };
        let reserve = |store: &RowGroupStore| {
            let ids = if nodes {
                store.reserve_node_ids(jump)
            } else {
                store.reserve_edge_ids(jump)
            };
            ids.unwrap().end - 1
        };
        let id = reserve(a);
        assert_eq!(reserve(b), id, "both stores give the same ids");
        id
    }

    /// A random write of the rows of partition `part_of` that `seen` shows,
    /// or of fresh rows; `None` when there is nothing to write.
    fn random_op(
        a: &RowGroupStore,
        b: &RowGroupStore,
        rng: &mut Rng,
        seen: &Image,
        part_of: u64,
    ) -> Option<DataOp> {
        let nodes: Vec<u64> = seen
            .nodes
            .keys()
            .copied()
            .filter(|raw| part(*raw) == part_of)
            .collect();
        let edges: Vec<u64> = seen
            .edges
            .keys()
            .copied()
            .filter(|raw| part(*raw) == part_of)
            .collect();
        let node = rng.pick(&nodes).copied().map(NodeId::new);
        let edge = rng.pick(&edges).copied().map(EdgeId::new);
        Some(match rng.below(9) {
            0 => {
                let mut names = vec!["Person"];
                if rng.below(2) == 0 {
                    names.push("Employee");
                }
                DataOp::CreateNode {
                    id: NodeId::new(fresh(a, b, rng, true)),
                    labels: labels(&names),
                    properties: properties(&[("age", Value::Int64(rng.int(88)))]),
                }
            }
            1 => {
                let src = node?;
                let dst = NodeId::new(*rng.pick(&nodes)?);
                DataOp::CreateEdge {
                    id: EdgeId::new(fresh(a, b, rng, false)),
                    src,
                    dst,
                    edge_type: ArcStr::from("KNOWS"),
                    properties: properties(&[("since", Value::Int64(1988 + rng.int(40)))]),
                }
            }
            2 | 3 => DataOp::SetNodeProperty {
                id: node?,
                key: PropertyKey::new("age"),
                value: Value::Int64(rng.int(88)),
            },
            4 => DataOp::RemoveNodeProperty {
                id: node?,
                key: PropertyKey::new("age"),
            },
            5 => {
                let id = node?;
                let has = seen.nodes[&id.as_u64()]
                    .0
                    .iter()
                    .any(|label| label == "Traveller");
                let label = ArcStr::from("Traveller");
                if has {
                    DataOp::RemoveNodeLabel { id, label }
                } else {
                    DataOp::AddNodeLabel { id, label }
                }
            }
            6 => DataOp::SetEdgeProperty {
                id: edge?,
                key: PropertyKey::new("since"),
                value: Value::Int64(1988 + rng.int(40)),
            },
            7 => DataOp::DeleteEdge { id: edge? },
            _ => DataOp::DeleteNode { id: node? },
        })
    }

    /// The vectors `store` lists, as a set.
    fn listed(store: &RowGroupStore) -> BTreeSet<(bool, u64)> {
        store
            .listed_vectors()
            .into_iter()
            .map(|(table, first)| (table == Table::Edges, first))
            .collect()
    }

    /// The vectors that hold versions in `store`, as a set.
    fn with_versions(store: &RowGroupStore) -> BTreeSet<(bool, u64)> {
        store
            .vectors_with_versions()
            .into_iter()
            .map(|(table, first)| (table == Table::Edges, first))
            .collect()
    }

    /// Two stores see the same random writes: creates, deletes, value and
    /// label writes of nodes and edges by up to three open transactions at
    /// once (with savepoints, rollbacks to them, commits and rollbacks) and
    /// immediate writes, rows spread over vectors and row groups, an index
    /// on `age` in half the seeds. At the same random horizons no reader is
    /// older than, one store collects the vectors it lists, the other walks
    /// every vector. They take out the same, hold the same state (rows,
    /// versions, chains, index entries, list) and read alike at every view;
    /// the list always holds every vector with versions, and right after a
    /// collect those alone. In the end both are flat.
    #[test]
    fn a_collect_of_the_listed_vectors_equals_a_collect_of_every_vector() {
        for seed in 1..=30 {
            let (a, b) = (RowGroupStore::new(), RowGroupStore::new());
            if seed % 2 == 0 {
                a.create_property_index("age").unwrap();
                b.create_property_index("age").unwrap();
            }
            let people = spread_people(&a);
            assert_eq!(spread_people(&b), people);
            let mut rng = Rng::new(seed);
            let mut open: Vec<Open<'_>> = Vec::new();
            let mut next_transaction = 10;
            let mut floor = a.current_epoch().as_u64();
            for step in 0..500 {
                let what = format!("seed {seed}, step {step}");
                let held: BTreeSet<u64> = open.iter().map(|open| open.part).collect();
                match rng.below(20) {
                    0 | 1 if open.len() < 3 => {
                        let Some(part) = (0..3).find(|part| !held.contains(part)) else {
                            continue;
                        };
                        next_transaction += 1;
                        open.push(Open {
                            a: Tx::begin(&a, next_transaction),
                            b: Tx::begin(&b, next_transaction),
                            part,
                            marks: Vec::new(),
                        });
                    }
                    2..=8 if !open.is_empty() => {
                        let index = rng.below(open.len());
                        let seen = open[index].a.view();
                        let Some(op) = random_op(&a, &b, &mut rng, &seen, open[index].part) else {
                            continue;
                        };
                        let applied_a = open[index].a.apply(op.clone()).map_err(|e| e.to_string());
                        let applied_b = open[index].b.apply(op).map_err(|e| e.to_string());
                        assert_eq!(applied_a, applied_b, "{what}");
                    }
                    9 if !open.is_empty() => {
                        let index = rng.below(open.len());
                        let marks = (open[index].a.mark(), open[index].b.mark());
                        open[index].marks.push(marks);
                    }
                    10 if !open.is_empty() => {
                        let index = rng.below(open.len());
                        if let Some((mark_a, mark_b)) = open[index].marks.pop() {
                            open[index].a.roll_back_to(mark_a).unwrap();
                            open[index].b.roll_back_to(mark_b).unwrap();
                        }
                    }
                    11 | 12 if !open.is_empty() => {
                        let ended = open.swap_remove(rng.below(open.len()));
                        if rng.below(3) == 0 {
                            ended.a.roll_back().unwrap();
                            ended.b.roll_back().unwrap();
                        } else {
                            assert_eq!(ended.a.commit(), ended.b.commit(), "{what}");
                        }
                    }
                    13..=15 => {
                        let free: Vec<u64> = (0..3).filter(|part| !held.contains(part)).collect();
                        let Some(part) = rng.pick(&free).copied() else {
                            continue;
                        };
                        let seen = image(&a, Reader::At(a.current_epoch()));
                        let Some(op) = random_op(&a, &b, &mut rng, &seen, part) else {
                            continue;
                        };
                        assert_eq!(immediate(&a, &op), immediate(&b, &op), "{what}");
                    }
                    16 | 17 => {
                        let now = a.current_epoch().as_u64();
                        let top = open
                            .iter()
                            .map(|open| open.a.snapshot.as_u64())
                            .min()
                            .unwrap_or(now)
                            .max(floor);
                        let horizon =
                            floor + rng.below(usize::try_from(top - floor).unwrap() + 1) as u64;
                        let horizon = EpochId::new(horizon);
                        assert_eq!(a.collect(horizon), b.collect_all(horizon), "{what}");
                        floor = horizon.as_u64();
                        assert_eq!(a.state(), b.state(), "{what}: the state after the collect");
                        assert_eq!(listed(&a), with_versions(&a), "{what}: exactly listed");
                        assert_eq!(
                            a.property_index_len("age"),
                            b.property_index_len("age"),
                            "{what}: the index"
                        );
                        for age in 0..88 {
                            let age = Value::Int64(age);
                            assert_eq!(
                                a.property_index_entries("age", &age).unwrap(),
                                b.property_index_entries("age", &age).unwrap(),
                                "{what}: the index entries of {age:?}"
                            );
                        }
                    }
                    _ => {
                        let now = a.current_epoch().as_u64();
                        let reader = if !open.is_empty() && rng.below(2) == 0 {
                            let open = &open[rng.below(open.len())];
                            Reader::Transaction(open.a.id, open.a.snapshot)
                        } else {
                            let epoch =
                                floor + rng.below(usize::try_from(now - floor).unwrap() + 1) as u64;
                            Reader::At(EpochId::new(epoch))
                        };
                        let seen = image(&a, reader);
                        assert!(seen.problems.is_empty(), "{what}: {:?}", seen.problems);
                        assert_eq!(seen, image(&b, reader), "{what}: the reads");
                    }
                }
                assert!(
                    listed(&a).is_superset(&with_versions(&a)),
                    "{what}: a vector with versions is not listed"
                );
                assert_eq!(
                    a.unlisted_stale_bounds(),
                    NOTHING,
                    "{what}: a stale bound no collect finds"
                );
            }
            for ended in open.drain(..) {
                assert_eq!(ended.a.commit(), ended.b.commit(), "seed {seed}");
            }
            let now = a.current_epoch();
            assert_eq!(a.collect(now), b.collect_all(now), "seed {seed}");
            assert_eq!(a.state(), b.state(), "seed {seed}: in the end");
            assert_eq!(
                listed(&a),
                BTreeSet::new(),
                "seed {seed}: nothing is listed"
            );
            assert_eq!(
                (a.update_nodes(), a.stamped_vectors()),
                (0, 0),
                "seed {seed}"
            );
        }
    }

    /// A collect that leaves deleted rows waiting reads as one that
    /// reclaims them at once (#660). Two stores see the same random
    /// immediate writes (rows spread over vectors and row groups, an index
    /// on `age` and one on `age` among `Person` nodes in half the seeds);
    /// one keeps every deleted row waiting and reclaims now and then, all
    /// of it or a few bytes' worth, the other reclaims at every collect.
    /// A collect's horizon is random, below now and never below the last
    /// one, and an open transaction (begun and rolled back at random, in
    /// both) holds it at its snapshot. After each collect a reader at every
    /// epoch from its horizon to now reads alike in both and every lookup
    /// finds alike; after each collect and each reclamation the open
    /// transaction reads alike in both. Once the first reclaims what waits,
    /// nothing waits, both read alike and each one's account equals its walk. Their
    /// pages may differ: a vector the second emptied gave its page back,
    /// where the first kept it for its waiting rows.
    #[test]
    fn a_collect_that_leaves_rows_waiting_reads_as_one_that_reclaims_at_once() {
        use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause, Reclaimable};

        for seed in 1..=30 {
            let (a, b) = (RowGroupStore::new(), RowGroupStore::new());
            a.set_reclaim_limit(usize::MAX);
            if seed % 2 == 0 {
                for store in [&a, &b] {
                    store.create_property_index("age").unwrap();
                    store.create_label_index("Person", "age").unwrap();
                }
            }
            let people = spread_people(&a);
            assert_eq!(spread_people(&b), people);
            let mut rng = Rng::new(seed);
            // The last horizon, and the transaction open in both stores.
            let mut floor = 0;
            let mut open: Option<(Tx<RowGroupStore>, Tx<RowGroupStore>)> = None;
            let same_view = |open: &Option<(Tx<RowGroupStore>, Tx<RowGroupStore>)>, what: &str| {
                if let Some((in_a, in_b)) = open {
                    assert_eq!(
                        image(&a, Reader::Transaction(in_a.id, in_a.snapshot)),
                        image(&b, Reader::Transaction(in_b.id, in_b.snapshot)),
                        "{what}: the open transaction"
                    );
                }
            };
            for step in 0_u64..400 {
                let what = format!("seed {seed}, step {step}");
                match rng.below(11) {
                    0..=5 => {
                        let seen = image(&a, Reader::At(a.current_epoch()));
                        let part = rng.below(3) as u64;
                        let Some(op) = random_op(&a, &b, &mut rng, &seen, part) else {
                            continue;
                        };
                        assert_eq!(immediate(&a, &op), immediate(&b, &op), "{what}");
                    }
                    6 | 7 => {
                        let now = a.current_epoch();
                        let high = open
                            .as_ref()
                            .map_or(now, |(in_a, _)| in_a.snapshot)
                            .as_u64();
                        let horizon = high.saturating_sub(rng.below(8) as u64).max(floor);
                        floor = horizon;
                        let horizon = EpochId::new(horizon);
                        assert_eq!(a.collect(horizon), b.collect(horizon), "{what}");
                        for epoch in horizon.as_u64()..=now.as_u64() {
                            let at = Reader::At(EpochId::new(epoch));
                            let seen = image(&a, at);
                            assert!(seen.problems.is_empty(), "{what}: {:?}", seen.problems);
                            assert_eq!(seen, image(&b, at), "{what}: the reads at {epoch}");
                        }
                        same_view(&open, &what);
                        let view = ReadView::committed(now);
                        for age in 0..88 {
                            let age = Value::Int64(age);
                            assert_eq!(
                                a.find_nodes_by_property("age", &age, view).unwrap(),
                                b.find_nodes_by_property("age", &age, view).unwrap(),
                                "{what}: the lookup of {age:?}"
                            );
                            let conditions = [("age", age.clone())];
                            assert_eq!(
                                a.find_indexed_by_properties(&["Person"], &conditions, view)
                                    .unwrap(),
                                b.find_indexed_by_properties(&["Person"], &conditions, view)
                                    .unwrap(),
                                "{what}: the lookup of {age:?} among Person nodes"
                            );
                        }
                    }
                    8 => {
                        let bytes = 1 + rng.below(4_096);
                        a.reclaim(ReclaimBudget::Bytes(bytes), ReclaimCause::Pressure);
                        same_view(&open, &what);
                    }
                    9 => {
                        a.reclaim(ReclaimBudget::All, ReclaimCause::Task);
                        assert_eq!(a.reclaimable(), Reclaimable::default(), "{what}");
                        same_view(&open, &what);
                    }
                    _ => match open.take() {
                        Some((in_a, in_b)) => {
                            in_a.roll_back().expect("a read-only rollback");
                            in_b.roll_back().expect("a read-only rollback");
                        }
                        None => {
                            let id = 1_000 + step;
                            let (in_a, in_b) = (Tx::begin(&a, id), Tx::begin(&b, id));
                            assert_eq!(in_a.snapshot, in_b.snapshot, "{what}");
                            open = Some((in_a, in_b));
                        }
                    },
                }
            }
            if let Some((in_a, in_b)) = open.take() {
                in_a.roll_back().expect("a read-only rollback");
                in_b.roll_back().expect("a read-only rollback");
            }
            let now = a.current_epoch();
            assert_eq!(a.collect(now), b.collect(now), "seed {seed}");
            a.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
            assert_eq!(a.waiting_rows(), (0, 0), "seed {seed}");
            assert_eq!(
                image(&a, Reader::At(now)),
                image(&b, Reader::At(now)),
                "seed {seed}: the reads in the end"
            );
            for store in [&a, &b] {
                assert_eq!(
                    format!("{:?}", store.counted_breakdown()),
                    format!("{:?}", store.memory_breakdown()),
                    "seed {seed}: the account is the walk"
                );
            }
        }
    }
}
