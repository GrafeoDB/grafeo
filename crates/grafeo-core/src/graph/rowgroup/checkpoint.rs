//! What a checkpoint needs of the row-group store to write only what changed
//! (H3, #430), and to write without holding writers off.
//!
//! Every row group carries marks of what changed in it since the image its
//! store's chunks were last written to or read from (the store's baseline):
//! where rows were created or deleted, to 64 rows; the property keys and
//! labels whose values or rows changed, each with the vectors of 2,048 rows it
//! changed in; and the nodes' outgoing and incoming adjacency. A write
//! sets them as it takes effect for readers: a write stamped at once
//! (replay, an immediate write) when it is applied, a transaction's at its
//! commit, when `stamp` gives it its epoch. A rollback undoes what nothing
//! but its transaction saw, so it marks nothing.
//!
//! A checkpoint takes the marks while commits are held off, with the epoch
//! E its image is written at ([`CheckpointSnapshot::take`]): every commit
//! at or before E marked what it changed before the snapshot, every later
//! one marks the store's new marks. With commits going on again, the
//! section writer reads each graph at E, gathering a file row group's values
//! at a time under the store's read lock and encoding and writing them with
//! the lock released (the engine pins a read at E, so no collect takes a
//! version it reads), and per file row group of the LPG section:
//!
//! - writes nothing new for a group without marks: the new image points at
//!   the chunks of the image it follows ([`SectionSink::reuse_chunk`]);
//! - takes a changed group a cut at a time (the chunks of one run of rows,
//!   one per column). A cut's territory is the rows from its first to the next
//!   cut's (the first one's from the group's start, the last one's to its
//!   end), so every row lies in one, also one whose id was given out early. A
//!   territory with a row that shares its mark with a created or deleted one is
//!   cut anew, those side by side together; of any other only the chunks of the
//!   marked columns are re-encoded. Cuts written anew take in a neighbour that fits
//!   with them in one, so a group holds at most about twice the cuts its rows
//!   need;
//! - writes its adjacency, a direction at a time, when it changed;
//! - writes every chunk of a group with history, as a full checkpoint does.
//!
//! A row group checks the image's row count of it besides its marks: a group
//! without history whose count changed and which marks no row is written anew
//! whatever the marks say, and a debug build compares the rows of each cut it
//! reuses in a group with marked rows.
//!
//! A database that keeps history has the rows deleted since its history's
//! start in the image too, a deleted edge in three places: its own row group
//! and the adjacency of both its ends. Once that start moves past a delete, a
//! group written anew leaves the row out, so the three places of an edge are
//! marked together (`Inner::mark_left_history`): a collect marks the edges it
//! takes out, the snapshot those still there. A node is in one place.
//!
//! A full checkpoint is the case where every group is marked, or where the
//! store's baseline is not the image the checkpoint follows (a new file, a
//! copy, a store loaded or written elsewhere, or a checkpoint that failed),
//! or where the history to write starts before that image's: the same path,
//! with nothing to reuse. Once the image is active the engine makes it every
//! written graph's baseline
//! ([`CheckpointSnapshot::written_as`]); after a failure no graph has one
//! ([`CheckpointSnapshot::failed`]), so the next checkpoint writes every
//! chunk.
//!
//! [`SectionSink::reuse_chunk`]: grafeo_common::storage::SectionSink::reuse_chunk

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use grafeo_common::change::{BulkRange, DataOp, Table};
use grafeo_common::storage::ImageId;
use grafeo_common::types::EpochId;

use super::account::Line;
use super::residency::{Missing, PartKind};
use super::section::SavedCounts;
use super::versions::VECTOR_ROWS;
use super::{Inner, ROWS_PER_GROUP, RowGroupStore, locate};

/// The vectors of 2,048 rows that hold one of `rows`, rows of a row group, a
/// bit each.
fn vectors_of(rows: std::ops::Range<usize>) -> u32 {
    if rows.is_empty() {
        return 0;
    }
    let (first, last) = (rows.start / VECTOR_ROWS, (rows.end - 1) / VECTOR_ROWS);
    (u32::MAX << first) & (u32::MAX >> (31 - last))
}

/// The rows a bit of [`RowMarks`] stands for: few enough that a cut of large
/// values (a chunk holds 1 MiB) is written for a change near it alone.
const MARKED_ROWS: usize = 64;

/// Where in a row group rows were created or deleted, a bit per
/// [`MARKED_ROWS`] rows. On the heap from the first mark on: the row groups lie
/// by value in a map whose smallest block has room for eleven.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(super) struct RowMarks(Option<Box<[u64; MARK_WORDS]>>);

/// The bytes of the marks of a row group with any.
pub(super) const ROW_MARKS_BYTES: usize = MARK_WORDS * std::mem::size_of::<u64>();

const MARK_WORDS: usize = 16;
const _: () = assert!((MARK_WORDS * 64 * MARKED_ROWS) as u64 == ROWS_PER_GROUP);

/// A row for each bit of [`RowMarks`] that `rows` lie under.
fn one_of_each_mark(rows: std::ops::Range<usize>) -> impl Iterator<Item = usize> {
    rows.clone().step_by(MARKED_ROWS).chain(rows.last())
}

impl RowMarks {
    /// Marks row `row` of the group.
    #[inline]
    pub(super) fn mark(&mut self, row: usize) {
        let bit = row / MARKED_ROWS;
        self.0.get_or_insert_default()[bit / 64] |= 1 << (bit % 64);
    }

    /// Whether row `row` of the group shares its mark with one created or
    /// deleted, or is one.
    #[inline]
    fn holds(&self, row: usize) -> bool {
        let bit = row / MARKED_ROWS;
        self.0
            .as_ref()
            .is_some_and(|marks| marks[bit / 64] & (1 << (bit % 64)) != 0)
    }

    /// Marks the rows `rows` of the group.
    pub(super) fn mark_range(&mut self, rows: std::ops::Range<usize>) {
        for row in one_of_each_mark(rows) {
            self.mark(row);
        }
    }

    /// Marks every row of the group.
    pub(super) fn mark_all(&mut self) {
        self.0 = Some(Box::new([u64::MAX; MARK_WORDS]));
    }

    /// Whether no row was created or deleted.
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// Whether a row that shares its mark with one of `rows`, rows of the
    /// group, was created or deleted.
    pub(super) fn touches(&self, rows: std::ops::Range<usize>) -> bool {
        one_of_each_mark(rows).any(|row| self.holds(row))
    }
}

/// The columns of a row group (property keys, or labels) whose values or
/// rows changed, each with the vectors of 2,048 rows it changed in, a bit
/// each: by column id (the dictionaries give out small ids, densely), so a
/// write marks with one index; empty until the first mark.
#[derive(Debug, Default, Clone)]
pub(super) struct ColumnMarks(Vec<u32>);

impl ColumnMarks {
    /// Marks column `id` changed at row `row` of the group.
    #[inline]
    pub(super) fn mark(&mut self, id: u32, row: usize) {
        let index = id as usize;
        if index >= self.0.len() {
            self.0.resize(index + 1, 0);
        }
        self.0[index] |= 1 << (row / VECTOR_ROWS);
    }

    /// Whether no column changed.
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether column `id` changed.
    pub(super) fn contains(&self, id: u32) -> bool {
        self.0.get(id as usize).is_some_and(|vectors| *vectors != 0)
    }

    /// The heap bytes of its marks.
    pub(super) fn heap_bytes(&self) -> usize {
        self.0.capacity() * std::mem::size_of::<u32>()
    }

    /// The columns that changed, ascending.
    pub(super) fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.0
            .iter()
            .enumerate()
            .filter(|(_, mask)| **mask != 0)
            .map(|(id, _)| u32::try_from(id).expect("a dictionary id"))
    }

    /// Whether column `id` changed in one of `rows`, rows of the group.
    pub(super) fn touches(&self, id: u32, rows: std::ops::Range<usize>) -> bool {
        self.0
            .get(id as usize)
            .is_some_and(|mask| mask & vectors_of(rows) != 0)
    }
}

/// Which adjacency of a row group's nodes changed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct AdjacencyMarks {
    /// The nodes' outgoing adjacency changed.
    outgoing: bool,
    /// The nodes' incoming adjacency changed.
    incoming: bool,
}

/// What changed in a row group since its store's baseline image.
///
/// The marks of rows are only ever cleared together with those of keys and
/// labels: a change under a row's mark leaves no mark of its key or label
/// ([`mark_key`](Self::mark_key)), so a reader takes any mark of rows as a
/// change of every column around them.
#[derive(Debug, Default, Clone)]
pub(super) struct Marks {
    /// The rows created or deleted: every column changes around them.
    pub(super) rows: RowMarks,
    /// The nodes' adjacency that changed.
    adjacency: AdjacencyMarks,
    /// The property keys whose values changed, by key id.
    pub(super) keys: ColumnMarks,
    /// The labels whose rows changed, by label id (node groups only).
    pub(super) labels: ColumnMarks,
    /// A collect settled a vector of the group, took rows out of it or
    /// dropped what its chains kept, since the baseline (node groups only):
    /// the index sections write its pieces again, so no collected node stays
    /// in one. The LPG section's state at its epoch is the same, so it
    /// ignores this (see [`lpg_unchanged`](Self::lpg_unchanged)).
    pub(super) settled: bool,
}

impl Marks {
    /// Marks the value of key `key` changed at row `row` of the group, unless
    /// the row's own mark is set: the cut around it is then written with all
    /// its columns, and a key's mark, which stands for 2,048 rows, would have
    /// the column written in the cuts beside it too.
    #[inline]
    pub(super) fn mark_key(&mut self, key: u32, row: usize) {
        if !self.rows.holds(row) {
            self.keys.mark(key, row);
        }
    }

    /// Marks label `label` changed at row `row` of the group, as
    /// [`mark_key`](Self::mark_key) does a key.
    #[inline]
    pub(super) fn mark_label(&mut self, label: u32, row: usize) {
        if !self.rows.holds(row) {
            self.labels.mark(label, row);
        }
    }

    /// Marks the nodes' outgoing (`outgoing`) or incoming adjacency changed.
    pub(super) fn mark_adjacency(&mut self, outgoing: bool) {
        if outgoing {
            self.adjacency.outgoing = true;
        } else {
            self.adjacency.incoming = true;
        }
    }

    /// Whether the nodes' outgoing (`outgoing`) or incoming adjacency
    /// changed.
    pub(super) fn adjacency_changed(&self, outgoing: bool) -> bool {
        if outgoing {
            self.adjacency.outgoing
        } else {
            self.adjacency.incoming
        }
    }

    /// The heap bytes of its marks of keys and labels.
    pub(super) fn heap_bytes(&self) -> usize {
        self.keys.heap_bytes() + self.labels.heap_bytes()
    }

    /// Whether nothing changed, for the LPG section or the index sections.
    pub(super) fn is_empty(&self) -> bool {
        self.lpg_unchanged() && !self.settled
    }

    /// Whether nothing the LPG section writes changed: a collect that
    /// settled the group leaves its state at every later epoch as it was.
    pub(super) fn lpg_unchanged(&self) -> bool {
        self.rows.is_empty()
            && self.adjacency == AdjacencyMarks::default()
            && self.keys.is_empty()
            && self.labels.is_empty()
    }
}

/// What a checkpoint took of one graph while commits were held: the marks
/// of its row groups, the image they are relative to, and the next ids and
/// dictionary sizes at the checkpoint's epoch.
#[derive(Debug, Default)]
pub(super) struct GraphMarks {
    /// The image the graph's chunks were last written to or read from.
    pub(super) baseline: Option<ImageId>,
    /// The marks of the node row groups with some, by row group.
    pub(super) nodes: BTreeMap<u64, Marks>,
    /// The marks of the edge row groups with some.
    pub(super) edges: BTreeMap<u64, Marks>,
    pub(super) next_node_id: u64,
    pub(super) next_edge_id: u64,
    /// The next ids of the label, edge type and property key dictionaries.
    pub(super) next_names: [u32; 3],
    /// What a reader at the checkpoint's epoch counts.
    pub(super) counts: SavedCounts,
    /// The graph's vector indexes, each with the row groups its writes
    /// touched since the checkpoint before (none for a copy).
    #[cfg(feature = "vector-index")]
    pub(super) vectors: Vec<super::index::TakenVectorIndex>,
    /// Every row group the baseline holds history of is written anew (see
    /// [`CheckpointSnapshot::with_history_anew`]).
    pub(super) history_anew: bool,
}

/// A graph of a [`CheckpointSnapshot`].
#[derive(Debug)]
pub(super) struct SnapshotGraph {
    pub(super) id: u32,
    pub(super) name: String,
    pub(super) store: Arc<RowGroupStore>,
    pub(super) marks: GraphMarks,
}

/// What a checkpoint takes of a root and its named graphs while it holds
/// commits off, to write the LPG section at its epoch afterwards, with
/// commits going on (see the module docs): the graphs it writes, each with
/// the marks of what changed since its baseline image and the next ids at
/// the epoch.
///
/// The marks it took are the only record of what changed since each
/// graph's baseline: a snapshot dropped before
/// [`written_as`](Self::written_as), after an error or a panic, does what
/// [`failed`](Self::failed) does, so the next checkpoint writes every chunk.
#[derive(Debug)]
pub struct CheckpointSnapshot {
    pub(super) epoch: EpochId,
    pub(super) history_from: Option<EpochId>,
    pub(super) next_graph_id: u32,
    /// The graphs, ids ascending: the default graph first.
    pub(super) graphs: Vec<SnapshotGraph>,
    /// Whether the image holding it is written and active.
    written: AtomicBool,
    /// Whether it took the graphs' marks ([`take`](Self::take)), which a
    /// failure then gives up, or only reads the graphs for a copy into
    /// another file ([`take_copy`](Self::take_copy)), which leaves them.
    took_marks: bool,
}

impl CheckpointSnapshot {
    /// Takes the snapshot of `root` and its named graphs at `epoch`, with
    /// the history from `history_from` (an epoch before `epoch`) for a
    /// database that keeps history: each graph's marks, which its store
    /// starts over, and the next ids and dictionary sizes now.
    ///
    /// The caller holds commits off (no commit is between its epoch and its
    /// completion, none at or before `epoch` is still to be stamped) and,
    /// until the section is written, a read pinned at `history_from` or, without
    /// history, at `epoch`: the section reads the graphs at `epoch`.
    #[must_use]
    pub fn take(root: &Arc<RowGroupStore>, epoch: EpochId, history_from: Option<EpochId>) -> Self {
        Self::take_with(
            root,
            epoch,
            history_from,
            RowGroupStore::take_checkpoint_marks,
            true,
        )
    }

    /// Takes the snapshot of `root` and its named graphs at `epoch` for a
    /// copy into another file (a full backup, a save): as
    /// [`take`](Self::take), with the next ids and dictionary sizes now, but
    /// with no marks and no baseline, so the copy writes every chunk, and it
    /// leaves the graphs' marks and baselines to the database's own next
    /// checkpoint, whatever becomes of the copy.
    #[must_use]
    pub fn take_copy(
        root: &Arc<RowGroupStore>,
        epoch: EpochId,
        history_from: Option<EpochId>,
    ) -> Self {
        Self::take_with(root, epoch, history_from, RowGroupStore::copy_marks, false)
    }

    /// The same snapshot, whose checkpoint writes every row group anew that
    /// the image it follows holds history of: what has left the history since
    /// such a group was written is still in it, and no mark says so. An
    /// ordinary checkpoint reuses the group, `compact()` does not.
    #[must_use]
    pub fn with_history_anew(mut self) -> Self {
        for graph in &mut self.graphs {
            graph.marks.history_anew = true;
        }
        self
    }

    fn take_with(
        root: &Arc<RowGroupStore>,
        epoch: EpochId,
        history_from: Option<EpochId>,
        marks_of: fn(&RowGroupStore, EpochId, Option<EpochId>) -> GraphMarks,
        took_marks: bool,
    ) -> Self {
        let history_from = history_from.filter(|from| *from < epoch);
        let mut named: Vec<(String, Arc<RowGroupStore>)> = root
            .graphs
            .named
            .read()
            .iter()
            .map(|(name, graph)| (name.clone(), Arc::clone(graph)))
            .collect();
        named.sort_unstable_by_key(|(_, graph)| graph.graph_id());
        let mut graphs = Vec::with_capacity(named.len() + 1);
        graphs.push(SnapshotGraph {
            id: 0,
            name: String::new(),
            store: Arc::clone(root),
            marks: marks_of(root, epoch, history_from),
        });
        for (name, store) in named {
            graphs.push(SnapshotGraph {
                id: store.graph_id(),
                name,
                marks: marks_of(&store, epoch, history_from),
                store,
            });
        }
        Self {
            epoch,
            history_from,
            // Read after the graphs: above every graph id taken.
            next_graph_id: root.next_graph_id(),
            graphs,
            written: AtomicBool::new(false),
            took_marks,
        }
    }

    /// The epoch the section is written at.
    #[must_use]
    pub fn epoch(&self) -> EpochId {
        self.epoch
    }

    /// Whether a graph it took has a vector index: only then does the image
    /// get a `VectorStore` section.
    #[cfg(feature = "vector-index")]
    #[must_use]
    pub fn has_vector_indexes(&self) -> bool {
        self.graphs
            .iter()
            .any(|graph| !graph.marks.vectors.is_empty())
    }

    /// The image holding the section is written and active as `published`
    /// says:
    /// every graph's chunks are from now on those of `image`, and the marks
    /// its writes set since the snapshot are what changed since.
    ///
    /// Each part nothing changed since the snapshot is read from `image`'s
    /// chunks from now on, a part changed since from none (#713), and so is
    /// the saved form of each vector index still to be restored from it.
    ///
    /// # Errors
    ///
    /// Names a part on file the image holds no chunks for, which the remap
    /// would leave unreadable: that graph keeps every part's chunks (the
    /// graphs before it took the image's), and the caller takes no more
    /// checkpoints, so the chunks they read stay where they are.
    pub fn written_as(
        &self,
        published: &grafeo_common::storage::PublishedImage<'_>,
    ) -> Result<(), String> {
        if !self.took_marks {
            // A copy's image is another file's: the graphs stay relative to
            // their own.
            self.written.store(true, Ordering::Release);
            return Ok(());
        }
        let chunks = (published.chunks)(grafeo_common::storage::SectionType::LpgStore);
        #[cfg(feature = "vector-index")]
        let vector_chunks = (published.chunks)(grafeo_common::storage::SectionType::VectorStore);
        let hidden = grafeo_common::testing::residency::take_hidden_graph();
        for graph in &self.graphs {
            let placed = if hidden == Some(graph.id) {
                super::remap::place_chunks(&[], graph.id)
            } else {
                super::remap::place_chunks(&chunks, graph.id)
            };
            let mut inner = graph.store.inner.write();
            // Checked under the lock the remap holds, before any part changes.
            if let Some(part) = inner.unplaced_on_file(&placed) {
                return Err(format!("graph {} holds none for {part}", graph.id));
            }
            inner.baseline = Some(published.image);
            inner.remap(placed);
            #[cfg(feature = "vector-index")]
            inner.move_saved_forms(&graph.marks.vectors, &vector_chunks);
        }
        self.written.store(true, Ordering::Release);
        Ok(())
    }

    /// The checkpoint failed: the marks it took are gone, so no graph knows
    /// what changed since its baseline any more, and the next checkpoint
    /// writes every chunk.
    pub fn failed(&self) {
        if !self.took_marks {
            return;
        }
        for graph in &self.graphs {
            graph.store.inner.write().baseline = None;
        }
    }
}

impl Drop for CheckpointSnapshot {
    fn drop(&mut self) {
        if !self.written.load(Ordering::Acquire) {
            self.failed();
        }
        // The saves its vector indexes began end, the section written or not.
        #[cfg(feature = "vector-index")]
        for graph in &self.graphs {
            for taken in &graph.marks.vectors {
                graph.store.end_vector_save(&taken.saving);
            }
        }
    }
}

impl RowGroupStore {
    /// Takes the marks of every row group, which start over, with the
    /// baseline they are relative to and the next ids and dictionary sizes
    /// now (see [`CheckpointSnapshot::take`]), for an image at `epoch` with
    /// the history from `history_from`. The marks from here on are relative
    /// to that image: should it fail, the next one writes every chunk.
    fn take_checkpoint_marks(&self, epoch: EpochId, history_from: Option<EpochId>) -> GraphMarks {
        let mut inner = self.inner.write();
        // Counted on its own: the writes' bracket closes first.
        inner.close_bracket();
        let start = history_from.unwrap_or(epoch).as_u64();
        let all_marked = inner.mark_left_history(start);
        inner.image_history = history_from.map(|from| from.as_u64());
        // History turned on while an older reader is open starts at that
        // reader, with what the image it follows left out.
        let holds_start = std::mem::replace(&mut inner.image_start, start) <= start;
        let mut marks = GraphMarks {
            // What left the history is not known, or the image lacks the
            // history's start: every chunk is written.
            baseline: inner.baseline.filter(|_| all_marked && holds_start),
            next_node_id: self.next_node_id.load(Ordering::Acquire),
            next_edge_id: self.next_edge_id.load(Ordering::Acquire),
            next_names: [
                inner.labels.next_id(),
                inner.edge_types.next_id(),
                inner.keys.next_id(),
            ],
            counts: inner.saved_counts(&inner.counts),
            ..GraphMarks::default()
        };
        inner.marks_taken += 1;
        // The marks taken leave the account with their bytes.
        let (mut node_marks, mut edge_marks) = (0, 0);
        for (index, group) in &mut inner.nodes {
            if !group.marks.is_empty() {
                node_marks += group.marks.heap_bytes();
                marks.nodes.insert(*index, std::mem::take(&mut group.marks));
                // Its parts are not their chunks until the image this
                // checkpoint writes is published (`written_as`).
                group.diverged = true;
            }
        }
        for (index, group) in &mut inner.edges {
            if !group.marks.is_empty() {
                edge_marks += group.marks.heap_bytes();
                marks.edges.insert(*index, std::mem::take(&mut group.marks));
                group.diverged = true;
            }
        }
        inner.account.moved_line(Line::NodeTables, node_marks, 0);
        inner.account.moved_line(Line::EdgeTables, edge_marks, 0);
        #[cfg(feature = "vector-index")]
        {
            marks.vectors = inner.taken_vector_indexes(true);
        }
        inner.settle();
        marks
    }

    /// The next ids and dictionary sizes now, with no marks and no baseline,
    /// for a copy that writes every chunk (see
    /// [`CheckpointSnapshot::take_copy`]): the row groups keep their marks.
    fn copy_marks(&self, _: EpochId, _: Option<EpochId>) -> GraphMarks {
        #[cfg(feature = "vector-index")]
        let vectors = self.inner.write().taken_vector_indexes(false);
        let inner = self.inner.read();
        GraphMarks {
            baseline: None,
            next_node_id: self.next_node_id.load(Ordering::Acquire),
            next_edge_id: self.next_edge_id.load(Ordering::Acquire),
            next_names: [
                inner.labels.next_id(),
                inner.edge_types.next_id(),
                inner.keys.next_id(),
            ],
            counts: inner.saved_counts(&inner.counts),
            #[cfg(feature = "vector-index")]
            vectors,
            ..GraphMarks::default()
        }
    }

    /// Reads back the row groups that may hold an edge deleted at or before
    /// `to`, of this graph and the named ones: an image whose history starts
    /// there keeps none of them, and only the edge says which chunks it leaves
    /// (see `Inner::mark_left_history`). Called before commits are held off.
    ///
    /// # Errors
    ///
    /// Fails when a group on file cannot be read.
    pub fn load_left_history(&self, to: EpochId) -> grafeo_common::utils::error::Result<()> {
        let left = self.inner.read().left_history_on_file(to.as_u64());
        for group in left {
            self.load(group, super::part_load::Room::Forced)?;
        }
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.load_left_history(to)?;
            }
        }
        Ok(())
    }

    /// Makes `image` the image this store's chunks are in, as a load from
    /// it leaves them: the next checkpoint into the file whose active image
    /// it is writes only what changed since. A store loaded from anything
    /// else (a migration, a copy, a snapshot) has none, and its next
    /// checkpoint writes every chunk.
    pub fn set_checkpoint_baseline(&self, image: ImageId) {
        self.inner.write().baseline = Some(image);
    }

    /// The image this store's chunks are in, `None` when the next
    /// checkpoint writes every chunk.
    #[must_use]
    pub fn checkpoint_baseline(&self) -> Option<ImageId> {
        self.inner.read().baseline
    }
}

impl Inner {
    /// Marks node row group of `id` with `mark`, when the group exists;
    /// returns the bytes its marks grew by.
    fn mark_node(&mut self, id: u64, mark: impl FnOnce(&mut Marks)) -> usize {
        let Some(group) = self.nodes.get_mut(&locate(id).0) else {
            return 0;
        };
        let before = group.marks.heap_bytes();
        mark(&mut group.marks);
        group.marks.heap_bytes().saturating_sub(before)
    }

    /// Marks edge row group of `id` with `mark`, when the group exists;
    /// returns the bytes its marks grew by.
    fn mark_edge(&mut self, id: u64, mark: impl FnOnce(&mut Marks)) -> usize {
        let Some(group) = self.edges.get_mut(&locate(id).0) else {
            return 0;
        };
        let before = group.marks.heap_bytes();
        mark(&mut group.marks);
        group.marks.heap_bytes().saturating_sub(before)
    }

    /// Marks an edge's row group and its ends' adjacency.
    pub(super) fn mark_edge_and_ends(&mut self, id: u64, ends: Option<(u64, u64)>) {
        self.mark_edge(id, |marks| marks.rows.mark(locate(id).1));
        if let Some((src, dst)) = ends {
            self.mark_node(src, |marks| marks.mark_adjacency(true));
            self.mark_node(dst, |marks| marks.mark_adjacency(false));
        }
    }

    /// The listed edge row groups on file, when the followed image holds
    /// edges deleted after an epoch before `to`.
    fn left_history_on_file(&self, to: u64) -> Vec<Missing> {
        if self.image_history.is_none_or(|from| from >= to) {
            return Vec::new();
        }
        self.listed
            .edges
            .iter()
            .filter(|index| {
                self.edges
                    .get(index)
                    .is_some_and(|group| !group.versions.is_resident())
            })
            .map(|index| Missing::new(Table::Edges, *index, PartKind::Versions))
            .collect()
    }

    /// Marks every place the followed image holds an edge deleted at or before
    /// `to`: its row group and the adjacency of its ends. No reader at `to` or
    /// later sees such an edge, so an image whose history starts there leaves
    /// it out of each group it writes anew, and no group may keep it. Nothing
    /// for an image without history, which holds no deleted edge. Returns
    /// whether it saw every such edge: not when a part that holds one is on
    /// file.
    pub(super) fn mark_left_history(&mut self, to: u64) -> bool {
        let Some(from) = self.image_history.filter(|from| *from < to) else {
            return true;
        };
        let left = |deleted: u64| deleted > from && deleted <= to;
        let mut all = true;
        let mut edges = Vec::new();
        for index in &self.listed.edges {
            let Some(group) = self.edges.get(index) else {
                continue;
            };
            let Some(versions) = group.versions.get() else {
                all = false;
                continue;
            };
            for (row, _) in versions.deleted_rows().filter(|(_, at)| left(*at)) {
                match group.ends(row) {
                    Ok((src, dst, _)) => {
                        edges.push((index * ROWS_PER_GROUP + row as u64, (src, dst)));
                    }
                    Err(_) => all = false,
                }
            }
        }
        for (id, ends) in edges {
            self.mark_edge_and_ends(id, Some(ends));
        }
        if all {
            self.image_history = Some(to);
        }
        all
    }

    /// Marks what `op` changes, once it takes effect for readers; returns
    /// the bytes the marks of the node and of the edge row groups grew by
    /// (only a key's or a label's first mark in a group grows them), for a
    /// caller that counts them itself (a commit).
    pub(super) fn mark_op(&mut self, op: &DataOp) -> (usize, usize) {
        match op {
            DataOp::CreateNode { id, .. } | DataOp::DeleteNode { id } => {
                let row = locate(id.as_u64()).1;
                self.mark_node(id.as_u64(), |marks| marks.rows.mark(row));
                (0, 0)
            }
            DataOp::CreateEdge { id, src, dst, .. } => {
                self.mark_edge_and_ends(id.as_u64(), Some((src.as_u64(), dst.as_u64())));
                (0, 0)
            }
            DataOp::DeleteEdge { id } => {
                // The delete loaded the edge's parts (`missing_for`).
                let ends = match self.edge(id.as_u64()) {
                    Ok(Some((group, row))) => group.ends(row).ok().map(|(src, dst, _)| (src, dst)),
                    _ => None,
                };
                self.mark_edge_and_ends(id.as_u64(), ends);
                (0, 0)
            }
            DataOp::SetNodeProperty { id, key, .. } | DataOp::RemoveNodeProperty { id, key } => {
                let Some(key) = self.keys.get_id(key.as_str()) else {
                    return (0, 0);
                };
                let row = locate(id.as_u64()).1;
                let grown = self.mark_node(id.as_u64(), |marks| marks.mark_key(key, row));
                (grown, 0)
            }
            DataOp::SetEdgeProperty { id, key, .. } | DataOp::RemoveEdgeProperty { id, key } => {
                let Some(key) = self.keys.get_id(key.as_str()) else {
                    return (0, 0);
                };
                let row = locate(id.as_u64()).1;
                let grown = self.mark_edge(id.as_u64(), |marks| marks.mark_key(key, row));
                (0, grown)
            }
            DataOp::AddNodeLabel { id, label } | DataOp::RemoveNodeLabel { id, label } => {
                let Some(label) = self.label_id(label) else {
                    return (0, 0);
                };
                let row = locate(id.as_u64()).1;
                let grown = self.mark_node(id.as_u64(), |marks| marks.mark_label(label, row));
                (grown, 0)
            }
            DataOp::InsertTriple { .. } | DataOp::DeleteTriple { .. } => (0, 0),
        }
    }

    /// Marks the rows of a bulk range, and for edges their ends' adjacency.
    pub(super) fn mark_bulk(&mut self, range: &BulkRange) {
        if range.ids.is_empty() {
            return;
        }
        let first = locate(range.ids.start).0;
        let last = locate(range.ids.end - 1).0;
        // The range's rows of group `index` only: a transaction of several bulk
        // writes into one group walks each row once, not the whole group per write.
        let rows_in = |index: u64| {
            let base = index * ROWS_PER_GROUP;
            let start = range.ids.start.max(base) - base;
            let end = range.ids.end.min(base + ROWS_PER_GROUP) - base;
            usize::try_from(start).expect("a row below 65,536")
                ..usize::try_from(end).expect("a row count up to 65,536")
        };
        match range.table {
            Table::Nodes => {
                for (index, group) in self.nodes.range_mut(first..=last) {
                    group.marks.rows.mark_range(rows_in(*index));
                }
            }
            Table::Edges => {
                let mut ends: Vec<(u64, u64)> = Vec::new();
                for (index, group) in self.edges.range_mut(first..=last) {
                    let rows = rows_in(*index);
                    group.marks.rows.mark_range(rows.clone());
                    // The bulk write made these parts: they are in memory.
                    let (Some(versions), Some(group_ends)) =
                        (group.versions.get(), group.ends.get())
                    else {
                        continue;
                    };
                    for row in rows.filter(|row| versions.exists(*row)) {
                        let (src, dst, _) = group_ends.at(row);
                        ends.push((src, dst));
                    }
                }
                for (src, dst) in ends {
                    self.mark_node(src, |marks| marks.mark_adjacency(true));
                    self.mark_node(dst, |marks| marks.mark_adjacency(false));
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
