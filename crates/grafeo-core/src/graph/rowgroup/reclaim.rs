//! Rows that wait (#660): a collect takes a deleted row out of the versions,
//! and its data (values, labels, adjacency, its own index entries, its
//! pages) leaves later, in a reclamation.
//!
//! The collect after a write ([`collect`](RowGroupStore::collect)) collapses
//! the vectors settled by the horizon as before: a row a delete committed by
//! then loses its existence bit, so no reader sees it from then on. Its data
//! stays: the row is *dead* in its group, and the group is listed as waiting.
//! A [`reclaim`](RowGroupStore::reclaim) takes the waiting rows out, a slice
//! at a time with the write lock released between slices: their property,
//! on-label and vector index entries (text entries leave at the collect, so
//! a text search scores alike whenever reclamation runs), their edges' entries
//! in both ends' adjacency, their values, labels and lists, then the pages
//! of the vectors left without rows, and the groups left without rows.
//!
//! A reclamation never thaws a cold column: a value only a cold chunk holds
//! stays in it, and its row is *parked* until the column is hot (a write
//! thawed it) or the group goes. Its index entries are found by decoding
//! that one chunk. The one exception is [`compress`](RowGroupStore::compress)
//! (`compact()`): its reclamation thaws the columns that hold a parked row
//! and takes the row out, so no chunk it writes, nor any spill file, keeps a
//! deleted value.
//!
//! How much waiting rows may hold is the store's limit
//! ([`set_reclaim_limit`](RowGroupStore::set_reclaim_limit)): past it, the
//! collect reclaims at once. Past half of it the checkpoint thread reclaims
//! them all; without one (no waker is set), each collect after a write takes
//! one slice ([`gc_versions_after_write`](RowGroupStore::gc_versions_after_write)).
//! A store no database holds has limit 0, so it reclaims at every collect, as
//! the collect did before. What the waiting rows hold is an estimate, the
//! average a row of its table holds at the collect (cold chunks left out: a
//! reclamation frees none). A root store and its named graphs share one ledger
//! of what waits.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use grafeo_common::change::Table;

use super::account::{LINES, Line, Lines, add_lines};
use super::bitset::Bitset;
use super::collect::forced_clear_failure;
use super::residency::Missing;
use super::versions::VECTOR_ROWS;
use super::{EdgeGroup, Inner, NodeGroup, ROWS_PER_GROUP, RowGroupStore, Touched};

/// How much a reclamation takes out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReclaimBudget {
    /// Every waiting row, a slice at a time (the lock released between).
    All,
    /// Waiting rows until the store's account fell by at least this many
    /// bytes, or none wait: the eviction cycle's request.
    Bytes(usize),
    /// At most this many waiting rows, over the graphs, in at most one slice
    /// of each: what a commit takes past half the limit.
    Rows(usize),
}

/// Why a reclamation ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReclaimCause {
    /// A collect left the waiting rows past the limit, or holding back an
    /// adjacency merge.
    Bound,
    /// Past half the limit: the checkpoint thread, or without one a slice at
    /// a commit.
    Task,
    /// The buffer manager needed room.
    Pressure,
    /// A checkpoint, before it holds commits.
    Checkpoint,
    /// An explicit call: `gc()`, `compact()`, the collect at the end of an
    /// open.
    Explicit,
}

impl ReclaimCause {
    /// Its place in the ledger's counts.
    const fn index(self) -> usize {
        match self {
            Self::Bound => 0,
            Self::Task => 1,
            Self::Pressure => 2,
            Self::Checkpoint => 3,
            Self::Explicit => 4,
        }
    }
}

/// The reclamations that ran on a store's ledger, by cause (for tests).
#[cfg(any(test, feature = "testing-reclaim"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReclaimCounts {
    /// [`ReclaimCause::Bound`].
    pub bound: u64,
    /// [`ReclaimCause::Task`].
    pub task: u64,
    /// [`ReclaimCause::Pressure`].
    pub pressure: u64,
    /// [`ReclaimCause::Checkpoint`].
    pub checkpoint: u64,
    /// [`ReclaimCause::Explicit`].
    pub explicit: u64,
}

/// The rows waiting in a store and its named graphs: their count, and the
/// estimate of the bytes they hold.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Reclaimable {
    /// The rows a collect took out of the versions whose data waits.
    pub rows: usize,
    /// An estimate of the bytes they hold.
    pub bytes: usize,
}

/// What one reclamation took out: rows, and the bytes the account fell by.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Reclaimed {
    /// The waiting rows it took out.
    pub rows: usize,
    /// The bytes the stores' accounts fell by.
    pub bytes: usize,
}

impl Reclaimed {
    fn add(&mut self, other: Self) {
        self.rows += other.rows;
        self.bytes += other.bytes;
    }
}

/// The rows of one slice of a reclamation: it bounds one hold of the write
/// lock. An internal step, not a setting.
pub(super) const RECLAIM_SLICE_ROWS: usize = 4_096;

/// What waits in a root store and its named graphs, shared as their buffer
/// manager is: the rows, the estimate of their bytes, and the limit.
#[derive(Debug, Default)]
pub(super) struct ReclaimLedger {
    rows: AtomicUsize,
    bytes: AtomicUsize,
    /// The bytes waiting rows may hold; 0 reclaims at every collect.
    limit: AtomicUsize,
    /// Waiting dead edges would let an adjacency merge run: the merge, which
    /// frees far more than their entries, runs when it runs at limit 0.
    merge_due: AtomicBool,
    /// The reclamations that ran, by cause (in the order of
    /// [`ReclaimCause`]).
    counts: [AtomicU64; 5],
    /// What wakes the background reclamation, set by the engine.
    waker: WakerSlot,
    /// The waker was called and no reclamation of every row ran since.
    woken: AtomicBool,
    /// A check met a column bound with a stale side since the last look
    /// ([`RowGroupStore::collect_stale_bounds`]), shared with the engine's
    /// reader-end work, which holds no store.
    pub(super) stale_bound: Arc<AtomicBool>,
    /// The collects that left rows waiting, counted: a reclamation of every
    /// row wakes again for one that came while it ran.
    additions: AtomicU64,
    /// Test hook: runs in [`wake`](Self::wake) between the waker's clone and
    /// its call.
    #[cfg(any(test, feature = "testing-reclaim"))]
    wake_hook: WakerSlot,
    /// Test hook: runs in a reclamation of every row after its last slice,
    /// before the gate opens.
    #[cfg(any(test, feature = "testing-reclaim"))]
    reclaiming_hook: WakerSlot,
}

/// What wakes the background reclamation.
type Waker = Arc<dyn Fn() + Send + Sync>;

/// The ledger's waker.
#[derive(Default)]
struct WakerSlot(parking_lot::Mutex<Option<Waker>>);

impl std::fmt::Debug for WakerSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.lock().is_some() {
            "WakerSlot(set)"
        } else {
            "WakerSlot(none)"
        })
    }
}

#[cfg(any(test, feature = "testing-reclaim"))]
impl WakerSlot {
    fn run(&self) {
        let hook = self.0.lock().clone();
        if let Some(hook) = hook {
            hook();
        }
    }
}

impl ReclaimLedger {
    fn add(&self, rows: usize, bytes: usize) {
        self.rows.fetch_add(rows, Ordering::AcqRel);
        self.bytes.fetch_add(bytes, Ordering::AcqRel);
        self.additions.fetch_add(1, Ordering::SeqCst);
    }

    /// Takes `rows` and `bytes` out, never below 0 (a debug build stops at
    /// a drift).
    fn sub(&self, rows: usize, bytes: usize) {
        for (count, taken) in [(&self.rows, rows), (&self.bytes, bytes)] {
            let before = count
                .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                    Some(held.saturating_sub(taken))
                })
                .unwrap_or(0);
            debug_assert!(taken <= before, "the ledger drifted: {before} less {taken}");
        }
    }

    /// Whether rows wait past the limit: any row with limit 0, or with a
    /// merge due.
    fn over_limit(&self) -> bool {
        let limit = self.limit.load(Ordering::Acquire);
        self.rows.load(Ordering::Acquire) > 0
            && (limit == 0
                || self.bytes.load(Ordering::Acquire) > limit
                || self.merge_due.load(Ordering::Acquire))
    }

    /// Whether rows wait past half the limit.
    fn past_half(&self) -> bool {
        let limit = self.limit.load(Ordering::Acquire);
        limit > 0 && self.bytes.load(Ordering::Acquire) > limit / 2
    }

    /// Calls the waker, once until a reclamation of every row ran.
    fn wake(&self) {
        let waker = self.waker.0.lock().clone();
        if let Some(waker) = waker
            && !self.woken.swap(true, Ordering::SeqCst)
        {
            #[cfg(any(test, feature = "testing-reclaim"))]
            self.wake_hook.run();
            waker();
        }
    }

    /// Whether nothing reclaims in the background: no waker is set.
    fn has_no_waker(&self) -> bool {
        self.waker.0.lock().is_none()
    }

    fn note(&self, cause: ReclaimCause) {
        self.counts[cause.index()].fetch_add(1, Ordering::Relaxed);
    }
}

/// The row groups of a store with a waiting row (dead or parked), each once,
/// with the dead rows they hold and the estimate the ledger holds for them.
#[derive(Debug, Default)]
pub(super) struct Waiting {
    pub(super) nodes: Vec<u64>,
    pub(super) edges: Vec<u64>,
    /// The dead node rows and edge rows.
    pub(super) node_rows: usize,
    pub(super) edge_rows: usize,
    /// What this store added to the ledger for them.
    pub(super) bytes: usize,
    /// A collect noted dead edges that would let an adjacency merge run
    /// (`note_leaving`): the ledger hears of it at `add_waiting`.
    pub(super) merge_due: bool,
}

impl Waiting {
    /// Whether no row group waits.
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

/// Whether `rows` holds a row of vector `vector`, read a word at a time.
fn holds_in(rows: &Bitset, vector: usize) -> bool {
    const WORDS: usize = VECTOR_ROWS / 64;
    (vector * WORDS..(vector + 1) * WORDS).any(|word| rows.word(word) != 0)
}

/// What a waiting row of each table holds, on average, by the account:
/// the bytes of the lines a row's reclamation frees, over the rows that
/// hold them (live and dead). Cold lines are left out: a reclamation frees
/// no cold chunk.
fn row_estimates(lines: &Lines, rows: [usize; 2]) -> [usize; 2] {
    let sum = |of: &[Line]| {
        of.iter()
            .fold(0_usize, |sum, line| sum.saturating_add(lines[line.index()]))
    };
    let node = sum(&[
        Line::NodeTables,
        Line::NodeColumns,
        Line::LabelBitmaps,
        Line::PropertyIndexes,
        Line::TextIndexes,
        Line::VectorIndexes,
    ]);
    // An edge's adjacency entries are what its reclamation frees in its ends'
    // groups.
    let edge = sum(&[
        Line::EdgeTables,
        Line::EdgeColumns,
        Line::Outgoing,
        Line::Incoming,
    ]);
    [node / rows[0].max(1), edge / rows[1].max(1)]
}

impl NodeGroup {
    /// Whether `row` waits: dead or parked.
    pub(super) fn waits(&self, row: usize) -> bool {
        self.dead.get(row) || self.parked.get(row)
    }

    /// Whether `row` is taken: it exists in some version, or waits. A create
    /// of it is refused (ids are never given twice, so no create reaches
    /// one; a broken id counter would write over it).
    pub(super) fn taken(&self, row: usize) -> Result<bool, Missing> {
        Ok(self.versions()?.exists(row) || self.waits(row))
    }

    /// Whether any row waits.
    pub(super) fn has_waiting(&self) -> bool {
        !self.dead.is_empty() || !self.parked.is_empty()
    }

    /// Whether vector `vector` holds a waiting row: its pages stay.
    pub(super) fn waits_in(&self, vector: usize) -> bool {
        holds_in(&self.dead, vector) || holds_in(&self.parked, vector)
    }

    /// The heap bytes of its sets of waiting rows.
    pub(super) fn waiting_bytes(&self) -> usize {
        self.dead.heap_bytes() + self.parked.heap_bytes()
    }

    /// How many rows of `rows`, a label's newest bitmap, wait, at O(waiting rows).
    pub(super) fn waiting_in(&self, rows: &Bitset) -> usize {
        self.dead
            .rows()
            .chain(self.parked.rows())
            .filter(|&row| rows.get(row))
            .count()
    }

    /// `rows`, a label's newest bitmap, less the rows that wait: the bitmap
    /// their reclamation leaves. Borrowed when no row waits.
    pub(super) fn without_waiting<'a>(&self, rows: &'a Bitset) -> Cow<'a, Bitset> {
        if !self.has_waiting() {
            return Cow::Borrowed(rows);
        }
        let mut kept = rows.clone();
        for row in self.dead.rows().chain(self.parked.rows()) {
            kept.clear(row);
        }
        Cow::Owned(kept)
    }

    /// Gives back the words of a set of waiting rows left empty.
    fn give_back_empty(&mut self) {
        give_back(&mut self.dead);
        give_back(&mut self.parked);
    }

    /// Takes out what dead row `row` holds: labels, label chains, values
    /// (a value only a cold column holds stays), both lists. Returns whether
    /// a cold column still holds a value of it.
    fn clear_dead(&mut self, row: usize) -> Result<bool, Missing> {
        self.set_labels(row, &[])?;
        if !self.label_updates.is_empty() {
            self.label_updates.remove_row(row);
        }
        let parked = self.columns.clear_row_hot(row)?;
        self.adjacency_mut(true)?.clear(row);
        self.adjacency_mut(false)?.clear(row);
        Ok(parked)
    }

    /// Marks every part a reclamation of `rows` (and of the parked rows, which
    /// the slice clears too) may change, for a group a checkpoint took the
    /// marks of and has not published (`diverged`): the remap then reads none
    /// of them from the image it publishes.
    fn mark_reclaimed(&mut self, rows: &[usize]) {
        if self.diverged {
            for row in rows.iter().copied().chain(self.parked.rows()) {
                self.marks.rows.mark(row);
            }
            self.marks.mark_adjacency(true);
            self.marks.mark_adjacency(false);
        }
    }
}

impl EdgeGroup {
    /// Whether `row` waits: dead or parked.
    pub(super) fn waits(&self, row: usize) -> bool {
        self.dead.get(row) || self.parked.get(row)
    }

    /// Whether `row` is taken: it exists in some version, or waits. A create
    /// of it is refused (ids are never given twice, so no create reaches
    /// one; a broken id counter would write over it).
    pub(super) fn taken(&self, row: usize) -> Result<bool, Missing> {
        Ok(self.versions()?.exists(row) || self.waits(row))
    }

    /// Whether any row waits.
    pub(super) fn has_waiting(&self) -> bool {
        !self.dead.is_empty() || !self.parked.is_empty()
    }

    /// Whether vector `vector` holds a waiting row.
    pub(super) fn waits_in(&self, vector: usize) -> bool {
        holds_in(&self.dead, vector) || holds_in(&self.parked, vector)
    }

    /// As [`NodeGroup::waiting_bytes`].
    pub(super) fn waiting_bytes(&self) -> usize {
        self.dead.heap_bytes() + self.parked.heap_bytes()
    }

    /// As [`NodeGroup::give_back_empty`].
    fn give_back_empty(&mut self) {
        give_back(&mut self.dead);
        give_back(&mut self.parked);
    }

    /// As [`NodeGroup::mark_reclaimed`].
    fn mark_reclaimed(&mut self, rows: &[usize]) {
        if self.diverged {
            for row in rows.iter().copied().chain(self.parked.rows()) {
                self.marks.rows.mark(row);
            }
        }
    }
}

/// Gives back the words of `rows` once no row is set.
fn give_back(rows: &mut Bitset) {
    if rows.is_empty() {
        *rows = Bitset::default();
    }
}

/// What one slice did: the rows it took out, what it took off the ledger,
/// and whether rows it did not reach still wait.
#[derive(Debug, Default)]
struct Slice {
    rows: usize,
    estimate: usize,
    more: bool,
}

/// The dead rows of a slice in one row group, the first of them.
fn take_rows(dead: &Bitset, left: &mut usize) -> Vec<usize> {
    let rows: Vec<usize> = dead.rows().take(*left).collect();
    *left -= rows.len();
    rows
}

impl Inner {
    /// What a collect took out of the versions: the rows of `dead`, by table
    /// and row group, dead from now on. Returns how many, and the estimate of
    /// what they hold: the average a row of their table held (see
    /// [`row_estimates`]) by `lines`, the account before the collect.
    pub(super) fn note_dead(
        &mut self,
        dead: Vec<(Table, u64, Vec<usize>)>,
        lines: &Lines,
    ) -> (usize, usize) {
        let [mut nodes, mut edges] = [0, 0];
        for (table, _, rows) in &dead {
            match table {
                Table::Nodes => nodes += rows.len(),
                Table::Edges => edges += rows.len(),
            }
        }
        // The live count left them out at their commit, and they held what
        // `lines` counts until now.
        let held = |live: i64, waiting: usize, dead: usize| {
            usize::try_from(live).unwrap_or(0) + waiting + dead
        };
        let [per_node, per_edge] = row_estimates(
            lines,
            [
                held(self.counts.nodes, self.waiting.node_rows, nodes),
                held(self.counts.edges, self.waiting.edge_rows, edges),
            ],
        );
        let mut bytes = 0;
        for (table, index, rows) in dead {
            let per_row = match table {
                Table::Nodes => per_node,
                Table::Edges => per_edge,
            };
            bytes += self.note_dead_in(table, index, &rows, per_row);
        }
        (nodes + edges, bytes)
    }

    /// [`note_dead`](Self::note_dead) for `rows` of the group at `index` of
    /// `table`, listed as waiting. Returns the estimate it adds for them,
    /// `per_row` each.
    fn note_dead_in(&mut self, table: Table, index: u64, rows: &[usize], per_row: usize) -> usize {
        if rows.is_empty() {
            return 0;
        }
        let bytes = per_row.saturating_mul(rows.len());
        let mut ends = Vec::new();
        let (was_waiting, list) = match table {
            Table::Nodes => {
                let Some(group) = self.nodes.get_mut(&index) else {
                    return 0;
                };
                let (was, held) = (group.has_waiting(), group.lines());
                for &row in rows {
                    group.dead.set(row);
                }
                group.dead_bytes += bytes;
                self.account.moved(&held, &group.lines());
                self.waiting.node_rows += rows.len();
                (was, &mut self.waiting.nodes)
            }
            Table::Edges => {
                let Some(group) = self.edges.get_mut(&index) else {
                    return 0;
                };
                let base = index * ROWS_PER_GROUP;
                ends.extend(rows.iter().filter_map(|&row| {
                    let (src, dst, _) = group.ends(row).ok()?;
                    Some((base + row as u64, src, dst))
                }));
                let (was, held) = (group.has_waiting(), group.lines());
                for &row in rows {
                    group.dead.set(row);
                }
                group.dead_bytes += bytes;
                self.account.moved(&held, &group.lines());
                self.waiting.edge_rows += rows.len();
                (was, &mut self.waiting.edges)
            }
        };
        if !was_waiting {
            list.push(index);
        }
        self.waiting.bytes += bytes;
        self.note_leaving(&ends);
        bytes
    }

    /// Counts the dead edges `ends`, each with its two nodes, toward the
    /// adjacency of each end they leave at their reclamation, and notes a
    /// merge due when one of them would then merge (`Waiting::merge_due`).
    fn note_leaving(&mut self, ends: &[(u64, u64, u64)]) {
        // Those with an entry in a delta first, a row's at once: a hub may
        // lose many edges together.
        let mut in_delta: Vec<(u64, bool, usize, u64)> = Vec::new();
        for &(edge, src, dst) in ends {
            for (node, _, outgoing) in self.kept_ends(src, dst) {
                let (index, row) = super::locate(node);
                // An adjacency on file has no delta.
                if self
                    .nodes
                    .get(&index)
                    .and_then(|group| group.adjacency(outgoing).ok())
                    .is_some_and(|adjacency| adjacency.has_delta(row))
                {
                    in_delta.push((index, outgoing, row, edge));
                }
            }
        }
        in_delta.sort_unstable();
        for edges in in_delta.chunk_by(|a, b| (a.0, a.1, a.2) == (b.0, b.1, b.2)) {
            let (index, outgoing, row, _) = edges[0];
            if let Some(Ok(adjacency)) = self
                .nodes
                .get_mut(&index)
                .map(|group| group.adjacency_mut(outgoing))
            {
                adjacency.note_dead(row, |edge| {
                    edges.binary_search_by_key(&edge, |entry| entry.3).is_ok()
                });
            }
        }
        for &(_, src, dst) in ends {
            for (node, _, outgoing) in self.kept_ends(src, dst) {
                let Some(group) = self.nodes.get_mut(&(node / ROWS_PER_GROUP)) else {
                    continue;
                };
                let leaving = &mut group.leaving[usize::from(!outgoing)];
                *leaving = leaving.saturating_add(1);
                let pending = usize::try_from(*leaving).unwrap_or(usize::MAX);
                // An adjacency on file merges once it loads.
                if group
                    .adjacency(outgoing)
                    .is_ok_and(|adjacency| adjacency.merge_due_with(pending))
                {
                    self.waiting.merge_due = true;
                }
            }
        }
    }

    /// One slice of a reclamation, under the write lock: at most `most` dead
    /// rows, never over [`RECLAIM_SLICE_ROWS`], groups in list order (edges first,
    /// whose entries leave their ends' lists), and the parked rows of the
    /// groups it visits, all of them when `thaw_parked` (the parked rows'
    /// cold columns then thaw, see the module docs). A group with a part on
    /// file waits for a later reclamation: a reclamation never loads a part.
    fn reclaim_slice(&mut self, most: usize, thaw_parked: bool) -> Slice {
        grafeo_common::testing::crash::maybe_crash("reclaim:before_slice");
        let mut slice = Slice::default();
        let mut left = most.min(RECLAIM_SLICE_ROWS);
        let mut node_lists = std::mem::take(&mut self.waiting.nodes);
        let mut edge_lists = std::mem::take(&mut self.waiting.edges);
        for list in [&mut node_lists, &mut edge_lists] {
            list.sort_unstable();
            list.dedup();
        }
        // The dead rows this slice takes, per group it visits (a group with
        // parked rows alone too).
        let mut edge_rows: Vec<(u64, Vec<usize>)> = Vec::new();
        for &index in &edge_lists {
            let Some(group) = self.edges.get(&index) else {
                continue;
            };
            // Past the budget, a group with dead rows waits for the next
            // slice; one with parked rows alone costs none and goes on.
            if left == 0 && !thaw_parked && !group.dead.is_empty() {
                slice.more = true;
                continue;
            }
            if group.all_resident() {
                let rows = take_rows(&group.dead, &mut left);
                slice.more |= left == 0 && group.dead.rows().nth(rows.len()).is_some();
                edge_rows.push((index, rows));
            }
        }
        let mut node_rows: Vec<(u64, Vec<usize>)> = Vec::new();
        // A node whose removal from a vector index waits for a part on file
        // stays dead and costs the slice nothing (the parts it needs load on
        // a read or a write, not here), so the rows behind it go.
        let mut known = Vec::new();
        for &index in &node_lists {
            let Some(group) = self.nodes.get(&index) else {
                continue;
            };
            // Past the budget, a group with dead rows waits for the next
            // slice; one with parked rows alone costs none and goes on.
            if left == 0 && !thaw_parked && !group.dead.is_empty() {
                slice.more = true;
                continue;
            }
            if group.all_resident() {
                let mut free = group.dead.rows().filter(|&row| {
                    !self.vector_removal_waits(
                        group,
                        index * ROWS_PER_GROUP + row as u64,
                        &mut known,
                    )
                });
                let rows: Vec<usize> = free.by_ref().take(left).collect();
                left -= rows.len();
                slice.more |= left == 0 && free.next().is_some();
                node_rows.push((index, rows));
            }
        }
        // (1) The nodes' index entries go while their values are there; a
        // node whose entries need a part on file waits.
        for (index, rows) in &mut node_rows {
            let base = *index * ROWS_PER_GROUP;
            let Some(group) = self.nodes.get(index) else {
                continue;
            };
            rows.retain(|&row| self.unindex_dead(group, row, base + row as u64).is_ok());
        }
        // (2) The edges' values, then their entries in both ends' lists,
        // read from their ends, which their pages still hold.
        let mut unlinked = Vec::new();
        let taken = self.marks_taken;
        for (index, rows) in &mut edge_rows {
            let base = *index * ROWS_PER_GROUP;
            let Some(group) = self.edges.get_mut(index) else {
                continue;
            };
            let held = group.lines();
            group.mark_reclaimed(rows);
            rows.retain(|&row| match group.columns.clear_row_hot(row) {
                Ok(parked) => {
                    group.dead.clear(row);
                    group.parked.put(row, parked);
                    if parked {
                        group.parked_at = taken;
                    }
                    unlinked.push(base + row as u64);
                    true
                }
                Err(_) => false,
            });
            self.account.moved(&held, &group.lines());
        }
        self.unlink_edges(&unlinked);
        grafeo_common::testing::crash::maybe_crash("reclaim:after_unlink");
        // (3) The nodes' labels, values and lists.
        for (index, rows) in &mut node_rows {
            let Some(group) = self.nodes.get_mut(index) else {
                continue;
            };
            let held = group.lines();
            group.mark_reclaimed(rows);
            // A row whose clear fails stays dead, for the next reclamation
            // (clears are idempotent); the slice took only groups in memory,
            // so only a test makes one fail.
            rows.retain(|&row| {
                if forced_clear_failure() {
                    return false;
                }
                match group.clear_dead(row) {
                    Ok(parked) => {
                        group.dead.clear(row);
                        group.parked.put(row, parked);
                        if parked {
                            group.parked_at = taken;
                        }
                        true
                    }
                    Err(_) => false,
                }
            });
            self.account.moved(&held, &group.lines());
        }
        // (4) to (7), per group visited: parked rows whose columns are hot by
        // now, the bounds their clears left stale, the pages of the vectors
        // without rows, the estimate.
        for (index, rows) in &edge_rows {
            let Some(group) = self.edges.get_mut(index) else {
                continue;
            };
            let held = group.lines();
            let parked: Vec<usize> = group.parked.rows().collect();
            for row in parked {
                if clear_parked(&mut group.columns, row, thaw_parked) {
                    group.parked.clear(row);
                }
            }
            group.columns.rebuild_stale_bounds();
            group.columns.shrink_bits();
            // Every part is in memory: the slice visits no other group.
            let _trimmed = group.trim_head();
            let estimate = fall(&mut group.dead_bytes, rows.len(), &group.dead);
            group.give_back_empty();
            self.account.moved(&held, &group.lines());
            self.waiting.edge_rows -= rows.len();
            slice.rows += rows.len();
            slice.estimate += estimate;
        }
        for (index, rows) in &node_rows {
            let Some(group) = self.nodes.get_mut(index) else {
                continue;
            };
            let held = group.lines();
            let parked: Vec<usize> = group.parked.rows().collect();
            for row in parked {
                if clear_parked(&mut group.columns, row, thaw_parked) {
                    group.parked.clear(row);
                }
            }
            group.columns.rebuild_stale_bounds();
            group.shrink_marks();
            // Every part is in memory: the slice visits no other group.
            let _trimmed = group.trim_head();
            let estimate = fall(&mut group.dead_bytes, rows.len(), &group.dead);
            group.give_back_empty();
            self.account.moved(&held, &group.lines());
            self.waiting.node_rows -= rows.len();
            slice.rows += rows.len();
            slice.estimate += estimate;
        }
        self.waiting.bytes = self.waiting.bytes.saturating_sub(slice.estimate);
        // (6) A group left without rows, dead or parked ones included, goes
        // whole, as the collect drops one.
        let mut dropped: Lines = [0; LINES];
        let mut gone_columns: Vec<(Table, Vec<u32>)> = Vec::new();
        edge_lists.retain(|index| {
            let Some(group) = self.edges.get(index) else {
                return false;
            };
            if group.has_waiting() {
                return true;
            }
            if group
                .versions
                .get()
                .is_some_and(super::versions::Versions::is_empty)
            {
                add_lines(&mut dropped, &group.walk_lines());
                gone_columns.push((Table::Edges, group.columns.keys().collect()));
                self.edges.remove(index);
            }
            false
        });
        node_lists.retain(|index| {
            let Some(group) = self.nodes.get(index) else {
                return false;
            };
            if group.has_waiting() {
                return true;
            }
            if group
                .versions
                .get()
                .is_some_and(super::versions::Versions::is_empty)
            {
                add_lines(&mut dropped, &group.walk_lines());
                gone_columns.push((Table::Nodes, group.columns.keys().collect()));
                self.nodes.remove(index);
            }
            false
        });
        if dropped != [0; LINES] {
            self.account.subtract(&dropped);
        }
        for (table, keys) in gone_columns {
            self.account.columns_gone(table, keys);
        }
        // A list left empty gives its buffer back, as the collect's does.
        let kept = |list: Vec<u64>| if list.is_empty() { Vec::new() } else { list };
        self.waiting.nodes = kept(node_lists);
        self.waiting.edges = kept(edge_lists);
        slice
    }

    /// The node's group and row, if the row exists or is dead: a dead row's
    /// values are there until its reclamation (an index member's vector).
    #[cfg(feature = "vector-index")]
    pub(super) fn node_or_waiting(&self, raw: u64) -> Result<Option<(&NodeGroup, usize)>, Missing> {
        let (index, row) = super::locate(raw);
        let Some(group) = self.node_group(index) else {
            return Ok(None);
        };
        Ok((group.versions()?.exists(row) || group.dead.get(row)).then_some((group, row)))
    }

    /// Whether row `raw` of `table` is taken (see [`NodeGroup::taken`]).
    pub(super) fn row_taken(&self, table: Table, raw: u64) -> Result<bool, Missing> {
        let (index, row) = super::locate(raw);
        match table {
            Table::Nodes => self
                .node_group(index)
                .map_or(Ok(false), |group| group.taken(row)),
            Table::Edges => self
                .edge_group(index)
                .map_or(Ok(false), |group| group.taken(row)),
        }
    }
}

/// Takes what parked row `row` holds out of `columns`: of the hot columns
/// alone, or with `thaw` of the cold ones too. Returns whether no value of
/// it is left.
fn clear_parked(columns: &mut super::column::Columns, row: usize, thaw: bool) -> bool {
    if thaw {
        columns.clear_row(row).is_ok()
    } else {
        matches!(columns.clear_row_hot(row), Ok(false))
    }
}

/// The estimate a group's reclaimed rows take off its `dead_bytes`: all of
/// it once no dead row is left, else its share for `taken` rows of the
/// rows taken and left.
fn fall(dead_bytes: &mut usize, taken: usize, dead: &Bitset) -> usize {
    let left = dead.rows().count();
    let fall = if left == 0 {
        *dead_bytes
    } else {
        *dead_bytes * taken / (taken + left)
    };
    *dead_bytes -= fall;
    fall
}

impl RowGroupStore {
    /// Sets how many bytes waiting rows may hold, by the estimate, before a
    /// collect reclaims them; 0 reclaims at every collect. Named graphs share
    /// the root's limit. A store no database holds keeps 0.
    pub fn set_reclaim_limit(&self, bytes: usize) {
        self.ledger.limit.store(bytes, Ordering::Release);
    }

    /// The rows waiting in this store and its named graphs (one ledger), and
    /// the estimate of the bytes they hold, without a lock.
    #[must_use]
    pub fn reclaimable(&self) -> Reclaimable {
        Reclaimable {
            rows: self.ledger.rows.load(Ordering::Acquire),
            bytes: self.ledger.bytes.load(Ordering::Acquire),
        }
    }

    /// Reclaims the waiting rows of this store and its named graphs, as
    /// `budget` says (see the module docs). Takes and releases the write lock
    /// of each store once per slice, so a reader or a writer waits for one
    /// slice at most.
    #[doc(hidden)]
    pub fn reclaim(&self, budget: ReclaimBudget, cause: ReclaimCause) -> Reclaimed {
        self.reclaim_with(budget, cause, false)
    }

    /// [`reclaim`](Self::reclaim), thawing the cold columns of the parked
    /// rows when `thaw_parked` (`compress`, see the module docs).
    pub(super) fn reclaim_with(
        &self,
        budget: ReclaimBudget,
        cause: ReclaimCause,
        thaw_parked: bool,
    ) -> Reclaimed {
        // The eviction cycle runs where grants grow with eviction, which no
        // store does under its lock; this thread's own lock would never be
        // granted to it again.
        #[cfg(debug_assertions)]
        assert!(
            cause != ReclaimCause::Pressure || super::lock::guards_held() == 0,
            "a reclamation under pressure on a thread that holds a store lock"
        );
        let additions = self.ledger.additions.load(Ordering::SeqCst);
        let graphs = self.graphs_with_waiting();
        if !self.has_waiting() && graphs.is_empty() {
            // Another reclamation took the rows first (the inline bound,
            // pressure): the gate opens all the same.
            if budget == ReclaimBudget::All {
                self.open_wake_gate(additions);
            }
            return Reclaimed::default();
        }
        self.ledger.note(cause);
        let mut reclaimed = self.reclaim_own(budget, thaw_parked);
        for graph in graphs {
            let budget = match budget {
                ReclaimBudget::All => ReclaimBudget::All,
                ReclaimBudget::Bytes(bytes) if reclaimed.bytes < bytes => {
                    ReclaimBudget::Bytes(bytes - reclaimed.bytes)
                }
                ReclaimBudget::Rows(rows) if reclaimed.rows < rows => {
                    ReclaimBudget::Rows(rows - reclaimed.rows)
                }
                ReclaimBudget::Bytes(_) | ReclaimBudget::Rows(_) => break,
            };
            reclaimed.add(graph.reclaim_own(budget, thaw_parked));
        }
        if budget == ReclaimBudget::All {
            #[cfg(any(test, feature = "testing-reclaim"))]
            self.ledger.reclaiming_hook.run();
            self.open_wake_gate(additions);
        }
        reclaimed
    }

    /// Opens the wake gate after a reclamation of every row that began when
    /// the ledger had taken `additions` collects' rows. A collect that left
    /// rows while it ran found the gate shut: wake for them. Only a new row
    /// counts, so rows a reclamation cannot take never make it run again and
    /// again.
    fn open_wake_gate(&self, additions: u64) {
        self.ledger.woken.store(false, Ordering::SeqCst);
        if self.ledger.additions.load(Ordering::SeqCst) != additions {
            self.wake_reclaim_if_past_half();
        }
    }

    /// [`reclaim`](Self::reclaim) of this store alone.
    pub(super) fn reclaim_own(&self, budget: ReclaimBudget, thaw_parked: bool) -> Reclaimed {
        if budget == ReclaimBudget::All {
            // Every dead edge leaves its ends: the merges they held back run.
            self.ledger.merge_due.store(false, Ordering::Release);
        }
        let most = match budget {
            ReclaimBudget::Rows(rows) => rows,
            ReclaimBudget::All | ReclaimBudget::Bytes(_) => RECLAIM_SLICE_ROWS,
        };
        let mut reclaimed = Reclaimed::default();
        while self.has_waiting() {
            let mut inner = self.inner.write();
            let before = counted_total(&inner.account.counted_lines());
            let slice = inner.counting(Touched::none(), |inner| {
                inner.reclaim_slice(most, thaw_parked)
            });
            // What a dropped graph waited for left the ledger with the drop.
            if !self.is_dropped() {
                self.ledger.sub(slice.rows, slice.estimate);
            }
            // The grants give the bytes back at once, so a caller making room
            // sees them.
            inner.settle_tight();
            let after = counted_total(&inner.account.counted_lines());
            self.note_waiting(&inner);
            drop(inner);
            reclaimed.add(Reclaimed {
                rows: slice.rows,
                bytes: before.saturating_sub(after),
            });
            let enough = match budget {
                ReclaimBudget::All => false,
                ReclaimBudget::Bytes(bytes) => reclaimed.bytes >= bytes,
                ReclaimBudget::Rows(_) => true,
            };
            // A slice that took no row out would take the same rows again.
            if !slice.more || enough || slice.rows == 0 {
                break;
            }
        }
        reclaimed
    }

    /// Adds what a collect left waiting to the ledger, with the lock held;
    /// a dropped graph adds nothing.
    pub(super) fn add_waiting(&self, inner: &mut Inner, rows: usize, bytes: usize) {
        if rows > 0 && !self.is_dropped() {
            self.ledger.add(rows, bytes);
        }
        if std::mem::take(&mut inner.waiting.merge_due) {
            self.ledger.merge_due.store(true, Ordering::Release);
        }
        self.note_waiting(inner);
    }

    /// Notes whether a row waits, with the lock held.
    fn note_waiting(&self, inner: &Inner) {
        self.has_waiting
            .store(!inner.waiting.is_empty(), Ordering::Release);
    }

    /// Whether the store has a group with a waiting row.
    pub(super) fn has_waiting(&self) -> bool {
        self.has_waiting.load(Ordering::Acquire)
    }

    /// After a collect, with no lock held: reclaims every waiting row of
    /// this store when the ledger is past its limit, and wakes the background
    /// reclamation, if there is one, once it is past half.
    pub(super) fn reclaim_past_limit(&self) {
        if !self.has_waiting() {
            return;
        }
        if self.ledger.over_limit() {
            let additions = self.ledger.additions.load(Ordering::SeqCst);
            self.ledger.note(ReclaimCause::Bound);
            self.reclaim_own(ReclaimBudget::All, false);
            self.open_wake_gate(additions);
        } else if self.ledger.past_half() {
            self.ledger.wake();
        }
    }

    /// Sets what wakes the background reclamation once the waiting rows
    /// pass half the limit (`None`: nothing, and the collects after a write
    /// take a slice each). Named graphs share the root's.
    /// The waker runs on the thread whose collect passed it, with no store
    /// lock held.
    pub fn set_reclaim_waker(&self, waker: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.ledger.waker.0.lock() = waker;
        self.ledger.woken.store(false, Ordering::SeqCst);
    }

    /// Wakes the background reclamation when the waiting rows are past half
    /// the limit, once until a reclamation of every row: after the waker
    /// changed, a wake meant for the old one may have been lost.
    pub fn wake_reclaim_if_past_half(&self) {
        if self.ledger.past_half() {
            self.ledger.wake();
        }
    }

    /// Sets the test hook run when the ledger wakes the background
    /// reclamation, between the clone of the waker and its call (#660).
    #[cfg(any(test, feature = "testing-reclaim"))]
    #[doc(hidden)]
    pub fn set_reclaim_wake_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.ledger.wake_hook.0.lock() = hook;
    }

    /// Sets the test hook run in a reclamation of every row after its last
    /// slice, before it opens the gate of the wake (#660).
    #[cfg(any(test, feature = "testing-reclaim"))]
    #[doc(hidden)]
    pub fn set_reclaiming_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.ledger.reclaiming_hook.0.lock() = hook;
    }

    /// Whether the shared ledger is past its limit.
    pub(super) fn over_reclaim_limit(&self) -> bool {
        self.ledger.over_limit()
    }

    /// Whether the shared ledger is past half its limit and nothing reclaims
    /// in the background.
    pub(super) fn past_half_without_waker(&self) -> bool {
        self.ledger.past_half() && self.ledger.has_no_waker()
    }

    /// Takes what this graph waited for off the shared ledger, at its drop,
    /// with its lock held: a dropped graph no longer counts.
    pub(super) fn leave_ledger(&self, inner: &Inner) {
        self.ledger.sub(
            inner.waiting.node_rows + inner.waiting.edge_rows,
            inner.waiting.bytes,
        );
    }

    /// The ledger a named graph of this store shares.
    pub(super) fn shared_ledger(&self) -> Arc<ReclaimLedger> {
        Arc::clone(&self.ledger)
    }

    /// The reclamations that ran on this store's ledger, by cause (for
    /// tests).
    #[cfg(any(test, feature = "testing-reclaim"))]
    #[must_use]
    pub fn reclaim_counts(&self) -> ReclaimCounts {
        let count = |cause: ReclaimCause| self.ledger.counts[cause.index()].load(Ordering::Relaxed);
        ReclaimCounts {
            bound: count(ReclaimCause::Bound),
            task: count(ReclaimCause::Task),
            pressure: count(ReclaimCause::Pressure),
            checkpoint: count(ReclaimCause::Checkpoint),
            explicit: count(ReclaimCause::Explicit),
        }
    }

    /// The node and edge rows this store holds, by a walk: the rows that
    /// exist and the rows whose data waits, dead or parked (for tests; every
    /// group's versions in memory).
    ///
    /// # Panics
    ///
    /// When a group's versions are on file.
    #[cfg(any(test, feature = "testing-reclaim"))]
    #[must_use]
    pub fn rows_held(&self) -> (usize, usize) {
        let inner = self.inner.read();
        let held = |versions: Result<&super::versions::Versions, Missing>,
                    dead: &Bitset,
                    parked: &Bitset| {
            versions.expect("versions in memory").rows().count()
                + dead.rows().count()
                + parked.rows().count()
        };
        (
            inner
                .nodes
                .values()
                .map(|group| held(group.versions(), &group.dead, &group.parked))
                .sum(),
            inner
                .edges
                .values()
                .map(|group| held(group.versions(), &group.dead, &group.parked))
                .sum(),
        )
    }

    /// The rows waiting in this store alone, dead and parked, by a walk.
    #[cfg(test)]
    pub(crate) fn waiting_rows(&self) -> (usize, usize) {
        let inner = self.inner.read();
        let count = |dead: &Bitset, parked: &Bitset| dead.rows().count() + parked.rows().count();
        (
            inner
                .nodes
                .values()
                .map(|group| count(&group.dead, &group.parked))
                .sum(),
            inner
                .edges
                .values()
                .map(|group| count(&group.dead, &group.parked))
                .sum(),
        )
    }

    /// The parked rows of this store, by a walk (for tests).
    #[cfg(any(test, feature = "testing-reclaim"))]
    #[must_use]
    pub fn parked_rows(&self) -> usize {
        let inner = self.inner.read();
        inner
            .nodes
            .values()
            .map(|group| group.parked.rows().count())
            .sum::<usize>()
            + inner
                .edges
                .values()
                .map(|group| group.parked.rows().count())
                .sum::<usize>()
    }
}

/// The sum of an account's counted lines.
fn counted_total(lines: &Lines) -> usize {
    lines
        .iter()
        .fold(0_usize, |sum, bytes| sum.wrapping_add(*bytes))
}

#[cfg(test)]
mod tests;
