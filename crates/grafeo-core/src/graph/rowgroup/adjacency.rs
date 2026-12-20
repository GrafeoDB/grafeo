//! A node row group's adjacency in one direction, in FD6's shape: per
//! node, a list sorted by (edge type, other node), so an expand of one edge
//! type reads one slice of it, and a hot delta per node for the edges added
//! since the lists were built.
//!
//! The delta merges into the sorted lists once it holds more than half as
//! many entries as they do (at least [`MERGE_MIN`]): a linear merge per node,
//! each node's delta sorted first. So an edge is copied about twice over its
//! life, and a checkpoint (H1c) merges what is left. An edge taken out of a sorted list (an undone
//! create) is skipped by readers until the next merge drops it. A deleted
//! edge stays listed for readers at earlier epochs; readers check each
//! edge's visibility.

use grafeo_common::utils::hash::{FxHashMap, FxHashSet};

use super::bitset::Bitset;
use super::versions::VECTOR_ROWS;

/// The longest run compared entry by entry along a delta, whose comparisons take far
/// less than a search of the run.
const SHORT_RUN: usize = 16;

/// The fewest delta entries a merge waits for.
const MERGE_MIN: usize = 1_024;

/// An edge in a node's adjacency. The field order is the sort order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Adjacent {
    /// The edge's type id.
    pub edge_type: u32,
    /// The node at the edge's other end.
    pub other: u64,
    /// The edge.
    pub edge: u64,
}

/// From how many entries of the longer of two runs per entry of the shorter the two
/// gallop rather than merge: where galloping overtakes the merge in wall clock, measured
/// on hardware (a merge's branch is predictable when the runs differ in length, which an
/// instruction count does not show). The lower of two machines' crossovers: the merge is
/// ahead up to 32 to 1 on one (galloping from 40 to 1) and up to 112 to 1 on the other.
const MERGE_RATIO: usize = 32;

/// Calls `found` with each pair of an entry of `near` and of `far`, two runs sorted by
/// other end, that reach one node, in the order of the other ends: by a merge of the two,
/// or galloping through the longer from the shorter when it is [`MERGE_RATIO`] times as
/// long or more. The probes it took. The one place that knows how a run is sorted.
pub(super) fn intersect_runs(
    near: &[Adjacent],
    far: &[Adjacent],
    found: &mut dyn FnMut(&Adjacent, &Adjacent),
) -> usize {
    let swapped = near.len() > far.len();
    let (short, long) = if swapped { (far, near) } else { (near, far) };
    if long.len() < short.len().saturating_mul(MERGE_RATIO) {
        merge_runs(short, long, swapped, found)
    } else {
        gallop_runs(short, long, swapped, found)
    }
}

/// [`intersect_runs`] by a merge. Equal ends give every pair of their entries, as
/// [`gallop_runs`] gives them; the entries of one end are few (parallel edges), so they
/// are counted one by one. The comparisons it made, as probes.
// Compiled on its own: inlined into `common_edges_seen`, its long-side advance took two
// instructions a step instead of one (Callgrind). One call per intersection.
#[inline(never)]
fn merge_runs(
    short: &[Adjacent],
    long: &[Adjacent],
    swapped: bool,
    found: &mut dyn FnMut(&Adjacent, &Adjacent),
) -> usize {
    let (mut index, mut at, mut probes) = (0, 0, 0);
    while index < short.len() && at < long.len() {
        let (near, far) = (short[index].other, long[at].other);
        probes += 1;
        match near.cmp(&far) {
            std::cmp::Ordering::Less => index += 1,
            std::cmp::Ordering::Greater => at += 1,
            std::cmp::Ordering::Equal => {
                let same = |entry: &&Adjacent| entry.other == near;
                let run = short[index..].iter().take_while(same).count();
                let count = long[at..].iter().take_while(same).count();
                pairs(
                    &short[index..index + run],
                    &long[at..at + count],
                    swapped,
                    found,
                );
                index += run;
                at += count;
            }
        }
    }
    probes
}

/// Every pair of an entry of `short` and of `long`, the near hop's entry first.
fn pairs(
    short: &[Adjacent],
    long: &[Adjacent],
    swapped: bool,
    found: &mut dyn FnMut(&Adjacent, &Adjacent),
) {
    for short_entry in short {
        for long_entry in long {
            if swapped {
                found(long_entry, short_entry);
            } else {
                found(short_entry, long_entry);
            }
        }
    }
}

/// [`intersect_runs`] by galloping through `long` from each entry of `short`.
fn gallop_runs(
    short: &[Adjacent],
    long: &[Adjacent],
    swapped: bool,
    found: &mut dyn FnMut(&Adjacent, &Adjacent),
) -> usize {
    let mut probes = 0;
    let mut from = 0;
    let mut index = 0;
    while index < short.len() {
        let other = short[index].other;
        let run = short[index..].partition_point(|entry| entry.other == other);
        let (start, reads) = gallop(long, from, other);
        probes += reads + 1;
        from = start;
        let count = long[start..].partition_point(|entry| entry.other == other);
        // Most entries of the shorter run meet nothing in the longer: no call for them.
        if count > 0 {
            pairs(
                &short[index..index + run],
                &long[start..start + count],
                swapped,
                found,
            );
        }
        index += run;
    }
    probes
}

/// Calls `found` with each pair of an entry of `run`, sorted by other end, and of
/// `delta`, in no order, that reach one node. The probes it took. A short run compares
/// its entries along the delta, which a hub's holds many of; a longer one is searched
/// for each entry of the delta.
pub(super) fn intersect_run_with_delta(
    run: &[Adjacent],
    delta: &[Adjacent],
    found: &mut dyn FnMut(&Adjacent, &Adjacent),
) -> usize {
    if run.len() < SHORT_RUN {
        for entry in run {
            for other in delta.iter().filter(|other| other.other == entry.other) {
                found(entry, other);
            }
        }
        return run.len() * delta.len();
    }
    for other in delta {
        for entry in entries_to(run, other.other) {
            found(entry, other);
        }
    }
    delta.len()
}

/// The entries of `run`, sorted by other end, that reach `other`.
fn entries_to(run: &[Adjacent], other: u64) -> &[Adjacent] {
    let start = run.partition_point(|entry| entry.other < other);
    let count = run[start..].partition_point(|entry| entry.other == other);
    &run[start..start + count]
}

/// The first position from `from` of `sorted` whose other end is at least `other`,
/// by doubling steps and then a search of the last step, and the probes it took.
fn gallop(sorted: &[Adjacent], from: usize, other: u64) -> (usize, usize) {
    let mut step = 1;
    let mut low = from;
    let mut probes = 0;
    while low + step < sorted.len() && sorted[low + step].other < other {
        low += step;
        step *= 2;
        probes += 1;
    }
    let high = (low + step + 1).min(sorted.len());
    let found = sorted[low..high].partition_point(|entry| entry.other < other);
    (low + found, probes + step.ilog2() as usize + 1)
}

/// One direction of a node row group's adjacency.
#[derive(Debug, Default)]
pub(super) struct Adjacency {
    /// The rows' offsets into `sorted`, a page per vector of
    /// [`VECTOR_ROWS`] rows: a vector without lists holds an empty page,
    /// wherever it lies, so a clear between live rows gives its offsets back.
    pages: Vec<OffsetsPage>,
    /// The lists, a page's rows in order. A freed page's entries stay until
    /// the next merge; no reader reaches them (they go through `pages`).
    sorted: Vec<Adjacent>,
    /// Edges taken out of the sorted lists since they were built.
    removed: FxHashSet<u64>,
    /// Edges added since, per row, in the order they came.
    delta: FxHashMap<usize, Vec<Adjacent>>,
    /// The rows with edges in `delta`, so a read of another row skips the
    /// map.
    delta_rows: Bitset,
    /// The entries in `delta`.
    delta_len: usize,
    /// The heap bytes of the lists in `delta`, kept as they change.
    delta_bytes: usize,
    /// The heap bytes of `pages` and of every page's ends, kept as they change.
    offsets_bytes: usize,
    /// The waiting dead edges (`reclaim`) whose entry is in `delta`: their
    /// reclamation takes it out at once, so it never enters `removed`.
    delta_dead: usize,
}

/// One vector's offsets into the sorted lists: row `at` of the vector, for
/// `at` below `ends.len()`, has the list `sorted[from..ends[at]]`, where
/// `from` is `start` for the vector's first row and the end of the row
/// before it after. Rows at or past `ends.len()` have none.
#[derive(Debug, Default)]
struct OffsetsPage {
    start: usize,
    ends: Vec<usize>,
}

impl OffsetsPage {
    /// Row `at`'s list in the sorted lists, `None` past the page's rows.
    fn range(&self, at: usize) -> Option<std::ops::Range<usize>> {
        let end = *self.ends.get(at)?;
        let from = match at {
            0 => self.start,
            _ => self.ends[at - 1],
        };
        Some(from..end)
    }

    /// Where the page's last row's list ends, `None` for an empty page.
    fn end(&self) -> Option<usize> {
        self.ends.last().copied()
    }
}

/// Sets row `row`'s list to `sorted[from..end]`, rows set ascending: the
/// rows of its vector below it with no list yet get empty ones. Adds what
/// the page list and the page grow by to `bytes`.
fn set_list(pages: &mut Vec<OffsetsPage>, bytes: &mut usize, row: usize, from: usize, end: usize) {
    let (vector, at) = (row / VECTOR_ROWS, row % VECTOR_ROWS);
    if pages.len() <= vector {
        let before = pages.capacity();
        pages.resize_with(vector + 1, OffsetsPage::default);
        *bytes += (pages.capacity() - before) * std::mem::size_of::<OffsetsPage>();
    }
    let page = &mut pages[vector];
    let filler = match page.end() {
        Some(last) => {
            debug_assert_eq!(last, from, "a page's lists are contiguous");
            last
        }
        None => {
            page.start = from;
            from
        }
    };
    debug_assert!(at >= page.ends.len(), "rows set ascending");
    let before = page.ends.capacity();
    page.ends.resize(at, filler);
    page.ends.push(end);
    *bytes += (page.ends.capacity() - before) * std::mem::size_of::<usize>();
}

/// The heap bytes of a list of adjacency entries.
fn list_bytes(list: &Vec<Adjacent>) -> usize {
    list.capacity() * std::mem::size_of::<Adjacent>()
}

impl Adjacency {
    /// The row's sorted list, removed edges included.
    fn sorted_of(&self, row: usize) -> &[Adjacent] {
        self.pages
            .get(row / VECTOR_ROWS)
            .and_then(|page| page.range(row % VECTOR_ROWS))
            .map_or(&[], |range| &self.sorted[range])
    }

    /// The last row with an offset (its list may be empty), and where its
    /// list ends.
    fn last_row(&self) -> Option<(usize, usize)> {
        self.pages
            .iter()
            .enumerate()
            .rev()
            .find_map(|(vector, page)| {
                let end = page.end()?;
                Some((vector * VECTOR_ROWS + page.ends.len() - 1, end))
            })
    }

    /// Whether `adjacent` was taken out of a sorted list.
    pub(super) fn is_removed(&self, adjacent: &Adjacent) -> bool {
        !self.removed.is_empty() && self.removed.contains(&adjacent.edge)
    }

    /// The row's delta, in the order it came.
    pub(super) fn delta_of(&self, row: usize) -> &[Adjacent] {
        if self.delta_rows.get(row) {
            self.delta.get(&row).map_or(&[], Vec::as_slice)
        } else {
            &[]
        }
    }

    /// The row's edges: the sorted list, then the delta in the order it
    /// came.
    pub(super) fn of(&self, row: usize) -> impl Iterator<Item = Adjacent> + '_ {
        self.sorted_of(row)
            .iter()
            .filter(|adjacent| !self.is_removed(adjacent))
            .chain(self.delta_of(row))
            .copied()
    }

    /// The row's edges of one type: a slice of the sorted list, then the
    /// delta's of that type.
    pub(super) fn of_type(
        &self,
        row: usize,
        edge_type: u32,
    ) -> impl Iterator<Item = Adjacent> + '_ {
        let sorted = self.sorted_of(row);
        let start = sorted.partition_point(|adjacent| adjacent.edge_type < edge_type);
        let end = sorted.partition_point(|adjacent| adjacent.edge_type <= edge_type);
        sorted[start..end]
            .iter()
            .filter(|adjacent| !self.is_removed(adjacent))
            .chain(
                self.delta_of(row)
                    .iter()
                    .filter(move |adjacent| adjacent.edge_type == edge_type),
            )
            .copied()
    }

    /// How many entries a read of the row may have to go through: its sorted list
    /// and its delta, removed edges and other types among them.
    pub(super) fn entries_of(&self, row: usize) -> usize {
        self.sorted_of(row).len() + self.delta_of(row).len()
    }

    /// The row's sorted list as its runs of one type each, each sorted by other end,
    /// with what `is_removed` drops still in them.
    pub(super) fn runs_of(&self, row: usize) -> impl Iterator<Item = &[Adjacent]> + '_ {
        let mut rest = self.sorted_of(row);
        std::iter::from_fn(move || {
            let edge_type = rest.first()?.edge_type;
            let end = rest.partition_point(|adjacent| adjacent.edge_type <= edge_type);
            let (run, after) = rest.split_at(end);
            rest = after;
            Some(run)
        })
    }

    /// The row's edges to `other`, in the order [`of`](Self::of) gives them:
    /// a binary search in the sorted list per edge type, then the delta's.
    pub(super) fn to_other(&self, row: usize, other: u64) -> impl Iterator<Item = Adjacent> + '_ {
        self.runs_of(row)
            .flat_map(move |run| entries_to(run, other))
            .filter(|adjacent| !self.is_removed(adjacent))
            .chain(
                self.delta_of(row)
                    .iter()
                    .filter(move |adjacent| adjacent.other == other),
            )
            .copied()
    }

    /// The heap bytes of the rows' offsets into the sorted lists, the page
    /// list and each page's ends, by a walk of the pages: the oracle of the
    /// count the account reads (`offsets_bytes`).
    fn walked_offsets_bytes(&self) -> usize {
        self.pages.capacity() * std::mem::size_of::<OffsetsPage>()
            + self
                .pages
                .iter()
                .map(|page| page.ends.capacity() * std::mem::size_of::<usize>())
                .sum::<usize>()
    }

    /// Sets the sorted list of `row`, after the rows set before it, as a
    /// load reads them chunk by chunk: rows ascending, each list sorted,
    /// nothing in the delta.
    pub(super) fn push_sorted(&mut self, row: usize, list: impl IntoIterator<Item = Adjacent>) {
        debug_assert!(
            self.last_row().is_none_or(|(last, _)| row > last),
            "a load sets rows ascending"
        );
        let from = self.sorted.len();
        self.sorted.extend(list);
        set_list(
            &mut self.pages,
            &mut self.offsets_bytes,
            row,
            from,
            self.sorted.len(),
        );
    }

    /// Adds `list` at the end of the last row's sorted list: the next piece
    /// of a list a load reads over several chunks.
    pub(super) fn extend_last_sorted(&mut self, list: impl IntoIterator<Item = Adjacent>) {
        debug_assert!(
            self.last_row()
                .is_none_or(|(_, end)| end == self.sorted.len()),
            "the last row's list ends the sorted lists"
        );
        self.sorted.extend(list);
        let end = self.sorted.len();
        if let Some(last) = self
            .pages
            .iter_mut()
            .rev()
            .find_map(|page| page.ends.last_mut())
        {
            *last = end;
        }
    }

    /// The last entry before the end of the last row's list: the last entry
    /// of the sorted lists while a load sets them.
    pub(super) fn last_sorted(&self) -> Option<&Adjacent> {
        let (_, end) = self.last_row()?;
        self.sorted.get(end.checked_sub(1)?)
    }

    /// The rows with a sorted list, ascending, each with it.
    pub(super) fn sorted_rows(&self) -> impl Iterator<Item = (usize, &[Adjacent])> + '_ {
        self.pages
            .iter()
            .enumerate()
            .flat_map(move |(vector, page)| {
                (0..page.ends.len()).filter_map(move |at| {
                    let range = page.range(at)?;
                    (!range.is_empty()).then(|| (vector * VECTOR_ROWS + at, &self.sorted[range]))
                })
            })
    }

    /// The entries of the sorted lists, a freed page's included until the
    /// next merge: equal to the listed entries after a load, which frees
    /// nothing.
    pub(super) fn sorted_len(&self) -> usize {
        self.sorted.len()
    }

    /// Whether the row's sorted list holds `entry`.
    pub(super) fn lists(&self, row: usize, entry: &Adjacent) -> bool {
        self.sorted_of(row).binary_search(entry).is_ok()
    }

    /// Takes `edges`, entries of the sorted lists, out of them in one merge.
    pub(super) fn drop_listed(&mut self, edges: Vec<u64>) {
        self.removed.extend(edges);
        self.merge();
    }

    /// Gives back the room the sorted lists grew past their entries, once a
    /// load set every row.
    pub(super) fn shrink_to_fit(&mut self) {
        let before = self.pages.capacity();
        self.pages.shrink_to_fit();
        let mut freed = (before - self.pages.capacity()) * std::mem::size_of::<OffsetsPage>();
        for page in &mut self.pages {
            let before = page.ends.capacity();
            page.ends.shrink_to_fit();
            freed += (before - page.ends.capacity()) * std::mem::size_of::<usize>();
        }
        self.offsets_bytes = super::sub_count(self.offsets_bytes, freed);
        self.sorted.shrink_to_fit();
    }

    /// Adds an edge to the row's delta.
    pub(super) fn push(&mut self, row: usize, adjacent: Adjacent) {
        let list = self.delta.entry(row).or_default();
        let before = list_bytes(list);
        list.push(adjacent);
        self.delta_bytes += list_bytes(list) - before;
        self.delta_rows.set(row);
        self.delta_len += 1;
        if self.delta_len > MERGE_MIN.max(self.sorted.len() / 2) {
            self.merge();
        }
    }

    /// Adds `run`, the entries of a chunk of creates, `sorted` when in order
    /// of row and then of entry. A sorted run goes straight to the sorted
    /// lists, one copy each, when the adjacency is merged (no delta, nothing
    /// removed) and the run starts past the last row with a sorted list, or
    /// at it without going below its last entry; any other run goes into the
    /// delta, a row's consecutive entries at once, under the merge rule of
    /// [`push`](Self::push).
    pub(super) fn push_run(&mut self, run: &[(usize, Adjacent)], sorted: bool) {
        let Some(&(start, first)) = run.first() else {
            return;
        };
        let last = self.last_row();
        let last_row = last.map(|(row, _)| row);
        let past_the_end = match last {
            None => true,
            // A freed page's entries after the last row's list: a list set
            // now would not follow it, so the run waits in the delta.
            Some((_, end)) if end != self.sorted.len() => false,
            Some((last, _)) => {
                start > last
                    || (start == last
                        && self
                            .sorted_of(last)
                            .last()
                            .is_none_or(|entry| first >= *entry))
            }
        };
        let rows = run.chunk_by(|a, b| a.0 == b.0);
        fn entries(row: &[(usize, Adjacent)]) -> impl Iterator<Item = Adjacent> + '_ {
            row.iter().map(|(_, entry)| *entry)
        }
        if sorted && self.is_merged() && past_the_end {
            debug_assert!(run.is_sorted(), "a run on the direct path is sorted");
            for row in rows {
                if Some(row[0].0) == last_row {
                    self.extend_last_sorted(entries(row));
                } else {
                    self.push_sorted(row[0].0, entries(row));
                }
            }
            return;
        }
        for row in rows {
            let list = self.delta.entry(row[0].0).or_default();
            let before = list_bytes(list);
            list.extend(entries(row));
            self.delta_bytes += list_bytes(list) - before;
            self.delta_rows.set(row[0].0);
            self.delta_len += row.len();
        }
        if self.delta_len > MERGE_MIN.max(self.sorted.len() / 2) {
            self.merge();
        }
    }

    /// Takes edge `edge` out of the row's adjacency.
    pub(super) fn remove(&mut self, row: usize, edge: u64) {
        grafeo_common::work::count(grafeo_common::work::Work::AdjacencyRead, 1);
        if let Some(list) = self.delta.get_mut(&row)
            && let Some(index) = list.iter().position(|adjacent| adjacent.edge == edge)
        {
            list.remove(index);
            self.delta_len -= 1;
            if list.is_empty() {
                self.delta_bytes = super::sub_count(self.delta_bytes, list_bytes(list));
                self.delta.remove(&row);
                self.delta_rows.clear(row);
            }
            return;
        }
        if self
            .sorted_of(row)
            .iter()
            .any(|adjacent| adjacent.edge == edge)
        {
            self.removed.insert(edge);
        }
    }

    /// Whether the row has edges in the delta.
    pub(super) fn has_delta(&self, row: usize) -> bool {
        self.delta_rows.get(row)
    }

    /// Notes the edges of the row that `dead` picks: dead, and waiting for
    /// their reclamation. Walks the row's delta once, however many they are.
    pub(super) fn note_dead(&mut self, row: usize, dead: impl Fn(u64) -> bool) {
        let noted = self
            .delta_of(row)
            .iter()
            .filter(|adjacent| dead(adjacent.edge))
            .count();
        self.delta_dead += noted;
    }

    /// [`remove`](Self::remove) of an edge [`note_dead`](Self::note_dead)
    /// noted, at its reclamation.
    pub(super) fn remove_dead(&mut self, row: usize, edge: u64) {
        let before = self.delta_len;
        self.remove(row, edge);
        if self.delta_len < before {
            self.delta_dead = self.delta_dead.saturating_sub(1);
        }
    }

    /// [`remove_dead`](Self::remove_dead) of the edges `edges` of one row:
    /// one walk of the row's delta and one of its sorted list, however many
    /// edges leave it.
    pub(super) fn remove_dead_from_row(&mut self, row: usize, edges: &[u64]) {
        if let [edge] = edges {
            self.remove_dead(row, *edge);
            return;
        }
        grafeo_common::work::count(grafeo_common::work::Work::AdjacencyRead, 1);
        let mut leaving: FxHashSet<u64> = edges.iter().copied().collect();
        if let Some(list) = self.delta.get_mut(&row) {
            let before = list.len();
            list.retain(|adjacent| !leaving.remove(&adjacent.edge));
            let taken = before - list.len();
            self.delta_len -= taken;
            self.delta_dead = self.delta_dead.saturating_sub(taken);
            if list.is_empty() {
                self.delta_bytes = super::sub_count(self.delta_bytes, list_bytes(list));
                self.delta.remove(&row);
                self.delta_rows.clear(row);
            }
        }
        if leaving.is_empty() {
            return;
        }
        let listed: Vec<u64> = self
            .sorted_of(row)
            .iter()
            .map(|adjacent| adjacent.edge)
            .filter(|edge| leaving.contains(edge))
            .collect();
        self.removed.extend(listed);
    }

    /// Merges once the removed edges are more than half the sorted lists (at
    /// least [`MERGE_MIN`]), as a push merges a delta that large: a deleted
    /// edge's entry leaves the lists then, so a clear gives its entries back
    /// at the collect that unlinks them, not at some later push. The collect
    /// calls it, never a commit or a rollback.
    pub(super) fn merge_if_removed_dominate(&mut self) {
        if self.merge_due_with(0) {
            self.merge();
        }
    }

    /// Whether the reclamation of `leaving` waiting dead edges would make
    /// the removed ones most of the lists, so the collect after it would
    /// merge (see [`merge_if_removed_dominate`](Self::merge_if_removed_dominate)).
    pub(super) fn merge_due_with(&self, leaving: usize) -> bool {
        let sorted = leaving.saturating_sub(self.delta_dead);
        self.removed.len().saturating_add(sorted) > MERGE_MIN.max(self.sorted.len() / 2)
    }

    /// Takes every edge out of the row's adjacency.
    pub(super) fn clear(&mut self, row: usize) {
        if let Some(list) = self.delta.remove(&row) {
            self.delta_len -= list.len();
            // Only a node that is gone is cleared, and its edges are dead.
            self.delta_dead = self.delta_dead.saturating_sub(list.len());
            self.delta_bytes = super::sub_count(self.delta_bytes, list_bytes(&list));
            self.delta_rows.clear(row);
        }
        let sorted: Vec<u64> = self
            .sorted_of(row)
            .iter()
            .map(|adjacent| adjacent.edge)
            .collect();
        self.removed.extend(sorted);
    }

    /// Whether the delta is empty and no edge waits to be dropped: a merge
    /// would change nothing.
    pub(super) fn is_merged(&self) -> bool {
        self.delta_len == 0 && self.removed.is_empty()
    }

    /// Merges the delta into the sorted lists and drops the removed edges
    /// and a freed page's entries. Only the vectors left with a list get
    /// offsets, so a vector a clear emptied gives its offsets back.
    pub(super) fn merge(&mut self) {
        let first = self
            .pages
            .iter()
            .position(|page| !page.ends.is_empty())
            .map(|vector| vector * VECTOR_ROWS);
        let held = first
            .zip(self.last_row())
            .map(|(low, (last, _))| (low, last + 1));
        let added = self
            .delta
            .keys()
            .fold(None, |range: Option<(usize, usize)>, &row| {
                Some(range.map_or((row, row + 1), |(low, high)| {
                    (low.min(row), high.max(row + 1))
                }))
            });
        let (low, high) = match (held, added) {
            (Some((a, b)), Some((c, d))) => (a.min(c), b.max(d)),
            (Some(range), None) | (None, Some(range)) => range,
            (None, None) => (0, 0),
        };
        let mut pages = Vec::new();
        let mut offsets_bytes = 0;
        // The removed edges are entries of the sorted lists (`remove` and `clear` take only
        // those), so the merged lists hold at most the rest and the delta: exactly, unless a
        // freed page's entries were among the rest.
        let mut sorted = Vec::with_capacity(
            self.sorted.len().saturating_sub(self.removed.len()) + self.delta_len,
        );
        for row in low..high {
            let before = sorted.len();
            let mut added = self.delta.remove(&row).unwrap_or_default();
            added.sort_unstable();
            let mut kept = self
                .sorted_of(row)
                .iter()
                .filter(|adjacent| !self.removed.contains(&adjacent.edge))
                .copied()
                .peekable();
            let mut added = added.into_iter().peekable();
            loop {
                let next = match (kept.peek(), added.peek()) {
                    (Some(a), Some(b)) if a <= b => kept.next(),
                    (Some(_), Some(_)) | (None, Some(_)) => added.next(),
                    (Some(_), None) => kept.next(),
                    (None, None) => break,
                };
                sorted.extend(next);
            }
            // A row without a list needs no offset: the rows of a vector
            // below its first list, and past its last, read as empty.
            if sorted.len() > before {
                set_list(&mut pages, &mut offsets_bytes, row, before, sorted.len());
            }
        }
        if sorted.capacity() > sorted.len() {
            sorted.shrink_to_fit();
        }
        self.pages = pages;
        self.offsets_bytes = offsets_bytes;
        self.sorted = sorted;
        // New, empty: a clear would keep the room the removed edges and the delta took.
        self.removed = FxHashSet::default();
        self.delta = FxHashMap::default();
        self.delta_rows = Bitset::default();
        self.delta_len = 0;
        self.delta_bytes = 0;
        // Their entries are in the sorted lists from now on.
        self.delta_dead = 0;
    }

    /// The waiting dead edges it counts in its delta.
    #[cfg(test)]
    pub(super) fn delta_dead(&self) -> usize {
        self.delta_dead
    }

    /// Gives back the offsets of the vectors whose bit `vectors` sets (bit
    /// `v` for vector `v`), whose rows have no list any reader reaches:
    /// their sorted entries go at the next merge, as a removed edge's do.
    /// Returns the heap bytes freed.
    pub(super) fn free_pages(&mut self, vectors: u32) -> usize {
        let mut freed = 0;
        for (vector, page) in self.pages.iter_mut().enumerate() {
            if vector < u32::BITS as usize && vectors & (1 << vector) != 0 {
                freed += page.ends.capacity() * std::mem::size_of::<usize>();
                *page = OffsetsPage::default();
            }
        }
        while self.pages.last().is_some_and(|page| page.ends.is_empty()) {
            self.pages.pop();
        }
        if self.pages.is_empty() {
            freed += self.pages.capacity() * std::mem::size_of::<OffsetsPage>();
            self.pages = Vec::new();
        }
        self.offsets_bytes = super::sub_count(self.offsets_bytes, freed);
        freed
    }

    /// The heap bytes it holds: its offsets, sorted lists, removed edges,
    /// the delta's lists, map and rows. A walk of the delta's lists, for
    /// the oracle.
    pub(super) fn heap_bytes(&self) -> usize {
        self.walked_offsets_bytes()
            + self.fixed_bytes()
            + self.delta.values().map(list_bytes).sum::<usize>()
    }

    /// [`heap_bytes`](Self::heap_bytes) from what it keeps as the delta
    /// changes: a few loads.
    pub(super) fn counted_bytes(&self) -> usize {
        self.offsets_bytes + self.fixed_bytes() + self.delta_bytes
    }

    /// Sets its count to what the delta's lists take: after a load that
    /// built it without counting.
    pub(super) fn retally(&mut self) {
        self.delta_bytes = self.delta.values().map(list_bytes).sum();
    }

    /// Its heap bytes but the offsets and the delta's lists.
    fn fixed_bytes(&self) -> usize {
        self.sorted.capacity() * std::mem::size_of::<Adjacent>()
            + self.removed.capacity() * std::mem::size_of::<u64>()
            // The table's allocation, not its capacity: a removed row's slot
            // may stay a tombstone, which takes capacity depending on where
            // the map's random hash put the row, so two adjacencies that
            // took the same pushes and removes would report different sizes.
            + self.delta.allocation_size()
            + self.delta_rows.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{Adjacency, Adjacent, MERGE_MIN, VECTOR_ROWS};

    fn edge(edge_type: u32, other: u64, edge: u64) -> Adjacent {
        Adjacent {
            edge_type,
            other,
            edge,
        }
    }

    fn edges(adjacency: &Adjacency, row: usize) -> Vec<u64> {
        adjacency.of(row).map(|adjacent| adjacent.edge).collect()
    }

    #[test]
    fn a_merge_sorts_each_list_by_type_and_other_node() {
        let mut adjacency = Adjacency::default();
        adjacency.push(3, edge(2, 19, 10));
        adjacency.push(3, edge(1, 88, 11));
        adjacency.push(3, edge(1, 7, 12));
        adjacency.push(0, edge(5, 3, 13));
        assert_eq!(
            edges(&adjacency, 3),
            [10, 11, 12],
            "the delta keeps the order edges came in"
        );
        adjacency.merge();
        assert_eq!(edges(&adjacency, 3), [12, 11, 10]);
        assert_eq!(edges(&adjacency, 0), [13]);
        assert!(edges(&adjacency, 1).is_empty() && edges(&adjacency, 4).is_empty());

        adjacency.push(3, edge(1, 50, 14));
        assert_eq!(
            edges(&adjacency, 3),
            [12, 11, 10, 14],
            "new edges come after the sorted ones"
        );
        adjacency.merge();
        assert_eq!(edges(&adjacency, 3), [12, 14, 11, 10], "merged into place");
    }

    #[test]
    fn a_typed_expand_reads_one_slice_and_the_delta() {
        let mut adjacency = Adjacency::default();
        for (edge_type, other, id) in [(2, 1, 1), (1, 2, 2), (3, 3, 3), (1, 4, 4), (2, 5, 5)] {
            adjacency.push(0, edge(edge_type, other, id));
        }
        adjacency.merge();
        adjacency.push(0, edge(1, 0, 6));
        let typed = |edge_type| -> Vec<u64> {
            adjacency
                .of_type(0, edge_type)
                .map(|adjacent| adjacent.edge)
                .collect()
        };
        assert_eq!(typed(1), [2, 4, 6]);
        assert_eq!(typed(2), [1, 5]);
        assert_eq!(typed(3), [3]);
        assert_eq!(typed(4), Vec::<u64>::new());
    }

    #[test]
    fn removed_edges_are_skipped_and_dropped_by_the_next_merge() {
        let mut adjacency = Adjacency::default();
        for id in 0..4 {
            adjacency.push(1, edge(0, id, id));
        }
        adjacency.merge();
        adjacency.push(1, edge(0, 9, 9));
        adjacency.remove(1, 2);
        adjacency.remove(1, 9);
        adjacency.remove(1, 1_000);
        assert_eq!(edges(&adjacency, 1), [0, 1, 3]);
        adjacency.merge();
        assert_eq!(edges(&adjacency, 1), [0, 1, 3]);
        assert!(adjacency.removed.is_empty());
        adjacency.clear(1);
        assert_eq!(edges(&adjacency, 1), Vec::<u64>::new());
    }

    /// The rows and entries of `run`, sorted as a chunk hands them over.
    fn run(entries: &[(usize, Adjacent)]) -> Vec<(usize, Adjacent)> {
        let mut run = entries.to_vec();
        run.sort_unstable();
        run
    }

    /// Every row's list as `of` reads it, for `rows`.
    fn lists(adjacency: &Adjacency, rows: std::ops::Range<usize>) -> Vec<Vec<u64>> {
        rows.map(|row| edges(adjacency, row)).collect()
    }

    /// A run goes straight to the sorted lists only when the adjacency is
    /// merged and the run starts past the last sorted row, or at it without
    /// going below its last entry; any other run goes to the delta. Either way
    /// the lists read as a push of each entry reads them.
    #[test]
    fn a_run_goes_to_the_sorted_lists_only_past_their_end() {
        let base = [(1, edge(1, 5, 1)), (1, edge(2, 3, 2)), (4, edge(1, 9, 3))];
        let cases: [(&str, Vec<(usize, Adjacent)>, bool, bool); 6] = [
            (
                "past the last row",
                vec![(6, edge(1, 1, 10)), (9, edge(0, 2, 11))],
                true,
                true,
            ),
            (
                "at the last row, above its last entry",
                vec![
                    (4, edge(1, 9, 10)),
                    (4, edge(2, 0, 11)),
                    (7, edge(0, 0, 12)),
                ],
                true,
                true,
            ),
            (
                "at the last row, below its last entry",
                vec![(4, edge(1, 2, 10)), (8, edge(0, 0, 11))],
                true,
                false,
            ),
            (
                "below the last row",
                vec![(2, edge(0, 0, 10)), (5, edge(0, 0, 11))],
                true,
                false,
            ),
            (
                "past the end, but a delta waits",
                vec![(6, edge(1, 1, 10))],
                false,
                false,
            ),
            (
                "into an empty adjacency",
                vec![(3, edge(1, 1, 10)), (3, edge(1, 1, 11))],
                true,
                true,
            ),
        ];
        for (what, entries, merged, straight) in cases {
            let empty = what == "into an empty adjacency";
            let mut pushed = Adjacency::default();
            let mut chunked = Adjacency::default();
            if !empty {
                for (row, entry) in base {
                    pushed.push(row, entry);
                    chunked.push(row, entry);
                }
                pushed.merge();
                chunked.merge();
                if !merged {
                    pushed.push(0, edge(0, 0, 9));
                    chunked.push(0, edge(0, 0, 9));
                }
            }
            let sorted_before = chunked.sorted.len();
            for (row, entry) in &entries {
                pushed.push(*row, *entry);
            }
            chunked.push_run(&run(&entries), true);
            assert_eq!(lists(&chunked, 0..12), lists(&pushed, 0..12), "{what}");
            if straight {
                assert_eq!(chunked.delta_len, 0, "{what}: no delta");
                assert_eq!(
                    chunked.sorted.len(),
                    sorted_before + entries.len(),
                    "{what}"
                );
            } else {
                assert_eq!(
                    chunked.sorted.len(),
                    sorted_before,
                    "{what}: sorted untouched"
                );
            }
            chunked.merge();
            pushed.merge();
            assert_eq!(
                lists(&chunked, 0..12),
                lists(&pushed, 0..12),
                "{what}: merged"
            );
        }
    }

    /// A run after a later vector's page was freed waits in the delta (the freed entries
    /// end the sorted lists, so a list set now would not follow the last one); a run after
    /// every page was freed goes straight to the lists. Either way it reads back as pushes
    /// of its entries do.
    #[test]
    fn a_run_after_freed_pages_reads_as_pushes() {
        let entries = [
            (5, edge(0, 1, 10)),
            (5, edge(1, 2, 11)),
            (9, edge(0, 3, 12)),
        ];
        let rows = 0..3 * VECTOR_ROWS;
        for (what, freed, straight) in [
            ("a later page freed", 1 << 2, false),
            ("every page freed", u32::MAX, true),
        ] {
            let mut pushed = Adjacency::default();
            let mut chunked = Adjacency::default();
            for adjacency in [&mut pushed, &mut chunked] {
                adjacency.push_sorted(1, [edge(0, 7, 1)]);
                adjacency.push_sorted(2 * VECTOR_ROWS + 1, [edge(0, 8, 2)]);
                adjacency.free_pages(freed);
                assert!(adjacency.is_merged(), "{what}");
            }
            for (row, entry) in entries {
                pushed.push(row, entry);
            }
            chunked.push_run(&run(&entries), true);
            let expected_delta = if straight { 0 } else { entries.len() };
            assert_eq!(chunked.delta_len, expected_delta, "{what}");
            assert_eq!(
                lists(&chunked, rows.clone()),
                lists(&pushed, rows.clone()),
                "{what}"
            );
            assert_eq!(edges(&chunked, 5), [10, 11], "{what}");
            assert_eq!(edges(&chunked, 9), [12], "{what}");
            assert_eq!(
                edges(&chunked, 2 * VECTOR_ROWS + 1),
                Vec::<u64>::new(),
                "{what}"
            );
            chunked.merge();
            pushed.merge();
            assert_eq!(
                lists(&chunked, rows.clone()),
                lists(&pushed, rows.clone()),
                "{what}: merged"
            );
        }
    }

    /// A run with removed edges waiting goes to the delta, and a run large
    /// enough merges as pushes of its entries would.
    #[test]
    fn a_run_waits_for_removed_edges_and_merges_when_large() {
        let mut adjacency = Adjacency::default();
        adjacency.push(0, edge(0, 1, 1));
        adjacency.push(0, edge(0, 2, 2));
        adjacency.merge();
        adjacency.remove(0, 1);
        adjacency.push_run(&run(&[(3, edge(0, 0, 5))]), true);
        assert_eq!(edges(&adjacency, 0), [2]);
        assert_eq!(edges(&adjacency, 3), [5]);
        assert_eq!(adjacency.delta_len, 1, "removed edges wait: to the delta");

        let mut large = Adjacency::default();
        large.push(0, edge(0, 0, 0));
        large.push(0, edge(0, 9, 1));
        large.merge();
        // Below the sorted lists' end, so to the delta, past its merge size.
        let entries: Vec<(usize, Adjacent)> = (0..=MERGE_MIN as u64)
            .map(|id| (0, edge(0, 1, 100 + id)))
            .collect();
        large.push_run(&run(&entries), true);
        assert_eq!(large.delta_len, 0, "the run past the minimum merged");
        assert_eq!(large.sorted.len(), MERGE_MIN + 3);
    }

    /// The merge and galloping give the same pairs in the same order, the near hop's entry
    /// first, on seeded runs with parallel edges (an other end repeated), empty runs, runs of
    /// one, both orders of the two, and length ratios on both sides of [`MERGE_RATIO`]; and
    /// `intersect_runs` gives the same as either.
    #[test]
    fn the_merge_gives_the_pairs_galloping_gives() {
        use super::{MERGE_RATIO, gallop_runs, intersect_runs, merge_runs};

        let mut state = 0x5EED_0E23_u64;
        let mut below = |bound: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % bound
        };
        let mut make = |len: usize, universe: u64, first_edge: u64| -> Vec<Adjacent> {
            let mut run: Vec<Adjacent> = (0..len as u64)
                .map(|at| edge(3, below(universe), first_edge + at))
                .collect();
            run.sort_unstable();
            run
        };
        let lengths = [0, 1, 2, 3, 5, 8, 16];
        let mut cases = 0;
        for &short in &lengths {
            for ratio in [1, 2, 5, MERGE_RATIO - 1, MERGE_RATIO, MERGE_RATIO + 1, 160] {
                let long = short * ratio;
                // A small universe repeats other ends (parallel edges); a wide one rarely meets.
                for universe in [4_u64, (long as u64 * 4).max(8)] {
                    let near = make(short, universe, 0);
                    let far = make(long, universe, 1_000_000);
                    for (a, b) in [(&near, &far), (&far, &near)] {
                        let swapped = a.len() > b.len();
                        let (s, l) = if swapped { (b, a) } else { (a, b) };
                        let mut by_gallop = Vec::new();
                        gallop_runs(s, l, swapped, &mut |x, y| by_gallop.push((x.edge, y.edge)));
                        let mut by_merge = Vec::new();
                        merge_runs(s, l, swapped, &mut |x, y| by_merge.push((x.edge, y.edge)));
                        assert_eq!(
                            by_merge, by_gallop,
                            "{short} against {long}, universe {universe}"
                        );
                        let mut chosen = Vec::new();
                        intersect_runs(a, b, &mut |x, y| chosen.push((x.edge, y.edge)));
                        assert_eq!(chosen, by_gallop, "intersect_runs, {short} against {long}");
                        // An oracle that shares no code with either: every pair of an entry of the
                        // first argument and of the second that reach one node, first argument first.
                        let mut brute: Vec<(u64, u64)> = a
                            .iter()
                            .flat_map(|x| {
                                b.iter()
                                    .filter(move |y| y.other == x.other)
                                    .map(move |y| (x.edge, y.edge))
                            })
                            .collect();
                        brute.sort_unstable();
                        let mut sorted = chosen.clone();
                        sorted.sort_unstable();
                        assert_eq!(sorted, brute, "every meeting pair, {short} against {long}");
                        assert!(
                            chosen
                                .iter()
                                .all(|(x, _)| a.iter().any(|entry| entry.edge == *x)),
                            "the first argument's entry first, {short} against {long}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, lengths.len() * 7 * 2 * 2);
    }

    /// Runs just under [`MERGE_RATIO`] times as long merge, and runs that long gallop: the
    /// probes `intersect_runs` takes are those of that path.
    #[test]
    fn the_merge_ratio_parts_the_two_paths() {
        use super::{MERGE_RATIO, gallop_runs, intersect_runs, merge_runs};

        let short: Vec<Adjacent> = (0..4_u64).map(|at| edge(3, at * 97, at)).collect();
        for (long_len, merges) in [(4 * MERGE_RATIO - 1, true), (4 * MERGE_RATIO, false)] {
            let long: Vec<Adjacent> = (0..long_len as u64)
                .map(|at| edge(3, at * 3, 1_000 + at))
                .collect();
            let probes = |run: fn(
                &[Adjacent],
                &[Adjacent],
                bool,
                &mut dyn FnMut(&Adjacent, &Adjacent),
            ) -> usize| { run(&short, &long, false, &mut |_, _| {}) };
            let (by_merge, by_gallop) = (probes(merge_runs), probes(gallop_runs));
            assert_ne!(by_merge, by_gallop, "the two paths must be told apart");
            let chosen = intersect_runs(&short, &long, &mut |_, _| {});
            let expected = if merges { by_merge } else { by_gallop };
            assert_eq!(chosen, expected, "{long_len} against 4, merges: {merges}");
        }
    }

    #[test]
    fn the_delta_merges_once_it_outgrows_half_the_lists() {
        let mut adjacency = Adjacency::default();
        for id in 0..=MERGE_MIN as u64 {
            adjacency.push(usize::try_from(id % 7).unwrap(), edge(0, id, id));
        }
        assert_eq!(adjacency.delta_len, 0, "the push past the minimum merged");
        assert_eq!(adjacency.sorted.len(), MERGE_MIN + 1);
    }

    /// The rows the tests set lists on: row 0, the two rows on either side of the first
    /// vector's end, rows of a vector two past an empty one, and a partial last vector.
    const EDGE_ROWS: [usize; 6] = [
        0,
        VECTOR_ROWS - 1,
        VECTOR_ROWS,
        3 * VECTOR_ROWS + 5,
        3 * VECTOR_ROWS + 6,
        5 * VECTOR_ROWS + 7,
    ];

    /// An adjacency with a list of two edges on each of `rows`, set as a load sets them,
    /// and the oracle: each row's list by row, as a flat offsets array over every row reads.
    fn loaded(rows: &[usize]) -> (Adjacency, BTreeMap<usize, Vec<u64>>) {
        let mut adjacency = Adjacency::default();
        let mut oracle = BTreeMap::new();
        for (at, &row) in rows.iter().enumerate() {
            let id = 10 * at as u64;
            adjacency.push_sorted(row, [edge(0, 1, id), edge(1, 2, id + 1)]);
            oracle.insert(row, vec![id, id + 1]);
        }
        (adjacency, oracle)
    }

    /// The adjacency reads as `oracle` on every row of the group's first `vectors` vectors
    /// and past them, `sorted_rows` lists the oracle's rows, and its heap measure counts
    /// the page list and every page's ends.
    fn assert_reads(adjacency: &Adjacency, oracle: &BTreeMap<usize, Vec<u64>>, what: &str) {
        let span = (adjacency.pages.len() + 1) * VECTOR_ROWS;
        for row in 0..span {
            let expected = oracle.get(&row).cloned().unwrap_or_default();
            assert_eq!(edges(adjacency, row), expected, "{what}: row {row}");
        }
        let listed: Vec<(usize, Vec<u64>)> = adjacency
            .sorted_rows()
            .map(|(row, list)| (row, list.iter().map(|entry| entry.edge).collect()))
            .collect();
        let expected: Vec<(usize, Vec<u64>)> = oracle
            .iter()
            .map(|(row, list)| (*row, list.clone()))
            .collect();
        assert_eq!(listed, expected, "{what}: sorted_rows");
        assert_eq!(
            adjacency.offsets_bytes,
            adjacency.walked_offsets_bytes(),
            "{what}: offsets bytes"
        );
        assert_eq!(adjacency.heap_bytes(), adjacency.counted_bytes(), "{what}");
    }

    /// Lists on row 0, both sides of a vector's end, past an empty vector and in a partial
    /// last vector read back as the flat oracle does, rows at or past a page's last row
    /// read empty, and the empty vector holds no offsets.
    #[test]
    fn paged_offsets_read_as_the_flat_oracle() {
        let (adjacency, oracle) = loaded(&EDGE_ROWS);
        assert_reads(&adjacency, &oracle, "loaded");
        assert_eq!(adjacency.pages.len(), 6);
        assert_eq!(adjacency.pages[1].ends.len(), 1, "row 2,048 only");
        for empty in [2, 4] {
            assert_eq!(adjacency.pages[empty].ends.capacity(), 0, "vector {empty}");
        }
        assert_eq!(adjacency.pages[3].ends.len(), 7, "up to row 6 of vector 3");
        assert_eq!(edges(&adjacency, 3 * VECTOR_ROWS + 7), Vec::<u64>::new());
        assert_eq!(edges(&adjacency, 9 * VECTOR_ROWS), Vec::<u64>::new());
        assert_eq!(adjacency.last_sorted().map(|entry| entry.edge), Some(51));
    }

    /// `free_pages` of no vector changes nothing; of one vector gives back its offsets and
    /// only its lists; of every vector leaves no page. A merge after it drops the freed
    /// entries from the sorted lists and reads as the oracle without them.
    #[test]
    fn freed_pages_read_empty_and_a_merge_drops_their_entries() {
        let cases: [(&str, u32, &[usize]); 4] = [
            ("none", 0, &[]),
            ("one between two", 1 << 3, &[3]),
            ("the last", 1 << 5, &[5]),
            ("every", u32::MAX, &[0, 1, 2, 3, 4, 5]),
        ];
        for (what, vectors, freed) in cases {
            let (mut adjacency, mut oracle) = loaded(&EDGE_ROWS);
            let before = adjacency.walked_offsets_bytes();
            let gave = adjacency.free_pages(vectors);
            oracle.retain(|row, _| !freed.contains(&(row / VECTOR_ROWS)));
            assert_eq!(before - adjacency.walked_offsets_bytes(), gave, "{what}");
            assert_eq!(gave > 0, !freed.is_empty(), "{what}");
            assert_reads(&adjacency, &oracle, what);
            if what == "every" {
                assert_eq!(adjacency.pages.capacity(), 0, "no page list left");
            }
            adjacency.merge();
            assert_reads(&adjacency, &oracle, &format!("{what}, merged"));
            let entries: usize = oracle.values().map(Vec::len).sum();
            assert_eq!(
                adjacency.sorted.len(),
                entries,
                "{what}: freed entries dropped"
            );
            assert_eq!(adjacency.sorted.capacity(), entries, "{what}: no room kept");
        }
    }

    /// Lists set into sparse vectors (a row of vector 0, one of vector 3, the first of
    /// vector 7) take a page each, the vectors between take none, and the lists read back.
    #[test]
    fn push_sorted_into_sparse_vectors_takes_a_page_per_vector_with_lists() {
        let rows = [10, 3 * VECTOR_ROWS + 5, 7 * VECTOR_ROWS];
        let (adjacency, oracle) = loaded(&rows);
        assert_reads(&adjacency, &oracle, "sparse");
        let held: Vec<usize> = adjacency
            .pages
            .iter()
            .enumerate()
            .filter(|(_, page)| page.ends.capacity() > 0)
            .map(|(vector, _)| vector)
            .collect();
        assert_eq!(held, [0, 3, 7]);
        assert_eq!(adjacency.pages[7].ends.len(), 1, "its first row");
    }

    /// The offsets' count equals the walk of the page list and every page's ends after each
    /// op that changes them: a load's rows in one vector past several regrowths of its ends
    /// (a push that reallocates changes the capacity silently) and in a far vector (the page
    /// list grows), a list continued, a shrink, merges from pushes, runs both ways, removes,
    /// clears and dropped edges, frees of one page and of all, and a load after them.
    #[test]
    fn the_offsets_count_equals_the_walk_after_every_change_of_the_pages() {
        fn check(adjacency: &Adjacency, step: &str) {
            assert_eq!(
                adjacency.offsets_bytes,
                adjacency.walked_offsets_bytes(),
                "{step}: offsets count"
            );
            assert_eq!(adjacency.heap_bytes(), adjacency.counted_bytes(), "{step}");
        }
        let mut adjacency = Adjacency::default();
        check(&adjacency, "empty");
        let mut id = 0_u64;
        let mut next = || {
            id += 1;
            edge(0, id, id)
        };
        for row in 0..40 {
            adjacency.push_sorted(row, [next()]);
            check(&adjacency, &format!("load, row {row}"));
        }
        adjacency.push_sorted(4 * VECTOR_ROWS + 3, [next(), next()]);
        check(&adjacency, "load, a far vector");
        adjacency.extend_last_sorted([next()]);
        check(&adjacency, "a list continued");
        adjacency.shrink_to_fit();
        check(&adjacency, "shrunk");
        for at in 0..=MERGE_MIN {
            adjacency.push(VECTOR_ROWS + at % 50, next());
        }
        check(&adjacency, "pushes past a merge");
        adjacency.merge();
        check(&adjacency, "merged");
        let past_the_end = run(&[(6 * VECTOR_ROWS, next()), (6 * VECTOR_ROWS + 9, next())]);
        adjacency.push_run(&past_the_end, true);
        check(&adjacency, "a run past the end");
        adjacency.push_run(&run(&[(2, next()), (VECTOR_ROWS + 1, next())]), true);
        check(&adjacency, "a run into the delta");
        adjacency.merge();
        check(&adjacency, "merged again");
        let listed: Vec<u64> = adjacency
            .sorted_rows()
            .filter(|(row, _)| row % 3 == 0)
            .flat_map(|(_, list)| list.iter().map(|entry| entry.edge).collect::<Vec<_>>())
            .collect();
        adjacency.remove(0, listed[0]);
        adjacency.clear(VECTOR_ROWS + 4);
        adjacency.merge_if_removed_dominate();
        check(&adjacency, "a remove and a clear");
        adjacency.drop_listed(listed);
        check(&adjacency, "dropped edges");
        adjacency.free_pages(1 << 1);
        check(&adjacency, "one page freed");
        adjacency.merge();
        check(&adjacency, "merged after a free");
        adjacency.free_pages(u32::MAX);
        check(&adjacency, "every page freed");
        adjacency.push_sorted(VECTOR_ROWS + 2, [next()]);
        check(&adjacency, "a load after every page went");
        adjacency.merge();
        check(&adjacency, "the last merge");
    }

    /// Two adjacencies that took the same pushes and removes report the same
    /// heap size, whatever the random hash state of their maps: a removed
    /// row's tombstone does not count.
    #[test]
    fn the_same_writes_report_the_same_heap_size() {
        let build = || {
            let mut adjacency = Adjacency::default();
            for row in 0..200 {
                adjacency.push(row, edge(1, row as u64, row as u64));
            }
            for row in (0..200).step_by(3) {
                adjacency.remove(row, row as u64);
            }
            adjacency
        };
        let sizes: std::collections::BTreeSet<usize> =
            (0..64).map(|_| build().heap_bytes()).collect();
        assert_eq!(sizes.len(), 1, "sizes {sizes:?}");
    }

    /// The edges of a row taken out in one walk leave the adjacency as their removes one by one
    /// do, in the delta, the sorted lists and both, for some or all of a row's edges, with edges
    /// the row does not hold among them, and with one edge.
    #[test]
    fn a_rows_edges_taken_out_at_once_leave_what_their_removes_leave() {
        let rows = 0..3;
        // The delta only, the sorted lists only, and sorted lists with a delta on top.
        let layouts: [(&str, u64, u64); 3] =
            [("delta", 0, 40), ("sorted", 40, 0), ("both", 30, 20)];
        for (layout, sorted, delta) in layouts {
            let build = || {
                let mut adjacency = Adjacency::default();
                for id in 0..sorted {
                    adjacency.push(1, edge(1, id, id));
                    adjacency.push(2, edge(1, id, 1_000 + id));
                }
                if sorted > 0 {
                    adjacency.merge();
                }
                for id in sorted..sorted + delta {
                    adjacency.push(1, edge(1, id, id));
                    adjacency.push(2, edge(1, id, 1_000 + id));
                }
                adjacency.note_dead(1, |_| true);
                adjacency
            };
            let all: Vec<u64> = (0..sorted + delta).collect();
            let some: Vec<u64> = all.iter().copied().filter(|edge| edge % 3 != 1).collect();
            let with_strangers: Vec<u64> = some.iter().copied().chain([5_000, 1_001]).collect();
            for (what, leaving) in [
                ("all", all.clone()),
                ("some", some),
                ("with edges the row does not hold", with_strangers),
                ("one", vec![all[all.len() / 2]]),
            ] {
                let what = format!("{layout}, {what}");
                let mut one_by_one = build();
                for edge in &leaving {
                    one_by_one.remove_dead(1, *edge);
                }
                let mut at_once = build();
                at_once.remove_dead_from_row(1, &leaving);
                assert_eq!(
                    lists(&at_once, rows.clone()),
                    lists(&one_by_one, rows.clone()),
                    "{what}"
                );
                assert_eq!(at_once.delta_len, one_by_one.delta_len, "{what}");
                assert_eq!(at_once.delta_dead, one_by_one.delta_dead, "{what}");
                assert_eq!(at_once.delta_bytes, one_by_one.delta_bytes, "{what}");
                assert_eq!(at_once.removed, one_by_one.removed, "{what}");
                assert_eq!(at_once.has_delta(1), one_by_one.has_delta(1), "{what}");
                assert_eq!(at_once.heap_bytes(), one_by_one.heap_bytes(), "{what}");
                assert_eq!(
                    at_once.counted_bytes(),
                    one_by_one.counted_bytes(),
                    "{what}"
                );
                at_once.merge();
                one_by_one.merge();
                assert_eq!(
                    lists(&at_once, rows.clone()),
                    lists(&one_by_one, rows.clone()),
                    "{what}: merged"
                );
            }
        }
    }
}
