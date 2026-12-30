//! The row-group store's read traits.
//!
//! The reads at a snapshot (`*_versioned`, `*_at_epoch`, the reads at a view
//! `*_at`, the visibility checks) read each row's version and the update
//! chains of its values and labels: the store answers exactly at any view,
//! point reads, batches, label checks, scans, lookups and adjacency
//! included. A vector without a chain costs a value or label read one test
//! more than a read in place.
//!
//! The reads without a view read the committed state at the store's epoch,
//! but for the label scans and adjacency, which list what any reader may
//! see: a label scan lists the nodes with the label in any version (open
//! transactions' labels and labels a later write took off included), and
//! adjacency lists every edge not yet collected, deleted ones included, for
//! readers at earlier epochs; a reader checks each one at its view. So do
//! the property index's maybe-equal lookups without a view: every node the
//! index holds that a reader may find (see `index`).

use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use grafeo_common::change::Labels;
use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, PropertyKey, ReadView, Value};
use grafeo_common::utils::error::Result;
use grafeo_common::utils::hash::FxHashMap;
use smallvec::SmallVec;

use super::adjacency::Adjacent;
use super::adjacency::{Adjacency, intersect_run_with_delta, intersect_runs};
use super::column::Columns;
#[cfg(feature = "text-index")]
use super::index::TextLimit;
use super::residency::Missing;
use super::{Inner, ROWS_PER_GROUP, Read, RowGroupStore, StoreIdentity, locate};
use crate::execution::operators::value_utils::holds_vector;
use crate::graph::Direction;
use crate::graph::lpg::{CompareOp, Edge, Node};
use crate::graph::property_filter::is_other_form;
use crate::graph::traits::GraphStore;
use crate::graph::traits::{
    CommonEdge, EdgeTypeFilter, FilteredHop, HopFrom, IdCursor, KeyColumnGroup, ListLengths,
    ResolvedEdgeTypes,
};
#[cfg(feature = "vector-index")]
use crate::index::vector::{DistanceMetric, HnswConfig};
use crate::statistics::{EdgeTypeStatistics, LabelStatistics, Statistics};

pub(super) use crate::graph::traits::compare_for_range;

/// The entries an incoming scan tests at once (`each_incoming_by_scan`); a block holds a
/// match rarely.
const SCAN_BLOCK: usize = 16;

/// A count kept as a signed total, as a size.
fn size(count: i64) -> usize {
    usize::try_from(count.max(0)).unwrap_or(usize::MAX)
}

/// Calls `seen` with each row of `group` that `read` sees with at least one
/// of the label ids, ascending and each once: the label bitmaps give the
/// newest labels, tested a word of rows at a time, and the rows a label chain
/// holds are read at the view instead. A group without a label chain reads
/// its bitmaps alone, and a group without the labels nothing.
fn for_each_row_with_labels(
    group: &super::NodeGroup,
    label_ids: &[u32],
    read: Read,
    seen: impl FnMut(usize),
) -> std::result::Result<(), Missing> {
    let changed = group.label_updates.rows();
    let versions = group.versions()?;
    // One label and no label chain, the common case: the rows of its bitmap
    // `read` sees are the answer, ascending and once.
    if changed.is_none()
        && let [label] = label_ids
    {
        if let Some(rows) = group.label(*label)? {
            versions.for_each_visible(rows, read, seen);
        }
        return Ok(());
    }
    // The rows the newest label bitmaps hold that `read` sees, but those a
    // label chain holds, which are read at the view.
    let mut rows = Vec::new();
    for label in label_ids {
        let Some(label_rows) = group.label(*label)? else {
            continue;
        };
        versions.for_each_visible(label_rows, read, |row| {
            if changed.as_ref().is_none_or(|changed| !changed.get(row)) {
                rows.push(row);
            }
        });
    }
    if let Some(changed) = &changed {
        for row in changed.rows() {
            if !versions.get(row).visible(read) {
                continue;
            }
            for label in label_ids {
                if group
                    .has_label_at(row, *label, read)
                    .ok_or_else(|| group.label_missing(*label))?
                {
                    rows.push(row);
                    break;
                }
            }
        }
    }
    rows.sort_unstable();
    rows.dedup();
    rows.into_iter().for_each(seen);
    Ok(())
}

/// The range test of one group's column, the one rule of the range scans and the range fold: in
/// place on the column's numbers when it is a hot column of integers or floats without update
/// chains and the range's bounds are numbers
/// ([`Column::numbers`](super::column::Column::numbers),
/// [`ValueRange::numbers`](crate::graph::ValueRange::numbers)); otherwise on each row's value
/// read at the view. A row whose number a bound gives no order (a NaN) is tested by the range
/// itself.
struct RangeTest<'a> {
    range: &'a crate::graph::ValueRange,
    numbers: Option<(
        super::column::Numbers<'a>,
        crate::graph::traits::NumberRange,
    )>,
}

impl<'a> RangeTest<'a> {
    /// The test of `range`, whose bounds as numbers are `bounds`, on `column` (`None` for a
    /// column only the file holds, or none).
    fn new(
        range: &'a crate::graph::ValueRange,
        bounds: Option<crate::graph::traits::NumberRange>,
        column: Option<&'a super::column::Column>,
    ) -> Self {
        let numbers = bounds.and_then(|bounds| Some((column?.numbers()?, bounds)));
        Self { range, numbers }
    }

    /// Whether the value at `row` lies in the range; off the numbers, the value `read_value`
    /// reads (and counts).
    #[inline]
    fn holds<E>(
        &self,
        row: usize,
        read_value: impl FnOnce() -> std::result::Result<Option<Value>, E>,
    ) -> std::result::Result<bool, E> {
        if let Some((numbers, bounds)) = &self.numbers {
            grafeo_common::work::count(grafeo_common::work::Work::ColumnRead, 1);
            return Ok(numbers
                .in_range(row, bounds)
                .unwrap_or_else(|| self.range.contains(&numbers.value(row))));
        }
        Ok(read_value()?.is_some_and(|value| self.range.contains(&value)))
    }

    /// The value at `row` when it lies in the range, `None` when it does not or the row holds
    /// none: on the numbers, made only for a row in range; off them, the value `read_value`
    /// reads (and counts), kept when the range holds it.
    #[inline]
    fn value_in<E>(
        &self,
        row: usize,
        read_value: impl FnOnce() -> std::result::Result<Option<Value>, E>,
    ) -> std::result::Result<Option<Value>, E> {
        let found = match &self.numbers {
            Some((numbers, bounds)) => {
                grafeo_common::work::count(grafeo_common::work::Work::ColumnRead, 1);
                match numbers.in_range(row, bounds) {
                    Some(true) => return Ok(Some(numbers.value(row))),
                    Some(false) => return Ok(None),
                    None => Some(numbers.value(row)),
                }
            }
            None => read_value()?,
        };
        Ok(match found {
            Some(value) if self.range.contains(&value) => Some(value),
            _ => None,
        })
    }
}

/// A hop an intersection reads, its edge types as ids: `None` for every type, empty for
/// types the store has none of.
struct HopIds<'h> {
    node: NodeId,
    direction: Direction,
    ids: Option<&'h [u32]>,
}

/// One way of a hop an intersection reads.
struct HopSide<'a> {
    adjacency: &'a Adjacency,
    row: usize,
    /// A `Both` reads a self-loop once, going out: the incoming side drops it.
    skips_self_loops: bool,
}

/// The ways a hop goes, and what they keep.
struct HopSides<'a> {
    sides: SmallVec<[HopSide<'a>; 2]>,
    /// The edge types it follows, `None` for every type.
    ids: Option<&'a [u32]>,
    node: u64,
}

/// A list this short asks its far ends rather than walking a long delta.
const FEW_ENTRIES: usize = 4;

/// The delta that makes a walk of it cost more than asking those far ends.
const LONG_DELTA: usize = 64;

impl<'a> HopSides<'a> {
    /// The entries of the hop's lists, other types and removed edges among them.
    fn entries(&self) -> usize {
        self.sides
            .iter()
            .map(|side| side.adjacency.entries_of(side.row))
            .sum()
    }

    /// The entries of the hop's deltas.
    fn delta_entries(&self) -> usize {
        self.sides
            .iter()
            .map(|side| side.adjacency.delta_of(side.row).len())
            .sum()
    }

    /// The sorted runs of `side` of the types the hop follows.
    fn runs(&self, side: &HopSide<'a>) -> impl Iterator<Item = &'a [Adjacent]> + use<'a, '_> {
        side.adjacency.runs_of(side.row).filter(|run| {
            self.ids.is_none_or(|ids| {
                run.first()
                    .is_some_and(|entry| ids.contains(&entry.edge_type))
            })
        })
    }

    /// Whether the hop follows `entry` of `side`.
    fn keeps(&self, entry: &Adjacent, side: &HopSide<'_>) -> bool {
        let dropped_self_loop = side.skips_self_loops && entry.other == self.node;
        !dropped_self_loop
            && !side.adjacency.is_removed(entry)
            && self.ids.is_none_or(|ids| ids.contains(&entry.edge_type))
    }
}

impl Inner {
    /// The nodes of `ids` that `read` sees, in their order: one body for the
    /// loop, which the first try and the retry of a read both call.
    fn seen_node_ids(
        &self,
        ids: &[NodeId],
        read: Read,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        let mut seen = Vec::with_capacity(ids.len());
        for &id in ids {
            if self.node_visible(id.as_u64(), read)? {
                seen.push(id);
            }
        }
        Ok(seen)
    }

    /// The value of `key` at a row of `columns` as `read` sees it.
    fn value_at(
        &self,
        columns: &Columns,
        row: usize,
        key: &str,
        read: Read,
    ) -> std::result::Result<Option<Value>, Missing> {
        match self.keys.get_id(key) {
            Some(key) => columns.get_at(key, row, read),
            None => Ok(None),
        }
    }

    /// A row's values for `keys` (all of them for `None`) as `read` sees
    /// them.
    fn values_of(
        &self,
        columns: &Columns,
        row: usize,
        keys: Option<&[PropertyKey]>,
        read: Read,
    ) -> std::result::Result<FxHashMap<PropertyKey, Value>, Missing> {
        Ok(match keys {
            None => self.values_at(columns, row, read)?.into_iter().collect(),
            Some(keys) => {
                let mut values = FxHashMap::default();
                for key in keys {
                    if let Some(value) = self.value_at(columns, row, key.as_str(), read)? {
                        values.insert(key.clone(), value);
                    }
                }
                values
            }
        })
    }

    /// The value of `key` of node `id` as `read` sees the node.
    pub(super) fn node_value_at(
        &self,
        id: u64,
        key: &str,
        read: Read,
    ) -> std::result::Result<Option<Value>, Missing> {
        match self.node_seen(id, read)? {
            Some((group, row)) => self.value_at(&group.columns, row, key, read),
            None => Ok(None),
        }
    }

    /// The value of `key` of edge `id` as `read` sees the edge.
    pub(super) fn edge_value_at(
        &self,
        id: u64,
        key: &str,
        read: Read,
    ) -> std::result::Result<Option<Value>, Missing> {
        match self.edge_seen(id, read)? {
            Some((group, row)) => self.value_at(&group.columns, row, key, read),
            None => Ok(None),
        }
    }

    /// Node `id`'s values for `keys` (all of them for `None`) as `read` sees
    /// the node: none when it does not see it.
    fn node_values_at(
        &self,
        id: NodeId,
        keys: Option<&[PropertyKey]>,
        read: Read,
    ) -> std::result::Result<FxHashMap<PropertyKey, Value>, Missing> {
        Ok(match self.node(id.as_u64())? {
            Some((group, row)) if group.version(row)?.visible(read) => {
                self.values_of(&group.columns, row, keys, read)?
            }
            _ => FxHashMap::default(),
        })
    }

    /// Edge `id`'s values for `keys` as `read` sees the edge.
    fn edge_values_at(
        &self,
        id: EdgeId,
        keys: &[PropertyKey],
        read: Read,
    ) -> std::result::Result<FxHashMap<PropertyKey, Value>, Missing> {
        Ok(match self.edge(id.as_u64())? {
            Some((group, row)) if group.version(row)?.visible(read) => {
                self.values_of(&group.columns, row, Some(keys), read)?
            }
            _ => FxHashMap::default(),
        })
    }

    /// The nodes `read` sees with at least one of the label ids, ascending
    /// and each once: the label bitmaps give the newest labels, and the rows
    /// a label chain holds are read at the view instead. A row group without
    /// label chains reads its bitmaps alone.
    fn nodes_with_labels_at(
        &self,
        label_ids: &[u32],
        read: Read,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        let mut ids = Vec::new();
        for (index, group) in self.node_groups() {
            let base = index * ROWS_PER_GROUP;
            for_each_row_with_labels(group, label_ids, read, |row| {
                ids.push(NodeId::new(base + row as u64));
            })?;
        }
        Ok(ids)
    }

    /// The nodes `read` sees with label `label` whose `property` lies within
    /// the bounds, ascending: only the label's rows, selected as
    /// [`nodes_with_labels_at`](Self::nodes_with_labels_at) selects them, each
    /// value read at the view (a chained row's too, and a cold chunk's
    /// through its cold read).
    fn nodes_with_label_in_range_at(
        &self,
        label: u32,
        property: &str,
        range: &crate::graph::ValueRange,
        read: Read,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        let Some(key) = self.keys.get_id(property) else {
            return Ok(Vec::new());
        };
        let bounds = range.numbers();
        let mut ids = Vec::new();
        for (index, group) in self.node_groups() {
            let base = index * ROWS_PER_GROUP;
            let test = RangeTest::new(range, bounds, group.columns.column(key));
            let mut on_file = None;
            for_each_row_with_labels(group, &[label], read, |row| {
                match test.holds(row, || group.columns.get_at(key, row, read)) {
                    Ok(true) => ids.push(NodeId::new(base + row as u64)),
                    Ok(false) => {}
                    Err(missing) => {
                        on_file.get_or_insert(missing);
                    }
                }
            })?;
            if let Some(missing) = on_file {
                return Err(missing);
            }
        }
        Ok(ids)
    }

    /// About `size` nodes `read` sees with label `label`, spread over the row groups, and whether
    /// they are all of the label's nodes. Each group gives its share of `size` by its rows in the
    /// newest label bitmap, at ranks in a golden-ratio sequence that starts at a point the label
    /// sets, and a picked row counts when `read` sees it and its labels at `read` hold the label. It
    /// reads the groups' counts and the picked rows, never the label's list. A label of at most
    /// `size` rows is read whole. The same nodes for the same data, whoever asks first. Rows that
    /// wait for a reclamation are left out of the counts and the ranks, so the sample is the one
    /// taken after it, whenever it runs.
    pub(super) fn sampled_nodes_with_label(
        &self,
        label: u32,
        size: usize,
        read: Read,
    ) -> std::result::Result<(Vec<NodeId>, bool), Missing> {
        let mut counts: Vec<(u64, usize)> = Vec::new();
        for (index, group) in self.node_groups() {
            let rows = group.label(label)?;
            counts.push((
                index,
                rows.map_or(0, |rows| {
                    rows.count_in(0..rows.words().len() * 64) - group.waiting_in(rows)
                }),
            ));
        }
        let total: usize = counts.iter().map(|(_, count)| count).sum();
        if total <= size {
            return Ok((self.nodes_with_labels_at(&[label], read)?, true));
        }
        const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
        let start = u64::from(label).wrapping_mul(GOLDEN);
        let mut picked = Vec::with_capacity(size + counts.len());
        for (index, count) in counts {
            let Some(group) = self.node_group(index) else {
                continue;
            };
            let Some(rows) = group.label(label)? else {
                continue;
            };
            if count == 0 {
                continue;
            }
            let share = (size * count).div_ceil(total) as u64;
            let count = count as u64;
            let mut ranks: Vec<u64> = (1..=share)
                .map(|i| {
                    let fraction = u128::from(start.wrapping_add(i.wrapping_mul(GOLDEN)));
                    u64::try_from((fraction * u128::from(count)) >> 64).unwrap_or(count - 1)
                })
                .collect();
            ranks.sort_unstable();
            ranks.dedup();
            let base = index * ROWS_PER_GROUP;
            for row in group.without_waiting(rows).rows_at_ranks(&ranks) {
                if group.version(row)?.visible(read)
                    && group
                        .has_label_at(row, label, read)
                        .ok_or_else(|| group.label_missing(label))?
                {
                    picked.push(NodeId::new(base + row as u64));
                }
            }
        }
        Ok((picked, false))
    }

    /// Every node `read` sees, ascending, a word of rows at a time.
    pub(super) fn visible_node_ids(&self, read: Read) -> std::result::Result<Vec<NodeId>, Missing> {
        let mut ids = Vec::new();
        for (index, group) in self.node_groups() {
            let base = index * ROWS_PER_GROUP;
            group.versions()?.for_each_visible_row(read, |row| {
                ids.push(NodeId::new(base + row as u64));
            });
        }
        Ok(ids)
    }

    /// Appends the nodes `read` sees from id `start` to below `end` with at
    /// least one of `label_ids` (every node for `None`), ascending and each
    /// once, until `into` holds `target`: a word of rows at a time, so a page
    /// passes `target` by at most 63. Returns whether it stopped at `target`
    /// before `end`.
    fn node_ids_after(
        &self,
        label_ids: Option<&[u32]>,
        read: Read,
        (start, end): (u64, u64),
        target: usize,
        into: &mut Vec<NodeId>,
    ) -> std::result::Result<bool, Missing> {
        for (&index, group) in self.nodes.range(start / ROWS_PER_GROUP..) {
            debug_assert_eq!(group.index, index, "a node group under another key");
            let base = index * ROWS_PER_GROUP;
            if base >= end {
                break;
            }
            let versions = group.versions()?;
            // The group's rows from `start` to below `end`.
            let from = usize::try_from(start.saturating_sub(base)).unwrap_or(usize::MAX);
            let stop = usize::try_from((end - base).min(ROWS_PER_GROUP)).unwrap_or(usize::MAX);
            let push = |word: usize, mut bits: u64| {
                let first = word * 64;
                if stop - first < 64 {
                    bits &= (1_u64 << (stop - first)) - 1;
                }
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    into.push(NodeId::new(base + (first + bit) as u64));
                }
                if into.len() >= target || first + 64 >= stop {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            };
            match label_ids {
                None => {
                    let words = versions.words().min(stop.div_ceil(64));
                    let _stopped =
                        versions.for_each_visible_word(words, |_| u64::MAX, from, read, push);
                }
                Some(label_ids) => {
                    // Each label's bitmap, fetched once: `None` for a label the group lacks.
                    let mut bitmaps: SmallVec<[Option<&super::bitset::Bitset>; 4]> =
                        SmallVec::new();
                    for label in label_ids {
                        bitmaps.push(group.label(*label)?);
                    }
                    // A row a label chain holds is read at the view, the others
                    // from the newest bitmaps.
                    let chained = group.label_updates.rows().unwrap_or_default();
                    let words = bitmaps
                        .iter()
                        .flatten()
                        .map(|rows| rows.words().len())
                        .chain([chained.words().len()])
                        .max()
                        .unwrap_or(0)
                        .min(stop.div_ceil(64));
                    let asked = |word: usize| {
                        let newest = bitmaps
                            .iter()
                            .flatten()
                            .fold(0, |any, rows| any | rows.word(word));
                        let mut rest = chained.word(word);
                        let mut asked = newest & !rest;
                        while rest != 0 {
                            let bit = rest.trailing_zeros();
                            rest &= rest - 1;
                            let row = word * 64 + bit as usize;
                            // The row's labels at the view, as `has_label_at` reads them.
                            let labelled = match group.label_updates.saved(row, read) {
                                Some(kept) => label_ids
                                    .iter()
                                    .any(|label| kept.binary_search(label).is_ok()),
                                None => bitmaps.iter().flatten().any(|rows| rows.get(row)),
                            };
                            if labelled {
                                asked |= 1 << bit;
                            }
                        }
                        asked
                    };
                    let _stopped = versions.for_each_visible_word(words, asked, from, read, push);
                }
            }
            if into.len() >= target {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Every node row `read` sees whose value of each key of `conditions` `is` the one wanted,
    /// ascending.
    fn nodes_matching_at<T>(
        &self,
        conditions: &[(&str, T)],
        read: Read,
        is: impl Fn(&Value, &T) -> bool,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        // The first chunk on file a condition meets: the read loads it and runs again.
        let mut on_file = None;
        let found = self.node_rows(|versions, group, row| {
            versions.get(row).visible(read)
                && conditions.iter().all(|(key, wanted)| {
                    match self.value_at(&group.columns, row, key, read) {
                        Ok(seen) => seen.is_some_and(|seen| is(&seen, wanted)),
                        Err(missing) => {
                            on_file.get_or_insert(missing);
                            false
                        }
                    }
                })
        })?;
        match on_file {
            Some(missing) => Err(missing),
            None => Ok(found),
        }
    }

    /// Calls `visit` with the values of `read_keys` of each node `read` sees
    /// with label `label` whose `property` lies within the bounds, ascending,
    /// until it breaks: the rows of
    /// [`nodes_with_label_in_range_at`](Self::nodes_with_label_in_range_at),
    /// each key's column looked up once per group and each value read at the
    /// view, a key that is `property` given the value the range read.
    ///
    /// From node row `resume` on, counted across groups, which it moves past
    /// each row it has read: a read run again after a load visits no row
    /// twice, and holds no more than one row's values.
    #[expect(
        clippy::too_many_arguments,
        reason = "the range read's own arguments, and where a run again resumes"
    )]
    fn visit_label_range_at(
        &self,
        label: u32,
        property: &str,
        range: &crate::graph::ValueRange,
        read_keys: &[&str],
        read: Read,
        visit: &mut dyn FnMut(&[Option<Value>]) -> std::ops::ControlFlow<()>,
        resume: &std::cell::Cell<u64>,
    ) -> std::result::Result<(), Missing> {
        use grafeo_common::work::{Work, count};
        let Some(key) = self.keys.get_id(property) else {
            return Ok(());
        };
        let keys: Vec<Option<u32>> = read_keys.iter().map(|key| self.keys.get_id(key)).collect();
        let bounds = range.numbers();
        let mut values: Vec<Option<Value>> = Vec::with_capacity(keys.len());
        let mut stopped = false;
        for (index, group) in self.node_groups() {
            let base = index * ROWS_PER_GROUP;
            if base + ROWS_PER_GROUP <= resume.get() {
                continue;
            }
            // A group without the range's column holds no row in range, but
            // a whole group on file holds no column until it loads.
            let Some(column) = group.columns.column(key) else {
                if group.whole.is_some() {
                    group.versions()?;
                }
                // Nor does a column only the file holds have rows to read
                // before the chunk of the first one loads.
                let mut on_file = Ok(());
                for_each_row_with_labels(group, &[label], read, |row| {
                    if !stopped && on_file.is_ok() && base + row as u64 >= resume.get() {
                        on_file = group.columns.refuse_row(key, row);
                    }
                })?;
                on_file?;
                continue;
            };
            let columns: Vec<Option<&super::column::Column>> = keys
                .iter()
                .map(|read_key| read_key.and_then(|read_key| group.columns.column(read_key)))
                .collect();
            let test = RangeTest::new(range, bounds, Some(column));
            // The rows ascend and only this visit moves `resume`, so the
            // group's rows before it are those before its value now.
            let from = resume.get();
            let mut on_file = None;
            for_each_row_with_labels(group, &[label], read, |row| {
                let at = base + row as u64;
                if stopped || at < from {
                    return;
                }
                // A read counts once it found its chunk: a load between
                // runs counts nothing twice.
                let found = test.value_in(row, || {
                    let found = column.value_at(row, read)?;
                    count(Work::ColumnRead, 1);
                    Ok(found)
                });
                let value = match found {
                    Ok(Some(value)) => value,
                    Ok(None) => {
                        resume.set(at + 1);
                        return;
                    }
                    Err(chunk) => {
                        on_file = Some(group.columns.missing(key, chunk));
                        stopped = true;
                        return;
                    }
                };
                values.clear();
                // The range's value moves to its first key; a repeat copies it.
                let (mut value, mut first) = (Some(value), 0);
                for (read_key, read_column) in keys.iter().zip(&columns) {
                    values.push(match (read_key, read_column) {
                        (Some(read_key), _) if *read_key == key => {
                            if value.is_some() {
                                first = values.len();
                                value.take()
                            } else {
                                values[first].clone()
                            }
                        }
                        (Some(read_key), Some(read_column)) => {
                            match read_column.value_at(row, read) {
                                Ok(value) => {
                                    count(Work::ColumnRead, 1);
                                    value
                                }
                                Err(chunk) => {
                                    on_file = Some(group.columns.missing(*read_key, chunk));
                                    stopped = true;
                                    return;
                                }
                            }
                        }
                        (Some(read_key), None) => {
                            if let Err(missing) = group.columns.refuse_row(*read_key, row) {
                                on_file = Some(missing);
                                stopped = true;
                                return;
                            }
                            None
                        }
                        (None, _) => None,
                    });
                }
                resume.set(at + 1);
                stopped = visit(&values).is_break();
            })?;
            if let Some(missing) = on_file {
                return Err(missing);
            }
            if stopped {
                return Ok(());
            }
        }
        Ok(())
    }

    /// Every node row `read` sees whose `property` lies within the bounds,
    /// ascending, the rows tested a word at a time.
    fn nodes_in_range_at(
        &self,
        property: &str,
        range: &crate::graph::ValueRange,
        read: Read,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        // The key's id once, not per row: no node has a key the store has
        // no id for.
        let Some(key) = self.keys.get_id(property) else {
            return Ok(Vec::new());
        };
        let bounds = range.numbers();
        let mut ids = Vec::new();
        for (index, group) in self.node_groups() {
            let base = index * ROWS_PER_GROUP;
            let test = RangeTest::new(range, bounds, group.columns.column(key));
            let mut on_file = None;
            group.versions()?.for_each_visible_row(read, |row| {
                match test.holds(row, || group.columns.get_at(key, row, read)) {
                    Ok(true) => ids.push(NodeId::new(base + row as u64)),
                    Ok(false) => {}
                    Err(missing) => {
                        on_file.get_or_insert(missing);
                    }
                }
            });
            if let Some(missing) = on_file {
                return Err(missing);
            }
        }
        Ok(ids)
    }

    /// Every node row, ascending, that `keep` accepts.
    fn node_rows(
        &self,
        mut keep: impl FnMut(&super::versions::Versions, &super::NodeGroup, usize) -> bool,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        let mut ids = Vec::new();
        for (index, group) in self.node_groups() {
            let versions = group.versions()?;
            for (row, _) in versions.rows() {
                if keep(versions, group, row) {
                    ids.push(NodeId::new(index * ROWS_PER_GROUP + row as u64));
                }
            }
        }
        Ok(ids)
    }

    /// A node's entries in `direction`, of one of the edge type ids or of
    /// all (`None`), as (other node, edge), outgoing ones first: each kept
    /// direction's sorted list, then its delta; without the incoming edges
    /// kept, the incoming ones from the edge table, by edge id. One type
    /// reads one slice of each sorted list.
    fn entries_in(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: Option<&[u32]>,
    ) -> std::result::Result<Vec<(NodeId, EdgeId)>, Missing> {
        let Some((group, row)) = self.node(node.as_u64())? else {
            return Ok(Vec::new());
        };
        let directions: &[bool] = match direction {
            Direction::Outgoing => &[true],
            Direction::Incoming => &[false],
            Direction::Both => &[true, false],
        };
        let pair = |adjacent: Adjacent| (NodeId::new(adjacent.other), EdgeId::new(adjacent.edge));
        let wanted = |adjacent: &Adjacent| {
            edge_types.is_none_or(|types| types.contains(&adjacent.edge_type))
        };
        let mut entries = Vec::new();
        for &outgoing in directions {
            if outgoing || self.keeps_incoming() {
                let adjacency = group.adjacency(outgoing)?;
                match edge_types {
                    None => entries.extend(adjacency.of(row).map(pair)),
                    Some(&[edge_type]) => {
                        entries.extend(adjacency.of_type(row, edge_type).map(pair));
                    }
                    Some(_) => entries.extend(adjacency.of(row).filter(wanted).map(pair)),
                }
            } else {
                entries.extend(
                    self.incoming_by_scan(node.as_u64())?
                        .filter(wanted)
                        .map(pair),
                );
            }
        }
        Ok(entries)
    }

    /// A node's adjacency entries, as (other node, edge): each direction's
    /// sorted list, then its delta (see [`entries_in`](Self::entries_in)).
    pub(super) fn adjacency(
        &self,
        node: NodeId,
        direction: Direction,
    ) -> std::result::Result<Vec<(NodeId, EdgeId)>, Missing> {
        self.entries_in(node, direction, None)
    }

    /// Calls `seen` with each edge of `node` in `direction`, of one of the
    /// edge type ids or of all (`None`), that `read` sees, as (other node,
    /// edge), in the order of [`entries_in`](Self::entries_in); `Both` lists
    /// a self-loop once, as outgoing (its incoming entry is the same edge).
    /// Nothing for a node `read` does not see. No list is built: a count or
    /// a collect reads the adjacency once.
    ///
    /// The other end of an edge `read` sees is one it sees too, by
    /// construction: an edge's create needs both ends where its writer reads
    /// them, the engine's claims let no transaction commit an edge to a node
    /// a concurrent one deletes (first writer wins, and at commit), a delete
    /// of a node with an edge its writer sees is refused, and no checkpoint
    /// writes an edge without its ends (a load of one part does not check
    /// that; [`check_lpg_section`](super::section::check_lpg_section) does).
    /// So no end is checked here.
    fn each_seen(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: Option<&[u32]>,
        read: Read,
        mut seen: impl FnMut(NodeId, EdgeId),
    ) -> std::result::Result<(), Missing> {
        let raw = node.as_u64();
        let Some((group, row)) = self.node_seen(raw, read)? else {
            return Ok(());
        };
        let both = direction == Direction::Both;
        let mut visit = |adjacent: Adjacent, outgoing: bool| -> std::result::Result<(), Missing> {
            let self_loop = adjacent.other == raw;
            if (both && !outgoing && self_loop)
                || edge_types.is_some_and(|types| !types.contains(&adjacent.edge_type))
            {
                return Ok(());
            }
            if self.edge_visible(adjacent.edge, read)? {
                seen(NodeId::new(adjacent.other), EdgeId::new(adjacent.edge));
            }
            Ok(())
        };
        let directions: &[bool] = match direction {
            Direction::Outgoing => &[true],
            Direction::Incoming => &[false],
            Direction::Both => &[true, false],
        };
        for &outgoing in directions {
            if outgoing || self.keeps_incoming() {
                let adjacency = group.adjacency(outgoing)?;
                match edge_types {
                    Some(&[edge_type]) => adjacency
                        .of_type(row, edge_type)
                        .try_for_each(|adjacent| visit(adjacent, outgoing))?,
                    _ => adjacency
                        .of(row)
                        .try_for_each(|adjacent| visit(adjacent, outgoing))?,
                }
            } else {
                self.incoming_by_scan(raw)?
                    .try_for_each(|adjacent| visit(adjacent, outgoing))?;
            }
        }
        Ok(())
    }

    /// Whether `read` sees an edge [`each_seen`](Self::each_seen) would
    /// give, stopping at the first.
    fn any_seen(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: Option<&[u32]>,
        read: Read,
    ) -> std::result::Result<bool, Missing> {
        self.seen_until(node, direction, edge_types, read, |_| true)
    }

    /// Gives the other end of each edge [`each_seen`](Self::each_seen) would give to `stop`,
    /// until it answers true: whether it did.
    fn seen_until(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: Option<&[u32]>,
        read: Read,
        mut stop: impl FnMut(NodeId) -> bool,
    ) -> std::result::Result<bool, Missing> {
        let raw = node.as_u64();
        let Some((group, row)) = self.node_seen(raw, read)? else {
            return Ok(false);
        };
        let both = direction == Direction::Both;
        // Whether an entry counts and `stop` answers true for its other end.
        let mut stops =
            |adjacent: Adjacent, outgoing: bool| -> std::result::Result<bool, Missing> {
                let self_loop = adjacent.other == raw;
                if (both && !outgoing && self_loop)
                    || edge_types.is_some_and(|types| !types.contains(&adjacent.edge_type))
                {
                    return Ok(false);
                }
                Ok(self.edge_visible(adjacent.edge, read)? && stop(NodeId::new(adjacent.other)))
            };
        let directions: &[bool] = match direction {
            Direction::Outgoing => &[true],
            Direction::Incoming => &[false],
            Direction::Both => &[true, false],
        };
        for &outgoing in directions {
            if outgoing || self.keeps_incoming() {
                let adjacency = group.adjacency(outgoing)?;
                // The first entry that stops, or the first part on file.
                let first = match edge_types {
                    Some(&[edge_type]) => adjacency
                        .of_type(row, edge_type)
                        .map(|adjacent| stops(adjacent, outgoing))
                        .find(|stopped| !matches!(stopped, Ok(false))),
                    _ => adjacency
                        .of(row)
                        .map(|adjacent| stops(adjacent, outgoing))
                        .find(|stopped| !matches!(stopped, Ok(false))),
                };
                if first.transpose()?.is_some() {
                    return Ok(true);
                }
            } else {
                for adjacent in self.incoming_by_scan(raw)? {
                    if stops(adjacent, outgoing)? {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// The most edges [`each_seen`](Self::each_seen) can give, without going through them:
    /// the entries of the lists it reads, removed and unseen ones among them, and `Both` counts
    /// a self-loop twice. `None` when it would scan for the incoming edges this store does not
    /// keep.
    fn entries_at_most(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: Option<&[u32]>,
        read: Read,
    ) -> std::result::Result<Option<usize>, Missing> {
        let Some((group, row)) = self.node_seen(node.as_u64(), read)? else {
            return Ok(Some(0));
        };
        let directions: &[bool] = match direction {
            Direction::Outgoing => &[true],
            Direction::Incoming => &[false],
            Direction::Both => &[true, false],
        };
        let mut entries = 0;
        for &outgoing in directions {
            if !(outgoing || self.keeps_incoming()) {
                return Ok(None);
            }
            let adjacency = group.adjacency(outgoing)?;
            entries += match edge_types {
                None => adjacency.entries_of(row),
                Some(types) => {
                    let sorted: usize = adjacency
                        .runs_of(row)
                        .filter(|run| types.contains(&run[0].edge_type))
                        .map(<[Adjacent]>::len)
                        .sum();
                    let delta = adjacency.delta_of(row).iter();
                    sorted
                        + delta
                            .filter(|adjacent| types.contains(&adjacent.edge_type))
                            .count()
                }
            };
        }
        Ok(Some(entries))
    }

    /// The type ids of `types`, the names the store has an edge type of;
    /// `None` for every type (no names). Empty when it has none of them.
    pub(super) fn type_ids(&self, types: &[ArcStr]) -> Option<SmallVec<[u32; 4]>> {
        (!types.is_empty()).then(|| {
            types
                .iter()
                .filter_map(|name| self.edge_types.get_id(name))
                .collect()
        })
    }

    /// The type ids of `filter`'s names in store `store`, as [`type_ids`](Self::type_ids)
    /// gives them: from the filter's resolved form while it is this store's at the
    /// dictionary's stamp, resolved again (and kept) otherwise, so a type created since or
    /// a filter another store resolved reads this store's ids.
    fn filter_ids<'f>(
        &self,
        store: StoreIdentity,
        filter: &'f mut EdgeTypeFilter,
    ) -> Option<&'f [u32]> {
        if filter.names().is_empty() {
            return None;
        }
        let stamp = self.edge_types.stamp();
        let held = filter
            .resolved
            .as_ref()
            .is_some_and(|resolved| resolved.store == store.0 && resolved.stamp == stamp);
        if !held {
            filter.resolved = Some(ResolvedEdgeTypes {
                store: store.0,
                stamp,
                ids: self.type_ids(filter.names()).unwrap_or_default(),
            });
        }
        filter
            .resolved
            .as_ref()
            .map(|resolved| resolved.ids.as_slice())
    }

    /// The other ends of the first `limit` of the edges [`edges_seen`](Self::edges_seen)
    /// lists, reading no further.
    pub(super) fn first_ends_seen(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        limit: usize,
        read: Read,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        let ids = self.type_ids(types);
        let mut ends = Vec::new();
        if limit == 0 || ids.as_ref().is_some_and(SmallVec::is_empty) {
            return Ok(ends);
        }
        self.seen_until(node, direction, ids.as_deref(), read, |end| {
            ends.push(end);
            ends.len() >= limit
        })?;
        Ok(ends)
    }

    /// [`entries_at_most`](Self::entries_at_most) of `types` (every type when empty).
    pub(super) fn entries_of_types_at_most(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        read: Read,
    ) -> std::result::Result<Option<usize>, Missing> {
        let ids = self.type_ids(types);
        if ids.as_ref().is_some_and(SmallVec::is_empty) {
            return Ok(Some(0));
        }
        self.entries_at_most(node, direction, ids.as_deref(), read)
    }

    /// The edges of `node` in `direction` of one of `types` (every type
    /// when empty) that `read` sees, as (other node, edge); `Both` lists a
    /// self-loop once. Empty for a node `read` does not see, and for types
    /// the store has no edge of.
    fn edges_seen(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        read: Read,
    ) -> std::result::Result<Vec<(NodeId, EdgeId)>, Missing> {
        self.edges_of(node, direction, self.type_ids(types).as_deref(), read)
    }

    /// [`edges_seen`](Self::edges_seen) of the type ids `ids` (every type for `None`).
    fn edges_of(
        &self,
        node: NodeId,
        direction: Direction,
        ids: Option<&[u32]>,
        read: Read,
    ) -> std::result::Result<Vec<(NodeId, EdgeId)>, Missing> {
        grafeo_common::work::count(grafeo_common::work::Work::AdjacencyRead, 1);
        if ids.is_some_and(<[u32]>::is_empty) {
            return Ok(Vec::new());
        }
        if ids.is_none()
            && let Some((group, row, outgoing)) = self.kept_direction(node, direction, read)?
        {
            let adjacency = group.adjacency(outgoing)?;
            let mut edges = Vec::new();
            for adjacent in adjacency.of(row) {
                if self.edge_visible(adjacent.edge, read)? {
                    edges.push((NodeId::new(adjacent.other), EdgeId::new(adjacent.edge)));
                }
            }
            return Ok(edges);
        }
        if ids.is_none() && direction == Direction::Incoming && !self.keeps_incoming() {
            let mut edges = Vec::new();
            self.each_incoming_by_scan(node, read, |other, edge| edges.push((other, edge)))?;
            return Ok(edges);
        }
        let mut edges = Vec::new();
        self.each_seen(node, direction, ids, read, |other, edge| {
            edges.push((other, edge));
        })?;
        Ok(edges)
    }

    /// The adjacency a hop reads for an intersection, one per way it goes; a `Both`
    /// lists a self-loop once, going out. `None` when `read` does not see the node.
    fn hop_sides<'a>(
        &'a self,
        hop: &HopIds<'a>,
        read: Read,
    ) -> std::result::Result<Option<HopSides<'a>>, Missing> {
        let Some((group, row)) = self.node_seen(hop.node.as_u64(), read)? else {
            return Ok(None);
        };
        let ways: &[bool] = match hop.direction {
            Direction::Outgoing => &[true],
            Direction::Incoming => &[false],
            Direction::Both => &[true, false],
        };
        let mut sides = SmallVec::new();
        for &outgoing in ways {
            sides.push(HopSide {
                adjacency: group.adjacency(outgoing)?,
                row,
                skips_self_loops: hop.direction == Direction::Both && !outgoing,
            });
        }
        Ok(Some(HopSides {
            sides,
            ids: hop.ids,
            node: hop.node.as_u64(),
        }))
    }

    /// [`GraphStore::common_edges`] on the lists where they lie: each pair of sorted
    /// runs gallops from the shorter, and a delta is searched entry by entry. `None`
    /// when the store keeps no list of a way a hop goes. A node `read` does not see
    /// has no edges.
    fn common_edges_seen(
        &self,
        near: &HopFrom<'_>,
        far: &HopFrom<'_>,
        read: Read,
    ) -> std::result::Result<Option<(Vec<CommonEdge>, usize)>, Missing> {
        let (near_ids, far_ids) = (
            self.type_ids(near.edge_types),
            self.type_ids(far.edge_types),
        );
        self.common_edges_of(
            &HopIds {
                node: near.node,
                direction: near.direction,
                ids: near_ids.as_deref(),
            },
            &HopIds {
                node: far.node,
                direction: far.direction,
                ids: far_ids.as_deref(),
            },
            read,
        )
    }

    /// [`common_edges_seen`](Self::common_edges_seen) of hops whose types are ids.
    fn common_edges_of(
        &self,
        near: &HopIds<'_>,
        far: &HopIds<'_>,
        read: Read,
    ) -> std::result::Result<Option<(Vec<CommonEdge>, usize)>, Missing> {
        grafeo_common::work::count(grafeo_common::work::Work::AdjacencyRead, 2);
        let kept = |hop: &HopIds<'_>| hop.direction == Direction::Outgoing || self.keeps_incoming();
        if !kept(near) || !kept(far) {
            return Ok(None);
        }
        let (Some(near_sides), Some(far_sides)) =
            (self.hop_sides(near, read)?, self.hop_sides(far, read)?)
        else {
            return Ok(Some((Vec::new(), 0)));
        };
        // A very short list against a hub's delta, which only a walk can search: the far
        // ends' own lists, usually short, say it sooner. Near 4 entries the two are level.
        if near_sides.entries() < FEW_ENTRIES && far_sides.delta_entries() >= LONG_DELTA {
            return Ok(Some(self.common_edges_by_far_ends(
                &near_sides,
                far,
                read,
                false,
            )?));
        }
        if far_sides.entries() < FEW_ENTRIES && near_sides.delta_entries() >= LONG_DELTA {
            return Ok(Some(
                self.common_edges_by_far_ends(&far_sides, near, read, true)?,
            ));
        }
        let mut common = Vec::new();
        let mut probes = 0;
        // The first part on file a visibility test met: the answer is then dropped.
        let mut met = None;
        let mut visible = |edge: u64| {
            self.edge_visible(edge, read).unwrap_or_else(|missing| {
                met.get_or_insert(missing);
                false
            })
        };
        let mut pair = |near_entry: &Adjacent,
                        far_entry: &Adjacent,
                        near_side: &HopSide<'_>,
                        far_side: &HopSide<'_>| {
            if near_sides.keeps(near_entry, near_side)
                && far_sides.keeps(far_entry, far_side)
                && visible(near_entry.edge)
                && visible(far_entry.edge)
            {
                common.push(CommonEdge {
                    node: NodeId::new(near_entry.other),
                    near_edge: EdgeId::new(near_entry.edge),
                    far_edge: EdgeId::new(far_entry.edge),
                });
            }
        };
        for near_side in &near_sides.sides {
            for far_side in &far_sides.sides {
                for near_run in near_sides.runs(near_side) {
                    for far_run in far_sides.runs(far_side) {
                        probes += intersect_runs(near_run, far_run, &mut |a, b| {
                            pair(a, b, near_side, far_side);
                        });
                    }
                }
                // A delta against the other side's runs and delta.
                let near_delta = near_side.adjacency.delta_of(near_side.row);
                let far_delta = far_side.adjacency.delta_of(far_side.row);
                for far_run in far_sides.runs(far_side) {
                    probes += intersect_run_with_delta(far_run, near_delta, &mut |far, near| {
                        pair(near, far, near_side, far_side);
                    });
                }
                for near_run in near_sides.runs(near_side) {
                    probes += intersect_run_with_delta(near_run, far_delta, &mut |near, far| {
                        pair(near, far, near_side, far_side);
                    });
                }
                probes += near_delta.len() * far_delta.len();
                for near_entry in near_delta {
                    for far_entry in far_delta
                        .iter()
                        .filter(|entry| entry.other == near_entry.other)
                    {
                        pair(near_entry, far_entry, near_side, far_side);
                    }
                }
            }
        }
        if let Some(missing) = met {
            return Err(missing);
        }
        common.sort_unstable();
        Ok(Some((common, probes)))
    }

    /// [`common_edges_seen`](Self::common_edges_seen) from the entries of `short`, each
    /// far end asked for its edges to `other`'s node: `flipped` when `short` is the far
    /// hop of the two.
    fn common_edges_by_far_ends(
        &self,
        short: &HopSides<'_>,
        other: &HopIds<'_>,
        read: Read,
        flipped: bool,
    ) -> std::result::Result<(Vec<CommonEdge>, usize), Missing> {
        let back = match other.direction {
            Direction::Outgoing => Direction::Incoming,
            Direction::Incoming => Direction::Outgoing,
            Direction::Both => Direction::Both,
        };
        let mut common = Vec::new();
        let mut probes = 0;
        for side in &short.sides {
            for entry in side.adjacency.of(side.row) {
                probes += 1;
                if !short.keeps(&entry, side) || !self.edge_visible(entry.edge, read)? {
                    continue;
                }
                let node = NodeId::new(entry.other);
                let edges = self.edges_between_of(node, other.node, back, other.ids, read)?;
                probes += edges.len();
                for edge in edges {
                    let own = EdgeId::new(entry.edge);
                    let (near_edge, far_edge) = if flipped { (edge, own) } else { (own, edge) };
                    common.push(CommonEdge {
                        node,
                        near_edge,
                        far_edge,
                    });
                }
            }
        }
        common.sort_unstable();
        Ok((common, probes))
    }

    /// The edges [`edges_seen`](Self::edges_seen) lists for `node` whose other
    /// end is `other`, in its order, from a search of each adjacency it keeps.
    fn edges_between_seen(
        &self,
        node: NodeId,
        other: NodeId,
        direction: Direction,
        types: &[ArcStr],
        read: Read,
    ) -> std::result::Result<Vec<EdgeId>, Missing> {
        self.edges_between_of(
            node,
            other,
            direction,
            self.type_ids(types).as_deref(),
            read,
        )
    }

    /// [`edges_between_seen`](Self::edges_between_seen) of the type ids `ids` (every type
    /// for `None`).
    fn edges_between_of(
        &self,
        node: NodeId,
        other: NodeId,
        direction: Direction,
        ids: Option<&[u32]>,
        read: Read,
    ) -> std::result::Result<Vec<EdgeId>, Missing> {
        if direction != Direction::Outgoing && !self.keeps_incoming() {
            let mut edges = self.edges_of(node, direction, ids, read)?;
            edges.retain(|(end, _)| *end == other);
            return Ok(edges.into_iter().map(|(_, edge)| edge).collect());
        }
        if ids.is_some_and(<[u32]>::is_empty) {
            return Ok(Vec::new());
        }
        let (raw, target) = (node.as_u64(), other.as_u64());
        let Some((group, row)) = self.node_seen(raw, read)? else {
            return Ok(Vec::new());
        };
        // One way and one type, the far end's list holds the same edges in the same
        // order (by edge, the type's other end being fixed): the shorter is read,
        // as a hub's delta is searched entry by entry.
        if direction != Direction::Both
            && self.keeps_incoming()
            && ids.is_some_and(|ids| ids.len() == 1)
            && let Some((far_group, far_row)) = self.node_seen(target, read)?
        {
            let outgoing = direction == Direction::Outgoing;
            let near_entries = group.adjacency(outgoing)?.entries_of(row);
            let far_adjacency = far_group.adjacency(!outgoing)?;
            if far_adjacency.entries_of(far_row) < near_entries {
                let mut edges: Vec<EdgeId> = Vec::new();
                for adjacent in far_adjacency.to_other(far_row, raw) {
                    if ids.is_none_or(|ids| ids.contains(&adjacent.edge_type))
                        && self.edge_visible(adjacent.edge, read)?
                    {
                        edges.push(EdgeId::new(adjacent.edge));
                    }
                }
                edges.sort_unstable();
                return Ok(edges);
            }
        }
        let directions: &[bool] = match direction {
            Direction::Outgoing => &[true],
            Direction::Incoming => &[false],
            Direction::Both => &[true, false],
        };
        let mut edges = Vec::new();
        for &outgoing in directions {
            // A self-loop is listed once, going out, when both ways are read.
            if direction == Direction::Both && !outgoing && raw == target {
                continue;
            }
            for adjacent in group.adjacency(outgoing)?.to_other(row, target) {
                if ids.is_none_or(|ids| ids.contains(&adjacent.edge_type))
                    && self.edge_visible(adjacent.edge, read)?
                {
                    edges.push(EdgeId::new(adjacent.edge));
                }
            }
        }
        Ok(edges)
    }

    /// How many edges [`edges_seen`](Self::edges_seen) lists for `node` in
    /// `direction` of every type, counted without the list.
    fn degree_seen(
        &self,
        node: NodeId,
        direction: Direction,
        read: Read,
    ) -> std::result::Result<usize, Missing> {
        let mut count = 0;
        if let Some((group, row, outgoing)) = self.kept_direction(node, direction, read)? {
            // Each edge group's versions part is checked once, not per edge:
            // a node's edges mostly share a few groups.
            let mut last = None;
            for adjacent in group.adjacency(outgoing)?.of(row) {
                grafeo_common::work::count(grafeo_common::work::Work::RowGroupLookup, 1);
                let (index, edge_row) = locate(adjacent.edge);
                let versions = match last {
                    Some((at, versions)) if at == index => versions,
                    _ => {
                        let versions = self
                            .edge_group(index)
                            .map(super::EdgeGroup::versions)
                            .transpose()?;
                        last = Some((index, versions));
                        versions
                    }
                };
                count +=
                    usize::from(versions.is_some_and(|versions| versions.visible(edge_row, read)));
            }
            return Ok(count);
        }
        if direction == Direction::Incoming && !self.keeps_incoming() {
            self.each_incoming_by_scan(node, read, |_, _| count += 1)?;
            return Ok(count);
        }
        self.each_seen(node, direction, None, read, |_, _| count += 1)?;
        Ok(count)
    }

    /// How many edges [`each_seen`](Self::each_seen) gives for `node` in
    /// `direction` of the edge type ids (all for `None`) whose other end has
    /// every label id of `end_labels` as `read` sees it, counted without the
    /// list.
    pub(super) fn count_seen(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: Option<&[u32]>,
        end_labels: &[u32],
        read: Read,
    ) -> std::result::Result<usize, Missing> {
        if edge_types.is_none() && end_labels.is_empty() {
            return self.degree_seen(node, direction, read);
        }
        // Whether `other` has every label of `end_labels` as `read` sees it.
        let labelled = |other: NodeId| -> std::result::Result<bool, Missing> {
            let Some((group, row)) = self.node(other.as_u64())? else {
                return Ok(false);
            };
            if !group.version(row)?.visible(read) {
                return Ok(false);
            }
            for &label in end_labels {
                if !group
                    .has_label_at(row, label, read)
                    .ok_or_else(|| group.label_missing(label))?
                {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        let (mut count, mut met) = (0, None);
        self.each_seen(node, direction, edge_types, read, |other, _| {
            if met.is_some() {
                return;
            }
            if end_labels.is_empty() {
                count += 1;
                return;
            }
            match labelled(other) {
                Ok(labelled) => count += usize::from(labelled),
                Err(missing) => met = Some(missing),
            }
        })?;
        if let Some(missing) = met {
            return Err(missing);
        }
        Ok(count)
    }

    /// The other ends of the edges [`edges_seen`](Self::edges_seen) lists
    /// for `node` in `direction` of every type, in its order.
    fn neighbors_seen(
        &self,
        node: NodeId,
        direction: Direction,
        read: Read,
    ) -> std::result::Result<Vec<NodeId>, Missing> {
        let mut nodes = Vec::new();
        self.each_seen(node, direction, None, read, |other, _| nodes.push(other))?;
        Ok(nodes)
    }

    /// How many edges a committed reader or transaction `read` sees: what
    /// the edges of every node it sees add up to, from their sources (their
    /// ends are seen too, see [`each_seen`](Self::each_seen)).
    fn edges_seen_count(&self, read: Read) -> std::result::Result<usize, Missing> {
        let mut count = 0;
        for (_, group) in self.edge_groups() {
            count += group.versions()?.count_visible(read);
        }
        Ok(count)
    }

    /// Calls `seen` with each edge into `node` that `read` sees, as (source,
    /// edge), by edge id, for a store that keeps no incoming adjacency: a
    /// plain loop over each edge group's target column, the version read in
    /// the edge's own group. Nothing for a node `read` does not see.
    fn each_incoming_by_scan(
        &self,
        node: NodeId,
        read: Read,
        mut seen: impl FnMut(NodeId, EdgeId),
    ) -> std::result::Result<(), Missing> {
        let raw = node.as_u64();
        if self.node_seen(raw, read)?.is_none() {
            return Ok(());
        }
        for (index, group) in self.edge_groups() {
            let base = index * ROWS_PER_GROUP;
            let (versions, ends) = (group.versions()?, group.all_ends()?);
            for (first, page) in ends.dst.pages() {
                // Most entries point elsewhere: a block is passed over on one test of all its
                // entries, a branch-free fold per chunk of 16, which the compiler may vectorise.
                for (block, entries) in page.chunks(SCAN_BLOCK).enumerate() {
                    if entries
                        .iter()
                        .fold(0_u8, |any, &dst| any | u8::from(dst == raw))
                        == 0
                    {
                        continue;
                    }
                    for (offset, &dst) in entries.iter().enumerate() {
                        let row = first + block * SCAN_BLOCK + offset;
                        if dst == raw && versions.visible(row, read) {
                            seen(
                                NodeId::new(*ends.src.at(row)),
                                EdgeId::new(base + row as u64),
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// For a read of one direction of `node` whose adjacency the store keeps
    /// (outgoing, or incoming with the incoming edges kept): the node's group
    /// and row, if `read` sees it, and whether the direction is outgoing.
    /// `None` for both directions and for incoming edges read from the edge
    /// table, which take the general path. A read of the one direction is a
    /// plain loop over the node's adjacency.
    #[expect(
        clippy::inline_always,
        reason = "Callgrind (#713 p1, store_apply rows): not inlined, its Result with a Missing returns through memory, and the point reads (read_node_property, read_node, expand, in_degree) cost 3 to 20% more"
    )]
    #[inline(always)]
    fn kept_direction(
        &self,
        node: NodeId,
        direction: Direction,
        read: Read,
    ) -> std::result::Result<Option<(&super::NodeGroup, usize, bool)>, Missing> {
        let outgoing = match direction {
            Direction::Outgoing => true,
            Direction::Incoming if self.keeps_incoming() => false,
            Direction::Incoming | Direction::Both => return Ok(None),
        };
        Ok(self
            .node_seen(node.as_u64(), read)?
            .map(|(group, row)| (group, row, outgoing)))
    }

    /// Whether some node's or edge's (`nodes` false) column of `property`
    /// may hold a value that meets `op value`: by the zone maps of the hot
    /// columns (every value they held, so every version a reader may see),
    /// and always for a column still cold or a key no row group has. Sets
    /// `stale` when the row group that decided it has a bound with a stale
    /// side, which a collect rebuilds (`stale_bounds`).
    fn might_match(
        &self,
        nodes: bool,
        property: &PropertyKey,
        op: CompareOp,
        value: &Value,
        stale: &mut bool,
    ) -> bool {
        // A key no row group has a column of might match, as for a store
        // without zone maps (the planner keeps the filter).
        let Some(key) = self.keys.get_id(property.as_str()) else {
            return true;
        };
        let mut held = false;
        let mut matches = |columns: Option<&Columns>| {
            let Some(columns) = columns else {
                return true;
            };
            match columns.might_match(key, op, value) {
                Some(true) => {
                    *stale = columns.has_stale_bound(key);
                    true
                }
                Some(false) => {
                    held = true;
                    false
                }
                None => false,
            }
        };
        let matched = if nodes {
            self.nodes
                .values()
                .any(|group| matches(group.known_columns()))
        } else {
            self.edges
                .values()
                .any(|group| matches(group.known_columns()))
        };
        matched || !held
    }

    /// Whether every value the nodes' (`nodes` true) or edges' column of
    /// `property` holds is of `kind`'s kind or a null, by the zone maps of the
    /// hot columns and of the cold chunks. `None` when a part of the column
    /// keeps no bounds. A key no row group has a column of holds nothing, so
    /// it holds only `kind` vacuously. Sets `stale` as
    /// [`might_match`](Self::might_match) does.
    fn column_holds_only_kind(
        &self,
        nodes: bool,
        property: &PropertyKey,
        kind: crate::execution::operators::value_utils::ValueKinds,
        stale: &mut bool,
    ) -> Option<bool> {
        let Some(key) = self.keys.get_id(property.as_str()) else {
            return Some(true);
        };
        // What the first row group not known to hold `kind` alone says.
        let mut undecided = |columns: Option<&Columns>| {
            let Some(columns) = columns else {
                return Some(None);
            };
            match columns.holds_only_kind(key, kind) {
                Some(true) => None,
                Some(false) => Some(Some(false)),
                None => {
                    *stale = columns.has_stale_bound(key);
                    Some(None)
                }
            }
        };
        let found = if nodes {
            self.nodes
                .values()
                .find_map(|group| undecided(group.known_columns()))
        } else {
            self.edges
                .values()
                .find_map(|group| undecided(group.known_columns()))
        };
        found.unwrap_or(Some(true))
    }

    fn statistics(&self) -> Statistics {
        let mut statistics = Statistics::new();
        statistics.total_nodes = size(self.counts.nodes) as u64;
        statistics.total_edges = size(self.counts.edges) as u64;
        #[expect(
            clippy::cast_precision_loss,
            reason = "an estimate of the average degree, as LpgStore computes it"
        )]
        let average_degree = if statistics.total_nodes > 0 {
            statistics.total_edges as f64 / statistics.total_nodes as f64
        } else {
            0.0
        };
        for (id, name) in self.labels.iter() {
            let count = self.counts.labels.get(id as usize).copied().unwrap_or(0);
            if count > 0 {
                statistics.update_label(
                    name.as_str(),
                    LabelStatistics::new(size(count) as u64)
                        .with_degrees(average_degree, average_degree),
                );
            }
        }
        for (id, name) in self.edge_types.iter() {
            let count = self
                .counts
                .edge_types
                .get(id as usize)
                .copied()
                .unwrap_or(0);
            if count > 0 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "an estimate of the average degree, as LpgStore computes it"
                )]
                let degree = if statistics.total_nodes > 0 {
                    count as f64 / statistics.total_nodes as f64
                } else {
                    0.0
                };
                statistics.update_edge_type(
                    name.as_str(),
                    EdgeTypeStatistics::new(size(count) as u64, degree, degree),
                );
            }
        }
        statistics
    }
}

/// Reads the row of each id behind those `rows` holds already: a read that met a part on file goes
/// on with the row that met it.
fn read_rest<Id, Row>(
    ids: &[Id],
    rows: &mut Vec<Row>,
    mut read: impl FnMut(&Id) -> std::result::Result<Row, Missing>,
) -> std::result::Result<(), Missing> {
    for id in &ids[rows.len()..] {
        rows.push(read(id)?);
    }
    Ok(())
}

/// The reads at a view: existence from the rows' versions, values and
/// labels from the columns and bitmaps and their update chains, lookups
/// through a property index from its entries of every version, each one
/// read again at the view (`index`). Each read runs through
/// `RowGroupStore::read_with`, which fails it when it meets a part on file.
impl GraphStore for RowGroupStore {
    fn node(&self, id: NodeId, view: ReadView) -> Result<Option<Node>> {
        self.read_with(|inner| inner.read_node(id.as_u64(), Read::view(view)))
    }

    fn edge(&self, id: EdgeId, view: ReadView) -> Result<Option<Edge>> {
        self.read_with(|inner| inner.read_edge(id.as_u64(), Read::view(view)))
    }

    fn is_node_visible(&self, id: NodeId, view: ReadView) -> Result<bool> {
        self.read_with(|inner| inner.node_visible(id.as_u64(), Read::view(view)))
    }

    fn is_edge_visible(&self, id: EdgeId, view: ReadView) -> Result<bool> {
        self.read_with(|inner| inner.edge_visible(id.as_u64(), Read::view(view)))
    }

    fn filter_visible_node_ids(&self, ids: &[NodeId], view: ReadView) -> Result<Vec<NodeId>> {
        let read = Read::view(view);
        self.read_with(|inner| inner.seen_node_ids(ids, read))
    }

    fn node_property(&self, id: NodeId, key: &str, view: ReadView) -> Result<Option<Value>> {
        self.read_with(|inner| inner.node_value_at(id.as_u64(), key, Read::view(view)))
    }

    fn edge_property(&self, id: EdgeId, key: &str, view: ReadView) -> Result<Option<Value>> {
        self.read_with(|inner| inner.edge_value_at(id.as_u64(), key, Read::view(view)))
    }

    fn node_labels(&self, id: NodeId, view: ReadView) -> Result<Option<Labels>> {
        let read = Read::view(view);
        self.read_with(|inner| {
            let Some((group, row)) = inner.node(id.as_u64())? else {
                return Ok(None);
            };
            if !group.version(row)?.visible(read) {
                return Ok(None);
            }
            Ok(Some(inner.label_names(&group.labels_at(row, read)?)))
        })
    }

    fn node_label_mask(&self, id: NodeId, view: ReadView) -> Result<Option<u64>> {
        let read = Read::view(view);
        self.read_with(|inner| {
            let Some((group, row)) = inner.node(id.as_u64())? else {
                return Ok(None);
            };
            if !group.version(row)?.visible(read) {
                return Ok(None);
            }
            group.label_mask_at(row, read)
        })
    }

    fn label_mask_names(&self, mask: u64) -> Result<Labels> {
        let ids: Vec<u32> = (0..64).filter(|bit| mask & (1 << bit) != 0).collect();
        let mut names = self.inner.read().label_names(&ids);
        names.sort();
        Ok(names)
    }

    fn node_has_label(&self, id: NodeId, label: &str, view: ReadView) -> Result<Option<bool>> {
        let read = Read::view(view);
        self.read_with(|inner| {
            let Some((group, row)) = inner.node(id.as_u64())? else {
                return Ok(None);
            };
            if !group.version(row)?.visible(read) {
                return Ok(None);
            }
            Ok(Some(match inner.label_id(label) {
                Some(label) => group
                    .has_label_at(row, label, read)
                    .ok_or_else(|| group.label_missing(label))?,
                None => false,
            }))
        })
    }

    fn edge_type(&self, id: EdgeId, view: ReadView) -> Result<Option<ArcStr>> {
        self.read_with(|inner| {
            let Some((group, row)) = inner.edge_seen(id.as_u64(), Read::view(view))? else {
                return Ok(None);
            };
            let (_, _, edge_type) = group.ends(row)?;
            Ok(inner.edge_types.get_name(edge_type).cloned())
        })
    }

    fn edge_ends(&self, id: EdgeId, view: ReadView) -> Result<Option<(NodeId, NodeId)>> {
        self.read_with(|inner| {
            let Some((group, row)) = inner.edge_seen(id.as_u64(), Read::view(view))? else {
                return Ok(None);
            };
            let (start, end, _) = group.ends(row)?;
            Ok(Some((NodeId::new(start), NodeId::new(end))))
        })
    }

    fn node_property_batch(
        &self,
        ids: &[NodeId],
        key: &PropertyKey,
        view: ReadView,
    ) -> Result<Vec<Option<Value>>> {
        let mut values = Vec::with_capacity(ids.len());
        self.node_property_batch_into(ids, key, view, &mut values)?;
        Ok(values)
    }

    fn node_property_batch_into(
        &self,
        ids: &[NodeId],
        key: &PropertyKey,
        view: ReadView,
        out: &mut Vec<Option<Value>>,
    ) -> Result<()> {
        out.clear();
        if ids.is_empty() {
            return Ok(());
        }
        let read = Read::view(view);
        self.read_with(|inner| {
            // Behind the rows it has read before it met a part on file.
            let rest = &ids[out.len()..];
            // The key's id once for the batch: no node has a key the store has
            // no id for.
            let Some(key) = inner.keys.get_id(key.as_str()) else {
                out.resize(ids.len(), None);
                return Ok(());
            };
            out.reserve(rest.len());
            // Cache the last group, its versions and target column across
            // consecutive ids in the same row group.
            let mut cached: Option<(
                u64,
                Option<(
                    &super::NodeGroup,
                    &super::Versions,
                    Option<&super::column::Column>,
                )>,
            )> = None;
            // The chunk of the last row read in the target column, and where its dictionary walk
            // is: kept for the ids that follow in the same chunk.
            let mut cursor = super::column::ColumnCursor::new(rest.len());
            for id in rest {
                grafeo_common::work::count(grafeo_common::work::Work::RowGroupLookup, 1);
                let (index, row) = locate(id.as_u64());
                let entry = match cached {
                    Some((last_index, entry)) if last_index == index => entry,
                    _ => {
                        cursor.leave();
                        let resolved = match inner.node_group(index) {
                            Some(group) => {
                                let versions = group.versions()?;
                                let col = group.columns.column(key);
                                Some((group, versions, col))
                            }
                            None => None,
                        };
                        cached = Some((index, resolved));
                        resolved
                    }
                };
                let value = match entry {
                    Some((group, versions, col)) if versions.visible(row, read) => {
                        grafeo_common::work::count(grafeo_common::work::Work::ColumnRead, 1);
                        match col {
                            Some(col) => col
                                .value_in(row, read, &mut cursor)
                                .map_err(|chunk| group.columns.missing(key, chunk))?,
                            // Only the file holds the column: its chunk loads first.
                            None => {
                                group.columns.refuse_row(key, row)?;
                                None
                            }
                        }
                    }
                    _ => None,
                };
                out.push(value);
            }
            Ok(())
        })
    }

    fn edge_property_batch(
        &self,
        ids: &[EdgeId],
        key: &PropertyKey,
        view: ReadView,
    ) -> Result<Vec<Option<Value>>> {
        let mut values = Vec::with_capacity(ids.len());
        self.edge_property_batch_into(ids, key, view, &mut values)?;
        Ok(values)
    }

    fn edge_property_batch_into(
        &self,
        ids: &[EdgeId],
        key: &PropertyKey,
        view: ReadView,
        out: &mut Vec<Option<Value>>,
    ) -> Result<()> {
        out.clear();
        if ids.is_empty() {
            return Ok(());
        }
        let read = Read::view(view);
        self.read_with(|inner| {
            // Behind the rows it has read before it met a part on file.
            let rest = &ids[out.len()..];
            let Some(key) = inner.keys.get_id(key.as_str()) else {
                out.resize(ids.len(), None);
                return Ok(());
            };
            out.reserve(rest.len());
            let mut cached: Option<(
                u64,
                Option<(
                    &super::EdgeGroup,
                    &super::Versions,
                    Option<&super::column::Column>,
                )>,
            )> = None;
            for id in rest {
                grafeo_common::work::count(grafeo_common::work::Work::RowGroupLookup, 1);
                let (index, row) = locate(id.as_u64());
                let entry = match cached {
                    Some((last_index, entry)) if last_index == index => entry,
                    _ => {
                        let resolved = match inner.edge_group(index) {
                            Some(group) => {
                                let versions = group.versions()?;
                                let col = group.columns.column(key);
                                Some((group, versions, col))
                            }
                            None => None,
                        };
                        cached = Some((index, resolved));
                        resolved
                    }
                };
                let value = match entry {
                    Some((group, versions, col)) if versions.visible(row, read) => {
                        grafeo_common::work::count(grafeo_common::work::Work::ColumnRead, 1);
                        match col {
                            Some(col) => col
                                .value_at(row, read)
                                .map_err(|chunk| group.columns.missing(key, chunk))?,
                            // Only the file holds the column: its chunk loads first.
                            None => {
                                group.columns.refuse_row(key, row)?;
                                None
                            }
                        }
                    }
                    _ => None,
                };
                out.push(value);
            }
            Ok(())
        })
    }

    fn node_properties_batch(
        &self,
        ids: &[NodeId],
        view: ReadView,
    ) -> Result<Vec<FxHashMap<PropertyKey, Value>>> {
        let read = Read::view(view);
        let mut rows = Vec::with_capacity(ids.len());
        self.read_with(|inner| {
            read_rest(ids, &mut rows, |id| inner.node_values_at(*id, None, read))
        })?;
        Ok(rows)
    }

    fn node_properties_selective_batch(
        &self,
        ids: &[NodeId],
        keys: &[PropertyKey],
        view: ReadView,
    ) -> Result<Vec<FxHashMap<PropertyKey, Value>>> {
        let read = Read::view(view);
        let mut rows = Vec::with_capacity(ids.len());
        self.read_with(|inner| {
            read_rest(ids, &mut rows, |id| {
                inner.node_values_at(*id, Some(keys), read)
            })
        })?;
        Ok(rows)
    }

    fn edge_properties_selective_batch(
        &self,
        ids: &[EdgeId],
        keys: &[PropertyKey],
        view: ReadView,
    ) -> Result<Vec<FxHashMap<PropertyKey, Value>>> {
        let read = Read::view(view);
        let mut rows = Vec::with_capacity(ids.len());
        self.read_with(|inner| {
            read_rest(ids, &mut rows, |id| inner.edge_values_at(*id, keys, read))
        })?;
        Ok(rows)
    }

    fn edges(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        view: ReadView,
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        self.read_with(|inner| inner.edges_seen(node, direction, types, Read::view(view)))
    }

    fn common_edges(
        &self,
        near: &HopFrom<'_>,
        far: &HopFrom<'_>,
        view: ReadView,
    ) -> Result<(Vec<CommonEdge>, usize)> {
        if let Some(found) =
            self.read_with(|inner| inner.common_edges_seen(near, far, Read::view(view)))?
        {
            return Ok(found);
        }
        crate::graph::traits::common_edges_by_lists(
            self.edges(near.node, near.direction, near.edge_types, view)?,
            self.edges(far.node, far.direction, far.edge_types, view)?,
        )
    }

    /// The names resolved to the store's ids now; each read checks them against the
    /// dictionary's stamp and this store.
    fn edge_type_filter(&self, names: &[ArcStr]) -> EdgeTypeFilter {
        let mut filter = EdgeTypeFilter::of_names(names);
        self.inner.read().filter_ids(self.identity, &mut filter);
        filter
    }

    fn edges_with_filter(
        &self,
        node: NodeId,
        direction: Direction,
        filter: &mut EdgeTypeFilter,
        view: ReadView,
    ) -> Result<Vec<(NodeId, EdgeId)>> {
        self.read_with(|inner| {
            let ids = inner.filter_ids(self.identity, filter);
            inner.edges_of(node, direction, ids, Read::view(view))
        })
    }

    fn common_edges_with_filter(
        &self,
        near: FilteredHop<'_>,
        far: FilteredHop<'_>,
        view: ReadView,
    ) -> Result<(Vec<CommonEdge>, usize)> {
        let read = Read::view(view);
        // The intersection the lists answered, or both lists to intersect.
        let answer = self.read_with(|inner| {
            let near = HopIds {
                node: near.node,
                direction: near.direction,
                ids: inner.filter_ids(self.identity, near.filter),
            };
            let far = HopIds {
                node: far.node,
                direction: far.direction,
                ids: inner.filter_ids(self.identity, far.filter),
            };
            if let Some(found) = inner.common_edges_of(&near, &far, read)? {
                return Ok(ControlFlow::Break(found));
            }
            Ok(ControlFlow::Continue((
                inner.edges_of(near.node, near.direction, near.ids, read)?,
                inner.edges_of(far.node, far.direction, far.ids, read)?,
            )))
        })?;
        match answer {
            ControlFlow::Break(found) => Ok(found),
            ControlFlow::Continue((near_edges, far_edges)) => {
                crate::graph::traits::common_edges_by_lists(near_edges, far_edges)
            }
        }
    }

    fn edges_between(
        &self,
        node: NodeId,
        other: NodeId,
        direction: Direction,
        types: &[ArcStr],
        view: ReadView,
    ) -> Result<Vec<EdgeId>> {
        self.read_with(|inner| {
            inner.edges_between_seen(node, other, direction, types, Read::view(view))
        })
    }

    fn has_edge(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        view: ReadView,
    ) -> Result<bool> {
        self.read_with(|inner| {
            let ids = inner.type_ids(types);
            if ids.as_ref().is_some_and(SmallVec::is_empty) {
                return Ok(false);
            }
            inner.any_seen(node, direction, ids.as_deref(), Read::view(view))
        })
    }

    fn count_edges(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        end_labels: &[ArcStr],
        view: ReadView,
    ) -> Result<usize> {
        self.read_with(|inner| {
            let ids = inner.type_ids(types);
            if ids.as_ref().is_some_and(SmallVec::is_empty) {
                return Ok(0);
            }
            // A label the store has no id for is a label no node has.
            let mut labels: SmallVec<[u32; 2]> = SmallVec::with_capacity(end_labels.len());
            for label in end_labels {
                match inner.label_id(label) {
                    Some(id) => labels.push(id),
                    None => return Ok(0),
                }
            }
            inner.count_seen(node, direction, ids.as_deref(), &labels, Read::view(view))
        })
    }

    fn degree(&self, node: NodeId, direction: Direction, view: ReadView) -> Result<usize> {
        self.read_with(|inner| inner.degree_seen(node, direction, Read::view(view)))
    }

    fn neighbors(&self, node: NodeId, direction: Direction, view: ReadView) -> Result<Vec<NodeId>> {
        self.read_with(|inner| inner.neighbors_seen(node, direction, Read::view(view)))
    }

    /// Whether it keeps each node's incoming edges: without them an
    /// incoming read scans the edge table (see
    /// [`RowGroupStore::with_backward_edges`]).
    fn has_backward_adjacency(&self) -> bool {
        self.keeps_backward_edges()
    }

    fn node_ids(&self, view: ReadView) -> Result<Vec<NodeId>> {
        self.read_with(|inner| inner.visible_node_ids(Read::view(view)))
    }

    fn nodes_by_label(&self, label: &str, view: ReadView) -> Result<Vec<NodeId>> {
        self.read_with(|inner| match inner.label_id(label) {
            Some(label) => inner.nodes_with_labels_at(&[label], Read::view(view)),
            None => Ok(Vec::new()),
        })
    }

    fn nodes_with_any_label(&self, labels: &[&str], view: ReadView) -> Result<Vec<NodeId>> {
        self.read_with(|inner| {
            let mut label_ids: Vec<u32> = labels
                .iter()
                .filter_map(|label| inner.label_id(label))
                .collect();
            label_ids.sort_unstable();
            label_ids.dedup();
            inner.nodes_with_labels_at(&label_ids, Read::view(view))
        })
    }

    /// A word of rows at a time from the cursor, so a page holds at most
    /// `want + 63` ids; the end is the next node id at the first call.
    fn node_ids_after(
        &self,
        labels: &[&str],
        view: ReadView,
        cursor: &mut IdCursor,
        want: usize,
        into: &mut Vec<NodeId>,
    ) -> Result<()> {
        let end = cursor
            .end
            .get_or_insert_with(|| NodeId::new(self.next_node_id()))
            .as_u64();
        let start = cursor.after.map_or(0, |after| after.as_u64() + 1);
        if start >= end {
            return Ok(());
        }
        // A run again after a load starts from the page as it was.
        let had = into.len();
        let stopped = self.read_with(|inner| {
            into.truncate(had);
            let mut label_ids: SmallVec<[u32; 4]> = labels
                .iter()
                .filter_map(|label| inner.label_id(label))
                .collect();
            label_ids.sort_unstable();
            label_ids.dedup();
            if !labels.is_empty() && label_ids.is_empty() {
                return Ok(false);
            }
            inner.node_ids_after(
                (!labels.is_empty()).then_some(label_ids.as_slice()),
                Read::view(view),
                (start, end),
                had.saturating_add(want.max(1)),
                into,
            )
        })?;
        // Stopped at the page's end, or every id left is appended.
        cursor.after = if stopped {
            into.last().copied()
        } else {
            Some(NodeId::new(end - 1))
        };
        Ok(())
    }

    /// From the count the store keeps when it answers for `view` (see
    /// `counts_answer`), by a scan otherwise.
    fn nodes_by_label_count(&self, label: &str, view: ReadView) -> Result<usize> {
        self.read_with(|inner| {
            let Some(label) = inner.label_id(label) else {
                return Ok(0);
            };
            if self.counts_answer(view) {
                return Ok(inner
                    .counts
                    .labels
                    .get(label as usize)
                    .copied()
                    .map_or(0, size));
            }
            Ok(inner
                .nodes_with_labels_at(&[label], Read::view(view))?
                .len())
        })
    }

    fn label_count_is_kept(&self, _label: &str, view: ReadView) -> bool {
        self.counts_answer(view)
    }

    /// From the count the store keeps when it answers for `view`, by a scan
    /// otherwise.
    fn node_count(&self, view: ReadView) -> Result<usize> {
        self.read_with(|inner| {
            if self.counts_answer(view) {
                return Ok(size(inner.counts.nodes));
            }
            let read = Read::view(view);
            let mut count = 0;
            for (_, group) in inner.node_groups() {
                count += group.versions()?.count_visible(read);
            }
            Ok(count)
        })
    }

    /// From the count the store keeps when it answers for `view`, by a scan
    /// otherwise.
    fn edge_count(&self, view: ReadView) -> Result<usize> {
        self.read_with(|inner| {
            if self.counts_answer(view) {
                return Ok(size(inner.counts.edges));
            }
            inner.edges_seen_count(Read::view(view))
        })
    }

    fn all_labels(&self) -> Result<Vec<String>> {
        Ok(self
            .inner
            .read()
            .labels
            .iter()
            .map(|(_, name)| name.to_string())
            .collect())
    }

    fn all_edge_types(&self) -> Result<Vec<String>> {
        Ok(self
            .inner
            .read()
            .edge_types
            .iter()
            .map(|(_, name)| name.to_string())
            .collect())
    }

    /// From the counts the store keeps when they answer for `view` (see
    /// `counts_answer`), as the default reads them otherwise.
    fn labels_in_use(&self, view: ReadView) -> Result<Vec<String>> {
        if !self.counts_answer(view) {
            let read = Read::view(view);
            return self.read_with(|inner| {
                let mut in_use = Vec::new();
                for (id, name) in inner.labels.iter() {
                    if !inner.nodes_with_labels_at(&[id], read)?.is_empty() {
                        in_use.push(name.to_string());
                    }
                }
                Ok(in_use)
            });
        }
        let inner = self.inner.read();
        Ok(inner
            .labels
            .iter()
            .filter(|&(id, _)| inner.counts.labels.get(id as usize).is_some_and(|&n| n > 0))
            .map(|(_, name)| name.to_string())
            .collect())
    }

    /// From the counts the store keeps when they answer for `view`, by
    /// reading the edges otherwise.
    fn edge_types_in_use(&self, view: ReadView) -> Result<Vec<String>> {
        if !self.counts_answer(view) {
            let mut in_use = std::collections::BTreeSet::new();
            for node in self.node_ids(view)? {
                for (_, edge) in self.edges(node, Direction::Outgoing, &[], view)? {
                    if let Some(edge_type) = self.edge_type(edge, view)? {
                        in_use.insert(edge_type.to_string());
                    }
                }
            }
            return Ok(in_use.into_iter().collect());
        }
        let inner = self.inner.read();
        Ok(inner
            .edge_types
            .iter()
            .filter(|&(id, _)| {
                inner
                    .counts
                    .edge_types
                    .get(id as usize)
                    .is_some_and(|&n| n > 0)
            })
            .map(|(_, name)| name.to_string())
            .collect())
    }

    fn all_property_keys(&self) -> Result<Vec<String>> {
        Ok(self
            .inner
            .read()
            .keys
            .iter()
            .map(|(_, name)| name.to_string())
            .collect())
    }

    fn has_property_index(&self, property: &str) -> bool {
        RowGroupStore::has_property_index(self, property)
    }

    fn index_serves(&self, labels: &[&str], property: &str) -> bool {
        RowGroupStore::index_serves(self, labels, property)
    }

    fn index_waits(&self, labels: &[&str], property: &str) -> bool {
        RowGroupStore::index_waits(self, labels, property)
    }

    fn require_index(&self, labels: &[&str], property: &str) -> Result<()> {
        RowGroupStore::require_index(self, labels, property)
    }

    fn has_label_index(&self, label: &str, property: &str) -> bool {
        RowGroupStore::has_label_index(self, label, property)
    }

    fn reads_key_columns(&self) -> bool {
        true
    }

    fn key_column_group(
        &self,
        query: &mut super::KeyColumnQuery,
        from: u64,
        view: ReadView,
    ) -> Result<KeyColumnGroup> {
        let ids_given = self.next_node_id();
        let mut group =
            self.read_or_fail(|inner| inner.key_column_group(query, from, Read::view(view)))?;
        group.ids_given = ids_given;
        Ok(group)
    }

    fn far_walk_back_within(
        &self,
        far_label: &str,
        types: &[&str],
        back: Direction,
        budget: &mut u64,
    ) -> Option<f64> {
        self.sample_far_walk_back(far_label, types, back, budget)
    }

    fn saved_list_lengths(&self, edge_type: &str, direction: Direction) -> Option<ListLengths> {
        let inner = self.inner.read();
        if inner.on_file == 0 {
            return None;
        }
        inner.list_lengths(edge_type, direction)
    }

    fn indexed_distinct_values(&self, labels: &[&str], property: &str) -> Option<u64> {
        RowGroupStore::indexed_distinct_values(self, labels, property)
    }

    fn edge_entries_at_most(
        &self,
        node: NodeId,
        direction: Direction,
        types: &[ArcStr],
        view: ReadView,
    ) -> Option<usize> {
        // A planning estimate: a part on file gives none, as a scan would answer.
        self.inner
            .read()
            .entries_of_types_at_most(node, direction, types, Read::view(view))
            .ok()
            .flatten()
    }

    fn label_index_entries(&self) -> Vec<(String, String)> {
        RowGroupStore::label_index_entries(self)
    }

    fn sampled_degree(&self, label: &str, edge_type: &str, direction: Direction) -> Option<f64> {
        self.sample_degree(label, edge_type, direction)
    }

    fn sampled_max_degree(
        &self,
        label: &str,
        edge_type: &str,
        direction: Direction,
    ) -> Option<f64> {
        self.sample_max_degree(label, edge_type, direction)
    }

    fn sampled_reached_degree_within(
        &self,
        start_label: Option<&str>,
        via_types: &[&str],
        via_direction: Direction,
        on_types: &[&str],
        on_direction: Direction,
        budget: &mut u64,
    ) -> Option<f64> {
        self.sample_reached_degree(
            start_label,
            via_types,
            via_direction,
            on_types,
            on_direction,
            budget,
        )
    }

    fn find_nodes_by_property(
        &self,
        property: &str,
        value: &Value,
        view: ReadView,
    ) -> Result<Vec<NodeId>> {
        self.use_index(&[], property);
        let read = Read::view(view);
        self.read_with(
            |inner| match inner.indexed_equal_at(property, value, read)? {
                Some(found) => Ok(found),
                None => {
                    let has_vector = holds_vector(value);
                    inner.nodes_matching_at(&[(property, value)], read, |seen, value| {
                        seen == *value || is_other_form(seen, value, has_vector)
                    })
                }
            },
        )
    }

    fn find_nodes_by_properties(
        &self,
        conditions: &[(&str, Value)],
        view: ReadView,
    ) -> Result<Vec<NodeId>> {
        self.find_indexed_by_properties(&[], conditions, view)
    }

    fn find_indexed_by_properties(
        &self,
        labels: &[&str],
        conditions: &[(&str, Value)],
        view: ReadView,
    ) -> Result<Vec<NodeId>> {
        for (key, _) in conditions {
            self.use_index(labels, key);
        }
        let read = Read::view(view);
        self.read_with(
            |inner| match inner.indexed_matching_at(labels, conditions, read)? {
                Some(found) => Ok(found),
                None => inner.nodes_matching_at(conditions, read, |seen, value| seen == value),
            },
        )
    }

    fn find_few_nodes_maybe_equal(
        &self,
        property: &str,
        value: &Value,
        limit: usize,
        view: ReadView,
    ) -> Result<Option<Vec<NodeId>>> {
        self.find_few_indexed_maybe_equal(&[], property, value, limit, view)
    }

    fn find_few_indexed_maybe_equal(
        &self,
        labels: &[&str],
        property: &str,
        value: &Value,
        limit: usize,
        view: ReadView,
    ) -> Result<Option<Vec<NodeId>>> {
        self.use_index(labels, property);
        self.read_with(|inner| {
            if !inner.property_candidates_within(labels, property, value, limit) {
                return Ok(None);
            }
            inner.maybe_equal_at(labels, property, value, Read::view(view))
        })
    }

    fn find_nodes_maybe_equal(
        &self,
        property: &str,
        value: &Value,
        view: ReadView,
    ) -> Result<Option<Vec<NodeId>>> {
        self.find_indexed_maybe_equal(&[], property, value, view)
    }

    fn find_indexed_maybe_equal(
        &self,
        labels: &[&str],
        property: &str,
        value: &Value,
        view: ReadView,
    ) -> Result<Option<Vec<NodeId>>> {
        self.use_index(labels, property);
        self.read_with(|inner| inner.maybe_equal_at(labels, property, value, Read::view(view)))
    }

    fn index_kinds(
        &self,
        labels: &[&str],
        property: &str,
    ) -> Option<crate::execution::operators::value_utils::ValueKinds> {
        self.use_index(labels, property);
        self.inner.read().index_kinds(labels, property)
    }

    fn column_holds_only_kind(
        &self,
        nodes: bool,
        property: &str,
        kind: crate::execution::operators::value_utils::ValueKinds,
    ) -> Option<bool> {
        let mut stale = false;
        let holds = self.inner.read().column_holds_only_kind(
            nodes,
            &PropertyKey::from(property),
            kind,
            &mut stale,
        );
        if stale {
            self.ask_for_bounds();
        }
        holds
    }

    fn find_nodes_in_range(
        &self,
        property: &str,
        range: &crate::graph::ValueRange,
        view: ReadView,
    ) -> Result<Vec<NodeId>> {
        self.read_with(|inner| inner.nodes_in_range_at(property, range, Read::view(view)))
    }

    fn find_nodes_with_label_in_range(
        &self,
        label: &str,
        property: &str,
        range: &crate::graph::ValueRange,
        view: ReadView,
    ) -> Result<Vec<NodeId>> {
        self.read_with(|inner| match inner.label_id(label) {
            Some(label) => {
                inner.nodes_with_label_in_range_at(label, property, range, Read::view(view))
            }
            None => Ok(Vec::new()),
        })
    }

    fn visit_nodes_with_label_in_range(
        &self,
        label: &str,
        property: &str,
        range: &crate::graph::ValueRange,
        read: &[&str],
        view: ReadView,
        visit: &mut dyn FnMut(&[Option<Value>]) -> std::ops::ControlFlow<()>,
    ) -> Result<()> {
        // Where a run again after a load resumes: past the groups visited.
        let resume = std::cell::Cell::new(0);
        self.read_with(|inner| match inner.label_id(label) {
            Some(label) => inner.visit_label_range_at(
                label,
                property,
                range,
                read,
                Read::view(view),
                visit,
                &resume,
            ),
            None => Ok(()),
        })
    }

    fn node_property_might_match(
        &self,
        property: &PropertyKey,
        op: CompareOp,
        value: &Value,
    ) -> bool {
        self.might_match(true, property, op, value)
    }

    fn edge_property_might_match(
        &self,
        property: &PropertyKey,
        op: CompareOp,
        value: &Value,
    ) -> bool {
        self.might_match(false, property, op, value)
    }

    fn statistics(&self) -> Arc<Statistics> {
        Arc::new(self.inner.read().statistics())
    }

    /// From the count the statistics are built from, without building them.
    fn label_node_estimate(&self, label: &str) -> u64 {
        let inner = self.inner.read();
        inner.label_id(label).map_or(0, |label| {
            inner
                .counts
                .labels
                .get(label as usize)
                .copied()
                .map_or(0, |count| size(count) as u64)
        })
    }

    fn node_estimate(&self) -> u64 {
        size(self.inner.read().counts.nodes) as u64
    }

    fn committed_epoch(&self) -> EpochId {
        self.current_epoch()
    }

    /// The node's versions as the store holds them, each with its own
    /// values and labels (see `history`).
    fn node_history(&self, id: NodeId) -> Result<Vec<(EpochId, Option<EpochId>, Node)>> {
        self.node_versions(id)
    }

    /// The edge's versions as the store holds them, each with its own
    /// values (see `history`).
    fn edge_history(&self, id: EdgeId) -> Result<Vec<(EpochId, Option<EpochId>, Edge)>> {
        self.edge_versions(id)
    }

    #[cfg(feature = "text-index")]
    fn has_text_index(&self, label: &str, property: &str) -> bool {
        self.inner.read().has_text_index(label, property)
    }

    #[cfg(feature = "text-index")]
    fn score_text(
        &self,
        id: NodeId,
        label: &str,
        property: &str,
        query: &str,
        view: ReadView,
    ) -> Result<Option<f64>> {
        self.require_text_index(label, property)?;
        self.read_with(|inner| {
            inner.score_text_at(id.as_u64(), label, property, query, Read::view(view))
        })
    }

    #[cfg(feature = "text-index")]
    fn text_search(
        &self,
        label: &str,
        property: &str,
        query: &str,
        k: usize,
        view: ReadView,
    ) -> Result<Vec<(NodeId, f64)>> {
        self.require_text_index(label, property)?;
        self.read_or_fail(|inner| {
            inner.text_search_at(
                label,
                property,
                query,
                TextLimit::Top(k),
                None,
                Read::view(view),
            )
        })
    }

    #[cfg(feature = "text-index")]
    fn text_search_with_threshold(
        &self,
        label: &str,
        property: &str,
        query: &str,
        threshold: f64,
        view: ReadView,
    ) -> Result<Vec<(NodeId, f64)>> {
        self.require_text_index(label, property)?;
        self.read_or_fail(|inner| {
            inner.text_search_at(
                label,
                property,
                query,
                TextLimit::AtLeast(threshold),
                None,
                Read::view(view),
            )
        })
    }

    #[cfg(feature = "vector-index")]
    fn has_vector_index_on(&self, property: &str) -> bool {
        self.inner.read().has_vector_index_on(property)
    }

    #[cfg(feature = "vector-index")]
    fn vector_index_config(&self, label: &str, property: &str) -> Option<HnswConfig> {
        self.inner.read().vector_index_config(label, property)
    }

    #[cfg(feature = "vector-index")]
    fn vector_search(
        &self,
        label: Option<&str>,
        property: &str,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        view: ReadView,
    ) -> Result<Vec<(NodeId, f64)>> {
        self.require_vector_index_for(label, property, metric)?;
        self.read_or_fail(|inner| {
            inner.vector_search_at(label, property, query, k, metric, Read::view(view))
        })
    }

    #[cfg(feature = "vector-index")]
    fn vector_search_with_threshold(
        &self,
        label: Option<&str>,
        property: &str,
        query: &[f32],
        threshold: f64,
        metric: DistanceMetric,
        view: ReadView,
    ) -> Result<Vec<(NodeId, f64)>> {
        self.read_with(|inner| {
            inner.vector_search_within_at(
                label,
                property,
                query,
                threshold,
                metric,
                Read::view(view),
            )
        })
    }
}

impl RowGroupStore {
    /// Whether a node's or an edge's value of `property` may meet `op value`
    /// (see [`Inner::might_match`]), asking for the bound that kept it from
    /// ruling that out (`stale_bounds`).
    fn might_match(
        &self,
        nodes: bool,
        property: &PropertyKey,
        op: CompareOp,
        value: &Value,
    ) -> bool {
        let mut stale = false;
        let matches = self
            .inner
            .read()
            .might_match(nodes, property, op, value, &mut stale);
        if stale {
            self.ask_for_bounds();
        }
        matches
    }

    /// Whether the counts the store keeps answer for `view`: a committed
    /// reader at or after the store's epoch sees every commit they count,
    /// and nothing they do not. Called under the store's lock, under which
    /// the writes move the counts and the epoch together.
    fn counts_answer(&self, view: ReadView) -> bool {
        view.transaction.is_none() && view.epoch.as_u64() >= self.epoch.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use grafeo_common::types::ReadView;
    use grafeo_common::types::{ArcStr, PropertyKey, Value};

    use crate::execution::operators::value_utils::AcrossKinds;
    use crate::graph::Direction;
    use crate::graph::ValueRange;
    use crate::graph::conformance::{Tx, people};
    use crate::graph::rowgroup::RowGroupStore;
    use crate::graph::traits::GraphStore;

    /// The zone maps of hot columns prune by every value a reader may still
    /// see: a value replaced since still might match, one never held does
    /// not; a write that moves the greatest value inward leaves that side
    /// stale, so anything above might match while the least still prunes,
    /// until a collect that keeps no version rebuilds it from the live values
    /// (#712: the bound owns no value); a key without a column always might.
    #[test]
    fn hot_zone_maps_cover_every_value_a_column_held() {
        use crate::graph::lpg::CompareOp;

        let store = RowGroupStore::new();
        let age = PropertyKey::new("age");
        store.create_node_with_props(&["Person"], &[(age.clone(), Value::Int64(19))]);
        let gus = store.create_node_with_props(&["Person"], &[(age.clone(), Value::Int64(50))]);
        let mia = store.create_node_with_props(&["Person"], &[(age.clone(), Value::Int64(88))]);
        let check = |step: &str, rows: &[(CompareOp, i64, bool)]| {
            for (op, value, might) in rows {
                assert_eq!(
                    store.node_property_might_match(&age, *op, &Value::Int64(*value)),
                    *might,
                    "{step}: {op:?} {value}"
                );
            }
        };
        // Gus's 50 is neither the least nor the greatest: replaced, it is still covered.
        store.set_node_property(gus, "age", Value::Int64(60));
        check(
            "a middle value replaced",
            &[
                (CompareOp::Eq, 19, true),
                (CompareOp::Eq, 50, true),
                (CompareOp::Eq, 88, true),
                (CompareOp::Eq, 89, false),
                (CompareOp::Gt, 88, false),
                (CompareOp::Ge, 88, true),
                (CompareOp::Lt, 19, false),
                (CompareOp::Le, 19, true),
            ],
        );
        // Mia's 88 is the greatest: replaced by a smaller value, that side is stale and
        // bounds nothing, and the least side still prunes.
        store.set_node_property(mia, "age", Value::Int64(70));
        check(
            "the greatest replaced",
            &[
                (CompareOp::Eq, 89, true),
                (CompareOp::Gt, 88, true),
                (CompareOp::Lt, 19, false),
                (CompareOp::Le, 19, true),
            ],
        );
        // Once no version is kept, the bound is the live 19 to 70.
        store.collect(store.current_epoch());
        check(
            "collected",
            &[
                (CompareOp::Eq, 19, true),
                (CompareOp::Eq, 70, true),
                (CompareOp::Eq, 88, false),
                (CompareOp::Gt, 70, false),
                (CompareOp::Ge, 70, true),
                (CompareOp::Lt, 19, false),
            ],
        );
        assert!(
            store.node_property_might_match(&age, CompareOp::Eq, &Value::from("Prague")),
            "a value that does not order against the column might"
        );
        assert!(
            store.node_property_might_match(
                &PropertyKey::new("city"),
                CompareOp::Eq,
                &Value::from("Prague")
            ),
            "a key without a column might, as without zone maps"
        );
        assert!(store.edge_property_might_match(&age, CompareOp::Eq, &Value::Int64(19)));
    }

    /// A decimal is found by an equal decimal of another scale, and a range
    /// of decimals compares them by value, with and without a property
    /// index (#610 on the row-group store).
    #[test]
    fn decimals_are_found_by_value_and_in_a_range() {
        use grafeo_common::types::Decimal;

        let decimal = |text: &str| Value::Decimal(Decimal::parse(text).unwrap());
        for indexed in [false, true] {
            let store = RowGroupStore::new();
            if indexed {
                store.create_property_index("price").unwrap();
            }
            let mia = store
                .create_node_with_props(&["Item"], &[(PropertyKey::new("price"), decimal("1.50"))]);
            let gus = store.create_node_with_props(
                &["Item"],
                &[(PropertyKey::new("price"), decimal("197.97"))],
            );
            assert_eq!(
                store
                    .find_nodes_by_property("price", &decimal("1.5"), ReadView::latest())
                    .unwrap(),
                [mia],
                "indexed: {indexed}"
            );
            assert_eq!(
                store
                    .find_nodes_in_range(
                        "price",
                        &crate::graph::ValueRange::new(
                            Some(&decimal("197.50")),
                            None,
                            false,
                            true,
                            crate::execution::operators::value_utils::AcrossKinds::Apart
                        ),
                        ReadView::latest()
                    )
                    .unwrap(),
                [gus],
                "indexed: {indexed}"
            );
        }
    }

    /// A range visit hands each row in range the values of the keys it
    /// reads, in their order: the range's key read twice gives its value
    /// twice, a key the row lacks and one the store never saw give none, and
    /// a row of another label or out of range is not visited.
    #[test]
    fn a_range_visit_reads_the_range_key_as_often_as_it_is_named() {
        let store = RowGroupStore::new();
        let (k, q) = (PropertyKey::new("k"), PropertyKey::new("q"));
        for value in 1..=5 {
            store.create_node_with_props(
                &["L"],
                &[
                    (k.clone(), Value::Int64(value)),
                    (q.clone(), Value::Int64(value * 10)),
                ],
            );
        }
        store.create_node_with_props(&["L"], &[(k.clone(), Value::Int64(6))]);
        store.create_node_with_props(&["Other"], &[(k.clone(), Value::Int64(9))]);
        let range = ValueRange::new(
            Some(&Value::Int64(3)),
            None,
            false,
            true,
            AcrossKinds::Apart,
        );
        let mut rows = Vec::new();
        store
            .visit_nodes_with_label_in_range(
                "L",
                "k",
                &range,
                &["q", "k", "unseen", "k"],
                ReadView::latest(),
                &mut |values| {
                    rows.push(values.to_vec());
                    std::ops::ControlFlow::Continue(())
                },
            )
            .unwrap();
        let row = |k: i64, q: Option<i64>| {
            vec![
                q.map(Value::Int64),
                Some(Value::Int64(k)),
                None,
                Some(Value::Int64(k)),
            ]
        };
        assert_eq!(rows, [row(4, Some(40)), row(5, Some(50)), row(6, None)]);
    }

    /// The edges between two nodes are the ones the list holds, in its order,
    /// for each direction and set of types, through sorted lists, deltas,
    /// merges and removed edges, with and without the incoming edges kept.
    #[test]
    fn edges_between_are_the_edges_the_list_holds() {
        let types = ["KNOWS", "LIKES", "HATES"];
        for backward in [true, false] {
            let store = RowGroupStore::with_backward_edges(backward);
            let nodes: Vec<_> = (0..24).map(|_| store.create_node(&["Person"])).collect();
            // Enough edges for the adjacency to merge its delta on the way,
            // several between one pair and self-loops among them.
            let mut state = 7_u64;
            let mut next = |bound: usize| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                usize::try_from(state >> 33).unwrap() % bound
            };
            let mut edges = Vec::new();
            for _ in 0..3_000 {
                let (from, to) = (nodes[next(24)], nodes[next(24)]);
                edges.push(store.create_edge(from, to, types[next(3)]));
            }
            for edge in edges.iter().step_by(7) {
                assert!(store.delete_edge(*edge));
            }
            for _ in 0..40 {
                store.create_edge(nodes[next(24)], nodes[next(24)], types[next(3)]);
            }

            let view = ReadView::latest();
            let knows = [ArcStr::from("KNOWS")];
            let two = [ArcStr::from("HATES"), ArcStr::from("KNOWS")];
            let none = [ArcStr::from("NO_SUCH_TYPE")];
            let filters: [&[ArcStr]; 4] = [&[], &knows, &two, &none];
            let mut found = 0;
            for &node in &nodes {
                for &other in &nodes {
                    for direction in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
                        for filter in filters {
                            let listed: Vec<_> = store
                                .edges(node, direction, filter, view)
                                .unwrap()
                                .into_iter()
                                .filter(|(end, _)| *end == other)
                                .map(|(_, edge)| edge)
                                .collect();
                            found += listed.len();
                            assert_eq!(
                                store
                                    .edges_between(node, other, direction, filter, view)
                                    .unwrap(),
                                listed,
                                "{node:?} {other:?} {direction:?} {filter:?} backward {backward}"
                            );
                        }
                    }
                }
            }
            assert!(found > 10_000, "only {found} edges compared");
        }
    }

    /// A read without a view reads the committed state at the store's
    /// epoch, through stamped and flat vectors alike: an open transaction's
    /// create, its value writes and its deletes stay unseen until the
    /// commit, and an edge or node it deleted is gone once it commits.
    #[test]
    fn a_read_without_a_view_sees_no_open_transactions_writes() {
        let store = RowGroupStore::new();
        let people = people(&store).unwrap();
        let (age, name, since) = (
            PropertyKey::new("age"),
            PropertyKey::new("name"),
            PropertyKey::new("since"),
        );
        let mut tx = Tx::begin(&store, 10);
        let vincent = tx
            .create_node(&["Person"], &[("name", Value::from("Vincent"))])
            .unwrap();
        tx.set_node(people.alix, "age", Value::Int64(20)).unwrap();
        tx.set_edge(people.alix_gus, "since", Value::Int64(1990))
            .unwrap();
        tx.delete_edge(people.gus_mia).unwrap();
        tx.delete_node(people.mia).unwrap();
        assert_eq!(
            store
                .node_property(vincent, name.as_str(), ReadView::latest())
                .unwrap(),
            None,
            "a create"
        );
        assert_eq!(
            store
                .node_property(people.alix, age.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(19))
        );
        assert_eq!(
            store
                .edge_property(people.alix_gus, since.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(1988))
        );
        assert_eq!(
            store
                .edge_property(people.gus_mia, since.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(319)),
            "a delete"
        );
        assert_eq!(
            store
                .node_property(people.mia, name.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::from("Mia"))
        );

        tx.commit().unwrap();
        assert_eq!(
            store
                .node_property(vincent, name.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::from("Vincent"))
        );
        assert_eq!(
            store
                .node_property(people.alix, age.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(20))
        );
        assert_eq!(
            store
                .edge_property(people.alix_gus, since.as_str(), ReadView::latest())
                .unwrap(),
            Some(Value::Int64(1990))
        );
        assert_eq!(
            store
                .edge_property(people.gus_mia, since.as_str(), ReadView::latest())
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .node_property(people.mia, name.as_str(), ReadView::latest())
                .unwrap(),
            None
        );
    }

    #[test]
    fn range_bounds_include_or_exclude_their_ends() {
        let (three, nineteen, eighty_eight) =
            (Value::Int64(3), Value::Int64(19), Value::Float64(88.0));
        assert!(
            ValueRange::new(
                Some(&three),
                Some(&eighty_eight),
                false,
                false,
                AcrossKinds::Apart
            )
            .contains(&nineteen)
        );
        assert!(
            ValueRange::new(Some(&three), None, true, false, AcrossKinds::Apart).contains(&three)
        );
        assert!(
            !ValueRange::new(Some(&three), None, false, false, AcrossKinds::Apart).contains(&three)
        );
        assert!(
            !ValueRange::new(None, Some(&eighty_eight), true, false, AcrossKinds::Apart)
                .contains(&Value::Int64(88))
        );
        assert!(
            !ValueRange::new(Some(&three), None, true, true, AcrossKinds::Apart)
                .contains(&Value::from("Gus")),
            "no order between them"
        );
    }

    /// The paged read of node ids (`node_ids_after`): its pages, at one view,
    /// list what one call lists at that view.
    mod paged_ids {
        use grafeo_common::change::DataOp;
        use grafeo_common::types::{EpochId, NodeId, ReadView};

        use crate::graph::conformance::{Tx, labels as label_set};
        use crate::graph::rowgroup::{ROWS_PER_GROUP, RowGroupStore};
        use crate::graph::traits::GraphStore;
        use crate::graph::{GraphBackend, IdCursor};

        /// The label shapes a scan asks for: one, several, none, one no node
        /// has, and several with one no node has.
        const SHAPES: [&[&str]; 5] = [
            &["Person"],
            &["Person", "City"],
            &[],
            &["Missing"],
            &["Director", "Missing", "Person"],
        ];

        /// What a scan asks a page for: one id, a word short, a word, a word
        /// over, and a chunk.
        const WANTS: [usize; 5] = [1, 63, 64, 65, 2048];

        /// The id the store reserved among its first nodes and never made.
        const RESERVED: u64 = 100;

        /// The first id of the nodes made across the row groups' boundary.
        const ACROSS: u64 = ROWS_PER_GROUP - 40;

        /// The labels of the `i`th node made: a Person, a City, a Person and
        /// Director, none.
        fn labels_of(i: u64) -> &'static [&'static str] {
            match i % 4 {
                0 => &["Person"],
                1 => &["City"],
                2 => &["Person", "Director"],
                _ => &[],
            }
        }

        /// A store of 300 nodes at ids 0 to 300 but [`RESERVED`], and 80 from
        /// [`ACROSS`], 40 in each row group; with the epoch at which its
        /// first 150 nodes were made.
        fn store() -> (RowGroupStore, EpochId) {
            let store = RowGroupStore::new();
            let mut early = EpochId::INITIAL;
            for i in 0..300 {
                if i == RESERVED {
                    store.reserve_node_ids(1).unwrap();
                }
                store.create_node(labels_of(i));
                if i == 149 {
                    early = store.committed_epoch();
                }
            }
            store.reserve_node_ids(ACROSS - 301).unwrap();
            for i in 0..80 {
                store.create_node(labels_of(i));
            }
            (store, early)
        }

        /// What one call lists for `labels` at `view`.
        fn listed(store: &RowGroupStore, labels: &[&str], view: ReadView) -> Vec<NodeId> {
            match labels {
                [] => store.node_ids(view),
                [label] => store.nodes_by_label(label, view),
                labels => store.nodes_with_any_label(labels, view),
            }
            .unwrap()
        }

        /// Every page of `labels` at `view`, `want` at a time, `between` run
        /// with the last id of each: each page above the one before, of at
        /// most `most` ids, and short of `want` only at the end.
        fn paged(
            store: &RowGroupStore,
            labels: &[&str],
            view: ReadView,
            want: usize,
            most: usize,
            mut between: impl FnMut(NodeId),
        ) -> Vec<NodeId> {
            let shape = format!("{labels:?}, want {want}");
            let mut cursor = IdCursor::default();
            let mut all: Vec<NodeId> = Vec::new();
            let mut page = Vec::new();
            let mut short = false;
            loop {
                page.clear();
                store
                    .node_ids_after(labels, view, &mut cursor, want, &mut page)
                    .unwrap();
                let Some(&last) = page.last() else {
                    break;
                };
                assert!(!short, "{shape}: a page after a short one");
                short = page.len() < want;
                assert!(page.len() <= most, "{shape}: a page of {}", page.len());
                assert!(page.windows(2).all(|pair| pair[0] < pair[1]), "{shape}");
                assert!(
                    all.last().is_none_or(|prior| page[0] > *prior),
                    "{shape}: above the page before"
                );
                assert!(cursor.after >= Some(last), "{shape}: the cursor moved");
                all.extend_from_slice(&page);
                between(last);
            }
            all
        }

        #[test]
        fn pages_list_what_one_call_lists() {
            let (store, _) = store();
            let view = ReadView::committed(store.committed_epoch());
            assert!(
                listed(&store, &["Person"], view)
                    .iter()
                    .any(|id| id.as_u64() >= ROWS_PER_GROUP),
                "the nodes cross into the second row group"
            );
            for labels in SHAPES {
                let one = listed(&store, labels, view);
                for want in WANTS {
                    assert_eq!(
                        paged(&store, labels, view, want, want + 63, |_| {}),
                        one,
                        "{labels:?}, want {want}"
                    );
                }
            }
            let mut cursor = IdCursor::default();
            store
                .node_ids_after(&["Person"], view, &mut cursor, 1, &mut Vec::new())
                .unwrap();
            assert_eq!(
                cursor.end,
                Some(NodeId::new(store.next_node_id())),
                "the end is the next id at the first call"
            );
        }

        /// Rows with label chains (an open transaction's label changes in
        /// both row groups) page as one call lists, at that transaction's
        /// view and at a committed one, a page passing `want` by at most 63.
        #[test]
        fn pages_of_chained_labels_list_what_one_call_lists() {
            let (store, _) = store();
            let committed = ReadView::committed(store.committed_epoch());
            let mut tx = Tx::begin(&store, 7);
            // Cities become Persons, Persons stop being ones, on both sides.
            for id in [1, 5, ACROSS + 1, ACROSS + 41] {
                tx.add_label(NodeId::new(id), "Person").unwrap();
            }
            for id in [0, 8, ACROSS, ACROSS + 44] {
                tx.remove_label(NodeId::new(id), "Person").unwrap();
            }
            let own = ReadView::transaction(tx.id, tx.snapshot);
            assert_ne!(
                listed(&store, &["Person"], own),
                listed(&store, &["Person"], committed),
                "the views differ"
            );
            for view in [own, committed] {
                for labels in [&["Person"][..], &["Person", "City"], &["City"], &[]] {
                    let one = listed(&store, labels, view);
                    for want in WANTS {
                        assert_eq!(
                            paged(&store, labels, view, want, want + 63, |_| {}),
                            one,
                            "{view:?}, {labels:?}, want {want}"
                        );
                    }
                }
            }
            tx.roll_back().unwrap();
        }

        /// Who pages, in [`writes_between_pages_leave_the_pages_at_their_view`].
        #[derive(Clone, Copy, Debug)]
        enum Reader {
            Committed,
            Transaction,
            PastEpoch,
        }

        /// Writes between pages, committed or rolled back: a create at an id
        /// reserved below the position and one past the end, deletes before
        /// and past the position, a label added and one taken off past it.
        /// The pages list what one call lists at their view, which the writes
        /// do not change.
        #[test]
        fn writes_between_pages_leave_the_pages_at_their_view() {
            for reader in [Reader::Committed, Reader::Transaction, Reader::PastEpoch] {
                for commit in [true, false] {
                    for labels in [&["Person"][..], &["Person", "City"], &[]] {
                        let case = format!("{reader:?}, commit {commit}, {labels:?}");
                        let (store, early) = store();
                        let reading = Tx::begin(&store, 3);
                        let view = match reader {
                            Reader::Committed => ReadView::committed(store.committed_epoch()),
                            Reader::Transaction => {
                                ReadView::transaction(reading.id, reading.snapshot)
                            }
                            Reader::PastEpoch => ReadView::committed(early),
                        };
                        let one = listed(&store, labels, view);
                        let latest = listed(&store, labels, ReadView::latest());
                        let mut wrote = false;
                        let pages = paged(&store, labels, view, 64, 64 + 63, |last| {
                            if wrote || last.as_u64() < RESERVED {
                                return;
                            }
                            wrote = true;
                            let mut writer = Tx::begin(&store, 9);
                            writer
                                .change(DataOp::CreateNode {
                                    id: NodeId::new(RESERVED),
                                    labels: label_set(&["Person", "City"]),
                                    properties: Vec::new(),
                                })
                                .unwrap();
                            writer.create_node(&["Person", "City"], &[]).unwrap();
                            writer.delete_node(NodeId::new(0)).unwrap();
                            writer.delete_node(NodeId::new(ACROSS)).unwrap();
                            writer.add_label(NodeId::new(ACROSS + 1), "Person").unwrap();
                            writer
                                .remove_label(NodeId::new(ACROSS + 4), "Person")
                                .unwrap();
                            if commit {
                                writer.commit().unwrap();
                            } else {
                                writer.roll_back().unwrap();
                            }
                        });
                        assert!(wrote, "{case}: the writes ran between pages");
                        assert_eq!(pages, one, "{case}");
                        assert_eq!(listed(&store, labels, view), one, "{case}: at the view");
                        let now = listed(&store, labels, ReadView::latest());
                        assert_eq!(commit, now != latest, "{case}: the writes show after");
                        reading.roll_back().unwrap();
                    }
                }
            }
        }

        /// A reader's own creates after its first call are past the end:
        /// pages of one id, with a create after each, list the Persons there
        /// were.
        #[test]
        fn pages_never_list_what_the_reader_creates_after_the_first_call() {
            let (store, _) = store();
            let mut tx = Tx::begin(&store, 5);
            let view = ReadView::transaction(tx.id, tx.snapshot);
            let one = listed(&store, &["Person"], view);
            let mut created = 0;
            let pages = paged(&store, &["Person"], view, 1, 64, |_| {
                tx.create_node(&["Person"], &[]).unwrap();
                created += 1;
            });
            assert_eq!(pages, one);
            assert_eq!(
                listed(&store, &["Person"], view).len(),
                one.len() + created,
                "the view sees the creates"
            );
            tx.roll_back().unwrap();
        }
    }

    /// A store without backward edges reads a node's incoming edges by a scan of the
    /// edge table: every edge into it, ascending, across pages and row groups, the
    /// first and last row of a page among them, two in one block of the scan (rows 0
    /// and 1, rows 2,040 and 2,047), and none it deleted.
    #[test]
    fn an_incoming_scan_finds_every_edge_across_pages_and_groups() {
        use grafeo_common::types::EdgeId;

        let store = RowGroupStore::with_backward_edges(false);
        let target = store.create_node(&["Person"]);
        let other = store.create_node(&["Person"]);
        let rows = [0, 1, 2_040, 2_047, 2_048, 4_095, 65_535, 65_536, 65_600];
        let mut into = Vec::new();
        for row in 0..=65_600_u64 {
            if rows.contains(&row) {
                let edge = store.create_edge(other, target, "KNOWS");
                assert_eq!(edge.as_u64(), row, "an edge's id is its row");
                into.push(edge);
            } else {
                store.create_edge(other, other, "KNOWS");
            }
        }
        assert!(store.delete_edge(into.remove(4)));
        let found: Vec<EdgeId> = store
            .edges(target, Direction::Incoming, &[], ReadView::latest())
            .unwrap()
            .into_iter()
            .map(|(from, edge)| {
                assert_eq!(from, other);
                edge
            })
            .collect();
        assert_eq!(found, into);
    }
}
