//! The hot columns of a row group: one per property key, a typed vector
//! with presence bits.
//!
//! A column holds whatever values its rows get: it starts typed by its first
//! value (`Int64`, `Float64`, `Bool`, `String`) and turns into a column of
//! any values when a row gets a value of another type. Property columns are
//! not typed per graph (change target R11): no value is refused for its
//! type.
//!
//! A column holds the newest value of each row; what a row held before the
//! writes some readers must not see is in the column's update chains
//! (`updates`), which the reads at a version consult.
//!
//! A column is cold when it holds its values as encoded chunks: as a load
//! left them (in memory), or spilled (P8): written to a spill file whose
//! mapping the chunks read, so its values leave the heap. A spilled column
//! reads each row through its chunk's point view, as a loaded one does, and
//! comes back into memory when it is written (#412 decision Q9) or reloaded.

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use grafeo_common::change::PendingVersion;
use grafeo_common::memory::buffer::BufferManager;
use grafeo_common::types::{ArcStr, Value};
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::hash::FxHashMap;
use parking_lot::Mutex;

use super::Read;
use super::account::{ThawSink, granted_chunk};
use super::bitset::Bitset;
use super::residency::{ChunkRef, Missing, PartKind};
use super::section::Bounds;
use super::slots::GroupRows;
use super::updates::{KeptByRow, Updates, VECTORS};
use super::versions::VECTOR_ROWS;
use crate::codec::column_chunk::{
    ColumnChunk, DictCursor, DictView, LazyPointView, PointView, StringZoneMap, ZoneMap,
    decode_checked_chunk, decode_column_chunk_bytes, encode_column_chunk, read_zone_map,
    zone_map_bytes,
};
use crate::execution::operators::value_utils::ValueKinds;
use crate::graph::lpg::CompareOp;
use grafeo_common::change::Table;

/// The rows of a chunk a spill encodes: a vector of rows, so each chunk
/// stays small to encode and its zone map tight.
const SPILL_CHUNK_ROWS: usize = VECTOR_ROWS;

/// The values of a column's rows, by row, a page per vector of rows (see
/// [`GroupRows`]).
#[derive(Debug)]
enum Data {
    Int64(GroupRows<i64>),
    Float64(GroupRows<f64>),
    Bool(Bitset),
    String(GroupRows<ArcStr>),
    /// Values of any type, once the rows' types differ.
    Values(GroupRows<Value>),
}

impl Data {
    /// An empty column for values like `value`.
    fn for_value(value: &Value) -> Self {
        match value {
            Value::Int64(_) => Self::Int64(GroupRows::default()),
            Value::Float64(_) => Self::Float64(GroupRows::default()),
            Value::Bool(_) => Self::Bool(Bitset::default()),
            Value::String(_) => Self::String(GroupRows::default()),
            _ => Self::Values(GroupRows::default()),
        }
    }

    /// Writes `value` at `row` when it is of this column's type; returns
    /// whether it was. The vectors grow through [`GroupRows::put`]; what they
    /// hold is read through [`heap_bytes`](Self::heap_bytes).
    fn put(&mut self, row: usize, value: &Value) -> bool {
        match (self, value) {
            (Self::Int64(values), Value::Int64(v)) => values.put(row, *v, 0),
            (Self::Float64(values), Value::Float64(v)) => values.put(row, *v, 0.0),
            (Self::Bool(bits), Value::Bool(v)) => bits.put(row, *v),
            (Self::String(values), Value::String(v)) => {
                values.put(row, v.clone(), ArcStr::default());
            }
            (Self::Values(values), v) => values.put(row, v.clone(), Value::Null),
            _ => return false,
        }
        true
    }

    /// Whether [`put`](Self::put) takes `value` as it is typed.
    fn takes(&self, value: &Value) -> bool {
        matches!(
            (self, value),
            (Self::Int64(_), Value::Int64(_))
                | (Self::Float64(_), Value::Float64(_))
                | (Self::Bool(_), Value::Bool(_))
                | (Self::String(_), Value::String(_))
                | (Self::Values(_), _)
        )
    }

    /// The value at `row`, which the column holds.
    fn get(&self, row: usize) -> Value {
        match self {
            Self::Int64(values) => Value::Int64(*values.at(row)),
            Self::Float64(values) => Value::Float64(*values.at(row)),
            Self::Bool(bits) => Value::Bool(bits.get(row)),
            Self::String(values) => Value::String(values.at(row).clone()),
            Self::Values(values) => values.at(row).clone(),
        }
    }

    /// Calls `read` with the value at `row`, which the column holds; a value
    /// of a column of any values is lent, not copied.
    fn with_value<R>(&self, row: usize, read: impl FnOnce(&Value) -> R) -> R {
        match self {
            Self::Values(values) => read(values.at(row)),
            _ => read(&self.get(row)),
        }
    }

    /// How the value at `a` orders against the value at `b`, both held, as
    /// [`compare_for_range`](super::read::compare_for_range) orders them: in
    /// place, without making either a [`Value`].
    fn compare_rows(&self, a: usize, b: usize) -> Option<std::cmp::Ordering> {
        match self {
            Self::Int64(values) => Some(values.at(a).cmp(values.at(b))),
            Self::Float64(values) => values.at(a).partial_cmp(values.at(b)),
            Self::Bool(bits) => Some(bits.get(a).cmp(&bits.get(b))),
            Self::String(values) => Some(values.at(a).cmp(values.at(b))),
            Self::Values(values) => super::read::compare_for_range(values.at(a), values.at(b)),
        }
    }

    /// Frees what `row` holds on the heap.
    fn reset(&mut self, row: usize) {
        match self {
            Self::Int64(_) | Self::Float64(_) => {}
            Self::Bool(bits) => bits.clear(row),
            Self::String(values) => {
                if let Some(value) = values.get_mut(row) {
                    *value = ArcStr::default();
                }
            }
            Self::Values(values) => {
                if let Some(value) = values.get_mut(row) {
                    *value = Value::Null;
                }
            }
        }
    }

    /// The heap bytes the value at `row` holds besides the column's vector,
    /// as [`payload_bytes`](Self::payload_bytes) counts it; 0 past the rows.
    fn payload_at(&self, row: usize) -> usize {
        match self {
            Self::Int64(_) | Self::Float64(_) | Self::Bool(_) => 0,
            Self::String(values) => values.get(row).map_or(0, |value| value.len()),
            Self::Values(values) => values.get(row).map_or(0, Value::estimated_size_bytes),
        }
    }

    /// The heap bytes the values hold besides the column's own vectors: the
    /// bytes of strings, and of every value of another kind that holds any
    /// (vectors, bytes, lists, maps, paths, counters), as
    /// [`Value::estimated_size_bytes`] counts them. A value several rows
    /// share is counted for each.
    fn payload_bytes(&self) -> usize {
        match self {
            Self::Int64(_) | Self::Float64(_) | Self::Bool(_) => 0,
            Self::String(values) => values
                .pages()
                .flat_map(|(_, page)| page)
                .map(|value| value.len())
                .sum(),
            Self::Values(values) => values
                .pages()
                .flat_map(|(_, page)| page)
                .map(Value::estimated_size_bytes)
                .sum(),
        }
    }

    /// The heap bytes of the column's own vectors: their capacity, the one
    /// figure of their size both the walk and the account read.
    fn heap_bytes(&self) -> usize {
        match self {
            Self::Int64(values) => values.heap_bytes(),
            Self::Float64(values) => values.heap_bytes(),
            Self::Bool(bits) => bits.heap_bytes(),
            Self::String(values) => values.heap_bytes(),
            Self::Values(values) => values.heap_bytes(),
        }
    }
}

/// The numbers of a hot column without update chains ([`Column::numbers`]), with the rows that
/// hold one: a range tests them in place and makes a [`Value`] only of a row in range.
#[derive(Debug, Clone, Copy)]
pub(super) enum Numbers<'a> {
    Int64(&'a Bitset, &'a GroupRows<i64>),
    Float64(&'a Bitset, &'a GroupRows<f64>),
}

impl Numbers<'_> {
    /// Whether the value at `row` lies in `range`: `false` for a row without one, `None` where a
    /// bound gives it no order (a NaN), which the range's own test answers.
    #[inline]
    pub(super) fn in_range(
        self,
        row: usize,
        range: &crate::graph::traits::NumberRange,
    ) -> Option<bool> {
        use crate::graph::traits::Number;
        Some(match self {
            Self::Int64(present, values) => {
                present.get(row) && range.holds(Number::Int64(*values.at(row)))?
            }
            Self::Float64(present, values) => {
                present.get(row) && range.holds(Number::Float64(*values.at(row)))?
            }
        })
    }

    /// The value at `row`, which holds one.
    #[inline]
    pub(super) fn value(self, row: usize) -> Value {
        match self {
            Self::Int64(_, values) => Value::Int64(*values.at(row)),
            Self::Float64(_, values) => Value::Float64(*values.at(row)),
        }
    }
}

/// A column's values, decoded: typed vectors with presence bits.
#[derive(Debug)]
struct Hot {
    /// The rows with a value.
    present: Bitset,
    data: Data,
    /// The heap bytes the values hold besides the vectors (see
    /// [`Data::payload_bytes`]), kept as the values change.
    payload: usize,
    /// What rows held before the writes some readers must not see: a
    /// column with update chains is hot (a write thaws a cold column).
    updates: Updates<Option<Value>>,
    /// The rows of the least and the greatest value: a zone map of every
    /// version a reader may still see, which holds no value of its own.
    bound: Bound,
}

/// What the values of a hot column, in every version a reader may still
/// see, lie between: a zone map the planner prunes filters with. It names
/// the rows that hold the least and the greatest value and owns no value
/// (#712), so a value taken out or rolled back is not kept by the bound. A
/// side whose row is written with a value less extreme there, or taken
/// out, goes stale (`None`) and prunes nothing, while the other side still
/// prunes its half; a collect that leaves no kept version rebuilds it from
/// the live values.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Bound {
    /// No value yet.
    #[default]
    Empty,
    /// The rows of the least and the greatest value, each `None` once
    /// stale: later values do not narrow a stale side.
    Range {
        min: Option<usize>,
        max: Option<usize>,
    },
    /// Values that do not order against each other: anything may match.
    Any,
}

/// A [`Bound`] widened by values one at a time, with the values its sides
/// name: what a point view of a chunk of any values walks by the order of its
/// thawed column, so it proves what that would, and the zone in the file by
/// the order of the file.
#[derive(Debug)]
pub(crate) struct RangeWalk {
    bound: Bound,
    /// The values of the least and the greatest side, least first.
    extremes: [Value; 2],
}

impl Default for RangeWalk {
    fn default() -> Self {
        Self {
            bound: Bound::Empty,
            extremes: [Value::Null, Value::Null],
        }
    }
}

impl RangeWalk {
    /// Takes in `value`, named `key` (distinct per value), by `order`, the same for every value.
    pub(crate) fn take(
        &mut self,
        key: usize,
        value: Value,
        order: impl Fn(&Value, &Value) -> Option<std::cmp::Ordering>,
    ) {
        let least = match self.bound {
            Bound::Range { min, .. } => min,
            Bound::Empty | Bound::Any => None,
        };
        let extremes = &self.extremes;
        self.bound = self.bound.widened_by(key, |_, witness| {
            let extreme = &extremes[usize::from(Some(witness) != least)];
            order(&value, extreme)
        });
        if let Bound::Range { min, max } = self.bound {
            if min == Some(key) {
                self.extremes[0] = value.clone();
            }
            if max == Some(key) {
                self.extremes[1] = value;
            }
        }
    }

    /// The bound so far.
    pub(crate) fn bound(&self) -> Bound {
        self.bound
    }

    /// The least and the greatest value taken, `None` with none taken or
    /// with values that do not order against each other.
    pub(crate) fn into_range(self) -> Option<(Value, Value)> {
        match self.bound {
            Bound::Range {
                min: Some(_),
                max: Some(_),
            } => {
                let [min, max] = self.extremes;
                Some((min, max))
            }
            Bound::Empty | Bound::Range { .. } | Bound::Any => None,
        }
    }
}

impl Bound {
    /// `self` with the value of `row` in `data`, which holds it, taken in;
    /// `self` names no row whose value the write replaced unless
    /// [`written`](Self::written) kept it.
    fn widened(self, data: &Data, row: usize) -> Self {
        self.widened_by(row, |row, witness| data.compare_rows(row, witness))
    }

    /// [`widened`](Self::widened) with `compare` ordering the value of `row`
    /// against a witness's, `None` when they do not order: what a point view
    /// of a chunk of any values widens by, so a chunk proves what its thawed
    /// column would.
    pub(crate) fn widened_by(
        self,
        row: usize,
        compare: impl Fn(usize, usize) -> Option<std::cmp::Ordering>,
    ) -> Self {
        use std::cmp::Ordering;

        let (min, max) = match self {
            Self::Any => return self,
            Self::Empty => {
                return Self::Range {
                    min: Some(row),
                    max: Some(row),
                };
            }
            Self::Range { min, max } => (min, max),
        };
        // A side the value does not order against: anything may match.
        let side = |witness: Option<usize>, moves: Ordering| match witness {
            None => Some(None),
            Some(witness) => {
                compare(row, witness).map(|order| Some(if order == moves { row } else { witness }))
            }
        };
        match (side(min, Ordering::Less), side(max, Ordering::Greater)) {
            (Some(min), Some(max)) => Self::Range { min, max },
            _ => Self::Any,
        }
    }

    /// What is left of `self` once `value` replaces the value of `row` in
    /// `data`, read before the write: a side whose row it is stays when the
    /// value is at least as extreme there (the one it replaces lies inside
    /// the new range), and goes stale otherwise; a row that is both sides
    /// keeps them only with an equal value, as other rows and readers may
    /// still hold the old one.
    fn written(self, data: &Data, row: usize, value: &Value) -> Self {
        use std::cmp::Ordering;

        let Self::Range { min, max } = self else {
            return self;
        };
        let (on_min, on_max) = (min == Some(row), max == Some(row));
        if !on_min && !on_max {
            return self;
        }
        let order = data.with_value(row, |old| super::read::compare_for_range(value, old));
        let keeps = |moves: Ordering| matches!(order, Some(order) if order == moves || order == Ordering::Equal);
        if on_min && on_max {
            return if order == Some(Ordering::Equal) {
                self
            } else {
                Self::Range {
                    min: None,
                    max: None,
                }
            };
        }
        Self::Range {
            min: min.filter(|_| !on_min || keeps(Ordering::Less)),
            max: max.filter(|_| !on_max || keeps(Ordering::Greater)),
        }
    }

    /// Whether a value the bound covers may meet a value by `op`, which
    /// `to_witness` orders against a witness's value (`None`: they do not
    /// order, so it may): a stale side bounds nothing.
    pub(crate) fn might_match(
        self,
        op: crate::graph::lpg::CompareOp,
        to_witness: impl Fn(usize) -> Option<std::cmp::Ordering>,
    ) -> bool {
        use std::cmp::Ordering;

        use crate::graph::lpg::CompareOp;

        let (min, max) = match self {
            Self::Empty => return false,
            Self::Any => return true,
            Self::Range { min, max } => (min, max),
        };
        // How the value orders against a live side; `Err` when it does not.
        let side = |witness: Option<usize>| match witness {
            None => Ok(None),
            Some(witness) => to_witness(witness).map(Some).ok_or(()),
        };
        let (Ok(to_min), Ok(to_max)) = (side(min), side(max)) else {
            return true;
        };
        // Whether the side, when live, allows the match.
        let at_min = |allows: fn(Ordering) -> bool| to_min.is_none_or(allows);
        let at_max = |allows: fn(Ordering) -> bool| to_max.is_none_or(allows);
        match op {
            CompareOp::Eq => {
                at_min(|order| order != Ordering::Less)
                    && at_max(|order| order != Ordering::Greater)
            }
            CompareOp::Ne => !(to_min == Some(Ordering::Equal) && to_max == Some(Ordering::Equal)),
            CompareOp::Lt => at_min(|order| order == Ordering::Greater),
            CompareOp::Le => at_min(|order| order != Ordering::Less),
            CompareOp::Gt => at_max(|order| order == Ordering::Less),
            CompareOp::Ge => at_max(|order| order != Ordering::Greater),
        }
    }

    /// Whether a side is stale: it bounds nothing until a collect rebuilds
    /// it.
    fn is_stale(self) -> bool {
        matches!(self, Self::Range { min, max } if min.is_none() || max.is_none())
    }

    /// What is left of `self` once the value of `row` is taken out: a side
    /// whose row it is goes stale.
    fn taken(self, row: usize) -> Self {
        match self {
            Self::Range { min, max } => Self::Range {
                min: min.filter(|&witness| witness != row),
                max: max.filter(|&witness| witness != row),
            },
            Self::Empty | Self::Any => self,
        }
    }

    /// `self` over `data` with `value` covered too, which only a kept version
    /// holds: no row names it, so a side it lies beyond, or does not order
    /// against, goes stale, and both do for one of another type than `data`
    /// (see [`HotRows::may_keep_another_type`]).
    fn covering_kept(self, data: &Data, value: &Value) -> Self {
        use std::cmp::Ordering;

        let side = |witness: Option<usize>, beyond: Ordering| {
            witness.filter(|&row| {
                data.takes(value)
                    && data
                        .with_value(row, |live| super::read::compare_for_range(value, live))
                        .is_some_and(|order| order != beyond)
            })
        };
        match self {
            Self::Any => self,
            Self::Empty => Self::Range {
                min: None,
                max: None,
            },
            Self::Range { min, max } => Self::Range {
                min: side(min, Ordering::Less),
                max: side(max, Ordering::Greater),
            },
        }
    }
}

/// Whether a string of a chunk with the zone map `zone` may meet the string
/// `value` by `op`, as strings order (by their bytes): no string is below
/// `zone.min`, which is below the least one when cut, nor above `zone.max`,
/// or at it when cut.
fn strings_might_match(
    zone: &StringZoneMap,
    op: crate::graph::lpg::CompareOp,
    value: &[u8],
) -> bool {
    use crate::graph::lpg::CompareOp;

    let (min, max) = (zone.min.as_slice(), zone.max.as_slice());
    match op {
        CompareOp::Eq => std::str::from_utf8(value).is_ok_and(|value| zone.may_hold(value)),
        CompareOp::Ne => true,
        CompareOp::Lt => min < value,
        CompareOp::Le if zone.min_exact => min <= value,
        CompareOp::Le => min < value,
        CompareOp::Gt => value < max,
        CompareOp::Ge if zone.max_exact => value <= max,
        CompareOp::Ge => value < max,
    }
}

/// Whether a string between `min` and `max`, as bounds order strings, may start with `prefix`: a
/// string that does is at or above it, and below a least string that is past it without starting
/// with it.
fn bounds_might_start_with(min: &[u8], max_at_or_above: bool, prefix: &[u8]) -> bool {
    max_at_or_above && (min <= prefix || min.starts_with(prefix))
}

/// Whether a string of a chunk with the zone map `zone` may start with `prefix` (see
/// [`strings_might_match`]: a cut `min` is at or below the least string).
pub(super) fn strings_might_start_with(zone: &StringZoneMap, prefix: &[u8]) -> bool {
    bounds_might_start_with(
        &zone.min,
        strings_might_match(zone, crate::graph::lpg::CompareOp::Ge, prefix),
        prefix,
    )
}

/// Whether `value` is a null, which never compares and never raises, or of
/// `kind`'s one kind.
fn value_holds_only_kind(value: &Value, kind: ValueKinds) -> bool {
    kind.is_one() && (matches!(value, Value::Null) || ValueKinds::of(value) == kind)
}

/// Whether every value a hot column's bound covers is of `kind`'s kind or a
/// null: `None` when the bound saw values that do not order, or a side is
/// stale, which says nothing about the kinds.
fn bound_holds_only_kind(hot: &Hot, kind: ValueKinds) -> Option<bool> {
    match hot.bound {
        Bound::Empty => Some(true),
        Bound::Range {
            min: Some(min),
            max: Some(max),
        } => Some(
            hot.data
                .with_value(min, |min| value_holds_only_kind(min, kind))
                && hot
                    .data
                    .with_value(max, |max| value_holds_only_kind(max, kind)),
        ),
        Bound::Range { .. } | Bound::Any => None,
    }
}

impl Hot {
    /// The least and the greatest value the bound covers, when it is a
    /// range with no stale side.
    fn bound_range(&self) -> Option<(Value, Value)> {
        match self.bound {
            Bound::Range {
                min: Some(min),
                max: Some(max),
            } => Some((self.data.get(min), self.data.get(max))),
            Bound::Empty | Bound::Range { .. } | Bound::Any => None,
        }
    }

    /// Whether a value the bound covers may meet `value` by `op`: a stale
    /// side bounds nothing.
    fn might_match(&self, op: crate::graph::lpg::CompareOp, value: &Value) -> bool {
        self.bound.might_match(op, |witness| {
            self.data.with_value(witness, |bound| {
                super::read::compare_for_range(value, bound)
            })
        })
    }

    /// Builds a bound with a stale side anew from the live values, once no
    /// version is kept that a reader could see instead: the live side comes
    /// out as it was (its row holds the extreme of the live values).
    fn rebuild_stale_bound(&mut self) {
        if self.bound.is_stale() && self.updates.is_empty() {
            self.bound = self
                .present
                .rows()
                .fold(Bound::Empty, |bound, row| bound.widened(&self.data, row));
        }
    }

    /// The value at `row`, if it has one.
    fn get(&self, row: usize) -> Option<Value> {
        self.present.get(row).then(|| self.data.get(row))
    }

    /// Sets the value at `row`.
    fn set(&mut self, row: usize, value: &Value) {
        let replaced = self.data.payload_at(row);
        self.set_replacing(row, value, replaced);
    }

    /// [`set`](Self::set) of a row whose value holds `replaced` bytes (see
    /// [`Data::payload_at`]), which the caller measured: each value is
    /// measured once.
    fn set_replacing(&mut self, row: usize, value: &Value, replaced: usize) {
        if self.present.get(row) {
            self.bound = self.bound.written(&self.data, row, value);
        }
        if self.data.put(row, value) {
            self.payload = super::sub_count(self.payload + self.data.payload_at(row), replaced);
        } else {
            if self.present.is_empty() {
                // Every row was taken out: the values hold nothing.
                self.data = Data::for_value(value);
            } else {
                // Another type: every row's value moves to a column of any
                // values.
                let mut values = GroupRows::default();
                for present in self.present.rows() {
                    values.put(present, self.data.get(present), Value::Null);
                }
                self.data = Data::Values(values);
            }
            self.payload = self.data.payload_bytes();
            let replaced = self.data.payload_at(row);
            let typed = self.data.put(row, value);
            debug_assert!(typed, "a column of any values takes every value");
            self.payload = super::sub_count(self.payload + self.data.payload_at(row), replaced);
        }
        self.present.set(row);
        self.bound = self.bound.widened(&self.data, row);
    }

    /// Takes the value at `row` out, if it has one.
    fn take(&mut self, row: usize) -> Option<Value> {
        let replaced = self.data.payload_at(row);
        self.take_replacing(row, replaced)
    }

    /// [`take`](Self::take) of a row whose value holds `replaced` bytes,
    /// which the caller measured.
    fn take_replacing(&mut self, row: usize, replaced: usize) -> Option<Value> {
        let value = self.get(row)?;
        self.bound = self.bound.taken(row);
        self.present.clear(row);
        self.payload = super::sub_count(self.payload, replaced);
        self.data.reset(row);
        Some(value)
    }

    /// The value at `row` as `read` sees it: the newest, unless a write
    /// `read` does not see replaced what it reads. A column without chains,
    /// the common case, reads in place after one test.
    fn get_at(&self, row: usize, read: Read) -> Option<Value> {
        if !self.updates.is_empty()
            && let Some(saved) = self.updates.saved(row, read)
        {
            return saved.clone();
        }
        self.get(row)
    }

    /// Gives back the value pages of the vectors `vectors` names (see
    /// [`GroupRows::free_pages`]), which hold no value; the presence bits
    /// stay.
    fn free_pages(&mut self, vectors: u32) -> usize {
        match &mut self.data {
            Data::Int64(values) => values.free_pages(vectors),
            Data::Float64(values) => values.free_pages(vectors),
            Data::Bool(_) => 0,
            Data::String(values) => values.free_pages(vectors),
            Data::Values(values) => values.free_pages(vectors),
        }
    }

    /// The heap bytes of its presence bits, its values and what they hold
    /// (the update chains are counted with the versions): a walk of every
    /// value, for the oracle.
    fn heap_bytes(&self) -> usize {
        self.present.heap_bytes() + self.data.heap_bytes() + self.data.payload_bytes()
    }

    /// [`heap_bytes`](Self::heap_bytes) from what the column keeps as its
    /// values change: a few loads.
    fn counted_bytes(&self) -> usize {
        self.present.heap_bytes() + self.data.heap_bytes() + self.payload
    }

    /// The decoded values of `chunks`; [`OnFile`] for the first chunk only
    /// the file holds, before any value is decoded.
    fn decode(chunks: &[ColdChunk]) -> std::result::Result<Result<Self>, OnFile> {
        if let Some(on_file) = first_on_file(chunks) {
            return Err(on_file);
        }
        let mut hot = Self {
            present: Bitset::default(),
            // Typed by its first value (see `set`), as a written column is.
            data: Data::Int64(GroupRows::default()),
            payload: 0,
            updates: Updates::default(),
            bound: Bound::Empty,
        };
        for (index, chunk) in chunks.iter().enumerate() {
            let bytes = chunk.bytes(index)?;
            let decoded = match decode_column_chunk_bytes(bytes, chunk.codec, chunk.row_count) {
                Ok(decoded) => decoded,
                Err(error) => return Ok(Err(error)),
            };
            for (offset, value) in decoded.values {
                hot.set(chunk.first_row + offset as usize, &value);
            }
        }
        Ok(Ok(hot))
    }
}

/// Where a cold chunk's bytes are.
#[derive(Debug)]
enum Body {
    /// In memory, as the load fetched them or a compression built them.
    Memory {
        bytes: Bytes,
        point: Arc<LazyPointView>,
    },
    /// In a spill file, mapped: off the heap.
    Spilled {
        bytes: Bytes,
        point: Arc<LazyPointView>,
    },
    /// Only in the database file, read back at first use. What bounds its
    /// values stays, so a scan skips the chunk without loading it.
    OnFile { bounds: Bounds },
}

/// A chunk of a column only the file holds: its index in the column's chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct OnFile(pub(super) u32);

impl OnFile {
    /// The chunk at `index` of a column's chunks.
    fn at(index: usize) -> Self {
        Self(u32::try_from(index).expect("a column of a row group has fewer than 2^32 chunks"))
    }
}

/// [`OnFile`] of the chunk at `index`: the cold case of a point read, out of its line.
#[cold]
#[inline(never)]
fn on_file(index: usize) -> OnFile {
    OnFile::at(index)
}

/// The first of `chunks` only the file holds.
fn first_on_file(chunks: &[ColdChunk]) -> Option<OnFile> {
    chunks
        .iter()
        .position(|chunk| matches!(chunk.body, Body::OnFile { .. }))
        .map(OnFile::at)
}

/// Where a batch read is in one column ([`Column::value_in`]): the cold chunk of the last row it
/// read, kept while its rows stay in that chunk, and where it is in the chunk's dictionary.
///
/// It holds one chunk at a time, a share of its bytes and view (no copy), for one batch call at
/// most: the batch makes it inside the store's read and drops it there. Until it moves to another
/// chunk or the batch ends, two things wait for it as they would for a point read of the chunk: a
/// spill's memory relief (the chunk's heap bytes stay) and a spill file's removal (a spilled chunk
/// keeps its file mapped). A spill, a reload, a thaw and an eviction change a column only through
/// the store's write side, which the batch's read excludes; should one change it between two rows,
/// the column's hot form is read first and the kept chunk still reads the values it was cut from.
#[derive(Debug)]
pub(super) struct ColumnCursor {
    /// The rows the batch asks.
    rows: usize,
    chunk: Option<CursorChunk>,
    dict: DictCursor,
}

impl ColumnCursor {
    /// A cursor for a batch that asks `rows` rows.
    pub(super) fn new(rows: usize) -> Self {
        Self {
            rows,
            chunk: None,
            dict: DictCursor::default(),
        }
    }

    /// Leaves the column it read: the rows of the next one are in other chunks.
    pub(super) fn leave(&mut self) {
        self.chunk = None;
    }
}

/// The chunk a [`ColumnCursor`] reads: what its [`ColdChunk`] says of it.
#[derive(Debug)]
struct CursorChunk {
    first_row: usize,
    row_count: u32,
    codec: u8,
    bytes: Bytes,
    point: Arc<LazyPointView>,
}

impl CursorChunk {
    /// Whether it holds the row.
    fn holds(&self, row: usize) -> bool {
        row.checked_sub(self.first_row)
            .is_some_and(|offset| offset < self.row_count as usize)
    }

    /// Its point view.
    fn view(&self) -> &PointView {
        self.point.get(&self.bytes, self.codec, self.row_count)
    }
}

/// A column chunk as the file holds it, kept encoded: the values of rows
/// `[first_row, first_row + row_count)` of the row group.
#[derive(Debug)]
struct ColdChunk {
    first_row: usize,
    row_count: u32,
    codec: u8,
    body: Body,
    /// What it takes decoded ([`decoded_size`]); an estimate, or 0 for not
    /// known, until `checked`.
    decoded: usize,
    /// The database file's chunk it is read from: `None` for one a
    /// compression or a spill built, which stays in memory.
    file: Option<ChunkRef>,
    /// Whether its bytes were checked to hold what they must
    /// ([`checked_size`]): always so in memory; a chunk only the file holds
    /// is checked by its first load.
    checked: bool,
}

impl ColdChunk {
    /// What the chunk takes decoded (see [`decoded_size`]), for the grant a
    /// thaw of it asks for.
    fn decoded_bytes(&self) -> usize {
        self.decoded
    }

    /// Whether it holds the row.
    fn holds(&self, row: usize) -> bool {
        row.checked_sub(self.first_row)
            .is_some_and(|offset| offset < self.row_count as usize)
    }

    /// Its bytes, in memory or mapped; [`OnFile`] (its index `index` in the
    /// column) when only the file holds them.
    fn bytes(&self, index: usize) -> std::result::Result<&Bytes, OnFile> {
        match &self.body {
            Body::Memory { bytes, .. } | Body::Spilled { bytes, .. } => Ok(bytes),
            Body::OnFile { .. } => Err(OnFile::at(index)),
        }
    }

    /// Its point view; [`OnFile`] (its index `index` in the column) when
    /// only the file holds it.
    fn point(&self, index: usize) -> std::result::Result<&PointView, OnFile> {
        match &self.body {
            Body::Memory { bytes, point } | Body::Spilled { bytes, point } => {
                Ok(point.get(bytes, self.codec, self.row_count))
            }
            Body::OnFile { .. } => Err(OnFile::at(index)),
        }
    }

    /// Whether its bytes are in a spill file.
    fn is_spilled(&self) -> bool {
        matches!(self.body, Body::Spilled { .. })
    }

    /// The bytes it holds on the heap (a spilled or an unloaded chunk's are
    /// in their file).
    fn heap_bytes(&self) -> usize {
        match &self.body {
            Body::Memory { bytes, .. } => bytes.len(),
            Body::Spilled { .. } | Body::OnFile { .. } => 0,
        }
    }

    /// The bytes it holds in a spill file.
    fn spilled_bytes(&self) -> usize {
        match &self.body {
            Body::Spilled { bytes, .. } => bytes.len(),
            Body::Memory { .. } | Body::OnFile { .. } => 0,
        }
    }

    /// The file chunk to read it from, while only the file holds it.
    fn on_file(&self) -> Option<FileChunk> {
        matches!(self.body, Body::OnFile { .. })
            .then(|| self.file_chunk())
            .flatten()
    }

    /// The file chunk it is read from, with what is known of it.
    fn file_chunk(&self) -> Option<FileChunk> {
        self.file.map(|file| FileChunk {
            file,
            bounds: self.bounds(),
            decoded: self.decoded,
            checked: self.checked,
        })
    }

    /// What bounds its values, as the file's zone stream says it: its
    /// header's zone map, else the kinds its point view saw.
    fn bounds(&self) -> Bounds {
        let bytes = match &self.body {
            Body::Memory { bytes, .. } | Body::Spilled { bytes, .. } => bytes,
            Body::OnFile { bounds } => return bounds.clone(),
        };
        match zone_map_bytes(bytes, self.codec, self.row_count) {
            Ok(zone) if !zone.is_empty() => Bounds::ZoneMap(zone.into()),
            _ => self
                .point(0)
                .ok()
                .and_then(PointView::value_kinds)
                .filter(|kinds| kinds.to_file().is_some())
                .map_or(Bounds::Unknown, Bounds::Kinds),
        }
    }

    /// Whether it is in memory and read from a file chunk: it can go back to
    /// the file.
    fn is_clean(&self) -> bool {
        self.file.is_some() && matches!(self.body, Body::Memory { .. })
    }

    /// The heap bytes of its point view.
    fn view_bytes(&self) -> usize {
        match &self.body {
            Body::Memory { point, .. } | Body::Spilled { point, .. } => point.heap_bytes(),
            Body::OnFile { .. } => 0,
        }
    }

    #[cfg(feature = "testing-residency")]
    /// Back to the file, when it is clean: its bytes, to be dropped outside
    /// the store's lock. What bounds its values stays.
    fn evict(&mut self) -> Option<Bytes> {
        if !self.is_clean() {
            return None;
        }
        let bounds = self.bounds();
        match std::mem::replace(&mut self.body, Body::OnFile { bounds }) {
            Body::Memory { bytes, .. } => Some(bytes),
            Body::Spilled { .. } | Body::OnFile { .. } => None,
        }
    }

    /// Puts `bytes`, read from `file`, back in: when it is on file and still
    /// read from `file`. `decoded` is what they take decoded, from the check
    /// its first load makes ([`checked_size`]).
    fn install(
        &mut self,
        file: &ChunkRef,
        bytes: Bytes,
        decoded: Option<usize>,
        spilled: bool,
    ) -> Result<super::residency::Installed> {
        use super::residency::Installed;
        if !matches!(self.body, Body::OnFile { .. }) {
            return Ok(Installed::Raced);
        }
        if self.file.as_ref() != Some(file) {
            return Ok(Installed::Moved);
        }
        debug_assert!(
            self.checked || decoded.is_some(),
            "the first load of a chunk checks it"
        );
        let point = Arc::new(LazyPointView::new(&bytes, self.codec, self.row_count)?);
        if let Some(decoded) = decoded {
            self.decoded = decoded;
            self.checked = true;
        }
        self.body = if spilled {
            Body::Spilled { bytes, point }
        } else {
            Body::Memory { bytes, point }
        };
        Ok(Installed::Done)
    }

    /// Whether a value of the chunk (`index` in its column) may meet `value`
    /// by `op`: by its zone map, which leaves NaN out and so bounds no `<>`,
    /// else by its point view's bound; a chunk with neither may.
    fn might_match(&self, index: usize, op: CompareOp, value: &Value) -> bool {
        match self.zone_map() {
            Some(zone) => zone_might_match(&zone, op, value),
            None => match self.point(index) {
                Ok(point) => point.might_match(op, value),
                Err(_) => true,
            },
        }
    }

    /// Whether every value of the chunk (`index` in its column) is of `kind`'s
    /// kind or a null; `None` when neither its zone map nor the kinds its
    /// point view saw say it.
    fn holds_only_kind(&self, index: usize, kind: ValueKinds) -> Option<bool> {
        if let Body::OnFile { bounds } = &self.body {
            return bounds_hold_only_kind(bounds, self.codec, kind);
        }
        match self.zone_map() {
            Some(zone) => Some(zone_holds_only_kind(&zone, kind)),
            // Values of several kinds keep no bounds: their view knows the kinds.
            None => Some(kinds_are_only(self.point(index).ok()?.value_kinds()?, kind)),
        }
    }

    /// The zone map its header holds, or the one kept for a chunk only the
    /// file holds; `None` when it has none or its header cannot be read.
    fn zone_map(&self) -> Option<ZoneMap> {
        match &self.body {
            Body::Memory { bytes, .. } | Body::Spilled { bytes, .. } => {
                read_zone_map(bytes, self.codec, self.row_count).ok()?
            }
            Body::OnFile { bounds } => bounds.zone_map(self.codec),
        }
    }
}

/// Whether a value of a chunk with the zone map `zone` may meet `value` by
/// `op`. A zone map leaves NaN out and so bounds no `<>`.
pub(super) fn zone_might_match(zone: &ZoneMap, op: CompareOp, value: &Value) -> bool {
    match zone {
        _ if op == CompareOp::Ne => true,
        ZoneMap::Values(min, max) => {
            let extremes = [min, max];
            Bound::Range {
                min: Some(0),
                max: Some(1),
            }
            .might_match(op, |witness| {
                let extreme = extremes[witness];
                if share_a_large_float(value, extreme) {
                    return None;
                }
                super::read::compare_for_range(value, extreme)
            })
        }
        // A value of another kind does not order against strings.
        ZoneMap::Strings(zone) => value
            .as_str()
            .is_none_or(|string| strings_might_match(zone, op, string.as_bytes())),
    }
}

/// Whether `a` and `b` are numbers from 2^53 on with the same nearest float. The bounds in a file
/// order such a decimal and the float by the float's text, which is another number, so a bound may
/// leave one of them out.
fn share_a_large_float(a: &Value, b: &Value) -> bool {
    large_float(a).is_some_and(|float| large_float(b) == Some(float))
}

/// The nearest float of a number from 2^53 on, `None` for any other value.
fn large_float(value: &Value) -> Option<f64> {
    const LARGE: u64 = 1 << 53;
    match value {
        Value::Int64(int) => (int.unsigned_abs() >= LARGE).then_some(*int as f64),
        Value::Float64(float) => (float.abs() >= LARGE as f64).then_some(*float),
        // The size first: a decimal becomes a float through its text.
        Value::Decimal(decimal) => decimal
            .trunc_to_i64()
            .is_none_or(|whole| whole.unsigned_abs() >= LARGE)
            .then(|| decimal.to_f64()),
        _ => None,
    }
}

/// Whether every value of a chunk with the zone map `zone` is of `kind`'s kind.
fn zone_holds_only_kind(zone: &ZoneMap, kind: ValueKinds) -> bool {
    match zone {
        ZoneMap::Values(min, max) => {
            value_holds_only_kind(min, kind) && value_holds_only_kind(max, kind)
        }
        // A dictionary chunk holds strings only.
        ZoneMap::Strings(_) => kind == ValueKinds::STRINGS,
    }
}

/// Whether values of the kinds `kinds` are all of `kind`'s kind.
fn kinds_are_only(kinds: ValueKinds, kind: ValueKinds) -> bool {
    kind.is_one() && kinds.within(kind)
}

/// Whether every value of a chunk of `codec` with `bounds` is of `kind`'s kind
/// or a null; `None` when they do not say.
fn bounds_hold_only_kind(bounds: &Bounds, codec: u8, kind: ValueKinds) -> Option<bool> {
    match bounds {
        Bounds::Unknown => None,
        Bounds::ZoneMap(_) => Some(zone_holds_only_kind(&bounds.zone_map(codec)?, kind)),
        Bounds::Kinds(kinds) => Some(kinds_are_only(*kinds, kind)),
    }
}

/// How a vector grows as [`grow_rows`] (or a [`Bitset`]) grows it to a
/// length at a time: as the standard library's amortized growth does, to
/// twice its capacity, at least the length asked for, at least four.
#[derive(Debug, Default, Clone, Copy)]
struct Growth {
    len: usize,
    cap: usize,
}

impl Growth {
    fn to(&mut self, len: usize) {
        if len > self.len {
            if len > self.cap {
                self.cap = (self.cap * 2).max(len).max(4);
            }
            self.len = len;
        }
    }
}

/// How a [`GroupRows`] grows as rows are put in it in order: its page list
/// to the highest vector, and each page to its highest row (see
/// [`GroupRows::put`]).
#[derive(Debug, Default, Clone, Copy)]
struct PagedGrowth {
    list: Growth,
    pages: [Growth; VECTORS],
}

impl PagedGrowth {
    fn put(&mut self, row: usize) {
        let (vector, at) = (row / VECTOR_ROWS, row % VECTOR_ROWS);
        self.list.to(vector + 1);
        // A put past a page's end fills to the row, then pushes it.
        self.pages[vector].to(at);
        self.pages[vector].to(at + 1);
    }

    /// The heap bytes, for values of `slot` bytes.
    fn bytes(&self, slot: usize, list_slot: usize) -> usize {
        self.list.cap * list_slot + self.pages.iter().map(|page| page.cap * slot).sum::<usize>()
    }
}

/// What a chunk's `values` (its rows' offsets from `first_row`, in order,
/// none null) take decoded in a column of their own, as
/// [`Hot::counted_bytes`] counts a [`Hot::decode`] of the chunk: the
/// vector of values to the last row and the presence bits as they grow,
/// what the values hold, and the bounds' values. Measured from the decode a
/// load makes to check the chunk, or the values a spill encodes.
pub(super) fn decoded_size(first_row: usize, values: &[(u32, Value)]) -> usize {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Int64,
        Float64,
        Bool,
        String,
        Any,
    }
    let kind_of = |value: &Value| match value {
        Value::Int64(_) => Kind::Int64,
        Value::Float64(_) => Kind::Float64,
        Value::Bool(_) => Kind::Bool,
        Value::String(_) => Kind::String,
        _ => Kind::Any,
    };
    let held = |kind: Kind, value: &Value| match (kind, value) {
        (Kind::String, Value::String(text)) => text.len(),
        (Kind::Any, value) => value.estimated_size_bytes(),
        _ => 0,
    };
    let mut kind: Option<Kind> = None;
    // The pages of a typed column, or the bits of a column of booleans.
    let mut data = PagedGrowth::default();
    let mut bits = Growth::default();
    let mut present = Growth::default();
    let mut payload = 0;
    for (index, (offset, value)) in values.iter().enumerate() {
        let row = first_row + *offset as usize;
        let this = kind_of(value);
        let current = match kind {
            None => this,
            Some(current) if current == this || current == Kind::Any => current,
            // Another type: the rows so far move to a column of any values,
            // rebuilt row by row.
            Some(_) => {
                data = PagedGrowth::default();
                for (offset, _) in &values[..index] {
                    data.put(first_row + *offset as usize);
                }
                payload = values[..index]
                    .iter()
                    .map(|(_, value)| value.estimated_size_bytes())
                    .sum();
                Kind::Any
            }
        };
        kind = Some(current);
        match current {
            // A false is a bit left unset: nothing grows.
            Kind::Bool => {
                if matches!(value, Value::Bool(true)) {
                    bits.to(row / 64 + 1);
                }
            }
            _ => data.put(row),
        }
        payload += held(current, value);
        present.to(row / 64 + 1);
    }
    let paged = |slot: usize, list_slot: usize| data.bytes(slot, list_slot);
    let held = match kind {
        Some(Kind::Int64) => paged(size_of::<i64>(), size_of::<Vec<i64>>()),
        Some(Kind::Float64) => paged(size_of::<f64>(), size_of::<Vec<f64>>()),
        Some(Kind::Bool) => bits.cap * size_of::<u64>(),
        Some(Kind::String) => paged(size_of::<ArcStr>(), size_of::<Vec<ArcStr>>()),
        Some(Kind::Any) => paged(size_of::<Value>(), size_of::<Vec<Value>>()),
        None => 0,
    };
    present.cap * size_of::<u64>() + held + payload
}

/// What a hot column holds, as the account counts it.
fn counts_of_hot(hot: &Hot) -> ColumnCounts {
    ColumnCounts {
        hot: hot.counted_bytes(),
        updates: hot.updates.counted_bytes(),
        ..ColumnCounts::default()
    }
}

/// What to load for chunk `chunk` of key `key`'s column of row group `group`
/// of `table` (see [`Columns::missing`], for a caller that holds the columns
/// mutably).
fn missing(table: Table, group: u64, key: u32, chunk: OnFile) -> Missing {
    Missing::new(
        table,
        group,
        PartKind::ColumnChunk {
            key,
            chunk: chunk.0,
        },
    )
}

/// The heap bytes of a cold column's chunk list and point views, besides
/// the chunks' bytes.
fn cold_meta_bytes(cold: &Vec<ColdChunk>) -> usize {
    cold.capacity() * std::mem::size_of::<ColdChunk>()
        + cold.iter().map(ColdChunk::view_bytes).sum::<usize>()
}

/// The bytes of a cold column's chunks in memory (a spilled chunk's are in
/// its file).
fn cold_chunk_bytes(cold: &[ColdChunk]) -> usize {
    cold.iter().map(ColdChunk::heap_bytes).sum()
}

/// A column as a read of all its rows finds it (see [`Columns::read`]).
pub(super) enum ColumnRead<'a> {
    /// Decoded.
    Hot(HotRows<'a>),
    /// Still encoded: what to read, each chunk's bytes held apart from the column.
    Cold(Vec<ColdRows>),
}

/// A hot column's values, as far as they compare by their kind.
pub(super) enum HotValues<'a> {
    /// Integers by row: only the rows with a value mean anything.
    Int64(&'a GroupRows<i64>),
    /// Floats by row: only the rows with a value mean anything.
    Float64(&'a GroupRows<f64>),
    /// Strings by row: only the rows with a value mean anything.
    String(&'a GroupRows<ArcStr>),
    /// Anything else: read a row with [`HotRows::get`].
    Other,
}

/// A hot column, read.
pub(super) struct HotRows<'a>(&'a Hot);

impl<'a> HotRows<'a> {
    /// The rows with a newest value.
    pub(super) fn present(&self) -> &'a Bitset {
        &self.0.present
    }

    /// Its values.
    pub(super) fn values(&self) -> HotValues<'a> {
        match &self.0.data {
            Data::Int64(values) => HotValues::Int64(values),
            Data::Float64(values) => HotValues::Float64(values),
            Data::String(values) => HotValues::String(values),
            Data::Bool(_) | Data::Values(_) => HotValues::Other,
        }
    }

    /// The newest value at `row`, if it has one.
    pub(super) fn get(&self, row: usize) -> Option<Value> {
        self.0.get(row)
    }

    /// Whether a version a reader may see may hold a value of another type than the column's
    /// values. A column takes another type only once every row's value was taken out, which leaves
    /// no side of its bound live, as a load of such a version does.
    pub(super) fn may_keep_another_type(&self) -> bool {
        !self.0.updates.is_empty()
            && matches!(
                self.0.bound,
                Bound::Any
                    | Bound::Range {
                        min: None,
                        max: None
                    }
            )
    }

    /// Whether a value the column held in any version a reader may see may equal one of `sorted`,
    /// integers: one search of a long list, by the column's bounds.
    pub(super) fn might_hold_an_integer_of(&self, sorted: &[i64]) -> bool {
        match self.0.bound_range() {
            Some((Value::Int64(min), Value::Int64(max))) => sorted
                .get(sorted.partition_point(|target| *target < min))
                .is_some_and(|target| *target <= max),
            _ => sorted
                .iter()
                .any(|target| self.might_equal(&Value::Int64(*target))),
        }
    }

    /// [`might_hold_an_integer_of`](Self::might_hold_an_integer_of), of strings.
    pub(super) fn might_hold_a_string_of(&self, sorted: &[ArcStr]) -> bool {
        match self.0.bound_range() {
            Some((Value::String(min), Value::String(max))) => sorted
                .get(sorted.partition_point(|target| *target < min))
                .is_some_and(|target| *target <= max),
            _ => sorted
                .iter()
                .any(|target| self.might_equal(&Value::String(target.clone()))),
        }
    }

    /// Whether a string the column held in any version a reader may see may start with `prefix`,
    /// by the column's bounds.
    pub(super) fn might_hold_a_string_starting_with(&self, prefix: &str) -> bool {
        match self.0.bound_range() {
            Some((Value::String(min), Value::String(max))) => {
                bounds_might_start_with(min.as_bytes(), max.as_str() >= prefix, prefix.as_bytes())
            }
            _ => true,
        }
    }

    /// Whether a value the column held in any version a reader may see may equal `value`, of the
    /// kind of the column's values.
    pub(super) fn might_equal(&self, value: &Value) -> bool {
        self.0.might_match(crate::graph::lpg::CompareOp::Eq, value)
    }
}

/// A cold chunk, read: its bytes outlive the column's lock, and a thaw.
#[derive(Debug, Clone)]
pub(super) struct ColdRows {
    first_row: usize,
    row_count: u32,
    codec: u8,
    body: RowsBody,
}

/// What a read of a cold chunk holds of it.
#[derive(Debug, Clone)]
enum RowsBody {
    /// Its bytes, in memory or mapped.
    Loaded {
        bytes: Bytes,
        point: Arc<LazyPointView>,
    },
    /// Only the file holds it: what bounds its values, and which chunk to load.
    OnFile { chunk: OnFile, bounds: Bounds },
}

impl ColdRows {
    /// The rows of the row group it covers.
    pub(super) fn rows(&self) -> Range<usize> {
        self.first_row..self.first_row + self.row_count as usize
    }

    /// The zone map its header holds, or the one kept for a chunk only the
    /// file holds (a scan skips it without loading it).
    ///
    /// # Errors
    ///
    /// Returns the error of a header it cannot read.
    pub(super) fn zone_map(&self) -> Result<Option<ZoneMap>> {
        match &self.body {
            RowsBody::Loaded { bytes, .. } => read_zone_map(bytes, self.codec, self.row_count),
            RowsBody::OnFile { bounds, .. } => Ok(bounds.zone_map(self.codec)),
        }
    }

    /// Whether its codec says what type its values are.
    pub(super) fn is_of_one_type(&self) -> bool {
        self.codec != crate::codec::column_chunk::ChunkCodec::Values.to_byte()
    }

    /// Its bytes; [`OnFile`] when only the file holds them.
    fn bytes(&self) -> std::result::Result<&Bytes, OnFile> {
        match &self.body {
            RowsBody::Loaded { bytes, .. } => Ok(bytes),
            RowsBody::OnFile { chunk, .. } => Err(*chunk),
        }
    }

    /// Its point view; [`OnFile`] when only the file holds it.
    pub(super) fn point(&self) -> std::result::Result<&PointView, OnFile> {
        match &self.body {
            RowsBody::Loaded { bytes, point } => Ok(point.get(bytes, self.codec, self.row_count)),
            RowsBody::OnFile { chunk, .. } => Err(*chunk),
        }
    }

    /// Its dictionary, read in place, for a chunk of strings, asking `finds` of each entry's bytes.
    ///
    /// # Errors
    ///
    /// [`ChunkRead::OnFile`] when only the file holds the chunk, else the
    /// error of a layout it cannot read.
    pub(super) fn dict(
        &self,
        finds: impl FnMut(&[u8]) -> bool,
    ) -> std::result::Result<Option<DictView>, ChunkRead> {
        Ok(DictView::read_validated(
            self.bytes()?,
            self.codec,
            self.row_count,
            finds,
        )?)
    }

    /// Its values, decoded. The load or the spill checked the chunk.
    ///
    /// # Errors
    ///
    /// [`ChunkRead::OnFile`] when only the file holds the chunk, else the
    /// error of a chunk it cannot decode.
    pub(super) fn decode(&self) -> std::result::Result<ColumnChunk, ChunkRead> {
        Ok(decode_checked_chunk(
            self.bytes()?,
            self.codec,
            self.row_count,
        )?)
    }
}

/// Why a read of a cold chunk's bytes stopped.
#[derive(Debug)]
pub(super) enum ChunkRead {
    /// Only the file holds the chunk: load it and read again.
    OnFile(OnFile),
    /// Its bytes cannot be read.
    Invalid(Error),
}

impl From<OnFile> for ChunkRead {
    fn from(chunk: OnFile) -> Self {
        Self::OnFile(chunk)
    }
}

impl From<Error> for ChunkRead {
    fn from(error: Error) -> Self {
        Self::Invalid(error)
    }
}

/// What a spill of a column does (see [`Columns::plan_spill`]).
pub(super) enum SpillPlan {
    /// Nothing: the column has no value, or is spilled already.
    Nothing,
    /// The column stays in memory: it has update chains, which a cold column
    /// cannot hold (a write thaws it, Q9), and which the readers that must
    /// not see a write read.
    Chained,
    /// The chunks to write to a spill file.
    Write(SpillChunks),
}

/// A column's chunks encoded for a spill: the bytes a spill file holds and
/// where each chunk is in them.
pub(super) struct SpillChunks {
    /// The chunks, one after the other: what the spill file holds.
    pub(super) bytes: Vec<u8>,
    places: Vec<SpillPlace>,
    /// The heap bytes the column holds now, which the spill frees.
    pub(super) resident: usize,
}

/// Where a chunk is in a spill file, and what its directory entry says.
struct SpillPlace {
    first_row: usize,
    row_count: u32,
    codec: u8,
    range: Range<usize>,
    /// What the chunk takes decoded ([`decoded_size`]).
    decoded: usize,
}

impl SpillChunks {
    fn new(resident: usize) -> Self {
        Self {
            bytes: Vec::new(),
            places: Vec::new(),
            resident,
        }
    }

    fn push(&mut self, first_row: usize, row_count: u32, codec: u8, bytes: &[u8], decoded: usize) {
        let start = self.bytes.len();
        self.bytes.extend_from_slice(bytes);
        self.places.push(SpillPlace {
            first_row,
            row_count,
            codec,
            range: start..self.bytes.len(),
            decoded,
        });
    }

    /// What the column holds once these chunks are its cold form, as
    /// [`cold_meta_bytes`] and [`cold_chunk_bytes`] count it: the chunk list,
    /// each chunk's point view and the chunks' bytes.
    ///
    /// # Errors
    ///
    /// The error of a chunk whose point view cannot be read.
    fn cold_bytes(&mut self) -> Result<usize> {
        let bytes = Bytes::from(std::mem::take(&mut self.bytes));
        let mut held = self.places.len() * std::mem::size_of::<ColdChunk>() + bytes.len();
        for place in &self.places {
            let chunk = bytes.slice(place.range.clone());
            held += LazyPointView::heap_bytes_of(&chunk, place.codec, place.row_count)?;
        }
        // The slices are gone, so the bytes are the plan's alone again.
        self.bytes = Vec::from(bytes);
        Ok(held)
    }
}

/// One property key's values in a row group.
///
/// A loaded column holds its chunks cold, as their encoded bytes. A read of
/// a row uses those bytes directly (a point view per chunk); a write decodes
/// the column into the hot form once. A write thaws a cold column (#412 decision Q9), so the update
/// chains of a column live with its decoded values, and a cold column has
/// none.
pub(super) struct Column {
    /// The chunks not decoded yet; emptied when the hot form is published.
    cold: Mutex<Vec<ColdChunk>>,
    /// The decoded values, set when a caller needs the hot form.
    hot: OnceLock<Hot>,
    /// Where a thaw reports what it gained and freed (`account`); `None`
    /// for a column that was never cold.
    thaws: Option<ThawSink>,
    /// The file chunks a column's values are, rows ascending, while nothing
    /// changed it since (#713), when its chunks in memory do not name them:
    /// a hot column thawed from them, or one a checkpoint wrote, and a cold
    /// one whose bodies a checkpoint cut otherwise. It can drop back to
    /// them. Empty for a column changed since, never read from a file, or
    /// holding a chunk across two store groups. Each with its bounds when
    /// known, so the column dropped back to the file still prunes by chunk.
    files: Mutex<Vec<FileChunk>>,
}

/// A column chunk of the database file and what is known of it without its
/// bytes: one only the file holds, or one a column in memory drops back to.
#[derive(Debug, Clone)]
pub(super) struct FileChunk {
    pub(super) file: ChunkRef,
    /// `Unknown` for a chunk a checkpoint cut anew.
    pub(super) bounds: Bounds,
    /// As [`ColdChunk::decoded`].
    pub(super) decoded: usize,
    /// As [`ColdChunk::checked`].
    pub(super) checked: bool,
}

impl FileChunk {
    /// A chunk a checkpoint wrote for a column that held `now`: a chunk cut
    /// as one of those encodes the same values, so what is known of it stays;
    /// nothing is known of another.
    fn written(file: ChunkRef, now: &[Self]) -> Self {
        now.iter()
            .find(|chunk| chunk.file.meta == file.meta)
            .map_or(
                Self {
                    file,
                    bounds: Bounds::Unknown,
                    decoded: 0,
                    checked: false,
                },
                |chunk| Self {
                    file,
                    ..chunk.clone()
                },
            )
    }

    /// The key of its column.
    fn key(&self) -> u32 {
        self.file.meta.column_id
    }

    /// Its first row in the row group whose first row is `base`.
    fn first_row(&self, base: u64) -> usize {
        usize::try_from(self.file.meta.row_start - base).unwrap_or(usize::MAX)
    }

    /// Whether it holds row `row` of the row group whose first row is `base`.
    fn holds(&self, row: usize, base: u64) -> bool {
        row.checked_sub(self.first_row(base))
            .is_some_and(|offset| offset < self.file.meta.row_count as usize)
    }

    /// The heap bytes of its bounds.
    fn bounds_bytes(&self) -> usize {
        match &self.bounds {
            Bounds::ZoneMap(zone) => zone.len(),
            Bounds::Unknown | Bounds::Kinds(_) => 0,
        }
    }
}

/// What the values of `bytes`, chunk `meta` of a column, take decoded
/// ([`decoded_size`]), once checked: a chunk the open knew by its directory
/// entry and its zone alone decodes at its first load, to values a column has,
/// with the bounds `bounds` the reads before the load skipped it by. The error
/// says what is wrong with it.
pub(super) fn checked_size(
    meta: &grafeo_common::storage::ChunkMeta,
    bytes: &Bytes,
    bounds: &Bounds,
) -> std::result::Result<usize, String> {
    let decoded = decode_column_chunk_bytes(bytes, meta.codec, meta.row_count)
        .map_err(|error| error.to_string())?;
    if decoded.epochs.is_some() {
        return Err("epochs, which no version writes yet".to_string());
    }
    if let Some((offset, _)) = decoded.values.iter().find(|(_, value)| value.is_null()) {
        return Err(format!(
            "row {} holds a null, which is not written",
            meta.row_start + u64::from(*offset)
        ));
    }
    check_bounds(meta, bytes, &decoded.values, bounds)?;
    Ok(decoded_size(
        super::locate(meta.row_start).1,
        &decoded.values,
    ))
}

/// Checks that `values`, what `bytes`, chunk `meta` of a column, decodes to,
/// are in `bounds`; the error says they are not.
pub(super) fn check_bounds(
    meta: &grafeo_common::storage::ChunkMeta,
    bytes: &Bytes,
    values: &[(u32, Value)],
    bounds: &Bounds,
) -> std::result::Result<(), String> {
    let holds = match bounds {
        Bounds::Unknown => true,
        // A chunk of any values has its zone map in the stream only.
        Bounds::ZoneMap(_)
            if meta.codec == crate::codec::column_chunk::ChunkCodec::Values.to_byte() =>
        {
            Bounds::of_any_values(values) == *bounds
        }
        Bounds::ZoneMap(zone) => {
            zone_map_bytes(bytes, meta.codec, meta.row_count).is_ok_and(|held| held == &**zone)
        }
        Bounds::Kinds(kinds) => values
            .iter()
            .all(|(_, value)| ValueKinds::of(value).within(*kinds)),
    };
    if holds {
        Ok(())
    } else {
        Err("its values are not in the bounds the zone stream gives them".to_string())
    }
}

/// The chunks of the columns no chunk of which is in memory, by key, each
/// key's rows ascending: an open knows a column by these alone, at a fraction
/// of what a [`Column`] takes. The first load of one makes its key a `Column`.
#[derive(Debug, Default)]
struct OnFileColumns {
    chunks: Vec<FileChunk>,
    /// The heap bytes of their bounds.
    bounds: usize,
}

impl OnFileColumns {
    fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Where key `key`'s chunks are.
    fn range(&self, key: u32) -> Range<usize> {
        let start = self.chunks.partition_point(|chunk| chunk.key() < key);
        let count = self.chunks[start..].partition_point(|chunk| chunk.key() == key);
        start..start + count
    }

    /// Key `key`'s chunks; empty for a key with a column in memory or none.
    fn of(&self, key: u32) -> &[FileChunk] {
        if self.is_empty() {
            return &[];
        }
        &self.chunks[self.range(key)]
    }

    /// The chunks of each key.
    fn columns(&self) -> impl Iterator<Item = &[FileChunk]> {
        self.chunks.chunk_by(|a, b| a.key() == b.key())
    }

    /// Adds `chunks`, of keys it holds none of.
    fn add(&mut self, chunks: Vec<FileChunk>) {
        // Into none (an open), the chunks stay where they are: no second copy.
        if self.chunks.is_empty() {
            self.chunks = chunks;
        } else {
            self.chunks.extend(chunks);
        }
        // Each key and first row is one chunk's: an unstable sort orders them alike, without a buffer.
        self.chunks
            .sort_unstable_by_key(|chunk| (chunk.key(), chunk.file.meta.row_start));
        self.chunks.shrink_to_fit();
        self.bounds = self.chunks.iter().map(FileChunk::bounds_bytes).sum();
    }

    /// Takes key `key`'s chunks out.
    fn take(&mut self, key: u32) -> Vec<FileChunk> {
        let range = self.range(key);
        let taken: Vec<FileChunk> = self.chunks.drain(range).collect();
        self.bounds -= taken.iter().map(FileChunk::bounds_bytes).sum::<usize>();
        if self.is_empty() {
            *self = Self::default();
        }
        taken
    }

    fn heap_bytes(&self) -> usize {
        self.chunks.capacity() * size_of::<FileChunk>() + self.bounds
    }
}

/// Its chunks and its decoded values, without where its thaw reports: what
/// it holds, which two stores with the same values show alike.
impl std::fmt::Debug for Column {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Column")
            .field("cold", &self.cold)
            .field("hot", &self.hot)
            .finish()
    }
}

/// The file chunks `cold` is read from, when every one of them is (a
/// column's chunks lie in its store group); empty otherwise.
fn files_of(cold: &[ColdChunk]) -> Vec<FileChunk> {
    cold.iter()
        .map(ColdChunk::file_chunk)
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// A cold chunk for each of `files`, only the file holding its bytes, in a
/// store group whose first row is `base`.
fn on_file_chunks(files: &[FileChunk], base: u64) -> Vec<ColdChunk> {
    files
        .iter()
        .map(|chunk| ColdChunk {
            first_row: chunk.first_row(base),
            row_count: chunk.file.meta.row_count,
            codec: chunk.file.meta.codec,
            body: Body::OnFile {
                bounds: chunk.bounds.clone(),
            },
            decoded: chunk.decoded,
            file: Some(chunk.file),
            checked: chunk.checked,
        })
        .collect()
}

/// What a column holds, as the account counts it: its decoded bytes, its
/// cold chunks' metadata and bytes, and its update chains.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ColumnCounts {
    /// The decoded values, with the columns' entries.
    pub(super) hot: usize,
    /// The cold chunks' metadata.
    pub(super) cold: usize,
    /// The cold chunks' bytes in memory.
    pub(super) chunks: usize,
    /// The update chains.
    pub(super) updates: usize,
}

impl ColumnCounts {
    /// Adds what changed from `before` to `after`. The counts move by
    /// differences, so they wrap (see `account`).
    fn moved(&mut self, before: Self, after: Self) {
        self.hot = self.hot.wrapping_add(after.hot.wrapping_sub(before.hot));
        self.cold = self.cold.wrapping_add(after.cold.wrapping_sub(before.cold));
        self.chunks = self
            .chunks
            .wrapping_add(after.chunks.wrapping_sub(before.chunks));
        self.updates = self
            .updates
            .wrapping_add(after.updates.wrapping_sub(before.updates));
    }
}

impl Column {
    /// An empty column for values like `value`.
    fn for_value(value: &Value) -> Self {
        Self {
            cold: Mutex::new(Vec::new()),
            hot: OnceLock::from(Hot {
                present: Bitset::default(),
                data: Data::for_value(value),
                payload: 0,
                updates: Updates::default(),
                bound: Bound::Empty,
            }),
            thaws: None,
            files: Mutex::new(Vec::new()),
        }
    }

    /// An empty column that takes cold chunks, reporting its thaw to
    /// `thaws`.
    fn cold(thaws: Option<ThawSink>) -> Self {
        Self {
            cold: Mutex::new(Vec::new()),
            hot: OnceLock::new(),
            thaws,
            files: Mutex::new(Vec::new()),
        }
    }

    /// What it holds now, as the account counts it: a few loads while it
    /// is hot, its chunks' figures while it is cold.
    fn counts(&self) -> ColumnCounts {
        let of_hot = |hot: &Hot| ColumnCounts {
            hot: hot.counted_bytes(),
            updates: hot.updates.counted_bytes(),
            ..ColumnCounts::default()
        };
        if let Some(hot) = self.hot.get() {
            return of_hot(hot);
        }
        let cold = self.cold.lock();
        // Under the chunks' lock: a thaw publishes the hot form first.
        match self.hot.get() {
            Some(hot) => of_hot(hot),
            None => ColumnCounts {
                cold: cold_meta_bytes(&cold),
                chunks: cold_chunk_bytes(&cold),
                ..ColumnCounts::default()
            },
        }
    }

    /// The hot form, thawing the column (a thaw the store's thaws count),
    /// with what it holds as the account counts it.
    fn hot_counted(&mut self) -> std::result::Result<(&mut Hot, ColumnCounts), OnFile> {
        let hot = self.hot_mut()?;
        let counts = ColumnCounts {
            hot: hot.counted_bytes(),
            updates: hot.updates.counted_bytes(),
            ..ColumnCounts::default()
        };
        Ok((hot, counts))
    }

    /// Reports the thaw of `cold` into `hot` to the store's thaws.
    fn report_thaw(&self, cold: &Vec<ColdChunk>, hot: &Hot) {
        if let Some(thaws) = &self.thaws {
            thaws.thawed(
                hot.counted_bytes() + hot.updates.counted_bytes(),
                cold_meta_bytes(cold),
                cold_chunk_bytes(cold),
            );
        }
    }

    /// The column as a read of all its rows finds it.
    fn read(&self) -> ColumnRead<'_> {
        if let Some(hot) = self.hot.get() {
            return ColumnRead::Hot(HotRows(hot));
        }
        let cold = self.cold.lock();
        // Under the chunks' lock: a thaw publishes the hot form first.
        match self.hot.get() {
            Some(hot) => ColumnRead::Hot(HotRows(hot)),
            None => {
                let mut chunks: Vec<ColdRows> = cold
                    .iter()
                    .enumerate()
                    .map(|(index, chunk)| ColdRows {
                        first_row: chunk.first_row,
                        row_count: chunk.row_count,
                        codec: chunk.codec,
                        body: match &chunk.body {
                            Body::Memory { bytes, point } | Body::Spilled { bytes, point } => {
                                RowsBody::Loaded {
                                    bytes: bytes.clone(),
                                    point: point.clone(),
                                }
                            }
                            Body::OnFile { bounds } => RowsBody::OnFile {
                                chunk: OnFile::at(index),
                                bounds: bounds.clone(),
                            },
                        },
                    })
                    .collect();
                chunks.sort_unstable_by_key(|chunk| chunk.first_row);
                ColumnRead::Cold(chunks)
            }
        }
    }

    /// The value at `row` as `read` sees it. A cold column has no update
    /// chains (a write thaws it), so every reader reads its one value, from
    /// the chunk's point view.
    #[inline]
    pub(super) fn value_at(
        &self,
        row: usize,
        read: Read,
    ) -> std::result::Result<Option<Value>, OnFile> {
        match self.hot.get() {
            Some(hot) => Ok(hot.get_at(row, read)),
            None => self.get(row),
        }
    }

    /// [`value_at`](Self::value_at) for a batch that reads rows of this column one after the
    /// other: a cold chunk is found once for the rows that stay in it, and its dictionary walks
    /// on from the entry read last (`cursor`, [`ColumnCursor::leave`] between columns).
    #[inline]
    pub(super) fn value_in(
        &self,
        row: usize,
        read: Read,
        cursor: &mut ColumnCursor,
    ) -> std::result::Result<Option<Value>, OnFile> {
        if let Some(hot) = self.hot.get() {
            return Ok(hot.get_at(row, read));
        }
        let ColumnCursor { rows, chunk, dict } = cursor;
        if !chunk.as_ref().is_some_and(|chunk| chunk.holds(row)) {
            let cold = self.cold.lock();
            if let Some(hot) = self.hot.get() {
                return Ok(hot.get_at(row, read));
            }
            let Some((index, found)) = cold.iter().enumerate().find(|(_, chunk)| chunk.holds(row))
            else {
                return Ok(None);
            };
            let (Body::Memory { bytes, point } | Body::Spilled { bytes, point }) = &found.body
            else {
                return Err(on_file(index));
            };
            let kept = chunk.insert(CursorChunk {
                first_row: found.first_row,
                row_count: found.row_count,
                codec: found.codec,
                bytes: bytes.clone(),
                point: Arc::clone(point),
            });
            dict.start(kept.view(), *rows);
        }
        let chunk = chunk.as_ref().expect("the chunk of the row is kept above");
        Ok(u32::try_from(row - chunk.first_row)
            .ok()
            .and_then(|offset| chunk.view().get_in(offset, dict)))
    }

    /// The column's numbers to test a range on in place: a hot column of integers or of floats
    /// with no update chain, so every reader reads each row's one value. `None` for any other
    /// column, whose rows are read through [`value_at`](Self::value_at).
    pub(super) fn numbers(&self) -> Option<Numbers<'_>> {
        let hot = self.hot.get()?;
        if !hot.updates.is_empty() {
            return None;
        }
        match &hot.data {
            Data::Int64(values) => Some(Numbers::Int64(&hot.present, values)),
            Data::Float64(values) => Some(Numbers::Float64(&hot.present, values)),
            Data::Bool(_) | Data::String(_) | Data::Values(_) => None,
        }
    }

    /// The update chains, `None` while the column is cold (it has none).
    fn updates(&self) -> Option<&Updates<Option<Value>>> {
        self.hot.get().map(|hot| &hot.updates)
    }

    /// The update chains, thawing the column.
    fn updates_mut(&mut self) -> std::result::Result<&mut Updates<Option<Value>>, OnFile> {
        Ok(&mut self.hot_mut()?.updates)
    }

    /// Keeps the value at `row` for the readers that must not see what
    /// `keep` (the writer's stamp and the epoch it reads at) writes next;
    /// `None` keeps nothing. Returns what the write does to the writer's
    /// version of the value.
    /// `held` is what the value at `row` holds on the heap (see
    /// [`Data::payload_at`]), which the caller measured.
    fn keep(
        &mut self,
        row: usize,
        keep: Option<(u64, u64)>,
        held: usize,
    ) -> std::result::Result<PendingVersion, OnFile> {
        let Some((stamp, snapshot)) = keep else {
            return Ok(PendingVersion::Created);
        };
        let hot = self.hot_mut()?;
        let current = hot.get(row);
        Ok(
            if hot
                .updates
                .keep_with(row, stamp, snapshot, || current, |_| held)
            {
                PendingVersion::Created
            } else {
                PendingVersion::Replaced
            },
        )
    }

    /// The decoded values, decoding the cold chunks when needed (a grant
    /// whatever the limit: a write's admission covered it).
    fn hot(&self) -> std::result::Result<&Hot, OnFile> {
        if let Some(hot) = self.hot.get() {
            return Ok(hot);
        }
        // Keep the chunks locked until OnceLock publishes the decoded form.
        // Otherwise a concurrent point read could find neither form.
        let mut cold = self.cold.lock();
        if let Some(hot) = self.hot.get() {
            return Ok(hot);
        }
        // The load decoded each chunk once to check it, and a spill checked
        // that its file holds the chunks it encoded.
        let hot = Hot::decode(&cold)?.expect("a chunk the load or the spill checked");
        self.report_thaw(&cold, &hot);
        // A cold column cut otherwise than its files keeps them.
        let mut files = self.files.lock();
        if files.is_empty() {
            *files = files_of(&cold);
        }
        drop(files);
        *cold = Vec::new();
        Ok(self.hot.get_or_init(|| hot))
    }

    /// Decodes the cold chunks into the hot form, as [`hot`](Self::hot)
    /// does, returning a chunk's decode error instead (the column then stays
    /// as it was).
    fn thaw(&mut self) -> std::result::Result<Result<()>, OnFile> {
        if self.hot.get().is_some() {
            return Ok(Ok(()));
        }
        let cold = std::mem::take(self.cold.get_mut());
        let hot = match Hot::decode(&cold) {
            Ok(Ok(hot)) => hot,
            Ok(Err(error)) => {
                *self.cold.get_mut() = cold;
                return Ok(Err(error));
            }
            Err(on_file) => {
                *self.cold.get_mut() = cold;
                return Err(on_file);
            }
        };
        self.report_thaw(&cold, &hot);
        if self.files.get_mut().is_empty() {
            *self.files.get_mut() = files_of(&cold);
        }
        self.hot = OnceLock::from(hot);
        Ok(Ok(()))
    }

    /// Whether the row has a value, reading a cold column's presence bits
    /// without decoding a value.
    fn has_value(&self, row: usize) -> std::result::Result<bool, OnFile> {
        if let Some(hot) = self.hot.get() {
            return Ok(hot.present.get(row));
        }
        let cold = self.cold.lock();
        if let Some(hot) = self.hot.get() {
            return Ok(hot.present.get(row));
        }
        let Some(index) = cold.iter().position(|chunk| chunk.holds(row)) else {
            return Ok(false);
        };
        let point = cold[index].point(index)?;
        Ok(u32::try_from(row - cold[index].first_row).is_ok_and(|offset| point.has(offset)))
    }

    /// What a spill of the column writes (see [`SpillPlan`]): the chunks of
    /// its hot form encoded a vector of rows each, or the chunks a load left
    /// in memory as they are.
    ///
    /// # Errors
    ///
    /// Returns the encoder's error for a value the format cannot hold.
    fn plan_spill(&self) -> Result<SpillPlan> {
        if self.hot.get().is_none() {
            let cold = self.cold.lock();
            // A read that decoded the column meanwhile left it hot.
            if self.hot.get().is_none() {
                return Ok(Self::plan_cold_spill(&cold));
            }
        }
        let Some(hot) = self.hot.get() else {
            return Ok(SpillPlan::Nothing);
        };
        if !hot.updates.is_empty() {
            return Ok(SpillPlan::Chained);
        }
        if hot.present.is_empty() {
            return Ok(SpillPlan::Nothing);
        }
        let mut chunks = SpillChunks::new(hot.counted_bytes());
        let rows = u32::try_from(SPILL_CHUNK_ROWS).expect("a vector of rows fits a chunk");
        let mut window: Vec<(u32, Value)> = Vec::new();
        let mut first_row = 0;
        // Encodes the window's values as one chunk.
        let mut flush = |first_row: usize, window: &mut Vec<(u32, Value)>| -> Result<()> {
            if window.is_empty() {
                return Ok(());
            }
            let (codec, bytes) = encode_column_chunk(rows, window, None)?;
            let decoded = decoded_size(first_row, window);
            window.clear();
            chunks.push(first_row, rows, codec.to_byte(), &bytes, decoded);
            Ok(())
        };
        for row in hot.present.rows() {
            let start = row - row % SPILL_CHUNK_ROWS;
            if start != first_row {
                flush(first_row, &mut window)?;
                first_row = start;
            }
            let offset = u32::try_from(row - start).expect("an offset in a vector of rows");
            window.push((offset, hot.data.get(row)));
        }
        flush(first_row, &mut window)?;
        Ok(SpillPlan::Write(chunks))
    }

    /// [`plan_spill`](Self::plan_spill) of a cold column: its chunks as a
    /// load left them, unless they are spilled already.
    fn plan_cold_spill(cold: &[ColdChunk]) -> SpillPlan {
        // Spilled, or only on file: nothing of it is on the heap to move.
        if cold.is_empty()
            || cold
                .iter()
                .any(|chunk| !matches!(chunk.body, Body::Memory { .. }))
        {
            return SpillPlan::Nothing;
        }
        let resident = cold.iter().map(ColdChunk::heap_bytes).sum();
        let mut chunks = SpillChunks::new(resident);
        for chunk in cold {
            if let Body::Memory { bytes, .. } = &chunk.body {
                chunks.push(
                    chunk.first_row,
                    chunk.row_count,
                    chunk.codec,
                    bytes,
                    chunk.decoded,
                );
            }
        }
        SpillPlan::Write(chunks)
    }

    /// Makes the column cold, its chunks read from `mapped`: the spill file
    /// that holds `chunks` (from [`plan_spill`](Self::plan_spill), with no
    /// write since).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`], changing nothing, when `mapped` does not
    /// hold the bytes `chunks` encoded, or a chunk's point view cannot be
    /// read.
    fn install_spill(
        &mut self,
        chunks: SpillChunks,
        mapped: &Bytes,
        thaws: &ThawSink,
    ) -> Result<()> {
        if mapped.as_ref() != chunks.bytes.as_slice() {
            return Err(Error::Internal(
                "a spill file does not hold the chunks written to it".to_string(),
            ));
        }
        self.install_chunks(chunks.places, mapped, true, thaws)
    }

    /// Makes the column cold, its chunks `chunks` (from
    /// [`plan_spill`](Self::plan_spill), with no write since) kept on the
    /// heap, holding a grant of their bytes from `memory`: compression on
    /// request (`compress`).
    ///
    /// # Errors
    ///
    /// Returns the error of a chunk whose point view cannot be read, changing
    /// nothing.
    fn install_in_memory(
        &mut self,
        chunks: SpillChunks,
        memory: Option<&Arc<BufferManager>>,
        thaws: &ThawSink,
    ) -> Result<()> {
        let SpillChunks { bytes, places, .. } = chunks;
        let bytes = granted_chunk(Bytes::from(bytes), memory);
        self.install_chunks(places, &bytes, false, thaws)
    }

    /// Makes the column cold, the chunk of each of `places` read from its
    /// range of `bytes`, which a spill file maps (`spilled`) or the heap
    /// holds; a later thaw reports to `thaws`.
    fn install_chunks(
        &mut self,
        places: Vec<SpillPlace>,
        bytes: &Bytes,
        spilled: bool,
        thaws: &ThawSink,
    ) -> Result<()> {
        let mut cold = Vec::with_capacity(places.len());
        for place in places {
            let bytes = bytes.slice(place.range);
            // The bytes are those the encoder wrote or the load checked.
            let point = Arc::new(LazyPointView::new(&bytes, place.codec, place.row_count)?);
            cold.push(ColdChunk {
                first_row: place.first_row,
                row_count: place.row_count,
                codec: place.codec,
                body: if spilled {
                    Body::Spilled { bytes, point }
                } else {
                    Body::Memory { bytes, point }
                },
                decoded: place.decoded,
                file: None,
                checked: true,
            });
        }
        *self.cold.get_mut() = cold;
        self.hot = OnceLock::new();
        self.files.get_mut().clear();
        if self.thaws.is_none() {
            self.thaws = Some(thaws.clone());
        }
        Ok(())
    }

    /// Whether its chunks are in a spill file.
    fn is_spilled(&self) -> bool {
        self.is_cold() && self.cold.lock().iter().any(ColdChunk::is_spilled)
    }

    /// Reads a value from its chunk's point view, decoding only that value. A chunk in memory
    /// or mapped is read in place; one only the file holds is the cold case.
    #[inline]
    fn get(&self, row: usize) -> std::result::Result<Option<Value>, OnFile> {
        if let Some(hot) = self.hot.get() {
            return Ok(hot.get(row));
        }
        let cold = self.cold.lock();
        if let Some(hot) = self.hot.get() {
            return Ok(hot.get(row));
        }
        let Some((index, chunk)) = cold.iter().enumerate().find(|(_, chunk)| chunk.holds(row))
        else {
            return Ok(None);
        };
        match &chunk.body {
            Body::Memory { bytes, point } | Body::Spilled { bytes, point } => {
                let point = point.get(bytes, chunk.codec, chunk.row_count);
                Ok(u32::try_from(row - chunk.first_row)
                    .ok()
                    .and_then(|offset| point.get(offset)))
            }
            Body::OnFile { .. } => Err(on_file(index)),
        }
    }

    /// The decoded values, to change; [`OnFile`] for a chunk only the file
    /// holds (a write loads its parts first).
    fn hot_mut(&mut self) -> std::result::Result<&mut Hot, OnFile> {
        self.hot()?;
        // What a caller changes is no longer the file's.
        self.files.get_mut().clear();
        Ok(self.hot.get_mut().expect("set by the line above"))
    }

    /// Whether the column still holds its chunks encoded.
    fn is_cold(&self) -> bool {
        self.hot.get().is_none()
    }

    /// Whether its values are `files`' chunks as they are, whatever it holds
    /// in memory: it can go back to them whole.
    fn is_clean(&self) -> bool {
        !self.files.lock().is_empty() && self.hot.get().is_none_or(|hot| hot.updates.is_empty())
    }

    /// Adds what it holds to `classes`: all of it clean with `whole`, else
    /// what may go back to the file when its group's parts may (`may_go`).
    /// Returns whether a drop keeps it only on file, which gives back its
    /// chunk list (clean here), and its entry once every column goes
    /// ([`Columns::add_class_bytes`]); a column that stays keeps both, in
    /// neither class.
    fn add_class_bytes(
        &self,
        whole: bool,
        may_go: bool,
        classes: &mut super::part_load::ClassBytes,
    ) -> bool {
        let column_is_clean = whole || (may_go && self.is_clean());
        if let Some(hot) = self.hot.get() {
            let held = counts_of_hot(hot);
            classes.add(column_is_clean, held.hot + held.updates);
            return column_is_clean;
        }
        let cold = self.cold.lock();
        let mut on_file_after = !cold.is_empty();
        for chunk in &*cold {
            let chunk_is_clean = column_is_clean || (may_go && chunk.is_clean());
            on_file_after &= chunk_is_clean
                || (chunk.file.is_some() && matches!(chunk.body, Body::OnFile { .. }));
            classes.add(chunk_is_clean, chunk.heap_bytes() + chunk.view_bytes());
        }
        let collapses = column_is_clean || (may_go && on_file_after);
        if collapses {
            classes.add(true, cold.capacity() * std::mem::size_of::<ColdChunk>());
        }
        collapses
    }

    /// The heap bytes of the chunks it still holds encoded: their metadata,
    /// the point views' indexes, and the bytes of the chunks in memory (a
    /// spilled chunk's are in its file).
    #[cfg(test)]
    fn cold_bytes(&self) -> usize {
        self.cold_meta_bytes() + self.cold_chunk_bytes()
    }

    /// The metadata of its cold chunks (see [`cold_bytes`](Self::cold_bytes)).
    fn cold_meta_bytes(&self) -> usize {
        cold_meta_bytes(&self.cold.lock())
    }

    /// The bytes of its cold chunks in memory.
    fn cold_chunk_bytes(&self) -> usize {
        cold_chunk_bytes(&self.cold.lock())
    }

    /// The heap bytes a spill of it would move to disk, as
    /// [`plan_spill`](Self::plan_spill) decides: a hot column's values when
    /// it holds any and has no update chains (a chained one stays), a cold
    /// one's chunks in memory, none once it is spilled.
    fn spillable_bytes(&self) -> usize {
        let hot_bytes = |hot: &Hot| {
            if hot.updates.is_empty() && !hot.present.is_empty() {
                hot.counted_bytes()
            } else {
                0
            }
        };
        if let Some(hot) = self.hot.get() {
            return hot_bytes(hot);
        }
        let cold = self.cold.lock();
        match self.hot.get() {
            // A thaw published the hot form meanwhile.
            Some(hot) => hot_bytes(hot),
            None if cold
                .iter()
                .any(|chunk| !matches!(chunk.body, Body::Memory { .. })) =>
            {
                0
            }
            None => cold_chunk_bytes(&cold),
        }
    }

    /// About what a thaw of it decodes: 0 for a hot column.
    fn thaw_bytes(&self) -> usize {
        if self.hot.get().is_some() {
            return 0;
        }
        self.cold.lock().iter().map(ColdChunk::decoded_bytes).sum()
    }

    /// The bytes of its chunks in a spill file.
    fn spilled_bytes(&self) -> usize {
        self.cold.lock().iter().map(ColdChunk::spilled_bytes).sum()
    }

    /// The heap bytes of its decoded values, none while it is cold.
    fn hot_bytes(&self) -> usize {
        self.hot.get().map_or(0, Hot::heap_bytes)
    }
}

/// What a compression of a row group's columns encodes (see
/// [`Columns::plan_compress`]).
pub(super) struct CompressPlan {
    /// The hot columns to make cold, each with its chunks.
    columns: Vec<(u32, SpillChunks)>,
    kept_with_chains: usize,
}

impl CompressPlan {
    /// Whether it encodes no column.
    pub(super) fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    /// The columns it leaves hot, as a [`Compressed`] that encoded none.
    pub(super) fn counts(&self) -> Compressed {
        Compressed {
            kept_with_chains: self.kept_with_chains,
            ..Compressed::default()
        }
    }
}

/// What a compression did to a row group's columns.
#[derive(Debug, Default)]
pub(super) struct Compressed {
    /// The columns made cold.
    pub(super) columns: usize,
    /// The columns left hot for their update chains.
    pub(super) kept_with_chains: usize,
    /// The heap bytes the columns made cold held, less what their chunks
    /// hold.
    pub(super) freed_bytes: usize,
}

/// The column of `key`, made for values like `value` when there is none;
/// whether it was made. One lookup.
fn column_of<'a>(
    by_key: &'a mut FxHashMap<u32, Column>,
    key: u32,
    value: &Value,
) -> (&'a mut Column, bool) {
    match by_key.entry(key) {
        hashbrown::hash_map::Entry::Occupied(entry) => (entry.into_mut(), false),
        hashbrown::hash_map::Entry::Vacant(entry) => (entry.insert(Column::for_value(value)), true),
    }
}

/// What the chains of one vector kept of its values, by key.
pub(super) type KeptValues<'a> = Vec<(u32, KeptByRow<'a, Option<Value>>)>;

/// The columns of a row group, by property key id.
///
/// Each write measures the column it changes before and after, hot (after
/// any thaw, which the store's thaws count), and adds the difference to
/// what it counts ([`counts`](Self::counts)); the account reads that count
/// before and after an op.
#[derive(Debug)]
pub(super) struct Columns {
    /// The columns with a chunk in memory, or with none in the file.
    by_key: FxHashMap<u32, Column>,
    /// The columns only the file holds: a key is here or in `by_key`.
    on_file: OnFileColumns,
    /// What the writes moved its columns by, thaws aside (see `account`).
    counted: ColumnCounts,
    /// The table of the row group it belongs to, for the [`Missing`] of a
    /// chunk only the file holds.
    table: Table,
    /// That row group.
    group: u64,
}

/// The columns of a node row group 0, for the unit tests of the columns alone.
#[cfg(test)]
impl Default for Columns {
    fn default() -> Self {
        Self::new(Table::Nodes, 0)
    }
}

impl Columns {
    /// The empty columns of row group `group` of `table`.
    pub(super) fn new(table: Table, group: u64) -> Self {
        Self {
            by_key: FxHashMap::default(),
            on_file: OnFileColumns::default(),
            counted: ColumnCounts::default(),
            table,
            group,
        }
    }

    /// Its row group's first row.
    fn base(&self) -> u64 {
        self.group * super::ROWS_PER_GROUP
    }

    /// Adds `chunks`, each of which lies inside the row group and is of a key
    /// without a column: an open's, which reads none of them.
    pub(super) fn add_on_file(&mut self, chunks: Vec<FileChunk>) {
        self.on_file.add(chunks);
    }

    /// The miss of key `key`'s first chunk, for a column only the file holds:
    /// what a write meets, which loads its column first.
    fn refuse_column(&self, key: u32) -> std::result::Result<(), Missing> {
        if self.on_file.of(key).is_empty() {
            Ok(())
        } else {
            Err(self.missing(key, OnFile(0)))
        }
    }

    /// The miss of the chunk that holds row `row` of a column only the file
    /// holds; nothing for a row in none, and for a key with a column in memory.
    /// The check is inline, for [`get`](Self::get) and the reads of a key with
    /// no column; the search of the chunks is out of line.
    #[inline]
    pub(super) fn refuse_row(&self, key: u32, row: usize) -> std::result::Result<(), Missing> {
        if self.on_file.of(key).is_empty() {
            return Ok(());
        }
        self.refuse_row_on_file(key, row)
    }

    /// [`refuse_row`](Self::refuse_row) for a key the file holds chunks of.
    #[cold]
    #[inline(never)]
    fn refuse_row_on_file(&self, key: u32, row: usize) -> std::result::Result<(), Missing> {
        let base = self.base();
        match self
            .on_file
            .of(key)
            .iter()
            .position(|chunk| chunk.holds(row, base))
        {
            Some(index) => Err(self.missing(key, OnFile::at(index))),
            None => Ok(()),
        }
    }

    /// The misses of the chunks that hold row `row` of the columns only the
    /// file holds.
    fn on_file_at(&self, row: usize) -> impl Iterator<Item = Missing> + '_ {
        self.on_file
            .columns()
            .filter_map(move |chunks| self.refuse_row(chunks[0].key(), row).err())
    }

    /// Makes key `key`, only on file, a column of its chunks, which reports its
    /// thaw to `thaws`.
    fn expand(&mut self, key: u32, thaws: &ThawSink) {
        let base = self.base();
        let mut column = Column::cold(Some(thaws.clone()));
        *column.cold.get_mut() = on_file_chunks(&self.on_file.take(key), base);
        self.counted.moved(ColumnCounts::default(), column.counts());
        self.by_key.insert(key, column);
    }

    /// Keeps each column whose every chunk went back to the file as those
    /// chunks alone. The map gives back its room only once empty, so that a
    /// drop frees what the clean class counts.
    #[cfg(feature = "testing-residency")]
    fn collapse(&mut self) {
        let mut gone = Vec::new();
        let counted = &mut self.counted;
        self.by_key.retain(|_, column| {
            if !column.is_cold() {
                return true;
            }
            let held = column.counts();
            let chunks: Option<Vec<FileChunk>> = column
                .cold
                .get_mut()
                .iter()
                .map(ColdChunk::on_file)
                .collect();
            match chunks {
                Some(chunks) if !chunks.is_empty() => {
                    counted.moved(held, ColumnCounts::default());
                    gone.extend(chunks);
                    false
                }
                _ => true,
            }
        });
        if !gone.is_empty() {
            if self.by_key.is_empty() {
                self.by_key.shrink_to_fit();
            }
            self.on_file.add(gone);
        }
    }

    /// Whether every chunk of every column is in memory or mapped: none only
    /// on file.
    pub(super) fn all_resident(&self) -> bool {
        self.on_file.is_empty()
            && self.by_key.values().all(|column| {
                column.hot.get().is_some() || first_on_file(&column.cold.lock()).is_none()
            })
    }

    /// The first chunk only the file holds of key `key`'s column.
    pub(super) fn column_on_file(&self, key: u32) -> Option<Missing> {
        let Some(column) = self.by_key.get(&key) else {
            return self.refuse_column(key).err();
        };
        if column.hot.get().is_some() {
            return None;
        }
        first_on_file(&column.cold.lock()).map(|chunk| self.missing(key, chunk))
    }

    /// The first chunk only the file holds of any of its columns.
    pub(super) fn first_on_file(&self) -> Option<Missing> {
        self.keys().find_map(|key| self.column_on_file(key))
    }

    /// The file chunk to read chunk `chunk` of key `key`'s column from,
    /// while only the file holds it; `None` when it is in memory or gone.
    pub(super) fn chunk_on_file(&self, key: u32, chunk: u32) -> Option<FileChunk> {
        match self.by_key.get(&key) {
            Some(column) => column.cold.lock().get(chunk as usize)?.on_file(),
            None => self.on_file.of(key).get(chunk as usize).cloned(),
        }
    }

    /// Puts chunk `chunk` of key `key`'s column back in from `file`: its bytes
    /// and, from its first load, what they take decoded (see
    /// [`ColdChunk::install`]). A column that thawed since holds no such chunk
    /// any more (`Raced`). A column only the file held is one in memory from
    /// then on, its thaw reported to `thaws`.
    ///
    /// # Errors
    ///
    /// The point view of bytes that are not the chunk's.
    pub(super) fn install_chunk(
        &mut self,
        key: u32,
        chunk: u32,
        file: &ChunkRef,
        (bytes, decoded, spilled): (Bytes, Option<usize>, bool),
        thaws: &ThawSink,
    ) -> Result<super::residency::Installed> {
        if let Some(now) = self.on_file.of(key).get(chunk as usize) {
            if now.file != *file {
                return Ok(super::residency::Installed::Moved);
            }
            self.expand(key, thaws);
        }
        let Some(column) = self.by_key.get_mut(&key) else {
            return Ok(super::residency::Installed::Raced);
        };
        let before = column.counts();
        let installed = match column.cold.get_mut().get_mut(chunk as usize) {
            Some(cold) => cold.install(file, bytes, decoded, spilled)?,
            None => super::residency::Installed::Raced,
        };
        let after = column.counts();
        self.counted.moved(before, after);
        Ok(installed)
    }

    /// Adds what its columns hold to `classes` (see
    /// [`Column::add_class_bytes`]). The map of the columns is clean when the
    /// drop empties it: a map that keeps some columns stays as it is
    /// (`collapse`, under `testing-residency`).
    pub(super) fn add_class_bytes(
        &self,
        whole: bool,
        may_go: bool,
        classes: &mut super::part_load::ClassBytes,
    ) {
        let mut collapsing = 0;
        for column in self.by_key.values() {
            collapsing += usize::from(column.add_class_bytes(whole, may_go, classes));
        }
        if collapsing > 0 && collapsing == self.by_key.len() {
            classes.add(true, self.entries_bytes());
        }
    }

    /// The bytes of the first chunk of key `key`'s column; `None` when there
    /// is none or the column is decoded.
    #[cfg(feature = "testing-residency")]
    pub(super) fn first_chunk(&self, key: u32) -> std::result::Result<Option<Bytes>, Missing> {
        self.refuse_column(key)?;
        let Some(column) = self.by_key.get(&key).filter(|column| column.is_cold()) else {
            return Ok(None);
        };
        column
            .cold
            .lock()
            .first()
            .map(|chunk| chunk.bytes(0).cloned())
            .transpose()
            .map_err(|chunk| self.missing(key, chunk))
    }

    /// Makes its cold columns report their thaws to `sink`.
    pub(super) fn report_thaws_to(&mut self, sink: &ThawSink) {
        for column in self.by_key.values_mut() {
            if column.thaws.is_some() {
                column.thaws = Some(sink.clone());
            }
        }
    }

    /// Whether a column in memory may hold a value at `row`: a hot one that
    /// [`clear_row_hot`](Self::clear_row_hot) would take one from, or a
    /// chunk of a cold one in memory (a spilled one included) that covers
    /// it. Where a parked row's value may still be once its group's parts
    /// went back to the file (`reclaim`).
    #[cfg(feature = "testing-residency")]
    pub(super) fn in_memory_holds(&mut self, row: usize) -> bool {
        self.by_key.values_mut().any(|column| {
            if column.is_cold() {
                column
                    .cold
                    .get_mut()
                    .iter()
                    .any(|chunk| chunk.holds(row) && !matches!(chunk.body, Body::OnFile { .. }))
            } else {
                column
                    .hot
                    .get_mut()
                    .as_ref()
                    .is_some_and(|hot| hot.present.get(row) || !hot.updates.is_empty())
            }
        })
    }

    #[cfg(feature = "testing-residency")]
    /// Drops every chunk of a cold column read from a file chunk back to
    /// the file, and a hot column whose values are still its file chunks'
    /// (no update chains) back to those chunks: what it drops goes onto
    /// `dropped`, to be freed outside the store's lock. Returns how many
    /// chunks it put on file. A hot column changed since keeps its values;
    /// one it puts on file reports its next thaw to `thaws`.
    pub(super) fn evict_chunks(
        &mut self,
        dropped: &mut Vec<Box<dyn std::any::Any + Send>>,
        thaws: &ThawSink,
    ) -> usize {
        let base = self.group * super::ROWS_PER_GROUP;
        let mut evicted = 0;
        for column in self.by_key.values_mut() {
            let before = column.counts();
            let clean = column.is_clean();
            if column.is_cold() && clean {
                // Bodies a checkpoint cut otherwise: the file's chunks instead.
                let files = std::mem::take(column.files.get_mut());
                evicted += files.len();
                let bodies = std::mem::replace(column.cold.get_mut(), on_file_chunks(&files, base));
                dropped.push(Box::new(bodies));
            } else if column.is_cold() {
                for bytes in column
                    .cold
                    .get_mut()
                    .iter_mut()
                    .filter_map(ColdChunk::evict)
                {
                    evicted += 1;
                    dropped.push(Box::new(bytes));
                }
            } else if clean {
                let files = std::mem::take(column.files.get_mut());
                evicted += files.len();
                *column.cold.get_mut() = on_file_chunks(&files, base);
                if let Some(hot) = column.hot.take() {
                    dropped.push(Box::new(hot));
                }
                // Built hot, it had no thaws to report to.
                column.thaws.get_or_insert_with(|| thaws.clone());
            }
            let after = column.counts();
            self.counted.moved(before, after);
        }
        self.collapse();
        evicted
    }

    /// What its columns hold, by key, without what the account counted
    /// (the reload mode compares it).
    #[cfg(feature = "testing-residency")]
    pub(super) fn digest(&self) -> String {
        use std::fmt::Write as _;

        let mut keys: Vec<(&u32, &Column)> = self.by_key.iter().collect();
        keys.sort_by_key(|(key, _)| **key);
        let mut out = String::new();
        for chunks in self.on_file.columns() {
            let (key, count) = (chunks[0].key(), chunks.len());
            let _ = writeln!(out, "key {key}: {count} chunks on file");
        }
        for (key, column) in keys {
            // A clean hot column drops back to its file chunks and reads back
            // cold: the chunks it is (a cold one's cut, a hot one's files)
            // and the values, decoded, whatever the form.
            let cold = column.cold.lock();
            let files = column.files.lock();
            let chunks: Vec<(u64, u32, u8)> = if !files.is_empty() || column.hot.get().is_some() {
                files
                    .iter()
                    .map(|chunk| {
                        let meta = &chunk.file.meta;
                        (meta.row_start - self.base(), meta.row_count, meta.codec)
                    })
                    .collect()
            } else {
                cold.iter()
                    .map(|chunk| (chunk.first_row as u64, chunk.row_count, chunk.codec))
                    .collect()
            };
            drop(files);
            let values = match column.hot.get() {
                Some(hot) => format!("{hot:?}"),
                None => match Hot::decode(&cold) {
                    Ok(Ok(hot)) => format!("{hot:?}"),
                    Ok(Err(error)) => format!("undecodable: {error}"),
                    Err(_) => "on file".to_string(),
                },
            };
            let _ = writeln!(out, "key {key}: chunks {chunks:?} values {values}");
        }
        out
    }

    /// Gives its columns the chunks a published image holds of them (#713):
    /// `chunks(key)` the key's chunks of the group, rows ascending, each with
    /// whether it lies inside the group; `settled(key)` whether the key's
    /// values are unchanged since the checkpoint's snapshot and no reader
    /// needs older ones. A cold column cut alike takes them; cut otherwise
    /// it keeps its bodies and no chunks, unless only the file held some of
    /// them, which it then reads from the new image. A hot one settled keeps
    /// its values and takes them as what it can drop back to; any other
    /// keeps none.
    /// Returns how many of its chunks only the file held before, and after.
    pub(super) fn remap(
        &mut self,
        mut chunks: impl FnMut(u32) -> Vec<(ChunkRef, bool)>,
        settled: impl Fn(u32) -> bool,
    ) -> (usize, usize) {
        let base = self.base();
        let count_on_file = |column: &mut Column| {
            column
                .cold
                .get_mut()
                .iter()
                .filter(|cold| matches!(cold.body, Body::OnFile { .. }))
                .count()
        };
        let (mut was, mut is) = (0, 0);
        let now = std::mem::take(&mut self.on_file);
        let mut written = Vec::with_capacity(now.chunks.len());
        for column in now.columns() {
            let image = chunks(column[0].key());
            debug_assert!(
                !image.is_empty() && image.iter().all(|(_, inside)| *inside),
                "the image holds the chunks of a column only the file holds"
            );
            was += column.len();
            is += image.len();
            written.extend(
                image
                    .iter()
                    .map(|(chunk, _)| FileChunk::written(*chunk, column)),
            );
        }
        self.on_file.add(written);
        for (&key, column) in &mut self.by_key {
            was += count_on_file(column);
            let image = chunks(key);
            let inside = !image.is_empty() && image.iter().all(|(_, inside)| *inside);
            let files: Vec<FileChunk> = {
                let now = column.files.get_mut();
                image
                    .iter()
                    .map(|(chunk, _)| FileChunk::written(*chunk, now))
                    .collect()
            };
            let before = column.counts();
            if column.is_cold() {
                let cold = column.cold.get_mut();
                let same = cold.len() == image.len()
                    && cold.iter().zip(&image).all(|(cold, (chunk, _))| {
                        cold.first_row as u64 + base == chunk.meta.row_start
                            && cold.row_count == chunk.meta.row_count
                            && cold.codec == chunk.meta.codec
                    });
                let any_on_file = cold
                    .iter()
                    .any(|chunk| matches!(chunk.body, Body::OnFile { .. }));
                if same {
                    for (cold, (chunk, _)) in cold.iter_mut().zip(&image) {
                        cold.file = Some(*chunk);
                    }
                    column.files.get_mut().clear();
                } else if any_on_file && inside {
                    // Its chunks on file name the image this one replaces: it
                    // reads the new one's instead.
                    *cold = on_file_chunks(&files, base);
                    column.files.get_mut().clear();
                } else {
                    // A group written anew read every chunk of its columns (a
                    // delete loads all its parts, the writer every live row),
                    // and a changed column is hot: none is only on file here.
                    debug_assert!(
                        !any_on_file,
                        "a cold column cut otherwise keeps a chunk only the file held"
                    );
                    for cold in cold.iter_mut() {
                        cold.file = None;
                    }
                    // Its bodies, cut otherwise, stay and read as today; clean
                    // and settled, it can drop back to the new image's chunks.
                    *column.files.get_mut() = if inside && settled(key) {
                        files
                    } else {
                        Vec::new()
                    };
                }
            } else if inside
                && settled(key)
                && column.hot.get().is_some_and(|hot| hot.updates.is_empty())
            {
                *column.files.get_mut() = files;
            } else {
                column.files.get_mut().clear();
            }
            let after = column.counts();
            self.counted.moved(before, after);
            is += count_on_file(column);
        }
        (was, is)
    }

    /// Forgets the file chunks its cold chunks are read from: a group read
    /// as one (`PartKind::Whole`) reads them with its other chunks.
    pub(super) fn forget_files(&mut self) {
        debug_assert!(self.on_file.is_empty(), "a group read as one is in memory");
        for column in self.by_key.values_mut() {
            column.files.get_mut().clear();
            for cold in column.cold.get_mut().iter_mut() {
                cold.file = None;
            }
        }
    }

    /// The bytes of its chunks that are only on file: what a read of all of
    /// them loads.
    pub(super) fn bytes_on_file(&self) -> u64 {
        let listed: u64 = self
            .on_file
            .columns()
            .flatten()
            .map(|chunk| chunk.file.place.length)
            .sum();
        let cold: u64 = self
            .by_key
            .values()
            .map(|column| {
                column
                    .cold
                    .lock()
                    .iter()
                    .filter(|cold| matches!(cold.body, Body::OnFile { .. }))
                    .filter_map(|cold| cold.file)
                    .map(|file| file.place.length)
                    .sum::<u64>()
            })
            .sum();
        listed + cold
    }

    #[cfg(feature = "testing-residency")]
    /// Every chunk of its cold columns with the file chunk it is read from:
    /// `(key, chunk, ref, in memory)`.
    pub(super) fn chunk_refs(&self) -> Vec<(u32, u32, ChunkRef, bool)> {
        let mut refs = Vec::new();
        for chunks in self.on_file.columns() {
            for (index, chunk) in chunks.iter().enumerate() {
                refs.push((chunk.key(), OnFile::at(index).0, chunk.file, false));
            }
        }
        for (&key, column) in &self.by_key {
            // Cloned, so the cold chunks' lock is never taken under it (a
            // thaw takes them in the other order).
            let files = column.files.lock().clone();
            if column.hot.get().is_some() || !files.is_empty() {
                for (index, chunk) in files.iter().enumerate() {
                    refs.push((key, OnFile::at(index).0, chunk.file, true));
                }
                continue;
            }
            for (index, cold) in column.cold.lock().iter().enumerate() {
                if let Some(file) = cold.file {
                    let resident = !matches!(cold.body, Body::OnFile { .. });
                    refs.push((
                        key,
                        u32::try_from(index).unwrap_or(u32::MAX),
                        file,
                        resident,
                    ));
                }
            }
        }
        refs.sort_by_key(|(key, chunk, _, _)| (*key, *chunk));
        refs
    }

    /// What to load for chunk `chunk` of key `key`'s column: the cold case of every read.
    #[cold]
    #[inline(never)]
    pub(super) fn missing(&self, key: u32, chunk: OnFile) -> Missing {
        Missing::new(
            self.table,
            self.group,
            PartKind::ColumnChunk {
                key,
                chunk: chunk.0,
            },
        )
    }

    /// What its columns hold as the account counts it: what the writes
    /// moved them by, with the columns' entries. Read before and after a
    /// write, the difference is the write's.
    pub(super) fn counts(&self) -> ColumnCounts {
        ColumnCounts {
            hot: self.counted.hot.wrapping_add(self.entries_bytes()),
            cold: self.counted.cold.wrapping_add(self.on_file.heap_bytes()),
            ..self.counted
        }
    }

    /// The heap bytes of the columns' entries in the map: its whole table as hashbrown
    /// allocates it (buckets, padded entries, control bytes).
    fn entries_bytes(&self) -> usize {
        self.by_key.allocation_size()
    }

    /// What a compression of the hot columns encodes: each hot column with
    /// values and no update chains whose chunks, with their metadata, hold
    /// less than its hot form, a vector of rows a chunk (as a spill encodes
    /// it). Cold columns stay as they are.
    ///
    /// # Errors
    ///
    /// Returns the encoder's error for a value the format cannot hold.
    pub(super) fn plan_compress(&self) -> Result<CompressPlan> {
        let mut plan = CompressPlan {
            columns: Vec::new(),
            kept_with_chains: 0,
        };
        for (key, column) in &self.by_key {
            if column.is_cold() {
                continue;
            }
            match column.plan_spill()? {
                SpillPlan::Nothing => {}
                SpillPlan::Chained => plan.kept_with_chains += 1,
                // Encoded only when that holds less than the hot form.
                SpillPlan::Write(mut chunks) => {
                    if chunks.cold_bytes()? < chunks.resident {
                        plan.columns.push((*key, chunks));
                    }
                }
            }
        }
        Ok(plan)
    }

    /// Makes the columns of `plan` (planned with no write since) cold, their
    /// chunks on the heap.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`] when a planned column is gone, or the
    /// error of a chunk whose point view cannot be read; the columns before
    /// it stay cold.
    pub(super) fn install_compressed(
        &mut self,
        plan: CompressPlan,
        memory: Option<&Arc<BufferManager>>,
        thaws: &ThawSink,
    ) -> Result<Compressed> {
        let mut done = plan.counts();
        for (key, chunks) in plan.columns {
            let column = self
                .by_key
                .get_mut(&key)
                .ok_or_else(|| Error::Internal("a compressed column is gone".to_string()))?;
            let resident = chunks.resident;
            let before = column.counts();
            column.install_in_memory(chunks, memory, thaws)?;
            let after = column.counts();
            self.counted.moved(before, after);
            done.columns += 1;
            done.freed_bytes += resident.saturating_sub(after.cold + after.chunks);
        }
        Ok(done)
    }

    /// The column of key `key` as a read of all its rows finds it, `None` without one. A cold
    /// column stays cold.
    pub(super) fn read(&self, key: u32) -> Option<ColumnRead<'_>> {
        if let Some(column) = self.by_key.get(&key) {
            return Some(column.read());
        }
        let base = self.base();
        let chunks: Vec<ColdRows> = self
            .on_file
            .of(key)
            .iter()
            .enumerate()
            .map(|(index, chunk)| ColdRows {
                first_row: chunk.first_row(base),
                row_count: chunk.file.meta.row_count,
                codec: chunk.file.meta.codec,
                body: RowsBody::OnFile {
                    chunk: OnFile::at(index),
                    bounds: chunk.bounds.clone(),
                },
            })
            .collect();
        (!chunks.is_empty()).then_some(ColumnRead::Cold(chunks))
    }

    /// The value of key `key` at `row`. Inlined: not inlined, its result
    /// returns through memory, and a write that reads the value it replaces
    /// costs about 28 instructions more per read (Callgrind, store_apply rows).
    #[inline]
    pub(super) fn get(&self, key: u32, row: usize) -> std::result::Result<Option<Value>, Missing> {
        match self.by_key.get(&key) {
            Some(column) => column.get(row).map_err(|chunk| self.missing(key, chunk)),
            None => self.refuse_row(key, row).map(|()| None),
        }
    }

    /// Adds a chunk of key `key` as the file holds it, for rows from
    /// `first_row`. The load has already decoded and validated the chunk.
    #[cfg(test)]
    pub(super) fn add_cold(
        &mut self,
        key: u32,
        first_row: usize,
        row_count: u32,
        codec: u8,
        bytes: Bytes,
    ) {
        let decoded = decode_column_chunk_bytes(&bytes, codec, row_count)
            .map_or(0, |decoded| decoded_size(first_row, &decoded.values));
        self.add_cold_reporting(key, first_row, row_count, codec, bytes, None, decoded, None);
    }

    /// Adds a chunk of key `key` as the file holds it, for rows from
    /// `first_row`, a new column reporting its thaw to `thaws`. The load has
    /// already decoded and validated the chunk, and measured what it takes
    /// decoded ([`decoded_size`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "a chunk's directory entry, its bytes, the measure of its decode and its place, as the load has them"
    )]
    pub(super) fn add_cold_reporting(
        &mut self,
        key: u32,
        first_row: usize,
        row_count: u32,
        codec: u8,
        bytes: Bytes,
        thaws: Option<ThawSink>,
        decoded: usize,
        file: Option<ChunkRef>,
    ) {
        let column = self
            .by_key
            .entry(key)
            .or_insert_with(|| Column::cold(thaws));
        let before = column.counts();
        if column.is_cold() {
            let point = Arc::new(
                LazyPointView::new(&bytes, codec, row_count).expect("a chunk the load checked"),
            );
            column.cold.lock().push(ColdChunk {
                first_row,
                row_count,
                codec,
                body: Body::Memory { bytes, point },
                decoded,
                file,
                checked: true,
            });
        } else {
            // Written to already: decode into the hot values.
            let decoded = decode_column_chunk_bytes(&bytes, codec, row_count)
                .expect("a chunk the load checked");
            // Not cold: the hot form is there, so no chunk is read.
            let hot = column.hot_mut().expect("a column written to is hot");
            for (offset, value) in decoded.values {
                hot.set(first_row + offset as usize, &value);
            }
        }
        let after = column.counts();
        self.counted.moved(before, after);
    }

    /// Whether a value of key `key` may meet `value` by `op`: by the zone
    /// map of the hot column, or when cold by its chunks' bounds, a chunk
    /// without any may. A cold column's chunks are all a reader can read of
    /// it: writes and kept history thaw it first. `None` without a column of
    /// the key.
    pub(super) fn might_match(&self, key: u32, op: CompareOp, value: &Value) -> Option<bool> {
        let Some(column) = self.by_key.get(&key) else {
            let chunks = self.on_file.of(key);
            return (!chunks.is_empty()).then(|| {
                chunks.iter().any(|chunk| {
                    chunk
                        .bounds
                        .zone_map(chunk.file.meta.codec)
                        .is_none_or(|zone| zone_might_match(&zone, op, value))
                })
            });
        };
        if let Some(hot) = column.hot.get() {
            return Some(hot.might_match(op, value));
        }
        // Under the chunks' lock: a thaw publishes the hot form first.
        let cold = column.cold.lock();
        Some(match column.hot.get() {
            Some(hot) => hot.might_match(op, value),
            None => cold
                .iter()
                .enumerate()
                .any(|(index, chunk)| chunk.might_match(index, op, value)),
        })
    }

    /// Whether the column of key `key` has a bound with a stale side, which a
    /// collect rebuilds (`stale_bounds`): a hot column's only.
    pub(super) fn has_stale_bound(&self, key: u32) -> bool {
        self.by_key
            .get(&key)
            .and_then(|column| column.hot.get())
            .is_some_and(|hot| hot.bound.is_stale())
    }

    /// Whether any column has a bound with a stale side.
    #[cfg(test)]
    pub(super) fn any_stale_bound(&self) -> bool {
        self.by_key.keys().any(|key| self.has_stale_bound(*key))
    }

    /// Whether every value the column of key `key` holds is of `kind`'s kind
    /// or a null: by the hot column's bound, or by the cold chunks' zone maps
    /// and, for values of several kinds, the kinds their point views saw.
    /// `None` when a part of the column says neither; `Some(true)` without a
    /// column of the key, which holds nothing.
    pub(super) fn holds_only_kind(&self, key: u32, kind: ValueKinds) -> Option<bool> {
        // What the first chunk that does not hold only the kind answers.
        fn all(mut chunks: impl Iterator<Item = Option<bool>>) -> Option<bool> {
            chunks
                .find(|holds| *holds != Some(true))
                .unwrap_or(Some(true))
        }
        let Some(column) = self.by_key.get(&key) else {
            return all(self
                .on_file
                .of(key)
                .iter()
                .map(|chunk| bounds_hold_only_kind(&chunk.bounds, chunk.file.meta.codec, kind)));
        };
        if let Some(hot) = column.hot.get() {
            return bound_holds_only_kind(hot, kind);
        }
        // Under the chunks' lock: a thaw publishes the hot form first.
        let cold = column.cold.lock();
        if let Some(hot) = column.hot.get() {
            return bound_holds_only_kind(hot, kind);
        }
        all(cold
            .iter()
            .enumerate()
            .map(|(index, chunk)| chunk.holds_only_kind(index, kind)))
    }

    /// The columns that still hold their chunks encoded.
    pub(super) fn cold_count(&self) -> usize {
        self.by_key
            .values()
            .filter(|column| column.is_cold())
            .count()
            + self.on_file.columns().count()
    }

    /// Sets the value of key `key` at `row`.
    /// Returns whether it made the column.
    pub(super) fn set(
        &mut self,
        key: u32,
        row: usize,
        value: &Value,
    ) -> std::result::Result<bool, Missing> {
        self.refuse_column(key)?;
        let (table, group) = (self.table, self.group);
        let (column, made) = column_of(&mut self.by_key, key, value);
        let (hot, _) = column
            .hot_counted()
            .map_err(|chunk| missing(table, group, key, chunk))?;
        let held = hot.counted_bytes();
        hot.set(row, value);
        self.counted.hot = self
            .counted
            .hot
            .wrapping_add(hot.counted_bytes().wrapping_sub(held));
        Ok(made)
    }

    /// Takes the value of key `key` at `row` out.
    pub(super) fn take(
        &mut self,
        key: u32,
        row: usize,
    ) -> std::result::Result<Option<Value>, Missing> {
        self.refuse_column(key)?;
        let (table, group) = (self.table, self.group);
        let Some(column) = self.by_key.get_mut(&key) else {
            return Ok(None);
        };
        let (hot, _) = column
            .hot_counted()
            .map_err(|chunk| missing(table, group, key, chunk))?;
        let held = hot.counted_bytes();
        let taken = hot.take(row);
        self.counted.hot = self
            .counted
            .hot
            .wrapping_add(hot.counted_bytes().wrapping_sub(held));
        Ok(taken)
    }

    /// The column of key `key`, for reads of many rows without a lookup each;
    /// `None` for one only the file holds too, whose rows
    /// [`refuse_row`](Self::refuse_row) answers for.
    pub(super) fn column(&self, key: u32) -> Option<&Column> {
        self.by_key.get(&key)
    }

    /// The value of key `key` at `row` as `read` sees it.
    #[inline]
    pub(super) fn get_at(
        &self,
        key: u32,
        row: usize,
        read: Read,
    ) -> std::result::Result<Option<Value>, Missing> {
        grafeo_common::work::count(grafeo_common::work::Work::ColumnRead, 1);
        match self.by_key.get(&key) {
            Some(column) => column
                .value_at(row, read)
                .map_err(|chunk| self.missing(key, chunk)),
            None => self.refuse_row(key, row).map(|()| None),
        }
    }

    /// Writes the value of key `key` at `row` (`None` takes it out), first
    /// keeping the value it replaces for the readers that must not see the
    /// write (`keep`: the writer's stamp and the epoch it reads at; `None`
    /// keeps nothing). Returns what the write does to the writer's version
    /// of the value.
    pub(super) fn write(
        &mut self,
        key: u32,
        row: usize,
        value: Option<&Value>,
        keep: Option<(u64, u64)>,
    ) -> std::result::Result<(PendingVersion, bool), Missing> {
        self.refuse_column(key)?;
        let (table, group) = (self.table, self.group);
        let on_file = |chunk| missing(table, group, key, chunk);
        let (column, made) = match value {
            Some(value) => column_of(&mut self.by_key, key, value),
            None => match self.by_key.get_mut(&key) {
                Some(column) => (column, false),
                None => return Ok((PendingVersion::Created, false)),
            },
        };
        let (hot, before) = column.hot_counted().map_err(on_file)?;
        // What the replaced value holds, measured once: for the chain that
        // keeps it and for the values' count.
        let replaced = hot.data.payload_at(row);
        let version = column.keep(row, keep, replaced).map_err(on_file)?;
        let hot = column.hot_mut().map_err(on_file)?;
        match value {
            Some(value) => hot.set_replacing(row, value, replaced),
            None => {
                hot.take_replacing(row, replaced);
            }
        }
        let (_, after) = column.hot_counted().map_err(on_file)?;
        self.counted.moved(before, after);
        Ok((version, made))
    }

    /// Writes `value` back at `row` of key `key` (`None` takes the value
    /// out), keeping nothing: an undo.
    pub(super) fn restore(
        &mut self,
        key: u32,
        row: usize,
        value: Option<&Value>,
    ) -> std::result::Result<(), Missing> {
        match value {
            // The column of a value an undo writes back is there: the write
            // undone was to it.
            Some(value) => {
                self.set(key, row, value)?;
            }
            None => {
                self.take(key, row)?;
            }
        }
        Ok(())
    }

    /// Commits the newest kept value of key `key` at `row` at `at`, if
    /// transaction stamp `pending` kept it (see [`Updates::stamp`]).
    pub(super) fn stamp(
        &mut self,
        key: u32,
        row: usize,
        pending: u64,
        at: u64,
    ) -> std::result::Result<Option<u64>, Missing> {
        self.refuse_column(key)?;
        let (table, group) = (self.table, self.group);
        let Some(column) = self.by_key.get_mut(&key) else {
            return Ok(None);
        };
        Ok(column
            .updates_mut()
            .map_err(|chunk| missing(table, group, key, chunk))?
            .stamp(row, pending, at))
    }

    /// Rolls back transaction stamp `pending`'s first write of key `key` at
    /// `row`: writes back what its undo node kept, what the row held before
    /// the transaction wrote it, and takes it out of the node (see
    /// [`Updates::undo`]). Returns `false`, changing nothing, when no node
    /// of the transaction holds the row.
    pub(super) fn undo(
        &mut self,
        key: u32,
        row: usize,
        pending: u64,
    ) -> std::result::Result<bool, Missing> {
        self.refuse_column(key)?;
        let (table, group) = (self.table, self.group);
        let Some(column) = self.by_key.get_mut(&key) else {
            return Ok(false);
        };
        let (hot, before) = column
            .hot_counted()
            .map_err(|chunk| missing(table, group, key, chunk))?;
        let Some(kept) = hot.updates.undo(row, pending) else {
            return Ok(false);
        };
        match kept {
            Some(value) => hot.set(row, &value),
            None => {
                hot.take(row);
            }
        }
        let after = counts_of_hot(hot);
        self.counted.moved(before, after);
        Ok(true)
    }

    /// Drops the kept values every reader at `horizon` or later sees past;
    /// returns how many it dropped.
    pub(super) fn collect(&mut self, horizon: u64) -> usize {
        let mut dropped = 0;
        // Only a hot column holds update chains.
        for hot in self
            .by_key
            .values_mut()
            .filter_map(|column| column.hot.get_mut())
        {
            if !hot.updates.is_empty() {
                let before = counts_of_hot(hot);
                dropped += hot.updates.collect(horizon);
                self.counted.moved(before, counts_of_hot(hot));
            }
            hot.rebuild_stale_bound();
        }
        dropped
    }

    /// [`collect`](Self::collect) of the rows of vector `vector` alone.
    pub(super) fn collect_vector(&mut self, vector: usize, horizon: u64) -> usize {
        let mut dropped = 0;
        // Only a hot column holds update chains.
        for hot in self
            .by_key
            .values_mut()
            .filter_map(|column| column.hot.get_mut())
        {
            if hot.updates.has_chain(vector) {
                let before = counts_of_hot(hot);
                dropped += hot.updates.collect_vector(vector, horizon);
                self.counted.moved(before, counts_of_hot(hot));
            }
            hot.rebuild_stale_bound();
        }
        dropped
    }

    /// Whether a column has a chain in vector `vector`.
    pub(super) fn has_chain(&self, vector: usize) -> bool {
        self.by_key
            .values()
            .filter_map(Column::updates)
            .any(|updates| updates.has_chain(vector))
    }

    /// Every value at `row`, by key id.
    pub(super) fn row(
        &self,
        row: usize,
    ) -> impl Iterator<Item = std::result::Result<(u32, Value), Missing>> + '_ {
        self.by_key
            .iter()
            .filter_map(move |(key, column)| match column.get(row) {
                Ok(value) => value.map(|value| Ok((*key, value))),
                Err(chunk) => Some(Err(self.missing(*key, chunk))),
            })
            .chain(self.on_file_at(row).map(Err))
    }

    /// Every value at `row` as `read` sees it, by key id.
    pub(super) fn row_at(
        &self,
        row: usize,
        read: Read,
    ) -> impl Iterator<Item = std::result::Result<(u32, Value), Missing>> + '_ {
        self.by_key
            .iter()
            .filter_map(move |(key, column)| match column.value_at(row, read) {
                Ok(value) => value.map(|value| Ok((*key, value))),
                Err(chunk) => Some(Err(self.missing(*key, chunk))),
            })
            .chain(self.on_file_at(row).map(Err))
    }

    /// Gives back each hot column's value pages of the vectors `vectors`
    /// names, a bit per vector: the row group's vectors without a row in any
    /// version, wherever they are in the group. A cold column holds only the
    /// chunks of its rows and stays as it is. Returns the heap bytes freed.
    pub(super) fn free_pages(&mut self, vectors: u32) -> usize {
        let mut freed = 0;
        for hot in self
            .by_key
            .values_mut()
            .filter_map(|column| column.hot.get_mut())
        {
            let before = counts_of_hot(hot);
            freed += hot.free_pages(vectors);
            self.counted.moved(before, counts_of_hot(hot));
        }
        freed
    }

    /// Takes every value at `row` out, with what any chain kept of it. A
    /// cold column without a value at the row stays cold.
    pub(super) fn clear_row(&mut self, row: usize) -> std::result::Result<(), Missing> {
        self.on_file_at(row).next().map_or(Ok(()), Err)?;
        self.clear_pending_row(row)
    }

    /// As [`clear_row`](Self::clear_row), of a row whose create was never
    /// committed: no checkpoint wrote it, so a chunk on file holds nothing of
    /// it and stays there.
    pub(super) fn clear_pending_row(&mut self, row: usize) -> std::result::Result<(), Missing> {
        let (table, group) = (self.table, self.group);
        for (key, column) in &mut self.by_key {
            let on_file = |chunk| missing(table, group, *key, chunk);
            if column.is_cold() && !column.has_value(row).unwrap_or(false) {
                continue;
            }
            let (hot, before) = column.hot_counted().map_err(on_file)?;
            hot.take(row);
            if !hot.updates.is_empty() {
                hot.updates.remove_row(row);
            }
            self.counted.moved(before, counts_of_hot(hot));
        }
        Ok(())
    }

    /// Takes every value at `row` out of the hot columns, with what any chain
    /// kept of it, and thaws none (`reclaim`). Returns whether a cold column
    /// still holds a value at the row: the row is parked until the column is
    /// hot.
    pub(super) fn clear_row_hot(&mut self, row: usize) -> std::result::Result<bool, Missing> {
        self.on_file_at(row).next().map_or(Ok(()), Err)?;
        let (table, group) = (self.table, self.group);
        let mut parked = false;
        for (key, column) in &mut self.by_key {
            if column.is_cold() {
                let on_file = |chunk| missing(table, group, *key, chunk);
                parked |= column.get(row).map_err(on_file)?.is_some();
                continue;
            }
            let Some(hot) = column.hot.get_mut() else {
                continue;
            };
            if !hot.present.get(row) && hot.updates.is_empty() {
                continue;
            }
            let before = counts_of_hot(hot);
            hot.take(row);
            if !hot.updates.is_empty() {
                hot.updates.remove_row(row);
            }
            self.counted.moved(before, counts_of_hot(hot));
            // What changed is no longer the file's (as `hot_mut` notes it).
            column.files.get_mut().clear();
        }
        Ok(parked)
    }

    /// Builds each hot column's bound with a stale side anew, once no chain
    /// is kept: after [`clear_row_hot`](Self::clear_row_hot) took a value
    /// at an extreme out (`reclaim`).
    pub(super) fn rebuild_stale_bounds(&mut self) {
        for hot in self
            .by_key
            .values_mut()
            .filter_map(|column| column.hot.get_mut())
        {
            hot.rebuild_stale_bound();
        }
    }

    /// Gives back the presence bits, and a boolean column's value bits, past each hot column's
    /// last value (`reclaim`, after its clears).
    pub(super) fn shrink_bits(&mut self) {
        for column in self.by_key.values_mut() {
            let Some(hot) = column.hot.get_mut() else {
                continue;
            };
            let before = counts_of_hot(hot);
            hot.present.shrink();
            if let Data::Bool(bits) = &mut hot.data {
                bits.shrink();
            }
            self.counted.moved(before, counts_of_hot(hot));
        }
    }

    /// The heap bytes of the update chains.
    pub(super) fn updates_bytes(&self) -> usize {
        self.by_key
            .values()
            .filter_map(Column::updates)
            .map(|updates| {
                updates.heap_bytes(|kept| kept.as_ref().map_or(0, Value::estimated_size_bytes))
            })
            .sum()
    }

    /// The undo nodes of the update chains.
    #[cfg(test)]
    pub(super) fn update_nodes(&self) -> usize {
        self.by_key
            .values()
            .filter_map(Column::updates)
            .map(Updates::nodes)
            .sum()
    }

    /// What the update chains of key `key` kept of `row`, oldest first, each
    /// with the stamp of the write over it (see [`Updates::kept_stamped`]).
    pub(super) fn kept(
        &self,
        key: u32,
        row: usize,
    ) -> impl Iterator<Item = (u64, &Option<Value>)> + '_ {
        self.by_key
            .get(&key)
            .and_then(Column::updates)
            .into_iter()
            .flat_map(move |updates| updates.kept_stamped(row))
    }

    /// What the update chains kept of the vector of `row`, by key (see
    /// [`Updates::by_row`]).
    pub(super) fn kept_by_row(&self, row: usize, wanted: impl Fn(u64) -> bool) -> KeptValues<'_> {
        self.by_key
            .iter()
            .filter_map(|(key, column)| Some((*key, column.updates()?.by_row(row, &wanted))))
            .collect()
    }

    /// Every value the update chains keep: its row, the stamp of the write over it, and the
    /// value before (`None`: the row had none).
    pub(super) fn stamped_kept(&self) -> impl Iterator<Item = (usize, u64, &Option<Value>)> + '_ {
        self.by_key
            .values()
            .filter_map(Column::updates)
            .flat_map(Updates::stamped)
    }

    /// Restores the update chains of key `key` a load reads from a file's
    /// history (see [`Updates::load`]), thawing its column: a column with
    /// chains is hot (Q9). A key with no value left in the rows (every row
    /// had it removed last) gets an empty column to hold them. The bound,
    /// so far of the live values, comes to cover the kept ones.
    pub(super) fn load_kept(
        &mut self,
        key: u32,
        kept: Vec<(usize, u64, Option<Value>)>,
    ) -> std::result::Result<(), Missing> {
        self.refuse_column(key)?;
        let (table, group) = (self.table, self.group);
        let column = self.by_key.entry(key).or_insert_with(|| Column::cold(None));
        let (hot, before) = column
            .hot_counted()
            .map_err(|chunk| missing(table, group, key, chunk))?;
        hot.bound = kept
            .iter()
            .filter_map(|(_, _, value)| value.as_ref())
            .fold(hot.bound, |bound, value| {
                bound.covering_kept(&hot.data, value)
            });
        hot.updates.load(kept);
        self.counted.moved(before, counts_of_hot(hot));
        Ok(())
    }

    /// The rows the update chains of key `key` hold, `None` when they hold
    /// none.
    pub(super) fn chained_rows(&self, key: u32) -> Option<Bitset> {
        self.by_key.get(&key)?.updates()?.rows()
    }

    /// Each column written out, by key id ascending.
    #[cfg(test)]
    pub(super) fn canonical(&self) -> Vec<(u32, String)> {
        let mut columns: Vec<(u32, String)> = self
            .by_key
            .iter()
            .map(|(key, column)| (*key, format!("{column:?}")))
            .chain(
                self.on_file
                    .columns()
                    .map(|chunks| (chunks[0].key(), format!("{chunks:?}"))),
            )
            .collect();
        columns.sort_unstable();
        columns
    }

    /// The key ids it has a column of.
    pub(super) fn keys(&self) -> impl Iterator<Item = u32> + '_ {
        self.by_key
            .keys()
            .copied()
            .chain(self.on_file.columns().map(|chunks| chunks[0].key()))
    }

    /// The heap bytes of the decoded values and of the columns themselves.
    pub(super) fn hot_bytes(&self) -> usize {
        self.by_key.values().map(Column::hot_bytes).sum::<usize>() + self.entries_bytes()
    }

    /// The heap bytes of the chunks its columns still hold encoded.
    #[cfg(test)]
    pub(super) fn cold_bytes(&self) -> usize {
        self.by_key.values().map(Column::cold_bytes).sum::<usize>()
    }

    /// The metadata of the chunks its columns still hold encoded.
    pub(super) fn cold_meta_bytes(&self) -> usize {
        self.by_key
            .values()
            .map(Column::cold_meta_bytes)
            .sum::<usize>()
            + self.on_file.heap_bytes()
    }

    /// The bytes of the chunks its columns still hold encoded, in memory.
    pub(super) fn cold_chunk_bytes(&self) -> usize {
        self.by_key
            .values()
            .map(Column::cold_chunk_bytes)
            .sum::<usize>()
    }

    /// The heap bytes a spill of key `key`'s column would move to disk
    /// (see `Column::spillable_bytes`).
    pub(super) fn spillable_bytes(&self, key: u32) -> usize {
        self.by_key.get(&key).map_or(0, Column::spillable_bytes)
    }

    /// About what a write of key `key` thaws: the decoded bytes of its
    /// column while it is cold.
    pub(super) fn thaw_bytes(&self, key: u32) -> usize {
        match self.by_key.get(&key) {
            Some(column) => column.thaw_bytes(),
            None => self.on_file.of(key).iter().map(|chunk| chunk.decoded).sum(),
        }
    }

    /// Sets its count to what its columns hold: after a load that built them
    /// without counting, so its count moves with them from then on.
    pub(super) fn retally(&mut self) {
        let mut counted = ColumnCounts::default();
        for column in self.by_key.values() {
            counted.moved(ColumnCounts::default(), column.counts());
        }
        self.counted = counted;
    }

    /// What a spill of key `key`'s column writes (see [`SpillPlan`]).
    ///
    /// # Errors
    ///
    /// Returns the encoder's error for a value the format cannot hold.
    pub(super) fn plan_spill(&self, key: u32) -> Result<SpillPlan> {
        match self.by_key.get(&key) {
            Some(column) => column.plan_spill(),
            None => Ok(SpillPlan::Nothing),
        }
    }

    /// Makes key `key`'s column cold, read from `mapped`, the spill file of
    /// `chunks` (planned with no write since); returns the column's heap
    /// bytes after.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`], changing nothing, when `mapped` does not
    /// hold the planned bytes, or the column is gone.
    pub(super) fn install_spill(
        &mut self,
        key: u32,
        chunks: SpillChunks,
        mapped: &Bytes,
        thaws: &ThawSink,
    ) -> Result<usize> {
        let column = self
            .by_key
            .get_mut(&key)
            .ok_or_else(|| Error::Internal("a spilled column is gone".to_string()))?;
        let before = column.counts();
        column.install_spill(chunks, mapped, thaws)?;
        let after = column.counts();
        self.counted.moved(before, after);
        Ok(after.cold + after.chunks)
    }

    /// Brings key `key`'s spilled column back into memory; returns whether
    /// it was spilled.
    ///
    /// # Errors
    ///
    /// Returns a chunk's decode error; the column then stays spilled.
    pub(super) fn reload(&mut self, key: u32) -> Result<bool> {
        let (table, group) = (self.table, self.group);
        match self.by_key.get_mut(&key) {
            // A column kept on disk with chunks still on file: a thaw needs
            // every chunk, so it stays as it is.
            Some(column) if first_on_file(&column.cold.lock()).is_some() => Ok(false),
            Some(column) if column.is_spilled() => column
                .thaw()
                // A spilled chunk reads from its spill file, never from the database file.
                .map_err(|chunk| missing(table, group, key, chunk).unexpected())?
                .map(|()| true),
            _ => Ok(false),
        }
    }

    /// The key ids of its spilled columns.
    pub(super) fn spilled_keys(&self) -> impl Iterator<Item = u32> + '_ {
        self.by_key
            .iter()
            .filter(|(_, column)| column.is_spilled())
            .map(|(key, _)| *key)
    }

    /// The bytes of its columns' chunks in spill files.
    pub(super) fn spilled_bytes(&self) -> usize {
        self.by_key.values().map(Column::spilled_bytes).sum()
    }

    /// The columns whose chunks are in spill files.
    pub(super) fn spilled_count(&self) -> usize {
        self.by_key
            .values()
            .filter(|column| column.is_spilled())
            .count()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Barrier};

    use bytes::Bytes;
    use grafeo_common::types::Value;

    use super::{Columns, Data, Hot};
    use crate::codec::column_chunk::{
        LazyPointView, decode_column_chunk_bytes, encode_column_chunk,
    };

    /// The bounds in a file order a float and a decimal from 2^53 on by the float's text (#907): no
    /// such number near a bound is ruled out, every other still is.
    #[test]
    fn a_bound_from_2_to_the_53_on_rules_out_no_number_of_its_float() {
        use grafeo_common::types::Decimal;

        use crate::codec::column_chunk::ZoneMap;
        use crate::graph::lpg::CompareOp;

        // The float 2^60 is below the decimal 2^60 + 1, and the file has the decimal as the least
        // value of the two.
        let whole = 1i64 << 60;
        let float = Value::Float64(2f64.powi(60));
        let decimal = Value::Decimal(Decimal::from_i64(whole + 1));
        let zone = ZoneMap::Values(decimal.clone(), float.clone());
        for value in [float, decimal, Value::Int64(whole), Value::Int64(whole + 1)] {
            for op in [
                CompareOp::Eq,
                CompareOp::Lt,
                CompareOp::Le,
                CompareOp::Gt,
                CompareOp::Ge,
            ] {
                assert!(
                    super::zone_might_match(&zone, op, &value),
                    "{op:?} {value:?}"
                );
            }
        }
        // The next float is 256 further, and below 2^53 the bounds are exact.
        for (zone, outside) in [
            (zone, whole + 256),
            (ZoneMap::Values(Value::Int64(3), Value::Int64(19)), 20),
        ] {
            for outside in [
                Value::Int64(outside),
                Value::Decimal(Decimal::from_i64(outside)),
            ] {
                assert!(
                    !super::zone_might_match(&zone, CompareOp::Eq, &outside),
                    "{outside:?}"
                );
            }
        }
    }

    /// A hot column with a value at a row holds it in memory: a parked row
    /// whose column thawed keeps its bit when its group's other parts go
    /// back to the file, so no checkpoint writes the value.
    #[cfg(feature = "testing-residency")]
    #[test]
    fn a_hot_value_is_held_in_memory() {
        let mut columns = Columns::new(crate::graph::rowgroup::Table::Nodes, 0);
        columns.set(0, 3, &Value::from("Jules")).unwrap();
        assert!(columns.in_memory_holds(3));
        assert!(!columns.in_memory_holds(4), "no value at the row");
    }

    /// What [`super::decoded_size`] says a chunk takes decoded is what a
    /// thaw of it holds, for each kind of column and a column whose rows'
    /// types differ, from a row group's first row and from further in.
    #[test]
    fn a_chunks_decoded_size_is_what_its_thaw_holds() {
        let cases: Vec<Vec<(u32, Value)>> = vec![
            (0..300).map(|i| (i, Value::Int64(i64::from(i)))).collect(),
            (0..70)
                .map(|i| (i * 3, Value::Float64(f64::from(i))))
                .collect(),
            (0..130).map(|i| (i, Value::Bool(i % 3 == 0))).collect(),
            (0..90)
                .map(|i| (i, Value::from(format!("Vincent {i}").as_str())))
                .collect(),
            vec![
                (0, Value::Int64(5)),
                (4, Value::from("Jules")),
                (9, Value::Float64(0.5)),
                (11, Value::Bool(true)),
            ],
        ];
        for first_row in [0, 128] {
            for values in &cases {
                let rows = values.last().unwrap().0 + 1;
                let (codec, bytes) = encode_column_chunk(rows, values, None).unwrap();
                let bytes = Bytes::from(bytes);
                let point = Arc::new(LazyPointView::new(&bytes, codec.to_byte(), rows).unwrap());
                let chunk = super::ColdChunk {
                    first_row,
                    row_count: rows,
                    codec: codec.to_byte(),
                    body: super::Body::Memory { bytes, point },
                    decoded: 0,
                    file: None,
                    checked: true,
                };
                let hot = Hot::decode(std::slice::from_ref(&chunk))
                    .expect("in memory")
                    .unwrap();
                assert_eq!(
                    super::decoded_size(first_row, values),
                    hot.counted_bytes(),
                    "{:?} from row {first_row}",
                    values.first()
                );
            }
        }
    }

    fn add_chunk(columns: &mut Columns, first: usize, rows: u32, values: &[(u32, Value)]) {
        let epochs = vec![17; values.len()];
        let (codec, bytes) = encode_column_chunk(rows, values, Some(&epochs)).unwrap();
        let bytes = Bytes::from(bytes);
        decode_column_chunk_bytes(&bytes, codec.to_byte(), rows).unwrap();
        columns.add_cold(7, first, rows, codec.to_byte(), bytes);
    }

    /// The column of key 7, after a write thawed it.
    fn thawed<'a>(columns: &'a mut Columns, row: usize, value: &Value) -> &'a Hot {
        columns.set(7, row, value).unwrap();
        assert_eq!(columns.cold_count(), 0, "a write thaws the column");
        columns.by_key[&7].hot.get().expect("thawed")
    }

    fn all_rows(rows: u32, value: impl Fn(u32) -> Value) -> Vec<(u32, Value)> {
        (0..rows).map(|row| (row, value(row))).collect()
    }

    /// A cold column of key 7 holding `city(row)` in each of its 128 rows, one chunk, and a
    /// read that sees every value.
    fn cities_column() -> (Columns, super::Read, impl Fn(u32) -> Value) {
        let city =
            |row: u32| Value::from(["Amsterdam", "Kraków", "Málaga", "Zürich"][row as usize % 4]);
        let mut columns = Columns::default();
        add_chunk(&mut columns, 0, 128, &all_rows(128, city));
        (columns, super::Read::At(u64::MAX >> 2), city)
    }

    /// A column thawed between two rows of one batch read gives its hot value for the second
    /// row, not the value of the cold chunk the batch kept, and its other rows stay as they were.
    #[test]
    fn a_batch_reads_a_column_thawed_between_two_rows_in_its_hot_form() {
        let (mut columns, read, city) = cities_column();
        let mut cursor = super::ColumnCursor::new(128);
        assert_eq!(
            columns.by_key[&7].value_in(0, read, &mut cursor),
            Ok(Some(city(0)))
        );
        thawed(&mut columns, 1, &Value::from("Göteborg"));
        let column = &columns.by_key[&7];
        assert_eq!(
            column.value_in(1, read, &mut cursor),
            Ok(Some(Value::from("Göteborg")))
        );
        assert_eq!(column.value_in(2, read, &mut cursor), Ok(Some(city(2))));
    }

    /// A column spilled between two rows of one batch read still reads its rows: from the chunk
    /// the batch kept while it stays in it, from the spilled chunk once it leaves.
    #[test]
    fn a_batch_reads_the_rows_of_a_column_spilled_between_two_rows() {
        let (mut columns, read, city) = cities_column();
        let mut cursor = super::ColumnCursor::new(128);
        assert_eq!(
            columns.by_key[&7].value_in(0, read, &mut cursor),
            Ok(Some(city(0)))
        );
        let super::SpillPlan::Write(chunks) = columns.plan_spill(7).unwrap() else {
            panic!("a cold column in memory spills its chunks");
        };
        let mapped = Bytes::from(chunks.bytes.clone());
        let thaws = super::super::account::ThawSink::scratch(super::super::Table::Nodes);
        columns.install_spill(7, chunks, &mapped, &thaws).unwrap();
        let column = &columns.by_key[&7];
        assert!(column.is_spilled());
        for row in [1, 127] {
            assert_eq!(
                column.value_in(row as usize, read, &mut cursor),
                Ok(Some(city(row)))
            );
        }
        cursor.leave();
        for row in [2, 3, 126] {
            assert_eq!(
                column.value_in(row as usize, read, &mut cursor),
                Ok(Some(city(row)))
            );
        }
    }

    /// A cold chunk of values of several kinds keeps no bounds: whether it holds only numbers or
    /// only strings comes from the kinds its point view saw, nulls aside, and a list of
    /// integers is a list, not a number. The read keeps the column cold.
    #[test]
    fn a_cold_chunk_of_mixed_kinds_says_which_kinds_it_holds() {
        use crate::execution::operators::value_utils::ValueKinds;

        let numbers = [
            (0, Value::Int64(1)),
            (1, Value::Float64(2.5)),
            (2, Value::Null),
            (4, Value::Int64(-4)),
        ];
        let list = Value::List(vec![Value::Int64(1), Value::Int64(2)].into());
        let lists = [(0, list.clone()), (1, Value::Null), (2, list)];
        let strings = [(0, Value::from("Gilfoyle")), (2, Value::Null)];
        for (values, rows, numbers_only, strings_only) in [
            (&numbers[..], 5, true, false),
            (&lists[..], 3, false, false),
            (&strings[..], 3, false, true),
        ] {
            let mut columns = Columns::default();
            add_chunk(&mut columns, 0, rows, values);
            assert_eq!(
                columns.holds_only_kind(7, ValueKinds::NUMBERS),
                Some(numbers_only),
                "{values:?}"
            );
            assert_eq!(
                columns.holds_only_kind(7, ValueKinds::STRINGS),
                Some(strings_only),
                "{values:?}"
            );
            assert_eq!(columns.cold_count(), 1, "{values:?}");
        }
    }

    /// A cold column counts each chunk's point view as the view holds it once built, the same
    /// before a read builds the views and after: a dictionary, values of several kinds, and a
    /// sparse chunk (its rank words).
    #[test]
    fn a_cold_column_counts_its_point_views_as_built() {
        let names = ["Gilfoyle", "Dinesh", "Jared"];
        let sparse: Vec<(u32, Value)> = (0..300)
            .step_by(3)
            .map(|row| (row, Value::from(format!("name-{row}").as_str())))
            .collect();
        let dict = all_rows(200, |row| Value::from(names[row as usize % 3]));
        let mixed = all_rows(200, |row| {
            if row % 2 == 0 {
                Value::Int64(i64::from(row))
            } else {
                Value::from(format!("Hooli {row}").as_str())
            }
        });
        for (name, rows, values) in [
            ("sparse", 300, sparse),
            ("dict", 200, dict),
            ("mixed", 200, mixed),
        ] {
            let mut columns = Columns::default();
            add_chunk(&mut columns, 0, rows, &values);
            let column = &columns.by_key[&7];
            let counted = column.cold_bytes();

            let cold = column.cold.lock();
            let list = cold.capacity() * std::mem::size_of::<super::ColdChunk>();
            let chunks: usize = cold.iter().map(super::ColdChunk::heap_bytes).sum();
            let indexes: usize = cold
                .iter()
                .enumerate()
                .map(|(index, chunk)| chunk.point(index).unwrap().index_heap_bytes())
                .sum();
            let views = cold.len() * std::mem::size_of::<LazyPointView>() + indexes;
            drop(cold);

            assert!(indexes > 0, "{name}: the view holds an index");
            assert_eq!(
                counted,
                list + views + chunks,
                "{name}: counted before the views are built"
            );
            assert_eq!(column.cold_bytes(), counted, "{name}: and after");
        }
    }

    /// A cold chunk proves no more than its values allow, and a chunk of values of any kind
    /// proves what its thawed column proves: per chunk and per comparison, a chunk that says no
    /// value meets the operand holds none that does (checked against every value), and a
    /// chunk of any values answers as the decoded column's bound does. Mixed numbers bound,
    /// a NaN among them or a nested value leaves no bound (anything may match), and a chunk of
    /// one value bounds by it. The checks keep the column cold.
    #[test]
    fn a_cold_chunk_proves_what_its_thawed_column_proves() {
        use std::cmp::Ordering;

        use crate::graph::lpg::CompareOp;
        use grafeo_common::types::Date;

        let list = Value::List(vec![Value::Int64(1), Value::Int64(2)].into());
        let cases: Vec<Vec<Value>> = vec![
            vec![
                Value::Int64(1),
                Value::Float64(2.5),
                Value::Int64(5),
                Value::Int64(-4),
            ],
            vec![
                Value::Int64(1),
                Value::Float64(f64::NAN),
                Value::Float64(2.5),
            ],
            vec![Value::Date(Date::from_days(3))],
            vec![Value::Int64(3)],
            vec![Value::Int64(3), list, Value::Int64(9)],
            vec![
                Value::Float64(1.5),
                Value::Float64(f64::NAN),
                Value::Float64(-2.0),
            ],
            vec![Value::Int64(3), Value::Int64(9), Value::Int64(-2)],
            // A later value strictly between the least and the greatest so far: it widens
            // neither, compared with the least on one side and the greatest on the other.
            vec![Value::Int64(1), Value::Float64(9.5), Value::Int64(5)],
            vec![
                Value::from("Richard"),
                Value::from("Dinesh"),
                Value::from("Gilfoyle"),
            ],
            vec![Value::from("Pied Piper ".repeat(4)), Value::from("Hooli")],
        ];
        let probes = [
            Value::Int64(-10),
            Value::Int64(-4),
            Value::Int64(1),
            Value::Int64(3),
            Value::Int64(5),
            Value::Int64(100),
            Value::Float64(2.5),
            Value::Float64(f64::NAN),
            Value::Date(Date::from_days(3)),
            Value::Date(Date::from_days(9)),
            Value::from("A"),
            Value::from("Dinesh"),
            Value::from("Pied"),
            Value::from("Pied Piper Pied Piper Pied Piper Pied Piper Z"),
            Value::from("z"),
            Value::Bool(true),
            Value::Null,
        ];
        let ops = [
            CompareOp::Eq,
            CompareOp::Ne,
            CompareOp::Lt,
            CompareOp::Le,
            CompareOp::Gt,
            CompareOp::Ge,
        ];
        // Whether `stored` meets `probe` by `op` as the store orders them; values that do not
        // order (a NaN among them) meet only `<>`.
        let meets = |stored: &Value, op: CompareOp, probe: &Value| {
            let Some(order) = super::super::read::compare_for_range(stored, probe) else {
                return op == CompareOp::Ne;
            };
            match op {
                CompareOp::Eq => order == Ordering::Equal,
                CompareOp::Ne => order != Ordering::Equal,
                CompareOp::Lt => order == Ordering::Less,
                CompareOp::Le => order != Ordering::Greater,
                CompareOp::Gt => order == Ordering::Greater,
                CompareOp::Ge => order != Ordering::Less,
            }
        };
        for values in &cases {
            let rows = u32::try_from(values.len()).unwrap();
            let values: Vec<(u32, Value)> = (0..rows).zip(values.iter().cloned()).collect();
            let (codec, bytes) = encode_column_chunk(rows, &values, None).unwrap();
            let bytes = Bytes::from(bytes);
            let point = Arc::new(LazyPointView::new(&bytes, codec.to_byte(), rows).unwrap());
            let chunk = super::ColdChunk {
                first_row: 0,
                row_count: rows,
                codec: codec.to_byte(),
                body: super::Body::Memory { bytes, point },
                decoded: 0,
                file: None,
                checked: true,
            };
            let hot = Hot::decode(std::slice::from_ref(&chunk))
                .expect("in memory")
                .unwrap();
            let mut columns = Columns::default();
            add_chunk(&mut columns, 0, rows, &values);
            for op in ops {
                for probe in &probes {
                    let cold = chunk.might_match(0, op, probe);
                    if !cold {
                        assert!(
                            !values.iter().any(|(_, stored)| meets(stored, op, probe)),
                            "{values:?} {op:?} {probe:?}: a value meets it"
                        );
                    }
                    if codec == crate::codec::column_chunk::ChunkCodec::Values {
                        assert_eq!(
                            cold,
                            hot.might_match(op, probe),
                            "{values:?} {op:?} {probe:?}: the thawed column answers otherwise"
                        );
                    }
                    assert_eq!(
                        columns.might_match(7, op, probe),
                        Some(cold),
                        "{values:?} {op:?} {probe:?}"
                    );
                }
            }
            assert_eq!(columns.cold_count(), 1, "{values:?}");
        }
    }

    /// A thawed column is as typed as one written row by row, so a compare can read it as a slice and
    /// it costs what a typed column costs.
    #[test]
    fn a_thawed_integer_column_is_typed() {
        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            4_096,
            &all_rows(4_096, |row| Value::Int64(i64::from(row))),
        );
        add_chunk(
            &mut columns,
            4_096,
            4_096,
            &all_rows(4_096, |row| Value::Int64(-i64::from(row))),
        );
        let hot = thawed(&mut columns, 8_192, &Value::Int64(5));
        assert!(matches!(hot.data, Data::Int64(_)), "{:?}", hot.data);
        assert!(
            columns.hot_bytes() <= 8_193 * 17 + 64,
            "eight bytes a row, room for as many as a vector doubles, and a presence bit: {} bytes",
            columns.hot_bytes()
        );
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::Int64(3)));
        assert_eq!(columns.get(7, 4_099).unwrap(), Some(Value::Int64(-3)));
        assert_eq!(columns.get(7, 8_192).unwrap(), Some(Value::Int64(5)));
    }

    #[test]
    fn a_thawed_column_of_each_kind_is_typed() {
        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            64,
            &all_rows(64, |row| Value::Float64(f64::from(row) / 2.0)),
        );
        let hot = thawed(&mut columns, 64, &Value::Float64(0.5));
        assert!(matches!(hot.data, Data::Float64(_)), "{:?}", hot.data);
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::Float64(1.5)));

        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            64,
            &all_rows(64, |row| Value::Bool(row % 2 == 0)),
        );
        let hot = thawed(&mut columns, 64, &Value::Bool(true));
        assert!(matches!(hot.data, Data::Bool(_)), "{:?}", hot.data);
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::Bool(false)));

        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            64,
            &all_rows(64, |row| Value::from(format!("k{row}").as_str())),
        );
        let hot = thawed(&mut columns, 64, &Value::from("Alix"));
        assert!(matches!(hot.data, Data::String(_)), "{:?}", hot.data);
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::from("k3")));
    }

    /// Chunks of two kinds hold each row's own value, whichever kind came first, and a write of
    /// another kind into a typed one moves it to any values with nothing lost.
    #[test]
    fn a_thawed_column_of_mixed_kinds_stays_right() {
        for (first, second) in [
            (Value::Int64(1), Value::from("Gus")),
            (Value::from("Gus"), Value::Int64(1)),
            (Value::Float64(1.5), Value::Int64(1)),
        ] {
            let mut columns = Columns::default();
            add_chunk(&mut columns, 0, 64, &all_rows(64, |_| first.clone()));
            add_chunk(&mut columns, 64, 64, &all_rows(64, |_| second.clone()));
            let written = Value::Bool(true);
            let hot = thawed(&mut columns, 128, &written);
            assert!(matches!(hot.data, Data::Values(_)), "{:?}", hot.data);
            assert_eq!(columns.get(7, 0).unwrap(), Some(first.clone()));
            assert_eq!(columns.get(7, 63).unwrap(), Some(first.clone()));
            assert_eq!(columns.get(7, 64).unwrap(), Some(second.clone()));
            assert_eq!(columns.get(7, 127).unwrap(), Some(second.clone()));
            assert_eq!(columns.get(7, 128).unwrap(), Some(written));
        }
        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            64,
            &all_rows(64, |row| Value::Int64(i64::from(row))),
        );
        let hot = thawed(&mut columns, 3, &Value::from("Gus"));
        assert!(matches!(hot.data, Data::Values(_)), "{:?}", hot.data);
        assert_eq!(columns.get(7, 2).unwrap(), Some(Value::Int64(2)));
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::from("Gus")));
    }

    /// A chunk with gaps keeps them: a row with no value is not read as a zero, in a typed column.
    #[test]
    fn a_thawed_column_keeps_rows_without_a_value() {
        let values: Vec<(u32, Value)> = (0..64)
            .filter(|row| row % 3 == 0)
            .map(|row| (row, Value::Int64(i64::from(row) + 100)))
            .collect();
        let mut columns = Columns::default();
        add_chunk(&mut columns, 0, 64, &values);
        let hot = thawed(&mut columns, 70, &Value::Int64(1));
        assert!(matches!(hot.data, Data::Int64(_)), "{:?}", hot.data);
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::Int64(103)));
        assert_eq!(columns.get(7, 4).unwrap(), None);
        assert_eq!(columns.get(7, 65).unwrap(), None);
        assert!(!columns.by_key[&7].hot.get().unwrap().present.get(4));
    }

    /// The bounds hold every value of a thawed column, so a lookup can still prune by them.
    #[test]
    fn a_thawed_column_keeps_its_bounds() {
        use crate::graph::lpg::CompareOp;

        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            64,
            &all_rows(64, |row| Value::Int64(i64::from(row))),
        );
        thawed(&mut columns, 64, &Value::Int64(1_000));
        assert_eq!(
            columns.might_match(7, CompareOp::Eq, &Value::Int64(1_000)),
            Some(true)
        );
        assert_eq!(
            columns.might_match(7, CompareOp::Eq, &Value::Int64(5)),
            Some(true)
        );
        assert_eq!(
            columns.might_match(7, CompareOp::Eq, &Value::Int64(1_001)),
            Some(false)
        );
    }

    /// A point read must not inflate the column into an owned Value per row.
    #[test]
    fn point_reads_of_a_loaded_integer_column_keep_it_cold() {
        let values: Vec<_> = (0..65_536)
            .map(|row| (row, Value::Int64(i64::from(row))))
            .collect();
        let (codec, encoded) = encode_column_chunk(65_536, &values, None).unwrap();
        let bytes = bytes::Bytes::from(encoded);
        decode_column_chunk_bytes(&bytes, codec.to_byte(), 65_536).unwrap();
        let mut columns = Columns::default();
        columns.add_cold(7, 0, 65_536, codec.to_byte(), bytes);
        let resident = columns.hot_bytes() + columns.cold_bytes();

        for (row, expected) in [(0, 0), (63, 63), (64, 64), (65_535, 65_535)] {
            assert_eq!(columns.get(7, row).unwrap(), Some(Value::Int64(expected)));
        }
        assert_eq!(columns.get(7, 65_536).unwrap(), None);
        assert_eq!(
            columns.cold_count(),
            1,
            "point reads must retain the encoded column"
        );
        assert_eq!(
            (columns.hot_bytes() + columns.cold_bytes()),
            resident,
            "point reads must not allocate a decoded column"
        );
    }

    #[test]
    fn sparse_point_reads_cross_words_and_chunks_without_decoding() {
        let mut columns = Columns::default();
        let values = [0, 63, 64, 127, 128, 255].map(|row| (row, Value::Int64(-i64::from(row) - 1)));
        add_chunk(&mut columns, 300, 256, &values);
        add_chunk(&mut columns, 0, 2, &[(1, Value::Bool(false))]);
        let resident = columns.hot_bytes() + columns.cold_bytes();
        for row in 0..600 {
            let expected = if row == 1 {
                Some(Value::Bool(false))
            } else {
                values.iter().find_map(|(offset, value)| {
                    (row == 300 + *offset as usize).then(|| value.clone())
                })
            };
            assert_eq!(columns.get(7, row).unwrap(), expected, "row {row}");
            assert_eq!(
                columns.row(row).collect::<Result<Vec<_>, _>>().unwrap(),
                expected
                    .into_iter()
                    .map(|value| (7, value))
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(columns.get(7, usize::MAX).unwrap(), None);
        assert_eq!(columns.cold_count(), 1);
        assert_eq!((columns.hot_bytes() + columns.cold_bytes()), resident);
    }

    #[test]
    fn writes_and_removals_preserve_other_cold_rows() {
        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            65,
            &[
                (0, Value::Int64(11)),
                (63, Value::Int64(22)),
                (64, Value::Int64(33)),
            ],
        );
        assert_eq!(columns.get(7, 63).unwrap(), Some(Value::Int64(22)));
        assert_eq!(columns.cold_count(), 1);
        columns.set(7, 63, &Value::from("changed type")).unwrap();
        assert_eq!(columns.cold_count(), 0);
        assert_eq!(columns.get(7, 0).unwrap(), Some(Value::Int64(11)));
        assert_eq!(
            columns.get(7, 63).unwrap(),
            Some(Value::from("changed type"))
        );
        assert_eq!(columns.take(7, 64).unwrap(), Some(Value::Int64(33)));
        assert_eq!(columns.get(7, 64).unwrap(), None);

        let mut columns = Columns::default();
        add_chunk(
            &mut columns,
            0,
            2,
            &[(0, Value::Int64(11)), (1, Value::Int64(22))],
        );
        assert_eq!(columns.take(7, 0).unwrap(), Some(Value::Int64(11)));
        assert_eq!(columns.get(7, 1).unwrap(), Some(Value::Int64(22)));
        columns.clear_row(1).unwrap();
        assert_eq!(columns.get(7, 1).unwrap(), None);
    }

    #[test]
    fn concurrent_point_reads_of_every_codec_keep_every_value() {
        for _ in 0..16 {
            let mut columns = Columns::default();
            let values = (0..4096)
                .map(|row| (row, Value::Int64(i64::from(row))))
                .collect::<Vec<_>>();
            add_chunk(&mut columns, 0, 4096, &values);
            add_chunk(&mut columns, 4096, 1, &[(0, Value::from("Shosanna"))]);
            let columns = Arc::new(columns);
            let start = Arc::new(Barrier::new(4));
            std::thread::scope(|scope| {
                for reader in 0..4 {
                    let columns = Arc::clone(&columns);
                    let start = Arc::clone(&start);
                    scope.spawn(move || {
                        start.wait();
                        for _ in 0..32 {
                            let (row, expected) = if reader == 0 {
                                (4096, Value::from("Shosanna"))
                            } else {
                                (4095, Value::Int64(4095))
                            };
                            assert_eq!(columns.get(7, row).unwrap(), Some(expected));
                        }
                    });
                }
            });
            assert_eq!(columns.cold_count(), 1, "the reads keep it cold");
        }
    }

    #[test]
    fn a_column_keeps_typed_values_and_turns_into_any_values_on_another_type() {
        let mut columns = Columns::default();
        columns.set(7, 3, &Value::Int64(19)).unwrap();
        columns.set(7, 0, &Value::Int64(88)).unwrap();
        assert_eq!(columns.get(7, 3).unwrap(), Some(Value::Int64(19)));
        assert_eq!(columns.get(7, 1).unwrap(), None, "a row without a value");
        columns.set(7, 5, &Value::from("Amsterdam")).unwrap();
        assert_eq!(
            columns.get(7, 0).unwrap(),
            Some(Value::Int64(88)),
            "kept on the change"
        );
        assert_eq!(columns.get(7, 5).unwrap(), Some(Value::from("Amsterdam")));
        assert_eq!(columns.take(7, 3).unwrap(), Some(Value::Int64(19)));
        assert_eq!(columns.get(7, 3).unwrap(), None);
        assert_eq!(columns.take(7, 3).unwrap(), None);
        columns.set(8, 2, &Value::Bool(false)).unwrap();
        columns.set(8, 4, &Value::Bool(true)).unwrap();
        assert_eq!(
            columns.get(8, 2).unwrap(),
            Some(Value::Bool(false)),
            "a false value is present"
        );
        let mut row: Vec<(u32, Value)> = columns.row(0).collect::<Result<_, _>>().unwrap();
        row.sort_by_key(|(key, _)| *key);
        assert_eq!(row, [(7, Value::Int64(88))]);
    }

    #[test]
    fn an_emptied_column_takes_the_type_of_its_next_value() {
        let mut columns = Columns::default();
        columns.set(1, 0, &Value::Int64(3)).unwrap();
        columns.take(1, 0).unwrap();
        columns.set(1, 0, &Value::from("Gus")).unwrap();
        assert_eq!(columns.get(1, 0).unwrap(), Some(Value::from("Gus")));
        columns.set(1, 1, &Value::Null).unwrap();
        assert_eq!(
            columns.get(1, 1).unwrap(),
            Some(Value::Null),
            "a null is a value the row holds"
        );
    }

    /// The values of `key` every row shows to `read`, in row order.
    fn visible(columns: &Columns, key: u32, read: super::Read) -> Vec<Value> {
        (0..8)
            .filter_map(|row| columns.get_at(key, row, read).unwrap())
            .collect()
    }

    /// A filter by any operator and probe never skips the column while a value `read` sees
    /// meets it: the bound covers every version a reader may still see.
    fn assert_no_wrong_prune(
        columns: &Columns,
        key: u32,
        read: super::Read,
        probes: &[Value],
        step: &str,
    ) {
        use std::cmp::Ordering;

        use crate::graph::lpg::CompareOp;
        use crate::graph::traits::compare_for_range;

        let values = visible(columns, key, read);
        for probe in probes {
            for op in [
                CompareOp::Eq,
                CompareOp::Ne,
                CompareOp::Lt,
                CompareOp::Le,
                CompareOp::Gt,
                CompareOp::Ge,
            ] {
                let meets = values.iter().any(|value| {
                    compare_for_range(value, probe).is_some_and(|order| match op {
                        CompareOp::Eq => order == Ordering::Equal,
                        CompareOp::Ne => order != Ordering::Equal,
                        CompareOp::Lt => order == Ordering::Less,
                        CompareOp::Le => order != Ordering::Greater,
                        CompareOp::Gt => order == Ordering::Greater,
                        CompareOp::Ge => order != Ordering::Less,
                    })
                });
                if meets {
                    assert_eq!(
                        columns.might_match(key, op, probe),
                        Some(true),
                        "{step}: {read:?} sees {values:?}, one meets {op:?} {probe:?}, \
                         and the bound pruned the column"
                    );
                }
            }
        }
    }

    /// The live least and greatest value of key 0, and what the bound says they are.
    fn live_and_bound(columns: &Columns) -> (Option<(Value, Value)>, Option<(Value, Value)>) {
        use crate::graph::traits::compare_for_range;

        let mut live = visible(columns, 0, super::Read::At(u64::MAX >> 2));
        live.sort_by(|a, b| compare_for_range(a, b).expect("one kind"));
        let live = live.first().cloned().zip(live.last().cloned());
        let hot = columns.by_key[&0].hot().unwrap();
        (live, hot.bound_range())
    }

    /// The bound of a hot column owns no value (#712): after an overwrite, a removal, a rollback
    /// and a collapse of each extreme, with a reader of an older snapshot open, a filter never
    /// skips the column while a version some reader sees meets it; once the kept versions are
    /// collected, the bound is the live least and greatest value, so it holds no copy of a
    /// deleted or rolled-back one. Run for integers and for strings.
    #[test]
    fn the_bound_covers_every_visible_version_and_then_only_the_live_values() {
        /// The stamp of transaction `id`'s pending writes.
        fn pending(id: u64) -> u64 {
            super::super::PENDING | id
        }

        let families: [(&str, fn(i64) -> Value); 2] = [
            ("integers", Value::Int64),
            ("strings", |rank| Value::from(format!("v{rank:03}"))),
        ];
        for (family, make) in families {
            let mut columns = Columns::default();
            // Rows 0..8 hold 10, 20, ..., 80, written with no reader to keep anything for.
            for (row, rank) in (0..8).zip((10..=80).step_by(10)) {
                columns.write(0, row, Some(&make(rank)), None).unwrap();
            }
            let probes: Vec<Value> = (0..=20).map(|rank| make(rank * 5)).collect();
            let old = super::Read::At(3);
            let check = |columns: &Columns, now: u64, step: &str| {
                let step = format!("{family}, {step}");
                assert_no_wrong_prune(columns, 0, old, &probes, &step);
                assert_no_wrong_prune(columns, 0, super::Read::At(now), &probes, &step);
            };
            check(&columns, 3, "written");

            // The greatest value (80, row 7) is overwritten with 45 and committed at 4.
            columns
                .write(0, 7, Some(&make(45)), Some((pending(19), 3)))
                .unwrap();
            columns.stamp(0, 7, pending(19), 4).unwrap();
            check(&columns, 4, "the greatest overwritten");

            // The least value (10, row 0) is taken out and committed at 5.
            columns.write(0, 0, None, Some((pending(21), 4))).unwrap();
            columns.stamp(0, 0, pending(21), 5).unwrap();
            check(&columns, 5, "the least taken out");

            // A new greatest (99, row 3) is written and rolled back.
            columns
                .write(0, 3, Some(&make(99)), Some((pending(22), 5)))
                .unwrap();
            assert!(columns.undo(0, 3, pending(22)).unwrap(), "the rollback");
            check(&columns, 5, "a new greatest rolled back");

            // A new least (5, row 4) is committed at 6, then overwritten with 50 at 7.
            columns
                .write(0, 4, Some(&make(5)), Some((pending(23), 5)))
                .unwrap();
            columns.stamp(0, 4, pending(23), 6).unwrap();
            columns
                .write(0, 4, Some(&make(50)), Some((pending(24), 6)))
                .unwrap();
            columns.stamp(0, 4, pending(24), 7).unwrap();
            check(&columns, 7, "a new least, then overwritten");

            // The old reader ends; every kept version is collected.
            columns.collect(8);
            check(&columns, 8, "collected");
            let (live, bound) = live_and_bound(&columns);
            assert_eq!(bound, live, "{family}: the bound once nothing is kept");

            // The row holding the greatest (70, row 6) is deleted and collapsed.
            columns.clear_row(6).unwrap();
            columns.collect(9);
            check(&columns, 9, "the greatest's row collapsed");
            let (live, bound) = live_and_bound(&columns);
            assert_eq!(
                live,
                Some((make(20), make(60))),
                "{family}: the live values"
            );
            assert_eq!(bound, live, "{family}: the bound once the row is gone");
        }
    }

    /// A write to the row of the greatest value that leaves it at least the greatest, or to the
    /// row of the least that leaves it at least the least, keeps the bound (a counter or a
    /// timestamp that only grows): the value it replaced lies inside the new range, and the
    /// bound still owns none. A write that moves an extreme inward makes it stale. A row that
    /// is both the least and the greatest keeps it only with a value equal to both.
    #[test]
    fn a_witness_written_with_a_value_still_as_extreme_keeps_the_bound() {
        use crate::graph::lpg::CompareOp;

        fn pending(id: u64) -> u64 {
            super::super::PENDING | id
        }
        let families: [(&str, fn(i64) -> Value); 2] = [
            ("integers", Value::Int64),
            ("strings", |rank| Value::from(format!("v{rank:03}"))),
        ];
        for (family, make) in families {
            let mut columns = Columns::default();
            for (row, rank) in (0..4).zip((10..=40).step_by(10)) {
                columns.write(0, row, Some(&make(rank)), None).unwrap();
            }
            let probes: Vec<Value> = (0..=20).map(|rank| make(rank * 5)).collect();
            let bound =
                |columns: &Columns, key: u32| columns.by_key[&key].hot().unwrap().bound_range();

            // The greatest (40, row 3) grows to 45: the reader at 3 still sees 40, inside.
            columns
                .write(0, 3, Some(&make(45)), Some((pending(31), 3)))
                .unwrap();
            columns.stamp(0, 3, pending(31), 4).unwrap();
            assert_eq!(
                bound(&columns, 0),
                Some((make(10), make(45))),
                "{family}: the greatest grew"
            );
            assert_no_wrong_prune(&columns, 0, super::Read::At(3), &probes, family);
            assert_no_wrong_prune(&columns, 0, super::Read::At(4), &probes, family);

            // The least (10, row 0) falls to 5.
            columns
                .write(0, 0, Some(&make(5)), Some((pending(32), 4)))
                .unwrap();
            columns.stamp(0, 0, pending(32), 5).unwrap();
            assert_eq!(
                bound(&columns, 0),
                Some((make(5), make(45))),
                "{family}: the least fell"
            );

            // The greatest written again with the same value.
            columns
                .write(0, 3, Some(&make(45)), Some((pending(33), 5)))
                .unwrap();
            columns.stamp(0, 3, pending(33), 6).unwrap();
            assert_eq!(
                bound(&columns, 0),
                Some((make(5), make(45))),
                "{family}: the greatest written with itself"
            );

            // The greatest moves inward: that side is stale, so nothing a reader sees is
            // pruned, while the live least side still prunes below 5.
            columns
                .write(0, 3, Some(&make(44)), Some((pending(34), 6)))
                .unwrap();
            columns.stamp(0, 3, pending(34), 7).unwrap();
            assert_eq!(
                bound(&columns, 0),
                None,
                "{family}: the greatest moved inward"
            );
            assert_no_wrong_prune(&columns, 0, super::Read::At(6), &probes, family);
            assert_no_wrong_prune(&columns, 0, super::Read::At(7), &probes, family);
            assert_eq!(
                columns.might_match(0, CompareOp::Lt, &make(5)),
                Some(false),
                "{family}: the live least side prunes"
            );
            assert_eq!(
                columns.might_match(0, CompareOp::Gt, &make(100)),
                Some(true),
                "{family}: the stale greatest side bounds nothing"
            );
            columns.collect(8);
            assert_eq!(
                bound(&columns, 0),
                Some((make(5), make(44))),
                "{family}: the stale side rebuilt"
            );

            // A column of one row: the row is both sides, so only an equal value keeps the
            // bound, and a greater or a smaller one makes it stale. A reader at the epoch
            // before each write sees the value the write replaced, which is never pruned.
            columns.write(1, 0, Some(&make(10)), None).unwrap();
            let steps = [
                ("an equal", 10, true),
                ("a greater", 11, false),
                ("a smaller", 9, false),
            ];
            for ((step, rank, keeps), epoch) in steps.into_iter().zip(8..) {
                columns.collect(epoch);
                assert!(
                    bound(&columns, 1).is_some(),
                    "{family}: one row, before {step} value"
                );
                columns
                    .write(1, 0, Some(&make(rank)), Some((pending(40 + epoch), epoch)))
                    .unwrap();
                columns.stamp(1, 0, pending(40 + epoch), epoch + 1).unwrap();
                assert_eq!(
                    bound(&columns, 1).is_some(),
                    keeps,
                    "{family}: one row written with {step} value"
                );
                assert_no_wrong_prune(&columns, 1, super::Read::At(epoch), &probes, family);
                assert_no_wrong_prune(&columns, 1, super::Read::At(epoch + 1), &probes, family);
            }
        }
    }
}
