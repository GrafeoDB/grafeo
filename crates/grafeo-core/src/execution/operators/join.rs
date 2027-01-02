//! Join operators for combining data from two sources.
//!
//! This module provides:
//! - `HashJoinOperator`: Efficient hash-based join for equality conditions
//! - `NestedLoopJoinOperator`: General-purpose join for any condition

use std::cmp::Ordering;
use std::collections::VecDeque;

use grafeo_common::utils::hash::FxHashMap as HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arcstr::ArcStr;
use grafeo_common::types::rdf::Term;
use grafeo_common::types::{
    Decimal, HashableValue, LogicalType, TemporalComparison, Value, counts_by_replica,
};

use super::value_utils::{EqualAcrossKinds, ValueKinds, holds_vector};
use super::{IdKind, Operator, OperatorError, OperatorResult};
use crate::execution::chunk::{
    ColumnTypes, DEFAULT_CHUNK_SIZE, DataChunkBuilder, copied_column_types,
};
use crate::execution::{DataChunk, ValueVector};

/// The type of join to perform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum JoinType {
    /// Inner join: only matching rows from both sides.
    Inner,
    /// Left outer join: all rows from left, matching from right (nulls if no match).
    Left,
    /// Right outer join: all rows from right, matching from left (nulls if no match).
    Right,
    /// Full outer join: all rows from both sides.
    Full,
    /// Cross join: cartesian product of both sides.
    Cross,
    /// Semi join: rows from left that have a match in right.
    Semi,
    /// Anti join: rows from left that have no match in right.
    Anti,
    /// Mark join: every row from left once, with a boolean column after its
    /// own that says whether it has a match in right. An `EXISTS` inside an
    /// `OR` reads the column.
    Mark,
}

/// A hash key that can be hashed and compared for join operations.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HashKey {
    /// Null key.
    Null,
    /// Boolean key.
    Bool(bool),
    /// Integer key.
    Int64(i64),
    /// String key (cheap clone via ArcStr refcount).
    String(ArcStr),
    /// Byte content key.
    Bytes(Vec<u8>),
    /// Composite key for multi-column joins.
    Composite(Vec<HashKey>),
    /// Decimal key, by value: `1.50` and `1.5` are one key.
    Decimal(Decimal),
    /// RDF term key, by term identity (SPARQL `sameTerm`).
    Term(Arc<Term>),
    /// A node, by id: from a node column or a node reference alike, and
    /// never meeting the edge with the same id.
    Node(u64),
    /// An edge, by id, as [`Node`](Self::Node) is a node.
    Edge(u64),
    /// A number with the kind of its value, for a key that keeps kinds apart
    /// ([`HashKey::for_row`]).
    OfKind(KeyKind, i64),
}

/// The kinds of value [`HashKey::for_row`] writes into a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum KeyKind {
    /// A float, by its bits.
    Float64,
    /// A local datetime.
    Timestamp,
    /// A date.
    Date,
    /// A time, with its offset if it has one.
    Time,
    /// A duration, by its parts.
    Duration,
    /// A datetime with its offset.
    ZonedDatetime,
    /// A list.
    List,
    /// A map.
    Map,
    /// A vector.
    Vector,
    /// A path.
    Path,
    /// A counter that only grows.
    GCounter,
    /// A counter that grows and shrinks.
    OnCounter,
    /// A decimal, with its scale.
    Decimal,
    /// A point.
    Point,
}

impl Ord for HashKey {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (HashKey::Null, HashKey::Null) => Ordering::Equal,
            (HashKey::Null, _) => Ordering::Less,
            (_, HashKey::Null) => Ordering::Greater,
            (HashKey::Bool(a), HashKey::Bool(b)) => a.cmp(b),
            (HashKey::Bool(_), _) => Ordering::Less,
            (_, HashKey::Bool(_)) => Ordering::Greater,
            (HashKey::Int64(a), HashKey::Int64(b)) => a.cmp(b),
            (HashKey::Int64(_), _) => Ordering::Less,
            (_, HashKey::Int64(_)) => Ordering::Greater,
            (HashKey::String(a), HashKey::String(b)) => a.cmp(b),
            (HashKey::String(_), _) => Ordering::Less,
            (_, HashKey::String(_)) => Ordering::Greater,
            (HashKey::Bytes(a), HashKey::Bytes(b)) => a.cmp(b),
            (HashKey::Bytes(_), _) => Ordering::Less,
            (_, HashKey::Bytes(_)) => Ordering::Greater,
            (HashKey::Composite(a), HashKey::Composite(b)) => a.cmp(b),
            (HashKey::Composite(_), _) => Ordering::Less,
            (_, HashKey::Composite(_)) => Ordering::Greater,
            (HashKey::Decimal(a), HashKey::Decimal(b)) => a.cmp(b),
            (HashKey::Decimal(_), _) => Ordering::Less,
            (_, HashKey::Decimal(_)) => Ordering::Greater,
            (HashKey::Node(a), HashKey::Node(b)) | (HashKey::Edge(a), HashKey::Edge(b)) => a.cmp(b),
            (HashKey::Node(_), _) => Ordering::Less,
            (_, HashKey::Node(_)) => Ordering::Greater,
            (HashKey::Edge(_), _) => Ordering::Less,
            (_, HashKey::Edge(_)) => Ordering::Greater,
            (HashKey::OfKind(kind, a), HashKey::OfKind(other, b)) => (kind, a).cmp(&(other, b)),
            (HashKey::OfKind(..), _) => Ordering::Less,
            (_, HashKey::OfKind(..)) => Ordering::Greater,
            // Equal only for the same term, as `Eq`
            (HashKey::Term(a), HashKey::Term(b)) => grafeo_common::types::sparql_order(a, b),
        }
    }
}

impl PartialOrd for HashKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl HashKey {
    /// Creates a hash key from a Value.
    pub fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => HashKey::Null,
            Value::Bool(b) => HashKey::Bool(*b),
            Value::Int64(i) => HashKey::Int64(*i),
            Value::Float64(f) => {
                // Convert float to bits for consistent hashing
                // reason: intentional bit-level reinterpretation for hashing
                #[allow(clippy::cast_possible_wrap)]
                HashKey::Int64(f.to_bits() as i64)
            }
            Value::String(s) => HashKey::String(s.clone()),
            Value::Bytes(b) => HashKey::Bytes(b.to_vec()),
            Value::Timestamp(t) => HashKey::Int64(t.as_micros()),
            // reason: date days and time nanos fit i64
            #[allow(clippy::cast_possible_wrap)]
            Value::Date(d) => HashKey::Int64(d.as_days() as i64),
            // reason: date days and time nanos are small, fit i64
            #[allow(clippy::cast_possible_wrap)]
            Value::Time(t) => HashKey::Int64(t.as_nanos() as i64),
            Value::Duration(d) => HashKey::Composite(vec![
                HashKey::Int64(d.months()),
                HashKey::Int64(d.days()),
                HashKey::Int64(d.nanos()),
            ]),
            Value::ZonedDatetime(zdt) => HashKey::Int64(zdt.as_timestamp().as_micros()),
            Value::List(items) => {
                HashKey::Composite(items.iter().map(HashKey::from_value).collect())
            }
            Value::Map(map) => {
                // BTreeMap::iter() visits entries in ascending key order, so no sort needed.
                let keys: Vec<_> = map
                    .iter()
                    .map(|(k, v)| {
                        HashKey::Composite(vec![
                            HashKey::String(ArcStr::from(k.as_str())),
                            HashKey::from_value(v),
                        ])
                    })
                    .collect();
                HashKey::Composite(keys)
            }
            Value::Vector(v) => {
                // Hash vectors by converting each f32 to its bit representation
                HashKey::Composite(
                    v.iter()
                        .map(|f| HashKey::Int64(f.to_bits() as i64))
                        .collect(),
                )
            }
            Value::Path { nodes, edges } => {
                let mut parts: Vec<_> = nodes.iter().map(HashKey::from_value).collect();
                parts.extend(edges.iter().map(HashKey::from_value));
                HashKey::Composite(parts)
            }
            // CRDT counters are opaque keys; hash by total logical value.
            Value::GCounter(counts) => {
                // reason: CRDT counter values are practically small, wrap is acceptable for hashing
                #[allow(clippy::cast_possible_wrap)]
                HashKey::Int64(counts.values().copied().map(|v| v as i64).sum())
            }
            Value::OnCounter { pos, neg } => {
                // reason: CRDT counter values are practically small, wrap is acceptable for hashing
                #[allow(clippy::cast_possible_wrap)]
                // reason: GCounter values are small, sum fits i64
                let p: i64 = pos.values().copied().map(|v| v as i64).sum();
                // reason: GCounter values are small, sum fits i64
                #[allow(clippy::cast_possible_wrap)]
                let n: i64 = neg.values().copied().map(|v| v as i64).sum();
                HashKey::Int64(p - n)
            }
            Value::Decimal(decimal) => HashKey::Decimal(*decimal),
            // Term identity: two terms join only when they are the same term.
            Value::RdfTerm(term) => HashKey::Term(Arc::clone(term)),
            // Kind, then id, as a node or edge column keys: node n and edge n
            // never meet.
            Value::NodeRef(id) => HashKey::Node(id.as_u64()),
            Value::EdgeRef(id) => HashKey::Edge(id.as_u64()),
            // By system and coordinate bits: a point's zeros are normalized,
            // so equal points have equal bits.
            Value::Point(point) => HashKey::Composite(vec![
                HashKey::Int64(i64::from(point.srid())),
                HashKey::Int64(point.x().to_bits().cast_signed()),
                HashKey::Int64(point.y().to_bits().cast_signed()),
                HashKey::Int64(point.z().unwrap_or(0.0).to_bits().cast_signed()),
            ]),
            _ => HashKey::Null,
        }
    }

    /// The key of a value that stands for the row it is in, for a subquery that
    /// runs once per key: two values share one only when no expression can
    /// tell them apart. So a null has a key, the kind is part of it (`1`,
    /// `1.0` and a date), and so are the offset of a time or a datetime, the
    /// scale of a decimal and the sign of a zero, at any depth.
    #[must_use]
    pub fn for_row(value: &Value) -> Self {
        let bits = |number: f64| HashKey::Int64(number.to_bits().cast_signed());
        let of = |kind: KeyKind, parts: &mut dyn Iterator<Item = HashKey>| {
            HashKey::Composite(
                std::iter::once(HashKey::OfKind(kind, 0))
                    .chain(parts)
                    .collect(),
            )
        };
        let counts = |counts: &std::collections::HashMap<String, u64>| {
            HashKey::Composite(
                counts_by_replica(counts)
                    .into_iter()
                    .flat_map(|(replica, &count)| {
                        [
                            HashKey::String(ArcStr::from(replica.as_str())),
                            HashKey::Int64(count.cast_signed()),
                        ]
                    })
                    .collect(),
            )
        };
        let list = |items: &[Value]| HashKey::Composite(items.iter().map(Self::for_row).collect());
        match value {
            // Each has a kind of key of its own.
            Value::Null
            | Value::Bool(_)
            | Value::Int64(_)
            | Value::String(_)
            | Value::Bytes(_)
            | Value::RdfTerm(_)
            | Value::NodeRef(_)
            | Value::EdgeRef(_) => Self::from_value(value),
            Value::Float64(number) => {
                HashKey::OfKind(KeyKind::Float64, number.to_bits().cast_signed())
            }
            Value::Timestamp(at) => HashKey::OfKind(KeyKind::Timestamp, at.as_micros()),
            Value::Date(date) => HashKey::OfKind(KeyKind::Date, i64::from(date.as_days())),
            Value::Time(time) => of(
                KeyKind::Time,
                &mut [
                    HashKey::Int64(time.as_nanos().cast_signed()),
                    time.offset_seconds()
                        .map_or(HashKey::Null, |offset| HashKey::Int64(i64::from(offset))),
                ]
                .into_iter(),
            ),
            Value::ZonedDatetime(at) => of(
                KeyKind::ZonedDatetime,
                &mut [
                    HashKey::Int64(at.as_timestamp().as_micros()),
                    HashKey::Int64(i64::from(at.offset_seconds())),
                ]
                .into_iter(),
            ),
            Value::Duration(duration) => of(
                KeyKind::Duration,
                &mut [duration.months(), duration.days(), duration.nanos()]
                    .into_iter()
                    .map(HashKey::Int64),
            ),
            Value::Decimal(decimal) => HashKey::Composite(vec![
                HashKey::OfKind(KeyKind::Decimal, i64::from(decimal.scale())),
                HashKey::Decimal(*decimal),
            ]),
            Value::List(items) => of(KeyKind::List, &mut items.iter().map(Self::for_row)),
            Value::Map(map) => of(
                KeyKind::Map,
                &mut map.iter().flat_map(|(name, value)| {
                    [
                        HashKey::String(ArcStr::from(name.as_str())),
                        Self::for_row(value),
                    ]
                }),
            ),
            Value::Vector(items) => of(
                KeyKind::Vector,
                &mut items
                    .iter()
                    .map(|item| HashKey::Int64(i64::from(item.to_bits()))),
            ),
            Value::Path { nodes, edges } => {
                of(KeyKind::Path, &mut [list(nodes), list(edges)].into_iter())
            }
            Value::GCounter(total) => of(KeyKind::GCounter, &mut std::iter::once(counts(total))),
            Value::OnCounter { pos, neg } => of(
                KeyKind::OnCounter,
                &mut [counts(pos), counts(neg)].into_iter(),
            ),
            Value::Point(point) => of(
                KeyKind::Point,
                &mut [
                    HashKey::Int64(i64::from(point.srid())),
                    bits(point.x()),
                    bits(point.y()),
                    point.z().map_or(HashKey::Null, bits),
                ]
                .into_iter(),
            ),
            // Its text tells values apart too, and never makes one a null.
            other => {
                debug_assert!(false, "a value of a new kind needs a key: {other:?}");
                HashKey::String(ArcStr::from(format!("{other:?}").as_str()))
            }
        }
    }

    /// Creates a hash key from a column value at a given row.
    pub fn from_column(column: &ValueVector, row: usize) -> Option<Self> {
        Self::of_column(column, row, Self::from_value)
    }

    /// The key of `row` in `column`, a value by `key`.
    fn of_column(column: &ValueVector, row: usize, key: impl Fn(&Value) -> Self) -> Option<Self> {
        // A node or edge column keys by kind, as a reference does.
        match column.data_type() {
            LogicalType::Node if !column.is_null(row) => {
                column.get_node_id(row).map(|id| HashKey::Node(id.as_u64()))
            }
            LogicalType::Edge if !column.is_null(row) => {
                column.get_edge_id(row).map(|id| HashKey::Edge(id.as_u64()))
            }
            _ => column.get_value(row).map(|v| key(&v)),
        }
    }

    /// The key of `row` of `chunk` by its `columns`, each value by `key`.
    fn of_columns(
        chunk: &DataChunk,
        row: usize,
        columns: &[usize],
        key: impl Fn(&Value) -> Self,
    ) -> Result<Self, OperatorError> {
        let values = |column: usize| {
            chunk
                .column(column)
                .ok_or_else(|| OperatorError::ColumnNotFound(format!("column {column}")))
        };
        if let &[column] = columns {
            return Ok(Self::of_column(values(column)?, row, key).unwrap_or(HashKey::Null));
        }
        // A `collect` into a `Result` leaves room for four keys.
        let mut keys = Vec::with_capacity(columns.len());
        for &column in columns {
            keys.push(Self::of_column(values(column)?, row, &key).unwrap_or(HashKey::Null));
        }
        Ok(HashKey::Composite(keys))
    }

    /// The key of `row` of `chunk` by the `columns` that stand for it (see
    /// [`for_row`](Self::for_row)).
    pub(super) fn of_row(
        chunk: &DataChunk,
        row: usize,
        columns: &[usize],
    ) -> Result<Self, OperatorError> {
        Self::of_columns(chunk, row, columns, Self::for_row)
    }

    /// The key of `value` for a join on `=` (see
    /// [`HashJoinOperator::with_value_equality_keys`]), or `None` for a value
    /// that is or holds a null at any depth, which `=` finds equal to nothing
    /// (it is Unknown at best). Values that `=` finds equal have equal keys,
    /// except a list of numbers and the vector it equals: a caller that meets
    /// a vector takes both keys
    /// [`beside_vectors_in`](Self::for_equality_beside_vectors_in). Values it
    /// tells apart may share a key.
    #[must_use]
    pub fn for_equality(value: &Value) -> Option<Self> {
        Self::for_equality_in(value, TemporalComparison::default())
    }

    /// [`for_equality`](Self::for_equality), with a zoned and a local
    /// datetime or time keyed as `comparison` makes `=` compare them: by
    /// their instant with the local one at the comparison's offset, or apart.
    #[must_use]
    pub fn for_equality_in(value: &Value, comparison: TemporalComparison) -> Option<Self> {
        Self::equality_key(value, comparison)
    }

    /// [`for_equality_in`](Self::for_equality_in) where either value is or
    /// holds a vector: a list of numbers has the key of the vector it equals.
    /// Lists whose numbers are the same in 32 bits share it (timestamps a
    /// minute apart do), so lists keep their own key where no vector is met.
    #[must_use]
    pub fn for_equality_beside_vectors_in(
        value: &Value,
        comparison: TemporalComparison,
    ) -> Option<Self> {
        Self::for_equality_in(
            value.lists_as_vectors().as_ref().unwrap_or(value),
            comparison,
        )
    }

    /// The key of a value, by the rules of `=` (`value_utils::equals`); `None`
    /// for one that is or holds a null.
    fn equality_key(value: &Value, comparison: TemporalComparison) -> Option<Self> {
        let key = |value: &Value| Self::equality_key(value, comparison);
        Some(match value {
            Value::Null => return None,
            Value::Bool(b) => HashKey::Bool(*b),
            // An integer equals only a float of exactly its value, which is
            // this `f64`.
            Value::Int64(i) => Self::number_key(*i as f64),
            Value::Float64(f) => Self::number_key(*f),
            // A node or an edge equals only itself, never the integer its id is.
            Value::NodeRef(id) => HashKey::Node(id.as_u64()),
            Value::EdgeRef(id) => HashKey::Edge(id.as_u64()),
            // A decimal equals the integer and the float of its value.
            Value::Decimal(d) => Self::number_key(d.to_f64()),
            // A string equals only itself, never the number it spells.
            Value::String(s) => HashKey::String(s.clone()),
            Value::List(items) => HashKey::Composite(items.iter().map(key).collect::<Option<_>>()?),
            Value::Map(map) => HashKey::Composite(
                map.iter()
                    .map(|(name, value)| {
                        Some(HashKey::Composite(vec![
                            HashKey::String(ArcStr::from(name.as_str())),
                            key(value)?,
                        ]))
                    })
                    .collect::<Option<_>>()?,
            ),
            Value::Path { nodes, edges } => HashKey::Composite(vec![
                HashKey::Composite(nodes.iter().map(key).collect::<Option<_>>()?),
                HashKey::Composite(edges.iter().map(key).collect::<Option<_>>()?),
            ]),
            Value::Timestamp(_) | Value::ZonedDatetime(_) | Value::Time(_) => {
                Self::temporal_key(value, comparison)
            }
            // The elements compare as `f32`: zero equals negative zero.
            Value::Vector(items) => HashKey::Composite(
                items
                    .iter()
                    .map(|&item| {
                        let item = if item == 0.0 { 0.0_f32 } else { item };
                        HashKey::Int64(i64::from(item.to_bits()))
                    })
                    .collect(),
            ),
            // Temporal values, bytes and counters: `=` is their own equality,
            // which their hash agrees with (a time compares by its UTC
            // instant, a zoned datetime too).
            other => {
                let mut hasher = std::hash::DefaultHasher::new();
                HashableValue(other.clone()).hash(&mut hasher);
                HashKey::Int64(hasher.finish().cast_signed())
            }
        })
    }

    /// The key of a datetime or a time by the rules of `=` under
    /// `comparison`: the UTC instant (of a datetime) or time of day (of a
    /// time), a local value read at the comparison's offset, so that a zoned
    /// and a local value `=` finds equal share it; with the types kept apart
    /// (Cypher), a zoned and a local value never do.
    fn temporal_key(value: &Value, comparison: TemporalComparison) -> Self {
        const NANOS_PER_DAY: i64 = 86_400_000_000_000;
        let keyed =
            |kind: i64, at: i64| HashKey::Composite(vec![HashKey::Int64(kind), HashKey::Int64(at)]);
        let (local_offset, apart) = match comparison {
            TemporalComparison::LocalAt(offset) => (i64::from(offset), false),
            TemporalComparison::TypesApart => (0, true),
        };
        match value {
            Value::ZonedDatetime(zoned) => keyed(0, zoned.as_timestamp().as_micros()),
            Value::Timestamp(local) => keyed(
                i64::from(apart),
                local.as_micros() - local_offset * 1_000_000,
            ),
            Value::Time(time) => {
                #[allow(
                    clippy::cast_possible_wrap,
                    reason = "a time of day is below 86,400 s in nanoseconds, which fits i64"
                )]
                let nanos = time.as_nanos() as i64;
                let (kind, offset) = match time.offset_seconds() {
                    Some(offset) => (2, i64::from(offset)),
                    None => (if apart { 3 } else { 2 }, local_offset),
                };
                keyed(
                    kind,
                    (nanos - offset * 1_000_000_000).rem_euclid(NANOS_PER_DAY),
                )
            }
            other => HashKey::from_value(other),
        }
    }

    /// The key of a number: `=` compares numbers exactly (IEEE for floats),
    /// so equal numbers have the same `f64`, with `-0.0` equal to `0.0`. An
    /// integer above 2^53 shares the key of the integers that round to the
    /// same float, which the filter above the join tells apart. NaN equals
    /// nothing, so its key matters only for that filter.
    fn number_key(number: f64) -> Self {
        let number = if number == 0.0 { 0.0 } else { number };
        HashKey::Int64(number.to_bits().cast_signed())
    }
}

/// How the keys of a [`HashJoinOperator`] match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyMatch {
    /// The same value of the same kind ([`HashKey::from_value`]).
    Exact,
    /// The same row, as far as an expression can tell ([`HashKey::for_row`]).
    Row,
    /// As `=` compares values ([`HashKey::for_equality_in`]).
    ValueEquality {
        /// How a zoned and a local datetime or time compare, as the query's language reads them.
        comparison: TemporalComparison,
        /// Whether a key met a vector, on either side: lists of numbers then have the key of the
        /// vector they equal (see [`HashKey::for_equality_beside_vectors_in`]).
        beside_vectors: bool,
    },
}

impl KeyMatch {
    /// Sets whether keys by value equality are beside vectors; nothing for other keys.
    fn set_beside_vectors(&mut self, beside: bool) {
        if let Self::ValueEquality { beside_vectors, .. } = self {
            *beside_vectors = beside;
        }
    }
}

/// The kind of the value a key column holds in `row`; no kind for a null.
fn key_kind(chunk: &DataChunk, column: usize, row: usize) -> ValueKinds {
    chunk
        .column(column)
        .and_then(|column| column.kept_value(row))
        .map_or_else(ValueKinds::default, |value| ValueKinds::of(&value))
}

/// How a [`HashJoinOperator`] reads its probe side.
enum ProbeInput {
    /// Chunk by chunk, after the build side.
    Streamed,
    /// Whole, before the build side: its chunks once it is read.
    ReadFirst(Option<VecDeque<DataChunk>>),
}

/// Hash join operator.
///
/// Builds a hash table from the build side (right) and probes with the probe side (left).
/// Efficient for equality joins on one or more columns. A row keeps the column
/// types of the rows it joins: a node or edge stays one.
pub struct HashJoinOperator {
    /// Left (probe) side operator.
    probe_side: Box<dyn Operator>,
    /// Right (build) side operator.
    build_side: Box<dyn Operator>,
    /// Column indices on the probe side for join keys.
    probe_keys: Vec<usize>,
    /// Column indices on the build side for join keys.
    build_keys: Vec<usize>,
    /// Join type.
    join_type: JoinType,
    /// Output schema (combined from both sides). Used only for a side that has
    /// no rows: the build side of a left join that matched nothing, the probe
    /// side of the unmatched build rows of a right join.
    output_schema: Vec<LogicalType>,
    /// The column types of the probe chunks read so far.
    probe_types: ColumnTypes,
    /// The column types of the materialized build side.
    build_types: ColumnTypes,
    /// Hash table: key -> list of (chunk_index, row_index).
    hash_table: HashMap<HashKey, Vec<(usize, usize)>>,
    /// Materialized build side chunks.
    build_chunks: Vec<DataChunk>,
    /// Whether the build phase is complete.
    build_complete: bool,
    /// Current probe chunk being processed.
    current_probe_chunk: Option<DataChunk>,
    /// Current row in the probe chunk.
    current_probe_row: usize,
    /// Current position in the hash table matches for the current probe row.
    current_match_position: usize,
    /// Current matches for the current probe row.
    current_matches: Vec<(usize, usize)>,
    /// For left/full outer joins: track which probe rows had matches.
    probe_matched: Vec<bool>,
    /// For right/full outer joins: track which build rows were matched.
    build_matched: Vec<Vec<bool>>,
    /// A condition on each pair of rows the keys match, beyond the keys (the
    /// WHERE of an OPTIONAL MATCH that reads both sides): a pair that fails it
    /// is no match, and a left row without one keeps nulls.
    residual: Option<Box<dyn JoinCondition>>,
    /// Whether a pair of the current probe row passed the residual condition.
    current_probe_kept: bool,
    /// How keys match.
    keys: KeyMatch,
    /// Under a `=` that raises across kinds, the kinds each build key holds (see
    /// [`with_equal_across_kinds`](Self::with_equal_across_kinds)); else empty.
    build_kinds: Vec<ValueKinds>,
    /// Whether the probe side is read chunk by chunk or whole first.
    probe_input: ProbeInput,
    /// Whether we're in the emit unmatched phase (for outer joins).
    emitting_unmatched: bool,
    /// Current chunk index when emitting unmatched rows.
    unmatched_chunk_idx: usize,
    /// Current row index when emitting unmatched rows.
    unmatched_row_idx: usize,
    /// What it holds under the statement's memory, captured at construction
    /// (see [`capture`](crate::execution::memory::capture)); it counts nothing
    /// outside a budgeted statement. Its build side cannot spill: past the query memory limit or the
    /// memory limit it fails with `GRAFEO-S001`.
    memory: crate::execution::memory::OperatorMemory,
    /// The most rows of a chunk it hands on.
    chunk_rows: usize,
}

impl HashJoinOperator {
    /// Creates a new hash join operator.
    ///
    /// # Arguments
    /// * `probe_side` - Left side operator (will be probed).
    /// * `build_side` - Right side operator (will build hash table).
    /// * `probe_keys` - Column indices on probe side for join keys.
    /// * `build_keys` - Column indices on build side for join keys.
    /// * `join_type` - Type of join to perform.
    /// * `output_schema` - Schema of the output (probe columns + build columns).
    pub fn new(
        probe_side: Box<dyn Operator>,
        build_side: Box<dyn Operator>,
        probe_keys: Vec<usize>,
        build_keys: Vec<usize>,
        join_type: JoinType,
        output_schema: Vec<LogicalType>,
    ) -> Self {
        Self {
            probe_side,
            build_side,
            probe_keys,
            build_keys,
            join_type,
            output_schema,
            probe_types: ColumnTypes::default(),
            build_types: ColumnTypes::default(),
            hash_table: HashMap::default(),
            build_chunks: Vec::new(),
            build_complete: false,
            current_probe_chunk: None,
            current_probe_row: 0,
            current_match_position: 0,
            current_matches: Vec::new(),
            probe_matched: Vec::new(),
            build_matched: Vec::new(),
            residual: None,
            current_probe_kept: false,
            keys: KeyMatch::Exact,
            build_kinds: Vec::new(),
            probe_input: ProbeInput::Streamed,
            emitting_unmatched: false,
            unmatched_chunk_idx: 0,
            unmatched_row_idx: 0,
            memory: crate::execution::memory::capture(),
            chunk_rows: crate::execution::chunk::default_chunk_rows(),
        }
    }

    /// Adds a condition each pair of rows the keys match must also meet: a
    /// pair that fails it is no match (so in a left join, a probe row none of
    /// whose pairs pass it keeps nulls).
    #[must_use]
    pub fn with_residual(mut self, condition: Box<dyn JoinCondition>) -> Self {
        self.residual = Some(condition);
        self
    }

    /// Matches the keys by value equality, as `=` compares them (see
    /// [`HashKey::for_equality`]): `5` meets `5.0` and `'5'`. Keys `=` tells
    /// apart may meet too (`5` meets `'5.0'`), so a filter above the join
    /// decides each pair. A row with NULL in a key column meets no row.
    ///
    /// For a probe side that does not write: an inner join without a build
    /// row to meet ends without reading it.
    #[must_use]
    pub fn with_value_equality_keys(self) -> Self {
        self.with_value_equality_keys_in(TemporalComparison::default())
    }

    /// [`with_value_equality_keys`](Self::with_value_equality_keys), with a
    /// zoned and a local datetime or time meeting as `comparison` reads them
    /// (the query's language and session time zone).
    #[must_use]
    pub fn with_value_equality_keys_in(mut self, comparison: TemporalComparison) -> Self {
        self.keys = KeyMatch::ValueEquality {
            comparison,
            beside_vectors: false,
        };
        self
    }

    /// Matches keys that stand for their row, as the two sides of a subquery that runs once per
    /// distinct key do (see [`HashKey::for_row`]): a null meets a null.
    #[must_use]
    pub fn with_row_keys(mut self) -> Self {
        self.keys = KeyMatch::Row;
        self
    }

    /// Sets what `=` gives two values of two kinds, for keys by value equality. Where it raises
    /// (SQL/PGQ), a probe row with a key of another kind than one the build side holds meets
    /// every build row: the filter above the join then compares the pairs in written order, and
    /// raises as it would without the join.
    #[must_use]
    pub fn with_equal_across_kinds(mut self, equal: EqualAcrossKinds) -> Self {
        self.build_kinds = match equal {
            EqualAcrossKinds::Raises => vec![ValueKinds::default(); self.build_keys.len()],
            EqualAcrossKinds::False => Vec::new(),
        };
        self
    }

    /// Reads the whole probe side before the build side, so that the build
    /// side sees what the probe side wrote: in `UNWIND ... CREATE (:N {k: i})
    /// WITH i OPTIONAL MATCH (t:N {k: 301 - i})` the first rows look for
    /// nodes that later rows create (the build side is read first otherwise).
    #[must_use]
    pub fn with_probe_first(mut self) -> Self {
        self.probe_input = ProbeInput::ReadFirst(None);
        self
    }

    /// Builds the hash table from the build side.
    fn build_hash_table(&mut self) -> Result<(), OperatorError> {
        while let Some(chunk) = self.build_side.next()? {
            crate::execution::deadline::check()?;
            let chunk_idx = self.build_chunks.len();

            // Initialize match tracking for outer joins
            if matches!(self.join_type, JoinType::Right | JoinType::Full) {
                self.build_matched.push(vec![false; chunk.row_count()]);
            }

            for (kinds, &column) in self.build_kinds.iter_mut().zip(&self.build_keys) {
                for row in chunk.selected_indices() {
                    *kinds = kinds.union(key_kind(&chunk, column, row));
                }
            }

            if self.meets_vector(&chunk, &self.build_keys) {
                self.file_again_beside_vectors()?;
            }
            self.file_rows(&chunk, chunk_idx)?;

            // The build chunk, its table entries and what their keys hold on
            // the heap, against the statement's memory: a chunk at a time, a
            // compare within the grant.
            let build_keys = &self.build_keys;
            self.memory.add_with(|| {
                crate::execution::memory::chunk_bytes(&chunk)
                    + chunk.row_count()
                        * (std::mem::size_of::<(usize, usize)>() + std::mem::size_of::<HashKey>())
                    + crate::execution::memory::HeapColumns::of(&chunk, Some(build_keys.as_slice()))
                        .rows_bytes(chunk.selected_indices())
            })?;
            self.build_types.add(&chunk);
            self.build_chunks.push(chunk);
        }

        self.build_complete = true;
        Ok(())
    }

    /// Files the rows of build chunk `chunk_idx` in the hash table by their keys.
    fn file_rows(&mut self, chunk: &DataChunk, chunk_idx: usize) -> Result<(), OperatorError> {
        for row in chunk.selected_indices() {
            let key = self.extract_key(chunk, row, &self.build_keys)?;

            // Skip null keys for inner/semi/anti joins
            if matches!(key, HashKey::Null)
                && self.keys != KeyMatch::Row
                && !matches!(
                    self.join_type,
                    JoinType::Left | JoinType::Right | JoinType::Full
                )
            {
                continue;
            }

            self.hash_table
                .entry(key)
                .or_default()
                .push((chunk_idx, row));
        }
        Ok(())
    }

    /// Whether a key of `chunk` is or holds the first vector that keys by value equality meet. Asked
    /// once for a chunk, not by [`extract_key`](Self::extract_key): an `Option` around its key makes
    /// the key move in parts, and joins on nodes took 10 to 40% longer.
    fn meets_vector(&self, chunk: &DataChunk, key_columns: &[usize]) -> bool {
        let beside_none = matches!(
            self.keys,
            KeyMatch::ValueEquality {
                beside_vectors: false,
                ..
            }
        );
        beside_none
            && key_columns
                .iter()
                .filter_map(|&column| chunk.column(column)?.as_value_slice())
                .any(|values| {
                    chunk
                        .selected_indices()
                        .any(|row| values.get(row).is_some_and(holds_vector))
                })
    }

    /// Files every build row read so far under its key beside vectors, once per join.
    fn file_again_beside_vectors(&mut self) -> Result<(), OperatorError> {
        self.keys.set_beside_vectors(true);
        self.hash_table.clear();
        let chunks = std::mem::take(&mut self.build_chunks);
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            crate::execution::deadline::check()?;
            self.file_rows(chunk, chunk_idx)?;
        }
        self.build_chunks = chunks;
        Ok(())
    }

    /// The column types of the rows joined from `probe_chunk`: its own, then
    /// the build side's (only its own for a semi- or anti-join), so the copied
    /// values keep their types (see [`ColumnTypes`]). The declared schema gives
    /// the build side's types while it has no rows.
    fn output_types(&self, probe_chunk: &DataChunk) -> Vec<LogicalType> {
        let mut types = probe_chunk.column_types();
        if matches!(self.join_type, JoinType::Semi | JoinType::Anti) {
            return copied_column_types(&types, &self.output_schema);
        }
        if self.join_type == JoinType::Mark {
            types.push(LogicalType::Bool);
            return copied_column_types(&types, &self.output_schema);
        }
        if self.build_chunks.is_empty() {
            types.extend(
                self.output_schema
                    .iter()
                    .skip(probe_chunk.column_count())
                    .cloned(),
            );
        } else {
            types.extend_from_slice(self.build_types.types());
        }
        copied_column_types(&types, &self.output_schema)
    }

    /// The column types of the unmatched build rows of a right or full join:
    /// the probe side's (declared while it had no rows), then the build side's.
    fn unmatched_build_types(&self, probe_col_count: usize) -> Vec<LogicalType> {
        let mut types = if self.probe_types.types().is_empty() {
            self.output_schema
                .iter()
                .take(probe_col_count)
                .cloned()
                .collect()
        } else {
            self.probe_types.types().to_vec()
        };
        types.extend_from_slice(self.build_types.types());
        copied_column_types(&types, &self.output_schema)
    }

    /// Extracts a hash key from a chunk row. With value-equality keys, a row
    /// with NULL in a key column has the key `Null`, which meets no row.
    fn extract_key(
        &self,
        chunk: &DataChunk,
        row: usize,
        key_columns: &[usize],
    ) -> Result<HashKey, OperatorError> {
        let (comparison, beside_vectors) = match self.keys {
            KeyMatch::Exact => {
                return HashKey::of_columns(chunk, row, key_columns, HashKey::from_value);
            }
            KeyMatch::Row => return HashKey::of_row(chunk, row, key_columns),
            KeyMatch::ValueEquality {
                comparison,
                beside_vectors,
            } => (comparison, beside_vectors),
        };
        let mut keys = Vec::with_capacity(key_columns.len());
        for &column in key_columns {
            let value = chunk
                .column(column)
                .ok_or_else(|| OperatorError::ColumnNotFound(format!("column {column}")))?
                .kept_value(row);
            match value.as_ref().and_then(|value| {
                if beside_vectors {
                    HashKey::for_equality_beside_vectors_in(value, comparison)
                } else {
                    HashKey::for_equality_in(value, comparison)
                }
            }) {
                Some(key) => keys.push(key),
                None => return Ok(HashKey::Null),
            }
        }
        Ok(if keys.len() == 1 {
            keys.swap_remove(0)
        } else {
            HashKey::Composite(keys)
        })
    }

    /// Whether `=` raises for a key of this probe row and one of the build side (see
    /// [`with_equal_across_kinds`](Self::with_equal_across_kinds)).
    fn meets_another_kind(&self, chunk: &DataChunk, row: usize) -> bool {
        self.build_kinds
            .iter()
            .zip(&self.probe_keys)
            .any(|(held, &column)| {
                let kind = key_kind(chunk, column, row);
                kind != ValueKinds::default() && !held.within(kind.comparable())
            })
    }

    /// Refuses a probe row that holds anything but a node or an edge where a
    /// key of the build side is one, so that a pattern joined on a variable
    /// of the row (an item of a list of nodes, edges and values) refuses what
    /// a pattern that starts from it refuses (see [`super::node_at`]). A null
    /// matches nothing, as any null key. Keys by value equality are no pattern's.
    fn check_probe_elements(&self, chunk: &DataChunk) -> Result<(), OperatorError> {
        if matches!(self.keys, KeyMatch::ValueEquality { .. }) {
            return Ok(());
        }
        for (&probe, &build) in self.probe_keys.iter().zip(&self.build_keys) {
            let needed = match self.build_types.types().get(build) {
                Some(LogicalType::Node) => IdKind::Node,
                Some(LogicalType::Edge) => IdKind::Edge,
                _ => continue,
            };
            let Some(column) = chunk.column(probe) else {
                continue;
            };
            if super::id_kind(column) == Some(needed) {
                continue;
            }
            for row in chunk.selected_indices() {
                match needed {
                    IdKind::Node => super::node_at(column, row).map(drop)?,
                    IdKind::Edge => super::edge_at(column, row).map(drop)?,
                }
            }
        }
        Ok(())
    }

    /// Produces an output row from a probe row and build row.
    fn produce_output_row(
        &self,
        builder: &mut DataChunkBuilder,
        probe_chunk: &DataChunk,
        probe_row: usize,
        build_chunk: Option<&DataChunk>,
        build_row: Option<usize>,
    ) -> Result<(), OperatorError> {
        let probe_col_count = probe_chunk.column_count();

        // Copy probe side columns
        for col_idx in 0..probe_col_count {
            let src_col = probe_chunk
                .column(col_idx)
                .ok_or_else(|| OperatorError::ColumnNotFound(format!("probe column {col_idx}")))?;
            let dst_col = builder
                .column_mut(col_idx)
                .ok_or_else(|| OperatorError::ColumnNotFound(format!("output column {col_idx}")))?;

            src_col.copy_row_to(probe_row, dst_col);
        }

        // Copy build side columns
        match (build_chunk, build_row) {
            (Some(chunk), Some(row)) => {
                for col_idx in 0..chunk.column_count() {
                    let src_col = chunk.column(col_idx).ok_or_else(|| {
                        OperatorError::ColumnNotFound(format!("build column {col_idx}"))
                    })?;
                    let dst_col =
                        builder
                            .column_mut(probe_col_count + col_idx)
                            .ok_or_else(|| {
                                OperatorError::ColumnNotFound(format!(
                                    "output column {}",
                                    probe_col_count + col_idx
                                ))
                            })?;

                    src_col.copy_row_to(row, dst_col);
                }
            }
            _ => {
                // Emit nulls for build side (left outer join case), in every
                // build column: the declared ones while the build side is empty
                let build_col_count = self.build_chunks.first().map_or_else(
                    || self.output_schema.len().saturating_sub(probe_col_count),
                    DataChunk::column_count,
                );
                for col_idx in 0..build_col_count {
                    let dst_col =
                        builder
                            .column_mut(probe_col_count + col_idx)
                            .ok_or_else(|| {
                                OperatorError::ColumnNotFound(format!(
                                    "output column {}",
                                    probe_col_count + col_idx
                                ))
                            })?;
                    dst_col.push_value(Value::Null);
                }
            }
        }

        builder.advance_row();
        Ok(())
    }

    /// Gets the next probe chunk, from the buffer when the probe side was read
    /// first.
    fn get_next_probe_chunk(&mut self) -> Result<bool, OperatorError> {
        // A probe that matches nothing reads chunk after chunk here.
        crate::execution::deadline::check()?;
        let chunk = match &mut self.probe_input {
            ProbeInput::ReadFirst(Some(chunks)) => chunks.pop_front(),
            ProbeInput::ReadFirst(None) | ProbeInput::Streamed => self.probe_side.next()?,
        };
        if let Some(ref c) = chunk {
            self.check_probe_elements(c)?;
            if self.meets_vector(c, &self.probe_keys) {
                self.file_again_beside_vectors()?;
            }
            // Initialize match tracking for outer joins
            if matches!(self.join_type, JoinType::Left | JoinType::Full) {
                self.probe_matched = vec![false; c.row_count()];
            }
            self.probe_types.add(c);
        }
        let has_chunk = chunk.is_some();
        self.current_probe_chunk = chunk;
        self.current_probe_row = 0;
        Ok(has_chunk)
    }

    /// Emits unmatched build rows for right/full outer joins.
    fn emit_unmatched_build(&mut self) -> OperatorResult {
        if self.build_matched.is_empty() {
            return Ok(None);
        }

        // Determine probe column count from schema or first probe chunk
        let probe_col_count = if !self.build_chunks.is_empty() {
            self.output_schema.len() - self.build_chunks[0].column_count()
        } else {
            0
        };
        let mut builder = DataChunkBuilder::with_capacity(
            &self.unmatched_build_types(probe_col_count),
            self.chunk_rows,
        );

        while self.unmatched_chunk_idx < self.build_chunks.len() {
            let chunk = &self.build_chunks[self.unmatched_chunk_idx];
            let matched = &self.build_matched[self.unmatched_chunk_idx];

            while self.unmatched_row_idx < matched.len() {
                if !matched[self.unmatched_row_idx] {
                    // This row was not matched - emit with nulls on probe side

                    // Emit nulls for probe side
                    for col_idx in 0..probe_col_count {
                        if let Some(dst_col) = builder.column_mut(col_idx) {
                            dst_col.push_value(Value::Null);
                        }
                    }

                    // Copy build side values
                    for col_idx in 0..chunk.column_count() {
                        if let (Some(src_col), Some(dst_col)) = (
                            chunk.column(col_idx),
                            builder.column_mut(probe_col_count + col_idx),
                        ) {
                            src_col.copy_row_to(self.unmatched_row_idx, dst_col);
                        }
                    }

                    builder.advance_row();

                    if builder.is_full() {
                        self.unmatched_row_idx += 1;
                        return Ok(Some(builder.finish()));
                    }
                }

                self.unmatched_row_idx += 1;
            }

            self.unmatched_chunk_idx += 1;
            self.unmatched_row_idx = 0;
        }

        if builder.row_count() > 0 {
            Ok(Some(builder.finish()))
        } else {
            Ok(None)
        }
    }
}

impl Operator for HashJoinOperator {
    fn next(&mut self) -> OperatorResult {
        if let ProbeInput::ReadFirst(read @ None) = &mut self.probe_input {
            let mut chunks = VecDeque::new();
            while let Some(chunk) = self.probe_side.next()? {
                crate::execution::deadline::check()?;
                // The probe side read first, against the statement's memory as
                // the build side is.
                self.memory
                    .add_with(|| crate::execution::memory::chunk_bytes(&chunk))?;
                chunks.push_back(chunk);
            }
            *read = Some(chunks);
        }

        // Phase 1: Build hash table
        if !self.build_complete {
            self.build_hash_table()?;
        }
        if matches!(self.keys, KeyMatch::ValueEquality { .. })
            && self.join_type == JoinType::Inner
            && self.hash_table.is_empty()
            && self
                .build_kinds
                .iter()
                .all(|held| *held == ValueKinds::default())
        {
            return Ok(None);
        }

        // Phase 3: Emit unmatched build rows (right/full outer join)
        if self.emitting_unmatched {
            return self.emit_unmatched_build();
        }

        // Phase 2: Probe. Each returned chunk holds rows of one probe chunk,
        // built in its column types.
        let mut chunk_builder: Option<DataChunkBuilder> = None;

        loop {
            // Get current probe chunk or fetch new one
            if self.current_probe_chunk.is_none() && !self.get_next_probe_chunk()? {
                // No more probe data
                if matches!(self.join_type, JoinType::Right | JoinType::Full) {
                    self.emitting_unmatched = true;
                    return self.emit_unmatched_build();
                }
                // A probe chunk's rows are returned when the chunk ends.
                return Ok(None);
            }

            // Invariant: current_probe_chunk is Some here - the guard at line 396 either
            // populates it via get_next_probe_chunk() or returns from the function
            let probe_chunk = self
                .current_probe_chunk
                .as_ref()
                .expect("probe chunk is Some: guard at line 396 ensures this");
            let builder = chunk_builder.get_or_insert_with(|| {
                DataChunkBuilder::with_capacity(&self.output_types(probe_chunk), self.chunk_rows)
            });
            let probe_rows: Vec<usize> = probe_chunk.selected_indices().collect();

            while self.current_probe_row < probe_rows.len() {
                let probe_row = probe_rows[self.current_probe_row];

                // If we don't have current matches, look them up
                if self.current_matches.is_empty() && self.current_match_position == 0 {
                    // A condition may read every build row for one probe row.
                    if self.residual.is_some() {
                        crate::execution::deadline::check()?;
                    }
                    let key = self.extract_key(probe_chunk, probe_row, &self.probe_keys)?;
                    let every_row: Vec<(usize, usize)>;
                    // A NULL value-equality key meets nothing, not even the
                    // NULL keys an outer join keeps on the build side.
                    let candidates = if self.meets_another_kind(probe_chunk, probe_row) {
                        every_row = self
                            .build_chunks
                            .iter()
                            .enumerate()
                            .flat_map(|(chunk, rows)| {
                                rows.selected_indices().map(move |row| (chunk, row))
                            })
                            .collect();
                        Some(&every_row)
                    } else if matches!(self.keys, KeyMatch::ValueEquality { .. })
                        && key == HashKey::Null
                    {
                        None
                    } else {
                        self.hash_table.get(&key)
                    };

                    // Handle semi/anti joins differently: a probe row has a match
                    // when a pair with the same key passes the residual condition.
                    let has_match = || -> Result<bool, OperatorError> {
                        let Some(candidates) = candidates else {
                            return Ok(false);
                        };
                        let Some(residual) = self.residual.as_ref() else {
                            return Ok(true);
                        };
                        for &(chunk_idx, row) in candidates {
                            if residual.evaluate(
                                probe_chunk,
                                probe_row,
                                &self.build_chunks[chunk_idx],
                                row,
                            )? {
                                return Ok(true);
                            }
                        }
                        Ok(false)
                    };
                    match self.join_type {
                        JoinType::Semi => {
                            if has_match()? {
                                // Emit probe row only
                                for col_idx in 0..probe_chunk.column_count() {
                                    if let (Some(src_col), Some(dst_col)) =
                                        (probe_chunk.column(col_idx), builder.column_mut(col_idx))
                                    {
                                        src_col.copy_row_to(probe_row, dst_col);
                                    }
                                }
                                builder.advance_row();
                            }
                            self.current_probe_row += 1;
                            continue;
                        }
                        JoinType::Anti => {
                            if !has_match()? {
                                // Emit probe row only
                                for col_idx in 0..probe_chunk.column_count() {
                                    if let (Some(src_col), Some(dst_col)) =
                                        (probe_chunk.column(col_idx), builder.column_mut(col_idx))
                                    {
                                        src_col.copy_row_to(probe_row, dst_col);
                                    }
                                }
                                builder.advance_row();
                            }
                            self.current_probe_row += 1;
                            continue;
                        }
                        JoinType::Mark => {
                            let matched = has_match()?;
                            let width = probe_chunk.column_count();
                            for col_idx in 0..width {
                                if let (Some(src_col), Some(dst_col)) =
                                    (probe_chunk.column(col_idx), builder.column_mut(col_idx))
                                {
                                    src_col.copy_row_to(probe_row, dst_col);
                                }
                            }
                            if let Some(mark) = builder.column_mut(width) {
                                mark.push_value(Value::Bool(matched));
                            }
                            builder.advance_row();
                            self.current_probe_row += 1;
                            if builder.is_full() {
                                return Ok(chunk_builder.take().map(DataChunkBuilder::finish));
                            }
                            continue;
                        }
                        _ => {
                            self.current_matches = candidates.cloned().unwrap_or_default();
                            self.current_probe_kept = false;
                        }
                    }
                }

                // Process matches
                if self.current_matches.is_empty() {
                    // No matches - for left/full outer join, emit with nulls
                    if matches!(self.join_type, JoinType::Left | JoinType::Full) {
                        self.produce_output_row(builder, probe_chunk, probe_row, None, None)?;
                    }
                    self.current_probe_row += 1;
                    self.current_match_position = 0;
                } else {
                    // Process each match
                    while self.current_match_position < self.current_matches.len() {
                        let (build_chunk_idx, build_row) =
                            self.current_matches[self.current_match_position];
                        let build_chunk = &self.build_chunks[build_chunk_idx];

                        if let Some(residual) = &self.residual
                            && !residual.evaluate(probe_chunk, probe_row, build_chunk, build_row)?
                        {
                            self.current_match_position += 1;
                            continue;
                        }
                        self.current_probe_kept = true;

                        // Mark as matched for outer joins
                        if matches!(self.join_type, JoinType::Left | JoinType::Full)
                            && probe_row < self.probe_matched.len()
                        {
                            self.probe_matched[probe_row] = true;
                        }
                        if matches!(self.join_type, JoinType::Right | JoinType::Full)
                            && build_chunk_idx < self.build_matched.len()
                            && build_row < self.build_matched[build_chunk_idx].len()
                        {
                            self.build_matched[build_chunk_idx][build_row] = true;
                        }

                        self.produce_output_row(
                            builder,
                            probe_chunk,
                            probe_row,
                            Some(build_chunk),
                            Some(build_row),
                        )?;

                        self.current_match_position += 1;

                        if builder.is_full() {
                            return Ok(chunk_builder.take().map(DataChunkBuilder::finish));
                        }
                    }

                    // Done with this probe row: without a pair that passed the
                    // residual condition, a left or full join keeps it with nulls.
                    if self.residual.is_some()
                        && !self.current_probe_kept
                        && matches!(self.join_type, JoinType::Left | JoinType::Full)
                    {
                        self.produce_output_row(builder, probe_chunk, probe_row, None, None)?;
                    }
                    self.current_probe_row += 1;
                    self.current_matches.clear();
                    self.current_match_position = 0;
                }

                if builder.is_full() {
                    return Ok(chunk_builder.take().map(DataChunkBuilder::finish));
                }
            }

            // Done with current probe chunk
            self.current_probe_chunk = None;
            self.current_probe_row = 0;

            if let Some(done) = chunk_builder.take()
                && done.row_count() > 0
            {
                return Ok(Some(done.finish()));
            }
        }
    }

    fn reset(&mut self) {
        self.probe_side.reset();
        self.build_side.reset();
        self.probe_types = ColumnTypes::default();
        self.build_types = ColumnTypes::default();
        self.hash_table.clear();
        self.keys.set_beside_vectors(false);
        self.build_chunks.clear();
        self.build_complete = false;
        if let ProbeInput::ReadFirst(read) = &mut self.probe_input {
            *read = None;
        }
        self.current_probe_chunk = None;
        self.current_probe_row = 0;
        self.current_match_position = 0;
        self.current_matches.clear();
        self.probe_matched.clear();
        self.build_matched.clear();
        self.current_probe_kept = false;
        self.emitting_unmatched = false;
        self.unmatched_chunk_idx = 0;
        self.unmatched_row_idx = 0;
        self.memory.clear();
    }

    fn name(&self) -> &'static str {
        "HashJoin"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Nested loop join operator.
///
/// Performs a cartesian product of both sides, filtering by the join condition.
/// Less efficient than hash join but supports any join condition. A row keeps
/// the column types of the rows it joins: a node or edge stays one.
pub struct NestedLoopJoinOperator {
    /// Left side operator.
    left: Box<dyn Operator>,
    /// Right side operator.
    right: Box<dyn Operator>,
    /// Join condition predicate (if any).
    condition: Option<Box<dyn JoinCondition>>,
    /// Join type.
    join_type: JoinType,
    /// Output schema. Only its right-side part is used: for the right side's
    /// columns of a left join when the right side has no rows.
    output_schema: Vec<LogicalType>,
    /// The column types of the materialized right side.
    right_types: ColumnTypes,
    /// Materialized right side chunks.
    right_chunks: Vec<DataChunk>,
    /// Whether the right side is materialized.
    right_materialized: bool,
    /// Whether the whole left side is read before the right side.
    left_first: bool,
    /// The left side's chunks, when it is read first.
    left_chunks: Option<VecDeque<DataChunk>>,
    /// Current left chunk.
    current_left_chunk: Option<DataChunk>,
    /// Current row in the left chunk.
    current_left_row: usize,
    /// Current chunk index in the right side.
    current_right_chunk: usize,
    /// Whether the current left row has been matched (for Left Join).
    current_left_matched: bool,
    /// Current row in the current right chunk.
    current_right_row: usize,
    /// What it holds under the statement's memory, captured at construction
    /// (see [`capture`](crate::execution::memory::capture)); it counts nothing
    /// outside a budgeted statement. Its materialized sides cannot spill: past the query memory limit or
    /// the memory limit it fails with `GRAFEO-S001`.
    memory: crate::execution::memory::OperatorMemory,
    /// The most rows of a chunk it hands on.
    chunk_rows: usize,
}

/// Trait for join conditions.
pub trait JoinCondition: Send + Sync {
    /// Evaluates the condition for a pair of rows: whether the pair joins.
    ///
    /// # Errors
    ///
    /// An error of the evaluation that fails the query (see
    /// [`Predicate::evaluate`](super::filter::Predicate::evaluate)).
    fn evaluate(
        &self,
        left_chunk: &DataChunk,
        left_row: usize,
        right_chunk: &DataChunk,
        right_row: usize,
    ) -> Result<bool, OperatorError>;
}

/// A condition given by a predicate over the joined row: the left row's
/// columns, then the right row's, numbered as the predicate's variable
/// columns number them.
pub struct JoinedRowCondition {
    predicate: Box<dyn super::filter::Predicate>,
    /// The joined row being checked, reused from pair to pair while the
    /// column types stay the same.
    scratch: parking_lot::Mutex<Option<DataChunk>>,
}

impl JoinedRowCondition {
    /// Creates the condition from a predicate over the joined row.
    pub fn new(predicate: Box<dyn super::filter::Predicate>) -> Self {
        Self {
            predicate,
            scratch: parking_lot::Mutex::new(None),
        }
    }
}

impl JoinCondition for JoinedRowCondition {
    fn evaluate(
        &self,
        left_chunk: &DataChunk,
        left_row: usize,
        right_chunk: &DataChunk,
        right_row: usize,
    ) -> Result<bool, OperatorError> {
        let sources: Vec<(&ValueVector, usize)> =
            [(left_chunk, left_row), (right_chunk, right_row)]
                .into_iter()
                .flat_map(|(chunk, row)| chunk.columns().iter().map(move |column| (column, row)))
                .collect();
        let mut scratch = self.scratch.lock();
        let fits = scratch.as_ref().is_some_and(|joined| {
            joined.column_count() == sources.len()
                && joined
                    .columns()
                    .iter()
                    .zip(&sources)
                    .all(|(column, (source, _))| column.data_type() == source.data_type())
        });
        if !fits {
            *scratch = Some(DataChunk::new(
                sources
                    .iter()
                    .map(|(source, _)| ValueVector::with_capacity(source.data_type().clone(), 1))
                    .collect(),
            ));
        }
        let joined = scratch.as_mut().expect("the joined row was just built");
        for (index, (source, row)) in sources.iter().enumerate() {
            let column = joined
                .column_mut(index)
                .expect("the joined row has a column per source column");
            column.clear();
            source.copy_row_to(*row, column);
        }
        joined.set_count(1);
        self.predicate.evaluate(joined, 0)
    }
}

/// A simple equality condition for nested loop joins.
pub struct EqualityCondition {
    /// Column index on the left side.
    left_column: usize,
    /// Column index on the right side.
    right_column: usize,
}

impl EqualityCondition {
    /// Creates a new equality condition.
    pub fn new(left_column: usize, right_column: usize) -> Self {
        Self {
            left_column,
            right_column,
        }
    }
}

impl JoinCondition for EqualityCondition {
    fn evaluate(
        &self,
        left_chunk: &DataChunk,
        left_row: usize,
        right_chunk: &DataChunk,
        right_row: usize,
    ) -> Result<bool, OperatorError> {
        let left_val = left_chunk
            .column(self.left_column)
            .and_then(|c| c.kept_value(left_row));
        let right_val = right_chunk
            .column(self.right_column)
            .and_then(|c| c.kept_value(right_row));

        Ok(match (left_val, right_val) {
            (Some(l), Some(r)) => l == r,
            _ => false,
        })
    }
}

/// A condition that holds when, for each pair of columns, the two values are
/// equal or one of them is null: compatible SPARQL solutions (SPARQL 1.1
/// sec 18.3), where a variable one side leaves unbound agrees with any
/// value. `then`, when given, must hold for the pair as well.
pub struct CompatibleCondition {
    /// The (left column, right column) pairs of the shared variables.
    pairs: Vec<(usize, usize)>,
    /// A further condition on the pair.
    then: Option<Box<dyn JoinCondition>>,
}

impl CompatibleCondition {
    /// Creates the condition over the column pairs, with a further one.
    pub fn new(pairs: Vec<(usize, usize)>, then: Option<Box<dyn JoinCondition>>) -> Self {
        Self { pairs, then }
    }
}

impl JoinCondition for CompatibleCondition {
    fn evaluate(
        &self,
        left_chunk: &DataChunk,
        left_row: usize,
        right_chunk: &DataChunk,
        right_row: usize,
    ) -> Result<bool, OperatorError> {
        let value = |chunk: &DataChunk, column: usize, row: usize| {
            chunk
                .column(column)
                .and_then(|c| c.get_value(row))
                .filter(|value| !value.is_null())
        };
        for &(left_column, right_column) in &self.pairs {
            if let (Some(l), Some(r)) = (
                value(left_chunk, left_column, left_row),
                value(right_chunk, right_column, right_row),
            ) && l != r
            {
                return Ok(false);
            }
        }
        match &self.then {
            Some(then) => then.evaluate(left_chunk, left_row, right_chunk, right_row),
            None => Ok(true),
        }
    }
}

/// A condition that holds when both rows bind one of the pairs of columns:
/// SPARQL's MINUS removes a solution only for one that shares a variable with
/// it (SPARQL 1.1 sec 18.5).
pub struct BothBindCondition {
    /// The (left column, right column) pairs of the shared variables.
    pairs: Vec<(usize, usize)>,
}

impl BothBindCondition {
    /// Creates the condition over the column pairs.
    #[must_use]
    pub fn new(pairs: Vec<(usize, usize)>) -> Self {
        Self { pairs }
    }
}

impl JoinCondition for BothBindCondition {
    fn evaluate(
        &self,
        left_chunk: &DataChunk,
        left_row: usize,
        right_chunk: &DataChunk,
        right_row: usize,
    ) -> Result<bool, OperatorError> {
        let binds = |chunk: &DataChunk, column: usize, row: usize| {
            chunk
                .column(column)
                .and_then(|c| c.get_value(row))
                .is_some_and(|value| !value.is_null())
        };
        Ok(self.pairs.iter().any(|&(left_column, right_column)| {
            binds(left_chunk, left_column, left_row) && binds(right_chunk, right_column, right_row)
        }))
    }
}

impl NestedLoopJoinOperator {
    /// Creates a new nested loop join operator.
    pub fn new(
        left: Box<dyn Operator>,
        right: Box<dyn Operator>,
        condition: Option<Box<dyn JoinCondition>>,
        join_type: JoinType,
        output_schema: Vec<LogicalType>,
    ) -> Self {
        Self {
            left,
            right,
            condition,
            join_type,
            output_schema,
            right_types: ColumnTypes::default(),
            right_chunks: Vec::new(),
            right_materialized: false,
            left_first: false,
            left_chunks: None,
            current_left_chunk: None,
            current_left_row: 0,
            current_right_chunk: 0,
            current_right_row: 0,
            current_left_matched: false,
            memory: crate::execution::memory::capture(),
            chunk_rows: crate::execution::chunk::default_chunk_rows(),
        }
    }

    /// Reads the whole left side before the right side, so that the right
    /// side sees what the left side wrote: in `INSERT (:N) WITH 1 AS x
    /// MATCH (n:N)` the scan of `n` runs after the insert.
    #[must_use]
    pub fn with_left_first(mut self) -> Self {
        self.left_first = true;
        self
    }

    /// The next left chunk, from the buffer when the left side was read first.
    fn next_left(&mut self) -> OperatorResult {
        match &mut self.left_chunks {
            Some(chunks) => Ok(chunks.pop_front()),
            None => self.left.next(),
        }
    }

    /// Materializes the right side.
    fn materialize_right(&mut self) -> Result<(), OperatorError> {
        while let Some(chunk) = self.right.next()? {
            crate::execution::deadline::check()?;
            // The right side it keeps, against the statement's memory.
            self.memory
                .add_with(|| crate::execution::memory::chunk_bytes(&chunk))?;
            self.right_types.add(&chunk);
            self.right_chunks.push(chunk);
        }
        self.right_materialized = true;
        Ok(())
    }

    /// The column types of the rows joined from `left_chunk`: its own, then
    /// the right side's, so the copied values keep their types (see
    /// [`ColumnTypes`]). The declared schema gives the right side's types
    /// while it has no rows.
    fn output_types(&self, left_chunk: &DataChunk) -> Vec<LogicalType> {
        let mut types = left_chunk.column_types();
        if self.right_chunks.is_empty() {
            types.extend(
                self.output_schema
                    .iter()
                    .skip(left_chunk.column_count())
                    .cloned(),
            );
        } else {
            types.extend_from_slice(self.right_types.types());
        }
        copied_column_types(&types, &self.output_schema)
    }

    /// Produces an output row.
    fn produce_row(
        &self,
        builder: &mut DataChunkBuilder,
        left_chunk: &DataChunk,
        left_row: usize,
        right_chunk: &DataChunk,
        right_row: usize,
    ) {
        // Copy left columns
        for col_idx in 0..left_chunk.column_count() {
            if let (Some(src), Some(dst)) =
                (left_chunk.column(col_idx), builder.column_mut(col_idx))
            {
                src.copy_row_to(left_row, dst);
            }
        }

        // Copy right columns
        let left_col_count = left_chunk.column_count();
        for col_idx in 0..right_chunk.column_count() {
            if let (Some(src), Some(dst)) = (
                right_chunk.column(col_idx),
                builder.column_mut(left_col_count + col_idx),
            ) {
                src.copy_row_to(right_row, dst);
            }
        }

        builder.advance_row();
    }

    /// Produces an output row with NULLs for the right side (for unmatched left rows in Left Join).
    fn produce_left_unmatched_row(
        &self,
        builder: &mut DataChunkBuilder,
        left_chunk: &DataChunk,
        left_row: usize,
        right_col_count: usize,
    ) {
        // Copy left columns
        for col_idx in 0..left_chunk.column_count() {
            if let (Some(src), Some(dst)) =
                (left_chunk.column(col_idx), builder.column_mut(col_idx))
            {
                src.copy_row_to(left_row, dst);
            }
        }

        // Fill right columns with NULLs
        let left_col_count = left_chunk.column_count();
        for col_idx in 0..right_col_count {
            if let Some(dst) = builder.column_mut(left_col_count + col_idx) {
                dst.push_value(Value::Null);
            }
        }

        builder.advance_row();
    }
}

impl Operator for NestedLoopJoinOperator {
    fn next(&mut self) -> OperatorResult {
        if self.left_first && self.left_chunks.is_none() {
            let mut chunks = VecDeque::new();
            while let Some(chunk) = self.left.next()? {
                crate::execution::deadline::check()?;
                // The left side read first, against the statement's memory.
                self.memory
                    .add_with(|| crate::execution::memory::chunk_bytes(&chunk))?;
                chunks.push_back(chunk);
            }
            self.left_chunks = Some(chunks);
        }

        // Materialize right side
        if !self.right_materialized {
            self.materialize_right()?;
        }

        // If right side is empty and not a left outer join, return nothing
        if self.right_chunks.is_empty() && !matches!(self.join_type, JoinType::Left) {
            return Ok(None);
        }

        loop {
            // Get current left chunk
            if self.current_left_chunk.is_none() {
                crate::execution::deadline::check()?;
                self.current_left_chunk = self.next_left()?;
                self.current_left_row = 0;
                self.current_right_chunk = 0;
                self.current_right_row = 0;

                if self.current_left_chunk.is_none() {
                    // No more left data
                    return Ok(None);
                }
            }

            let left_chunk = self
                .current_left_chunk
                .as_ref()
                .expect("left chunk is Some: loaded in loop above");
            let left_rows: Vec<usize> = left_chunk.selected_indices().collect();
            // Each returned chunk holds rows of one left chunk, built in its
            // column types.
            let mut builder =
                DataChunkBuilder::with_capacity(&self.output_types(left_chunk), self.chunk_rows);

            // Calculate right column count for potential unmatched rows
            let right_col_count = if !self.right_chunks.is_empty() {
                self.right_chunks[0].column_count()
            } else {
                // Infer from output schema
                self.output_schema
                    .len()
                    .saturating_sub(left_chunk.column_count())
            };

            // The pairs compared since the deadline was last checked: a
            // condition few pairs pass makes no output for a long time.
            let mut pairs = 0;

            // Process current left row against all right rows
            while self.current_left_row < left_rows.len() {
                let left_row = left_rows[self.current_left_row];

                // Reset match tracking for this left row
                if self.current_right_chunk == 0 && self.current_right_row == 0 {
                    self.current_left_matched = false;
                }

                // Cross join or inner/other join
                while self.current_right_chunk < self.right_chunks.len() {
                    let right_chunk = &self.right_chunks[self.current_right_chunk];
                    let right_rows: Vec<usize> = right_chunk.selected_indices().collect();
                    pairs += right_rows.len();
                    if pairs >= DEFAULT_CHUNK_SIZE {
                        pairs = 0;
                        crate::execution::deadline::check()?;
                    }

                    while self.current_right_row < right_rows.len() {
                        let right_row = right_rows[self.current_right_row];

                        // Check condition
                        let matches = match &self.condition {
                            Some(cond) => {
                                cond.evaluate(left_chunk, left_row, right_chunk, right_row)?
                            }
                            None => true, // Cross join
                        };

                        if matches {
                            self.current_left_matched = true;
                            self.produce_row(
                                &mut builder,
                                left_chunk,
                                left_row,
                                right_chunk,
                                right_row,
                            );

                            if builder.is_full() {
                                self.current_right_row += 1;
                                return Ok(Some(builder.finish()));
                            }
                        }

                        self.current_right_row += 1;
                    }

                    self.current_right_chunk += 1;
                    self.current_right_row = 0;
                }

                // Done processing all right rows for this left row
                // For Left Join, emit unmatched left row with NULLs
                if matches!(self.join_type, JoinType::Left) && !self.current_left_matched {
                    self.produce_left_unmatched_row(
                        &mut builder,
                        left_chunk,
                        left_row,
                        right_col_count,
                    );

                    if builder.is_full() {
                        self.current_left_row += 1;
                        self.current_right_chunk = 0;
                        self.current_right_row = 0;
                        return Ok(Some(builder.finish()));
                    }
                }

                // Move to next left row
                self.current_left_row += 1;
                self.current_right_chunk = 0;
                self.current_right_row = 0;
            }

            // Done with current left chunk
            self.current_left_chunk = None;

            if builder.row_count() > 0 {
                return Ok(Some(builder.finish()));
            }
        }
    }

    fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
        self.right_types = ColumnTypes::default();
        self.right_chunks.clear();
        self.right_materialized = false;
        self.left_chunks = None;
        self.current_left_chunk = None;
        self.current_left_row = 0;
        self.current_right_chunk = 0;
        self.current_right_row = 0;
        self.current_left_matched = false;
        self.memory.clear();
    }

    fn name(&self) -> &'static str {
        "NestedLoopJoin"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::chunk::DataChunkBuilder;
    use grafeo_common::types::{EdgeId, NodeId};

    /// Mock operator for testing.
    struct MockOperator {
        chunks: Vec<DataChunk>,
        position: usize,
    }

    impl MockOperator {
        fn new(chunks: Vec<DataChunk>) -> Self {
            Self {
                chunks,
                position: 0,
            }
        }
    }

    impl Operator for MockOperator {
        fn next(&mut self) -> OperatorResult {
            if self.position < self.chunks.len() {
                let chunk = std::mem::replace(&mut self.chunks[self.position], DataChunk::empty());
                self.position += 1;
                Ok(Some(chunk))
            } else {
                Ok(None)
            }
        }

        fn reset(&mut self) {
            self.position = 0;
        }

        fn name(&self) -> &'static str {
            "Mock"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    fn create_int_chunk(values: &[i64]) -> DataChunk {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for &v in values {
            builder.column_mut(0).unwrap().push_int64(v);
            builder.advance_row();
        }
        builder.finish()
    }

    /// A join keeps the key of every build row, so a key has no room to spare.
    #[test]
    fn a_key_of_several_columns_takes_no_more_room_than_its_columns() {
        let chunk = create_int_chunk(&[7]);
        for columns in [&[0, 0][..], &[0, 0, 0], &[0; 5]] {
            let HashKey::Composite(keys) = HashKey::of_row(&chunk, 0, columns).unwrap() else {
                panic!("{columns:?}: a key of several columns");
            };
            assert_eq!(keys, vec![HashKey::Int64(7); columns.len()]);
            assert_eq!(keys.capacity(), columns.len());
        }
        assert!(HashKey::of_row(&chunk, 0, &[0, 1]).is_err());
    }

    #[test]
    fn test_hash_join_inner() {
        // Left: [1, 2, 3, 4]
        // Right: [2, 3, 4, 5]
        // Inner join on column 0 should produce: [2, 3, 4]

        let left = MockOperator::new(vec![create_int_chunk(&[1, 2, 3, 4])]);
        let right = MockOperator::new(vec![create_int_chunk(&[2, 3, 4, 5])]);

        let output_schema = vec![LogicalType::Int64, LogicalType::Int64];
        let mut join = HashJoinOperator::new(
            Box::new(left),
            Box::new(right),
            vec![0],
            vec![0],
            JoinType::Inner,
            output_schema,
        );

        let mut results = Vec::new();
        while let Some(chunk) = join.next().unwrap() {
            for row in chunk.selected_indices() {
                let left_val = chunk.column(0).unwrap().get_int64(row).unwrap();
                let right_val = chunk.column(1).unwrap().get_int64(row).unwrap();
                results.push((left_val, right_val));
            }
        }

        results.sort_unstable();
        assert_eq!(results, vec![(2, 2), (3, 3), (4, 4)]);
    }

    #[test]
    fn test_hash_join_left_outer() {
        // Left: [1, 2, 3]
        // Right: [2, 3]
        // Left outer join should produce: [(1, null), (2, 2), (3, 3)]

        let left = MockOperator::new(vec![create_int_chunk(&[1, 2, 3])]);
        let right = MockOperator::new(vec![create_int_chunk(&[2, 3])]);

        let output_schema = vec![LogicalType::Int64, LogicalType::Int64];
        let mut join = HashJoinOperator::new(
            Box::new(left),
            Box::new(right),
            vec![0],
            vec![0],
            JoinType::Left,
            output_schema,
        );

        let mut results = Vec::new();
        while let Some(chunk) = join.next().unwrap() {
            for row in chunk.selected_indices() {
                let left_val = chunk.column(0).unwrap().get_int64(row).unwrap();
                let right_val = chunk.column(1).unwrap().get_int64(row);
                results.push((left_val, right_val));
            }
        }

        results.sort_by_key(|(l, _)| *l);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0], (1, None)); // No match
        assert_eq!(results[1], (2, Some(2)));
        assert_eq!(results[2], (3, Some(3)));
    }

    /// A residual condition decides which key matches count: a left row none
    /// of whose pairs pass it keeps nulls (once), the others keep the pairs
    /// that pass. The condition reads the joined row: left columns, then right.
    #[test]
    fn test_hash_join_left_outer_with_a_residual() {
        struct LeftIsNot2;
        impl super::super::filter::Predicate for LeftIsNot2 {
            fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
                assert_eq!(
                    chunk.column_count(),
                    2,
                    "the left column, then the right one"
                );
                Ok(chunk.column(0).unwrap().get_int64(row) != Some(2))
            }
        }

        let left = MockOperator::new(vec![create_int_chunk(&[1, 2, 3])]);
        let right = MockOperator::new(vec![create_int_chunk(&[1, 2, 2, 3])]);
        let mut join = HashJoinOperator::new(
            Box::new(left),
            Box::new(right),
            vec![0],
            vec![0],
            JoinType::Left,
            vec![LogicalType::Int64, LogicalType::Int64],
        )
        .with_residual(Box::new(JoinedRowCondition::new(Box::new(LeftIsNot2))));

        let mut results = Vec::new();
        while let Some(chunk) = join.next().unwrap() {
            for row in chunk.selected_indices() {
                let left_val = chunk.column(0).unwrap().get_int64(row).unwrap();
                let right_val = chunk.column(1).unwrap().get_int64(row);
                results.push((left_val, right_val));
            }
        }
        results.sort_by_key(|(l, _)| *l);
        assert_eq!(results, [(1, Some(1)), (2, None), (3, Some(3))]);

        // A semi-join keeps the rows with a pair that passes it, an anti-join
        // the others.
        for (join_type, expected) in [(JoinType::Semi, vec![1, 3]), (JoinType::Anti, vec![2])] {
            let left = MockOperator::new(vec![create_int_chunk(&[1, 2, 3])]);
            let right = MockOperator::new(vec![create_int_chunk(&[1, 2, 2, 3])]);
            let mut join = HashJoinOperator::new(
                Box::new(left),
                Box::new(right),
                vec![0],
                vec![0],
                join_type,
                vec![LogicalType::Int64],
            )
            .with_residual(Box::new(JoinedRowCondition::new(Box::new(LeftIsNot2))));
            let mut kept = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    kept.push(chunk.column(0).unwrap().get_int64(row).unwrap());
                }
            }
            kept.sort_unstable();
            assert_eq!(kept, expected, "{join_type:?}");
        }
    }

    #[test]
    fn test_nested_loop_cross_join() {
        // Left: [1, 2]
        // Right: [10, 20]
        // Cross join should produce: [(1,10), (1,20), (2,10), (2,20)]

        let left = MockOperator::new(vec![create_int_chunk(&[1, 2])]);
        let right = MockOperator::new(vec![create_int_chunk(&[10, 20])]);

        let output_schema = vec![LogicalType::Int64, LogicalType::Int64];
        let mut join = NestedLoopJoinOperator::new(
            Box::new(left),
            Box::new(right),
            None,
            JoinType::Cross,
            output_schema,
        );

        let mut results = Vec::new();
        while let Some(chunk) = join.next().unwrap() {
            for row in chunk.selected_indices() {
                let left_val = chunk.column(0).unwrap().get_int64(row).unwrap();
                let right_val = chunk.column(1).unwrap().get_int64(row).unwrap();
                results.push((left_val, right_val));
            }
        }

        results.sort_unstable();
        assert_eq!(results, vec![(1, 10), (1, 20), (2, 10), (2, 20)]);
    }

    /// A cross join keeps the column types of both sides, whatever schema it
    /// declares: an edge stays an edge, so its properties are not read from
    /// the node with the same ID.
    #[test]
    fn a_cross_join_keeps_the_column_types() {
        use grafeo_common::types::{EdgeId, NodeId};

        let mut left = DataChunkBuilder::new(&[LogicalType::Edge, LogicalType::Node]);
        for id in [3_u64, 5] {
            left.column_mut(0).unwrap().push_edge_id(EdgeId::new(id));
            left.column_mut(1)
                .unwrap()
                .push_node_id(NodeId::new(id + 100));
            left.advance_row();
        }
        let mut right = DataChunkBuilder::new(&[LogicalType::Node]);
        right.column_mut(0).unwrap().push_node_id(NodeId::new(7));
        right.advance_row();

        let mut join = NestedLoopJoinOperator::new(
            Box::new(MockOperator::new(vec![left.finish()])),
            Box::new(MockOperator::new(vec![right.finish()])),
            None,
            JoinType::Cross,
            vec![LogicalType::Any, LogicalType::Any, LogicalType::Node],
        );

        let chunk = join.next().unwrap().unwrap();
        assert_eq!(
            chunk.column_types(),
            [LogicalType::Edge, LogicalType::Node, LogicalType::Node]
        );
        let rows: Vec<(u64, u64, u64)> = chunk
            .selected_indices()
            .map(|row| {
                (
                    chunk.column(0).unwrap().get_edge_id(row).unwrap().as_u64(),
                    chunk.column(1).unwrap().get_node_id(row).unwrap().as_u64(),
                    chunk.column(2).unwrap().get_node_id(row).unwrap().as_u64(),
                )
            })
            .collect();
        assert_eq!(rows, [(3, 103, 7), (5, 105, 7)]);
        assert!(join.next().unwrap().is_none());
    }

    /// Probe rows (node, key) for keys 1 and 2, nodes 101 and 102.
    fn node_probe_chunk() -> DataChunk {
        use grafeo_common::types::NodeId;

        let mut probe = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Int64]);
        for key in [1_u64, 2] {
            probe
                .column_mut(0)
                .unwrap()
                .push_node_id(NodeId::new(key + 100));
            probe
                .column_mut(1)
                .unwrap()
                .push_int64(i64::try_from(key).unwrap());
            probe.advance_row();
        }
        probe.finish()
    }

    /// A hash join keeps the column types of both sides (the declared schema
    /// says `Any`): a node stays a node and an edge an edge.
    #[test]
    fn a_hash_join_keeps_the_column_types() {
        use grafeo_common::types::EdgeId;

        let mut build = DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::Edge]);
        build.column_mut(0).unwrap().push_int64(2);
        build.column_mut(1).unwrap().push_edge_id(EdgeId::new(7));
        build.advance_row();

        let mut join = HashJoinOperator::new(
            Box::new(MockOperator::new(vec![node_probe_chunk()])),
            Box::new(MockOperator::new(vec![build.finish()])),
            vec![1],
            vec![0],
            JoinType::Inner,
            vec![LogicalType::Any; 4],
        );

        let chunk = join.next().unwrap().unwrap();
        assert_eq!(
            chunk.column_types(),
            [
                LogicalType::Node,
                LogicalType::Int64,
                LogicalType::Int64,
                LogicalType::Edge
            ]
        );
        assert_eq!(chunk.row_count(), 1);
        assert_eq!(
            chunk.column(0).unwrap().get_node_id(0).unwrap().as_u64(),
            102
        );
        assert!(chunk.column(0).unwrap().get_edge_id(0).is_none());
        assert_eq!(chunk.column(3).unwrap().get_edge_id(0).unwrap().as_u64(), 7);
        assert!(chunk.column(3).unwrap().get_node_id(0).is_none());
        assert!(join.next().unwrap().is_none());
    }

    /// A build side whose first rows hold nulls where later ones hold a node
    /// and an edge gives that node and that edge, not their ids as integers,
    /// in a hash join, as its unmatched rows, and in a nested loop join.
    #[test]
    fn a_join_keeps_the_elements_after_a_batch_of_nulls() {
        use grafeo_common::types::{EdgeId, NodeId};

        let build = || {
            let mut nulls =
                DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::Any, LogicalType::Any]);
            nulls.column_mut(0).unwrap().push_int64(1);
            nulls.column_mut(1).unwrap().push_value(Value::Null);
            nulls.column_mut(2).unwrap().push_value(Value::Null);
            nulls.advance_row();
            let mut elements =
                DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::Node, LogicalType::Edge]);
            elements.column_mut(0).unwrap().push_int64(2);
            elements.column_mut(1).unwrap().push_node_id(NodeId::new(7));
            elements.column_mut(2).unwrap().push_edge_id(EdgeId::new(7));
            elements.advance_row();
            Box::new(MockOperator::new(vec![nulls.finish(), elements.finish()]))
        };
        let probe = |key: i64| {
            let mut probe = DataChunkBuilder::new(&[LogicalType::Int64]);
            probe.column_mut(0).unwrap().push_int64(key);
            probe.advance_row();
            Box::new(MockOperator::new(vec![probe.finish()]))
        };
        let schema = || vec![LogicalType::Any; 4];
        let hash = |key, join_type| {
            HashJoinOperator::new(probe(key), build(), vec![0], vec![0], join_type, schema())
        };
        let joins: [(&str, Box<dyn Operator>); 3] = [
            ("hash", Box::new(hash(2, JoinType::Inner))),
            ("unmatched", Box::new(hash(1, JoinType::Right))),
            (
                "nested loop",
                Box::new(NestedLoopJoinOperator::new(
                    probe(2),
                    build(),
                    None,
                    JoinType::Cross,
                    schema(),
                )),
            ),
        ];
        for (name, mut join) in joins {
            let mut elements = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    let node = chunk.column(2).unwrap().get_node_id(row);
                    let edge = chunk.column(3).unwrap().get_edge_id(row);
                    elements.extend(node.zip(edge));
                }
            }
            assert_eq!(elements, [(NodeId::new(7), EdgeId::new(7))], "{name}");
        }
    }

    /// A probe key that is no node where the build side's key is one is
    /// refused (22G12), a null matches nothing, and a node reference matches.
    #[test]
    fn a_probe_key_of_another_kind_is_refused() {
        use grafeo_common::types::{EdgeId, NodeId};

        let join = |join_type, probe: Value| {
            let columns = if matches!(join_type, JoinType::Semi | JoinType::Anti) {
                1
            } else {
                2
            };
            let schema = vec![LogicalType::Any; columns];
            let mut left = DataChunkBuilder::new(&[LogicalType::Any]);
            left.column_mut(0).unwrap().push_value(probe);
            left.advance_row();
            let mut right = DataChunkBuilder::new(&[LogicalType::Node]);
            right.column_mut(0).unwrap().push_node_id(NodeId::new(3));
            right.advance_row();
            HashJoinOperator::new(
                Box::new(MockOperator::new(vec![left.finish()])),
                Box::new(MockOperator::new(vec![right.finish()])),
                vec![0],
                vec![0],
                join_type,
                schema,
            )
            .next()
            .map(|chunk| chunk.map_or(0, |chunk| chunk.row_count()))
        };
        for join_type in [
            JoinType::Semi,
            JoinType::Anti,
            JoinType::Inner,
            JoinType::Left,
        ] {
            for value in [
                Value::Int64(3),
                Value::EdgeRef(EdgeId::new(3)),
                Value::from("a"),
            ] {
                let error = join(join_type, value.clone()).unwrap_err().to_string();
                assert!(
                    error.contains("a node is needed here"),
                    "{join_type:?} {value:?}: {error}"
                );
            }
        }
        assert_eq!(
            join(JoinType::Semi, Value::NodeRef(NodeId::new(3))).unwrap(),
            1
        );
        assert_eq!(join(JoinType::Semi, Value::Null).unwrap(), 0);
        assert_eq!(join(JoinType::Anti, Value::Null).unwrap(), 1);
    }

    /// A null in the one key column matches nothing on either side, and a key column that a
    /// side does not have is an error.
    #[test]
    fn a_join_on_one_column_with_nulls_or_without_the_column() {
        let join = |join_type, probe_key, build_key| {
            let side = |values: [Value; 3]| {
                let mut rows = DataChunkBuilder::new(&[LogicalType::Any]);
                for value in values {
                    rows.column_mut(0).unwrap().push_value(value);
                    rows.advance_row();
                }
                Box::new(MockOperator::new(vec![rows.finish()]))
            };
            let columns = if matches!(join_type, JoinType::Semi | JoinType::Anti) {
                1
            } else {
                2
            };
            let mut join = HashJoinOperator::new(
                side([Value::Int64(1), Value::Null, Value::Int64(2)]),
                side([Value::Null, Value::Int64(1), Value::Null]),
                vec![probe_key],
                vec![build_key],
                join_type,
                vec![LogicalType::Any; columns],
            );
            let mut rows = Vec::new();
            while let Some(chunk) = join.next()? {
                for row in chunk.selected_indices() {
                    let value = |column| chunk.column(column).unwrap().get_value(row).unwrap();
                    rows.push((0..columns).map(value).collect::<Vec<_>>());
                }
            }
            Ok::<_, OperatorError>(rows)
        };
        let (one, two, null) = (Value::Int64(1), Value::Int64(2), Value::Null);
        for (join_type, expected) in [
            (JoinType::Inner, vec![vec![one.clone(); 2]]),
            (JoinType::Semi, vec![vec![one]]),
            (JoinType::Anti, vec![vec![null], vec![two]]),
        ] {
            assert_eq!(join(join_type, 0, 0).unwrap(), expected, "{join_type:?}");
            for (probe_key, build_key) in [(3, 0), (0, 3)] {
                let error = join(join_type, probe_key, build_key).unwrap_err();
                assert!(
                    matches!(&error, OperatorError::ColumnNotFound(column) if column == "column 3"),
                    "{join_type:?}: {error}"
                );
            }
        }
    }

    /// A semi-join returns its probe rows in their own types.
    #[test]
    fn a_semi_join_keeps_the_probe_types() {
        let mut build = DataChunkBuilder::new(&[LogicalType::Int64]);
        build.column_mut(0).unwrap().push_int64(1);
        build.advance_row();

        let mut join = HashJoinOperator::new(
            Box::new(MockOperator::new(vec![node_probe_chunk()])),
            Box::new(MockOperator::new(vec![build.finish()])),
            vec![1],
            vec![0],
            JoinType::Semi,
            vec![LogicalType::Any; 2],
        );

        let chunk = join.next().unwrap().unwrap();
        assert_eq!(
            chunk.column_types(),
            [LogicalType::Node, LogicalType::Int64]
        );
        assert_eq!(chunk.row_count(), 1);
        assert_eq!(
            chunk.column(0).unwrap().get_node_id(0).unwrap().as_u64(),
            101
        );
    }

    /// A left join with no build rows takes the build side's types from the
    /// declared schema and the probe side's from its rows.
    #[test]
    fn a_left_join_without_build_rows_keeps_the_probe_types() {
        let mut join = HashJoinOperator::new(
            Box::new(MockOperator::new(vec![node_probe_chunk()])),
            Box::new(MockOperator::new(vec![])),
            vec![1],
            vec![0],
            JoinType::Left,
            vec![
                LogicalType::Any,
                LogicalType::Any,
                LogicalType::Int64,
                LogicalType::Edge,
            ],
        );

        let chunk = join.next().unwrap().unwrap();
        assert_eq!(
            chunk.column_types(),
            [
                LogicalType::Node,
                LogicalType::Int64,
                LogicalType::Int64,
                LogicalType::Edge
            ]
        );
        assert_eq!(chunk.row_count(), 2);
        assert!(chunk.column(3).unwrap().is_null(0));
        assert!(chunk.column(3).unwrap().is_null(1));
    }

    #[test]
    fn test_hash_join_semi() {
        // Left: [1, 2, 3, 4]
        // Right: [2, 4]
        // Semi join should produce: [2, 4] (only left rows that have matches)

        let left = MockOperator::new(vec![create_int_chunk(&[1, 2, 3, 4])]);
        let right = MockOperator::new(vec![create_int_chunk(&[2, 4])]);

        // Semi join only outputs probe (left) columns
        let output_schema = vec![LogicalType::Int64];
        let mut join = HashJoinOperator::new(
            Box::new(left),
            Box::new(right),
            vec![0],
            vec![0],
            JoinType::Semi,
            output_schema,
        );

        let mut results = Vec::new();
        while let Some(chunk) = join.next().unwrap() {
            for row in chunk.selected_indices() {
                let val = chunk.column(0).unwrap().get_int64(row).unwrap();
                results.push(val);
            }
        }

        results.sort_unstable();
        assert_eq!(results, vec![2, 4]);
    }

    #[test]
    fn test_hash_join_anti() {
        // Left: [1, 2, 3, 4]
        // Right: [2, 4]
        // Anti join should produce: [1, 3] (left rows with no matches)

        let left = MockOperator::new(vec![create_int_chunk(&[1, 2, 3, 4])]);
        let right = MockOperator::new(vec![create_int_chunk(&[2, 4])]);

        let output_schema = vec![LogicalType::Int64];
        let mut join = HashJoinOperator::new(
            Box::new(left),
            Box::new(right),
            vec![0],
            vec![0],
            JoinType::Anti,
            output_schema,
        );

        let mut results = Vec::new();
        while let Some(chunk) = join.next().unwrap() {
            for row in chunk.selected_indices() {
                let val = chunk.column(0).unwrap().get_int64(row).unwrap();
                results.push(val);
            }
        }

        results.sort_unstable();
        assert_eq!(results, vec![1, 3]);
    }

    #[test]
    fn test_hash_key_from_point_keys_system_and_coordinates() {
        use grafeo_common::types::{Crs, Point};
        let key = |point: Point| HashKey::from_value(&Value::Point(point));
        let cartesian = |x: f64, y: f64| Point::cartesian(x, y).unwrap();
        assert_eq!(key(cartesian(-0.0, 1.0)), key(cartesian(0.0, 1.0)));
        assert_ne!(key(cartesian(0.0, 1.0)), HashKey::Null);
        assert_ne!(key(cartesian(0.0, 1.0)), key(cartesian(1.0, 0.0)));
        assert_ne!(
            key(cartesian(0.0, 1.0)),
            key(Point::wgs84(0.0, 1.0).unwrap())
        );
        assert_ne!(
            key(Point::new(Crs::Cartesian3d, 0.0, 1.0, Some(2.0)).unwrap()),
            key(Point::new(Crs::Cartesian3d, 0.0, 1.0, Some(3.0)).unwrap())
        );
        // The `=` key agrees: equal points share it, others do not.
        let equality = |point: Point| HashKey::for_equality(&Value::Point(point)).unwrap();
        assert_eq!(
            equality(cartesian(-0.0, 1.0)),
            equality(cartesian(0.0, 1.0))
        );
        assert_ne!(equality(cartesian(0.0, 1.0)), equality(cartesian(0.0, 2.0)));
    }

    #[test]
    fn test_hash_key_from_rdf_term() {
        let key = |term: Term| HashKey::from_value(&Value::RdfTerm(Arc::new(term)));
        assert_eq!(
            key(Term::lang_literal("Fruit", "en")),
            key(Term::lang_literal("Fruit", "en"))
        );
        assert_ne!(
            key(Term::lang_literal("Fruit", "en")),
            key(Term::lang_literal("Fruit", "fr"))
        );
        assert_ne!(key(Term::lang_literal("Fruit", "en")), HashKey::Null);
        assert_ne!(
            key(Term::iri("http://example.org/a")),
            HashKey::from_value(&Value::String("<http://example.org/a>".into()))
        );
        assert_ne!(
            key(Term::literal("1")),
            key(Term::typed_literal(
                "1",
                grafeo_common::types::rdf::Literal::XSD_INTEGER
            ))
        );
        assert_eq!(
            key(Term::iri("http://example.org/a")).cmp(&key(Term::iri("http://example.org/b"))),
            Ordering::Less
        );
    }

    /// Each of these values gives some expression another answer than every
    /// other, so none may share a key that stands for its row.
    #[test]
    fn values_an_expression_tells_apart_have_different_row_keys() {
        use grafeo_common::types::{Date, Decimal, Duration, Time, Timestamp, ZonedDatetime};

        let time = |hour| Time::from_hms(hour, 0, 0).unwrap();
        let noon = Timestamp::from_micros(43_200_000_000);
        let list = |items: Vec<Value>| Value::List(items.into());
        let map = |items: Vec<(&str, Value)>| {
            Value::Map(Arc::new(
                items
                    .into_iter()
                    .map(|(name, value)| (name.into(), value))
                    .collect(),
            ))
        };
        let counter = |of: &[(&str, u64)]| {
            Arc::new(
                of.iter()
                    .map(|&(name, count)| (name.to_string(), count))
                    .collect(),
            )
        };
        let plain = vec![
            Value::Null,
            Value::Bool(false),
            Value::Bool(true),
            Value::Int64(0),
            Value::Int64(1),
            Value::Float64(0.0),
            Value::Float64(-0.0),
            Value::Float64(1.0),
            Value::Float64(f64::NAN),
            Value::Int64(1.0_f64.to_bits().cast_signed()),
            Value::String("".into()),
            Value::String("1".into()),
            Value::Bytes(b"1".to_vec().into()),
            Value::Timestamp(Timestamp::from_micros(1)),
            Value::Timestamp(noon),
            Value::Date(Date::from_days(1)),
            Value::Time(time(12)),
            Value::Time(time(12).with_offset(0)),
            Value::Time(time(12).with_offset(7_200)),
            Value::Time(time(10).with_offset(0)),
            Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(noon, 0)),
            Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(noon, 7_200)),
            Value::Duration(Duration::from_days(1)),
            Value::Duration(Duration::from_nanos(86_400_000_000_000)),
            Value::Decimal(Decimal::parse("1.5").unwrap()),
            Value::Decimal(Decimal::parse("1.50").unwrap()),
            Value::NodeRef(NodeId::new(1)),
            Value::EdgeRef(EdgeId::new(1)),
            Value::Vector(vec![1.0_f32].into()),
            Value::GCounter(counter(&[("a", 1)])),
            Value::GCounter(counter(&[("b", 1)])),
            Value::OnCounter {
                pos: counter(&[("a", 1)]),
                neg: counter(&[]),
            },
            Value::OnCounter {
                pos: counter(&[]),
                neg: counter(&[("a", 1)]),
            },
            Value::Path {
                nodes: vec![Value::NodeRef(NodeId::new(1))].into(),
                edges: vec![].into(),
            },
            Value::Path {
                nodes: vec![].into(),
                edges: vec![Value::NodeRef(NodeId::new(1))].into(),
            },
            list(vec![]),
            map(vec![]),
            list(vec![Value::String("a".into()), Value::Int64(1)]),
            map(vec![("a", Value::Int64(1))]),
            map(vec![("a", Value::Null)]),
        ];
        let nested = plain.iter().map(|value| list(vec![value.clone()]));
        let twice = plain.iter().map(|value| map(vec![("b", value.clone())]));
        let values: Vec<Value> = plain.iter().cloned().chain(nested).chain(twice).collect();
        let keys: Vec<HashKey> = values.iter().map(HashKey::for_row).collect();
        for (i, key) in keys.iter().enumerate() {
            assert_eq!(
                *key,
                HashKey::for_row(&values[i].clone()),
                "{:?}",
                values[i]
            );
            for (j, other) in keys.iter().enumerate().skip(i + 1) {
                assert_ne!(key, other, "{:?} and {:?}", values[i], values[j]);
                assert_eq!(key.cmp(other), other.cmp(key).reverse());
                assert_ne!(key.cmp(other), Ordering::Equal);
            }
        }
    }

    /// A decimal key is its value, apart from integers and floats: `1.50`
    /// meets `1.5`, not `2.5`, and no decimal is a NULL key (which an inner
    /// join skips and an outer join matches with every NULL).
    /// A node or edge reference is keyed by kind and id, as a node or edge
    /// column is: it meets only the same node or edge, and is no NULL key.
    #[test]
    fn a_node_or_edge_reference_keys_as_its_column_does() {
        let node = |id| HashKey::from_value(&Value::NodeRef(NodeId::new(id)));
        let edge = |id| HashKey::from_value(&Value::EdgeRef(EdgeId::new(id)));
        assert_eq!(node(3), node(3));
        assert_ne!(node(3), node(4));
        assert_ne!(node(3), edge(3));
        assert_ne!(node(3), HashKey::Int64(3));
        assert_ne!(node(3), HashKey::Null);
        assert_ne!(edge(3), HashKey::Null);
        let mut nodes = ValueVector::with_type(LogicalType::Node);
        nodes.push_node_id(NodeId::new(3));
        let mut edges = ValueVector::with_type(LogicalType::Edge);
        edges.push_edge_id(EdgeId::new(3));
        assert_eq!(HashKey::from_column(&nodes, 0), Some(node(3)));
        assert_eq!(HashKey::from_column(&edges, 0), Some(edge(3)));
        let equality = |value: Value| HashKey::for_equality(&value).unwrap();
        assert_ne!(
            equality(Value::NodeRef(NodeId::new(3))),
            equality(Value::Int64(3))
        );
        assert_ne!(
            equality(Value::NodeRef(NodeId::new(3))),
            equality(Value::EdgeRef(EdgeId::new(3)))
        );
    }

    #[test]
    fn test_hash_key_from_decimal() {
        let key = |text: &str| HashKey::from_value(&Value::Decimal(Decimal::parse(text).unwrap()));
        assert_eq!(key("1.50"), key("1.5"));
        assert_ne!(key("1.5"), key("2.5"));
        assert_ne!(key("1.5"), HashKey::Null);
        assert_ne!(key("3"), HashKey::from_value(&Value::Int64(3)));
        assert_eq!(key("1.5").cmp(&key("2.5")), Ordering::Less);
    }

    #[test]
    fn test_hash_key_from_map() {
        use grafeo_common::types::{PropertyKey, Value};
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let mut map = BTreeMap::new();
        map.insert(PropertyKey::new("key"), Value::Int64(42));
        let v = Value::Map(Arc::new(map));
        let key = HashKey::from_value(&v);
        // BTreeMap iterates in ascending key order, result is a Composite
        assert!(matches!(key, HashKey::Composite(_)));

        // Two maps with the same content produce the same hash key
        let mut map2 = BTreeMap::new();
        map2.insert(PropertyKey::new("key"), Value::Int64(42));
        let v2 = Value::Map(Arc::new(map2));
        assert_eq!(HashKey::from_value(&v), HashKey::from_value(&v2));
    }

    #[test]
    fn test_hash_key_from_map_empty() {
        use grafeo_common::types::Value;
        use std::collections::BTreeMap;
        use std::sync::Arc;

        let v = Value::Map(Arc::new(BTreeMap::new()));
        let key = HashKey::from_value(&v);
        assert_eq!(key, HashKey::Composite(vec![]));
    }

    #[test]
    fn test_hash_key_from_gcounter() {
        use grafeo_common::types::Value;
        use std::collections::HashMap;
        use std::sync::Arc;

        let mut counts = HashMap::new();
        counts.insert("node-a".to_string(), 5u64);
        counts.insert("node-b".to_string(), 3u64);
        let v = Value::GCounter(Arc::new(counts));
        // GCounter hashes to sum of all values (5 + 3 = 8)
        assert_eq!(HashKey::from_value(&v), HashKey::Int64(8));
    }

    #[test]
    fn test_hash_key_from_gcounter_empty() {
        use grafeo_common::types::Value;
        use std::collections::HashMap;
        use std::sync::Arc;

        let v = Value::GCounter(Arc::new(HashMap::new()));
        assert_eq!(HashKey::from_value(&v), HashKey::Int64(0));
    }

    #[test]
    fn test_hash_key_from_oncounter() {
        use grafeo_common::types::Value;
        use std::collections::HashMap;
        use std::sync::Arc;

        let mut pos = HashMap::new();
        pos.insert("node-a".to_string(), 10u64);
        let mut neg = HashMap::new();
        neg.insert("node-a".to_string(), 3u64);
        let v = Value::OnCounter {
            pos: Arc::new(pos),
            neg: Arc::new(neg),
        };
        // OnCounter hashes to pos_sum - neg_sum = 10 - 3 = 7
        assert_eq!(HashKey::from_value(&v), HashKey::Int64(7));
    }

    #[test]
    fn test_hash_key_from_oncounter_balanced() {
        use grafeo_common::types::Value;
        use std::collections::HashMap;
        use std::sync::Arc;

        let mut pos = HashMap::new();
        pos.insert("r".to_string(), 5u64);
        let mut neg = HashMap::new();
        neg.insert("r".to_string(), 5u64);
        let v = Value::OnCounter {
            pos: Arc::new(pos),
            neg: Arc::new(neg),
        };
        assert_eq!(HashKey::from_value(&v), HashKey::Int64(0));
    }

    #[test]
    fn test_hash_join_into_any() {
        let left = MockOperator::new(vec![]);
        let right = MockOperator::new(vec![]);
        let op = HashJoinOperator::new(
            Box::new(left),
            Box::new(right),
            vec![0],
            vec![0],
            JoinType::Inner,
            vec![LogicalType::Int64, LogicalType::Int64],
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<HashJoinOperator>().is_ok());
    }

    #[test]
    fn test_nested_loop_join_into_any() {
        let left = MockOperator::new(vec![]);
        let right = MockOperator::new(vec![]);
        let op = NestedLoopJoinOperator::new(
            Box::new(left),
            Box::new(right),
            None,
            JoinType::Cross,
            vec![LogicalType::Int64, LogicalType::Int64],
        );
        let any = Box::new(op).into_any();
        assert!(any.downcast::<NestedLoopJoinOperator>().is_ok());
    }

    #[test]
    fn test_hash_key_ord_same_variant() {
        use std::cmp::Ordering;

        assert_eq!(HashKey::Null.cmp(&HashKey::Null), Ordering::Equal);
        assert_eq!(
            HashKey::Bool(false).cmp(&HashKey::Bool(true)),
            Ordering::Less
        );
        assert_eq!(
            HashKey::Bool(true).cmp(&HashKey::Bool(false)),
            Ordering::Greater
        );
        assert_eq!(HashKey::Int64(1).cmp(&HashKey::Int64(2)), Ordering::Less);
        assert_eq!(HashKey::Int64(5).cmp(&HashKey::Int64(5)), Ordering::Equal);
        assert_eq!(
            HashKey::String(arcstr::literal!("a")).cmp(&HashKey::String(arcstr::literal!("b"))),
            Ordering::Less,
        );
        assert_eq!(
            HashKey::Bytes(vec![1, 2]).cmp(&HashKey::Bytes(vec![1, 3])),
            Ordering::Less,
        );
        assert_eq!(
            HashKey::Composite(vec![HashKey::Int64(1)])
                .cmp(&HashKey::Composite(vec![HashKey::Int64(2)])),
            Ordering::Less,
        );
    }

    #[test]
    fn test_hash_key_ord_cross_variant() {
        use std::cmp::Ordering;

        // Null < Bool < Int64 < String < Bytes < Composite
        assert_eq!(HashKey::Null.cmp(&HashKey::Bool(false)), Ordering::Less);
        assert_eq!(HashKey::Bool(true).cmp(&HashKey::Null), Ordering::Greater);
        assert_eq!(HashKey::Bool(false).cmp(&HashKey::Int64(0)), Ordering::Less);
        assert_eq!(
            HashKey::Int64(0).cmp(&HashKey::Bool(false)),
            Ordering::Greater
        );
        assert_eq!(
            HashKey::Int64(0).cmp(&HashKey::String(arcstr::literal!("a"))),
            Ordering::Less,
        );
        assert_eq!(
            HashKey::String(arcstr::literal!("a")).cmp(&HashKey::Int64(0)),
            Ordering::Greater,
        );
        assert_eq!(
            HashKey::String(arcstr::literal!("a")).cmp(&HashKey::Bytes(vec![1])),
            Ordering::Less,
        );
        assert_eq!(
            HashKey::Bytes(vec![1]).cmp(&HashKey::String(arcstr::literal!("a"))),
            Ordering::Greater,
        );
        assert_eq!(
            HashKey::Bytes(vec![1]).cmp(&HashKey::Composite(vec![])),
            Ordering::Less,
        );
        assert_eq!(
            HashKey::Composite(vec![]).cmp(&HashKey::Bytes(vec![1])),
            Ordering::Greater,
        );
    }

    #[test]
    fn test_hash_key_partial_ord() {
        // PartialOrd delegates to Ord, just verify it returns Some
        assert!(HashKey::Null.partial_cmp(&HashKey::Int64(1)).is_some());
        assert!(HashKey::Int64(1).partial_cmp(&HashKey::Int64(2)).is_some());
    }

    // `=` is evaluated by a filter over an LPG store.
    mod value_equality {
        use grafeo_common::types::ReadView;
        use std::collections::BTreeMap;
        use std::sync::Arc;

        use grafeo_common::types::{
            Date, Duration, PropertyKey, Time, Timestamp, Value, ZonedDatetime,
        };

        use super::*;
        use crate::execution::operators::filter::{
            BinaryFilterOp, ExpressionPredicate, FilterExpression,
        };
        use crate::graph::GraphStore;
        use crate::graph::rowgroup::RowGroupStore;

        fn list(items: Vec<Value>) -> Value {
            Value::List(items.into())
        }

        fn map(key: &str, value: Value) -> Value {
            Value::Map(Arc::new(BTreeMap::from([(PropertyKey::new(key), value)])))
        }

        fn time(text: &str) -> Value {
            Value::Time(Time::parse(text).expect("a time"))
        }

        fn zoned(text: &str) -> Value {
            Value::ZonedDatetime(ZonedDatetime::parse(text).expect("a zoned datetime"))
        }

        /// Values that `=` compares in more than one way: integers and floats
        /// near zero, near 2 and past 2^53, strings that read as numbers,
        /// nulls inside lists, maps, times and datetimes at one instant in
        /// different offsets, and vectors with a negative zero.
        fn values() -> Vec<Value> {
            let two_to_53 = 1_i64 << 53;
            let mut values: Vec<Value> = [0, 1, -1, 2, 5, 7, 1000, two_to_53, two_to_53 + 1]
                .into_iter()
                .chain([i64::MAX, i64::MIN])
                .map(Value::Int64)
                .collect();
            values.extend(
                [
                    1.0,
                    0.0,
                    -0.0,
                    1e-17,
                    -1e-17,
                    0.5,
                    1.5,
                    2.0,
                    1.999_999_999_999_999_8,
                    0.999_999_999_999_999_9,
                    -0.999_999_999_999_999_9,
                    5.0,
                    1000.0,
                    // 2^53 and 2^53 + 1 round to the same float
                    two_to_53 as f64,
                    (two_to_53 + 1) as f64,
                    f64::NAN,
                    f64::INFINITY,
                    f64::NEG_INFINITY,
                ]
                .map(Value::Float64),
            );
            values.extend(
                [
                    "5", "05", "+5", "5.0", "-0", "0", "1e3", "NaN", "inf", "abc", "", " 5",
                ]
                .map(Value::from),
            );
            values.extend([
                Value::Bool(true),
                Value::Bool(false),
                list(vec![Value::Int64(1)]),
                list(vec![Value::Float64(1.0)]),
                list(vec![Value::from("1")]),
                list(vec![Value::Null]),
                list(vec![Value::Int64(1), Value::Null]),
                list(vec![Value::Float64(1.0), Value::Null]),
                list(Vec::new()),
                map("a", Value::Int64(1)),
                map("a", Value::Float64(1.0)),
                map("b", Value::Int64(1)),
                Value::Date(Date::parse("2026-10-07").expect("a date")),
                Value::Date(Date::parse("2026-10-08").expect("a date")),
                Value::Timestamp(Timestamp::from_micros(1_000_000)),
                time("14:00:00+01:00"),
                time("13:00:00Z"),
                time("13:00:00"),
                time("14:00:00"),
                zoned("2026-10-07T14:00:00+01:00"),
                zoned("2026-10-07T13:00:00Z"),
                zoned("2026-10-07T13:00:00+01:00"),
                Value::Duration(Duration::new(0, 1, 0)),
                Value::Duration(Duration::new(0, 0, 86_400_000_000_000)),
                Value::Bytes(vec![1_u8, 2].into()),
                Value::Bytes(vec![1_u8, 3].into()),
                Value::Vector(vec![0.0_f32].into()),
                Value::Vector(vec![-0.0_f32].into()),
                Value::Vector(vec![1.0_f32].into()),
                Value::Vector(Vec::<f32>::new().into()),
                Value::Vector(vec![0.1_f32, 0.2].into()),
                list(vec![Value::Float64(0.0)]),
                list(vec![Value::Float64(0.1), Value::Float64(0.2)]),
                list(vec![Value::Float64(0.1_f32.into()), Value::Float64(0.2)]),
                list(vec![Value::Float64(0.1), Value::from("0.2")]),
                // Above 2^53, where an integer reaches `f32` by way of its float.
                list(vec![Value::Int64((1 << 60) + (1 << 36) + 1)]),
                list(vec![Value::Float64(((1_i64 << 60) + (1 << 36)) as f64)]),
                map("a", list(vec![Value::Float64(0.1)])),
                map("a", Value::Vector(vec![0.1_f32].into())),
                Value::Path {
                    nodes: vec![Value::Int64(1), Value::Float64(2.0)].into(),
                    edges: vec![Value::Int64(3)].into(),
                },
                Value::Path {
                    nodes: vec![Value::Float64(1.0), Value::Int64(2)].into(),
                    edges: vec![Value::Float64(3.0)].into(),
                },
            ]);
            values
        }

        /// Whether `a = b` is TRUE, evaluated as a filter evaluates it.
        fn equal(a: &Value, b: &Value) -> bool {
            let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
            let predicate = ExpressionPredicate::new(
                FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(a.clone())),
                    op: BinaryFilterOp::Eq,
                    right: Box::new(FilterExpression::Literal(b.clone())),
                },
                std::collections::HashMap::new(),
                store,
                ReadView::latest(),
            );
            let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
            predicate.eval_at(&chunk, 0).unwrap() == Some(Value::Bool(true))
        }

        fn beside_vectors(value: &Value) -> Option<HashKey> {
            HashKey::for_equality_beside_vectors_in(value, TemporalComparison::default())
        }

        /// Timestamps in milliseconds that are one number in 32 bits: a list of each keeps its own
        /// key, or a join of lists would compare every one with every other.
        #[test]
        fn lists_of_large_numbers_have_keys_of_their_own() {
            let at = |n: i64| list(vec![Value::Int64(1_766_500_000_000 + n), Value::Int64(7)]);
            let keys: std::collections::HashSet<_> = (0..1_000)
                .map(|n| HashKey::for_equality(&at(n)).unwrap())
                .collect();
            assert_eq!(keys.len(), 1_000);
            assert_eq!(beside_vectors(&at(0)), beside_vectors(&at(1)));
        }

        #[test]
        fn values_that_compare_equal_have_equal_keys() {
            let values = values();
            for a in &values {
                for b in &values {
                    if equal(a, b) {
                        if !holds_vector(a) && !holds_vector(b) {
                            assert_eq!(
                                HashKey::for_equality(a),
                                HashKey::for_equality(b),
                                "{a:?} = {b:?}"
                            );
                        }
                        assert_eq!(beside_vectors(a), beside_vectors(b), "{a:?} = {b:?}");
                    }
                }
            }
        }

        /// The pairs that make the keys above more than exact: `=` finds
        /// them equal, so the invariant covers them; and the pairs `=` keeps
        /// apart.
        #[test]
        fn equality_holds_across_kinds_and_forms() {
            let two_to_53 = 1_i64 << 53;
            let pairs = [
                (Value::from("NaN"), Value::from("NaN")),
                (Value::Int64(5), Value::Float64(5.0)),
                (Value::Int64(0), Value::Float64(-0.0)),
                (Value::Float64(0.0), Value::Float64(-0.0)),
                (Value::Float64(f64::INFINITY), Value::Float64(f64::INFINITY)),
                (Value::Int64(two_to_53), Value::Float64(two_to_53 as f64)),
                (map("a", Value::Int64(1)), map("a", Value::Float64(1.0))),
                (time("14:00:00+01:00"), time("13:00:00Z")),
                // A local time reads at UTC without a session time zone
                (time("13:00:00"), time("13:00:00Z")),
                (
                    zoned("2026-10-07T14:00:00+01:00"),
                    zoned("2026-10-07T13:00:00Z"),
                ),
                (
                    Value::Vector(vec![0.0_f32].into()),
                    Value::Vector(vec![-0.0_f32].into()),
                ),
                // A vector equals the list it would be stored for, also inside a map.
                (
                    list(vec![Value::Float64(0.1), Value::Int64(2)]),
                    Value::Vector(vec![0.1_f32, 2.0].into()),
                ),
                (
                    map("a", Value::Vector(vec![0.1_f32].into())),
                    map("a", list(vec![Value::Float64(0.1)])),
                ),
            ];
            for (a, b) in pairs {
                assert!(equal(&a, &b), "{a:?} = {b:?}");
            }
            // And these are not: a key may still be shared (see the keys).
            for (a, b) in [
                // A string equals no number, whatever it spells, and a list
                // with a null is Unknown against any list (GA04).
                (Value::from("5"), Value::Int64(5)),
                (Value::from("05"), Value::Int64(5)),
                (Value::from("+5"), Value::Int64(5)),
                (Value::from("5"), Value::Float64(5.0)),
                (Value::from("5.0"), Value::Float64(5.0)),
                (Value::from("1e3"), Value::Float64(1000.0)),
                (Value::from("-0"), Value::Float64(0.0)),
                (list(vec![Value::Null]), list(vec![Value::Null])),
                (
                    list(vec![Value::Int64(1), Value::Null]),
                    list(vec![Value::Float64(1.0), Value::Null]),
                ),
                (list(vec![Value::from("1")]), list(vec![Value::Int64(1)])),
                // Two lists compare as themselves, whatever vector both would be.
                (
                    list(vec![Value::Float64(0.1)]),
                    list(vec![Value::Float64(0.1_f32.into())]),
                ),
                (
                    list(vec![Value::Float64(0.1), Value::Null]),
                    Value::Vector(vec![0.1_f32, 0.0].into()),
                ),
                (
                    list(vec![Value::Float64(0.1)]),
                    Value::Vector(vec![0.1_f32, 0.2].into()),
                ),
                (Value::from("5.0"), Value::Int64(5)),
                (Value::Int64(two_to_53), Value::Int64(two_to_53 + 1)),
                (
                    Value::Int64(two_to_53 + 1),
                    Value::Float64(two_to_53 as f64),
                ),
                (Value::Float64(f64::NAN), Value::Float64(f64::NAN)),
                (Value::Float64(2.0), Value::Float64(1.999_999_999_999_999_8)),
                (Value::Float64(0.1 + 0.2), Value::Float64(0.3)),
                (Value::Float64(1e-17), Value::Float64(-1e-17)),
                (Value::Int64(0), Value::Float64(1e-17)),
                (Value::from("-0"), Value::Float64(1e-17)),
                (Value::Float64(0.999_999_999_999_999_9), Value::Int64(1)),
                (Value::Float64(0.999_999_999_999_999_9), Value::Float64(1.0)),
                (time("13:00:00"), time("14:00:00Z")),
                (Value::Null, Value::Null),
            ] {
                assert!(!equal(&a, &b), "{a:?} <> {b:?}");
            }
        }

        /// NULL equals nothing, so it has no key, and neither has a value
        /// with a null at any depth: `[null] = [null]` is Unknown (ISO/IEC
        /// 39075 19.3 General Rule 2 b ii and iii), so a join meets nothing.
        #[test]
        fn null_has_no_key() {
            assert_eq!(HashKey::for_equality(&Value::Null), None);
            assert_eq!(HashKey::for_equality(&list(vec![Value::Null])), None);
            assert_eq!(
                HashKey::for_equality(&list(vec![Value::Int64(1), Value::Null])),
                None
            );
            assert_eq!(
                HashKey::for_equality(&list(vec![list(vec![Value::Null])])),
                None
            );
            assert!(HashKey::for_equality(&list(vec![Value::Int64(1)])).is_some());
        }

        /// Values `=` tells apart get different keys here, so the join does
        /// not pair every row with every other.
        #[test]
        fn values_far_apart_have_different_keys() {
            for (a, b) in [
                (Value::Int64(2), Value::Int64(3)),
                (Value::Int64(2), Value::Float64(2.5)),
                (Value::Float64(1e3), Value::Float64(1e3 + 1.0)),
                // Exact equality needs no shared key for close numbers.
                (Value::Float64(0.1 + 0.2), Value::Float64(0.3)),
                (Value::Float64(1e-17), Value::Float64(0.0)),
                (Value::Float64(0.999_999_999_999_999_9), Value::Int64(1)),
                (Value::from("abc"), Value::from("abd")),
                (Value::from("abc"), Value::Int64(0)),
                (Value::Bool(true), Value::Bool(false)),
                (list(vec![Value::Int64(1)]), list(vec![Value::Int64(2)])),
                (map("a", Value::Int64(1)), map("b", Value::Int64(1))),
                (time("13:00:00Z"), time("14:00:00Z")),
                (
                    zoned("2026-10-07T13:00:00+01:00"),
                    zoned("2026-10-07T13:00:00Z"),
                ),
                (
                    Value::Vector(vec![0.0_f32].into()),
                    Value::Vector(vec![1.0_f32].into()),
                ),
            ] {
                assert_ne!(
                    HashKey::for_equality(&a),
                    HashKey::for_equality(&b),
                    "{a:?} and {b:?}"
                );
            }
        }

        /// A chunk with one column of `Any` values, one per row.
        fn values_chunk(values: &[Value]) -> DataChunk {
            let mut builder = DataChunkBuilder::new(&[LogicalType::Any]);
            for value in values {
                builder.column_mut(0).unwrap().push_value(value.clone());
                builder.advance_row();
            }
            builder.finish()
        }

        /// The pairs of key values an inner join with value-equality keys
        /// returns, in order.
        fn joined(probe: &[Value], build: &[Value]) -> Vec<(Value, Value)> {
            let mut join = HashJoinOperator::new(
                Box::new(MockOperator::new(vec![values_chunk(probe)])),
                Box::new(MockOperator::new(vec![values_chunk(build)])),
                vec![0],
                vec![0],
                JoinType::Inner,
                vec![LogicalType::Any, LogicalType::Any],
            )
            .with_value_equality_keys();
            let mut pairs = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    pairs.push((
                        chunk.column(0).unwrap().get_value(row).unwrap(),
                        chunk.column(1).unwrap().get_value(row).unwrap(),
                    ));
                }
            }
            pairs
        }

        /// The rows an inner join of the chunks `probe` with the chunks `build` pairs, by their
        /// places on each side, sorted.
        fn paired_rows(probe: &[Vec<Value>], build: &[Vec<Value>]) -> Vec<(i64, i64)> {
            let side = |chunks: &[Vec<Value>]| {
                let mut place = 0;
                let chunks = chunks
                    .iter()
                    .map(|values| {
                        let mut builder =
                            DataChunkBuilder::new(&[LogicalType::Any, LogicalType::Int64]);
                        for value in values {
                            builder.column_mut(0).unwrap().push_value(value.clone());
                            builder
                                .column_mut(1)
                                .unwrap()
                                .push_value(Value::Int64(place));
                            builder.advance_row();
                            place += 1;
                        }
                        builder.finish()
                    })
                    .collect();
                Box::new(MockOperator::new(chunks))
            };
            let mut join = HashJoinOperator::new(
                side(probe),
                side(build),
                vec![0],
                vec![0],
                JoinType::Inner,
                vec![
                    LogicalType::Any,
                    LogicalType::Int64,
                    LogicalType::Any,
                    LogicalType::Int64,
                ],
            )
            .with_value_equality_keys();
            let mut pairs = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    let place = |column: usize| {
                        let value = chunk.column(column).unwrap().get_value(row).unwrap();
                        value.as_int64().unwrap()
                    };
                    pairs.push((place(1), place(3)));
                }
            }
            pairs.sort_unstable();
            pairs
        }

        /// A list meets the vector it equals wherever the first vector is: on either side, in a
        /// later chunk, and inside a map or a list. The rows read before it are found too.
        #[test]
        fn a_join_pairs_lists_with_vectors_wherever_the_first_vector_is() {
            let numbers = || list(vec![Value::Float64(0.1), Value::Int64(2)]);
            let vector = || Value::Vector(vec![0.1_f32, 2.0].into());
            let other = || list(vec![Value::Float64(0.5)]);
            let forms: [(&str, fn(Value) -> Value); 3] = [
                ("as it is", |value| value),
                ("in a map", |value| map("a", value)),
                ("in a list", |value| list(vec![value, Value::from("x")])),
            ];
            for (what, form) in forms {
                let of = |chunks: &[&[Value]]| -> Vec<Vec<Value>> {
                    let chunk = |values: &&[Value]| values.iter().cloned().map(form).collect();
                    chunks.iter().map(chunk).collect()
                };
                let lists = of(&[&[numbers(), other()], &[numbers()]]);
                let late = of(&[&[numbers(), other()], &[other(), vector()], &[numbers()]]);
                let vectors = of(&[&[vector()], &[vector()]]);
                assert_eq!(
                    paired_rows(&lists, &vectors),
                    [(0, 0), (0, 1), (2, 0), (2, 1)],
                    "{what}: vectors on the build side"
                );
                assert_eq!(
                    paired_rows(&vectors, &lists),
                    [(0, 0), (0, 2), (1, 0), (1, 2)],
                    "{what}: vectors on the probe side"
                );
                // The other lists meet each other, before and after the vector.
                assert_eq!(
                    paired_rows(&lists, &late),
                    [
                        (0, 0),
                        (0, 3),
                        (0, 4),
                        (1, 1),
                        (1, 2),
                        (2, 0),
                        (2, 3),
                        (2, 4)
                    ],
                    "{what}: a vector in the second build chunk"
                );
                assert_eq!(
                    paired_rows(&late, &lists),
                    [
                        (0, 0),
                        (0, 2),
                        (1, 1),
                        (2, 1),
                        (3, 0),
                        (3, 2),
                        (4, 0),
                        (4, 2)
                    ],
                    "{what}: a vector in the second probe chunk"
                );
            }
        }

        /// The chunks of one run after the other: `reset` goes on to the next.
        struct Runs(VecDeque<VecDeque<DataChunk>>);

        impl Operator for Runs {
            fn next(&mut self) -> OperatorResult {
                Ok(self.0.front_mut().and_then(VecDeque::pop_front))
            }

            fn reset(&mut self) {
                self.0.pop_front();
            }

            fn name(&self) -> &'static str {
                "Runs"
            }

            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
                self
            }
        }

        /// One side of a join: for each run its chunks of keys, each row with a 1 and its place.
        fn side(runs: &[&[&[Value]]]) -> Runs {
            let types = [LogicalType::Any, LogicalType::Int64, LogicalType::Int64];
            let run = |chunks: &&[&[Value]]| {
                let mut places = 0_i64..;
                let mut chunk = |keys: &&[Value]| {
                    let mut rows = DataChunkBuilder::new(&types);
                    for key in *keys {
                        let place = places.next().unwrap();
                        let row = [key.clone(), Value::Int64(1), Value::Int64(place)];
                        for (column, value) in row.into_iter().enumerate() {
                            rows.column_mut(column).unwrap().push_value(value);
                        }
                        rows.advance_row();
                    }
                    rows.finish()
                };
                chunks.iter().map(&mut chunk).collect()
            };
            Runs(runs.iter().map(run).collect())
        }

        /// The places on both sides in each row that `join` still gives, sorted; for a mark join
        /// the mark as the second.
        fn places(join: &mut HashJoinOperator) -> Vec<(Option<i64>, Option<i64>)> {
            let mut places = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    let number = |column: usize| match chunk.column(column)?.get_value(row)? {
                        Value::Bool(mark) => Some(i64::from(mark)),
                        value => value.as_int64(),
                    };
                    places.push((
                        number(2),
                        number(chunk.column_count() - 1).filter(|_| chunk.column_count() > 3),
                    ));
                }
            }
            places.sort_unstable();
            places
        }

        /// Every kind of join, on one key column and on two, pairs what a loop over both sides
        /// pairs: by `=`, wherever the first vector is, and by keys that stand for their row, where
        /// a null meets a null. A second run after `reset` starts as the first did.
        #[test]
        fn a_join_pairs_what_a_loop_over_both_sides_pairs() {
            let numbers = || list(vec![Value::Float64(0.1), Value::Int64(2)]);
            let vector = || Value::Vector(vec![0.1_f32, 2.0].into());
            let other = || list(vec![Value::Float64(0.5)]);
            let within = |value| list(vec![value, Value::from("x")]);
            let sides: [&[&[Value]]; 7] = [
                &[],
                &[
                    &[numbers(), Value::Null, other()],
                    &[numbers(), Value::Null],
                ],
                &[&[vector(), Value::Null], &[other()]],
                &[
                    &[other(), numbers()],
                    &[Value::Null, vector()],
                    &[numbers()],
                ],
                &[&[Value::Null]],
                &[&[other()], &[vector()]],
                &[
                    &[within(numbers()), Value::Null],
                    &[numbers(), vector(), within(vector())],
                ],
            ];
            let equal = |a: &Value, b: &Value| {
                super::super::super::value_utils::equals(a, b, TemporalComparison::default())
                    == Some(true)
            };
            let one_row = |a: &Value, b: &Value| HashKey::for_row(a) == HashKey::for_row(b);
            let types = [
                JoinType::Inner,
                JoinType::Left,
                JoinType::Right,
                JoinType::Full,
                JoinType::Semi,
                JoinType::Anti,
                JoinType::Mark,
            ];
            for (probe, build) in sides
                .iter()
                .flat_map(|p| sides.iter().map(move |b| (*p, *b)))
            {
                for (join_type, keys) in types.iter().flat_map(|t| [(*t, &[0][..]), (*t, &[1, 0])])
                {
                    for by_row in [false, true] {
                        let meets: &dyn Fn(&Value, &Value) -> bool =
                            if by_row { &one_row } else { &equal };
                        let probes: Vec<&Value> = probe.iter().copied().flatten().collect();
                        let builds: Vec<&Value> = build.iter().copied().flatten().collect();
                        let met = |p: &Value| builds.iter().any(|b| meets(p, b));
                        let mut expected = Vec::new();
                        for (p, value) in (0_i64..).zip(&probes) {
                            let row = Some(p);
                            match join_type {
                                JoinType::Semi if met(value) => expected.push((row, None)),
                                JoinType::Anti if !met(value) => expected.push((row, None)),
                                JoinType::Semi | JoinType::Anti => {}
                                JoinType::Mark => {
                                    expected.push((row, Some(i64::from(met(value)))));
                                }
                                _ => {
                                    let pairs =
                                        (0_i64..).zip(&builds).filter(|(_, b)| meets(value, b));
                                    expected.extend(pairs.map(|(b, _)| (row, Some(b))));
                                    if matches!(join_type, JoinType::Left | JoinType::Full)
                                        && !met(value)
                                    {
                                        expected.push((row, None));
                                    }
                                }
                            }
                        }
                        if matches!(join_type, JoinType::Right | JoinType::Full) {
                            let alone = (0_i64..)
                                .zip(&builds)
                                .filter(|(_, b)| !probes.iter().any(|p| meets(p, b)));
                            expected.extend(alone.map(|(b, _)| (None, Some(b))));
                        }
                        expected.sort_unstable();

                        let columns = match join_type {
                            JoinType::Semi | JoinType::Anti => 3,
                            JoinType::Mark => 4,
                            _ => 6,
                        };
                        let mut join = HashJoinOperator::new(
                            Box::new(side(&[probe, probe])),
                            Box::new(side(&[build, build])),
                            keys.to_vec(),
                            keys.to_vec(),
                            join_type,
                            vec![LogicalType::Any; columns],
                        );
                        join = if by_row {
                            join.with_row_keys()
                        } else {
                            join.with_value_equality_keys()
                        };
                        let what = format!(
                            "{join_type:?}, keys {keys:?}, by row {by_row}: {probe:?} with {build:?}"
                        );
                        assert_eq!(places(&mut join), expected, "{what}");
                        join.reset();
                        assert_eq!(places(&mut join), expected, "{what}, again");
                    }
                }
            }
        }

        /// A key column that a side does not have is an error, by `=` and by row, alone and as the
        /// second of two.
        #[test]
        fn a_key_column_that_is_not_there_is_an_error() {
            let vector = [Value::Vector(vec![0.1_f32].into())];
            let chunks: [&[&[Value]]; 1] = [&[&vector]];
            for (probe_keys, build_keys) in [
                (vec![7], vec![0]),
                (vec![0], vec![7]),
                (vec![0, 7], vec![0, 1]),
                (vec![0, 1], vec![0, 7]),
            ] {
                for by_row in [false, true] {
                    let mut join = HashJoinOperator::new(
                        Box::new(side(&chunks)),
                        Box::new(side(&chunks)),
                        probe_keys.clone(),
                        build_keys.clone(),
                        JoinType::Inner,
                        vec![LogicalType::Any; 6],
                    );
                    join = if by_row {
                        join.with_row_keys()
                    } else {
                        join.with_value_equality_keys()
                    };
                    let error = join.next().unwrap_err();
                    assert!(
                        matches!(&error, OperatorError::ColumnNotFound(c) if c == "column 7"),
                        "{probe_keys:?}, {build_keys:?}, by row {by_row}: {error}"
                    );
                }
            }
        }

        /// Two lists that are one vector in 32 bits meet only while a vector is there: not in a
        /// run after the one with the vector, nor for a vector in a row that is not selected.
        #[test]
        fn lists_keep_their_own_keys_where_no_vector_is_met() {
            let short = [list(vec![Value::Float64(0.1)])];
            let long = [list(vec![Value::Float64(0.1_f32.into())])];
            let vector = [Value::Vector(vec![0.1_f32].into())];
            let runs = |keys: &'static str, first: Runs, second: Runs| {
                let mut join = HashJoinOperator::new(
                    Box::new(first),
                    Box::new(second),
                    vec![0],
                    vec![0],
                    JoinType::Inner,
                    vec![LogicalType::Any; 6],
                )
                .with_value_equality_keys();
                let met = places(&mut join).len();
                join.reset();
                (keys, met, places(&mut join).len())
            };
            let with: [&[&[Value]]; 2] = [&[&short, &vector], &[&short]];
            let without: [&[&[Value]]; 2] = [&[&long], &[&long]];
            // The probe rows before the vector were looked up by then.
            assert_eq!(runs("probe", side(&with), side(&without)), ("probe", 1, 0));
            assert_eq!(runs("build", side(&without), side(&with)), ("build", 2, 0));

            let both = [short[0].clone(), vector[0].clone()];
            let hidden = || {
                let mut side = side(&[&[&both]]);
                let chunk = &mut side.0[0][0];
                chunk.set_selection(
                    crate::execution::selection::SelectionVector::from_predicate(2, |row| row == 0),
                );
                side
            };
            let long: [&[&[Value]]; 1] = [&[&long]];
            assert_eq!(runs("hidden", hidden(), side(&long)), ("hidden", 0, 0));
            assert_eq!(runs("hidden", side(&long), hidden()), ("hidden", 0, 0));
        }

        /// 5 meets 5.0 and no string, '5' and '5.0' included (GA04): the keys
        /// pick the candidates, each probe row with its build rows in build
        /// order. NULL meets nothing.
        #[test]
        fn a_join_on_value_equality_keys_pairs_candidates_in_order() {
            let probe = [Value::Int64(5), Value::Null, Value::Int64(7)];
            let build = [
                Value::Float64(5.0),
                Value::from("5"),
                Value::Null,
                Value::from("5.0"),
                Value::Int64(7),
                Value::from("x"),
            ];
            assert_eq!(
                joined(&probe, &build),
                [
                    (Value::Int64(5), Value::Float64(5.0)),
                    (Value::Int64(7), Value::Int64(7)),
                ]
            );
        }

        /// A probe side that must not be read.
        struct Unread;

        impl Operator for Unread {
            fn next(&mut self) -> OperatorResult {
                panic!("the probe side was read")
            }

            fn reset(&mut self) {}

            fn name(&self) -> &'static str {
                "Unread"
            }

            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
                self
            }
        }

        /// Without a build row to meet, or with only NULL keys, an inner join
        /// on value-equality keys ends without reading its probe side.
        #[test]
        fn an_empty_build_side_ends_the_join_unprobed() {
            for build in [
                Vec::new(),
                vec![values_chunk(&[]), values_chunk(&[Value::Null, Value::Null])],
            ] {
                let mut join = HashJoinOperator::new(
                    Box::new(Unread),
                    Box::new(MockOperator::new(build)),
                    vec![0],
                    vec![0],
                    JoinType::Inner,
                    vec![LogicalType::Any, LogicalType::Any],
                )
                .with_value_equality_keys();
                assert!(join.next().unwrap().is_none());
                assert!(join.next().unwrap().is_none());
            }
        }

        /// A NULL in any key column of a row matches nothing, on either side.
        #[test]
        fn a_null_in_any_key_column_matches_nothing() {
            let pairs = |values: &[[Value; 2]]| {
                let mut builder = DataChunkBuilder::new(&[LogicalType::Any, LogicalType::Any]);
                for row in values {
                    for (column, value) in row.iter().enumerate() {
                        builder
                            .column_mut(column)
                            .unwrap()
                            .push_value(value.clone());
                    }
                    builder.advance_row();
                }
                MockOperator::new(vec![builder.finish()])
            };
            let probe = pairs(&[
                [Value::Int64(1), Value::Null],
                [Value::Int64(1), Value::Int64(2)],
            ]);
            let build = pairs(&[
                [Value::Int64(1), Value::Null],
                [Value::Float64(1.0), Value::Float64(2.0)],
                [Value::Null, Value::Int64(2)],
            ]);
            let mut join = HashJoinOperator::new(
                Box::new(probe),
                Box::new(build),
                vec![0, 1],
                vec![0, 1],
                JoinType::Inner,
                vec![LogicalType::Any; 4],
            )
            .with_value_equality_keys();
            let mut rows = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    rows.push(
                        (0..4)
                            .map(|column| chunk.column(column).unwrap().get_value(row).unwrap())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            assert_eq!(
                rows,
                [vec![
                    Value::Int64(1),
                    Value::Int64(2),
                    Value::Float64(1.0),
                    Value::Float64(2.0)
                ]]
            );
        }
    }

    /// A probe side that "writes" one unit per chunk it returns: three
    /// chunks of one row each, holding 1, 2 and 3.
    struct WritingProbe {
        written: std::sync::Arc<std::sync::atomic::AtomicI64>,
        position: i64,
    }

    impl Operator for WritingProbe {
        fn next(&mut self) -> OperatorResult {
            if self.position == 3 {
                return Ok(None);
            }
            self.position += 1;
            self.written
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(Some(create_int_chunk(&[self.position])))
        }

        fn reset(&mut self) {
            self.position = 0;
        }

        fn name(&self) -> &'static str {
            "WritingProbe"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// A build side of one row: what the probe side wrote when it was read.
    struct ReadingBuild {
        written: std::sync::Arc<std::sync::atomic::AtomicI64>,
        done: bool,
    }

    impl Operator for ReadingBuild {
        fn next(&mut self) -> OperatorResult {
            if self.done {
                return Ok(None);
            }
            self.done = true;
            Ok(Some(create_int_chunk(&[self
                .written
                .load(std::sync::atomic::Ordering::SeqCst)])))
        }

        fn reset(&mut self) {
            self.done = false;
        }

        fn name(&self) -> &'static str {
            "ReadingBuild"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// With the probe side read first, the build side sees all of what the
    /// probe side wrote; without, it is read before the probe side writes
    /// anything. A left join on no keys pairs each probe row with the build
    /// row; after a reset, the probe side is read first again.
    #[test]
    fn reading_the_probe_side_first_shows_the_build_side_all_its_writes() {
        let join = |probe_first: bool| {
            let written = std::sync::Arc::new(std::sync::atomic::AtomicI64::new(0));
            let join = HashJoinOperator::new(
                Box::new(WritingProbe {
                    written: std::sync::Arc::clone(&written),
                    position: 0,
                }),
                Box::new(ReadingBuild {
                    written,
                    done: false,
                }),
                vec![],
                vec![],
                JoinType::Left,
                vec![LogicalType::Int64, LogicalType::Int64],
            );
            if probe_first {
                join.with_probe_first()
            } else {
                join
            }
        };
        let pairs = |join: &mut HashJoinOperator| {
            let mut rows = Vec::new();
            while let Some(chunk) = join.next().unwrap() {
                for row in chunk.selected_indices() {
                    rows.push((
                        chunk.column(0).unwrap().get_int64(row).unwrap(),
                        chunk.column(1).unwrap().get_int64(row).unwrap(),
                    ));
                }
            }
            rows
        };

        assert_eq!(pairs(&mut join(false)), [(1, 0), (2, 0), (3, 0)]);

        let mut first = join(true);
        assert_eq!(pairs(&mut first), [(1, 3), (2, 3), (3, 3)]);
        first.reset();
        assert_eq!(
            pairs(&mut first),
            [(1, 6), (2, 6), (3, 6)],
            "a reset reads the probe side first again"
        );
    }
}
