//! Shared value comparison and conversion utilities.
//!
//! Used by pull-based and push-based aggregate, filter, and sort operators
//! to avoid duplicating comparison logic across six different files.

use std::cmp::Ordering;
use std::collections::HashMap;

use grafeo_common::types::{TemporalComparison, Value};

use super::sort::{NullOrder, SortDirection};

/// Converts a value to `f64` for numeric aggregations.
///
/// Supports RDF values stored as strings by attempting numeric parsing.
pub fn value_to_f64(value: &Value) -> Option<f64> {
    match value {
        Value::Int64(i) => Some(*i as f64),
        Value::Float64(f) => Some(*f),
        Value::Decimal(d) => Some(d.to_f64()),
        // RDF stores numeric literals as strings - try to parse them
        Value::String(s) => s.parse::<f64>().ok(),
        _ => None,
    }
}

/// Compares two values with partial ordering (returns `None` for incomparable types): numbers by
/// value, a decimal among them (see [`Value::compare_decimal`]).
pub fn compare_values(a: &Value, b: &Value) -> Option<Ordering> {
    grafeo_common::work::count(grafeo_common::work::Work::ValueCompare, 1);
    match (a, b) {
        (Value::Decimal(_), _) | (_, Value::Decimal(_)) => a.compare_decimal(b),
        (Value::Int64(a), Value::Int64(b)) => Some(a.cmp(b)),
        (Value::Float64(a), Value::Float64(b)) => a.partial_cmp(b),
        (Value::String(a), Value::String(b)) => {
            // Try numeric comparison first if both look like numbers
            if let (Ok(a_num), Ok(b_num)) = (a.parse::<f64>(), b.parse::<f64>()) {
                a_num.partial_cmp(&b_num)
            } else {
                Some(a.cmp(b))
            }
        }
        (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
        (Value::Int64(a), Value::Float64(b)) => partial_cmp_int_float(*a, *b),
        (Value::Float64(a), Value::Int64(b)) => {
            partial_cmp_int_float(*b, *a).map(Ordering::reverse)
        }
        (Value::Timestamp(a), Value::Timestamp(b)) => Some(a.cmp(b)),
        (Value::Date(a), Value::Date(b)) => Some(a.cmp(b)),
        (Value::Time(a), Value::Time(b)) => Some(a.cmp(b)),
        // Zoned datetimes, also against a timestamp: by their instant.
        _ => a.compare_instants(b),
    }
}

/// Compares two values for `ORDER BY`: a total order over every value, the
/// orderability of openCypher.
///
/// Values of different types order by type, ascending: maps, nodes, edges,
/// lists, paths, vectors, zoned datetimes, datetimes, dates, zoned times, local
/// times, durations, bytes, strings, booleans, counters, RDF terms, points, numbers,
/// then null. A sort key's own nulls do not get here: they go first or last as its
/// `NULLS FIRST` / `NULLS LAST` says (see [`compare_sort_values`]); null
/// inside a list or map is larger than any other value.
///
/// Within a type: numbers numerically, integers and floats exactly, decimals
/// exactly with integers and by a float's decimal with floats, with NaN
/// after positive infinity; strings by code point; `false` before `true`;
/// temporal values in time order; durations by months, then days, then
/// nanoseconds; nodes and edges by id; lists and paths element by element, a
/// prefix first; maps by size, then their keys, then their values; vectors and bytes element by
/// element; counters by their value; RDF terms in SPARQL order (see
/// [`sparql_order`](grafeo_common::types::sparql_order)); points by SRID,
/// then x, y and z.
#[must_use]
pub fn compare_values_total(a: &Value, b: &Value) -> Ordering {
    grafeo_common::work::count(grafeo_common::work::Work::ValueCompare, 1);
    let by_type = type_rank(a).cmp(&type_rank(b));
    if by_type.is_ne() {
        return by_type;
    }
    if let Some((a, b)) = sequences(a, b) {
        return compare_sequences(a, b);
    }
    match (a, b) {
        (Value::Bool(a), Value::Bool(b)) => a.cmp(b),
        // A decimal among the numbers; NaN after every decimal.
        (Value::Decimal(_), Value::Float64(f)) if f.is_nan() => Ordering::Less,
        (Value::Float64(f), Value::Decimal(_)) if f.is_nan() => Ordering::Greater,
        (Value::Decimal(_), _) | (_, Value::Decimal(_)) => {
            a.compare_decimal(b).unwrap_or(Ordering::Equal)
        }
        (Value::Int64(a), Value::Int64(b)) => a.cmp(b),
        (Value::Float64(a), Value::Float64(b)) => compare_floats(*a, *b),
        (Value::Int64(a), Value::Float64(b)) => compare_int_float(*a, *b),
        (Value::Float64(a), Value::Int64(b)) => compare_int_float(*b, *a).reverse(),
        (Value::String(a), Value::String(b)) => a.cmp(b),
        (Value::Bytes(a), Value::Bytes(b)) => a.cmp(b),
        (Value::Timestamp(a), Value::Timestamp(b)) => a.cmp(b),
        (Value::Date(a), Value::Date(b)) => a.cmp(b),
        (Value::Time(a), Value::Time(b)) => a.cmp(b),
        (Value::ZonedDatetime(a), Value::ZonedDatetime(b)) => a.cmp(b),
        (Value::Duration(a), Value::Duration(b)) => {
            (a.months(), a.days(), a.nanos()).cmp(&(b.months(), b.days(), b.nanos()))
        }
        (Value::Map(a), Value::Map(b)) => a
            .len()
            .cmp(&b.len())
            .then_with(|| a.keys().cmp(b.keys()))
            .then_with(|| compare_sequences(a.values(), b.values())),
        (Value::Vector(a), Value::Vector(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| compare_floats(f64::from(*x), f64::from(*y)))
            .find(|order| order.is_ne())
            .unwrap_or_else(|| a.len().cmp(&b.len())),
        (Value::GCounter(_) | Value::OnCounter { .. }, _) => {
            counter_value(a).cmp(&counter_value(b))
        }
        (Value::RdfTerm(a), Value::RdfTerm(b)) => grafeo_common::types::sparql_order(a, b),
        (Value::NodeRef(a), Value::NodeRef(b)) => a.cmp(b),
        (Value::EdgeRef(a), Value::EdgeRef(b)) => a.cmp(b),
        (Value::Point(a), Value::Point(b)) => a.cmp(b),
        // Values of the same rank not matched above are equal: nulls, and
        // values of a type added later.
        _ => Ordering::Equal,
    }
}

/// Whether `a` and `b` are of two kinds, which `=` keeps apart and `<` orders by each
/// language's rule: numbers are one kind, and a zoned and a local datetime or time are one too,
/// compared as the statement's temporal mode reads them. A list and a vector are not two kinds
/// either: a vector equals the list of its numbers (see [`values_equal`]). A null is of no kind. A
/// node and the integer its id is are of two kinds.
#[must_use]
pub fn of_two_kinds(a: &Value, b: &Value) -> bool {
    let sequence = |kind: u8| matches!(kind, LIST_RANK | VECTOR_RANK);
    matches!(
        (kind_of(a), kind_of(b)),
        (Some(a), Some(b)) if a != b && !(sequence(a) && sequence(b))
    )
}

/// The kind of `value` that `=` keeps apart from the others (see [`of_two_kinds`]): its type's
/// place in the order across types, a zoned and a local datetime one kind, and a zoned and a local
/// time one; `None` for a null.
fn kind_of(value: &Value) -> Option<u8> {
    match type_rank(value) {
        NULL_RANK => None,
        LOCAL_DATETIME_RANK => Some(ZONED_DATETIME_RANK),
        LOCAL_TIME_RANK => Some(ZONED_TIME_RANK),
        rank => Some(rank),
    }
}

/// A set of the kinds `=` keeps apart (see [`of_two_kinds`]), small enough to keep in one word: a
/// structure that answers equalities keeps the kinds it has held, so a statement whose `=` raises
/// across kinds reads it only when the probe's kind is the only one there.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ValueKinds(u32);

impl ValueKinds {
    /// Numbers: integers, floats and decimals, one kind.
    pub const NUMBERS: Self = Self(1 << NUMBER_RANK);
    /// Strings.
    pub const STRINGS: Self = Self(1 << STRING_RANK);
    /// Lists.
    pub const LISTS: Self = Self(1 << LIST_RANK);

    /// The kind of `value`; no kind for a null.
    #[must_use]
    pub fn of(value: &Value) -> Self {
        kind_of(value).map_or(Self(0), |kind| Self(1 << kind))
    }

    /// The kinds of both.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether it holds exactly one kind.
    #[must_use]
    pub const fn is_one(self) -> bool {
        self.0.is_power_of_two()
    }

    /// Its kinds, and those `=` compares with them (see [`of_two_kinds`]): with lists, vectors, and
    /// the other way round. A column keeps the two apart, for `<` does not order them.
    #[must_use]
    pub const fn comparable(self) -> Self {
        const SEQUENCES: u32 = 1 << LIST_RANK | 1 << VECTOR_RANK;
        if self.0 & SEQUENCES == 0 {
            self
        } else {
            Self(self.0 | SEQUENCES)
        }
    }

    /// Whether it holds no kind but those of `other`.
    #[must_use]
    pub const fn within(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// Its bits, which [`from_bits`](Self::from_bits) reads back: a set kept in an atomic word.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// The set of [`bits`](Self::bits).
    #[must_use]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// The word a database file holds for it: a bit per kind, by the kind's
    /// place in [`KINDS_ON_FILE`]. `None` when a kind has no place there.
    pub(crate) fn to_file(self) -> Option<u32> {
        let (mut word, mut left) = (0, self.0);
        for (bit, kind) in KINDS_ON_FILE.iter().enumerate() {
            if left & (1 << kind) != 0 {
                word |= 1 << bit;
                left &= !(1 << kind);
            }
        }
        (left == 0).then_some(word)
    }

    /// The set of a word [`to_file`](Self::to_file) gave; `None` for a bit
    /// this version has no kind for.
    pub(crate) fn from_file(word: u32) -> Option<Self> {
        if word >> KINDS_ON_FILE.len() != 0 {
            return None;
        }
        let kinds = KINDS_ON_FILE.iter().enumerate();
        Some(Self(
            kinds
                .filter(|(bit, _)| word & (1 << bit) != 0)
                .fold(0, |bits, (_, kind)| bits | (1 << kind)),
        ))
    }
}

/// The kinds by the bit a database file has for each: part of the file
/// format, so a kind keeps its place here whatever its place in the order
/// across types becomes, and a new one goes at the end.
const KINDS_ON_FILE: [u8; 17] = [
    NUMBER_RANK,
    STRING_RANK,
    BOOL_RANK,
    DATE_RANK,
    ZONED_DATETIME_RANK,
    ZONED_TIME_RANK,
    DURATION_RANK,
    BYTES_RANK,
    LIST_RANK,
    MAP_RANK,
    VECTOR_RANK,
    PATH_RANK,
    NODE_RANK,
    EDGE_RANK,
    COUNTER_RANK,
    RDF_TERM_RANK,
    POINT_RANK,
];

/// What `=` gives two values of two kinds (see [`of_two_kinds`]): a comparison rule, which each
/// statement's language picks, as [`AcrossKinds`] is `<`'s.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EqualAcrossKinds {
    /// False (ISO GQL, openCypher).
    #[default]
    False,
    /// The error values not comparable (22G04): SQL's comparands must be comparable (SQL/PGQ,
    /// ISO/IEC 9075-2 8.2 Syntax Rule 3). An answer must not depend on the plan, so a structure
    /// answers such an equality only when it holds no value of another kind than the probe's.
    Raises,
}

impl EqualAcrossKinds {
    /// The rule of a statement in `language`.
    #[must_use]
    pub const fn of(language: grafeo_common::types::StatementLanguage) -> Self {
        match language {
            grafeo_common::types::StatementLanguage::SqlPgq => Self::Raises,
            _ => Self::False,
        }
    }
}

/// How `<` orders two values of two kinds (see [`of_two_kinds`]): a comparison rule, which each
/// statement's language picks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcrossKinds {
    /// By the order across kinds that ORDER BY, `min` and `max` use (ISO GQL).
    Ordered,
    /// Not at all: the comparison is unknown (openCypher).
    Apart,
}

/// The order of two values of two kinds (see [`of_two_kinds`]) by `across`; `None`: unordered,
/// and for two values of one kind, which their kind's own order compares.
#[must_use]
pub fn order_beyond_kind(a: &Value, b: &Value, across: AcrossKinds) -> Option<Ordering> {
    match across {
        AcrossKinds::Ordered if of_two_kinds(a, b) => Some(compare_values_total(a, b)),
        _ => None,
    }
}

/// Where a walk of two sequences ends (see [`walk_elements`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Walk<R> {
    /// At a pair of elements that are not the same, with the answer the walk's caller gave it.
    Decided(R),
    /// Past the end of one: no pair differed, so the lengths decide, a prefix the lesser.
    Lengths(Ordering),
}

/// Walks two sequences element by element to the first pair `decide` answers (`Some`; `None`
/// passes a pair as the same), or else to the end of the shorter: the one walk by which `<`,
/// `<=`, `>`, `>=` and ORDER BY compare two lists, and two paths (ISO/IEC 39075 19.3 General Rule
/// 2 b iv: a path compares as its list of elements), so they cannot disagree.
pub fn walk_elements<'a, R>(
    a: impl IntoIterator<Item = &'a Value>,
    b: impl IntoIterator<Item = &'a Value>,
    mut decide: impl FnMut(&'a Value, &'a Value) -> Option<R>,
) -> Walk<R> {
    let mut b = b.into_iter();
    for x in a {
        let Some(y) = b.next() else {
            return Walk::Lengths(Ordering::Greater);
        };
        if let Some(answer) = decide(x, y) {
            return Walk::Decided(answer);
        }
    }
    Walk::Lengths(if b.next().is_some() {
        Ordering::Less
    } else {
        Ordering::Equal
    })
}

/// The elements of two lists, or of two paths (their nodes and edges alternating from the first
/// node), which [`walk_elements`] walks; `None` for any other pair.
#[must_use]
pub fn sequences<'a>(
    a: &'a Value,
    b: &'a Value,
) -> Option<(
    impl Iterator<Item = &'a Value> + use<'a>,
    impl Iterator<Item = &'a Value> + use<'a>,
)> {
    match (a, b) {
        (Value::List(a), Value::List(b)) => Some((path_elements(a, &[]), path_elements(b, &[]))),
        (
            Value::Path {
                nodes: a_nodes,
                edges: a_edges,
            },
            Value::Path {
                nodes: b_nodes,
                edges: b_edges,
            },
        ) => Some((
            path_elements(a_nodes, a_edges),
            path_elements(b_nodes, b_edges),
        )),
        _ => None,
    }
}

/// The places in the order across types.
const MAP_RANK: u8 = 0;
const NODE_RANK: u8 = 1;
const EDGE_RANK: u8 = 2;
const LIST_RANK: u8 = 3;
const PATH_RANK: u8 = 4;
const VECTOR_RANK: u8 = 5;
const ZONED_DATETIME_RANK: u8 = 6;
const LOCAL_DATETIME_RANK: u8 = 7;
const DATE_RANK: u8 = 8;
const ZONED_TIME_RANK: u8 = 9;
const LOCAL_TIME_RANK: u8 = 10;
const DURATION_RANK: u8 = 11;
const BYTES_RANK: u8 = 12;
const STRING_RANK: u8 = 13;
const BOOL_RANK: u8 = 14;
const COUNTER_RANK: u8 = 15;
const RDF_TERM_RANK: u8 = 16;
const POINT_RANK: u8 = 17;
const NUMBER_RANK: u8 = 18;
const NULL_RANK: u8 = 19;

/// The position of a value's type in the order across types.
fn type_rank(value: &Value) -> u8 {
    match value {
        Value::Map(_) => MAP_RANK,
        Value::NodeRef(_) => NODE_RANK,
        Value::EdgeRef(_) => EDGE_RANK,
        Value::List(_) => LIST_RANK,
        Value::Path { .. } => PATH_RANK,
        Value::Vector(_) => VECTOR_RANK,
        Value::ZonedDatetime(_) => ZONED_DATETIME_RANK,
        Value::Timestamp(_) => LOCAL_DATETIME_RANK,
        Value::Date(_) => DATE_RANK,
        Value::Time(time) if time.offset_seconds().is_some() => ZONED_TIME_RANK,
        Value::Time(_) => LOCAL_TIME_RANK,
        Value::Duration(_) => DURATION_RANK,
        Value::Bytes(_) => BYTES_RANK,
        Value::String(_) => STRING_RANK,
        Value::Bool(_) => BOOL_RANK,
        Value::GCounter(_) | Value::OnCounter { .. } => COUNTER_RANK,
        Value::Int64(_) | Value::Float64(_) | Value::Decimal(_) => NUMBER_RANK,
        Value::Null => NULL_RANK,
        // RDF terms: SPARQL results order them among themselves; next to other
        // types they take the place openCypher leaves for types it does not define.
        Value::RdfTerm(_) => RDF_TERM_RANK,
        // Points: after every kind openCypher orders but the numbers, which
        // keep its tail of numbers, then null.
        Value::Point(_) => POINT_RANK,
        // A type added later goes before the numbers: openCypher keeps types
        // it does not define out from after them.
        _ => RDF_TERM_RANK,
    }
}

/// Compares two floats numerically, with NaN after every other number and
/// equal to itself; `-0.0` equals `0.0`. A total order, so floats can be
/// sorted with it (`partial_cmp` with NaN as equal is not: a sort may panic).
/// The text of a float in a string: Rust's, except the infinities, which are
/// `Infinity` and `-Infinity` (the openCypher spelling, as `NaN` is; Rust
/// writes `inf`).
#[must_use]
pub(crate) fn float_text(f: f64) -> String {
    if f.is_infinite() {
        if f.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        }
        .to_string()
    } else {
        f.to_string()
    }
}

pub(crate) fn compare_floats(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        // Without NaN, `partial_cmp` always has an answer.
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// Whether `=` finds an integer equal to a float: exactly, as
/// `compare_int_float` orders them, so `2^53 + 1` does not equal the float
/// `2^53`. NaN equals no integer.
#[must_use]
pub fn int_equals_float(int: i64, float: f64) -> bool {
    compare_int_float(int, float).is_eq()
}

/// The query's `=` of two values, with `temporal` as the statement reads a
/// zoned against a local datetime or time (ISO/IEC 39075 19.3 General Rule 2):
/// `Some(true)`, `Some(false)`, or `None` for Unknown. A null operand is
/// Unknown. Two lists, maps or paths are False when their lengths or field
/// names differ, else False when a pair of items is, else Unknown when a pair
/// is, else True: `[null] = [null]` and `[1] = [null]` are Unknown,
/// `[1, 2] = [null, 3]` is False. Other values compare by [`values_equal`].
#[must_use]
pub fn equals(left: &Value, right: &Value, temporal: TemporalComparison) -> Option<bool> {
    let all = |pairs: &mut dyn Iterator<Item = (&Value, &Value)>| {
        let mut unknown = false;
        for (left, right) in pairs {
            match equals(left, right, temporal) {
                Some(false) => return Some(false),
                None => unknown = true,
                Some(true) => {}
            }
        }
        (!unknown).then_some(true)
    };
    match (left, right) {
        (Value::Null, _) | (_, Value::Null) => None,
        (Value::List(a), Value::List(b)) => {
            if a.len() == b.len() {
                all(&mut a.iter().zip(b.iter()))
            } else {
                Some(false)
            }
        }
        (Value::Map(a), Value::Map(b)) => {
            if a.len() == b.len() && a.keys().zip(b.keys()).all(|(x, y)| x == y) {
                all(&mut a.values().zip(b.values()))
            } else {
                Some(false)
            }
        }
        (
            Value::Path {
                nodes: n1,
                edges: e1,
            },
            Value::Path {
                nodes: n2,
                edges: e2,
            },
        ) => {
            if n1.len() == n2.len() && e1.len() == e2.len() {
                all(&mut n1.iter().zip(n2.iter()).chain(e1.iter().zip(e2.iter())))
            } else {
                Some(false)
            }
        }
        _ => Some(values_equal(left, right, temporal)),
    }
}

/// Whether `value` is a null or holds one at any depth: `=` is never True for
/// it, so a join, `IN` and an index lookup find nothing for it.
#[must_use]
pub fn holds_null(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::List(items) => items.iter().any(holds_null),
        Value::Map(map) => map.values().any(holds_null),
        Value::Path { nodes, edges } => nodes.iter().chain(edges.iter()).any(holds_null),
        _ => false,
    }
}

/// Whether `value` is a NaN or holds one at any depth, a vector's item too: `=` finds a NaN
/// equal to nothing, so an index lookup finds at most the same bits, where the grouping form
/// (UNIQUE, NODE KEY, `GROUP BY`) takes every NaN, of either sign and any payload, as one.
#[must_use]
pub fn holds_nan(value: &Value) -> bool {
    match value {
        Value::Float64(float) => float.is_nan(),
        Value::Vector(items) => items.iter().any(|item| item.is_nan()),
        Value::List(items) => items.iter().any(holds_nan),
        Value::Map(map) => map.values().any(holds_nan),
        Value::Path { nodes, edges } => nodes.iter().chain(edges.iter()).any(holds_nan),
        _ => false,
    }
}

/// Whether `value` is a vector or holds one at any depth: `=` may then find it equal to a value
/// with a list of numbers in its place (see [`values_equal`]).
#[must_use]
pub fn holds_vector(value: &Value) -> bool {
    match value {
        Value::Vector(_) => true,
        Value::List(items) => items.iter().any(holds_vector),
        Value::Map(map) => map.values().any(holds_vector),
        _ => false,
    }
}

/// Whether two values are equal with nulls not distinct, at the top and
/// inside a list or map: the leaf of [`equals`], which decides Unknown above
/// it, with `temporal` as there.
///
/// Numbers compare by value (`5 = 5.0`, a decimal too). Two values of
/// different kinds are never equal (ISO/IEC 39075 19.3, and openCypher): a
/// string is not the number it spells (`'5' = 5` is false). Two strings, and
/// the other values, compare as themselves; lists, maps and paths element by
/// element. A list of numbers equals the vector it would be stored as (see
/// [`Value::list_as_vector`]), so an embedding is found by the list it was
/// written from.
///
/// `MaybeEqual`'s probes (`graph/rowgroup/index/property.rs`), the values an
/// index or a column read may find equal, and the index's key of a list, a map
/// or a vector (`graph/rowgroup/index/value_key.rs`) restate these rules without
/// building a comparison per value, and must change with them.
#[must_use]
pub fn values_equal(left: &Value, right: &Value, temporal: TemporalComparison) -> bool {
    let equal = |left: &Value, right: &Value| values_equal(left, right, temporal);
    match (left, right) {
        (Value::Null, Value::Null) => true,
        (Value::Decimal(_), _) | (_, Value::Decimal(_)) => {
            left.compare_decimal(right) == Some(Ordering::Equal)
        }
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int64(a), Value::Int64(b)) => a == b,
        // IEEE: NaN equals nothing, -0.0 equals 0.0.
        (Value::Float64(a), Value::Float64(b)) => a == b,
        (Value::String(a), Value::String(b)) => a == b,
        (Value::Int64(a), Value::Float64(b)) | (Value::Float64(b), Value::Int64(a)) => {
            int_equals_float(*a, *b)
        }
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| equal(x, y))
        }
        (Value::List(list), Value::Vector(vector)) | (Value::Vector(vector), Value::List(list)) => {
            list.len() == vector.len()
                && list
                    .iter()
                    .zip(vector.iter())
                    .all(|(item, component)| item.as_vector_component() == Some(*component))
        }
        (Value::Map(a), Value::Map(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|((k1, v1), (k2, v2))| k1 == k2 && equal(v1, v2))
        }
        (
            Value::Path {
                nodes: n1,
                edges: e1,
            },
            Value::Path {
                nodes: n2,
                edges: e2,
            },
        ) => {
            n1.len() == n2.len()
                && e1.len() == e2.len()
                && n1.iter().zip(n2.iter()).all(|(a, b)| equal(a, b))
                && e1.iter().zip(e2.iter()).all(|(a, b)| equal(a, b))
        }
        // A zoned and a local datetime or time: as the query's language
        // reads them, as `<` and `>` compare them (see
        // `TemporalComparison`).
        _ if TemporalComparison::is_mixed_pair(left, right) => temporal
            .compare_mixed(left, right)
            .is_some_and(Ordering::is_eq),
        // Temporal values, bytes, vectors and the rest: the same variant
        // with the same value (zoned datetimes compare by instant). This
        // used to be `false`, so `date('2024-01-01') = date('2024-01-01')`
        // was false.
        _ => left == right,
    }
}

/// The order of an integer and a float for `<`, `<=`, `>` and `>=`: exact, as
/// `compare_int_float` orders them (`2^53 + 1` is above the float `2^53`),
/// and `None` for NaN, which is neither less nor greater.
#[must_use]
pub fn partial_cmp_int_float(int: i64, float: f64) -> Option<Ordering> {
    (!float.is_nan()).then(|| compare_int_float(int, float))
}

/// Compares an integer with a float exactly. Converting the integer to a
/// float rounds above 2^53, which would make `2^53 + 1` equal to the float
/// `2^53` while the integers `2^53` and `2^53 + 1` differ. NaN is after every
/// integer.
fn compare_int_float(int: i64, float: f64) -> Ordering {
    // 2^63, the smallest float above every i64.
    const BEYOND_I64: f64 = 9_223_372_036_854_775_808.0;
    if float.is_nan() || float >= BEYOND_I64 {
        return Ordering::Less;
    }
    if float < -BEYOND_I64 {
        return Ordering::Greater;
    }
    let whole = float.trunc();
    #[allow(
        clippy::cast_possible_truncation,
        reason = "`whole` is an integer in [-2^63, 2^63), checked above, so the cast is exact"
    )]
    let whole_int = whole as i64;
    // On the same whole part, the float's fraction decides.
    int.cmp(&whole_int)
        .then_with(|| whole.partial_cmp(&float).unwrap_or(Ordering::Equal))
}

/// Compares two sequences element by element in the total order; a prefix comes first.
fn compare_sequences<'a>(
    a: impl IntoIterator<Item = &'a Value>,
    b: impl IntoIterator<Item = &'a Value>,
) -> Ordering {
    match walk_elements(a, b, |x, y| {
        let order = compare_values_total(x, y);
        order.is_ne().then_some(order)
    }) {
        Walk::Decided(order) | Walk::Lengths(order) => order,
    }
}

/// The nodes and edges of a path, alternating from its first node; a list's items with no edges.
fn path_elements<'a>(nodes: &'a [Value], edges: &'a [Value]) -> impl Iterator<Item = &'a Value> {
    nodes
        .iter()
        .enumerate()
        .flat_map(move |(index, node)| std::iter::once(node).chain(edges.get(index)))
}

/// The value of a counter.
fn counter_value(value: &Value) -> i128 {
    let total = |counts: &HashMap<String, u64>| {
        i128::try_from(
            counts
                .values()
                .map(|&count| u128::from(count))
                .sum::<u128>(),
        )
        .unwrap_or(i128::MAX)
    };
    match value {
        Value::GCounter(counts) => total(counts),
        Value::OnCounter { pos, neg } => total(pos).saturating_sub(total(neg)),
        _ => 0,
    }
}

/// Orders the values of one sort key: nulls (and missing values) first or
/// last as `null_order` says, in either direction, and the other values by
/// [`compare_values_total`] in `direction`.
///
/// Used by the sort and top-K operators for `ORDER BY ... [ASC | DESC]
/// [NULLS FIRST | NULLS LAST]`.
#[must_use]
pub fn compare_sort_values(
    a: Option<&Value>,
    b: Option<&Value>,
    direction: SortDirection,
    null_order: NullOrder,
) -> Ordering {
    order_by(
        a,
        b,
        direction == SortDirection::Descending,
        null_order == NullOrder::NullsFirst,
    )
}

/// [`compare_sort_values`] with the direction and the null order as flags, for
/// the sorts that have sort keys of their own.
pub(crate) fn order_by(
    a: Option<&Value>,
    b: Option<&Value>,
    descending: bool,
    nulls_first: bool,
) -> Ordering {
    let nulls = if nulls_first {
        Ordering::Less
    } else {
        Ordering::Greater
    };
    match (
        a.filter(|value| !value.is_null()),
        b.filter(|value| !value.is_null()),
    ) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => nulls,
        (Some(_), None) => nulls.reverse(),
        (Some(a), Some(b)) => {
            let order = compare_values_total(a, b);
            if descending { order.reverse() } else { order }
        }
    }
}

/// [`compare_sort_values`] with both values read as `temporal` reads them
/// (see [`order_by_under`]).
pub(crate) fn compare_sort_values_under(
    a: Option<&Value>,
    b: Option<&Value>,
    direction: SortDirection,
    null_order: NullOrder,
    temporal: TemporalComparison,
) -> Ordering {
    order_by_under(
        a,
        b,
        direction == SortDirection::Descending,
        null_order == NullOrder::NullsFirst,
        temporal,
    )
}

/// [`order_by`] with both values read as `temporal` reads them (see
/// [`TemporalComparison::normalize`]): under the reading of GQL and SQL/PGQ a
/// local datetime sorts among zoned datetimes by its instant at the session
/// offset, as `<` orders them. The sorted values themselves do not change.
pub(crate) fn order_by_under(
    a: Option<&Value>,
    b: Option<&Value>,
    descending: bool,
    nulls_first: bool,
    temporal: TemporalComparison,
) -> Ordering {
    let a = a.map(|value| temporal.normalize(value));
    let b = b.map(|value| temporal.normalize(value));
    order_by(a.as_deref(), b.as_deref(), descending, nulls_first)
}

/// `value` as `temporal` reads it (see [`TemporalComparison::normalize`]),
/// without a copy when the reading leaves it as it is.
pub(crate) fn normalized(value: Value, temporal: TemporalComparison) -> Value {
    let changed = match temporal.normalize(&value) {
        std::borrow::Cow::Owned(changed) => Some(changed),
        std::borrow::Cow::Borrowed(_) => None,
    };
    changed.unwrap_or(value)
}

/// Returns `true` if `new` is less than `current` in the order of ORDER BY
/// ([`compare_values_total`]), as MIN compares values of every type.
///
/// Returns `true` when `current` is `None` (first value always wins).
pub fn is_less_than(current: &Option<Value>, new: &Value) -> bool {
    current
        .as_ref()
        .is_none_or(|current| compare_values_total(new, current).is_lt())
}

/// Returns `true` if `new` is greater than `current` in the order of ORDER
/// BY ([`compare_values_total`]), as MAX compares values of every type.
///
/// Returns `true` when `current` is `None` (first value always wins).
pub fn is_greater_than(current: &Option<Value>, new: &Value) -> bool {
    current
        .as_ref()
        .is_none_or(|current| compare_values_total(new, current).is_gt())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use grafeo_common::types::{
        Date, Duration, EdgeId, NodeId, PropertyKey, Time, Timestamp, ZonedDatetime,
    };

    use super::*;

    /// #907 (reported by Threadwise): numbers compare by their numerical value
    /// across integer, float and decimal, so the comparison is a total order
    /// and equal values share a group key and its hash. A whole float from 2^53
    /// on must take its exact value, not its shortest text, or the order has a
    /// cycle: float 2^60 is less than integer 2^60+1, yet by its text it would
    /// read as greater than the decimal 2^60+1, and those two are equal.
    #[test]
    fn numbers_are_a_total_order_with_matching_hashes() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        use grafeo_common::types::Decimal;

        use super::super::accumulator::HashableValue;

        fn dec(mantissa: i128, scale: u8) -> Value {
            Value::Decimal(Decimal::new(mantissa, scale).unwrap())
        }
        fn float_beside(value: f64, steps: i64) -> f64 {
            f64::from_bits(value.to_bits().wrapping_add_signed(steps))
        }
        fn hashed(value: &Value) -> u64 {
            let mut hasher = DefaultHasher::new();
            HashableValue::from(value).hash(&mut hasher);
            hasher.finish()
        }

        // Values clustered around whole numbers from 2^53 on, where a float's
        // shortest text stops being its value, plus small controls, negatives
        // and the two zeros. Each cluster holds the whole number and its
        // neighbours as integers, decimals of the exact value with and without a
        // half, and the nearest float with the floats beside it.
        let mut pool: Vec<Value> = Vec::new();
        for shift in [53u32, 55, 58, 60, 62] {
            let centre = 1i64 << shift;
            for delta in [-1i64, 0, 1] {
                let n = centre + delta;
                pool.push(Value::Int64(n));
                pool.push(dec(i128::from(n), 0));
                pool.push(dec(i128::from(n) * 10 + 5, 1)); // n + 0.5
            }
            let f = centre as f64;
            pool.push(Value::Float64(f));
            pool.push(Value::Float64(float_beside(f, 1)));
            pool.push(Value::Float64(float_beside(f, -1)));
        }
        for control in [
            Value::Int64(0),
            Value::Float64(0.0),
            Value::Float64(-0.0),
            Value::Int64(3),
            Value::Float64(3.0),
            dec(3, 0),
            Value::Int64(-7),
            Value::Float64(-7.5),
            dec(-75, 1), // -7.5
            dec(5, 1),   // 0.5
        ] {
            pool.push(control);
        }

        // A float with its exact value, which its shortest text is not.
        let shown = |value: &Value| match value {
            Value::Float64(float) => format!("Float64({float:.1})"),
            other => format!("{other:?}"),
        };
        let order = |a: &Value, b: &Value| compare_values_total(a, b);
        let equal = |a: &Value, b: &Value| values_equal(a, b, TemporalComparison::default());

        // Pairwise: the order is antisymmetric, equality agrees with an Equal
        // order, and equal values share a group key and its hash.
        let mut equal_pairs: Vec<(usize, usize)> = Vec::new();
        for (i, a) in pool.iter().enumerate() {
            for (j, b) in pool.iter().enumerate() {
                let ord = order(a, b);
                assert_eq!(
                    order(b, a),
                    ord.reverse(),
                    "not antisymmetric: {} vs {}",
                    shown(a),
                    shown(b)
                );
                assert_eq!(
                    equal(a, b),
                    ord == Ordering::Equal,
                    "equality disagrees with the order: {} vs {}",
                    shown(a),
                    shown(b)
                );
                if equal(a, b) {
                    assert!(
                        HashableValue::from(a) == HashableValue::from(b),
                        "equal values have different group keys: {} vs {}",
                        shown(a),
                        shown(b)
                    );
                    assert_eq!(
                        hashed(a),
                        hashed(b),
                        "equal values hash differently: {} vs {}",
                        shown(a),
                        shown(b)
                    );
                    equal_pairs.push((i, j));
                }
            }
        }

        // Congruence: equal values are interchangeable in the order. This is the
        // law #907 breaks, since a whole float reads unequal to the decimal of
        // its own value.
        for a in &pool {
            for &(i, j) in &equal_pairs {
                assert_eq!(
                    order(a, &pool[i]),
                    order(a, &pool[j]),
                    "equal values order differently against {}: {} vs {}",
                    shown(a),
                    shown(&pool[i]),
                    shown(&pool[j])
                );
            }
        }

        // Transitivity of < over seeded triples (a deterministic generator, so
        // no new dependency): uniform values rarely meet the fault, so the pool
        // above is drawn around the centres where it lives.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as usize % pool.len()
        };
        for _ in 0..50_000 {
            let (a, b, c) = (&pool[next()], &pool[next()], &pool[next()]);
            if order(a, b) == Ordering::Less && order(b, c) == Ordering::Less {
                assert_eq!(
                    order(a, c),
                    Ordering::Less,
                    "< not transitive: {} < {} < {}",
                    shown(a),
                    shown(b),
                    shown(c)
                );
            }
        }
    }

    fn point(crs: grafeo_common::types::Crs, x: f64, y: f64, z: Option<f64>) -> Value {
        Value::Point(grafeo_common::types::Point::new(crs, x, y, z).unwrap())
    }

    /// `ORDER BY` orders points by SRID, then x, y and z; `-0.0` and `0.0` are
    /// one; points come after every other kind but the numbers (which keep
    /// openCypher's tail of numbers, then null).
    #[test]
    fn points_order_by_srid_then_coordinates_after_the_other_kinds() {
        use grafeo_common::types::Crs::{Cartesian, Cartesian3d, Wgs84, Wgs84_3d};
        use grafeo_common::types::rdf::Term;
        let ascending = [
            Value::Bool(true),
            Value::RdfTerm(Arc::new(Term::iri("urn:a"))),
            point(Wgs84, -10.0, 5.0, None),
            point(Wgs84, 10.0, -5.0, None),
            point(Wgs84_3d, 0.0, 0.0, Some(5.0)),
            point(Cartesian, 1.0, -9.0, None),
            point(Cartesian, 1.0, 9.0, None),
            point(Cartesian3d, 0.0, 0.0, Some(-1.0)),
            point(Cartesian3d, 0.0, 0.0, Some(1.0)),
            Value::Int64(-5),
            Value::Null,
        ];
        for (i, a) in ascending.iter().enumerate() {
            for (j, b) in ascending.iter().enumerate() {
                assert_eq!(compare_values_total(a, b), i.cmp(&j), "{a:?} against {b:?}");
            }
        }
        assert_eq!(
            compare_values_total(
                &point(Cartesian, -0.0, 1.0, None),
                &point(Cartesian, 0.0, 1.0, None)
            ),
            Ordering::Equal
        );
    }

    /// Points have no `<`: a range comparison of two points, or of a point and
    /// another value, is unknown.
    #[test]
    fn a_range_comparison_with_a_point_is_unknown() {
        use grafeo_common::types::Crs::Cartesian;
        let (a, b) = (
            point(Cartesian, 0.0, 0.0, None),
            point(Cartesian, 1.0, 1.0, None),
        );
        assert_eq!(compare_values(&a, &b), None);
        assert_eq!(compare_values(&a, &a), None);
        assert_eq!(compare_values(&a, &Value::Int64(0)), None);
        assert_eq!(compare_values(&Value::Float64(0.0), &a), None);
    }

    /// `=` takes points of one system with equal coordinates as equal, and a
    /// point as apart from every other kind.
    #[test]
    fn points_are_equal_by_system_and_coordinates() {
        use grafeo_common::types::Crs::{Cartesian, Wgs84};
        let temporal = TemporalComparison::default();
        let a = point(Cartesian, -0.0, 1.0, None);
        assert_eq!(
            equals(&a, &point(Cartesian, 0.0, 1.0, None), temporal),
            Some(true)
        );
        assert_eq!(
            equals(&a, &point(Wgs84, 0.0, 1.0, None), temporal),
            Some(false)
        );
        assert_eq!(equals(&a, &Value::Null, temporal), None);
        assert!(of_two_kinds(&a, &Value::Int64(0)));
        assert!(of_two_kinds(
            &a,
            &Value::RdfTerm(Arc::new(grafeo_common::types::rdf::Term::iri("urn:a")))
        ));
        assert!(!of_two_kinds(&a, &point(Wgs84, 0.0, 1.0, None)));
    }

    #[test]
    fn value_to_f64_int() {
        assert_eq!(value_to_f64(&Value::Int64(42)), Some(42.0));
    }

    #[test]
    fn value_to_f64_float() {
        assert_eq!(value_to_f64(&Value::Float64(2.72)), Some(2.72));
    }

    #[test]
    fn value_to_f64_numeric_string() {
        assert_eq!(value_to_f64(&Value::String("2.5".into())), Some(2.5));
    }

    #[test]
    fn value_to_f64_non_numeric_string() {
        assert_eq!(value_to_f64(&Value::String("abc".into())), None);
    }

    #[test]
    fn value_to_f64_null() {
        assert_eq!(value_to_f64(&Value::Null), None);
    }

    #[test]
    fn compare_same_type_int() {
        assert_eq!(
            compare_values(&Value::Int64(1), &Value::Int64(2)),
            Some(Ordering::Less)
        );
    }

    #[test]
    fn compare_cross_type_int_float() {
        assert_eq!(
            compare_values(&Value::Int64(2), &Value::Float64(2.0)),
            Some(Ordering::Equal)
        );
    }

    #[test]
    fn compare_rdf_numeric_strings() {
        assert_eq!(
            compare_values(&Value::String("10".into()), &Value::String("9".into())),
            Some(Ordering::Greater)
        );
    }

    #[test]
    fn compare_incomparable() {
        assert_eq!(compare_values(&Value::Bool(true), &Value::Int64(1)), None);
    }

    #[test]
    fn is_less_than_none_always_true() {
        assert!(is_less_than(&None, &Value::Int64(5)));
    }

    #[test]
    fn is_less_than_smaller() {
        assert!(is_less_than(&Some(Value::Int64(10)), &Value::Int64(5)));
    }

    #[test]
    fn is_less_than_larger() {
        assert!(!is_less_than(&Some(Value::Int64(3)), &Value::Int64(5)));
    }

    #[test]
    fn is_greater_than_none_always_true() {
        assert!(is_greater_than(&None, &Value::Int64(5)));
    }

    #[test]
    fn is_greater_than_larger() {
        assert!(is_greater_than(&Some(Value::Int64(3)), &Value::Int64(5)));
    }

    #[test]
    fn is_greater_than_smaller() {
        assert!(!is_greater_than(&Some(Value::Int64(10)), &Value::Int64(5)));
    }

    fn list(values: Vec<Value>) -> Value {
        Value::List(values.into())
    }

    fn map(entries: &[(&str, Value)]) -> Value {
        let map: BTreeMap<PropertyKey, Value> = entries
            .iter()
            .map(|(key, value)| (PropertyKey::new(*key), value.clone()))
            .collect();
        Value::Map(Arc::new(map))
    }

    fn time(hour: u32) -> Time {
        Time::from_hms(hour, 0, 0).unwrap()
    }

    /// One value of each type, in ascending order.
    fn one_of_each_type() -> Vec<Value> {
        vec![
            map(&[("k", Value::Int64(1))]),
            Value::NodeRef(NodeId::new(1)),
            Value::EdgeRef(EdgeId::new(1)),
            list(vec![Value::Int64(1)]),
            Value::Path {
                nodes: vec![Value::Int64(0), Value::Int64(1)].into(),
                edges: vec![Value::Int64(0)].into(),
            },
            Value::Vector(vec![1.0_f32, 2.0].into()),
            Value::ZonedDatetime(ZonedDatetime::from_timestamp_offset(
                Timestamp::from_secs(0),
                3600,
            )),
            Value::Timestamp(Timestamp::from_secs(0)),
            Value::Date(Date::from_ymd(2024, 1, 15).unwrap()),
            Value::Time(time(12).with_offset(3600)),
            Value::Time(time(12)),
            Value::Duration(Duration::new(1, 0, 0)),
            Value::Bytes(vec![1_u8, 2].into()),
            Value::String("a".into()),
            Value::Bool(false),
            Value::GCounter(Arc::new(HashMap::from([("r".to_string(), 3_u64)]))),
            Value::RdfTerm(Arc::new(grafeo_common::types::rdf::Term::blank("b0"))),
            point(grafeo_common::types::Crs::Wgs84, 4.9, 52.37, None),
            Value::Int64(1),
            Value::Null,
        ]
    }

    /// Sorts `values` with `compare_values_total`; also checks that the
    /// result is in order, pair by pair.
    fn sorted(mut values: Vec<Value>) -> Vec<Value> {
        values.sort_by(compare_values_total);
        for pair in values.windows(2) {
            assert_ne!(
                compare_values_total(&pair[0], &pair[1]),
                Ordering::Greater,
                "{:?} before {:?}",
                pair[0],
                pair[1]
            );
        }
        values
    }

    #[test]
    fn values_of_different_types_follow_the_opencypher_order() {
        let ascending = one_of_each_type();
        for rotation in 0..ascending.len() {
            let mut shuffled = ascending.clone();
            shuffled.rotate_left(rotation);
            shuffled.reverse();
            assert_eq!(sorted(shuffled), ascending, "rotation {rotation}");
        }
    }

    /// Two nodes, and two edges, by id; a node before an edge whatever their ids.
    #[test]
    fn nodes_and_edges_order_by_kind_then_id() {
        let node = |id| Value::NodeRef(NodeId::new(id));
        let edge = |id| Value::EdgeRef(EdgeId::new(id));
        let ascending = [node(0), node(1), node(10), edge(0), edge(1), edge(10)];
        for rotation in 0..ascending.len() {
            let mut shuffled = ascending.to_vec();
            shuffled.rotate_left(rotation);
            shuffled.reverse();
            assert_eq!(sorted(shuffled), ascending, "rotation {rotation}");
        }
    }

    /// Each type has a kind of its own, which `=` keeps apart from the others and `<` orders in
    /// GQL; only a zoned and a local datetime, a zoned and a local time, and a list and a vector,
    /// are one.
    #[test]
    fn every_two_types_are_two_kinds() {
        let values = one_of_each_type();
        let one_kind = |a: &Value, b: &Value| {
            matches!(
                (a, b),
                (Value::ZonedDatetime(_), Value::Timestamp(_))
                    | (Value::Timestamp(_), Value::ZonedDatetime(_))
                    | (Value::Time(_), Value::Time(_))
                    | (Value::List(_), Value::Vector(_))
                    | (Value::Vector(_), Value::List(_))
            )
        };
        for (i, a) in values.iter().enumerate() {
            for (j, b) in values.iter().enumerate() {
                let want = i != j && !a.is_null() && !b.is_null() && !one_kind(a, b);
                assert_eq!(of_two_kinds(a, b), want, "{a:?} and {b:?}");
            }
        }
    }

    /// Each kind has a bit of its own in a database file, which never moves: a file that says a
    /// chunk holds only numbers must not say so of another kind to a later version.
    #[test]
    fn a_kind_keeps_its_bit_in_a_file() {
        // In the order of `one_of_each_type`: a zoned and a local value of one kind share a bit.
        let bits = [
            9, 12, 13, 8, 11, 10, 4, 4, 3, 5, 5, 6, 7, 1, 2, 14, 15, 16, 0,
        ];
        let values = one_of_each_type();
        assert_eq!(
            values.len(),
            bits.len() + 1,
            "every type but the null has a bit"
        );
        for (value, bit) in values.iter().zip(bits) {
            let kinds = ValueKinds::of(value);
            assert_eq!(kinds.to_file(), Some(1 << bit), "{value:?}");
            assert_eq!(ValueKinds::from_file(1 << bit), Some(kinds), "{value:?}");
        }
        let (null, every) = values
            .split_last()
            .map(|(null, every)| {
                (
                    ValueKinds::of(null),
                    every
                        .iter()
                        .map(ValueKinds::of)
                        .fold(ValueKinds::default(), ValueKinds::union),
                )
            })
            .unwrap();
        assert_eq!(null.to_file(), Some(0), "a null is of no kind");
        assert_eq!(every.to_file(), Some(0x1FFFF));
        assert_eq!(ValueKinds::from_file(0x1FFFF), Some(every));
        assert_eq!(
            ValueKinds::from_file(1 << 17),
            None,
            "a bit of a later version"
        );
        assert_eq!(
            ValueKinds::from_bits(1 << NULL_RANK).to_file(),
            None,
            "a kind without a place"
        );
    }

    #[test]
    fn integers_and_floats_compare_exactly() {
        let two_53 = 9_007_199_254_740_992_i64;
        let cases = [
            (
                Value::Int64(two_53),
                Value::Float64(2f64.powi(53)),
                Ordering::Equal,
            ),
            (
                Value::Int64(two_53 + 1),
                Value::Float64(2f64.powi(53)),
                Ordering::Greater,
            ),
            (Value::Int64(2), Value::Float64(2.5), Ordering::Less),
            (Value::Int64(3), Value::Float64(2.5), Ordering::Greater),
            (Value::Int64(-2), Value::Float64(-2.5), Ordering::Greater),
            (Value::Int64(-3), Value::Float64(-2.5), Ordering::Less),
            (Value::Int64(0), Value::Float64(-0.0), Ordering::Equal),
            (Value::Float64(-0.0), Value::Float64(0.0), Ordering::Equal),
            (
                Value::Int64(i64::MAX),
                Value::Float64(2f64.powi(63)),
                Ordering::Less,
            ),
            (
                Value::Int64(i64::MIN),
                Value::Float64(-(2f64.powi(63))),
                Ordering::Equal,
            ),
            (
                Value::Int64(i64::MAX),
                Value::Float64(f64::INFINITY),
                Ordering::Less,
            ),
            (
                Value::Int64(i64::MIN),
                Value::Float64(f64::NEG_INFINITY),
                Ordering::Greater,
            ),
        ];
        for (a, b, expected) in cases {
            assert_eq!(compare_values_total(&a, &b), expected, "{a:?} vs {b:?}");
            assert_eq!(
                compare_values_total(&b, &a),
                expected.reverse(),
                "{b:?} vs {a:?}"
            );
        }
    }

    #[test]
    fn nan_is_the_largest_number_and_equals_itself() {
        let nan = Value::Float64(f64::NAN);
        assert_eq!(
            compare_values_total(&nan, &Value::Float64(f64::INFINITY)),
            Ordering::Greater
        );
        assert_eq!(
            compare_values_total(&nan, &Value::Int64(i64::MAX)),
            Ordering::Greater
        );
        assert_eq!(compare_values_total(&nan, &nan), Ordering::Equal);
        assert_eq!(
            sorted(vec![
                Value::Int64(1),
                nan.clone(),
                Value::Int64(-1),
                Value::Float64(f64::INFINITY),
                Value::Float64(f64::NEG_INFINITY),
            ])
            .iter()
            .map(|value| format!("{value:?}"))
            .collect::<Vec<_>>(),
            [
                "Float64(-inf)",
                "Int64(-1)",
                "Int64(1)",
                "Float64(inf)",
                "Float64(NaN)"
            ]
        );
    }

    /// The openCypher examples: element by element, a missing element
    /// before any value (null too), null after any value.
    #[test]
    fn lists_compare_element_by_element() {
        let cases = [
            (
                vec![Value::Int64(1)],
                vec![Value::Int64(1), Value::Int64(0)],
            ),
            (vec![Value::Int64(1)], vec![Value::Int64(1), Value::Null]),
            (
                vec![
                    Value::Int64(1),
                    Value::String("foo".into()),
                    Value::Int64(3),
                ],
                vec![
                    Value::Int64(1),
                    Value::Int64(2),
                    Value::String("bar".into()),
                ],
            ),
            (
                vec![Value::Int64(1), Value::Int64(2)],
                vec![Value::Null, Value::Int64(1)],
            ),
            (
                vec![Value::Null, Value::Int64(1)],
                vec![Value::Null, Value::Int64(2)],
            ),
            (vec![], vec![Value::Null]),
        ];
        for (smaller, larger) in cases {
            let (smaller, larger) = (list(smaller), list(larger));
            assert_eq!(
                compare_values_total(&smaller, &larger),
                Ordering::Less,
                "{smaller:?} < {larger:?}"
            );
            assert_eq!(compare_values_total(&larger, &smaller), Ordering::Greater);
        }
    }

    #[test]
    fn maps_compare_by_size_then_keys_then_values() {
        let cases = [
            (
                map(&[("z", Value::Int64(9))]),
                map(&[("a", Value::Int64(1)), ("b", Value::Int64(1))]),
            ),
            (
                map(&[("a", Value::Int64(2))]),
                map(&[("b", Value::Int64(1))]),
            ),
            (
                map(&[("a", Value::Int64(1))]),
                map(&[("a", Value::Int64(2))]),
            ),
            (map(&[("a", Value::Int64(1))]), map(&[("a", Value::Null)])),
        ];
        for (smaller, larger) in cases {
            assert_eq!(
                compare_values_total(&smaller, &larger),
                Ordering::Less,
                "{smaller:?} < {larger:?}"
            );
            assert_eq!(compare_values_total(&larger, &smaller), Ordering::Greater);
        }
    }

    #[test]
    fn paths_compare_node_edge_node() {
        let path = |ids: &[i64]| Value::Path {
            nodes: ids.iter().step_by(2).map(|&id| Value::Int64(id)).collect(),
            edges: ids
                .iter()
                .skip(1)
                .step_by(2)
                .map(|&id| Value::Int64(id))
                .collect(),
        };
        // The openCypher example: n1 r1 n3 before n1 r2 n2, decided by the edge.
        assert_eq!(
            compare_values_total(&path(&[1, 1, 3]), &path(&[1, 2, 2])),
            Ordering::Less
        );
        assert_eq!(
            compare_values_total(&path(&[1]), &path(&[1, 1, 3])),
            Ordering::Less
        );
    }

    #[test]
    fn temporal_values_order_in_time_within_their_type() {
        assert_eq!(
            compare_values_total(
                &Value::Duration(Duration::new(1, 0, 0)),
                &Value::Duration(Duration::new(0, 40, 0))
            ),
            Ordering::Greater,
            "months before days"
        );
        assert_eq!(
            compare_values_total(
                &Value::Duration(Duration::new(0, 1, 5)),
                &Value::Duration(Duration::new(0, 1, 7))
            ),
            Ordering::Less
        );
        // A zoned time before every local time, whatever the clock says.
        assert_eq!(
            compare_values_total(&Value::Time(time(23).with_offset(0)), &Value::Time(time(1))),
            Ordering::Less
        );
        assert_eq!(
            compare_values_total(
                &Value::Time(time(9).with_offset(3600)),
                &Value::Time(time(9).with_offset(0))
            ),
            Ordering::Less,
            "09:00+01:00 is 08:00 UTC"
        );
    }

    /// The order is total on a mix of every type and the edge cases of each:
    /// antisymmetric, transitive, and `sort_by` gives a sorted result.
    /// Comparing values of different types as equal broke transitivity, and
    /// `slice::sort_by` may panic on such a comparator.
    #[test]
    fn the_order_is_total_on_mixed_values() {
        let mut pool = one_of_each_type();
        pool.extend([
            Value::Int64(-3),
            Value::Int64(9_007_199_254_740_993),
            Value::Float64(9_007_199_254_740_992.0),
            Value::Float64(2.5),
            Value::Float64(-0.0),
            Value::Float64(f64::NAN),
            Value::Float64(f64::INFINITY),
            Value::String(String::new().into()),
            Value::String("b".into()),
            Value::Bool(true),
            list(vec![]),
            list(vec![Value::Null]),
            list(vec![Value::Int64(1), Value::Null]),
            list(vec![Value::String("x".into())]),
            map(&[]),
            map(&[("a", Value::Null)]),
            Value::Vector(vec![f32::NAN].into()),
            Value::Bytes(vec![].into()),
            Value::NodeRef(NodeId::new(0)),
            Value::EdgeRef(EdgeId::new(0)),
            list(vec![Value::NodeRef(NodeId::new(0))]),
            Value::OnCounter {
                pos: Arc::new(HashMap::from([("r".to_string(), 1_u64)])),
                neg: Arc::new(HashMap::from([("r".to_string(), 5_u64)])),
            },
        ]);
        for a in &pool {
            for b in &pool {
                let order = compare_values_total(a, b);
                assert_eq!(
                    compare_values_total(b, a),
                    order.reverse(),
                    "{a:?} vs {b:?}"
                );
                for c in &pool {
                    if order.is_le() && compare_values_total(b, c).is_le() {
                        assert!(
                            compare_values_total(a, c).is_le(),
                            "{a:?} <= {b:?} <= {c:?}"
                        );
                    }
                }
            }
        }
        // A long mix in a scrambled order sorts without panicking.
        let mut long: Vec<Value> = (0..2000_u64)
            .map(|i| pool[usize::try_from(i * 7919 % 41).unwrap() % pool.len()].clone())
            .collect();
        long.rotate_left(17);
        sorted(long);
    }

    #[test]
    fn sort_values_put_nulls_where_the_key_says_in_both_directions() {
        let (one, two) = (Value::Int64(1), Value::Int64(2));
        let null = Value::Null;
        for direction in [SortDirection::Ascending, SortDirection::Descending] {
            assert_eq!(
                compare_sort_values(Some(&null), Some(&one), direction, NullOrder::NullsFirst),
                Ordering::Less,
                "{direction:?} NULLS FIRST"
            );
            assert_eq!(
                compare_sort_values(Some(&null), Some(&one), direction, NullOrder::NullsLast),
                Ordering::Greater,
                "{direction:?} NULLS LAST"
            );
            assert_eq!(
                compare_sort_values(None, Some(&null), direction, NullOrder::NullsLast),
                Ordering::Equal,
                "a missing value is null"
            );
        }
        assert_eq!(
            compare_sort_values(
                Some(&one),
                Some(&two),
                SortDirection::Descending,
                NullOrder::NullsLast
            ),
            Ordering::Greater
        );
        assert_eq!(
            compare_sort_values(
                Some(&one),
                Some(&two),
                SortDirection::Ascending,
                NullOrder::NullsLast
            ),
            Ordering::Less
        );
    }

    #[test]
    fn rdf_terms_sort_in_sparql_order() {
        use grafeo_common::types::rdf::{Literal, Term};
        let rdf = |term: Term| Value::RdfTerm(Arc::new(term));
        let mut values = vec![
            rdf(Term::typed_literal("10", Literal::XSD_INTEGER)),
            rdf(Term::literal("Apple")),
            rdf(Term::iri("http://example.org/a")),
            rdf(Term::typed_literal("9", Literal::XSD_INTEGER)),
            rdf(Term::blank("b0")),
        ];
        values.sort_by(compare_values_total);
        assert_eq!(
            values,
            vec![
                rdf(Term::blank("b0")),
                rdf(Term::iri("http://example.org/a")),
                rdf(Term::typed_literal("9", Literal::XSD_INTEGER)),
                rdf(Term::typed_literal("10", Literal::XSD_INTEGER)),
                rdf(Term::literal("Apple")),
            ]
        );
    }
}
