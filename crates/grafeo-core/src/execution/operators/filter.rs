//! Filter operator for applying predicates.

use super::functions::{BuiltinFunction, FunctionGroup};
use super::project::{
    field_type, holds_entities, item_type_at, list_type, reversed_type, slice_type, struct_type,
};
use super::temporal;
use super::{Operator, OperatorError, OperatorResult};
use crate::execution::chunk::DEFAULT_CHUNK_SIZE;
use crate::execution::{ChunkZoneHints, DataChunk, SelectionVector, ValueVector};
use crate::graph::Direction;
use crate::graph::GraphStore;
use crate::graph::lpg::{Edge, Node};
use grafeo_common::types::{
    Decimal, DecimalError, EdgeId, HashableValue, LogicalType, NodeId, PropertyDataType,
    PropertyKey, PropertyMap, ReadView, StatementLanguage, TemporalComparison, Value, ValueType,
};
use grafeo_common::utils::hash::FxHashMap;
use grafeo_common::utils::warning::{Warning, WarningSink};
#[cfg(feature = "regex")]
use regex::Regex;
#[cfg(all(feature = "regex-lite", not(feature = "regex")))]
use regex_lite::Regex;
// With both features on (a workspace build unifies them), `regex` wins and regex-lite is
// compiled but unused.
#[cfg(all(feature = "regex-lite", feature = "regex"))]
use regex_lite as _;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[cfg(feature = "spatial")]
mod spatial;

/// Extracts a required integer field from a temporal constructor map.
///
/// Returns `Some(value)` when the key is present and holds a valid integer
/// (or a finite float that can be truncated to i64). Returns `None` when
/// the key is absent. Rejects non-finite floats (NaN, Infinity) by
/// returning `Some(None)` through `map_int_checked`, which lets callers
/// distinguish "missing" from "invalid".
/// The LOCAL DATETIME a text names: a date (at midnight) or a date and a
/// time; a time with an offset gives its instant.
fn local_datetime_of_text(text: &str) -> Option<grafeo_common::types::Timestamp> {
    use grafeo_common::types::{Date, Time};
    if let Some(date) = Date::parse(text) {
        return timestamp_of(date, Time::default());
    }
    let (date, time) = text.split_once('T')?;
    timestamp_of(Date::parse(date)?, Time::parse(time)?)
}

/// A date and a time as a timestamp, which counts microseconds in an `i64`:
/// `None` for a date more than about 292,000 years from 1970.
fn timestamp_of(
    date: grafeo_common::types::Date,
    time: grafeo_common::types::Time,
) -> Option<grafeo_common::types::Timestamp> {
    // The days of `i64::MAX` microseconds, less one for the time of day and
    // its offset.
    const MAX_DAYS: i64 = i64::MAX / 86_400_000_000 - 1;
    (i64::from(date.as_days()).abs() <= MAX_DAYS)
        .then(|| grafeo_common::types::Timestamp::from_date_time(date, time))
}

/// The LOCAL DATETIME a map names: `{epochMillis: n}` and `{epochSeconds: n,
/// nanosecond: m}` the instant that long after 1970-01-01T00:00:00Z, and
/// `{year, month, day, hour, minute, second, nanosecond}` that date and time.
fn local_datetime_of_map(
    m: &BTreeMap<PropertyKey, Value>,
) -> Option<grafeo_common::types::Timestamp> {
    use grafeo_common::types::{Date, Time, Timestamp};
    if m.contains_key(&PropertyKey::from("epochMillis")) {
        let micros = map_int(m, "epochMillis")?.checked_mul(1_000)?;
        return Some(Timestamp::from_micros(micros));
    }
    if m.contains_key(&PropertyKey::from("epochSeconds")) {
        let nanosecond = map_int_or(m, "nanosecond", 0)?;
        let micros = map_int(m, "epochSeconds")?
            .checked_mul(1_000_000)?
            .checked_add(nanosecond.div_euclid(1_000))?;
        return Some(Timestamp::from_micros(micros));
    }
    let year = i32::try_from(map_int(m, "year")?).ok()?;
    let month = u32::try_from(map_int_or(m, "month", 1)?).ok()?;
    let day = u32::try_from(map_int_or(m, "day", 1)?).ok()?;
    let hour = u32::try_from(map_int_or(m, "hour", 0)?).ok()?;
    let minute = u32::try_from(map_int_or(m, "minute", 0)?).ok()?;
    let second = u32::try_from(map_int_or(m, "second", 0)?).ok()?;
    let nanosecond = u32::try_from(map_int_or(m, "nanosecond", 0)?).ok()?;
    let date = Date::from_ymd(year, month, day)?;
    let time = Time::from_hms_nano(hour, minute, second, nanosecond)?;
    timestamp_of(date, time)
}

/// The ZONED DATETIME a map names: as [`local_datetime_of_map`], in the
/// offset its `timezone` gives (`'+01:00'`, `'Z'`), +00:00 without one. An
/// epoch map names an instant, which the offset does not move.
fn zoned_datetime_of_map(
    m: &BTreeMap<PropertyKey, Value>,
) -> Option<grafeo_common::types::ZonedDatetime> {
    use grafeo_common::types::{Time, Timestamp, ZonedDatetime};
    let local = local_datetime_of_map(m)?;
    let offset = match m.get(&PropertyKey::from("timezone")) {
        None => 0,
        Some(Value::String(zone)) => Time::parse(&format!("00:00:00{zone}"))?.offset_seconds()?,
        Some(_) => return None,
    };
    let epoch = m.contains_key(&PropertyKey::from("epochMillis"))
        || m.contains_key(&PropertyKey::from("epochSeconds"));
    let utc_micros = if epoch {
        local.as_micros()
    } else {
        local.as_micros() - i64::from(offset) * 1_000_000
    };
    Some(ZonedDatetime::from_timestamp_offset(
        Timestamp::from_micros(utc_micros),
        offset,
    ))
}

/// The node a node record names: the `_id` of a map that has `_labels`, as
/// a projection builds it for a returned node (an edge record has `_type`
/// instead, and its `_id` is no node).
#[cfg(feature = "text-index")]
fn node_record_id(value: &Value) -> Option<NodeId> {
    let Value::Map(map) = value else {
        return None;
    };
    if !map.contains_key(&PropertyKey::new("_labels")) {
        return None;
    }
    match map.get(&PropertyKey::new("_id")) {
        Some(Value::Int64(id)) => u64::try_from(*id).ok().map(NodeId::new),
        _ => None,
    }
}

fn map_int(m: &BTreeMap<PropertyKey, Value>, key: &str) -> Option<i64> {
    match map_int_checked(m, key) {
        MapIntResult::Absent => None,
        MapIntResult::Valid(v) => Some(v),
        // Invalid floats (NaN, Infinity): treat as missing so callers
        // that use map_int for required fields will fail with None.
        MapIntResult::Invalid => None,
    }
}

/// Result of extracting an integer field, distinguishing absent from invalid.
enum MapIntResult {
    /// Key was not present in the map.
    Absent,
    /// Key was present with a valid integer value.
    Valid(i64),
    /// Key was present but the value is not convertible (NaN, Infinity, wrong type).
    Invalid,
}

/// Extracts an integer field with three-way result: absent, valid, or invalid.
fn map_int_checked(m: &BTreeMap<PropertyKey, Value>, key: &str) -> MapIntResult {
    match m.get(&PropertyKey::from(key)) {
        None => MapIntResult::Absent,
        Some(Value::Int64(v)) => MapIntResult::Valid(*v),
        Some(Value::Float64(f)) => {
            let f = *f;
            if f.is_nan() || f.is_infinite() || f > i64::MAX as f64 || f < i64::MIN as f64 {
                MapIntResult::Invalid
            } else {
                // reason: intentional truncation of finite float to integer for temporal field extraction
                #[allow(clippy::cast_possible_truncation)]
                MapIntResult::Valid(f as i64)
            }
        }
        Some(_) => MapIntResult::Invalid,
    }
}

/// Extracts an optional integer field from a temporal constructor map,
/// returning a default value when the key is absent. Returns `None` when
/// the key is present but holds an invalid value (NaN, Infinity).
fn map_int_or(m: &BTreeMap<PropertyKey, Value>, key: &str, default: i64) -> Option<i64> {
    match map_int_checked(m, key) {
        MapIntResult::Absent => Some(default),
        MapIntResult::Valid(v) => Some(v),
        MapIntResult::Invalid => None,
    }
}

/// A predicate for filtering rows.
pub trait Predicate: Send + Sync {
    /// Evaluates the predicate for a single row: whether the row passes.
    ///
    /// # Errors
    ///
    /// An error of the evaluation that fails the query, such as an integer
    /// overflow or a division by zero.
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError>;

    /// Evaluates the predicate over every selected row of `chunk`, returning
    /// the selection vector of rows that pass.
    ///
    /// Predicates that read entity properties from a store override this to
    /// read each property once per chunk in a batch instead of once per row.
    ///
    /// # Errors
    ///
    /// The first error of evaluating the chunk's rows or reading a batch from
    /// the store.
    fn evaluate_batch(&self, chunk: &DataChunk) -> Result<SelectionVector, OperatorError> {
        if let Some(existing) = chunk.selection() {
            let mut sel = SelectionVector::new_empty();
            for pos in 0..existing.len() {
                if let Some(row) = existing.get(pos)
                    && self.evaluate(chunk, row)?
                {
                    sel.push(row);
                }
            }
            Ok(sel)
        } else {
            let count = chunk.total_row_count();
            SelectionVector::try_from_predicate(count, |row| self.evaluate(chunk, row))
        }
    }

    /// Returns `false` if zone map proves no rows in this chunk can match.
    ///
    /// This method enables chunk-level filtering optimization. When a chunk
    /// has zone map hints attached, the filter operator calls this method
    /// first. If it returns `false`, the entire chunk is skipped without
    /// evaluating any rows.
    ///
    /// The default implementation is conservative and returns `true` (might match).
    /// Predicates that support zone map checking should override this.
    fn might_match_chunk(&self, _hints: &ChunkZoneHints) -> bool {
        true
    }
}

/// A comparison operator.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompareOp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
}

/// A simple comparison predicate.
#[cfg(test)]
pub(crate) struct ComparisonPredicate {
    /// Column index to compare.
    column: usize,
    /// Comparison operator.
    op: CompareOp,
    /// Value to compare against.
    value: Value,
}

#[cfg(test)]
impl ComparisonPredicate {
    /// Creates a new comparison predicate.
    pub(crate) fn new(column: usize, op: CompareOp, value: Value) -> Self {
        Self { column, op, value }
    }
}

#[cfg(test)]
impl Predicate for ComparisonPredicate {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        Ok(self.matches(chunk, row))
    }

    fn might_match_chunk(&self, hints: &ChunkZoneHints) -> bool {
        self.might_match(hints)
    }
}

/// Whether `op` holds for two operands in the order `order`.
#[cfg(test)]
fn compare_holds(op: CompareOp, order: std::cmp::Ordering) -> bool {
    match op {
        CompareOp::Eq => order.is_eq(),
        CompareOp::Ne => order.is_ne(),
        CompareOp::Lt => order.is_lt(),
        CompareOp::Le => order.is_le(),
        CompareOp::Gt => order.is_gt(),
        CompareOp::Ge => order.is_ge(),
    }
}

#[cfg(test)]
impl ComparisonPredicate {
    /// Whether row `row` of `chunk` passes the comparison.
    fn matches(&self, chunk: &DataChunk, row: usize) -> bool {
        let Some(col) = chunk.column(self.column) else {
            return false;
        };

        let Some(cell_value) = col.get_value(row) else {
            return false;
        };

        match (&cell_value, &self.value) {
            (Value::Int64(a), Value::Int64(b)) => match self.op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            },
            (Value::Float64(a), Value::Float64(b)) => match self.op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            },
            (Value::String(a), Value::String(b)) => match self.op {
                CompareOp::Eq => a == b,
                CompareOp::Ne => a != b,
                CompareOp::Lt => a < b,
                CompareOp::Le => a <= b,
                CompareOp::Gt => a > b,
                CompareOp::Ge => a >= b,
            },
            // Cross-type Int64/Float64 coercion
            // An integer and a float compare exactly; NaN only differs.
            (Value::Int64(int), Value::Float64(b)) => {
                super::value_utils::partial_cmp_int_float(*int, *b)
                    .map_or(self.op == CompareOp::Ne, |order| {
                        compare_holds(self.op, order)
                    })
            }
            (Value::Float64(a), Value::Int64(int)) => {
                super::value_utils::partial_cmp_int_float(*int, *a)
                    .map_or(self.op == CompareOp::Ne, |order| {
                        compare_holds(self.op, order.reverse())
                    })
            }
            // False is below true (ISO/IEC 39075 19.3).
            (Value::Bool(a), Value::Bool(b)) => compare_holds(self.op, a.cmp(b)),
            _ => false, // Type mismatch
        }
    }

    /// Whether a chunk with `hints` may hold a row that passes.
    fn might_match(&self, hints: &ChunkZoneHints) -> bool {
        let Some(zone_map) = hints.column_hints.get(&self.column) else {
            return true; // No zone map for this column = conservative
        };

        match self.op {
            CompareOp::Eq => zone_map.might_contain_equal(&self.value),
            CompareOp::Ne => true, // Ne is always conservative (might have non-matching values)
            CompareOp::Lt => zone_map.might_contain_less_than(&self.value, false),
            CompareOp::Le => zone_map.might_contain_less_than(&self.value, true),
            CompareOp::Gt => zone_map.might_contain_greater_than(&self.value, false),
            CompareOp::Ge => zone_map.might_contain_greater_than(&self.value, true),
        }
    }
}

/// An expression-based predicate that evaluates logical expressions.
///
/// This predicate can evaluate complex expressions involving variables,
/// properties, and operators.
pub struct ExpressionPredicate {
    /// The expression to evaluate.
    expression: FilterExpression,
    /// Map from variable name to column index.
    variable_columns: FxHashMap<String, usize>,
    /// The graph store for property lookups.
    store: Arc<dyn GraphStore>,
    /// Who reads: every lookup answers as this view sees the graph.
    view: ReadView,
    /// Session context for introspection functions (info, schema, current_schema, etc.).
    session_context: SessionContext,
    /// Compiled patterns of `=~` and `LIKE` (see [`PatternCache`]).
    patterns: Arc<PatternCache>,
    /// The first error of an evaluation (see [`ErrorSlot`]), shared with the
    /// list scopes the evaluator creates.
    errors: Arc<ErrorSlot>,
    /// Precomputed unconditional `(column_index, property_key)` reads for each
    /// top-level `AND` conjunct of `expression`, used by [`Predicate::evaluate_batch`]
    /// to read node and edge properties in one batch per chunk. Empty when the
    /// expression has no unconditional property reads.
    batch_plan: smallvec::SmallVec<[smallvec::SmallVec<[(usize, PropertyKey); 2]>; 2]>,
    /// Reusable scratch buffers for [`Predicate::evaluate_batch`], cleared
    /// between chunks so no values linger and dropped with the predicate.
    batch_scratch: parking_lot::Mutex<BatchScratch>,
}

/// Reusable chunk buffers owned by one [`ExpressionPredicate`].
#[derive(Default)]
struct BatchScratch {
    free_values: Vec<Vec<Option<Value>>>,
    free_rows: Vec<Vec<usize>>,
    node_ids: Vec<NodeId>,
    edge_ids: Vec<grafeo_common::types::EdgeId>,
    selected_rows: Vec<usize>,
    active: Vec<(usize, bool)>,
    next_active: Vec<(usize, bool)>,
    row_scratch: Vec<usize>,
}

impl BatchScratch {
    fn take_values(&mut self) -> Vec<Option<Value>> {
        let mut buf = self.free_values.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    fn take_rows(&mut self) -> Vec<usize> {
        let mut buf = self.free_rows.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    fn recycle(&mut self, mut cache: BatchPropertyCache) {
        for (_, _, cached) in cache.columns.drain(..) {
            match cached {
                CachedColumn::Dense(mut values) => {
                    values.clear();
                    self.free_values.push(values);
                }
                CachedColumn::Sparse {
                    mut rows,
                    mut values,
                } => {
                    rows.clear();
                    values.clear();
                    self.free_rows.push(rows);
                    self.free_values.push(values);
                }
            }
        }
    }
}

/// Property values pre-read for one `(column, property)` of the active chunk.
enum CachedColumn {
    /// Values indexed directly by `row` (`0..chunk.total_row_count()`).
    Dense(Vec<Option<Value>>),
    /// Values for a sorted subset of rows (`rows.len() == values.len()`).
    Sparse {
        rows: Vec<usize>,
        values: Vec<Option<Value>>,
    },
}

impl CachedColumn {
    fn get(&self, row: usize) -> Option<Value> {
        match self {
            Self::Dense(values) => values.get(row).cloned().flatten(),
            Self::Sparse { rows, values } => rows
                .binary_search(&row)
                .ok()
                .and_then(|idx| values[idx].clone()),
        }
    }
}

/// Per-chunk property cache active during [`ExpressionPredicate::evaluate_batch`].
///
/// Keyed by the outer chunk's address (`chunk_tag`) so inner list/quantifier
/// scopes evaluating on their own single-row chunk never read outer cached values.
struct BatchPropertyCache {
    chunk_tag: usize,
    columns: smallvec::SmallVec<[(usize, PropertyKey, CachedColumn); 4]>,
}

impl BatchPropertyCache {
    fn new(chunk: &DataChunk) -> Self {
        Self {
            chunk_tag: std::ptr::from_ref(chunk) as usize,
            columns: smallvec::SmallVec::new(),
        }
    }

    fn contains(&self, col_idx: usize, key: &PropertyKey) -> bool {
        self.columns
            .iter()
            .any(|(col, prop, _)| *col == col_idx && prop == key)
    }

    fn get(&self, col_idx: usize, property: &str, row: usize) -> BatchLookup {
        self.columns
            .iter()
            .find(|(col, prop, _)| *col == col_idx && prop.as_str() == property)
            .map_or(BatchLookup::Miss, |(_, _, cached)| {
                BatchLookup::Hit(cached.get(row))
            })
    }
}

thread_local! {
    static ACTIVE_BATCH_CACHE: std::cell::RefCell<Option<BatchPropertyCache>> =
        const { std::cell::RefCell::new(None) };
}

/// Installs `cache` on the current thread and restores any previous cache on
/// drop (safe across panics and nested evaluations).
struct BatchCacheGuard {
    previous: Option<BatchPropertyCache>,
}

impl BatchCacheGuard {
    fn enter(cache: BatchPropertyCache) -> Self {
        let previous = ACTIVE_BATCH_CACHE.with(|slot| slot.borrow_mut().replace(cache));
        Self { previous }
    }

    fn into_cache(mut self) -> BatchPropertyCache {
        let prev = self.previous.take();
        let current =
            ACTIVE_BATCH_CACHE.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), prev));
        std::mem::forget(self);
        current.expect("batch cache present while guard is live")
    }
}

impl Drop for BatchCacheGuard {
    fn drop(&mut self) {
        let prev = self.previous.take();
        ACTIVE_BATCH_CACHE.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

/// Outcome of looking up a property in the active chunk's batch cache.
enum BatchLookup {
    /// The property was pre-read for this chunk (`None` means absent/invisible).
    Hit(Option<Value>),
    /// No batch cache is active for this chunk or property; fall back per row.
    Miss,
}

/// Looks up a pre-read property value in the active chunk's batch cache.
fn lookup_batched_property(
    chunk: &DataChunk,
    col_idx: usize,
    property: &str,
    row: usize,
) -> BatchLookup {
    let tag = std::ptr::from_ref(chunk) as usize;
    ACTIVE_BATCH_CACHE.with(|slot| {
        let borrow = slot.borrow();
        let Some(cache) = borrow.as_ref() else {
            return BatchLookup::Miss;
        };
        if cache.chunk_tag != tag {
            return BatchLookup::Miss;
        }
        cache.get(col_idx, property, row)
    })
}

/// Flattens top-level `AND` conjuncts in left-to-right evaluation order.
fn flatten_and_conjuncts<'a>(
    expr: &'a FilterExpression,
    out: &mut smallvec::SmallVec<[&'a FilterExpression; 4]>,
) {
    if let FilterExpression::Binary {
        left,
        op: BinaryFilterOp::And,
        right,
    } = expr
    {
        flatten_and_conjuncts(left, out);
        flatten_and_conjuncts(right, out);
    } else {
        out.push(expr);
    }
}

/// Collects `(column_index, PropertyKey)` reads that `expr` evaluates
/// unconditionally in the outer chunk (never crossing short-circuited RHS
/// branches of `AND`/`OR`, `CASE` result arms, `COALESCE` fallback arms, or
/// inner list/quantifier scopes).
fn collect_unconditional_properties(
    expr: &FilterExpression,
    variable_columns: &FxHashMap<String, usize>,
    out: &mut smallvec::SmallVec<[(usize, PropertyKey); 2]>,
) {
    match expr {
        FilterExpression::Property { variable, property } => {
            if let Some(&col_idx) = variable_columns.get(variable)
                && !out
                    .iter()
                    .any(|(col, key)| *col == col_idx && key.as_str() == property)
            {
                out.push((col_idx, PropertyKey::new(property)));
            }
        }
        FilterExpression::Binary { left, op, right } => {
            collect_unconditional_properties(left, variable_columns, out);
            if !matches!(op, BinaryFilterOp::And | BinaryFilterOp::Or) {
                collect_unconditional_properties(right, variable_columns, out);
            }
        }
        FilterExpression::Unary { operand, .. } => {
            collect_unconditional_properties(operand, variable_columns, out);
        }
        FilterExpression::InConstantList { needle, .. } => {
            collect_unconditional_properties(needle, variable_columns, out);
        }
        FilterExpression::FunctionCall { function, args } => {
            if *function == BuiltinFunction::Coalesce {
                if let Some(first) = args.first() {
                    collect_unconditional_properties(first, variable_columns, out);
                }
            } else {
                for arg in args {
                    collect_unconditional_properties(arg, variable_columns, out);
                }
            }
        }
        FilterExpression::List(items) => {
            for item in items {
                collect_unconditional_properties(item, variable_columns, out);
            }
        }
        FilterExpression::Map(pairs) => {
            for (_, val) in pairs {
                collect_unconditional_properties(val, variable_columns, out);
            }
        }
        FilterExpression::IndexAccess { base, index } => {
            collect_unconditional_properties(base, variable_columns, out);
            collect_unconditional_properties(index, variable_columns, out);
        }
        FilterExpression::SliceAccess { base, start, end } => {
            collect_unconditional_properties(base, variable_columns, out);
            if let Some(start) = start {
                collect_unconditional_properties(start, variable_columns, out);
            }
            if let Some(end) = end {
                collect_unconditional_properties(end, variable_columns, out);
            }
        }
        FilterExpression::Case {
            operand,
            when_clauses,
            ..
        } => {
            if let Some(operand) = operand {
                collect_unconditional_properties(operand, variable_columns, out);
            }
            if let Some((first_cond, _)) = when_clauses.first() {
                collect_unconditional_properties(first_cond, variable_columns, out);
            }
        }
        FilterExpression::ListComprehension { list_expr, .. }
        | FilterExpression::ListPredicate { list_expr, .. } => {
            collect_unconditional_properties(list_expr, variable_columns, out);
        }
        FilterExpression::Reduce { initial, list, .. } => {
            collect_unconditional_properties(initial, variable_columns, out);
            collect_unconditional_properties(list, variable_columns, out);
        }
        FilterExpression::Literal(_)
        | FilterExpression::Variable(_)
        | FilterExpression::SparqlCall { .. }
        | FilterExpression::Id(_)
        | FilterExpression::Labels(_)
        | FilterExpression::LabelMask(_)
        | FilterExpression::LabelsOfMask(_)
        | FilterExpression::Type(_)
        | FilterExpression::ExistsSubquery { .. }
        | FilterExpression::CountSubquery { .. } => {}
    }
}

fn build_batch_plan(
    expression: &FilterExpression,
    variable_columns: &FxHashMap<String, usize>,
) -> smallvec::SmallVec<[smallvec::SmallVec<[(usize, PropertyKey); 2]>; 2]> {
    let mut conjuncts = smallvec::SmallVec::new();
    flatten_and_conjuncts(expression, &mut conjuncts);
    let mut plan: smallvec::SmallVec<[smallvec::SmallVec<[(usize, PropertyKey); 2]>; 2]> =
        conjuncts
            .into_iter()
            .map(|conjunct| {
                let mut props = smallvec::SmallVec::new();
                collect_unconditional_properties(conjunct, variable_columns, &mut props);
                props
            })
            .collect();
    if plan.iter().all(smallvec::SmallVec::is_empty) {
        plan.clear();
    }
    plan
}

/// Where an evaluation records the error that fails the query: evaluation
/// goes on returning `None` (as for a null), and every public entry point
/// ([`ExpressionPredicate::eval_at`], [`Predicate::evaluate`]) returns the
/// error, so the calling operator stops the query with it.
#[derive(Default)]
struct ErrorSlot {
    /// Whether an error is recorded: one load per evaluation on the path
    /// without an error.
    failed: std::sync::atomic::AtomicBool,
    error: parking_lot::Mutex<Option<OperatorError>>,
}

impl ErrorSlot {
    /// Records `error` unless one is already recorded (the first wins).
    fn record(&self, error: OperatorError) {
        let mut slot = self.error.lock();
        if slot.is_none() {
            *slot = Some(error);
            self.failed
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// The recorded error, taken out, or `None`.
    fn take(&self) -> Option<OperatorError> {
        if !self.failed.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        let error = self.error.lock().take();
        self.failed
            .store(false, std::sync::atomic::Ordering::Release);
        error
    }
}

/// An arithmetic operation as the error messages show it: `9223372036854775807 + 1`.
fn binary_text(left: &Value, op: BinaryFilterOp, right: &Value) -> String {
    let symbol = match op {
        BinaryFilterOp::Add => "+",
        BinaryFilterOp::Sub => "-",
        BinaryFilterOp::Mul => "*",
        BinaryFilterOp::Div => "/",
        BinaryFilterOp::Mod => "%",
        BinaryFilterOp::Concat => "||",
        other => return format!("{other:?}({left}, {right})"),
    };
    format!("{left} {symbol} {right}")
}

/// The list of `first`'s items, then `second`'s.
fn joined(first: &[Value], second: &[Value]) -> Value {
    let mut items = Vec::with_capacity(first.len() + second.len());
    items.extend_from_slice(first);
    items.extend_from_slice(second);
    Value::List(items.into())
}

/// Which part of an expression a row's value came from (see
/// [`ExpressionPredicate::eval_choosing`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChosenPart {
    /// Part `.0`: a CASE result (the ELSE after the WHEN clauses), a
    /// `coalesce` argument, or an item of a list taken by its index.
    Part(usize),
    /// A list `+` or `||`: its first `.0` items come from the left side,
    /// the rest from the right.
    Joined(usize),
    /// No part: a null, or an expression of another form.
    None,
}

/// The position `index` names in a list of `len` items (a negative index
/// counts from the end), `None` outside the list.
fn list_position(len: usize, index: i64) -> Option<usize> {
    let position = if index < 0 {
        i64::try_from(len).ok()?.checked_add(index)?
    } else {
        index
    };
    usize::try_from(position)
        .ok()
        .filter(|&position| position < len)
}

/// The error of a unary `sign` on a value that is neither a number nor a
/// duration: invalid value type (22G12, see [`wrong_kinds`]).
fn sign_of_a_non_number(sign: char, value: &Value) -> OperatorError {
    OperatorError::wrong_kind(format!(
        "unary {sign} takes a number or a duration, not a value of type {}: {sign}{value}",
        value.type_name()
    ))
}

/// The error of `op` given two operands of kinds it does not take, found as the statement runs:
/// invalid value type (22G12), as ISO/IEC 39075 4.14.4 makes the type test of a dynamically
/// typed operand raise, and openCypher a type error. Neither operand is null: a null answers
/// null first.
/// The text `toString()` gives a value other than null, which openCypher's `+` of a string and a
/// number writes too, so the two cannot disagree.
fn value_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.to_string(),
        Value::Int64(i) => i.to_string(),
        Value::Float64(f) => super::value_utils::float_text(*f),
        Value::Bool(b) => b.to_string(),
        // A LOCAL DATETIME has no zone, so its text has none
        Value::Timestamp(ts) => ts.to_local_text(),
        // ISO 8601 for temporal values, `[1, 2]` for lists.
        _ => value.to_string(),
    }
}

fn wrong_kinds(left: &Value, op: BinaryFilterOp, right: &Value) -> OperatorError {
    OperatorError::wrong_kind(wrong_kinds_text(left, op, right))
}

/// The message of [`wrong_kinds`].
fn wrong_kinds_text(left: &Value, op: BinaryFilterOp, right: &Value) -> String {
    format!(
        "no {} of {} and {}: {}",
        match op {
            BinaryFilterOp::Add => "sum",
            BinaryFilterOp::Sub => "difference",
            BinaryFilterOp::Mul => "product",
            BinaryFilterOp::Div => "quotient",
            BinaryFilterOp::Mod => "remainder",
            BinaryFilterOp::Concat => "concatenation",
            _ => "result",
        },
        left.type_name(),
        right.type_name(),
        binary_text(left, op, right)
    )
}

/// The error of a list or a string indexed by something other than an integer: invalid value
/// type (22G12, see [`wrong_kinds`]).
fn wrong_index(base: &Value, index: &Value) -> OperatorError {
    OperatorError::wrong_kind(format!(
        "a {} index is an integer, not {}: {base}[{index}]",
        base.type_name(),
        index.type_name()
    ))
}

/// Whether a value of `shape`, which holds nodes or edges (see
/// `ExpressionPredicate::shape`), is of `data_type`: a node of NODE, an edge
/// of EDGE, a list of LIST and of `LIST<t>` when each item is of `t`, and
/// anything of ANY.
fn entity_shape_is_of(data_type: &PropertyDataType, shape: &LogicalType) -> bool {
    match (data_type, shape) {
        (PropertyDataType::Any, _)
        | (PropertyDataType::Node, LogicalType::Node)
        | (PropertyDataType::Edge, LogicalType::Edge)
        | (PropertyDataType::List, LogicalType::List(_) | LogicalType::Tuple(_)) => true,
        (PropertyDataType::ListTyped(item), LogicalType::List(inner)) => {
            entity_shape_is_of(item, inner)
        }
        (PropertyDataType::ListTyped(item), LogicalType::Tuple(items)) => {
            items.iter().all(|inner| entity_shape_is_of(item, inner))
        }
        _ => false,
    }
}

/// Text without the spaces around it, as SQL casts a character string.
fn trim_spaces(text: &str) -> &str {
    text.trim_matches(' ')
}

/// Text as a number: an integer, else a decimal, else a float (exponent
/// text, `NaN`, `Infinity`); `None` for text that is no number.
fn number_of_text(text: &str) -> Option<Value> {
    if let Ok(integer) = text.parse::<i64>() {
        return Some(Value::Int64(integer));
    }
    if let Ok(decimal) = Decimal::parse(text) {
        return Some(Value::Decimal(decimal));
    }
    text.parse::<f64>().ok().map(Value::Float64)
}

/// What a comparison operand is, as far as the evaluator can tell (see
/// `ExpressionPredicate::operand_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OperandKind {
    Node,
    Edge,
    Value,
    Unknown,
}

impl OperandKind {
    /// A node or an edge by its shape, unknown otherwise.
    fn of_shape(shape: &LogicalType) -> Self {
        match shape {
            LogicalType::Node => Self::Node,
            LogicalType::Edge => Self::Edge,
            _ => Self::Unknown,
        }
    }

    /// A node or an edge by the type of item `position` of a list of type `list`, read without
    /// building that type (see `item_type_at`), unknown otherwise.
    fn of_item(list: &LogicalType, position: usize) -> Self {
        match list {
            LogicalType::Tuple(items) => items.get(position).map_or(Self::Unknown, Self::of_shape),
            LogicalType::List(item) => Self::of_shape(item),
            _ => Self::Unknown,
        }
    }

    /// Whether two operands are known to be of kinds a comparison keeps
    /// apart: an entity and a value, or a node and an edge.
    fn apart_from(self, other: Self) -> bool {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => false,
            (a, b) => a != b,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Node => "a node",
            Self::Edge => "an edge",
            Self::Value | Self::Unknown => "a value",
        }
    }
}

/// The error of a comparison between a node or an edge and a value of
/// another kind, in GQL (22G04).
fn not_comparable(
    left: &Value,
    left_kind: OperandKind,
    right: &Value,
    right_kind: OperandKind,
) -> OperatorError {
    let describe = |value: &Value, kind: OperandKind| match kind {
        OperandKind::Value | OperandKind::Unknown => {
            format!("{} of type {} ({value})", kind.name(), value.type_name())
        }
        entity => entity.name().to_string(),
    };
    OperatorError::values_not_comparable(format!(
        "{} cannot be compared with {}",
        describe(left, left_kind),
        describe(right, right_kind)
    ))
}

/// The error of a decimal operation that failed with `error`.
fn decimal_error(
    error: DecimalError,
    left: &Value,
    op: BinaryFilterOp,
    right: &Value,
) -> OperatorError {
    match error {
        DecimalError::DivisionByZero => {
            OperatorError::division_by_zero(binary_text(left, op, right))
        }
        // Arithmetic fails only past 38 digits or by zero.
        DecimalError::Overflow | DecimalError::Invalid | DecimalError::InvalidPrecision => {
            OperatorError::numeric_out_of_range(binary_text(left, op, right))
        }
    }
}

/// Compiled patterns of `=~` and `LIKE` (and SPARQL's `REGEX` and `REPLACE`),
/// by their final regex text, shared by an evaluator and the list scopes it
/// creates, so a pattern compiles once instead of once per row. `None` marks a
/// pattern that does not compile. Empty in builds without a regex feature.
#[derive(Default)]
pub struct PatternCache(
    #[cfg(any(feature = "regex", feature = "regex-lite"))]
    parking_lot::Mutex<HashMap<String, Option<Regex>>>,
);

#[cfg(any(feature = "regex", feature = "regex-lite"))]
impl PatternCache {
    /// Patterns kept at most; a query with more distinct ones (patterns
    /// taken from rows) starts over.
    const CAPACITY: usize = 256;

    /// Whether `text` matches `regex`, or `None` when `regex` does not compile.
    fn is_match(&self, regex: String, text: &str) -> Option<bool> {
        self.with_regex(regex, |re| re.is_match(text))
    }

    /// `used` of the compiled `source`, which compiles on its first use; `None`
    /// when it does not compile.
    pub fn with_regex<T>(&self, source: String, used: impl FnOnce(&Regex) -> T) -> Option<T> {
        let mut patterns = self.0.lock();
        if patterns.len() >= Self::CAPACITY && !patterns.contains_key(&source) {
            patterns.clear();
        }
        patterns
            .entry(source)
            .or_insert_with_key(|source| Regex::new(source).ok())
            .as_ref()
            .map(used)
    }
}

/// A lazily-computed, cloneable value.
///
/// The factory runs until it succeeds once (via `OnceLock`): a value is
/// kept, an error is returned and the next access tries again. Cloning is
/// cheap because both the lock and the factory are behind `Arc`.
#[derive(Clone)]
pub struct LazyValue {
    cell: Arc<std::sync::OnceLock<Value>>,
    factory: Arc<dyn Fn() -> grafeo_common::utils::error::Result<Value> + Send + Sync>,
}

impl LazyValue {
    /// Creates a new lazy value with the given factory.
    pub fn new(
        factory: impl Fn() -> grafeo_common::utils::error::Result<Value> + Send + Sync + 'static,
    ) -> Self {
        Self {
            cell: Arc::new(std::sync::OnceLock::new()),
            factory: Arc::new(factory),
        }
    }

    /// Returns the value, computing it on first access.
    ///
    /// # Errors
    ///
    /// The factory's error (a read of the store that failed).
    pub fn get(&self) -> grafeo_common::utils::error::Result<&Value> {
        if let Some(value) = self.cell.get() {
            return Ok(value);
        }
        let value = (self.factory)()?;
        Ok(self.cell.get_or_init(|| value))
    }
}

impl std::fmt::Debug for LazyValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.cell.get() {
            Some(v) => write!(f, "LazyValue({v:?})"),
            None => write!(f, "LazyValue(<not yet computed>)"),
        }
    }
}

impl Default for LazyValue {
    fn default() -> Self {
        Self::new(|| Ok(Value::Null))
    }
}

/// The instant a statement started. Every clock function without arguments
/// reads it (`now()`, `current_timestamp`, `timestamp()`, `current_date`,
/// `current_time`, and `date()`, `time()`, `datetime()` and their `local`
/// and `zoned` forms), so every row of one statement sees one time and two
/// clock calls agree: ISO GQL and SQL fix the current datetime for a
/// statement, and openCypher's `timestamp()` "returns the same value during
/// one entire query". `rand()` is drawn per call. It also keeps the instant
/// the statement's transaction started, which openCypher's `transaction`
/// clocks (`date.transaction()`) read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatementClock {
    statement: grafeo_common::types::Timestamp,
    transaction: grafeo_common::types::Timestamp,
}

impl StatementClock {
    /// The clock of a statement that starts now, in a transaction of its own.
    #[must_use]
    pub fn now() -> Self {
        Self::at(grafeo_common::types::Timestamp::now())
    }

    /// The clock of a statement that started at `instant`, in a transaction
    /// of its own.
    #[must_use]
    pub const fn at(instant: grafeo_common::types::Timestamp) -> Self {
        Self {
            statement: instant,
            transaction: instant,
        }
    }

    /// The clock of the statement in a transaction that started at
    /// `started`.
    #[must_use]
    pub const fn in_transaction(self, started: grafeo_common::types::Timestamp) -> Self {
        Self {
            statement: self.statement,
            transaction: started,
        }
    }

    /// The instant the statement started.
    #[must_use]
    pub const fn instant(self) -> grafeo_common::types::Timestamp {
        self.statement
    }

    /// The instant the statement's transaction started.
    #[must_use]
    pub const fn transaction_instant(self) -> grafeo_common::types::Timestamp {
        self.transaction
    }
}

impl Default for StatementClock {
    /// The clock read when the context is made: a context made outside a
    /// session's statement still gives its evaluator one instant.
    fn default() -> Self {
        Self::now()
    }
}

/// Session-level context passed to the filter evaluator for introspection functions.
///
/// Lightweight strings (`current_schema`, `current_graph`) are stored directly.
/// Expensive introspection maps (`db_info`, `schema_info`) are lazily computed
/// on first access, so queries that never call `info()` or `schema()` pay zero cost.
#[derive(Debug, Clone, Default)]
pub struct SessionContext {
    /// Current session schema name (for `CURRENT_SCHEMA`).
    pub current_schema: Option<String>,
    /// Current session graph name (for `CURRENT_GRAPH`).
    pub current_graph: Option<String>,
    /// Home schema name (for `HOME_SCHEMA`); `None` is the default schema.
    pub home_schema: Option<String>,
    /// Home graph name (for `HOME_GRAPH`); `None` is the default graph.
    pub home_graph: Option<String>,
    /// How a comparison reads a zoned datetime or time against a local one:
    /// at the session time zone (GQL, SQL/PGQ), or as different types
    /// (Cypher).
    pub temporal_comparison: TemporalComparison,
    /// The language of the statement, whose value rules apply (see
    /// [`StatementLanguage`]).
    pub language: StatementLanguage,
    /// The instant the statement started, which the clock functions read.
    pub statement_clock: StatementClock,
    /// Lazily-computed `info()` result.
    pub db_info: LazyValue,
    /// Lazily-computed `schema()` result.
    pub schema_info: LazyValue,
    /// Where the statement's run raises its warnings, shared by every operator and worker of
    /// the run.
    pub warnings: Arc<WarningSink>,
}

/// A filter expression that can be evaluated.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum FilterExpression {
    /// `needle IN list` with a constant `list`, whose value is built once, and as a set when it is
    /// long, for the needles a set can answer.
    InConstantList {
        /// What the list is searched for.
        needle: Box<FilterExpression>,
        /// The list as written, which types its items.
        list: Box<FilterExpression>,
        /// The list's items.
        items: Arc<[Value]>,
        /// The list's items as a set, when it is long enough.
        set: Option<Arc<super::InSet>>,
    },
    /// A literal value.
    Literal(Value),
    /// A variable reference (column index).
    Variable(String),
    /// Property access on a variable.
    Property {
        /// The variable name.
        variable: String,
        /// The property name.
        property: String,
    },
    /// Binary operation.
    Binary {
        /// Left operand.
        left: Box<FilterExpression>,
        /// Operator.
        op: BinaryFilterOp,
        /// Right operand.
        right: Box<FilterExpression>,
    },
    /// Unary operation.
    Unary {
        /// Operator.
        op: UnaryFilterOp,
        /// Operand.
        operand: Box<FilterExpression>,
    },
    /// A call of a built-in function, resolved when the plan was made.
    FunctionCall {
        /// The function.
        function: BuiltinFunction,
        /// Arguments.
        args: Vec<FilterExpression>,
    },
    /// A call of a SPARQL function, by name: only the RDF planner's evaluator
    /// computes it, and this evaluator answers it with no value.
    SparqlCall {
        /// The function's name, as the query wrote it.
        name: String,
        /// Arguments.
        args: Vec<FilterExpression>,
    },
    /// List literal.
    List(Vec<FilterExpression>),
    /// Map literal (e.g., {name: 'Alix', age: 30}).
    Map(Vec<(String, FilterExpression)>),
    /// Index access (e.g., `list[0]`).
    IndexAccess {
        /// The base expression.
        base: Box<FilterExpression>,
        /// The index expression.
        index: Box<FilterExpression>,
    },
    /// Slice access (e.g., list[1..3]).
    SliceAccess {
        /// The base expression.
        base: Box<FilterExpression>,
        /// Start index (None means from beginning).
        start: Option<Box<FilterExpression>>,
        /// End index (None means to end).
        end: Option<Box<FilterExpression>>,
    },
    /// CASE expression.
    Case {
        /// Test expression (for simple CASE).
        operand: Option<Box<FilterExpression>>,
        /// WHEN clauses (condition, result).
        when_clauses: Vec<(FilterExpression, FilterExpression)>,
        /// ELSE clause.
        else_clause: Option<Box<FilterExpression>>,
    },
    /// Entity ID access.
    Id(String),
    /// Node labels access.
    Labels(String),
    /// The labels of a node variable as a group key: the store's label
    /// mask of the node, one integer (see `GraphStore::node_label_mask`),
    /// or its labels as [`Labels`](Self::Labels) gives them where the store
    /// has no mask. A grouping by `labels(n)` groups by it.
    LabelMask(String),
    /// A group key [`LabelMask`](Self::LabelMask) made, read from the
    /// column of a variable: the labels of an integer mask, sorted by name,
    /// and any other value as it is.
    LabelsOfMask(String),
    /// Edge type access.
    Type(String),
    /// List comprehension: [x IN list WHERE predicate | expression]
    ListComprehension {
        /// Variable name for each element.
        variable: String,
        /// The source list expression.
        list_expr: Box<FilterExpression>,
        /// Optional filter predicate.
        filter_expr: Option<Box<FilterExpression>>,
        /// The mapping expression for each element.
        map_expr: Box<FilterExpression>,
    },
    /// List predicate: all/any/none/single(x IN list WHERE pred).
    ListPredicate {
        /// The kind of list predicate.
        kind: ListPredicateKind,
        /// The iteration variable name.
        variable: String,
        /// The source list expression.
        list_expr: Box<FilterExpression>,
        /// The predicate to test for each element.
        predicate: Box<FilterExpression>,
    },
    /// EXISTS subquery over one edge, or one variable-length edge, between
    /// `start_var` and `end_var` (fast path): whether the pattern matches for
    /// the row. A pattern variable the row binds must match what the row
    /// holds (a null matches nothing); see [`ExpressionPredicate`] for a row
    /// that binds the end but not the start, or neither.
    ExistsSubquery {
        /// The pattern's start node variable.
        start_var: String,
        /// The pattern's other end.
        end_var: String,
        /// The pattern's edge variable, if it has one.
        edge_var: Option<String>,
        /// Direction of edge traversal, from the start.
        direction: Direction,
        /// Edge type filter (empty = match all types, multiple = match any),
        /// as the store names the types.
        edge_types: Vec<arcstr::ArcStr>,
        /// Labels the other end must have (single-edge patterns only).
        end_labels: Option<Vec<String>>,
        /// `Some(1)` for a variable-length pattern, `None` for one edge.
        min_hops: Option<u32>,
        /// Maximum number of hops of a variable-length pattern (`None`:
        /// unbounded).
        max_hops: Option<u32>,
    },
    /// COUNT subquery over one edge between `start_var` and `end_var` (fast
    /// path): how many edges match for the row, with the same rules as
    /// [`ExistsSubquery`](Self::ExistsSubquery).
    CountSubquery {
        /// The pattern's start node variable.
        start_var: String,
        /// The pattern's other end.
        end_var: String,
        /// The pattern's edge variable, if it has one.
        edge_var: Option<String>,
        /// Direction of edge traversal, from the start.
        direction: Direction,
        /// Edge type filter (empty = match all types, multiple = match any),
        /// as the store names the types.
        edge_types: Vec<arcstr::ArcStr>,
        /// Labels the other end must have.
        end_labels: Option<Vec<String>>,
    },
    /// reduce() accumulator: `reduce(acc = init, x IN list | expr)`.
    Reduce {
        /// Accumulator variable name.
        accumulator: String,
        /// Initial value for the accumulator.
        initial: Box<FilterExpression>,
        /// Iteration variable name.
        variable: String,
        /// List to iterate over.
        list: Box<FilterExpression>,
        /// Body expression (references both accumulator and variable).
        expression: Box<FilterExpression>,
    },
}

/// The kind of list predicate function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ListPredicateKind {
    /// all(x IN list WHERE pred): true if pred holds for every element.
    All,
    /// any(x IN list WHERE pred): true if pred holds for at least one element.
    Any,
    /// none(x IN list WHERE pred): true if pred holds for no element.
    None,
    /// single(x IN list WHERE pred): true if pred holds for exactly one element.
    Single,
}

/// Binary operators for filter expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BinaryFilterOp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
    /// Logical AND.
    And,
    /// Logical OR.
    Or,
    /// Logical XOR.
    Xor,
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Modulo.
    Mod,
    /// String starts with.
    StartsWith,
    /// String ends with.
    EndsWith,
    /// String contains.
    Contains,
    /// List membership.
    In,
    /// Regex match (=~).
    Regex,
    /// Power/exponentiation (^).
    Pow,
    /// SQL LIKE pattern matching (% = any chars, _ = single char).
    Like,
    /// String concatenation (||).
    Concat,
    /// The node or edge a pattern meets (the left variable) is the one a variable bound before
    /// (the right) holds: a value, or an element of the other kind, is refused (22G12), and a
    /// null meets nothing.
    SameElement,
}

/// Unary operators for filter expressions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum UnaryFilterOp {
    /// Logical NOT.
    Not,
    /// IS NULL.
    IsNull,
    /// IS NOT NULL.
    IsNotNull,
    /// Numeric negation.
    Neg,
    /// Unary plus: a number as it is; anything else, as for negation, is
    /// null.
    Pos,
}

/// What reading one property of a node or edge found.
enum PropertyRead {
    /// The entity is visible and has the property.
    Value(Value),
    /// The entity is visible without the property.
    Absent,
    /// The entity is not visible to the read.
    NotVisible,
}

impl ExpressionPredicate {
    /// Creates an expression predicate whose lookups read the store at
    /// `view`.
    pub fn new(
        expression: FilterExpression,
        variable_columns: HashMap<String, usize>,
        store: Arc<dyn GraphStore>,
        view: ReadView,
    ) -> Self {
        // Looked up for each variable of each row: a fast hash.
        let variable_columns: FxHashMap<String, usize> = variable_columns.into_iter().collect();
        let batch_plan = build_batch_plan(&expression, &variable_columns);
        Self {
            expression,
            variable_columns,
            store,
            view,
            session_context: SessionContext::default(),
            patterns: Arc::default(),
            errors: Arc::default(),
            batch_plan,
            batch_scratch: parking_lot::Mutex::new(BatchScratch::default()),
        }
    }

    /// The answer of a read of the store, or `otherwise` after recording
    /// the read's error, which fails the query (see [`ErrorSlot`]).
    fn seen<T>(&self, read: grafeo_common::utils::error::Result<T>, otherwise: T) -> T {
        match read {
            Ok(found) => found,
            Err(error) => {
                self.errors.record(OperatorError::from(error));
                otherwise
            }
        }
    }

    /// Sets the session context for introspection functions.
    pub fn with_session_context(mut self, context: SessionContext) -> Self {
        self.session_context = context;
        self
    }

    /// The value of `property` of node `id` as [`resolve_node`](Self::resolve_node)
    /// sees the node, read without building it.
    fn resolve_node_property(&self, id: NodeId, property: &str) -> PropertyRead {
        match self.seen(self.store.node_property(id, property, self.view), None) {
            Some(value) => PropertyRead::Value(value),
            None if self.seen(self.store.is_node_visible(id, self.view), false) => {
                PropertyRead::Absent
            }
            None => PropertyRead::NotVisible,
        }
    }

    /// The value of `property` of edge `id` as [`resolve_edge`](Self::resolve_edge)
    /// sees the edge (see [`resolve_node_property`](Self::resolve_node_property)).
    fn resolve_edge_property(
        &self,
        id: grafeo_common::types::EdgeId,
        property: &str,
    ) -> PropertyRead {
        match self.seen(self.store.edge_property(id, property, self.view), None) {
            Some(value) => PropertyRead::Value(value),
            None if self.seen(self.store.is_edge_visible(id, self.view), false) => {
                PropertyRead::Absent
            }
            None => PropertyRead::NotVisible,
        }
    }

    /// The labels of node `id` as this query sees the node, read without
    /// building it.
    fn resolve_labels(&self, id: NodeId) -> Option<smallvec::SmallVec<[arcstr::ArcStr; 2]>> {
        self.seen(self.store.node_labels(id, self.view), None)
    }

    /// `labels(n)` of node `id`: its labels as a list, sorted so that nodes
    /// with the same labels give the same list, whatever order they were
    /// written in.
    fn labels_list(&self, id: NodeId) -> Option<Value> {
        let mut labels = self.resolve_labels(id)?;
        labels.sort();
        Some(Value::List(labels.into_iter().map(Value::String).collect()))
    }

    /// Whether node `id` has `label` as this query sees the node: a label
    /// check, `None` for a node the query does not see.
    fn resolve_has_label(&self, id: NodeId, label: &str) -> Option<bool> {
        self.seen(self.store.node_has_label(id, label, self.view), None)
    }

    /// Node `node_id` as this query sees it.
    fn resolve_node(&self, node_id: NodeId) -> Option<Node> {
        self.seen(self.store.node(node_id, self.view), None)
    }

    /// Whether the edge has one of `edge_types` (any type when empty), as
    /// stored: the planner resolved the pattern's names to the stored ones.
    /// The type is read as this query sees the edge, so a transaction finds
    /// the type of an edge it created.
    fn edge_type_matches(&self, edge_id: EdgeId, edge_types: &[arcstr::ArcStr]) -> bool {
        if edge_types.is_empty() {
            return true;
        }
        self.seen(self.store.edge_type(edge_id, self.view), None)
            .is_some_and(|actual| edge_types.contains(&actual))
    }

    /// Whether this query sees an edge of `node` in `direction` of one of
    /// `edge_types` (any type when empty), stopping at the first (see
    /// [`GraphStore::has_edge`]).
    fn has_visible_edge(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: &[arcstr::ArcStr],
    ) -> bool {
        self.seen(
            self.store.has_edge(node, direction, edge_types, self.view),
            false,
        )
    }

    /// The edges of `node` in `direction` of one of `edge_types` (any type
    /// when empty) that this query sees, with the node at their other end
    /// (see [`GraphStore::edges`]): the store reads only those types' part
    /// of the node's edges, where a check of each edge's type would read
    /// all of them.
    fn visible_edges_from(
        &self,
        node: NodeId,
        direction: Direction,
        edge_types: &[arcstr::ArcStr],
    ) -> Vec<(NodeId, EdgeId)> {
        self.seen(
            self.store.edges(node, direction, edge_types, self.view),
            Vec::new(),
        )
    }

    /// Whether the node has every label of `labels` (any node when `None`).
    fn has_labels(&self, node_id: NodeId, labels: &Option<Vec<String>>) -> bool {
        labels
            .as_ref()
            .is_none_or(|labels| match labels.as_slice() {
                [label] => self.resolve_has_label(node_id, label) == Some(true),
                labels => self.resolve_labels(node_id).is_some_and(|names| {
                    labels
                        .iter()
                        .all(|label| names.iter().any(|name| name.as_str() == label))
                }),
            })
    }

    /// What the row binds the pattern variable `name` to, read with `read`.
    fn bound<T>(
        &self,
        name: &str,
        chunk: &DataChunk,
        row: usize,
        read: impl FnOnce(&ValueVector, usize) -> Option<T>,
    ) -> Bound<T> {
        match self
            .variable_columns
            .get(name)
            .and_then(|&index| chunk.column(index))
        {
            None => Bound::No,
            Some(column) => read(column, row).map_or(Bound::Null, Bound::To),
        }
    }

    /// Whether the row holds, for the pattern variable `name`, anything but a
    /// node (an edge, for `edge`) or a null: a reference of the other kind or
    /// a value, which is recorded as an operand of the wrong kind (22G12) by
    /// the check of [`node_at`](super::node_at) and [`edge_at`](super::edge_at).
    fn refused_reference(&self, name: &str, edge: bool, chunk: &DataChunk, row: usize) -> bool {
        let Some(column) = self
            .variable_columns
            .get(name)
            .and_then(|&index| chunk.column(index))
        else {
            return false;
        };
        let checked = if edge {
            super::edge_at(column, row).map(|_| ())
        } else {
            super::node_at(column, row).map(|_| ())
        };
        match checked {
            Ok(()) => false,
            Err(error) => {
                self.errors.record(error);
                true
            }
        }
    }

    /// Whether the element `fresh` a pattern met is the one `bound` holds (see
    /// [`BinaryFilterOp::SameElement`]): `bound` is read as an element of the kind of `fresh`.
    fn same_element_again(
        &self,
        fresh: &FilterExpression,
        bound: &FilterExpression,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        let column = |variable: &FilterExpression| match variable {
            FilterExpression::Variable(name) => chunk.column(*self.variable_columns.get(name)?),
            _ => None,
        };
        let (fresh, bound) = (column(fresh)?, column(bound)?);
        let same = if super::id_kind(fresh) == Some(super::IdKind::Edge) {
            super::edge_at(bound, row).map(|id| Some(id? == fresh.get_edge_id(row)?))
        } else {
            super::node_at(bound, row).map(|id| Some(id? == fresh.get_node_id(row)?))
        };
        match same {
            Ok(same) => Some(same.map_or(Value::Null, Value::Bool)),
            Err(error) => self.fail(error),
        }
    }

    /// The element the SAME or ALL_DIFFERENT argument `arg` holds in the row:
    /// its id and whether it is an edge; `None` for anything but a variable
    /// holding a node or an edge.
    fn element_at(
        &self,
        arg: &FilterExpression,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<(u64, bool)> {
        let FilterExpression::Variable(var) = arg else {
            return None;
        };
        let column = chunk.column(*self.variable_columns.get(var)?)?;
        Some(match column.data_type() {
            LogicalType::Node => (column.get_node_id(row)?.0, false),
            LogicalType::Edge => (column.get_edge_id(row)?.0, true),
            _ => match column.get_value(row)? {
                Value::NodeRef(id) => (id.0, false),
                Value::EdgeRef(id) => (id.0, true),
                _ => return None,
            },
        })
    }

    /// The nodes this query sees, its transaction's own included.
    fn visible_nodes(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.seen(self.store.node_ids(self.view), Vec::new())
            .into_iter()
    }

    /// How many matches a fast-path `EXISTS` or `COUNT` pattern has for the
    /// row, counting up to `limit` (`EXISTS` needs one).
    ///
    /// The subquery pattern shares a variable with the row when the row binds
    /// it: an end or edge the row binds must be that node or edge, and one the
    /// row holds as null matches nothing. A row that binds the edge is
    /// answered from that edge; one that binds the end but not the start has
    /// its edges found from the end; one that binds none of them, which makes
    /// the subquery the same for every row, from every node.
    fn subquery_matches(
        &self,
        pattern: &SubqueryPattern<'_>,
        chunk: &DataChunk,
        row: usize,
        limit: usize,
    ) -> usize {
        if [(pattern.start, false), (pattern.end, false)]
            .into_iter()
            // A variable-length pattern binds its edge variable to a list.
            .chain(
                pattern
                    .edge
                    .filter(|_| !matches!(pattern.hops, Hops::Path(_)))
                    .map(|edge| (edge, true)),
            )
            .any(|(name, edge)| self.refused_reference(name, edge, chunk, row))
        {
            return 0;
        }
        let (start, end) = match (
            self.bound(pattern.start, chunk, row, checked_node),
            self.bound(pattern.end, chunk, row, checked_node),
        ) {
            (Bound::Null, _) | (_, Bound::Null) => return 0,
            (start, end) => (start.node(), end.node()),
        };
        if let Hops::Path(max_hops) = pattern.hops {
            return usize::from(self.path_exists(pattern, chunk, row, start, end, max_hops));
        }
        match pattern
            .edge
            .map_or(Bound::No, |name| self.bound(name, chunk, row, checked_edge))
        {
            Bound::Null => return 0,
            Bound::To(edge) => {
                return self
                    .bound_edge_matches(edge, start, end, pattern)
                    .min(limit);
            }
            Bound::No => {}
        }
        match (start, end) {
            // EXISTS of one edge from the row's node, to any node: the
            // first edge the store finds answers it.
            (Some(start), None) if limit == 1 && pattern.end_labels.is_none() => {
                usize::from(self.has_visible_edge(start, pattern.direction, pattern.edge_types))
            }
            (Some(start), end) => self
                .visible_edges_from(start, pattern.direction, pattern.edge_types)
                .into_iter()
                .filter(|&(other, _)| {
                    end.is_none_or(|end| end == other) && self.has_labels(other, pattern.end_labels)
                })
                .take(limit)
                .count(),
            (None, Some(end)) => {
                if !self.has_labels(end, pattern.end_labels) {
                    return 0;
                }
                if limit == 1 {
                    return usize::from(self.has_visible_edge(
                        end,
                        pattern.direction.reverse(),
                        pattern.edge_types,
                    ));
                }
                self.visible_edges_from(end, pattern.direction.reverse(), pattern.edge_types)
                    .into_iter()
                    .take(limit)
                    .count()
            }
            (None, None) => {
                let mut found = 0;
                for start in self.visible_nodes() {
                    found += self
                        .visible_edges_from(start, pattern.direction, pattern.edge_types)
                        .into_iter()
                        .filter(|&(other, _)| self.has_labels(other, pattern.end_labels))
                        .take(limit - found)
                        .count();
                    if found == limit {
                        break;
                    }
                }
                found
            }
        }
    }

    /// How often the row's edge matches a one-edge pattern between `start`
    /// and `end` (the nodes the row binds, if any): once, or once each way
    /// for an undirected pattern with free ends, as walking the edges of
    /// every node would find it (a self-loop too).
    fn bound_edge_matches(
        &self,
        edge: EdgeId,
        start: Option<NodeId>,
        end: Option<NodeId>,
        pattern: &SubqueryPattern<'_>,
    ) -> usize {
        let Some(record) = self.resolve_edge(edge) else {
            return 0;
        };
        if !self.edge_type_matches(edge, pattern.edge_types) {
            return 0;
        }
        // The edge read from the start: forward from its source, backward
        // from its target.
        let forward = matches!(pattern.direction, Direction::Outgoing | Direction::Both)
            .then_some((record.src, record.dst));
        let backward = matches!(pattern.direction, Direction::Incoming | Direction::Both)
            .then_some((record.dst, record.src));
        [forward, backward]
            .into_iter()
            .flatten()
            .filter(|&(from, to)| {
                start.map_or_else(|| self.resolve_node(from).is_some(), |start| start == from)
                    && end.is_none_or(|end| end == to)
                    && self.has_labels(to, pattern.end_labels)
            })
            .count()
    }

    /// Whether a variable-length fast-path pattern (1 to `max_hops` edges,
    /// any number when `None`) matches for the row; `start` and `end` are the
    /// nodes the row binds. A path from an unbound end exists when its first
    /// edge does.
    fn path_exists(
        &self,
        pattern: &SubqueryPattern<'_>,
        chunk: &DataChunk,
        row: usize,
        start: Option<NodeId>,
        end: Option<NodeId>,
        max_hops: Option<u32>,
    ) -> bool {
        if let Some(name) = pattern.edge {
            match self.bound(name, chunk, row, edge_id_list) {
                Bound::Null => return false,
                Bound::To(edges) => {
                    return self.path_follows(&edges, start, end, pattern, max_hops);
                }
                Bound::No => {}
            }
        }
        let has_edge = |node: NodeId, direction: Direction| {
            self.has_visible_edge(node, direction, pattern.edge_types)
        };
        match (start, end) {
            (Some(start), Some(end)) => self.reaches(start, end, pattern, max_hops),
            (Some(start), None) => has_edge(start, pattern.direction),
            (None, Some(end)) => has_edge(end, pattern.direction.reverse()),
            (None, None) => self
                .visible_nodes()
                .any(|node| has_edge(node, pattern.direction)),
        }
    }

    /// Whether `to` is reached from `from` over 1 to `max_hops` edges of the
    /// pattern (any number when `None`).
    fn reaches(
        &self,
        from: NodeId,
        to: NodeId,
        pattern: &SubqueryPattern<'_>,
        max_hops: Option<u32>,
    ) -> bool {
        // `from` is not marked seen, so a cycle back to it counts.
        let mut seen = std::collections::HashSet::new();
        let mut frontier = vec![from];
        let mut hops = 0;
        while !frontier.is_empty() && max_hops.is_none_or(|max| hops < max) {
            hops += 1;
            let mut next = Vec::new();
            for node in frontier {
                for (other, _) in
                    self.visible_edges_from(node, pattern.direction, pattern.edge_types)
                {
                    if other == to {
                        return true;
                    }
                    if seen.insert(other) {
                        next.push(other);
                    }
                }
            }
            frontier = next;
        }
        false
    }

    /// Whether `edges` are a path of the pattern, one after the other: 1 to
    /// `max_hops` edges of its types in its direction, from `start` and to
    /// `end` when the row binds them.
    fn path_follows(
        &self,
        edges: &[EdgeId],
        start: Option<NodeId>,
        end: Option<NodeId>,
        pattern: &SubqueryPattern<'_>,
        max_hops: Option<u32>,
    ) -> bool {
        if max_hops.is_some_and(|max| usize::try_from(max).is_ok_and(|max| edges.len() > max)) {
            return false;
        }
        let Some(first) = edges.first().and_then(|&id| self.resolve_edge(id)) else {
            return false;
        };
        let starts = match (start, pattern.direction) {
            (Some(start), _) => vec![start],
            (None, Direction::Outgoing) => vec![first.src],
            (None, Direction::Incoming) => vec![first.dst],
            (None, Direction::Both) => vec![first.src, first.dst],
        };
        starts.into_iter().any(|mut node| {
            for &id in edges {
                let Some(edge) = self.resolve_edge(id) else {
                    return false;
                };
                if !self.edge_type_matches(id, pattern.edge_types) {
                    return false;
                }
                node = match pattern.direction {
                    Direction::Outgoing if edge.src == node => edge.dst,
                    Direction::Incoming if edge.dst == node => edge.src,
                    Direction::Both if edge.src == node => edge.dst,
                    Direction::Both if edge.dst == node => edge.src,
                    _ => return false,
                };
            }
            end.is_none_or(|end| end == node)
        })
    }

    /// Edge `edge_id` as this query sees it.
    fn resolve_edge(&self, edge_id: grafeo_common::types::EdgeId) -> Option<Edge> {
        self.seen(self.store.edge(edge_id, self.view), None)
    }

    /// The node `expr` yields at `row`: the node of a node variable, or a
    /// node taken from a list, a map or a function (`head(ns)`, `x.msg`,
    /// `startNode(r)`, see [`shape`](Self::shape)).
    fn node_of(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> Option<Node> {
        self.resolve_node(self.node_id_of(expr, chunk, row)?)
    }

    /// The ID of the node [`node_of`](Self::node_of) finds, without
    /// building the node.
    fn node_id_of(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> Option<NodeId> {
        match expr {
            FilterExpression::Variable(var) => chunk
                .column(*self.variable_columns.get(var)?)?
                .get_node_id(row),
            _ => self
                .entity_id(expr, &LogicalType::Node, chunk, row)
                .map(NodeId::new),
        }
    }

    /// The edge `expr` yields at `row`, as [`node_of`](Self::node_of) finds
    /// a node.
    fn edge_of(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> Option<Edge> {
        self.resolve_edge(self.edge_id_of(expr, chunk, row)?)
    }

    /// The ID of the edge [`edge_of`](Self::edge_of) finds, without
    /// building the edge.
    fn edge_id_of(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> Option<EdgeId> {
        match expr {
            FilterExpression::Variable(var) => chunk
                .column(*self.variable_columns.get(var)?)?
                .get_edge_id(row),
            _ => self
                .entity_id(expr, &LogicalType::Edge, chunk, row)
                .map(EdgeId::new),
        }
    }

    /// What `expr` yields at `row` holds, as [`shape`](Self::shape) says it, or
    /// for a value whose type is lost (an item of a list in a column of any
    /// value) the references in it.
    fn shape_of_value(
        &self,
        expr: &FilterExpression,
        chunk: &DataChunk,
        row: usize,
    ) -> LogicalType {
        match self.shape(expr, chunk, row) {
            LogicalType::Any => self
                .eval_expr(expr, chunk, row)
                .map_or(LogicalType::Any, |value| {
                    super::project::reference_shape(&value)
                }),
            known => known,
        }
    }

    /// The ID `expr` yields at `row` when it yields a `kind` (a node or an
    /// edge), see [`shape_of_value`](Self::shape_of_value).
    fn entity_id(
        &self,
        expr: &FilterExpression,
        kind: &LogicalType,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<u64> {
        if self.shape_of_value(expr, chunk, row) != *kind {
            return None;
        }
        match self.eval_expr(expr, chunk, row)? {
            Value::Int64(id) => u64::try_from(id).ok(),
            Value::NodeRef(id) => Some(id.as_u64()),
            Value::EdgeRef(id) => Some(id.as_u64()),
            _ => None,
        }
    }

    /// Evaluates the expression for a specific row in a chunk, returning the result value.
    /// This is useful for evaluating expressions in contexts like RETURN clauses.
    ///
    /// # Errors
    ///
    /// An error of the evaluation that fails the query, such as an integer
    /// overflow or a division by zero.
    pub fn eval_at(&self, chunk: &DataChunk, row: usize) -> Result<Option<Value>, OperatorError> {
        let value = self.eval_expr(&self.expression, chunk, row);
        self.errors.take().map_or(Ok(value), Err)
    }

    /// [`eval_at`](Self::eval_at), and which part of the expression the
    /// value came from when it is a CASE, a `coalesce`, an index, a `+` or a `||`
    /// (see [`ChosenPart`]); each part is evaluated once, as `eval_at` does.
    ///
    /// # Errors
    ///
    /// As [`eval_at`](Self::eval_at).
    pub fn eval_choosing(
        &self,
        chunk: &DataChunk,
        row: usize,
    ) -> Result<(Option<Value>, ChosenPart), OperatorError> {
        let chosen = self.eval_choosing_expr(&self.expression, chunk, row);
        self.errors.take().map_or(Ok(chosen), Err)
    }

    fn eval_choosing_expr(
        &self,
        expr: &FilterExpression,
        chunk: &DataChunk,
        row: usize,
    ) -> (Option<Value>, ChosenPart) {
        match expr {
            FilterExpression::Case {
                operand,
                when_clauses,
                else_clause,
            } => match self.case_part(operand.as_deref(), when_clauses, chunk, row) {
                Some(index) => (
                    self.eval_expr(&when_clauses[index].1, chunk, row),
                    ChosenPart::Part(index),
                ),
                None => match else_clause {
                    Some(else_expr) => (
                        self.eval_expr(else_expr, chunk, row),
                        ChosenPart::Part(when_clauses.len()),
                    ),
                    None => (Some(Value::Null), ChosenPart::None),
                },
            },
            FilterExpression::FunctionCall {
                function: BuiltinFunction::Coalesce,
                args,
            } => match self.coalesce_part(args, chunk, row) {
                Some((value, index)) => (Some(value), ChosenPart::Part(index)),
                None => (Some(Value::Null), ChosenPart::None),
            },
            FilterExpression::IndexAccess { base, index } => {
                // As the ordinary arm: no index is read without a base.
                let Some(base_val) = self.eval_expr(base, chunk, row) else {
                    return (None, ChosenPart::None);
                };
                let Some(index_val) = self.eval_expr(index, chunk, row) else {
                    return (None, ChosenPart::None);
                };
                let part = match (&base_val, &index_val) {
                    (Value::List(items), Value::Int64(i)) => {
                        list_position(items.len(), *i).map_or(ChosenPart::None, ChosenPart::Part)
                    }
                    _ => ChosenPart::None,
                };
                (
                    self.index_access(base, &base_val, &index_val, chunk, row),
                    part,
                )
            }
            FilterExpression::Binary {
                left,
                op: op @ (BinaryFilterOp::Add | BinaryFilterOp::Concat),
                right,
            } => {
                // As the binary arm reads them: a `+` takes a missing value as
                // a null, and a `||` with one has no value.
                let (left_val, right_val) = if *op == BinaryFilterOp::Add {
                    (
                        self.eval_expr(left, chunk, row).unwrap_or(Value::Null),
                        self.eval_expr(right, chunk, row).unwrap_or(Value::Null),
                    )
                } else {
                    let Some(left_val) = self.eval_expr(left, chunk, row) else {
                        return (None, ChosenPart::None);
                    };
                    let Some(right_val) = self.eval_expr(right, chunk, row) else {
                        return (None, ChosenPart::None);
                    };
                    (left_val, right_val)
                };
                let left_items = match &left_val {
                    Value::List(items) => items.len(),
                    _ => 1,
                };
                let value = self.binary_values(left, &left_val, *op, right, &right_val, chunk, row);
                let part = if matches!(value, Some(Value::List(_))) {
                    ChosenPart::Joined(left_items)
                } else {
                    ChosenPart::None
                };
                (value, part)
            }
            other => (self.eval_expr(other, chunk, row), ChosenPart::None),
        }
    }

    /// Records `error`, which fails the query (see [`ErrorSlot`]), and gives
    /// the `None` evaluation goes on with.
    fn fail(&self, error: OperatorError) -> Option<Value> {
        self.errors.record(error);
        None
    }

    /// Evaluates the expression for a row, returning the result value.
    fn eval(&self, chunk: &DataChunk, row: usize) -> Option<Value> {
        self.eval_expr(&self.expression, chunk, row)
    }

    fn eval_expr(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> Option<Value> {
        match expr {
            FilterExpression::Literal(v) => Some(v.clone()),
            FilterExpression::Variable(name) => {
                let col_idx = *self.variable_columns.get(name)?;
                chunk.column(col_idx)?.kept_value(row)
            }
            FilterExpression::Property { variable, property } => {
                let col_idx = *self.variable_columns.get(variable)?;
                if let BatchLookup::Hit(cached) =
                    lookup_batched_property(chunk, col_idx, property, row)
                {
                    return cached;
                }
                let col = chunk.column(col_idx)?;
                // Try as node first, then as edge: an entity not visible to
                // the read lets the next interpretation try.
                if let Some(node_id) = col.get_node_id(row) {
                    match self.resolve_node_property(node_id, property) {
                        PropertyRead::Value(value) => return Some(value),
                        PropertyRead::Absent => return None,
                        PropertyRead::NotVisible => {}
                    }
                }
                if let Some(edge_id) = col.get_edge_id(row) {
                    match self.resolve_edge_property(edge_id, property) {
                        PropertyRead::Value(value) => return Some(value),
                        PropertyRead::Absent => return None,
                        PropertyRead::NotVisible => {}
                    }
                }
                match col.get_value(row)? {
                    // A key of a map value (e.g. from UNWIND with map elements)
                    Value::Map(map) => map.get(&PropertyKey::new(property)).cloned(),
                    // A component of a temporal value or a point (`d.month`, `p.x`)
                    value => value.component(property),
                }
            }
            FilterExpression::InConstantList {
                needle,
                list,
                items,
                set,
            } => self.eval_in_constant_list(needle, list, items, set.as_deref(), chunk, row),
            FilterExpression::Binary { left, op, right } => {
                if *op == BinaryFilterOp::SameElement {
                    return self.same_element_again(left, right, chunk, row);
                }
                // For IN operator, right side is a list that we evaluate specially
                if *op == BinaryFilterOp::In {
                    // A needle with no value is a null, which `IN []` still
                    // answers with false.
                    let left_val = self.eval_expr(left, chunk, row).unwrap_or(Value::Null);
                    return self.eval_in_operator(left, &left_val, right, chunk, row);
                }
                // For logical operators (AND/OR/XOR), treat missing values as
                // NULL so three-valued logic works correctly. Without this,
                // `NULL OR true` would short-circuit to None instead of true.
                if matches!(
                    op,
                    BinaryFilterOp::And | BinaryFilterOp::Or | BinaryFilterOp::Xor
                ) {
                    let left_val = self.eval_expr(left, chunk, row).unwrap_or(Value::Null);
                    // A false left side decides an AND and a true one an OR:
                    // the right side is not evaluated, so a guard such as
                    // `n.v <> 0 AND 10 / n.v > 1` keeps its rows from failing.
                    match (op, left_val.as_bool()) {
                        (BinaryFilterOp::And, Some(false)) => return Some(Value::Bool(false)),
                        (BinaryFilterOp::Or, Some(true)) => return Some(Value::Bool(true)),
                        _ => {}
                    }
                    let right_val = self.eval_expr(right, chunk, row).unwrap_or(Value::Null);
                    return self.eval_binary_op(&left_val, *op, &right_val);
                }
                // A `+` reads a missing value (a property the entity does not have) as a null,
                // as a list literal does: Cypher's `+` keeps it as an element of a list.
                let (left_val, right_val) = if *op == BinaryFilterOp::Add {
                    (
                        self.eval_expr(left, chunk, row).unwrap_or(Value::Null),
                        self.eval_expr(right, chunk, row).unwrap_or(Value::Null),
                    )
                } else {
                    (
                        self.eval_expr(left, chunk, row)?,
                        self.eval_expr(right, chunk, row)?,
                    )
                };
                self.binary_values(left, &left_val, *op, right, &right_val, chunk, row)
            }
            FilterExpression::Unary { op, operand } => {
                let val = self.eval_expr(operand, chunk, row);
                self.eval_unary_op(*op, val)
            }
            FilterExpression::FunctionCall { function, args } => {
                self.eval_function(*function, args, chunk, row)
            }
            FilterExpression::SparqlCall { .. } => None,
            // A list literal has one item per expression and a map literal one
            // entry per key: an expression without a value (a property of a
            // null entity, a property the entity does not have) is a null.
            FilterExpression::List(items) => {
                let values: Vec<Value> = items
                    .iter()
                    .map(|item| self.eval_expr(item, chunk, row).unwrap_or(Value::Null))
                    .collect();
                Some(Value::List(values.into()))
            }
            FilterExpression::Map(pairs) => {
                let mut map = BTreeMap::new();
                for (k, v) in pairs {
                    let val = self.eval_expr(v, chunk, row);
                    if k == "*" {
                        // AllProperties marker: flatten the inner map into the result
                        if let Some(Value::Map(inner)) = val {
                            map.extend(inner.iter().map(|(pk, pv)| (pk.clone(), pv.clone())));
                        }
                    } else {
                        map.insert(PropertyKey::new(k.as_str()), val.unwrap_or(Value::Null));
                    }
                }
                Some(Value::Map(Arc::new(map)))
            }
            FilterExpression::IndexAccess { base, index } => {
                let base_val = self.eval_expr(base, chunk, row)?;
                let index_val = self.eval_expr(index, chunk, row)?;
                self.index_access(base, &base_val, &index_val, chunk, row)
            }
            FilterExpression::SliceAccess { base, start, end } => {
                let base_val = self.eval_expr(base, chunk, row)?;
                // A bound left out is the start or the end (`Some(None)`); one
                // given as null makes the slice null (`None`).
                let bound = |bound: &Option<Box<FilterExpression>>| match bound.as_deref() {
                    None => Some(None),
                    Some(bound) => match self.eval_expr(bound, chunk, row) {
                        Some(Value::Int64(i)) => Some(Some(i)),
                        Some(Value::Null) | None => None,
                        Some(_) => Some(None),
                    },
                };
                let (start, end) = (bound(start)?, bound(end)?);
                match &base_val {
                    Value::List(items) => {
                        let range = super::project::slice_range(items.len(), start, end);
                        Some(Value::List(items[range].to_vec().into()))
                    }
                    Value::String(s) => {
                        let chars: Vec<char> = s.chars().collect();
                        let range = super::project::slice_range(chars.len(), start, end);
                        Some(Value::String(
                            chars[range].iter().collect::<String>().into(),
                        ))
                    }
                    _ => None,
                }
            }
            FilterExpression::Case {
                operand,
                when_clauses,
                else_clause,
            } => self.eval_case(
                operand.as_deref(),
                when_clauses,
                else_clause.as_deref(),
                chunk,
                row,
            ),
            FilterExpression::Id(variable) => {
                let col_idx = *self.variable_columns.get(variable)?;
                let col = chunk.column(col_idx)?;
                // Try as node first, then as edge
                if let Some(node_id) = col.get_node_id(row) {
                    // reason: entity IDs stored as i64 values, standard encoding
                    #[allow(clippy::cast_possible_wrap)]
                    Some(Value::Int64(node_id.0 as i64))
                } else {
                    col.get_edge_id(row)
                        // reason: entity IDs stored as i64 values, standard encoding
                        .map(|edge_id| {
                            // reason: entity IDs are sequential counters, well within i64::MAX
                            #[allow(clippy::cast_possible_wrap)]
                            let val = Value::Int64(edge_id.0 as i64);
                            val
                        })
                }
            }
            FilterExpression::Labels(variable) => {
                let col_idx = *self.variable_columns.get(variable)?;
                let col = chunk.column(col_idx)?;
                let node_id = col.get_node_id(row)?;
                self.labels_list(node_id)
            }
            FilterExpression::LabelMask(variable) => {
                let col_idx = *self.variable_columns.get(variable)?;
                let node_id = chunk.column(col_idx)?.get_node_id(row)?;
                match self.seen(self.store.node_label_mask(node_id, self.view), None) {
                    // The mask's 64 bits, kept as one integer key.
                    Some(mask) => Some(Value::Int64(i64::from_ne_bytes(mask.to_ne_bytes()))),
                    None => self.labels_list(node_id),
                }
            }
            FilterExpression::LabelsOfMask(variable) => {
                let col_idx = *self.variable_columns.get(variable)?;
                match chunk.column(col_idx)?.get_value(row)? {
                    Value::Int64(mask) => {
                        let mask = u64::from_ne_bytes(mask.to_ne_bytes());
                        let mut names = self.store.label_mask_names(mask).ok()?;
                        names.sort();
                        Some(Value::List(names.into_iter().map(Value::String).collect()))
                    }
                    other => Some(other),
                }
            }
            FilterExpression::Type(variable) => {
                let col_idx = *self.variable_columns.get(variable)?;
                let col = chunk.column(col_idx)?;
                let edge_id = col.get_edge_id(row)?;
                let edge = self.resolve_edge(edge_id)?;
                Some(Value::String(edge.edge_type.clone()))
            }
            FilterExpression::ListComprehension {
                variable,
                list_expr,
                filter_expr,
                map_expr,
            } => {
                let shape = self.shape(list_expr, chunk, row);
                let items = Self::list_items(self.eval_expr(list_expr, chunk, row)?)?;
                let mut scope = ItemScope::new(self, &[variable], chunk, row);
                let mut result = Vec::with_capacity(items.len());
                for (position, item) in items.iter().enumerate() {
                    scope.bind(0, item, &item_shape(&shape, position));
                    let passes = filter_expr
                        .as_ref()
                        .is_none_or(|filter| matches!(scope.eval(filter), Some(Value::Bool(true))));
                    if passes {
                        result.push(scope.eval(map_expr).unwrap_or(Value::Null));
                    }
                }
                Some(Value::List(result.into()))
            }
            FilterExpression::ListPredicate {
                kind,
                variable,
                list_expr,
                predicate,
            } => {
                let shape = self.shape(list_expr, chunk, row);
                let items = Self::list_items(self.eval_expr(list_expr, chunk, row)?)?;
                let mut scope = ItemScope::new(self, &[variable], chunk, row);
                // Three-valued: an item whose predicate is not a boolean
                // (null) could be either, so it decides only where a true or
                // false item does not.
                let (mut trues, mut falses) = (0usize, 0usize);
                for (position, item) in items.iter().enumerate() {
                    scope.bind(0, item, &item_shape(&shape, position));
                    match scope.eval(predicate) {
                        Some(Value::Bool(true)) => trues += 1,
                        Some(Value::Bool(false)) => falses += 1,
                        _ => {}
                    }
                }
                let unknown = items.len() - trues - falses > 0;
                let result = match kind {
                    ListPredicateKind::All if falses > 0 => Some(false),
                    ListPredicateKind::Any | ListPredicateKind::None if trues > 0 => {
                        Some(matches!(kind, ListPredicateKind::Any))
                    }
                    ListPredicateKind::Single if trues > 1 => Some(false),
                    _ if unknown => None,
                    ListPredicateKind::All => Some(true),
                    ListPredicateKind::Any => Some(false),
                    ListPredicateKind::None => Some(true),
                    ListPredicateKind::Single => Some(trues == 1),
                };
                Some(result.map_or(Value::Null, Value::Bool))
            }
            FilterExpression::ExistsSubquery {
                start_var,
                end_var,
                edge_var,
                direction,
                edge_types,
                end_labels,
                min_hops,
                max_hops,
            } => {
                let pattern = SubqueryPattern {
                    start: start_var,
                    end: end_var,
                    edge: edge_var.as_deref(),
                    direction: *direction,
                    edge_types,
                    end_labels,
                    hops: if min_hops.is_some() {
                        Hops::Path(*max_hops)
                    } else {
                        Hops::One
                    },
                };
                Some(Value::Bool(
                    self.subquery_matches(&pattern, chunk, row, 1) > 0,
                ))
            }
            FilterExpression::CountSubquery {
                start_var,
                end_var,
                edge_var,
                direction,
                edge_types,
                end_labels,
            } => {
                let pattern = SubqueryPattern {
                    start: start_var,
                    end: end_var,
                    edge: edge_var.as_deref(),
                    direction: *direction,
                    edge_types,
                    end_labels,
                    hops: Hops::One,
                };
                let count = self.subquery_matches(&pattern, chunk, row, usize::MAX);
                Some(Value::Int64(i64::try_from(count).unwrap_or(i64::MAX)))
            }
            FilterExpression::Reduce {
                accumulator,
                initial,
                variable,
                list,
                expression,
            } => {
                let shape = self.shape(list, chunk, row);
                let mut acc = self.eval_expr(initial, chunk, row)?;
                let items = Self::list_items(self.eval_expr(list, chunk, row)?)?;
                let mut scope = ItemScope::new(self, &[accumulator, variable], chunk, row);
                for (position, item) in items.iter().enumerate() {
                    scope.bind(0, &acc, &LogicalType::Any);
                    scope.bind(1, item, &item_shape(&shape, position));
                    acc = scope.eval(expression)?;
                }
                Some(acc)
            }
        }
    }

    /// The items of a list a comprehension, list predicate or `reduce`
    /// iterates over (a vector counts as a list of floats), or `None` for any
    /// other value.
    fn list_items(value: Value) -> Option<Vec<Value>> {
        match value {
            Value::List(items) => Some(items.to_vec()),
            Value::Vector(vector) => Some(
                vector
                    .iter()
                    .map(|&f| Value::Float64(f64::from(f)))
                    .collect(),
            ),
            _ => None,
        }
    }

    /// The properties of the node or edge the variable's column holds at
    /// `row`, taken from the entity the store resolves (no copy). An edge
    /// column holds edges and a node column nodes, and in a column of any value
    /// a reference says which it is. `None` for a value that is neither.
    fn element_properties(
        &self,
        variable: &str,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<PropertyMap> {
        let column = chunk.column(*self.variable_columns.get(variable)?)?;
        let node = || Some(self.resolve_node(column.get_node_id(row)?)?.properties);
        let edge = || Some(self.resolve_edge(column.get_edge_id(row)?)?.properties);
        match column.data_type() {
            LogicalType::Edge => edge(),
            LogicalType::Node => node(),
            _ => node().or_else(edge),
        }
    }

    /// The properties of the node or edge `expr` yields at `row`: of a
    /// variable, or one an expression yields (`l[0]`, `m.x`, as `id` reads it).
    fn properties_of(
        &self,
        expr: &FilterExpression,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<PropertyMap> {
        match expr {
            FilterExpression::Variable(variable) => self.element_properties(variable, chunk, row),
            _ => self
                .node_of(expr, chunk, row)
                .map(|node| node.properties)
                .or_else(|| self.edge_of(expr, chunk, row).map(|edge| edge.properties)),
        }
    }

    /// Where what `expr` yields at `row` holds nodes or edges, as ids, as
    /// the type that says it (see [`EntityValue`](super::EntityValue)):
    /// `Node` or `Edge` for one, a list of them, a map that holds them
    /// (`Struct`), a list literal of mixed kinds (`Tuple`) or a path. A
    /// column gives its type (the planner types a column by what it holds);
    /// `nodes(p)`, `relationships(p)`, `startNode(r)` and `endNode(r)` give
    /// theirs; list and map literals, keys, items, slices, `head`, `last`,
    /// `tail` and `reverse` follow what they are made of or read from. A
    /// plain value, and anything else, is `Any`.
    fn shape(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> LogicalType {
        let column = |name: &str| {
            self.variable_columns
                .get(name)
                .and_then(|&index| chunk.column(index))
        };
        match expr {
            FilterExpression::Variable(name) => {
                column(name).map_or(LogicalType::Any, |column| column.data_type().clone())
            }
            FilterExpression::Property { variable, property } => column(variable)
                .map_or(LogicalType::Any, |column| {
                    field_type(column.data_type(), property)
                }),
            FilterExpression::IndexAccess { base, index } => {
                let base = self.shape(base, chunk, row);
                if !holds_entities(&base) {
                    return LogicalType::Any;
                }
                match self.eval_expr(index, chunk, row) {
                    Some(Value::String(key)) => field_type(&base, &key),
                    Some(Value::Int64(position)) => item_type_at(&base, position),
                    _ => LogicalType::Any,
                }
            }
            FilterExpression::SliceAccess { base, start, end } => {
                let base = self.shape(base, chunk, row);
                let bound = |bound: &Option<Box<FilterExpression>>| match bound
                    .as_deref()
                    .and_then(|bound| self.eval_expr(bound, chunk, row))
                {
                    Some(Value::Int64(i)) => Some(i),
                    _ => None,
                };
                slice_type(base, bound(start), bound(end))
            }
            FilterExpression::FunctionCall { function, args } => {
                let argument = || {
                    args.first()
                        .map_or(LogicalType::Any, |list| self.shape(list, chunk, row))
                };
                match function {
                    BuiltinFunction::Nodes => LogicalType::List(Box::new(LogicalType::Node)),
                    BuiltinFunction::Edges => LogicalType::List(Box::new(LogicalType::Edge)),
                    BuiltinFunction::StartNode | BuiltinFunction::EndNode => LogicalType::Node,
                    BuiltinFunction::Head => item_type_at(&argument(), 0),
                    BuiltinFunction::Last => item_type_at(&argument(), -1),
                    BuiltinFunction::Tail => slice_type(argument(), Some(1), None),
                    BuiltinFunction::Reverse => reversed_type(argument()),
                    _ => LogicalType::Any,
                }
            }
            FilterExpression::List(items) => list_type(
                items
                    .iter()
                    .map(|item| self.shape(item, chunk, row))
                    .collect(),
            ),
            FilterExpression::Map(pairs) => struct_type(
                pairs
                    .iter()
                    .filter(|(key, _)| key != "*")
                    .map(|(key, value)| (key.clone(), self.shape(value, chunk, row)))
                    .collect(),
            ),
            _ => LogicalType::Any,
        }
    }

    /// Evaluates a binary operator with ISO three-valued logic.
    ///
    /// NULL propagation: `NULL = x`, `x = NULL`, `NULL <> x` all yield
    /// `Value::Null` (UNKNOWN), not `Value::Bool`. AND/OR/XOR follow the
    /// standard truth tables where FALSE AND UNKNOWN = FALSE, etc.
    ///
    /// For structural equality (DISTINCT, GROUP BY), use [`values_equal`]
    /// directly, which treats NULL == NULL as true.
    fn eval_binary_op(&self, left: &Value, op: BinaryFilterOp, right: &Value) -> Option<Value> {
        match op {
            // Three-valued logic for AND/OR/XOR (ISO/IEC 39075 Section 21)
            BinaryFilterOp::And => match (left.as_bool(), right.as_bool()) {
                (Some(false), _) | (_, Some(false)) => Some(Value::Bool(false)),
                (Some(true), Some(true)) => Some(Value::Bool(true)),
                _ => Some(Value::Null), // UNKNOWN
            },
            BinaryFilterOp::Or => match (left.as_bool(), right.as_bool()) {
                (Some(true), _) | (_, Some(true)) => Some(Value::Bool(true)),
                (Some(false), Some(false)) => Some(Value::Bool(false)),
                _ => Some(Value::Null), // UNKNOWN
            },
            BinaryFilterOp::Xor => match (left.as_bool(), right.as_bool()) {
                (Some(l), Some(r)) => Some(Value::Bool(l ^ r)),
                _ => Some(Value::Null), // UNKNOWN
            },
            // NULL = anything or anything = NULL is UNKNOWN (three-valued logic).
            // values_equal is preserved for structural equality (DISTINCT, GROUP BY).
            // SQL/PGQ's comparands must be comparable, for `=` too (ISO/IEC 9075-2 8.2 SR 3).
            BinaryFilterOp::Eq | BinaryFilterOp::Ne
                if self.session_context.language == StatementLanguage::SqlPgq
                    && super::value_utils::of_two_kinds(left, right) =>
            {
                self.fail(not_comparable(
                    left,
                    OperandKind::Value,
                    right,
                    OperandKind::Value,
                ))
            }
            // `same_element_again` reads the columns' kinds; two values alone compare as `=`.
            BinaryFilterOp::Eq | BinaryFilterOp::SameElement => {
                Some(self.equals(left, right).map_or(Value::Null, Value::Bool))
            }
            BinaryFilterOp::Ne => Some(
                self.equals(left, right)
                    .map_or(Value::Null, |equal| Value::Bool(!equal)),
            ),
            BinaryFilterOp::Lt | BinaryFilterOp::Le | BinaryFilterOp::Gt | BinaryFilterOp::Ge => {
                match self.comparison(left, right) {
                    Comparison::Ordered(order) => Some(Value::Bool(match op {
                        BinaryFilterOp::Lt => order.is_lt(),
                        BinaryFilterOp::Le => order.is_le(),
                        BinaryFilterOp::Gt => order.is_gt(),
                        // `>=`, the one left.
                        _ => order.is_ge(),
                    })),
                    Comparison::Unordered => Some(Value::Bool(false)),
                    Comparison::Unknown => None,
                }
            }
            // Arithmetic operators
            BinaryFilterOp::Add => {
                match (left, right) {
                    // openCypher's `+` of a list and one value appends or prepends it, a null
                    // too (`[1, 2] + null` is `[1, 2, null]`); a list with a list joins them
                    // (below).
                    (Value::List(items), item)
                        if self.follows_opencypher() && !matches!(item, Value::List(_)) =>
                    {
                        Some(joined(items, std::slice::from_ref(item)))
                    }
                    (item, Value::List(items))
                        if self.follows_opencypher() && !matches!(item, Value::List(_)) =>
                    {
                        Some(joined(std::slice::from_ref(item), items))
                    }
                    // String concatenation: string + string, or string + other
                    (Value::String(a), Value::String(b)) => {
                        let mut s = String::with_capacity(a.len() + b.len());
                        s.push_str(a);
                        s.push_str(b);
                        Some(Value::String(s.into()))
                    }
                    // GQL's `+` is numeric or temporal (ISO/IEC 39075): a string with any other
                    // value but a null raises (22G12), on either side.
                    (Value::String(_), other) | (other, Value::String(_))
                        if !self.follows_opencypher() && !other.is_null() =>
                    {
                        self.fail(wrong_kinds(left, op, right))
                    }
                    // A string and a number: openCypher joins them both ways, the number written
                    // as `toString()` writes it.
                    (Value::String(text), number) | (number, Value::String(text))
                        if matches!(
                            number,
                            Value::Int64(_) | Value::Float64(_) | Value::Decimal(_)
                        ) =>
                    {
                        let number = value_text(number);
                        let joined = if matches!(left, Value::String(_)) {
                            format!("{text}{number}")
                        } else {
                            format!("{number}{text}")
                        };
                        Some(Value::String(joined.into()))
                    }
                    // A path is no text in openCypher either, on either side, and neither is a
                    // node or an edge reference (a node and an edge, which evaluate to their ids,
                    // are refused where their shape is known, see `entity_beside_a_string`).
                    (
                        Value::String(_),
                        Value::Path { .. } | Value::NodeRef(_) | Value::EdgeRef(_),
                    )
                    | (
                        Value::Path { .. } | Value::NodeRef(_) | Value::EdgeRef(_),
                        Value::String(_),
                    ) => self.fail(wrong_kinds(left, op, right)),
                    (Value::String(a), other) => {
                        let b = match other {
                            Value::Bool(b) => b.to_string(),
                            Value::Null => return Some(Value::Null),
                            _ => return None,
                        };
                        let mut s = String::with_capacity(a.len() + b.len());
                        s.push_str(a);
                        s.push_str(&b);
                        Some(Value::String(s.into()))
                    }
                    // Temporal addition
                    (Value::Date(d), Value::Duration(dur))
                    | (Value::Duration(dur), Value::Date(d)) => {
                        Some(Value::Date(d.add_duration(dur)))
                    }
                    (Value::Time(t), Value::Duration(dur))
                    | (Value::Duration(dur), Value::Time(t)) => {
                        Some(Value::Time(t.add_duration(dur)))
                    }
                    (Value::Timestamp(ts), Value::Duration(dur))
                    | (Value::Duration(dur), Value::Timestamp(ts)) => {
                        Some(Value::Timestamp(ts.add_duration(dur)))
                    }
                    (Value::ZonedDatetime(zdt), Value::Duration(dur))
                    | (Value::Duration(dur), Value::ZonedDatetime(zdt)) => {
                        Some(Value::ZonedDatetime(zdt.add_duration(dur)))
                    }
                    (Value::Duration(a), Value::Duration(b)) => Some(Value::Duration(a.add(*b))),
                    // GQL's and SQL/PGQ's `+` joins two lists as `||` does, deprecated since
                    // 0.6.2.
                    (Value::List(a), Value::List(b)) => {
                        if matches!(
                            self.session_context.language,
                            StatementLanguage::Gql | StatementLanguage::SqlPgq
                        ) {
                            self.session_context.warnings.raise(Warning::ListPlus);
                        }
                        Some(joined(a, b))
                    }
                    _ => self.eval_arithmetic(
                        left,
                        right,
                        BinaryFilterOp::Add,
                        i64::checked_add,
                        |a, b| a + b,
                        Decimal::checked_add,
                    ),
                }
            }
            BinaryFilterOp::Sub => match (left, right) {
                // Temporal subtraction
                (Value::Date(a), Value::Duration(dur)) => Some(Value::Date(a.sub_duration(dur))),
                (Value::Time(a), Value::Duration(dur)) => {
                    Some(Value::Time(a.add_duration(&dur.neg())))
                }
                (Value::Timestamp(a), Value::Duration(dur)) => {
                    Some(Value::Timestamp(a.add_duration(&dur.neg())))
                }
                (Value::ZonedDatetime(a), Value::Duration(dur)) => {
                    Some(Value::ZonedDatetime(a.add_duration(&dur.neg())))
                }
                (Value::Date(a), Value::Date(b)) => {
                    let days = a.as_days() as i64 - b.as_days() as i64;
                    Some(Value::Duration(grafeo_common::types::Duration::from_days(
                        days,
                    )))
                }
                (Value::Time(a), Value::Time(b)) => {
                    // reason: time-of-day nanos (max ~86.4 trillion) fit i64
                    #[allow(clippy::cast_possible_wrap)]
                    let nanos = a.as_nanos() as i64 - b.as_nanos() as i64;
                    Some(Value::Duration(grafeo_common::types::Duration::from_nanos(
                        nanos,
                    )))
                }
                (Value::Timestamp(a), Value::Timestamp(b)) => {
                    let micros = a.duration_since(*b);
                    Some(Value::Duration(grafeo_common::types::Duration::from_nanos(
                        micros * 1000,
                    )))
                }
                // Two zoned datetimes: the time between their instants
                (Value::ZonedDatetime(a), Value::ZonedDatetime(b)) => {
                    let micros = a.as_timestamp().duration_since(b.as_timestamp());
                    Some(Value::Duration(grafeo_common::types::Duration::from_nanos(
                        micros * 1000,
                    )))
                }
                (Value::Duration(a), Value::Duration(b)) => Some(Value::Duration(a.sub(*b))),
                _ => self.eval_arithmetic(
                    left,
                    right,
                    BinaryFilterOp::Sub,
                    i64::checked_sub,
                    |a, b| a - b,
                    Decimal::checked_sub,
                ),
            },
            BinaryFilterOp::Mul => match (left, right) {
                (Value::Duration(d), factor) | (factor, Value::Duration(d))
                    if !matches!(factor, Value::Duration(_) | Value::Null) =>
                {
                    self.scale_duration(*d, factor, left, op, right)
                }
                _ => self.eval_arithmetic(
                    left,
                    right,
                    BinaryFilterOp::Mul,
                    i64::checked_mul,
                    |a, b| a * b,
                    Decimal::checked_mul,
                ),
            },
            BinaryFilterOp::Div => match (left, right) {
                (Value::Duration(d), divisor)
                    if !matches!(divisor, Value::Duration(_) | Value::Null) =>
                {
                    self.scale_duration(*d, divisor, left, op, right)
                }
                _ => self.eval_arithmetic(
                    left,
                    right,
                    BinaryFilterOp::Div,
                    i64::checked_div,
                    |a, b| a / b,
                    Decimal::checked_div,
                ),
            },
            BinaryFilterOp::Mod => self.eval_modulo(left, right),
            // String operators
            BinaryFilterOp::StartsWith => {
                let l = left.as_str()?;
                let r = right.as_str()?;
                Some(Value::Bool(l.starts_with(r)))
            }
            BinaryFilterOp::EndsWith => {
                let l = left.as_str()?;
                let r = right.as_str()?;
                Some(Value::Bool(l.ends_with(r)))
            }
            BinaryFilterOp::Contains => {
                let l = left.as_str()?;
                let r = right.as_str()?;
                Some(Value::Bool(l.contains(r)))
            }
            // IN is handled separately
            BinaryFilterOp::In => None,
            // Regex match (=~): the pattern must match the whole string, as in
            // openCypher (Gremlin's partial `regex()` is widened by its
            // translator).
            BinaryFilterOp::Regex => {
                #[cfg(any(feature = "regex", feature = "regex-lite"))]
                match (left, right) {
                    (Value::String(s), Value::String(pattern)) => self
                        .patterns
                        .is_match(format!("^(?:{pattern})$"), s)
                        .map(Value::Bool),
                    _ => None,
                }
                #[cfg(not(any(feature = "regex", feature = "regex-lite")))]
                {
                    let _ = (left, right);
                    None
                }
            }
            // Power/exponentiation (^)
            BinaryFilterOp::Pow => {
                match (left, right) {
                    (Value::Int64(base), Value::Int64(exp)) => {
                        Some(Value::Float64((*base as f64).powf(*exp as f64)))
                    }
                    (Value::Float64(base), Value::Float64(exp)) => {
                        Some(Value::Float64(base.powf(*exp)))
                    }
                    (Value::Int64(base), Value::Float64(exp)) => {
                        Some(Value::Float64((*base as f64).powf(*exp)))
                    }
                    (Value::Float64(base), Value::Int64(exp)) => {
                        Some(Value::Float64(base.powf(*exp as f64)))
                    }
                    // A decimal operand as its float: the power is a float.
                    (Value::Decimal(_), _) | (_, Value::Decimal(_)) => {
                        let as_float = |value: &Value| match value {
                            Value::Int64(i) => Some(*i as f64),
                            Value::Float64(f) => Some(*f),
                            Value::Decimal(d) => Some(d.to_f64()),
                            _ => None,
                        };
                        Some(Value::Float64(as_float(left)?.powf(as_float(right)?)))
                    }
                    _ => None, // Type mismatch
                }
            }
            // SQL LIKE pattern matching
            BinaryFilterOp::Like => {
                #[cfg(any(feature = "regex", feature = "regex-lite"))]
                match (left, right) {
                    (Value::String(s), Value::String(pattern)) => {
                        // `(?s)`: `%` and `_` match a line break too, as in SQL
                        let mut regex_pattern = String::with_capacity(pattern.len() + 8);
                        regex_pattern.push_str("(?s)^");
                        let mut chars = pattern.chars().peekable();
                        while let Some(ch) = chars.next() {
                            match ch {
                                '%' => regex_pattern.push_str(".*"),
                                '_' => regex_pattern.push('.'),
                                '\\' => {
                                    if let Some(next) = chars.next() {
                                        regex_escape_char(next, &mut regex_pattern);
                                    }
                                }
                                _ => regex_escape_char(ch, &mut regex_pattern),
                            }
                        }
                        regex_pattern.push('$');
                        self.patterns.is_match(regex_pattern, s).map(Value::Bool)
                    }
                    (Value::Null, _) | (_, Value::Null) => Some(Value::Null),
                    _ => None,
                }
                #[cfg(not(any(feature = "regex", feature = "regex-lite")))]
                {
                    let _ = (left, right);
                    None
                }
            }
            // `||` joins strings, and lists as ISO GQL's list value concatenation: null
            // elements and nested lists stay elements, and a null operand gives null. Any
            // other operand is a wrong kind (a node and an edge, which evaluate to their
            // ids, are named where their shape is known, see `entity_beside_a_string`).
            BinaryFilterOp::Concat => match (left, right) {
                (Value::List(a), Value::List(b)) => Some(joined(a, b)),
                (Value::String(a), Value::String(b)) => {
                    let mut s = String::with_capacity(a.len() + b.len());
                    s.push_str(a);
                    s.push_str(b);
                    Some(Value::String(s.into()))
                }
                (Value::Null, _) | (_, Value::Null) => Some(Value::Null),
                _ => self.fail(self.concatenation_of_wrong_kinds(left, right)),
            },
        }
    }

    /// An arithmetic operator on two numbers: integers give an integer, a
    /// float makes it a float (with its IEEE results), and a decimal with a
    /// decimal or an integer gives a decimal. An integer or decimal result
    /// that does not fit fails the query as out of range, a division by zero
    /// as one (22003 and 22012).
    fn eval_arithmetic<F1, F2>(
        &self,
        left: &Value,
        right: &Value,
        op: BinaryFilterOp,
        int_op: F1,
        float_op: F2,
        decimal_op: fn(&Decimal, &Decimal) -> Result<Decimal, DecimalError>,
    ) -> Option<Value>
    where
        F1: Fn(i64, i64) -> Option<i64>,
        F2: Fn(f64, f64) -> f64,
    {
        let decimal = |a: &Decimal, b: &Decimal| match decimal_op(a, b) {
            Ok(result) => Some(Value::Decimal(result)),
            Err(error) => self.fail(decimal_error(error, left, op, right)),
        };
        match (left, right) {
            (Value::Decimal(a), Value::Decimal(b)) => decimal(a, b),
            (Value::Decimal(a), Value::Int64(b)) => decimal(a, &Decimal::from_i64(*b)),
            (Value::Int64(a), Value::Decimal(b)) => decimal(&Decimal::from_i64(*a), b),
            (Value::Decimal(a), Value::Float64(b)) => {
                Some(Value::Float64(float_op(a.to_f64(), *b)))
            }
            (Value::Float64(a), Value::Decimal(b)) => {
                Some(Value::Float64(float_op(*a, b.to_f64())))
            }
            (Value::Int64(a), Value::Int64(b)) => match int_op(*a, *b) {
                Some(result) => Some(Value::Int64(result)),
                None if *b == 0 => self.fail(OperatorError::division_by_zero(binary_text(
                    left, op, right,
                ))),
                None => self.fail(OperatorError::numeric_out_of_range(binary_text(
                    left, op, right,
                ))),
            },
            (Value::Float64(a), Value::Float64(b)) => Some(Value::Float64(float_op(*a, *b))),
            (Value::Int64(a), Value::Float64(b)) => Some(Value::Float64(float_op(*a as f64, *b))),
            (Value::Float64(a), Value::Int64(b)) => Some(Value::Float64(float_op(*a, *b as f64))),
            (Value::Null, _) | (_, Value::Null) => None,
            // In openCypher a string with a boolean, a temporal value or a duration keeps its
            // answer: no scenario pins it (GQL, a number and an entity are settled in `+` above).
            (Value::String(_), _) | (_, Value::String(_)) if op == BinaryFilterOp::Add => None,
            _ => self.fail(wrong_kinds(left, op, right)),
        }
    }

    /// A duration times (`*`) or divided by (`/`) a number, each component
    /// scaled with its fraction carried down (see
    /// [`Duration::checked_mul_decimal`](grafeo_common::types::Duration::checked_mul_decimal));
    /// a float reads as the decimal it prints as. A result that does not fit
    /// and a float that is not finite fail the query as out of range (22003),
    /// a division by zero as one (22012). Null for anything but a number.
    fn scale_duration(
        &self,
        duration: grafeo_common::types::Duration,
        number: &Value,
        left: &Value,
        op: BinaryFilterOp,
        right: &Value,
    ) -> Option<Value> {
        let number = match number {
            Value::Int64(n) => Decimal::from_i64(*n),
            Value::Decimal(d) => *d,
            Value::Float64(f) => match Decimal::from_f64(*f) {
                Ok(d) => d,
                Err(error) => return self.fail(decimal_error(error, left, op, right)),
            },
            _ => return None,
        };
        let scaled = if op == BinaryFilterOp::Div {
            duration.checked_div_decimal(&number)
        } else {
            duration.checked_mul_decimal(&number)
        };
        match scaled {
            Ok(result) => Some(Value::Duration(result)),
            Err(error) => self.fail(decimal_error(error, left, op, right)),
        }
    }

    /// The value CAST gives the conversion function of the `target` category
    /// (`INTEGER`, `FLOAT`, `DECIMAL`, `BOOLEAN` or a temporal type, as the
    /// parsers name it): a text without its leading and trailing spaces, as
    /// SQL casts a character string, read as a number for a number target;
    /// a boolean is 1 or 0 to a number, and a number is true unless it is 0
    /// to a boolean, in every direction, as DuckDB casts them. Every other
    /// value is the value itself. Text that is no number fails a cast to an
    /// integer, a float or a decimal (22018), and NaN one to an integer
    /// (22003), as SQL and DuckDB refuse them.
    fn cast_operand(&self, value: Value, target: &str) -> Option<Value> {
        match (target, value) {
            ("INTEGER" | "FLOAT" | "DECIMAL", Value::String(text)) => {
                let trimmed = trim_spaces(&text);
                let number = match target {
                    "INTEGER" => number_of_text(trimmed),
                    // A number past 38 digits is out of range, not text that
                    // is no number.
                    "DECIMAL" => match to_decimal(&Value::from(trimmed)) {
                        Some(decimal) => Some(Value::Decimal(decimal)),
                        None if trimmed.parse::<f64>().is_ok_and(f64::is_finite) => {
                            return self.fail(OperatorError::numeric_out_of_range(format!(
                                "CAST('{text}' AS DECIMAL)"
                            )));
                        }
                        None => None,
                    },
                    _ => trimmed.parse::<f64>().ok().map(Value::Float64),
                };
                match number {
                    Some(number) => self.cast_operand(number, target),
                    None => self.fail(OperatorError::invalid_cast_text(format!(
                        "CAST('{text}' AS {target})"
                    ))),
                }
            }
            (_, Value::String(text)) => match trim_spaces(&text) {
                trimmed if trimmed.len() == text.len() => Some(Value::String(text)),
                trimmed => Some(Value::String(trimmed.into())),
            },
            ("INTEGER", Value::Float64(f)) if f.is_nan() => {
                self.fail(OperatorError::numeric_out_of_range("CAST(NaN AS INTEGER)"))
            }
            ("INTEGER" | "FLOAT" | "DECIMAL", Value::Bool(b)) => Some(Value::Int64(i64::from(b))),
            ("BOOLEAN", Value::Int64(i)) => Some(Value::Bool(i != 0)),
            ("BOOLEAN", Value::Float64(f)) => Some(Value::Bool(f != 0.0)),
            ("BOOLEAN", Value::Decimal(d)) => Some(Value::Bool(d.signum() != 0)),
            (_, value) => Some(value),
        }
    }

    /// A number as an integer, truncated toward zero (toInteger): null for
    /// NaN, and a failed query (22003) for an infinity or a value past the
    /// range of an integer, as the integer operators fail. Null for a value
    /// that is no number.
    fn number_to_integer(&self, number: Value) -> Option<Value> {
        let out_of_range = |shown: String| {
            self.fail(OperatorError::numeric_out_of_range(format!(
                "toInteger({shown})"
            )))
        };
        match number {
            Value::Int64(i) => Some(Value::Int64(i)),
            Value::Decimal(d) => match d.trunc_to_i64() {
                Some(i) => Some(Value::Int64(i)),
                None => out_of_range(d.to_string()),
            },
            Value::Float64(f) if f.is_nan() => None,
            Value::Float64(f) => {
                // -2^63 is a float exactly; 2^63 is the first one past the range.
                let truncated = f.trunc();
                if (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&truncated)
                {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "the range check above keeps the truncated float in i64"
                    )]
                    Some(Value::Int64(truncated as i64))
                } else {
                    out_of_range(super::value_utils::float_text(f))
                }
            }
            _ => None,
        }
    }

    /// `%` on two numbers, typed as [`eval_arithmetic`](Self::eval_arithmetic)
    /// types its results. An integer or decimal remainder by zero fails the
    /// query; a float one is NaN (IEEE `fmod`), as a float `/` by zero keeps
    /// its IEEE result.
    fn eval_modulo(&self, left: &Value, right: &Value) -> Option<Value> {
        let op = BinaryFilterOp::Mod;
        let decimal = |a: &Decimal, b: &Decimal| match a.checked_rem(b) {
            Ok(result) => Some(Value::Decimal(result)),
            Err(error) => self.fail(decimal_error(error, left, op, right)),
        };
        match (left, right) {
            (Value::Int64(_), Value::Int64(0)) => self.fail(OperatorError::division_by_zero(
                binary_text(left, op, right),
            )),
            // The one quotient that does not fit (`i64::MIN / -1`) has the
            // remainder 0.
            (Value::Int64(a), Value::Int64(b)) => Some(Value::Int64(a.wrapping_rem(*b))),
            (Value::Decimal(a), Value::Decimal(b)) => decimal(a, b),
            (Value::Decimal(a), Value::Int64(b)) => decimal(a, &Decimal::from_i64(*b)),
            (Value::Int64(a), Value::Decimal(b)) => decimal(&Decimal::from_i64(*a), b),
            (Value::Decimal(a), Value::Float64(b)) => Some(Value::Float64(a.to_f64() % b)),
            (Value::Float64(a), Value::Decimal(b)) => Some(Value::Float64(a % b.to_f64())),
            (Value::Float64(a), Value::Float64(b)) => Some(Value::Float64(a % b)),
            (Value::Int64(a), Value::Float64(b)) => Some(Value::Float64(*a as f64 % b)),
            (Value::Float64(a), Value::Int64(b)) => Some(Value::Float64(a % *b as f64)),
            (Value::Null, _) | (_, Value::Null) => None,
            _ => self.fail(wrong_kinds(left, op, right)),
        }
    }

    /// `needle IN list` of the constant `items`: through their `set`, for an integer, float, string
    /// or boolean that is not known to be a node or an edge, which evaluates to its id and meets
    /// only items of its kind. The walk answers without a set and for any other needle, by its
    /// rules for it.
    #[inline(never)]
    fn eval_in_constant_list(
        &self,
        needle: &FilterExpression,
        list: &FilterExpression,
        items: &[Value],
        set: Option<&super::InSet>,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        // A needle with no value (an absent property, `null + 1`) is a null.
        let left = self.eval_expr(needle, chunk, row).unwrap_or(Value::Null);
        // No item can match, so `IN []` is false, also for a null needle.
        if items.is_empty() {
            return Some(Value::Bool(false));
        }
        let Some(set) = set else {
            return self.walk_in_list(needle, &left, list, items, chunk, row);
        };
        let answers = match &left {
            Value::Null => return Some(Value::Null),
            Value::Float64(_) | Value::String(_) | Value::Bool(_) => true,
            Value::Int64(_) => !matches!(
                self.operand_kind(needle, chunk, row),
                OperandKind::Node | OperandKind::Edge
            ),
            _ => false,
        };
        if answers
            && self.session_context.language == StatementLanguage::SqlPgq
            && !set
                .kinds()
                .within(super::value_utils::ValueKinds::of(&left))
        {
            // SQL/PGQ compares the needle with every item, and one of another kind is not
            // comparable (22G04): the walk finds it and raises.
            return self.walk_in_list(needle, &left, list, items, chunk, row);
        }
        if answers {
            Some(set.answer(&left, |item| self.equals(&left, item) == Some(true)))
        } else {
            self.walk_in_list(needle, &left, list, items, chunk, row)
        }
    }

    /// Evaluates `left IN right` with three-valued NULL semantics.
    ///
    /// - `NULL IN [...]` yields UNKNOWN.
    /// - If no element matches but the list contains NULLs, yields UNKNOWN.
    /// - Otherwise yields `true` on first match, `false` if none match.
    fn eval_in_operator(
        &self,
        needle: &FilterExpression,
        left: &Value,
        right: &FilterExpression,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match self.eval_expr(right, chunk, row)? {
            Value::List(items) => self.walk_in_list(needle, left, right, &items, chunk, row),
            _ => None,
        }
    }

    /// `left IN items`, `items` being the value of `right`, item by item.
    fn walk_in_list(
        &self,
        needle: &FilterExpression,
        left: &Value,
        right: &FilterExpression,
        items: &[Value],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        // Three-valued IN: NULL IN (...) is UNKNOWN, except for an empty
        // list, which no value is in.
        if items.is_empty() {
            return Some(Value::Bool(false));
        }
        if left.is_null() {
            return Some(Value::Null);
        }
        // A node or an edge meets only items of its own kind (see
        // `compare_across_kinds`), item by item as the list's shape types
        // them. A needle of no known kind is apart from nothing, so no item's
        // kind is read; only a list value's shape types its items.
        let needle_kind = self.value_kind(needle, left, chunk, row);
        let list_shape = match (needle_kind, right) {
            (OperandKind::Unknown, _) | (_, FilterExpression::List(_)) => LogicalType::Any,
            _ => self.shape(right, chunk, row),
        };
        // SQL/PGQ compares the needle with every item (`= ANY`), so an item of another kind raises
        // wherever it stands; a match found before it waits for the end of the list.
        let compares_every_item = self.session_context.language == StatementLanguage::SqlPgq;
        let mut has_null = false;
        let mut found = false;
        for (position, item) in items.iter().enumerate() {
            if item.is_null() {
                has_null = true;
                continue;
            }
            // An item of a list written in the query has the kind of
            // its expression; one of a list value, its shape's
            let item_kind = match (needle_kind, right, item) {
                (_, _, Value::NodeRef(_)) => OperandKind::Node,
                (_, _, Value::EdgeRef(_)) => OperandKind::Edge,
                (OperandKind::Unknown, ..) => OperandKind::Unknown,
                (_, FilterExpression::List(expressions), _) => expressions
                    .get(position)
                    .map_or(OperandKind::Unknown, |expression| {
                        self.operand_kind(expression, chunk, row)
                    }),
                _ => OperandKind::of_item(&list_shape, position),
            };
            // SQL/PGQ's `IN` is `= ANY` (ISO/IEC 9075-2 8.4): an item of another kind is not
            // comparable with the needle (22G04), as for `=`.
            if self.session_context.language == StatementLanguage::SqlPgq
                && (needle_kind.apart_from(item_kind)
                    || super::value_utils::of_two_kinds(left, item))
            {
                return self.fail(not_comparable(left, needle_kind, item, item_kind));
            }
            // An item of the other kind is not equal to it, in GQL and Cypher.
            if needle_kind.apart_from(item_kind) {
                continue;
            }
            match self.equals(left, item) {
                Some(true) if compares_every_item => found = true,
                Some(true) => return Some(Value::Bool(true)),
                None => has_null = true,
                Some(false) => {}
            }
        }
        if found {
            Some(Value::Bool(true))
        } else if has_null {
            Some(Value::Null) // no match but NULLs present: UNKNOWN
        } else {
            Some(Value::Bool(false))
        }
    }

    fn eval_function(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function.group() {
            FunctionGroup::GraphElement => self.eval_graph_element_fn(function, args, chunk, row),
            FunctionGroup::Type => self.eval_type_fn(function, args, chunk, row),
            FunctionGroup::Collection => self.eval_collection_fn(function, args, chunk, row),
            FunctionGroup::String => self.eval_string_fn(function, args, chunk, row),
            FunctionGroup::Numeric => self.eval_numeric_fn(function, args, chunk, row),
            FunctionGroup::Temporal => self.eval_temporal_fn(function, args, chunk, row),
            FunctionGroup::Path => self.eval_path_fn(function, args, chunk, row),
            FunctionGroup::Vector => self.eval_vector_fn(function, args, chunk, row),
            FunctionGroup::Text => self.eval_text_fn(function, args, chunk, row),
            #[cfg(feature = "spatial")]
            FunctionGroup::Spatial => self.eval_spatial_fn(function, args, chunk, row),
            // The planner refuses the call: `function_support` names the feature.
            #[cfg(not(feature = "spatial"))]
            FunctionGroup::Spatial => None,
            FunctionGroup::Session => self.eval_session_fn(function, args, chunk, row),
        }
    }

    fn eval_graph_element_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::Id => {
                if args.len() != 1 {
                    return None;
                }
                if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    if let Some(node_id) = col.get_node_id(row) {
                        // reason: entity IDs stored as i64, standard encoding
                        #[allow(clippy::cast_possible_wrap)]
                        return Some(Value::Int64(node_id.0 as i64));
                    } else if let Some(edge_id) = col.get_edge_id(row) {
                        // reason: entity IDs stored as i64, standard encoding
                        #[allow(clippy::cast_possible_wrap)]
                        return Some(Value::Int64(edge_id.0 as i64));
                    }
                    return None;
                }
                // A node or an edge an expression yields (`l[0]`, `m.x`,
                // `startNode(r)`, see `shape`).
                let id = self
                    .entity_id(&args[0], &LogicalType::Node, chunk, row)
                    .or_else(|| self.entity_id(&args[0], &LogicalType::Edge, chunk, row))?;
                i64::try_from(id).ok().map(Value::Int64)
            }
            BuiltinFunction::ElementId => {
                if args.len() != 1 {
                    return None;
                }
                if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    // Null for an element the read does not see.
                    if let Some(edge_id) = col.get_edge_id(row)
                        && self.resolve_edge(edge_id).is_some()
                    {
                        return Some(Value::String(format!("e:{}", edge_id.0).into()));
                    }
                    if let Some(node_id) = col.get_node_id(row)
                        && self.resolve_node(node_id).is_some()
                    {
                        return Some(Value::String(format!("n:{}", node_id.0).into()));
                    }
                    return None;
                }
                // A node or an edge an expression yields, as `id` reads it.
                if let Some(node) = self.node_of(&args[0], chunk, row) {
                    return Some(Value::String(format!("n:{}", node.id.0).into()));
                }
                let edge = self.edge_of(&args[0], chunk, row)?;
                Some(Value::String(format!("e:{}", edge.id.0).into()))
            }
            BuiltinFunction::Labels => {
                if args.len() != 1 {
                    return None;
                }
                self.labels_list(self.node_id_of(&args[0], chunk, row)?)
            }
            BuiltinFunction::Type => {
                if args.len() != 1 {
                    return None;
                }
                let edge_id = self.edge_id_of(&args[0], chunk, row)?;
                self.seen(self.store.edge_type(edge_id, self.view), None)
                    .map(Value::String)
            }
            // startNode(edge) and endNode(edge): the edge's source and
            // destination node, as the node's ID in a node column (RETURN
            // gives the node, and a property read reads the node's).
            BuiltinFunction::StartNode => {
                if args.len() != 1 {
                    return None;
                }
                let edge = self.edge_of(&args[0], chunk, row)?;
                Some(Value::NodeRef(edge.src))
            }
            BuiltinFunction::EndNode => {
                if args.len() != 1 {
                    return None;
                }
                let edge = self.edge_of(&args[0], chunk, row)?;
                Some(Value::NodeRef(edge.dst))
            }
            BuiltinFunction::PropertyExists => {
                // property_exists(entity, key) - checks if a property key exists on an entity
                if args.len() != 2 {
                    return None;
                }
                let Value::String(key) = self.eval_expr(&args[1], chunk, row)? else {
                    return None;
                };
                // Try node first, then edge
                if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    if let Some(nid) = col.get_node_id(row)
                        && let Some(node) = self.resolve_node(nid)
                    {
                        let exists = node
                            .properties
                            .iter()
                            .any(|(k, _)| k.as_str() == key.as_str());
                        return Some(Value::Bool(exists));
                    }
                    if let Some(eid) = col.get_edge_id(row)
                        && let Some(edge) = self.resolve_edge(eid)
                    {
                        let exists = edge
                            .properties
                            .iter()
                            .any(|(k, _)| k.as_str() == key.as_str());
                        return Some(Value::Bool(exists));
                    }
                }
                Some(Value::Bool(false))
            }
            BuiltinFunction::HasLabel => {
                // hasLabel(node, label) - checks if a node has a specific label
                if args.len() != 2 {
                    return None;
                }
                // First arg is the node variable
                let node_id = if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    col.get_node_id(row)?
                } else {
                    return None;
                };
                // Second arg is the label to check
                let Value::String(label) = self.eval_expr(&args[1], chunk, row)? else {
                    return None;
                };
                // Check if the node has this label
                self.resolve_has_label(node_id, label.as_str())
                    .map(Value::Bool)
            }
            BuiltinFunction::IsSource => {
                // isSource(node, edge) - checks if node is the source of edge
                if args.len() != 2 {
                    return None;
                }
                let node_id = if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    col.get_node_id(row)?
                } else {
                    return None;
                };
                let edge_id = if let FilterExpression::Variable(var) = &args[1] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    col.get_edge_id(row)?
                } else {
                    return None;
                };
                let edge = self.resolve_edge(edge_id)?;
                Some(Value::Bool(edge.src == node_id))
            }
            BuiltinFunction::IsDestination => {
                // isDestination(node, edge) - checks if node is the destination of edge
                if args.len() != 2 {
                    return None;
                }
                let node_id = if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    col.get_node_id(row)?
                } else {
                    return None;
                };
                let edge_id = if let FilterExpression::Variable(var) = &args[1] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    col.get_edge_id(row)?
                } else {
                    return None;
                };
                let edge = self.resolve_edge(edge_id)?;
                Some(Value::Bool(edge.dst == node_id))
            }
            BuiltinFunction::IsDirected => {
                // isDirected(edge) - checks if an edge is directed (always true in LPG)
                if args.len() != 1 {
                    return None;
                }
                // In LPG, all edges are directed
                if let FilterExpression::Variable(var) = &args[0] {
                    let col_idx = *self.variable_columns.get(var)?;
                    let col = chunk.column(col_idx)?;
                    // If the column contains an edge ID, it's directed
                    if col.get_edge_id(row).is_some() {
                        return Some(Value::Bool(true));
                    }
                }
                Some(Value::Bool(false))
            }
            _ => None,
        }
    }

    fn eval_type_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::ToString => {
                if args.len() != 1 {
                    return None;
                }
                match self.eval_expr(&args[0], chunk, row)? {
                    Value::Null => Some(Value::Null),
                    // A node or an edge has no text (openCypher's toString takes a value).
                    value if value.holds_reference() => self.fail(OperatorError::wrong_kind(
                        format!("toString takes no {}", value.type_name()),
                    )),
                    // openCypher writes a temporal as java.time does.
                    value if self.follows_opencypher() => Some(Value::String(
                        temporal::opencypher_text(&value)
                            .unwrap_or_else(|| value_text(&value))
                            .into(),
                    )),
                    value => Some(Value::String(value_text(&value).into())),
                }
            }
            BuiltinFunction::ToInteger => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Int64(i)),
                    Value::Bool(b) => Some(Value::Int64(i64::from(b))),
                    // Text is read as a number first: `' 42 '` is 42 and
                    // `'4.2'` is 4, as openCypher's toInteger reads it; text
                    // that is no number is null.
                    Value::String(text) => match number_of_text(trim_spaces(&text)) {
                        Some(number) => self.number_to_integer(number),
                        None => None,
                    },
                    number => self.number_to_integer(number),
                }
            }
            BuiltinFunction::ToFloat => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64(i as f64)),
                    Value::Float64(f) => Some(Value::Float64(f)),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64())),
                    Value::String(s) => trim_spaces(&s).parse::<f64>().ok().map(Value::Float64),
                    _ => None,
                }
            }
            BuiltinFunction::ToDecimal => {
                // toDecimal(value) or toDecimal(value, precision, scale)
                if args.len() != 1 && args.len() != 3 {
                    return None;
                }
                let decimal = to_decimal(&self.eval_expr(&args[0], chunk, row)?)?;
                if args.len() == 1 {
                    return Some(Value::Decimal(decimal));
                }
                let digits = |value: Value| match value {
                    Value::Int64(n) => u8::try_from(n).ok(),
                    _ => None,
                };
                let precision = digits(self.eval_expr(&args[1], chunk, row)?)?;
                let scale = digits(self.eval_expr(&args[2], chunk, row)?)?;
                // A value with more integer digits than the type holds is out
                // of range, as SQL refuses it (22003).
                match decimal.with_precision(precision, scale) {
                    Ok(fitted) => Some(Value::Decimal(fitted)),
                    Err(DecimalError::Overflow) => self.fail(OperatorError::numeric_out_of_range(
                        format!("{decimal} as DECIMAL({precision}, {scale})"),
                    )),
                    Err(_) => None,
                }
            }
            BuiltinFunction::ToBoolean => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Bool(b) => Some(Value::Bool(b)),
                    Value::String(s) => match s.to_lowercase().as_str() {
                        "true" => Some(Value::Bool(true)),
                        "false" => Some(Value::Bool(false)),
                        _ => None,
                    },
                    _ => None,
                }
            }
            BuiltinFunction::CastOperand => {
                // cast_operand(value, target): the value CAST converts to the
                // target category (see `cast_operand`)
                if args.len() != 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let Value::String(target) = self.eval_expr(&args[1], chunk, row)? else {
                    return None;
                };
                self.cast_operand(val, &target)
            }
            BuiltinFunction::ToList => {
                // toList(value) - wraps a scalar in a single-element list, or returns list as-is
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::List(_) => Some(val),
                    Value::Null => Some(Value::Null),
                    // A vector is the list of its elements.
                    Value::Vector(elements) => Some(Value::List(
                        elements
                            .iter()
                            .map(|element| Value::Float64(f64::from(*element)))
                            .collect::<Vec<_>>()
                            .into(),
                    )),
                    other => Some(Value::List(vec![other].into())),
                }
            }
            BuiltinFunction::ToTypedList => {
                // toTypedList(value, element_type) - coerces value to a list with typed elements
                if args.len() != 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let Value::String(elem_type) = self.eval_expr(&args[1], chunk, row)? else {
                    return None;
                };
                if matches!(val, Value::Null) {
                    return Some(Value::Null);
                }
                // Wrap scalar in a list first
                let items = match val {
                    Value::List(items) => items.to_vec(),
                    other => vec![other],
                };
                // Coerce each element to the target type
                let coerced: Option<Vec<Value>> = items
                    .into_iter()
                    .map(|v| Self::coerce_to_type(v, &elem_type))
                    .collect();
                coerced.map(|v| Value::List(v.into()))
            }
            BuiltinFunction::IsTyped => {
                // isTyped(value, type_name): `value IS TYPED type`, the name
                // as the parser spells a `ValueType`. A node or an edge is
                // not a value (it evaluates to its id): it is of NODE or EDGE
                // and of ANY, and of no other type.
                if args.len() != 2 {
                    return None;
                }
                let Value::String(type_name) = self.eval_expr(&args[1], chunk, row)? else {
                    return None;
                };
                let value_type = ValueType::from_name(&type_name)?;
                let shape = self.shape_of_value(&args[0], chunk, row);
                let matches = match (&value_type, &shape) {
                    (ValueType::Property(PropertyDataType::Node), _) => shape == LogicalType::Node,
                    (ValueType::Property(PropertyDataType::Edge), _) => shape == LogicalType::Edge,
                    // A value that holds nodes or edges (a list of them) is
                    // of a type by what its shape says it holds.
                    (ValueType::Property(data_type), _)
                        if super::project::holds_entities(&shape) =>
                    {
                        entity_shape_is_of(data_type, &shape)
                    }
                    (_, LogicalType::Node | LogicalType::Edge) => {
                        value_type == ValueType::Property(PropertyDataType::Any)
                    }
                    _ => value_type.is_type_of(&self.eval_expr(&args[0], chunk, row)?),
                };
                Some(Value::Bool(matches))
            }
            _ => None,
        }
    }

    fn eval_collection_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::Size => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    // reason: collection lengths fit i64 for practical sizes
                    #[allow(clippy::cast_possible_wrap)]
                    Value::List(items) => Some(Value::Int64(items.len() as i64)),
                    // A string's size is its number of characters, as
                    // `char_length` counts them (openCypher `size()`), not
                    // its UTF-8 bytes (`octet_length`).
                    // reason: string lengths fit i64 for practical sizes
                    #[allow(clippy::cast_possible_wrap)]
                    Value::String(s) => Some(Value::Int64(s.chars().count() as i64)),
                    // reason: path lengths fit i64 for practical sizes
                    #[allow(clippy::cast_possible_wrap)]
                    Value::Path { edges, .. } => Some(Value::Int64(edges.len() as i64)),
                    // A vector's size is its dimension.
                    Value::Vector(elements) => i64::try_from(elements.len()).ok().map(Value::Int64),
                    _ => None,
                }
            }
            BuiltinFunction::Coalesce => Some(
                self.coalesce_part(args, chunk, row)
                    .map_or(Value::Null, |(value, _)| value),
            ),
            BuiltinFunction::Exists => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row);
                Some(Value::Bool(
                    val.is_some() && !matches!(val, Some(Value::Null)),
                ))
            }
            BuiltinFunction::Keys => {
                if args.len() != 1 {
                    return None;
                }
                // keys(n) or keys(r) on a node or an edge: the property
                // keys from the store, sorted (as `properties` and map keys
                // are), so their order does not depend on how they are stored
                if let Some(properties) = self.properties_of(&args[0], chunk, row) {
                    let mut keys: Vec<Value> = properties
                        .into_iter()
                        .map(|(k, _)| Value::String(k.as_str().into()))
                        .collect();
                    keys.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
                    return Some(Value::List(keys.into()));
                }
                // keys(map) on a map value
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Map(map) => {
                        let keys: Vec<Value> = map
                            .keys()
                            .map(|k| Value::String(k.as_str().into()))
                            .collect();
                        Some(Value::List(keys.into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Properties => {
                let [argument] = args else {
                    return None;
                };
                if let Some(properties) = self.properties_of(argument, chunk, row) {
                    let map: std::collections::BTreeMap<PropertyKey, Value> =
                        properties.into_iter().collect();
                    return Some(Value::Map(Arc::new(map)));
                }
                // A map is its own properties (openCypher).
                match self.eval_expr(argument, chunk, row)? {
                    map @ Value::Map(_) => Some(map),
                    _ => None,
                }
            }
            // property_values(n) returns all property values of a node or edge as a flat list.
            // Used by Gremlin values() with no keys.
            BuiltinFunction::PropertyValues => {
                if args.len() != 1 {
                    return None;
                }
                // In key order, so they line up with keys(n) (a store keeps
                // properties in no particular order).
                if let FilterExpression::Variable(var) = &args[0] {
                    let mut properties: Vec<(PropertyKey, Value)> = self
                        .element_properties(var, chunk, row)?
                        .into_iter()
                        .collect();
                    properties.sort_by(|(a, _), (b, _)| a.as_str().cmp(b.as_str()));
                    let values: Vec<Value> = properties.into_iter().map(|(_, v)| v).collect();
                    return Some(Value::List(values.into()));
                }
                None
            }
            BuiltinFunction::Head => {
                // head(list) - returns the first element of a list
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::List(items) => items.first().cloned(),
                    _ => None,
                }
            }
            BuiltinFunction::Tail => {
                // tail(list) - returns all elements except the first
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::List(items) => {
                        if items.is_empty() {
                            Some(Value::List(vec![].into()))
                        } else {
                            Some(Value::List(items[1..].to_vec().into()))
                        }
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Last => {
                // last(list) - returns the last element of a list
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::List(items) => items.last().cloned(),
                    _ => None,
                }
            }
            BuiltinFunction::Reverse => {
                // reverse(list) - returns the list in reverse order
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::List(items) => {
                        let reversed: Vec<Value> = items.iter().rev().cloned().collect();
                        Some(Value::List(reversed.into()))
                    }
                    Value::String(s) => {
                        let reversed: String = s.chars().rev().collect();
                        Some(Value::String(reversed.into()))
                    }
                    _ => None,
                }
            }
            // vector(list) - converts a list of numbers to a Vector
            BuiltinFunction::Vector => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::List(items) => {
                        let floats: Vec<f32> = items
                            .iter()
                            .filter_map(Value::as_vector_component)
                            .collect();
                        if floats.len() == items.len() {
                            Some(Value::Vector(floats.into()))
                        } else {
                            None
                        }
                    }
                    Value::Vector(v) => Some(Value::Vector(v)),
                    _ => None,
                }
            }
            BuiltinFunction::AllDifferent => {
                // ALL_DIFFERENT - ISO GQL predicate (G113)
                // Two calling conventions:
                //   all_different(list)          - check list elements are distinct
                //   ALL_DIFFERENT(var1, var2, ..) - check graph elements are distinct
                if args.is_empty() {
                    return Some(Value::Bool(true));
                }
                if args.len() == 1 {
                    // Single-argument: treat as list check
                    let val = self.eval_expr(&args[0], chunk, row)?;
                    return match val {
                        // Items compare by their identity, as DISTINCT and
                        // grouping do (`3` and `3.0` are one value).
                        Value::List(items) => {
                            let mut seen = std::collections::HashSet::new();
                            let all_diff = items.iter().all(|item| {
                                seen.insert(super::accumulator::HashableValue::from(item))
                            });
                            Some(Value::Bool(all_diff))
                        }
                        _ => Some(Value::Bool(true)),
                    };
                }
                // Multi-argument: no two arguments are the same element.
                let elements = args
                    .iter()
                    .map(|arg| self.element_at(arg, chunk, row))
                    .collect::<Option<Vec<_>>>()?;
                Some(Value::Bool(every_pair(&elements, |a, b| a != b)))
            }
            BuiltinFunction::Same => {
                // SAME - ISO GQL predicate (G114)
                // Two calling conventions:
                //   same(list)          - check list elements are equal
                //   SAME(var1, var2, ..) - check graph elements are identical
                if args.is_empty() {
                    return Some(Value::Bool(true));
                }
                if args.len() == 1 {
                    // Single-argument: treat as list check
                    let val = self.eval_expr(&args[0], chunk, row)?;
                    return match val {
                        // Items compare by their identity, as in `all_different`.
                        Value::List(items) => {
                            let mut identities =
                                items.iter().map(super::accumulator::HashableValue::from);
                            let all_same = identities
                                .next()
                                .is_none_or(|first| identities.all(|item| item == first));
                            Some(Value::Bool(all_same))
                        }
                        _ => Some(Value::Bool(true)),
                    };
                }
                // Multi-argument: every two arguments are one element.
                let elements = args
                    .iter()
                    .map(|arg| self.element_at(arg, chunk, row))
                    .collect::<Option<Vec<_>>>()?;
                Some(Value::Bool(every_pair(&elements, |a, b| a == b)))
            }
            BuiltinFunction::Range => {
                if args.len() < 2 || args.len() > 3 {
                    return None;
                }
                let start = self.eval_expr(&args[0], chunk, row)?;
                let stop = self.eval_expr(&args[1], chunk, row)?;
                let Value::Int64(start_val) = start else {
                    return None;
                };
                let Value::Int64(end_val) = stop else {
                    return None;
                };
                let step = if args.len() == 3 {
                    let s = self.eval_expr(&args[2], chunk, row)?;
                    let Value::Int64(sv) = s else {
                        return None;
                    };
                    if sv == 0 {
                        return None;
                    }
                    sv
                } else {
                    1
                };
                // The integers from the start towards the end, up to the last
                // one before a step would overflow
                // (`range(9223372036854775806, 9223372036854775807)` gives
                // two). A long list checks the query deadline as it grows.
                let in_range = |item: i64| {
                    if step > 0 {
                        item <= end_val
                    } else {
                        item >= end_val
                    }
                };
                let mut result = Vec::new();
                let mut current = Some(start_val).filter(|&item| in_range(item));
                while let Some(item) = current {
                    result.push(Value::Int64(item));
                    if result.len().is_multiple_of(DEFAULT_CHUNK_SIZE)
                        && let Err(error) = crate::execution::deadline::check()
                    {
                        return self.fail(error);
                    }
                    current = item.checked_add(step).filter(|&next| in_range(next));
                }
                Some(Value::List(result.into()))
            }
            BuiltinFunction::StringJoin => {
                // string_join(list, separator) - join list elements with separator
                if args.len() != 2 {
                    return None;
                }
                let list_val = self.eval_expr(&args[0], chunk, row)?;
                let sep_val = self.eval_expr(&args[1], chunk, row)?;
                match (list_val, sep_val) {
                    // A node or an edge has no text, as for toString.
                    (Value::List(ref items), Value::String(_))
                        if let Some(item) = items.iter().find(|item| item.holds_reference()) =>
                    {
                        self.fail(OperatorError::wrong_kind(format!(
                            "string_join takes no {}",
                            item.type_name()
                        )))
                    }
                    (Value::List(items), Value::String(sep)) => {
                        let sep_str: &str = &sep;
                        let joined: String = items
                            .iter()
                            .filter_map(|v| match v {
                                Value::String(s) => Some(s.to_string()),
                                Value::Int64(i) => Some(i.to_string()),
                                Value::Float64(f) => Some(f.to_string()),
                                Value::Bool(b) => Some(b.to_string()),
                                Value::Null => None,
                                other => Some(format!("{other}")),
                            })
                            .collect::<Vec<String>>()
                            .join(sep_str);
                        Some(Value::String(joined.into()))
                    }
                    (Value::Null, _) | (_, Value::Null) => Some(Value::Null),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_string_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::Trim => {
                if args.len() == 1 {
                    // Simple trim(string) - trim whitespace
                    let val = self.eval_expr(&args[0], chunk, row)?;
                    return match val {
                        Value::String(s) => Some(Value::String(s.trim().to_string().into())),
                        _ => None,
                    };
                }
                if args.len() == 3 {
                    // Extended trim(string, chars, mode)
                    // mode: 0=both, 1=leading, 2=trailing
                    let val = self.eval_expr(&args[0], chunk, row)?;
                    let chars_val = self.eval_expr(&args[1], chunk, row)?;
                    let mode_val = self.eval_expr(&args[2], chunk, row)?;
                    let Value::String(s) = val else { return None };
                    let Value::String(chars) = chars_val else {
                        return None;
                    };
                    let Value::Int64(mode) = mode_val else {
                        return None;
                    };
                    let char_set: Vec<char> = chars.chars().collect();
                    let result = match mode {
                        0 => s.trim_matches(|c| char_set.contains(&c)).to_string(),
                        1 => s.trim_start_matches(|c| char_set.contains(&c)).to_string(),
                        2 => s.trim_end_matches(|c| char_set.contains(&c)).to_string(),
                        _ => return None,
                    };
                    return Some(Value::String(result.into()));
                }
                None
            }
            BuiltinFunction::Ltrim => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => Some(Value::String(s.trim_start().to_string().into())),
                    _ => None,
                }
            }
            BuiltinFunction::Rtrim => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => Some(Value::String(s.trim_end().to_string().into())),
                    _ => None,
                }
            }
            BuiltinFunction::Replace => {
                if args.len() != 3 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let search = self.eval_expr(&args[1], chunk, row)?;
                let replacement = self.eval_expr(&args[2], chunk, row)?;
                match (&val, &search, &replacement) {
                    (Value::String(s), Value::String(from), Value::String(to)) => {
                        Some(Value::String(s.replace(from.as_str(), to.as_str()).into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Substring => {
                if args.len() < 2 || args.len() > 3 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let start = self.eval_expr(&args[1], chunk, row)?;
                let Value::String(s) = val else {
                    return None;
                };
                let Value::Int64(start_idx) = start else {
                    return None;
                };
                // reason: clamped to >= 0 by max(0), safe to cast to usize
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let start_idx = start_idx.max(0) as usize;
                if args.len() == 3 {
                    let length = self.eval_expr(&args[2], chunk, row)?;
                    let Value::Int64(len) = length else {
                        return None;
                    };
                    // reason: clamped to >= 0 by max(0), safe to cast to usize
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let len = len.max(0) as usize;
                    let chars: String = s.chars().skip(start_idx).take(len).collect();
                    Some(Value::String(chars.into()))
                } else {
                    let chars: String = s.chars().skip(start_idx).collect();
                    Some(Value::String(chars.into()))
                }
            }
            BuiltinFunction::Split => {
                if args.len() != 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let delim = self.eval_expr(&args[1], chunk, row)?;
                match (&val, &delim) {
                    (Value::String(s), Value::String(d)) => {
                        let parts: Vec<Value> = s
                            .split(d.as_str())
                            .map(|p| Value::String(p.to_string().into()))
                            .collect();
                        Some(Value::List(parts.into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Upper => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => Some(Value::String(s.to_uppercase().into())),
                    _ => None,
                }
            }
            BuiltinFunction::Lower => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => Some(Value::String(s.to_lowercase().into())),
                    _ => None,
                }
            }
            BuiltinFunction::CharLength => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    // reason: char count fits i64 for practical string sizes
                    #[allow(clippy::cast_possible_wrap)]
                    Value::String(s) => Some(Value::Int64(s.chars().count() as i64)),
                    _ => None,
                }
            }
            BuiltinFunction::Left => {
                if args.len() != 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let len = self.eval_expr(&args[1], chunk, row)?;
                match (&val, &len) {
                    (Value::String(s), Value::Int64(n)) => {
                        // reason: clamped to >= 0 by max(0), safe to cast to usize
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let n = (*n).max(0) as usize;
                        let result: String = s.chars().take(n).collect();
                        Some(Value::String(result.into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Right => {
                if args.len() != 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let len = self.eval_expr(&args[1], chunk, row)?;
                match (&val, &len) {
                    (Value::String(s), Value::Int64(n)) => {
                        // reason: clamped to >= 0 by max(0), safe to cast to usize
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let n = (*n).max(0) as usize;
                        let char_count = s.chars().count();
                        let skip = char_count.saturating_sub(n);
                        let result: String = s.chars().skip(skip).collect();
                        Some(Value::String(result.into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::OctetLength => {
                // octet_length(string) - byte length
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    // reason: string byte length fits i64 for practical sizes
                    #[allow(clippy::cast_possible_wrap)]
                    Value::String(s) => Some(Value::Int64(s.len() as i64)),
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            BuiltinFunction::Normalize => {
                // normalize(string [, form]) - the string in a Unicode normal form,
                // NFC when no form is given (ISO/IEC 39075 normalize function)
                if args.is_empty() || args.len() > 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let form = if args.len() == 2 {
                    match self.eval_expr(&args[1], chunk, row)? {
                        Value::String(s) => s.to_uppercase(),
                        _ => return None,
                    }
                } else {
                    "NFC".to_string()
                };
                match val {
                    Value::String(ref s) => {
                        use unicode_normalization::UnicodeNormalization;
                        let normalized: String = match form.as_str() {
                            "NFC" => s.nfc().collect(),
                            "NFD" => s.nfd().collect(),
                            "NFKC" => s.nfkc().collect(),
                            "NFKD" => s.nfkd().collect(),
                            _ => return None,
                        };
                        Some(Value::String(normalized.into()))
                    }
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            BuiltinFunction::IsNormalized => {
                // IS [NFC|NFD|NFKC|NFKD] NORMALIZED - check Unicode normalization form.
                // Args: (string_value) or (string_value, form_name)
                // Default form is NFC when not specified.
                if args.is_empty() || args.len() > 2 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                let form = if args.len() == 2 {
                    match self.eval_expr(&args[1], chunk, row)? {
                        Value::String(s) => s.to_uppercase(),
                        _ => return None,
                    }
                } else {
                    "NFC".to_string()
                };
                match val {
                    Value::String(ref s) => {
                        use unicode_normalization::UnicodeNormalization;
                        let normalized = match form.as_str() {
                            "NFC" => s.nfc().collect::<String>() == s.as_ref(),
                            "NFD" => s.nfd().collect::<String>() == s.as_ref(),
                            "NFKC" => s.nfkc().collect::<String>() == s.as_ref(),
                            "NFKD" => s.nfkd().collect::<String>() == s.as_ref(),
                            _ => return None,
                        };
                        Some(Value::Bool(normalized))
                    }
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn eval_numeric_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::Abs => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => match i.checked_abs() {
                        Some(magnitude) => Some(Value::Int64(magnitude)),
                        None => self.fail(OperatorError::numeric_out_of_range(format!("abs({i})"))),
                    },
                    Value::Float64(f) => Some(Value::Float64(f.abs())),
                    Value::Decimal(d) => Some(Value::Decimal(d.abs())),
                    _ => None,
                }
            }
            BuiltinFunction::Ceil => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Int64(i)),
                    Value::Float64(f) => Some(Value::Float64(f.ceil())),
                    Value::Decimal(d) => Some(Value::Decimal(d.ceil())),
                    _ => None,
                }
            }
            BuiltinFunction::Floor => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Int64(i)),
                    Value::Float64(f) => Some(Value::Float64(f.floor())),
                    Value::Decimal(d) => Some(Value::Decimal(d.floor())),
                    _ => None,
                }
            }
            BuiltinFunction::Round => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Int64(i)),
                    Value::Float64(f) => Some(Value::Float64(f.round())),
                    Value::Decimal(d) => Some(Value::Decimal(d.round())),
                    _ => None,
                }
            }
            BuiltinFunction::Sqrt => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).sqrt())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().sqrt())),
                    Value::Float64(f) => Some(Value::Float64(f.sqrt())),
                    _ => None,
                }
            }
            BuiltinFunction::Sign => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Int64(i.signum())),
                    Value::Decimal(d) => Some(Value::Int64(d.signum())),
                    Value::Float64(f) => {
                        if f > 0.0 {
                            Some(Value::Int64(1))
                        } else if f < 0.0 {
                            Some(Value::Int64(-1))
                        } else {
                            Some(Value::Int64(0))
                        }
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Power => {
                if args.len() != 2 {
                    return None;
                }
                let base_val = self.eval_expr(&args[0], chunk, row)?;
                let exp_val = self.eval_expr(&args[1], chunk, row)?;
                let base = match base_val {
                    Value::Int64(i) => i as f64,
                    Value::Decimal(d) => d.to_f64(),
                    Value::Float64(f) => f,
                    _ => return None,
                };
                let exponent = match exp_val {
                    Value::Int64(i) => i as f64,
                    Value::Decimal(d) => d.to_f64(),
                    Value::Float64(f) => f,
                    _ => return None,
                };
                Some(Value::Float64(base.powf(exponent)))
            }
            // A new value on every call, in [0, 1).
            BuiltinFunction::Rand => Some(Value::Float64(grafeo_common::utils::random::next_f64())),
            BuiltinFunction::Ln => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).ln())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().ln())),
                    Value::Float64(f) => Some(Value::Float64(f.ln())),
                    _ => None,
                }
            }
            BuiltinFunction::Log10 => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).log10())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().log10())),
                    Value::Float64(f) => Some(Value::Float64(f.log10())),
                    _ => None,
                }
            }
            BuiltinFunction::Log2 => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).log2())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().log2())),
                    Value::Float64(f) => Some(Value::Float64(f.log2())),
                    _ => None,
                }
            }
            BuiltinFunction::Exp => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).exp())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().exp())),
                    Value::Float64(f) => Some(Value::Float64(f.exp())),
                    _ => None,
                }
            }
            BuiltinFunction::E => Some(Value::Float64(std::f64::consts::E)),
            BuiltinFunction::Pi => Some(Value::Float64(std::f64::consts::PI)),
            BuiltinFunction::Sin => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).sin())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().sin())),
                    Value::Float64(f) => Some(Value::Float64(f.sin())),
                    _ => None,
                }
            }
            BuiltinFunction::Cos => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).cos())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().cos())),
                    Value::Float64(f) => Some(Value::Float64(f.cos())),
                    _ => None,
                }
            }
            BuiltinFunction::Tan => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).tan())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().tan())),
                    Value::Float64(f) => Some(Value::Float64(f.tan())),
                    _ => None,
                }
            }
            BuiltinFunction::Asin => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).asin())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().asin())),
                    Value::Float64(f) => Some(Value::Float64(f.asin())),
                    _ => None,
                }
            }
            BuiltinFunction::Acos => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).acos())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().acos())),
                    Value::Float64(f) => Some(Value::Float64(f.acos())),
                    _ => None,
                }
            }
            BuiltinFunction::Atan => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).atan())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().atan())),
                    Value::Float64(f) => Some(Value::Float64(f.atan())),
                    _ => None,
                }
            }
            BuiltinFunction::Atan2 => {
                if args.len() != 2 {
                    return None;
                }
                let y_val = self.eval_expr(&args[0], chunk, row)?;
                let x_val = self.eval_expr(&args[1], chunk, row)?;
                let y = match y_val {
                    Value::Int64(i) => i as f64,
                    Value::Decimal(d) => d.to_f64(),
                    Value::Float64(f) => f,
                    _ => return None,
                };
                let x = match x_val {
                    Value::Int64(i) => i as f64,
                    Value::Decimal(d) => d.to_f64(),
                    Value::Float64(f) => f,
                    _ => return None,
                };
                Some(Value::Float64(y.atan2(x)))
            }
            BuiltinFunction::Degrees => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).to_degrees())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().to_degrees())),
                    Value::Float64(f) => Some(Value::Float64(f.to_degrees())),
                    _ => None,
                }
            }
            BuiltinFunction::Radians => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Int64(i) => Some(Value::Float64((i as f64).to_radians())),
                    Value::Decimal(d) => Some(Value::Float64(d.to_f64().to_radians())),
                    Value::Float64(f) => Some(Value::Float64(f.to_radians())),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The instant the statement started (see [`StatementClock`]).
    fn statement_instant(&self) -> grafeo_common::types::Timestamp {
        self.session_context.statement_clock.instant()
    }

    fn eval_temporal_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::Date => {
                if args.is_empty() {
                    return Some(Value::Date(self.statement_instant().to_date()));
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => grafeo_common::types::Date::parse(&s).map(Value::Date),
                    Value::Timestamp(ts) => Some(Value::Date(ts.to_date())),
                    // The date where the value's offset puts it.
                    Value::ZonedDatetime(zoned) => Some(Value::Date(zoned.to_local_date())),
                    Value::Date(_) => Some(val),
                    Value::Map(m) => {
                        let year = i32::try_from(map_int(&m, "year")?).ok()?;
                        let month = u32::try_from(map_int_or(&m, "month", 1)?).ok()?;
                        let day = u32::try_from(map_int_or(&m, "day", 1)?).ok()?;
                        grafeo_common::types::Date::from_ymd(year, month, day).map(Value::Date)
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Time => {
                if args.is_empty() {
                    return Some(Value::Time(self.statement_instant().to_time()));
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => grafeo_common::types::Time::parse(&s).map(Value::Time),
                    Value::Timestamp(ts) => Some(Value::Time(ts.to_time())),
                    // The time of day where the value's offset puts it, with
                    // the offset.
                    Value::ZonedDatetime(zoned) => Some(Value::Time(zoned.to_local_time())),
                    Value::Time(_) => Some(val),
                    Value::Map(m) => {
                        let hour = u32::try_from(map_int_or(&m, "hour", 0)?).ok()?;
                        let minute = u32::try_from(map_int_or(&m, "minute", 0)?).ok()?;
                        let second = u32::try_from(map_int_or(&m, "second", 0)?).ok()?;
                        let nanosecond = u32::try_from(map_int_or(&m, "nanosecond", 0)?).ok()?;
                        grafeo_common::types::Time::from_hms_nano(hour, minute, second, nanosecond)
                            .map(Value::Time)
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Datetime => {
                if args.is_empty() {
                    return Some(Value::Timestamp(self.statement_instant()));
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => local_datetime_of_text(&s).map(Value::Timestamp),
                    Value::Timestamp(_) => Some(val),
                    // The instant, as `datetime('...+01:00')` reads one.
                    Value::ZonedDatetime(zoned) => Some(Value::Timestamp(zoned.as_timestamp())),
                    Value::Map(m) => local_datetime_of_map(&m).map(Value::Timestamp),
                    _ => None,
                }
            }
            BuiltinFunction::Duration => {
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => {
                        grafeo_common::types::Duration::parse(&s).map(Value::Duration)
                    }
                    Value::Duration(_) => Some(val),
                    Value::Map(m) => {
                        let years = map_int_or(&m, "years", 0)?;
                        let months = map_int_or(&m, "months", 0)?;
                        let weeks = map_int_or(&m, "weeks", 0)?;
                        let days = map_int_or(&m, "days", 0)?;
                        let hours = map_int_or(&m, "hours", 0)?;
                        let minutes = map_int_or(&m, "minutes", 0)?;
                        let seconds = map_int_or(&m, "seconds", 0)?;
                        let nanoseconds = map_int_or(&m, "nanoseconds", 0)?;
                        let total_months = years * 12 + months;
                        let total_days = weeks * 7 + days;
                        let total_nanos = hours * 3_600_000_000_000
                            + minutes * 60_000_000_000
                            + seconds * 1_000_000_000
                            + nanoseconds;
                        Some(Value::Duration(grafeo_common::types::Duration::new(
                            total_months,
                            total_days,
                            total_nanos,
                        )))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::ZonedDatetime => {
                if args.is_empty() {
                    return Some(Value::ZonedDatetime(
                        grafeo_common::types::ZonedDatetime::from_timestamp_offset(
                            self.statement_instant(),
                            0,
                        ),
                    ));
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                // A text or a map without a zone is at +00:00, the default zone
                // (openCypher's datetime() resolves to this function).
                let utc = |ts| grafeo_common::types::ZonedDatetime::from_timestamp_offset(ts, 0);
                match val {
                    Value::String(ref s) => grafeo_common::types::ZonedDatetime::parse(s)
                        .or_else(|| local_datetime_of_text(s).map(utc))
                        .map(Value::ZonedDatetime),
                    Value::Timestamp(ts) => Some(Value::ZonedDatetime(utc(ts))),
                    Value::ZonedDatetime(_) => Some(val),
                    Value::Map(ref m) => zoned_datetime_of_map(m).map(Value::ZonedDatetime),
                    _ => None,
                }
            }
            BuiltinFunction::ZonedTime => {
                // A time of day with an offset: the input's, +00:00 (the
                // default zone) without one, as openCypher's time() reads it
                // (Cypher's time() resolves to this function).
                let utc = |time: grafeo_common::types::Time| match time.offset_seconds() {
                    Some(_) => time,
                    None => time.with_offset(0),
                };
                if args.is_empty() {
                    return Some(Value::Time(utc(self.statement_instant().to_time())));
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::String(s) => grafeo_common::types::Time::parse(&s)
                        .map(utc)
                        .map(Value::Time),
                    Value::Time(t) => Some(Value::Time(utc(t))),
                    // The time of day where the value's offset puts it, with
                    // the offset.
                    Value::ZonedDatetime(zoned) => Some(Value::Time(zoned.to_local_time())),
                    Value::Timestamp(ts) => Some(Value::Time(utc(ts.to_time()))),
                    Value::Map(m) => {
                        let hour = u32::try_from(map_int_or(&m, "hour", 0)?).ok()?;
                        let minute = u32::try_from(map_int_or(&m, "minute", 0)?).ok()?;
                        let second = u32::try_from(map_int_or(&m, "second", 0)?).ok()?;
                        let nanosecond = u32::try_from(map_int_or(&m, "nanosecond", 0)?).ok()?;
                        let offset = match m.get(&PropertyKey::from("timezone")) {
                            None => 0,
                            Some(Value::String(zone)) => {
                                grafeo_common::types::Time::parse(&format!("00:00:00{zone}"))?
                                    .offset_seconds()?
                            }
                            Some(_) => return None,
                        };
                        grafeo_common::types::Time::from_hms_nano(hour, minute, second, nanosecond)
                            .map(|time| Value::Time(time.with_offset(offset)))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::CurrentDate => Some(Value::Date(self.statement_instant().to_date())),
            BuiltinFunction::CurrentTime => Some(Value::Time(self.statement_instant().to_time())),
            BuiltinFunction::Now => Some(Value::Timestamp(self.statement_instant())),
            BuiltinFunction::Timestamp => Some(Value::Int64(self.statement_instant().as_millis())),
            // The component functions read what the property form (`d.year`)
            // reads.
            BuiltinFunction::Year
            | BuiltinFunction::Month
            | BuiltinFunction::Day
            | BuiltinFunction::Hour
            | BuiltinFunction::Minute
            | BuiltinFunction::Second => self
                .eval_expr(args.first()?, chunk, row)?
                .temporal_component(function.name()),
            BuiltinFunction::DateTrunc => {
                if args.len() < 2 {
                    return None;
                }
                let unit = match self.eval_expr(&args[0], chunk, row)? {
                    Value::String(s) => s.to_lowercase(),
                    _ => return None,
                };
                let val = self.eval_expr(&args[1], chunk, row)?;
                match val {
                    Value::Date(d) => Some(Value::Date(d.truncate(&unit)?)),
                    Value::Time(t) => Some(Value::Time(t.truncate(&unit)?)),
                    Value::Timestamp(ts) => Some(Value::Timestamp(ts.truncate(&unit)?)),
                    Value::ZonedDatetime(zdt) => Some(Value::ZonedDatetime(zdt.truncate(&unit)?)),
                    _ => None,
                }
            }
            BuiltinFunction::TruncateDate
            | BuiltinFunction::TruncateTime
            | BuiltinFunction::TruncateLocalTime
            | BuiltinFunction::TruncateDatetime
            | BuiltinFunction::TruncateLocalDatetime => {
                let kind = match function {
                    BuiltinFunction::TruncateDate => temporal::Kind::Date,
                    BuiltinFunction::TruncateTime => temporal::Kind::Time,
                    BuiltinFunction::TruncateLocalTime => temporal::Kind::LocalTime,
                    BuiltinFunction::TruncateDatetime => temporal::Kind::Datetime,
                    _ => temporal::Kind::LocalDatetime,
                };
                let mut values = Vec::with_capacity(args.len());
                for arg in args {
                    values.push(self.eval_expr(arg, chunk, row)?);
                }
                if values.iter().any(Value::is_null) {
                    return Some(Value::Null);
                }
                let (Value::String(unit), Some(value)) = (&values[0], values.get(1)) else {
                    return None;
                };
                let overrides = match values.get(2) {
                    None => &BTreeMap::new(),
                    Some(Value::Map(overrides)) => overrides.as_ref(),
                    Some(_) => return None,
                };
                temporal::truncate(kind, unit, value, overrides)
            }
            BuiltinFunction::DurationBetween
            | BuiltinFunction::DurationInMonths
            | BuiltinFunction::DurationInDays
            | BuiltinFunction::DurationInSeconds => {
                let measure = match function {
                    BuiltinFunction::DurationBetween => temporal::Measure::Duration,
                    BuiltinFunction::DurationInMonths => temporal::Measure::Months,
                    BuiltinFunction::DurationInDays => temporal::Measure::Days,
                    _ => temporal::Measure::Seconds,
                };
                let from = self.eval_expr(args.first()?, chunk, row)?;
                let to = self.eval_expr(args.get(1)?, chunk, row)?;
                if from.is_null() || to.is_null() {
                    return Some(Value::Null);
                }
                temporal::between(measure, &from, &to)
            }
            BuiltinFunction::DatetimeFromEpoch => {
                let seconds = self.eval_expr(args.first()?, chunk, row)?;
                let nanoseconds = self.eval_expr(args.get(1)?, chunk, row)?;
                match (seconds, nanoseconds) {
                    (Value::Null, _) | (_, Value::Null) => Some(Value::Null),
                    (Value::Int64(seconds), Value::Int64(nanoseconds)) => {
                        temporal::from_epoch(seconds, nanoseconds)
                    }
                    _ => None,
                }
            }
            BuiltinFunction::DatetimeFromEpochMillis => {
                match self.eval_expr(args.first()?, chunk, row)? {
                    Value::Null => Some(Value::Null),
                    Value::Int64(millis) => temporal::from_epoch(
                        millis.div_euclid(1_000),
                        millis.rem_euclid(1_000) * 1_000_000,
                    ),
                    _ => None,
                }
            }
            BuiltinFunction::DateTransaction
            | BuiltinFunction::DateStatement
            | BuiltinFunction::DateRealtime
            | BuiltinFunction::TimeTransaction
            | BuiltinFunction::TimeStatement
            | BuiltinFunction::TimeRealtime
            | BuiltinFunction::LocalTimeTransaction
            | BuiltinFunction::LocalTimeStatement
            | BuiltinFunction::LocalTimeRealtime
            | BuiltinFunction::DatetimeTransaction
            | BuiltinFunction::DatetimeStatement
            | BuiltinFunction::DatetimeRealtime
            | BuiltinFunction::LocalDatetimeTransaction
            | BuiltinFunction::LocalDatetimeStatement
            | BuiltinFunction::LocalDatetimeRealtime => {
                use BuiltinFunction as F;
                let kind = match function {
                    F::DateTransaction | F::DateStatement | F::DateRealtime => temporal::Kind::Date,
                    F::TimeTransaction | F::TimeStatement | F::TimeRealtime => temporal::Kind::Time,
                    F::LocalTimeTransaction | F::LocalTimeStatement | F::LocalTimeRealtime => {
                        temporal::Kind::LocalTime
                    }
                    F::DatetimeTransaction | F::DatetimeStatement | F::DatetimeRealtime => {
                        temporal::Kind::Datetime
                    }
                    _ => temporal::Kind::LocalDatetime,
                };
                let clock = self.session_context.statement_clock;
                let instant = match function {
                    F::DateTransaction
                    | F::TimeTransaction
                    | F::LocalTimeTransaction
                    | F::DatetimeTransaction
                    | F::LocalDatetimeTransaction => clock.transaction_instant(),
                    F::DateStatement
                    | F::TimeStatement
                    | F::LocalTimeStatement
                    | F::DatetimeStatement
                    | F::LocalDatetimeStatement => clock.instant(),
                    _ => grafeo_common::types::Timestamp::now(),
                };
                let zone = match args.first() {
                    Some(arg) => Some(self.eval_expr(arg, chunk, row)?),
                    None => None,
                };
                temporal::clock(kind, instant, zone.as_ref())
            }
            _ => None,
        }
    }

    fn eval_path_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::Path => {
                if args.len() == 2 {
                    // path(nodes_list, edges_list) - construct from component lists
                    let nodes_val = self.eval_expr(&args[0], chunk, row)?;
                    let edges_val = self.eval_expr(&args[1], chunk, row)?;
                    match (&nodes_val, &edges_val) {
                        (Value::Null, _) | (_, Value::Null) => Some(Value::Null),
                        (Value::List(nodes), Value::List(edges)) => {
                            if nodes.is_empty() || edges.len() != nodes.len() - 1 {
                                return None;
                            }
                            Some(Value::Path {
                                nodes: Arc::from(nodes.as_ref()),
                                edges: Arc::from(edges.as_ref()),
                            })
                        }
                        _ => None,
                    }
                } else {
                    // path(node1, edge1, node2, ...) - alternating nodes and edges
                    if args.is_empty() || args.len().is_multiple_of(2) {
                        return None;
                    }
                    let mut nodes = Vec::with_capacity(args.len() / 2 + 1);
                    let mut edges = Vec::with_capacity(args.len() / 2);
                    for (i, arg) in args.iter().enumerate() {
                        let val = self.eval_expr(arg, chunk, row)?;
                        if i % 2 == 0 {
                            nodes.push(val);
                        } else {
                            edges.push(val);
                        }
                    }
                    Some(Value::Path {
                        nodes: nodes.into(),
                        edges: edges.into(),
                    })
                }
            }
            BuiltinFunction::PathLength => {
                // PATH_LENGTH(path) (ISO/IEC 39075 20.21): the number of edges
                // of a path value. A path variable reads its length column
                // instead (see the translators).
                if args.len() != 1 {
                    return None;
                }
                match self.eval_expr(&args[0], chunk, row)? {
                    Value::Path { edges, .. } => i64::try_from(edges.len()).ok().map(Value::Int64),
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            BuiltinFunction::Nodes => {
                // nodes(path) - extracts nodes from a path value
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Path { nodes, .. } => Some(Value::List(nodes)),
                    Value::Map(map) => map.get(&PropertyKey::from("nodes")).cloned(),
                    Value::List(items) => {
                        // Legacy: alternating node, edge, node, edge, ...
                        let nodes: Vec<Value> = items.iter().step_by(2).cloned().collect();
                        Some(Value::List(nodes.into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::Edges => {
                // edges(path) / relationships(path) - extracts edges from a path value
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Path { edges, .. } => Some(Value::List(edges)),
                    Value::Map(map) => map.get(&PropertyKey::from("edges")).cloned(),
                    Value::List(items) => {
                        // Legacy: alternating node, edge, node, edge, ...
                        let edges: Vec<Value> = items.iter().skip(1).step_by(2).cloned().collect();
                        Some(Value::List(edges.into()))
                    }
                    _ => None,
                }
            }
            BuiltinFunction::IsAcyclic => {
                // isAcyclic(path) - true if no node appears more than once
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Path { nodes, .. } => {
                        let mut seen = std::collections::HashSet::new();
                        let acyclic = nodes
                            .iter()
                            .all(|n| seen.insert(HashableValue::new(n.clone())));
                        Some(Value::Bool(acyclic))
                    }
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            BuiltinFunction::IsSimple => {
                // isSimple(path) - true if no node repeats except possibly first == last
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Path { nodes, .. } => {
                        if nodes.is_empty() {
                            return Some(Value::Bool(true));
                        }
                        let mut seen = std::collections::HashSet::new();
                        let simple = nodes.iter().enumerate().all(|(i, n)| {
                            let hv = HashableValue::new(n.clone());
                            if !seen.insert(hv) {
                                // Duplicate allowed only if last node == first node
                                i == nodes.len() - 1 && n == &nodes[0]
                            } else {
                                true
                            }
                        });
                        Some(Value::Bool(simple))
                    }
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            BuiltinFunction::IsTrail => {
                // isTrail(path) - true if no edge repeats
                if args.len() != 1 {
                    return None;
                }
                let val = self.eval_expr(&args[0], chunk, row)?;
                match val {
                    Value::Path { edges, .. } => {
                        let mut seen = std::collections::HashSet::new();
                        let trail = edges
                            .iter()
                            .all(|e| seen.insert(HashableValue::new(e.clone())));
                        Some(Value::Bool(trail))
                    }
                    Value::Null => Some(Value::Null),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Coerces a `Value` to a borrowed or owned float slice for vector math.
    ///
    /// Handles both `Value::Vector` (native) and `Value::List` (GQL inline literal
    /// form `[0.9, 0.1, 0.0]`, a list of numbers: decimals in GQL, floats in Cypher).
    fn coerce_to_float_vec(val: &Value) -> Option<std::borrow::Cow<'_, [f32]>> {
        match val {
            Value::Vector(v) => Some(std::borrow::Cow::Borrowed(v.as_ref())),
            Value::List(list) => {
                let mut vec = Vec::with_capacity(list.len());
                for item in list.iter() {
                    vec.push(item.as_vector_component()?);
                }
                Some(std::borrow::Cow::Owned(vec))
            }
            _ => None,
        }
    }

    fn eval_vector_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::CosineSimilarity => {
                if args.len() != 2 {
                    return None;
                }
                let a_val = self.eval_expr(&args[0], chunk, row)?;
                let b_val = self.eval_expr(&args[1], chunk, row)?;
                let a = Self::coerce_to_float_vec(&a_val)?;
                let b = Self::coerce_to_float_vec(&b_val)?;
                if a.len() != b.len() {
                    return None;
                }
                Some(Value::Float64(
                    crate::index::vector::cosine_similarity(&a, &b) as f64,
                ))
            }
            BuiltinFunction::CosineDistance => {
                if args.len() != 2 {
                    return None;
                }
                let a_val = self.eval_expr(&args[0], chunk, row)?;
                let b_val = self.eval_expr(&args[1], chunk, row)?;
                let a = Self::coerce_to_float_vec(&a_val)?;
                let b = Self::coerce_to_float_vec(&b_val)?;
                if a.len() != b.len() {
                    return None;
                }
                // cosine_distance = 1 - cosine_similarity, range [0, 2]
                Some(Value::Float64(
                    crate::index::vector::cosine_distance(&a, &b) as f64,
                ))
            }
            BuiltinFunction::EuclideanDistance => {
                if args.len() != 2 {
                    return None;
                }
                let a_val = self.eval_expr(&args[0], chunk, row)?;
                let b_val = self.eval_expr(&args[1], chunk, row)?;
                let a = Self::coerce_to_float_vec(&a_val)?;
                let b = Self::coerce_to_float_vec(&b_val)?;
                if a.len() != b.len() {
                    return None;
                }
                Some(Value::Float64(
                    crate::index::vector::euclidean_distance(&a, &b) as f64,
                ))
            }
            BuiltinFunction::DotProduct => {
                if args.len() != 2 {
                    return None;
                }
                let a_val = self.eval_expr(&args[0], chunk, row)?;
                let b_val = self.eval_expr(&args[1], chunk, row)?;
                let a = Self::coerce_to_float_vec(&a_val)?;
                let b = Self::coerce_to_float_vec(&b_val)?;
                if a.len() != b.len() {
                    return None;
                }
                Some(Value::Float64(
                    crate::index::vector::dot_product(&a, &b) as f64
                ))
            }
            BuiltinFunction::ManhattanDistance => {
                if args.len() != 2 {
                    return None;
                }
                let a_val = self.eval_expr(&args[0], chunk, row)?;
                let b_val = self.eval_expr(&args[1], chunk, row)?;
                let a = Self::coerce_to_float_vec(&a_val)?;
                let b = Self::coerce_to_float_vec(&b_val)?;
                if a.len() != b.len() {
                    return None;
                }
                Some(Value::Float64(
                    crate::index::vector::manhattan_distance(&a, &b) as f64,
                ))
            }
            _ => None,
        }
    }

    #[cfg(feature = "text-index")]
    fn eval_text_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::TextScore | BuiltinFunction::TextMatch => {
                if args.len() != 2 {
                    return None;
                }

                // First arg must be a property access (e.g., n.body)
                let FilterExpression::Property { variable, property } = &args[0] else {
                    return None;
                };

                // Get node_id from the chunk: the column holds the node, or
                // the node record a projection made of it (`RETURN s ...
                // ORDER BY text_score(s.body, $q)`).
                let col_idx = *self.variable_columns.get(variable.as_str())?;
                let col = chunk.column(col_idx)?;
                let node_id = col
                    .get_node_id(row)
                    .or_else(|| node_record_id(&col.get_value(row)?))?;

                // Second arg: query string
                let query_val = self.eval_expr(&args[1], chunk, row)?;
                let Value::String(query_str) = &query_val else {
                    return None;
                };

                // Get the node's labels and try each for a text index match
                let labels = self.resolve_labels(node_id)?;
                let score = labels.iter().find_map(|label| {
                    self.seen(
                        self.store
                            .score_text(node_id, label, property, query_str, self.view),
                        None,
                    )
                })?;

                if function == BuiltinFunction::TextMatch {
                    Some(Value::Bool(score > 0.0))
                } else {
                    Some(Value::Float64(score))
                }
            }
            _ => None,
        }
    }

    #[cfg(not(feature = "text-index"))]
    fn eval_text_fn(
        &self,
        _function: BuiltinFunction,
        _args: &[FilterExpression],
        _chunk: &DataChunk,
        _row: usize,
    ) -> Option<Value> {
        None
    }

    fn eval_session_fn(
        &self,
        function: BuiltinFunction,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match function {
            BuiltinFunction::SessionUser => {
                // session_user() - returns the current session user
                // For embedded databases, returns a default user string
                Some(Value::String("default".into()))
            }
            // ISO/IEC 39075 Section 17.1 / Section 21: session schema/graph references
            BuiltinFunction::CurrentSchema => {
                Some(self.session_context.current_schema.as_ref().map_or_else(
                    || Value::String("default".into()),
                    |s| Value::String(s.clone().into()),
                ))
            }
            BuiltinFunction::CurrentGraph => {
                Some(self.session_context.current_graph.as_ref().map_or_else(
                    || Value::String("default".into()),
                    |g| Value::String(g.clone().into()),
                ))
            }
            BuiltinFunction::HomeSchema => {
                Some(self.session_context.home_schema.as_ref().map_or_else(
                    || Value::String("default".into()),
                    |s| Value::String(s.clone().into()),
                ))
            }
            BuiltinFunction::HomeGraph => {
                Some(self.session_context.home_graph.as_ref().map_or_else(
                    || Value::String("default".into()),
                    |g| Value::String(g.clone().into()),
                ))
            }
            // Grafeo extension: info() returns database metadata as a map
            BuiltinFunction::Info => {
                Some(self.seen(self.session_context.db_info.get().cloned(), Value::Null))
            }
            // Grafeo extension: schema() returns schema metadata as a map
            BuiltinFunction::Schema => {
                Some(self.seen(self.session_context.schema_info.get().cloned(), Value::Null))
            }
            BuiltinFunction::Nullif => {
                // NULLIF(expr1, expr2) - returns NULL if expr1 = expr2, else expr1
                if args.len() != 2 {
                    return None;
                }
                let val1 = self.eval_expr(&args[0], chunk, row)?;
                let val2 = self.eval_expr(&args[1], chunk, row)?;
                // Three-valued: NULLIF(NULL, x) = NULL; NULLIF(x, NULL) = x
                if val1.is_null() || val2.is_null() {
                    Some(val1)
                } else if self.equals(&val1, &val2) == Some(true) {
                    Some(Value::Null)
                } else {
                    Some(val1)
                }
            }
            _ => None,
        }
    }

    fn eval_case(
        &self,
        operand: Option<&FilterExpression>,
        when_clauses: &[(FilterExpression, FilterExpression)],
        else_clause: Option<&FilterExpression>,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match self.case_part(operand, when_clauses, chunk, row) {
            Some(index) => self.eval_expr(&when_clauses[index].1, chunk, row),
            // No match - return ELSE or NULL
            None => match else_clause {
                Some(else_expr) => self.eval_expr(else_expr, chunk, row),
                None => Some(Value::Null),
            },
        }
    }

    /// `left op right` of the evaluated operands, for an operator other than
    /// `IN`, AND, OR and XOR: a node or edge beside a string under `+`, and
    /// operands of kinds kept apart, are not compared as their ids.
    #[allow(
        clippy::too_many_arguments,
        reason = "both operands as expressions (for their kind) and as values, as the binary arm has them"
    )]
    fn binary_values(
        &self,
        left: &FilterExpression,
        left_val: &Value,
        op: BinaryFilterOp,
        right: &FilterExpression,
        right_val: &Value,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        if matches!(op, BinaryFilterOp::Add | BinaryFilterOp::Concat)
            && let Some(entity) =
                self.entity_beside_a_string(left, left_val, right, right_val, chunk, row)
        {
            return self.fail(OperatorError::wrong_kind(format!(
                "no {} of {} and a string: {}",
                if op == BinaryFilterOp::Add {
                    "sum"
                } else {
                    "concatenation"
                },
                entity.name(),
                binary_text(left_val, op, right_val)
            )));
        }
        if let Some((left_kind, right_kind)) =
            self.kinds_apart(left, left_val, op, right, right_val, chunk, row)
        {
            return self.compare_across_kinds(left_val, left_kind, op, right_val, right_kind);
        }
        self.eval_binary_op(left_val, op, right_val)
    }

    /// `base[index]` of the evaluated `base_val` and `index_val`; `base` is
    /// the expression, for a node or edge read through its id.
    fn index_access(
        &self,
        base: &FilterExpression,
        base_val: &Value,
        index_val: &Value,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<Value> {
        match (base_val, index_val) {
            (Value::List(items), Value::Int64(i)) => {
                list_position(items.len(), *i).and_then(|idx| items.get(idx).cloned())
            }
            (Value::String(s), Value::Int64(i)) => {
                // From the end, in characters as the index counts: only then
                // are they counted.
                let position = if *i < 0 {
                    list_position(s.chars().count(), *i)
                } else {
                    usize::try_from(*i).ok()
                };
                position
                    .and_then(|idx| s.chars().nth(idx))
                    .map(|c| Value::String(c.to_string().into()))
            }
            (Value::Map(m), Value::String(key)) => {
                let prop_key = PropertyKey::new(key.as_str());
                m.get(&prop_key).cloned()
            }
            // A component of a temporal property or a point (`n.born.month`,
            // `n.loc.x`).
            (
                Value::Date(_)
                | Value::Time(_)
                | Value::Timestamp(_)
                | Value::ZonedDatetime(_)
                | Value::Duration(_)
                | Value::Point(_),
                Value::String(key),
            ) => base_val.component(key),
            // A node or edge reference (an item of a list whose items differ
            // in kind) says its kind itself.
            (Value::NodeRef(id), Value::String(key)) => self
                .resolve_node(*id)
                .and_then(|node| node.get_property(key.as_str()).cloned()),
            (Value::EdgeRef(id), Value::String(key)) => self
                .resolve_edge(*id)
                .and_then(|edge| edge.get_property(key.as_str()).cloned()),
            (_, Value::String(key)) => {
                // Node/edge bracket access: n['name'] looks up a property
                // via the store when the base variable refers to a node or edge.
                if let FilterExpression::Variable(var) = base
                    && let Some(&col_idx) = self.variable_columns.get(var)
                    && let Some(col) = chunk.column(col_idx)
                {
                    if let Some(node_id) = col.get_node_id(row)
                        && let Some(node) = self.resolve_node(node_id)
                    {
                        return node.get_property(key.as_str()).cloned();
                    }
                    if let Some(edge_id) = col.get_edge_id(row)
                        && let Some(edge) = self.resolve_edge(edge_id)
                    {
                        return edge.get_property(key.as_str()).cloned();
                    }
                }
                // A node or edge taken from a list, a map or a
                // function (`rs[0].w`, `head(rs).w`, `x.msg.id`,
                // `startNode(r).name`) is its ID.
                if let Value::Int64(id) = base_val
                    && let Ok(id) = u64::try_from(*id)
                {
                    return match self.shape(base, chunk, row) {
                        LogicalType::Node => self
                            .resolve_node(NodeId::new(id))
                            .and_then(|node| node.get_property(key.as_str()).cloned()),
                        LogicalType::Edge => self
                            .resolve_edge(EdgeId::new(id))
                            .and_then(|edge| edge.get_property(key.as_str()).cloned()),
                        _ => None,
                    };
                }
                // A list is indexed by a position, not a name.
                if matches!(base_val, Value::List(_)) {
                    return self.fail(wrong_index(base_val, index_val));
                }
                None
            }
            (Value::List(_) | Value::String(_), index) if !index.is_null() => {
                self.fail(wrong_index(base_val, index_val))
            }
            _ => None,
        }
    }

    /// The WHEN clause whose result a CASE gives for `row`, `None` for the
    /// ELSE (or null without one).
    fn case_part(
        &self,
        operand: Option<&FilterExpression>,
        when_clauses: &[(FilterExpression, FilterExpression)],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<usize> {
        if let Some(test_expr) = operand {
            // Simple CASE: CASE expr WHEN val1 THEN res1 ...
            // Use unwrap_or(Null) so a NULL test expression falls through to ELSE
            // rather than short-circuiting the entire CASE (NULL != anything).
            let test_val = self.eval_expr(test_expr, chunk, row).unwrap_or(Value::Null);
            when_clauses.iter().position(|(when_expr, _)| {
                let when_val = self.eval_expr(when_expr, chunk, row).unwrap_or(Value::Null);
                // Three-valued logic: NULL never matches anything in simple CASE
                !test_val.is_null()
                    && !when_val.is_null()
                    && self.equals(&test_val, &when_val) == Some(true)
            })
        } else {
            // Searched CASE: CASE WHEN cond1 THEN res1 ...
            // Use unwrap_or(Null) so a NULL/UNKNOWN condition falls through
            // to the next WHEN or ELSE (three-valued logic: only TRUE matches).
            when_clauses.iter().position(|(when_expr, _)| {
                self.eval_expr(when_expr, chunk, row)
                    .unwrap_or(Value::Null)
                    .as_bool()
                    == Some(true)
            })
        }
    }

    /// The first argument of a `coalesce` that is not null, and its
    /// position; `None` when every argument is null.
    fn coalesce_part(
        &self,
        args: &[FilterExpression],
        chunk: &DataChunk,
        row: usize,
    ) -> Option<(Value, usize)> {
        args.iter().enumerate().find_map(|(index, arg)| {
            self.eval_expr(arg, chunk, row)
                .filter(|value| !value.is_null())
                .map(|value| (value, index))
        })
    }

    fn eval_unary_op(&self, op: UnaryFilterOp, val: Option<Value>) -> Option<Value> {
        match op {
            UnaryFilterOp::Not => {
                let v = val?.as_bool()?;
                Some(Value::Bool(!v))
            }
            UnaryFilterOp::IsNull => Some(Value::Bool(
                val.is_none() || matches!(val, Some(Value::Null)),
            )),
            UnaryFilterOp::IsNotNull => Some(Value::Bool(
                val.is_some() && !matches!(val, Some(Value::Null)),
            )),
            UnaryFilterOp::Neg => match val? {
                Value::Int64(i) => match i.checked_neg() {
                    Some(negated) => Some(Value::Int64(negated)),
                    None => self.fail(OperatorError::numeric_out_of_range(format!("-({i})"))),
                },
                Value::Float64(f) => Some(Value::Float64(-f)),
                Value::Decimal(d) => Some(Value::Decimal(d.neg())),
                Value::Duration(d) => Some(Value::Duration(d.neg())),
                Value::Null => None,
                other => self.fail(sign_of_a_non_number('-', &other)),
            },
            UnaryFilterOp::Pos => match val? {
                number @ (Value::Int64(_)
                | Value::Float64(_)
                | Value::Decimal(_)
                | Value::Duration(_)) => Some(number),
                Value::Null => None,
                other => self.fail(sign_of_a_non_number('+', &other)),
            },
        }
    }

    /// The kinds of the operands of `=`, `<>`, `<`, `<=`, `>` and `>=` when
    /// they are known to be kept apart (see `OperandKind::apart_from`): a node
    /// or an edge, which evaluate to their ids, against a value or an entity
    /// of the other kind. `None` when the comparison runs on the values.
    #[allow(
        clippy::too_many_arguments,
        reason = "both operands as expressions (for their kind) and as values, as the binary arm has them"
    )]
    fn kinds_apart(
        &self,
        left: &FilterExpression,
        left_val: &Value,
        op: BinaryFilterOp,
        right: &FilterExpression,
        right_val: &Value,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<(OperandKind, OperandKind)> {
        let comparison = matches!(
            op,
            BinaryFilterOp::Eq
                | BinaryFilterOp::Ne
                | BinaryFilterOp::Lt
                | BinaryFilterOp::Le
                | BinaryFilterOp::Gt
                | BinaryFilterOp::Ge
        );
        // An entity evaluates to its id, an integer, or to its reference: only then can the kinds
        // differ
        let may_be_entity = |value: &Value| {
            matches!(
                value,
                Value::Int64(_) | Value::NodeRef(_) | Value::EdgeRef(_)
            )
        };
        if !comparison
            || left_val.is_null()
            || right_val.is_null()
            || !(may_be_entity(left_val) || may_be_entity(right_val))
        {
            return None;
        }
        let left_kind = self.value_kind(left, left_val, chunk, row);
        let right_kind = self.value_kind(right, right_val, chunk, row);
        left_kind
            .apart_from(right_kind)
            .then_some((left_kind, right_kind))
    }

    /// The kind of an operand whose value is `value`: a node or edge
    /// reference says its own, any other value its expression's (see
    /// [`operand_kind`](Self::operand_kind)).
    fn value_kind(
        &self,
        expr: &FilterExpression,
        value: &Value,
        chunk: &DataChunk,
        row: usize,
    ) -> OperandKind {
        match value {
            Value::NodeRef(_) => OperandKind::Node,
            Value::EdgeRef(_) => OperandKind::Edge,
            _ => self.operand_kind(expr, chunk, row),
        }
    }

    /// The kind of the node or edge that a `+` or a `||` joins to a string, on either side: it
    /// evaluates to its id, an integer, or (taken from a path, `nodes(p)[0]`) to its record,
    /// a map, which the operator would write as text, so only its shape tells it apart;
    /// `None` for any other operands.
    fn entity_beside_a_string(
        &self,
        left: &FilterExpression,
        left_val: &Value,
        right: &FilterExpression,
        right_val: &Value,
        chunk: &DataChunk,
        row: usize,
    ) -> Option<OperandKind> {
        let beside = match (left_val, right_val) {
            (Value::String(_), Value::NodeRef(_)) | (Value::NodeRef(_), Value::String(_)) => {
                return Some(OperandKind::Node);
            }
            (Value::String(_), Value::EdgeRef(_)) | (Value::EdgeRef(_), Value::String(_)) => {
                return Some(OperandKind::Edge);
            }
            (Value::String(_), Value::Map(_)) => right,
            (Value::Map(_), Value::String(_)) => left,
            _ => return None,
        };
        let kind = self.operand_kind(beside, chunk, row);
        matches!(kind, OperandKind::Node | OperandKind::Edge).then_some(kind)
    }

    /// The error of `||` of operands it does not join (only strings, and a list with a list):
    /// invalid value type (22G12). A string beside a value a cast writes as text (a number, a
    /// boolean, a temporal value or a duration) names the cast that keeps its text:
    /// `CAST(x AS STRING)`, in SQL/PGQ `CAST(x AS VARCHAR)`.
    fn concatenation_of_wrong_kinds(&self, left: &Value, right: &Value) -> OperatorError {
        let text = wrong_kinds_text(left, BinaryFilterOp::Concat, right);
        let castable = match (left, right) {
            (Value::String(_), other) | (other, Value::String(_)) => matches!(
                other,
                Value::Int64(_)
                    | Value::Float64(_)
                    | Value::Decimal(_)
                    | Value::Bool(_)
                    | Value::Date(_)
                    | Value::Time(_)
                    | Value::Timestamp(_)
                    | Value::ZonedDatetime(_)
                    | Value::Duration(_)
            ),
            _ => false,
        };
        if !castable {
            return OperatorError::wrong_kind(text);
        }
        let string = if self.session_context.language == StatementLanguage::SqlPgq {
            "VARCHAR"
        } else {
            "STRING"
        };
        OperatorError::wrong_kind(format!(
            "{text}; write CAST(x AS {string}) to join its text"
        ))
    }

    /// A comparison between operands of kinds kept apart: `=` is false and
    /// `<>` true in GQL and Cypher (ISO/IEC 39075 19.3 General Rule 2 a i
    /// with universal comparison, and openCypher). SQL/PGQ's comparands must
    /// be comparable, for `=` and `<>` too (ISO/IEC 9075-2 8.2 Syntax Rule 3),
    /// so there every operator fails as not comparable (22G04), as a
    /// comparison of two values of different kinds does. The ordering
    /// operators are null in Cypher, and in GQL still fail as not comparable
    /// until a value can hold a node or an edge. A null never gets here: a
    /// comparison with one is unknown.
    fn compare_across_kinds(
        &self,
        left: &Value,
        left_kind: OperandKind,
        op: BinaryFilterOp,
        right: &Value,
        right_kind: OperandKind,
    ) -> Option<Value> {
        match op {
            _ if self.session_context.language == StatementLanguage::SqlPgq => {
                self.fail(not_comparable(left, left_kind, right, right_kind))
            }
            BinaryFilterOp::Eq => Some(Value::Bool(false)),
            BinaryFilterOp::Ne => Some(Value::Bool(true)),
            _ if self.follows_opencypher() => None,
            _ => self.fail(not_comparable(left, left_kind, right, right_kind)),
        }
    }

    /// What a comparison operand is: a node or an edge by its shape (they
    /// evaluate to their ids), a value by the form of its expression (a
    /// literal, a property, arithmetic, a sign, or a function that gives a
    /// value, such as `id()`), and otherwise unknown: a column whose type is
    /// lost (after `collect()`, a list value) may hold either.
    fn operand_kind(&self, expr: &FilterExpression, chunk: &DataChunk, row: usize) -> OperandKind {
        if matches!(expr, FilterExpression::Literal(value) if !value.is_null()) {
            return OperandKind::Value;
        }
        match OperandKind::of_shape(&self.shape(expr, chunk, row)) {
            OperandKind::Unknown => {}
            entity => return entity,
        }
        match expr {
            FilterExpression::Literal(value) if !value.is_null() => OperandKind::Value,
            FilterExpression::Property { .. } => OperandKind::Value,
            FilterExpression::Binary {
                op:
                    BinaryFilterOp::Add
                    | BinaryFilterOp::Sub
                    | BinaryFilterOp::Mul
                    | BinaryFilterOp::Div
                    | BinaryFilterOp::Mod
                    | BinaryFilterOp::Concat,
                ..
            } => OperandKind::Value,
            FilterExpression::Unary {
                op: UnaryFilterOp::Neg | UnaryFilterOp::Pos,
                ..
            } => OperandKind::Value,
            FilterExpression::FunctionCall {
                function:
                    BuiltinFunction::Id
                    | BuiltinFunction::ElementId
                    | BuiltinFunction::Type
                    | BuiltinFunction::Size
                    | BuiltinFunction::ToString
                    | BuiltinFunction::ToInteger
                    | BuiltinFunction::ToFloat,
                ..
            } => OperandKind::Value,
            _ => OperandKind::Unknown,
        }
    }

    /// Whether one operand is a NaN float and the other a number.
    fn nan_against_a_number(left: &Value, right: &Value) -> bool {
        let nan = |value: &Value| matches!(value, Value::Float64(f) if f.is_nan());
        let number = |value: &Value| {
            matches!(
                value,
                Value::Int64(_) | Value::Float64(_) | Value::Decimal(_)
            )
        };
        (nan(left) && number(right)) || (nan(right) && number(left))
    }

    /// Whether values follow openCypher's rules rather than ISO GQL's, by the statement's
    /// language.
    fn follows_opencypher(&self) -> bool {
        self.session_context.language.follows_opencypher()
    }

    /// The query's `=`, three-valued: `None` for Unknown (see
    /// [`equals`](super::value_utils::equals)).
    fn equals(&self, left: &Value, right: &Value) -> Option<bool> {
        super::value_utils::equals(left, right, self.session_context.temporal_comparison)
    }

    /// Checks if a value matches a GQL type name (used by IS TYPED).
    /// Whether `val` is a value of the type `type_name` names (see
    /// [`ValueType`]): false for a name that is no type.
    fn value_matches_type(val: &Value, type_name: &str) -> bool {
        ValueType::from_name(type_name).is_some_and(|value_type| value_type.is_type_of(val))
    }

    /// Coerces a value to a target GQL type. Returns None if coercion is impossible.
    fn coerce_to_type(val: Value, type_name: &str) -> Option<Value> {
        match type_name.to_uppercase().as_str() {
            "INTEGER" | "INT" | "INT64" => match val {
                Value::Int64(_) => Some(val),
                // reason: type coercion intentionally truncates float to int
                #[allow(clippy::cast_possible_truncation)]
                Value::Float64(f) => Some(Value::Int64(f as i64)),
                Value::Decimal(d) => d.trunc_to_i64().map(Value::Int64),
                Value::String(ref s) => s.parse::<i64>().ok().map(Value::Int64),
                Value::Bool(b) => Some(Value::Int64(i64::from(b))),
                _ => None,
            },
            "FLOAT" | "FLOAT64" | "DOUBLE" => match val {
                Value::Float64(_) => Some(val),
                Value::Int64(i) => Some(Value::Float64(i as f64)),
                Value::Bool(b) => Some(Value::Float64(if b { 1.0 } else { 0.0 })),
                Value::Decimal(d) => Some(Value::Float64(d.to_f64())),
                Value::String(ref s) => s.parse::<f64>().ok().map(Value::Float64),
                _ => None,
            },
            "DECIMAL" | "DEC" => to_decimal(&val).map(Value::Decimal),
            "STRING" => match val {
                Value::String(_) => Some(val),
                Value::Timestamp(ts) => Some(Value::String(ts.to_local_text().into())),
                Value::Float64(f) => Some(Value::String(super::value_utils::float_text(f).into())),
                other => Some(Value::String(other.to_string().into())),
            },
            "BOOLEAN" | "BOOL" => match val {
                Value::Bool(_) => Some(val),
                Value::Int64(i) => Some(Value::Bool(i != 0)),
                Value::Float64(f) => Some(Value::Bool(f != 0.0)),
                Value::Decimal(d) => Some(Value::Bool(d.signum() != 0)),
                Value::String(ref s) => match s.to_lowercase().as_str() {
                    "true" => Some(Value::Bool(true)),
                    "false" => Some(Value::Bool(false)),
                    _ => None,
                },
                _ => None,
            },
            _ => {
                // For unknown types, keep value as-is if it already matches
                if Self::value_matches_type(&val, &type_name.to_uppercase()) {
                    Some(val)
                } else {
                    None
                }
            }
        }
    }

    /// How `<`, `<=`, `>` and `>=` find `left` against `right`. NaN against a number is unordered
    /// (IEEE). Two lists, or two paths, compare at the first pair of elements that are not equal
    /// (their `=` false or unknown), by this same comparison, or else by their lengths, a prefix
    /// the lesser (see [`walk_elements`](super::value_utils::walk_elements)). Other values by
    /// [`compare_values`](Self::compare_values).
    fn comparison(&self, left: &Value, right: &Value) -> Comparison {
        if Self::nan_against_a_number(left, right) {
            return Comparison::Unordered;
        }
        if let Some((a, b)) = super::value_utils::sequences(left, right) {
            let walked = super::value_utils::walk_elements(a, b, |x, y| {
                (self.equals(x, y) != Some(true)).then(|| self.comparison(x, y))
            });
            return match walked {
                super::value_utils::Walk::Decided(comparison) => comparison,
                super::value_utils::Walk::Lengths(order) => Comparison::Ordered(order),
            };
        }
        self.compare_values(left, right)
            .map_or(Comparison::Unknown, |order| {
                Comparison::Ordered(order.cmp(&0))
            })
    }

    fn compare_values(&self, left: &Value, right: &Value) -> Option<i32> {
        match (left, right) {
            (Value::Decimal(_), Value::Decimal(_) | Value::Int64(_) | Value::Float64(_))
            | (Value::Int64(_) | Value::Float64(_), Value::Decimal(_)) => {
                left.compare_decimal(right).map(|o| o as i32)
            }
            (Value::Int64(a), Value::Int64(b)) => Some(a.cmp(b) as i32),
            // Two nodes, or two edges, by id, as the ids of two plain columns compare.
            (Value::NodeRef(a), Value::NodeRef(b)) => Some(a.cmp(b) as i32),
            (Value::EdgeRef(a), Value::EdgeRef(b)) => Some(a.cmp(b) as i32),
            // A reference and a bare id (see `value_utils::equals`).
            (Value::NodeRef(NodeId(id)) | Value::EdgeRef(EdgeId(id)), Value::Int64(other)) => {
                Some(i128::from(*id).cmp(&i128::from(*other)) as i32)
            }
            (Value::Int64(other), Value::NodeRef(NodeId(id)) | Value::EdgeRef(EdgeId(id))) => {
                Some(i128::from(*other).cmp(&i128::from(*id)) as i32)
            }
            // False is below true (ISO/IEC 39075 19.3).
            (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b) as i32),
            // NaN is neither less nor greater than anything (IEEE).
            (Value::Float64(a), Value::Float64(b)) => a.partial_cmp(b).map(|o| o as i32),
            (Value::String(a), Value::String(b)) => Some(a.cmp(b) as i32),
            // An integer and a float compare exactly, as ORDER BY and = do.
            (Value::Int64(a), Value::Float64(b)) => {
                super::value_utils::partial_cmp_int_float(*a, *b).map(|o| o as i32)
            }
            (Value::Float64(a), Value::Int64(b)) => {
                super::value_utils::partial_cmp_int_float(*b, *a).map(|o| o.reverse() as i32)
            }
            // A zoned and a local datetime or time: as the query's language
            // reads them (see `TemporalComparison`).
            _ if TemporalComparison::is_mixed_pair(left, right) => self
                .session_context
                .temporal_comparison
                .compare_mixed(left, right)
                .map(|o| o as i32),
            // Temporal comparisons
            (Value::Timestamp(a), Value::Timestamp(b)) => Some(a.cmp(b) as i32),
            (Value::Date(a), Value::Date(b)) => Some(a.cmp(b) as i32),
            (Value::Time(a), Value::Time(b)) => Some(a.cmp(b) as i32),
            _ if super::value_utils::of_two_kinds(left, right) => {
                self.order_across_kinds(left, right)
            }
            // Zoned datetimes, also against a timestamp: by their instant.
            _ => left.compare_instants(right).map(|o| o as i32),
        }
    }

    /// The order of two values of two kinds, by the statement's rule (see
    /// [`across_kinds`](Self::across_kinds)); SQL/PGQ raises, as its comparands must be comparable
    /// (22G04).
    fn order_across_kinds(&self, left: &Value, right: &Value) -> Option<i32> {
        if self.session_context.language == StatementLanguage::SqlPgq
            && super::value_utils::of_two_kinds(left, right)
        {
            self.fail(not_comparable(
                left,
                OperandKind::Value,
                right,
                OperandKind::Value,
            ));
            return None;
        }
        super::value_utils::order_beyond_kind(left, right, self.across_kinds())
            .map(|order| order as i32)
    }

    /// How the statement's `<` orders two kinds: GQL by the order across kinds, openCypher not.
    fn across_kinds(&self) -> super::value_utils::AcrossKinds {
        if self.follows_opencypher() {
            super::value_utils::AcrossKinds::Apart
        } else {
            super::value_utils::AcrossKinds::Ordered
        }
    }
}

/// How `<`, `<=`, `>` and `>=` find two values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Comparison {
    /// In this order: each operator holds as it says.
    Ordered(std::cmp::Ordering),
    /// Neither less, equal nor greater, so each operator is false: NaN against a number (IEEE).
    Unordered,
    /// Unknown, so each operator is null: a null, or two values the statement does not order.
    Unknown,
}

/// A fast-path `EXISTS` or `COUNT` pattern (see
/// [`FilterExpression::ExistsSubquery`]).
struct SubqueryPattern<'a> {
    start: &'a str,
    end: &'a str,
    edge: Option<&'a str>,
    direction: Direction,
    edge_types: &'a [arcstr::ArcStr],
    end_labels: &'a Option<Vec<String>>,
    hops: Hops,
}

/// How many edges a subquery pattern has.
#[derive(Clone, Copy)]
enum Hops {
    /// One edge.
    One,
    /// A variable-length edge: 1 to this many (`None`: any number).
    Path(Option<u32>),
}

/// The node `column` holds at `row`, once [`refused_reference`](ExpressionPredicate::refused_reference)
/// let the row through.
fn checked_node(column: &ValueVector, row: usize) -> Option<NodeId> {
    super::node_at(column, row).ok().flatten()
}

/// The edge `column` holds at `row`, as [`checked_node`].
fn checked_edge(column: &ValueVector, row: usize) -> Option<EdgeId> {
    super::edge_at(column, row).ok().flatten()
}

/// What a row binds a variable of a subquery pattern to.
enum Bound<T> {
    /// The row has no such variable: the pattern binds it.
    No,
    /// The row holds null there, or not a node or edge: nothing matches it.
    Null,
    /// The row holds this node or edge.
    To(T),
}

impl Bound<NodeId> {
    /// The node, when the row binds one.
    fn node(self) -> Option<NodeId> {
        match self {
            Self::To(node) => Some(node),
            Self::No | Self::Null => None,
        }
    }
}

/// Whether `test` holds for every two of `elements`.
fn every_pair<T: Copy>(elements: &[T], test: impl Fn(T, T) -> bool) -> bool {
    elements
        .iter()
        .enumerate()
        .all(|(i, &a)| elements[i + 1..].iter().all(|&b| test(a, b)))
}

/// The decimal `toDecimal` and a cast to `DECIMAL` make of `value`: an
/// integer or a decimal exactly, a float by its shortest text, a string that
/// spells a decimal as it is written and one that spells another number
/// (`'1e3'`) as that float. `None` for a NaN or infinite float, any other
/// string or value, and a number past 38 digits.
fn to_decimal(value: &Value) -> Option<Decimal> {
    match value {
        Value::Decimal(d) => Some(*d),
        Value::Int64(i) => Some(Decimal::from_i64(*i)),
        Value::Float64(f) => Decimal::from_f64(*f).ok(),
        Value::String(s) => Decimal::parse(s).ok().or_else(|| {
            s.parse::<f64>()
                .ok()
                .and_then(|f| Decimal::from_f64(f).ok())
        }),
        _ => None,
    }
}

/// The edges of a path's edge list in `column`, as a variable-length expand
/// writes it.
fn edge_id_list(column: &ValueVector, row: usize) -> Option<Vec<EdgeId>> {
    let Value::List(items) = column.get_value(row)? else {
        return None;
    };
    items
        .iter()
        .map(|item| match item {
            Value::EdgeRef(id) => Some(*id),
            _ => None,
        })
        .collect()
}

/// What item `position` of a list of type `list` holds (see
/// `ExpressionPredicate::shape`), for the variable a comprehension, list
/// predicate or `reduce` binds to it: `edges(p)`, `relationships(p)` and
/// `nodes(p)` hold entity ids, and an item bound as an edge or a node is
/// read like an edge or node variable of the row.
fn item_shape(list: &LogicalType, position: usize) -> LogicalType {
    i64::try_from(position).map_or(LogicalType::Any, |position| item_type_at(list, position))
}

/// The row a list comprehension, list predicate or `reduce` is evaluated for,
/// with a column of its own for each variable it binds, read by the normal
/// evaluator: every expression that works in RETURN works on the items, an
/// edge or node item sits in an edge or node column (so `type(e)`, `id(n)`
/// and `labels(n)` work on it), and an inner expression that binds a name
/// again gets its own column, which shadows the outer one.
struct ItemScope {
    evaluator: ExpressionPredicate,
    chunk: DataChunk,
    /// The column of the first bound variable; the others follow it.
    first: usize,
}

impl ItemScope {
    fn new(
        outer: &ExpressionPredicate,
        variables: &[&String],
        chunk: &DataChunk,
        row: usize,
    ) -> Self {
        let mut columns: Vec<ValueVector> = chunk
            .columns()
            .iter()
            .map(|column| {
                let mut copy = ValueVector::with_capacity(column.logical_type(), 1);
                column.copy_row_to(row, &mut copy);
                copy
            })
            .collect();
        let first = columns.len();
        let mut variable_columns = outer.variable_columns.clone();
        for (offset, variable) in variables.iter().enumerate() {
            variable_columns.insert((*variable).clone(), first + offset);
            let mut column = ValueVector::with_capacity(LogicalType::Any, 1);
            column.push_value(Value::Null);
            columns.push(column);
        }
        Self {
            evaluator: ExpressionPredicate {
                expression: FilterExpression::Literal(Value::Null),
                variable_columns,
                store: Arc::clone(&outer.store),
                view: outer.view,
                session_context: outer.session_context.clone(),
                patterns: Arc::clone(&outer.patterns),
                errors: Arc::clone(&outer.errors),
                batch_plan: smallvec::SmallVec::new(),
                batch_scratch: parking_lot::Mutex::new(BatchScratch::default()),
            },
            chunk: DataChunk::new(columns),
            first,
        }
    }

    /// Binds the `index`-th variable given to [`new`](Self::new) to `value`,
    /// which holds what `shape` says (a node, an edge, a map with nodes in
    /// it, ...; `Any` for a plain value).
    fn bind(&mut self, index: usize, value: &Value, shape: &LogicalType) {
        let id = match value {
            Value::Map(map) => map.get(&PropertyKey::new("_id")),
            value => Some(value),
        };
        let (kind, value) = match (value, shape, id) {
            // A reference says itself what it is.
            (Value::NodeRef(_), ..) => (LogicalType::Node, value),
            (Value::EdgeRef(_), ..) => (LogicalType::Edge, value),
            (_, LogicalType::Node | LogicalType::Edge, Some(id @ Value::Int64(0..))) => {
                (shape.clone(), id)
            }
            // A value with nodes or edges inside keeps its type, so a key or
            // item read from it is one (`[x IN xs | x.msg.name]`).
            _ if holds_entities(shape) && !shape.is_graph_element() => (shape.clone(), value),
            _ => (LogicalType::Any, value),
        };
        let mut column = ValueVector::with_capacity(kind, 1);
        column.push_value(value.clone());
        if let Some(slot) = self.chunk.column_mut(self.first + index) {
            *slot = column;
        }
    }

    fn eval(&self, expr: &FilterExpression) -> Option<Value> {
        self.evaluator.eval_expr(expr, &self.chunk, 0)
    }
}

impl ExpressionPredicate {
    /// Pre-reads each `(col_idx, key)` of `props` not yet in `cache` for the
    /// active rows (`None` means every row `0..chunk.total_row_count()`),
    /// reusing buffers from `scratch`.
    fn prefetch_properties(
        &self,
        chunk: &DataChunk,
        props: &[(usize, PropertyKey)],
        active_rows: Option<&[usize]>,
        scratch: &mut BatchScratch,
        cache: &mut BatchPropertyCache,
    ) -> Result<(), OperatorError> {
        let total = chunk.total_row_count();
        for (col_idx, key) in props {
            if cache.contains(*col_idx, key) {
                continue;
            }
            let Some(col) = chunk.column(*col_idx) else {
                continue;
            };
            if let Some(slice) = col.as_node_id_slice() {
                if active_rows.is_none() && !col.has_validity() && slice.len() >= total {
                    let mut values = scratch.take_values();
                    if let Err(err) = self.store.node_property_batch_into(
                        &slice[..total],
                        key,
                        self.view,
                        &mut values,
                    ) {
                        values.clear();
                        scratch.free_values.push(values);
                        return Err(OperatorError::from(err));
                    }
                    cache
                        .columns
                        .push((*col_idx, key.clone(), CachedColumn::Dense(values)));
                } else {
                    let mut rows = scratch.take_rows();
                    scratch.node_ids.clear();
                    match active_rows {
                        Some(active) => {
                            rows.reserve(active.len());
                            let mut sorted_unique = true;
                            let mut prev: Option<usize> = None;
                            for &row in active {
                                if prev.is_some_and(|p| row <= p) {
                                    sorted_unique = false;
                                }
                                prev = Some(row);
                                rows.push(row);
                            }
                            if !sorted_unique {
                                rows.sort_unstable();
                                rows.dedup();
                            }
                            scratch.node_ids.reserve(rows.len());
                            let mut write = 0;
                            for read in 0..rows.len() {
                                let row = rows[read];
                                if !col.is_null(row)
                                    && let Some(&id) = slice.get(row)
                                {
                                    rows[write] = row;
                                    write += 1;
                                    scratch.node_ids.push(id);
                                }
                            }
                            rows.truncate(write);
                        }
                        None => {
                            rows.reserve(total);
                            scratch.node_ids.reserve(total);
                            for (row, &id) in slice.iter().enumerate().take(total) {
                                if !col.is_null(row) {
                                    rows.push(row);
                                    scratch.node_ids.push(id);
                                }
                            }
                        }
                    }
                    let mut values = scratch.take_values();
                    if !scratch.node_ids.is_empty()
                        && let Err(err) = self.store.node_property_batch_into(
                            &scratch.node_ids,
                            key,
                            self.view,
                            &mut values,
                        )
                    {
                        rows.clear();
                        values.clear();
                        scratch.free_rows.push(rows);
                        scratch.free_values.push(values);
                        return Err(OperatorError::from(err));
                    }
                    cache.columns.push((
                        *col_idx,
                        key.clone(),
                        CachedColumn::Sparse { rows, values },
                    ));
                }
            } else if let Some(slice) = col.as_edge_id_slice() {
                if active_rows.is_none() && !col.has_validity() && slice.len() >= total {
                    let mut values = scratch.take_values();
                    if let Err(err) = self.store.edge_property_batch_into(
                        &slice[..total],
                        key,
                        self.view,
                        &mut values,
                    ) {
                        values.clear();
                        scratch.free_values.push(values);
                        return Err(OperatorError::from(err));
                    }
                    cache
                        .columns
                        .push((*col_idx, key.clone(), CachedColumn::Dense(values)));
                } else {
                    let mut rows = scratch.take_rows();
                    scratch.edge_ids.clear();
                    match active_rows {
                        Some(active) => {
                            rows.reserve(active.len());
                            let mut sorted_unique = true;
                            let mut prev: Option<usize> = None;
                            for &row in active {
                                if prev.is_some_and(|p| row <= p) {
                                    sorted_unique = false;
                                }
                                prev = Some(row);
                                rows.push(row);
                            }
                            if !sorted_unique {
                                rows.sort_unstable();
                                rows.dedup();
                            }
                            scratch.edge_ids.reserve(rows.len());
                            let mut write = 0;
                            for read in 0..rows.len() {
                                let row = rows[read];
                                if !col.is_null(row)
                                    && let Some(&id) = slice.get(row)
                                {
                                    rows[write] = row;
                                    write += 1;
                                    scratch.edge_ids.push(id);
                                }
                            }
                            rows.truncate(write);
                        }
                        None => {
                            rows.reserve(total);
                            scratch.edge_ids.reserve(total);
                            for (row, &id) in slice.iter().enumerate().take(total) {
                                if !col.is_null(row) {
                                    rows.push(row);
                                    scratch.edge_ids.push(id);
                                }
                            }
                        }
                    }
                    let mut values = scratch.take_values();
                    if !scratch.edge_ids.is_empty()
                        && let Err(err) = self.store.edge_property_batch_into(
                            &scratch.edge_ids,
                            key,
                            self.view,
                            &mut values,
                        )
                    {
                        rows.clear();
                        values.clear();
                        scratch.free_rows.push(rows);
                        scratch.free_values.push(values);
                        return Err(OperatorError::from(err));
                    }
                    cache.columns.push((
                        *col_idx,
                        key.clone(),
                        CachedColumn::Sparse { rows, values },
                    ));
                }
            }
        }
        Ok(())
    }
}

impl Predicate for ExpressionPredicate {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        let passes = matches!(self.eval(chunk, row), Some(Value::Bool(true)));
        self.errors.take().map_or(Ok(passes), Err)
    }

    fn evaluate_batch(&self, chunk: &DataChunk) -> Result<SelectionVector, OperatorError> {
        let row_count = chunk.row_count();
        if row_count == 0 {
            return Ok(SelectionVector::new_empty());
        }
        // Single-row chunks and predicates with no unconditional entity
        // property reads avoid any batch setup overhead.
        if row_count == 1 || self.batch_plan.is_empty() {
            return if let Some(existing) = chunk.selection() {
                let mut sel = SelectionVector::new_empty();
                for pos in 0..existing.len() {
                    if let Some(row) = existing.get(pos)
                        && self.evaluate(chunk, row)?
                    {
                        sel.push(row);
                    }
                }
                Ok(sel)
            } else {
                SelectionVector::try_from_predicate(chunk.total_row_count(), |row| {
                    self.evaluate(chunk, row)
                })
            };
        }

        let mut scratch = self.batch_scratch.lock();
        let mut conjuncts = smallvec::SmallVec::new();
        flatten_and_conjuncts(&self.expression, &mut conjuncts);
        let mut cache = BatchPropertyCache::new(chunk);

        // Fast path: single conjunct (no top-level AND).
        if conjuncts.len() == 1 {
            let has_selection = if let Some(existing) = chunk.selection() {
                scratch.selected_rows.clear();
                scratch.selected_rows.reserve(existing.len());
                for pos in 0..existing.len() {
                    if let Some(row) = existing.get(pos) {
                        scratch.selected_rows.push(row);
                    }
                }
                true
            } else {
                false
            };
            let active_slice = if has_selection {
                Some(std::mem::take(&mut scratch.selected_rows))
            } else {
                None
            };
            let prefetch_result = self.prefetch_properties(
                chunk,
                &self.batch_plan[0],
                active_slice.as_deref(),
                &mut scratch,
                &mut cache,
            );
            if let Err(err) = prefetch_result {
                if let Some(rows) = active_slice {
                    scratch.selected_rows = rows;
                }
                scratch.recycle(cache);
                return Err(err);
            }
            let guard = BatchCacheGuard::enter(cache);
            let mut sel = SelectionVector::new_empty();
            let mut eval_err = None;
            match &active_slice {
                Some(rows) => {
                    for &row in rows {
                        let passes = matches!(
                            self.eval_expr(conjuncts[0], chunk, row),
                            Some(Value::Bool(true))
                        );
                        if let Some(err) = self.errors.take() {
                            eval_err = Some(err);
                            break;
                        }
                        if passes {
                            sel.push(row);
                        }
                    }
                }
                None => {
                    for row in 0..chunk.total_row_count() {
                        let passes = matches!(
                            self.eval_expr(conjuncts[0], chunk, row),
                            Some(Value::Bool(true))
                        );
                        if let Some(err) = self.errors.take() {
                            eval_err = Some(err);
                            break;
                        }
                        if passes {
                            sel.push(row);
                        }
                    }
                }
            }
            if let Some(rows) = active_slice {
                scratch.selected_rows = rows;
            }
            scratch.recycle(guard.into_cache());
            return eval_err.map_or(Ok(sel), Err);
        }

        // Multi-conjunct top-level AND: evaluate left-to-right, dropping rows
        // that evaluate to `false` (short-circuit) before prefetching later
        // conjuncts' properties, while keeping rows that evaluated to NULL with
        // `can_pass = false` so any error in a later conjunct still surfaces.
        let mut active_buf = std::mem::take(&mut scratch.active);
        let mut next_buf = std::mem::take(&mut scratch.next_active);
        let mut row_buf = std::mem::take(&mut scratch.row_scratch);
        active_buf.clear();
        let mut use_active = false;
        if let Some(existing) = chunk.selection() {
            active_buf.reserve(existing.len());
            for pos in 0..existing.len() {
                if let Some(row) = existing.get(pos) {
                    active_buf.push((row, true));
                }
            }
            use_active = true;
        }

        let last = conjuncts.len() - 1;
        let mut result: Result<SelectionVector, OperatorError> = Ok(SelectionVector::new_empty());
        for (idx, conjunct) in conjuncts.iter().enumerate() {
            let active_slice = if use_active {
                row_buf.clear();
                row_buf.reserve(active_buf.len());
                row_buf.extend(active_buf.iter().map(|&(r, _)| r));
                Some(row_buf.as_slice())
            } else {
                None
            };
            if let Err(err) = self.prefetch_properties(
                chunk,
                &self.batch_plan[idx],
                active_slice,
                &mut scratch,
                &mut cache,
            ) {
                result = Err(err);
                break;
            }
            let guard = BatchCacheGuard::enter(cache);
            if idx == last {
                let mut sel = SelectionVector::new_empty();
                let mut eval_err = None;
                if use_active {
                    for &(row, can_pass) in &active_buf {
                        let val = self.eval_expr(conjunct, chunk, row);
                        if let Some(err) = self.errors.take() {
                            eval_err = Some(err);
                            break;
                        }
                        if can_pass && matches!(val, Some(Value::Bool(true))) {
                            sel.push(row);
                        }
                    }
                } else {
                    for row in 0..chunk.total_row_count() {
                        let val = self.eval_expr(conjunct, chunk, row);
                        if let Some(err) = self.errors.take() {
                            eval_err = Some(err);
                            break;
                        }
                        if matches!(val, Some(Value::Bool(true))) {
                            sel.push(row);
                        }
                    }
                }
                cache = guard.into_cache();
                result = eval_err.map_or(Ok(sel), Err);
                break;
            }

            next_buf.clear();
            let mut eval_err = None;
            if use_active {
                for &(row, can_pass) in &active_buf {
                    let val = self.eval_expr(conjunct, chunk, row);
                    if let Some(err) = self.errors.take() {
                        eval_err = Some(err);
                        break;
                    }
                    match val.and_then(|v| v.as_bool()) {
                        Some(false) => {}
                        Some(true) => next_buf.push((row, can_pass)),
                        None => next_buf.push((row, false)),
                    }
                }
            } else {
                for row in 0..chunk.total_row_count() {
                    let val = self.eval_expr(conjunct, chunk, row);
                    if let Some(err) = self.errors.take() {
                        eval_err = Some(err);
                        break;
                    }
                    match val.and_then(|v| v.as_bool()) {
                        Some(false) => {}
                        Some(true) => next_buf.push((row, true)),
                        None => next_buf.push((row, false)),
                    }
                }
            }
            cache = guard.into_cache();
            if let Some(err) = eval_err {
                result = Err(err);
                break;
            }
            if next_buf.is_empty() {
                result = Ok(SelectionVector::new_empty());
                break;
            }
            std::mem::swap(&mut active_buf, &mut next_buf);
            use_active = true;
        }

        scratch.active = active_buf;
        scratch.next_active = next_buf;
        scratch.row_scratch = row_buf;
        scratch.recycle(cache);
        result
    }
}

/// A filter operator that applies a predicate to filter rows.
pub struct FilterOperator {
    /// Child operator to read from.
    child: Box<dyn Operator>,
    /// Predicate to apply.
    predicate: Box<dyn Predicate>,
}

impl FilterOperator {
    /// Creates a new filter operator.
    pub fn new(child: Box<dyn Operator>, predicate: Box<dyn Predicate>) -> Self {
        Self { child, predicate }
    }

    /// Decomposes this operator into its child and predicate for push-based conversion.
    pub fn into_parts(self) -> (Box<dyn Operator>, Box<dyn Predicate>) {
        (self.child, self.predicate)
    }
}

impl Operator for FilterOperator {
    fn next(&mut self) -> OperatorResult {
        loop {
            crate::execution::deadline::check()?;
            // Get next chunk from child
            let Some(mut chunk) = self.child.next()? else {
                return Ok(None);
            };

            // Zone map check: skip entire chunk if no rows can match
            if let Some(hints) = chunk.zone_hints()
                && !self.predicate.might_match_chunk(hints)
            {
                continue; // Skip entire chunk - zone map proves no matches
            }

            // Apply predicate to create selection vector, respecting any
            // existing selection from child operators (stacked filters).
            let selection = self.predicate.evaluate_batch(&chunk)?;

            // If nothing passes, skip to next chunk
            if selection.is_empty() {
                continue;
            }

            chunk.set_selection(selection);
            return Ok(Some(chunk));
        }
    }

    fn reset(&mut self) {
        self.child.reset();
    }

    fn name(&self) -> &'static str {
        "Filter"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Escapes a character for use in a regex pattern.
#[cfg(any(feature = "regex", feature = "regex-lite"))]
fn regex_escape_char(ch: char, out: &mut String) {
    if ".+*?^${}()|[]\\".contains(ch) {
        out.push('\\');
    }
    out.push(ch);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RowGroupStore;
    use crate::execution::chunk::DataChunkBuilder;
    use grafeo_common::types::LogicalType;

    struct MockScanOperator {
        chunks: Vec<DataChunk>,
        position: usize,
    }

    impl Operator for MockScanOperator {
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
            "MockScan"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    #[test]
    fn test_filter_comparison() {
        // Create a chunk with values [10, 20, 30, 40, 50]
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for i in 1..=5 {
            builder.column_mut(0).unwrap().push_int64(i * 10);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Filter for values > 25
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(25));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        let result = filter.next().unwrap().unwrap();
        // Should have 30, 40, 50 (3 values)
        assert_eq!(result.row_count(), 3);
    }

    #[cfg(any(feature = "regex", feature = "regex-lite"))]
    #[test]
    fn test_regex_operator() {
        use crate::graph::rowgroup::RowGroupStore;

        // Create a store and expression predicate to test regex
        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let variable_columns = HashMap::new();

        // Create predicate to test "Smith" =~ ".*Smith$" (should match)
        let predicate = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String(
                    "John Smith".into(),
                ))),
                op: BinaryFilterOp::Regex,
                right: Box::new(FilterExpression::Literal(Value::String(".*Smith$".into()))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );

        // Create a minimal chunk for evaluation
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Should match
        assert!(predicate.evaluate(&chunk, 0).unwrap());

        // Test non-matching pattern
        let predicate_no_match = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String("John Doe".into()))),
                op: BinaryFilterOp::Regex,
                right: Box::new(FilterExpression::Literal(Value::String(".*Smith$".into()))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );

        // Should not match
        assert!(!predicate_no_match.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_pow_operator() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let variable_columns = HashMap::new();

        // Create a minimal chunk for evaluation
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Create predicate to test 2^3 = 8.0
        let predicate = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(2))),
                    op: BinaryFilterOp::Pow,
                    right: Box::new(FilterExpression::Literal(Value::Int64(3))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Float64(8.0))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );

        // 2^3 should equal 8.0
        assert!(predicate.evaluate(&chunk, 0).unwrap());

        // Test with floats: 2.5^2.0 = 6.25
        let predicate_float = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Float64(2.5))),
                    op: BinaryFilterOp::Pow,
                    right: Box::new(FilterExpression::Literal(Value::Float64(2.0))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Float64(6.25))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );

        assert!(predicate_float.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_map_expression() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let variable_columns = HashMap::new();

        // Create a minimal chunk for evaluation
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Create map {name: 'Alix', age: 30}
        let predicate = ExpressionPredicate::new(
            FilterExpression::Map(vec![
                (
                    "name".to_string(),
                    FilterExpression::Literal(Value::String("Alix".into())),
                ),
                (
                    "age".to_string(),
                    FilterExpression::Literal(Value::Int64(30)),
                ),
            ]),
            variable_columns,
            store,
            ReadView::latest(),
        );

        // Evaluate the map expression
        let result = predicate.eval(&chunk, 0);
        assert!(result.is_some());

        if let Some(Value::Map(m)) = result {
            assert_eq!(
                m.get(&PropertyKey::new("name")),
                Some(&Value::String("Alix".into()))
            );
            assert_eq!(m.get(&PropertyKey::new("age")), Some(&Value::Int64(30)));
        } else {
            panic!("Expected Map value");
        }
    }

    #[test]
    fn test_index_access_list() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let variable_columns = HashMap::new();

        // Create a minimal chunk for evaluation
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test [1, 2, 3][1] = 2
        let predicate = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::IndexAccess {
                    base: Box::new(FilterExpression::List(vec![
                        FilterExpression::Literal(Value::Int64(1)),
                        FilterExpression::Literal(Value::Int64(2)),
                        FilterExpression::Literal(Value::Int64(3)),
                    ])),
                    index: Box::new(FilterExpression::Literal(Value::Int64(1))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(2))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );

        assert!(predicate.evaluate(&chunk, 0).unwrap());

        // Test negative indexing: [1, 2, 3][-1] = 3
        let predicate_neg = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::IndexAccess {
                    base: Box::new(FilterExpression::List(vec![
                        FilterExpression::Literal(Value::Int64(1)),
                        FilterExpression::Literal(Value::Int64(2)),
                        FilterExpression::Literal(Value::Int64(3)),
                    ])),
                    index: Box::new(FilterExpression::Literal(Value::Int64(-1))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(3))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );

        assert!(predicate_neg.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_slice_access() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let variable_columns = HashMap::new();

        // Create a minimal chunk for evaluation
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test [1, 2, 3, 4, 5][1..3] should return [2, 3]
        let predicate = ExpressionPredicate::new(
            FilterExpression::SliceAccess {
                base: Box::new(FilterExpression::List(vec![
                    FilterExpression::Literal(Value::Int64(1)),
                    FilterExpression::Literal(Value::Int64(2)),
                    FilterExpression::Literal(Value::Int64(3)),
                    FilterExpression::Literal(Value::Int64(4)),
                    FilterExpression::Literal(Value::Int64(5)),
                ])),
                start: Some(Box::new(FilterExpression::Literal(Value::Int64(1)))),
                end: Some(Box::new(FilterExpression::Literal(Value::Int64(3)))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );

        let result = predicate.eval(&chunk, 0);
        assert!(result.is_some());

        if let Some(Value::List(items)) = result {
            assert_eq!(items.len(), 2);
            assert_eq!(items[0], Value::Int64(2));
            assert_eq!(items[1], Value::Int64(3));
        } else {
            panic!("Expected List value");
        }
    }

    #[test]
    fn test_might_match_chunk_no_hints() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Eq, Value::Int64(50));
        let hints = ChunkZoneHints::default();

        // With no zone map for the column, should return true (conservative)
        assert!(predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_equality_match() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Eq, Value::Int64(50));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(100), 0, 10),
        );

        // 50 is within [10, 100], should return true
        assert!(predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_equality_no_match() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Eq, Value::Int64(200));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(100), 0, 10),
        );

        // 200 is outside [10, 100], should return false
        assert!(!predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_greater_than_match() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(50));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(100), 0, 10),
        );

        // max=100 > 50, so some values might be > 50
        assert!(predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_greater_than_no_match() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(200));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(100), 0, 10),
        );

        // max=100 < 200, so no values can be > 200
        assert!(!predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_less_than_match() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Lt, Value::Int64(50));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(100), 0, 10),
        );

        // min=10 < 50, so some values might be < 50
        assert!(predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_less_than_no_match() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Lt, Value::Int64(5));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(100), 0, 10),
        );

        // min=10 > 5, so no values can be < 5
        assert!(!predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_might_match_chunk_not_equal_always_conservative() {
        let predicate = ComparisonPredicate::new(0, CompareOp::Ne, Value::Int64(50));

        let mut hints = ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(50), Value::Int64(50), 0, 10),
        );

        // Even if min=max=50, Ne is conservative and returns true
        assert!(predicate.might_match_chunk(&hints));
    }

    #[test]
    fn test_comparison_string() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::String]);
        builder.column_mut(0).unwrap().push_string("banana");
        builder.advance_row();
        let chunk = builder.finish();

        // Test string equality
        let pred_eq = ComparisonPredicate::new(0, CompareOp::Eq, Value::String("banana".into()));
        assert!(pred_eq.evaluate(&chunk, 0).unwrap());

        let pred_ne = ComparisonPredicate::new(0, CompareOp::Ne, Value::String("apple".into()));
        assert!(pred_ne.evaluate(&chunk, 0).unwrap());

        // Test string ordering
        let pred_lt = ComparisonPredicate::new(0, CompareOp::Lt, Value::String("cherry".into()));
        assert!(pred_lt.evaluate(&chunk, 0).unwrap()); // "banana" < "cherry"

        let pred_gt = ComparisonPredicate::new(0, CompareOp::Gt, Value::String("apple".into()));
        assert!(pred_gt.evaluate(&chunk, 0).unwrap()); // "banana" > "apple"
    }

    #[test]
    fn test_comparison_float64() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Float64]);
        builder
            .column_mut(0)
            .unwrap()
            .push_float64(std::f64::consts::PI);
        builder.advance_row();
        let chunk = builder.finish();

        // Test float equality (within epsilon)
        let pred_eq =
            ComparisonPredicate::new(0, CompareOp::Eq, Value::Float64(std::f64::consts::PI));
        assert!(pred_eq.evaluate(&chunk, 0).unwrap());

        let pred_ne = ComparisonPredicate::new(0, CompareOp::Ne, Value::Float64(2.71));
        assert!(pred_ne.evaluate(&chunk, 0).unwrap());

        let pred_lt = ComparisonPredicate::new(0, CompareOp::Lt, Value::Float64(4.0));
        assert!(pred_lt.evaluate(&chunk, 0).unwrap());

        let pred_ge =
            ComparisonPredicate::new(0, CompareOp::Ge, Value::Float64(std::f64::consts::PI));
        assert!(pred_ge.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_comparison_bool() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Bool]);
        builder.column_mut(0).unwrap().push_bool(true);
        builder.advance_row();
        let chunk = builder.finish();

        let pred_eq = ComparisonPredicate::new(0, CompareOp::Eq, Value::Bool(true));
        assert!(pred_eq.evaluate(&chunk, 0).unwrap());

        let pred_ne = ComparisonPredicate::new(0, CompareOp::Ne, Value::Bool(false));
        assert!(pred_ne.evaluate(&chunk, 0).unwrap());

        // Ordering on booleans returns false
        let pred_lt = ComparisonPredicate::new(0, CompareOp::Lt, Value::Bool(false));
        assert!(!pred_lt.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_unary_operators() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test NOT
        let pred_not = ExpressionPredicate::new(
            FilterExpression::Unary {
                op: UnaryFilterOp::Not,
                operand: Box::new(FilterExpression::Literal(Value::Bool(false))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_not.evaluate(&chunk, 0).unwrap());

        // Test IS NULL
        let pred_is_null = ExpressionPredicate::new(
            FilterExpression::Unary {
                op: UnaryFilterOp::IsNull,
                operand: Box::new(FilterExpression::Literal(Value::Null)),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_is_null.evaluate(&chunk, 0).unwrap());

        // Test IS NOT NULL
        let pred_is_not_null = ExpressionPredicate::new(
            FilterExpression::Unary {
                op: UnaryFilterOp::IsNotNull,
                operand: Box::new(FilterExpression::Literal(Value::Int64(42))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_is_not_null.evaluate(&chunk, 0).unwrap());

        // Test negation
        let pred_neg = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Unary {
                    op: UnaryFilterOp::Neg,
                    operand: Box::new(FilterExpression::Literal(Value::Int64(5))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(-5))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_neg.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_arithmetic_operators() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test Add: 2 + 3 = 5
        let pred_add = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(2))),
                    op: BinaryFilterOp::Add,
                    right: Box::new(FilterExpression::Literal(Value::Int64(3))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(5))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_add.evaluate(&chunk, 0).unwrap());

        // Test Sub: 10 - 4 = 6
        let pred_sub = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(10))),
                    op: BinaryFilterOp::Sub,
                    right: Box::new(FilterExpression::Literal(Value::Int64(4))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(6))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_sub.evaluate(&chunk, 0).unwrap());

        // Test Mul: 3 * 4 = 12
        let pred_mul = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(3))),
                    op: BinaryFilterOp::Mul,
                    right: Box::new(FilterExpression::Literal(Value::Int64(4))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(12))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_mul.evaluate(&chunk, 0).unwrap());

        // Test Div: 20 / 4 = 5
        let pred_div = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(20))),
                    op: BinaryFilterOp::Div,
                    right: Box::new(FilterExpression::Literal(Value::Int64(4))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(5))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_div.evaluate(&chunk, 0).unwrap());

        // Test Mod: 17 % 5 = 2
        let pred_mod = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(17))),
                    op: BinaryFilterOp::Mod,
                    right: Box::new(FilterExpression::Literal(Value::Int64(5))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(2))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_mod.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_string_operators() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test STARTS WITH
        let pred_starts = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String(
                    "hello world".into(),
                ))),
                op: BinaryFilterOp::StartsWith,
                right: Box::new(FilterExpression::Literal(Value::String("hello".into()))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_starts.evaluate(&chunk, 0).unwrap());

        // Test ENDS WITH
        let pred_ends = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String(
                    "hello world".into(),
                ))),
                op: BinaryFilterOp::EndsWith,
                right: Box::new(FilterExpression::Literal(Value::String("world".into()))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_ends.evaluate(&chunk, 0).unwrap());

        // Test CONTAINS
        let pred_contains = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String(
                    "hello world".into(),
                ))),
                op: BinaryFilterOp::Contains,
                right: Box::new(FilterExpression::Literal(Value::String("lo wo".into()))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_contains.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_in_operator() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test 3 IN [1, 2, 3, 4, 5]
        let pred_in = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::Int64(3))),
                op: BinaryFilterOp::In,
                right: Box::new(FilterExpression::List(vec![
                    FilterExpression::Literal(Value::Int64(1)),
                    FilterExpression::Literal(Value::Int64(2)),
                    FilterExpression::Literal(Value::Int64(3)),
                    FilterExpression::Literal(Value::Int64(4)),
                    FilterExpression::Literal(Value::Int64(5)),
                ])),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_in.evaluate(&chunk, 0).unwrap());

        // Test 10 NOT IN [1, 2, 3]
        let pred_not_in = ExpressionPredicate::new(
            FilterExpression::Unary {
                op: UnaryFilterOp::Not,
                operand: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(10))),
                    op: BinaryFilterOp::In,
                    right: Box::new(FilterExpression::List(vec![
                        FilterExpression::Literal(Value::Int64(1)),
                        FilterExpression::Literal(Value::Int64(2)),
                        FilterExpression::Literal(Value::Int64(3)),
                    ])),
                }),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_not_in.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_logical_operators() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test AND: true AND true = true
        let pred_and = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::Bool(true))),
                op: BinaryFilterOp::And,
                right: Box::new(FilterExpression::Literal(Value::Bool(true))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_and.evaluate(&chunk, 0).unwrap());

        // Test OR: false OR true = true
        let pred_or = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::Bool(false))),
                op: BinaryFilterOp::Or,
                right: Box::new(FilterExpression::Literal(Value::Bool(true))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_or.evaluate(&chunk, 0).unwrap());

        // Test XOR: true XOR false = true
        let pred_xor = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::Bool(true))),
                op: BinaryFilterOp::Xor,
                right: Box::new(FilterExpression::Literal(Value::Bool(false))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_xor.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_case_expression_simple() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test simple CASE: CASE 2 WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END = 'two'
        let pred_case = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Case {
                    operand: Some(Box::new(FilterExpression::Literal(Value::Int64(2)))),
                    when_clauses: vec![
                        (
                            FilterExpression::Literal(Value::Int64(1)),
                            FilterExpression::Literal(Value::String("one".into())),
                        ),
                        (
                            FilterExpression::Literal(Value::Int64(2)),
                            FilterExpression::Literal(Value::String("two".into())),
                        ),
                    ],
                    else_clause: Some(Box::new(FilterExpression::Literal(Value::String(
                        "other".into(),
                    )))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::String("two".into()))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_case.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_case_expression_searched() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test searched CASE: CASE WHEN 5 > 3 THEN 'yes' ELSE 'no' END = 'yes'
        let pred_case = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Case {
                    operand: None,
                    when_clauses: vec![(
                        FilterExpression::Binary {
                            left: Box::new(FilterExpression::Literal(Value::Int64(5))),
                            op: BinaryFilterOp::Gt,
                            right: Box::new(FilterExpression::Literal(Value::Int64(3))),
                        },
                        FilterExpression::Literal(Value::String("yes".into())),
                    )],
                    else_clause: Some(Box::new(FilterExpression::Literal(Value::String(
                        "no".into(),
                    )))),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::String("yes".into()))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_case.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_list_functions() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test head([1, 2, 3]) = 1
        let pred_head = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("head").unwrap(),
                    args: vec![FilterExpression::List(vec![
                        FilterExpression::Literal(Value::Int64(1)),
                        FilterExpression::Literal(Value::Int64(2)),
                        FilterExpression::Literal(Value::Int64(3)),
                    ])],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(1))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_head.evaluate(&chunk, 0).unwrap());

        // Test last([1, 2, 3]) = 3
        let pred_last = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("last").unwrap(),
                    args: vec![FilterExpression::List(vec![
                        FilterExpression::Literal(Value::Int64(1)),
                        FilterExpression::Literal(Value::Int64(2)),
                        FilterExpression::Literal(Value::Int64(3)),
                    ])],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(3))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_last.evaluate(&chunk, 0).unwrap());

        // Test size([1, 2, 3]) = 3
        let pred_size = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("size").unwrap(),
                    args: vec![FilterExpression::List(vec![
                        FilterExpression::Literal(Value::Int64(1)),
                        FilterExpression::Literal(Value::Int64(2)),
                        FilterExpression::Literal(Value::Int64(3)),
                    ])],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(3))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_size.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_type_conversion_functions() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test toInteger("42") = 42
        let pred_to_int = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("toInteger").unwrap(),
                    args: vec![FilterExpression::Literal(Value::String("42".into()))],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(42))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_to_int.evaluate(&chunk, 0).unwrap());

        // Test toFloat(42) = 42.0
        let pred_to_float = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("toFloat").unwrap(),
                    args: vec![FilterExpression::Literal(Value::Int64(42))],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Float64(42.0))),
            },
            variable_columns.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_to_float.evaluate(&chunk, 0).unwrap());

        // Test toBoolean("true") = true
        let pred_to_bool = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("toBoolean").unwrap(),
                    args: vec![FilterExpression::Literal(Value::String("true".into()))],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Bool(true))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_to_bool.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_coalesce_function() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test coalesce(null, null, 'default') = 'default'
        let pred_coalesce = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("coalesce").unwrap(),
                    args: vec![
                        FilterExpression::Literal(Value::Null),
                        FilterExpression::Literal(Value::Null),
                        FilterExpression::Literal(Value::String("default".into())),
                    ],
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::String("default".into()))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_coalesce.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_filter_empty_result() {
        // Create a chunk with values that won't match the predicate
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for i in 1..=5 {
            builder.column_mut(0).unwrap().push_int64(i);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Filter for values > 100 (none will match)
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(100));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        // Should return None since nothing matches
        let result = filter.next().unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn test_filter_operator_reset() {
        // Test that reset() calls child.reset()
        // Since MockScanOperator doesn't preserve chunks after reading,
        // we test that reset is called by checking position resets
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(50);
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        let predicate = ComparisonPredicate::new(0, CompareOp::Eq, Value::Int64(50));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        // First iteration
        let result = filter.next().unwrap();
        assert!(result.is_some());
        let result = filter.next().unwrap();
        assert!(result.is_none());

        // Note: MockScanOperator replaces chunks with empty ones when read,
        // so reset doesn't restore the data. This test verifies reset() is called.
        filter.reset();
        // After reset, position is 0 but chunk is empty
        let result = filter.next().unwrap();
        // Empty chunk produces no matches, returns None
        assert!(result.is_none());
    }

    #[test]
    fn test_mixed_type_comparison_int_float() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let variable_columns = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Test 5 == 5.0 (mixed int/float comparison)
        let pred_mixed = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::Int64(5))),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Float64(5.0))),
            },
            variable_columns,
            store,
            ReadView::latest(),
        );
        assert!(pred_mixed.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_zone_map_allows_matching_chunk() {
        // Test that a chunk with zone hints indicating potential matches is evaluated
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for i in 10..=20 {
            builder.column_mut(0).unwrap().push_int64(i);
            builder.advance_row();
        }
        let mut chunk = builder.finish();

        // Set zone hints: min=10, max=20
        let mut hints = crate::execution::chunk::ChunkZoneHints::default();
        hints.column_hints.insert(
            0,
            crate::index::ZoneMapEntry::with_min_max(Value::Int64(10), Value::Int64(20), 0, 11),
        );
        chunk.set_zone_hints(hints);

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Filter for values > 15 (some will match)
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(15));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        // Should return matching rows
        let result = filter.next().unwrap();
        assert!(result.is_some());
        let chunk = result.unwrap();

        // Should have rows 16, 17, 18, 19, 20 (5 rows)
        assert_eq!(chunk.row_count(), 5);
    }

    #[test]
    fn test_filter_with_all_rows_matching() {
        // All values in chunk match the predicate
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for i in 100..=110 {
            builder.column_mut(0).unwrap().push_int64(i);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Filter for values > 50 (all will match)
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(50));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        let result = filter.next().unwrap();
        assert!(result.is_some());
        let chunk = result.unwrap();

        // All 11 rows should be returned
        assert_eq!(chunk.row_count(), 11);
    }

    #[test]
    fn test_filter_with_sparse_data() {
        // Test filtering with sparse matching data
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        // Create values where only some match: 1, 10, 2, 20, 3, 30
        for &v in &[1i64, 10, 2, 20, 3, 30] {
            builder.column_mut(0).unwrap().push_int64(v);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Filter for values > 5 (only 10, 20, 30 should match)
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(5));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        let result = filter.next().unwrap();
        assert!(result.is_some());
        let chunk = result.unwrap();

        // Only 10, 20, 30 should match (3 rows)
        assert_eq!(chunk.row_count(), 3);
    }

    #[test]
    fn test_predicate_on_wrong_column_returns_empty() {
        // When the predicate references a column index that's out of bounds
        // or the column type is incompatible
        let mut builder = DataChunkBuilder::new(&[LogicalType::String]);
        builder.column_mut(0).unwrap().push_string("hello");
        builder.advance_row();
        let chunk = builder.finish();

        let mock_scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // Predicate on column 5 (doesn't exist)
        let predicate = ComparisonPredicate::new(5, CompareOp::Eq, Value::Int64(42));
        let mut filter = FilterOperator::new(Box::new(mock_scan), Box::new(predicate));

        // Should handle gracefully (either error or empty result)
        let result = filter.next();
        // The behavior depends on implementation - just verify no panic
        let _ = result;
    }

    #[test]
    fn test_expression_predicate_with_labels_function() {
        // Test the labels() function in predicates
        let store: Arc<crate::graph::rowgroup::RowGroupStore> =
            Arc::new(crate::graph::rowgroup::RowGroupStore::new());

        // Create a node with a label
        let node_id = store.create_node(&["Person", "Employee"]);

        // Build a chunk with the node
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(node_id);
        builder.advance_row();
        let chunk = builder.finish();

        // Map column 0 to variable "n"
        let mut variable_columns = HashMap::new();
        variable_columns.insert("n".to_string(), 0);

        // Test: 'Person' IN labels(n)
        let pred = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String("Person".into()))),
                op: BinaryFilterOp::In,
                right: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("labels").unwrap(),
                    args: vec![FilterExpression::Variable("n".to_string())],
                }),
            },
            variable_columns,
            store.clone() as Arc<dyn GraphStore>,
            ReadView::latest(),
        );

        assert!(pred.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_comparison_with_boundary_values() {
        // Test comparisons at exact boundary values
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(i64::MAX);
        builder.advance_row();
        builder.column_mut(0).unwrap().push_int64(i64::MIN);
        builder.advance_row();
        builder.column_mut(0).unwrap().push_int64(0);
        builder.advance_row();
        let chunk = builder.finish();

        // Test >= 0
        let pred_ge = ComparisonPredicate::new(0, CompareOp::Ge, Value::Int64(0));
        assert!(pred_ge.evaluate(&chunk, 0).unwrap()); // i64::MAX >= 0
        assert!(!pred_ge.evaluate(&chunk, 1).unwrap()); // i64::MIN >= 0 is false
        assert!(pred_ge.evaluate(&chunk, 2).unwrap()); // 0 >= 0

        // Test <= 0
        let pred_le = ComparisonPredicate::new(0, CompareOp::Le, Value::Int64(0));
        assert!(!pred_le.evaluate(&chunk, 0).unwrap()); // i64::MAX <= 0 is false
        assert!(pred_le.evaluate(&chunk, 1).unwrap()); // i64::MIN <= 0
        assert!(pred_le.evaluate(&chunk, 2).unwrap()); // 0 <= 0
    }

    // ── Cross-type equality (String ↔ numeric) ──────────────────────────

    /// A string equals no number, whatever it spells (GA04): `"42" = 42` is
    /// false and `"42" <> 99` true.
    #[test]
    fn test_cross_type_string_int_equality() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let vc = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // String "42" is not Int64(42)
        let pred = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String("42".into()))),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(42))),
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(!pred.evaluate(&chunk, 0).unwrap());

        // String "42" != Int64(99)
        let pred_ne = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String("42".into()))),
                op: BinaryFilterOp::Ne,
                right: Box::new(FilterExpression::Literal(Value::Int64(99))),
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(pred_ne.evaluate(&chunk, 0).unwrap());

        // Non-numeric string should NOT equal any integer
        let pred_bad = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String("hello".into()))),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Int64(42))),
            },
            vc,
            store,
            ReadView::latest(),
        );
        assert!(!pred_bad.evaluate(&chunk, 0).unwrap());
    }

    /// String ↔ Float64: "7.25" is not Float64(7.25), and "7.25" <> 2.5 (GA04).
    #[test]
    fn test_cross_type_string_float_equality() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let vc = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        let pred = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::String("7.25".into()))),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Float64(7.25))),
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert!(!pred.evaluate(&chunk, 0).unwrap());

        // "7.25" != 2.5
        let pred_ne = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Literal(Value::Float64(2.5))),
                op: BinaryFilterOp::Ne,
                right: Box::new(FilterExpression::Literal(Value::String("7.25".into()))),
            },
            vc,
            store,
            ReadView::latest(),
        );
        assert!(pred_ne.evaluate(&chunk, 0).unwrap());
    }

    // ── Cross-type ordering (String ↔ numeric) ──────────────────────────

    /// GA04 step b: under GQL's rule (the default session) a string and a number order by kind,
    /// a string before every number, whatever number the string spells; never by the number it
    /// spells, as before 0.6.2 (`'30' > 25` was true). Each case runs both ways round.
    #[test]
    fn test_cross_type_string_numeric_ordering() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
        let answer = |left: Value, op: BinaryFilterOp, right: Value| {
            ExpressionPredicate::new(
                FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(left)),
                    op,
                    right: Box::new(FilterExpression::Literal(right)),
                },
                HashMap::new(),
                Arc::clone(&store),
                ReadView::latest(),
            )
            .eval_at(&chunk, 0)
            .unwrap()
        };
        let text = |s: &str| Value::String(s.into());
        let cases = [
            // The string spells a larger number, a smaller one, and the same one.
            (text("30"), Value::Int64(25)),
            (text("20.5"), Value::Int64(10)),
            (text("2.5"), Value::Float64(2.5)),
            (text("99.9"), Value::Float64(100.0)),
            (text("-1"), Value::Int64(-5)),
            (text("abc"), Value::Int64(0)),
        ];
        for (string, number) in cases {
            for (op, string_first, number_first) in [
                (BinaryFilterOp::Lt, true, false),
                (BinaryFilterOp::Le, true, false),
                (BinaryFilterOp::Gt, false, true),
                (BinaryFilterOp::Ge, false, true),
            ] {
                assert_eq!(
                    answer(string.clone(), op, number.clone()),
                    Some(Value::Bool(string_first)),
                    "{string:?} {op:?} {number:?}"
                );
                assert_eq!(
                    answer(number.clone(), op, string.clone()),
                    Some(Value::Bool(number_first)),
                    "{number:?} {op:?} {string:?}"
                );
            }
        }
    }

    // ── Stacked filter (selection vector preservation) ───────────────────

    /// Regression test: when two FilterOperators are stacked (child filter →
    /// parent filter), the parent must respect the child's selection vector
    /// instead of re-evaluating all physical rows.
    #[test]
    fn test_stacked_filters_respect_selection_vector() {
        // Chunk: ages = [20, 35, 45, 25, 50]
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for age in [20, 35, 45, 25, 50] {
            builder.column_mut(0).unwrap().push_int64(age);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let scan = MockScanOperator {
            chunks: vec![chunk],
            position: 0,
        };

        // First filter: age > 25 → rows 1(35), 2(45), 4(50)
        let pred1 = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(25));
        let filter1 = FilterOperator::new(Box::new(scan), Box::new(pred1));

        // Second (stacked) filter: age < 50 → should intersect → rows 1(35), 2(45)
        let pred2 = ComparisonPredicate::new(0, CompareOp::Lt, Value::Int64(50));
        let mut filter2 = FilterOperator::new(Box::new(filter1), Box::new(pred2));

        let result = filter2.next().unwrap().unwrap();
        assert_eq!(
            result.row_count(),
            2,
            "stacked filter should yield 2 rows (35, 45)"
        );

        // Verify it's exhausted
        assert!(filter2.next().unwrap().is_none());
    }

    // === eval_binary_op: Arithmetic Tests ===

    /// Helper: creates an `ExpressionPredicate` wrapping a literal expression,
    /// evaluates it against an empty chunk, and returns the result `Value`.
    fn eval_literal_expr(expr: FilterExpression) -> Option<Value> {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let pred = ExpressionPredicate::new(expr, HashMap::new(), store, ReadView::latest());
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();
        pred.eval_at(&chunk, 0).unwrap()
    }

    fn binary(left: Value, op: BinaryFilterOp, right: Value) -> FilterExpression {
        FilterExpression::Binary {
            left: Box::new(FilterExpression::Literal(left)),
            op,
            right: Box::new(FilterExpression::Literal(right)),
        }
    }

    fn unary(op: UnaryFilterOp, operand: FilterExpression) -> FilterExpression {
        FilterExpression::Unary {
            op,
            operand: Box::new(operand),
        }
    }

    #[test]
    fn test_eval_binary_addition_int() {
        let result = eval_literal_expr(binary(
            Value::Int64(10),
            BinaryFilterOp::Add,
            Value::Int64(20),
        ));
        assert_eq!(result, Some(Value::Int64(30)));
    }

    #[test]
    fn test_eval_binary_subtraction_int() {
        let result = eval_literal_expr(binary(
            Value::Int64(50),
            BinaryFilterOp::Sub,
            Value::Int64(18),
        ));
        assert_eq!(result, Some(Value::Int64(32)));
    }

    #[test]
    fn test_eval_binary_multiplication_int() {
        let result = eval_literal_expr(binary(
            Value::Int64(7),
            BinaryFilterOp::Mul,
            Value::Int64(6),
        ));
        assert_eq!(result, Some(Value::Int64(42)));
    }

    #[test]
    fn test_eval_binary_division_int() {
        let result = eval_literal_expr(binary(
            Value::Int64(100),
            BinaryFilterOp::Div,
            Value::Int64(4),
        ));
        assert_eq!(result, Some(Value::Int64(25)));
    }

    #[test]
    fn test_eval_binary_modulo_int() {
        let result = eval_literal_expr(binary(
            Value::Int64(17),
            BinaryFilterOp::Mod,
            Value::Int64(5),
        ));
        assert_eq!(result, Some(Value::Int64(2)));
    }

    // === eval_binary_op: Comparisons ===

    #[test]
    fn test_eval_comparison_lt() {
        let result =
            eval_literal_expr(binary(Value::Int64(3), BinaryFilterOp::Lt, Value::Int64(5)));
        assert_eq!(result, Some(Value::Bool(true)));

        let result =
            eval_literal_expr(binary(Value::Int64(5), BinaryFilterOp::Lt, Value::Int64(3)));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_comparison_gt() {
        let result = eval_literal_expr(binary(
            Value::Int64(10),
            BinaryFilterOp::Gt,
            Value::Int64(5),
        ));
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_comparison_eq() {
        let result = eval_literal_expr(binary(
            Value::Int64(42),
            BinaryFilterOp::Eq,
            Value::Int64(42),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::Int64(42),
            BinaryFilterOp::Eq,
            Value::Int64(43),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_comparison_ne() {
        let result = eval_literal_expr(binary(
            Value::String("hello".into()),
            BinaryFilterOp::Ne,
            Value::String("world".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::String("same".into()),
            BinaryFilterOp::Ne,
            Value::String("same".into()),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_comparison_le_ge() {
        // <=
        let result =
            eval_literal_expr(binary(Value::Int64(5), BinaryFilterOp::Le, Value::Int64(5)));
        assert_eq!(result, Some(Value::Bool(true)));

        let result =
            eval_literal_expr(binary(Value::Int64(6), BinaryFilterOp::Le, Value::Int64(5)));
        assert_eq!(result, Some(Value::Bool(false)));

        // >=
        let result =
            eval_literal_expr(binary(Value::Int64(5), BinaryFilterOp::Ge, Value::Int64(5)));
        assert_eq!(result, Some(Value::Bool(true)));

        let result =
            eval_literal_expr(binary(Value::Int64(4), BinaryFilterOp::Ge, Value::Int64(5)));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    // === eval_binary_op: Logical Operators ===

    #[test]
    fn test_eval_logical_and() {
        let result = eval_literal_expr(binary(
            Value::Bool(true),
            BinaryFilterOp::And,
            Value::Bool(true),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::Bool(true),
            BinaryFilterOp::And,
            Value::Bool(false),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_logical_or() {
        let result = eval_literal_expr(binary(
            Value::Bool(false),
            BinaryFilterOp::Or,
            Value::Bool(true),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::Bool(false),
            BinaryFilterOp::Or,
            Value::Bool(false),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_logical_xor() {
        let result = eval_literal_expr(binary(
            Value::Bool(true),
            BinaryFilterOp::Xor,
            Value::Bool(false),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::Bool(true),
            BinaryFilterOp::Xor,
            Value::Bool(true),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    // === Type Coercion: Int + Float Arithmetic ===

    #[test]
    fn test_eval_type_coercion_int_plus_float() {
        let result = eval_literal_expr(binary(
            Value::Int64(10),
            BinaryFilterOp::Add,
            Value::Float64(2.5),
        ));
        assert_eq!(result, Some(Value::Float64(12.5)));
    }

    #[test]
    fn test_eval_type_coercion_float_minus_int() {
        let result = eval_literal_expr(binary(
            Value::Float64(10.0),
            BinaryFilterOp::Sub,
            Value::Int64(3),
        ));
        assert_eq!(result, Some(Value::Float64(7.0)));
    }

    #[test]
    fn test_eval_type_coercion_int_mul_float() {
        let result = eval_literal_expr(binary(
            Value::Int64(4),
            BinaryFilterOp::Mul,
            Value::Float64(2.5),
        ));
        assert_eq!(result, Some(Value::Float64(10.0)));
    }

    #[test]
    fn test_eval_type_coercion_int_eq_float() {
        // Int 42 should equal Float 42.0
        let result = eval_literal_expr(binary(
            Value::Int64(42),
            BinaryFilterOp::Eq,
            Value::Float64(42.0),
        ));
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_type_coercion_int_lt_float() {
        let result = eval_literal_expr(binary(
            Value::Int64(3),
            BinaryFilterOp::Lt,
            Value::Float64(3.5),
        ));
        assert_eq!(result, Some(Value::Bool(true)));
    }

    // === String Comparison ===

    #[test]
    fn test_eval_string_comparison() {
        let result = eval_literal_expr(binary(
            Value::String("apple".into()),
            BinaryFilterOp::Lt,
            Value::String("banana".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::String("zebra".into()),
            BinaryFilterOp::Gt,
            Value::String("apple".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_string_concatenation() {
        let result = eval_literal_expr(binary(
            Value::String("Hello".into()),
            BinaryFilterOp::Add,
            Value::String(" World".into()),
        ));
        assert_eq!(result, Some(Value::String("Hello World".into())));
    }

    // === IS NULL / IS NOT NULL ===

    #[test]
    fn test_eval_is_null() {
        let result = eval_literal_expr(unary(
            UnaryFilterOp::IsNull,
            FilterExpression::Literal(Value::Null),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(unary(
            UnaryFilterOp::IsNull,
            FilterExpression::Literal(Value::Int64(42)),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_is_not_null() {
        let result = eval_literal_expr(unary(
            UnaryFilterOp::IsNotNull,
            FilterExpression::Literal(Value::Int64(42)),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(unary(
            UnaryFilterOp::IsNotNull,
            FilterExpression::Literal(Value::Null),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_is_null_on_missing_variable() {
        // Accessing a non-existent variable should produce None,
        // which IS NULL treats as true
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let expr = FilterExpression::Unary {
            op: UnaryFilterOp::IsNull,
            operand: Box::new(FilterExpression::Variable("missing_var".to_string())),
        };
        let pred = ExpressionPredicate::new(expr, HashMap::new(), store, ReadView::latest());
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();
        let result = pred.eval_at(&chunk, 0).unwrap();
        assert_eq!(result, Some(Value::Bool(true)));
    }

    // === STARTS WITH / ENDS WITH / CONTAINS ===

    #[test]
    fn test_eval_starts_with() {
        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::StartsWith,
            Value::String("hello".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::StartsWith,
            Value::String("world".into()),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_ends_with() {
        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::EndsWith,
            Value::String("world".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::EndsWith,
            Value::String("hello".into()),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_contains() {
        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::Contains,
            Value::String("lo wo".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::Contains,
            Value::String("xyz".into()),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    // === List Operations: IN Operator ===

    #[test]
    fn test_eval_in_operator() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // 2 IN [1, 2, 3] should be true
        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Literal(Value::Int64(2))),
            op: BinaryFilterOp::In,
            right: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
            ])),
        };
        let pred =
            ExpressionPredicate::new(expr, HashMap::new(), Arc::clone(&store), ReadView::latest());
        let result = pred.eval_at(&chunk, 0).unwrap();
        assert_eq!(result, Some(Value::Bool(true)));

        // 5 IN [1, 2, 3] should be false
        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Literal(Value::Int64(5))),
            op: BinaryFilterOp::In,
            right: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
            ])),
        };
        let pred =
            ExpressionPredicate::new(expr, HashMap::new(), Arc::clone(&store), ReadView::latest());
        let result = pred.eval_at(&chunk, 0).unwrap();
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_eval_in_operator_strings() {
        use crate::graph::rowgroup::RowGroupStore;

        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // "banana" IN ["apple", "banana", "cherry"]
        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Literal(Value::String("banana".into()))),
            op: BinaryFilterOp::In,
            right: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::String("apple".into())),
                FilterExpression::Literal(Value::String("banana".into())),
                FilterExpression::Literal(Value::String("cherry".into())),
            ])),
        };
        let pred = ExpressionPredicate::new(expr, HashMap::new(), store, ReadView::latest());
        let result = pred.eval_at(&chunk, 0).unwrap();
        assert_eq!(result, Some(Value::Bool(true)));
    }

    // === List Index Access ===

    #[test]
    fn test_eval_list_index_access() {
        // [10, 20, 30][2] = 30
        let result = eval_literal_expr(FilterExpression::IndexAccess {
            base: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(10)),
                FilterExpression::Literal(Value::Int64(20)),
                FilterExpression::Literal(Value::Int64(30)),
            ])),
            index: Box::new(FilterExpression::Literal(Value::Int64(2))),
        });
        assert_eq!(result, Some(Value::Int64(30)));
    }

    #[test]
    fn test_eval_list_negative_index() {
        // [10, 20, 30][-2] = 20
        let result = eval_literal_expr(FilterExpression::IndexAccess {
            base: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(10)),
                FilterExpression::Literal(Value::Int64(20)),
                FilterExpression::Literal(Value::Int64(30)),
            ])),
            index: Box::new(FilterExpression::Literal(Value::Int64(-2))),
        });
        assert_eq!(result, Some(Value::Int64(20)));
    }

    // === CASE / NULLIF Pattern ===

    #[test]
    fn test_eval_case_simple() {
        // CASE WHEN true THEN 'yes' ELSE 'no' END
        let result = eval_literal_expr(FilterExpression::Case {
            operand: None,
            when_clauses: vec![(
                FilterExpression::Literal(Value::Bool(true)),
                FilterExpression::Literal(Value::String("yes".into())),
            )],
            else_clause: Some(Box::new(FilterExpression::Literal(Value::String(
                "no".into(),
            )))),
        });
        assert_eq!(result, Some(Value::String("yes".into())));
    }

    #[test]
    fn test_eval_case_falls_to_else() {
        // CASE WHEN false THEN 'yes' ELSE 'no' END
        let result = eval_literal_expr(FilterExpression::Case {
            operand: None,
            when_clauses: vec![(
                FilterExpression::Literal(Value::Bool(false)),
                FilterExpression::Literal(Value::String("yes".into())),
            )],
            else_clause: Some(Box::new(FilterExpression::Literal(Value::String(
                "no".into(),
            )))),
        });
        assert_eq!(result, Some(Value::String("no".into())));
    }

    #[test]
    fn test_eval_case_no_else_returns_null() {
        // CASE WHEN false THEN 'yes' END (no ELSE, so NULL)
        let result = eval_literal_expr(FilterExpression::Case {
            operand: None,
            when_clauses: vec![(
                FilterExpression::Literal(Value::Bool(false)),
                FilterExpression::Literal(Value::String("yes".into())),
            )],
            else_clause: None,
        });
        assert_eq!(result, Some(Value::Null));
    }

    #[test]
    fn test_eval_nullif_via_case() {
        // NULLIF(a, b) is equivalent to: CASE WHEN a = b THEN NULL ELSE a END
        // Test NULLIF(5, 5) => NULL
        let result = eval_literal_expr(FilterExpression::Case {
            operand: None,
            when_clauses: vec![(
                FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(5))),
                    op: BinaryFilterOp::Eq,
                    right: Box::new(FilterExpression::Literal(Value::Int64(5))),
                },
                FilterExpression::Literal(Value::Null),
            )],
            else_clause: Some(Box::new(FilterExpression::Literal(Value::Int64(5)))),
        });
        assert_eq!(result, Some(Value::Null));

        // NULLIF(5, 3) => 5
        let result = eval_literal_expr(FilterExpression::Case {
            operand: None,
            when_clauses: vec![(
                FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(5))),
                    op: BinaryFilterOp::Eq,
                    right: Box::new(FilterExpression::Literal(Value::Int64(3))),
                },
                FilterExpression::Literal(Value::Null),
            )],
            else_clause: Some(Box::new(FilterExpression::Literal(Value::Int64(5)))),
        });
        assert_eq!(result, Some(Value::Int64(5)));
    }

    #[test]
    fn test_eval_simple_case_with_operand() {
        // CASE 2 WHEN 1 THEN 'one' WHEN 2 THEN 'two' ELSE 'other' END
        let result = eval_literal_expr(FilterExpression::Case {
            operand: Some(Box::new(FilterExpression::Literal(Value::Int64(2)))),
            when_clauses: vec![
                (
                    FilterExpression::Literal(Value::Int64(1)),
                    FilterExpression::Literal(Value::String("one".into())),
                ),
                (
                    FilterExpression::Literal(Value::Int64(2)),
                    FilterExpression::Literal(Value::String("two".into())),
                ),
            ],
            else_clause: Some(Box::new(FilterExpression::Literal(Value::String(
                "other".into(),
            )))),
        });
        assert_eq!(result, Some(Value::String("two".into())));
    }

    // === Unary Operators ===

    #[test]
    fn test_eval_unary_not() {
        let result = eval_literal_expr(unary(
            UnaryFilterOp::Not,
            FilterExpression::Literal(Value::Bool(true)),
        ));
        assert_eq!(result, Some(Value::Bool(false)));

        let result = eval_literal_expr(unary(
            UnaryFilterOp::Not,
            FilterExpression::Literal(Value::Bool(false)),
        ));
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_unary_neg() {
        let result = eval_literal_expr(unary(
            UnaryFilterOp::Neg,
            FilterExpression::Literal(Value::Int64(42)),
        ));
        assert_eq!(result, Some(Value::Int64(-42)));

        let result = eval_literal_expr(unary(
            UnaryFilterOp::Neg,
            FilterExpression::Literal(Value::Float64(7.25)),
        ));
        assert_eq!(result, Some(Value::Float64(-7.25)));
    }

    // === Reduce Expression Evaluation ===

    #[test]
    fn test_eval_reduce_sum() {
        // reduce(acc = 0, x IN [1, 2, 3] | acc + x) = 6
        let result = eval_literal_expr(FilterExpression::Reduce {
            accumulator: "acc".to_string(),
            initial: Box::new(FilterExpression::Literal(Value::Int64(0))),
            variable: "x".to_string(),
            list: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
            ])),
            expression: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("acc".to_string())),
                op: BinaryFilterOp::Add,
                right: Box::new(FilterExpression::Variable("x".to_string())),
            }),
        });
        assert_eq!(result, Some(Value::Int64(6)));
    }

    #[test]
    fn test_eval_reduce_product() {
        // reduce(acc = 1, x IN [2, 3, 4] | acc * x) = 24
        let result = eval_literal_expr(FilterExpression::Reduce {
            accumulator: "acc".to_string(),
            initial: Box::new(FilterExpression::Literal(Value::Int64(1))),
            variable: "x".to_string(),
            list: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
                FilterExpression::Literal(Value::Int64(4)),
            ])),
            expression: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("acc".to_string())),
                op: BinaryFilterOp::Mul,
                right: Box::new(FilterExpression::Variable("x".to_string())),
            }),
        });
        assert_eq!(result, Some(Value::Int64(24)));
    }

    // === List Comprehension ===

    #[test]
    fn test_eval_list_comprehension_with_filter() {
        // [x IN [1, 2, 3, 4, 5] WHERE x > 2 | x * 10]
        // Should produce [30, 40, 50]
        let result = eval_literal_expr(FilterExpression::ListComprehension {
            variable: "x".to_string(),
            list_expr: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
                FilterExpression::Literal(Value::Int64(4)),
                FilterExpression::Literal(Value::Int64(5)),
            ])),
            filter_expr: Some(Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("x".to_string())),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(2))),
            })),
            map_expr: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("x".to_string())),
                op: BinaryFilterOp::Mul,
                right: Box::new(FilterExpression::Literal(Value::Int64(10))),
            }),
        });

        if let Some(Value::List(items)) = result {
            assert_eq!(items.len(), 3);
            assert_eq!(items[0], Value::Int64(30));
            assert_eq!(items[1], Value::Int64(40));
            assert_eq!(items[2], Value::Int64(50));
        } else {
            panic!("Expected List, got {:?}", result);
        }
    }

    // === List Predicate (any/all/none/single) ===

    #[test]
    fn test_eval_list_predicate_any() {
        let result = eval_literal_expr(FilterExpression::ListPredicate {
            kind: ListPredicateKind::Any,
            variable: "x".to_string(),
            list_expr: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(5)),
                FilterExpression::Literal(Value::Int64(3)),
            ])),
            predicate: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("x".to_string())),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(4))),
            }),
        });
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_list_predicate_all() {
        let result = eval_literal_expr(FilterExpression::ListPredicate {
            kind: ListPredicateKind::All,
            variable: "x".to_string(),
            list_expr: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(10)),
                FilterExpression::Literal(Value::Int64(20)),
                FilterExpression::Literal(Value::Int64(30)),
            ])),
            predicate: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("x".to_string())),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(5))),
            }),
        });
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_list_predicate_none() {
        let result = eval_literal_expr(FilterExpression::ListPredicate {
            kind: ListPredicateKind::None,
            variable: "x".to_string(),
            list_expr: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
            ])),
            predicate: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("x".to_string())),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(10))),
            }),
        });
        assert_eq!(result, Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_list_predicate_single() {
        let result = eval_literal_expr(FilterExpression::ListPredicate {
            kind: ListPredicateKind::Single,
            variable: "x".to_string(),
            list_expr: Box::new(FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(5)),
                FilterExpression::Literal(Value::Int64(3)),
            ])),
            predicate: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Variable("x".to_string())),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(4))),
            }),
        });
        // Only x=5 satisfies x > 4, so exactly one
        assert_eq!(result, Some(Value::Bool(true)));
    }

    // === Map key access via index ===

    #[test]
    fn test_eval_map_key_access() {
        // {name: 'Alix'}['name'] = 'Alix'
        let result = eval_literal_expr(FilterExpression::IndexAccess {
            base: Box::new(FilterExpression::Map(vec![(
                "name".to_string(),
                FilterExpression::Literal(Value::String("Alix".into())),
            )])),
            index: Box::new(FilterExpression::Literal(Value::String("name".into()))),
        });
        assert_eq!(result, Some(Value::String("Alix".into())));
    }

    // === LIKE operator tests (require regex for pattern conversion) ===

    #[cfg(any(feature = "regex", feature = "regex-lite"))]
    #[test]
    fn test_eval_like_wildcard() {
        // 'hello world' LIKE 'hello%'
        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::Like,
            Value::String("hello%".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        // 'hello world' LIKE '%world'
        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::Like,
            Value::String("%world".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        // 'hello world' LIKE '%llo%'
        let result = eval_literal_expr(binary(
            Value::String("hello world".into()),
            BinaryFilterOp::Like,
            Value::String("%llo%".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        // 'hello' LIKE 'world%'
        let result = eval_literal_expr(binary(
            Value::String("hello".into()),
            BinaryFilterOp::Like,
            Value::String("world%".into()),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[cfg(any(feature = "regex", feature = "regex-lite"))]
    #[test]
    fn test_eval_like_single_char() {
        // 'cat' LIKE 'c_t'
        let result = eval_literal_expr(binary(
            Value::String("cat".into()),
            BinaryFilterOp::Like,
            Value::String("c_t".into()),
        ));
        assert_eq!(result, Some(Value::Bool(true)));

        // 'cart' LIKE 'c_t'
        let result = eval_literal_expr(binary(
            Value::String("cart".into()),
            BinaryFilterOp::Like,
            Value::String("c_t".into()),
        ));
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[cfg(any(feature = "regex", feature = "regex-lite"))]
    #[test]
    fn test_eval_like_null() {
        // NULL LIKE '%' -> NULL
        let result = eval_literal_expr(binary(
            Value::Null,
            BinaryFilterOp::Like,
            Value::String("%".into()),
        ));
        assert_eq!(result, Some(Value::Null));
    }

    // === Concat operator (||) tests ===

    #[test]
    fn test_eval_concat_strings() {
        let result = eval_literal_expr(binary(
            Value::String("hello".into()),
            BinaryFilterOp::Concat,
            Value::String(" world".into()),
        ));
        assert_eq!(result, Some(Value::String("hello world".into())));
    }

    /// `||` joins strings, and a list with a list: a string beside a value of any other kind
    /// raises 22G12 on either side, in GQL and SQL/PGQ alike, and names the cast that keeps the
    /// text of a number, a boolean, a temporal value or a duration (`CAST(x AS VARCHAR)` in
    /// SQL/PGQ), no cast for the rest; a null beside a string gives null.
    #[test]
    fn test_eval_concat_of_a_string_and_another_kind_raises() {
        use grafeo_common::types::{Date, Decimal, Duration, Time, Timestamp, ZonedDatetime};
        use std::collections::BTreeMap;
        let eval = |language: StatementLanguage, left: Value, right: Value| {
            let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
            let pred = ExpressionPredicate::new(
                binary(left, BinaryFilterOp::Concat, right),
                HashMap::new(),
                store,
                ReadView::latest(),
            )
            .with_session_context(SessionContext {
                language,
                ..SessionContext::default()
            });
            let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
            pred.eval_at(&chunk, 0)
        };
        let text = || Value::String("Alix".into());
        let counts = || Arc::new(std::collections::HashMap::from([("a".to_string(), 1_u64)]));
        // Each kind, and whether a cast writes it as text.
        let kinds = [
            (Value::Int64(30), true),
            (Value::Float64(1.5), true),
            (Value::Decimal(Decimal::parse("1.50").unwrap()), true),
            (Value::Bool(true), true),
            (Value::Date(Date::from_ymd(2026, 11, 29).unwrap()), true),
            (Value::Time(Time::from_hms(10, 0, 0).unwrap()), true),
            (Value::Timestamp(Timestamp::from_secs(0)), true),
            (
                Value::ZonedDatetime(ZonedDatetime::parse("2026-11-29T10:00:00+01:00").unwrap()),
                true,
            ),
            (Value::Duration(Duration::from_days(1)), true),
            (
                Value::Map(Arc::new(BTreeMap::from([(
                    PropertyKey::from("name"),
                    text(),
                )]))),
                false,
            ),
            (Value::List(Arc::from([text()])), false),
            (Value::Bytes(Arc::from(&[0_u8][..])), false),
            (Value::Vector(Arc::from([1.0_f32])), false),
            (
                Value::Path {
                    nodes: Arc::from([Value::Int64(1)]),
                    edges: Arc::from([]),
                },
                false,
            ),
            (Value::GCounter(counts()), false),
            (
                Value::OnCounter {
                    pos: counts(),
                    neg: counts(),
                },
                false,
            ),
        ];
        for (language, cast) in [
            (
                StatementLanguage::Gql,
                "write CAST(x AS STRING) to join its text",
            ),
            (
                StatementLanguage::SqlPgq,
                "write CAST(x AS VARCHAR) to join its text",
            ),
        ] {
            for (kind, castable) in &kinds {
                for (left, right) in [(text(), kind.clone()), (kind.clone(), text())] {
                    let error = eval(language, left.clone(), right.clone())
                        .expect_err("no concatenation of a string and another kind");
                    let OperatorError::Wrapped(inner) = &error else {
                        panic!("{left:?} || {right:?}: a query error, not {error:?}");
                    };
                    assert_eq!(
                        grafeo_common::utils::gqlstatus::GqlStatus::from(inner.as_ref()).as_str(),
                        "22G12",
                        "{left:?} || {right:?}: {error}"
                    );
                    let message = error.to_string();
                    assert!(
                        message.contains("no concatenation of"),
                        "{left:?} || {right:?}: {message}"
                    );
                    assert_eq!(
                        message.contains(cast),
                        *castable,
                        "{language:?} {left:?} || {right:?}: {message}"
                    );
                    assert_eq!(
                        message.contains("CAST("),
                        *castable,
                        "{language:?} {left:?} || {right:?}: {message}"
                    );
                }
            }
            for (left, right) in [(text(), Value::Null), (Value::Null, text())] {
                assert_eq!(eval(language, left, right).unwrap(), Some(Value::Null));
            }
            assert_eq!(
                eval(language, text(), Value::String(" Gus".into())).unwrap(),
                Some(Value::String("Alix Gus".into()))
            );
        }
    }

    /// A node or edge reference compares as the node or edge of a plain column does: two of one
    /// kind by id, a node and an edge not equal, and `<` across kinds null in Cypher and not
    /// comparable (22G04) in GQL; SQL/PGQ raises that for `=` and `<>` too.
    #[test]
    fn a_reference_compares_as_its_node_or_edge() {
        use grafeo_common::types::{EdgeId, NodeId};
        let node = |id| Value::NodeRef(NodeId::new(id));
        let edge = |id| Value::EdgeRef(EdgeId::new(id));
        let yes = Ok(Some(Value::Bool(true)));
        let no = Ok(Some(Value::Bool(false)));
        let raises = Err("22G04".to_string());
        let null = Ok(None);
        for (left, right, less, equal) in [
            (node(0), node(1), &yes, &no),
            (node(1), node(1), &no, &yes),
            (node(1), node(0), &no, &no),
            (edge(0), edge(1), &yes, &no),
        ] {
            for language in [
                StatementLanguage::Gql,
                StatementLanguage::Cypher,
                StatementLanguage::SqlPgq,
            ] {
                let eval = |op| eval_in(language, left.clone(), op, right.clone());
                let label = format!("{language:?}: {left:?} and {right:?}");
                assert_eq!(&eval(BinaryFilterOp::Lt), less, "{label}");
                assert_eq!(&eval(BinaryFilterOp::Eq), equal, "{label}");
            }
        }
        for (left, right) in [
            (node(1), edge(1)),
            (edge(1), node(1)),
            (node(1), Value::Int64(1)),
            (Value::String("a".into()), edge(1)),
        ] {
            for (language, less, equal, not_equal) in [
                (StatementLanguage::Gql, &raises, &no, &yes),
                (StatementLanguage::Cypher, &null, &no, &yes),
                (StatementLanguage::SqlPgq, &raises, &raises, &raises),
            ] {
                let eval = |op| eval_in(language, left.clone(), op, right.clone());
                let label = format!("{language:?}: {left:?} and {right:?}");
                for op in [
                    BinaryFilterOp::Lt,
                    BinaryFilterOp::Le,
                    BinaryFilterOp::Gt,
                    BinaryFilterOp::Ge,
                ] {
                    assert_eq!(&eval(op), less, "{label}: {op:?}");
                }
                assert_eq!(&eval(BinaryFilterOp::Eq), equal, "{label}");
                assert_eq!(&eval(BinaryFilterOp::Ne), not_equal, "{label}");
            }
        }
    }

    /// `left op right` of two literals in `language`, or the GQLSTATUS of its error; `None` for
    /// null, which an evaluator writes either way.
    fn eval_in(
        language: StatementLanguage,
        left: Value,
        op: BinaryFilterOp,
        right: Value,
    ) -> Result<Option<Value>, String> {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let pred = ExpressionPredicate::new(
            binary(left, op, right),
            HashMap::new(),
            store,
            ReadView::latest(),
        )
        .with_session_context(SessionContext {
            language,
            ..SessionContext::default()
        });
        let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
        match pred.eval_at(&chunk, 0) {
            Ok(value) => Ok(value.filter(|value| !value.is_null())),
            Err(OperatorError::Wrapped(inner)) => Err(
                grafeo_common::utils::gqlstatus::GqlStatus::from(inner.as_ref())
                    .as_str()
                    .to_string(),
            ),
            Err(error) => panic!("a query error, not {error:?}"),
        }
    }

    #[test]
    fn test_eval_concat_null() {
        // Null || Null -> Null (hits the null arm)
        let result = eval_literal_expr(binary(Value::Null, BinaryFilterOp::Concat, Value::Null));
        assert_eq!(result, Some(Value::Null));
    }

    // === Modulo operator tests ===

    #[test]
    fn test_eval_modulo_float() {
        let result = eval_literal_expr(binary(
            Value::Float64(10.5),
            BinaryFilterOp::Mod,
            Value::Float64(3.0),
        ));
        if let Some(Value::Float64(v)) = result {
            assert!((v - 1.5).abs() < 0.001);
        } else {
            panic!("Expected Float64");
        }
    }

    #[test]
    fn test_eval_modulo_mixed() {
        // int % float
        let result = eval_literal_expr(binary(
            Value::Int64(10),
            BinaryFilterOp::Mod,
            Value::Float64(3.0),
        ));
        if let Some(Value::Float64(v)) = result {
            assert!((v - 1.0).abs() < 0.001);
        } else {
            panic!("Expected Float64");
        }

        // float % int
        let result = eval_literal_expr(binary(
            Value::Float64(10.0),
            BinaryFilterOp::Mod,
            Value::Int64(3),
        ));
        if let Some(Value::Float64(v)) = result {
            assert!((v - 1.0).abs() < 0.001);
        } else {
            panic!("Expected Float64");
        }
    }

    #[test]
    fn test_eval_modulo_by_zero() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let pred = ExpressionPredicate::new(
            binary(Value::Int64(10), BinaryFilterOp::Mod, Value::Int64(0)),
            HashMap::new(),
            store,
            ReadView::latest(),
        );
        let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
        let error = pred.eval_at(&chunk, 0).unwrap_err();
        assert_eq!(error.to_string(), "GRAFEO-Q006: division by zero: 10 % 0");

        let result = eval_literal_expr(binary(
            Value::Float64(10.0),
            BinaryFilterOp::Mod,
            Value::Float64(0.0),
        ));
        // A float remainder by zero is NaN, as IEEE fmod gives it.
        assert!(matches!(result, Some(Value::Float64(f)) if f.is_nan()));
    }

    // === String addition with type coercion ===

    /// GQL's `+` is numeric: a string and a number raise invalid value type (22G12), both ways
    /// (GA04 step b, 2026-11-06). openCypher joins them, the number as `toString()` writes it.
    #[test]
    fn test_eval_string_add_int() {
        let eval = |language: StatementLanguage, left: Value, right: Value| {
            let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
            let pred = ExpressionPredicate::new(
                binary(left, BinaryFilterOp::Add, right),
                HashMap::new(),
                store,
                ReadView::latest(),
            )
            .with_session_context(SessionContext {
                language,
                ..SessionContext::default()
            });
            let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
            pred.eval_at(&chunk, 0)
        };
        let text = || Value::String("val:".into());
        for (left, right) in [(text(), Value::Int64(42)), (Value::Int64(42), text())] {
            let error = eval(StatementLanguage::Gql, left.clone(), right.clone())
                .expect_err("GQL has no sum of a string and a number");
            let OperatorError::Wrapped(inner) = &error else {
                panic!("{left:?} + {right:?}: a query error, not {error:?}");
            };
            assert_eq!(
                grafeo_common::utils::gqlstatus::GqlStatus::from(inner.as_ref()).as_str(),
                "22G12",
                "{left:?} + {right:?}: {error}"
            );
        }
        assert_eq!(
            eval(StatementLanguage::Cypher, text(), Value::Int64(42)).unwrap(),
            Some(Value::String("val:42".into()))
        );
        assert_eq!(
            eval(StatementLanguage::Cypher, Value::Int64(42), text()).unwrap(),
            Some(Value::String("42val:".into()))
        );
    }

    /// GQL's `+` takes no boolean beside a string (22G12), either way round; openCypher keeps
    /// today's `'is:true'`, which no TCK scenario pins.
    #[test]
    fn test_eval_string_add_bool() {
        let eval = |language: StatementLanguage, left: Value, right: Value| {
            let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
            let pred = ExpressionPredicate::new(
                binary(left, BinaryFilterOp::Add, right),
                HashMap::new(),
                store,
                ReadView::latest(),
            )
            .with_session_context(SessionContext {
                language,
                ..SessionContext::default()
            });
            let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
            pred.eval_at(&chunk, 0)
        };
        let text = || Value::String("is:".into());
        for (left, right) in [(text(), Value::Bool(true)), (Value::Bool(true), text())] {
            let error = eval(StatementLanguage::Gql, left.clone(), right.clone())
                .expect_err("GQL has no sum of a string and a boolean");
            let OperatorError::Wrapped(inner) = &error else {
                panic!("{left:?} + {right:?}: a query error, not {error:?}");
            };
            assert_eq!(
                grafeo_common::utils::gqlstatus::GqlStatus::from(inner.as_ref()).as_str(),
                "22G12",
                "{left:?} + {right:?}: {error}"
            );
        }
        assert_eq!(
            eval(StatementLanguage::Cypher, text(), Value::Bool(true)).unwrap(),
            Some(Value::String("is:true".into()))
        );
    }

    #[test]
    fn test_eval_string_add_null() {
        let result = eval_literal_expr(binary(
            Value::String("val:".into()),
            BinaryFilterOp::Add,
            Value::Null,
        ));
        assert_eq!(result, Some(Value::Null));
    }

    // === Slice access tests ===

    #[test]
    fn test_eval_string_slice() {
        // "hello"[1..3] = "el"
        let result = eval_literal_expr(FilterExpression::SliceAccess {
            base: Box::new(FilterExpression::Literal(Value::String("hello".into()))),
            start: Some(Box::new(FilterExpression::Literal(Value::Int64(1)))),
            end: Some(Box::new(FilterExpression::Literal(Value::Int64(3)))),
        });
        assert_eq!(result, Some(Value::String("el".into())));
    }

    #[test]
    fn test_eval_string_index_access() {
        // "hello"[1] = "e"
        let result = eval_literal_expr(FilterExpression::IndexAccess {
            base: Box::new(FilterExpression::Literal(Value::String("hello".into()))),
            index: Box::new(FilterExpression::Literal(Value::Int64(1))),
        });
        assert_eq!(result, Some(Value::String("e".into())));
    }

    #[test]
    fn test_eval_string_negative_index() {
        // "hello"[-1] = "o"
        let result = eval_literal_expr(FilterExpression::IndexAccess {
            base: Box::new(FilterExpression::Literal(Value::String("hello".into()))),
            index: Box::new(FilterExpression::Literal(Value::Int64(-1))),
        });
        assert_eq!(result, Some(Value::String("o".into())));
    }

    // === Function tests for uncovered branches ===

    #[test]
    fn test_eval_tostring_types() {
        use crate::graph::rowgroup::RowGroupStore;
        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let vc = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        // Bool -> String
        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toString").unwrap(),
                args: vec![FilterExpression::Literal(Value::Bool(true))],
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert_eq!(
            pred.eval_at(&chunk, 0).unwrap(),
            Some(Value::String("true".into()))
        );

        // Float -> String
        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toString").unwrap(),
                args: vec![FilterExpression::Literal(Value::Float64(2.72))],
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert_eq!(
            pred.eval_at(&chunk, 0).unwrap(),
            Some(Value::String("2.72".into()))
        );

        // Null -> Null
        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toString").unwrap(),
                args: vec![FilterExpression::Literal(Value::Null)],
            },
            vc,
            store,
            ReadView::latest(),
        );
        assert_eq!(pred.eval_at(&chunk, 0).unwrap(), Some(Value::Null));
    }

    #[test]
    fn test_eval_toboolean() {
        use crate::graph::rowgroup::RowGroupStore;
        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let vc = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toBoolean").unwrap(),
                args: vec![FilterExpression::Literal(Value::String("true".into()))],
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert_eq!(pred.eval_at(&chunk, 0).unwrap(), Some(Value::Bool(true)));

        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toBoolean").unwrap(),
                args: vec![FilterExpression::Literal(Value::String("false".into()))],
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        assert_eq!(pred.eval_at(&chunk, 0).unwrap(), Some(Value::Bool(false)));

        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toBoolean").unwrap(),
                args: vec![FilterExpression::Literal(Value::Bool(true))],
            },
            vc,
            store,
            ReadView::latest(),
        );
        assert_eq!(pred.eval_at(&chunk, 0).unwrap(), Some(Value::Bool(true)));
    }

    #[test]
    fn test_eval_tofloat() {
        use crate::graph::rowgroup::RowGroupStore;
        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let vc = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toFloat").unwrap(),
                args: vec![FilterExpression::Literal(Value::String("2.72".into()))],
            },
            vc.clone(),
            Arc::clone(&store),
            ReadView::latest(),
        );
        if let Some(Value::Float64(v)) = pred.eval_at(&chunk, 0).unwrap() {
            assert!((v - 2.72).abs() < 0.001);
        } else {
            panic!("Expected Float64");
        }

        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toFloat").unwrap(),
                args: vec![FilterExpression::Literal(Value::Int64(42))],
            },
            vc,
            store,
            ReadView::latest(),
        );
        assert_eq!(pred.eval_at(&chunk, 0).unwrap(), Some(Value::Float64(42.0)));
    }

    #[test]
    fn test_eval_tointeger_from_float() {
        use crate::graph::rowgroup::RowGroupStore;
        let store: Arc<dyn GraphStore> = Arc::new(RowGroupStore::new());
        let vc = HashMap::new();
        let builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        let chunk = builder.finish();

        let pred = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("toInteger").unwrap(),
                args: vec![FilterExpression::Literal(Value::Float64(3.7))],
            },
            vc,
            store,
            ReadView::latest(),
        );
        assert_eq!(pred.eval_at(&chunk, 0).unwrap(), Some(Value::Int64(3)));
    }

    #[test]
    fn test_eval_reverse_list() {
        let result = eval_literal_expr(FilterExpression::FunctionCall {
            function: BuiltinFunction::from_name("reverse").unwrap(),
            args: vec![FilterExpression::List(vec![
                FilterExpression::Literal(Value::Int64(1)),
                FilterExpression::Literal(Value::Int64(2)),
                FilterExpression::Literal(Value::Int64(3)),
            ])],
        });
        assert_eq!(
            result,
            Some(Value::List(
                vec![Value::Int64(3), Value::Int64(2), Value::Int64(1)].into()
            ))
        );
    }

    #[test]
    fn test_eval_reverse_string() {
        let result = eval_literal_expr(FilterExpression::FunctionCall {
            function: BuiltinFunction::from_name("reverse").unwrap(),
            args: vec![FilterExpression::Literal(Value::String("abc".into()))],
        });
        assert_eq!(result, Some(Value::String("cba".into())));
    }

    #[test]
    fn test_eval_exists_function() {
        let result = eval_literal_expr(FilterExpression::FunctionCall {
            function: BuiltinFunction::from_name("exists").unwrap(),
            args: vec![FilterExpression::Literal(Value::Int64(42))],
        });
        assert_eq!(result, Some(Value::Bool(true)));

        let result = eval_literal_expr(FilterExpression::FunctionCall {
            function: BuiltinFunction::from_name("exists").unwrap(),
            args: vec![FilterExpression::Literal(Value::Null)],
        });
        assert_eq!(result, Some(Value::Bool(false)));
    }

    #[test]
    fn test_filter_into_any() {
        let mock = MockScanOperator {
            chunks: vec![],
            position: 0,
        };
        let predicate = ComparisonPredicate::new(0, CompareOp::Eq, Value::Int64(1));
        let op = FilterOperator::new(Box::new(mock), Box::new(predicate));
        let any = Box::new(op).into_any();
        assert!(any.downcast::<FilterOperator>().is_ok());
    }

    #[test]
    fn test_filter_into_parts() {
        let mock = MockScanOperator {
            chunks: vec![],
            position: 0,
        };
        let predicate = ComparisonPredicate::new(0, CompareOp::Gt, Value::Int64(5));
        let op = FilterOperator::new(Box::new(mock), Box::new(predicate));
        let (mut child, _predicate) = op.into_parts();
        assert!(child.next().unwrap().is_none());
    }

    /// `range` stops at the last integer before a step that overflows, and
    /// a long range fails with the timeout once the query's deadline has
    /// passed.
    #[test]
    fn range_stops_before_an_overflow_and_at_the_deadline() {
        let store: Arc<dyn GraphStore> = Arc::new(crate::graph::rowgroup::RowGroupStore::new());
        let chunk = DataChunkBuilder::new(&[LogicalType::Int64]).finish();
        let range = |bounds: &[i64]| {
            ExpressionPredicate::new(
                FilterExpression::FunctionCall {
                    function: BuiltinFunction::Range,
                    args: bounds
                        .iter()
                        .map(|&bound| FilterExpression::Literal(Value::Int64(bound)))
                        .collect(),
                },
                HashMap::new(),
                Arc::clone(&store),
                ReadView::latest(),
            )
            .eval_at(&chunk, 0)
        };
        let ints = |items: &[i64]| {
            Some(Value::List(
                items
                    .iter()
                    .map(|&item| Value::Int64(item))
                    .collect::<Vec<_>>()
                    .into(),
            ))
        };
        assert_eq!(
            range(&[i64::MAX - 1, i64::MAX]).unwrap(),
            ints(&[i64::MAX - 1, i64::MAX])
        );
        assert_eq!(
            range(&[i64::MAX - 3, i64::MAX, 2]).unwrap(),
            ints(&[i64::MAX - 3, i64::MAX - 1])
        );
        assert_eq!(
            range(&[i64::MIN + 1, i64::MIN, -1]).unwrap(),
            ints(&[i64::MIN + 1, i64::MIN])
        );
        assert_eq!(range(&[1, 10, 3]).unwrap(), ints(&[1, 4, 7, 10]));
        assert_eq!(range(&[5, 1]).unwrap(), ints(&[]));
        assert_eq!(range(&[1, 5, 0]).unwrap(), None);

        let _deadline =
            crate::execution::deadline::enter(Some(grafeo_common::clock::Instant::now()));
        assert!(matches!(
            range(&[1, 1_000_000]),
            Err(OperatorError::Timeout)
        ));
        // A range shorter than a chunk is made before any check.
        assert_eq!(range(&[1, 3]).unwrap(), ints(&[1, 2, 3]));
    }
    /// Spy `GraphStore` wrapper that counts per-row vs batched property reads
    /// and can inject a store error for one property key.
    struct CountingPropertyStore {
        inner: Arc<RowGroupStore>,
        node_point_reads: std::sync::atomic::AtomicUsize,
        node_batch_calls: std::sync::atomic::AtomicUsize,
        edge_point_reads: std::sync::atomic::AtomicUsize,
        edge_batch_calls: std::sync::atomic::AtomicUsize,
        fail_property: Option<&'static str>,
    }

    impl CountingPropertyStore {
        fn new(inner: Arc<RowGroupStore>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                node_point_reads: std::sync::atomic::AtomicUsize::new(0),
                node_batch_calls: std::sync::atomic::AtomicUsize::new(0),
                edge_point_reads: std::sync::atomic::AtomicUsize::new(0),
                edge_batch_calls: std::sync::atomic::AtomicUsize::new(0),
                fail_property: None,
            })
        }

        fn failing_on(inner: Arc<RowGroupStore>, property: &'static str) -> Arc<Self> {
            Arc::new(Self {
                inner,
                node_point_reads: std::sync::atomic::AtomicUsize::new(0),
                node_batch_calls: std::sync::atomic::AtomicUsize::new(0),
                edge_point_reads: std::sync::atomic::AtomicUsize::new(0),
                edge_batch_calls: std::sync::atomic::AtomicUsize::new(0),
                fail_property: Some(property),
            })
        }
    }

    impl GraphStore for CountingPropertyStore {
        fn node(
            &self,
            id: NodeId,
            view: ReadView,
        ) -> grafeo_common::Result<Option<crate::graph::lpg::Node>> {
            self.inner.node(id, view)
        }

        fn edge(
            &self,
            id: grafeo_common::types::EdgeId,
            view: ReadView,
        ) -> grafeo_common::Result<Option<crate::graph::lpg::Edge>> {
            self.inner.edge(id, view)
        }
        fn edges(
            &self,
            node: grafeo_common::types::NodeId,
            direction: crate::graph::Direction,
            types: &[grafeo_common::types::ArcStr],
            view: ReadView,
        ) -> grafeo_common::Result<Vec<(grafeo_common::types::NodeId, grafeo_common::types::EdgeId)>>
        {
            self.inner.edges(node, direction, types, view)
        }
        fn has_backward_adjacency(&self) -> bool {
            self.inner.has_backward_adjacency()
        }
        fn node_ids(
            &self,
            view: ReadView,
        ) -> grafeo_common::Result<Vec<grafeo_common::types::NodeId>> {
            self.inner.node_ids(view)
        }
        fn all_labels(&self) -> grafeo_common::Result<Vec<String>> {
            self.inner.all_labels()
        }
        fn all_edge_types(&self) -> grafeo_common::Result<Vec<String>> {
            self.inner.all_edge_types()
        }
        fn all_property_keys(&self) -> grafeo_common::Result<Vec<String>> {
            self.inner.all_property_keys()
        }
        fn statistics(&self) -> Arc<crate::statistics::Statistics> {
            self.inner.statistics()
        }
        fn committed_epoch(&self) -> grafeo_common::types::EpochId {
            self.inner.committed_epoch()
        }

        fn node_property(
            &self,
            id: NodeId,
            key: &str,
            view: ReadView,
        ) -> grafeo_common::Result<Option<Value>> {
            self.node_point_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_property == Some(key) {
                return Err(grafeo_common::Error::Internal(
                    "injected node point failure".into(),
                ));
            }
            self.inner.node_property(id, key, view)
        }

        fn node_property_batch(
            &self,
            ids: &[NodeId],
            key: &PropertyKey,
            view: ReadView,
        ) -> grafeo_common::Result<Vec<Option<Value>>> {
            let mut out = Vec::with_capacity(ids.len());
            self.node_property_batch_into(ids, key, view, &mut out)?;
            Ok(out)
        }

        fn node_property_batch_into(
            &self,
            ids: &[NodeId],
            key: &PropertyKey,
            view: ReadView,
            out: &mut Vec<Option<Value>>,
        ) -> grafeo_common::Result<()> {
            self.node_batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_property == Some(key.as_str()) {
                return Err(grafeo_common::Error::Internal(
                    "injected node batch failure".into(),
                ));
            }
            self.inner.node_property_batch_into(ids, key, view, out)
        }

        fn edge_property(
            &self,
            id: grafeo_common::types::EdgeId,
            key: &str,
            view: ReadView,
        ) -> grafeo_common::Result<Option<Value>> {
            self.edge_point_reads
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_property == Some(key) {
                return Err(grafeo_common::Error::Internal(
                    "injected edge point failure".into(),
                ));
            }
            self.inner.edge_property(id, key, view)
        }

        fn edge_property_batch(
            &self,
            ids: &[grafeo_common::types::EdgeId],
            key: &PropertyKey,
            view: ReadView,
        ) -> grafeo_common::Result<Vec<Option<Value>>> {
            let mut out = Vec::with_capacity(ids.len());
            self.edge_property_batch_into(ids, key, view, &mut out)?;
            Ok(out)
        }

        fn edge_property_batch_into(
            &self,
            ids: &[grafeo_common::types::EdgeId],
            key: &PropertyKey,
            view: ReadView,
            out: &mut Vec<Option<Value>>,
        ) -> grafeo_common::Result<()> {
            self.edge_batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_property == Some(key.as_str()) {
                return Err(grafeo_common::Error::Internal(
                    "injected edge batch failure".into(),
                ));
            }
            self.inner.edge_property_batch_into(ids, key, view, out)
        }
    }

    #[test]
    fn batch_filter_reads_node_properties_once_per_chunk() {
        use std::sync::atomic::Ordering;

        let inner = Arc::new(RowGroupStore::new());
        let n0 = inner.create_node(&["Person"]);
        let n1 = inner.create_node(&["Person"]);
        let n2 = inner.create_node(&["Person"]);
        let n3 = inner.create_node(&["Person"]);
        inner.set_node_property(n0, "age", Value::Int64(15));
        inner.set_node_property(n1, "age", Value::Int64(25));
        inner.set_node_property(n2, "age", Value::Int64(40));
        // n3 has no age property

        let spy = CountingPropertyStore::new(inner);
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        for node in [Some(n0), Some(n1), None, Some(n2), Some(n3)] {
            let col = builder.column_mut(0).unwrap();
            match node {
                Some(id) => col.push_node_id(id),
                None => col.push_value(Value::Null),
            }
            builder.advance_row();
        }
        let chunk = builder.finish();

        // Repeated property across two AND conjuncts: n.age >= 20 AND n.age <= 40.
        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Property {
                    variable: "n".to_string(),
                    property: "age".to_string(),
                }),
                op: BinaryFilterOp::Ge,
                right: Box::new(FilterExpression::Literal(Value::Int64(20))),
            }),
            op: BinaryFilterOp::And,
            right: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Property {
                    variable: "n".to_string(),
                    property: "age".to_string(),
                }),
                op: BinaryFilterOp::Le,
                right: Box::new(FilterExpression::Literal(Value::Int64(40))),
            }),
        };
        let mut vars = HashMap::new();
        vars.insert("n".to_string(), 0);

        let pred = ExpressionPredicate::new(
            expr,
            vars,
            Arc::clone(&spy) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let mut filter = FilterOperator::new(
            Box::new(MockScanOperator {
                chunks: vec![chunk],
                position: 0,
            }),
            Box::new(pred),
        );
        let out = filter.next().unwrap().expect("filtered chunk");
        let kept: Vec<NodeId> = out
            .selected_indices()
            .filter_map(|row| out.column(0).unwrap().get_node_id(row))
            .collect();
        assert_eq!(kept, vec![n1, n2]);
        assert_eq!(spy.node_batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(spy.node_point_reads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn batch_filter_reads_edge_properties_once_per_chunk() {
        use std::sync::atomic::Ordering;

        let inner = Arc::new(RowGroupStore::new());
        let a = inner.create_node(&["Person"]);
        let b = inner.create_node(&["Person"]);
        let e0 = inner.create_edge(a, b, "KNOWS");
        let e1 = inner.create_edge(b, a, "KNOWS");
        let e2 = inner.create_edge(a, b, "KNOWS");
        inner.set_edge_property(e0, "weight", Value::Int64(3));
        inner.set_edge_property(e1, "weight", Value::Int64(10));
        // e2 has no weight property

        let spy = CountingPropertyStore::new(inner);
        let mut builder = DataChunkBuilder::new(&[LogicalType::Edge]);
        for edge in [Some(e0), None, Some(e1), Some(e2)] {
            let col = builder.column_mut(0).unwrap();
            match edge {
                Some(id) => col.push_edge_id(id),
                None => col.push_value(Value::Null),
            }
            builder.advance_row();
        }
        let chunk = builder.finish();

        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Property {
                variable: "r".to_string(),
                property: "weight".to_string(),
            }),
            op: BinaryFilterOp::Gt,
            right: Box::new(FilterExpression::Literal(Value::Int64(5))),
        };
        let mut vars = HashMap::new();
        vars.insert("r".to_string(), 0);

        let pred = ExpressionPredicate::new(
            expr,
            vars,
            Arc::clone(&spy) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let mut filter = FilterOperator::new(
            Box::new(MockScanOperator {
                chunks: vec![chunk],
                position: 0,
            }),
            Box::new(pred),
        );
        let out = filter.next().unwrap().expect("filtered chunk");
        let kept: Vec<grafeo_common::types::EdgeId> = out
            .selected_indices()
            .filter_map(|row| out.column(0).unwrap().get_edge_id(row))
            .collect();
        assert_eq!(kept, vec![e1]);
        assert_eq!(spy.edge_batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(spy.edge_point_reads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn batch_filter_surfaces_store_error_once() {
        use std::sync::atomic::Ordering;

        let inner = Arc::new(RowGroupStore::new());
        let n0 = inner.create_node(&["Person"]);
        let n1 = inner.create_node(&["Person"]);
        let n2 = inner.create_node(&["Person"]);
        let e0 = inner.create_edge(n0, n1, "KNOWS");
        let e1 = inner.create_edge(n1, n2, "KNOWS");

        // Node batch error surfaces once without falling back to per-row reads.
        let spy_node = CountingPropertyStore::failing_on(Arc::clone(&inner), "age");
        let mut nb = DataChunkBuilder::new(&[LogicalType::Node]);
        for id in [n0, n1, n2] {
            nb.column_mut(0).unwrap().push_node_id(id);
            nb.advance_row();
        }
        let mut vars = HashMap::new();
        vars.insert("n".to_string(), 0);
        let pred_node = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Property {
                    variable: "n".to_string(),
                    property: "age".to_string(),
                }),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(10))),
            },
            vars.clone(),
            Arc::clone(&spy_node) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let mut filter_node = FilterOperator::new(
            Box::new(MockScanOperator {
                chunks: vec![nb.finish()],
                position: 0,
            }),
            Box::new(pred_node),
        );
        let err = filter_node.next().unwrap_err();
        assert!(err.to_string().contains("injected node batch failure"));
        assert_eq!(spy_node.node_batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(spy_node.node_point_reads.load(Ordering::SeqCst), 0);

        // Edge batch error surfaces once without falling back to per-row reads.
        let spy_edge = CountingPropertyStore::failing_on(inner, "weight");
        let mut eb = DataChunkBuilder::new(&[LogicalType::Edge]);
        for id in [e0, e1] {
            eb.column_mut(0).unwrap().push_edge_id(id);
            eb.advance_row();
        }
        let pred_edge = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::Property {
                    variable: "n".to_string(),
                    property: "weight".to_string(),
                }),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(0))),
            },
            vars,
            Arc::clone(&spy_edge) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let mut filter_edge = FilterOperator::new(
            Box::new(MockScanOperator {
                chunks: vec![eb.finish()],
                position: 0,
            }),
            Box::new(pred_edge),
        );
        let err = filter_edge.next().unwrap_err();
        assert!(err.to_string().contains("injected edge batch failure"));
        assert_eq!(spy_edge.edge_batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(spy_edge.edge_point_reads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn batch_filter_matches_per_row_across_views() {
        use crate::graph::conformance::Tx;

        let store = Arc::new(RowGroupStore::new());
        let mut tx1 = Tx::begin(store.as_ref(), 10);
        let a = tx1
            .create_node(&["Person"], &[("age", Value::Int64(20))])
            .unwrap();
        let b = tx1
            .create_node(&["Person"], &[("age", Value::Int64(40))])
            .unwrap();
        let epoch1 = tx1.commit().unwrap();

        let mut tx2 = Tx::begin(store.as_ref(), 11);
        tx2.set_node(a, "age", Value::Int64(50)).unwrap();
        tx2.delete_node(b).unwrap();
        let epoch2 = tx2.commit().unwrap();

        let mut tx3 = Tx::begin(store.as_ref(), 12);
        tx3.set_node(a, "age", Value::Int64(10)).unwrap();
        let c = tx3
            .create_node(&["Person"], &[("age", Value::Int64(35))])
            .unwrap();
        let views = [
            ReadView::committed(epoch1),
            ReadView::committed(epoch2),
            ReadView::latest(),
            ReadView::transaction(tx3.id, tx3.snapshot),
        ];

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        for id in [a, b, c] {
            builder.column_mut(0).unwrap().push_node_id(id);
            builder.advance_row();
        }
        let chunk = builder.finish();
        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Property {
                variable: "n".to_string(),
                property: "age".to_string(),
            }),
            op: BinaryFilterOp::Ge,
            right: Box::new(FilterExpression::Literal(Value::Int64(30))),
        };
        let mut vars = HashMap::new();
        vars.insert("n".to_string(), 0);

        let expected = [vec![1usize], vec![0], vec![0], vec![2]];
        for (view, want) in views.into_iter().zip(expected) {
            let pred = ExpressionPredicate::new(
                expr.clone(),
                vars.clone(),
                Arc::clone(&store) as Arc<dyn GraphStore>,
                view,
            );
            let batched: Vec<usize> = pred.evaluate_batch(&chunk).unwrap().iter().collect();
            let per_row: Vec<usize> = (0..chunk.total_row_count())
                .filter(|&row| pred.evaluate(&chunk, row).unwrap())
                .collect();
            assert_eq!(batched, per_row, "batch and per-row must match at {view:?}");
            assert_eq!(batched, want, "expected matching rows at {view:?}");
        }
    }

    #[test]
    fn batch_filter_preserves_and_short_circuit_3vl_and_unsorted_selection() {
        use std::sync::atomic::Ordering;

        let inner = Arc::new(RowGroupStore::new());
        let n_false = inner.create_node(&["Row"]);
        let n_pass = inner.create_node(&["Row"]);
        let n_null = inner.create_node(&["Row"]);
        inner.set_node_property(n_false, "flag", Value::Bool(false));
        inner.set_node_property(n_false, "denom", Value::Int64(0));
        inner.set_node_property(n_pass, "flag", Value::Bool(true));
        inner.set_node_property(n_pass, "denom", Value::Int64(2));
        // n_null has no `flag` (NULL) and denom = 0: NULL AND (10 / 0 > 1) must still error.
        inner.set_node_property(n_null, "denom", Value::Int64(0));

        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Property {
                    variable: "n".to_string(),
                    property: "flag".to_string(),
                }),
                op: BinaryFilterOp::Eq,
                right: Box::new(FilterExpression::Literal(Value::Bool(true))),
            }),
            op: BinaryFilterOp::And,
            right: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Literal(Value::Int64(10))),
                    op: BinaryFilterOp::Div,
                    right: Box::new(FilterExpression::Property {
                        variable: "n".to_string(),
                        property: "denom".to_string(),
                    }),
                }),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(1))),
            }),
        };
        let mut vars = HashMap::new();
        vars.insert("n".to_string(), 0);

        // 1. false AND (10 / 0 > 1) short-circuits safely and preserves unsorted/duplicate selection order.
        let spy = CountingPropertyStore::new(Arc::clone(&inner));
        let mut b1 = DataChunkBuilder::new(&[LogicalType::Node]);
        for id in [n_false, n_pass, n_false] {
            b1.column_mut(0).unwrap().push_node_id(id);
            b1.advance_row();
        }
        let mut c1 = b1.finish();
        let mut sel = SelectionVector::new_empty();
        sel.push(2);
        sel.push(1);
        sel.push(0);
        sel.push(1);
        c1.set_selection(sel);

        let pred = ExpressionPredicate::new(
            expr.clone(),
            vars.clone(),
            Arc::clone(&spy) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let out = pred.evaluate_batch(&c1).unwrap();
        assert_eq!(out.iter().collect::<Vec<_>>(), vec![1, 1]);
        assert_eq!(spy.node_batch_calls.load(Ordering::SeqCst), 2);
        assert_eq!(spy.node_point_reads.load(Ordering::SeqCst), 0);

        // 2. NULL AND (10 / 0 > 1) still evaluates RHS and surfaces DivisionByZero.
        let mut b2 = DataChunkBuilder::new(&[LogicalType::Node]);
        for id in [n_pass, n_null] {
            b2.column_mut(0).unwrap().push_node_id(id);
            b2.advance_row();
        }
        let c2 = b2.finish();
        let pred_err =
            ExpressionPredicate::new(expr, vars, inner as Arc<dyn GraphStore>, ReadView::latest());
        assert!(pred_err.evaluate_batch(&c2).is_err());
    }

    #[test]
    fn batch_filter_inner_list_predicate_isolated_from_outer_cache() {
        use std::sync::atomic::Ordering;

        let inner = Arc::new(RowGroupStore::new());
        let n0 = inner.create_node(&["Person"]);
        let n1 = inner.create_node(&["Person"]);
        inner.set_node_property(n0, "age", Value::Int64(50));
        inner.set_node_property(n1, "age", Value::Int64(60));

        let spy = CountingPropertyStore::new(inner);
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node, LogicalType::Any]);
        let mut small_map = BTreeMap::new();
        small_map.insert(PropertyKey::new("age"), Value::Int64(5));
        let mut large_map = BTreeMap::new();
        large_map.insert(PropertyKey::new("age"), Value::Int64(99));

        builder.column_mut(0).unwrap().push_node_id(n0);
        builder
            .column_mut(1)
            .unwrap()
            .push_value(Value::List(vec![Value::Map(Arc::new(small_map))].into()));
        builder.advance_row();

        builder.column_mut(0).unwrap().push_node_id(n1);
        builder
            .column_mut(1)
            .unwrap()
            .push_value(Value::List(vec![Value::Map(Arc::new(large_map))].into()));
        builder.advance_row();
        let chunk = builder.finish();

        // Outer `x` is a Node (age 50/60); inner `ANY(x IN items WHERE x.age < 10)`
        // shadows `x` with a Map element and must not read outer cached values.
        let expr = FilterExpression::Binary {
            left: Box::new(FilterExpression::Binary {
                left: Box::new(FilterExpression::Property {
                    variable: "x".to_string(),
                    property: "age".to_string(),
                }),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Int64(20))),
            }),
            op: BinaryFilterOp::And,
            right: Box::new(FilterExpression::ListPredicate {
                kind: ListPredicateKind::Any,
                variable: "x".to_string(),
                list_expr: Box::new(FilterExpression::Variable("items".to_string())),
                predicate: Box::new(FilterExpression::Binary {
                    left: Box::new(FilterExpression::Property {
                        variable: "x".to_string(),
                        property: "age".to_string(),
                    }),
                    op: BinaryFilterOp::Lt,
                    right: Box::new(FilterExpression::Literal(Value::Int64(10))),
                }),
            }),
        };
        let mut vars = HashMap::new();
        vars.insert("x".to_string(), 0);
        vars.insert("items".to_string(), 1);

        let pred = ExpressionPredicate::new(
            expr,
            vars,
            Arc::clone(&spy) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let out = pred.evaluate_batch(&chunk).unwrap();
        assert_eq!(out.iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(spy.node_batch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(spy.node_point_reads.load(Ordering::SeqCst), 0);
    }
}

#[cfg(all(test, feature = "text-index"))]
mod text_fn_tests {
    use super::*;
    use crate::execution::chunk::DataChunkBuilder;
    use crate::graph::GraphStore;
    use crate::graph::rowgroup::RowGroupStore;
    use crate::index::text::{BM25Config, InvertedIndex};
    use grafeo_common::types::LogicalType;
    use parking_lot::RwLock;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn setup_store_with_text_index() -> (
        Arc<RowGroupStore>,
        grafeo_common::types::NodeId,
        grafeo_common::types::NodeId,
    ) {
        let store = Arc::new(RowGroupStore::new());

        // Create nodes with text properties
        let n1 = store.create_node(&["Article"]);
        store.set_node_property(
            n1,
            "body",
            Value::String("rust graph database engine".into()),
        );
        let n2 = store.create_node(&["Article"]);
        store.set_node_property(n2, "body", Value::String("python web framework".into()));

        // Create and populate text index
        let mut index = InvertedIndex::new(BM25Config::default());
        index.insert(n1, "rust graph database engine");
        index.insert(n2, "python web framework");
        store.add_text_index("Article", "body", Arc::new(RwLock::new(index)));

        (store, n1, n2)
    }

    #[test]
    fn test_text_score_function() {
        let (store, n1, n2) = setup_store_with_text_index();

        // Build a chunk with two rows: n1 in row 0, n2 in row 1
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(n1);
        builder.advance_row();
        builder.column_mut(0).unwrap().push_node_id(n2);
        builder.advance_row();
        let chunk = builder.finish();

        let mut variable_columns = HashMap::new();
        variable_columns.insert("doc".to_string(), 0);

        // text_score(doc.body, "rust database") > 0.0
        let predicate = ExpressionPredicate::new(
            FilterExpression::Binary {
                left: Box::new(FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name("text_score").unwrap(),
                    args: vec![
                        FilterExpression::Property {
                            variable: "doc".to_string(),
                            property: "body".to_string(),
                        },
                        FilterExpression::Literal(Value::String("rust database".into())),
                    ],
                }),
                op: BinaryFilterOp::Gt,
                right: Box::new(FilterExpression::Literal(Value::Float64(0.0))),
            },
            variable_columns,
            store as Arc<dyn GraphStore>,
            ReadView::latest(),
        );

        // n1 matches "rust database" — should pass
        assert!(
            predicate.evaluate(&chunk, 0).unwrap(),
            "n1 should score > 0 for 'rust database'"
        );
        // n2 does not match — should fail
        assert!(
            !predicate.evaluate(&chunk, 1).unwrap(),
            "n2 should score 0 for 'rust database'"
        );
    }

    /// `keys()`, `properties()` and `property_values()` read the entity the
    /// column holds: an edge column reads the edge even when a node has the
    /// same ID, and an untyped column holding a raw ID reads the edge when no
    /// node has that ID (it used to stop at the missing node).
    /// `property_values(n)` lists the values in key order, as `keys(n)` lists
    /// the keys.
    #[test]
    fn property_values_line_up_with_keys() {
        let store = Arc::new(RowGroupStore::new());
        let alix = store.create_node(&["Person"]);
        // Set in an order other than the key order.
        store.set_node_property(alix, "name", Value::from("Alix"));
        store.set_node_property(alix, "age", Value::Int64(30));
        let eval = |function: &str| {
            let mut column = ValueVector::with_capacity(LogicalType::Node, 1);
            column.push_node_id(alix);
            ExpressionPredicate::new(
                FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name(function).unwrap(),
                    args: vec![FilterExpression::Variable("n".to_string())],
                },
                HashMap::from([("n".to_string(), 0)]),
                Arc::clone(&store) as Arc<dyn GraphStore>,
                ReadView::latest(),
            )
            .eval(&DataChunk::new(vec![column]), 0)
        };
        assert_eq!(
            eval("keys"),
            Some(Value::List(
                vec![Value::from("age"), Value::from("name")].into()
            ))
        );
        assert_eq!(
            eval("property_values"),
            Some(Value::List(
                vec![Value::Int64(30), Value::from("Alix")].into()
            ))
        );
    }

    /// The variable of a comprehension, list predicate or `reduce` is a node or
    /// edge column for a node or an edge, whatever the list's type says, and a
    /// general column for every other item, an integer that is an id included.
    #[test]
    fn an_item_is_bound_by_its_own_kind() {
        let evaluator = ExpressionPredicate::new(
            FilterExpression::Literal(Value::Null),
            HashMap::new(),
            Arc::new(RowGroupStore::new()) as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        let variable = "x".to_string();
        let mut scope = ItemScope::new(&evaluator, &[&variable], &DataChunk::empty(), 0);
        let node = Value::NodeRef(NodeId::new(7));
        let edge = Value::EdgeRef(EdgeId::new(7));
        let mut check = |item: &Value, list_item: &LogicalType, column: &LogicalType| {
            scope.bind(0, item, list_item);
            let bound = scope.chunk.column(scope.first).unwrap();
            assert_eq!(bound.data_type(), column, "{item:?} of a {list_item:?}");
            assert_eq!(
                scope.eval(&FilterExpression::Variable(variable.clone())),
                Some(item.clone()),
                "{item:?} of a {list_item:?}"
            );
        };
        check(&node, &LogicalType::Node, &LogicalType::Node);
        check(&Value::Null, &LogicalType::Node, &LogicalType::Any);
        check(&edge, &LogicalType::Edge, &LogicalType::Edge);
        // A mixed list, whose type says nothing of its items, in both orders:
        // a node and an edge of one id, and that id as an integer.
        let mixed = [
            (&node, LogicalType::Node),
            (&edge, LogicalType::Edge),
            (&Value::Int64(7), LogicalType::Any),
            (&Value::Null, LogicalType::Any),
            (&Value::from("Alix"), LogicalType::Any),
        ];
        for (item, column) in mixed.iter().chain(mixed.iter().rev()) {
            check(item, &LogicalType::Any, column);
        }
    }

    #[test]
    fn element_functions_read_the_entity_the_column_holds() {
        let store = Arc::new(RowGroupStore::new());
        let alix = store.create_node(&["Person"]);
        store.set_node_property(alix, "name", Value::from("Alix"));
        let gus = store.create_node(&["Person"]);
        // Edge 0 has the ID of node 0 (Alix); edge 2 has no node of its ID.
        let first = store.create_edge(alix, gus, "KNOWS");
        store.set_edge_property(first, "since", Value::Int64(2010));
        store.create_edge(gus, alix, "KNOWS");
        let third = store.create_edge(alix, alix, "KNOWS");
        store.set_edge_property(third, "w", Value::Int64(3));

        let eval = |column: ValueVector, function: &str| {
            let predicate = ExpressionPredicate::new(
                FilterExpression::FunctionCall {
                    function: BuiltinFunction::from_name(function).unwrap(),
                    args: vec![FilterExpression::Variable("r".to_string())],
                },
                HashMap::from([("r".to_string(), 0)]),
                Arc::clone(&store) as Arc<dyn GraphStore>,
                ReadView::latest(),
            );
            predicate.eval(&DataChunk::new(vec![column]), 0)
        };
        let keys = |names: &[&str]| {
            Some(Value::List(
                names
                    .iter()
                    .map(|name| Value::from(*name))
                    .collect::<Vec<_>>()
                    .into(),
            ))
        };

        let mut typed = ValueVector::with_capacity(LogicalType::Edge, 1);
        typed.push_edge_id(first);
        assert_eq!(eval(typed.clone(), "keys"), keys(&["since"]));
        assert_eq!(
            eval(typed.clone(), "property_values"),
            Some(Value::List(vec![Value::Int64(2010)].into()))
        );
        let Some(Value::Map(map)) = eval(typed, "properties") else {
            panic!("expected a map");
        };
        assert_eq!(
            map.get(&PropertyKey::new("since")),
            Some(&Value::Int64(2010))
        );
        assert_eq!(map.len(), 1);

        // An integer in a column not typed as edges is a value, never the id
        // of edge 2: it has no keys.
        let mut untyped = ValueVector::with_capacity(LogicalType::Any, 1);
        untyped.push_value(Value::Int64(i64::try_from(third.as_u64()).unwrap()));
        assert_eq!(eval(untyped, "keys"), None);

        let mut node = ValueVector::with_capacity(LogicalType::Node, 1);
        node.push_node_id(alix);
        assert_eq!(eval(node, "keys"), keys(&["name"]));
    }

    #[test]
    fn test_text_match_function() {
        let (store, n1, n2) = setup_store_with_text_index();

        // Build a chunk with two rows
        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(n1);
        builder.advance_row();
        builder.column_mut(0).unwrap().push_node_id(n2);
        builder.advance_row();
        let chunk = builder.finish();

        let mut variable_columns = HashMap::new();
        variable_columns.insert("doc".to_string(), 0);

        // text_match(doc.body, "rust") = true/false
        let predicate = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("text_match").unwrap(),
                args: vec![
                    FilterExpression::Property {
                        variable: "doc".to_string(),
                        property: "body".to_string(),
                    },
                    FilterExpression::Literal(Value::String("rust".into())),
                ],
            },
            variable_columns,
            store as Arc<dyn GraphStore>,
            ReadView::latest(),
        );

        // n1 contains "rust" — text_match should return Bool(true) → evaluates to true
        assert!(
            predicate.evaluate(&chunk, 0).unwrap(),
            "n1 should match 'rust'"
        );
        // n2 does not contain "rust" — text_match should return Bool(false)
        assert!(
            !predicate.evaluate(&chunk, 1).unwrap(),
            "n2 should not match 'rust'"
        );
    }

    #[test]
    fn test_text_score_wrong_arg_count_returns_none() {
        let store = Arc::new(RowGroupStore::new());
        let builder = DataChunkBuilder::new(&[LogicalType::Node]);
        let chunk = builder.finish();
        let variable_columns = HashMap::new();

        // text_score with wrong number of args should return None (evaluate = false)
        let predicate = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("text_score").unwrap(),
                args: vec![FilterExpression::Literal(Value::String("only_one".into()))],
            },
            variable_columns,
            store as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        assert!(!predicate.evaluate(&chunk, 0).unwrap());
    }

    #[test]
    fn test_text_score_no_index_returns_none() {
        // Node has a label but no text index for that label+property
        let store = Arc::new(RowGroupStore::new());
        let n1 = store.create_node(&["Article"]);
        store.set_node_property(n1, "body", Value::String("rust graph database".into()));
        // No text index added

        let mut builder = DataChunkBuilder::new(&[LogicalType::Node]);
        builder.column_mut(0).unwrap().push_node_id(n1);
        builder.advance_row();
        let chunk = builder.finish();

        let mut variable_columns = HashMap::new();
        variable_columns.insert("doc".to_string(), 0);

        let predicate = ExpressionPredicate::new(
            FilterExpression::FunctionCall {
                function: BuiltinFunction::from_name("text_score").unwrap(),
                args: vec![
                    FilterExpression::Property {
                        variable: "doc".to_string(),
                        property: "body".to_string(),
                    },
                    FilterExpression::Literal(Value::String("rust".into())),
                ],
            },
            variable_columns,
            store as Arc<dyn GraphStore>,
            ReadView::latest(),
        );
        // No index → score_text returns None → eval returns None → evaluate returns false
        assert!(!predicate.evaluate(&chunk, 0).unwrap());
    }
}
