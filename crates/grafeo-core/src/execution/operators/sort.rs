//! Sort operator for ordering results.
//!
//! This module provides:
//! - `SortOperator`: Orders results by one or more columns

use std::cmp::Ordering;

use grafeo_common::types::TemporalComparison;

use super::value_utils::compare_sort_values_under;
use super::{Operator, OperatorError, OperatorResult};
use crate::execution::DataChunk;
use crate::execution::chunk::{ColumnTypes, DataChunkBuilder};

/// Sort direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SortDirection {
    /// Ascending order (smallest first).
    Ascending,
    /// Descending order (largest first).
    Descending,
}

/// Where nulls go, in either sort direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NullOrder {
    /// Nulls come first.
    NullsFirst,
    /// Nulls come last.
    NullsLast,
}

/// A sort key specification.
#[derive(Debug, Clone)]
pub struct SortKey {
    /// Column index to sort by.
    pub column: usize,
    /// Sort direction.
    pub direction: SortDirection,
    /// Null ordering.
    pub null_order: NullOrder,
}

impl SortKey {
    /// Creates a new sort key with ascending order, nulls last.
    pub fn ascending(column: usize) -> Self {
        Self {
            column,
            direction: SortDirection::Ascending,
            null_order: NullOrder::NullsLast,
        }
    }

    /// Creates a new sort key with descending order, nulls first: null sorts
    /// as the largest value, as in openCypher.
    pub fn descending(column: usize) -> Self {
        Self {
            column,
            direction: SortDirection::Descending,
            null_order: NullOrder::NullsFirst,
        }
    }

    /// Sets the null ordering.
    pub fn with_null_order(mut self, null_order: NullOrder) -> Self {
        self.null_order = null_order;
        self
    }
}

/// A row reference for sorting.
#[derive(Debug, Clone)]
struct SortRow {
    /// Index of the chunk this row belongs to.
    chunk_index: usize,
    /// Row index within the chunk.
    row_index: usize,
}

/// Sort operator.
///
/// Materializes all input and sorts by the specified keys. The rows keep
/// their columns' types and values.
pub struct SortOperator {
    /// Child operator.
    child: Box<dyn Operator>,
    /// Sort keys.
    sort_keys: Vec<SortKey>,
    /// The column types of the materialized chunks.
    column_types: ColumnTypes,
    /// How many leading columns the sort returns, when the trailing ones are
    /// sort keys added only to sort by (see [`with_output_width`](Self::with_output_width)).
    output_width: Option<usize>,
    /// Materialized chunks.
    chunks: Vec<DataChunk>,
    /// Sorted row references.
    sorted_rows: Vec<SortRow>,
    /// Whether sorting is complete.
    sort_complete: bool,
    /// Current position in output.
    output_position: usize,
    /// How the sort keys read a local datetime against a zoned one (see
    /// [`TemporalComparison::normalize`]); `TypesApart` reads every value
    /// as itself.
    temporal: TemporalComparison,
    /// What it holds under the statement's memory, captured at construction
    /// (see [`capture`](crate::execution::memory::capture)); it counts nothing
    /// outside a budgeted statement. Past the query memory limit or the memory limit it goes on
    /// in the spilling sort of [`with_spill_fallback`](Self::with_spill_fallback), or without one
    /// fails with `GRAFEO-S001`.
    memory: crate::execution::memory::OperatorMemory,
    /// The statement's memory, for the spilling sort it goes on in; `None` fails instead.
    #[cfg(feature = "spill")]
    spill: Option<crate::execution::memory::OperatorMemoryContext>,
    /// The rows of that sort, once it went on in one.
    #[cfg(feature = "spill")]
    spilled: Option<super::push::SpilledRows>,
    /// The most rows of a chunk it hands on.
    chunk_rows: usize,
}

impl SortOperator {
    /// Creates a new sort operator.
    pub fn new(child: Box<dyn Operator>, sort_keys: Vec<SortKey>) -> Self {
        Self {
            child,
            sort_keys,
            column_types: ColumnTypes::default(),
            output_width: None,
            chunks: Vec::new(),
            sorted_rows: Vec::new(),
            sort_complete: false,
            output_position: 0,
            temporal: TemporalComparison::TypesApart,
            memory: crate::execution::memory::capture(),
            #[cfg(feature = "spill")]
            spill: None,
            #[cfg(feature = "spill")]
            spilled: None,
            chunk_rows: crate::execution::chunk::default_chunk_rows(),
        }
    }

    /// The operator going on in a spilling sort under `ctx` once the statement's memory refuses
    /// its rows: those it holds, in the order they came, then the rest of its input. Without a
    /// spill manager in `ctx` it fails there, as without this. A run after
    /// [`reset`](Operator::reset) starts in memory again and can go on in a new spilling sort.
    #[cfg(feature = "spill")]
    #[must_use]
    pub fn with_spill_fallback(
        mut self,
        ctx: crate::execution::memory::OperatorMemoryContext,
    ) -> Self {
        self.spill = ctx.spill_manager().is_some().then_some(ctx);
        self
    }

    /// The operator with `temporal` as the reading of its sort keys (the
    /// statement's `<`). The rows keep their values.
    #[must_use]
    pub fn with_temporal(mut self, temporal: TemporalComparison) -> Self {
        self.temporal = temporal;
        self
    }

    /// How the sort keys read temporal values (see [`Self::with_temporal`]).
    #[must_use]
    pub fn temporal(&self) -> TemporalComparison {
        self.temporal
    }

    /// Returns only the first `width` columns of each row: the columns after
    /// them hold sort keys the planner added to sort by, such as `x.age` for
    /// `RETURN a AS x ORDER BY x.age`, and are not part of the result.
    #[must_use]
    pub fn with_output_width(mut self, width: usize) -> Self {
        self.output_width = Some(width);
        self
    }

    /// How many leading columns each output row keeps, when the sort drops
    /// trailing sort-key columns.
    #[must_use]
    pub fn output_width(&self) -> Option<usize> {
        self.output_width
    }

    /// Decomposes this operator into its child, sort keys and output width for
    /// push-based conversion.
    pub fn into_parts(self) -> (Box<dyn Operator>, Vec<SortKey>, Option<usize>) {
        (self.child, self.sort_keys, self.output_width)
    }

    /// Materializes and sorts the input.
    fn sort(&mut self) -> Result<(), OperatorError> {
        // Materialize all input
        while let Some(chunk) = self.child.next()? {
            crate::execution::deadline::check()?;
            // The chunk and its row references, against the statement's
            // memory: a chunk at a time, a compare within the grant.
            let counted = self.memory.add_with(|| held_bytes(&chunk));
            #[cfg(feature = "spill")]
            if let Err(error) = &counted
                && super::top_k::is_memory_refusal(error)
                && let Some(ctx) = self.spill.clone()
            {
                return self.spill_the_rest(chunk, ctx);
            }
            counted?;
            let chunk_idx = self.chunks.len();
            for row_idx in chunk.selected_indices() {
                self.sorted_rows.push(SortRow {
                    chunk_index: chunk_idx,
                    row_index: row_idx,
                });
            }
            self.column_types.add(&chunk);
            self.chunks.push(chunk);
        }

        // Sort the row references
        let chunks = &self.chunks;
        let sort_keys = &self.sort_keys;
        let temporal = self.temporal;

        self.sorted_rows.sort_by(|a, b| {
            for key in sort_keys {
                let chunk_a = &chunks[a.chunk_index];
                let chunk_b = &chunks[b.chunk_index];

                let val_a = chunk_a
                    .column(key.column)
                    .and_then(|c| c.kept_value(a.row_index));
                let val_b = chunk_b
                    .column(key.column)
                    .and_then(|c| c.kept_value(b.row_index));

                let cmp = compare_sort_values_under(
                    val_a.as_ref(),
                    val_b.as_ref(),
                    key.direction,
                    key.null_order,
                    temporal,
                );

                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
            Ordering::Equal
        });

        self.sort_complete = true;
        Ok(())
    }

    /// Goes on in the spilling sort: the chunks it holds, in the order they came, then `refused`,
    /// which the statement's memory had no room for, and the rest of the input.
    #[cfg(feature = "spill")]
    fn spill_the_rest(
        &mut self,
        refused: DataChunk,
        ctx: crate::execution::memory::OperatorMemoryContext,
    ) -> Result<(), OperatorError> {
        let keys = (self.sort_keys.iter())
            .map(crate::execution::pipeline_convert::convert_sort_key)
            .collect();
        let mut sort = super::push::SpillableSortPushOperator::with_memory_context(keys, ctx)
            .with_temporal(self.temporal);
        if let Some(width) = self.output_width {
            sort = sort.with_output_width(width);
        }
        self.sorted_rows = Vec::new();
        let chunks = std::mem::take(&mut self.chunks);
        let mut held: usize = chunks.iter().map(held_bytes).sum();
        for chunk in chunks {
            crate::execution::deadline::check()?;
            // The room of each chunk goes to the rows the sort makes of it: with all of it kept,
            // the sort would write every chunk as a run of its own.
            held -= held_bytes(&chunk);
            self.memory.lower(held);
            self.memory.trim_to(held);
            sort.add(chunk)?;
        }
        self.memory.release();
        sort.add(refused)?;
        while let Some(chunk) = self.child.next()? {
            crate::execution::deadline::check()?;
            sort.add(chunk)?;
        }
        self.spilled = sort.into_rows()?;
        self.sort_complete = true;
        Ok(())
    }
}

/// What the sort holds of `chunk`: the chunk and its row references.
fn held_bytes(chunk: &DataChunk) -> usize {
    crate::execution::memory::chunk_bytes(chunk)
        + chunk.row_count() * std::mem::size_of::<SortRow>()
}

impl Operator for SortOperator {
    fn next(&mut self) -> OperatorResult {
        if !self.sort_complete {
            self.sort()?;
        }
        #[cfg(feature = "spill")]
        if let Some(spilled) = &mut self.spilled {
            return spilled.next();
        }

        if self.output_position >= self.sorted_rows.len() {
            return Ok(None);
        }

        let types = self.column_types.types();
        let width = self
            .output_width
            .map_or(types.len(), |width| width.min(types.len()));
        let mut builder = DataChunkBuilder::with_capacity(&types[..width], self.chunk_rows);

        while self.output_position < self.sorted_rows.len() && !builder.is_full() {
            let row_ref = &self.sorted_rows[self.output_position];
            let source_chunk = &self.chunks[row_ref.chunk_index];

            // Copy the returned columns
            for col_idx in 0..width.min(source_chunk.column_count()) {
                if let (Some(src_col), Some(dst_col)) =
                    (source_chunk.column(col_idx), builder.column_mut(col_idx))
                {
                    src_col.copy_row_to(row_ref.row_index, dst_col);
                }
            }

            grafeo_common::work::count(grafeo_common::work::Work::ColumnCopied, width as u64);
            builder.advance_row();
            self.output_position += 1;
        }

        if builder.row_count() > 0 {
            Ok(Some(builder.finish()))
        } else {
            Ok(None)
        }
    }

    fn reset(&mut self) {
        self.child.reset();
        self.column_types = ColumnTypes::default();
        self.chunks.clear();
        self.sorted_rows.clear();
        self.sort_complete = false;
        #[cfg(feature = "spill")]
        {
            self.spilled = None;
        }
        self.output_position = 0;
        // The materialized chunks went; the grant goes with them.
        self.memory.clear();
    }

    fn name(&self) -> &'static str {
        "Sort"
    }

    #[cfg(feature = "spill")]
    fn profile_note(&self) -> Option<String> {
        self.spilled.as_ref()?.note()
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::chunk::DataChunkBuilder;
    use grafeo_common::types::{LogicalType, Value};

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

    fn create_unsorted_chunk() -> DataChunk {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::String]);

        let data = [(3i64, "cherry"), (1, "apple"), (4, "date"), (2, "banana")];

        for (num, text) in data {
            builder.column_mut(0).unwrap().push_int64(num);
            builder.column_mut(1).unwrap().push_string(text);
            builder.advance_row();
        }

        builder.finish()
    }

    #[test]
    fn test_sort_ascending() {
        let mock = MockOperator::new(vec![create_unsorted_chunk()]);

        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                let num = chunk.column(0).unwrap().get_int64(row).unwrap();
                let text = chunk
                    .column(1)
                    .unwrap()
                    .get_string(row)
                    .unwrap()
                    .to_string();
                results.push((num, text));
            }
        }

        assert_eq!(
            results,
            vec![
                (1, "apple".to_string()),
                (2, "banana".to_string()),
                (3, "cherry".to_string()),
                (4, "date".to_string()),
            ]
        );
    }

    /// Values of different types sort in one order (maps and lists, strings,
    /// booleans, numbers), and nulls go where the key says, in either
    /// direction: last ascending and first descending unless it says otherwise.
    #[test]
    fn mixed_values_sort_in_one_order_with_nulls_where_the_key_says() {
        let input = || {
            let mut builder = DataChunkBuilder::new(&[LogicalType::Any]);
            for value in [
                Value::Int64(3),
                Value::String("a".into()),
                Value::Float64(2.5),
                Value::Null,
                Value::Bool(true),
                Value::List(vec![Value::Int64(1)].into()),
            ] {
                builder.column_mut(0).unwrap().push_value(value);
                builder.advance_row();
            }
            MockOperator::new(vec![builder.finish()])
        };
        let sorted = |key: SortKey| {
            let mut sort = SortOperator::new(Box::new(input()), vec![key]);
            let mut out = Vec::new();
            while let Some(chunk) = sort.next().unwrap() {
                for row in chunk.selected_indices() {
                    out.push(chunk.column(0).unwrap().get_value(row).unwrap().to_string());
                }
            }
            out
        };

        assert_eq!(
            sorted(SortKey::ascending(0)),
            ["[1]", "\"a\"", "true", "2.5", "3", "NULL"]
        );
        assert_eq!(
            sorted(SortKey::descending(0)),
            ["NULL", "3", "2.5", "true", "\"a\"", "[1]"]
        );
        assert_eq!(
            sorted(SortKey::descending(0).with_null_order(NullOrder::NullsLast)),
            ["3", "2.5", "true", "\"a\"", "[1]", "NULL"]
        );
        assert_eq!(
            sorted(SortKey::ascending(0).with_null_order(NullOrder::NullsFirst)),
            ["NULL", "[1]", "\"a\"", "true", "2.5", "3"]
        );
    }

    #[test]
    fn test_sort_descending() {
        let mock = MockOperator::new(vec![create_unsorted_chunk()]);

        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::descending(0)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                let num = chunk.column(0).unwrap().get_int64(row).unwrap();
                results.push(num);
            }
        }

        assert_eq!(results, vec![4, 3, 2, 1]);
    }

    #[test]
    fn test_sort_by_string() {
        let mock = MockOperator::new(vec![create_unsorted_chunk()]);

        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(1)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                let text = chunk
                    .column(1)
                    .unwrap()
                    .get_string(row)
                    .unwrap()
                    .to_string();
                results.push(text);
            }
        }

        assert_eq!(
            results,
            vec![
                "apple".to_string(),
                "banana".to_string(),
                "cherry".to_string(),
                "date".to_string(),
            ]
        );
    }

    #[test]
    fn test_sort_empty_input() {
        let mock = MockOperator::new(vec![]);

        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        assert!(sort.next().unwrap().is_none());
    }

    #[test]
    fn test_sort_already_sorted() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for v in [1i64, 2, 3, 4] {
            builder.column_mut(0).unwrap().push_int64(v);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock = MockOperator::new(vec![chunk]);
        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                results.push(chunk.column(0).unwrap().get_int64(row).unwrap());
            }
        }

        assert_eq!(results, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_sort_duplicate_values() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for v in [3i64, 1, 3, 2, 1] {
            builder.column_mut(0).unwrap().push_int64(v);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock = MockOperator::new(vec![chunk]);
        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                results.push(chunk.column(0).unwrap().get_int64(row).unwrap());
            }
        }

        assert_eq!(results, vec![1, 1, 2, 3, 3]);
    }

    #[test]
    fn test_sort_multi_key() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::String, LogicalType::Int64]);
        let data = [("b", 2i64), ("a", 3), ("b", 1), ("a", 1)];
        for (s, n) in data {
            builder.column_mut(0).unwrap().push_string(s);
            builder.column_mut(1).unwrap().push_int64(n);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock = MockOperator::new(vec![chunk]);
        let mut sort = SortOperator::new(
            Box::new(mock),
            vec![SortKey::ascending(0), SortKey::ascending(1)],
        );

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                let s = chunk
                    .column(0)
                    .unwrap()
                    .get_string(row)
                    .unwrap()
                    .to_string();
                let n = chunk.column(1).unwrap().get_int64(row).unwrap();
                results.push((s, n));
            }
        }

        assert_eq!(
            results,
            vec![
                ("a".to_string(), 1),
                ("a".to_string(), 3),
                ("b".to_string(), 1),
                ("b".to_string(), 2),
            ]
        );
    }

    #[test]
    fn test_sort_multiple_chunks() {
        // Two separate chunks that get merged during sort
        let mut b1 = DataChunkBuilder::new(&[LogicalType::Int64]);
        b1.column_mut(0).unwrap().push_int64(5);
        b1.advance_row();
        b1.column_mut(0).unwrap().push_int64(1);
        b1.advance_row();
        let chunk1 = b1.finish();

        let mut b2 = DataChunkBuilder::new(&[LogicalType::Int64]);
        b2.column_mut(0).unwrap().push_int64(3);
        b2.advance_row();
        b2.column_mut(0).unwrap().push_int64(2);
        b2.advance_row();
        let chunk2 = b2.finish();

        let mock = MockOperator::new(vec![chunk1, chunk2]);
        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                results.push(chunk.column(0).unwrap().get_int64(row).unwrap());
            }
        }

        assert_eq!(results, vec![1, 2, 3, 5]);
    }

    #[test]
    fn test_sort_reverse_sorted() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        for v in [4i64, 3, 2, 1] {
            builder.column_mut(0).unwrap().push_int64(v);
            builder.advance_row();
        }
        let chunk = builder.finish();

        let mock = MockOperator::new(vec![chunk]);
        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        let mut results = Vec::new();
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                results.push(chunk.column(0).unwrap().get_int64(row).unwrap());
            }
        }

        assert_eq!(results, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_sort_single_row() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
        builder.column_mut(0).unwrap().push_int64(42);
        builder.advance_row();
        let chunk = builder.finish();

        let mock = MockOperator::new(vec![chunk]);
        let mut sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);

        let mut count = 0;
        while let Some(chunk) = sort.next().unwrap() {
            for row in chunk.selected_indices() {
                assert_eq!(chunk.column(0).unwrap().get_int64(row), Some(42));
                count += 1;
            }
        }
        assert_eq!(count, 1);
    }

    #[test]
    fn test_sort_name() {
        let mock = MockOperator::new(vec![]);
        let sort = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);
        assert_eq!(sort.name(), "Sort");
    }

    #[test]
    fn test_sort_into_any() {
        let mock = MockOperator::new(vec![]);
        let op = SortOperator::new(Box::new(mock), vec![SortKey::ascending(0)]);
        let any = Box::new(op).into_any();
        assert!(any.downcast::<SortOperator>().is_ok());
    }

    #[test]
    fn test_sort_into_parts() {
        let mock = MockOperator::new(vec![]);
        let op = SortOperator::new(
            Box::new(mock),
            vec![SortKey::ascending(0), SortKey::descending(1)],
        );
        let (mut child, sort_keys, output_width) = op.into_parts();
        assert_eq!(output_width, None);
        assert_eq!(sort_keys.len(), 2);
        assert_eq!(sort_keys[0].column, 0);
        assert_eq!(sort_keys[1].column, 1);
        assert!(child.next().unwrap().is_none());
    }

    /// A sort with an output width returns the leading columns only, in the
    /// sorted order and with their types: the trailing ones were sort keys.
    #[test]
    fn output_width_drops_the_sort_key_columns() {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Edge, LogicalType::Int64]);
        for (id, key) in [(7_u64, 3_i64), (8, 1), (9, 2)] {
            builder
                .column_mut(0)
                .unwrap()
                .push_edge_id(grafeo_common::types::EdgeId::new(id));
            builder.column_mut(1).unwrap().push_int64(key);
            builder.advance_row();
        }
        let mock = MockOperator::new(vec![builder.finish()]);
        let mut sort =
            SortOperator::new(Box::new(mock), vec![SortKey::ascending(1)]).with_output_width(1);
        assert_eq!(sort.output_width(), Some(1));

        let chunk = sort.next().unwrap().unwrap();
        assert_eq!(chunk.column_count(), 1);
        let edges = chunk.column(0).unwrap();
        assert_eq!(edges.data_type(), &LogicalType::Edge);
        let ids: Vec<u64> = chunk
            .selected_indices()
            .map(|row| edges.get_edge_id(row).unwrap().as_u64())
            .collect();
        assert_eq!(ids, [8, 9, 7]);
    }
}
