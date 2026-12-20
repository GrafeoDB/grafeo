//! Distinct operator for removing duplicate rows.
//!
//! This module provides:
//! - `DistinctOperator`: Removes duplicate rows based on all or specified columns

use grafeo_common::types::TemporalComparison;
use grafeo_common::utils::hash::FxHashSet as HashSet;

use grafeo_common::types::{NodeId, Value};

use super::accumulator::RowKey;
use super::{Operator, OperatorResult};
use crate::execution::chunk::{DataChunk, DataChunkBuilder};

/// Distinct operator.
///
/// Removes duplicate rows from the input. Can operate on all columns or a
/// subset. The rows it keeps keep their columns' types and values.
pub struct DistinctOperator {
    /// Child operator.
    child: Box<dyn Operator>,
    /// Columns to consider for uniqueness (None = all columns).
    distinct_columns: Option<Vec<usize>>,
    /// The keys seen.
    seen: SeenKeys,
    /// How the keys read a local datetime against a zoned one (see
    /// [`TemporalComparison::normalize`]); `TypesApart` reads every value
    /// as itself.
    temporal: TemporalComparison,
    /// What it holds under the statement's memory, captured at construction
    /// (see [`capture`](crate::execution::memory::capture)); it counts nothing
    /// outside a budgeted statement. It cannot spill: past the query memory limit or the
    /// memory limit it fails with `GRAFEO-S001`.
    memory: crate::execution::memory::OperatorMemory,
    /// What the seen keys' values hold on the heap (strings, lists), counted
    /// as they are kept.
    seen_heap: usize,
    /// How many columns wide the keys were when last counted.
    width: usize,
}

impl DistinctOperator {
    /// Creates a new distinct operator that considers all columns.
    pub fn new(child: Box<dyn Operator>) -> Self {
        Self {
            child,
            distinct_columns: None,
            seen: SeenKeys::default(),
            temporal: TemporalComparison::TypesApart,
            memory: crate::execution::memory::capture(),
            seen_heap: 0,
            width: 0,
        }
    }

    /// The operator with `temporal` as the reading of its keys (the
    /// statement's `=`).
    #[must_use]
    pub fn with_temporal(mut self, temporal: TemporalComparison) -> Self {
        self.temporal = temporal;
        self
    }

    /// How the keys read temporal values (see [`Self::with_temporal`]).
    #[must_use]
    pub fn temporal(&self) -> TemporalComparison {
        self.temporal
    }

    /// Counts the seen keys' table and what their values hold on the heap
    /// against the statement's memory (a chunk at a time; a compare within
    /// the grant), for keys `width` columns wide.
    fn count_seen(&mut self, width: usize) -> Result<(), super::OperatorError> {
        self.width = width;
        self.memory
            .set(self.seen.bytes(width).saturating_add(self.seen_heap))
    }

    /// Decomposes this operator for push-based conversion.
    pub fn into_parts(self) -> (Box<dyn Operator>, Option<Vec<usize>>) {
        (self.child, self.distinct_columns)
    }

    /// Creates a distinct operator that considers only specified columns.
    pub fn on_columns(child: Box<dyn Operator>, columns: Vec<usize>) -> Self {
        Self {
            child,
            distinct_columns: Some(columns),
            seen: SeenKeys::default(),
            temporal: TemporalComparison::TypesApart,
            memory: crate::execution::memory::capture(),
            seen_heap: 0,
            width: 0,
        }
    }
}

/// What a table of `capacity` seen keys `width` columns wide holds, about:
/// the key and its values per slot.
pub(crate) fn seen_bytes(capacity: usize, width: usize) -> usize {
    capacity
        .saturating_mul(std::mem::size_of::<RowKey>() + 1 + width * std::mem::size_of::<Value>())
}

/// The fewest keys a cleared table keeps room for: a row of no keys does not drop the table.
const KEPT_ROOM: usize = 16;

/// The keys a distinct has seen. A key of one column of node ids keeps the ids (#789); any other
/// key keeps the keys of the rows' values, and a chunk whose key column holds other values turns
/// the ids into theirs (node references), once.
#[derive(Debug)]
pub(crate) enum SeenKeys {
    /// The node ids seen, and whether a null was.
    Nodes { ids: HashSet<NodeId>, null: bool },
    /// The keys of the rows' values.
    Rows(HashSet<RowKey>),
}

impl Default for SeenKeys {
    fn default() -> Self {
        Self::Nodes {
            ids: HashSet::default(),
            null: false,
        }
    }
}

impl SeenKeys {
    /// Keeps the keys of `chunk`'s selected rows on `columns` (all when `None`), read as
    /// `temporal` reads them, and returns the rows whose key is new, in order.
    pub(crate) fn new_rows(
        &mut self,
        chunk: &DataChunk,
        columns: Option<&[usize]>,
        temporal: TemporalComparison,
    ) -> Vec<usize> {
        let mut new = Vec::new();
        let column = match columns {
            Some(&[column]) => chunk.column(column),
            None if chunk.column_count() == 1 => chunk.column(0),
            _ => None,
        }
        .filter(|column| column.as_node_id_slice().is_some());
        if let (Self::Nodes { ids, null }, Some(column)) = (&mut *self, column) {
            for row in chunk.selected_indices() {
                let fresh = match column.get_node_id(row) {
                    Some(id) => ids.insert(id),
                    None => !std::mem::replace(null, true),
                };
                if fresh {
                    new.push(row);
                }
            }
            return new;
        }
        let seen = self.rows(temporal);
        for row in chunk.selected_indices() {
            let key = match columns {
                Some(columns) => RowKey::from_row(chunk, row, columns, temporal),
                None => RowKey::from_all_columns(chunk, row, temporal),
            };
            if seen.insert(key) {
                new.push(row);
            }
        }
        new
    }

    /// The keys of the rows' values, the ids seen so far turned into theirs.
    fn rows(&mut self, temporal: TemporalComparison) -> &mut HashSet<RowKey> {
        if let Self::Nodes { ids, null } = self {
            let mut rows = HashSet::default();
            rows.reserve(ids.len() + usize::from(*null));
            for id in ids.drain() {
                rows.insert(RowKey::of_under(&[Value::NodeRef(id)], temporal));
            }
            if *null {
                rows.insert(RowKey::of_under(&[Value::Null], temporal));
            }
            *self = Self::Rows(rows);
        }
        match self {
            Self::Rows(rows) => rows,
            Self::Nodes { .. } => unreachable!("the ids were turned into keys of values above"),
        }
    }

    /// Forgets the keys it has seen and keeps its table, in its form, with room for twice as
    /// many keys as it held (at least [`KEPT_ROOM`]): rows of about one size reuse the table, and
    /// the room one large row grew goes at the reset after the next row.
    pub(crate) fn clear(&mut self) {
        let room = (2 * self.len()).max(KEPT_ROOM);
        match self {
            Self::Nodes { ids, null } => {
                ids.clear();
                ids.shrink_to(room);
                *null = false;
            }
            Self::Rows(rows) => {
                rows.clear();
                rows.shrink_to(room);
            }
        }
    }

    /// How many distinct keys it has seen.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Nodes { ids, null } => ids.len() + usize::from(*null),
            Self::Rows(rows) => rows.len(),
        }
    }

    /// What its table holds, about, for keys `width` columns wide: an id and its control byte
    /// per slot, or a key and its values.
    pub(crate) fn bytes(&self, width: usize) -> usize {
        match self {
            Self::Nodes { ids, .. } => ids
                .capacity()
                .saturating_mul(std::mem::size_of::<NodeId>() + 1),
            Self::Rows(rows) => seen_bytes(rows.capacity(), width),
        }
    }
}

impl Operator for DistinctOperator {
    fn next(&mut self) -> OperatorResult {
        loop {
            crate::execution::deadline::check()?;
            let Some(chunk) = self.child.next()? else {
                return Ok(None);
            };

            // Sized by the chunk: at most its rows are new, and a chunk of a few
            // rows (a projection split by row type) allocates for a few.
            let mut builder =
                DataChunkBuilder::with_capacity(&chunk.column_types(), chunk.row_count());
            // The key columns that hold heap memory, picked once per chunk
            // (none when the operator counts nothing, or every key is flat).
            let heap = crate::execution::memory::HeapColumns::counted(
                &self.memory,
                &chunk,
                self.distinct_columns.as_deref(),
            );

            // Rows whose values are the same values (`3` and `3.0`, two NaN, paths with the
            // same nodes and edges) are duplicates.
            let new_rows =
                self.seen
                    .new_rows(&chunk, self.distinct_columns.as_deref(), self.temporal);
            for row in new_rows {
                if !heap.is_empty() {
                    self.seen_heap = self.seen_heap.saturating_add(heap.row_bytes(row));
                }
                for col_idx in 0..chunk.column_count() {
                    if let (Some(src_col), Some(dst_col)) =
                        (chunk.column(col_idx), builder.column_mut(col_idx))
                    {
                        if let Some(value) = src_col.get_value(row) {
                            dst_col.push_value(value);
                        } else {
                            dst_col.push_value(Value::Null);
                        }
                    }
                }
                builder.advance_row();
            }

            self.count_seen(
                self.distinct_columns
                    .as_ref()
                    .map_or(chunk.column_count(), Vec::len),
            )?;
            if builder.row_count() > 0 {
                return Ok(Some(builder.finish()));
            }
            // If no unique rows in this chunk, continue to next
        }
    }

    fn reset(&mut self) {
        self.child.reset();
        // The next row (of an Apply) is a set of its own, in the table this one grew.
        self.seen.clear();
        self.seen_heap = 0;
        let kept = self.seen.bytes(self.width).min(self.memory.bytes());
        self.memory.lower(kept);
    }

    fn name(&self) -> &'static str {
        "Distinct"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::DataChunk;
    use crate::execution::chunk::DataChunkBuilder;
    use crate::execution::vector::ValueVector;
    use grafeo_common::types::LogicalType;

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

    fn create_chunk_with_duplicates() -> DataChunk {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::String]);

        let data = [
            (1i64, "a"),
            (2, "b"),
            (1, "a"), // Duplicate
            (3, "c"),
            (2, "b"), // Duplicate
            (1, "a"), // Duplicate
        ];

        for (num, text) in data {
            builder.column_mut(0).unwrap().push_int64(num);
            builder.column_mut(1).unwrap().push_string(text);
            builder.advance_row();
        }

        builder.finish()
    }

    #[test]
    fn test_distinct_all_columns() {
        let mock = MockOperator::new(vec![create_chunk_with_duplicates()]);

        let mut distinct = DistinctOperator::new(Box::new(mock));

        let mut results = Vec::new();
        while let Some(chunk) = distinct.next().unwrap() {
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

        // Should have 3 unique rows
        assert_eq!(results.len(), 3);

        // Sort for consistent comparison
        results.sort();
        assert_eq!(
            results,
            vec![
                (1, "a".to_string()),
                (2, "b".to_string()),
                (3, "c".to_string()),
            ]
        );
    }

    #[test]
    fn test_distinct_single_column() {
        let mock = MockOperator::new(vec![create_chunk_with_duplicates()]);

        let mut distinct = DistinctOperator::on_columns(Box::new(mock), vec![0]);

        let mut results = Vec::new();
        while let Some(chunk) = distinct.next().unwrap() {
            for row in chunk.selected_indices() {
                let num = chunk.column(0).unwrap().get_int64(row).unwrap();
                results.push(num);
            }
        }

        // Should have 3 unique values in column 0
        results.sort_unstable();
        assert_eq!(results, vec![1, 2, 3]);
    }

    #[test]
    fn test_distinct_across_chunks() {
        // Create two chunks with overlapping values
        let mut builder1 = DataChunkBuilder::new(&[LogicalType::Int64]);
        for i in [1, 2, 3] {
            builder1.column_mut(0).unwrap().push_int64(i);
            builder1.advance_row();
        }

        let mut builder2 = DataChunkBuilder::new(&[LogicalType::Int64]);
        for i in [2, 3, 4] {
            builder2.column_mut(0).unwrap().push_int64(i);
            builder2.advance_row();
        }

        let mock = MockOperator::new(vec![builder1.finish(), builder2.finish()]);

        let mut distinct = DistinctOperator::new(Box::new(mock));

        let mut results = Vec::new();
        while let Some(chunk) = distinct.next().unwrap() {
            for row in chunk.selected_indices() {
                let num = chunk.column(0).unwrap().get_int64(row).unwrap();
                results.push(num);
            }
        }

        // Should have 4 unique values: 1, 2, 3, 4
        results.sort_unstable();
        assert_eq!(results, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_distinct_into_any() {
        let mock = MockOperator::new(vec![]);
        let op = DistinctOperator::new(Box::new(mock));
        let any = Box::new(op).into_any();
        assert!(any.downcast::<DistinctOperator>().is_ok());
    }

    #[test]
    fn test_distinct_into_parts() {
        let mock = MockOperator::new(vec![]);
        let op = DistinctOperator::on_columns(Box::new(mock), vec![0, 2]);
        let (mut child, distinct_columns) = op.into_parts();
        assert_eq!(distinct_columns, Some(vec![0, 2]));
        assert!(child.next().unwrap().is_none());
    }

    #[test]
    fn test_distinct_into_parts_all_columns() {
        let mock = MockOperator::new(vec![]);
        let op = DistinctOperator::new(Box::new(mock));
        let (_child, distinct_columns) = op.into_parts();
        assert!(distinct_columns.is_none());
    }

    /// DISTINCT compares values by their identity: `3` and `3.0` are one
    /// value (the first row stays), and paths of one length are not (it took
    /// their text, `Path(2 nodes, 1 edges)`, for the path).
    #[test]
    fn distinct_rows_are_different_values() {
        let path = |middle: i64| Value::Path {
            nodes: vec![Value::Int64(1), Value::Int64(middle)].into(),
            edges: vec![Value::Int64(10 + middle)].into(),
        };
        let input = || {
            let mut builder = DataChunkBuilder::new(&[LogicalType::Any]);
            for value in [
                Value::Int64(3),
                Value::Float64(3.0),
                path(2),
                path(3),
                path(2),
            ] {
                builder.column_mut(0).unwrap().push_value(value);
                builder.advance_row();
            }
            Box::new(MockOperator::new(vec![builder.finish()]))
        };
        for mut distinct in [
            DistinctOperator::new(input()),
            DistinctOperator::on_columns(input(), vec![0]),
        ] {
            let mut values = Vec::new();
            while let Some(chunk) = distinct.next().unwrap() {
                for row in chunk.selected_indices() {
                    values.push(chunk.column(0).unwrap().get_value(row).unwrap());
                }
            }
            assert_eq!(values, [Value::Int64(3), path(2), path(3)]);
        }
    }

    /// A column of node ids, `None` for a null.
    fn node_ids(ids: &[Option<u64>]) -> ValueVector {
        let mut column = ValueVector::with_capacity(LogicalType::Node, ids.len());
        for id in ids {
            match id {
                Some(id) => column.push_node_id(grafeo_common::types::NodeId::new(*id)),
                None => column.push_value(Value::Null),
            }
        }
        column
    }

    /// A column of any values.
    fn values(values: &[Value]) -> ValueVector {
        let mut column = ValueVector::with_capacity(LogicalType::Any, values.len());
        for value in values {
            column.push_value(value.clone());
        }
        column
    }

    /// The rows the pull and the push distinct keep of `chunks` (built anew for each), on
    /// `columns` (all when `None`) under `temporal`; both must keep the same rows.
    fn kept(
        chunks: &dyn Fn() -> Vec<DataChunk>,
        columns: Option<Vec<usize>>,
        temporal: TemporalComparison,
    ) -> Vec<Vec<Value>> {
        use crate::execution::operators::DistinctPushOperator;
        use crate::execution::pipeline::PushOperator;

        let rows_of = |chunks: Vec<DataChunk>| {
            let mut rows = Vec::new();
            for chunk in chunks {
                for row in chunk.selected_indices() {
                    rows.push(
                        (0..chunk.column_count())
                            .map(|column| chunk.column(column).unwrap().get_value(row).unwrap())
                            .collect::<Vec<_>>(),
                    );
                }
            }
            rows
        };
        let input = Box::new(MockOperator::new(chunks()));
        let mut pull = match columns.clone() {
            Some(columns) => DistinctOperator::on_columns(input, columns),
            None => DistinctOperator::new(input),
        }
        .with_temporal(temporal);
        let mut pulled = Vec::new();
        while let Some(chunk) = pull.next().unwrap() {
            pulled.push(chunk);
        }
        let mut push = match columns {
            Some(columns) => DistinctPushOperator::on_columns(columns),
            None => DistinctPushOperator::new(),
        }
        .with_temporal(temporal);
        let mut sink = crate::execution::sink::CollectorSink::new();
        for chunk in chunks() {
            push.push(chunk, &mut sink).unwrap();
        }
        push.finalize(&mut sink).unwrap();
        let pulled = rows_of(pulled);
        assert_eq!(
            pulled,
            rows_of(sink.into_chunks()),
            "the pull and the push distinct differ"
        );
        pulled
    }

    const MODES: [TemporalComparison; 3] = [
        TemporalComparison::TypesApart,
        TemporalComparison::LocalAt(0),
        TemporalComparison::LocalAt(3600),
    ];

    /// A distinct on a node-id column keeps the first row of each node, across chunks, with its
    /// other columns, in every temporal mode; a node reads as its id.
    #[test]
    fn a_distinct_on_node_ids_keeps_the_first_row_of_each_node() {
        let name = |name: &str| Value::String(name.into());
        let chunks = || {
            vec![
                DataChunk::new(vec![
                    node_ids(&[Some(1), Some(2), Some(1), Some(3)]),
                    values(&[name("Alix"), name("Gus"), name("Vincent"), name("Jules")]),
                ]),
                DataChunk::new(vec![
                    node_ids(&[Some(3), Some(4), Some(2), Some(5)]),
                    values(&[name("Mia"), name("Butch"), name("Django"), name("Hans")]),
                ]),
            ]
        };
        let row = |id: i64, who: &str| vec![Value::Int64(id), name(who)];
        for temporal in MODES {
            assert_eq!(
                kept(&chunks, Some(vec![0]), temporal),
                [
                    row(1, "Alix"),
                    row(2, "Gus"),
                    row(3, "Jules"),
                    row(4, "Butch"),
                    row(5, "Hans")
                ],
                "{temporal:?}"
            );
        }
    }

    /// The nulls of a node-id column are one value: the first is kept.
    #[test]
    fn a_distinct_on_node_ids_keeps_one_null() {
        let chunks = || {
            vec![
                DataChunk::new(vec![node_ids(&[Some(1), None, Some(2), None])]),
                DataChunk::new(vec![node_ids(&[None, Some(1), Some(3)])]),
            ]
        };
        for temporal in MODES {
            for columns in [Some(vec![0]), None] {
                assert_eq!(
                    kept(&chunks, columns, temporal),
                    [
                        vec![Value::Int64(1)],
                        vec![Value::Null],
                        vec![Value::Int64(2)],
                        vec![Value::Int64(3)]
                    ],
                    "{temporal:?}"
                );
            }
        }
    }

    /// A chunk whose key column holds other values (a node reference, an integer, a string, a
    /// float) after a chunk of node ids, and node ids after it: every value seen before is a
    /// duplicate, a node by its id and by its reference being one, and an integer never a node.
    #[test]
    fn node_ids_and_other_values_in_one_column_are_one_set() {
        let node = |id: u64| Value::NodeRef(NodeId::new(id));
        let chunks = || {
            vec![
                DataChunk::new(vec![node_ids(&[Some(1), Some(2), None])]),
                DataChunk::new(vec![values(&[
                    node(2),
                    Value::Int64(2),
                    Value::String("Alix".into()),
                    Value::Null,
                    Value::Float64(2.0),
                    node(3),
                    node(5),
                ])]),
                DataChunk::new(vec![node_ids(&[Some(3), Some(4), None, Some(1)])]),
            ]
        };
        for temporal in MODES {
            for columns in [Some(vec![0]), None] {
                assert_eq!(
                    kept(&chunks, columns, temporal),
                    [
                        vec![Value::Int64(1)],
                        vec![Value::Int64(2)],
                        vec![Value::Null],
                        vec![Value::Int64(2)],
                        vec![Value::String("Alix".into())],
                        vec![node(3)],
                        vec![node(5)],
                        vec![Value::Int64(4)]
                    ],
                    "{temporal:?}"
                );
            }
        }
    }

    /// A key of a node id and another column is the pair: the same node with another value is
    /// a new row.
    #[test]
    fn a_key_of_a_node_and_another_column_is_the_pair() {
        let chunks = || {
            vec![DataChunk::new(vec![
                node_ids(&[Some(1), Some(1), Some(2), Some(1)]),
                values(&[
                    Value::Int64(7),
                    Value::Int64(8),
                    Value::Int64(7),
                    Value::Int64(7),
                ]),
            ])]
        };
        let row = |id: i64, value: i64| vec![Value::Int64(id), Value::Int64(value)];
        for columns in [Some(vec![0, 1]), None] {
            assert_eq!(
                kept(&chunks, columns, TemporalComparison::TypesApart),
                [row(1, 7), row(1, 8), row(2, 7)]
            );
        }
    }

    /// The chunk of each row of an Apply: a reset moves on to the next row's.
    struct PerRow {
        chunks: Vec<DataChunk>,
        row: usize,
        given: bool,
    }

    impl PerRow {
        fn boxed(chunks: Vec<DataChunk>) -> Box<dyn Operator> {
            Box::new(Self {
                chunks,
                row: 0,
                given: false,
            })
        }
    }

    impl Operator for PerRow {
        fn next(&mut self) -> OperatorResult {
            if self.given || self.row >= self.chunks.len() {
                return Ok(None);
            }
            self.given = true;
            Ok(Some(std::mem::replace(
                &mut self.chunks[self.row],
                DataChunk::empty(),
            )))
        }

        fn reset(&mut self) {
            self.row += 1;
            self.given = false;
        }

        fn name(&self) -> &'static str {
            "PerRow"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// The rows `distinct` keeps of the next row of an Apply.
    fn kept_of_row(distinct: &mut DistinctOperator) -> Vec<Vec<Value>> {
        let mut kept = Vec::new();
        while let Some(chunk) = distinct.next().unwrap() {
            for row in chunk.selected_indices() {
                kept.push(
                    (0..chunk.column_count())
                        .map(|column| chunk.column(column).unwrap().get_value(row).unwrap())
                        .collect(),
                );
            }
        }
        kept
    }

    /// The rows `distinct` keeps of each row of an Apply, reset between them.
    fn kept_per_row(distinct: &mut DistinctOperator, rows: usize) -> Vec<Vec<Vec<Value>>> {
        (0..rows)
            .map(|row| {
                if row > 0 {
                    distinct.reset();
                }
                kept_of_row(distinct)
            })
            .collect()
    }

    /// A chunk of rows of two integers.
    fn pairs(rows: &[(i64, i64)]) -> DataChunk {
        let mut builder = DataChunkBuilder::new(&[LogicalType::Int64, LogicalType::Int64]);
        for &(first, second) in rows {
            builder.column_mut(0).unwrap().push_int64(first);
            builder.column_mut(1).unwrap().push_int64(second);
            builder.advance_row();
        }
        builder.finish()
    }

    /// The rows of `chunk`, each as its values.
    fn rows_of(chunk: &DataChunk) -> Vec<Vec<Value>> {
        (0..chunk.row_count())
            .map(|row| {
                (0..chunk.column_count())
                    .map(|column| chunk.column(column).unwrap().get_value(row).unwrap())
                    .collect()
            })
            .collect()
    }

    /// Under an Apply each row is a set of its own: a key the row before kept
    /// is new again, also when a row holds only keys the one before saw, in
    /// either form of the table and when it turned from ids into values.
    #[test]
    fn a_reset_forgets_the_keys_of_the_row_before() {
        let mut distinct = DistinctOperator::new(PerRow::boxed(vec![
            pairs(&[(1, 1), (2, 2), (1, 1), (3, 3)]),
            pairs(&[(2, 2), (1, 1)]),
            pairs(&[(2, 2), (4, 4), (2, 2)]),
        ]));
        assert_eq!(
            kept_per_row(&mut distinct, 3),
            [
                rows_of(&pairs(&[(1, 1), (2, 2), (3, 3)])),
                rows_of(&pairs(&[(2, 2), (1, 1)])),
                rows_of(&pairs(&[(2, 2), (4, 4)])),
            ]
        );

        let ids = |ids: &[Option<u64>]| DataChunk::new(vec![node_ids(ids)]);
        let mut distinct = DistinctOperator::new(PerRow::boxed(vec![
            ids(&[Some(1), Some(2), None, Some(1)]),
            ids(&[Some(2), None, Some(2)]),
            DataChunk::new(vec![values(&[Value::Int64(1), Value::Int64(1)])]),
            ids(&[Some(1), Some(2), Some(1)]),
        ]));
        assert_eq!(
            kept_per_row(&mut distinct, 4),
            [
                rows_of(&ids(&[Some(1), Some(2), None])),
                rows_of(&ids(&[Some(2), None])),
                vec![vec![Value::Int64(1)]],
                rows_of(&ids(&[Some(1), Some(2)])),
            ]
        );
    }

    /// A reset empties the table and keeps it, in its form, for the next row.
    #[test]
    fn a_reset_keeps_the_table_for_the_next_row() {
        let many: Vec<(i64, i64)> = (0..100).map(|i| (i, i)).collect();
        let mut distinct = DistinctOperator::new(PerRow::boxed(vec![pairs(&many)]));
        assert_eq!(kept_of_row(&mut distinct).len(), 100);
        distinct.reset();
        assert!(
            matches!(&distinct.seen, SeenKeys::Rows(rows) if rows.is_empty() && rows.capacity() >= 100),
            "{:?}",
            distinct.seen
        );

        let ids: Vec<Option<u64>> = (0..100).map(Some).collect();
        let mut distinct =
            DistinctOperator::new(PerRow::boxed(vec![DataChunk::new(vec![node_ids(&ids)])]));
        assert_eq!(kept_of_row(&mut distinct).len(), 100);
        distinct.reset();
        assert!(
            matches!(&distinct.seen, SeenKeys::Nodes { ids, null: false } if ids.is_empty() && ids.capacity() >= 100),
            "{:?}",
            distinct.seen
        );
    }

    /// The table a reset keeps stays counted. A row of thousands of keys before
    /// rows of a few leaves room for a few once a row of a few is done, and
    /// rows of a few each reuse that table.
    #[test]
    fn a_heavy_row_gives_its_room_back_and_the_kept_table_stays_counted() {
        use crate::execution::memory::{self, OperatorMemoryContext, StatementMemory};
        use grafeo_common::memory::buffer::BufferManager;

        let ctx = OperatorMemoryContext::new(BufferManager::with_budget(256 << 20))
            .with_query_limit(256 << 20);
        let heavy: Vec<(i64, i64)> = (0..5_000).map(|i| (i, i)).collect();
        let few = || pairs(&[(1, 1), (2, 2), (3, 3), (4, 4)]);
        let mut distinct = {
            let _scope = memory::enter(StatementMemory::Budgeted(ctx.clone()));
            DistinctOperator::new(PerRow::boxed(vec![pairs(&heavy), few(), few(), few()]))
        };
        assert_eq!(kept_of_row(&mut distinct).len(), 5_000);
        let heavy_bytes = distinct.memory.bytes();
        assert!(heavy_bytes > 0, "a budgeted distinct counts its table");
        let counted = |distinct: &DistinctOperator| {
            assert_eq!(
                distinct.memory.bytes(),
                distinct.seen.bytes(2),
                "the kept table is what it counts"
            );
            distinct.memory.bytes()
        };

        distinct.reset();
        assert!(counted(&distinct) > 0, "the kept table stays counted");
        assert_eq!(kept_of_row(&mut distinct).len(), 4);
        distinct.reset();
        let small = counted(&distinct);
        assert!(
            small < heavy_bytes / 20,
            "{small} bytes kept after a row of four, {heavy_bytes} after the heavy row"
        );
        for _ in 0..2 {
            assert_eq!(kept_of_row(&mut distinct).len(), 4);
            distinct.reset();
            assert_eq!(counted(&distinct), small, "rows of a few reuse the table");
        }
    }
}
