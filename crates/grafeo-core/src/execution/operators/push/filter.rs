//! Push-based filter operator.

use crate::execution::chunk::DataChunk;
use crate::execution::operators::OperatorError;
use crate::execution::operators::value_utils::compare_values;
use crate::execution::pipeline::{ChunkSizeHint, PushOperator, Sink};
use crate::execution::selection::SelectionVector;
use grafeo_common::types::Value;

/// Predicate for filtering rows.
pub trait FilterPredicate: Send + Sync {
    /// Evaluate the predicate for a row, returning true if it passes.
    ///
    /// # Errors
    ///
    /// An error of the evaluation that fails the query (see
    /// [`Predicate::evaluate`](crate::execution::operators::Predicate::evaluate)).
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError>;

    /// Evaluate predicate for the chunk's selected rows, returning those
    /// that pass.
    ///
    /// # Errors
    ///
    /// The first error of [`evaluate`](Self::evaluate).
    fn evaluate_batch(&self, chunk: &DataChunk) -> Result<SelectionVector, OperatorError> {
        // Grown from empty: a filter that keeps few rows holds few indices.
        let mut selection = SelectionVector::new_empty();
        for row in chunk.selected_indices() {
            if self.evaluate(chunk, row)? {
                selection.push(row);
            }
        }
        Ok(selection)
    }
}

/// Column comparison predicate.
pub struct ColumnPredicate {
    /// Column index to check.
    pub column: usize,
    /// Comparison operator.
    pub op: CompareOp,
    /// Value to compare against.
    pub value: Value,
}

/// Comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompareOp {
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

impl FilterPredicate for ColumnPredicate {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        let Some(col) = chunk.column(self.column) else {
            return Ok(false);
        };

        let Some(val) = col.get_value(row) else {
            return Ok(false);
        };

        Ok(match self.op {
            CompareOp::Eq => val == self.value,
            CompareOp::Ne => val != self.value,
            CompareOp::Lt => compare_values(&val, &self.value) == Some(std::cmp::Ordering::Less),
            CompareOp::Le => {
                matches!(
                    compare_values(&val, &self.value),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                )
            }
            CompareOp::Gt => compare_values(&val, &self.value) == Some(std::cmp::Ordering::Greater),
            CompareOp::Ge => {
                matches!(
                    compare_values(&val, &self.value),
                    Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal)
                )
            }
        })
    }
}

/// Logical AND of two predicates.
pub struct AndPredicate<L, R> {
    left: L,
    right: R,
}

impl<L, R> AndPredicate<L, R> {
    /// Create a new AND predicate.
    pub fn new(left: L, right: R) -> Self {
        Self { left, right }
    }
}

impl<L: FilterPredicate, R: FilterPredicate> FilterPredicate for AndPredicate<L, R> {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        Ok(self.left.evaluate(chunk, row)? && self.right.evaluate(chunk, row)?)
    }
}

/// Logical OR of two predicates.
pub struct OrPredicate<L, R> {
    left: L,
    right: R,
}

impl<L, R> OrPredicate<L, R> {
    /// Create a new OR predicate.
    pub fn new(left: L, right: R) -> Self {
        Self { left, right }
    }
}

impl<L: FilterPredicate, R: FilterPredicate> FilterPredicate for OrPredicate<L, R> {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        Ok(self.left.evaluate(chunk, row)? || self.right.evaluate(chunk, row)?)
    }
}

/// Not null predicate.
pub struct NotNullPredicate {
    column: usize,
}

impl NotNullPredicate {
    /// Create a new NOT NULL predicate.
    pub fn new(column: usize) -> Self {
        Self { column }
    }
}

impl FilterPredicate for NotNullPredicate {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        Ok(chunk
            .column(self.column)
            .and_then(|c| c.get_value(row))
            .is_some_and(|v| !matches!(v, Value::Null)))
    }
}

/// Push-based filter operator.
///
/// Evaluates a predicate on incoming chunks and forwards only matching rows.
pub struct FilterPushOperator {
    predicate: Box<dyn FilterPredicate>,
}

impl FilterPushOperator {
    /// Create a new filter operator with the given predicate.
    pub fn new(predicate: Box<dyn FilterPredicate>) -> Self {
        Self { predicate }
    }

    /// Create a filter with a column comparison predicate.
    pub fn column_compare(column: usize, op: CompareOp, value: Value) -> Self {
        Self::new(Box::new(ColumnPredicate { column, op, value }))
    }
}

impl PushOperator for FilterPushOperator {
    fn push(&mut self, chunk: DataChunk, sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        if chunk.is_empty() {
            return Ok(true);
        }

        // Evaluate predicate on all rows
        let selection = self.predicate.evaluate_batch(&chunk)?;

        if selection.is_empty() {
            // No rows match, nothing to forward
            return Ok(true);
        }

        // Create filtered chunk
        let filtered = chunk.filter(&selection);

        // Forward to sink
        sink.consume(filtered)
    }

    fn finalize(&mut self, _sink: &mut dyn Sink) -> Result<(), OperatorError> {
        // Filter is stateless, nothing to finalize
        Ok(())
    }

    fn preferred_chunk_size(&self) -> ChunkSizeHint {
        // Default chunk size works well for filtering
        ChunkSizeHint::Default
    }

    fn name(&self) -> &'static str {
        "FilterPush"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::sink::CollectorSink;
    use crate::execution::vector::ValueVector;

    fn create_test_chunk(values: &[i64]) -> DataChunk {
        let v: Vec<Value> = values.iter().map(|&i| Value::Int64(i)).collect();
        let vector = ValueVector::from_values(&v);
        DataChunk::new(vec![vector])
    }

    #[test]
    fn test_filter_greater_than() {
        let mut filter = FilterPushOperator::column_compare(0, CompareOp::Gt, Value::Int64(5));
        let mut sink = CollectorSink::new();

        let chunk = create_test_chunk(&[1, 5, 10, 3, 8, 2]);
        filter.push(chunk, &mut sink).unwrap();
        filter.finalize(&mut sink).unwrap();

        assert_eq!(sink.row_count(), 2); // 10 and 8
    }

    #[test]
    fn test_filter_equals() {
        let mut filter = FilterPushOperator::column_compare(0, CompareOp::Eq, Value::Int64(5));
        let mut sink = CollectorSink::new();

        let chunk = create_test_chunk(&[1, 5, 10, 5, 8, 5]);
        filter.push(chunk, &mut sink).unwrap();
        filter.finalize(&mut sink).unwrap();

        assert_eq!(sink.row_count(), 3); // Three 5s
    }

    #[test]
    fn test_filter_no_matches() {
        let mut filter = FilterPushOperator::column_compare(0, CompareOp::Gt, Value::Int64(100));
        let mut sink = CollectorSink::new();

        let chunk = create_test_chunk(&[1, 5, 10, 3, 8, 2]);
        filter.push(chunk, &mut sink).unwrap();
        filter.finalize(&mut sink).unwrap();

        assert_eq!(sink.row_count(), 0);
    }

    #[test]
    fn test_filter_all_match() {
        let mut filter = FilterPushOperator::column_compare(0, CompareOp::Gt, Value::Int64(0));
        let mut sink = CollectorSink::new();

        let chunk = create_test_chunk(&[1, 5, 10, 3, 8, 2]);
        filter.push(chunk, &mut sink).unwrap();
        filter.finalize(&mut sink).unwrap();

        assert_eq!(sink.row_count(), 6);
    }

    /// A chunk that arrives with a selection is filtered on its selected rows, whatever their
    /// physical index, and the rows it passes on keep their column's type.
    #[test]
    fn a_selected_chunk_is_filtered_on_its_selected_rows() {
        let mut column = ValueVector::with_type(grafeo_common::types::LogicalType::Int64);
        for value in [1, 2, 3, 4] {
            column.push_int64(value);
        }
        let mut chunk = DataChunk::new(vec![column]);
        chunk.set_selection(SelectionVector::from_predicate(4, |row| row >= 2));
        let mut filter = FilterPushOperator::column_compare(0, CompareOp::Ne, Value::Int64(3));
        let mut sink = CollectorSink::new();
        filter.push(chunk, &mut sink).unwrap();
        filter.finalize(&mut sink).unwrap();
        let mut values = Vec::new();
        for chunk in sink.chunks() {
            let column = chunk.column(0).unwrap();
            assert_eq!(
                column.data_type(),
                &grafeo_common::types::LogicalType::Int64
            );
            for row in chunk.selected_indices() {
                values.push(column.get_value(row).unwrap());
            }
        }
        // Not 1 and 2, which the selection leaves out though the predicate holds for them.
        assert_eq!(values, [Value::Int64(4)]);
    }
}
