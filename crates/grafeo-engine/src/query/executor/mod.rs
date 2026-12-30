//! Query executor.
//!
//! Executes physical plans and produces results.

pub mod procedure_call;
#[cfg(feature = "gql")]
pub mod stream;
#[cfg(stored_procedures)]
pub(crate) mod user_procedure;

use std::sync::Arc;
use std::time::Duration;

use crate::database::QueryResult;
use grafeo_common::clock::Instant;
use grafeo_common::grafeo_debug_span;
use grafeo_common::types::{LogicalType, Value};
use grafeo_common::utils::error::{ConstraintKind, Error, QueryError, Result};
use grafeo_common::utils::warning::WarningSink;
use grafeo_core::execution::memory::HeapColumns;
use grafeo_core::execution::operators::{Operator, OperatorError, ReadCounter, WriteCounter};
use grafeo_core::execution::{
    DataChunk, OperatorMemory, OperatorMemoryContext, Pipeline, Sink, current_operator_memory,
    deadline, warnings,
};

/// Executes a physical operator tree and collects results.
pub struct Executor {
    /// Column names for the result.
    columns: Vec<String>,
    /// Column types for the result.
    column_types: Vec<LogicalType>,
    /// Wall-clock deadline after which execution is aborted.
    deadline: Option<Instant>,
    /// The configured timeout duration (for error messages).
    query_timeout: Option<Duration>,
    /// Counts the statement's writes, for the result's counters.
    write_counter: Option<Arc<WriteCounter>>,
    /// Counts the rows the statement reads, for the result's `rows_scanned`.
    read_counter: Option<Arc<ReadCounter>>,
    /// Where the statement raises its warnings, for the result's `warnings`.
    warnings: Option<Arc<WarningSink>>,
    /// The memory of the statement planned on this thread when the executor
    /// is built: its result counts against it while it is produced.
    memory: Option<OperatorMemoryContext>,
    /// Whether the result keeps references to nodes and edges (see
    /// [`keeping_references`](Self::keeping_references)).
    keeps_references: bool,
}

impl Executor {
    /// Creates a new executor.
    #[must_use]
    pub fn new() -> Self {
        Self {
            columns: Vec::new(),
            column_types: Vec::new(),
            deadline: None,
            query_timeout: None,
            write_counter: None,
            read_counter: None,
            warnings: None,
            memory: current_operator_memory(),
            keeps_references: false,
        }
    }

    /// Creates an executor with specified column names.
    #[must_use]
    pub fn with_columns(columns: Vec<String>) -> Self {
        let len = columns.len();
        Self {
            columns,
            column_types: vec![LogicalType::Any; len],
            deadline: None,
            query_timeout: None,
            write_counter: None,
            read_counter: None,
            warnings: None,
            memory: current_operator_memory(),
            keeps_references: false,
        }
    }

    /// Creates an executor with specified column names and types.
    #[must_use]
    pub fn with_columns_and_types(columns: Vec<String>, column_types: Vec<LogicalType>) -> Self {
        Self {
            columns,
            column_types,
            deadline: None,
            query_timeout: None,
            write_counter: None,
            read_counter: None,
            warnings: None,
            memory: current_operator_memory(),
            keeps_references: false,
        }
    }

    /// Sets a wall-clock deadline for query execution.
    #[must_use]
    pub fn with_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.deadline = deadline;
        self
    }

    /// Sets the original timeout duration (used for error messages).
    #[must_use]
    pub fn with_timeout_duration(mut self, timeout: Option<Duration>) -> Self {
        self.query_timeout = timeout;
        self
    }

    /// Reports the writes `counter` counts in the result's counters.
    #[must_use]
    pub fn with_write_counter(mut self, counter: Arc<WriteCounter>) -> Self {
        self.write_counter = Some(counter);
        self
    }

    /// Reports the rows `counter` counts as the result's `rows_scanned`.
    #[must_use]
    pub fn with_read_counter(mut self, counter: Arc<ReadCounter>) -> Self {
        self.read_counter = Some(counter);
        self
    }

    /// Reports the warnings raised into `sink` (the translation's and the
    /// run's, see [`Planner::warnings`](crate::query::Planner::warnings)) as
    /// the result's warnings.
    #[must_use]
    pub fn with_warnings(mut self, sink: Arc<WarningSink>) -> Self {
        self.warnings = Some(sink);
        self
    }

    /// Gives a node or an edge in the rows as its reference, where a column of
    /// ids gives the bare id: the rows of a stored procedure's body, which the
    /// calling statement goes on with.
    #[cfg(stored_procedures)]
    #[must_use]
    pub(crate) fn keeping_references(mut self) -> Self {
        self.keeps_references = true;
        self
    }

    /// The result, with the counters of the writes it made, the rows it
    /// read and the warnings it raised.
    fn with_counters(&self, mut result: QueryResult) -> QueryResult {
        if let Some(counter) = &self.write_counter {
            result.counters = counter.counters();
        }
        if let Some(counter) = &self.read_counter {
            result.rows_scanned = Some(counter.get());
        }
        if let Some(sink) = &self.warnings {
            result.warnings = sink.to_query_warnings();
        }
        result
    }

    /// Checks whether the deadline has been exceeded.
    fn check_deadline(&self) -> Result<()> {
        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            return Err(self.timeout_error());
        }
        Ok(())
    }

    /// The error of a query that ran past its deadline, naming the limit
    /// when the executor knows it.
    fn timeout_error(&self) -> Error {
        Error::from(match self.query_timeout {
            Some(d) => QueryError::timeout_with_limit(d),
            None => QueryError::timeout(),
        })
    }

    /// The error of a failed operator: a timeout an operator raised inside
    /// its own loop (see [`deadline`]) names the limit, as the executor's
    /// own check does.
    fn operator_error(&self, error: OperatorError) -> Error {
        match error {
            OperatorError::Timeout => self.timeout_error(),
            other => convert_operator_error(other),
        }
    }

    /// Executes a physical operator and collects all results.
    ///
    /// # Errors
    ///
    /// Returns an error if operator execution fails, the result passes the
    /// statement's memory, or the query timeout is exceeded.
    pub fn execute(&self, operator: &mut dyn Operator) -> Result<QueryResult> {
        self.execute_with_limit(operator, usize::MAX)
    }

    /// Executes a push-based pipeline.
    ///
    /// The source operator is wrapped in `OperatorSource`, push operators form
    /// the pipeline body, and a result sink turns each chunk into rows as it
    /// comes.
    ///
    /// # Panics
    ///
    /// Panics if the internal sink downcast fails (should never happen since we
    /// create the `ResultSink` ourselves).
    ///
    /// # Errors
    ///
    /// Returns an error if pipeline execution fails, the result passes the
    /// statement's memory, or the query timeout is exceeded.
    pub fn execute_pipeline(
        &self,
        source: Box<dyn Operator>,
        push_ops: Vec<Box<dyn grafeo_core::execution::pipeline::PushOperator>>,
    ) -> Result<QueryResult> {
        use grafeo_core::execution::OperatorSource;

        let _span = grafeo_debug_span!("grafeo::query::execute_pipeline");

        // Reject a duplicate result schema before running: the pipeline may
        // contain mutations, which must not happen for a query that errors.
        let result = QueryResult::with_types(self.columns.clone(), self.column_types.clone())?;
        let sink = ResultSink::new(result, self.result_memory(), self.keeps_references);

        let source = Box::new(OperatorSource::new(source));
        let mut pipeline = Pipeline::new(source, push_ops, Box::new(sink));
        pipeline.set_deadline(self.deadline);
        let _warnings = self.warnings.clone().map(warnings::enter);
        pipeline
            .execute()
            .map_err(|error| self.operator_error(error))?;

        let sink = pipeline
            .into_sink()
            .into_any()
            .downcast::<ResultSink>()
            .expect("the pipeline's sink is the ResultSink built above");
        Ok(self.with_counters(sink.result))
    }

    /// Executes and returns at most `limit` rows.
    ///
    /// # Errors
    ///
    /// Returns an error if operator execution fails, the result passes the
    /// statement's memory, or the query timeout is exceeded.
    pub fn execute_with_limit(
        &self,
        operator: &mut dyn Operator,
        limit: usize,
    ) -> Result<QueryResult> {
        let _span = grafeo_debug_span!("grafeo::query::execute");
        let result = QueryResult::with_types(self.columns.clone(), self.column_types.clone())?;
        let mut sink = ResultSink::new(result, self.result_memory(), self.keeps_references);
        let mut collected = 0;
        // The operators check the deadline in their own loops too.
        let _deadline = deadline::enter(self.deadline);
        let _warnings = self.warnings.clone().map(warnings::enter);

        while collected < limit {
            self.check_deadline()?;
            match operator.next() {
                Ok(Some(chunk)) => {
                    collected += sink
                        .collect(&chunk, limit - collected)
                        .map_err(|error| self.operator_error(error))?;
                }
                Ok(None) => break,
                Err(err) => return Err(self.operator_error(err)),
            }
        }

        Ok(self.with_counters(sink.result))
    }

    /// The memory the result counts against while the statement produces it:
    /// the statement's, or none outside a budgeted statement. Every read
    /// needs its result, so it binds at the query memory limit and is forced
    /// against the memory limit: a read of a database at its limit answers.
    fn result_memory(&self) -> OperatorMemory {
        self.memory
            .clone()
            .map_or_else(OperatorMemory::unbudgeted, |context| {
                OperatorMemory::new(context).forced()
            })
    }
}

/// The rows of a statement's result as the statement produces them, counted
/// against the statement's memory (`GRAFEO-S001` past it). The count goes
/// back when the query returns: a result the program holds counts nothing.
struct ResultSink {
    /// The result so far.
    result: QueryResult,
    /// Whether the planner declared the column types; otherwise every chunk
    /// says its own.
    declared: bool,
    /// What the result holds, counted.
    memory: OperatorMemory,
    /// What the rows hold beyond their slots in the result's list.
    rows_bytes: usize,
    /// See [`Executor::keeping_references`].
    keeps_references: bool,
}

impl ResultSink {
    fn new(result: QueryResult, memory: OperatorMemory, keeps_references: bool) -> Self {
        let declared = !result.column_types.iter().all(|t| *t == LogicalType::Any);
        Self {
            result,
            declared,
            memory,
            rows_bytes: 0,
            keeps_references,
        }
    }

    /// Adds up to `limit` rows of `chunk` to the result, the rows its
    /// selection keeps, and counts them first: the rows and the list's
    /// growth are charged before either is allocated, so a refusal adds
    /// nothing.
    fn collect(
        &mut self,
        chunk: &DataChunk,
        limit: usize,
    ) -> std::result::Result<usize, OperatorError> {
        if !self.declared {
            note_column_types(chunk, &mut self.result);
        }
        let col_count = chunk.column_count();
        let adding = chunk.row_count().min(limit);
        if self.memory.counts() {
            // The selection read in place: a boxed `selected_indices` allocates.
            let heap = HeapColumns::of(chunk, None);
            let held = match chunk.selection() {
                Some(selection) => heap.rows_bytes(selection.iter().take(limit)),
                None => heap.rows_bytes(0..adding),
            };
            let slots = adding
                .saturating_mul(col_count)
                .saturating_mul(std::mem::size_of::<Value>());
            let rows = &mut self.result.rows;
            let needed = rows.len().saturating_add(adding);
            // The capacity a push would grow the list to: doubled, or the rows.
            let capacity = if needed > rows.capacity() {
                needed.max(rows.capacity().saturating_mul(2))
            } else {
                rows.capacity()
            };
            let rows_bytes = self.rows_bytes.saturating_add(slots).saturating_add(held);
            let list = capacity.saturating_mul(std::mem::size_of::<Vec<Value>>());
            self.memory.set(list.saturating_add(rows_bytes))?;
            self.rows_bytes = rows_bytes;
            rows.reserve_exact(capacity - rows.len());
        }
        for row_idx in chunk.selected_indices().take(limit) {
            let mut row = Vec::with_capacity(col_count);
            for col_idx in 0..col_count {
                let value = chunk
                    .column(col_idx)
                    .and_then(|col| {
                        if self.keeps_references {
                            col.kept_value(row_idx)
                        } else {
                            col.get_value(row_idx)
                        }
                    })
                    .unwrap_or(Value::Null);
                row.push(value);
            }
            self.result.rows.push(row);
        }
        Ok(adding)
    }
}

impl Sink for ResultSink {
    fn consume(&mut self, chunk: DataChunk) -> std::result::Result<bool, OperatorError> {
        if !chunk.is_empty() {
            self.collect(&chunk, usize::MAX)?;
        }
        Ok(true)
    }

    fn finalize(&mut self) -> std::result::Result<(), OperatorError> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        "ResultSink"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

impl Default for Executor {
    fn default() -> Self {
        Self::new()
    }
}

/// Converts an operator error to a common error.
///
/// A statement that fails while it runs is a query execution error
/// (`GRAFEO-Q006`); only a broken invariant ([`OperatorError::Internal`]) is
/// an internal error, and an error raised below the operator keeps its own.
pub(crate) fn convert_operator_error(err: OperatorError) -> Error {
    match err {
        OperatorError::TypeMismatch { expected, found } => Error::type_mismatch(expected, found),
        // A column an operator expects and its input lacks: the planner
        // and the operator disagree, a bug.
        OperatorError::ColumnNotFound(name) => Error::Internal(format!("Column not found: {name}")),
        OperatorError::Execution(msg) => Error::from(QueryError::new(
            grafeo_common::utils::error::QueryErrorKind::Execution,
            msg,
        )),
        OperatorError::Internal(msg) => Error::Internal(msg),
        OperatorError::Wrapped(error) => *error,
        // A value past a limit stays the invalid value it was; a write the
        // schema refuses carries its kind to its GQLSTATUS.
        OperatorError::ConstraintViolation(ConstraintKind::Limit, message) => {
            Error::InvalidValue(format!("Constraint violation: {message}"))
        }
        OperatorError::ConstraintViolation(kind, message) => Error::Constraint {
            kind,
            message: message.into(),
        },
        OperatorError::InvalidValue(msg) => Error::InvalidValue(msg),
        OperatorError::WriteConflict(msg) => {
            Error::Transaction(grafeo_common::utils::error::TransactionError::WriteConflict(msg))
        }
        OperatorError::LimitExceeded(msg) => Error::from(QueryError::new(
            grafeo_common::utils::error::QueryErrorKind::Execution,
            msg,
        )),
        OperatorError::Timeout => Error::from(QueryError::timeout()),
        _ => Error::Internal(format!("{err}")),
    }
}

/// Notes the column types of `chunk` for the rows it adds to `result`.
fn note_column_types(chunk: &DataChunk, result: &mut QueryResult) {
    if chunk.column_count() == 0 {
        return;
    }
    static ANY: LogicalType = LogicalType::Any;
    result.note_types((0..chunk.column_count()).map(|column| {
        chunk
            .column(column)
            .map_or(&ANY, |vector| vector.data_type())
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use grafeo_common::types::LogicalType;
    use grafeo_common::utils::error::ErrorCode;
    use grafeo_core::execution::DataChunk;

    /// A mock operator that generates chunks with integer data on demand.
    struct MockIntOperator {
        values: Vec<i64>,
        position: usize,
        chunk_size: usize,
    }

    impl MockIntOperator {
        fn new(values: Vec<i64>, chunk_size: usize) -> Self {
            Self {
                values,
                position: 0,
                chunk_size,
            }
        }
    }

    impl Operator for MockIntOperator {
        fn next(&mut self) -> grafeo_core::execution::operators::OperatorResult {
            if self.position >= self.values.len() {
                return Ok(None);
            }

            let end = (self.position + self.chunk_size).min(self.values.len());
            let mut chunk = DataChunk::with_capacity(&[LogicalType::Int64], self.chunk_size);

            {
                let col = chunk.column_mut(0).unwrap();
                for i in self.position..end {
                    col.push_int64(self.values[i]);
                }
            }
            chunk.set_count(end - self.position);
            self.position = end;

            Ok(Some(chunk))
        }

        fn reset(&mut self) {
            self.position = 0;
        }

        fn name(&self) -> &'static str {
            "MockInt"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// Empty mock operator for testing empty results.
    struct EmptyOperator;

    impl Operator for EmptyOperator {
        fn next(&mut self) -> grafeo_core::execution::operators::OperatorResult {
            Ok(None)
        }

        fn reset(&mut self) {}

        fn name(&self) -> &'static str {
            "Empty"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// A collect that would grow the result past the statement's limit is
    /// refused before the result's list grows: a refusal allocates none of
    /// the chunk's rows and leaves the list's capacity as it was, and after
    /// each collect the count covers the list's whole capacity and its rows.
    #[test]
    fn a_collect_past_the_limit_is_refused_before_the_list_grows() {
        use grafeo_common::memory::buffer::BufferManager;
        use grafeo_core::execution::memory::{OperatorMemory, OperatorMemoryContext};

        let ctx = OperatorMemoryContext::new(BufferManager::with_budget(256 << 20))
            .with_query_limit(64 << 10);
        let mut sink = ResultSink::new(
            QueryResult::new(vec!["value".to_string()]).unwrap(),
            OperatorMemory::new(ctx).forced(),
            false,
        );
        let mut op = MockIntOperator::new((0..100_000).collect(), 256);
        loop {
            let chunk = op.next().unwrap().expect("the rows outgrow the limit");
            let (len, capacity) = (sink.result.rows.len(), sink.result.rows.capacity());
            if sink.collect(&chunk, usize::MAX).is_err() {
                assert_eq!(sink.result.rows.len(), len, "no row was added");
                assert_eq!(
                    sink.result.rows.capacity(),
                    capacity,
                    "the list did not grow"
                );
                assert!(len > 0, "rows fit before the refusal");
                break;
            }
            let list = sink.result.rows.capacity() * std::mem::size_of::<Vec<Value>>();
            assert!(
                sink.memory.bytes() >= list + sink.rows_bytes,
                "the count covers the list and its rows: {} of {list} and {}",
                sink.memory.bytes(),
                sink.rows_bytes
            );
        }
    }

    #[test]
    fn test_executor_empty() {
        let executor = Executor::with_columns(vec!["a".to_string()]);
        let mut op = EmptyOperator;

        let result = executor.execute(&mut op).unwrap();
        assert!(result.is_empty());
        assert_eq!(result.column_count(), 1);
    }

    #[test]
    fn test_executor_single_chunk() {
        let executor = Executor::with_columns(vec!["value".to_string()]);
        let mut op = MockIntOperator::new(vec![1, 2, 3], 10);

        let result = executor.execute(&mut op).unwrap();
        assert_eq!(result.row_count(), 3);
        assert_eq!(result.rows[0][0], Value::Int64(1));
        assert_eq!(result.rows[1][0], Value::Int64(2));
        assert_eq!(result.rows[2][0], Value::Int64(3));
    }

    #[test]
    fn test_executor_with_limit() {
        let executor = Executor::with_columns(vec!["value".to_string()]);
        let mut op = MockIntOperator::new((0..10).collect(), 100);

        let result = executor.execute_with_limit(&mut op, 5).unwrap();
        assert_eq!(result.row_count(), 5);
    }

    #[test]
    fn test_executor_timeout_expired() {
        use std::time::{Duration, Instant};

        // Set a deadline that has already passed
        let executor = Executor::with_columns(vec!["value".to_string()]).with_deadline(Some(
            Instant::now().checked_sub(Duration::from_secs(1)).unwrap(),
        ));
        let mut op = MockIntOperator::new(vec![1, 2, 3], 10);

        let result = executor.execute(&mut op);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("Query exceeded timeout"),
            "Expected timeout error, got: {err}"
        );
    }

    #[test]
    fn test_executor_no_timeout() {
        // No deadline set - should execute normally
        let executor = Executor::with_columns(vec!["value".to_string()]).with_deadline(None);
        let mut op = MockIntOperator::new(vec![1, 2, 3], 10);

        let result = executor.execute(&mut op).unwrap();
        assert_eq!(result.row_count(), 3);
    }

    #[test]
    fn test_executor_type_capture_from_first_chunk() {
        // When column_types are all Any, types should be captured from the first
        // non-empty chunk.
        let executor = Executor::with_columns(vec!["value".to_string()]);
        // column_types starts as [Any] from with_columns
        let mut op = MockIntOperator::new(vec![42, 99], 10);

        let result = executor.execute(&mut op).unwrap();
        assert_eq!(result.row_count(), 2);
        // After execution, column types should be captured as Int64
        assert_eq!(result.column_types, vec![LogicalType::Int64]);
    }

    #[test]
    fn test_executor_type_capture_with_explicit_types() {
        // When column_types are explicitly set (not all Any), types should NOT be
        // overwritten from chunks.
        let executor =
            Executor::with_columns_and_types(vec!["value".to_string()], vec![LogicalType::String]);
        let mut op = MockIntOperator::new(vec![1], 10);

        let result = executor.execute(&mut op).unwrap();
        assert_eq!(result.row_count(), 1);
        // Types should remain as explicitly set (String), not changed to Int64
        assert_eq!(result.column_types, vec![LogicalType::String]);
    }

    /// Source that counts how often it is pulled, so tests can prove a query
    /// was rejected before any operator (possibly a mutation) ran.
    struct CountingOperator {
        pulls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Operator for CountingOperator {
        fn next(&mut self) -> grafeo_core::execution::operators::OperatorResult {
            self.pulls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(None)
        }

        fn reset(&mut self) {}

        fn name(&self) -> &'static str {
            "Counting"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    #[test]
    fn test_duplicate_columns_rejected_before_any_operator_runs() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let duplicate = vec!["a".to_string(), "a".to_string()];
        let executor = Executor::with_columns(duplicate);

        let pulls = Arc::new(AtomicUsize::new(0));
        let source = Box::new(CountingOperator {
            pulls: Arc::clone(&pulls),
        });
        let err = executor.execute_pipeline(source, vec![]).unwrap_err();
        assert!(
            err.to_string().contains("duplicate column name 'a'"),
            "{err}"
        );
        assert_eq!(pulls.load(Ordering::SeqCst), 0, "pipeline must not run");

        let mut op = CountingOperator {
            pulls: Arc::clone(&pulls),
        };
        assert!(executor.execute(&mut op).is_err());
        assert!(executor.execute_with_limit(&mut op, 10).is_err());
        assert_eq!(pulls.load(Ordering::SeqCst), 0, "pull path must not run");
    }

    #[test]
    fn test_execute_pipeline_basic() {
        let source = Box::new(MockIntOperator::new(vec![10, 20, 30], 10));
        let executor = Executor::with_columns(vec!["value".to_string()]);

        let result = executor.execute_pipeline(source, vec![]).unwrap();
        assert_eq!(result.row_count(), 3);
        assert_eq!(result.rows[0][0], Value::Int64(10));
        assert_eq!(result.rows[1][0], Value::Int64(20));
        assert_eq!(result.rows[2][0], Value::Int64(30));
    }

    #[test]
    fn test_execute_pipeline_empty_source() {
        let source = Box::new(EmptyOperator);
        let executor = Executor::with_columns(vec!["value".to_string()]);

        let result = executor.execute_pipeline(source, vec![]).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_execute_pipeline_type_capture() {
        // Pipeline should capture column types from first non-empty chunk when
        // column_types are all Any.
        let source = Box::new(MockIntOperator::new(vec![1, 2], 10));
        let executor = Executor::with_columns(vec!["value".to_string()]);

        let result = executor.execute_pipeline(source, vec![]).unwrap();
        assert_eq!(result.column_types, vec![LogicalType::Int64]);
    }

    #[test]
    fn test_execute_pipeline_explicit_types_preserved() {
        // Pipeline should preserve explicitly set column types.
        let source = Box::new(MockIntOperator::new(vec![1], 10));
        let executor =
            Executor::with_columns_and_types(vec!["value".to_string()], vec![LogicalType::String]);

        let result = executor.execute_pipeline(source, vec![]).unwrap();
        // Explicit types should not be overwritten
        assert_eq!(result.column_types, vec![LogicalType::String]);
    }

    #[test]
    fn test_execute_with_limit_type_capture() {
        // execute_with_limit should also capture types from first chunk
        let executor = Executor::with_columns(vec!["value".to_string()]);
        let mut op = MockIntOperator::new(vec![1, 2, 3, 4, 5], 2);

        let result = executor.execute_with_limit(&mut op, 3).unwrap();
        assert_eq!(result.row_count(), 3);
        assert_eq!(result.column_types, vec![LogicalType::Int64]);
    }

    #[test]
    fn test_execute_with_limit_timeout_expired() {
        use std::time::{Duration, Instant};

        let expired = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        let executor =
            Executor::with_columns(vec!["value".to_string()]).with_deadline(Some(expired));
        let mut op = MockIntOperator::new(vec![1, 2, 3], 10);

        let result = executor.execute_with_limit(&mut op, 10);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Query exceeded timeout")
        );
    }

    #[test]
    fn test_convert_operator_error_variants() {
        // Test all OperatorError conversion branches
        let err = convert_operator_error(OperatorError::TypeMismatch {
            expected: "Int64".to_string(),
            found: "String".to_string(),
        });
        let Error::TypeMismatch(mismatch) = &err else {
            panic!("a type mismatch, got {err:?}");
        };
        assert_eq!(
            (mismatch.expected.as_str(), mismatch.found.as_str()),
            ("Int64", "String")
        );

        let err = convert_operator_error(OperatorError::ColumnNotFound("col_x".to_string()));
        assert!(matches!(err, Error::Internal(_)));
        assert!(err.to_string().contains("col_x"));

        let err = convert_operator_error(OperatorError::Execution("Alix left".to_string()));
        assert_eq!(err.error_code(), ErrorCode::QueryExecution, "{err}");

        let err = convert_operator_error(OperatorError::Internal("internal issue".to_string()));
        assert!(matches!(err, Error::Internal(_)));

        let err = convert_operator_error(OperatorError::from(Error::NodeNotFound(
            grafeo_common::types::NodeId::new(3),
        )));
        assert!(
            matches!(err, Error::NodeNotFound(_)),
            "kept as it is: {err}"
        );

        // A constraint keeps its code and the text it had as an invalid
        // value; its kind decides the GQLSTATUS, and a limit stays an
        // invalid value.
        for (kind, status) in [
            (ConstraintKind::Schema, "G2000"),
            (ConstraintKind::EdgesStillExist, "G1001"),
            (ConstraintKind::Limit, "22000"),
        ] {
            let err = convert_operator_error(OperatorError::ConstraintViolation(
                kind,
                "unique".to_string(),
            ));
            if kind == ConstraintKind::Limit {
                assert!(matches!(err, Error::InvalidValue(_)));
            } else {
                assert!(matches!(err, Error::Constraint { kind: k, .. } if k == kind));
            }
            assert_eq!(
                err.to_string(),
                "GRAFEO-V001: Invalid value: Constraint violation: unique"
            );
            assert_eq!(grafeo_common::utils::GqlStatus::from(&err).as_str(), status);
        }

        let err =
            convert_operator_error(OperatorError::WriteConflict("concurrent write".to_string()));
        assert!(matches!(err, Error::Transaction(_)));
    }

    #[test]
    fn test_execute_pipeline_timeout_expired() {
        use std::time::{Duration, Instant};

        use grafeo_core::execution::pipeline::{Sink as PipelineSink, Source as PipelineSource};

        struct PipelineTestSource {
            remaining: usize,
        }

        impl PipelineSource for PipelineTestSource {
            fn next_chunk(
                &mut self,
                _chunk_size: usize,
            ) -> std::result::Result<Option<DataChunk>, OperatorError> {
                if self.remaining == 0 {
                    return Ok(None);
                }
                self.remaining -= 1;
                Ok(Some(DataChunk::empty()))
            }
            fn reset(&mut self) {}
            fn name(&self) -> &'static str {
                "PipelineTestSource"
            }
        }

        struct PipelineTestSink;

        impl PipelineSink for PipelineTestSink {
            fn consume(&mut self, _chunk: DataChunk) -> std::result::Result<bool, OperatorError> {
                Ok(true)
            }
            fn finalize(&mut self) -> std::result::Result<(), OperatorError> {
                Ok(())
            }
            fn name(&self) -> &'static str {
                "PipelineTestSink"
            }
            fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
                self
            }
        }

        let expired = Instant::now().checked_sub(Duration::from_secs(1)).unwrap();
        let mut pipeline = Pipeline::simple(
            Box::new(PipelineTestSource { remaining: 10 }),
            Box::new(PipelineTestSink),
        )
        .with_deadline(Some(expired));

        let result = pipeline.execute().map_err(convert_operator_error);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("Query exceeded timeout"),
            "Expected timeout error, got: {err}"
        );
        // A timeout in a push pipeline is the timeout a pulled plan reports:
        // retryable, never an internal error.
        assert_eq!(err.error_code(), ErrorCode::QueryTimeout, "{err}");
        assert!(err.error_code().is_retryable());
    }
}
