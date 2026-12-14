//! A breaker's whole output, one chunk of more than 65,536 rows, through
//! every push operator that reads a chunk's rows, against the pull operator over the
//! same rows in small chunks.

use grafeo_common::types::{LogicalType, TemporalComparison, Value};

use super::DataChunk;
use super::operators::push::{
    AggregatePushOperator, ColumnExpr, DistinctPushOperator, FilterPredicate, FilterPushOperator,
    LimitPushOperator, ProjectPushOperator, SkipLimitPushOperator, SkipPushOperator, SortKey,
    SortPushOperator,
};
use super::operators::{
    AggregateExpr, AggregateFunction, DistinctOperator, FilterOperator, LimitOperator, Operator,
    OperatorError, OperatorResult, Predicate, SkipOperator,
};
use super::pipeline::{Pipeline, PushOperator, Sink};
use super::selection::SelectionVector;
use super::sink::CollectorSink;
use super::source::OperatorSource;
use super::vector::ValueVector;

/// Rows into each breaker: past a `u16` index whatever it keeps.
const ROWS: usize = 200_000;
/// Distinct keys: the grouping's output and the sort's distinct rows.
const KEYS: usize = 100_000;

/// Integers in chunks of 1,024: `value(i)` for row `i`.
struct Rows {
    values: Vec<i64>,
    next: usize,
}

impl Operator for Rows {
    fn next(&mut self) -> OperatorResult {
        if self.next >= self.values.len() {
            return Ok(None);
        }
        let end = (self.next + 1024).min(self.values.len());
        let mut column = ValueVector::with_type(LogicalType::Int64);
        for &value in &self.values[self.next..end] {
            column.push_int64(value);
        }
        self.next = end;
        Ok(Some(DataChunk::new(vec![column])))
    }

    fn reset(&mut self) {
        self.next = 0;
    }

    fn name(&self) -> &'static str {
        "Rows"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

fn rows(values: Vec<i64>) -> Box<dyn Operator> {
    Box::new(Rows { values, next: 0 })
}

/// Keys `0..KEYS` in a scattered order, each twice.
fn input() -> Box<dyn Operator> {
    rows(
        (0..ROWS)
            .map(|i| i64::try_from(i * 7919 % KEYS).unwrap())
            .collect(),
    )
}

/// Whether an integer is even: the filter of both forms.
struct Even;

impl Predicate for Even {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        Ok(matches!(
            chunk.column(0).and_then(|column| column.get_value(row)),
            Some(Value::Int64(value)) if value % 2 == 0
        ))
    }
}

impl FilterPredicate for Even {
    fn evaluate(&self, chunk: &DataChunk, row: usize) -> Result<bool, OperatorError> {
        Predicate::evaluate(self, chunk, row)
    }
}

/// Puts a selection on each chunk: every row but each third, by position.
struct SelectSome;

impl PushOperator for SelectSome {
    fn push(&mut self, mut chunk: DataChunk, sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        let count = chunk.len();
        chunk.set_selection(SelectionVector::from_predicate(count, |row| row % 3 != 2));
        sink.consume(chunk)
    }

    fn finalize(&mut self, _sink: &mut dyn Sink) -> Result<(), OperatorError> {
        Ok(())
    }

    fn name(&self) -> &'static str {
        "SelectSome"
    }
}

/// The breakers: an in-memory sort, and a grouping of `KEYS` groups (its
/// key and count). Each hands on its whole output as one chunk.
fn breaker(grouping: bool) -> Box<dyn PushOperator> {
    if grouping {
        let count = AggregateExpr {
            function: AggregateFunction::Count,
            column: None,
            column2: None,
            distinct: false,
            alias: None,
            percentile: None,
            separator: None,
            keep_nulls: false,
            rdf_literals: false,
            temporal: TemporalComparison::TypesApart,
        };
        Box::new(AggregatePushOperator::new(vec![0], vec![count]))
    } else {
        Box::new(SortPushOperator::new(vec![SortKey::ascending(0)]))
    }
}

fn values_of(chunks: impl IntoIterator<Item = DataChunk>) -> Vec<Vec<Value>> {
    let mut rows = Vec::new();
    for chunk in chunks {
        for row in chunk.selected_indices() {
            rows.push(
                (0..chunk.column_count())
                    .map(|column| {
                        chunk
                            .column(column)
                            .and_then(|values| values.get_value(row))
                            .unwrap_or(Value::Null)
                    })
                    .collect(),
            );
        }
    }
    rows
}

/// The pipeline's chunks: the input through the breaker, the selection when
/// `select`, and `then`.
fn pushed(grouping: bool, select: bool, then: Option<Box<dyn PushOperator>>) -> Vec<DataChunk> {
    let mut ops = vec![breaker(grouping)];
    if select {
        ops.push(Box::new(SelectSome));
    }
    ops.extend(then);
    let mut pipeline = Pipeline::new(
        Box::new(OperatorSource::new(input())),
        ops,
        Box::new(CollectorSink::new()),
    );
    pipeline.execute().unwrap();
    pipeline
        .into_sink()
        .into_any()
        .downcast::<CollectorSink>()
        .unwrap()
        .into_chunks()
}

/// Each operator in its push form and its pull form over a source.
type Pair = (
    &'static str,
    fn() -> Box<dyn PushOperator>,
    fn(Box<dyn Operator>) -> Box<dyn Operator>,
);

const PAIRS: [Pair; 6] = [
    (
        "project",
        || Box::new(ProjectPushOperator::new(vec![Box::new(ColumnExpr::new(0))])),
        // Its first column as it is: the rows pass unchanged.
        |input| input,
    ),
    (
        "filter",
        || Box::new(FilterPushOperator::new(Box::new(Even))),
        |input| Box::new(FilterOperator::new(input, Box::new(Even))),
    ),
    (
        "distinct",
        || Box::new(DistinctPushOperator::new()),
        |input| Box::new(DistinctOperator::new(input)),
    ),
    (
        "limit",
        || Box::new(LimitPushOperator::new(70_000)),
        |input| Box::new(LimitOperator::new(input, 70_000)),
    ),
    (
        "skip",
        || Box::new(SkipPushOperator::new(66_000)),
        |input| Box::new(SkipOperator::new(input, 66_000)),
    ),
    (
        "skip and limit",
        || Box::new(SkipLimitPushOperator::new(66_000, 5)),
        |input| {
            Box::new(LimitOperator::new(
                Box::new(SkipOperator::new(input, 66_000)),
                5,
            ))
        },
    ),
];

/// The breaker's chunk holds every row at once, and each operator over it
/// gives what its pull form gives over the same rows in chunks of 1,024, in
/// the same order; with a selection on the chunk too.
#[test]
fn operators_over_one_chunk_of_every_row_answer_as_pulled() {
    for grouping in [false, true] {
        for select in [false, true] {
            let what = format!("grouping {grouping}, selection {select}");
            let whole = pushed(grouping, select, None);
            assert_eq!(whole.len(), 1, "{what}: one chunk");
            assert!(whole[0].len() > 65_536, "{what}: {} rows", whole[0].len());
            let rows_in = values_of(whole);
            // The pull form reads the breaker's rows in small chunks.
            let column = |rows: &[Vec<Value>], at: usize| -> Vec<i64> {
                rows.iter()
                    .map(|row| match row[at] {
                        Value::Int64(value) => value,
                        ref other => panic!("an integer, got {other:?}"),
                    })
                    .collect()
            };
            for (name, push, pull) in PAIRS {
                let got = values_of(pushed(grouping, select, Some(push())));
                // Keys only: the oracle reads column 0 alone (each group counts
                // 2, so a distinct over key and count keeps the same keys).
                let mut source = pull(rows(column(&rows_in, 0)));
                let mut want = Vec::new();
                while let Some(chunk) = source.next().unwrap() {
                    want.extend(values_of([chunk]));
                }
                let keys: Vec<Vec<Value>> = got.iter().map(|row| vec![row[0].clone()]).collect();
                assert_eq!(keys, want, "{name}, {what}");
                assert!(!got.is_empty(), "{name}, {what}: rows");
            }
        }
    }
}
