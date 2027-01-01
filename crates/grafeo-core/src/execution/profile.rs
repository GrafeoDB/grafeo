//! Query profiling infrastructure.
//!
//! Provides [`ProfiledOperator`], a wrapper that collects runtime statistics
//! (row counts, timing, call counts) around any pull-based [`Operator`].
//! Used by the `PROFILE` statement to annotate each operator with actual
//! execution metrics.

use std::sync::Arc;

use parking_lot::Mutex;

use super::chunk::DataChunk;
use super::operators::{Operator, OperatorError, OperatorResult};
use super::pipeline::{ChunkSizeHint, PushOperator, Sink};
use grafeo_common::testing::execution_chunk;

/// The operators that hand on chunks above the execution chunk size: a sink
/// that gives its whole result as one chunk, or an operator that keeps all the
/// rows one row of its input gives together (every match of a MERGE, the paths
/// of a search up to its share of the path budget).
const HANDS_ON_LARGER_CHUNKS: &[&str] = &[
    "AggregatePush",
    "SpillableAggregatePush",
    "SortPush",
    "SpillableSortPush",
    "DistinctMaterializing",
    "Apply",
    "Merge",
    "ShortestPath",
];

/// `chunk`, or an error when a test set an execution chunk size
/// (`grafeo_common::testing::with_execution_chunk_size`) that `operator`
/// exceeds: it does not read the size, so a test at that size does not test
/// it. One of [`HANDS_ON_LARGER_CHUNKS`] may, and so may what then reads that
/// chunk and hands its rows on.
fn within_size(operator: &'static str, chunk: DataChunk) -> Result<DataChunk, OperatorError> {
    let rows = chunk.row_count();
    match execution_chunk::largest_allowed() {
        Some(most) if rows > most => {
            if !HANDS_ON_LARGER_CHUNKS.contains(&operator) {
                return Err(OperatorError::Execution(format!(
                    "{operator} handed on {rows} rows under an execution chunk size of {most}"
                )));
            }
            execution_chunk::allow(rows);
        }
        _ => {}
    }
    Ok(chunk)
}

/// Runtime statistics for a single operator in a profiled query.
#[derive(Debug, Clone, Default)]
pub struct ProfileStats {
    /// Total rows produced as output.
    pub rows_out: u64,
    /// Wall-clock time spent in this operator (nanoseconds), including children.
    pub time_ns: u64,
    /// Number of times `next()` was called on this operator.
    pub calls: u64,
    /// The work its own code counted, without its children's (#794); empty in a build without
    /// `--cfg grafeo_work_counters`.
    pub work: grafeo_common::work::WorkCounts,
    /// The operator's note on a choice it made while it ran (see
    /// [`Operator::profile_note`]), as of its last call.
    pub note: Option<String>,
    /// Whether the operator ran in a push pipeline: `time_ns` is then its own time, without its
    /// input's, and the profile tree adds its children's (see [`ProfiledPushOperator`]).
    pub pushed: bool,
}

/// Shared handle to profile stats, written by `ProfiledOperator` during
/// execution and read afterwards for formatting.
pub type SharedProfileStats = Arc<Mutex<ProfileStats>>;

/// Wraps a pull-based [`Operator`] to collect runtime statistics.
///
/// Each call to [`next()`](Operator::next) is timed and the output rows
/// are counted. Statistics are written into a [`SharedProfileStats`] handle
/// so they can be collected after execution completes.
pub struct ProfiledOperator {
    inner: Box<dyn Operator>,
    stats: SharedProfileStats,
}

impl ProfiledOperator {
    /// Creates a new profiled wrapper around the given operator.
    pub fn new(inner: Box<dyn Operator>, stats: SharedProfileStats) -> Self {
        Self { inner, stats }
    }

    /// The operator it wraps and its stats.
    pub fn into_parts(self) -> (Box<dyn Operator>, SharedProfileStats) {
        (self.inner, self.stats)
    }
}

/// The outer operator's tally, held while a profiled operator runs. Dropping it, also when the
/// operator unwinds, puts that tally back and adds what the operator counted to its stats, so a
/// panic cannot leave the outer operator's work swapped out.
struct OwnWork<'a> {
    outer: grafeo_common::work::WorkCounts,
    stats: &'a SharedProfileStats,
}

impl Drop for OwnWork<'_> {
    fn drop(&mut self) {
        let own = grafeo_common::work::swap(self.outer);
        self.stats.lock().work.add(&own);
    }
}

impl Operator for ProfiledOperator {
    fn next(&mut self) -> OperatorResult {
        {
            let mut s = self.stats.lock();
            s.calls += 1;
        }

        // The work counted while the operator runs is its own: a child's wrapper swaps in a
        // tally of its own around the child (see `grafeo_common::work`).
        let own_work = OwnWork {
            outer: grafeo_common::work::take(),
            stats: &self.stats,
        };
        let start = grafeo_common::clock::Instant::now();

        let result = self.inner.next();

        let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        drop(own_work);
        let mut stats = self.stats.lock();
        stats.time_ns += elapsed;
        if let Ok(Some(ref chunk)) = result {
            stats.rows_out += chunk.row_count() as u64;
        }
        stats.note = self.inner.profile_note();
        drop(stats);

        result?
            .map(|chunk| within_size(self.inner.name(), chunk))
            .transpose()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn profile_note(&self) -> Option<String> {
        self.inner.profile_note()
    }

    fn is_profiled(&self) -> bool {
        true
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Wraps a [`PushOperator`] of a pipeline to collect its runtime statistics into the stats of the
/// pull operator it was converted from: calls (`push` and `finalize`), the rows it hands on, and
/// its own time and work.
///
/// An operator hands its rows on inside `push` and `finalize` (a breaker emits in `finalize`), so
/// the sink it is given is wrapped too: while the sink runs, the clock pauses and the work counts
/// go to the outer tally, so the operator's line holds neither its parents' time nor their work.
/// Its time is its own (`ProfileStats::pushed`); the profile tree adds its children's.
///
/// It assumes one thread per pipeline, as every pipeline the engine runs has: a parallel pipeline
/// would have to keep a tally per worker.
pub struct ProfiledPushOperator {
    inner: Box<dyn PushOperator>,
    stats: SharedProfileStats,
}

impl ProfiledPushOperator {
    /// Wraps `inner`, recording into `stats`.
    pub fn new(inner: Box<dyn PushOperator>, stats: SharedProfileStats) -> Self {
        stats.lock().pushed = true;
        Self { inner, stats }
    }

    /// Runs `call` of the wrapped operator into `sink`, recording it.
    fn run<R>(
        &mut self,
        sink: &mut dyn Sink,
        call: impl FnOnce(&mut dyn PushOperator, &mut dyn Sink) -> R,
    ) -> R {
        let mut pausing = PausingSink {
            inner: sink,
            operator: self.inner.name(),
            paused_ns: 0,
            rows: 0,
            downstream: grafeo_common::work::WorkCounts::empty(),
        };
        let own_work = OwnWork {
            outer: grafeo_common::work::take(),
            stats: &self.stats,
        };
        let start = grafeo_common::clock::Instant::now();
        let result = call(self.inner.as_mut(), &mut pausing);
        let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        drop(own_work);
        // What the sink did is the outer operator's work, as it would be without the wrapper
        let mut outer = grafeo_common::work::take();
        outer.add(&pausing.downstream);
        let _ = grafeo_common::work::swap(outer);
        let mut stats = self.stats.lock();
        stats.calls += 1;
        stats.time_ns += elapsed.saturating_sub(pausing.paused_ns);
        stats.rows_out += pausing.rows;
        if let Some(note) = self.inner.profile_note() {
            stats.note = Some(note);
        }
        result
    }
}

impl PushOperator for ProfiledPushOperator {
    fn push(&mut self, chunk: DataChunk, sink: &mut dyn Sink) -> Result<bool, OperatorError> {
        self.run(sink, |inner, sink| inner.push(chunk, sink))
    }

    fn finalize(&mut self, sink: &mut dyn Sink) -> Result<(), OperatorError> {
        self.run(sink, |inner, sink| inner.finalize(sink))
    }

    fn preferred_chunk_size(&self) -> ChunkSizeHint {
        self.inner.preferred_chunk_size()
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn profile_note(&self) -> Option<String> {
        self.inner.profile_note()
    }
}

/// The sink a [`ProfiledPushOperator`] hands its rows to: it counts them, and while the sink it
/// wraps runs, it stops the operator's clock and keeps that sink's work out of the operator's tally.
struct PausingSink<'a> {
    inner: &'a mut dyn Sink,
    /// The operator that hands its rows to it.
    operator: &'static str,
    paused_ns: u64,
    rows: u64,
    downstream: grafeo_common::work::WorkCounts,
}

impl PausingSink<'_> {
    fn paused<R>(&mut self, call: impl FnOnce(&mut dyn Sink) -> R) -> R {
        let own = grafeo_common::work::take();
        let start = grafeo_common::clock::Instant::now();
        let result = call(&mut *self.inner);
        self.paused_ns += u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let theirs = grafeo_common::work::swap(own);
        self.downstream.add(&theirs);
        result
    }
}

impl Sink for PausingSink<'_> {
    fn consume(&mut self, chunk: DataChunk) -> Result<bool, OperatorError> {
        self.rows += chunk.row_count() as u64;
        let chunk = within_size(self.operator, chunk)?;
        self.paused(|sink| sink.consume(chunk))
    }

    fn finalize(&mut self) -> Result<(), OperatorError> {
        self.paused(|sink| sink.finalize())
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        // It lives inside one `push` or `finalize` call and is never taken apart
        unreachable!("a profiling sink is never boxed or taken apart")
    }
}

// ProfiledOperator is Send + Sync because:
// - inner: Box<dyn Operator> is Send + Sync (trait bound)
// - stats: Arc<parking_lot::Mutex<ProfileStats>> is Send + Sync
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    // Called at compile time to verify the bounds hold.
    #[allow(dead_code)]
    fn check() {
        assert_send_sync::<ProfiledOperator>();
    }
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::chunk::DataChunk;
    use crate::execution::vector::ValueVector;
    use grafeo_common::types::LogicalType;

    /// A mock operator that yields a fixed number of chunks, each with `rows_per_chunk` rows.
    struct MockOperator {
        chunks_remaining: usize,
        rows_per_chunk: usize,
    }

    impl MockOperator {
        fn new(chunks: usize, rows_per_chunk: usize) -> Self {
            Self {
                chunks_remaining: chunks,
                rows_per_chunk,
            }
        }
    }

    impl Operator for MockOperator {
        fn next(&mut self) -> OperatorResult {
            if self.chunks_remaining == 0 {
                return Ok(None);
            }
            self.chunks_remaining -= 1;
            let mut col = ValueVector::with_capacity(LogicalType::Int64, self.rows_per_chunk);
            // reason: test chunk rows are small, fit i64
            #[allow(clippy::cast_possible_wrap)]
            for i in 0..self.rows_per_chunk {
                col.push(grafeo_common::types::Value::Int64(i as i64));
            }
            let chunk = DataChunk::new(vec![col]);
            Ok(Some(chunk))
        }

        fn reset(&mut self) {}

        fn name(&self) -> &'static str {
            "MockOperator"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    #[test]
    fn profile_stats_default_is_zero() {
        let stats = ProfileStats::default();
        assert_eq!(stats.rows_out, 0);
        assert_eq!(stats.time_ns, 0);
        assert_eq!(stats.calls, 0);
    }

    /// An operator that ignores a test's chunk size fails that test, by name.
    #[test]
    fn a_chunk_above_the_size_a_test_set_is_an_error() {
        let run = |rows| {
            let stats = Arc::new(Mutex::new(ProfileStats::default()));
            ProfiledOperator::new(Box::new(MockOperator::new(1, rows)), stats).next()
        };
        execution_chunk::with_execution_chunk_size(3, || {
            assert_eq!(run(3).unwrap().unwrap().row_count(), 3);
            let error = run(4)
                .expect_err("four rows in chunks of three")
                .to_string();
            assert!(error.contains("MockOperator handed on 4 rows"), "{error}");
        });
        assert_eq!(run(4).unwrap().unwrap().row_count(), 4);
    }

    /// The same for what a push operator hands to its sink.
    #[test]
    fn a_pushed_chunk_above_the_size_a_test_set_is_an_error() {
        use crate::execution::operators::push::LimitPushOperator;
        use crate::execution::sink::CollectorSink;

        execution_chunk::with_execution_chunk_size(3, || {
            let push = |rows| {
                let chunk = MockOperator::new(1, rows).next().unwrap().unwrap();
                let stats = Arc::new(Mutex::new(ProfileStats::default()));
                ProfiledPushOperator::new(Box::new(LimitPushOperator::new(10)), stats)
                    .push(chunk, &mut CollectorSink::new())
            };
            assert!(push(3).unwrap());
            assert!(push(4).is_err());
        });
    }

    #[test]
    fn profiled_operator_counts_rows_and_calls() {
        let mock = MockOperator::new(3, 10);
        let stats = Arc::new(Mutex::new(ProfileStats::default()));
        let mut profiled = ProfiledOperator::new(Box::new(mock), Arc::clone(&stats));

        // Drain operator (3 chunks + 1 None = 4 calls)
        while profiled.next().unwrap().is_some() {}

        let s = stats.lock();
        assert_eq!(s.rows_out, 30); // 3 chunks x 10 rows
        assert_eq!(s.calls, 4); // 3 data + 1 None
    }

    #[test]
    fn profiled_operator_measures_time() {
        let mock = MockOperator::new(1, 5);
        let stats = Arc::new(Mutex::new(ProfileStats::default()));
        let mut profiled = ProfiledOperator::new(Box::new(mock), Arc::clone(&stats));

        let _ = profiled.next();
        assert!(stats.lock().time_ns > 0);
    }

    /// An operator that counts `own` rows built per call, on top of its child's.
    #[cfg(grafeo_work_counters)]
    struct Counting {
        child: Option<Box<dyn Operator>>,
        own: u64,
    }

    #[cfg(grafeo_work_counters)]
    impl Operator for Counting {
        fn next(&mut self) -> OperatorResult {
            grafeo_common::work::count(grafeo_common::work::Work::RowBuilt, self.own);
            if let Some(child) = &mut self.child {
                let _ = child.next()?;
            }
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

    /// Each profiled operator gets the work of its own code, not its child's, and the statement's
    /// total is their sum; without `PROFILE` the thread's tally holds the total.
    #[cfg(grafeo_work_counters)]
    #[test]
    fn each_operator_gets_its_own_work() {
        use grafeo_common::work::{Work, take};

        let _ = take();
        let child_stats = Arc::new(Mutex::new(ProfileStats::default()));
        let parent_stats = Arc::new(Mutex::new(ProfileStats::default()));
        let child = ProfiledOperator::new(
            Box::new(Counting {
                child: None,
                own: 3,
            }),
            Arc::clone(&child_stats),
        );
        let mut parent = ProfiledOperator::new(
            Box::new(Counting {
                child: Some(Box::new(child)),
                own: 2,
            }),
            Arc::clone(&parent_stats),
        );
        grafeo_common::work::count(Work::Parse, 1);
        let _ = parent.next().unwrap();
        assert_eq!(parent_stats.lock().work.get(Work::RowBuilt), 2);
        assert_eq!(child_stats.lock().work.get(Work::RowBuilt), 3);
        let left = take();
        assert_eq!(left.get(Work::RowBuilt), 0, "the wrappers took every row");
        assert_eq!(left.get(Work::Parse), 1, "the work outside operators stays");

        let mut plain = Counting {
            child: Some(Box::new(Counting {
                child: None,
                own: 3,
            })),
            own: 2,
        };
        let _ = plain.next().unwrap();
        assert_eq!(
            take().get(Work::RowBuilt),
            5,
            "unprofiled, the thread holds the total"
        );
    }

    /// An operator that counts `own` rows built, then panics.
    #[cfg(grafeo_work_counters)]
    struct Panicking {
        own: u64,
    }

    #[cfg(grafeo_work_counters)]
    impl Operator for Panicking {
        fn next(&mut self) -> OperatorResult {
            grafeo_common::work::count(grafeo_common::work::Work::RowBuilt, self.own);
            panic!("an operator panics");
        }
        fn reset(&mut self) {}
        fn name(&self) -> &'static str {
            "Panicking"
        }
        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// A child that panics gives the outer tally back as it unwinds: what was counted before it
    /// ran stays where it was, and the child's own work goes to the child.
    #[cfg(grafeo_work_counters)]
    #[test]
    fn a_panicking_child_leaves_the_outer_tally_intact() {
        use grafeo_common::work::{Work, count, take};

        let _ = take();
        let stats = Arc::new(Mutex::new(ProfileStats::default()));
        let mut child = ProfiledOperator::new(Box::new(Panicking { own: 4 }), Arc::clone(&stats));
        count(Work::RowBuilt, 2);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| child.next()));
        assert!(unwound.is_err());
        assert_eq!(
            take().get(Work::RowBuilt),
            2,
            "the outer tally is back, without the child's work"
        );
        assert_eq!(stats.lock().work.get(Work::RowBuilt), 4);
    }

    /// A push operator that counts `own` rows built per push and hands the chunk on.
    #[cfg(grafeo_work_counters)]
    struct Passing {
        own: u64,
    }

    #[cfg(grafeo_work_counters)]
    impl PushOperator for Passing {
        fn push(&mut self, chunk: DataChunk, sink: &mut dyn Sink) -> Result<bool, OperatorError> {
            grafeo_common::work::count(grafeo_common::work::Work::RowBuilt, self.own);
            sink.consume(chunk)
        }
        fn finalize(&mut self, _sink: &mut dyn Sink) -> Result<(), OperatorError> {
            Ok(())
        }
        fn name(&self) -> &'static str {
            "Passing"
        }
    }

    /// A sink that counts `own` rows built per chunk it consumes, as an unwrapped parent would.
    #[cfg(grafeo_work_counters)]
    struct CountingSink {
        own: u64,
    }

    #[cfg(grafeo_work_counters)]
    impl Sink for CountingSink {
        fn consume(&mut self, _chunk: DataChunk) -> Result<bool, OperatorError> {
            grafeo_common::work::count(grafeo_common::work::Work::RowBuilt, self.own);
            Ok(true)
        }
        fn finalize(&mut self) -> Result<(), OperatorError> {
            Ok(())
        }
        fn name(&self) -> &'static str {
            "CountingSink"
        }
        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
            self
        }
    }

    /// A pushed operator's line holds its own work, not the work of the sink it pushes into; that
    /// work goes to the thread's tally, with what was counted before, as without the wrapper.
    #[cfg(grafeo_work_counters)]
    #[test]
    fn a_pushed_operator_hands_its_sinks_work_to_the_outer_tally() {
        use grafeo_common::work::{Work, count, take};

        let _ = take();
        let stats = Arc::new(Mutex::new(ProfileStats::default()));
        let mut operator =
            ProfiledPushOperator::new(Box::new(Passing { own: 3 }), Arc::clone(&stats));
        let mut sink = CountingSink { own: 5 };
        count(Work::RowBuilt, 1);
        let chunk = MockOperator::new(1, 4).next().unwrap().unwrap();
        assert!(operator.push(chunk, &mut sink).unwrap());
        assert_eq!(stats.lock().work.get(Work::RowBuilt), 3, "its own work");
        assert_eq!(stats.lock().rows_out, 4);
        assert_eq!(
            take().get(Work::RowBuilt),
            1 + 5,
            "the sink's work and the work before it are the thread's"
        );
    }

    #[test]
    fn profiled_operator_delegates_name() {
        let mock = MockOperator::new(0, 0);
        let stats = Arc::new(Mutex::new(ProfileStats::default()));
        let profiled = ProfiledOperator::new(Box::new(mock), Arc::clone(&stats));
        assert_eq!(profiled.name(), "MockOperator");
    }
}
