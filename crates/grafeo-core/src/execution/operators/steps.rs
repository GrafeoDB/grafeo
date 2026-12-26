//! Operators that each read the rows of the one before, run in a loop.
//!
//! A filter with many `EXISTS` is a join per `EXISTS`, each over the rows of
//! the one before. As operators that hold each other they would nest as deep
//! as the filter is long, in `next`, `reset` and drop, and a long filter would
//! overflow the stack. [`Steps`] keeps them in a list: each step reads its rows
//! from a queue, which the loop fills with what the step before it returns.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::Mutex;

use super::{DataChunk, Operator, OperatorResult};
use crate::execution::memory::{OperatorMemory, capture, chunk_bytes};

/// Builds a chain of operators, each over the rows of the one before.
pub struct Steps {
    /// The operator the first step reads, until there is one.
    source: Option<Box<dyn Operator>>,
    steps: Vec<Step>,
}

struct Step {
    operator: Box<dyn Operator>,
    /// The rows it reads; `None` for the first step, which reads its input
    /// directly.
    input: Option<Arc<StepQueue>>,
}

impl Steps {
    /// A chain over the rows of `source`, without a step yet.
    #[must_use]
    pub fn over(source: Box<dyn Operator>) -> Self {
        Self {
            source: Some(source),
            steps: Vec::new(),
        }
    }

    /// Adds the operator `step` makes over the rows of the chain so far.
    /// `whole`: it reads all of them before it returns its first, so it is
    /// asked only once they are complete.
    ///
    /// # Errors
    ///
    /// The error of `step`, after which the chain is of no use.
    pub fn add<E>(
        &mut self,
        whole: bool,
        step: impl FnOnce(Box<dyn Operator>) -> Result<Box<dyn Operator>, E>,
    ) -> Result<(), E> {
        let (rows, input): (Box<dyn Operator>, _) = match self.source.take() {
            Some(source) => (source, None),
            None => {
                let queue = Arc::new(StepQueue::new(whole));
                (Box::new(StepInput(Arc::clone(&queue))), Some(queue))
            }
        };
        let operator = step(rows)?;
        self.steps.push(Step { operator, input });
        Ok(())
    }

    /// The chain as one operator: its source or its only step as it is.
    #[must_use]
    pub fn into_operator(mut self) -> Box<dyn Operator> {
        if let Some(source) = self.source {
            return source;
        }
        if self.steps.len() == 1
            && let Some(step) = self.steps.pop()
        {
            return step.operator;
        }
        Box::new(StepsOperator {
            steps: self.steps,
            ended: 0,
        })
    }
}

/// The rows one step returned and the next has not read yet.
struct StepQueue {
    /// Whether the step that reads it wants all of its rows at once: only
    /// then does it hold more than one chunk, and counts them.
    whole: bool,
    state: Mutex<QueueState>,
}

struct QueueState {
    chunks: VecDeque<DataChunk>,
    /// What a `whole` queue holds under the statement's memory, captured at
    /// construction (see [`capture`]). It cannot spill: past the query memory
    /// limit or the memory limit it fails with `GRAFEO-S001`.
    memory: OperatorMemory,
}

impl StepQueue {
    fn new(whole: bool) -> Self {
        Self {
            whole,
            state: Mutex::new(QueueState {
                chunks: VecDeque::new(),
                memory: capture(),
            }),
        }
    }

    fn push(&self, chunk: DataChunk) -> Result<(), super::OperatorError> {
        let mut state = self.state.lock();
        if self.whole {
            state.memory.add_with(|| chunk_bytes(&chunk))?;
        }
        state.chunks.push_back(chunk);
        Ok(())
    }

    /// The next chunk, which the queue then holds and counts no more.
    fn pop(&self) -> Option<DataChunk> {
        let mut state = self.state.lock();
        let chunk = state.chunks.pop_front()?;
        if self.whole && state.memory.counts() {
            let left = state.memory.bytes().saturating_sub(chunk_bytes(&chunk));
            state.memory.lower(left);
        }
        Some(chunk)
    }

    fn is_empty(&self) -> bool {
        self.state.lock().chunks.is_empty()
    }

    fn clear(&self) {
        let mut state = self.state.lock();
        state.chunks.clear();
        state.memory.clear();
    }
}

/// What a step reads its rows from. `None` means no rows for now: the loop
/// asks the step again once there are more, so an operator used as a step
/// asks its input again after a `None`.
struct StepInput(Arc<StepQueue>);

impl Operator for StepInput {
    fn next(&mut self) -> OperatorResult {
        Ok(self.0.pop())
    }

    fn reset(&mut self) {
        self.0.clear();
    }

    fn name(&self) -> &'static str {
        "StepInput"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Two or more steps, run in a loop (see [`Steps`]).
///
/// It asks the last step first, as an operator over the others would be, and
/// goes one step back when a step has no rows to read. So the steps prepare in
/// the same order, a chunk at a time comes from the source, and a reader that
/// stops early leaves the rest unread.
struct StepsOperator {
    steps: Vec<Step>,
    /// How many of the first steps have returned all of their rows.
    ended: usize,
}

impl Operator for StepsOperator {
    fn next(&mut self) -> OperatorResult {
        let last = self.steps.len() - 1;
        let mut at = last;
        while self.ended <= last {
            crate::execution::deadline::check()?;
            let more_to_come = self.ended < at;
            let step = &mut self.steps[at];
            let waits = more_to_come && step.input.as_ref().is_some_and(|input| input.whole);
            let chunk = if waits { None } else { step.operator.next()? };
            match chunk {
                Some(chunk) if at == last => return Ok(Some(chunk)),
                Some(chunk) => {
                    if let Some(next) = &self.steps[at + 1].input {
                        next.push(chunk)?;
                        // One that waits for all of its rows is not asked yet.
                        if !next.whole {
                            at += 1;
                        }
                    }
                }
                None if more_to_come
                    && (waits || step.input.as_ref().is_some_and(|input| input.is_empty())) =>
                {
                    at -= 1;
                }
                // It returned all of its rows, or wants no more of those left
                // (a join with nothing to join): neither do the steps before.
                None => {
                    if let Some(input) = &step.input {
                        input.clear();
                    }
                    self.ended = at + 1;
                    at = last.min(at + 1);
                }
            }
        }
        Ok(None)
    }

    fn reset(&mut self) {
        for step in &mut self.steps {
            step.operator.reset();
        }
        self.ended = 0;
    }

    fn name(&self) -> &'static str {
        "Steps"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use grafeo_common::types::{LogicalType, Value};

    use super::super::{
        ApplyOperator, DelimBuffer, DelimReplayOperator, DelimValuesOperator, HashJoinOperator,
        JoinType, NestedLoopJoinOperator, ParameterScanOperator, ParameterState,
    };
    use super::*;
    use crate::execution::vector::ValueVector;

    fn chunk(values: &[i64]) -> DataChunk {
        let mut column = ValueVector::with_type(LogicalType::Int64);
        for &value in values {
            column.push_int64(value);
        }
        DataChunk::new(vec![column])
    }

    /// Gives `chunks` one at a time and counts those read.
    struct Source {
        chunks: Vec<Vec<i64>>,
        at: usize,
        read: Arc<AtomicUsize>,
    }

    impl Operator for Source {
        fn next(&mut self) -> OperatorResult {
            let Some(values) = self.chunks.get(self.at) else {
                return Ok(None);
            };
            self.at += 1;
            self.read.fetch_add(1, Ordering::Relaxed);
            Ok(Some(chunk(values)))
        }

        fn reset(&mut self) {
            self.at = 0;
        }

        fn name(&self) -> &'static str {
            "Source"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    fn source(chunks: &[&[i64]]) -> (Box<dyn Operator>, Arc<AtomicUsize>) {
        let read = Arc::new(AtomicUsize::new(0));
        let operator = Source {
            chunks: chunks.iter().map(|values| values.to_vec()).collect(),
            at: 0,
            read: Arc::clone(&read),
        };
        (Box::new(operator), read)
    }

    /// Adds a join of `kind` with the rows `keys`.
    fn join(steps: &mut Steps, kind: JoinType, width: usize, keys: &[i64]) {
        let (build, _) = source(&[keys]);
        let Ok(()) = steps.add(false, |rows| {
            Ok::<_, Infallible>(Box::new(HashJoinOperator::new(
                rows,
                build,
                vec![0],
                vec![0],
                kind,
                vec![LogicalType::Any; width],
            )) as Box<dyn Operator>)
        });
    }

    /// Adds a semi join on column 0 over its distinct values, all of which
    /// match: it reads its whole input first.
    fn delim(steps: &mut Steps) {
        let Ok(()) = steps.add(true, |rows| {
            let buffer = DelimBuffer::new(rows, vec![0]);
            Ok::<_, Infallible>(Box::new(HashJoinOperator::new(
                Box::new(DelimReplayOperator::new(Arc::clone(&buffer))),
                Box::new(DelimValuesOperator::new(buffer)),
                vec![0],
                vec![0],
                JoinType::Semi,
                vec![LogicalType::Any],
            )) as Box<dyn Operator>)
        });
    }

    /// The rows left in `operator`.
    fn rows(operator: &mut dyn Operator) -> Vec<Vec<Value>> {
        let mut rows = Vec::new();
        while let Some(chunk) = operator.next().unwrap() {
            for row in chunk.selected_indices() {
                rows.push(
                    chunk
                        .columns()
                        .iter()
                        .map(|column| column.get_value(row).unwrap_or(Value::Null))
                        .collect(),
                );
            }
        }
        rows
    }

    fn ints(values: &[i64]) -> Vec<Vec<Value>> {
        values.iter().map(|v| vec![Value::Int64(*v)]).collect()
    }

    #[test]
    fn without_a_second_step_there_is_no_loop() {
        let (input, _) = source(&[&[1]]);
        assert_eq!(Steps::over(input).into_operator().name(), "Source");
        let (input, _) = source(&[&[1]]);
        let mut steps = Steps::over(input);
        join(&mut steps, JoinType::Semi, 1, &[1]);
        assert_eq!(steps.into_operator().name(), "HashJoin");
    }

    #[test]
    fn semi_anti_and_mark_joins_over_several_chunks() {
        let (input, _) = source(&[&[1, 2, 3], &[4], &[5, 6, 7, 8]]);
        let mut steps = Steps::over(input);
        join(&mut steps, JoinType::Semi, 1, &[2, 4, 6, 8]);
        join(&mut steps, JoinType::Anti, 1, &[4]);
        join(&mut steps, JoinType::Mark, 2, &[8]);
        let mut operator = steps.into_operator();
        assert_eq!(operator.name(), "Steps");
        let expected = vec![
            vec![Value::Int64(2), Value::Bool(false)],
            vec![Value::Int64(6), Value::Bool(false)],
            vec![Value::Int64(8), Value::Bool(true)],
        ];
        assert_eq!(rows(operator.as_mut()), expected);
        assert!(operator.next().unwrap().is_none(), "it stays at its end");
        operator.reset();
        assert_eq!(rows(operator.as_mut()), expected, "after a reset");
        operator.reset();
        assert!(operator.next().unwrap().is_some());
        operator.reset();
        assert_eq!(rows(operator.as_mut()), expected, "reset halfway");
    }

    #[test]
    fn a_reader_that_stops_leaves_the_rest_unread() {
        let (input, read) = source(&[&[1], &[2], &[3]]);
        let mut steps = Steps::over(input);
        for _ in 0..40 {
            join(&mut steps, JoinType::Semi, 1, &[1, 2, 3]);
        }
        let mut operator = steps.into_operator();
        assert!(operator.next().unwrap().is_some());
        assert_eq!(read.load(Ordering::Relaxed), 1);
    }

    /// A cross join with no rows on its right ends without reading its left.
    #[test]
    fn a_step_that_wants_no_more_ends_the_chain() {
        let (input, read) = source(&[&[1], &[2], &[3]]);
        let mut steps = Steps::over(input);
        join(&mut steps, JoinType::Semi, 1, &[1, 2, 3]);
        let (nothing, _) = source(&[]);
        let Ok(()) = steps.add(false, |rows| {
            Ok::<_, Infallible>(Box::new(NestedLoopJoinOperator::new(
                rows,
                nothing,
                None,
                JoinType::Cross,
                vec![LogicalType::Any; 2],
            )) as Box<dyn Operator>)
        });
        join(&mut steps, JoinType::Anti, 2, &[7]);
        let mut operator = steps.into_operator();
        assert_eq!(rows(operator.as_mut()), ints(&[]));
        assert!(read.load(Ordering::Relaxed) <= 1);
    }

    #[test]
    fn steps_that_read_their_whole_input_between_steps_that_do_not() {
        let (input, _) = source(&[&[1, 2], &[2, 3], &[4]]);
        let mut steps = Steps::over(input);
        delim(&mut steps);
        join(&mut steps, JoinType::Anti, 1, &[3]);
        delim(&mut steps);
        delim(&mut steps);
        join(&mut steps, JoinType::Semi, 1, &[2, 4]);
        let mut operator = steps.into_operator();
        assert_eq!(rows(operator.as_mut()), ints(&[2, 2, 4]));
        operator.reset();
        assert_eq!(rows(operator.as_mut()), ints(&[2, 2, 4]), "after a reset");
    }

    /// An `Apply` step is asked again for each chunk of the step before it.
    #[test]
    fn an_apply_goes_on_after_an_empty_queue() {
        let (input, _) = source(&[&[1], &[2], &[3]]);
        let mut steps = Steps::over(input);
        join(&mut steps, JoinType::Anti, 1, &[2]);
        for whole in [false, true] {
            let state = Arc::new(ParameterState::new(vec!["x".to_string()]));
            let inner = Box::new(ParameterScanOperator::new(Arc::clone(&state)));
            let Ok(()) = steps.add(whole, |rows| {
                let apply = ApplyOperator::new_correlated(rows, inner, state, vec![0]);
                let apply = if whole {
                    apply.with_outer_first()
                } else {
                    apply
                };
                Ok::<_, Infallible>(Box::new(apply) as Box<dyn Operator>)
            });
        }
        let mut operator = steps.into_operator();
        let expected = vec![vec![Value::Int64(1); 3], vec![Value::Int64(3); 3]];
        assert_eq!(rows(operator.as_mut()), expected);
        operator.reset();
        assert_eq!(rows(operator.as_mut()), expected, "after a reset");
    }

    /// Run, reset and dropped on a stack that a frame per step overflows.
    #[test]
    fn many_steps_need_no_stack_of_their_own() {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(|| {
                let (input, _) = source(&[&[1, 2, 3], &[4]]);
                let mut steps = Steps::over(input);
                for step in 0..5_000 {
                    if step % 50 == 0 {
                        delim(&mut steps);
                    } else {
                        join(&mut steps, JoinType::Semi, 1, &[2, 4]);
                    }
                }
                let mut operator = steps.into_operator();
                assert_eq!(rows(operator.as_mut()), ints(&[2, 4]));
                operator.reset();
                assert_eq!(rows(operator.as_mut()), ints(&[2, 4]));
            })
            .expect("spawn the thread")
            .join()
            .expect("the steps run on a small stack");
    }

    /// What waits for a step that reads its whole input counts under the
    /// statement's memory, and no more once the step has read it.
    #[test]
    fn a_queue_counts_what_it_holds_and_lets_go_of_what_is_read() {
        use crate::execution::memory::{OperatorMemoryContext, StatementMemory, enter};
        use grafeo_common::memory::buffer::BufferManager;

        let manager = BufferManager::with_budget(64 * 1024 * 1024);
        let _scope = enter(StatementMemory::Budgeted(OperatorMemoryContext::new(
            manager,
        )));
        let queue = StepQueue::new(true);
        let held = |queue: &StepQueue| queue.state.lock().memory.bytes();
        queue.push(chunk(&[1, 2, 3])).unwrap();
        let one = held(&queue);
        assert!(one > 0);
        queue.push(chunk(&[1, 2, 3])).unwrap();
        assert_eq!(held(&queue), 2 * one);
        queue.pop().unwrap();
        assert_eq!(held(&queue), one);
        queue.pop().unwrap();
        assert_eq!(held(&queue), 0);
        queue.push(chunk(&[1])).unwrap();
        queue.clear();
        assert_eq!(held(&queue), 0);
    }
}
