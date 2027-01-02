//! The shared left input of a delim join (DuckDB's name): the rows of a
//! semi or anti join's left side, read once, and the distinct values of the
//! columns the right side shares with it.
//!
//! A decorrelated `EXISTS { ... }` runs its subquery once, starting from the
//! distinct values of the variables it shares with the outer rows, instead of
//! once per row or once over every node: the subquery never sees a value no
//! outer row holds. [`DelimValuesOperator`] gives those values to the
//! subquery's plan, [`DelimReplayOperator`] gives the left rows to the join.

use std::collections::VecDeque;
use std::sync::Arc;

use grafeo_common::types::{LogicalType, Value};
use grafeo_common::utils::hash::FxHashSet;
use parking_lot::Mutex;

use super::{DataChunk, HashKey, Operator, OperatorResult};
use crate::execution::chunk::default_chunk_rows;
use crate::execution::vector::ValueVector;

/// The left input of a delim join, read the first time either side asks.
pub struct DelimBuffer {
    state: Mutex<DelimState>,
}

struct DelimState {
    /// The left input.
    source: Box<dyn Operator>,
    /// The positions of the shared columns in its rows.
    key_columns: Vec<usize>,
    /// Whether `source` has been read since the last reset.
    filled: bool,
    /// The left rows not yet given to the join.
    chunks: VecDeque<DataChunk>,
    /// The distinct values of the key columns, in chunks.
    distinct: Vec<DataChunk>,
    /// Counts the fills, so a reader of `distinct` sees a refill.
    generation: u64,
    /// What it holds under the statement's memory, captured at construction
    /// (see [`capture`](crate::execution::memory::capture)); it counts nothing
    /// outside a budgeted statement. The buffer cannot spill: past the query memory limit or the
    /// memory limit it fails with `GRAFEO-S001`.
    memory: crate::execution::memory::OperatorMemory,
    /// The most rows of a chunk it hands on.
    chunk_rows: usize,
}

impl DelimBuffer {
    /// A buffer over `source`, whose columns `key_columns` the right side
    /// shares.
    #[must_use]
    pub fn new(source: Box<dyn Operator>, key_columns: Vec<usize>) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(DelimState {
                source,
                key_columns,
                filled: false,
                chunks: VecDeque::new(),
                distinct: Vec::new(),
                generation: 0,
                memory: crate::execution::memory::capture(),
                chunk_rows: default_chunk_rows(),
            }),
        })
    }

    /// Reads the left input and collects its distinct key values, once.
    fn fill(state: &mut DelimState) -> Result<(), super::OperatorError> {
        if state.filled {
            return Ok(());
        }
        // By the key the join looks its rows up with.
        let mut seen: FxHashSet<HashKey> = FxHashSet::default();
        let mut builder: Option<Vec<ValueVector>> = None;
        let mut distinct = Vec::new();
        let mut kept: usize = 0;
        while let Some(chunk) = state.source.next()? {
            // The values stay in the types of the chunk they come from. The sides
            // of a union differ (null in one, a node in the next), and in a
            // column of another type a node's id would be a number.
            let fits = |vectors: &Vec<ValueVector>| {
                vectors
                    .iter()
                    .zip(&state.key_columns)
                    .all(|(vector, &column)| {
                        chunk
                            .column(column)
                            .is_some_and(|values| values.data_type() == vector.data_type())
                    })
            };
            if builder.as_ref().is_some_and(|vectors| !fits(vectors)) {
                distinct.extend(
                    builder
                        .take()
                        .map(|vectors| DataChunk::new(vectors).fitted()),
                );
            }
            for row in chunk.selected_indices() {
                if !seen.insert(HashKey::of_row(&chunk, row, &state.key_columns)?) {
                    continue;
                }
                let vectors = builder.get_or_insert_with(|| {
                    state
                        .key_columns
                        .iter()
                        .map(|&column| {
                            let data_type = chunk
                                .column(column)
                                .map_or(LogicalType::Any, |values| values.data_type().clone());
                            ValueVector::with_capacity(data_type, state.chunk_rows)
                        })
                        .collect()
                });
                for (vector, &column) in vectors.iter_mut().zip(&state.key_columns) {
                    vector.push_value(
                        chunk
                            .column(column)
                            .and_then(|values| values.get_value(row))
                            .unwrap_or(Value::Null),
                    );
                }
                if vectors.first().map_or(0, ValueVector::len) >= state.chunk_rows {
                    distinct.push(DataChunk::new(builder.take().unwrap_or_default()));
                }
            }
            // The left rows it keeps and their distinct keys, against the
            // statement's memory: a chunk at a time, a compare within the
            // grant.
            if state.memory.counts() {
                kept = kept.saturating_add(crate::execution::memory::chunk_bytes(&chunk));
                let keys = seen.capacity().saturating_mul(
                    state.key_columns.len().max(1) * 2 * std::mem::size_of::<HashKey>(),
                );
                state.memory.set(kept.saturating_add(keys))?;
            }
            state.chunks.push_back(chunk);
        }
        if let Some(vectors) = builder.take()
            && vectors.first().is_some_and(|vector| !vector.is_empty())
        {
            distinct.push(DataChunk::new(vectors));
        }
        state.distinct = distinct;
        state.filled = true;
        state.generation += 1;
        Ok(())
    }

    /// Forgets what was read, so the next read starts the left input again.
    fn reset(&self) {
        let mut state = self.state.lock();
        state.source.reset();
        state.filled = false;
        state.chunks.clear();
        state.distinct.clear();
        state.memory.clear();
    }
}

/// The left side of a delim join: the rows of the buffered left input.
pub struct DelimReplayOperator {
    buffer: Arc<DelimBuffer>,
}

impl DelimReplayOperator {
    /// The rows of `buffer`'s left input.
    #[must_use]
    pub fn new(buffer: Arc<DelimBuffer>) -> Self {
        Self { buffer }
    }
}

impl Operator for DelimReplayOperator {
    fn next(&mut self) -> OperatorResult {
        let mut state = self.buffer.state.lock();
        DelimBuffer::fill(&mut state)?;
        Ok(state.chunks.pop_front())
    }

    /// Starts the left input again: the join runs anew.
    fn reset(&mut self) {
        self.buffer.reset();
    }

    fn name(&self) -> &'static str {
        "DelimReplay"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// The leaf a decorrelated subquery starts from: the distinct values of the
/// shared columns of the buffered left input.
pub struct DelimValuesOperator {
    buffer: Arc<DelimBuffer>,
    next: usize,
    generation: u64,
}

impl DelimValuesOperator {
    /// The distinct key values of `buffer`.
    #[must_use]
    pub fn new(buffer: Arc<DelimBuffer>) -> Self {
        Self {
            buffer,
            next: 0,
            generation: 0,
        }
    }
}

impl Operator for DelimValuesOperator {
    fn next(&mut self) -> OperatorResult {
        let mut state = self.buffer.state.lock();
        DelimBuffer::fill(&mut state)?;
        if state.generation != self.generation {
            self.generation = state.generation;
            self.next = 0;
        }
        let chunk = state.distinct.get(self.next).cloned();
        self.next += 1;
        Ok(chunk)
    }

    /// Reads the values again; the left input is not read again (an operator
    /// above may scan this leaf more than once).
    fn reset(&mut self) {
        self.next = 0;
    }

    fn name(&self) -> &'static str {
        "DelimScan"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use grafeo_common::types::NodeId;

    use super::*;

    struct Chunks(std::vec::IntoIter<DataChunk>);

    impl Operator for Chunks {
        fn next(&mut self) -> OperatorResult {
            Ok(self.0.next())
        }

        fn reset(&mut self) {}

        fn name(&self) -> &'static str {
            "Chunks"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// A column of any type with only nulls, then a node column, and the other
    /// way round: the distinct values are the null and the nodes, once each,
    /// never the numbers of their ids.
    #[test]
    fn distinct_values_keep_the_type_of_their_chunk() {
        let nulls = || {
            let mut column = ValueVector::with_type(LogicalType::Any);
            column.push_value(Value::Null);
            column.push_value(Value::Null);
            DataChunk::new(vec![column])
        };
        let nodes = |ids: &[u64]| {
            let mut column = ValueVector::with_type(LogicalType::Node);
            for &id in ids {
                column.push_node_id(NodeId::new(id));
            }
            DataChunk::new(vec![column])
        };
        for chunks in [
            vec![nulls(), nodes(&[7, 8, 7]), nodes(&[9, 8])],
            vec![nodes(&[7, 8, 7]), nulls(), nodes(&[9, 8]), nulls()],
        ] {
            let buffer = DelimBuffer::new(Box::new(Chunks(chunks.into_iter())), vec![0]);
            let mut values = DelimValuesOperator::new(buffer);
            let mut found = Vec::new();
            while let Some(chunk) = values.next().unwrap() {
                let column = chunk.column(0).unwrap();
                found.extend((0..chunk.row_count()).map(|row| column.kept_value(row).unwrap()));
            }
            found.sort_by_key(|value| format!("{value:?}"));
            let node = |id| Value::NodeRef(NodeId::new(id));
            assert_eq!(found, [node(7), node(8), node(9), Value::Null]);
        }
    }
}
