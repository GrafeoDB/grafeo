//! Eager operator: reads its whole input before it returns a row.

use std::collections::VecDeque;

use grafeo_common::types::Value;

use super::{DataChunk, Operator, OperatorError, OperatorResult};
use crate::execution::chunk::DataChunkBuilder;
use crate::execution::memory::OperatorMemory;
use crate::execution::packer::ChunkPacker;

/// Reads its whole input before it returns the first chunk, then returns the
/// input's rows in order, those of sparse chunks together (see
/// [`ChunkPacker`]).
///
/// Placed above a writing input, it lets what reads the store above it see
/// all of what the input writes, as clause-at-a-time semantics ask: in
/// `UNWIND ... MERGE (h:Hub) CREATE (h)-[:R]->(:Q) WITH h MATCH (h)-[:R]->(q)`
/// each row sees every edge, also those that later rows create. Without it,
/// rows flow up one at a time and a row sees only what the rows before it
/// wrote.
pub struct EagerOperator {
    input: Box<dyn Operator>,
    /// The input's rows, once it is read.
    chunks: Option<VecDeque<DataChunk>>,
    /// What it holds under the statement's memory, captured at construction
    /// (see [`capture`](crate::execution::memory::capture)); it counts nothing
    /// outside a budgeted statement. It cannot spill: past the query memory limit or the
    /// memory limit it fails with `GRAFEO-S001`, except a delete's (see
    /// [`forced`](Self::forced)), which passes the memory limit.
    memory: OperatorMemory,
}

impl EagerOperator {
    /// Creates an eager operator over `input`.
    pub fn new(input: Box<dyn Operator>) -> Self {
        Self {
            input,
            chunks: None,
            memory: crate::execution::memory::capture(),
        }
    }

    /// Creates an eager operator over `input`, the rows of a delete: they bind at the query
    /// memory limit and pass the memory limit, so a full database can still delete (#450).
    pub fn forced(input: Box<dyn Operator>) -> Self {
        Self {
            input,
            chunks: None,
            memory: crate::execution::memory::capture().forced(),
        }
    }
}

/// The rows of an input while it is read.
#[derive(Default)]
struct Kept {
    packer: ChunkPacker,
    chunks: VecDeque<DataChunk>,
}

/// Keeps what was `read` from the input, packed, each chunk against the
/// statement's memory; whether the input goes on.
// Never inlined, and `kept` boxed: a chain of these steps adds up the frames
// of `next` under `input.next()`.
#[inline(never)]
fn keep(
    kept: &mut Kept,
    memory: &mut OperatorMemory,
    read: OperatorResult,
) -> Result<bool, OperatorError> {
    let chunk = read?;
    let goes_on = chunk.is_some();
    let packed = match chunk {
        Some(chunk) => {
            crate::execution::deadline::check()?;
            kept.packer.push(chunk)
        }
        None => kept.packer.finish(),
    };
    if let Some(chunk) = packed {
        memory.add_with(|| crate::execution::memory::chunk_bytes(&chunk))?;
        kept.chunks.push_back(chunk);
    }
    Ok(goes_on)
}

impl Operator for EagerOperator {
    fn next(&mut self) -> OperatorResult {
        if self.chunks.is_none() {
            let mut kept = Box::<Kept>::default();
            while keep(&mut kept, &mut self.memory, self.input.next())? {}
            self.chunks = Some(kept.chunks);
        }
        Ok(self.chunks.as_mut().and_then(VecDeque::pop_front))
    }

    fn reset(&mut self) {
        self.input.reset();
        self.chunks = None;
        self.memory.clear();
    }

    fn name(&self) -> &'static str {
        "Eager"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

/// Gives the rows of its input one chunk each, in order: for a write
/// below another write (`SET n.b = n.a, n.a = x` plans two), so each row
/// passes through the whole chain before the next row starts, as the
/// statement's rows apply one after the other. The input above it runs in
/// full chunks.
pub struct OneRowAtATimeOperator {
    input: Box<dyn Operator>,
    /// The chunk being given out, its selected rows, and the next of them.
    chunk: Option<(DataChunk, Vec<usize>, usize)>,
}

impl OneRowAtATimeOperator {
    /// Gives the rows of `input` one at a time.
    pub fn new(input: Box<dyn Operator>) -> Self {
        Self { input, chunk: None }
    }
}

impl Operator for OneRowAtATimeOperator {
    fn next(&mut self) -> OperatorResult {
        loop {
            if let Some((chunk, rows, next)) = &mut self.chunk
                && let Some(&row) = rows.get(*next)
            {
                *next += 1;
                let mut builder = DataChunkBuilder::with_capacity(&chunk.column_types(), 1);
                for column in 0..chunk.column_count() {
                    if let (Some(source), Some(target)) =
                        (chunk.column(column), builder.column_mut(column))
                    {
                        target.push_value(source.get_value(row).unwrap_or(Value::Null));
                    }
                }
                builder.advance_row();
                return Ok(Some(builder.finish()));
            }
            let Some(chunk) = self.input.next()? else {
                self.chunk = None;
                return Ok(None);
            };
            let rows = chunk.selected_indices().collect();
            self.chunk = Some((chunk, rows, 0));
        }
    }

    fn reset(&mut self) {
        self.input.reset();
        self.chunk = None;
    }

    fn name(&self) -> &'static str {
        "OneRowAtATime"
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
        self
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicI64, Ordering};

    use grafeo_common::types::{LogicalType, ReadView, Value};

    use super::*;
    use crate::execution::chunk::DataChunkBuilder;
    use crate::execution::operators::{
        ExpressionPredicate, FilterExpression, NodeSeekOperator, ParameterScanOperator,
        ParameterState, SeekKey, UnwindOperator,
    };
    use crate::graph::GraphStore;
    use crate::graph::rowgroup::RowGroupStore;

    /// An input that "writes" one unit per chunk it returns: three chunks of
    /// one row each, holding 1, 2 and 3.
    struct Writing {
        written: Arc<AtomicI64>,
        position: i64,
    }

    impl Operator for Writing {
        fn next(&mut self) -> OperatorResult {
            self.position += 1;
            assert!(self.position <= 4, "asked after its end");
            if self.position == 4 {
                return Ok(None);
            }
            self.written.fetch_add(1, Ordering::SeqCst);
            let mut builder = DataChunkBuilder::new(&[LogicalType::Int64]);
            builder
                .column_mut(0)
                .unwrap()
                .push_value(Value::Int64(self.position));
            builder.advance_row();
            Ok(Some(builder.finish()))
        }

        fn reset(&mut self) {
            self.position = 0;
        }

        fn name(&self) -> &'static str {
            "Writing"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// The (row, written) pairs read from `operator`: each row with what was
    /// written when it came out.
    fn seen(operator: &mut dyn Operator, written: &AtomicI64) -> Vec<(i64, i64)> {
        let mut rows = Vec::new();
        while let Some(chunk) = operator.next().unwrap() {
            for row in chunk.selected_indices() {
                let Some(Value::Int64(value)) = chunk.column(0).unwrap().get_value(row) else {
                    panic!("expected an integer");
                };
                rows.push((value, written.load(Ordering::SeqCst)));
            }
        }
        rows
    }

    /// Every row comes out after the whole input was read (written), in the
    /// input's order; the input alone passes each row on as it writes it.
    /// After a reset, the input is read again.
    #[test]
    fn every_row_comes_out_after_the_whole_input_is_read() {
        let written = Arc::new(AtomicI64::new(0));
        let mut lazy = Writing {
            written: Arc::clone(&written),
            position: 0,
        };
        assert_eq!(seen(&mut lazy, &written), [(1, 1), (2, 2), (3, 3)]);

        let written = Arc::new(AtomicI64::new(0));
        let mut eager = EagerOperator::new(Box::new(Writing {
            written: Arc::clone(&written),
            position: 0,
        }));
        assert_eq!(seen(&mut eager, &written), [(1, 3), (2, 3), (3, 3)]);
        assert!(eager.next().unwrap().is_none(), "the input stays read");
        eager.reset();
        assert_eq!(
            seen(&mut eager, &written),
            [(1, 6), (2, 6), (3, 6)],
            "a reset reads the input again"
        );
        assert_eq!(eager.name(), "Eager");
    }

    /// Under a write, an UNWIND and a seek over it give their rows one per
    /// chunk. The step keeps them in one chunk, in order: a chunk per row
    /// costs far more memory than the rows.
    #[test]
    fn the_rows_of_an_unwind_and_of_a_seek_are_kept_in_one_chunk() {
        let store = Arc::new(RowGroupStore::new());
        let nodes: Vec<_> = (0..100).map(|_| store.create_node(&["Person"])).collect();
        let ids: Vec<Value> = nodes
            .iter()
            .map(|node| Value::Int64(node.as_u64().cast_signed()))
            .collect();
        let unwind = || {
            let list = Arc::new(ParameterState::new(vec!["ids".to_string()]));
            list.set_values(vec![Value::List(ids.clone().into())]);
            UnwindOperator::new(
                Box::new(ParameterScanOperator::new(list)),
                0,
                "x".to_string(),
                vec![LogicalType::Any, LogicalType::Any],
                false,
                false,
            )
            .without_the_list()
            .row_at_a_time()
        };
        let seek = || {
            let store = Arc::clone(&store) as Arc<dyn GraphStore>;
            let view = ReadView::latest();
            let key = ExpressionPredicate::new(
                FilterExpression::Variable("x".to_string()),
                HashMap::from([("x".to_string(), 1)]),
                Arc::clone(&store),
                view,
            );
            NodeSeekOperator::new(store, Box::new(unwind()), SeekKey::Id, key, None, view)
        };
        let chunks = |mut operator: Box<dyn Operator>| {
            std::iter::from_fn(move || operator.next().unwrap()).collect::<Vec<_>>()
        };
        let sizes = |chunks: &[DataChunk]| -> Vec<usize> {
            chunks.iter().map(DataChunk::row_count).collect()
        };

        assert_eq!(sizes(&chunks(Box::new(unwind()))), [1; 100]);
        assert_eq!(sizes(&chunks(Box::new(seek()))), [1; 100]);

        let kept = chunks(Box::new(EagerOperator::new(Box::new(unwind()))));
        assert_eq!(sizes(&kept), [100], "the rows of the UNWIND");
        let items = kept[0].column(1).unwrap();
        assert!((0..100).all(|row| items.get_value(row).as_ref() == Some(&ids[row])));

        let kept = chunks(Box::new(EagerOperator::new(Box::new(seek()))));
        assert_eq!(sizes(&kept), [100], "the rows of the seek");
        let found = kept[0].column(2).unwrap();
        assert!((0..100).all(|row| found.get_node_id(row) == Some(nodes[row])));
    }
}
