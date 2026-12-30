//! Packs the sparse chunks of an input, for an operator that keeps them.

use super::chunk::{DEFAULT_CHUNK_SIZE, DataChunk};
use super::memory::chunk_heap_bytes;
use super::operators::{Operator, OperatorResult};

/// How much the values of a held chunk may take on the heap before no more rows
/// move into it: they are counted only once it comes out.
const HEAP_LIMIT: usize = 1 << 20;

/// Gives the chunks of an input so that keeping them costs what
/// [`chunk_bytes`](super::memory::chunk_bytes) counts.
///
/// Under a write that takes its rows one at a time, a lookup gives a chunk per
/// row, and a chunk can have room for [`DEFAULT_CHUNK_SIZE`] rows whatever it
/// holds. So the rows of chunks less than half full move together, in order,
/// while a fuller chunk stays whole. A chunk that comes out has no more room
/// for values than its rows are counted for. Rows with large values come out
/// in smaller chunks, so that they are counted soon.
///
/// A sink [pushes](Self::push) its chunks and takes the last with
/// [`finish`](Self::finish); an operator that pulls its input calls
/// [`next`](Self::next). Rows are held in at most one chunk, not counted until
/// it comes out.
#[derive(Default)]
pub struct ChunkPacker {
    held: Option<DataChunk>,
    /// Whether the rows of other chunks may still move into the held one.
    open: bool,
    /// What the values of the held chunk take on the heap, while it is open.
    heap: usize,
    /// Whether a chunk with rows came in: one without is given out only if it
    /// is all there is, for its column types.
    has_rows: bool,
    /// Whether the input of `next` ended.
    ended: bool,
}

impl ChunkPacker {
    /// Takes the next chunk, and returns one that no other rows move into.
    #[must_use]
    pub fn push(&mut self, chunk: DataChunk) -> Option<DataChunk> {
        let rows = chunk.row_count();
        if rows == 0 {
            if !self.has_rows && self.held.is_none() {
                self.held = Some(chunk);
            }
            return None;
        }
        if !self.has_rows {
            self.has_rows = true;
            self.held = None;
        }
        let sparse = rows < DEFAULT_CHUNK_SIZE / 2;
        if sparse
            && self.open
            && let Some(held) = &mut self.held
            && held.row_count() + rows <= DEFAULT_CHUNK_SIZE
            && held.same_column_types(&chunk)
        {
            if held.selection().is_some() {
                *held = selected(held);
                self.heap = chunk_heap_bytes(held);
            }
            held.append(&chunk);
            self.heap = self.heap.saturating_add(chunk_heap_bytes(&chunk));
            self.open = self.heap < HEAP_LIMIT;
            return None;
        }
        self.heap = if sparse { chunk_heap_bytes(&chunk) } else { 0 };
        self.open = sparse && self.heap < HEAP_LIMIT;
        self.held.replace(chunk).map(without_hidden_rows)
    }

    /// The rows still held; more chunks may follow. A small statement has this
    /// one chunk, so it is copied to leave out the rows it does not select only
    /// where the values are large, which count with those of the others.
    #[must_use]
    pub fn finish(&mut self) -> Option<DataChunk> {
        let held = self.held.take()?;
        Some(if self.open {
            held.fitted()
        } else {
            without_hidden_rows(held)
        })
    }

    /// The next packed chunk of `input`, `None` at its end, after which `input`
    /// is not asked again. Checks the deadline for each chunk it reads.
    ///
    /// # Errors
    ///
    /// Returns the error of `input`, or of a deadline that passed.
    pub fn next(&mut self, input: &mut dyn Operator) -> OperatorResult {
        while !self.ended {
            let Some(chunk) = input.next()? else {
                self.ended = true;
                return Ok(self.finish());
            };
            super::deadline::check()?;
            if let Some(packed) = self.push(chunk) {
                return Ok(Some(packed));
            }
        }
        Ok(None)
    }
}

/// `chunk`, with its selected rows alone where they are few.
fn without_hidden_rows(chunk: DataChunk) -> DataChunk {
    if chunk.row_count() < DEFAULT_CHUNK_SIZE / 2 && chunk.selection().is_some() {
        selected(&chunk)
    } else {
        chunk.fitted()
    }
}

/// The selected rows of `chunk` alone.
fn selected(chunk: &DataChunk) -> DataChunk {
    let mut selected = DataChunk::with_capacity(&chunk.column_types(), chunk.row_count());
    selected.append(chunk);
    selected
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::chunk::{ChunkZoneHints, DataChunkBuilder};
    use crate::execution::memory::chunk_bytes;
    use crate::execution::selection::SelectionVector;
    use crate::execution::vector::ValueVector;
    use grafeo_common::types::{LogicalType, Value};
    use std::collections::VecDeque;

    /// The rows from which a chunk stays whole.
    const HALF: i64 = 1024;

    /// A chunk with room for `room` rows that holds `rows` in a column of type
    /// `of`.
    fn integers(of: LogicalType, rows: std::ops::Range<i64>, room: usize) -> DataChunk {
        let mut builder = DataChunkBuilder::with_capacity(&[of], room);
        for value in rows {
            let column = builder.column_mut(0).unwrap();
            column.push_value(Value::Int64(value));
            builder.advance_row();
        }
        builder.finish()
    }

    fn full_room(rows: std::ops::Range<i64>) -> DataChunk {
        integers(LogicalType::Int64, rows, DEFAULT_CHUNK_SIZE)
    }

    fn selecting(mut chunk: DataChunk, keep: impl Fn(usize) -> bool) -> DataChunk {
        let rows = chunk.total_row_count();
        chunk.set_selection(SelectionVector::from_predicate(rows, keep));
        chunk
    }

    /// Chunks given out as they are; it must not be asked after its end.
    struct Chunks(Option<VecDeque<DataChunk>>);

    impl Operator for Chunks {
        fn next(&mut self) -> OperatorResult {
            let chunks = self.0.as_mut().expect("not asked after the end");
            let chunk = chunks.pop_front();
            if chunk.is_none() {
                self.0 = None;
            }
            Ok(chunk)
        }

        fn reset(&mut self) {}

        fn name(&self) -> &'static str {
            "Chunks"
        }

        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any + Send> {
            self
        }
    }

    /// What the packer makes of `chunks`; pushed, they give the same, and no
    /// chunk has more room for values than it is counted for.
    fn packed(chunks: impl Fn() -> Vec<DataChunk>) -> Vec<DataChunk> {
        let mut input = Chunks(Some(chunks().into()));
        let mut packer = ChunkPacker::default();
        let mut out = Vec::new();
        while let Some(chunk) = packer.next(&mut input).unwrap() {
            out.push(chunk);
        }
        assert!(packer.next(&mut input).unwrap().is_none());

        let mut packer = ChunkPacker::default();
        let mut pushed: Vec<DataChunk> = chunks()
            .into_iter()
            .filter_map(|chunk| packer.push(chunk))
            .collect();
        pushed.extend(packer.finish());
        assert_eq!(sizes(&pushed), sizes(&out));
        assert_eq!(rows(&pushed), rows(&out));
        for chunk in &out {
            let room: usize = chunk.columns().iter().map(ValueVector::slot_bytes).sum();
            let counted = chunk_bytes(chunk) - size_of::<DataChunk>();
            assert!(room <= counted, "{room} bytes of room, {counted} counted");
            assert!(chunk.capacity() >= chunk.total_row_count());
        }
        out
    }

    fn sizes(chunks: &[DataChunk]) -> Vec<usize> {
        chunks.iter().map(DataChunk::row_count).collect()
    }

    /// The selected rows of the first column.
    fn rows(chunks: &[DataChunk]) -> Vec<Value> {
        let mut rows = Vec::new();
        for chunk in chunks {
            if let Some(column) = chunk.column(0) {
                rows.extend(
                    chunk
                        .selected_indices()
                        .map(|i| column.get_value(i).unwrap()),
                );
            }
        }
        rows
    }

    fn values(rows: impl IntoIterator<Item = i64>) -> Vec<Value> {
        rows.into_iter().map(Value::Int64).collect()
    }

    /// Sparse chunks move together, only the rows they select, and a chunk at
    /// least half full stays whole; the order holds.
    #[test]
    fn the_rows_of_sparse_chunks_move_together() {
        let out = packed(|| {
            let mut chunks: Vec<DataChunk> = (0..3000).map(|i| full_room(i..i + 1)).collect();
            chunks.push(selecting(full_room(3000..3010), |row| row == 4));
            chunks.push(full_room(0..0));
            chunks.push(full_room(4000..4000 + HALF));
            chunks.push(full_room(6000..6000 + HALF - 1));
            chunks.push(full_room(8000..8002));
            chunks
        });
        assert_eq!(sizes(&out), [2048, 953, 1024, 1025]);
        let expected = (0..3000)
            .chain([3004])
            .chain(4000..4000 + HALF)
            .chain(6000..6000 + HALF - 1)
            .chain(8000..8002);
        assert_eq!(rows(&out), values(expected));
    }

    /// Of a first chunk only the selected rows are kept, and rows that do not
    /// fit start the next chunk.
    #[test]
    fn a_selection_comes_first_and_rows_do_not_fit() {
        let out = packed(|| {
            vec![
                selecting(full_room(0..2000), |row| (1000..1900).contains(&row)),
                full_room(3000..3900),
                full_room(5000..5900),
            ]
        });
        assert_eq!(sizes(&out), [1800, 900]);
        assert_eq!(out[0].total_row_count(), 1800);
        let expected = (1000..1900).chain(3000..3900).chain(5000..5900);
        assert_eq!(rows(&out), values(expected));
    }

    /// Columns of another type start a new chunk, and a generic column keeps no
    /// room that its rows are not counted for.
    #[test]
    fn a_column_of_another_type_starts_a_chunk() {
        let any = |rows| integers(LogicalType::Any, rows, DEFAULT_CHUNK_SIZE);
        let out = packed(|| {
            vec![
                full_room(0..1),
                any(1..2),
                any(2..4),
                full_room(4..5),
                any(5..5 + HALF),
            ]
        });
        assert_eq!(sizes(&out), [1, 3, 1, 1024]);
        assert_eq!(rows(&out), values(0..5 + HALF));
        // One value pushed into no room makes room for four.
        let out = packed(|| vec![integers(LogicalType::Any, 0..1, 0)]);
        assert_eq!(sizes(&out), [1]);
    }

    /// Rows with large values do not wait for a full chunk: two of 400 KiB stay
    /// under the limit, the third closes the chunk.
    #[test]
    fn large_values_come_out_soon() {
        let items = (400 << 10) / size_of::<Value>();
        let list = Value::List(vec![Value::Int64(1); items].into());
        let text = Value::from("x".repeat(400 << 10));
        for (of, value) in [(LogicalType::String, text), (LogicalType::Any, list)] {
            let row = || {
                let mut builder = DataChunkBuilder::with_capacity(std::slice::from_ref(&of), 1);
                builder.column_mut(0).unwrap().push_value(value.clone());
                builder.advance_row();
                builder.finish()
            };
            let out = packed(|| (0..7).map(|_| row()).collect());
            assert_eq!(sizes(&out), [3, 3, 1], "{of:?}");

            let one_of_ten = || {
                let mut builder = DataChunkBuilder::with_capacity(std::slice::from_ref(&of), 10);
                for _ in 0..10 {
                    builder.column_mut(0).unwrap().push_value(value.clone());
                    builder.advance_row();
                }
                selecting(builder.finish(), |row| row == 4)
            };
            let out = packed(|| vec![one_of_ten()]);
            assert_eq!(
                out[0].total_row_count(),
                1,
                "{of:?}: nine rows are not counted"
            );
        }
    }

    /// A full generic column with a null and a selection comes out as it came:
    /// the bitmap and the selection are not part of the room for values.
    #[test]
    fn a_full_chunk_is_unchanged() {
        let full = i64::try_from(DEFAULT_CHUNK_SIZE).unwrap();
        let out = packed(|| {
            let mut chunk = integers(LogicalType::Any, 0..full, DEFAULT_CHUNK_SIZE);
            chunk.column_mut(0).unwrap().set_null(3);
            vec![selecting(chunk, |row| row != 5)]
        });
        assert_eq!(sizes(&out), [DEFAULT_CHUNK_SIZE - 1]);
        assert_eq!(out[0].total_row_count(), DEFAULT_CHUNK_SIZE);
        assert!(out[0].column(0).unwrap().is_null(3));
    }

    /// Rows without columns are counted; chunks without rows are dropped,
    /// unless one is all there is.
    #[test]
    fn chunks_without_columns_and_without_rows() {
        let bare = |rows| {
            let mut chunk = DataChunk::with_capacity(&[], rows);
            chunk.set_count(rows);
            chunk
        };
        let out = packed(|| vec![bare(1), bare(2), bare(1)]);
        assert_eq!(sizes(&out), [4]);

        let typed = |of| DataChunk::with_capacity(&[of], DEFAULT_CHUNK_SIZE);
        let out = packed(|| vec![typed(LogicalType::Node), typed(LogicalType::Edge)]);
        assert_eq!(sizes(&out), [0]);
        assert_eq!(out[0].column_types(), [LogicalType::Node]);
        let out = packed(|| vec![typed(LogicalType::Node), full_room(0..1), full_room(0..0)]);
        assert_eq!(sizes(&out), [1]);
        assert!(packed(Vec::new).is_empty());
    }

    /// The first sparse chunk is not copied, and what was known of its values
    /// does not outlive rows that move into it.
    #[test]
    fn the_first_sparse_chunk_takes_the_rows() {
        let hinted = || {
            let mut chunk = full_room(0..600);
            chunk.set_zone_hints(ChunkZoneHints::default());
            chunk
        };
        let start = |chunk: &DataChunk| chunk.column(0).unwrap().as_int64_slice().unwrap().as_ptr();
        let chunk = hinted();
        let before = start(&chunk);
        let mut packer = ChunkPacker::default();
        assert!(packer.push(chunk).is_none());
        let alone = packer.finish().unwrap();
        assert_eq!(start(&alone), before);
        assert!(alone.zone_hints().is_some());

        let one_of_ten = |from| selecting(full_room(from..from + 10), |row| row == 4);
        let out = packed(|| vec![one_of_ten(0)]);
        assert_eq!((sizes(&out), rows(&out)), (vec![1], values([4])));
        assert_eq!(out[0].total_row_count(), 10, "a chunk alone is not copied");
        let out = packed(|| vec![one_of_ten(0), full_room(20..20 + HALF)]);
        assert_eq!(rows(&out), values([4].into_iter().chain(20..20 + HALF)));
        assert_eq!(out[0].total_row_count(), 1, "one of many is");

        let out = packed(|| vec![hinted(), full_room(600..601)]);
        assert_eq!(sizes(&out), [601]);
        assert!(out[0].zone_hints().is_none());
    }

    /// The rows held are given out in the middle of an input too, and more may
    /// follow.
    #[test]
    fn finishing_in_the_middle_of_an_input() {
        let mut packer = ChunkPacker::default();
        assert!(packer.push(full_room(0..2)).is_none());
        assert_eq!(rows(&Vec::from_iter(packer.finish())), values(0..2));
        assert!(packer.finish().is_none());
        assert!(packer.push(full_room(0..0)).is_none());
        assert!(packer.finish().is_none(), "rows came before");
        assert!(packer.push(full_room(2..3)).is_none());
        assert_eq!(rows(&Vec::from_iter(packer.finish())), values(2..3));
    }
}
