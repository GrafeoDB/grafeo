//! What a write gathers under one hold of the store's read lock, set by a
//! test, and the tests that every batch writes the same section.

use std::cell::{Cell, RefCell};

use grafeo_common::change::DataOp;
use grafeo_common::storage::{ChunkCaps, ChunkKind, ChunkMeta, ChunkNamespace, SectionSink};
use grafeo_common::types::{ArcStr, EdgeId, EpochId, NodeId, PropertyKey, Value};
use grafeo_common::utils::error::Result;

use super::{GraphToWrite, write_lpg_section_with_history};
use crate::codec::column_chunk::decode_column_chunk;
use crate::graph::conformance::{Rng, Tx, labels, properties, random_write};
use crate::graph::rowgroup::RowGroupStore;

thread_local! {
    static SET: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
    static WRITTEN: Cell<usize> = const { Cell::new(0) };
    static BETWEEN: RefCell<Option<Box<dyn FnMut()>>> = const { RefCell::new(None) };
}

/// The rows and the bytes [`with`] set.
pub(super) fn set() -> Option<(usize, usize)> {
    SET.get()
}

/// A batch was written, with the lock released.
pub(super) fn written() {
    WRITTEN.set(WRITTEN.get() + 1);
    BETWEEN.with_borrow_mut(|between| {
        if let Some(between) = between {
            between();
        }
    });
}

/// How many batches the write [`with`] runs took up to now.
pub(in crate::graph::rowgroup) fn so_far() -> usize {
    WRITTEN.get()
}

/// Runs `write` with batches of `rows` rows and `bytes` bytes, and returns how
/// many it took too.
pub(in crate::graph::rowgroup) fn with<T>(
    (rows, bytes): (usize, usize),
    write: impl FnOnce() -> T,
) -> (T, usize) {
    SET.set(Some((rows, bytes)));
    WRITTEN.set(0);
    let result = write();
    SET.set(None);
    (result, WRITTEN.get())
}

/// Runs `write` with a `step` after each of its batches.
pub(in crate::graph::rowgroup) fn between<T>(
    step: impl FnMut() + 'static,
    write: impl FnOnce() -> T,
) -> T {
    BETWEEN.set(Some(Box::new(step)));
    let result = write();
    BETWEEN.set(None);
    result
}

/// Every row at once, as before there were batches.
pub(in crate::graph::rowgroup) const AT_ONCE: (usize, usize) = (usize::MAX, usize::MAX);

/// Few rows, what a write takes, and batches a value ends.
pub(in crate::graph::rowgroup) const BATCHES: [(usize, usize); 5] = [
    (1, usize::MAX),
    (7, usize::MAX),
    (2_048, 4 << 20),
    (usize::MAX, 1),
    (usize::MAX, 300),
];

#[derive(Default, PartialEq, Debug)]
struct Chunks(Vec<(ChunkMeta, Vec<u8>)>);

impl SectionSink for Chunks {
    fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
        self.0.push((meta, bytes.to_vec()));
        Ok(())
    }
}

/// The section of `store` at `epoch`, with the history from `from`.
fn section(
    store: &RowGroupStore,
    epoch: EpochId,
    from: Option<EpochId>,
    caps: ChunkCaps,
) -> Chunks {
    let mut chunks = Chunks::default();
    let graphs = [GraphToWrite {
        id: 0,
        name: "",
        store,
    }];
    write_lpg_section_with_history(&graphs, 1, epoch, from, caps, &mut chunks).unwrap();
    chunks
}

/// Small enough for several cuts of a few rows, and the default.
const CAPS: [ChunkCaps; 3] = [
    ChunkCaps {
        max_rows: 65_536,
        max_bytes: 600,
    },
    ChunkCaps {
        max_rows: 16,
        max_bytes: 400,
    },
    ChunkCaps::DEFAULT,
];

/// Checks that every batch writes `store` as one that takes every row at once.
fn same_in_every_batch(store: &RowGroupStore, from: Option<EpochId>, what: &str) {
    let epoch = store.current_epoch();
    for caps in CAPS {
        let (whole, at_once) = with(AT_ONCE, || section(store, epoch, from, caps));
        for batch in BATCHES {
            let (found, batches) = with(batch, || section(store, epoch, from, caps));
            assert!(
                found == whole,
                "{what}: batches of {batch:?} at {caps:?} write other chunks"
            );
            if batch.0 == 1 || batch.1 == 1 {
                assert!(batches > at_once, "{what}: {batches} batches of {batch:?}");
            }
        }
    }
}

fn commit(store: &RowGroupStore, id: u64, ops: impl IntoIterator<Item = DataOp>) {
    let mut tx = Tx::begin(store, id);
    for op in ops {
        tx.change(op).unwrap();
    }
    tx.commit().unwrap();
}

fn node(id: u64, names: &[&str], values: &[(&str, Value)]) -> DataOp {
    DataOp::CreateNode {
        id: NodeId::new(id),
        labels: labels(names),
        properties: properties(values),
    }
}

fn edge(id: u64, src: u64, dst: u64, values: &[(&str, Value)]) -> DataOp {
    DataOp::CreateEdge {
        id: EdgeId::new(id),
        src: NodeId::new(src),
        dst: NodeId::new(dst),
        edge_type: ArcStr::from("KNOWS"),
        properties: properties(values),
    }
}

fn set_name(id: u64, name: &str) -> DataOp {
    DataOp::SetNodeProperty {
        id: NodeId::new(id),
        key: PropertyKey::new("name"),
        value: Value::from(name),
    }
}

/// Rows, values, labels and deletes of a seeded workload, with and without
/// history.
#[test]
fn a_seeded_workload_is_written_the_same_in_every_batch() {
    for seed in 0..12 {
        let store = RowGroupStore::new();
        let mut rng = Rng::new(seed);
        let mut middle = None;
        for transaction in 0..14_u64 {
            let mut tx = Tx::begin(&store, 100 + transaction);
            for _ in 0..12 {
                random_write(&mut tx, &mut rng).unwrap();
            }
            tx.commit().unwrap();
            if transaction == 6 {
                middle = Some(store.current_epoch());
            }
        }
        for from in [None, middle, Some(EpochId::new(0))] {
            same_in_every_batch(&store, from, &format!("seed {seed}, history from {from:?}"));
        }
    }
}

/// A label and a key that a late row is the first to have, in the middle of an
/// open cut, whose columns come before those already open; a value over the
/// byte cap; and rows with none.
#[test]
fn a_column_first_met_in_a_late_batch_takes_its_place() {
    let store = RowGroupStore::new();
    // The names in the order their ids are given out, on rows that go again.
    commit(
        &store,
        2,
        [
            node(0, &["Rare", "Person"], &[("city", Value::Int64(0))]),
            node(1, &["Person"], &[("name", Value::Int64(0))]),
            edge(0, 0, 1, &[("city", Value::Int64(0))]),
        ],
    );
    let before = store.current_epoch();
    commit(
        &store,
        3,
        [DataOp::DeleteEdge { id: EdgeId::new(0) }]
            .into_iter()
            .chain([0, 1].map(|id| DataOp::DeleteNode {
                id: NodeId::new(id),
            })),
    );
    let values = |id: u64| -> Vec<(&str, Value)> {
        let mut values = Vec::new();
        if !id.is_multiple_of(5) {
            values.push(("name", Value::from(format!("Vincent {id}"))));
        }
        if id >= 53 && id % 3 == 2 {
            values.push(("city", Value::from("Amsterdam")));
        }
        if id == 71 {
            values.push(("bio", Value::from("Jules ".repeat(500))));
        }
        values
    };
    commit(
        &store,
        4,
        (10..110)
            .map(|id| {
                let names: &[&str] = match id {
                    57 => &["Person", "Rare"],
                    20..30 => &[],
                    _ => &["Person"],
                };
                node(id, names, &values(id))
            })
            .chain((10..109).map(|id| edge(id, id, id + 1, &values(id)))),
    );
    // Values that only the history of late rows has.
    commit(
        &store,
        5,
        [set_name(90, "Mia"), set_name(100, "Mia")]
            .into_iter()
            .chain([DataOp::DeleteEdge {
                id: EdgeId::new(99),
            }]),
    );
    for from in [None, Some(before)] {
        same_in_every_batch(&store, from, &format!("history from {from:?}"));
    }
    let (chunks, _) = with((1, usize::MAX), || {
        section(&store, store.current_epoch(), Some(before), CAPS[0])
    });
    assert!(
        chunks
            .0
            .iter()
            .any(|(meta, _)| meta.kind == ChunkKind::History),
        "the history is written"
    );
}

/// What commits between two batches does not show, nor does a collect up to the
/// epoch the section reads from. Of two transactions open since before the
/// write, one commits and one rolls back in the middle: one among the nodes,
/// one among the edges, each with rows already read and rows still to come.
#[test]
fn writes_and_collects_between_two_batches_do_not_show() {
    /// What the two open transactions change, by node and edge id.
    const HELD: [[u64; 2]; 2] = [[4, 51], [5, 52]];
    for (with_history, commits_first) in
        [(false, false), (false, true), (true, false), (true, true)]
    {
        for caps in CAPS {
            // The open transactions borrow it for as long as the step may run.
            let store: &'static RowGroupStore = Box::leak(Box::new(RowGroupStore::new()));
            store.set_reclaim_limit(0);
            commit(
                store,
                2,
                (0..60)
                    .map(|id| node(id, &["Person"], &[("name", Value::from("Vincent"))]))
                    .chain(
                        (0..59).map(|id| edge(id, id, id + 1, &[("since", Value::Int64(1994))])),
                    ),
            );
            let from = with_history.then(|| store.current_epoch());
            commit(
                store,
                3,
                [
                    set_name(40, "Jules"),
                    DataOp::DeleteEdge {
                        id: EdgeId::new(30),
                    },
                ],
            );
            let epoch = store.current_epoch();
            let mut open = [0, 1].map(|index| {
                let mut tx = Tx::begin(store, 10 + index as u64);
                for id in HELD[index] {
                    tx.change(set_name(id, "Mia")).unwrap();
                    tx.delete_edge(EdgeId::new(id)).unwrap();
                }
                let new = node(
                    90 + index as u64,
                    &["Person"],
                    &[("name", Value::from("Mia"))],
                );
                tx.change(new).unwrap();
                Some(tx)
            });
            // The ids they took are not given out again.
            let (expected, _) = with(AT_ONCE, || section(store, epoch, from, caps));
            let mut step = 0_u64;
            let between_batches = move || {
                step += 1;
                let id = 59_u64.saturating_sub(step % 60);
                let mut ops = vec![node(100 + step, &["Diner"], &[("open", Value::Bool(true))])];
                if !HELD.as_flattened().contains(&id) {
                    ops.push(set_name(id, "Butch"));
                }
                if step % 7 == 3 && step < 60 && id != 30 {
                    ops.push(DataOp::DeleteEdge {
                        id: EdgeId::new(id),
                    });
                }
                commit(store, 100 + step, ops);
                let ends = match step {
                    20 => open[0].take().map(|tx| (tx, commits_first)),
                    80 => open[1].take().map(|tx| (tx, !commits_first)),
                    _ => None,
                };
                match ends {
                    Some((tx, true)) => _ = tx.commit().unwrap(),
                    Some((tx, false)) => tx.roll_back().unwrap(),
                    None => {}
                }
                store.collect(from.unwrap_or(epoch));
            };
            let (found, batches) = with((1, usize::MAX), || {
                between(between_batches, || section(store, epoch, from, caps))
            });
            assert!(batches > 80, "{batches} batches");
            assert!(
                found == expected,
                "a write between two batches shows at {caps:?}, history from {from:?}"
            );
        }
    }
}

/// The history a section holds of rows on both sides of a vector's end is what
/// each commit wrote over, counted by hand: two keys and the labels, a key that
/// some commits write on every node, a row written by every commit, and nothing
/// of a transaction open since the middle, of the commit the window starts at,
/// or of a value deleted by its own commit.
#[test]
fn history_names_what_each_commit_wrote_over() {
    let set = |id, key: &str, value: i64| DataOp::SetNodeProperty {
        id: NodeId::new(id),
        key: PropertyKey::new(key),
        value: Value::Int64(value),
    };
    let int = |value: i64| Value::Int64(value);
    let entry = |epoch: EpochId, kept: Value| {
        let epoch = i64::try_from(epoch.as_u64()).unwrap();
        Value::List([int(epoch), kept].into())
    };
    for caps in CAPS {
        let store = RowGroupStore::new();
        store.set_reclaim_limit(0);
        let values = [("age", int(7)), ("zip", int(0)), ("all", int(0))];
        let people = (0..2_060).map(|id| node(id, &["Person"], &values));
        commit(&store, 2, people);
        // The last write before the window: a reader at its start sees it.
        let all = |value| (0..2_060).map(move |id| set(id, "all", value));
        commit(&store, 3, all(1).chain([set(2_047, "age", 0)]));
        let from = store.current_epoch();
        // By column, then row: the entries, oldest first.
        let mut ages = std::collections::BTreeMap::<u64, Vec<Value>>::new();
        let (mut zips, mut lasts) = (ages.clone(), Vec::new());
        let mut labelled = std::collections::BTreeMap::<u64, Vec<EpochId>>::new();
        let mut open = None;
        for step in 1..=60_i64 {
            let other = 2_040 + step.unsigned_abs() % 20;
            let mut ops = vec![set(2_047, "age", step), set(other, "zip", step)];
            if step % 5 == 0 {
                ops.push(DataOp::AddNodeLabel {
                    id: NodeId::new(other),
                    label: ArcStr::from(format!("L{step}")),
                });
            }
            if step % 20 == 0 {
                ops.extend(all(step));
            }
            commit(&store, 10 + step.unsigned_abs(), ops);
            let epoch = store.current_epoch();
            if step % 20 == 0 {
                lasts.push(entry(epoch, int((step - 20).max(1))));
            }
            ages.entry(2_047)
                .or_default()
                .push(entry(epoch, int(step - 1)));
            let before = if step <= 20 { 0 } else { step - 20 };
            zips.entry(other)
                .or_default()
                .push(entry(epoch, int(before)));
            if step % 5 == 0 {
                labelled.entry(other).or_default().push(epoch);
            }
            if step == 30 {
                let mut tx = Tx::begin(&store, 9);
                tx.change(set(2_050, "age", 88)).unwrap();
                tx.change(set(2_039, "zip", 88)).unwrap();
                open = Some(tx);
            }
        }
        // Written and deleted in one commit: no reader sees the value.
        let id = NodeId::new(2_058);
        commit(
            &store,
            99,
            [set(2_058, "age", 9), DataOp::DeleteNode { id }],
        );
        let chunks = section(&store, store.current_epoch(), Some(from), caps);
        open.unwrap().roll_back().unwrap();

        let mut found = std::collections::BTreeMap::<_, std::collections::BTreeMap<_, _>>::new();
        for (meta, bytes) in &chunks.0 {
            if meta.kind != ChunkKind::History {
                continue;
            }
            let chunk = decode_column_chunk(bytes, meta.codec, meta.row_count).unwrap();
            let column = found
                .entry((meta.namespace.to_byte(), meta.column_id))
                .or_default();
            for (offset, value) in chunk.values {
                column.insert(meta.row_start + u64::from(offset), value);
            }
        }
        let cells = |of: std::collections::BTreeMap<u64, Vec<Value>>| {
            of.into_iter()
                .map(|(row, entries)| (row, Value::List(entries.into())))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let key = |id| (ChunkNamespace::NodeProperties.to_byte(), id);
        let labels = (
            ChunkNamespace::NodeStructure.to_byte(),
            super::HISTORY_LABELS,
        );
        assert_eq!(found.remove(&key(0)), Some(cells(ages)), "ages at {caps:?}");
        assert_eq!(found.remove(&key(1)), Some(cells(zips)), "zips at {caps:?}");
        let lasts = (0..2_060).map(|row| (row, lasts.clone())).collect();
        assert_eq!(found.remove(&key(2)), Some(cells(lasts)), "all at {caps:?}");
        let epochs: Vec<_> = found
            .remove(&labels)
            .unwrap()
            .into_iter()
            .map(|(row, cell)| {
                let entries = cell.as_list().unwrap().iter();
                let epoch = |entry: &Value| entry.as_list().unwrap()[0].clone();
                (row, entries.map(epoch).collect::<Vec<_>>())
            })
            .collect();
        let expected: Vec<_> = labelled
            .into_iter()
            .map(|(row, epochs)| {
                let epoch = |epoch: EpochId| int(i64::try_from(epoch.as_u64()).unwrap());
                (row, epochs.into_iter().map(epoch).collect::<Vec<_>>())
            })
            .collect();
        assert_eq!(epochs, expected, "labels at {caps:?}");
        found.remove(&(
            ChunkNamespace::NodeStructure.to_byte(),
            super::HISTORY_VERSIONS,
        ));
        assert!(found.is_empty(), "{:?}", found.keys());
    }
}
