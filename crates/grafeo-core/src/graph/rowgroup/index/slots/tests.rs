//! Declared property indexes: what their first use builds, what a build that fails leaves, and
//! the writes beside a build.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use grafeo_common::memory::buffer::{BufferManager, MemoryRegion};
use grafeo_common::types::{NodeId, ReadView, Value};
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::warning::WarningSink;

use crate::execution::warnings;
use crate::graph::apply::GraphBackend;
use crate::graph::conformance::Tx;
use crate::graph::rowgroup::index::value_key::IndexKey;
use crate::graph::rowgroup::{ROWS_PER_GROUP, RowGroupStore};
use crate::graph::traits::GraphStore;

#[cfg(all(feature = "text-index", feature = "vector-index"))]
mod search;

/// Where a build is when it runs the hook of its thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum Step {
    /// Before a hold that fills rows, the parts of the row groups from this one on loaded: no lock
    /// is held. The next one to fill for a property or text index; 0 for a vector index, which
    /// loads every row group for each hold.
    Unlocked(u64),
    /// At the end of a hold that filled rows of this row group, under the upgradable lock.
    Filled(u64),
}

type Hook = Box<dyn FnMut(Step) -> Result<()>>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// Runs the thread's hook, if a test set one; a build the hook runs itself has none.
pub(in super::super) fn build_step(step: Step) -> Result<()> {
    let Some(mut hook) = HOOK.take() else {
        return Ok(());
    };
    let outcome = hook(step);
    HOOK.set(Some(hook));
    outcome
}

/// Runs `with` while the builds of this thread run `hook` at each step.
pub(in super::super) fn hooked<T>(
    hook: impl FnMut(Step) -> Result<()> + 'static,
    with: impl FnOnce() -> T,
) -> T {
    HOOK.set(Some(Box::new(hook)));
    let out = with();
    HOOK.set(None);
    out
}

/// Asserts that a write that waits while `first_use` builds an index of `store` gets its turn
/// between two holds of the lock, of which there are at least 16. Another thread has one write
/// wait at the end of each hold, so the turns are counted, not timed; half of the holds leaves
/// room for a busy machine.
pub(in super::super) fn assert_writes_get_turns(
    store: &Arc<RowGroupStore>,
    case: &str,
    first_use: impl FnOnce(),
) {
    let (ask, asked) = mpsc::channel::<()>();
    let (begins, begun) = mpsc::channel();
    let written = Arc::new(AtomicUsize::new(0));
    let writer = {
        let (store, written) = (Arc::clone(store), Arc::clone(&written));
        std::thread::spawn(move || {
            let mut tx = Tx::begin(&*store, 1_000_000);
            for () in asked {
                begins.send(()).unwrap();
                tx.create_node(&["Company"], &[]).unwrap();
                written.fetch_add(1, Ordering::Relaxed);
            }
            tx.commit().unwrap();
        })
    };
    let counts = Rc::new(Cell::new((0, 0)));
    let seen = Rc::clone(&counts);
    let mut writes = 0;
    let mut pause = Duration::from_millis(50);
    hooked(
        move |step| {
            if matches!(step, Step::Filled(_)) {
                let (holds, turns) = seen.get();
                let had_its_turn = written.load(Ordering::Relaxed) == writes;
                seen.set((holds + 1, turns + usize::from(writes > 0 && had_its_turn)));
                if had_its_turn {
                    writes += 1;
                    ask.send(()).unwrap();
                    begun.recv().unwrap();
                } else {
                    pause = (pause * 2).min(Duration::from_secs(1));
                }
                // The lock goes to a thread that sleeps on it: the writer first spins and yields,
                // which takes a while on a busy machine, so a missed turn makes the holds longer.
                std::thread::sleep(pause);
            }
            Ok(())
        },
        first_use,
    );
    writer.join().unwrap();
    let (holds, turns) = counts.get();
    assert!(holds >= 16, "{case}: {holds} holds");
    assert!(
        turns * 2 >= holds,
        "{case}: a waiting write had {turns} turns in {holds} holds"
    );
}

/// `store` for the whole test run, so that a hook can write to it.
fn kept(store: RowGroupStore) -> &'static RowGroupStore {
    Box::leak(Box::new(store))
}

/// How many codes the repositories share.
const CODES: i64 = 7;

/// The kinds of property index, by the label each is on.
const KINDS: [Option<&str>; 2] = [None, Some("Repository")];

/// `groups` node row groups of 50 nodes each: repositories, and an issue for every fifth node,
/// each with one of [`CODES`] codes.
fn repositories(groups: u64) -> (RowGroupStore, Vec<NodeId>) {
    let store = RowGroupStore::new();
    let mut nodes = Vec::new();
    for group in 0..groups {
        let mut tx = Tx::begin(&store, 10 + group);
        for row in 0..50 {
            let label = if row % 5 == 0 { "Issue" } else { "Repository" };
            let code = Value::Int64(row % CODES);
            nodes.push(tx.create_node(&[label], &[("code", code)]).unwrap());
        }
        tx.commit().unwrap();
        // The next ones go to the next row group.
        store.reserve_node_ids(ROWS_PER_GROUP - 50).unwrap();
    }
    (store, nodes)
}

/// The first-use builds begun, and those that failed.
fn builds(store: &RowGroupStore) -> [u64; 2] {
    [
        store.residency.index_builds.load(Ordering::Relaxed),
        store.residency.index_builds_failed.load(Ordering::Relaxed),
    ]
}

/// The nodes a lookup of `code` finds among nodes with `label`, through an index.
fn found(store: &RowGroupStore, label: Option<&str>, code: i64) -> Option<Vec<NodeId>> {
    let labels: Vec<&str> = label.into_iter().collect();
    store
        .find_indexed_maybe_equal(&labels, "code", &Value::Int64(code), ReadView::latest())
        .unwrap()
}

/// How many values the ready index on `code` of `label` holds, and its nodes for each code.
fn held(store: &RowGroupStore, label: Option<&str>) -> (usize, Vec<Vec<NodeId>>) {
    let labels: Vec<&str> = label.into_iter().collect();
    let inner = store.inner.read();
    let index = inner.indexes.serving(&labels, "code").expect("ready");
    let nodes = (0..CODES)
        .map(|code| {
            let mut nodes = index.nodes(&IndexKey::new(Value::Int64(code)));
            nodes.sort_unstable();
            nodes
        })
        .collect();
    (index.len(), nodes)
}

/// Whether the index on `code` of `label` in the maps, ready or not, has `node` under `code`.
fn entered(store: &RowGroupStore, label: Option<&str>, code: i64, node: NodeId) -> bool {
    let inner = store.inner.read();
    let index = match label {
        None => &inner.indexes.property["code"],
        Some(label) => {
            let on_label = &inner.indexes.on_label["code"];
            &on_label
                .iter()
                .find(|entry| entry.label == label)
                .unwrap()
                .index
        }
    };
    index
        .nodes(&IndexKey::new(Value::Int64(code)))
        .contains(&node)
}

/// Asserts that the index holds what one built at once from the rows holds, and that the account
/// counts it as a walk does.
fn assert_as_built_at_once(store: &RowGroupStore, label: Option<&str>) {
    let first_use = held(store, label);
    assert_eq!(store.account_mismatches(), Vec::new(), "{label:?}");
    assert!(store.drop_index(label, "code"));
    store.create_index(label, "code").unwrap();
    assert_eq!(first_use, held(store, label), "{label:?}");
}

/// A declared index is listed, serves a plan and is dropped without a build; a lookup builds it
/// once, with the writes made before it.
#[test]
fn the_first_lookup_builds_a_declared_index_once() {
    for label in KINDS {
        let (store, nodes) = repositories(3);
        store.declare_index(label, "code");
        store.declare_index(label, "code");
        // A statement that makes it again finds it there.
        store.create_index(label, "code").unwrap();
        let labels: Vec<&str> = label.into_iter().collect();
        assert!(store.index_serves(&labels, "code"));
        assert!(store.index_waits(&labels, "code"));
        assert!(store.has_property_index("code"));
        assert_eq!(store.indexed_distinct_values(&labels, "code"), None);
        assert_eq!(
            (store.property_index_keys(), store.label_index_entries()),
            match label {
                None => (vec!["code".to_string()], Vec::new()),
                Some(on) => (Vec::new(), vec![(on.to_string(), "code".to_string())]),
            }
        );
        let mut tx = Tx::begin(&store, 90);
        tx.set_node(nodes[1], "code", Value::Int64(6)).unwrap();
        tx.commit().unwrap();
        assert_eq!(builds(&store), [0, 0], "{label:?}: nothing used it");

        let sixes = found(&store, label, 6).expect("an index answers");
        assert!(sixes.contains(&nodes[1]), "{label:?}: {sixes:?}");
        assert!(!found(&store, label, 1).unwrap().contains(&nodes[1]));
        assert_eq!(builds(&store), [1, 0], "{label:?}");
        assert!(!store.index_waits(&labels, "code"));
        assert_eq!(
            store.indexed_distinct_values(&labels, "code"),
            u64::try_from(CODES).ok()
        );
        assert_as_built_at_once(&store, label);
    }
}

/// A write that waits for a hold of a build gets in before the next one.
#[test]
fn a_waiting_write_gets_its_turn_during_a_build() {
    for label in KINDS {
        let store = Arc::new(repositories(20).0);
        store.declare_index(label, "code");
        assert_writes_get_turns(&store, &format!("{label:?}"), || {
            assert!(found(&store, label, 1).is_some());
        });
        assert_eq!(builds(&store), [1, 0], "{label:?}");
        assert_as_built_at_once(&store, label);
    }
}

/// A lookup that no declared index would serve builds none, and one dropped before its first use
/// is gone.
#[test]
fn only_the_index_a_lookup_reads_is_built() {
    let (store, _) = repositories(1);
    store.declare_index(Some("Issue"), "code");
    assert_eq!(found(&store, None, 1), None);
    assert_eq!(found(&store, Some("Repository"), 1), None);
    assert_eq!(builds(&store), [0, 0]);
    assert!(store.drop_label_index("Issue", "code"));
    assert!(!store.drop_label_index("Issue", "code"));
    assert!(!store.has_property_index("code"));
    assert_eq!(found(&store, Some("Issue"), 1), None);
    assert_eq!(builds(&store), [0, 0]);
    // The label's own index is the one a lookup on it reads, built or not.
    store.create_property_index("code").unwrap();
    store.declare_index(Some("Issue"), "code");
    assert!(!store.index_waits(&["Repository"], "code"));
    assert!(store.index_waits(&["Issue"], "code"));
}

/// Without room a lookup answers without the index, its statement warns once and tries once; the
/// next statement tries again; a caller that needs the index gets the refusal; and the index is
/// built once there is room.
#[test]
fn a_build_without_room_leaves_the_index_declared() {
    for label in KINDS {
        let (store, _) = repositories(2);
        let manager = BufferManager::with_budget(64 << 20);
        store.attach_memory(Arc::clone(&manager));
        store.declare_index(label, "code");
        let labels: Vec<&str> = label.into_iter().collect();
        let used = manager.stats().total_allocated;
        let full = manager.reserve_forced((64 << 20) - used, MemoryRegion::ExecutionBuffers);
        for statement in 1..=2 {
            let sink = Arc::new(WarningSink::new());
            let _scope = warnings::enter(Arc::clone(&sink));
            for _row in 0..3 {
                assert_eq!(found(&store, label, 1), None);
            }
            assert_eq!(builds(&store), [statement, statement], "{label:?}");
            let warnings = sink.to_query_warnings();
            assert_eq!(warnings.len(), 1, "{warnings:?}");
            let message = &warnings[0].message;
            assert!(
                message.contains("code") && message.contains("memory"),
                "{message}"
            );
        }
        let error = store.require_index(&labels, "code").unwrap_err();
        assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
        assert_eq!(builds(&store), [3, 3]);
        assert!(store.index_waits(&labels, "code"));
        assert_eq!(store.account_mismatches(), Vec::new());

        drop(full);
        store.require_index(&labels, "code").unwrap();
        assert_eq!(builds(&store), [4, 3]);
        assert!(found(&store, label, 1).is_some());
        assert_as_built_at_once(&store, label);
    }
}

/// Writes go on beside a build, in row groups it entered, has yet to enter and that they add: the
/// index holds what one built after them does.
#[test]
fn an_index_built_beside_writes_holds_them() {
    for label in KINDS {
        let (store, nodes) = repositories(6);
        store.declare_index(label, "code");
        std::thread::scope(|threads| {
            threads.spawn(|| {
                for (turn, chunk) in nodes.chunks(20).enumerate() {
                    let mut tx = Tx::begin(&store, 100 + turn as u64);
                    for (at, node) in chunk.iter().enumerate() {
                        match at % 4 {
                            0 => tx.set_node(*node, "code", Value::Int64(5)).unwrap(),
                            1 => tx.delete_node(*node).unwrap(),
                            2 => tx.add_label(*node, "Starred").unwrap(),
                            _ => {
                                tx.create_node(&["Repository"], &[("code", Value::Int64(2))])
                                    .unwrap();
                            }
                        }
                    }
                    if turn % 3 == 0 {
                        tx.roll_back().unwrap();
                    } else {
                        tx.commit().unwrap();
                    }
                }
            });
            for _ in 0..2 {
                threads.spawn(|| found(&store, label, 5).expect("an index answers"));
            }
        });
        assert_eq!(builds(&store), [1, 0], "{label:?}: one thread built it");
        store.collect(store.current_epoch());
        assert_as_built_at_once(&store, label);
    }
}

/// Reads go on while a build is inside a row group; a write waits for that group only, and is in
/// before the next one is filled.
#[test]
fn reads_go_on_inside_a_row_group_and_a_write_before_the_next() {
    for label in KINDS {
        let (store, nodes) = repositories(3);
        let store = kept(store);
        // A repository of the last group, whose code the write changes to one nothing has.
        let node = nodes[101];
        store.declare_index(label, "code");
        let (inside, is_inside) = mpsc::channel();
        let (go_on, may_go_on) = mpsc::channel::<()>();
        let (wrote, has_written) = mpsc::channel();
        // Moved in, so a failed check here drops `go_on` and lets the build end.
        std::thread::scope(move |threads| {
            let builder = threads.spawn(move || {
                let (seen, sees) = mpsc::channel();
                let answered = hooked(
                    move |step| {
                        match step {
                            Step::Filled(0) => {
                                inside.send(()).unwrap();
                                may_go_on.recv().unwrap();
                            }
                            // No lock is held before the next hold: the write goes in.
                            Step::Unlocked(1) => has_written
                                .recv_timeout(std::time::Duration::from_secs(60))
                                .unwrap(),
                            Step::Filled(group) => {
                                seen.send((group, entered(store, label, 77, node))).unwrap();
                            }
                            Step::Unlocked(_) => {}
                        }
                        Ok(())
                    },
                    || found(store, label, 5).is_some(),
                );
                (answered, sees.iter().collect::<Vec<_>>())
            });
            is_inside.recv().unwrap();
            // Both finish while the build holds the row group: else this test hangs.
            let issues = store.nodes_by_label("Issue", ReadView::latest()).unwrap();
            assert_eq!(issues.len(), 30);
            let value = Value::Int64(5);
            let scanned = store.find_nodes_by_property("stars", &value, ReadView::latest());
            assert_eq!(scanned.unwrap(), Vec::new());
            let writer = threads.spawn(move || {
                let mut tx = Tx::begin(store, 90);
                tx.set_node(node, "code", Value::Int64(77)).unwrap();
                tx.commit().unwrap();
                wrote.send(()).unwrap();
            });
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(!writer.is_finished(), "the write waits for the row group");
            go_on.send(()).unwrap();
            writer.join().unwrap();
            let (answered, written) = builder.join().unwrap();
            assert!(answered);
            assert_eq!(written, [(1, true), (2, true)], "{label:?}");
        });
        assert_as_built_at_once(store, label);
    }
}

/// Every kind of write between the holds of a build, in a row group it filled, in one it has yet
/// to fill and in a new one, committed, rolled back or open until after the build: the index holds
/// what one built afterwards does, and the account what a walk finds, after each row group.
#[test]
fn writes_between_the_row_groups_of_a_build_reach_the_index() {
    for label in KINDS {
        let (store, nodes) = repositories(4);
        let store = kept(store);
        store.declare_index(label, "code");
        // Two transactions left open over holds; their writes leave the bracket open too.
        let mut open = Some((Tx::begin(store, 70), Tx::begin(store, 71)));
        let (left_open, opened) = mpsc::channel();
        let answered = hooked(
            move |step| {
                let Step::Unlocked(group) = step else {
                    return Ok(());
                };
                assert_eq!(store.account_mismatches(), Vec::new(), "before {group}");
                if group != 2 {
                    return Ok(());
                }
                // Ten nodes of the first row group, filled, and ten of the last, not filled.
                for (turn, of) in [&nodes[..30], &nodes[150..]].into_iter().enumerate() {
                    let mut tx = Tx::begin(store, 80 + turn as u64);
                    tx.set_node(of[1], "code", Value::Int64(6)).unwrap();
                    tx.remove_node_value(of[2], "code").unwrap();
                    tx.remove_label(of[3], "Repository").unwrap();
                    tx.add_label(of[5], "Repository").unwrap();
                    tx.delete_node(of[4]).unwrap();
                    tx.create_node(&["Repository"], &[("code", Value::Int64(3))])
                        .unwrap();
                    tx.commit().unwrap();
                    let mut undone = Tx::begin(store, 90 + turn as u64);
                    undone.set_node(of[6], "code", Value::Int64(0)).unwrap();
                    undone.remove_label(of[7], "Repository").unwrap();
                    undone.add_label(of[10], "Repository").unwrap();
                    undone.delete_node(of[8]).unwrap();
                    undone.roll_back().unwrap();
                }
                store.collect(store.current_epoch());
                store.reserve_node_ids(ROWS_PER_GROUP).unwrap();
                let (mut commits, mut undone) = open.take().unwrap();
                for (tx, of) in [(&mut commits, 11), (&mut undone, 21)] {
                    tx.set_node(nodes[of], "code", Value::Int64(5)).unwrap();
                    tx.delete_node(nodes[of + 1]).unwrap();
                    tx.set_node(nodes[150 + of], "code", Value::Int64(5))
                        .unwrap();
                    tx.create_node(&["Repository"], &[("code", Value::Int64(1))])
                        .unwrap();
                }
                left_open.send((commits, undone)).unwrap();
                Ok(())
            },
            || found(store, label, 5).is_some(),
        );
        assert!(answered);
        assert_eq!(builds(store), [1, 0]);
        let (commits, undone) = opened.recv().unwrap();
        assert_as_built_at_once(store, label);
        commits.commit().unwrap();
        undone.roll_back().unwrap();
        assert_as_built_at_once(store, label);
        store.collect(store.current_epoch());
        assert_as_built_at_once(store, label);
    }
}

/// A list, the vector it equals and another list of that vector share a key of the index: one
/// replaced by the other between the holds of a build, kept, undone or written twice, stays in it.
#[test]
fn lists_and_vectors_written_beside_a_build_stay_in_the_index() {
    let entries = |store: &RowGroupStore, label: Option<&str>| {
        let labels: Vec<&str> = label.into_iter().collect();
        let inner = store.inner.read();
        let index = inner.indexes.serving(&labels, "code").expect("ready");
        index.entries()
    };
    let form = |n: usize| {
        let list = |n: i64| Value::List(vec![Value::Int64(1_766_500_000_000 + n)].into());
        match n % 3 {
            0 => list(0),
            1 => list(0).list_as_vector().expect("numbers"),
            _ => list(1),
        }
    };
    for label in KINDS {
        let (store, nodes) = repositories(4);
        let mut tx = Tx::begin(&store, 60);
        for (n, node) in nodes.iter().enumerate() {
            tx.set_node(*node, "code", form(n)).unwrap();
        }
        tx.commit().unwrap();
        store.collect(store.current_epoch());
        let store = kept(store);
        store.declare_index(label, "code");
        let answered = hooked(
            move |step| {
                if step != Step::Unlocked(2) {
                    return Ok(());
                }
                // The first row group is filled, the last is not.
                for (turn, first) in [0, 150].into_iter().enumerate() {
                    let mut tx = Tx::begin(store, 80 + turn as u64);
                    let mut undone = Tx::begin(store, 90 + turn as u64);
                    for n in first..first + 12 {
                        tx.set_node(nodes[n], "code", form(n + 1)).unwrap();
                        if n % 2 == 0 {
                            tx.set_node(nodes[n], "code", form(n + 2)).unwrap();
                        }
                        undone
                            .set_node(nodes[n + 20], "code", form(n + 21))
                            .unwrap();
                    }
                    tx.commit().unwrap();
                    undone.roll_back().unwrap();
                }
                Ok(())
            },
            || found(store, label, 5).is_some(),
        );
        assert!(answered);
        for collected in [false, true] {
            if collected {
                store.collect(store.current_epoch());
            }
            let first_use = entries(store, label);
            assert_eq!(first_use.len(), 1, "one key for the three");
            assert_eq!(store.account_mismatches(), Vec::new(), "{label:?}");
            assert!(store.drop_index(label, "code"));
            store.create_index(label, "code").unwrap();
            assert_eq!(first_use, entries(store, label), "{label:?}, {collected}");
        }
    }
}

/// A build that fails, between two row groups or with one filled, takes out what it entered as it
/// was counted, and the next statement builds the index.
#[test]
fn a_build_that_fails_half_way_leaves_nothing() {
    for label in KINDS {
        for fails_at in [Step::Unlocked(1), Step::Filled(1)] {
            let (store, _) = repositories(3);
            store.declare_index(label, "code");
            let answer = hooked(
                move |step| {
                    if step == fails_at {
                        return Err(Error::Internal("no such sector".to_string()));
                    }
                    Ok(())
                },
                || found(&store, label, 1),
            );
            assert_eq!(answer, None);
            assert_eq!(builds(&store), [1, 1]);
            assert_eq!(store.account_mismatches(), Vec::new(), "{fails_at:?}");
            assert_eq!(store.inner.read().indexes.walk_bytes()[0], 0);
            assert!(found(&store, label, 1).is_some());
            assert_eq!(builds(&store), [2, 1]);
            assert_as_built_at_once(&store, label);
        }
    }
}

/// An index dropped while it is built is gone, and one made in its place holds every row.
#[test]
fn an_index_dropped_during_its_build_stays_dropped() {
    for label in KINDS {
        for again in [false, true] {
            let (store, _) = repositories(3);
            let store = kept(store);
            store.declare_index(label, "code");
            let answer = hooked(
                move |step| {
                    if step == Step::Unlocked(2) {
                        assert!(store.drop_index(label, "code"));
                        if again {
                            store.create_index(label, "code").unwrap();
                        }
                        assert_eq!(store.account_mismatches(), Vec::new());
                    }
                    Ok(())
                },
                || found(store, label, 1),
            );
            assert_eq!(answer.is_some(), again, "{label:?}");
            assert_eq!(builds(store), [1, 0]);
            assert_eq!(store.has_property_index("code"), again);
            assert_eq!(store.account_mismatches(), Vec::new());
            if again {
                assert_as_built_at_once(store, label);
            }
        }
    }
}

/// `store` with every part on file, in an image held in memory.
#[cfg(feature = "testing-residency")]
fn on_file(store: RowGroupStore) -> Arc<RowGroupStore> {
    use bytes::Bytes;
    use grafeo_common::storage::{
        ChunkCaps, ChunkFetch, ChunkMeta, ChunkPlace, ImageId, PublishedImage, SectionSink,
        SectionType,
    };

    use crate::graph::rowgroup::CheckpointSnapshot;
    use crate::graph::rowgroup::section::write_lpg_snapshot;

    /// The image's chunks; a chunk's place is its index.
    #[derive(Default)]
    struct Image(Vec<(ChunkMeta, Bytes)>);

    impl SectionSink for Image {
        fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
            self.0.push((meta, Bytes::copy_from_slice(bytes)));
            Ok(())
        }
    }

    impl ChunkFetch for Image {
        fn fetch(&self, _: SectionType, _: &ChunkMeta, place: ChunkPlace) -> Result<Bytes> {
            Ok(self.0[usize::try_from(place.offset).unwrap()].1.clone())
        }

        fn in_file(&self, error: Error) -> Error {
            error
        }
    }

    let store = Arc::new(store);
    // As a checkpoint does first: a group whose rows still list a version stays in memory.
    store.gc_versions(store.current_epoch());
    let snapshot = CheckpointSnapshot::take(&store, store.current_epoch(), None);
    let mut image = Image::default();
    write_lpg_snapshot(&snapshot, ChunkCaps::DEFAULT, &mut image).unwrap();
    let chunks = |_: SectionType| {
        (0_u64..)
            .zip(&image.0)
            .map(|(offset, (meta, bytes))| {
                let place = ChunkPlace {
                    offset,
                    length: bytes.len() as u64,
                    crc: 0,
                };
                (*meta, place)
            })
            .collect()
    };
    snapshot
        .written_as(&PublishedImage {
            image: ImageId {
                database_id: 88,
                iteration: 1,
            },
            chunks: &chunks,
        })
        .unwrap();
    drop(snapshot);
    store.attach_files(Arc::new(image));
    assert!(store.drop_clean_parts() > 0);
    store
}

/// A build loads each row group's parts before the hold that fills it. One evicted between the
/// load and the hold loads again; parts that never stay are the memory limit's refusal, which asks
/// for what the first of them takes in the file.
#[cfg(feature = "testing-residency")]
#[test]
fn a_build_loads_again_what_leaves_memory_before_its_hold() {
    for label in KINDS {
        for evictions in [0, 3, u32::MAX] {
            let store = on_file(repositories(2).0);
            store.attach_memory(BufferManager::with_budget(64 << 20));
            store.declare_index(label, "code");
            let labels: Vec<&str> = label.into_iter().collect();
            let evicts = Arc::clone(&store);
            let mut left = evictions;
            let built = hooked(
                move |step| {
                    if matches!(step, Step::Unlocked(_)) && left > 0 {
                        left -= 1;
                        assert!(evicts.drop_clean_parts() > 0);
                    }
                    Ok(())
                },
                || store.require_index(&labels, "code"),
            );
            assert_eq!(store.account_mismatches(), Vec::new());
            if evictions == u32::MAX {
                let error = built.unwrap_err();
                assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
                let versions: u64 = store.inner.read().nodes[&0]
                    .versions
                    .refs()
                    .iter()
                    .map(|chunk| chunk.place.length)
                    .sum();
                assert!(versions > 0);
                assert!(
                    error
                        .to_string()
                        .contains(&format!("needs {versions} more bytes")),
                    "{error}"
                );
                assert_eq!(builds(&store), [1, 1]);
            } else {
                built.unwrap();
                assert_as_built_at_once(&store, label);
            }
        }
    }
}
