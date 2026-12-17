//! A check that meets a stale side asks, and the reader's end rebuilds it.

use std::sync::atomic::Ordering;

use grafeo_common::change::{DataOp, Table};
use grafeo_common::types::{EpochId, NodeId, PropertyKey, ReadView, Value};

use crate::execution::operators::value_utils::ValueKinds;
use crate::graph::apply::{GraphBackend, Writer};
use crate::graph::conformance::{
    People, Rng, Tx, apply_all, labels, next_epoch, people, properties,
};
use crate::graph::lpg::CompareOp;
use crate::graph::rowgroup::{RowGroupStore, VECTOR_ROWS};
use crate::graph::traits::GraphStore;

/// No vector, as `listed_vectors` lists them.
const NOTHING: [(Table, u64); 0] = [];

/// Alix (19), Gus (3) and Mia (no age), collected: every bound is live.
fn flat() -> (RowGroupStore, People) {
    let store = RowGroupStore::new();
    let people = people(&store).unwrap();
    store.collect(store.current_epoch());
    assert_eq!(store.listed_vectors(), NOTHING);
    (store, people)
}

/// Whether a node's age may be above 19, the greatest there is.
fn may_be_older(store: &RowGroupStore) -> bool {
    store.node_property_might_match(&PropertyKey::new("age"), CompareOp::Gt, &Value::Int64(19))
}

/// Whether a check asked for a bound that no reader's end saw to.
fn asked(store: &RowGroupStore) -> bool {
    store.stale_bound_asked().load(Ordering::Acquire)
}

/// Commits what `write` writes in a transaction of `store`.
fn commit(
    store: &RowGroupStore,
    id: u64,
    write: impl FnOnce(&mut Tx<'_, RowGroupStore>),
) -> EpochId {
    let mut tx = Tx::begin(store, id);
    write(&mut tx);
    tx.commit().unwrap()
}

/// `values` set as `age`, replayed at the next epoch.
fn replay(store: &RowGroupStore, values: &[(NodeId, Option<i64>)]) {
    let ops: Vec<DataOp> = values
        .iter()
        .map(|(id, age)| match age {
            Some(age) => DataOp::SetNodeProperty {
                id: *id,
                key: PropertyKey::new("age"),
                value: Value::Int64(*age),
            },
            None => DataOp::RemoveNodeProperty {
                id: *id,
                key: PropertyKey::new("age"),
            },
        })
        .collect();
    apply_all(
        store,
        &ops,
        Writer::Replay {
            epoch: next_epoch(store),
        },
    )
    .unwrap();
}

/// The greatest age falls: the first check cannot rule a greater one out and
/// asks, the reader's end collects once, and the second check rules it out.
/// Without a check nothing collects, and a bound with two live sides never
/// asks.
#[test]
fn the_check_asks_and_the_reader_s_end_rebuilds_the_bound() {
    let (store, people) = flat();
    assert!(!may_be_older(&store), "19 is the greatest");
    assert!(!asked(&store), "a live bound answers");

    let lowered = commit(&store, 10, |tx| {
        tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
    });
    assert_eq!(store.collect_stale_bounds(lowered), 0, "no check asked");
    assert_eq!(store.update_nodes(), 1, "so what the write kept stays");

    assert!(may_be_older(&store), "the greatest side is stale");
    assert!(asked(&store));
    assert_eq!(store.collect_stale_bounds(lowered), 1);
    assert!(!asked(&store));
    assert!(!may_be_older(&store), "the bound is rebuilt");
    assert!(!asked(&store));
    assert_eq!(store.collect_stale_bounds(lowered), 0);
    assert_eq!(
        store.listed_vectors(),
        [(Table::Nodes, 0)],
        "the next collect unlists it"
    );
}

/// The least side, a removed extreme, an edge's column and a named graph's,
/// each in a store of its own: the first check asks, the next one rules out.
#[test]
fn every_way_a_side_goes_stale_is_rebuilt() {
    type Write = fn(&mut Tx<'_, RowGroupStore>, &People);
    type Check = fn(&RowGroupStore) -> bool;
    let cases: [(&str, Write, Check); 4] = [
        (
            "the least rises",
            |tx, people| tx.set_node(people.gus, "age", Value::Int64(7)).unwrap(),
            |store| {
                store.node_property_might_match(
                    &PropertyKey::new("age"),
                    CompareOp::Lt,
                    &Value::Int64(3),
                )
            },
        ),
        (
            "the greatest is removed",
            |tx, people| tx.remove_node_value(people.alix, "age").unwrap(),
            may_be_older,
        ),
        (
            "an edge's greatest falls",
            |tx, people| {
                tx.set_edge(people.alix_gus, "since", Value::Int64(500))
                    .unwrap();
            },
            |store| {
                store.edge_property_might_match(
                    &PropertyKey::new("since"),
                    CompareOp::Gt,
                    &Value::Int64(1988),
                )
            },
        ),
        (
            "an edge's greatest is removed",
            |tx, people| tx.remove_edge_value(people.alix_gus, "since").unwrap(),
            |store| {
                store.edge_property_might_match(
                    &PropertyKey::new("since"),
                    CompareOp::Gt,
                    &Value::Int64(1988),
                )
            },
        ),
    ];
    for (what, write, check) in cases {
        for named in [false, true] {
            let what = format!("{what}, in a named graph: {named}");
            let root = RowGroupStore::new();
            let trips = root.graph_or_create("trips").unwrap();
            let store = if named { &*trips } else { &root };
            let people = people(store).unwrap();
            store.collect(store.current_epoch());
            assert!(!check(store), "{what}: ruled out before the write");
            let written = commit(store, 10, |tx| write(tx, &people));
            root.sync_epoch(written);

            assert!(check(store), "{what}: stale");
            assert_eq!(root.collect_stale_bounds(written), 1, "{what}");
            assert!(!check(store), "{what}: rebuilt");
            assert!(!asked(&root), "{what}");
        }
    }
}

/// Whether a column holds one kind only, what SQL/PGQ asks before it looks a
/// key up, is unknown over a stale side, and known again after the reader's
/// end; a column of two kinds is known not to, and asks for nothing.
#[test]
fn a_check_of_the_kinds_asks_too() {
    let (store, people) = flat();
    let kind = ValueKinds::of(&Value::Int64(0));
    let holds = || store.column_holds_only_kind(true, "age", kind);
    assert_eq!(holds(), Some(true));
    let lowered = commit(&store, 10, |tx| {
        tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
    });
    assert_eq!(holds(), None, "the stale side hides what it covers");
    assert_eq!(store.collect_stale_bounds(lowered), 1);
    assert_eq!(holds(), Some(true));

    let mixed = commit(&store, 11, |tx| {
        tx.set_node(people.mia, "age", Value::from("unknown"))
            .unwrap();
    });
    assert_ne!(holds(), Some(true));
    assert!(!asked(&store), "no side is stale");
    assert_eq!(store.collect_stale_bounds(mixed), 0);
}

/// An older reader holds the horizon back: the checks after the write get no
/// answer and no collect, its own reads stay what they were, and its end
/// rebuilds the bound without another check or write.
#[test]
fn an_older_reader_s_end_rebuilds_what_was_asked_before_it() {
    let (store, people) = flat();
    let older = store.current_epoch();
    let lowered = commit(&store, 10, |tx| {
        tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
    });
    for _ in 0..3 {
        assert!(may_be_older(&store));
        assert_eq!(
            store.collect_stale_bounds(older),
            0,
            "collected at this horizon before"
        );
        assert!(asked(&store), "it stays asked for");
    }
    assert_eq!(
        store
            .node_property(people.alix, "age", ReadView::committed(older))
            .unwrap(),
        Some(Value::Int64(19))
    );
    assert_eq!(store.collect_stale_bounds(lowered), 1, "the reader ended");
    assert!(!may_be_older(&store));
}

/// The older reader's horizon is past the store's floor, where a collect
/// could run but not rebuild the bound: none does, whatever commits follow,
/// and the reader's end costs one collect that answers the request.
#[test]
fn a_request_waits_for_its_epoch_and_costs_one_collect() {
    let (store, people) = flat();
    let older = commit(&store, 10, |tx| {
        tx.set_node(people.mia, "name", Value::from("Mia Wallace"))
            .unwrap();
    });
    commit(&store, 11, |tx| {
        tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
    });
    assert!(may_be_older(&store));
    let mut last = older;
    for (id, age) in (12..).zip([4, 6, 7, 5]) {
        last = commit(&store, id, |tx| {
            tx.set_node(people.alix, "age", Value::Int64(age)).unwrap();
        });
        assert_eq!(store.collect_stale_bounds(older), 0, "age {age}");
        assert!(asked(&store), "age {age}");
    }
    assert_eq!(store.collect_stale_bounds(last), 1, "the reader ended");
    assert!(!asked(&store));
    assert!(!may_be_older(&store));
    assert_eq!(store.collect_stale_bounds(last), 0);
}

/// A history window of five commits with a filter after every commit: the
/// horizon passes the floor at each, and a collect runs only when it reaches
/// the open request, once per request. The filters do not push the request
/// out of reach.
#[test]
fn a_history_window_costs_one_collect_per_request() {
    let (store, people) = flat();
    let first = store.current_epoch().as_u64() + 1;
    let collected_at: Vec<u64> = (10..30)
        .zip((0..20).rev())
        .filter_map(|(id, age)| {
            let at = commit(&store, id, |tx| {
                tx.set_node(people.alix, "age", Value::Int64(age - 2))
                    .unwrap();
            });
            assert!(may_be_older(&store), "the window holds an older age");
            let horizon = EpochId::new(at.as_u64().saturating_sub(5));
            (store.collect_stale_bounds(horizon) == 1).then_some(at.as_u64())
        })
        .collect();
    // Requests at the first commit, the seventh and the thirteenth, each answered
    // five commits later.
    assert_eq!(collected_at, [first + 5, first + 11, first + 17]);
}

/// A writer stays open with the lowered value pending while others check:
/// one collect, however many checks, and one more once it rolls back, which
/// moves no horizon.
#[test]
fn an_open_writer_costs_one_collect_and_its_rollback_one_more() {
    let (store, people) = flat();
    let at = commit(&store, 10, |tx| {
        tx.set_node(people.mia, "name", Value::from("Mia Wallace"))
            .unwrap();
    });
    let mut tx = Tx::begin(&store, 11);
    tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
    let collects: Vec<usize> = (0..4)
        .map(|_| {
            assert!(may_be_older(&store), "a reader may see 19");
            store.collect_stale_bounds(at)
        })
        .collect();
    assert_eq!(collects, [1, 0, 0, 0]);

    tx.roll_back().unwrap();
    assert!(may_be_older(&store), "the undo leaves the side stale");
    assert_eq!(store.collect_stale_bounds(at), 1);
    assert!(!may_be_older(&store), "19 is the greatest again");
    assert!(!asked(&store));
}

/// Writes that move the extreme inward with reads of one node between them,
/// and no check: nothing asks, so nothing collects and the floor stays.
#[test]
fn writes_without_a_check_collect_nothing() {
    let (store, people) = flat();
    let floor = store.history_floor();
    for (id, age) in (10..).zip((0..10).rev()) {
        let at = commit(&store, id, |tx| {
            tx.set_node(people.alix, "age", Value::Int64(age)).unwrap();
        });
        assert_eq!(
            store
                .node_property(people.alix, "age", ReadView::committed(at))
                .unwrap(),
            Some(Value::Int64(age))
        );
        assert_eq!(store.collect_stale_bounds(at), 0);
    }
    assert_eq!(store.history_floor(), floor);
}

/// The root and a named graph both asked, the graph a commit later: a
/// horizon between the two answers the root's request alone and keeps the
/// graph's.
#[test]
fn one_graph_s_collect_keeps_the_other_s_request() {
    let (root, at_root) = flat();
    let trips = root.graph_or_create("trips").unwrap();
    let at_trips = people(&*trips).unwrap();
    trips.collect(trips.current_epoch());
    let lower = |store: &RowGroupStore, id, alix| {
        let at = commit(store, id, |tx| {
            tx.set_node(alix, "age", Value::Int64(5)).unwrap();
        });
        assert!(may_be_older(store));
        at
    };
    let first = lower(&root, 10, at_root.alix);
    trips.sync_epoch(first);
    let second = lower(&trips, 11, at_trips.alix);
    assert!(second > first);

    assert_eq!(root.collect_stale_bounds(first), 1, "the root alone");
    assert!(!may_be_older(&root));
    assert!(asked(&root), "trips waits");
    assert_eq!(root.collect_stale_bounds(second), 1);
    assert!(!asked(&root));
    assert!(!may_be_older(&trips));
}

/// A replay without history keeps nothing, so it lists only the vector whose
/// write left a side stale: the collect at the end of the open rebuilds it,
/// and the first check rules out. One that leaves both sides live lists
/// nothing.
#[test]
fn a_replayed_write_that_leaves_a_side_stale_is_collected() {
    for (what, age) in [("lowered", Some(5)), ("removed", None)] {
        let (store, people) = flat();
        replay(&store, &[(people.mia, Some(10))]);
        assert_eq!(store.listed_vectors(), NOTHING, "{what}: inside the bound");
        replay(&store, &[(people.alix, age)]);
        assert_eq!(store.listed_vectors(), [(Table::Nodes, 0)], "{what}");
        assert_eq!(store.update_nodes(), 0, "{what}: nothing is kept");
        store.gc_versions(store.current_epoch());
        assert!(!may_be_older(&store), "{what}: the first check");
        assert!(!asked(&store), "{what}");
        assert_eq!(store.listed_vectors(), NOTHING, "{what}");
    }
}

/// Random replayed writes over three row groups, with a collect now and then:
/// a row group with a stale side always lists a vector, and after a collect
/// no bound is stale.
#[test]
fn no_stale_side_is_ever_out_of_a_collect_s_reach() {
    for seed in 1..=20 {
        let store = RowGroupStore::new();
        let mut rng = Rng::new(seed);
        let ids: Vec<NodeId> = (0..40_u64)
            .map(|i| NodeId::new(i * (2 * VECTOR_ROWS as u64) + i % 3))
            .collect();
        store.reserve_node_ids(ids[39].as_u64() + 1).unwrap();
        let creates: Vec<DataOp> = ids
            .iter()
            .map(|id| DataOp::CreateNode {
                id: *id,
                labels: labels(&["Person"]),
                properties: properties(&[("age", Value::Int64(rng.int(88)))]),
            })
            .collect();
        let epoch = next_epoch(&store);
        apply_all(&store, &creates, Writer::Replay { epoch }).unwrap();
        store.collect(store.current_epoch());
        let mut aged = [true; 40];
        for step in 0..200 {
            let person = rng.below(ids.len());
            // A log removes no age that is not there, and replay refuses one.
            let age = (!aged[person] || rng.below(5) > 0).then(|| rng.int(88));
            aged[person] = age.is_some();
            replay(&store, &[(ids[person], age)]);
            assert_eq!(
                store.unlisted_stale_bounds(),
                NOTHING,
                "seed {seed}, step {step}"
            );
            if rng.below(8) == 0 {
                store.collect(store.current_epoch());
                assert_eq!(store.listed_vectors(), NOTHING, "seed {seed}, step {step}");
                assert_eq!(
                    store.unlisted_stale_bounds(),
                    NOTHING,
                    "seed {seed}, step {step}: after the collect"
                );
            }
        }
    }
}

/// Whether a check finds an age above or below every one written below.
#[cfg(feature = "text-index")]
fn check_both_sides(store: &RowGroupStore) {
    let age = PropertyKey::new("age");
    store.node_property_might_match(&age, CompareOp::Gt, &Value::Int64(1_000));
    store.node_property_might_match(&age, CompareOp::Lt, &Value::Int64(-1));
}

/// A store with a text index on the people's bios, reclaiming past `limit`.
#[cfg(feature = "text-index")]
fn with_bios(limit: usize) -> RowGroupStore {
    use crate::index::text::{BM25Config, InvertedIndex};
    let store = RowGroupStore::new();
    store.set_reclaim_limit(limit);
    store
        .add_text_index(
            "Person",
            "bio",
            std::sync::Arc::new(parking_lot::RwLock::new(InvertedIndex::new(
                BM25Config::default(),
            ))),
        )
        .unwrap();
    store
}

/// The people whose bio names canals, with their scores' bits.
#[cfg(feature = "text-index")]
fn canals(store: &RowGroupStore) -> Vec<(NodeId, u64)> {
    let now = ReadView::committed(store.current_epoch());
    store
        .text_search("Person", "bio", "canals", 1_000, now)
        .unwrap()
        .into_iter()
        .map(|(id, score)| (id, score.to_bits()))
        .collect()
}

/// Two stores with the same random creates, writes, labels and deletes and the same
/// readers; one is also checked for ages out of its range at random points.
/// The checks change nothing but the bounds: after every step both hold the
/// same text scores, listed vectors and waiting rows, a collect after a write
/// is due in both or in neither, and every open reader reads and finds the
/// same.
#[cfg(feature = "text-index")]
#[test]
fn a_check_changes_no_score_and_no_later_collect() {
    for (limit, window) in [(usize::MAX, 0), (0, 0), (usize::MAX, 6), (0, 6)] {
        let (mut answered, mut taken_out) = (0, 0);
        for seed in 1..=48 {
            let plain = with_bios(limit);
            let checked = with_bios(limit);
            for store in [&plain, &checked] {
                store.create_property_index("age").unwrap();
            }
            let mut rng = Rng::new(seed);
            let (mut alive, mut every): (Vec<NodeId>, Vec<NodeId>) = (Vec::new(), Vec::new());
            let mut readers: Vec<EpochId> = Vec::new();
            for step in 0..400_u64 {
                let what = format!("limit {limit}, window {window}, seed {seed}, step {step}");
                let choice = rng.below(12);
                let age = Value::Int64(rng.int(88));
                let bio =
                    ["rides along canals", "plays the piano", "canals at night"][rng.below(3)];
                let picked = rng.below(alive.len());
                let horizon = |readers: &[EpochId]| {
                    let now = plain.current_epoch();
                    EpochId::new(
                        readers
                            .iter()
                            .fold(now, |oldest, reader| oldest.min(*reader))
                            .as_u64()
                            .min(now.as_u64().saturating_sub(window)),
                    )
                };
                match choice {
                    0..=7 => {
                        let mut created = None;
                        for store in [&plain, &checked] {
                            commit(store, 10 + step, |tx| match choice {
                                0..=2 => {
                                    let values = [("age", age.clone()), ("bio", Value::from(bio))];
                                    created = Some(tx.create_node(&["Person"], &values).unwrap());
                                }
                                _ if alive.is_empty() => {}
                                3 | 4 => {
                                    tx.set_node(alive[picked], "age", age.clone()).unwrap();
                                }
                                5 => {
                                    // Writing what the row holds changes nothing.
                                    tx.apply(DataOp::SetNodeProperty {
                                        id: alive[picked],
                                        key: PropertyKey::new("bio"),
                                        value: Value::from(bio),
                                    })
                                    .unwrap();
                                }
                                6 => {
                                    // As a write of the label it has, or lacks.
                                    let (id, label) = (alive[picked], "Person".into());
                                    tx.apply(if bio == "plays the piano" {
                                        DataOp::RemoveNodeLabel { id, label }
                                    } else {
                                        DataOp::AddNodeLabel { id, label }
                                    })
                                    .unwrap();
                                }
                                _ => tx.delete_node(alive[picked]).unwrap(),
                            });
                        }
                        if let Some(id) = created {
                            alive.push(id);
                            every.push(id);
                        } else if choice == 7 && !alive.is_empty() {
                            alive.swap_remove(picked);
                        }
                        let dropped = plain.gc_versions_after_write(horizon(&readers));
                        checked.gc_versions_after_write(horizon(&readers));
                        taken_out += dropped;
                    }
                    8 => readers.push(plain.current_epoch()),
                    _ => {
                        if choice < 11 && !readers.is_empty() {
                            readers.swap_remove(rng.below(readers.len()));
                        } else {
                            check_both_sides(&checked);
                        }
                        assert_eq!(plain.collect_stale_bounds(horizon(&readers)), 0, "{what}");
                        answered += checked.collect_stale_bounds(horizon(&readers));
                    }
                }
                assert_eq!(canals(&checked), canals(&plain), "{what}");
                assert_eq!(checked.listed_vectors(), plain.listed_vectors(), "{what}");
                assert_eq!(checked.waiting_rows(), plain.waiting_rows(), "{what}");
                for at in [horizon(&readers), plain.current_epoch()] {
                    assert_eq!(checked.collect_due(at), plain.collect_due(at), "{what}");
                }
                assert_eq!(checked.unlisted_stale_bounds(), NOTHING, "{what}");
                for at in readers.iter().copied().chain([plain.current_epoch()]) {
                    let view = ReadView::committed(at);
                    let found = |store: &RowGroupStore| {
                        let mut ids = store.find_nodes_by_property("age", &age, view).unwrap();
                        ids.sort_unstable();
                        ids
                    };
                    assert_eq!(found(&checked), found(&plain), "{what}: at {at:?}");
                    for id in &every {
                        assert_eq!(
                            checked.node_property(*id, "age", view).unwrap(),
                            plain.node_property(*id, "age", view).unwrap(),
                            "{what}: the reader at {at:?} of {id:?}"
                        );
                    }
                }
            }
        }
        assert!(
            answered > 100 && taken_out > 100,
            "limit {limit}, window {window}: {answered} answered, {taken_out} dropped"
        );
    }
}

/// A deleted document's text counts in the scores until a collect after a
/// write takes it out, and a range filter between two searches is no such
/// collect.
#[cfg(feature = "text-index")]
#[test]
fn a_filter_between_two_searches_leaves_the_scores() {
    let store = with_bios(usize::MAX);
    let mut ids = Vec::new();
    commit(&store, 10, |tx| {
        for (age, bio) in [
            (19, "rides along canals"),
            (3, "canals at night"),
            (12, "plays the piano"),
        ] {
            let values = [("age", Value::Int64(age)), ("bio", Value::from(bio))];
            ids.push(tx.create_node(&["Person"], &values).unwrap());
        }
    });
    store.collect(store.current_epoch());
    let now = commit(&store, 11, |tx| {
        tx.delete_node(ids[1]).unwrap();
        tx.set_node(ids[0], "age", Value::Int64(5)).unwrap();
    });
    let before = canals(&store);
    assert_eq!(before.len(), 1);
    assert!(may_be_older(&store));
    assert_eq!(store.collect_stale_bounds(now), 1);
    assert!(!may_be_older(&store));
    assert_eq!(canals(&store), before);
    store.collect(now);
    assert_ne!(canals(&store), before, "the collect takes the text out");
}

/// More rows wait than the limit allows when a check asks: its answer
/// reclaims none of them, at a reader's end.
#[test]
fn a_check_s_answer_reclaims_nothing() {
    let (store, people) = flat();
    store.set_reclaim_limit(usize::MAX);
    let deleted = commit(&store, 10, |tx| tx.detach_delete(people.gus).unwrap());
    store.collect(deleted);
    let waiting = store.waiting_rows();
    assert_eq!(waiting, (1, 2), "Gus and the edges of Gus");
    store.set_reclaim_limit(0);
    let lowered = commit(&store, 11, |tx| {
        tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
    });
    assert!(may_be_older(&store));
    let before = store.reclaim_counts();
    assert_eq!(store.collect_stale_bounds(lowered), 1);
    assert_eq!(store.reclaim_counts(), before);
    assert_eq!(store.waiting_rows(), waiting);
    assert!(!may_be_older(&store));
}

/// A deleted row no collect took out yet still counts for the rebuilt bound:
/// the bound is wide, never wrong, and narrows once the row is reclaimed.
#[test]
fn a_deleted_row_counts_for_the_bound_until_it_is_reclaimed() {
    let (store, people) = flat();
    let might =
        |op, age| store.node_property_might_match(&PropertyKey::new("age"), op, &Value::Int64(age));
    commit(&store, 10, |tx| {
        tx.set_node(people.mia, "age", Value::Int64(30)).unwrap();
    });
    store.collect(store.current_epoch());
    let now = commit(&store, 11, |tx| {
        tx.detach_delete(people.alix).unwrap();
        tx.set_node(people.mia, "age", Value::Int64(5)).unwrap();
    });
    assert!(might(CompareOp::Gt, 19), "30 is gone, the side is stale");
    assert_eq!(store.collect_stale_bounds(now), 1);
    assert!(!might(CompareOp::Gt, 19));
    assert!(might(CompareOp::Gt, 5), "Alix's 19 still counts");
    assert!(might(CompareOp::Gt, 4), "Mia is 5");
    store.gc_versions(now);
    assert!(!might(CompareOp::Gt, 5));
    assert!(might(CompareOp::Gt, 4));
}

/// Alix's age falls and Gus is no Person any more, with an index on the age
/// of every node and one on the age of a Person; a check asked.
#[cfg(feature = "testing-residency")]
fn indexed_and_asked() -> (RowGroupStore, People, EpochId) {
    let (store, people) = flat();
    store.create_property_index("age").unwrap();
    store.create_label_index("Person", "age").unwrap();
    let now = commit(&store, 10, |tx| {
        tx.set_node(people.alix, "age", Value::Int64(5)).unwrap();
        tx.remove_label(people.gus, "Person").unwrap();
    });
    assert!(may_be_older(&store));
    (store, people, now)
}

/// What the two indexes of [`indexed_and_asked`] hold: how many ages the one
/// on every node has, and which Persons the other has for 19, 5 and 3.
#[cfg(feature = "testing-residency")]
fn indexed(store: &RowGroupStore) -> (Option<usize>, [Vec<NodeId>; 3]) {
    (
        store.property_index_len("age"),
        [19, 5, 3].map(|age| {
            store
                .label_index_holds("Person", "age", &Value::Int64(age))
                .unwrap()
        }),
    )
}

/// The index entries of the values and labels a check's answer drops go with
/// them: nothing names them afterwards, so they would stay for good.
#[cfg(feature = "testing-residency")]
#[test]
fn a_check_s_answer_takes_the_index_entries_of_what_it_drops() {
    let (store, people, now) = indexed_and_asked();
    let (alix, gus) = (people.alix, people.gus);
    assert_eq!(
        indexed(&store),
        (Some(3), [vec![alix], vec![alix], vec![gus]])
    );
    assert_eq!(store.collect_stale_bounds(now), 1);
    assert_eq!(indexed(&store), (Some(2), [vec![], vec![alix], vec![]]));
    assert_eq!(store.update_nodes(), 0);
}

/// With a part on file that says whether a node still has the label, the row
/// group's kept values and label sets wait for a later collect, and so does
/// the entry of a node that lost the label.
#[cfg(feature = "testing-residency")]
#[test]
fn kept_versions_wait_with_a_label_s_index_entry_for_a_part_on_file() {
    use grafeo_common::storage::section::{ChunkMeta, ChunkPlace};

    use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};

    let refs: ChunkRefs = smallvec::smallvec![ChunkRef {
        meta: ChunkMeta::meta(),
        place: ChunkPlace {
            offset: 4096,
            length: 8,
            crc: 1,
        },
    }];
    let (store, people, now) = indexed_and_asked();
    let waiting = store.update_nodes();
    let (person, bits) = {
        let mut inner = store.inner.write();
        let person = inner.labels.get_id("Person").unwrap();
        let part = inner
            .nodes
            .get_mut(&0)
            .unwrap()
            .labels
            .get_mut(&person)
            .unwrap();
        part.set_refs(refs.clone());
        (person, part.evict().unwrap())
    };
    assert_eq!(store.collect_stale_bounds(now), 1);
    {
        let mut inner = store.inner.write();
        let part = inner
            .nodes
            .get_mut(&0)
            .unwrap()
            .labels
            .get_mut(&person)
            .unwrap();
        assert_eq!(part.install(&refs, bits), Installed::Done);
    }
    assert_eq!(store.update_nodes(), waiting);
    let [_, five, three] = indexed(&store).1;
    assert_eq!((five, three), (vec![people.alix], vec![people.gus]));

    store.collect(commit(&store, 11, |tx| {
        tx.set_node(people.mia, "city", Value::from("Utrecht"))
            .unwrap();
    }));
    assert_eq!(
        indexed(&store),
        (Some(2), [vec![], vec![people.alix], vec![]])
    );
    assert!(!may_be_older(&store), "and the bound is rebuilt");
}
