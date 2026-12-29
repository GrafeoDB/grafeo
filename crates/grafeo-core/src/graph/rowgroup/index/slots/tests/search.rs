//! Declared text and vector indexes: what their first search builds, what a build that fails
//! leaves, and the writes beside a build.

use std::sync::atomic::AtomicUsize;

use grafeo_common::types::{EpochId, PropertyKey};
use parking_lot::RwLock;

use super::super::Kind;
use super::*;
use crate::graph::conformance::Rng;
use crate::graph::rowgroup::{IndexNotice, IndexSearch, ReclaimBudget, ReclaimCause};
use crate::index::text::{InvertedIndex, TextIndexOptions};
use crate::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, PropertyVectorAccessor, QuantizationType,
    QuantizedHnswIndex, VectorIndexBuilder, VectorIndexKind,
};

const SEARCHES: [Kind; 2] = [Kind::Text, Kind::Vector];

/// The property each kind of index is on.
fn property(kind: Kind) -> &'static str {
    match kind {
        Kind::Text => "readme",
        _ => "embedding",
    }
}

/// The value of [`property`] numbered `n`: no two vectors are equal, so none is kept as the
/// duplicate of another.
fn value(kind: Kind, n: u16) -> Value {
    match kind {
        Kind::Text => Value::from(format!("compression engine {} {}", n % 7, n % 11)),
        _ => Value::Vector(Arc::from([f32::from(n % 50), f32::from(n / 50) * 100.0])),
    }
}

/// `groups` node row groups of 50 nodes each: repositories, and an issue for every fifth node,
/// each with a text and a vector of its own.
fn readmes(groups: u16) -> (RowGroupStore, Vec<NodeId>) {
    let store = RowGroupStore::new();
    let mut nodes = Vec::new();
    for group in 0..groups {
        let mut tx = Tx::begin(&store, 10 + u64::from(group));
        for row in 0..50 {
            let n = group * 50 + row;
            let label = if row % 5 == 0 { "Issue" } else { "Repository" };
            let values = SEARCHES.map(|kind| (property(kind), value(kind, n)));
            nodes.push(tx.create_node(&[label], &values).unwrap());
        }
        tx.commit().unwrap();
        store.reserve_node_ids(ROWS_PER_GROUP - 50).unwrap();
    }
    (store, nodes)
}

fn options() -> TextIndexOptions {
    TextIndexOptions::new().with_k1(1.5).with_b(0.5)
}

fn config() -> HnswConfig {
    HnswConfig::new(2, DistanceMetric::Euclidean)
}

fn declare(store: &RowGroupStore, kind: Kind, label: &str) {
    match kind {
        Kind::Text => store.declare_text_index(label, property(kind), options()),
        _ => store.declare_vector_index(label, property(kind), HnswIndex::new(config()).into()),
    }
}

/// Puts an index on the repositories built at once from what a reader of now sees, as a
/// statement's is, in place of the one there.
fn create(store: &RowGroupStore, kind: Kind) {
    if kind == Kind::Vector {
        return put_built_at_once(store, HnswIndex::new(config()).into());
    }
    let index = Arc::new(RwLock::new(text_index_of_now(store)));
    store
        .add_text_index("Repository", property(kind), index)
        .unwrap();
}

/// A text index of what a reader of now sees on the repositories.
fn text_index_of_now(store: &RowGroupStore) -> InvertedIndex {
    let mut index = InvertedIndex::with_options(options());
    for (id, value) in values(store, Kind::Text) {
        if let Value::String(text) = value {
            index.insert(id, &text);
        }
    }
    index
}

/// [`create`] of a vector index: `index`, an empty one, with the vectors of now.
fn put_built_at_once(store: &RowGroupStore, index: VectorIndexKind) {
    let mut index = VectorIndexBuilder::new(index);
    let key = PropertyKey::new("embedding");
    let vectors = PropertyVectorAccessor::new(store, key, ReadView::latest());
    for (id, value) in values(store, Kind::Vector) {
        if let Value::Vector(vector) = value {
            index.insert(id, &vector, &vectors);
        }
    }
    let index = Arc::new(index.finish());
    store
        .add_vector_index("Repository", "embedding", index)
        .unwrap();
}

/// What a reader of now sees of [`property`] on each repository that has one.
fn values(store: &RowGroupStore, kind: Kind) -> Vec<(NodeId, Value)> {
    let latest = ReadView::latest();
    store
        .nodes_by_label("Repository", latest)
        .unwrap()
        .into_iter()
        .filter_map(|id| {
            Some((
                id,
                store.node_property(id, property(kind), latest).unwrap()?,
            ))
        })
        .collect()
}

fn remove(store: &RowGroupStore, kind: Kind, label: &str) -> bool {
    match kind {
        Kind::Text => store.remove_text_index(label, property(kind)),
        _ => store.remove_vector_index(label, property(kind)),
    }
}

/// The nodes a search of the index of `kind` on `label` finds, every one for a text index, the 20
/// nearest to the middle for a vector index; `None` without the index.
fn searched(store: &RowGroupStore, kind: Kind, label: &str) -> Result<Option<Vec<NodeId>>> {
    let latest = ReadView::latest();
    // A beam wider than the index: the graph search is then exact.
    let search = |k| IndexSearch {
        k,
        ef: Some(1000),
        allowed: None,
    };
    Ok(match kind {
        Kind::Text => store
            .text_index_search_at(label, property(kind), "engine", search(5000), latest)?
            .map(|found| found.into_iter().map(|(id, _)| id).collect()),
        _ => store
            .vector_index_search_at(label, property(kind), &[20.3, 90.0], search(20), latest)?
            .map(|found| found.into_iter().map(|(id, _)| id).collect()),
    })
}

/// What the index of `kind` on the repositories holds, in a form two indexes of the same content
/// share, and what a search through it finds.
fn held_by(store: &RowGroupStore, kind: Kind) -> (String, Option<Vec<NodeId>>) {
    let content = match kind {
        Kind::Text => {
            let index = store.get_text_index("Repository", "readme").unwrap();
            let (mut postings, lengths, total) = index.read().snapshot();
            for (_, nodes) in &mut postings {
                nodes.sort_unstable();
            }
            format!("{postings:?} {lengths:?} {total}")
        }
        _ => {
            let index = store.get_vector_index("Repository", "embedding").unwrap();
            let (_, _, members) = index.snapshot_topology();
            let mut members: Vec<NodeId> = members.into_iter().map(|(id, _)| id).collect();
            members.sort_unstable();
            format!("{members:?}")
        }
    };
    (content, searched(store, kind, "Repository").unwrap())
}

/// Asserts that the index holds what one built at once from the rows holds, and that the account
/// counts it as a walk does.
fn assert_as_created(store: &RowGroupStore, kind: Kind) {
    let first_use = held_by(store, kind);
    assert_eq!(store.account_mismatches(), Vec::new(), "{kind:?}");
    create(store, kind);
    assert_eq!(first_use, held_by(store, kind), "{kind:?}");
}

/// Collects up to `epoch` and reclaims the rows that leaves dead: an index holds a deleted node's
/// vector until then.
fn collect(store: &RowGroupStore, epoch: EpochId) {
    store.collect(epoch);
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
}

/// How many documents or vectors each index holds, without a build.
fn sizes(store: &RowGroupStore, kind: Kind) -> Vec<usize> {
    match kind {
        Kind::Text => store
            .text_index_entries()
            .iter()
            .map(|(_, _, index)| index.read().len())
            .collect(),
        _ => store
            .vector_index_entries()
            .iter()
            .map(|(_, _, index)| index.len())
            .collect(),
    }
}

/// A declared index is listed with its settings and stays empty under the writes; the first use,
/// whichever it is, builds it once, equal to one built at once.
#[test]
fn the_first_search_builds_a_declared_index_once() {
    type Use = fn(&RowGroupStore, NodeId);
    let uses: [(Kind, Use); 9] = [
        (Kind::Text, |store, _| {
            assert!(searched(store, Kind::Text, "Repository").unwrap().is_some());
        }),
        (Kind::Text, |store, _| {
            let found = GraphStore::text_search(
                store,
                "Repository",
                "readme",
                "engine",
                3,
                ReadView::latest(),
            );
            assert_eq!(found.unwrap().len(), 3);
        }),
        (Kind::Text, |store, _| {
            let found = store.text_search_with_threshold(
                "Repository",
                "readme",
                "engine",
                0.0,
                ReadView::latest(),
            );
            assert_eq!(found.unwrap().len(), 120);
        }),
        (Kind::Text, |store, node| {
            let score = store.score_text(
                node,
                "Repository",
                "readme",
                "compression",
                ReadView::latest(),
            );
            assert!(score.unwrap().unwrap() > 0.0);
        }),
        (Kind::Text, |store, _| {
            let index = store.get_text_index("Repository", "readme").unwrap();
            assert_eq!(index.read().len(), 120);
        }),
        (Kind::Vector, |store, _| {
            assert!(
                searched(store, Kind::Vector, "Repository")
                    .unwrap()
                    .is_some()
            );
        }),
        (Kind::Vector, |store, _| {
            let search = IndexSearch {
                k: 4,
                ef: None,
                allowed: None,
            };
            let queries = [vec![1.0, 1.0], vec![30.0, 200.0]];
            let found = store.vector_index_batch_search_at(
                "Repository",
                "embedding",
                &queries,
                search,
                ReadView::latest(),
            );
            let found = found.unwrap().unwrap();
            assert_eq!(found.iter().map(Vec::len).collect::<Vec<_>>(), [4, 4]);
        }),
        (Kind::Vector, |store, _| {
            let found = GraphStore::vector_search(
                store,
                Some("Repository"),
                "embedding",
                &[1.0, 1.0],
                4,
                DistanceMetric::Euclidean,
                ReadView::latest(),
            );
            assert_eq!(found.unwrap().len(), 4);
        }),
        (Kind::Vector, |store, _| {
            let index = store.get_vector_index("Repository", "embedding").unwrap();
            assert_eq!(index.len(), 120);
        }),
    ];
    for (at, (kind, first_use)) in uses.into_iter().enumerate() {
        let (store, nodes) = readmes(3);
        declare(&store, kind, "Repository");
        declare(&store, kind, "Repository");
        match kind {
            Kind::Text => {
                assert!(GraphStore::has_text_index(&store, "Repository", "readme"));
                let kept = store.text_index_options("Repository", "readme").unwrap();
                assert_eq!(kept.k1().to_bits(), 1.5_f64.to_bits());
            }
            _ => {
                assert!(GraphStore::has_vector_index_on(&store, "embedding"));
                let kept = GraphStore::vector_index_config(&store, "Repository", "embedding");
                assert_eq!(kept.unwrap().dimensions, 2);
            }
        }
        let mut tx = Tx::begin(&store, 90);
        tx.set_node(nodes[1], property(kind), value(kind, 450))
            .unwrap();
        tx.delete_node(nodes[2]).unwrap();
        tx.create_node(&["Repository"], &[(property(kind), value(kind, 460))])
            .unwrap();
        tx.commit().unwrap();
        collect(&store, store.current_epoch());
        assert_eq!(sizes(&store, kind), [0], "use {at}: the writes skip it");
        assert_eq!(builds(&store), [0, 0], "use {at}: nothing searched it");
        assert_eq!(store.account_mismatches(), Vec::new());

        first_use(&store, nodes[6]);
        assert_eq!(builds(&store), [1, 0], "use {at}");
        assert_eq!(sizes(&store, kind), [120]);
        assert!(!store.has_declared_search.load(Ordering::Relaxed));
        // Rows entered in the order of their ids, as a build at once does, so the graph is its.
        let topology = |store: &RowGroupStore| {
            let index = store.get_vector_index("Repository", "embedding");
            index.map(|index| index.snapshot_topology())
        };
        let built = topology(&store);
        assert_as_created(&store, kind);
        assert_eq!(built, topology(&store), "use {at}");
        assert_eq!(builds(&store), [1, 0], "use {at}");
    }
}

/// A search no declared index serves builds none, and one removed before its first use is gone. A
/// text or vector index that waits costs a lookup of a property nothing.
#[test]
fn only_the_index_a_search_reads_is_built() {
    for kind in SEARCHES {
        let (store, nodes) = readmes(1);
        declare(&store, kind, "Issue");
        assert!(!store.has_declared.load(Ordering::Relaxed));
        assert_eq!(store.waiting_indexes(), Vec::new());
        assert_eq!(searched(&store, kind, "Repository").unwrap(), None);
        // The rows answer a search without a label, and one by another metric than the index's.
        for (label, metric) in [
            (None, DistanceMetric::Euclidean),
            (Some("Issue"), DistanceMetric::Manhattan),
        ] {
            let found = GraphStore::vector_search(
                &store,
                label,
                "embedding",
                &[0.0, 0.0],
                1,
                metric,
                ReadView::latest(),
            );
            assert_eq!(found.unwrap()[0].0, nodes[0]);
        }
        assert_eq!(builds(&store), [0, 0]);
        assert!(remove(&store, kind, "Issue"));
        assert!(!remove(&store, kind, "Issue"));
        assert_eq!(searched(&store, kind, "Issue").unwrap(), None);
        assert_eq!(builds(&store), [0, 0]);
        assert_eq!(store.account_mismatches(), Vec::new());
        // One put in place of a declared one is ready.
        declare(&store, kind, "Repository");
        create(&store, kind);
        assert!(!store.has_declared_search.load(Ordering::Relaxed));
        assert!(
            searched(&store, kind, "Repository").unwrap().is_some(),
            "{kind:?}"
        );
        assert_eq!(builds(&store), [0, 0]);
    }
}

/// With the memory limit met a search builds its index all the same: nothing else answers it.
#[test]
fn a_search_builds_its_index_whatever_the_limit() {
    for kind in SEARCHES {
        let (store, _) = readmes(2);
        let manager = BufferManager::with_budget(64 << 20);
        store.attach_memory(Arc::clone(&manager));
        declare(&store, kind, "Repository");
        let used = manager.stats().total_allocated;
        let full = manager.reserve_forced((64 << 20) - used, MemoryRegion::ExecutionBuffers);
        let found = searched(&store, kind, "Repository").unwrap();
        assert!(found.is_some_and(|found| !found.is_empty()), "{kind:?}");
        assert_eq!(builds(&store), [1, 0]);
        drop(full);
        assert_as_created(&store, kind);
    }
}

/// Every kind of write between the holds of a build, in a row group it filled, in one it has yet
/// to fill and in a new one, committed, rolled back or open until after the build: the index holds
/// what one built afterwards does, and the account what a walk finds.
#[test]
fn writes_between_the_holds_of_a_build_reach_the_search_index() {
    for kind in SEARCHES {
        let (store, nodes) = readmes(4);
        let store = kept(store);
        let on = property(kind);
        declare(store, kind, "Repository");
        let mut open = Some((Tx::begin(store, 70), Tx::begin(store, 71)));
        let (left_open, opened) = mpsc::channel();
        let mut filled = None;
        let found = hooked(
            move |step| {
                // A vector build loads every row group before each hold, so its steps tell the one
                // it filled last.
                if let Step::Filled(group) = step {
                    filled = Some(group);
                    return Ok(());
                }
                assert_eq!(store.account_mismatches(), Vec::new(), "after {filled:?}");
                if filled != Some(1) {
                    return Ok(());
                }
                // Nothing to save of an index that is not whole.
                assert!(store.inner.write().taken_vector_indexes(false).is_empty());
                for (turn, of) in [&nodes[..30], &nodes[150..]].into_iter().enumerate() {
                    let n = 300 + 10 * u16::try_from(turn).unwrap();
                    let mut tx = Tx::begin(store, 80 + turn as u64);
                    tx.set_node(of[1], on, value(kind, n)).unwrap();
                    tx.remove_node_value(of[2], on).unwrap();
                    tx.remove_label(of[3], "Repository").unwrap();
                    tx.add_label(of[5], "Repository").unwrap();
                    tx.delete_node(of[4]).unwrap();
                    tx.create_node(&["Repository"], &[(on, value(kind, n + 1))])
                        .unwrap();
                    tx.commit().unwrap();
                    let mut undone = Tx::begin(store, 90 + turn as u64);
                    undone.set_node(of[6], on, value(kind, n + 2)).unwrap();
                    undone.remove_label(of[7], "Repository").unwrap();
                    undone.add_label(of[10], "Repository").unwrap();
                    undone.delete_node(of[8]).unwrap();
                    undone.roll_back().unwrap();
                }
                store.collect(store.current_epoch());
                store.reserve_node_ids(ROWS_PER_GROUP).unwrap();
                let (mut commits, mut undone) = open.take().unwrap();
                for (tx, at, n) in [(&mut commits, 11, 350), (&mut undone, 21, 360)] {
                    tx.set_node(nodes[at], on, value(kind, n)).unwrap();
                    tx.delete_node(nodes[at + 1]).unwrap();
                    tx.set_node(nodes[150 + at], on, value(kind, n + 1))
                        .unwrap();
                    tx.create_node(&["Repository"], &[(on, value(kind, n + 2))])
                        .unwrap();
                }
                left_open.send((commits, undone)).unwrap();
                filled = None;
                Ok(())
            },
            || searched(store, kind, "Repository").unwrap(),
        );
        assert!(found.is_some());
        assert_eq!(builds(store), [1, 0]);
        let (commits, undone) = opened.recv().unwrap();
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_as_created(store, kind);
        commits.commit().unwrap();
        undone.roll_back().unwrap();
        assert_as_created(store, kind);
        collect(store, store.current_epoch());
        assert_as_created(store, kind);
    }
}

/// A row group of more rows than one hold takes is filled in several, with writes between them on
/// both sides of where the build is.
#[test]
fn a_large_row_group_is_filled_in_several_holds() {
    for kind in SEARCHES {
        let store = RowGroupStore::new();
        let per_hold = kind.rows_per_hold();
        let rows = u16::try_from(per_hold * 2 + 10).unwrap();
        let on = property(kind);
        let mut tx = Tx::begin(&store, 10);
        let nodes: Vec<NodeId> = (0..rows)
            .map(|n| tx.create_node(&["Repository"], &[(on, value(kind, n))]))
            .collect::<std::result::Result<_, _>>()
            .unwrap();
        tx.commit().unwrap();
        let store = kept(store);
        declare(store, kind, "Repository");
        let (hold, holds) = mpsc::channel();
        let mut written = 0;
        let found = hooked(
            move |step| {
                match step {
                    Step::Filled(group) => hold.send((group, sizes(store, kind)[0])).unwrap(),
                    Step::Unlocked(_) => {
                        // Row 5 is filled after the first hold, the next after the second.
                        let mut tx = Tx::begin(store, 20 + u64::from(written));
                        let rewritten = [5, per_hold * 3 / 2, usize::from(rows) - 1];
                        for (at, n) in rewritten.into_iter().zip(rows + 10 * written..) {
                            tx.set_node(nodes[at], on, value(kind, n)).unwrap();
                        }
                        tx.remove_node_value(nodes[100 + usize::from(written)], on)
                            .unwrap();
                        tx.commit().unwrap();
                        written += 1;
                    }
                }
                Ok(())
            },
            || searched(store, kind, "Repository").unwrap(),
        );
        assert!(found.is_some());
        let holds: Vec<(u64, usize)> = holds.iter().collect();
        assert_eq!(holds.len(), 3, "{holds:?}");
        assert!(holds[0].1 <= per_hold + 3, "{holds:?}");
        assert_eq!(sizes(store, kind), [usize::from(rows) - 3]);
        assert_eq!(builds(store), [1, 0]);
        assert_as_created(store, kind);
        assert_eq!(store.account_mismatches(), Vec::new());
    }
}

/// As for a property index: a write that waits for a hold of a build gets in before the next one.
#[test]
fn a_waiting_write_gets_its_turn_while_a_search_builds() {
    for kind in SEARCHES {
        let store = Arc::new(readmes(20).0);
        declare(&store, kind, "Repository");
        assert_writes_get_turns(&store, &format!("{kind:?}"), || {
            assert!(searched(&store, kind, "Repository").unwrap().is_some());
        });
        assert_eq!(builds(&store), [1, 0], "{kind:?}");
        assert_as_created(&store, kind);
    }
}

/// A quantizer fitted in the middle of a build of many holds: the index equals the one a statement
/// makes of the same rows, its quantizer, graph and codes. So does a scalar one, which has only
/// the graph.
#[test]
fn a_quantized_index_built_in_holds_equals_one_built_at_once() {
    for quantization in [
        QuantizationType::Scalar,
        QuantizationType::Product { num_subvectors: 1 },
    ] {
        let store = RowGroupStore::new();
        let mut tx = Tx::begin(&store, 10);
        // More than the 1,000 vectors the quantizer is fitted to.
        for n in 0..1_100 {
            let embedding = value(Kind::Vector, n);
            tx.create_node(&["Repository"], &[("embedding", embedding)])
                .unwrap();
        }
        tx.commit().unwrap();
        let empty = || VectorIndexKind::from(QuantizedHnswIndex::new(config(), quantization));
        store.declare_vector_index("Repository", "embedding", empty());
        let held = || {
            let index = store.get_vector_index("Repository", "embedding").unwrap();
            let quantized = index.as_quantized().unwrap();
            assert_eq!(
                quantized.code_length().is_some(),
                quantization != QuantizationType::Scalar,
                "product is fitted"
            );
            let members: Vec<_> = index
                .hnsw()
                .member_ids()
                .into_iter()
                .map(|id| (id, quantized.saved_member(id).unwrap()))
                .collect();
            (
                quantized.saved_quantizer(),
                index.hnsw().entry_and_top(),
                members,
            )
        };
        let first_use = held();
        assert_eq!(builds(&store), [1, 0]);
        assert_eq!(first_use.2.len(), 1_100);

        put_built_at_once(&store, empty());
        assert!(
            first_use == held(),
            "{quantization:?}: the two indexes differ"
        );
        assert_eq!(builds(&store), [1, 0]);
    }
}

/// Writes of other threads go on beside a build, and the threads that search wait for the one
/// that builds.
#[test]
fn a_search_index_built_beside_writes_holds_them() {
    for kind in SEARCHES {
        let (store, nodes) = readmes(6);
        let on = property(kind);
        declare(&store, kind, "Repository");
        std::thread::scope(|threads| {
            threads.spawn(|| {
                for (turn, chunk) in nodes.chunks(20).enumerate() {
                    let mut tx = Tx::begin(&store, 100 + turn as u64);
                    for (at, node) in chunk.iter().enumerate() {
                        let n = u16::try_from(400 + turn * 20 + at).unwrap();
                        match at % 4 {
                            0 => tx.set_node(*node, on, value(kind, n)).unwrap(),
                            1 => tx.delete_node(*node).unwrap(),
                            // An issue, every fifth node, becomes a repository.
                            2 if at % 5 == 0 => tx.add_label(*node, "Repository").unwrap(),
                            2 => tx.remove_label(*node, "Repository").unwrap(),
                            _ => {
                                tx.create_node(&["Repository"], &[(on, value(kind, n))])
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
                threads.spawn(|| searched(&store, kind, "Repository").unwrap().unwrap());
            }
        });
        assert_eq!(builds(&store), [1, 0], "{kind:?}: one thread built it");
        collect(&store, store.current_epoch());
        assert_as_created(&store, kind);
    }
}

/// A build that fails, between two holds or at the end of one, fails its search with its error and
/// leaves the index declared and empty with its settings, and the next search builds it.
#[test]
fn a_search_build_that_fails_half_way_leaves_the_index_declared() {
    let failure = || Error::Internal("no such sector".to_string());
    for kind in SEARCHES {
        for fails_after in [None, Some(0), Some(1)] {
            let (store, nodes) = readmes(3);
            if kind == Kind::Text {
                declare(&store, kind, "Repository");
            } else {
                let index = QuantizedHnswIndex::new(config(), QuantizationType::Scalar);
                store.declare_vector_index("Repository", "embedding", index.into());
            }
            let empty = store.inner.read().indexes.walk_bytes();
            let mut filled = None;
            let hook = move |step| match step {
                Step::Filled(group) => {
                    filled = Some(group);
                    // At the end of the last group, under the lock.
                    (group < 2).then_some(()).ok_or_else(failure)
                }
                Step::Unlocked(_) if fails_after.is_some() && filled == fails_after => {
                    Err(failure())
                }
                Step::Unlocked(_) => Ok(()),
            };
            let error = hooked(hook, || searched(&store, kind, "Repository")).unwrap_err();
            assert!(error.to_string().contains("no such sector"), "{error}");
            assert_eq!(builds(&store), [1, 1]);
            assert_eq!(sizes(&store, kind), [0]);
            assert_eq!(store.inner.read().indexes.walk_bytes(), empty);
            assert_eq!(store.account_mismatches(), Vec::new(), "{fails_after:?}");
            // The writes skip it again.
            let mut tx = Tx::begin(&store, 90);
            tx.set_node(nodes[1], property(kind), value(kind, 450))
                .unwrap();
            tx.commit().unwrap();
            assert_eq!(sizes(&store, kind), [0]);

            assert!(searched(&store, kind, "Repository").unwrap().is_some());
            assert_eq!(builds(&store), [2, 1]);
            if kind == Kind::Vector {
                let kept = store.vector_index_quantization("Repository", "embedding");
                assert_eq!(kept, Some(QuantizationType::Scalar));
            }
            assert_as_created(&store, kind);
        }
    }
}

/// A handle asked for while its index cannot be built is none, not an empty index.
#[test]
fn a_handle_of_an_index_that_cannot_be_built_is_none() {
    for kind in SEARCHES {
        let (store, _) = readmes(1);
        declare(&store, kind, "Repository");
        let has_handle = || match kind {
            Kind::Text => store.get_text_index("Repository", "readme").is_some(),
            _ => store.get_vector_index("Repository", "embedding").is_some(),
        };
        let failing = |_| Err(Error::Internal("no such sector".to_string()));
        assert!(!hooked(failing, has_handle), "{kind:?}");
        assert!(has_handle());
    }
}

/// An index removed while it is built is gone, and one made in its place holds every row.
#[test]
fn a_search_index_removed_during_its_build_stays_removed() {
    for kind in SEARCHES {
        for again in [false, true] {
            let (store, _) = readmes(3);
            let store = kept(store);
            declare(store, kind, "Repository");
            let mut filled = false;
            let found = hooked(
                move |step| {
                    if let Step::Filled(_) = step {
                        filled = true;
                    } else if std::mem::take(&mut filled) {
                        assert!(remove(store, kind, "Repository"));
                        if again {
                            create(store, kind);
                        }
                        assert_eq!(store.account_mismatches(), Vec::new());
                    }
                    Ok(())
                },
                || searched(store, kind, "Repository").unwrap(),
            );
            assert_eq!(found.is_some(), again, "{kind:?}");
            assert_eq!(builds(store), [1, 0]);
            assert_eq!(sizes(store, kind).len(), usize::from(again));
            assert_eq!(store.account_mismatches(), Vec::new());
            if again {
                assert_as_created(store, kind);
            }
        }
    }
}

/// A checkpoint takes no index that waits for its first use: there is nothing of it to save.
#[test]
fn a_checkpoint_takes_a_vector_index_once_it_is_built() {
    let (store, _) = readmes(2);
    declare(&store, Kind::Vector, "Repository");
    let taken = |store: &RowGroupStore| {
        let taken = store.inner.write().taken_vector_indexes(false);
        for index in &taken {
            store.end_vector_save(&index.saving);
        }
        taken.len()
    };
    assert_eq!(taken(&store), 0);
    searched(&store, Kind::Vector, "Repository").unwrap();
    assert_eq!(taken(&store), 1);
    assert_eq!(store.account_mismatches(), Vec::new());
}

/// A store tells of each vector index a first use built, also in a named graph, with no lock of
/// the store held; not of a text index, of a build that failed, or of one put in ready.
#[test]
fn a_store_tells_of_the_vector_indexes_it_built() {
    let (store, _) = readmes(2);
    store.create_graph("trips").unwrap();
    let trips = store.graph("trips").unwrap();
    let mut tx = Tx::begin(&*trips, 50);
    let embedding = value(Kind::Vector, 1);
    tx.create_node(&["Repository"], &[("embedding", embedding)])
        .unwrap();
    tx.commit().unwrap();
    let told = Arc::new(AtomicUsize::new(0));
    let counts = Arc::clone(&told);
    store.attach_index_notice(Arc::new(move |notice: IndexNotice<'_>| {
        #[cfg(debug_assertions)]
        assert_eq!(super::super::guards_held(), 0);
        assert!(matches!(notice, IndexNotice::Built), "{notice:?}");
        counts.fetch_add(1, Ordering::Relaxed);
    }));
    for kind in SEARCHES {
        declare(&store, kind, "Repository");
    }
    declare(&trips, Kind::Vector, "Repository");
    searched(&store, Kind::Text, "Repository").unwrap();
    let failing = |_| Err(Error::Internal("no such sector".to_string()));
    hooked(failing, || searched(&store, Kind::Vector, "Repository")).unwrap_err();
    assert_eq!(told.load(Ordering::Relaxed), 0);
    searched(&store, Kind::Vector, "Repository").unwrap();
    searched(&store, Kind::Vector, "Repository").unwrap();
    assert_eq!(told.load(Ordering::Relaxed), 1);
    searched(&trips, Kind::Vector, "Repository").unwrap();
    assert_eq!(told.load(Ordering::Relaxed), 2);
    create(&store, Kind::Vector);
    assert_eq!(told.load(Ordering::Relaxed), 2);
}

/// The bytes the text index on the repositories holds, and those of a restored copy of it, whose
/// lists and maps have no room to spare.
fn text_bytes(store: &RowGroupStore) -> (usize, usize) {
    let index = store.get_text_index("Repository", "readme").unwrap();
    let index = index.read();
    let (postings, lengths, total) = index.snapshot();
    let mut copy = InvertedIndex::with_options(options());
    copy.restore(postings, lengths, total);
    (index.counted_bytes(), copy.counted_bytes())
}

/// A text index created at once has no room to spare, and the account follows. A single write
/// leaves it the room a list grew by.
#[test]
fn a_text_index_created_at_once_is_fitted_and_not_after_a_write() {
    for groups in [1, 3] {
        let (store, nodes) = readmes(groups);
        create(&store, Kind::Text);
        let (held, fitted) = text_bytes(&store);
        assert_eq!(held, fitted);
        assert_eq!(store.account_mismatches(), Vec::new());
        let mut tx = Tx::begin(&store, 90);
        tx.set_node(nodes[1], "readme", Value::from("compression in Prague"))
            .unwrap();
        tx.commit().unwrap();
        let (held, fitted) = text_bytes(&store);
        assert!(held > fitted, "{held}, fitted {fitted}");
        assert_eq!(store.account_mismatches(), Vec::new());
    }
}

/// A store's text index holds nodes on both sides of `u32::MAX`, built and written.
#[test]
fn a_text_index_holds_node_ids_past_32_bits() {
    let (store, _) = readmes(1);
    store.reserve_node_ids(u64::from(u32::MAX)).unwrap();
    let mut tx = Tx::begin(&store, 90);
    let past = |n| [("readme", Value::from(format!("storage engine {n}")))];
    let built = tx.create_node(&["Repository"], &past(1)).unwrap();
    tx.commit().unwrap();
    assert!(built.as_u64() > u64::from(u32::MAX));
    declare(&store, Kind::Text, "Repository");
    let found = |store: &RowGroupStore| searched(store, Kind::Text, "Repository").unwrap().unwrap();
    assert_eq!(found(&store).len(), 41);
    assert!(found(&store).contains(&built));

    let mut tx = Tx::begin(&store, 91);
    let written = tx.create_node(&["Repository"], &past(2)).unwrap();
    tx.delete_node(built).unwrap();
    tx.commit().unwrap();
    collect(&store, store.current_epoch());
    assert_eq!(found(&store).len(), 41);
    assert!(found(&store).contains(&written) && !found(&store).contains(&built));
    assert_as_created(&store, Kind::Text);
}

/// A build loads the parts each hold reads before it. One evicted between the load and the hold
/// loads again; parts that never stay fail the search with the memory limit's refusal.
#[cfg(feature = "testing-residency")]
#[test]
fn a_search_build_loads_again_what_leaves_memory_before_its_hold() {
    for kind in SEARCHES {
        for evictions in [0, 3, u32::MAX] {
            let store = on_file(readmes(2).0);
            store.attach_memory(BufferManager::with_budget(64 << 20));
            declare(&store, kind, "Repository");
            let evicts = Arc::clone(&store);
            let mut left = evictions;
            let hook = move |step| {
                if matches!(step, Step::Unlocked(_)) && left > 0 {
                    left -= 1;
                    assert!(evicts.drop_clean_parts() > 0);
                }
                Ok(())
            };
            let found = hooked(hook, || searched(&store, kind, "Repository"));
            assert_eq!(store.account_mismatches(), Vec::new());
            if evictions == u32::MAX {
                let error = found.unwrap_err();
                assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
                assert_eq!(builds(&store), [1, 1]);
                assert_eq!(sizes(&store, kind), [0]);
            } else {
                assert!(found.unwrap().is_some());
                assert_eq!(builds(&store), [1, 0]);
                assert_as_created(&store, kind);
            }
        }
    }
}

/// How often a removal walked every list of the text index on the repositories.
fn walks(store: &RowGroupStore) -> usize {
    let index = store.get_text_index("Repository", "readme").unwrap();
    let index = index.read();
    index.walks
}

/// Every write that changes a document finds it by the text the index holds, without a walk of
/// the lists: committed, rolled back whole and rolled back to a savepoint.
#[test]
fn a_changed_document_is_found_by_its_old_text() {
    type Write = fn(&mut Tx<'_, RowGroupStore>, &[NodeId]);
    let writes: [(&str, Write); 13] = [
        ("a text", |tx, nodes| {
            tx.set_node(nodes[1], "readme", Value::from("Prague engine"))
                .unwrap();
        }),
        ("the same text", |tx, nodes| {
            let same = value(Kind::Text, 1);
            tx.set_node(nodes[1], "readme", same).unwrap();
        }),
        ("two texts", |tx, nodes| {
            tx.set_node(nodes[1], "readme", Value::from("Prague engine"))
                .unwrap();
            tx.set_node(nodes[1], "readme", Value::from("Paris engine engine"))
                .unwrap();
        }),
        ("a number, then a text", |tx, nodes| {
            tx.set_node(nodes[1], "readme", Value::Int64(19)).unwrap();
            tx.set_node(nodes[1], "readme", Value::from("Berlin engine"))
                .unwrap();
        }),
        ("a number", |tx, nodes| {
            tx.set_node(nodes[1], "readme", Value::Int64(19)).unwrap();
        }),
        ("no text", |tx, nodes| {
            tx.remove_node_value(nodes[1], "readme").unwrap();
        }),
        ("no label", |tx, nodes| {
            tx.remove_label(nodes[1], "Repository").unwrap();
        }),
        ("no label, then a text", |tx, nodes| {
            tx.remove_label(nodes[1], "Repository").unwrap();
            tx.set_node(nodes[1], "readme", Value::from("Prague engine"))
                .unwrap();
        }),
        ("a text, then no label", |tx, nodes| {
            tx.set_node(nodes[1], "readme", Value::from("Prague engine"))
                .unwrap();
            tx.remove_label(nodes[1], "Repository").unwrap();
        }),
        ("no label and the label again", |tx, nodes| {
            tx.remove_label(nodes[1], "Repository").unwrap();
            tx.set_node(nodes[1], "readme", Value::from("Prague engine"))
                .unwrap();
            tx.add_label(nodes[1], "Repository").unwrap();
        }),
        ("the label on a node with a text", |tx, nodes| {
            tx.add_label(nodes[5], "Repository").unwrap();
        }),
        ("a text on a node without the label", |tx, nodes| {
            tx.set_node(nodes[5], "readme", Value::from("Prague engine"))
                .unwrap();
        }),
        ("a new node", |tx, _| {
            let text = Value::from("Prague engine");
            let id = tx
                .create_node(&["Repository"], &[("readme", text)])
                .unwrap();
            tx.set_node(id, "readme", Value::from("Paris engine"))
                .unwrap();
        }),
    ];
    for (what, write) in writes {
        for end in ["commit", "rollback", "savepoint"] {
            let (store, nodes) = readmes(1);
            declare(&store, Kind::Text, "Repository");
            searched(&store, Kind::Text, "Repository").unwrap();
            let mut tx = Tx::begin(&store, 90);
            // A write of its own before the savepoint, on the same node.
            if end == "savepoint" {
                tx.set_node(nodes[1], "readme", Value::from("Amsterdam engine"))
                    .unwrap();
            }
            let mark = tx.mark();
            write(&mut tx, &nodes);
            match end {
                "commit" => {
                    tx.commit().unwrap();
                }
                "rollback" => tx.roll_back().unwrap(),
                _ => {
                    tx.roll_back_to(mark).unwrap();
                    tx.commit().unwrap();
                }
            }
            assert_eq!(walks(&store), 0, "{what}, {end}");
            assert_as_created(&store, Kind::Text);
        }
    }
}

/// The deleted documents of a collect go in one walk of the lists, however many there are and in
/// however many row groups; a collect without one walks none, and waits for no reader of the
/// index.
#[test]
fn a_collect_takes_its_deleted_documents_out_in_one_walk() {
    let (store, nodes) = readmes(3);
    declare(&store, Kind::Text, "Repository");
    searched(&store, Kind::Text, "Repository").unwrap();
    let mut tx = Tx::begin(&store, 90);
    for id in nodes.iter().skip(1).step_by(3) {
        tx.delete_node(*id).unwrap();
    }
    tx.commit().unwrap();
    collect(&store, store.current_epoch());
    assert_eq!(walks(&store), 1);
    // An issue is in no index, and a deleted one is no work for this one.
    let mut tx = Tx::begin(&store, 91);
    tx.delete_node(nodes[0]).unwrap();
    tx.commit().unwrap();
    let index = store.get_text_index("Repository", "readme").unwrap();
    let reader = index.read();
    let (done, collected) = mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            collect(&store, store.current_epoch());
            done.send(()).unwrap();
        });
        let waited = collected.recv_timeout(Duration::from_secs(60));
        // Let go first, or a collect that waits would hang the test.
        drop(reader);
        waited.expect("the collect waits for a reader of the index");
    });
    assert_eq!(walks(&store), 1);
    assert_as_created(&store, Kind::Text);
}

/// What an index holds under the id a new node gets is replaced, though no write knows its text.
#[test]
fn a_new_node_replaces_what_the_index_holds_under_its_id() {
    let (store, _) = readmes(1);
    declare(&store, Kind::Text, "Repository");
    searched(&store, Kind::Text, "Repository").unwrap();
    let index = store.get_text_index("Repository", "readme").unwrap();
    let next = NodeId::new(store.next_node_id());
    index.write().insert(next, "a leftover engine in Prague");
    let mut tx = Tx::begin(&store, 90);
    let created = tx
        .create_node(&["Repository"], &[("readme", Value::from("Paris engine"))])
        .unwrap();
    tx.commit().unwrap();
    assert_eq!(created, next);
    assert_as_created(&store, Kind::Text);
}

/// Random writes, rollbacks and collects: after each collect the index is the one built from the
/// rows, and only a collect walked its lists.
#[test]
fn seeded_writes_keep_the_text_index_that_of_the_rows() {
    for seed in 1..=40 {
        let mut rng = Rng::new(seed);
        let (store, mut nodes) = readmes(2);
        declare(&store, Kind::Text, "Repository");
        searched(&store, Kind::Text, "Repository").unwrap();
        for round in 0..20_u64 {
            let mut tx = Tx::begin(&store, 90 + round);
            let mut created = Vec::new();
            for _ in 0..=rng.below(6) {
                // Few nodes, so that a transaction writes one more than once.
                let id = nodes[rng.below(8)];
                let words = ["Prague", "Paris", "engine", "Berlin", "engine 3"];
                let text = Value::from(format!("{} {}", words[rng.below(5)], words[rng.below(5)]));
                let mark = tx.mark();
                // A write that changes nothing is refused, which is no matter here.
                match rng.below(9) {
                    0..=2 => drop(tx.set_node(id, "readme", text)),
                    3 => drop(tx.set_node(id, "readme", Value::Int64(rng.int(9)))),
                    4 => drop(tx.remove_node_value(id, "readme")),
                    5 => drop(tx.remove_label(id, "Repository")),
                    6 => drop(tx.add_label(id, "Repository")),
                    7 => drop(tx.delete_node(id)),
                    _ => created.push(
                        tx.create_node(&["Repository"], &[("readme", text)])
                            .unwrap(),
                    ),
                }
                if rng.below(5) == 0 {
                    tx.roll_back_to(mark).unwrap();
                }
            }
            if rng.below(3) == 0 {
                tx.roll_back().unwrap();
            } else {
                tx.commit().unwrap();
                nodes.splice(..0, created);
            }
            assert!(walks(&store) as u64 <= round, "seed {seed}, round {round}");
            collect(&store, store.current_epoch());
            let index = store.get_text_index("Repository", "readme").unwrap();
            let held = index.read().snapshot();
            let built = text_index_of_now(&store).snapshot();
            assert_eq!(held, built, "seed {seed}, round {round}");
            assert_eq!(store.account_mismatches(), Vec::new());
        }
    }
}

/// A text set on a node whose row group is in the file: the parts load, the write runs again, and
/// the document is found by its old text still.
#[cfg(feature = "testing-residency")]
#[test]
fn a_text_set_on_a_node_in_the_file_finds_its_document() {
    let (store, nodes) = readmes(1);
    declare(&store, Kind::Text, "Repository");
    searched(&store, Kind::Text, "Repository").unwrap();
    let store = on_file(store);
    let mut tx = Tx::begin(&*store, 90);
    tx.set_node(nodes[1], "readme", Value::from("Prague engine"))
        .unwrap();
    tx.remove_node_value(nodes[2], "readme").unwrap();
    tx.remove_label(nodes[3], "Repository").unwrap();
    tx.commit().unwrap();
    assert_eq!(walks(&store), 0);
    assert_as_created(&store, Kind::Text);
}
