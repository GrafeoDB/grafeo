//! Rows that wait: a collect past the limit leaves a deleted row's data,
//! a reclamation takes it out, and no reader sees the difference.

use std::collections::BTreeMap;

use grafeo_common::change::{DataOp, Table};
use grafeo_common::storage::section::{ChunkMeta, ChunkPlace};
use grafeo_common::types::{EdgeId, NodeId, ReadView, Value};

use crate::graph::apply::{ApplyError, GraphBackend, Writer};
use crate::graph::conformance::{
    Rng, Tx, apply_all, committed, labels, next_epoch, people, properties,
};
use crate::graph::rowgroup::bitset::take_reads;
use crate::graph::rowgroup::residency::{ChunkRef, ChunkRefs, Installed};
use crate::graph::rowgroup::{
    EdgeEnds, ROWS_PER_GROUP, ReclaimBudget, ReclaimCause, ReclaimCounts, Reclaimable, Reclaimed,
    RowGroupStore, VECTOR_ROWS, locate,
};
use crate::graph::traits::GraphStore;

/// Writes `op` at once at the next epoch.
fn immediately(store: &RowGroupStore, op: &DataOp) -> Result<(), ApplyError> {
    store
        .apply(
            op,
            Writer::Immediate {
                epoch: next_epoch(store),
                before_images: false,
            },
        )
        .map(|_| ())
}

/// A store that keeps every deleted row waiting until a reclamation.
fn keeping() -> RowGroupStore {
    let store = RowGroupStore::new();
    store.set_reclaim_limit(usize::MAX);
    store
}

/// What the index on `name` holds for `name`, in any version.
fn named(store: &RowGroupStore, name: &str) -> Vec<NodeId> {
    store
        .property_index_entries("name", &Value::from(name))
        .unwrap()
        .expect("an index on name")
}

/// Deletes Mia with the edge that enters her, and collects.
fn delete_mia(store: &RowGroupStore) -> crate::graph::conformance::People {
    let people = people(store).unwrap();
    let mut tx = Tx::begin(store, 10);
    tx.delete_edge(people.gus_mia).unwrap();
    tx.delete_node(people.mia).unwrap();
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
    people
}

/// A store no database holds has limit 0: a collect takes a deleted row's
/// data out at once, as it did before rows could wait.
#[test]
fn a_store_without_a_limit_reclaims_at_every_collect() {
    let store = RowGroupStore::new();
    store.create_property_index("name").unwrap();
    delete_mia(&store);
    assert_eq!(store.reclaimable(), Reclaimable::default());
    assert_eq!(store.waiting_rows(), (0, 0));
    assert_eq!(named(&store, "Mia"), []);
    assert_eq!(store.reclaim_counts().bound, 1, "the collect's own");
}

/// Under the limit, a collect leaves the deleted rows waiting: no reader
/// sees them, their index entries stay until a reclamation takes them
/// out with the rest of their data.
#[test]
fn under_the_limit_deleted_rows_wait_unseen_until_a_reclamation() {
    let store = keeping();
    store.create_property_index("name").unwrap();
    let before = RowGroupStore::new();
    before.create_property_index("name").unwrap();
    delete_mia(&store);
    delete_mia(&before);

    let waiting = store.reclaimable();
    assert_eq!(waiting.rows, 2, "Mia and her edge: {waiting:?}");
    assert!(waiting.bytes > 0, "{waiting:?}");
    assert_eq!(store.waiting_rows(), (1, 1));
    assert_eq!(committed(&store), committed(&before), "no reader sees them");
    let now = ReadView::committed(store.current_epoch());
    assert_eq!(
        store
            .find_nodes_by_property("name", &Value::from("Mia"), now)
            .unwrap(),
        []
    );
    // A lookup leaves a row out that no version holds; the index still has
    // her value.
    assert_eq!(named(&store, "Mia"), []);
    assert_eq!(
        store.property_index_len("name"),
        before.property_index_len("name").map(|values| values + 1),
        "her entry waits"
    );
    assert_eq!(store.reclaim_counts().bound, 0);

    let reclaimed = store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(reclaimed.rows, 2, "{reclaimed:?}");
    assert!(reclaimed.bytes > 0, "the account fell: {reclaimed:?}");
    assert_eq!(store.reclaimable(), Reclaimable::default());
    assert_eq!(store.waiting_rows(), (0, 0));
    assert_eq!(
        store.property_index_len("name"),
        before.property_index_len("name")
    );
    assert_eq!(
        store.state(),
        before.state(),
        "as a collect at once leaves it"
    );
    assert_eq!(store.memory(), before.memory());
    assert_eq!(store.reclaim_counts().explicit, 1);
    assert_eq!(
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit),
        Reclaimed::default(),
        "nothing waits"
    );
}

/// A row group whose every row a collect took out stays while its rows
/// wait, and goes with the reclamation of the last.
#[test]
fn a_row_group_stays_while_its_rows_wait() {
    let store = keeping();
    let empty = RowGroupStore::new();
    let people = people(&store).unwrap();
    people_of(&empty);
    let mut tx = Tx::begin(&store, 10);
    tx.delete_edge(people.alix_gus).unwrap();
    tx.delete_edge(people.gus_mia).unwrap();
    for node in [people.alix, people.gus, people.mia] {
        tx.delete_node(node).unwrap();
    }
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
    assert_eq!(store.waiting_rows(), (3, 2));
    assert!(store.memory().total_bytes() > 0, "the groups stay");
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(store.waiting_rows(), (0, 0));
    assert_eq!(store.state(), empty.state(), "both groups are gone");
}

/// Writes the people into `store` and deletes them all at once, collected:
/// the oracle of a store whose groups a collect dropped.
fn people_of(store: &RowGroupStore) {
    let people = people(store).unwrap();
    let mut tx = Tx::begin(store, 10);
    tx.delete_edge(people.alix_gus).unwrap();
    tx.delete_edge(people.gus_mia).unwrap();
    for node in [people.alix, people.gus, people.mia] {
        tx.delete_node(node).unwrap();
    }
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
}

/// 10,000 deleted nodes wait; a reclamation asked for a byte takes one
/// slice of 4,096 rows, and one of all takes the rest.
#[test]
fn a_reclamation_for_some_bytes_stops_after_the_slice_that_frees_them() {
    let store = keeping();
    let ids = store.reserve_node_ids(10_000).unwrap();
    for id in ids.clone() {
        immediately(
            &store,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Person"]),
                properties: properties(&[("age", Value::Int64(i64::try_from(id % 90).unwrap()))]),
            },
        )
        .unwrap();
    }
    for id in ids {
        immediately(
            &store,
            &DataOp::DeleteNode {
                id: NodeId::new(id),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
    assert_eq!(store.reclaimable().rows, 10_000);
    let held = store.reclaimable().bytes;

    let first = store.reclaim(ReclaimBudget::Bytes(1), ReclaimCause::Pressure);
    assert_eq!(first.rows, 4_096, "{first:?}");
    assert!(first.bytes > 0, "{first:?}");
    assert_eq!(store.reclaimable().rows, 10_000 - 4_096);
    assert!(store.reclaimable().bytes < held);
    assert_eq!(store.reclaim_counts().pressure, 1);

    let rest = store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(rest.rows, 10_000 - 4_096, "{rest:?}");
    assert_eq!(store.reclaimable(), Reclaimable::default());
    assert_eq!(store.waiting_rows(), (0, 0));
}

/// Deleted rows count for their share of what their table holds, whatever
/// share of it goes at once: by the average over the rows that stay, the last
/// rows would count for the whole table each, and a delete of nearly every
/// row would pass any limit. The list's collect and the one of every vector.
#[test]
fn deleted_nodes_count_for_their_share_of_the_table() {
    const ROWS: usize = 5_000;
    for every in [false, true] {
        for gone in [1, ROWS / 2, ROWS - 1, ROWS] {
            let store = keeping();
            let nodes = nodes_of(&store, ROWS);
            let held = super::row_estimates(&lines(&store), [ROWS, 1])[0];
            assert!(held > 0);
            let mut tx = Tx::begin(&store, 10);
            for node in &nodes[..gone] {
                tx.delete_node(*node).unwrap();
            }
            let deleted = tx.commit().unwrap();
            if every {
                store.collect_all(deleted);
            } else {
                store.collect(deleted);
            }
            let waiting = store.reclaimable();
            assert_eq!(waiting.rows, gone, "every vector: {every}");
            assert_eq!(
                waiting.bytes,
                gone * held,
                "{gone} rows, every vector: {every}"
            );
        }
    }
}

/// The same for edges, as many as may wait with no merge due.
#[test]
fn deleted_edges_count_for_their_share_of_the_table() {
    const EDGES: usize = 10_000;
    for gone in [1, EDGES / 8, EDGES / 4] {
        let store = keeping();
        let nodes = nodes_of(&store, 100);
        let ids = store.reserve_edge_ids(EDGES as u64).unwrap();
        let creates: Vec<DataOp> = ids
            .clone()
            .zip(nodes.iter().cycle().zip(nodes.iter().cycle().skip(1)))
            .map(|(id, (src, dst))| DataOp::CreateEdge {
                id: EdgeId::new(id),
                src: *src,
                dst: *dst,
                edge_type: "KNOWS".into(),
                properties: properties(&[("since", Value::Int64(2_014))]),
            })
            .collect();
        let epoch = next_epoch(&store);
        apply_all(&store, &creates, Writer::Replay { epoch }).unwrap();
        store.collect(store.current_epoch());
        let held = super::row_estimates(&lines(&store), [1, EDGES])[1];
        assert!(held > 0);
        let dead: Vec<EdgeId> = ids.map(EdgeId::new).take(gone).collect();
        delete_edges(&store, &dead, 10);
        let waiting = store.reclaimable();
        assert_eq!((waiting.rows, waiting.bytes), (gone, gone * held));
    }
}

/// Rows deleted in several commits, each collected, add up to no more than
/// the table held, down to its last row.
#[test]
fn deletes_one_collect_after_the_other_count_for_no_more_than_the_table() {
    const ROWS: usize = 5_000;
    let store = keeping();
    let nodes = nodes_of(&store, ROWS);
    let held = super::row_estimates(&lines(&store), [1, 1])[0];
    let mut deleted = 0;
    for (id, step) in [1, 1_500, 2_000, 1_400, 98, 1].into_iter().enumerate() {
        let mut tx = Tx::begin(&store, 10 + id as u64);
        for node in &nodes[deleted..deleted + step] {
            tx.delete_node(*node).unwrap();
        }
        deleted += step;
        store.collect(tx.commit().unwrap());
        let waiting = store.reclaimable();
        assert_eq!(waiting.rows, deleted);
        // Each collect rounds its average down, and the marks of the dead
        // rows add a little to the table meanwhile.
        let share = held * deleted / ROWS;
        assert!(
            waiting.bytes <= share + share / 20 && waiting.bytes + 6 * ROWS >= share,
            "{deleted} rows: {} of {held}",
            waiting.bytes
        );
    }
    assert_eq!(deleted, ROWS);
}

/// `rows` nodes in one committed write, collected.
fn nodes_of(store: &RowGroupStore, rows: usize) -> Vec<NodeId> {
    let ids = store.reserve_node_ids(rows as u64).unwrap();
    let creates: Vec<DataOp> = ids
        .clone()
        .map(|id| DataOp::CreateNode {
            id: NodeId::new(id),
            labels: labels(&["Employee"]),
            properties: properties(&[("company", Value::from("Hooli"))]),
        })
        .collect();
    let epoch = next_epoch(store);
    apply_all(store, &creates, Writer::Replay { epoch }).unwrap();
    store.collect(store.current_epoch());
    ids.map(NodeId::new).collect()
}

/// The store's counted bytes, line by line.
fn lines(store: &RowGroupStore) -> crate::graph::rowgroup::account::Lines {
    store.inner.read().account.counted_lines()
}

/// Past the limit, the collect reclaims at once: nothing waits after it.
#[test]
fn past_the_limit_the_collect_reclaims_at_once() {
    let store = RowGroupStore::new();
    store.set_reclaim_limit(1);
    store.create_property_index("name").unwrap();
    delete_mia(&store);
    assert_eq!(store.reclaimable(), Reclaimable::default());
    assert_eq!(store.waiting_rows(), (0, 0));
    assert_eq!(named(&store, "Mia"), []);
    assert_eq!(store.reclaim_counts().bound, 1);
}

/// A named graph's waiting rows are on its root's ledger, under the root's
/// limit, and a reclamation of the root takes them out; a dropped graph
/// leaves the ledger.
#[test]
fn named_graphs_share_the_roots_ledger() {
    let root = keeping();
    let graph = root.graph_or_create("staff").unwrap();
    delete_mia(&graph);
    assert_eq!(root.reclaimable().rows, 2, "on the root's ledger");
    assert_eq!(graph.reclaimable(), root.reclaimable(), "one ledger");
    let reclaimed = root.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(reclaimed.rows, 2, "{reclaimed:?}");
    assert_eq!(graph.waiting_rows(), (0, 0));
    assert_eq!(root.reclaimable(), Reclaimable::default());

    let other = root.graph_or_create("visitors").unwrap();
    delete_mia(&other);
    assert_eq!(root.reclaimable().rows, 2);
    assert!(root.drop_graph("visitors"));
    assert_eq!(
        root.reclaimable(),
        Reclaimable::default(),
        "left with the drop"
    );
    assert_eq!(
        root.reclaim(ReclaimBudget::All, ReclaimCause::Explicit),
        Reclaimed::default()
    );
}

/// A row a collect took out that still waits is taken: a create of it is
/// refused, as one of a row that exists.
#[test]
fn a_create_of_a_waiting_row_is_refused() {
    let store = keeping();
    let people = delete_mia(&store);
    let refused = immediately(
        &store,
        &DataOp::CreateNode {
            id: people.mia,
            labels: labels(&["Person"]),
            properties: properties(&[]),
        },
    );
    assert!(matches!(refused, Err(ApplyError::Exists(_))), "{refused:?}");
    let refused = immediately(
        &store,
        &DataOp::CreateEdge {
            id: people.gus_mia,
            src: people.alix,
            dst: people.gus,
            edge_type: "KNOWS".into(),
            properties: properties(&[]),
        },
    );
    assert!(matches!(refused, Err(ApplyError::Exists(_))), "{refused:?}");
    assert_eq!(store.waiting_rows(), (1, 1), "the refusals changed nothing");
}

/// A reclamation never thaws a cold column: a deleted row's value only a
/// cold chunk holds stays, its row parked, and its index entry, read from
/// the chunk alone, goes. A write that thaws the column lets the next
/// reclamation take the value out.
#[test]
fn a_reclamation_parks_a_value_only_a_cold_chunk_holds() {
    let store = keeping();
    store.create_property_index("age").unwrap();
    let ids = store.reserve_node_ids(2_000).unwrap();
    for id in ids.clone() {
        immediately(
            &store,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Person"]),
                properties: properties(&[("age", Value::Int64(i64::try_from(id % 90).unwrap()))]),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
    store.compress().unwrap();
    let cold = store.memory();
    let gone = NodeId::new(ids.start + 7);
    immediately(&store, &DataOp::DeleteNode { id: gone }).unwrap();
    store.collect(store.current_epoch());
    let seen = committed(&store);

    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(store.parked_rows(), 1, "its age stays in the chunk");
    assert_eq!(store.rows_held(), (2_000, 0), "its data waits: still held");
    assert_eq!(
        store.memory().node_columns_bytes,
        cold.node_columns_bytes,
        "no thaw"
    );
    assert_eq!(committed(&store), seen);
    let age = Value::Int64(i64::try_from((ids.start + 7) % 90).unwrap());
    assert!(
        !store
            .property_index_entries("age", &age)
            .unwrap()
            .unwrap()
            .contains(&gone),
        "its entry went"
    );
    assert_eq!(
        store.reclaimable().rows,
        0,
        "a parked row is off the ledger"
    );

    // A write thaws the column; the parked value goes with the next
    // reclamation.
    immediately(
        &store,
        &DataOp::SetNodeProperty {
            id: NodeId::new(ids.start),
            key: "age".into(),
            value: Value::Int64(91),
        },
    )
    .unwrap();
    store.collect(store.current_epoch());
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(store.parked_rows(), 0);
    assert_eq!(store.waiting_rows(), (0, 0));
    assert_eq!(store.rows_held(), (1_999, 0), "only the live rows");
}

/// A group whose only waiting row is parked, met after a slice took its
/// whole budget of dead rows, still has that row cleared once its column is
/// hot: the reclamation does not end with it parked.
#[test]
fn a_parked_row_past_a_full_slice_goes_with_the_same_reclamation() {
    let store = keeping();
    let ids = store.reserve_node_ids(2_000).unwrap();
    for id in ids.clone() {
        immediately(
            &store,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Person"]),
                properties: properties(&[("age", Value::Int64(i64::try_from(id % 90).unwrap()))]),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
    store.compress().unwrap();
    immediately(
        &store,
        &DataOp::DeleteNode {
            id: NodeId::new(ids.start + 7),
        },
    )
    .unwrap();
    store.collect(store.current_epoch());
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(store.parked_rows(), 1, "its age stays in the chunk");
    // A write thaws the column, and a slice's worth of dead edges comes
    // first in the next reclamation.
    immediately(
        &store,
        &DataOp::SetNodeProperty {
            id: NodeId::new(ids.start),
            key: "age".into(),
            value: Value::Int64(91),
        },
    )
    .unwrap();
    // One more edge stays, so its group is not dropped whole.
    let edges = store.reserve_edge_ids(4_097).unwrap();
    for id in edges.clone() {
        immediately(
            &store,
            &DataOp::CreateEdge {
                id: EdgeId::new(id),
                src: NodeId::new(ids.start + 200 + id % 100),
                dst: NodeId::new(ids.start + 300 + id % 100),
                edge_type: "KNOWS".into(),
                properties: properties(&[]),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
    let mut tx = Tx::begin(&store, 10);
    for id in edges.skip(1) {
        tx.delete_edge(EdgeId::new(id)).unwrap();
    }
    let deleted = tx.commit().unwrap();
    // Past the limit, the collect reclaims every row inline.
    store.set_reclaim_limit(1);
    store.collect(deleted);
    assert_eq!(store.reclaim_counts().bound, 1);
    assert_eq!(store.waiting_rows(), (0, 0));
    assert_eq!(store.parked_rows(), 0, "the thawed value went too");
}

/// At limit 0, as a database has before its limit is a setting, a delete
/// after a compress decodes no column: the collect reclaims at once and
/// parks the row. A write decodes the column, and the next `gc_versions`
/// takes the value out.
#[test]
fn at_limit_zero_a_delete_after_a_compress_decodes_no_column() {
    parks_until_a_write_decodes(Value::Int64, Value::Int64(91));
}

/// As [`at_limit_zero_a_delete_after_a_compress_decodes_no_column`], for a
/// text column.
#[test]
fn a_parked_text_value_leaves_after_a_write() {
    parks_until_a_write_decodes(
        |n| Value::from(format!("Amsterdam {n}")),
        Value::from("Utrecht"),
    );
}

/// As [`at_limit_zero_a_delete_after_a_compress_decodes_no_column`], for a
/// column of lists.
#[test]
fn a_parked_list_value_leaves_after_a_write() {
    parks_until_a_write_decodes(
        |n| Value::List(vec![Value::Int64(n), Value::from("Gus")].into()),
        Value::List(vec![Value::Int64(91)].into()),
    );
}

/// As [`at_limit_zero_a_delete_after_a_compress_decodes_no_column`], for a
/// column of values of several kinds.
#[test]
fn a_parked_mixed_value_leaves_after_a_write() {
    parks_until_a_write_decodes(
        |n| {
            if n % 2 == 0 {
                Value::Int64(n)
            } else {
                Value::from(format!("Berlin {n}"))
            }
        },
        Value::Float64(9.1),
    );
}

/// Parks the row of a deleted node whose `value` only a compressed column
/// holds; a read of every value leaves it parked and decodes nothing, and
/// a write of `written` decodes the column, so the next `gc_versions`
/// takes the value out.
fn parks_until_a_write_decodes(value: fn(i64) -> Value, written: Value) {
    let store = RowGroupStore::new();
    let ids = store.reserve_node_ids(2_000).unwrap();
    for id in ids.clone() {
        immediately(
            &store,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Person"]),
                properties: properties(&[("age", value(i64::try_from(id % 90).unwrap()))]),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
    store.compress().unwrap();
    let cold = store.memory();
    immediately(
        &store,
        &DataOp::DeleteNode {
            id: NodeId::new(ids.start + 7),
        },
    )
    .unwrap();
    store.collect(store.current_epoch());
    assert_eq!(store.reclaim_counts().bound, 1, "the collect reclaimed");
    assert_eq!(store.parked_rows(), 1, "its value stays in the chunk");
    assert_eq!(
        store.memory().node_columns_bytes,
        cold.node_columns_bytes,
        "no column decoded"
    );

    let seen = committed(&store);
    store.gc_versions(store.current_epoch());
    assert_eq!(store.parked_rows(), 1, "a read leaves it parked");
    assert_eq!(
        store.memory().node_columns_bytes,
        cold.node_columns_bytes,
        "a read decodes no column"
    );
    assert_eq!(committed(&store), seen);

    immediately(
        &store,
        &DataOp::SetNodeProperty {
            id: NodeId::new(ids.start),
            key: "age".into(),
            value: written,
        },
    )
    .unwrap();
    store.gc_versions(store.current_epoch());
    assert_eq!(store.parked_rows(), 0, "the write decoded the column");
    assert_eq!(store.waiting_rows(), (0, 0), "gc took the parked value out");
}

/// The text index drops a deleted node's text at the collect, waiting or
/// not, so a search scores alike whenever reclamation runs.
#[cfg(feature = "text-index")]
#[test]
fn a_waiting_nodes_text_leaves_at_the_collect() {
    use std::sync::Arc;

    use parking_lot::RwLock;

    use crate::index::text::{BM25Config, InvertedIndex};

    let store = keeping();
    let index = Arc::new(RwLock::new(InvertedIndex::new(BM25Config::default())));
    store
        .add_text_index("Person", "bio", Arc::clone(&index))
        .unwrap();
    let people = people(&store).unwrap();
    let mut tx = Tx::begin(&store, 10);
    tx.set_node(people.mia, "bio", Value::from("columns"))
        .unwrap();
    tx.set_node(people.gus, "bio", Value::from("graphs"))
        .unwrap();
    tx.commit().unwrap();
    let mut tx = Tx::begin(&store, 11);
    tx.delete_edge(people.gus_mia).unwrap();
    tx.delete_node(people.mia).unwrap();
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
    assert_eq!(store.waiting_rows(), (1, 1));
    assert_eq!(index.read().len(), 1, "Mia's text went at the collect");
}

/// A waiting node keeps its vector in an HNSW index until its reclamation;
/// no search at a view after the delete finds it.
#[cfg(feature = "vector-index")]
#[test]
fn a_waiting_nodes_vector_leaves_at_its_reclamation() {
    use std::sync::Arc;

    use crate::index::vector::{DistanceMetric, HnswConfig, HnswIndex, VectorIndexKind};

    let store = keeping();
    let index = Arc::new(VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
        2,
        DistanceMetric::Euclidean,
    ))));
    store
        .add_vector_index("Person", "embedding", Arc::clone(&index))
        .unwrap();
    let people = people(&store).unwrap();
    let mut tx = Tx::begin(&store, 10);
    for (node, vector) in [(people.alix, [1.0, 0.0]), (people.gus, [0.0, 1.0])] {
        tx.set_node(node, "embedding", Value::Vector(vector.to_vec().into()))
            .unwrap();
    }
    tx.commit().unwrap();
    let mut tx = Tx::begin(&store, 11);
    tx.delete_edge(people.alix_gus).unwrap();
    tx.delete_node(people.alix).unwrap();
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
    assert!(index.contains(people.alix), "it waits");
    let nearest = store
        .vector_search(
            Some("Person"),
            "embedding",
            &[1.0, 0.0],
            1,
            DistanceMetric::Euclidean,
            ReadView::committed(deleted),
        )
        .unwrap();
    assert_eq!(
        nearest.into_iter().map(|(id, _)| id).collect::<Vec<_>>(),
        [people.gus]
    );
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert!(!index.contains(people.alix), "reclaimed");
    assert_eq!(index.len(), 1);
}

/// A waiting edge stays in its ends' adjacency until its reclamation, and
/// no reader walks it.
#[test]
fn a_waiting_edge_is_walked_by_no_reader() {
    let store = keeping();
    let people = delete_mia(&store);
    let now = ReadView::committed(store.current_epoch());
    let out: Vec<EdgeId> = store
        .edges(people.gus, crate::graph::Direction::Outgoing, &[], now)
        .unwrap()
        .into_iter()
        .map(|(_, edge)| edge)
        .collect();
    assert!(!out.contains(&people.gus_mia), "{out:?}");
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    let fresh = RowGroupStore::new();
    delete_mia(&fresh);
    assert_eq!(store.state(), fresh.state(), "its adjacency entries went");
}

/// Persons in two row groups: ids below 1,000 in the first and 1,000 from
/// the second's start, a City at 1,000, and the first group's Persons that
/// `deleted` picks deleted and collected.
fn persons_in_two_groups(store: &RowGroupStore, deleted: impl Fn(u64) -> bool) {
    let ids = store
        .reserve_node_ids(super::super::ROWS_PER_GROUP + 1_000)
        .unwrap();
    let second = ids.start + super::super::ROWS_PER_GROUP;
    let persons: Vec<u64> = (ids.start..ids.start + 1_000)
        .chain(second..second + 1_000)
        .collect();
    for &id in &persons {
        immediately(
            store,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Person"]),
                properties: properties(&[]),
            },
        )
        .unwrap();
    }
    immediately(
        store,
        &DataOp::CreateNode {
            id: NodeId::new(ids.start + 1_000),
            labels: labels(&["City"]),
            properties: properties(&[]),
        },
    )
    .unwrap();
    for &id in persons.iter().filter(|&&id| id < second && deleted(id)) {
        immediately(
            store,
            &DataOp::DeleteNode {
                id: NodeId::new(id),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
}

/// The sample of `label`'s nodes of `size` at the newest view.
fn sample(store: &RowGroupStore, label: &str, size: usize) -> (Vec<NodeId>, bool) {
    let inner = store.inner.read();
    let label = inner.label_id(label).expect("the label");
    let view = ReadView::committed(store.current_epoch());
    inner
        .sampled_nodes_with_label(label, size, super::super::Read::view(view))
        .unwrap()
}

/// A degree sample leaves waiting rows out of the shares and the picks: it
/// equals the sample after their reclamation, and that of a store that
/// reclaimed at once.
#[test]
fn a_sample_before_and_after_a_reclamation_is_the_same() {
    let store = keeping();
    let at_once = RowGroupStore::new();
    persons_in_two_groups(&store, |id| id % 3 == 0);
    persons_in_two_groups(&at_once, |id| id % 3 == 0);
    assert!(store.reclaimable().rows > 300, "{:?}", store.reclaimable());

    let expected = sample(&at_once, "Person", 100);
    assert!(!expected.1, "a sample, not the whole label");
    assert_eq!(sample(&store, "Person", 100), expected, "before");
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(sample(&store, "Person", 100), expected, "after");
}

/// A row group whose rows of a label all wait gives that label no share:
/// every pick comes from the other group, as after the reclamation. A label
/// whose rows all wait is read whole, and is empty.
#[test]
fn a_label_whose_rows_all_wait_gets_no_share() {
    let store = keeping();
    let at_once = RowGroupStore::new();
    persons_in_two_groups(&store, |_| true);
    persons_in_two_groups(&at_once, |_| true);

    let (picked, whole) = sample(&store, "Person", 100);
    assert!(!whole);
    assert!(
        picked
            .iter()
            .all(|id| id.as_u64() >= super::super::ROWS_PER_GROUP),
        "{picked:?}"
    );
    assert_eq!((picked, whole), sample(&at_once, "Person", 100));

    let only = keeping();
    let ids = only.reserve_node_ids(10).unwrap();
    for id in ids.clone() {
        immediately(
            &only,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["City"]),
                properties: properties(&[]),
            },
        )
        .unwrap();
        immediately(
            &only,
            &DataOp::DeleteNode {
                id: NodeId::new(id),
            },
        )
        .unwrap();
    }
    only.collect(only.current_epoch());
    assert_eq!(only.reclaimable().rows, 10);
    assert_eq!(sample(&only, "City", 5), (Vec::new(), true));
}

/// A hub with `EDGES` edges, out of it or into it, to nodes of their own,
/// committed at once; returns the edges.
fn hub(store: &RowGroupStore, into_hub: bool) -> Vec<EdgeId> {
    const EDGES: usize = 3_000;
    let mut tx = Tx::begin(store, 2);
    let hub = tx
        .create_node(&["Person"], &[("name", Value::from("Gus"))])
        .unwrap();
    let edges = (0..EDGES)
        .map(|_| {
            let other = tx.create_node(&["Person"], &[]).unwrap();
            let (src, dst) = if into_hub { (other, hub) } else { (hub, other) };
            tx.create_edge(src, dst, "KNOWS", &[]).unwrap()
        })
        .collect();
    tx.commit().unwrap();
    edges
}

/// Deletes `edges` in one transaction `id` and collects.
fn delete_edges(store: &RowGroupStore, edges: &[EdgeId], id: u64) {
    let mut tx = Tx::begin(store, id);
    for edge in edges {
        tx.delete_edge(*edge).unwrap();
    }
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
}

/// Waiting dead edges hold back the merge of their ends' adjacency, which
/// frees far more than their own entries: a collect whose dead edges would
/// let a merge run reclaims at once, whatever the limit, so the merge runs
/// when it runs at limit 0 and the store holds what it holds there. After
/// the merge, dead edges wait again under the limit. Both directions of the
/// hub's adjacency.
#[test]
fn dead_edges_that_would_let_a_merge_run_are_reclaimed_at_the_collect() {
    for into_hub in [false, true] {
        let store = keeping();
        let eager = RowGroupStore::new();
        let edges = hub(&store, into_hub);
        assert_eq!(hub(&eager, into_hub), edges);

        // 100 dead edges let no merge run: they wait.
        delete_edges(&store, &edges[..100], 10);
        delete_edges(&eager, &edges[..100], 10);
        assert_eq!(store.reclaimable().rows, 100, "into the hub: {into_hub}");
        assert_eq!(store.reclaim_counts().bound, 0, "into the hub: {into_hub}");

        // 1,600 dead edges are more than half the hub's 3,000 entries.
        delete_edges(&store, &edges[100..1_600], 11);
        delete_edges(&eager, &edges[100..1_600], 11);
        assert_eq!(
            store.reclaimable(),
            Reclaimable::default(),
            "into the hub: {into_hub}"
        );
        assert_eq!(store.reclaim_counts().bound, 1, "into the hub: {into_hub}");
        assert_eq!(store.state(), eager.state(), "into the hub: {into_hub}");
        assert_eq!(store.memory(), eager.memory(), "into the hub: {into_hub}");

        // The merge ran: 10 more dead edges let none run, and wait.
        delete_edges(&store, &edges[1_600..1_610], 12);
        assert_eq!(store.reclaimable().rows, 10, "into the hub: {into_hub}");
        assert_eq!(store.reclaim_counts().bound, 1, "into the hub: {into_hub}");
    }
}

/// One collect of rows deleted in a row group where others wait.
#[derive(Debug, Clone, Copy)]
struct Collect {
    /// The table the rows are deleted in.
    table: Table,
    /// The vectors of rows the group holds.
    vectors: usize,
    /// The rows an earlier collect left waiting, from the first vector on.
    waiting: usize,
    /// The rows it takes out, all of one vector.
    taken: usize,
    /// Their vector: the group's first, where rows wait, or its last, where
    /// none does.
    first: bool,
}

impl Collect {
    /// What the collect reads of the store's sets of rows, in words and rows.
    fn reads(self) -> usize {
        let rows = (self.vectors * VECTOR_ROWS) as u64;
        // The edges lie between nodes of one vector, so few of any node's
        // edges wait and no adjacency merge falls due.
        let (nodes, edges) = match self.table {
            Table::Nodes => (rows, 0),
            Table::Edges => (VECTOR_ROWS as u64, rows),
        };
        let store = keeping();
        store.reserve_node_ids(nodes).unwrap();
        store.reserve_edge_ids(edges).unwrap();
        let mut creates: Vec<DataOp> = (0..nodes)
            .map(|id| DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Employee"]),
                properties: properties(&[("company", Value::from("Hooli"))]),
            })
            .collect();
        creates.extend((0..edges).map(|id| DataOp::CreateEdge {
            id: EdgeId::new(id),
            src: NodeId::new(id % nodes),
            dst: NodeId::new((id + 1) % nodes),
            edge_type: "KNOWS".into(),
            properties: properties(&[("since", Value::Int64(2_014))]),
        }));
        let epoch = next_epoch(&store);
        apply_all(&store, &creates, Writer::Replay { epoch }).unwrap();
        store.collect(store.current_epoch());

        // Two rows in four stay in every vector: none is left without rows.
        let last = (self.vectors - 1) * VECTOR_ROWS;
        let start = if self.first { 0 } else { last };
        self.delete(&store, 10, (0..self.waiting).map(|row| 4 * row + 1));
        store.collect(store.current_epoch());
        self.delete(&store, 11, (0..self.taken).map(|row| start + 4 * row + 2));
        take_reads();
        assert_eq!(store.collect(store.current_epoch()), self.taken, "{self:?}");
        let reads = take_reads();

        let left = self.waiting + self.taken;
        let left = match self.table {
            Table::Nodes => (left, 0),
            Table::Edges => (0, left),
        };
        assert_eq!(store.waiting_rows(), left, "{self:?}: every row waits");
        assert_eq!(store.reclaim_counts(), ReclaimCounts::default(), "{self:?}");
        reads
    }

    /// Deletes `rows` of its table in one transaction `id`.
    fn delete(self, store: &RowGroupStore, id: u64, rows: impl Iterator<Item = usize>) {
        let mut tx = Tx::begin(store, id);
        for row in rows {
            match self.table {
                Table::Nodes => tx.delete_node(NodeId::new(row as u64)),
                Table::Edges => tx.delete_edge(EdgeId::new(row as u64)),
            }
            .unwrap();
        }
        tx.commit().unwrap();
    }
}

/// The work of a collect follows the rows it takes out. Rows that wait for a
/// reclamation add nothing to it, however many they are and wherever the new
/// ones lie, and neither do the rows that stay: the collects of a long run of
/// deletes cost alike from the first to the last.
#[test]
fn a_collect_costs_what_it_takes_out_however_many_rows_wait() {
    /// Asking the vector it visits a few times whether a row is left.
    const ROOM: usize = 4 * VECTOR_ROWS / 64;
    let mut over = Vec::new();
    for table in [Table::Nodes, Table::Edges] {
        for first in [true, false] {
            let few = Collect {
                table,
                vectors: 8,
                waiting: 1,
                taken: 8,
                first,
            };
            let base = few.reads();
            let mut check = |case: Collect, most: usize| {
                let reads = case.reads();
                if reads > most {
                    over.push(format!("{case:?} reads {reads}, at most {most} expected"));
                }
            };
            for waiting in [512, 1_024, 3_584] {
                check(Collect { waiting, ..few }, base + ROOM);
            }
            check(Collect { vectors: 16, ..few }, base + ROOM);
            for taken in [64, 512] {
                check(Collect { taken, ..few }, base + ROOM + 4 * taken);
            }
        }
    }
    assert!(over.is_empty(), "{over:#?}");
}

/// The dead edges each adjacency counts toward its merge, and those of them
/// it counts in its delta, are the ones a walk of the waiting edges and of
/// the lists finds.
fn leaving_is_the_walk(store: &RowGroupStore, what: &str) {
    let inner = store.inner.read();
    let mut walked: BTreeMap<(u64, bool), [usize; 2]> = BTreeMap::new();
    for (edges, group) in &inner.edges {
        for row in group.dead.rows() {
            let edge = edges * ROWS_PER_GROUP + row as u64;
            let (src, dst, _) = group.ends(row).unwrap();
            for (node, _, outgoing) in inner.kept_ends(src, dst) {
                let (index, row) = locate(node);
                let Some(group) = inner.nodes.get(&index) else {
                    continue;
                };
                let [leaving, in_delta] = walked.entry((index, outgoing)).or_default();
                *leaving += 1;
                *in_delta += group
                    .adjacency(outgoing)
                    .unwrap()
                    .delta_of(row)
                    .iter()
                    .filter(|adjacent| adjacent.edge == edge)
                    .count();
            }
        }
    }
    for (index, group) in &inner.nodes {
        for outgoing in [true, false] {
            let counted = [
                group.leaving[usize::from(!outgoing)] as usize,
                group.adjacency(outgoing).unwrap().delta_dead(),
            ];
            let walked = walked.remove(&(*index, outgoing)).unwrap_or_default();
            assert_eq!(
                counted, walked,
                "{what}: group {index}, outgoing {outgoing}"
            );
        }
    }
}

/// The hub's lists after [`hub`]: the first 2,050 edges are sorted, the
/// other 950 wait in the delta. A merge needs more than 1,025 removed ones.
const SORTED: usize = 2_050;

/// [`hub`] with its 950 edges in the delta and its first 100 deleted: 1,050
/// wait, more than a merge needs, and only 100 of them will let one run.
fn hub_with_a_dead_delta(store: &RowGroupStore, into_hub: bool) -> Vec<EdgeId> {
    let edges = hub(store, into_hub);
    delete_edges(store, &edges[SORTED..], 10);
    leaving_is_the_walk(store, "the delta's edges dead");
    delete_edges(store, &edges[..100], 11);
    leaving_is_the_walk(store, "and 100 sorted ones");
    edges
}

/// A dead edge whose entry is in the delta leaves at its reclamation and
/// never waits for a merge, so it lets none run: the rows wait until enough
/// dead edges lie in the sorted lists, and then the merge does run.
#[test]
fn dead_edges_in_the_delta_call_no_merge_due() {
    for into_hub in [false, true] {
        let what = format!("into the hub: {into_hub}");
        let (store, eager) = (keeping(), RowGroupStore::new());
        let edges = hub_with_a_dead_delta(&store, into_hub);
        assert_eq!(hub_with_a_dead_delta(&eager, into_hub), edges);
        assert_eq!(store.reclaim_counts().bound, 0, "{what}");
        assert_eq!(store.reclaimable().rows, 1_050, "{what}");

        // Up to 1,025 dead edges of the sorted lists let no merge run; one
        // more does.
        delete_edges(&store, &edges[100..1_025], 12);
        delete_edges(&eager, &edges[100..1_025], 12);
        assert_eq!(store.reclaim_counts().bound, 0, "{what}");
        delete_edges(&store, &edges[1_025..1_026], 13);
        delete_edges(&eager, &edges[1_025..1_026], 13);
        assert_eq!(store.reclaim_counts().bound, 1, "{what}");
        assert_eq!(store.reclaimable(), Reclaimable::default(), "{what}");
        assert_eq!(store.state(), eager.state(), "{what}");
        assert_eq!(store.memory(), eager.memory(), "{what}");
        leaving_is_the_walk(&store, &what);
    }
}

/// A merge between the collect that counts a dead edge and its reclamation
/// puts its entry into the sorted lists: from then on it counts.
#[test]
fn a_merge_counts_the_dead_edges_of_the_delta_as_sorted() {
    let store = keeping();
    let edges = hub_with_a_dead_delta(&store, false);

    // 76 more edges outgrow the delta, which merges: 3,076 sorted entries,
    // so a merge needs more than 1,538 removed ones, and 1,050 wait.
    let (hub, _) = ends_of(&store, edges[0]);
    let mut tx = Tx::begin(&store, 12);
    for _ in 0..76 {
        let other = tx.create_node(&["Person"], &[]).unwrap();
        tx.create_edge(hub, other, "KNOWS", &[]).unwrap();
    }
    tx.commit().unwrap();
    leaving_is_the_walk(&store, "merged");
    assert_eq!(store.reclaim_counts().bound, 0);

    delete_edges(&store, &edges[100..588], 13);
    assert_eq!(store.reclaim_counts().bound, 0, "1,538 of 3,076");
    delete_edges(&store, &edges[588..589], 14);
    assert_eq!(store.reclaim_counts().bound, 1, "1,539 of 3,076");
    assert_eq!(store.reclaimable(), Reclaimable::default());
    leaving_is_the_walk(&store, "reclaimed");
}

/// A rollback takes its own edges out of the delta, live ones no collect
/// counted: the count of the dead ones stays.
#[test]
fn a_rollback_leaves_the_count_of_the_dead_edges() {
    let store = keeping();
    let edges = hub_with_a_dead_delta(&store, false);
    let (hub, other) = ends_of(&store, edges[0]);
    let mut tx = Tx::begin(&store, 12);
    for _ in 0..50 {
        tx.create_edge(hub, other, "KNOWS", &[]).unwrap();
    }
    tx.roll_back().unwrap();
    leaving_is_the_walk(&store, "rolled back");
    delete_edges(&store, &edges[100..1_025], 13);
    assert_eq!(store.reclaim_counts().bound, 0, "1,025 of 2,050");
}

/// The nodes at `edge`'s two ends.
fn ends_of(store: &RowGroupStore, edge: EdgeId) -> (NodeId, NodeId) {
    let (group, row) = locate(edge.as_u64());
    let inner = store.inner.read();
    let (src, dst, _) = inner.edges[&group].ends(row).unwrap();
    (NodeId::new(src), NodeId::new(dst))
}

/// Where [`put_ends_on_file`] says the part is.
fn ends_on_file() -> ChunkRefs {
    smallvec::smallvec![ChunkRef {
        meta: ChunkMeta::meta(),
        place: ChunkPlace {
            offset: 4096,
            length: 8,
            crc: 1,
        },
    }]
}

/// Takes the ends of `store`'s first row group of edges out of memory, as if
/// they were on file: no public path reaches that state with edges waiting.
fn put_ends_on_file(store: &RowGroupStore) -> EdgeEnds {
    let mut inner = store.inner.write();
    let part = &mut inner.edges.get_mut(&0).unwrap().ends;
    part.set_refs(ends_on_file());
    part.evict().unwrap()
}

/// Puts them back.
fn load_ends(store: &RowGroupStore, ends: EdgeEnds) {
    let mut inner = store.inner.write();
    let part = &mut inner.edges.get_mut(&0).unwrap().ends;
    assert_eq!(part.install(&ends_on_file(), ends), Installed::Done);
}

/// A deleted node may go while its edges wait, when a part of theirs is on
/// file: its lists go with it, and the count of their dead edges too.
#[test]
fn a_node_that_goes_before_its_edges_takes_their_count() {
    let store = keeping();
    let mut tx = Tx::begin(&store, 2);
    let alix = tx.create_node(&["Person"], &[]).unwrap();
    let gus = tx.create_node(&["Person"], &[]).unwrap();
    let edges: Vec<EdgeId> = (0..5)
        .map(|_| tx.create_edge(alix, gus, "KNOWS", &[]).unwrap())
        .collect();
    tx.commit().unwrap();
    let mut tx = Tx::begin(&store, 3);
    for edge in edges {
        tx.delete_edge(edge).unwrap();
    }
    tx.delete_node(alix).unwrap();
    let deleted = tx.commit().unwrap();
    store.collect(deleted);
    assert_eq!(store.waiting_rows(), (1, 5));
    leaving_is_the_walk(&store, "both wait");

    let part = put_ends_on_file(&store);
    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    load_ends(&store, part);
    assert_eq!(store.waiting_rows(), (0, 5), "the node went");
    leaving_is_the_walk(&store, "the edges wait");

    store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(store.waiting_rows(), (0, 0));
    leaving_is_the_walk(&store, "nothing waits");
}

/// The counts against the walk after random creates, deletes of edges and of
/// nodes with their edges, rollbacks, collects and reclamations, with enough
/// edges that lists merge on the way.
#[test]
fn the_dead_edges_counted_toward_a_merge_are_the_walk() {
    let mut merges = 0;
    for seed in 1..=8 {
        let store = keeping();
        let mut rng = Rng::new(seed);
        let mut tx = Tx::begin(&store, 2);
        let mut nodes: Vec<NodeId> = (0..30)
            .map(|_| tx.create_node(&["Person"], &[]).unwrap())
            .collect();
        tx.commit().unwrap();
        let mut edges: Vec<(EdgeId, NodeId, NodeId)> = Vec::new();
        for step in 0..80 {
            let what = format!("seed {seed}, step {step}");
            let kind = rng.below(7);
            if kind == 0 {
                store.reclaim(ReclaimBudget::Bytes(1), ReclaimCause::Explicit);
                leaving_is_the_walk(&store, &what);
                continue;
            }
            let mut tx = Tx::begin(&store, 3 + step);
            let rolled_back = kind == 1;
            let mut added = Vec::new();
            match kind {
                1..=3 => {
                    for _ in 0..rng.below(500) {
                        let (src, dst) = (nodes[rng.below(30)], nodes[rng.below(30)]);
                        let edge = tx.create_edge(src, dst, "KNOWS", &[]).unwrap();
                        added.push((edge, src, dst));
                    }
                }
                4 | 5 => {
                    for _ in 0..rng.below(300).min(edges.len()) {
                        let (edge, ..) = edges.swap_remove(rng.below(edges.len()));
                        tx.delete_edge(edge).unwrap();
                    }
                }
                _ => {
                    let at = rng.below(30);
                    let gone = nodes[at];
                    edges.retain(|&(edge, src, dst)| {
                        let kept = src != gone && dst != gone;
                        if !kept {
                            tx.delete_edge(edge).unwrap();
                        }
                        kept
                    });
                    tx.delete_node(gone).unwrap();
                    nodes[at] = tx.create_node(&["Person"], &[]).unwrap();
                }
            }
            if rolled_back {
                tx.roll_back().unwrap();
            } else {
                tx.commit().unwrap();
                edges.extend(added);
            }
            if rng.below(3) != 0 {
                store.collect(store.current_epoch());
            }
            leaving_is_the_walk(&store, &what);
        }
        merges += store.reclaim_counts().bound;
    }
    assert!(merges > 0, "some seed has a merge fall due");
}

/// The eviction cycle reclaims under pressure only on a thread that holds no
/// store lock (a debug build checks it): a store's lock taken again by its own
/// thread would never be granted. Another store's lock is held here, so a
/// missing check returns instead of waiting forever.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "holds a store lock")]
fn a_reclamation_under_pressure_refuses_a_thread_that_holds_a_store_lock() {
    let held = RowGroupStore::new();
    let store = keeping();
    let _guard = held.inner.read();
    store.reclaim(ReclaimBudget::Bytes(1), ReclaimCause::Pressure);
}

/// A collect that leaves the waiting rows past half the limit, and under
/// it, calls the waker once and reclaims nothing; it calls it again only
/// after a reclamation of every row. Each limit is twice what waits plus a
/// byte, so the next delete takes the rows past half and stays under it.
#[test]
fn past_half_the_limit_a_collect_wakes_the_task_once() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let store = keeping();
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    store.set_reclaim_waker(Some(Arc::new(move || {
        counted.fetch_add(1, Ordering::Relaxed);
    })));
    let called = || calls.load(Ordering::Relaxed);
    // Deletes Mia once more with the limit twice what waits now.
    let past_half = |store: &RowGroupStore| {
        delete_mia(store);
        store.set_reclaim_limit(2 * store.reclaimable().bytes + 1);
        delete_mia(store);
    };

    delete_mia(&store);
    assert_eq!(called(), 0, "no limit: never past half");
    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    past_half(&store);
    assert_eq!(called(), 1, "past half: {:?}", store.reclaimable());
    assert_eq!(store.reclaim_counts().bound, 0, "under the limit");
    assert_eq!(store.reclaimable().rows, 4, "nothing reclaimed");
    store.set_reclaim_limit(2 * store.reclaimable().bytes);
    delete_mia(&store);
    assert_eq!(called(), 1, "woken already: {:?}", store.reclaimable());
    // A partial reclamation (pressure) leaves the gate shut.
    store.reclaim(ReclaimBudget::Bytes(1), ReclaimCause::Pressure);
    delete_mia(&store);
    store.set_reclaim_limit(2 * store.reclaimable().bytes);
    delete_mia(&store);
    assert_eq!(
        called(),
        1,
        "after a partial reclamation: {:?}",
        store.reclaimable()
    );

    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    store.set_reclaim_limit(usize::MAX);
    past_half(&store);
    assert_eq!(called(), 2, "woken again after the reclamation");

    store.set_reclaim_waker(None);
    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    store.set_reclaim_limit(usize::MAX);
    past_half(&store);
    assert_eq!(called(), 2, "no waker");
}

/// Deletes Mia once more with the limit twice what waits now, past half.
fn delete_past_half(store: &RowGroupStore) {
    delete_mia(store);
    store.set_reclaim_limit(2 * store.reclaimable().bytes + 1);
    delete_mia(store);
}

/// A waker that counts its calls, set on `store`, and the count.
fn counting_waker(store: &RowGroupStore) -> impl Fn() -> usize {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    store.set_reclaim_waker(Some(Arc::new(move || {
        counted.fetch_add(1, Ordering::Relaxed);
    })));
    move || calls.load(Ordering::Relaxed)
}

/// A woken reclamation of every row that finds nothing waiting, its rows
/// taken by another reclamation first, opens the gate again: the next pass
/// past half wakes the task.
#[test]
fn a_full_reclamation_that_finds_nothing_opens_the_wake_gate() {
    let store = keeping();
    let called = counting_waker(&store);
    delete_past_half(&store);
    assert_eq!(called(), 1, "past half: {:?}", store.reclaimable());
    // Pressure takes every row, as a partial budget: the gate stays shut.
    store.reclaim(ReclaimBudget::Bytes(usize::MAX), ReclaimCause::Pressure);
    assert_eq!(store.reclaimable().rows, 0);

    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    store.set_reclaim_limit(usize::MAX);
    delete_past_half(&store);
    assert_eq!(called(), 2, "woken again: {:?}", store.reclaimable());
}

/// A collect past the limit reclaims every row inline and opens the gate
/// again: the next pass past half wakes the task.
#[test]
fn an_inline_reclamation_past_the_limit_opens_the_wake_gate() {
    let store = keeping();
    let called = counting_waker(&store);
    delete_past_half(&store);
    assert_eq!(called(), 1, "past half: {:?}", store.reclaimable());
    store.set_reclaim_limit(store.reclaimable().bytes);
    delete_mia(&store);
    assert_eq!(store.reclaim_counts().bound, 1, "past the limit");
    assert_eq!(store.reclaimable().rows, 0);

    store.set_reclaim_limit(usize::MAX);
    delete_past_half(&store);
    assert_eq!(called(), 2, "woken again: {:?}", store.reclaimable());
}

/// A reclamation of every row that cannot take the rows (each clear fails)
/// leaves them past half and wakes nothing more: no collect added rows while
/// it ran, so a wake would only run it again on the same rows.
#[test]
fn a_full_reclamation_that_leaves_rows_past_half_wakes_nothing_more() {
    let store = keeping();
    let called = counting_waker(&store);
    let ids = store.reserve_node_ids(3).unwrap();
    for id in ids.clone() {
        immediately(
            &store,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Person"]),
                properties: properties(&[("name", Value::from("Gilfoyle"))]),
            },
        )
        .unwrap();
    }
    store.collect(store.current_epoch());
    let delete = |id: u64| {
        immediately(
            &store,
            &DataOp::DeleteNode {
                id: NodeId::new(id),
            },
        )
        .unwrap();
        store.collect(store.current_epoch());
    };
    delete(ids.start);
    store.set_reclaim_limit(2 * store.reclaimable().bytes + 1);
    delete(ids.start + 1);
    assert_eq!(called(), 1, "past half: {:?}", store.reclaimable());

    super::super::collect::fail_every_clear(true);
    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    super::super::collect::fail_every_clear(false);
    assert_eq!(store.reclaimable().rows, 2, "no row taken");
    assert_eq!(called(), 1, "no second wake");
}

/// A reclamation of every row wakes the task again only for rows a collect
/// left while it ran, which found the gate shut; with none, it wakes nothing.
#[test]
fn a_full_reclamation_wakes_again_only_for_rows_left_while_it_ran() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Weak};

    // Deletes Mia once more with the limit twice what waits now.
    fn past_half(store: &RowGroupStore) {
        delete_mia(store);
        store.set_reclaim_limit(2 * store.reclaimable().bytes + 1);
        delete_mia(store);
    }

    let store = Arc::new(keeping());
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    store.set_reclaim_waker(Some(Arc::new(move || {
        counted.fetch_add(1, Ordering::Relaxed);
    })));
    let called = || calls.load(Ordering::Relaxed);

    past_half(&store);
    assert_eq!(called(), 1, "past half: {:?}", store.reclaimable());
    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    assert_eq!(called(), 1, "nothing left while it ran: no second wake");

    store.set_reclaim_limit(usize::MAX);
    past_half(&store);
    assert_eq!(called(), 2, "past half again");
    // While the reclamation runs, with the gate shut, a collect leaves rows past half.
    let once = AtomicBool::new(false);
    let weak: Weak<RowGroupStore> = Arc::downgrade(&store);
    store.set_reclaiming_hook(Some(Arc::new(move || {
        if !once.swap(true, Ordering::Relaxed)
            && let Some(store) = weak.upgrade()
        {
            store.set_reclaim_limit(usize::MAX);
            past_half(&store);
        }
    })));
    store.reclaim(ReclaimBudget::All, ReclaimCause::Task);
    assert_eq!(
        called(),
        3,
        "woken for the rows left: {:?}",
        store.reclaimable()
    );
    assert_eq!(store.reclaim_counts().bound, 0, "under the limit");
    store.set_reclaiming_hook(None);
}

/// The rows one commit reclaims past half the limit, at most.
const SLICE: usize = 4_096;

/// A store with `deleted` nodes that wait and one that stays, returned.
fn waiting_nodes(store: &RowGroupStore, deleted: usize) -> NodeId {
    let nodes = nodes_of(store, deleted + 1);
    let mut tx = Tx::begin(store, 10);
    for node in &nodes[1..] {
        tx.delete_node(*node).unwrap();
    }
    let gone = tx.commit().unwrap();
    store.collect(gone);
    assert_eq!(store.waiting_rows(), (deleted, 0));
    nodes[0]
}

/// The limit a byte above what waits: past half of it, and under it.
fn just_under_the_limit(root: &RowGroupStore) {
    root.set_reclaim_limit(root.reclaimable().bytes + 1);
}

/// Writes `node` of `store` at once, and runs on `root` what the engine runs
/// after the call.
fn write_and_collect(root: &RowGroupStore, store: &RowGroupStore, node: NodeId, value: i64) {
    set_title(store, node, value);
    root.gc_versions_after_write(root.current_epoch().max(store.current_epoch()));
}

/// Writes `node` of `store` at once, with nothing after it.
fn set_title(store: &RowGroupStore, node: NodeId, value: i64) {
    immediately(
        store,
        &DataOp::SetNodeProperty {
            id: node,
            key: "title".into(),
            value: Value::Int64(value),
        },
    )
    .unwrap();
}

/// The writes of `node`, out of `writes` from 1 on, after which fewer rows
/// wait, with the rows that still do.
fn rows_after_writes(root: &RowGroupStore, node: NodeId, writes: i64) -> Vec<(i64, usize)> {
    let mut waiting = root.reclaimable().rows;
    let mut falls = Vec::new();
    for write in 1..=writes {
        write_and_collect(root, root, node, write);
        let rows = root.reclaimable().rows;
        if rows != waiting {
            falls.push((write, rows));
            waiting = rows;
        }
    }
    falls
}

/// Past half the limit, without a waker, each collect after a write takes
/// one slice of the waiting rows until half is left, and a write without a
/// collect takes none: the writes themselves delete nothing here.
#[test]
fn past_half_without_a_waker_each_collect_takes_one_slice() {
    let store = keeping();
    let stays = waiting_nodes(&store, 10_000);
    just_under_the_limit(&store);
    // A collect is due every 32 writes.
    assert_eq!(
        rows_after_writes(&store, stays, 160),
        [(32, 10_000 - SLICE), (64, 10_000 - 2 * SLICE)]
    );
    let counts = store.reclaim_counts();
    assert_eq!((counts.task, counts.bound), (2, 0));
}

/// The same with dead edges that share every page and list with live ones,
/// so that a slice frees next to nothing: what bounds it is its rows.
#[test]
fn a_slice_is_bounded_by_its_rows_also_when_it_frees_no_byte() {
    const NODES: u64 = 2_048;
    /// One edge in four is deleted.
    const EDGES: u64 = 40_000;

    let spread = || {
        let store = keeping();
        store.reserve_node_ids(NODES).unwrap();
        store.reserve_edge_ids(EDGES).unwrap();
        let mut creates: Vec<DataOp> = (0..NODES)
            .map(|id| DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Employee"]),
                properties: properties(&[]),
            })
            .collect();
        creates.extend((0..EDGES).map(|id| DataOp::CreateEdge {
            id: EdgeId::new(id),
            src: NodeId::new(id % NODES),
            dst: NodeId::new((id + 1) % NODES),
            edge_type: "KNOWS".into(),
            properties: properties(&[("since", Value::Int64(2_014))]),
        }));
        let epoch = next_epoch(&store);
        apply_all(&store, &creates, Writer::Replay { epoch }).unwrap();
        store.collect(store.current_epoch());
        let gone: Vec<EdgeId> = (0..EDGES).step_by(4).map(EdgeId::new).collect();
        delete_edges(&store, &gone, 10);
        assert_eq!(store.waiting_rows(), (0, 10_000));
        just_under_the_limit(&store);
        store
    };
    let twin = spread();
    let freed = twin.reclaim(ReclaimBudget::Bytes(1), ReclaimCause::Pressure);
    assert!(freed.rows > SLICE, "the first slice frees none: {freed:?}");

    let store = spread();
    assert_eq!(
        rows_after_writes(&store, NodeId::new(0), 160),
        [(32, 10_000 - SLICE), (64, 10_000 - 2 * SLICE)]
    );
    let counts = store.reclaim_counts();
    assert_eq!((counts.task, counts.bound), (2, 0));
}

/// With a waker set the collects past half take nothing: the waker is called
/// once, for the thread that reclaims.
#[test]
fn past_half_with_a_waker_no_collect_takes_a_slice() {
    let store = keeping();
    let called = counting_waker(&store);
    let stays = waiting_nodes(&store, 10_000);
    just_under_the_limit(&store);
    assert_eq!(rows_after_writes(&store, stays, 96), []);
    assert_eq!(called(), 1);
    assert_eq!(store.reclaim_counts(), ReclaimCounts::default());

    // Without it the next collect takes a slice.
    store.set_reclaim_waker(None);
    assert_eq!(rows_after_writes(&store, stays, 32), [(32, 10_000 - SLICE)]);
    assert_eq!(called(), 1);
}

/// The rows a named graph left waiting go with the collects of writes to the
/// root alone, and a slice is one over the graphs: the rows the root has
/// waiting leave room in it for the graph's.
#[test]
fn a_slice_takes_the_rows_of_every_graph() {
    for in_root in [0, 100] {
        let root = keeping();
        let staff = root.graph_or_create("staff").unwrap();
        let stays = waiting_nodes(&root, in_root);
        waiting_nodes(&staff, 12_000);
        just_under_the_limit(&root);
        let all = 12_000 + in_root;
        assert_eq!(
            rows_after_writes(&root, stays, 160),
            [(32, all - SLICE), (64, all - 2 * SLICE)],
            "{in_root} in the root"
        );
        assert_eq!(root.waiting_rows(), (0, 0));
        let counts = root.reclaim_counts();
        assert_eq!((counts.task, counts.bound), (2, 0));
    }
}

/// Deletes that go on in the root leave a few rows there at every collect:
/// a slice takes them and goes on with the named graph's, whose rows would
/// else wait for as long as the root is written to.
#[test]
fn deletes_in_the_root_keep_no_other_graph_s_rows_waiting() {
    /// What one collect takes out: a collect is due every 32 deletes.
    const COLLECTED: usize = 32;
    let root = keeping();
    let ids = root.reserve_node_ids(2 * COLLECTED as u64).unwrap();
    for id in ids.clone() {
        immediately(
            &root,
            &DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Employee"]),
                properties: properties(&[("company", Value::from("Hooli"))]),
            },
        )
        .unwrap();
    }
    root.collect(root.current_epoch());
    let staff = root.graph_or_create("staff").unwrap();
    waiting_nodes(&staff, 12_000);
    // Room for the root's rows under the limit.
    let held = root.reclaimable().bytes;
    root.set_reclaim_limit(held + held / 8);
    for (id, deleted) in ids.zip(1..) {
        immediately(
            &root,
            &DataOp::DeleteNode {
                id: NodeId::new(id),
            },
        )
        .unwrap();
        root.gc_versions_after_write(root.current_epoch().max(staff.current_epoch()));
        let slices = deleted / COLLECTED;
        assert_eq!(root.reclaim_counts().task, slices as u64);
        assert_eq!(
            (root.waiting_rows().0, staff.waiting_rows().0),
            (0, 12_000 - slices * (SLICE - COLLECTED)),
            "after {deleted} deletes"
        );
    }
    assert_eq!(root.reclaim_counts().bound, 0);
}

/// Rows of the root that cannot go yet, a part of theirs on file, use
/// nothing of the slice: the next graph gets all of it.
#[test]
fn rows_that_cannot_go_leave_the_slice_to_the_next_graph() {
    let root = keeping();
    let people = people(&root).unwrap();
    delete_edges(&root, &[people.alix_gus, people.gus_mia], 10);
    let staff = root.graph_or_create("staff").unwrap();
    waiting_nodes(&staff, 12_000);
    just_under_the_limit(&root);
    let part = put_ends_on_file(&root);
    assert_eq!(
        rows_after_writes(&root, people.alix, 160),
        [(32, 12_002 - SLICE), (64, 12_002 - 2 * SLICE)]
    );
    assert_eq!(root.waiting_rows(), (0, 2), "the root's wait");
    load_ends(&root, part);
    root.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
    assert_eq!(root.reclaimable(), Reclaimable::default());
}

/// The collect that lets a slice run may be a named graph's: writes to it
/// alone take the rows the root has waiting.
#[test]
fn writes_to_a_named_graph_take_the_roots_rows() {
    let root = keeping();
    let staff = root.graph_or_create("staff").unwrap();
    waiting_nodes(&root, 5_000);
    let in_staff = waiting_nodes(&staff, 0);
    just_under_the_limit(&root);
    for write in 1..=32 {
        assert_eq!(root.reclaimable().rows, 5_000, "before write {write}");
        write_and_collect(&root, &staff, in_staff, write);
    }
    assert_eq!(root.reclaimable().rows, 5_000 - SLICE);
    assert_eq!(root.reclaim_counts().task, 1);
}

/// One call that collects two graphs takes one slice, not one for each.
#[test]
fn a_call_that_collects_two_graphs_takes_one_slice() {
    let root = keeping();
    let staff = root.graph_or_create("staff").unwrap();
    let in_root = waiting_nodes(&root, 6_000);
    let in_staff = waiting_nodes(&staff, 6_000);
    just_under_the_limit(&root);
    for write in 1..=31 {
        set_title(&root, in_root, write);
        set_title(&staff, in_staff, write);
    }
    set_title(&staff, in_staff, 32);
    write_and_collect(&root, &root, in_root, 32);
    assert_eq!(root.reclaimable().rows, 12_000 - SLICE);
    assert_eq!(root.reclaim_counts().task, 1);
}

/// Rows past half that cannot go yet are tried once a collect, not at every
/// write, and go once they can.
#[test]
fn rows_that_cannot_go_are_tried_once_a_collect() {
    let store = keeping();
    let stays = waiting_nodes(&store, 5_000);
    just_under_the_limit(&store);
    super::super::collect::fail_every_clear(true);
    let falls = rows_after_writes(&store, stays, 31);
    let before = store.reclaim_counts().task;
    let more = rows_after_writes(&store, stays, 65);
    super::super::collect::fail_every_clear(false);
    assert_eq!((falls, before), (Vec::new(), 0), "no collect ran");
    assert_eq!(more, [], "no row goes");
    assert_eq!(store.reclaim_counts().task, 3, "96 writes, 3 collects");

    assert_eq!(rows_after_writes(&store, stays, 32), [(32, 5_000 - SLICE)]);
    assert_eq!(store.reclaim_counts().bound, 0);
}

/// What a group's page list may add over the first round by `round`: each round's new ids
/// reach one more vector, and the list holds a `Vec` a vector, at most twice its length.
fn page_list_growth(round: u64) -> usize {
    std::mem::size_of::<Vec<u8>>() * 2 * (usize::try_from(round).unwrap() + 2)
}

/// Rows created, deleted and reclaimed round after round give their marks back: the label
/// bitmaps of a group that keeps a live row stay at what the first round left, its columns
/// (presence bits, a boolean column's bits) grow by no more than the page list, and the
/// account follows them (#450).
#[test]
fn rows_rewritten_round_after_round_give_their_marks_back() {
    use crate::graph::rowgroup::account::Line;
    // A vector of rows a round, 20 rounds in one group: the pages of each round's vectors go
    // with its rows, and the first vector's page, which the live row keeps, is full after
    // the first round, so only bits and the page list could grow.
    const ROWS: usize = VECTOR_ROWS;
    let employees = |store: &RowGroupStore, rows: usize| -> Vec<NodeId> {
        let ids = store.reserve_node_ids(rows as u64).unwrap();
        let creates: Vec<DataOp> = ids
            .clone()
            .map(|id| DataOp::CreateNode {
                id: NodeId::new(id),
                labels: labels(&["Employee"]),
                properties: properties(&[
                    ("company", Value::from("Hooli")),
                    ("remote", Value::Bool(true)),
                ]),
            })
            .collect();
        apply_all(
            store,
            &creates,
            Writer::Replay {
                epoch: next_epoch(store),
            },
        )
        .unwrap();
        store.collect(store.current_epoch());
        ids.map(NodeId::new).collect()
    };
    let store = keeping();
    let _kept = employees(&store, 1);
    let marks = |store: &RowGroupStore| {
        let lines = lines(store);
        (
            lines[Line::LabelBitmaps.index()],
            lines[Line::NodeColumns.index()],
        )
    };
    let mut first = None;
    for round in 0..20_u64 {
        let ids = employees(&store, ROWS);
        let mut tx = Tx::begin(&store, 100 + round);
        for id in ids {
            tx.delete_node(id).unwrap();
        }
        let deleted = tx.commit().unwrap();
        store.collect(deleted);
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_eq!(
            store.account_mismatches(),
            Vec::<(String, usize, usize)>::new(),
            "round {round}: the lines that differ (counted, walked)"
        );
        let now = marks(&store);
        match first {
            None => first = Some(now),
            Some(first) => {
                assert_eq!(now.0, first.0, "round {round}: label bitmaps");
                assert!(
                    now.1 <= first.1 + page_list_growth(round),
                    "round {round}: node columns {} against {} in the first round",
                    now.1,
                    first.1
                );
            }
        }
    }
}

/// The same for edges: the columns' presence bits and a boolean column's bits of an edge
/// group that keeps a live edge grow by no more than the page list (#450).
#[test]
fn edges_rewritten_round_after_round_give_their_marks_back() {
    use crate::graph::rowgroup::account::Line;
    const EDGES: usize = VECTOR_ROWS;
    let store = keeping();
    let nodes = nodes_of(&store, 100);
    let knows = |store: &RowGroupStore, edges: usize| -> Vec<EdgeId> {
        let ids = store.reserve_edge_ids(edges as u64).unwrap();
        let creates: Vec<DataOp> = ids
            .clone()
            .zip(nodes.iter().cycle().zip(nodes.iter().cycle().skip(1)))
            .map(|(id, (src, dst))| DataOp::CreateEdge {
                id: EdgeId::new(id),
                src: *src,
                dst: *dst,
                edge_type: "KNOWS".into(),
                properties: properties(&[
                    ("since", Value::Int64(2_014)),
                    ("close", Value::Bool(true)),
                ]),
            })
            .collect();
        apply_all(
            store,
            &creates,
            Writer::Replay {
                epoch: next_epoch(store),
            },
        )
        .unwrap();
        store.collect(store.current_epoch());
        ids.map(EdgeId::new).collect()
    };
    let _kept = knows(&store, 1);
    let mut first = None;
    for round in 0..20_u64 {
        let ids = knows(&store, EDGES);
        delete_edges(&store, &ids, 100 + round);
        store.reclaim(ReclaimBudget::All, ReclaimCause::Explicit);
        assert_eq!(
            store.account_mismatches(),
            Vec::<(String, usize, usize)>::new(),
            "round {round}: the lines that differ (counted, walked)"
        );
        let now = lines(&store)[Line::EdgeColumns.index()];
        match first {
            None => first = Some(now),
            Some(first) => assert!(
                now <= first + page_list_growth(round),
                "round {round}: edge columns {now} against {first} in the first round"
            ),
        }
    }
}
