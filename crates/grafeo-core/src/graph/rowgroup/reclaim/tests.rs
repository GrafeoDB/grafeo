//! Rows that wait: a collect past the limit leaves a deleted row's data,
//! a reclamation takes it out, and no reader sees the difference.

use grafeo_common::change::DataOp;
use grafeo_common::types::{EdgeId, NodeId, ReadView, Value};

use crate::graph::apply::{ApplyError, GraphBackend, Writer};
use crate::graph::conformance::{Tx, committed, labels, next_epoch, people, properties};
use crate::graph::rowgroup::{ReclaimBudget, ReclaimCause, Reclaimable, Reclaimed, RowGroupStore};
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
    store.create_property_index("name");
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
    store.create_property_index("name");
    let before = RowGroupStore::new();
    before.create_property_index("name");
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

/// Past the limit, the collect reclaims at once: nothing waits after it.
#[test]
fn past_the_limit_the_collect_reclaims_at_once() {
    let store = RowGroupStore::new();
    store.set_reclaim_limit(1);
    store.create_property_index("name");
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
    store.create_property_index("age");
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
    store.add_text_index("Person", "bio", Arc::clone(&index));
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
    store.add_vector_index("Person", "embedding", Arc::clone(&index));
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
