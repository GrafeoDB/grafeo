//! The row-group store's indexes: what they hold after each write, undo and
//! collect, and what the lookups and searches at a view find.

use grafeo_common::types::{EpochId, NodeId, ReadView, Value};

use crate::graph::conformance::{Tx, people};
use crate::graph::rowgroup::RowGroupStore;
use crate::graph::traits::GraphStore;

/// The nodes `view` finds with `city`, through the index.
fn in_city(store: &RowGroupStore, city: &str, view: ReadView) -> Vec<NodeId> {
    store
        .find_nodes_by_property("city", &Value::from(city), view)
        .unwrap()
}

/// The nodes the index holds for `city` in any version.
fn held(store: &RowGroupStore, city: &str) -> Vec<NodeId> {
    store
        .property_index_entries("city", &Value::from(city))
        .unwrap()
        .expect("an index on city")
}

/// A committed write keeps the replaced value's entry for the readers before
/// it until `collect` at its epoch; an undone write and a transaction's
/// overwritten value leave no entry.
#[test]
fn an_index_keeps_old_values_until_collect_and_none_that_were_undone() {
    let store = RowGroupStore::new();
    let people = people(&store).unwrap();
    store.create_property_index("city").unwrap();
    let before = store.current_epoch();
    assert_eq!(store.property_index_len("city"), Some(1), "Amsterdam");

    let mut tx = Tx::begin(&store, 10);
    tx.set_node(people.alix, "city", Value::from("Berlin"))
        .unwrap();
    let committed = tx.commit().unwrap();
    assert_eq!(store.property_index_len("city"), Some(2));
    assert_eq!(held(&store, "Amsterdam"), [people.alix]);
    assert_eq!(
        in_city(&store, "Amsterdam", ReadView::committed(before)),
        [people.alix]
    );
    assert_eq!(
        in_city(&store, "Amsterdam", ReadView::committed(committed)),
        []
    );
    assert_eq!(
        in_city(&store, "Berlin", ReadView::committed(committed)),
        [people.alix]
    );

    // Two writes of one transaction: the first value is no version's once
    // the second replaces it, and the rollback takes the second out.
    let mut tx = Tx::begin(&store, 11);
    tx.set_node(people.gus, "city", Value::from("Paris"))
        .unwrap();
    tx.set_node(people.gus, "city", Value::from("Prague"))
        .unwrap();
    assert_eq!(held(&store, "Paris"), [], "replaced in place");
    assert_eq!(held(&store, "Prague"), [people.gus]);
    let own = ReadView::transaction(tx.id, tx.snapshot);
    assert_eq!(in_city(&store, "Prague", own), [people.gus]);
    assert_eq!(
        in_city(&store, "Prague", ReadView::committed(committed)),
        []
    );
    tx.roll_back().unwrap();
    assert_eq!(held(&store, "Prague"), [], "undone");
    assert_eq!(store.property_index_len("city"), Some(2));

    store.collect(committed);
    assert_eq!(store.property_index_len("city"), Some(1), "Berlin alone");
    assert_eq!(held(&store, "Amsterdam"), []);
    assert_eq!(held(&store, "Berlin"), [people.alix]);
}

/// A delete keeps a node's entries for the readers before it; `collect` at
/// the delete's epoch takes them out with the node.
#[test]
fn a_deleted_nodes_entries_stay_until_collect() {
    let store = RowGroupStore::new();
    let people = people(&store).unwrap();
    store.create_property_index("name").unwrap();
    let before = store.current_epoch();
    let mut tx = Tx::begin(&store, 10);
    tx.delete_edge(people.gus_mia).unwrap();
    tx.delete_node(people.mia).unwrap();
    let deleted = tx.commit().unwrap();
    let mia = Value::from("Mia");
    assert_eq!(
        store
            .find_nodes_by_property("name", &mia, ReadView::committed(before))
            .unwrap(),
        [people.mia]
    );
    assert_eq!(
        store
            .find_nodes_by_property("name", &mia, ReadView::committed(deleted))
            .unwrap(),
        []
    );
    store.collect(deleted);
    assert_eq!(
        store.property_index_entries("name", &mia).unwrap(),
        Some(Vec::new()),
        "collected with the node"
    );
    assert_eq!(store.property_index_len("name"), Some(2), "Alix and Gus");
}

/// An index made while a transaction has written a value holds both the
/// committed value and the pending one: each reader finds its own.
#[test]
fn an_index_made_during_a_transaction_holds_both_versions() {
    let store = RowGroupStore::new();
    let people = people(&store).unwrap();
    let mut tx = Tx::begin(&store, 10);
    tx.set_node(people.alix, "city", Value::from("Paris"))
        .unwrap();
    store.create_property_index("city").unwrap();
    let now = ReadView::committed(store.current_epoch());
    let own = ReadView::transaction(tx.id, tx.snapshot);
    assert_eq!(in_city(&store, "Amsterdam", now), [people.alix]);
    assert_eq!(in_city(&store, "Paris", now), []);
    assert_eq!(in_city(&store, "Paris", own), [people.alix]);
    assert_eq!(in_city(&store, "Amsterdam", own), []);
    assert_eq!(
        store
            .find_nodes_by_property("city", &Value::from("Paris"), ReadView::latest())
            .unwrap(),
        Vec::<NodeId>::new(),
        "the lookup without a view reads at the store's epoch"
    );
    let committed = tx.commit().unwrap();
    store.collect(committed);
    assert_eq!(store.property_index_len("city"), Some(1));
    assert_eq!(
        in_city(
            &store,
            "Paris",
            ReadView::committed(EpochId::new(committed.as_u64()))
        ),
        [people.alix]
    );
}

/// Lists, vectors and what holds them, in forms that share a key of the index or nearly do.
mod shared_keys {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use grafeo_common::change::DataOp;
    use grafeo_common::types::{
        ArcStr, HashableValue, NodeId, PropertyKey, ReadView, TemporalComparison, Value,
    };

    use crate::execution::operators::value_utils::{equals, holds_vector, values_equal};
    use crate::graph::apply::{Applied, GraphBackend, Writer};
    use crate::graph::conformance::Tx;
    use crate::graph::rowgroup::index::property::PropertyIndex;
    use crate::graph::rowgroup::index::value_key::IndexKey;
    use crate::graph::rowgroup::{Inner, ROWS_PER_GROUP, RowGroupStore};
    use crate::graph::traits::GraphStore;

    fn values() -> Vec<Value> {
        let numbers =
            |items: &[f64]| Value::List(items.iter().copied().map(Value::Float64).collect());
        let vector = |items: &[f32]| Value::Vector(items.into());
        let at = |n: i64| Value::List(vec![Value::Int64(1_766_500_000_000 + n)].into());
        let map = |value| Value::Map(Arc::new(BTreeMap::from([("a".into(), value)])));
        vec![
            numbers(&[0.1, 2.0]),
            vector(&[0.1, 2.0]),
            numbers(&[f64::from(0.1_f32), 2.0]),
            numbers(&[0.0]),
            numbers(&[-0.0]),
            vector(&[-0.0]),
            at(0),
            at(1),
            Value::List(vec![vector(&[0.1]), Value::Int64(7)].into()),
            Value::List(vec![numbers(&[0.1]), Value::Float64(7.0)].into()),
            Value::List(vec![Value::from("Alix"), Value::Float64(0.1)].into()),
            map(vector(&[0.1])),
            map(numbers(&[0.1])),
            Value::Int64(5),
            Value::Float64(5.0),
            Value::from("Amsterdam"),
        ]
    }

    /// Both indexes hold what one filled now from every version would, and count their bytes.
    fn assert_as_built_now(store: &RowGroupStore, what: &str) {
        let inner = store.inner.read();
        let Some(key) = inner.keys.get_id("v") else {
            return;
        };
        let every = &inner.indexes.property[&PropertyKey::new("v")];
        let of_person = &inner.indexes.on_label[&PropertyKey::new("v")][0];
        let (all, people) = (PropertyIndex::default(), PropertyIndex::default());
        for (&number, group) in &inner.nodes {
            for (row, _) in group.versions().unwrap().rows() {
                let id = NodeId::new(number * ROWS_PER_GROUP + row as u64);
                let person = inner.has_newest_label(group, row, of_person).unwrap()
                    || inner.had_label(group, row, of_person, |_| true);
                for value in Inner::every_value(group, row, key).unwrap() {
                    all.insert(IndexKey::new(value.clone()), id);
                    if person {
                        people.insert(IndexKey::new(value), id);
                    }
                }
            }
        }
        for (name, index, built) in [("every", every, all), ("Person", &of_person.index, people)] {
            assert_eq!(
                index.entries(),
                built.entries(),
                "{what}: the index on {name}"
            );
            assert_eq!(index.counted_bytes(), index.walk_bytes(), "{what}: {name}");
        }
    }

    /// Each lookup finds the nodes a read of every node's value at `view` does. How many it found.
    fn assert_found_as_read(store: &RowGroupStore, view: ReadView, what: &str) -> usize {
        let nodes = store.node_ids(view).unwrap();
        let read = |finds: &dyn Fn(&Value) -> bool| -> Vec<NodeId> {
            let holds = |id: &NodeId| store.node_property(*id, "v", view).unwrap();
            let mut found = nodes.clone();
            found.retain(|id| holds(id).is_some_and(|seen| finds(&seen)));
            found.sort_unstable();
            found
        };
        let mut count = 0;
        for value in values() {
            let either = TemporalComparison::default();
            let is_value = |seen: &Value| {
                HashableValue::same(seen, &value)
                    || (holds_vector(seen) || holds_vector(&value))
                        && values_equal(seen, &value, either)
            };
            let direct = store.find_nodes_by_property("v", &value, view).unwrap();
            assert_eq!(direct, read(&is_value), "{what}: the nodes of {value:?}");
            let is_equal = |seen: &Value| equals(seen, &value, either) == Some(true);
            let maybe = store.find_nodes_maybe_equal("v", &value, view).unwrap();
            let mut maybe = maybe.expect("an index on v");
            maybe.retain(|id| {
                is_equal(
                    &store
                        .node_property(*id, "v", view)
                        .unwrap()
                        .expect("a value"),
                )
            });
            assert_eq!(maybe, read(&is_equal), "{what}: `=` {value:?}");
            count += maybe.len();
        }
        count
    }

    /// The writes of one run: each sets, takes out, labels, unlabels, creates or deletes, inside
    /// transactions that commit, roll back whole or to a savepoint, beside a reader of an older
    /// epoch, with a collect at the oldest reader now and then and a write replayed at times.
    fn run(seed: u64) -> (usize, usize) {
        let mut state = seed;
        let mut below = move |limit: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state >> 16).unwrap() % limit
        };
        let values = values();
        let store = RowGroupStore::new();
        store.create_property_index("v").unwrap();
        store.create_label_index("Person", "v").unwrap();
        let (mut changed, mut found) = (0, 0);
        let mut older = store.current_epoch();
        for transaction in 0..60 {
            let mut tx = Tx::begin(&store, 10 + transaction);
            let mut mark = tx.mark();
            for step in 0..6 {
                let what = format!("seed {seed}, transaction {transaction}, step {step}");
                let value = values[below(values.len())].clone();
                let key = PropertyKey::new("v");
                let kind = below(12);
                let own = ReadView::transaction(tx.id, tx.snapshot);
                let nodes = store.node_ids(own).unwrap();
                if nodes.len() < 4 || kind == 0 {
                    let labels: &[&str] = if below(2) == 0 { &["Person"] } else { &[] };
                    tx.create_node(labels, &[("v", value)]).unwrap();
                    changed += 1;
                } else {
                    let id = nodes[below(nodes.len())];
                    let label = ArcStr::from("Person");
                    let op = match kind {
                        1 => DataOp::DeleteNode { id },
                        2 => DataOp::RemoveNodeProperty { id, key },
                        3 => DataOp::AddNodeLabel { id, label },
                        4 => DataOp::RemoveNodeLabel { id, label },
                        5 => {
                            tx.roll_back_to(mark).unwrap();
                            mark = tx.mark();
                            assert_as_built_now(&store, &format!("{what}, back to a savepoint"));
                            continue;
                        }
                        _ => DataOp::SetNodeProperty { id, key, value },
                    };
                    // One that finds nothing to change is no write.
                    changed += usize::from(matches!(tx.apply(op), Ok(Applied::Changed { .. })));
                }
                if below(4) == 0 {
                    mark = tx.mark();
                }
                assert_as_built_now(&store, &what);
                found +=
                    assert_found_as_read(&store, ReadView::transaction(tx.id, tx.snapshot), &what);
                found += assert_found_as_read(&store, ReadView::committed(older), &what);
            }
            let what = format!("seed {seed}, transaction {transaction}");
            if below(3) == 0 {
                tx.roll_back().unwrap();
            } else {
                tx.commit().unwrap();
            }
            assert_as_built_now(&store, &format!("{what}, ended"));
            let now = store.current_epoch();
            let nodes = store.node_ids(ReadView::committed(now)).unwrap();
            if below(4) == 0 && !nodes.is_empty() {
                // As the log is replayed: a write that keeps no older version.
                let op = DataOp::SetNodeProperty {
                    id: nodes[below(nodes.len())],
                    key: PropertyKey::new("v"),
                    value: values[below(values.len())].clone(),
                };
                store.collect(now);
                older = now;
                store.apply(&op, Writer::Replay { epoch: now }).unwrap();
                assert_as_built_now(&store, &format!("{what}, replayed"));
            }
            store.collect(older);
            assert_as_built_now(&store, &format!("{what}, collected"));
            found += assert_found_as_read(&store, ReadView::committed(now), &what);
            if below(3) == 0 {
                older = now;
            }
        }
        (changed, found)
    }

    /// After every step the indexes hold what a fresh one would, however a value came and went: a
    /// list replaced by its vector, a zero by the other, one of two lists that share a key.
    #[test]
    fn an_index_holds_what_one_built_now_would_after_every_step() {
        for seed in 1..=8 {
            let (changed, found) = run(seed);
            assert!(changed > 100, "seed {seed}: {changed} writes");
            assert!(found > 1_000, "seed {seed}: {found} nodes found");
        }
    }
}

#[cfg(feature = "text-index")]
mod text {
    use std::sync::Arc;

    use grafeo_common::types::{ReadView, Value};
    use parking_lot::RwLock;

    use crate::graph::conformance::{Tx, people};
    use crate::graph::rowgroup::RowGroupStore;
    use crate::graph::traits::GraphStore;
    use crate::index::text::{BM25Config, InvertedIndex};

    /// The index holds each document's newest text, a deleted one until
    /// `collect`; once no chain is left it scores as an index built from
    /// the store's committed texts does.
    #[test]
    fn the_index_holds_the_newest_texts_and_drops_a_deleted_one_at_collect() {
        let store = RowGroupStore::new();
        let index = Arc::new(RwLock::new(InvertedIndex::new(BM25Config::default())));
        store
            .add_text_index("Person", "bio", Arc::clone(&index))
            .unwrap();
        let people = people(&store).unwrap();
        let mut tx = Tx::begin(&store, 10);
        tx.set_node(
            people.alix,
            "bio",
            Value::from("graph storage in Amsterdam"),
        )
        .unwrap();
        tx.set_node(people.gus, "bio", Value::from("graph theory"))
            .unwrap();
        tx.set_node(people.mia, "bio", Value::from("columns"))
            .unwrap();
        let written = tx.commit().unwrap();
        let mut tx = Tx::begin(&store, 11);
        tx.set_node(people.alix, "bio", Value::from("storage engines"))
            .unwrap();
        tx.delete_edge(people.gus_mia).unwrap();
        tx.delete_node(people.mia).unwrap();
        assert_eq!(index.read().len(), 3, "the newest texts, Mia's too");
        let committed = tx.commit().unwrap();
        let found = |query: &str, view: ReadView| -> Vec<u64> {
            let mut ids: Vec<u64> = store
                .text_search("Person", "bio", query, 10, view)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id.as_u64())
                .collect();
            ids.sort_unstable();
            ids
        };
        let earlier = ReadView::committed(written);
        assert_eq!(
            found("graph", earlier),
            [people.alix.as_u64(), people.gus.as_u64()]
        );
        assert_eq!(found("columns", earlier), [people.mia.as_u64()]);
        assert_eq!(
            found("graph", ReadView::committed(committed)),
            [people.gus.as_u64()]
        );
        assert_eq!(
            found("columns", ReadView::committed(committed)),
            [] as [u64; 0]
        );

        store.collect(committed);
        assert_eq!(index.read().len(), 2, "Mia's is collected");
        let mut rebuilt = InvertedIndex::new(BM25Config::default());
        for id in store.node_ids(ReadView::latest()).unwrap() {
            if let Some(Value::String(text)) =
                store.node_property(id, "bio", ReadView::latest()).unwrap()
            {
                rebuilt.insert(id, &text);
            }
        }
        assert_eq!(
            store
                .text_search("Person", "bio", "storage graph", 10, ReadView::latest())
                .unwrap(),
            rebuilt.search("storage graph", 10)
        );
    }
}

#[cfg(feature = "vector-index")]
mod vector {
    use std::sync::Arc;

    use grafeo_common::types::{ReadView, Value};

    use crate::graph::conformance::{Tx, people};
    use crate::graph::rowgroup::RowGroupStore;
    use crate::graph::traits::GraphStore;
    use crate::index::vector::{DistanceMetric, HnswConfig, HnswIndex, VectorIndexKind};

    fn vector(values: &[f32]) -> Value {
        Value::Vector(values.to_vec().into())
    }

    /// A deleted node's vector stays in the index for the readers before
    /// the delete, and `collect` takes it out; a vector of another size
    /// never goes in.
    #[test]
    fn a_deleted_nodes_vector_stays_until_collect() {
        let store = RowGroupStore::new();
        let index = Arc::new(VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
            2,
            DistanceMetric::Euclidean,
        ))));
        store
            .add_vector_index("Person", "embedding", Arc::clone(&index))
            .unwrap();
        let people = people(&store).unwrap();
        let mut tx = Tx::begin(&store, 10);
        tx.set_node(people.alix, "embedding", vector(&[1.0, 0.0]))
            .unwrap();
        tx.set_node(people.gus, "embedding", vector(&[0.0, 1.0]))
            .unwrap();
        tx.set_node(people.mia, "embedding", vector(&[1.0, 0.0, 0.0]))
            .unwrap();
        let written = tx.commit().unwrap();
        assert!(!index.contains(people.mia), "three values: not measurable");
        let mut tx = Tx::begin(&store, 11);
        tx.delete_edge(people.alix_gus).unwrap();
        tx.delete_node(people.alix).unwrap();
        let deleted = tx.commit().unwrap();
        let nearest = |view: ReadView| -> Vec<u64> {
            store
                .vector_search(
                    Some("Person"),
                    "embedding",
                    &[1.0, 0.0],
                    1,
                    DistanceMetric::Euclidean,
                    view,
                )
                .unwrap()
                .into_iter()
                .map(|(id, _)| id.as_u64())
                .collect()
        };
        assert_eq!(
            nearest(ReadView::committed(written)),
            [people.alix.as_u64()]
        );
        assert_eq!(nearest(ReadView::committed(deleted)), [people.gus.as_u64()]);
        assert!(index.contains(people.alix));
        store.collect(deleted);
        assert!(!index.contains(people.alix), "collected");
        assert_eq!(index.len(), 1);
    }
}

/// The in-place filter of a lookup's candidates keeps those it accepts in
/// their order, and stops at the first part on file.
#[test]
fn a_lookup_keeps_its_candidates_in_order_and_stops_at_a_part_on_file() {
    use grafeo_common::change::Table;

    use crate::graph::rowgroup::residency::{Missing, PartKind};

    let ids = |raw: &[u64]| raw.iter().copied().map(NodeId::new).collect::<Vec<_>>();
    let mut candidates = ids(&[7, 2, 9, 4, 5]);
    super::retain_found(&mut candidates, |id| Ok(id.as_u64() % 2 == 1)).unwrap();
    assert_eq!(candidates, ids(&[7, 9, 5]));

    let missing = Missing::new(Table::Nodes, 0, PartKind::Versions);
    let mut asked = Vec::new();
    let mut candidates = ids(&[1, 2, 3]);
    let stopped = super::retain_found(&mut candidates, |id| {
        asked.push(id.as_u64());
        if id.as_u64() == 2 {
            Err(missing)
        } else {
            Ok(true)
        }
    });
    assert_eq!(stopped, Err(missing));
    assert_eq!(asked, [1, 2]);
}
