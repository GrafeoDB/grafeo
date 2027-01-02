//! PageRank, Louvain and label propagation over the nodes in the order of a
//! key give the same result, bit for bit, whatever order the nodes and edges
//! were inserted in (#566 `key=`). Without a key they follow the internal ids,
//! which the insertion order decides (#592).

#![cfg(feature = "algos")]

use grafeo_common::types::ReadView;
use std::collections::BTreeMap;

use grafeo_adapters::plugins::algorithms::{
    label_propagation, label_propagation_in_order, louvain, louvain_in_order, order_by_key,
    pagerank, pagerank_in_order, personalized_pagerank, personalized_pagerank_in_order,
};
use grafeo_common::types::{NodeId, PropertyKey, Value};
use grafeo_core::graph::GraphStore as _;
use grafeo_core::graph::rowgroup::RowGroupStore;

/// A seeded graph shaped like a code base (modules of files of functions that
/// call each other, with a few shared hubs), as node count and edge list.
fn code_graph(modules: usize) -> (usize, Vec<(usize, usize)>) {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % u64::try_from(bound).unwrap()).unwrap()
    };
    let mut nodes = 1;
    let mut edges = Vec::new();
    let mut functions_by_module: Vec<Vec<usize>> = Vec::new();
    for _ in 0..modules {
        let module = nodes;
        nodes += 1;
        edges.push((0, module));
        let mut functions = Vec::new();
        for _ in 0..(6 + next(5)) {
            let file = nodes;
            nodes += 1;
            edges.push((module, file));
            for _ in 0..(18 + next(14)) {
                edges.push((file, nodes));
                functions.push(nodes);
                nodes += 1;
            }
        }
        functions_by_module.push(functions);
    }
    let hubs: Vec<usize> = functions_by_module.iter().map(|f| f[0]).take(8).collect();
    for functions in &functions_by_module {
        for &caller in functions {
            for _ in 0..next(4) {
                let callee = if next(10) == 0 {
                    let other = &functions_by_module[next(modules)];
                    other[next(other.len())]
                } else {
                    functions[next(functions.len())]
                };
                edges.push((caller, callee));
            }
            if next(6) == 0 {
                edges.push((caller, hubs[next(hubs.len())]));
            }
        }
    }
    (nodes, edges)
}

/// The key of node `i` of the abstract graph.
fn key(i: usize) -> String {
    format!("n{i:05}")
}

/// The graph loaded into a store, nodes and edges in order or both reversed,
/// with each node's key in the property `key`.
fn load(nodes: usize, edges: &[(usize, usize)], reversed: bool) -> RowGroupStore {
    let store = RowGroupStore::new();
    let mut ids = vec![NodeId::new(0); nodes];
    let order: Vec<usize> = if reversed {
        (0..nodes).rev().collect()
    } else {
        (0..nodes).collect()
    };
    for (count, i) in order.into_iter().enumerate() {
        if count % 1000 == 0 {
            // A new epoch per 1,000 nodes, as the test was first written.
            store.new_epoch();
        }
        ids[i] = store
            .create_node_with_props(&["Node"], &[(PropertyKey::new("key"), Value::from(key(i)))]);
    }
    let edge_order: Vec<&(usize, usize)> = if reversed {
        edges.iter().rev().collect()
    } else {
        edges.iter().collect()
    };
    for (count, &(from, to)) in edge_order.into_iter().enumerate() {
        if count % 1000 == 0 {
            store.new_epoch();
        }
        store.create_edge(ids[from], ids[to], "EDGE");
    }
    store
}

fn key_order(store: &RowGroupStore) -> Vec<NodeId> {
    order_by_key(store, ReadView::latest(), "key")
        .unwrap()
        .into_iter()
        .map(|(node, _)| node)
        .collect()
}

/// A result keyed by the nodes' keys.
fn by_key<T>(
    store: &RowGroupStore,
    result: impl IntoIterator<Item = (NodeId, T)>,
) -> BTreeMap<String, T> {
    let property = PropertyKey::new("key");
    result
        .into_iter()
        .map(|(node, value)| {
            match store
                .node_property(node, property.as_str(), ReadView::latest())
                .unwrap()
            {
                Some(Value::String(key)) => (key.to_string(), value),
                other => panic!("key of {node:?}: {other:?}"),
            }
        })
        .collect()
}

fn pagerank_bits(store: &RowGroupStore, keyed: bool, directed: bool) -> BTreeMap<String, u64> {
    let scores = if keyed {
        pagerank_in_order(
            store,
            ReadView::latest(),
            &key_order(store),
            0.85,
            100,
            1e-12,
            directed,
        )
        .unwrap()
    } else {
        pagerank(store, ReadView::latest(), 0.85, 100, 1e-12, directed).unwrap()
    };
    by_key(
        store,
        scores
            .into_iter()
            .map(|(node, score)| (node, score.to_bits())),
    )
}

/// PageRank from the nodes of the abstract graph in `sources`, each found by its key: in
/// key order, or in the order of the node ids.
fn personalized_bits(
    store: &RowGroupStore,
    sources: &[usize],
    keyed: bool,
    directed: bool,
) -> BTreeMap<String, u64> {
    let ordered = order_by_key(store, ReadView::latest(), "key").unwrap();
    let nodes: Vec<NodeId> = ordered.iter().map(|(node, _)| *node).collect();
    let sources: Vec<NodeId> = sources
        .iter()
        .map(|&i| {
            let wanted = Value::from(key(i));
            let found = ordered.iter().find(|(_, value)| *value == wanted);
            found
                .unwrap_or_else(|| panic!("no node has the key {wanted}"))
                .0
        })
        .collect();
    let scores = if keyed {
        personalized_pagerank_in_order(
            store,
            ReadView::latest(),
            &nodes,
            &sources,
            0.85,
            100,
            1e-12,
            directed,
        )
        .unwrap()
    } else {
        personalized_pagerank(
            store,
            ReadView::latest(),
            &sources,
            0.85,
            100,
            1e-12,
            directed,
        )
        .unwrap()
    };
    by_key(
        store,
        scores
            .into_iter()
            .map(|(node, score)| (node, score.to_bits())),
    )
}

/// Louvain's communities by key, with the modularity's bits.
fn louvain_by_key(store: &RowGroupStore, keyed: bool) -> (BTreeMap<String, u64>, u64) {
    let result = if keyed {
        louvain_in_order(store, ReadView::latest(), &key_order(store), 1.0).unwrap()
    } else {
        louvain(store, ReadView::latest(), 1.0).unwrap()
    };
    (
        by_key(store, result.communities),
        result.modularity.to_bits(),
    )
}

fn label_propagation_by_key(store: &RowGroupStore, keyed: bool) -> BTreeMap<String, u64> {
    let labels = if keyed {
        label_propagation_in_order(store, ReadView::latest(), &key_order(store), 100).unwrap()
    } else {
        label_propagation(store, ReadView::latest(), 100).unwrap()
    };
    by_key(store, labels)
}

const MODULES: usize = 8;

/// In key order, PageRank (directed and undirected), Louvain and label
/// propagation return the same bits and community numbers for the graph loaded
/// forward and reversed. Without a key, PageRank's scores differ between the
/// two loads (their sums run in another order), so the test is not vacuous.
#[test]
fn results_in_key_order_do_not_depend_on_the_insertion_order() {
    let (nodes, edges) = code_graph(MODULES);
    let forward = load(nodes, &edges, false);
    let backward = load(nodes, &edges, true);

    for directed in [true, false] {
        assert_eq!(
            pagerank_bits(&forward, true, directed),
            pagerank_bits(&backward, true, directed),
            "pagerank, directed {directed}"
        );
    }
    assert_ne!(
        pagerank_bits(&forward, false, false),
        pagerank_bits(&backward, false, false),
        "without a key the insertion order shows"
    );
    assert_eq!(
        louvain_by_key(&forward, true),
        louvain_by_key(&backward, true)
    );
    assert_eq!(
        label_propagation_by_key(&forward, true),
        label_propagation_by_key(&backward, true)
    );
}

/// From chosen nodes too: in key order, PageRank from the same keys returns the same bits
/// for the graph loaded forward and reversed, whatever order the sources are given in.
/// Without a key the scores differ between the two loads, so the test is not vacuous.
#[test]
fn pagerank_from_sources_in_key_order_does_not_depend_on_the_insertion_order() {
    let (nodes, edges) = code_graph(MODULES);
    let forward = load(nodes, &edges, false);
    let backward = load(nodes, &edges, true);
    // The root, the first module and the last function.
    let last = nodes - 1;

    for directed in [true, false] {
        let scores = personalized_bits(&forward, &[0, 1, last], true, directed);
        assert_eq!(
            scores,
            personalized_bits(&backward, &[last, 0, 1, 0], true, directed),
            "directed {directed}"
        );
        // The sources are ranked from, and not every node.
        assert_ne!(scores[&key(0)], 0.0_f64.to_bits());
        assert_ne!(scores, pagerank_bits(&forward, true, directed));
        assert_ne!(
            personalized_bits(&forward, &[0, 1, last], false, directed),
            personalized_bits(&backward, &[0, 1, last], false, directed),
            "without a key the insertion order shows, directed {directed}"
        );
    }
}

/// With keys that sort like the node ids, the key order is the id order, and
/// the results equal those without a key, bit for bit.
#[test]
fn keys_that_sort_like_ids_give_the_results_without_a_key() {
    let (nodes, edges) = code_graph(MODULES);
    let store = load(nodes, &edges, false);
    let mut ids = store.node_ids(ReadView::latest()).unwrap();
    ids.sort_unstable();
    assert_eq!(key_order(&store), ids);

    for directed in [true, false] {
        assert_eq!(
            pagerank_bits(&store, true, directed),
            pagerank_bits(&store, false, directed)
        );
    }
    assert_eq!(louvain_by_key(&store, true), louvain_by_key(&store, false));
    assert_eq!(
        label_propagation_by_key(&store, true),
        label_propagation_by_key(&store, false)
    );
}

/// Communities are numbered by their smallest key: two triangles, the one
/// created second holding the smaller keys, are 0 and 1 the other way round
/// with a key than without.
#[test]
fn communities_are_numbered_by_their_smallest_key() {
    let store = RowGroupStore::new();
    let triangle = |keys: [&str; 3]| -> Vec<NodeId> {
        let ids: Vec<NodeId> = keys
            .iter()
            .map(|key| {
                store.create_node_with_props(
                    &["Node"],
                    &[(PropertyKey::new("key"), Value::from(*key))],
                )
            })
            .collect();
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            store.create_edge(ids[a], ids[b], "EDGE");
        }
        ids
    };
    let first = triangle(["Vincent", "Jules", "Mia"]);
    let second = triangle(["Alix", "Gus", "Butch"]);
    let order = key_order(&store);

    let plain = louvain(&store, ReadView::latest(), 1.0)
        .unwrap()
        .communities;
    let keyed = louvain_in_order(&store, ReadView::latest(), &order, 1.0)
        .unwrap()
        .communities;
    assert_eq!((plain[&first[0]], plain[&second[0]]), (0, 1));
    assert_eq!((keyed[&first[0]], keyed[&second[0]]), (1, 0));

    let plain = label_propagation(&store, ReadView::latest(), 100).unwrap();
    let keyed = label_propagation_in_order(&store, ReadView::latest(), &order, 100).unwrap();
    assert_eq!((plain[&first[0]], plain[&second[0]]), (0, 1));
    assert_eq!((keyed[&first[0]], keyed[&second[0]]), (1, 0));
}
