//! A write through the deprecated `GrafeoDB::store()` skips the WAL, transactions and change
//! capture, and the database's reads see it from the database's next commit on: a value and an
//! indexed vector, read by a query and found by a vector search.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main store_writes_publish_at_the_next_commit::
//! ```

use std::sync::Arc;

use grafeo_common::types::{NodeId, Value};
use grafeo_engine::GrafeoDB;

/// The id of the node `query` returns as `n`.
fn node(db: &GrafeoDB, query: &str) -> NodeId {
    let Value::Int64(id) = db.execute(query).unwrap().rows()[0][0] else {
        panic!("{query}: a node id");
    };
    NodeId::new(u64::try_from(id).unwrap())
}

/// The value `query` returns in its one row.
fn one(db: &GrafeoDB, query: &str) -> Value {
    db.execute(query).unwrap().rows()[0][0].clone()
}

#[test]
fn a_store_write_reads_back_after_the_next_commit() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Company {name: 'Pied Piper', valuation: 1.0})")
        .unwrap();
    let company = node(&db, "MATCH (c:Company) RETURN id(c) AS n");
    #[expect(deprecated, reason = "the store's own writes are what this pins")]
    let store = db.store().unwrap();
    let old = one(&db, "MATCH (c:Company) RETURN c.valuation AS v");
    store.set_node_property(company, "valuation", Value::Float64(2.0));
    assert_eq!(
        one(&db, "MATCH (c:Company) RETURN c.valuation AS v"),
        old,
        "before the next commit, the old value"
    );
    db.execute("INSERT (:Tick)").unwrap();
    assert_eq!(
        one(&db, "MATCH (c:Company) RETURN c.valuation AS v"),
        Value::Float64(2.0),
        "the database's next commit publishes the store's write"
    );
}

#[cfg(feature = "vector-index")]
#[test]
fn a_store_write_of_an_indexed_vector_is_found_after_the_next_commit() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Product {name: 'Son of Anton', emb: vector([0.0, 1.0])})")
        .unwrap();
    db.create_vector_index("Product", "emb", Some(2), None, None, None, None)
        .unwrap();
    let product = node(&db, "MATCH (p:Product) RETURN id(p) AS n");
    let distance = || {
        let found = db
            .vector_search("Product", "emb", &[1.0, 0.0], 1, None, None)
            .unwrap();
        assert_eq!(found.first().map(|(id, _)| *id), Some(product));
        found[0].1
    };
    #[expect(deprecated, reason = "the store's own writes are what this pins")]
    let store = db.store().unwrap();
    store.set_node_property(
        product,
        "emb",
        Value::Vector(Arc::from([1.0_f32, 0.0].as_slice())),
    );
    assert_eq!(
        one(&db, "MATCH (p:Product) RETURN p.emb AS e"),
        Value::Vector(Arc::from([0.0_f32, 1.0].as_slice())),
        "before the next commit, the old value"
    );
    let before = distance();
    assert!(
        before > 0.5,
        "before the next commit, the search finds the old vector: distance {before}"
    );
    db.execute("INSERT (:Tick)").unwrap();
    assert_eq!(
        one(&db, "MATCH (p:Product) RETURN p.emb AS e"),
        Value::Vector(Arc::from([1.0_f32, 0.0].as_slice())),
        "the value reads back"
    );
    let after = distance();
    assert!(
        after.abs() < 1e-6,
        "the search finds the new vector, not the old one: distance {after}"
    );
}
