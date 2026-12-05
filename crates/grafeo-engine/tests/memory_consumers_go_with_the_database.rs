//! The buffer manager holds the database's memory consumers weakly, and the database owns them
//! (Lessons Learned 7): each kind is registered while the database is open, and a drop without
//! any unregistration leaves no one holding the store, its consumers or the buffer manager.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main memory_consumers_go_with_the_database::
//! ```

use std::sync::Arc;

use grafeo_engine::GrafeoDB;

/// The consumers each build registers: the row-group store always, and one per feature.
fn expected_consumers() -> Vec<&'static str> {
    let mut names = vec!["section:LpgStore"];
    if cfg!(feature = "vector-index") {
        names.push("section:VectorStore");
    }
    if cfg!(feature = "text-index") {
        names.push("section:TextIndex");
    }
    if cfg!(feature = "triple-store") {
        names.push("section:RdfStore");
    }
    if cfg!(feature = "ring-index") {
        names.push("section:RdfRing");
    }
    if cfg!(feature = "cdc") {
        names.push("cdc_log");
    }
    names
}

#[test]
fn the_database_owns_its_memory_consumers_and_they_go_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(dir.path().join("consumers.grafeo")).unwrap();
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    #[expect(
        deprecated,
        reason = "the buffer manager, held weakly, shows its consumers went"
    )]
    let manager = db.buffer_manager();
    let registered: Vec<String> = manager
        .consumer_stats()
        .into_iter()
        .map(|stats| stats.name)
        .collect();
    for name in expected_consumers() {
        assert!(
            registered.iter().any(|registered| registered == name),
            "{name} is registered while the database is open: {registered:?}"
        );
    }
    let held = manager;
    let manager = Arc::downgrade(&held);
    drop(held);
    #[expect(deprecated, reason = "the store, held weakly, shows who else holds it")]
    let store = Arc::downgrade(&db.store().unwrap());

    drop(db);
    assert!(store.upgrade().is_none(), "something holds the store");
    assert!(
        manager.upgrade().is_none(),
        "something holds the buffer manager, through a consumer's grant"
    );
}

/// Once each kind holds data, the buffer manager reaches its consumer alive and reporting
/// bytes: a consumer only the registry held would be dead at once, and stop freeing under
/// pressure without a word. The ring reports nothing until a ring is built, so it is only
/// listed.
#[test]
fn every_consumer_holding_data_reports_its_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(dir.path().join("reporting.grafeo")).unwrap();
    if cfg!(feature = "cdc") {
        db.set_cdc(true).unwrap();
    }
    db.execute(
        "INSERT (:Doc {name: 'Richard', body: 'pied piper compression', emb: vector([1.0, 0.0, 0.0])}), \
         (:Doc {name: 'Gilfoyle', body: 'son of anton', emb: vector([0.0, 1.0, 0.0])})",
    )
    .unwrap();
    #[cfg(feature = "vector-index")]
    db.create_vector_index("Doc", "emb", Some(3), None, None, None, None)
        .unwrap();
    #[cfg(feature = "text-index")]
    db.create_text_index("Doc", "body").unwrap();
    #[cfg(all(feature = "triple-store", feature = "sparql"))]
    db.execute_sparql(
        "INSERT DATA { <http://example.org/hooli> <http://example.org/ceo> \"Gavin Belson\" }",
    )
    .unwrap();
    #[expect(deprecated, reason = "the buffer manager lists its consumers")]
    let stats = db.buffer_manager().consumer_stats();
    for name in expected_consumers() {
        let Some(consumer) = stats.iter().find(|stats| stats.name == name) else {
            panic!("{name} is not reached: {stats:?}");
        };
        let reports_nothing_yet =
            name == "section:RdfRing" || (name == "section:RdfStore" && !cfg!(feature = "sparql"));
        assert!(
            reports_nothing_yet || consumer.usage_bytes > 0,
            "{name} holds data and reports no bytes: {stats:?}"
        );
    }
    db.close().unwrap();
}

/// A named graph has no consumer of its own (the root's reach it through the root), so
/// dropping it while the database stays open frees its store.
#[test]
fn a_dropped_graph_frees_its_store_while_the_database_is_open() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(dir.path().join("graphs.grafeo")).unwrap();
    assert!(db.create_graph("hooli").unwrap());
    db.execute("USE hooli INSERT (:Company {name: 'Hooli'})")
        .unwrap();
    #[expect(
        deprecated,
        reason = "the graph's store, held weakly, shows who else holds it"
    )]
    let graph = Arc::downgrade(
        &db.store()
            .unwrap()
            .graph("hooli")
            .expect("the graph's store"),
    );
    assert!(graph.upgrade().is_some());
    assert!(db.drop_graph("hooli").unwrap());
    db.gc();
    assert!(
        graph.upgrade().is_none(),
        "something holds the dropped graph's store"
    );
    db.close().unwrap();
}
