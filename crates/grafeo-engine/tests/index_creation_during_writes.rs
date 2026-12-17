//! What other threads do while a direct call (`create_vector_index`,
//! `create_text_index` and the two rebuilds) builds its index: commits go on,
//! and the index the call installs holds them.

#![cfg(all(
    feature = "testing-statement-injection",
    feature = "gql",
    feature = "vector-index",
    feature = "text-index"
))]

use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use grafeo_common::testing::commit_hook;
use grafeo_common::types::{NodeId, Value};
use grafeo_common::utils::error::Result;
use grafeo_engine::{Config, GrafeoDB};

/// Runs `create` on this thread and `meanwhile` on another one, once the
/// index is built and before it is installed. `meanwhile` must end then: a
/// build does not hold other work off.
fn create_during<T: 'static>(
    db: &Arc<GrafeoDB>,
    create: impl FnOnce() -> T,
    meanwhile: impl FnOnce(&GrafeoDB) + Send + 'static,
) -> T {
    let (ended, ends) = mpsc::channel();
    let shared = Arc::clone(db);
    commit_hook::after_next_index_build(move || {
        let (done, finished) = mpsc::channel();
        let thread = thread::spawn(move || {
            meanwhile(&shared);
            done.send(()).unwrap();
        });
        let in_time = finished.recv_timeout(Duration::from_secs(60)).is_ok();
        ended.send((in_time, thread)).unwrap();
    });
    let created = create();
    let (in_time, thread) = ends.recv().expect("the call builds an index");
    thread.join().unwrap();
    assert!(in_time, "the work on the other thread waited for the build");
    created
}

/// Runs `statements`, each a commit of its own, and collects what no reader
/// needs after each, as a busy database does on its own.
fn run(db: &GrafeoDB, statements: &[&str]) {
    for statement in statements {
        db.execute(statement).unwrap();
        db.gc();
    }
}

/// No read is left pinned: a restore refuses while one is.
fn assert_no_reader_left(db: &GrafeoDB, what: &str) {
    let snapshot = db.export_snapshot().unwrap();
    db.restore_snapshot(&snapshot)
        .unwrap_or_else(|error| panic!("{what}: {error}"));
}

fn ids(db: &GrafeoDB, nodes: impl IntoIterator<Item = NodeId>) -> Vec<i64> {
    nodes
        .into_iter()
        .map(
            |node| match db.get_node(node).unwrap().unwrap().get_property("id") {
                Some(Value::Int64(id)) => *id,
                other => panic!("node {node:?} has id {other:?}"),
            },
        )
        .collect()
}

/// The ids a vector search for `query` finds, nearest first.
fn nearest(db: &GrafeoDB, query: [f32; 2]) -> Vec<i64> {
    let found = db.vector_search("Doc", "emb", &query, 20, None, None);
    ids(db, found.unwrap().into_iter().map(|(node, _)| node))
}

/// The ids a text search for `query` finds, ascending.
fn matching(db: &GrafeoDB, query: &str) -> Vec<i64> {
    let found = db.text_search("Doc", "body", query, 20, None).unwrap();
    let mut found = ids(db, found.into_iter().map(|(node, _)| node));
    found.sort_unstable();
    found
}

/// Documents with a vector and a text. `WRITES` changes 1, gives 2 the label,
/// deletes 3, leaves 4 alone, takes the properties of 5 and the label of 6,
/// and adds 10.
const DOCUMENTS: &[&str] = &[
    "INSERT (:Doc {id: 1, emb: vector([1.0, 0.0]), body: 'video compression'})",
    "INSERT (:Draft {id: 2, emb: vector([0.6, 0.8]), body: 'graph database'})",
    "INSERT (:Doc {id: 3, emb: vector([0.8, 0.6]), body: 'graph compression'})",
    "INSERT (:Doc {id: 4, emb: vector([-1.0, 0.0]), body: 'video database'})",
    "INSERT (:Doc {id: 5, emb: vector([0.28, 0.96]), body: 'graph compression'})",
    "INSERT (:Doc {id: 6, emb: vector([-0.6, 0.8]), body: 'graph compression'})",
];
const WRITES: &[&str] = &[
    "INSERT (:Doc {id: 10, emb: vector([0.0, 1.0]), body: 'graph storage'})",
    "MATCH (n:Doc {id: 1}) SET n.emb = vector([0.0, -1.0]), n.body = 'graph search'",
    "MATCH (n:Draft {id: 2}) SET n:Doc",
    "MATCH (n:Doc {id: 3}) DETACH DELETE n",
    "MATCH (n:Doc {id: 5}) REMOVE n.emb, n.body",
    "MATCH (n:Doc {id: 6}) REMOVE n:Doc",
];

fn documents() -> Arc<GrafeoDB> {
    documents_in(GrafeoDB::new_in_memory())
}

fn documents_in(db: GrafeoDB) -> Arc<GrafeoDB> {
    for document in DOCUMENTS {
        db.execute(document).unwrap();
    }
    Arc::new(db)
}

fn create_vectors(db: &GrafeoDB, quantization: Option<&str>) -> Result<()> {
    db.create_vector_index("Doc", "emb", Some(2), None, None, None, quantization)
}

/// The searches after `WRITES`, against the expected ids and against an index
/// built fresh on the same data.
fn assert_vectors_follow_the_writes(db: &GrafeoDB, quantization: Option<&str>, what: &str) {
    let searches = |db: &GrafeoDB| {
        [[0.0, 1.0], [0.0, -1.0], [0.6, 0.8], [-0.6, 0.8], [0.8, 0.6]]
            .map(|query| nearest(db, query))
    };
    let found = searches(db);
    assert_eq!(found[0], [10, 2, 4, 1], "{what}");
    assert_eq!(found[1][0], 1, "{what}: the changed vector");
    assert!(db.drop_vector_index("Doc", "emb").unwrap());
    create_vectors(db, quantization).unwrap();
    assert_eq!(found, searches(db), "{what}: as a fresh index finds");
}

fn assert_texts_follow_the_writes(db: &GrafeoDB, what: &str) {
    let searches = |db: &GrafeoDB| {
        ["graph", "video", "compression", "database"].map(|query| matching(db, query))
    };
    let found = searches(db);
    assert_eq!(found[0], [1, 2, 10], "{what}");
    assert_eq!(found[1], [4], "{what}: the replaced text is gone");
    assert!(found[2].is_empty(), "{what}: {:?}", found[2]);
    assert!(db.drop_text_index("Doc", "body").unwrap());
    db.create_text_index("Doc", "body").unwrap();
    assert_eq!(found, searches(db), "{what}: as a fresh index finds");
}

#[test]
fn a_created_vector_index_holds_what_commits_meanwhile() {
    for quantization in [None, Some("scalar")] {
        let db = documents();
        let create = || create_vectors(&db, quantization);
        create_during(&db, create, |db| run(db, WRITES)).unwrap();
        assert_vectors_follow_the_writes(&db, quantization, &format!("created, {quantization:?}"));
        assert_no_reader_left(&db, "after a creation");
    }
}

#[test]
fn a_rebuilt_vector_index_holds_what_commits_meanwhile() {
    for quantization in [None, Some("scalar")] {
        let db = documents();
        create_vectors(&db, quantization).unwrap();
        let rebuild = || db.rebuild_vector_index("Doc", "emb");
        create_during(&db, rebuild, |db| run(db, WRITES)).unwrap();
        assert_vectors_follow_the_writes(&db, quantization, &format!("rebuilt, {quantization:?}"));
        assert_no_reader_left(&db, "after a rebuild");
    }
}

#[test]
fn a_created_text_index_holds_what_commits_meanwhile() {
    let db = documents();
    let create = || db.create_text_index("Doc", "body");
    create_during(&db, create, |db| run(db, WRITES)).unwrap();
    assert_texts_follow_the_writes(&db, "created");
    assert_no_reader_left(&db, "after a creation");
}

#[test]
fn a_rebuilt_text_index_holds_what_commits_meanwhile() {
    let db = documents();
    db.create_text_index("Doc", "body").unwrap();
    let rebuild = || db.rebuild_text_index("Doc", "body");
    create_during(&db, rebuild, |db| run(db, WRITES)).unwrap();
    assert_texts_follow_the_writes(&db, "rebuilt");
    assert_no_reader_left(&db, "after a rebuild");
}

/// What an open transaction wrote before the creation is found once it
/// commits after it, and not before.
#[test]
fn a_transaction_open_across_the_creation_is_found_once_it_commits() {
    let db = documents();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.execute(WRITES[0]).unwrap();
    let nothing: &[&str] = &[];
    create_during(
        &db,
        || create_vectors(&db, None),
        move |db| run(db, nothing),
    )
    .unwrap();
    create_during(
        &db,
        || db.create_text_index("Doc", "body"),
        move |db| run(db, nothing),
    )
    .unwrap();
    assert_eq!(nearest(&db, [0.0, 1.0]), [5, 6, 3, 1, 4]);
    assert_eq!(matching(&db, "storage"), [0i64; 0]);
    session.commit().unwrap();
    assert_eq!(nearest(&db, [0.0, 1.0]), [10, 5, 6, 3, 1, 4]);
    assert_eq!(matching(&db, "storage"), [10]);
}

/// The limit on what open transactions may keep does not end the build's
/// hold on the versions it needs: 20 rewrites of 64 KiB during the build pass
/// the 1 MiB minimum.
#[test]
fn a_write_past_the_snapshot_retention_limit_is_found() {
    let config = Config::in_memory().with_snapshot_retention_limit(1 << 20);
    let db = documents_in(GrafeoDB::with_config(config).unwrap());
    create_during(
        &db,
        || create_vectors(&db, None),
        |db| {
            run(db, WRITES);
            db.execute("INSERT (:Note {id: 1})").unwrap();
            let text = "x".repeat(64 * 1024);
            for _ in 0..20 {
                db.execute(&format!("MATCH (n:Note {{id: 1}}) SET n.text = '{text}'"))
                    .unwrap();
            }
        },
    )
    .unwrap();
    assert_vectors_follow_the_writes(&db, None, "past the limit");
}

/// A vector the index cannot take refuses the creation when it commits
/// during the build too, as it does when it is there before.
#[test]
fn a_vector_of_another_size_committed_meanwhile_refuses_the_creation() {
    const WRONG: &[&str] = &["INSERT (:Doc {id: 11, emb: vector([1.0, 0.0, 0.0])})"];
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("sizes.grafeo");
    let db = documents_in(GrafeoDB::open(&path).unwrap());
    let error = create_during(&db, || create_vectors(&db, None), |db| run(db, WRONG)).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Vector dimension mismatch: expected 2, found 3 on node"),
        "{error}"
    );
    assert!(db.list_indexes().is_empty(), "{:?}", db.list_indexes());
    assert_no_reader_left(&db, "after a refused creation");
    db.execute("MATCH (n:Doc {id: 11}) DELETE n").unwrap();
    drop(db);
    let db = GrafeoDB::open(&path).unwrap();
    assert!(db.list_indexes().is_empty(), "{:?}", db.list_indexes());
    create_vectors(&db, None).unwrap();
}

/// Runs both creations on the named graph `archive` while `meanwhile` drops
/// it: each fails as on a graph that is not there, logs nothing, and leaves
/// the database working.
fn refused_for_a_lost_graph(meanwhile: &'static [&'static str]) {
    for kind in ["vector", "text"] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("graphs.grafeo");
        let db = GrafeoDB::open(&path).unwrap();
        assert!(db.create_graph("archive").unwrap());
        db.set_current_graph(Some("archive")).unwrap();
        let db = documents_in(db);
        let create = || match kind {
            "vector" => create_vectors(&db, None),
            _ => db.create_text_index("Doc", "body"),
        };
        let during = move |db: &GrafeoDB| {
            let session = db.session();
            for statement in meanwhile {
                session.execute(statement).unwrap();
            }
            db.gc();
        };
        let error = create_during(&db, create, during).unwrap_err();
        assert!(
            error.to_string().contains("Graph 'archive' does not exist"),
            "{kind}: {error}"
        );
        db.set_current_graph(None).unwrap();
        db.execute("INSERT (:Doc {id: 12})").unwrap();
        assert_no_reader_left(&db, kind);
        drop(db);
        let db = GrafeoDB::open(&path).unwrap();
        for graph in [None, Some("archive")] {
            if graph.is_some_and(|name| !db.list_graphs().iter().any(|graph| graph == name)) {
                continue;
            }
            db.set_current_graph(graph).unwrap();
            assert!(db.list_indexes().is_empty(), "{kind}, {graph:?}");
        }
    }
}

#[test]
fn a_graph_dropped_meanwhile_refuses_the_creation() {
    refused_for_a_lost_graph(&["DROP GRAPH archive"]);
}

#[test]
fn a_graph_dropped_and_made_again_meanwhile_refuses_the_creation() {
    refused_for_a_lost_graph(&["DROP GRAPH archive", "CREATE GRAPH archive"]);
}

/// A restore beside a build is refused as beside any open read, and the
/// creation goes on.
#[test]
fn a_snapshot_restored_meanwhile_is_refused() {
    let db = documents();
    let snapshot = GrafeoDB::new_in_memory().export_snapshot().unwrap();
    let restore = move |db: &GrafeoDB| {
        let error = db.restore_snapshot(&snapshot).unwrap_err();
        assert!(error.to_string().contains("GRAFEO-T004"), "{error}");
    };
    create_during(&db, || create_vectors(&db, None), restore.clone()).unwrap();
    create_during(&db, || db.create_text_index("Doc", "body"), restore).unwrap();
    assert_eq!(nearest(&db, [0.0, 1.0]), [5, 6, 3, 1, 4]);
    assert_eq!(matching(&db, "video"), [1, 4]);
}

// ---------------------------------------------------------------------------
// Lists written during a creation: the index takes them as vectors
// ---------------------------------------------------------------------------

const LIST: &str = "INSERT (:Doc {id: 20, emb: [0.0, 1.0]})";

fn create_vectors_by_statement(db: &GrafeoDB) -> Result<()> {
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'cosine'")
        .map(drop)
}

/// Runs `create` on this thread and `meanwhile` on another one once `create`
/// has converted its first list, which is after it looked for lists.
fn create_after_the_conversion<T>(
    db: &Arc<GrafeoDB>,
    create: impl FnOnce() -> T,
    meanwhile: impl FnOnce(&GrafeoDB) + Send + 'static,
) -> T {
    let shared = Arc::clone(db);
    let (ran, runs) = mpsc::channel();
    commit_hook::after_next_data_write(move || {
        thread::spawn(move || meanwhile(&shared)).join().unwrap();
        ran.send(()).unwrap();
        Ok(())
    });
    let created = create();
    runs.try_recv().expect("the call converts a list");
    created
}

fn assert_the_list_is_a_vector(db: &GrafeoDB, what: &str) {
    assert_eq!(nearest(db, [0.0, 1.0])[0], 20, "{what}");
    let stored = db
        .execute("MATCH (n:Doc {id: 20}) RETURN n.emb")
        .unwrap()
        .rows()[0][0]
        .clone();
    assert_eq!(stored, Value::Vector(vec![0.0, 1.0].into()), "{what}");
}

#[test]
fn a_list_written_during_the_build_is_stored_as_a_vector() {
    for rebuild in [false, true] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("lists.grafeo");
        let db = documents_in(GrafeoDB::open(&path).unwrap());
        // The index of a rebuild takes a list as a vector when it is written,
        // so only one dropped for the rebuild leaves a list: as a creation.
        if rebuild {
            create_vectors(&db, None).unwrap();
        }
        let create = || {
            if rebuild {
                db.rebuild_vector_index("Doc", "emb")
            } else {
                create_vectors(&db, None)
            }
        };
        create_during(&db, create, |db| run(db, &[LIST])).unwrap();
        assert_the_list_is_a_vector(&db, &format!("rebuild: {rebuild}"));
        assert_no_reader_left(&db, "after the conversion");
        drop(db);
        let db = GrafeoDB::open(&path).unwrap();
        assert_the_list_is_a_vector(&db, &format!("rebuild: {rebuild}, reopened"));
    }
}

#[test]
fn a_list_written_after_the_conversion_is_stored_as_a_vector() {
    let creations: [(&str, fn(&GrafeoDB) -> Result<()>); 2] = [
        ("call", |db| create_vectors(db, None)),
        ("statement", create_vectors_by_statement),
    ];
    for (what, create) in creations {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("lists.grafeo");
        let db = documents_in(GrafeoDB::open(&path).unwrap());
        db.execute("INSERT (:Doc {id: 21, emb: [0.0, -1.0]})")
            .unwrap();
        create_after_the_conversion(&db, || create(&db), |db| run(db, &[LIST])).unwrap();
        assert_the_list_is_a_vector(&db, what);
        drop(db);
        assert_the_list_is_a_vector(&GrafeoDB::open(&path).unwrap(), what);
    }
}

/// A list the index cannot take refuses the creation when it comes during
/// the build too, as it does when it is there before.
#[test]
fn a_list_the_index_cannot_take_written_meanwhile_refuses_the_creation() {
    for (list, reason) in [
        ("[1.0, 0.0, 0.0]", "expected 2, found 3"),
        ("[1.0, 'x']", "takes a list of numbers"),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("lists.grafeo");
        let db = documents_in(GrafeoDB::open(&path).unwrap());
        let write = format!("INSERT (:Doc {{id: 20, emb: {list}}})");
        let error = create_during(
            &db,
            || create_vectors(&db, None),
            move |db| run(db, &[write.as_str()]),
        )
        .unwrap_err();
        assert!(error.to_string().contains(reason), "{list}: {error}");
        assert!(db.list_indexes().is_empty(), "{list}");
        assert_no_reader_left(&db, list);
        drop(db);
        let db = GrafeoDB::open(&path).unwrap();
        assert!(db.list_indexes().is_empty(), "{list}: reopened");
    }
}

/// The list's node is in an open transaction's writes: the call reports the
/// conflict and what finishes the work, and the index is in.
#[test]
fn a_list_an_open_transaction_holds_is_left_to_a_rebuild() {
    let db = documents();
    let (opened, opens) = mpsc::channel();
    let shared = Arc::clone(&db);
    let error = create_during(
        &db,
        || create_vectors(&db, None),
        move |db| {
            run(db, &[LIST]);
            let mut session = shared.session();
            session.begin_transaction().unwrap();
            session
                .execute("MATCH (n:Doc {id: 20}) SET n.body = 'held'")
                .unwrap();
            opened.send(session).unwrap();
        },
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("GRAFEO-T001"), "{error}");
    assert!(error.contains("rebuild_vector_index"), "{error}");
    assert_eq!(db.list_indexes().len(), 1, "the index is in");
    opens.recv().unwrap().commit().unwrap();
    db.rebuild_vector_index("Doc", "emb").unwrap();
    assert_the_list_is_a_vector(&db, "after the rebuild");
}
