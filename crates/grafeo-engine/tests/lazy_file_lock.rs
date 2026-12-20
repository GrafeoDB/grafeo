//! #713, patch 1: what reads a database's file lazily holds the file's lock. A snapshot or a
//! `store()` clone held past a drop or `close()` of its database, the node and edge iterators
//! held past `close()` (they borrow the database), and a session, a stream or a time-travel view
//! held past a drop, keep the file locked, so a second open fails as locked until they drop, and
//! they read on through the file (a write through a session held past a drop fails with
//! `GRAFEO-T007`).
//! A session held past `close()` lets go of the file: `close()` closes it with its database, its
//! calls fail with `GRAFEO-T007` and a second open succeeds. What holds nothing lazily (an
//! in-memory copy) blocks nothing.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main lazy_file_lock::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "grafeo-file",
    feature = "testing-residency"
))]

use std::path::{Path, PathBuf};

use grafeo_common::types::{ReadView, Value};
use grafeo_core::graph::GraphStore;
use grafeo_core::graph::rowgroup::RowGroupStore;
use grafeo_engine::GrafeoDB;

/// The names the fixture holds, sorted.
const NAMES: [&str; 3] = ["Alix", "Gus", "Mia"];

/// A closed database of three Persons, Alix knowing Gus, at `dir`.
fn fixture(dir: &Path) -> PathBuf {
    let path = dir.join("held.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    db.execute("INSERT (:Person {name: 'Alix'}), (:Person {name: 'Gus'}), (:Person {name: 'Mia'})")
        .unwrap();
    db.execute(
        "MATCH (a:Person {name: 'Alix'}), (g:Person {name: 'Gus'}) INSERT (a)-[:KNOWS]->(g)",
    )
    .unwrap();
    db.close().unwrap();
    path
}

/// A second open of `path` fails as locked.
fn assert_locked(path: &Path, held: &str) {
    match GrafeoDB::open(path) {
        Ok(_) => panic!("{held}: a second open succeeded"),
        Err(error) => assert!(error.to_string().contains("locked"), "{held}: {error}"),
    }
}

/// No part is in memory: the open left them on file, so the next read goes through it.
fn assert_on_file(store: &RowGroupStore) {
    let parts = store.part_refs();
    assert!(
        !parts.is_empty() && parts.iter().all(|part| !part.resident),
        "{parts:?}"
    );
}

/// The names in `rows`, sorted.
fn names_of(rows: &[Vec<Value>]) -> Vec<String> {
    let mut names: Vec<String> = rows
        .iter()
        .map(|row| match &row[0] {
            Value::String(name) => name.to_string(),
            other => panic!("a name, got {other:?}"),
        })
        .collect();
    names.sort();
    names
}

/// The fixture reopens once nothing holds it, with its data.
fn assert_reopens(path: &Path) {
    let db = GrafeoDB::open(path).expect("nothing holds the file");
    let result = db.execute("MATCH (p:Person) RETURN p.name").unwrap();
    assert_eq!(names_of(result.rows()), NAMES);
    db.close().unwrap();
}

const NAMES_QUERY: &str = "MATCH (p:Person) RETURN p.name";

#[test]
fn a_held_session_keeps_the_file_locked_past_a_drop() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    let store = db.store().unwrap();
    drop(db);
    assert_locked(&path, "a session and a store");
    assert_on_file(&store);
    drop(store);
    assert_locked(&path, "a session");

    let read = session.execute(NAMES_QUERY).unwrap();
    assert_eq!(names_of(read.rows()), NAMES, "a cold read through the file");
    let error = session
        .execute("INSERT (:Person {name: 'Vincent'})")
        .expect_err("a write after the drop");
    assert_eq!(error.error_code().as_str(), "GRAFEO-T007", "{error}");
    assert_locked(&path, "a session after its refused write");

    drop(session);
    assert_reopens(&path);
}

#[test]
fn a_held_snapshot_keeps_the_file_locked_past_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    let snapshot = db.snapshot().unwrap();
    let shared = snapshot.shared();
    let view = snapshot.view();
    drop(snapshot);
    db.close().unwrap();
    assert_on_file(&store);
    drop(store);
    assert_locked(&path, "a snapshot's store");

    let mut names: Vec<String> = shared
        .nodes_by_label("Person", view)
        .unwrap()
        .into_iter()
        .map(|id| match shared.node_property(id, "name", view).unwrap() {
            Some(Value::String(name)) => name.to_string(),
            other => panic!("a name, got {other:?}"),
        })
        .collect();
    names.sort();
    assert_eq!(names, NAMES, "a cold read through the file");

    drop(shared);
    drop(db);
    assert_reopens(&path);
}

#[test]
fn a_held_store_keeps_the_file_locked_past_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    db.close().unwrap();
    assert_locked(&path, "a store");
    assert_on_file(&store);
    let persons = store.nodes_by_label("Person", ReadView::latest()).unwrap();
    assert_eq!(persons.len(), NAMES.len(), "a cold read through the file");
    assert_locked(&path, "a store after its read");

    drop(store);
    drop(db);
    assert_reopens(&path);
}

/// A session held past `close()` lets go of the file: `close()` closes it with its database, so
/// its calls fail with `GRAFEO-T007` and a second open succeeds while it is still held, also after
/// it read through the file before the close.
#[test]
fn a_session_held_past_close_lets_go_of_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    let store = db.store().unwrap();
    assert_on_file(&store);
    drop(store);
    let read = session.execute(NAMES_QUERY).unwrap();
    assert_eq!(names_of(read.rows()), NAMES, "a cold read through the file");
    db.close().unwrap();

    let error = session
        .execute(NAMES_QUERY)
        .expect_err("a read after close()");
    assert_eq!(error.error_code().as_str(), "GRAFEO-T007", "{error}");
    let error = session
        .execute("INSERT (:Person {name: 'Vincent'})")
        .expect_err("a write after close()");
    assert_eq!(error.error_code().as_str(), "GRAFEO-T007", "{error}");
    assert_reopens(&path);
    let error = session
        .execute(NAMES_QUERY)
        .expect_err("a read after the reopen closed");
    assert_eq!(error.error_code().as_str(), "GRAFEO-T007", "{error}");

    drop(session);
    drop(db);
}

/// A stream not read to its end and a time-travel view, each held alone past a drop of their
/// database, read on through the file and keep it locked until they drop.
#[test]
fn a_held_stream_or_view_keeps_the_file_locked_past_a_drop() {
    type ReadOn = Box<dyn FnOnce() -> Vec<String>>;
    let holders: [(&str, fn(&GrafeoDB) -> ReadOn); 2] = [
        ("a stream", |db| {
            let session = db.session();
            let stream = session.execute_streaming_owned(NAMES_QUERY).unwrap();
            Box::new(move || names_of(stream.collect().unwrap().rows()))
        }),
        ("a view", |db| {
            let view = db.as_of(db.current_epoch()).unwrap();
            Box::new(move || names_of(view.execute(NAMES_QUERY).unwrap().rows()))
        }),
    ];
    for (held, hold) in holders {
        let dir = tempfile::tempdir().unwrap();
        let path = fixture(dir.path());
        let db = GrafeoDB::open(&path).unwrap();
        let store = db.store().unwrap();
        assert_on_file(&store);
        drop(store);
        let read_on = hold(&db);
        drop(db);
        assert_locked(&path, held);

        assert_eq!(read_on(), NAMES, "{held}: a cold read through the file");
        assert_reopens(&path);
    }
}

/// The iterators of `iter_nodes()` and `iter_edges()`, held past `close()`, read on through the
/// file and keep it locked until they drop.
#[test]
fn held_iterators_keep_the_file_locked_past_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    assert_on_file(&store);
    drop(store);
    let nodes = db.iter_nodes().unwrap();
    let edges = db.iter_edges().unwrap();
    db.close().unwrap();
    assert_locked(&path, "the iterators");

    assert_eq!(nodes.count(), NAMES.len(), "a cold read through the file");
    assert_locked(&path, "the edge iterator");
    assert_eq!(
        edges.count(),
        1,
        "a cold read of the edges through the file"
    );
    assert_reopens(&path);
    drop(db);
}

/// An in-memory copy holds nothing of the file: held past `close()`, with a session of its own,
/// it blocks nothing.
#[test]
fn an_in_memory_copy_held_past_close_blocks_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let copy = db.to_memory().unwrap();
    let session = copy.session();
    db.close().unwrap();
    assert_reopens(&path);
    let read = session.execute(NAMES_QUERY).unwrap();
    assert_eq!(names_of(read.rows()), NAMES, "the copy reads on");
}
