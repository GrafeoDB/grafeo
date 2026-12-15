//! A database that keeps history opens again after a deleted row left that history.
//!
//! An edge is in three places of a file: its own row group, and the edge lists in the row groups of
//! its two ends. A checkpoint inside the window writes a deleted edge to all three, as history. A
//! later one, with the window past the delete, writes only the row groups that changed since, and
//! the three must still agree on the edge: an open refuses a file where they don't.
//!
//! The start of the history moves when time passes, when the setting changes and when the history
//! gets larger than its limit. Each case deletes something, checkpoints, moves the start, writes
//! something else and closes. The oracle is the same statements on a database in memory.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main history_window_passes::
//! ```

#![cfg(all(feature = "gql", feature = "wal", feature = "grafeo-file"))]

use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(feature = "testing-crash-injection")]
use grafeo_common::testing::crash::with_failure_at_point;

use grafeo_engine::{Config, GrafeoDB, HistoryRetention};

/// Long enough for one statement and the close after it, on a busy machine.
const WINDOW: Duration = Duration::from_secs(2);

/// Waits until every delete so far is out of the window.
fn let_the_window_pass() {
    std::thread::sleep(WINDOW + Duration::from_millis(500));
}

fn create(path: &Path, incoming: bool) -> GrafeoDB {
    let config =
        Config::persistent(path).with_history_retention(HistoryRetention::Duration(WINDOW));
    GrafeoDB::with_config(if incoming {
        config
    } else {
        config.without_backward_edges()
    })
    .unwrap()
}

fn execute(db: &GrafeoDB, statement: &str) {
    db.execute(statement)
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
}

/// Developer `i` starred project `i`, and developer 10 also themselves.
const STARS: [&str; 2] = [
    "UNWIND range(1, 50) AS i \
     INSERT (:Dev {id: i})-[:STARRED {id: i}]->(:Project {id: i}), (:Repo {id: i})",
    "MATCH (d:Dev {id: 10}) INSERT (d)-[:STARRED {id: 99}]->(d)",
];

/// Every node, and every edge from its start and from its end.
fn reads(db: &GrafeoDB) -> Vec<String> {
    [
        "MATCH (n) RETURN labels(n)[0] AS l, n.id AS id, n.name AS name ORDER BY l, id",
        "MATCH (a)-[x:STARRED]->(b) RETURN x.id AS x, x.stars AS s, a.id AS a, b.id AS b \
         ORDER BY x, a, b",
        "MATCH (b)<-[x:STARRED]-(a) RETURN x.id AS x, x.stars AS s, a.id AS a, b.id AS b \
         ORDER BY x, a, b",
    ]
    .iter()
    .map(|statement| {
        let result = db
            .execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
        format!("{statement}: {:?}", result.rows())
    })
    .collect()
}

/// A database whose delete is in a checkpoint's image as history, and the same in memory.
struct Deleted {
    name: String,
    path: PathBuf,
    db: GrafeoDB,
    memory: GrafeoDB,
    /// What is written once the window passed the delete.
    then: Vec<&'static str>,
}

impl Deleted {
    fn new(
        dir: &Path,
        incoming: bool,
        before: &[&str],
        (name, deletes): (&str, &[&str]),
        (then_name, then): (&str, &[&'static str]),
    ) -> Self {
        let name = format!("{name} deleted, {then_name}, incoming edges {incoming}");
        let path = dir.join(format!("{}.grafeo", name.replace([' ', ','], "-")));
        let (db, memory) = (create(&path, incoming), GrafeoDB::new_in_memory());
        for db in [&db, &memory] {
            for statement in before {
                execute(db, statement);
            }
        }
        db.wal_checkpoint().unwrap();
        for delete in deletes {
            execute(&db, delete);
            execute(&memory, delete);
        }
        db.wal_checkpoint().unwrap();
        Self {
            name,
            path,
            db,
            memory,
            then: then.to_vec(),
        }
    }

    /// Writes, closes and opens again, twice; what went wrong, if anything.
    fn finish(self) -> Option<String> {
        for statement in &self.then {
            execute(&self.db, statement);
            execute(&self.memory, statement);
        }
        let expected = reads(&self.memory);
        let mut db = self.db;
        for open in ["first", "second"] {
            if let Err(error) = db.close() {
                return Some(format!("{}: the {open} close: {error}", self.name));
            }
            drop(db);
            db = match GrafeoDB::open(&self.path) {
                Ok(db) => db,
                Err(error) => return Some(format!("{}: the {open} open: {error}", self.name)),
            };
            for (got, want) in reads(&db).iter().zip(&expected) {
                if got != want {
                    return Some(format!(
                        "{}: after the {open} open\n got {got}\nwant {want}",
                        self.name
                    ));
                }
            }
            execute(&db, "INSERT (:Other)");
            execute(&db, "MATCH (o:Other) DELETE o");
        }
        db.close().unwrap();
        None
    }
}

#[track_caller]
fn assert_none_failed(cases: Vec<Deleted>) {
    let count = cases.len();
    let_the_window_pass();
    let failed: Vec<String> = cases.into_iter().filter_map(Deleted::finish).collect();
    assert!(
        failed.is_empty(),
        "{} of {count} cases:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

const DELETE_EDGE: &str = "MATCH ()-[x:STARRED {id: 11}]->() DELETE x";
const SET_NODE: &str = "MATCH (d:Dev {id: 3}) SET d.name = 'Gilfoyle'";
const SET_EDGE: &str = "MATCH ()-[x:STARRED {id: 3}]->() SET x.stars = 5";

/// What is written after the window passed, and nothing.
const THEN: [(&str, &[&str]); 7] = [
    ("nothing after", &[]),
    ("a node set", &[SET_NODE]),
    ("an edge set", &[SET_EDGE]),
    ("a node and an edge set", &[SET_NODE, SET_EDGE]),
    ("a node created", &["INSERT (:Dev {id: 51})"]),
    (
        "an edge created",
        &["MATCH (d:Dev {id: 3}), (p:Project {id: 4}) INSERT (d)-[:STARRED {id: 51}]->(p)"],
    ),
    (
        "another edge deleted",
        &["MATCH ()-[x:STARRED {id: 20}]->() DELETE x"],
    ),
];

/// Every kind of delete, with every kind of write after it.
#[test]
fn a_file_opens_after_a_delete_left_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let deletes: [(&str, &[&str]); 7] = [
        ("an edge", &[DELETE_EDGE]),
        ("every edge", &["MATCH ()-[x:STARRED]->() DELETE x"]),
        (
            "a self-loop",
            &["MATCH ()-[x:STARRED {id: 99}]->() DELETE x"],
        ),
        ("a start node", &["MATCH (d:Dev {id: 10}) DETACH DELETE d"]),
        (
            "an end node",
            &["MATCH (p:Project {id: 10}) DETACH DELETE p"],
        ),
        (
            "a node without edges",
            &["MATCH (r:Repo {id: 10}) DELETE r"],
        ),
        (
            "an edge of the same window",
            &[
                "MATCH (d:Dev {id: 5}), (p:Project {id: 9}) INSERT (d)-[:STARRED {id: 60}]->(p)",
                "MATCH ()-[x:STARRED {id: 60}]->() DELETE x",
            ],
        ),
    ];
    let mut cases = Vec::new();
    for delete in deletes {
        for then in THEN {
            for incoming in [true, false] {
                cases.push(Deleted::new(dir.path(), incoming, &STARS, delete, then));
            }
        }
    }
    assert_none_failed(cases);
}

/// The two ends of the deleted edge are in two row groups, so a write changes the group of one end,
/// and the other end's stays as the older image has it.
#[test]
fn a_file_opens_when_one_end_is_in_a_group_that_did_not_change() {
    let dir = tempfile::tempdir().unwrap();
    // A row group holds 122,880 rows: the developers fill the first one.
    let before = [
        "UNWIND range(1, 122880) AS i INSERT (:Dev {id: i})",
        "UNWIND range(1, 50) AS i INSERT (:Project {id: i})",
        "MATCH (d:Dev), (p:Project) WHERE d.id = p.id INSERT (d)-[:STARRED {id: p.id}]->(p)",
    ];
    let delete: (&str, &[&str]) = ("an edge", &[DELETE_EDGE]);
    let then: [(&str, &[&str]); 3] = [
        ("a node set in the group of its start", &[SET_NODE]),
        (
            "a node set in the group of its end",
            &["MATCH (p:Project {id: 3}) SET p.name = 'Pied Piper'"],
        ),
        ("an edge set", &[SET_EDGE]),
    ];
    let cases = then
        .map(|then| Deleted::new(dir.path(), true, &before, delete, then))
        .into_iter()
        .collect();
    assert_none_failed(cases);
}

/// A delete still inside the window stays readable at an epoch before it, after a reopen, when an
/// older one has left the window.
#[test]
fn a_delete_inside_the_window_is_still_history_after_an_older_one_left() {
    let dir = tempfile::tempdir().unwrap();
    for (name, statement) in [("node", SET_NODE), ("edge", SET_EDGE)] {
        let path = dir.path().join(format!("{name}.grafeo"));
        let db = create(&path, true);
        for statement in STARS {
            execute(&db, statement);
        }
        execute(&db, DELETE_EDGE);
        db.wal_checkpoint().unwrap();
        let_the_window_pass();
        execute(&db, "INSERT (:Other)");
        let epoch = db.current_epoch();
        execute(&db, "MATCH ()-[x:STARRED {id: 20}]->() DELETE x");
        execute(&db, statement);
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap_or_else(|error| panic!("a {name} set: {error}"));
        for direction in ["MATCH ()-[x:STARRED]->()", "MATCH ()<-[x:STARRED]-()"] {
            let read =
                format!("{direction} WHERE x.id IN [11, 20, 21] RETURN x.id AS x ORDER BY x");
            let then = db.execute_at_epoch(&read, epoch).unwrap();
            let now = db.execute(&read).unwrap();
            assert_eq!(
                (format!("{:?}", then.rows()), format!("{:?}", now.rows())),
                (
                    "[[Int64(20)], [Int64(21)]]".to_string(),
                    "[[Int64(21)]]".to_string()
                ),
                "a {name} set, {direction}"
            );
        }
        db.close().unwrap();
    }
}

/// The history setting changes between two opens. The rows are older than the history, so their row
/// groups have none of their own.
#[test]
fn a_file_opens_after_its_history_setting_changed() {
    let dir = tempfile::tempdir().unwrap();
    let window = HistoryRetention::Duration(WINDOW);
    let open = |path: &Path, history: HistoryRetention| {
        GrafeoDB::with_config(Config::persistent(path).with_history_retention(history))
    };
    let mut cases = Vec::new();
    for first in [HistoryRetention::Forever, window] {
        for second in [HistoryRetention::Forever, window, HistoryRetention::Off] {
            for then in [&[][..], &[SET_NODE], &[SET_EDGE]] {
                let path = dir.path().join(format!("{}.grafeo", cases.len()));
                let db = open(&path, HistoryRetention::Off).unwrap();
                for statement in STARS {
                    execute(&db, statement);
                }
                db.close().unwrap();
                drop(db);
                let db = open(&path, first).unwrap();
                execute(&db, DELETE_EDGE);
                db.close().unwrap();
                cases.push((
                    format!("{first:?} to {second:?}, then {then:?}"),
                    path,
                    second,
                    then,
                ));
            }
        }
    }
    let_the_window_pass();
    let count = cases.len();
    let mut failed = Vec::new();
    for (name, path, second, then) in cases {
        let db = open(&path, second).unwrap();
        for statement in then {
            execute(&db, statement);
        }
        db.wal_checkpoint().unwrap();
        let want = reads(&db);
        db.close().unwrap();
        drop(db);
        match GrafeoDB::open(&path) {
            Ok(db) => {
                if reads(&db) != want {
                    failed.push(format!("{name}: other rows after the open"));
                }
            }
            Err(error) => failed.push(format!("{name}: {error}")),
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {count} cases:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

/// The history gets larger than its limit, which moves its start past the delete, by writes to
/// nodes only and to edges only.
#[test]
fn a_file_opens_after_the_history_reached_its_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for (name, target) in [
        ("nodes", "MATCH (x:Dev {id: 3})"),
        ("edges", "MATCH ()-[x:STARRED {id: 3}]->()"),
    ] {
        let path = dir.path().join(format!("{name}.grafeo"));
        let config = Config::persistent(&path)
            .with_history_retention(HistoryRetention::Forever)
            .with_history_retention_limit(64 << 10);
        let db = GrafeoDB::with_config(config).unwrap();
        for statement in STARS {
            execute(&db, statement);
        }
        db.wal_checkpoint().unwrap();
        let before = db.current_epoch();
        execute(&db, DELETE_EDGE);
        db.wal_checkpoint().unwrap();
        db.execute_at_epoch("MATCH (d:Dev) RETURN count(d) AS c", before)
            .expect("the history still reaches the delete");
        for round in 0..40 {
            let text = "middle out compression ".repeat(200);
            execute(&db, &format!("{target} SET x.name = '{round} {text}'"));
        }
        db.gc();
        db.execute_at_epoch("MATCH (d:Dev) RETURN count(d) AS c", before)
            .expect_err("the limit moved the start past the delete");
        let want = reads(&db);
        db.close().unwrap();
        drop(db);
        match GrafeoDB::open(&path) {
            Ok(db) => assert_eq!(reads(&db), want, "{name}"),
            Err(error) => failed.push(format!("{name}: {error}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Changes that delete no row, past the window: a value, a label and a triple lie in one place.
#[test]
fn a_file_opens_after_other_changes_left_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let changes: [(&str, &[&str]); 3] = [
        (
            "values of nodes",
            &[
                "MATCH (d:Dev) SET d.name = 'Dinesh'",
                "MATCH (d:Dev {id: 5}) REMOVE d.name",
            ],
        ),
        (
            "values of edges",
            &[
                "MATCH ()-[x:STARRED]->() SET x.stars = 1",
                "MATCH ()-[x:STARRED {id: 5}]->() REMOVE x.stars",
            ],
        ),
        (
            "labels",
            &[
                "MATCH (d:Dev) SET d:Pinned",
                "MATCH (d:Dev {id: 5}) REMOVE d:Pinned",
            ],
        ),
    ];
    let mut cases = Vec::new();
    for change in changes {
        for then in THEN {
            cases.push(Deleted::new(dir.path(), true, &STARS, change, then));
        }
    }
    assert_none_failed(cases);
}

#[cfg(all(feature = "sparql", feature = "triple-store"))]
#[test]
fn a_file_opens_after_a_deleted_triple_left_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("triples.grafeo");
    let triples = |db: &GrafeoDB| {
        let read = "SELECT ?s ?o WHERE { ?s <http://x/starred> ?o } ORDER BY ?s";
        format!("{:?}", db.execute_sparql(read).unwrap().rows())
    };
    let db = create(&path, true);
    db.execute_sparql(
        "INSERT DATA { <http://x/jared> <http://x/starred> <http://x/a> . \
         <http://x/erlich> <http://x/starred> <http://x/b> }",
    )
    .unwrap();
    db.wal_checkpoint().unwrap();
    db.execute_sparql("DELETE DATA { <http://x/jared> <http://x/starred> <http://x/a> }")
        .unwrap();
    db.wal_checkpoint().unwrap();
    let_the_window_pass();
    db.execute_sparql("INSERT DATA { <http://x/monica> <http://x/starred> <http://x/b> }")
        .unwrap();
    execute(&db, "INSERT (:Dev {id: 1})");
    let want = triples(&db);
    db.close().unwrap();
    drop(db);
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(triples(&db), want);
    assert!(!want.contains("jared") && want.contains("monica"), "{want}");
    db.close().unwrap();
}

/// The same in a named graph, whose row groups have marks of their own.
#[test]
fn a_file_opens_after_a_delete_in_a_named_graph_left_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let mut cases = Vec::new();
    for then in [SET_NODE, SET_EDGE] {
        let path = dir.path().join(format!("{}.grafeo", cases.len()));
        let db = create(&path, true);
        execute(&db, "CREATE GRAPH museums");
        let museums = db.session();
        for statement in ["USE GRAPH museums", STARS[0], STARS[1]] {
            museums.execute(statement).unwrap();
        }
        db.wal_checkpoint().unwrap();
        museums.execute(DELETE_EDGE).unwrap();
        db.wal_checkpoint().unwrap();
        cases.push((then, path, db, museums));
    }
    let_the_window_pass();
    let mut failed = Vec::new();
    for (then, path, db, museums) in cases {
        let read = "MATCH (a)-[x:STARRED]->(b) RETURN x.id AS x, a.id AS a, b.id AS b ORDER BY x";
        museums.execute(then).unwrap();
        let want = format!("{:?}", museums.execute(read).unwrap().rows());
        drop(museums);
        db.close().unwrap();
        drop(db);
        match GrafeoDB::open(&path) {
            Ok(db) => {
                let museums = db.session();
                museums.execute("USE GRAPH museums").unwrap();
                let got = format!("{:?}", museums.execute(read).unwrap().rows());
                assert_eq!(got, want, "{then}");
            }
            Err(error) => failed.push(format!("{then}: {error}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A reader older than the delete is open while history is turned off and a checkpoint runs, so no
/// collect takes the deleted edge.
#[test]
fn a_file_opens_after_history_was_turned_off_beside_an_older_reader() {
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for then in [&[][..], &[SET_NODE], &[SET_EDGE]] {
        let path = dir.path().join(format!("{}.grafeo", then.concat().len()));
        let db = GrafeoDB::open(&path).unwrap();
        for statement in STARS {
            execute(&db, statement);
        }
        db.close().unwrap();
        drop(db);
        let history = |history| Config::persistent(&path).with_history_retention(history);
        let db = GrafeoDB::with_config(history(HistoryRetention::Forever)).unwrap();
        let mut older = db.session();
        older.begin_transaction().unwrap();
        let count = "MATCH ()-[x:STARRED]->() RETURN count(x) AS c";
        let before = format!("{:?}", older.execute(count).unwrap().rows());
        execute(&db, DELETE_EDGE);
        db.wal_checkpoint().unwrap();
        db.set_stored_config(&Config::in_memory().with_history_retention(HistoryRetention::Off))
            .unwrap();
        for statement in then {
            execute(&db, statement);
        }
        db.wal_checkpoint().unwrap();
        let still = format!("{:?}", older.execute(count).unwrap().rows());
        assert_eq!(still, before, "the older reader");
        older.rollback().unwrap();
        drop(older);
        let want = reads(&db);
        db.close().unwrap();
        drop(db);
        match GrafeoDB::open(&path) {
            Ok(db) => assert_eq!(reads(&db), want, "then {then:?}"),
            Err(error) => failed.push(format!("then {then:?}: {error}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The window moves past the delete inside the checkpoint, after it reclaimed what it could and
/// before it takes its snapshot.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_file_opens_when_the_window_passes_inside_the_checkpoint() {
    use grafeo_common::testing::commit_hook::before_next_checkpoint_hold;

    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for then in [SET_NODE, SET_EDGE] {
        let path = dir.path().join(format!("{}.grafeo", then.len()));
        let db = create(&path, true);
        for statement in STARS {
            execute(&db, statement);
        }
        db.wal_checkpoint().unwrap();
        execute(&db, DELETE_EDGE);
        db.wal_checkpoint().unwrap();
        execute(&db, then);
        let session = db.session();
        before_next_checkpoint_hold(move || {
            let_the_window_pass();
            session.execute(then).unwrap();
        });
        db.wal_checkpoint().unwrap();
        let want = reads(&db);
        db.close().unwrap();
        drop(db);
        match GrafeoDB::open(&path) {
            Ok(db) => assert_eq!(reads(&db), want, "{then}"),
            Err(error) => failed.push(format!("{then}: {error}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The first checkpoint past the window fails; the next one works.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_file_opens_when_the_checkpoint_past_the_window_first_failed() {
    let dir = tempfile::tempdir().unwrap();
    let points = [
        "checkpoint:after_chunks",
        "checkpoint:after_header",
        "checkpoint:read_back",
    ];
    let mut cases = Vec::new();
    for point in points {
        for then in [SET_NODE, SET_EDGE] {
            let path = dir.path().join(format!("{}.grafeo", cases.len()));
            let db = create(&path, true);
            for statement in STARS {
                execute(&db, statement);
            }
            db.wal_checkpoint().unwrap();
            execute(&db, DELETE_EDGE);
            db.wal_checkpoint().unwrap();
            cases.push((point, then, path, db));
        }
    }
    let_the_window_pass();
    let mut failed = Vec::new();
    for (point, then, path, db) in cases {
        execute(&db, then);
        with_failure_at_point(point, || db.wal_checkpoint())
            .expect_err("the checkpoint fails at its point");
        execute(&db, "INSERT (:Other)");
        let want = reads(&db);
        // A failure from the header on leaves unknown which image is active: the close says so, and
        // the next open reads the log.
        let closed = db.close();
        assert!(
            closed.is_ok() || point != "checkpoint:after_chunks",
            "{closed:?}"
        );
        drop(db);
        match GrafeoDB::open(&path) {
            Ok(db) => assert_eq!(reads(&db), want, "{point}, {then}"),
            Err(error) => failed.push(format!("{point}, {then}: {error}")),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A write to nodes leaves the edges' chunks where they are in the file when no delete left the
/// history since: without history, and with all of it kept.
#[cfg(feature = "testing-residency")]
#[allow(
    deprecated,
    reason = "the residency seams are on the raw store, which no session shows"
)]
#[test]
fn a_checkpoint_writes_no_more_groups_than_before() {
    let dir = tempfile::tempdir().unwrap();
    for history in [HistoryRetention::Off, HistoryRetention::Forever] {
        let path = dir.path().join(format!("{history:?}.grafeo"));
        let config = Config::persistent(&path).with_history_retention(history);
        let db = GrafeoDB::with_config(config).unwrap();
        for statement in STARS {
            execute(&db, statement);
        }
        db.wal_checkpoint().unwrap();
        execute(&db, DELETE_EDGE);
        execute(&db, "MATCH (p:Project {id: 10}) DETACH DELETE p");
        db.wal_checkpoint().unwrap();
        // The parts of one table, or the nodes' edge lists, each with its places in the file.
        let places = |table: &str, lists: bool| -> Vec<String> {
            let parts = db.store().unwrap().part_refs().into_iter();
            parts
                .filter(|part| part.table == table && part.part.ends_with("adjacency") == lists)
                .map(|part| {
                    let places: Vec<_> = part.refs.iter().map(|(_, place)| place).collect();
                    format!("{} {places:?}", part.part)
                })
                .collect()
        };
        let (edges, lists, nodes) = (
            places("edges", false),
            places("nodes", true),
            places("nodes", false),
        );
        // With history, a group's parts are one, "whole": its lists are not on their own.
        assert_eq!(lists.is_empty(), history == HistoryRetention::Forever);
        assert!(!edges.is_empty() && !nodes.is_empty());
        execute(&db, SET_NODE);
        db.wal_checkpoint().unwrap();
        assert_ne!(
            places("nodes", false),
            nodes,
            "{history:?}: the node written"
        );
        assert_eq!(places("edges", false), edges, "{history:?}: the edges");
        if history == HistoryRetention::Off {
            assert_eq!(places("nodes", true), lists, "{history:?}: the edge lists");
        }
        db.close().unwrap();
    }
}
