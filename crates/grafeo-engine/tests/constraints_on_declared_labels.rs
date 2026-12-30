//! A constraint holds by its label in every graph of its place, also when a graph type declares
//! the label.
//!
//! Tests first, from the ruling: `CREATE CONSTRAINT` on such a label was listed, but checked in
//! the graphs bound to the graph type only. The rules the type itself declares (the types of its
//! properties, `NOT NULL`, defaults, a table's `PRIMARY KEY`) still stay in those graphs.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main constraints_on_declared_labels::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::path::Path;

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::GrafeoDB;
use grafeo_engine::session::Session;

/// Declares `Stop`, and `Halt` so that a node there can get the label `Stop` later.
const LINES: &str =
    "CREATE GRAPH TYPE lines { (:Stop {name STRING, k INT64}), (:Halt {name STRING, k INT64}) }";
const UNIQUE: &str = "CREATE CONSTRAINT r FOR (n:Stop) ON (n.name) UNIQUE";
const A: &str = "INSERT (:Stop {name: 'a'})";

/// What repeats the name of a stop `a`: what is written first, and the write that repeats it.
const REPEATS: [(&str, &str); 5] = [
    (A, A),
    (
        "INSERT (:Stop {name: 'a'}), (:Stop {name: 'b'})",
        "MATCH (s:Stop {name: 'b'}) SET s.name = 'a'",
    ),
    (
        "INSERT (:Stop {name: 'a'}), (:Stop {name: 'b'})",
        "MATCH (s:Stop {name: 'b'}) SET s = {name: 'a', k: 1}",
    ),
    (
        "INSERT (:Stop {name: 'a'}), (:Halt {name: 'a'})",
        "MATCH (h:Halt) SET h:Stop",
    ),
    (A, "MERGE (:Stop {name: 'a', k: 2})"),
];
/// What leaves a stop without a name, likewise.
const LACKS: [(&str, &str); 6] = [
    (A, "INSERT (:Stop {k: 1})"),
    (A, "MATCH (s:Stop) REMOVE s.name"),
    (A, "MATCH (s:Stop) SET s.name = NULL"),
    (A, "MATCH (s:Stop) SET s = {k: 1}"),
    ("INSERT (:Halt {k: 1})", "MATCH (h:Halt) SET h:Stop"),
    (A, "MERGE (:Stop {k: 2})"),
];

fn run(session: &Session, statements: &[&str]) {
    for statement in statements {
        session
            .execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
}

fn database(statements: &[&str]) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    run(&db.session(), statements);
    db
}

/// `result` is the refusal of a write or a constraint for a rule that does not hold.
fn assert_refused<T>(result: grafeo_common::utils::error::Result<T>, case: &str) {
    let error = result.err().unwrap_or_else(|| panic!("taken: {case}"));
    assert!(error.to_string().contains("GRAFEO-V001"), "{case}: {error}");
}

fn count(session: &Session) -> Value {
    session
        .execute("MATCH (s:Stop) RETURN count(s)")
        .unwrap()
        .rows()[0][0]
        .clone()
}

/// Each kind and each write that breaks it, in the default graph, in one without a graph type, in
/// one of an open graph type that does not list the label and in one bound to `lines`; type and
/// constraint made outside the schemas and in one.
#[test]
fn each_kind_holds_in_every_graph() {
    for (kind, unique, required) in [
        ("UNIQUE", true, false),
        ("NOT NULL", false, true),
        ("NODE KEY", true, true),
    ] {
        for schema in [None, Some("s")] {
            let db = database(&["CREATE SCHEMA s"]);
            let session = db.session();
            if schema.is_some() {
                run(&session, &["SESSION SET SCHEMA s"]);
            }
            run(
                &session,
                &[
                    LINES,
                    "CREATE GRAPH TYPE others {node_types: [Halt], edge_types: [], open: true}",
                    "CREATE GRAPH untyped",
                    "CREATE GRAPH bound TYPED lines",
                    &format!("CREATE CONSTRAINT r FOR (n:Stop) ON (n.name) {kind}"),
                    "CREATE GRAPH opened TYPED others",
                    "CREATE GRAPH later",
                ],
            );
            for graph in ["default", "untyped", "bound", "opened", "later"] {
                if graph != "default" {
                    run(&session, &[&format!("SESSION SET GRAPH {graph}")]);
                }
                let repeats = REPEATS.iter().map(|write| (write, unique));
                let lacks = LACKS.iter().map(|write| (write, required));
                for ((before, write), refused) in repeats.chain(lacks) {
                    let case = format!("{kind}, schema {schema:?}, graph {graph}: {write}");
                    run(&session, &[before]);
                    if refused {
                        assert_refused(session.execute(write), &case);
                    } else {
                        run(&session, &[write]);
                    }
                    run(&session, &["MATCH (n) DETACH DELETE n"]);
                }
            }
        }
    }
}

/// The direct API and its batches, on the session and on the database.
#[test]
fn the_direct_api_and_a_batch_meet_it() {
    let named = |name: &str| [(PropertyKey::from("name"), Value::from(name))].into();
    let db = database(&[LINES, UNIQUE, A]);
    let session = db.session();
    let props = || [("name", Value::from("a"))];
    assert_refused(
        session.create_node_with_props(&["Stop"], props()),
        "session",
    );
    assert_refused(db.create_node_with_props(&["Stop"], props()), "database");
    assert_refused(
        session.batch_create_nodes_with_props("Stop", vec![named("b"), named("a")]),
        "a batch on the session",
    );
    assert_refused(
        db.batch_create_nodes_with_props("Stop", vec![named("b"), named("b")]),
        "a batch that repeats itself",
    );
    assert_eq!(
        count(&session),
        Value::Int64(1),
        "nothing of a refused batch"
    );
    db.batch_create_nodes_with_props("Stop", vec![named("b"), named("c")])
        .unwrap();
}

/// Duplicates in a graph the constraint reaches refuse it, and once it is dropped they are taken
/// again.
#[test]
fn stored_duplicates_refuse_it_and_a_drop_ends_it() {
    for graph in ["default", "other"] {
        let db = database(&[LINES, "CREATE GRAPH other"]);
        let session = db.session();
        run(&session, &[&format!("USE GRAPH {graph}"), A, A]);
        let error = session.execute(UNIQUE).expect_err("duplicates");
        assert!(
            (error.to_string())
                .contains("constraint 'r' does not hold: more than one node of :Stop"),
            "{graph}: {error}"
        );
        run(&session, &["MATCH (n) DETACH DELETE n", UNIQUE, A]);
        assert_refused(session.execute(A), graph);
        run(&session, &["DROP CONSTRAINT r", A]);
        assert_refused(session.execute(UNIQUE), "made again over the duplicates");
    }
}

/// What the type declares stays in its graphs, with and without a constraint on the label: the
/// types of the properties, `NOT NULL`, a default, that no other property is allowed, and a
/// table's primary key.
#[test]
fn the_types_own_rules_stay_in_its_graphs() {
    let declared = "CREATE GRAPH TYPE lines (NODE TYPE Stop (name STRING, k INT64 NOT NULL, zone STRING DEFAULT 'A'))";
    for constraint in [None, Some(UNIQUE)] {
        let db = database(&[declared]);
        let session = db.session();
        run(&session, constraint.as_slice());
        run(&session, &["INSERT (:Stop {name: 5, extra: 1})"]);
        let rows = session
            .execute("MATCH (s:Stop) RETURN s.name, s.k, s.zone")
            .unwrap();
        assert_eq!(
            rows.rows(),
            [[Value::Int64(5), Value::Null, Value::Null]],
            "{constraint:?}"
        );
    }
}

/// A table's `PRIMARY KEY` is the table's: a constraint on another column of it does not carry it
/// to the other graphs, nor the index on it.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_tables_primary_key_stays_in_its_graph() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session
        .execute_sql(
            "CREATE PROPERTY GRAPH g NODE TABLES (Stop (name VARCHAR PRIMARY KEY, k BIGINT))",
        )
        .unwrap();
    run(&session, &[A, A, "MATCH (n) DELETE n"]);
    run(
        &session,
        &["CREATE CONSTRAINT r FOR (n:Stop) ON (n.k) NODE KEY"],
    );
    for graph in ["default", "later"] {
        if graph == "later" {
            run(&session, &["CREATE GRAPH later", "USE GRAPH later"]);
        }
        run(
            &session,
            &["INSERT (:Stop {name: 'a', k: 1}), (:Stop {name: 'a', k: 2})"],
        );
        assert_refused(session.execute("INSERT (:Stop {name: 'b', k: 1})"), graph);
        assert_refused(session.execute(A), graph);
        assert_eq!(indexed(&session), ["Stop.k"], "{graph}");
    }
}

/// The labels and properties `SHOW INDEXES` lists, each once.
fn indexed(session: &Session) -> Vec<String> {
    let indexes = session.execute("SHOW INDEXES").unwrap();
    assert_eq!(indexes.columns[2..], ["label", "property"]);
    let mut found: Vec<String> = (indexes.rows().iter())
        .map(|row| format!("{}.{}", row[2].as_str().unwrap(), row[3].as_str().unwrap()))
        .collect();
    found.sort_unstable();
    found.dedup();
    found
}

/// A graph made later gets the index of the constraint's label, and none for a type that inherits
/// the rule.
#[test]
fn a_type_that_inherits_the_rule_gets_no_index() {
    let db = database(&[
        "CREATE NODE TYPE Place (code STRING)",
        "CREATE NODE TYPE Stop EXTENDS Place (name STRING)",
        "CREATE CONSTRAINT r FOR (n:Place) ON (n.code) UNIQUE",
        "CREATE GRAPH later",
    ]);
    let session = db.session();
    for graph in ["default", "later"] {
        run(&session, &[&format!("USE GRAPH {graph}")]);
        assert_eq!(indexed(&session), ["Place.code"], "{graph}");
    }
}

/// However the type came to be listed: by two graph types, by a copy, or beside a constraint that
/// was there first.
#[test]
fn however_the_label_came_to_be_declared() {
    for statements in [
        &[
            LINES,
            "CREATE GRAPH TYPE more { (:Stop {name STRING, k INT64}) }",
            UNIQUE,
        ][..],
        &[
            LINES,
            "CREATE GRAPH bound TYPED lines",
            "CREATE GRAPH TYPE copy LIKE bound",
            UNIQUE,
        ],
        &[UNIQUE, "CREATE GRAPH TYPE lines (NODE TYPE Stop)"],
    ] {
        let db = database(statements);
        let session = db.session();
        run(&session, &[A]);
        assert_refused(session.execute(A), &format!("{statements:?}"));
    }
}

/// Type and constraint in one transaction: it holds there at once and after the commit, a rollback
/// takes it, and two open transactions cannot both write one name.
#[test]
fn a_transaction_that_makes_both_meets_it() {
    let db = GrafeoDB::new_in_memory();
    let mut session = db.session();
    for commit in [false, true] {
        session.begin_transaction().unwrap();
        run(&session, &[LINES, UNIQUE, A]);
        assert_refused(session.execute(A), "in the transaction");
        if commit {
            session.commit().unwrap();
            assert_refused(session.execute(A), "after the commit");
        } else {
            session.rollback().unwrap();
            run(&session, &[A, A, "MATCH (n) DELETE n"]);
        }
    }
    let mut other = db.session();
    session.begin_transaction().unwrap();
    other.begin_transaction().unwrap();
    run(&session, &["INSERT (:Stop {name: 'b'})"]);
    let error = other
        .execute("INSERT (:Stop {name: 'b'})")
        .expect_err("claimed");
    assert!(error.to_string().contains("GRAFEO-T001"), "{error}");
}

/// Its index is there in the default graph and in a graph made later, and it holds after a reopen,
/// whether the constraint or the graph type came first, and with the type declared again.
#[test]
fn its_index_and_a_reopen() {
    for declared in [
        &[LINES, UNIQUE][..],
        &[UNIQUE, "CREATE GRAPH TYPE lines (NODE TYPE Stop)"],
        &[
            LINES,
            UNIQUE,
            "CREATE OR REPLACE GRAPH TYPE lines { (:Stop {name STRING, k STRING}) }",
        ],
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("lines.grafeo");
        let db = GrafeoDB::open(&path).unwrap();
        run(&db.session(), declared);
        run(&db.session(), &["CREATE GRAPH later", A]);
        db.close().unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        let session = db.session();
        for graph in ["default", "later"] {
            let case = format!("{declared:?}, {graph}");
            run(&session, &[&format!("USE GRAPH {graph}")]);
            assert_eq!(indexed(&session), ["Stop.name"], "{case}");
            if graph == "later" {
                run(&session, &[A]);
            }
            assert_refused(session.execute(A), &case);
        }
        drop(session);
        db.close().unwrap();
    }
}

/// A copy in `dir` of the file of 0.6.4 with such a constraint, open.
fn released_file(dir: &Path) -> GrafeoDB {
    let released = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/released/0.6.4/constraint-on-a-declared-label.grafeo");
    let path = dir.join("copy.grafeo");
    std::fs::copy(released, &path).unwrap();
    GrafeoDB::open(&path).unwrap()
}

/// A file of 0.6.4 with such a constraint and two stops of one name: it opens, a third is refused,
/// another property of the two can be written, and made again the constraint names them.
#[test]
fn a_released_file_with_duplicates() {
    let dir = tempfile::tempdir().unwrap();
    let db = released_file(dir.path());
    let session = db.session();
    assert_eq!(count(&session), Value::Int64(3));
    assert_refused(session.execute(A), "a third");
    run(
        &session,
        &[
            "MATCH (s:Stop {name: 'a'}) SET s.k = 7",
            "INSERT (:Stop {name: 'c'})",
            "DROP CONSTRAINT r",
        ],
    );
    let error = session.execute(UNIQUE).expect_err("the duplicates");
    assert!(error.to_string().contains("\"a\""), "{error}");
    run(
        &session,
        &["MATCH (s:Stop {name: 'a'}) DELETE s", UNIQUE, A],
    );
    assert_refused(session.execute(A), "made again");
    drop(session);
    db.close().unwrap();
}

/// The steps of the upgrade guide on that file: it has no index of the constraint, `CREATE INDEX`
/// adds one in each graph under one name, the constraint holds before and after it, and the
/// guide's query lists the names that got in twice, and not the stops without a name.
#[test]
fn a_released_file_gets_its_index_from_create_index() {
    let dir = tempfile::tempdir().unwrap();
    let db = released_file(dir.path());
    let session = db.session();
    for (graph, twice) in [("default", 1), ("plain", 0)] {
        run(&session, &[&format!("USE GRAPH {graph}")]);
        assert!(indexed(&session).is_empty(), "{graph}");
        assert_refused(session.execute(A), graph);
        run(
            &session,
            &["CREATE INDEX stop_name FOR (s:Stop) ON (s.name)"],
        );
        assert_eq!(indexed(&session), ["Stop.name"], "{graph}");
        assert_refused(session.execute(A), graph);
        run(
            &session,
            &["INSERT (:Stop {name: 'new'})", "INSERT (:Stop), (:Stop)"],
        );
        assert_refused(session.execute("INSERT (:Stop {name: 'new'})"), graph);
        let listed = session
            .execute(
                "MATCH (s:Stop) WHERE s.name IS NOT NULL \
                 RETURN s.name AS name, count(*) AS c GROUP BY name HAVING c > 1",
            )
            .unwrap();
        assert_eq!(listed.row_count(), twice, "{graph}");
    }
    drop(session);
    db.close().unwrap();
}
