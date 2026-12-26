//! A call of a stored procedure whose body writes is a write of the statement:
//! it runs for every row, and what comes after it reads the graph as it left
//! it, as with the same body in an inline `CALL`. A call whose body only reads
//! is none.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main stored_procedure_writes::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_engine::auth::Role;
use grafeo_engine::{GrafeoDB, Session};

/// Two chunks of rows and a part of a third.
const ROWS: i64 = 2_100;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// The body of `inc`, which adds one to the counter.
const INC: &str = "MATCH (h:Hub) SET h.v = h.v + 1 RETURN 1 AS done";

/// `ROWS` nodes, a counter at 0, and procedures that write it (`inc`, and
/// `nested`, which calls it) or read it (`look`).
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        format!("UNWIND range(1, {ROWS}) AS i INSERT (:W {{i: i}})").as_str(),
        "INSERT (:Hub {v: 0})",
        format!("CREATE PROCEDURE inc() RETURNS (done INTEGER) AS {{ {INC} }}").as_str(),
        "CREATE PROCEDURE nested() RETURNS (done INTEGER) AS { CALL inc() YIELD done RETURN done }",
        "CREATE PROCEDURE void() RETURNS () AS { MATCH (h:Hub) SET h.v = h.v + 1 }",
        LOOK,
    ] {
        db.execute(statement).unwrap();
    }
    db
}

const LOOK: &str = "CREATE OR REPLACE PROCEDURE look() RETURNS (done INTEGER) AS { MATCH (h:Hub) RETURN 1 AS done }";

fn rows(session: &Session, language: &str, query: &str) -> Vec<Vec<Value>> {
    match language {
        "gql" => session.execute(query),
        _ => session.execute_cypher(query),
    }
    .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
    .rows()
    .to_vec()
}

/// The counter, as `session` sees it.
fn counter(session: &Session) -> i64 {
    rows(session, "gql", "MATCH (h:Hub) RETURN h.v AS v")[0][0]
        .as_int64()
        .unwrap()
}

/// The plan EXPLAIN shows.
fn plan(session: &Session, language: &str, query: &str) -> String {
    format!("{:?}", rows(session, language, &format!("EXPLAIN {query}")))
}

/// What can stand above a call, or read the graph after it (`@` is the call).
const STATEMENTS: &[&str] = &[
    "MATCH (n:W) @ RETURN done LIMIT 1",
    "MATCH (n:W) @ RETURN done SKIP 1 LIMIT 1",
    "MATCH (n:W) @ WITH done LIMIT 1 RETURN done",
    "MATCH (n:W) @ WITH n LIMIT 1 MATCH (h:Hub) RETURN h.v AS v",
    "MATCH (n:W) @ WITH n ORDER BY n.i LIMIT 1 RETURN n.i AS i",
    "MATCH (n:W) @ WITH DISTINCT done LIMIT 1 RETURN done",
    "MATCH (n:W) @ WITH n MATCH (h:Hub) RETURN max(h.v) AS v, min(h.v) AS w",
    "MATCH (n:W) @ WITH n OPTIONAL MATCH (h:Hub {v: 2100}) RETURN count(h) AS c",
    "MATCH (n:W) @ WITH n, done WHERE n.i <= 10 RETURN count(*) AS c",
    "MATCH (n:W) @ WITH n, done WHERE done = 0 RETURN count(*) AS c",
    "MATCH (n:W) WHERE n.i < 0 @ RETURN count(*) AS c",
    "MATCH (n:W) WHERE n.i <= 3 @ RETURN count(*) AS c",
    "MATCH (n:W), (h:Hub) WITH n, h.v AS p @ RETURN min(p) AS low, max(p) AS high",
    "UNWIND range(1, 2100) AS n MATCH (h:Hub) WITH n, h.v AS p @ RETURN min(p) AS low, max(p) AS high",
    "MATCH (n:W), (h:Hub) @ MERGE (q:Q {v: h.v}) RETURN min(q.v) AS low, max(q.v) AS high, count(DISTINCT q) AS made",
];

/// A call of the procedure, and of one that calls it, gives the rows and the
/// writes of its body in an inline `CALL`.
#[test]
fn a_call_that_writes_is_its_body_in_an_inline_call() {
    let inline = format!("CALL (n) {{ {INC} }}");
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        for statement in STATEMENTS {
            let of = |call: &str| {
                let db = database();
                let session = db.session();
                let rows = rows(&session, language, &statement.replace('@', call));
                (rows, counter(&session))
            };
            let expected = of(&inline);
            for call in ["CALL inc() YIELD done", "CALL nested() YIELD done"] {
                let found = of(call);
                if found != expected {
                    wrong.push(format!(
                        "{language} `{statement}` with {call}: {found:?}, inline {expected:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// The oracle above is right where it counts: every row writes, under a LIMIT,
/// also without a `YIELD`, of a procedure that returns nothing and in GQL's
/// `OPTIONAL CALL`.
#[test]
fn a_limit_stops_no_write_of_a_call() {
    let both = [
        "CALL inc() YIELD done RETURN done",
        "CALL nested() YIELD done RETURN done",
        "CALL inc() RETURN n.i AS i",
        "CALL void() RETURN n.i AS i",
    ];
    let gql = ["OPTIONAL CALL inc() YIELD done RETURN done"];
    for (language, calls) in [("gql", &both[..]), ("cypher", &both), ("gql", &gql)] {
        for call in calls {
            let db = database();
            let session = db.session();
            let query = format!("MATCH (n:W) {call} LIMIT 1");
            assert_eq!(rows(&session, language, &query).len(), 1, "{query}");
            assert_eq!(counter(&session), ROWS, "{language} `{query}`");
        }
    }
}

/// The calls in a procedure's own body are planned the same way, also where a
/// `LIMIT` or a `WHERE` stands above them, and where the body is itself called
/// from a body.
#[test]
fn a_body_that_calls_a_writing_procedure_makes_all_its_writes() {
    for (name, tail) in [
        ("limited", "RETURN done LIMIT 1"),
        ("filtered", "WITH n, done WHERE n.i = 1 RETURN done"),
    ] {
        let db = database();
        db.execute(&format!(
            "CREATE PROCEDURE {name}() RETURNS (done INTEGER) AS {{ \
             MATCH (n:W) CALL inc() YIELD done {tail} }}"
        ))
        .unwrap();
        db.execute(&format!(
            "CREATE PROCEDURE outer() RETURNS (done INTEGER) AS {{ \
             CALL {name}() YIELD done RETURN done }}"
        ))
        .unwrap();
        let session = db.session();
        for (call, total) in [(name, ROWS), ("outer", 2 * ROWS)] {
            let query = format!("CALL {call}() YIELD done RETURN done");
            let rows = rows(&session, "gql", &query);
            assert_eq!(rows, [[Value::Int64(1)]], "{call} of {name}");
            assert_eq!(counter(&session), total, "{call} of {name}");
        }
    }
}

/// Procedures that call each other in a circle: each is a write when one of
/// them writes, whichever the statement calls, and else none. The circle ends
/// in an error when it runs, so the plan tells.
#[test]
fn procedures_that_call_each_other_write_when_one_does() {
    for (body, writes) in [
        ("MATCH (h:Hub)", false),
        ("MATCH (h:Hub) SET h.v = 1", true),
    ] {
        let db = database();
        for (name, next, first) in [
            ("one", "two", "MATCH (h:Hub)"),
            ("two", "three", body),
            ("three", "one", "MATCH (h:Hub)"),
        ] {
            db.execute(&format!(
                "CREATE PROCEDURE {name}() RETURNS (done INTEGER) AS {{ \
                 {first} CALL {next}() YIELD done RETURN done }}"
            ))
            .unwrap();
        }
        let session = db.session();
        for name in ["one", "two", "three"] {
            let query = format!("MATCH (n:W) CALL {name}() YIELD done RETURN done LIMIT 1");
            let shown = plan(&session, "gql", &query);
            assert_eq!(
                shown.contains("[after the write]"),
                writes,
                "{name} with `{body}`: {shown}"
            );
            let error = session.execute(&query).unwrap_err().to_string();
            assert!(
                error.contains("16 calls deep"),
                "{name} with `{body}`: {error}"
            );
        }
    }
}

/// A body that writes another graph is as much a write of the statement.
#[test]
fn a_limit_stops_no_write_in_another_graph() {
    for language in LANGUAGES {
        let db = database();
        db.execute("CREATE GRAPH paris").unwrap();
        db.execute(
            "CREATE PROCEDURE to_paris() RETURNS (n INTEGER) AS { \
             USE GRAPH paris INSERT (:City {name: 'Called'}) RETURN 1 AS n }",
        )
        .unwrap();
        let session = db.session();
        let query = "MATCH (w:W) CALL to_paris() YIELD n RETURN n LIMIT 1";
        rows(&session, language, query);
        assert_eq!(
            rows(
                &session,
                "gql",
                "USE GRAPH paris MATCH (c:City) RETURN count(c) AS c"
            ),
            [[Value::Int64(ROWS)]],
            "{language}"
        );
    }
}

/// A call whose body only reads adds no step to the plan, runs for a reader
/// and streams; one whose body writes adds the steps and does neither.
#[test]
fn a_call_that_only_reads_is_no_write() {
    let db = database();
    db.execute(
        "CREATE PROCEDURE via_look() RETURNS (done INTEGER) AS { \
         CALL look() YIELD done RETURN done }",
    )
    .unwrap();
    let session = db.session();
    let reader = db.session_with_role(Role::ReadOnly);
    let limited = |call: &str| format!("MATCH (n:W) CALL {call}() YIELD done RETURN done LIMIT 1");
    let held = |call: &str| {
        format!(
            "UNWIND range(1, 3) AS i MATCH (h:Hub) WITH h, i, h.v AS p CALL {call}() YIELD done \
             RETURN p, done"
        )
    };
    for language in LANGUAGES {
        for call in ["look", "via_look"] {
            for query in [limited(call), held(call)] {
                let plan = plan(&session, language, &query);
                assert!(
                    !plan.contains("[after the write]") && !plan.contains("[rows first]"),
                    "{language} `{query}`: {plan}"
                );
                rows(&reader, language, &query);
            }
        }
        for call in ["inc", "nested"] {
            let shown = plan(&session, language, &limited(call));
            assert!(shown.contains("[after the write]"), "{language}: {shown}");
            let shown = plan(&session, language, &held(call));
            assert!(shown.contains("[rows first]"), "{language}: {shown}");
        }
    }
    let streamed = |call: &str| format!("MATCH (n:W) CALL {call}() YIELD done RETURN done");
    for call in ["look", "via_look"] {
        assert!(session.execute_streaming(&streamed(call)).is_ok(), "{call}");
    }
    for call in ["inc", "nested"] {
        let Err(error) = session.execute_streaming(&streamed(call)) else {
            panic!("{call} streams");
        };
        assert!(error.to_string().contains("mutating queries"), "{error}");
        assert!(reader.execute(&limited(call)).is_err(), "{call}");
    }
    assert_eq!(counter(&session), 0);
}

/// Makes `look` write as `inc` does.
fn look_writes() -> String {
    format!("CREATE OR REPLACE PROCEDURE look() RETURNS (done INTEGER) AS {{ {INC} }}")
}

/// A statement run before a procedure changed, and so cached, follows the
/// change: a body replaced, dropped and made again, directly and behind
/// another procedure, with and without parameters.
#[test]
fn a_cached_statement_follows_a_changed_procedure() {
    for language in LANGUAGES {
        for call in ["look", "via_look"] {
            for dropped in [false, true] {
                let db = database();
                db.execute(
                    "CREATE PROCEDURE via_look() RETURNS (done INTEGER) AS { \
                     CALL look() YIELD done RETURN done }",
                )
                .unwrap();
                let session = db.session();
                let plain = format!("MATCH (n:W) CALL {call}() YIELD done RETURN done LIMIT 1");
                let filled = format!(
                    "MATCH (n:W) WHERE n.i <= $max CALL {call}() YIELD done RETURN done LIMIT 1"
                );
                let both = || {
                    let before = counter(&session);
                    for _ in 0..2 {
                        rows(&session, language, &plain);
                    }
                    let plain = counter(&session) - before;
                    for _ in 0..2 {
                        let max = HashMap::from([("max".to_string(), Value::Int64(ROWS))]);
                        session
                            .execute_language(&filled, language, Some(max))
                            .unwrap_or_else(|error| panic!("{language} `{filled}`: {error}"));
                    }
                    (plain, counter(&session) - before - plain)
                };
                assert_eq!(both(), (0, 0), "{language} {call}");
                if dropped {
                    db.execute("DROP PROCEDURE look").unwrap();
                }
                db.execute(&look_writes()).unwrap();
                assert_eq!(both(), (2 * ROWS, 2 * ROWS), "{language} {call}");
                db.execute(LOOK).unwrap();
                assert_eq!(both(), (0, 0), "{language} {call} reads again");
            }
        }
    }
}

/// A procedure changed in an open transaction writes for that transaction
/// alone, and reads again once it has rolled back.
#[test]
fn a_procedure_changed_in_a_transaction_writes_there_alone() {
    for language in LANGUAGES {
        let db = database();
        let query = "MATCH (n:W) CALL look() YIELD done RETURN done LIMIT 1";
        let mut session = db.session();
        let other = db.session();
        rows(&session, language, query);
        session.begin_transaction().unwrap();
        session.execute(&look_writes()).unwrap();
        rows(&session, language, query);
        assert_eq!(counter(&session), ROWS, "{language}");
        rows(&other, language, query);
        assert!(!plan(&other, language, query).contains("[after the write]"));
        session.rollback().unwrap();
        rows(&session, language, query);
        assert_eq!(counter(&session), 0, "{language}");
        assert!(!plan(&session, language, query).contains("[after the write]"));
    }
}
