//! A `CALL` subquery runs once for each row before it, also when those rows
//! have no column: `CALL { MATCH (:W) RETURN * }` returns a row for each node
//! and names nothing, and a `WITH *` or a `NEXT` after it leaves it so. GQL's
//! `CALL { ... }` and Cypher's `CALL (*) { ... }`, which read the whole row,
//! ran for none of these rows, so a body's writes were lost. The same
//! statement with `CALL () { ... }`, which reads nothing of the row, is the
//! oracle beside the written counts.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main calls_on_rows_without_columns::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::{GrafeoDB, Session};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Language {
    Gql,
    Cypher,
}

use Language::{Cypher, Gql};

/// What precedes the `CALL`, the languages that write it so, and its rows.
const BEFORE: [(&str, &[Language], i64); 9] = [
    ("", &[Gql, Cypher], 1),
    ("MATCH (:W)", &[Gql, Cypher], 3),
    ("MATCH (:W) WITH *", &[Gql, Cypher], 3),
    ("MATCH (:W) RETURN * NEXT", &[Gql], 3),
    ("MATCH (:Z) WITH *", &[Gql, Cypher], 0),
    ("CALL { MATCH (:W) RETURN * }", &[Gql, Cypher], 3),
    ("CALL { MATCH (:W) RETURN * } WITH *", &[Gql, Cypher], 3),
    ("CALL { MATCH (:W) RETURN * } RETURN * NEXT", &[Gql], 3),
    ("CALL { MATCH (:Z) RETURN * }", &[Gql, Cypher], 0),
];

/// Three `W` nodes, whose `i` add up to 5.
fn session() -> Session {
    let session = GrafeoDB::new_in_memory().session();
    session
        .execute("INSERT (:W {i: 1}), (:W {i: 2}), (:W {i: 2})")
        .unwrap();
    session
}

fn run(session: &Session, language: Language, query: &str) -> Vec<Vec<Value>> {
    let result = match language {
        Gql => session.execute(query),
        Cypher => session.execute_cypher(query),
    };
    result
        .unwrap_or_else(|error| panic!("{language:?} `{query}` failed: {error}"))
        .rows()
        .to_vec()
}

fn ints<const N: usize>(values: [i64; N]) -> Vec<Vec<Value>> {
    vec![values.map(Value::Int64).to_vec()]
}

/// Calls `check` with each statement start, up to and with the `CALL`, its
/// language and the number of rows that reach the `CALL`.
fn each_call(calls: &[(&str, &[Language])], check: impl Fn(Language, &str, i64)) {
    for (before, writes_it, rows) in BEFORE {
        for (call, takes_it) in calls {
            for &language in *takes_it {
                if writes_it.contains(&language) {
                    check(language, &format!("{before} {call}"), rows);
                }
            }
        }
    }
}

const CALLS: [(&str, &[Language]); 3] = [
    ("CALL", &[Gql, Cypher]),
    ("CALL ()", &[Gql, Cypher]),
    ("CALL (*)", &[Cypher]),
];

#[test]
fn a_body_joins_its_rows_to_each_row() {
    each_call(&CALLS, |language, start, rows| {
        for (body, made) in [
            ("MATCH (n:W) RETURN n.i AS v", 3),
            ("MATCH (n:Z) RETURN n.i AS v", 0),
            ("RETURN 1 AS v UNION ALL RETURN 2 AS v", 2),
            ("MATCH (n:W) RETURN count(n) AS v", 1),
        ] {
            let query = format!("{start} {{ {body} }} RETURN count(*) AS c");
            assert_eq!(
                run(&session(), language, &query),
                ints([rows * made]),
                "{language:?} `{query}`"
            );
        }
    });
}

#[test]
fn an_optional_call_keeps_a_row_without_a_match_only() {
    let calls: [(&str, &[Language]); 2] = [("OPTIONAL CALL", &[Gql]), ("OPTIONAL CALL ()", &[Gql])];
    each_call(&calls, |language, start, rows| {
        for (body, made, found) in [
            ("MATCH (n:W) RETURN n.i AS v", 3, 3),
            ("MATCH (n:Z) RETURN n.i AS v", 1, 0),
        ] {
            let query = format!("{start} {{ {body} }} RETURN count(*) AS c, count(v) AS found");
            assert_eq!(
                run(&session(), language, &query),
                ints([rows * made, rows * found]),
                "{language:?} `{query}`"
            );
        }
    });
}

/// The `Log` nodes made, the `W` nodes left and the sum of their `i`.
#[test]
fn a_body_writes_for_each_row() {
    each_call(&CALLS, |language, start, rows| {
        let ran = rows > 0;
        for (body, logs, left, sum) in [
            ("CREATE (:Log)", rows, 3, 5),
            ("MATCH (n:W) CREATE (:Log {i: n.i})", 3 * rows, 3, 5),
            (
                "MATCH (n:W {i: 1}) DETACH DELETE n",
                0,
                if ran { 2 } else { 3 },
                if ran { 4 } else { 5 },
            ),
            (
                "MATCH (n:W {i: 1}) SET n.i = 5",
                0,
                3,
                if ran { 9 } else { 5 },
            ),
        ] {
            let query = format!("{start} {{ {body} }}");
            let session = session();
            run(&session, language, &query);
            assert_eq!(
                run(&session, Gql, "MATCH (l:Log) RETURN count(l)"),
                ints([logs]),
                "nodes made by {language:?} `{query}`"
            );
            assert_eq!(
                run(&session, Gql, "MATCH (w:W) RETURN count(w), sum(w.i)"),
                ints([left, sum]),
                "nodes left by {language:?} `{query}`"
            );
        }
    });
}

/// A `CALL` in the body of a `CALL` reads the row its own body starts from.
#[test]
fn a_call_in_a_body_runs_for_each_row() {
    each_call(&CALLS, |language, start, rows| {
        let session = session();
        let query =
            format!("{start} {{ CALL {{ MATCH (:W) RETURN * }} CALL {{ CREATE (:Log) }} }}");
        run(&session, language, &query);
        assert_eq!(
            run(&session, Gql, "MATCH (l:Log) RETURN count(l)"),
            ints([3 * rows]),
            "{language:?} `{query}`"
        );
    });
}
