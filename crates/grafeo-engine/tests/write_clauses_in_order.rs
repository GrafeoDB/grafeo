//! A write clause finishes for every row before the next write clause starts
//! (openCypher runs a query clause by clause; ISO/IEC 39075 13.1 makes each
//! `INSERT`, `SET`, `REMOVE` and `DELETE` a statement whose working table is
//! the whole outcome of the one before it), also when one clause reads or
//! writes what the other does.
//!
//! The oracle is the same statement with a `LIMIT` above the number of rows
//! between the two clauses, which already reads the first one whole.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main write_clauses_in_order::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::database::BatchEdge;
use grafeo_engine::{Config, GrafeoDB};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// The clauses, in Cypher (`INSERT` is GQL's `CREATE`), over rows of `a`, `r`
/// and `b`: a node, its edge and the next node of a cycle, so that each node
/// is `a` in one row and `b` in another.
const CLAUSES: [&str; 21] = [
    "CREATE (a)-[:R]->(:A)",
    "CREATE (:B {n: COUNT { (b)-->(:A) }})",
    "SET a.v = 1",
    "SET b.v = 2",
    "SET a.old = b.v",
    "SET a += {v: 5}",
    "SET a += r",
    "SET a = b",
    "SET b += a",
    "SET r = b",
    "SET a.v = endNode(r).v",
    "SET b.v = CASE WHEN a.k > 1 THEN properties(a).v END",
    "SET a.v = size(labels(b)), a:X",
    "SET a:X",
    "REMOVE b:X",
    "REMOVE b.v",
    "SET a.k = a.k + 1",
    "MERGE (m:P {k: coalesce(a.k, 0) + 1})",
    "MERGE (b)-[:R]->(a)",
    "DETACH DELETE a",
    "DELETE r",
];

const ROWS: &str = "MATCH (a:P)-[r:K]->(b:P) WITH a, r, b ORDER BY a.k";

/// The whole first clause before the second one, whatever they do.
const WHOLE: &str = "WITH a, r, b LIMIT 1000000";

fn in_language(language: &str, query: &str) -> String {
    match language {
        "gql" => query.replace("CREATE", "INSERT"),
        _ => query.to_string(),
    }
}

/// `count` nodes in a cycle, with `k` from 1 and `v` ten times `k`.
fn cycle(count: i64) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let properties = |pairs: &[(&str, i64)]| -> HashMap<PropertyKey, Value> {
        pairs
            .iter()
            .map(|(key, value)| (PropertyKey::new(*key), Value::Int64(*value)))
            .collect()
    };
    let nodes = (1..=count)
        .map(|k| properties(&[("k", k), ("v", 10 * k)]))
        .collect();
    let nodes = db.batch_create_nodes_with_props("P", nodes).unwrap();
    let next = nodes.iter().cycle().skip(1);
    let edges = nodes
        .iter()
        .zip(next)
        .map(|(a, b)| BatchEdge::new(*a, *b, "K"));
    db.batch_create_edges(edges.collect()).unwrap();
    db
}

/// Every node and edge, or the error's text without the id in it: which of
/// the rows meets a deleted node first is not part of the answer.
fn outcome(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    if let Err(error) = db.execute_language(query, language, None) {
        let error = error.to_string();
        assert!(
            error.contains("has been deleted"),
            "{language}: {query}: {error}"
        );
        return vec![error.replace(|c: char| c.is_ascii_digit(), "")];
    }
    let mut lines = Vec::new();
    for read in [
        "MATCH (n) RETURN labels(n), properties(n)",
        "MATCH (x)-[e]->(y) RETURN type(e), properties(e), properties(x), properties(y)",
    ] {
        for row in db.execute_cypher(read).unwrap().rows() {
            lines.push(format!("{row:?}"));
        }
    }
    lines.sort_unstable();
    lines
}

fn assert_in_order(count: i64, clauses: &[&str]) {
    for language in LANGUAGES {
        let plain = in_language(language, &format!("{ROWS} {}", clauses.join(" ")));
        let whole = in_language(
            language,
            &format!("{ROWS} {}", clauses.join(&format!(" {WHOLE} "))),
        );
        let got = outcome(&cycle(count), language, &plain);
        let expected = outcome(&cycle(count), language, &whole);
        assert!(
            got == expected,
            "{language}, {count} rows: {plain}\n got {:?}\nwant {:?}",
            got.iter()
                .filter(|line| !expected.contains(line))
                .take(3)
                .collect::<Vec<_>>(),
            expected
                .iter()
                .filter(|line| !got.contains(line))
                .take(3)
                .collect::<Vec<_>>(),
        );
    }
}

#[test]
fn every_pair_of_write_clauses_runs_in_order() {
    let mut failed = Vec::new();
    for first in CLAUSES {
        for second in CLAUSES {
            // Cypher refuses a MERGE of a node bound before, so the second names its own.
            let second = second.replace("(m:", "(merged:");
            if std::panic::catch_unwind(|| assert_in_order(3, &[first, second.as_str()])).is_err() {
                failed.push(format!("{first} {second}"));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{} pairs differ: {failed:#?}",
        failed.len()
    );
}

/// More rows than one chunk holds: an operator that reads a chunk ahead of
/// its writes only shows there.
#[test]
fn pairs_with_a_merge_run_in_order_over_several_chunks() {
    const MERGE: &str = "MERGE (b)-[:R]->(a)";
    for other in [
        MERGE,
        "CREATE (a)-[:R]->(b)",
        "SET a.k = a.k + 1",
        "DETACH DELETE a",
        "DELETE r",
    ] {
        assert_in_order(2100, &[MERGE, other]);
        assert_in_order(2100, &[other, MERGE]);
    }
}

/// The first and the third clause touch each other, the one between them
/// neither.
#[test]
fn a_clause_in_between_does_not_hide_the_first() {
    for between in ["SET r.seen = true", "CREATE (:Log)"] {
        assert_in_order(3, &["SET a.v = 1", between, "SET a.old = b.v"]);
        assert_in_order(3, &["SET a.old = b.v", between, "SET b.v = 0"]);
        assert_in_order(3, &["SET b.v = 2", between, "DETACH DELETE a"]);
    }
    // A WITH of variables ends no clause either.
    for language in LANGUAGES {
        let [got, expected] = ["WITH a, r, b", WHOLE].map(|with| {
            outcome(
                &cycle(3),
                language,
                &format!("{ROWS} SET a.old = b.v {with} SET b.v = 0"),
            )
        });
        assert_eq!(got, expected, "{language}");
    }
}

/// The three kinds of pair, by value: the later clause reads what the earlier
/// wrote, the earlier reads what the later writes, and both write the same.
#[test]
fn the_three_kinds_of_pair_by_value() {
    let read = |db: &GrafeoDB, query: &str| -> Vec<Value> {
        let result = db.execute_cypher(query).unwrap();
        result.rows().iter().map(|row| row[0].clone()).collect()
    };
    let ints = |values: &[i64]| values.iter().copied().map(Value::Int64).collect::<Vec<_>>();
    for language in LANGUAGES {
        let run = |setup: &str, query: &str| {
            let db = GrafeoDB::new_in_memory();
            db.execute_cypher(setup).unwrap();
            db.execute_language(&in_language(language, query), language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            db
        };
        let two = "CREATE (b:T {v: 20}), (:S {k: 1})-[:K]->(b), (:S {k: 2})-[:K]->(b)";
        let pairs = "MATCH (a:S)-[:K]->(b:T) WITH a, b ORDER BY a.k";
        let db = run(
            two,
            &format!("{pairs} CREATE (b)-[:R]->(:A) CREATE (:B {{n: COUNT {{ (b)-->(:A) }}}})"),
        );
        assert_eq!(
            read(&db, "MATCH (b:B) RETURN b.n"),
            ints(&[2, 2]),
            "{language}"
        );
        let db = run(two, &format!("{pairs} SET a.old = b.v SET b.v = 0"));
        assert_eq!(
            read(&db, "MATCH (a:S) RETURN a.old ORDER BY a.k"),
            ints(&[20, 20]),
            "{language}"
        );
        let db = run(
            "CREATE (x:S {k: 1}), (y:S {k: 2}), (x)-[:K]->(y), (y)-[:K]->(x)",
            "MATCH (a:S)-[:K]->(b:S) WITH a, b ORDER BY a.k SET a.v = 1 SET b.v = 2",
        );
        assert_eq!(
            read(&db, "MATCH (a:S) RETURN a.v"),
            ints(&[2, 2]),
            "{language}"
        );
        // A hub in two rows: the delete runs once its edges are all made.
        let db = run(
            two,
            &format!("{pairs} CREATE (b)-[:R]->(:A) DETACH DELETE b"),
        );
        assert_eq!(
            read(&db, "MATCH (n) RETURN count(*)"),
            ints(&[4]),
            "{language}"
        );
    }
}

/// Through one variable the later clause is the last to write, unless it
/// writes in some rows only: for the properties a map holds, or for the rows
/// a clause in between passes on.
#[test]
fn the_same_variable_written_in_some_rows_only() {
    let node = "CREATE (:T {x: 0})";
    let rows = "UNWIND [{k: 1, ok: true, m: {x: 9}, some: [1]}, \
                {k: 2, ok: false, m: {y: 1}, some: []}] AS row MATCH (a:T)";
    let with = "WITH a, row";
    for language in LANGUAGES {
        for (query, x) in [
            ("SET a.x = row.k SET a += row.m".to_string(), 9),
            ("SET a.x = row.k SET a.x = row.k + 10".to_string(), 12),
            (
                format!("SET a.x = row.k {with} WHERE row.ok SET a.x = 7"),
                7,
            ),
            (
                format!("SET a.x = row.k {with} UNWIND row.some AS one SET a.x = 7"),
                7,
            ),
            (
                format!("{with} ORDER BY row.k DESC SET a.x = row.k {with} SKIP 1 SET a.x = 7"),
                7,
            ),
            ("SET a.x = row.k WITH DISTINCT a SET a.x = 7".to_string(), 7),
        ] {
            let db = GrafeoDB::new_in_memory();
            db.execute_cypher(node).unwrap();
            let query = format!("{rows} {query}");
            db.execute_language(&query, language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            let result = db.execute_cypher("MATCH (a:T) RETURN a.x").unwrap();
            assert_eq!(result.rows()[0][0], Value::Int64(x), "{language}: {query}");
        }
    }
}

/// The plan of a statement over the rows of a [`cycle`], as EXPLAIN shows it.
fn plan(language: &str, query: &str) -> String {
    let query = in_language(language, &format!("EXPLAIN {query}"));
    let db = cycle(3);
    let result = db
        .execute_language(&query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
    let mut plan = String::new();
    for row in result.rows() {
        plan.push_str(&row[0].to_string());
        plan.push('\n');
    }
    plan
}

/// Clauses that cannot see each other pass their rows on one at a time, with
/// no memory for them; the plan says where rows are read whole.
#[test]
fn only_clauses_that_touch_read_their_rows_whole() {
    const SCAN: &str = "MATCH (a:P)";
    for language in LANGUAGES {
        for streams in [
            "SET a.x = 1 SET a.y = 2",
            "SET a.x = 1 SET a.x = 2",
            "SET a.x = a.k SET a.y = a.v + 1",
            "SET a:X REMOVE a:X",
            "SET a.x = 1 SET a:X",
            "CREATE (:A {k: a.k}) CREATE (:B {k: a.k})",
            "CREATE (n:A {k: a.k}) SET n.x = n.k + 1",
            "SET a.x = 1 CREATE (:A {k: a.k})",
            "SET a.x = 1 WITH a SET a.x = 2",
            "SET a += {x: 1} SET a.x = 2",
        ] {
            let plan = plan(language, &format!("{SCAN} {streams}"));
            assert!(!plan.contains("Eager"), "{language}: {streams}:\n{plan}");
        }
        for touching in [
            "SET a.x = 1 SET a.y = a.x",
            "SET a.y = a.x SET a.x = 1",
            "SET a = {x: 1} SET a.y = a.k",
            "SET a:X SET a.x = size(labels(a))",
            "CREATE (a)-[:R]->(:A) CREATE (:B {n: COUNT { (a)-->(:A) }})",
            "CREATE (:A) DETACH DELETE a",
            "SET a.x = 1 DETACH DELETE a",
        ] {
            let plan = plan(language, &format!("{SCAN} {touching}"));
            assert_eq!(
                plan.matches("Eager").count(),
                1,
                "{language}: {touching}:\n{plan}"
            );
        }
    }
}

/// One `SET` may be several operators: its items run in turn for each row,
/// with nothing between them.
#[test]
fn the_items_of_one_set_run_in_turn() {
    for language in LANGUAGES {
        let db = cycle(3);
        let query = "MATCH (a:P) SET a.x = a.k, a.y = a.x + 1, a.x = a.y + 1";
        let plan = plan(language, query);
        assert!(!plan.contains("Eager"), "{language}:\n{plan}");
        db.execute_language(query, language, None).unwrap();
        let result = db
            .execute_cypher("MATCH (a:P) RETURN a.k, a.y, a.x ORDER BY a.k")
            .unwrap();
        for (row, k) in result.rows().iter().zip(1..) {
            assert_eq!(*row, [k, k + 1, k + 2].map(Value::Int64), "{language}");
        }
    }
}

/// The rows of a `CALL` body follow the rule too.
#[test]
fn clauses_in_a_call_body_run_in_order() {
    for language in LANGUAGES {
        let [got, expected] = ["", WHOLE].map(|between| {
            outcome(
                &cycle(3),
                language,
                &format!("CALL {{ {ROWS} SET a.old = b.v {between} SET b.v = 0 }}"),
            )
        });
        assert_eq!(got, expected, "{language}");
    }
}

/// `FOREACH` runs its clauses for one element after the other.
#[test]
fn clauses_in_a_foreach_run_for_each_element() {
    let db = GrafeoDB::new_in_memory();
    db.execute_cypher("CREATE (:Hub {last: 0})").unwrap();
    db.execute_cypher("UNWIND [1, 2, 3] AS k CREATE (:N {k: k})")
        .unwrap();
    db.execute_cypher(
        "MATCH (h:Hub) MATCH (n:N) WITH h, n ORDER BY n.k WITH h, collect(n) AS ns \
         FOREACH (n IN ns | SET n.before = h.last SET h.last = n.k)",
    )
    .unwrap();
    let result = db
        .execute_cypher("MATCH (n:N) RETURN n.before ORDER BY n.k")
        .unwrap();
    let before: Vec<Value> = result.rows().iter().map(|row| row[0].clone()).collect();
    assert_eq!(before, [0, 1, 2].map(Value::Int64));
}

/// The rows held between two clauses count as the statement's memory; past
/// its limit it fails, and what the first clause wrote is gone.
#[test]
fn rows_past_the_memory_limit_leave_nothing_behind() {
    let config = || Config::in_memory().with_spill_limit(0);
    let query = "UNWIND range(1, 200000) AS i CREATE (a:S {i: i}) SET a.x = a.i SET a.y = a.x";
    for language in LANGUAGES {
        let query = in_language(language, query);
        for (config, count) in [
            (config().with_query_memory_limit(1 << 20), 0),
            (config(), 200_000),
        ] {
            let db = GrafeoDB::with_config(config).unwrap();
            let result = db.execute_language(&query, language, None);
            match count {
                0 => {
                    let error = result.expect_err("past the limit").to_string();
                    assert!(error.contains("query memory limit"), "{language}: {error}");
                }
                _ => drop(result.unwrap()),
            }
            let nodes = db.execute_cypher("MATCH (n) RETURN count(n)").unwrap();
            assert_eq!(nodes.rows()[0][0], Value::Int64(count), "{language}");
        }
    }
}
