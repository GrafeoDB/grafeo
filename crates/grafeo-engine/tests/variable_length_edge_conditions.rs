//! A condition on a variable-length edge holds for each edge of the path: an
//! inline `WHERE` (Cypher, as Neo4j 5 reads it, and GQL) and a property map
//! (both) check every hop, and may read the row's other variables. Cypher
//! checked its inline `WHERE` against the list of the path's edges, so a
//! variable-length edge with one returned no rows. GQL's ISO name of
//! `collect`, `collect_list`, was not an aggregate.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main variable_length_edge_conditions::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// A chain 0 -> 1 -> 2 -> 3 of KNOWS edges weighing 20, 30 and 5.
fn chain() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {i: 0})-[:KNOWS {w: 20}]->(:P {i: 1})-[:KNOWS {w: 30}]->(:P {i: 2})\
         -[:KNOWS {w: 5}]->(:P {i: 3})",
    )
    .unwrap();
    db
}

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|e| panic!("{language} `{query}`: {e}"))
        .rows()
        .to_vec()
}

fn ints(values: &[i64]) -> Vec<Vec<Value>> {
    values.iter().map(|&v| vec![Value::Int64(v)]).collect()
}

/// Every edge of the path passes the inline `WHERE`: 1 and 2 are reached
/// over edges heavier than 10, 3 is not.
#[test]
fn an_inline_where_holds_for_every_edge() {
    let db = chain();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P {i: 0})-[e:KNOWS*1..3 WHERE e.w > 10]->(b) RETURN b.i AS i ORDER BY i"
            ),
            ints(&[1, 2]),
            "{language}"
        );
    }
}

/// The condition may read a variable of the row.
#[test]
fn an_inline_where_reads_the_row() {
    let db = chain();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "UNWIND [15, 25] AS t MATCH (a:P {i: 0})-[e:KNOWS*1..3 WHERE e.w > t]->(b) \
                 RETURN t, b.i AS i ORDER BY t, i"
            ),
            [
                [Value::Int64(15), Value::Int64(1)],
                [Value::Int64(15), Value::Int64(2)],
            ],
            "{language}: no edge from 0 weighs more than 25"
        );
    }
}

/// After the pattern the edge variable is the list of the path's edges.
#[test]
fn the_edge_variable_is_the_list_after_the_pattern() {
    let db = chain();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P {i: 0})-[e:KNOWS*1..3 WHERE e.w > 10]->(b) \
                 RETURN size(e) AS hops ORDER BY hops"
            ),
            ints(&[1, 2]),
            "{language}"
        );
    }
}

/// A property map checks each edge too, beside an inline `WHERE`.
#[test]
fn a_property_map_and_an_inline_where_together() {
    let db = chain();
    db.execute("MATCH (a:P {i: 0})-[r:KNOWS]->() SET r.kind = 'x'")
        .unwrap();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P {i: 0})-[e:KNOWS*1..3 {kind: 'x'} WHERE e.w > 10]->(b) \
                 RETURN b.i AS i"
            ),
            ints(&[1]),
            "{language}: only the first edge has kind x"
        );
    }
}

/// A single-hop inline `WHERE` reads the one edge, as before.
#[test]
fn a_single_hop_inline_where_reads_the_edge() {
    let db = chain();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a)-[e:KNOWS WHERE e.w < 25]->(b) RETURN a.i AS i ORDER BY i"
            ),
            ints(&[0, 2]),
            "{language}"
        );
    }
}

/// `collect_list` is `collect` under its ISO GQL name.
#[test]
fn collect_list_is_collect() {
    let db = GrafeoDB::new_in_memory();
    assert_eq!(
        rows(
            &db,
            "gql",
            "UNWIND [3, 19] AS x RETURN collect_list(x) AS l"
        ),
        [[Value::List(vec![Value::Int64(3), Value::Int64(19)].into())]]
    );
}

/// Ten nodes, every pair joined both ways by a light edge (`w` 1), and a
/// chain 0 -> 1 -> ... -> 9 of heavy ones (`w` 10).
fn dense() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(0, 9) AS i INSERT (:D {i: i})")
        .unwrap();
    db.execute("MATCH (a:D), (b:D) WHERE a.i <> b.i INSERT (a)-[:R {w: 1}]->(b)")
        .unwrap();
    db.execute("MATCH (a:D), (b:D) WHERE b.i = a.i + 1 INSERT (a)-[:R {w: 10}]->(b)")
        .unwrap();
    db
}

/// The condition is checked during the search: of the 10^8 or so walks of up
/// to eight light or heavy edges from 0, only the heavy chain is walked, so
/// the search stays far inside its budget (enumerating every walk first and
/// filtering them after ran out of it).
#[test]
fn the_condition_prunes_the_search() {
    let db = dense();
    for language in LANGUAGES {
        for query in [
            "MATCH (a:D {i: 0})-[e:R*1..8 WHERE e.w > 5]->(b) RETURN b.i AS i ORDER BY i",
            "MATCH (a:D {i: 0})-[e:R*1..8 {w: 10}]->(b) RETURN b.i AS i ORDER BY i",
        ] {
            assert_eq!(
                rows(&db, language, query),
                ints(&[1, 2, 3, 4, 5, 6, 7, 8]),
                "{language} `{query}`"
            );
        }
    }
}

/// A condition that reads more than the edge and the row (here the path's
/// end node) cannot be checked during the search: it holds for the paths
/// found, as before.
#[test]
fn a_condition_on_the_end_node_still_filters() {
    let db = chain();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH p = (a:P {i: 0})-[:KNOWS*1..3]->(b) \
                 WHERE all(r IN edges(p) WHERE r.w > b.i * 2) RETURN b.i AS i ORDER BY i"
            ),
            ints(&[1, 2]),
            "{language}"
        );
    }
}

/// A pattern from a node an OPTIONAL MATCH did not find matches nothing (it
/// was an internal error).
#[test]
fn a_variable_length_pattern_from_a_null_node_matches_nothing() {
    let db = chain();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "OPTIONAL MATCH (n:Missing) MATCH (n)-[:KNOWS*1..3]->(m) RETURN count(m) AS c"
            ),
            ints(&[0]),
            "{language}"
        );
    }
}

/// Many walks pass the same edges, and conditions that nothing but the search reads keep no
/// path: the rows are those of a query that reads its path.
#[test]
fn conditions_without_a_path_give_the_rows_of_those_with_one() {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(0, 7) AS i INSERT (:P {i: i})")
        .unwrap();
    db.execute(
        "MATCH (a:P), (b:P) WHERE (a.i + b.i) % 3 <> 0 \
         INSERT (a)-[:KNOWS {w: (a.i * 3 + b.i) % 9}]->(b)",
    )
    .unwrap();
    for (part, on_the_path) in [
        ("()-[e:KNOWS WHERE e.w > 2]->()", "e.w > 2"),
        (
            "()-[e:KNOWS WHERE e.w > 2 AND e.w < 7]->()",
            "e.w > 2 AND e.w < 7",
        ),
        ("(:P)-[e:KNOWS WHERE e.w <> 4]->(:P)", "e.w <> 4"),
        ("()-[e:KNOWS WHERE e.w >= s.i]->()", "e.w >= s.i"),
        // The search takes the first half; the filter that holds the whole reads the path
        (
            "()-[e:KNOWS WHERE e.w > 2 AND 10 / e.w > 1]->()",
            "e.w > 2 AND 10 / e.w > 1",
        ),
    ] {
        for hops in ["{1,1}", "{1,3}", "{0,2}", "{2,3}"] {
            let count = |query: &str| rows(&db, "gql", query)[0][0].clone();
            let alone = count(&format!("MATCH (s:P) ({part}){hops} (t) RETURN count(*)"));
            let beside = count(&format!(
                "MATCH p = (s:P) (()-[:KNOWS]->()){hops} (t) \
                 WHERE all(e IN edges(p) WHERE {on_the_path}) RETURN count(p)"
            ));
            assert_eq!(alone, beside, "{part} {hops}");
            assert_ne!(alone, Value::Int64(0), "{part} {hops}");
        }
    }
}

/// One edge under a condition that reads the row around it: each row asks again, also in a
/// subquery.
#[test]
fn an_edge_is_asked_again_for_another_outer_value() {
    let db = chain();
    for (query, expected) in [
        (
            "UNWIND [15, 25, 10] AS t \
             MATCH (:P {i: 0}) (()-[e:KNOWS WHERE e.w > t]->()){1,3} (b) \
             RETURN t + b.i AS n ORDER BY n",
            ints(&[11, 12, 16, 17]),
        ),
        (
            "MATCH (t:P) \
             MATCH (:P {i: 0}) (()-[e:KNOWS WHERE e.w > t.i * 10]->()){1,3} (b) \
             RETURN t.i * 10 + b.i AS n ORDER BY n",
            ints(&[1, 2, 3, 11, 12]),
        ),
        (
            "MATCH (t:P) WHERE EXISTS { \
             MATCH (:P {i: 0}) (()-[e:KNOWS WHERE e.w > t.i * 10]->()){2,3} (b) } \
             RETURN t.i AS n ORDER BY n",
            ints(&[0, 1]),
        ),
        (
            "MATCH (t:P) RETURN COUNT { \
             MATCH (:P {i: 0}) (()-[e:KNOWS WHERE e.w > t.i * 10]->()){1,3} (b) } AS n \
             ORDER BY t.i",
            ints(&[3, 2, 0, 0]),
        ),
    ] {
        assert_eq!(rows(&db, "gql", query), expected, "{query}");
    }
}

/// Two conditions on the edges of one path, one of which calls its edge as the other calls a
/// node of the row: each reads its own names, in either order.
#[test]
fn a_condition_does_not_hide_a_name_that_another_one_reads() {
    for language in LANGUAGES {
        let hops = if language == "gql" {
            "-[:KNOWS]->{1,3}"
        } else {
            "-[:KNOWS*1..3]->"
        };
        let of_the_row = "all(e IN edges(p) WHERE e.w > f.i + 10)";
        let same_name = "all(f IN edges(p) WHERE f.w > 2)";
        let kept = "all(e IN edges(p) WHERE f.keep IS NULL)";
        let both = |a: &str, b: &str| [format!("{a} AND {b}"), format!("{b} AND {a}")];
        for condition in both(of_the_row, same_name) {
            let query = format!(
                "MATCH (f:P) MATCH p = (f){hops}(t) WHERE {condition} \
                 RETURN f.i * 10 + t.i AS n ORDER BY n"
            );
            // 0 to 1 and 2, 1 to 2: the last edge weighs 5
            assert_eq!(
                rows(&chain(), language, &query),
                ints(&[1, 2, 12]),
                "{language} {query}"
            );
        }
        for condition in both(kept, same_name) {
            let db = chain();
            db.execute("MATCH (n:P {i: 1}) SET n.keep = true").unwrap();
            let query =
                format!("MATCH (f:P) MATCH p = (f){hops}(t) WHERE {condition} DETACH DELETE f");
            rows(&db, language, &query);
            // 1 is to stay and 3 has no path
            assert_eq!(
                rows(&db, "gql", "MATCH (n:P) RETURN n.i AS i ORDER BY i"),
                ints(&[1, 3]),
                "{language} {query}"
            );
        }
    }
}

/// A condition that is null for an edge leaves the next one to raise its error; one that is false
/// does not.
#[test]
fn a_null_condition_does_not_hide_the_error_of_the_next() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {i: 0})-[:KNOWS {w: 0}]->(:P {i: 1})")
        .unwrap();
    // The second one calls its edge as the row calls a node, or not
    for name in ["g", "f"] {
        for (language, hops) in [("gql", "-[:KNOWS]->{1,2}"), ("cypher", "-[:KNOWS*1..2]->")] {
            let query = |first: &str| {
                format!(
                    "MATCH p = (f:P {{i: 0}}){hops}(t) WHERE all(e IN edges(p) WHERE {first}) \
                     AND all({name} IN edges(p) WHERE 10 / {name}.w > 1) RETURN count(*) AS n"
                )
            };
            for null in ["e.gone > 2", "f.gone > 2"] {
                let error = db
                    .execute_language(&query(null), language, None)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains("GRAFEO-Q006"), "{language} {name}: {error}");
            }
            assert_eq!(
                rows(&db, language, &query("e.w > 2")),
                ints(&[0]),
                "{language} {name}"
            );
        }
    }
}

/// `rand()` gives each walk an answer of its own, also over an edge that all of them share:
/// one answer kept for that edge would let through all 200 or none.
#[test]
fn a_random_condition_is_asked_for_every_walk() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Hub)-[:R {open: false}]->(:T)")
        .unwrap();
    db.execute("MATCH (h:Hub) UNWIND range(1, 200) AS i INSERT (:S {i: i})-[:R {open: true}]->(h)")
        .unwrap();
    let query = "MATCH (s:S) (()-[e:R WHERE e.open OR rand() < 0.5]->()){2} (t) \
                 RETURN count(*) AS n";
    let Value::Int64(found) = rows(&db, "gql", query)[0][0] else {
        panic!("a count is a number");
    };
    assert!((1..200).contains(&found), "{found}");
}

/// A `CALL` body that changes the edges it searched: its next run reads them as they are then.
#[test]
fn the_next_run_of_a_body_reads_the_changed_edges() {
    let db = chain();
    let query = "UNWIND [1, 2] AS run CALL (run) { \
                 MATCH (:P {i: 0}) (()-[e:KNOWS WHERE e.w > 10]->()){1,3} (b) \
                 MATCH ()-[k:KNOWS]->() SET k.w = 0 \
                 RETURN count(DISTINCT b) AS n } \
                 RETURN n ORDER BY run";
    assert_eq!(rows(&db, "gql", query), ints(&[2, 0]));
}

/// A body that writes the edges and then searches them reads what it wrote for its own row.
#[test]
fn a_body_that_writes_first_searches_the_edges_of_its_row() {
    let query = "UNWIND [20, 10, 30] AS w CALL (w) { \
                 MATCH ()-[k:KNOWS]->() SET k.w = w WITH count(*) AS written \
                 MATCH (:P {i: 0}) (()-[e:KNOWS WHERE e.w > 15]->()){1,3} (b) \
                 RETURN count(b) AS n } \
                 RETURN w + n AS n ORDER BY n";
    assert_eq!(rows(&chain(), "gql", query), ints(&[10, 23, 33]));
}

/// A read in a transaction sees what the transaction wrote before it, also as the same text again.
#[test]
fn a_read_sees_the_earlier_writes_of_its_transaction() {
    let db = chain();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    for (w, found) in [(20, 3), (10, 0), (30, 3)] {
        session
            .execute(&format!("MATCH ()-[k:KNOWS]->() SET k.w = {w}"))
            .unwrap();
        let read = "MATCH (a:P {i: 0}) RETURN \
                    COUNT { MATCH (a) (()-[e:KNOWS WHERE e.w > 15]->()){1,3} (b) } AS n";
        assert_eq!(session.execute(read).unwrap().rows(), ints(&[found]), "{w}");
    }
}

/// A stream left open in a transaction shows what the transaction writes meanwhile. One `SET`
/// changes two edges after the first row: a start searched later sees both changes, never the
/// old value of the edge that an earlier start read. Outside a transaction a stream keeps its
/// snapshot.
#[test]
fn an_open_stream_sees_a_write_of_its_transaction_on_every_edge() {
    let part = "(()-[e:R WHERE e.w = 1]->()){1,2} (z)";
    // Rows of a start, or their count: one start in two reads only the first edge
    let plain = format!("MATCH (s:Start) {part} RETURN s.i AS i, 1 AS n");
    let body = format!(
        "MATCH (s:Start) CALL (s) {{ MATCH (s) {part} RETURN count(*) AS n }} RETURN s.i AS i, n"
    );
    // Each end once: the first edges of a start lead to both hubs
    let ends = format!("MATCH (s:Start) {part} WITH DISTINCT s, z RETURN s.i AS i, 1 AS n");
    // The rows of a start: its own two edges, then the hub's edges behind them
    for (query, in_transaction, expected) in [
        (&plain, true, 2),
        (&body, true, 2),
        (&ends, true, 2),
        (&plain, false, 4),
        (&body, false, 4),
        (&ends, false, 3),
    ] {
        let db = GrafeoDB::new_in_memory();
        for setup in [
            "INSERT (:Hub {n: 1})-[:R {w: 1}]->(:Hub {n: 2})-[:R {w: 1}]->(:End)",
            "UNWIND range(1, 5000) AS i INSERT (:Start {i: i})",
            "MATCH (s:Start), (h:Hub {n: 1}) INSERT (s)-[:R {w: 1}]->(h)",
            "MATCH (s:Start WHERE s.i > 2500), (h:Hub {n: 2}) INSERT (s)-[:R {w: 1}]->(h)",
        ] {
            db.execute(setup).unwrap();
        }
        let mut session = db.session();
        if in_transaction {
            session.begin_transaction().unwrap();
        }
        let mut stream = session
            .execute_streaming_owned(query)
            .unwrap()
            .into_row_iter();
        let mut found = vec![stream.next().unwrap().unwrap()];
        let write = "MATCH (:Hub)-[e:R]->() SET e.w = 2";
        if in_transaction {
            session.execute(write).unwrap();
        } else {
            db.execute(write).unwrap();
        }
        found.extend(stream.map(Result::unwrap));
        let mut of_start = vec![0; 5001];
        for row in found {
            let [Value::Int64(start), Value::Int64(n)] = row[..] else {
                panic!("{query}: {row:?}")
            };
            of_start[usize::try_from(start).unwrap()] += n;
        }
        assert!(
            of_start[2501..].iter().all(|&n| n == expected),
            "{query}, in a transaction: {in_transaction}, the last: {}",
            of_start[5000]
        );
    }
}

/// A search in a statement that writes keeps the answer of a condition on an edge only where no
/// write comes between two of its rows. The same condition with a part that reads the start node
/// is asked for every walk, so its rows are the right ones; `None` stands for an answer that only
/// this comparison gives.
#[test]
fn a_search_in_a_statement_that_writes_gives_the_rows_of_one_that_asks_every_time() {
    // Of the edge alone, and with labels on its ends
    for part in [
        "(()-[e:KNOWS WHERE COND]->()){1,3}",
        "((:P)-[e:KNOWS WHERE COND]->(:P)){1,3}",
    ] {
        let heavy = "e.w > 15";
        let turn = "MATCH ()-[k:KNOWS]->() SET k.w = 40 - k.w";
        let cases = [
            // One write above the search: a SET, a REMOVE of a label, two deletes
            (
                format!(
                    "MATCH (s:P) {part} (t) MATCH ()-[k:KNOWS]->() SET k.w = 0 \
                     RETURN count(*) AS n"
                ),
                Some(ints(&[9])),
            ),
            (
                format!(
                    "MATCH (s:P) {part} (t) WITH DISTINCT t SET t.seen = 1 RETURN count(*) AS n"
                ),
                Some(ints(&[2])),
            ),
            (
                format!("MATCH (s:P) {part} (t) WITH s, t REMOVE t:P RETURN count(*) AS n"),
                Some(ints(&[3])),
            ),
            (
                format!("MATCH (s:P) {part} (t) DETACH DELETE t"),
                Some(vec![]),
            ),
            (
                format!("MATCH (s:P) {part} (t) WITH DISTINCT t DETACH DELETE t"),
                Some(vec![]),
            ),
            (
                format!(
                    "MATCH (s:P) WHERE COUNT {{ MATCH (s) {part} (t) }} > 0 \
                     MATCH (s)-[k:KNOWS]->() SET k.w = 0 RETURN count(*) AS n"
                ),
                Some(ints(&[2])),
            ),
            // A write in an earlier part: 20, 30, 5 become 20, 10, 35
            (
                format!(
                    "{turn} WITH DISTINCT 1 AS one MATCH (s:P) {part} (t) RETURN count(*) AS n"
                ),
                Some(ints(&[2])),
            ),
            (
                format!(
                    "{turn} WITH DISTINCT 1 AS one MATCH (s:P) {part} (t) \
                     RETURN DISTINCT t.i AS n ORDER BY n"
                ),
                Some(ints(&[1, 3])),
            ),
            (
                format!(
                    "MATCH (s:P)-[k:KNOWS]->() SET k.w = 40 - k.w WITH s WHERE COUNT {{ \
                     MATCH (s) {part} (t) }} > 0 SET s.seen = 1 RETURN s.i AS n ORDER BY n"
                ),
                Some(ints(&[0, 2])),
            ),
            // Its rows come while the part before it still writes
            (
                format!(
                    "MATCH (s:P {{i: 0}}) UNWIND [20, 10, 30] AS w MATCH ()-[k:KNOWS]->() \
                     SET k.w = w WITH s, w MATCH (s) {part} (t) \
                     RETURN w * 10 + t.i AS n ORDER BY n"
                ),
                None,
            ),
            // The same with a write above it
            (
                format!(
                    "MATCH (s:P {{i: 0}}) UNWIND [20, 10, 30] AS w MATCH ()-[k:KNOWS]->() \
                     SET k.w = w WITH s, w MATCH (s) {part} (t) SET t.seen = w \
                     RETURN w * 10 + t.i AS n ORDER BY n"
                ),
                None,
            ),
            (
                format!(
                    "MATCH (s:P {{i: 0}}) UNWIND [20, 10, 30] AS w MATCH ()-[k:KNOWS]->() \
                     SET k.w = w WITH s, w, COUNT {{ MATCH (s) {part} (t) }} AS n SET s.seen = n \
                     RETURN n ORDER BY n"
                ),
                None,
            ),
            (
                format!(
                    "MATCH (s:P {{i: 0}}) UNWIND [20, 10, 30] AS w MATCH ()-[k:KNOWS]->() \
                     SET k.w = w WITH s, w CALL (s) {{ MATCH (s) {part} (t) \
                     RETURN count(*) AS n }} SET s.seen = n RETURN n ORDER BY n"
                ),
                None,
            ),
            // The written value counts the edges that the write changes
            (
                format!(
                    "MATCH (s:P)-[k:KNOWS]->() WITH s, k, COUNT {{ MATCH (s) {part} (t) }} AS c \
                     SET k.w = c RETURN c AS n ORDER BY n"
                ),
                Some(ints(&[0, 1, 2])),
            ),
            // An INSERT above it, a chain of two SETs, a second search above the write
            (
                format!("MATCH (s:P) {part} (t) INSERT (t)-[:KNOWS {{w: 99}}]->(:P {{i: 9}})"),
                Some(vec![]),
            ),
            (
                format!(
                    "MATCH (s:P) {part} (t) MATCH ()-[k:KNOWS]->() SET k.w = 0 SET k.v = k.w \
                     RETURN count(*) AS n"
                ),
                Some(ints(&[9])),
            ),
            (
                format!(
                    "MATCH (s:P) {part} (t) MATCH ()-[k:KNOWS]->() SET k.w = 40 - k.w \
                     WITH DISTINCT 1 AS one MATCH (s:P) {part} (t) SET t.seen = 1 \
                     RETURN count(*) AS n"
                ),
                None,
            ),
            // A write before it: of a label, through NEXT, and with EXISTS above the write
            (
                format!(
                    "MATCH (n:P {{i: 2}}) REMOVE n:P WITH DISTINCT 1 AS one MATCH (s) {part} (t) \
                     SET t.seen = 1 RETURN count(*) AS n"
                ),
                None,
            ),
            (
                format!(
                    "{turn} RETURN count(*) AS m NEXT MATCH (s:P) {part} (t) RETURN count(*) AS n"
                ),
                Some(ints(&[2])),
            ),
            (
                format!(
                    "MATCH (s:P)-[k:KNOWS]->() SET k.w = 40 - k.w WITH s WHERE EXISTS {{ \
                     MATCH (s) {part} (t) }} SET s.seen = 1 RETURN s.i AS n ORDER BY n"
                ),
                Some(ints(&[0, 2])),
            ),
            (
                format!(
                    "MATCH (s:P) WHERE EXISTS {{ MATCH (s) {part} (t) }} MATCH (s)-[k:KNOWS]->() \
                     SET k.w = 0 RETURN count(*) AS n"
                ),
                Some(ints(&[2])),
            ),
            // Writes that take their rows in another way: a MERGE, a DELETE of a node and an edge
            (
                format!(
                    "MATCH (s:P) {part} (t) MERGE (m:Seen {{i: t.i}}) SET m.n = 1 \
                     RETURN count(*) AS n"
                ),
                Some(ints(&[3])),
            ),
            (
                format!("MATCH (s:P) {part} (t {{i: 1}}) MATCH (t)-[k:KNOWS]->() DELETE k"),
                Some(vec![]),
            ),
            (
                format!(
                    "MATCH (s:P {{i: 1}}) {part} (t) MATCH (z)-[k:KNOWS]->(l:P {{i: 3}}) \
                     DELETE k, l"
                ),
                Some(vec![]),
            ),
            (
                format!(
                    "UNWIND [1, 2] AS run CALL (run) {{ MATCH (s:P) {part} (t) \
                     RETURN count(*) AS m UNION ALL MATCH ()-[k:KNOWS]->() SET k.w = 0 \
                     RETURN 100 + count(*) AS m }} RETURN m AS n ORDER BY n"
                ),
                None,
            ),
            (
                format!("MATCH (s:P) {part} (t) CALL dim() YIELD n RETURN count(*) AS n"),
                Some(ints(&[3])),
            ),
            // A write in a body, and in a stored procedure before the search and after it
            (
                format!(
                    "UNWIND [1, 2] AS run CALL (run) {{ MATCH (s:P) {part} (t) \
                     WITH count(*) AS found MATCH ()-[k:KNOWS]->() SET k.w = 0 \
                     RETURN max(found) AS n }} RETURN n ORDER BY n"
                ),
                Some(ints(&[0, 3])),
            ),
            (
                format!("CALL dim() YIELD n MATCH (s:P) {part} (t) RETURN count(*) AS n"),
                Some(ints(&[0])),
            ),
            (
                "UNWIND [1, 2] AS run CALL found_and_dim() YIELD n RETURN n ORDER BY n".to_string(),
                Some(ints(&[0, 3])),
            ),
        ]
        .map(|(query, expected)| ("gql", query, expected))
        .into_iter()
        .chain([(
            "cypher",
            "MATCH (s:P)-[e:KNOWS*1..3 WHERE COND]->(t) FOREACH (x IN [1, 2] | SET t.seen = x) \
             RETURN count(*) AS n"
                .to_string(),
            Some(ints(&[3])),
        )]);
        for (language, query, expected) in cases {
            let run = |condition: &str| {
                let db = chain();
                for body in [
                    "dim() RETURNS (n INT64) AS { MATCH ()-[k:KNOWS]->() SET k.w = 0 \
                     RETURN count(*) AS n }"
                        .to_string(),
                    format!(
                        "found_and_dim() RETURNS (n INT64) AS {{ MATCH (s:P) {part} (t) \
                         WITH count(*) AS found MATCH ()-[k:KNOWS]->() SET k.w = 0 \
                         RETURN max(found) AS n }}"
                    ),
                ] {
                    let body = body.replace("COND", condition);
                    db.execute(&format!("CREATE PROCEDURE {body}")).unwrap();
                }
                let found = rows(&db, language, &query.replace("COND", condition));
                let nodes = "MATCH (n) RETURN n.i AS i, n.seen AS seen, labels(n) AS l ORDER BY i";
                let edges = "MATCH ()-[k:KNOWS]->() RETURN k.w AS w ORDER BY w";
                (found, rows(&db, "gql", nodes), rows(&db, "gql", edges))
            };
            let kept = run(heavy);
            assert_eq!(kept, run(&format!("{heavy} AND s.i >= 0")), "{query}");
            if let Some(expected) = expected {
                assert_eq!(kept.0, expected, "{query}");
            }
        }
    }
}

/// An edge that two starts reach at two depths is searched for both, and a condition that reads
/// the start is asked for each start.
#[test]
fn distinct_ends_over_a_shared_edge_are_those_of_each_start() {
    let db = chain();
    for (condition, found) in [
        ("e.w > 10", [1, 2].as_slice()),
        ("e.w > 10 * s.i + 10", &[1, 2]),
        ("e.w <= 10 * s.i + 10", &[3]),
    ] {
        let query = format!(
            "MATCH (s:P) (()-[e:KNOWS WHERE {condition}]->()){{1,3}} (t) \
             RETURN DISTINCT t.i AS i ORDER BY i"
        );
        assert_eq!(rows(&db, "gql", &query), ints(found), "{query}");
    }
}

/// A search for the distinct ends of many starts gives the ends of the paths, and a write of them
/// reaches those nodes only.
#[test]
fn the_distinct_ends_of_many_starts_are_those_of_the_paths() {
    let db = chain();
    db.execute(
        "MATCH (n:P {i: 2}) INSERT (n)-[:KNOWS {w: 50}]->(:Q {i: 4})-[:KNOWS {w: 50}]->(:P {i: 5})",
    )
    .unwrap();
    let steps = "MATCH (s) ((:P)-[:KNOWS]->(:P)){1,3} (t)";
    let read = format!("{steps} RETURN DISTINCT t.i AS i ORDER BY i");
    assert_eq!(rows(&db, "gql", &read), ints(&[1, 2, 3]));
    let write = format!("{steps} WITH DISTINCT t SET t.seen = 1 RETURN count(*) AS n");
    assert_eq!(rows(&db, "gql", &write), ints(&[3]));
    let seen = "MATCH (n WHERE n.seen = 1) RETURN n.i AS i ORDER BY i";
    assert_eq!(rows(&db, "gql", seen), ints(&[1, 2, 3]));
}

/// A plan that runs again from the plan cache has its path when its text reads it, and other
/// values of a parameter give their own rows.
#[test]
fn a_cached_plan_gives_the_same_rows_with_and_without_its_path() {
    let db = chain();
    let part = "MATCH p = (:P {i: 0}) (()-[e:KNOWS WHERE e.w > $min]->()){1,3} (b)";
    for _ in 0..2 {
        for (min, found) in [(10, vec![1, 2]), (25, vec![]), (1, vec![1, 2, 3])] {
            let run = |query: String| {
                let params = [("min".to_string(), Value::Int64(min))].into();
                db.execute_language(&query, "gql", Some(params))
                    .unwrap_or_else(|error| panic!("{query}: {error}"))
                    .rows()
                    .to_vec()
            };
            let unread = run(format!("{part} RETURN b.i AS n ORDER BY n"));
            assert_eq!(unread, ints(&found), "{min}");
            let read = run(format!("{part} RETURN length(p) AS n ORDER BY n"));
            assert_eq!(read, ints(&found), "{min}");
            let paths = run(format!("{part} RETURN p"));
            assert_eq!(paths.len(), found.len(), "{min}");
            assert!(
                paths.iter().all(|row| matches!(row[0], Value::Path { .. })),
                "{min}: {paths:?}"
            );
        }
    }
}

/// A `CALL` without `YIELD` in front changes nothing for conditions on the edges of a path that
/// nothing else reads: the same rows, the same nodes deleted, and an error for an unknown name in
/// one, or for a path that a `WITH` dropped.
#[test]
fn a_call_in_front_changes_nothing_for_conditions_on_the_edges() {
    let steps = "MATCH (a:P) WHERE EXISTS { MATCH (a) ((s:P)-[:KNOWS]->(t:P)){1,2} (b) }";
    let heavy = "MATCH (a:P) WHERE EXISTS \
                 { MATCH (a) ((s)-[e:KNOWS]->(t) WHERE e.w >= LIMIT){1,2} (b) } \
                 RETURN a.i AS i ORDER BY i";
    let named =
        "OPTIONAL MATCH p = (a)-[:KNOWS*1..2]->(b) WHERE all(e IN edges(p) WHERE e.w > LIMIT)";
    let named_cypher = named.replace("edges(", "relationships(");
    let ends = "RETURN a.i * 10 + coalesce(b.i, 9) AS i ORDER BY i";
    for call in ["", "CALL one() "] {
        let run = |language: &str, query: &str| {
            let db = chain();
            db.execute("CREATE PROCEDURE one() RETURNS (n INT64) AS { RETURN 7 AS n }")
                .unwrap();
            let result = db.execute_language(&format!("{call}{query}"), language, None);
            let left = rows(&db, "gql", "MATCH (n:P) RETURN n.i AS i ORDER BY i");
            result
                .map(|result| (result.rows().to_vec(), left))
                .map_err(|error| error.to_string())
        };
        let all = ints(&[0, 1, 2, 3]);
        for (language, query, found) in [
            ("gql", heavy.replace("LIMIT", "a.i * 25"), ints(&[0, 1])),
            (
                "gql",
                format!("MATCH (a:P) {} {ends}", named.replace("LIMIT", "10")),
                ints(&[1, 2, 12, 29, 39]),
            ),
            (
                "cypher",
                format!("MATCH (a:P) {} {ends}", named_cypher.replace("LIMIT", "10")),
                ints(&[1, 2, 12, 29, 39]),
            ),
        ] {
            assert_eq!(
                run(language, &query),
                Ok((found, all.clone())),
                "{call}{query}"
            );
        }
        assert_eq!(
            run("gql", &format!("{steps} DETACH DELETE a")),
            Ok((vec![], ints(&[3]))),
            "{call}"
        );
        for (language, query, unknown) in [
            ("gql", heavy.replace("LIMIT", "nope"), "nope"),
            (
                "gql",
                format!("MATCH (a:P) {} {ends}", named.replace("LIMIT", "nope")),
                "nope",
            ),
            (
                "cypher",
                format!(
                    "MATCH (a:P) {} WITH a, b \
                     RETURN all(e IN relationships(p) WHERE e.w > 10) AS i",
                    named_cypher.replace("LIMIT", "10")
                ),
                "p",
            ),
        ] {
            let error = run(language, &query).unwrap_err();
            assert!(
                error.contains(&format!("Undefined variable '{unknown}'")),
                "{call}{query}: {error}"
            );
        }
    }
}

/// Behind a `CALL` without `YIELD` a condition on the edges still ends the search: only the heavy
/// chain is walked, as in [`the_condition_prunes_the_search`].
#[test]
fn a_call_in_front_leaves_the_condition_in_the_search() {
    let db = dense();
    db.execute("CREATE PROCEDURE one() RETURNS (n INT64) AS { RETURN 7 AS n }")
        .unwrap();
    let all = [1, 2, 3, 4, 5, 6, 7, 8];
    for (language, query) in [
        (
            "gql",
            "MATCH (a:D {i: 0}) (()-[e:R WHERE e.w > 5]->()){1,8} (b) RETURN b.i AS i ORDER BY i",
        ),
        (
            "gql",
            "MATCH (a:D {i: 0}) (()-[e:R WHERE e.w > 5]->()){1,8} (b) \
             RETURN DISTINCT b.i AS i ORDER BY i",
        ),
        (
            "cypher",
            "MATCH (a:D {i: 0})-[e:R*1..8 WHERE e.w > 5]->(b) RETURN b.i AS i ORDER BY i",
        ),
    ] {
        let query = format!("CALL one() {query}");
        assert_eq!(rows(&db, language, &query), ints(&all), "{query}");
    }
}

/// A `CALL` without `YIELD` whose columns have the names of an edge, a node or the path of a
/// repeated pattern: its conditions read the pattern's own, and a subquery's pattern that names a
/// column stays an error.
#[test]
fn a_column_of_a_call_is_never_read_as_the_edge_of_a_search() {
    let db = chain();
    db.execute(
        "CREATE PROCEDURE odd() RETURNS (e INT64, x INT64, q INT64) \
         AS { RETURN 7 AS e, 8 AS x, 9 AS q }",
    )
    .unwrap();
    for query in [
        "MATCH (a:P {i: 0}) (()-[e:KNOWS WHERE e.w > 10]->()){1,3} (b) RETURN b.i AS i ORDER \
         BY i",
        "MATCH (a:P {i: 0}) ((x:P)-[e:KNOWS WHERE e.w > 10]->(y:P)){1,3} (b) \
         RETURN b.i AS i ORDER BY i",
        "MATCH q = (a:P {i: 0}) (()-[e:KNOWS WHERE e.w > 10]->()){1,3} (b) \
         RETURN b.i AS i ORDER BY i",
        "MATCH q = (a:P {i: 0}) (()-[e:KNOWS WHERE e.w > 10]->()){1,3} (b) \
         RETURN length(q) AS i ORDER BY i",
    ] {
        assert_eq!(rows(&db, "gql", query), ints(&[1, 2]), "{query}");
        let called = format!("CALL odd() {query}");
        assert_eq!(rows(&db, "gql", &called), ints(&[1, 2]), "{called}");
    }
    // A condition that reads a column of the call, and one that raises on the last edge
    let column = "CALL odd() MATCH (a:P {i: 0}) (()-[k:KNOWS WHERE k.w > x]->()){1,3} (b) \
                  RETURN b.i AS i ORDER BY i";
    assert_eq!(rows(&db, "gql", column), ints(&[1, 2]));
    let raising = "MATCH (a:P {i: 0}) (()-[k:KNOWS WHERE 10 / (k.w - 5) < 9]->()){1,3} (b) \
                   RETURN b.i AS i";
    let plain = db.execute(raising).unwrap_err().to_string();
    let called = db.execute(&format!("CALL odd() {raising}"));
    assert_eq!(called.unwrap_err().to_string(), plain);
    // Conditions that read a variable of the row, or hold a subquery, and one that raises only on
    // an edge that another condition drops: as without the call, rows or error
    for query in [
        "MATCH (a:P {i: 0}) (()-[k:KNOWS WHERE k.w > a.i + 10]->()){1,3} (b) RETURN b.i AS i \
         ORDER BY i",
        "MATCH (a:P {i: 0}) ((u)-[k:KNOWS]->(v) WHERE EXISTS { MATCH (v)-[:KNOWS]->() }){1,3} \
         (b) RETURN b.i AS i ORDER BY i",
        "MATCH (a:P {i: 0}) (()-[k:KNOWS WHERE k.w > 10 AND 10 / (k.w - 5) < 9]->()){1,3} (b) \
         RETURN b.i AS i ORDER BY i",
        "MATCH (a:P {i: 0}) (()-[k:KNOWS WHERE 10 / (k.w - 5) < 9]->()){1,3} (b {i: 1}) \
         RETURN b.i AS i ORDER BY i",
    ] {
        let outcome = |query: &str| {
            (db.execute(query).map(|result| result.rows().to_vec()))
                .map_err(|error| error.to_string())
        };
        assert_eq!(
            outcome(&format!("CALL odd() {query}")),
            outcome(query),
            "{query}"
        );
    }
    let named = "CALL odd() MATCH (a:P) WHERE EXISTS \
                 { MATCH (a) (()-[k:KNOWS WHERE k.w > 10]->()){1,3} (x) } DETACH DELETE a";
    let error = db.execute(named).unwrap_err().to_string();
    assert!(error.contains("YIELD"), "{error}");
    assert_eq!(db.node_count().unwrap(), 4);
}
