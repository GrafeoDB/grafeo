//! A clause before a write reads the graph as it was before that write, for
//! every row, as ISO GQL and openCypher define a statement: in `MATCH (n:P)
//! UNWIND range(1, 3) AS i WITH n, i, n.age AS p SET n.age = 100` each row has
//! the first age as `p`, though the three rows share one node.
//!
//! The expected rows come from the statement itself: what it read before the
//! write is what it reads with the write left out. Every statement runs with
//! one row, two, and one more than a chunk holds (2,048).
//!
//! The write itself runs row by row, so it still sees what it did for the rows
//! before (`writes_row_at_a_time.rs`), and a bulk write whose rows cannot meet
//! its own changes does not keep them in memory.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main reads_before_a_write::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::time::Duration;

use grafeo_common::types::Value;
use grafeo_common::utils::error::Error;
use grafeo_engine::{Config, GrafeoDB};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// The rows are what these tests read, not the query timeout: a slow coverage
/// build over the 2,049-row case must not turn them into a test of the 30s
/// default, while a far slower plan still fails a test by name well inside
/// the job's own limit.
const SLOW_BUILD: Duration = Duration::from_secs(600);

/// One row, two, and one more than a chunk holds.
const SIZES: [usize; 3] = [1, 2, 2049];

/// What the rows read, counted per value.
const TAIL: &str = "WITH p, count(*) AS c RETURN p, c";

fn execute(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<Value>>, Error> {
    let result = match language {
        "gql" => db.execute(query),
        _ => db.execute_cypher(query),
    };
    result.map(|result| result.rows().to_vec())
}

fn run(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    execute(db, language, query)
        .unwrap_or_else(|error| panic!("{language} `{query}` failed: {error}"))
}

/// The rows of `query` as text, sorted: the order is not part of the claim.
fn sorted(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    let mut rows: Vec<String> = run(db, language, query)
        .iter()
        .map(|row| format!("{row:?}"))
        .collect();
    rows.sort_unstable();
    rows
}

fn number(db: &GrafeoDB, language: &str, query: &str) -> i64 {
    match run(db, language, query).as_slice() {
        [row] => row[0].as_int64().unwrap(),
        rows => panic!("{language} `{query}`: {rows:?}"),
    }
}

/// The graph `name` for statements of `rows` rows:
/// - `one`: a node with one edge to another;
/// - `hub`: a node with an edge to each of `rows` nodes;
/// - `many`: `rows` nodes, a procedure that writes the node it is given, and
///   one that reads.
fn graph(name: &str, rows: usize, indexed: bool, config: Config) -> GrafeoDB {
    let db = GrafeoDB::with_config(config).unwrap();
    let setup: &[&str] = match name {
        "one" => &["INSERT (:P {name: 'Mia', age: 7})-[:K {w: 7}]->(:Q {name: 'Butch', age: 7})"],
        "hub" => &[
            "INSERT (:P {name: 'Mia', age: 7})",
            "MATCH (h:P) UNWIND range(1, ROWS) AS i INSERT (h)-[:K {w: 7, i: i}]->(:L {i: i})",
        ],
        "many" => &[
            "UNWIND range(1, ROWS) AS i INSERT (:W {i: i, v: 1, c: 0})",
            "CREATE PROCEDURE zero(k INTEGER) RETURNS (done INTEGER) AS \
             { MATCH (m:W {i: $k}) SET m.v = 0 RETURN 1 AS done }",
            "CREATE PROCEDURE one() RETURNS (done INTEGER) AS { RETURN 1 AS done }",
        ],
        other => panic!("no graph {other}"),
    };
    for statement in setup {
        run(&db, "gql", &statement.replace("ROWS", &rows.to_string()));
    }
    if indexed {
        for property in ["name", "i"] {
            db.create_property_index(property).unwrap();
        }
    }
    db
}

/// Adds a line to `wrong` when `reads write tail` does not read what `reads
/// tail` does on an equal graph.
fn check(name: &str, language: &str, [reads, write, tail]: [&str; 3], wrong: &mut Vec<String>) {
    for rows in SIZES {
        for indexed in [false, true] {
            let query = format!("{reads} {write} {tail}").replace("ROWS", &rows.to_string());
            let without = format!("{reads} {tail}").replace("ROWS", &rows.to_string());
            let expected = sorted(
                &graph(
                    name,
                    rows,
                    indexed,
                    Config::in_memory().with_query_timeout(SLOW_BUILD),
                ),
                language,
                &without,
            );
            let found = sorted(
                &graph(
                    name,
                    rows,
                    indexed,
                    Config::in_memory().with_query_timeout(SLOW_BUILD),
                ),
                language,
                &query,
            );
            if found != expected {
                wrong.push(format!(
                    "{language} indexed={indexed} `{query}`: {:?} of {} rows, not {:?} of {}",
                    found.first(),
                    found.len(),
                    expected.first(),
                    expected.len()
                ));
            }
        }
    }
}

/// What a clause can read of a node or an edge.
const READS: &[&str] = &[
    "n.age",
    "n:P",
    "n:Tag",
    "properties(n)",
    "COUNT { (n)-[:K]->() }",
    "r.w",
];

/// Every write clause, in the languages that have it.
const WRITES: &[[&str; 2]] = &[
    ["both", "SET n.age = 100"],
    ["both", "SET n += {age: 100}"],
    ["both", "SET n = {name: 'Mia', age: 100}"],
    ["both", "REMOVE n.age"],
    ["both", "SET n:Tag"],
    ["both", "REMOVE n:P"],
    ["both", "SET r.w = 100"],
    ["both", "DELETE r"],
    ["both", "DETACH DELETE n"],
    ["gql", "INSERT (n)-[:K]->(:Z)"],
    ["cypher", "CREATE (n)-[:K]->(:Z)"],
    ["both", "MERGE (m:P {name: 'Mia'}) ON MATCH SET m.age = 100"],
    [
        "both",
        "MERGE (n)-[k:K]->(z:Q {name: 'Butch'}) ON MATCH SET n.age = 100",
    ],
    ["both", "CALL (n) { SET n.age = 100 RETURN 1 AS one }"],
    ["cypher", "FOREACH (x IN [1] | SET n.age = 100)"],
    ["cypher", "FOREACH (x IN [1] | DETACH DELETE n)"],
];

/// Every read before every write, with and without a `WHERE` between them.
#[test]
fn a_read_before_a_write_does_not_see_it() {
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        for [_, write] in WRITES
            .iter()
            .filter(|[l, _]| ["both", language].contains(l))
        {
            for read in READS {
                for between in ["", "WHERE p IS NOT NULL"] {
                    let reads = format!(
                        "MATCH (n:P)-[r:K]->() UNWIND range(1, ROWS) AS i \
                         WITH n, r, i, {read} AS p {between}"
                    );
                    check("one", language, [&reads, write, TAIL], &mut wrong);
                }
                if *read != "r.w" && !write.contains("r.w") && !write.contains("DELETE r") {
                    let reads =
                        format!("MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, {read} AS p");
                    check("one", language, [&reads, write, TAIL], &mut wrong);
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// Language, graph, the clauses that read, the write.
const SHAPES: &[[&str; 4]] = &[
    // The read is above a clause that reads all its rows first.
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i ORDER BY i WITH n, i, n.age AS p",
        "SET n.age = 100",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, count(*) AS k WITH n, i, n.age AS p",
        "SET n.age = 100",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) WITH collect(n) AS l UNWIND range(1, ROWS) AS i WITH l[0] AS n, i, l[0].age AS p",
        "SET n.age = 100",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i UNWIND [n.age] AS p WITH n, i, p",
        "SET n.age = 100",
    ],
    // A WHERE that reads the graph loses no rows.
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, 1 AS p WHERE n.age = 7",
        "SET n.age = 100",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, 1 AS p WHERE NOT n:Tag",
        "SET n:Tag",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, 1 AS p WHERE n.age = 7",
        "FOREACH (x IN [1] | SET n.age = 100)",
    ],
    // A write that passes its rows on is between the read and the write.
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "SET n.other = i SET n.age = 100",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "SET n.age = p + 1",
    ],
    // An edge in several rows.
    [
        "both",
        "one",
        "MATCH ()-[r:K]->() UNWIND range(1, ROWS) AS i WITH r, i, r.w AS p",
        "SET r.w = 100",
    ],
    [
        "gql",
        "one",
        "MATCH (n:P) FOR i IN range(1, ROWS) LET p = n.age",
        "SET n.age = 100",
    ],
    // A node in several rows through its edges.
    [
        "both",
        "hub",
        "MATCH (h:P)-[r:K]->() WITH h, r, h.age AS p",
        "SET h.age = 100",
    ],
    [
        "both",
        "hub",
        "MATCH (h:P)-[r:K]->() WITH h, r, r.i AS p",
        "DETACH DELETE h",
    ],
    [
        "both",
        "hub",
        "MATCH (h:P)-[r:K]->() WITH h, r, r.i AS p",
        "CALL (h) { SET h.age = 100 RETURN 1 AS one }",
    ],
    [
        "cypher",
        "hub",
        "MATCH (h:P)-[r:K]->() WITH h, r, h.age AS p",
        "FOREACH (x IN [1] | SET h.age = 100)",
    ],
    [
        "cypher",
        "hub",
        "MATCH (h:P)-[r:K]->() WITH h, r, r.i AS p",
        "FOREACH (x IN [1] | DETACH DELETE h)",
    ],
    [
        "both",
        "hub",
        "MATCH ()-[r:K]->() WITH startNode(r) AS s, startNode(r).age AS p",
        "SET s.age = 100",
    ],
    // A pattern that only names the row's node makes no node, so a change of it
    // is one of the row's.
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) SET n.age = 100)",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "CALL (n) { CREATE (n)-[:HAS]->(:Item) SET n.age = 100 RETURN 1 AS one }",
    ],
    [
        "gql",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "CALL (n) { INSERT (n)-[:HAS]->(:Item) SET n.age = 100 RETURN 1 AS one }",
    ],
    [
        "both",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n.age = 100",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "FOREACH (x IN [i] | MERGE (n)-[:HAS {i: x}]->(:Item {i: x}) ON CREATE SET n.age = 100)",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:Tag AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) SET n:Tag)",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:Tag AS p",
        "CALL (n) { CREATE (n)-[:HAS]->(:Item) SET n:Tag RETURN 1 AS one }",
    ],
    [
        "gql",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:Tag AS p",
        "CALL (n) { INSERT (n)-[:HAS]->(:Item) SET n:Tag RETURN 1 AS one }",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:Tag AS p",
        "MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n:Tag",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:Tag AS p",
        "FOREACH (x IN [i] | MERGE (n)-[:HAS {i: x}]->(:Item {i: x}) ON CREATE SET n:Tag)",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:P AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) REMOVE n:P)",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:P AS p",
        "CALL (n) { CREATE (n)-[:HAS]->(:Item) REMOVE n:P RETURN 1 AS one }",
    ],
    [
        "gql",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:P AS p",
        "CALL (n) { INSERT (n)-[:HAS]->(:Item) REMOVE n:P RETURN 1 AS one }",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) SET n.age = 100)",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "CALL (n) { CREATE (n)-[:HAS]->(:Item) SET n.age = 100 RETURN 1 AS one }",
    ],
    [
        "gql",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "CALL (n) { INSERT (n)-[:HAS]->(:Item) SET n.age = 100 RETURN 1 AS one }",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n.age = 100",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "FOREACH (x IN [i] | MERGE (n)-[:HAS {i: x}]->(:Item {i: x}) ON CREATE SET n.age = 100)",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:Tag AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) SET n:Tag)",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:Tag AS p",
        "CALL (n) { CREATE (n)-[:HAS]->(:Item) SET n:Tag RETURN 1 AS one }",
    ],
    [
        "gql",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:Tag AS p",
        "CALL (n) { INSERT (n)-[:HAS]->(:Item) SET n:Tag RETURN 1 AS one }",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:Tag AS p",
        "MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n:Tag",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:Tag AS p",
        "FOREACH (x IN [i] | MERGE (n)-[:HAS {i: x}]->(:Item {i: x}) ON CREATE SET n:Tag)",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:P AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) REMOVE n:P)",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:P AS p",
        "CALL (n) { CREATE (n)-[:HAS]->(:Item) REMOVE n:P RETURN 1 AS one }",
    ],
    [
        "gql",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:P AS p",
        "CALL (n) { INSERT (n)-[:HAS]->(:Item) REMOVE n:P RETURN 1 AS one }",
    ],
    // The change in a body of its own, and a path that only the first row makes.
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) FOREACH (y IN [1] | SET n.age = 100))",
    ],
    [
        "both",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "MERGE (n)-[:HAS]->(:Item) ON CREATE SET n.age = 100",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "FOREACH (x IN [1] | CREATE (n)-[:HAS]->(:Item) FOREACH (y IN [1] | SET n.age = 100))",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "MERGE (n)-[:HAS]->(:Item) ON CREATE SET n.age = 100",
    ],
    // A path MERGE in the body of a CALL.
    [
        "both",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "CALL (n, i) { MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n.age = 100 RETURN 1 AS one }",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n:Tag AS p",
        "CALL (n, i) { MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n:Tag RETURN 1 AS one }",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "CALL (n, i) { MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n.age = 100 RETURN 1 AS one }",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n:Tag AS p",
        "CALL (n, i) { MERGE (n)-[:HAS {i: i}]->(:Item {i: i}) ON CREATE SET n:Tag RETURN 1 AS one }",
    ],
    // The pattern in the inner of two bodies.
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P) WITH n, i, n.age AS p",
        "FOREACH (x IN [1] | FOREACH (y IN [1] | CREATE (n)-[:HAS]->(:Item) SET n.age = 100))",
    ],
    [
        "cypher",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p",
        "FOREACH (x IN [1] | FOREACH (y IN [1] | CREATE (n)-[:HAS]->(:Item) SET n.age = 100))",
    ],
    // The property of an edge that the body merges.
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i MATCH (n:P)-[e:K]->(m) WITH n, m, i, e.w AS p",
        "FOREACH (x IN [i] | MERGE (n)-[r:K]->(m) SET r.w = 100 + x)",
    ],
    // One plain scan, and a write that changes another node than the row's.
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p",
        "MERGE (m:W {i: 1 + ROWS - n.i}) ON MATCH SET m.v = 0",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p",
        "MERGE (m:W {i: 1 + ROWS - n.i}) SET m.v = 0",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) WHERE n.c = 0 WITH n, 1 AS p",
        "MERGE (m:W {i: 1 + ROWS - n.i}) ON MATCH SET m.c = 1",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p, 1 + ROWS - n.i AS k",
        "CALL (k) { MATCH (m:W {i: k}) SET m.v = 0 RETURN 1 AS one }",
    ],
    // The body's `n` is another node than the row's.
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p, 1 + ROWS - n.i AS k",
        "CALL (k) { MATCH (m:W {i: k}) WITH m AS n SET n.v = 0 RETURN 1 AS one }",
    ],
    [
        "gql",
        "many",
        "MATCH (n:W) WITH n, n.v AS p",
        "CALL zero(ROWS) YIELD done",
    ],
    [
        "cypher",
        "many",
        "MATCH (n:W) WITH n, n.v AS p",
        "FOREACH (x IN [n] | MERGE (m:W {i: 1 + ROWS - x.i}) ON MATCH SET m.v = 0)",
    ],
    // Each node in one row, and a write that changes only that node.
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p",
        "SET n.v = 100",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) WHERE n.c = 0 WITH n, 1 AS p",
        "SET n.c = 1",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) WITH collect(n) AS l UNWIND l AS n WITH n, n.v AS p",
        "SET n.v = 100",
    ],
];

/// The other ways one node comes to be in several rows, or a write to change
/// what a later row reads.
#[test]
fn no_shape_of_rows_lets_a_read_see_the_write_above_it() {
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        for [_, name, reads, write] in SHAPES
            .iter()
            .filter(|[l, ..]| ["both", language].contains(l))
        {
            check(name, language, [reads, write, TAIL], &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// The body of a `CALL` is a statement of its own rows: what it reads before
/// its write is what was there when it started for the row.
#[test]
fn a_body_reads_its_own_rows_before_its_write() {
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        let reads = "MATCH (n:P) CALL (n) { UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p";
        for write in [
            "SET n.age = 100",
            "DETACH DELETE n",
            "MERGE (m:P {name: 'Mia'}) ON MATCH SET m.age = 100",
        ] {
            let tail = format!("RETURN p }} {TAIL}");
            check("one", language, [reads, write, &tail], &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// A `MERGE` does not find through its input what it created for an earlier
/// row: a lookup per row, and a subquery before it.
#[test]
fn a_merge_creates_from_the_rows_the_statement_started_with() {
    for language in LANGUAGES {
        for indexed in [false, true] {
            let db = graph("many", 50, indexed, Config::in_memory());
            let query = "UNWIND range(1, 100) AS i MATCH (n:W {i: i}) MERGE (:W {i: i + 50})";
            run(&db, language, query);
            assert_eq!(
                number(&db, language, "MATCH (n:W) RETURN count(*) AS c"),
                100,
                "{language} indexed={indexed} `{query}`"
            );
        }
        for rows in SIZES {
            let db = GrafeoDB::new_in_memory();
            let query = format!(
                "UNWIND range(1, {rows}) AS i WITH i, COUNT {{ MATCH (x:W) WHERE x.i < i }} AS c \
                 MERGE (:W {{i: i, seen: c}})"
            );
            run(&db, language, &query);
            assert_eq!(
                number(&db, language, "MATCH (n:W) RETURN max(n.seen) AS m"),
                0,
                "{language} `{query}`"
            );
        }
    }
}

/// A `MERGE` of a path that makes a node its own input looks up: the nodes it
/// made are no rows of it.
#[test]
fn a_path_merge_does_not_match_the_nodes_it_made() {
    for language in LANGUAGES {
        for indexed in [false, true] {
            let db = graph("many", 50, indexed, Config::in_memory());
            let query = "UNWIND range(1, 100) AS i MATCH (n:W {i: i}) \
                         MERGE (n)-[:R]->(:W {i: i + 50})";
            run(&db, language, query);
            assert_eq!(
                number(&db, language, "MATCH ()-[r:R]->() RETURN count(r) AS c"),
                50,
                "{language} indexed={indexed} `{query}`"
            );
        }
    }
}

/// So does a `CALL` or `FOREACH` that makes the nodes: they are no rows of it
/// either.
#[test]
fn a_body_does_not_get_the_nodes_it_made_as_rows() {
    for (language, body) in [
        ("cypher", "FOREACH (x IN [i] | MERGE (:W {i: x + 50}))"),
        ("cypher", "FOREACH (x IN [i] | CREATE (:W {i: x + 50}))"),
        (
            "cypher",
            "CALL (i) { MERGE (:W {i: i + 50}) RETURN 1 AS one }",
        ),
        ("gql", "CALL (i) { MERGE (:W {i: i + 50}) RETURN 1 AS one }"),
    ] {
        for indexed in [false, true] {
            let db = graph("many", 50, indexed, Config::in_memory());
            let query = format!(
                "UNWIND range(1, 100) AS i MATCH (n:W {{i: i}}) {body} RETURN count(*) AS c"
            );
            assert_eq!(
                number(&db, language, &query),
                50,
                "{language} indexed={indexed} `{query}`"
            );
            assert_eq!(
                number(&db, language, "MATCH (n:W) RETURN count(*) AS c"),
                100,
                "{language} indexed={indexed} `{query}`"
            );
        }
    }
}

/// The list of a `FOREACH` is the condition of its body and reads the graph
/// with it, row by row: a node in two rows is logged once.
#[test]
fn a_foreach_list_sees_the_rows_before() {
    for (list, body) in [
        (
            "n.done IS NULL",
            "CREATE (:Log {name: n.name}) SET n.done = true",
        ),
        (
            "n.name = 'Mia'",
            "CREATE (:Log {name: n.name}) SET n.name = 'Mia W.'",
        ),
    ] {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (:P {name: 'Mia'}), (:P {name: 'Butch'})")
            .unwrap();
        let query = format!(
            "MATCH (n:P) UNWIND [1, 2] AS i \
             FOREACH (x IN CASE WHEN {list} THEN [1] ELSE [] END | {body}) \
             RETURN count(*) AS c"
        );
        assert_eq!(number(&db, "cypher", &query), 4, "`{query}`");
        let logs = if list.contains("Mia") { 1 } else { 2 };
        assert_eq!(
            number(
                &db,
                "cypher",
                "MATCH (l:Log) RETURN count(DISTINCT l.name) AS c"
            ),
            logs,
            "`{query}`"
        );
        assert_eq!(
            number(&db, "cypher", "MATCH (l:Log) RETURN count(*) AS c"),
            logs,
            "`{query}`"
        );
    }
}

/// The write and the body of a `CALL` or `FOREACH` still run row by row: each
/// row starts from what the rows before it left.
#[test]
fn the_write_itself_sees_its_earlier_rows() {
    const AGE: &str = "MATCH (n:P) RETURN n.age AS a";
    for language in LANGUAGES {
        for rows in SIZES {
            let sum = 7 + i64::try_from(rows).unwrap();
            for write in [
                "SET n.age = n.age + 1",
                "CALL (n) { SET n.age = n.age + 1 RETURN 1 AS one }",
                "MERGE (m:P {name: 'Mia'}) ON MATCH SET m.age = m.age + 1",
                "FOREACH (x IN [1] | SET n.age = n.age + 1)",
            ] {
                if language == "gql" && write.starts_with("FOREACH") {
                    continue;
                }
                let db = graph("one", rows, false, Config::in_memory());
                let query = format!(
                    "MATCH (n:P) UNWIND range(1, {rows}) AS i WITH n, i, n.age AS p {write} \
                     WITH count(*) AS c RETURN c"
                );
                run(&db, language, &query);
                assert_eq!(number(&db, language, AGE), sum, "{language} `{query}`");
            }
        }
    }
}

/// A `MERGE` whose rows were all read first, below another write: whichever
/// way the rows came, one at a time from an `UNWIND` or many from a scan, the
/// `MERGE` ends before the next clause starts and each write sees what it did
/// for the rows before.
#[test]
fn a_merge_that_reads_its_rows_first_below_another_write() {
    // The write, a query of what it left, and that number for n rows.
    type Case = (&'static str, &'static str, fn(i64) -> i64);
    const COUNTER: &str = "MATCH (y:Y) RETURN y.n AS n";
    const EDGES: &str = "MATCH ()-[r:R]->() RETURN count(r) AS c";
    let cases: &[Case] = &[
        (
            "MERGE (y:W:Y {k: 1}) SET y.n = coalesce(y.n, 0) + i",
            COUNTER,
            |n| n * (n + 1) / 2,
        ),
        (
            "MERGE (y:W:Y {k: 1}) ON CREATE SET y.n = 1 ON MATCH SET y.n = y.n + 1",
            COUNTER,
            |n| n,
        ),
        (
            "MERGE (y:W:Y {k: 1}) SET y.n = coalesce(y.n, 0) + 1 MERGE (:Q {v: y.n})",
            "MATCH (q:Q) RETURN sum(q.v) AS v",
            |n| n,
        ),
        (
            "MERGE (y:W:Y {k: 1}) ON CREATE SET y.n = 1 ON MATCH SET y.n = y.n + 1 \
             MERGE (:Q {v: y.n})",
            "MATCH (q:Q) RETURN count(q) AS c",
            |_| 1,
        ),
        ("MERGE (y:W:Y {k: 1}) MERGE (y)-[:R]->(w)", EDGES, |n| n),
        ("MERGE (y:W:Y {k: 1}) CREATE (y)-[:R]->(w)", EDGES, |n| n),
        (
            "MERGE (y:W:Y {k: 1}) DETACH DELETE w",
            "MATCH (w:W) RETURN count(w) AS c",
            |_| 1,
        ),
        (
            "MERGE (y:W:Y {k: 1}) DETACH DELETE y",
            "MATCH (w:W) RETURN count(w) AS c",
            |n| n,
        ),
        ("MERGE (w)-[:R]->(y:W {k: 1}) SET y.v = 5", EDGES, |n| n),
        (
            "MERGE (w)-[:R]->(y:W {k: 1}) SET y.v = 5",
            "MATCH (y:W {v: 5}) RETURN count(y) AS c",
            |n| n,
        ),
        (
            "MERGE (w)-[:R]->(y:W {k: 1}) DETACH DELETE y",
            "MATCH (w:W) RETURN count(w) AS c",
            |n| n,
        ),
        (
            "MERGE (y:W:Y {k: 1}) CALL (y) { SET y.n = coalesce(y.n, 0) + 1 RETURN 1 AS one }",
            COUNTER,
            |n| n,
        ),
        (
            "MERGE (y:W:Y {k: 1}) FOREACH (x IN [1, 2] | SET y.n = coalesce(y.n, 0) + x)",
            COUNTER,
            |n| 3 * n,
        ),
    ];
    let mut wrong = Vec::new();
    for language in LANGUAGES {
        for rows in SIZES {
            for feed in [
                "UNWIND range(1, ROWS) AS i MATCH (w:W {i: i})",
                "MATCH (w:W) WITH w, w.i AS i",
                "MATCH (w:W) WITH w, w.i AS i ORDER BY i",
            ] {
                for (write, left, expected) in cases {
                    if language == "gql" && write.contains("FOREACH") {
                        continue;
                    }
                    let db = graph("many", rows, true, Config::in_memory());
                    let feed = feed.replace("ROWS", &rows.to_string());
                    let query = format!("{feed} {write} WITH count(*) AS c RETURN c");
                    let n = i64::try_from(rows).unwrap();
                    let passed_on = number(&db, language, &query);
                    let found = number(&db, language, left);
                    if (passed_on, found) != (n, expected(n)) {
                        wrong.push(format!(
                            "{language} `{query}` gave {passed_on} rows, then `{left}` {found}, \
                             not {}",
                            expected(n)
                        ));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The rows of the memory tests, and a limit far below what holding them
/// takes.
const BULK: usize = 30_000;
const LIMIT: usize = 256 * 1024;

/// Bulk writes whose rows cannot meet their own changes.
const STREAMED: &[[&str; 3]] = &[
    ["both", "many", "MATCH (n:W) WHERE n.c = 0 SET n.c = 1"],
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p SET n.v = p + 1",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) WITH n AS m, n.v AS p SET m.v = p + 1",
    ],
    ["both", "many", "MATCH (n:W) SET n:Tag"],
    ["both", "many", "MATCH (n:W) DETACH DELETE n"],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i SET n.age = i",
    ],
    [
        "both",
        "one",
        "UNWIND range(1, ROWS) AS i MERGE (m:P {name: 'Mia'}) ON MATCH SET m.age = i",
    ],
    // The body changes only the node of its row.
    [
        "both",
        "many",
        "MATCH (n:W) CALL (n) { SET n.v = 0 RETURN 1 AS one } RETURN count(*) AS c",
    ],
    [
        "cypher",
        "many",
        "MATCH (n:W) FOREACH (x IN CASE WHEN n.v = 1 THEN [1] ELSE [] END | SET n.v = 0)",
    ],
    // The input reads no edge, and the MERGE makes no node a lookup asks for.
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MATCH (b:W {i: 1}) MERGE (a)-[r:R]->(b) ON CREATE SET r.n = 0 ON MATCH SET r.n = i",
    ],
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MERGE (a)-[r:R]->(b:Other {name: 'Mia'})",
    ],
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MERGE (b:Other {name: 'Mia'})",
    ],
    // Nor does a body that only merges edges, or makes nodes no lookup asks for.
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MATCH (b:W {i: 1}) FOREACH (_ IN CASE WHEN i > 0 THEN [1] ELSE [] END | MERGE (a)-[:R]->(b))",
    ],
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MATCH (b:W {i: 1}) CALL (a, b) { MERGE (a)-[r:R]->(b) RETURN 1 AS one } RETURN count(*) AS c",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MATCH (b:W {i: 1}) FOREACH (x IN [i] | MERGE (a)-[r:R]->(b) SET r.n = x)",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN ['x', 'y'] | MERGE (g:Tag {name: t}) MERGE (a)-[:HAS]->(g))",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | CREATE (a)-[:HAS]->(:Item {n: t}))",
    ],
    // A stored procedure that only reads.
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) CALL one() YIELD done RETURN count(*) AS c",
    ],
    // A node the pattern makes without a label, and one it only names.
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | FOREACH (u IN [1] | CREATE (x)-[:R]->(:Item) SET x.v = 1))",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | CREATE (x)-[:R]->(:Item) SET x.v = 1)",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a {i: i}) MATCH (b {i: 1}) FOREACH (t IN [1] | CREATE (a)-[:R]->(b))",
    ],
    // The rows hold maps, no nodes.
    [
        "both",
        "one",
        "UNWIND [{name: 'Mia'}] AS row UNWIND range(1, ROWS) AS i WITH row, i WHERE row.name <> '' MERGE (m:P {name: row.name}) ON MATCH SET m.age = i",
    ],
    [
        "both",
        "one",
        "UNWIND range(1, ROWS) AS i CALL (i) { MATCH (n:P) SET n.age = i RETURN 1 AS one } RETURN count(*) AS c",
    ],
    [
        "cypher",
        "one",
        "UNWIND range(1, ROWS) AS i FOREACH (x IN [i] | CREATE (:X {i: x}))",
    ],
    [
        "gql",
        "one",
        "UNWIND range(1, ROWS) AS i INSERT (:X {i: i})",
    ],
    [
        "gql",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i INSERT (n)-[:E]->(:X {i: i})",
    ],
    [
        "gql",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p INSERT (n)-[:E]->(:X {p: p})",
    ],
];

/// Writes that can change what a later row reads: their rows are kept, and
/// count against the statement's memory.
const KEPT: &[[&str; 3]] = &[
    [
        "both",
        "many",
        "MATCH (n:W) WITH n, n.v AS p, n.i AS k CALL (k) { MATCH (m:W {i: k}) WITH m AS n SET n.v = 0 RETURN 1 AS one } RETURN count(*) AS c",
    ],
    [
        "both",
        "one",
        "MATCH (n:P) UNWIND range(1, ROWS) AS i WITH n, i, n.age AS p SET n.age = 100",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) MERGE (m:W {i: n.i}) ON MATCH SET m.v = 0",
    ],
    [
        "both",
        "many",
        "MATCH (n:W) CALL (n) { MATCH (m:W {i: n.i}) SET m.v = 0 RETURN 1 AS one } RETURN count(*) AS c",
    ],
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MERGE (b:W {i: 1})",
    ],
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MERGE (a)-[r:R]->(b:W {i: 0})",
    ],
    [
        "cypher",
        "many",
        "MATCH (n:W) FOREACH (x IN [n] | MERGE (m:W {i: x.i}) ON MATCH SET m.v = 0)",
    ],
    // The lookups ask for the label of the nodes the body makes, or for any.
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | MERGE (b:W {i: 0}))",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) OPTIONAL MATCH (o:Tag {name: 'x'}) FOREACH (t IN ['x', 'y'] | MERGE (g:Tag {name: t}) MERGE (a)-[:HAS]->(g))",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a {i: i}) FOREACH (t IN ['x', 'y'] | MERGE (g:Tag {name: t}) MERGE (a)-[:HAS]->(g))",
    ],
    // The input reads edges: a pattern, a condition, a value.
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) OPTIONAL MATCH (a)-[:R]->(b) FOREACH (_ IN CASE WHEN i > 0 THEN [1] ELSE [] END | MERGE (a)-[:R]->(a))",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) WHERE NOT EXISTS { (a)-[:R]->() } FOREACH (t IN [1] | MERGE (a)-[:R]->(a))",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) WITH a, COUNT { (a)-[:R]->() } AS k FOREACH (t IN [1] | MERGE (a)-[:R]->(a))",
    ],
    // The body changes a node a lookup found.
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | CREATE (a)-[:HAS]->(:Item) SET a.v = 2)",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | CREATE (a)-[:HAS]->(:Item) SET a:Tag)",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) FOREACH (t IN [1] | CREATE (a)-[:HAS]->(:Item) DETACH DELETE a)",
    ],
    [
        "both",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MERGE (a)-[:HAS]->(:Item {i: i}) ON CREATE SET a.v = 2",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MATCH (b:W {i: 1}) FOREACH (x IN [i] | MERGE (a)-[r:R]->(b) SET b.v = x)",
    ],
    [
        "cypher",
        "many",
        "UNWIND range(1, ROWS) AS i MATCH (a:W {i: i}) MATCH (b:W {i: 1}) FOREACH (t IN [1] | MERGE (a)-[r:R]->(b) ON CREATE SET a.v = 2)",
    ],
];

/// Runs each statement of `cases` with [`LIMIT`] bytes for what it holds.
/// `verdict` gets the statement, how many of its writes EXPLAIN shows to read
/// their rows first, and its result.
fn under_the_limit(
    cases: &[[&str; 3]],
    verdict: impl Fn(&str, usize, Result<Vec<Vec<Value>>, Error>),
) {
    for language in LANGUAGES {
        for [_, name, query] in cases
            .iter()
            .filter(|[l, ..]| ["both", language].contains(l))
        {
            let config = Config::in_memory().with_query_memory_limit(LIMIT);
            let db = graph(name, BULK, true, config);
            let query = query.replace("ROWS", &BULK.to_string());
            let plan = rows_first(&db, language, &query);
            verdict(
                &format!("{language} `{query}`"),
                plan,
                execute(&db, language, &query),
            );
        }
    }
}

/// The lines of the plan of `query` marked as reading the rows first.
fn rows_first(db: &GrafeoDB, language: &str, query: &str) -> usize {
    let plan = run(db, language, &format!("EXPLAIN {query}"));
    format!("{plan:?}").matches("[rows first]").count()
}

#[test]
fn a_bulk_write_keeps_no_rows() {
    under_the_limit(STREAMED, |statement, plan, result| {
        assert_eq!(plan, 0, "{statement}");
        if let Err(error) = result {
            panic!("{statement}: {error}");
        }
    });
}

#[test]
fn rows_kept_before_a_write_count_against_the_query_limit() {
    under_the_limit(KEPT, |statement, plan, result| {
        assert_eq!(plan, 1, "{statement}");
        let error = result.expect_err(statement);
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-S001",
            "{statement}: {error}"
        );
    });
}

/// The one row that a `WHERE` leaves counts alone, not with the large values of
/// the 2,047 it drops.
#[test]
fn a_kept_row_does_not_count_the_values_of_dropped_rows() {
    for language in LANGUAGES {
        let db = graph(
            "many",
            2048,
            true,
            Config::in_memory().with_query_memory_limit(LIMIT),
        );
        let kib = "x".repeat(1024);
        for from in [1, 1025] {
            let texts = format!(
                "UNWIND range({from}, {from} + 1023) AS i MATCH (w:W {{i: i}}) SET w.text = '{kib}'"
            );
            run(&db, "gql", &texts);
        }
        let query = "MATCH (n:W) WITH n, n.text AS t WHERE size(t) + n.i = 1029 \
                     MERGE (m:W {i: 6}) ON MATCH SET m.c = size(t)";
        assert_eq!(rows_first(&db, language, query), 1, "{language}");
        run(&db, language, query);
        let changed = number(&db, "gql", "MATCH (m:W {i: 6}) RETURN m.c AS c");
        assert_eq!(changed, 1024, "{language}");
    }
}

/// A `LET`, `FOR` or `UNWIND` can give the name of a scanned node to another
/// one, here to the node of the next row: a `SET` of it writes only once every
/// row is read, or the row after a full chunk would not match any more.
#[test]
fn a_write_of_a_name_given_again_loses_no_row() {
    let nodes = 2100;
    for (language, given) in [
        ("gql", "LET m = q"),
        ("gql", "FOR m IN [q]"),
        ("gql", "UNWIND [q] AS m"),
        ("cypher", "UNWIND [q] AS m"),
    ] {
        let db = graph("many", nodes, true, Config::in_memory());
        let chain = "MATCH (a:W) MATCH (b:W {i: a.i + 1}) INSERT (a)-[:NEXT]->(b)";
        run(&db, "gql", chain);
        let query = format!("MATCH (m:W)-[:NEXT]->(q) WHERE m.v = 1 {given} SET m.v = 2");
        assert_eq!(rows_first(&db, language, &query), 1, "{language} `{query}`");
        run(&db, language, &query);
        let changed = "MATCH (m:W) WHERE m.v = 2 RETURN count(*) AS c";
        let expected = i64::try_from(nodes).unwrap() - 1;
        assert_eq!(
            number(&db, "gql", changed),
            expected,
            "{language} `{query}`"
        );
    }
}

/// EXPLAIN marks one write of a chain, the lowest: it reads the rows whole for
/// all of them. Two clauses that read each other are two chains.
#[test]
fn explain_marks_the_lowest_write_of_a_chain() {
    let db = GrafeoDB::new_in_memory();
    for (language, head) in [
        ("cypher", "MATCH (p:P) UNWIND [1, 2] AS i UNWIND [p] AS q"),
        ("gql", "MATCH (p:P) FOR i IN [1, 2] FOR q IN [p]"),
    ] {
        for (set, writes, marked) in [
            ("SET p.a = i", 1, 0),
            ("SET p.a = i, p.b = i, p.c = i", 3, 0),
            ("SET q.a = i", 1, 1),
            ("SET p.a = i, p.b = i, q.c = i", 3, 1),
            ("SET q.a = i, p.b = i, q.c = i", 3, 1),
        ] {
            let query = format!("EXPLAIN {head} {set}");
            let plan = run(&db, language, &query);
            let Value::String(text) = &plan[0][0] else {
                panic!("{language} `{query}`: {plan:?}");
            };
            let set_lines = text
                .lines()
                .filter(|line| line.trim_start().starts_with("Set"))
                .collect::<Vec<_>>();
            assert_eq!(set_lines.len(), writes, "{language} `{query}`:\n{text}");
            let marks = text.matches("[rows first]").count();
            assert_eq!(marks, marked, "{language} `{query}`:\n{text}");
            let lowest = set_lines.last().unwrap();
            assert_eq!(
                usize::from(lowest.ends_with("[rows first]")),
                marked,
                "{language} `{query}`:\n{text}"
            );
        }
    }
}

/// Whether a write reads its rows first is decided once for a cached plan, so
/// a run of it gives what a first run gives after anything the plan reads has
/// changed: a stored procedure that only read and now writes (or the reverse),
/// an index that came or went, a type that was declared.
#[test]
fn a_cached_plan_keeps_no_answer_that_can_change() {
    const READS: &str = "CREATE OR REPLACE PROCEDURE touch(k INTEGER) RETURNS (n INTEGER) AS { \
                         MATCH (a:Acc {k: $k}) RETURN a.n AS n }";
    const WRITES: &str = "CREATE OR REPLACE PROCEDURE touch(k INTEGER) RETURNS (n INTEGER) AS { \
                          MATCH (a:Acc {k: $k}) SET a.n = a.n + 1 RETURN a.n AS n }";
    let open = |procedure: &str| {
        let db = GrafeoDB::new_in_memory();
        run(
            &db,
            "gql",
            "INSERT (:Acc {k: 1, n: 100})-[:R]->(:Acc {k: 2, n: 200})",
        );
        run(&db, "gql", procedure);
        db
    };
    let left = |db: &GrafeoDB| run(db, "gql", "MATCH (a:Acc) RETURN a.k, a.n ORDER BY a.k");
    let numbers = |values: &[i64]| values.iter().copied().map(Value::Int64).collect::<Vec<_>>();
    let call = "MATCH (a:Acc {k: 1}) UNWIND [1, 2, 3] AS x WITH x, a.n AS before \
                CALL touch(1) YIELD n RETURN before, n ORDER BY x";
    let read = [[100, 100]; 3].map(|row| numbers(&row)).to_vec();
    let wrote = [[100, 101], [100, 102], [100, 103]]
        .map(|row| numbers(&row))
        .to_vec();
    for language in LANGUAGES {
        let db = open(READS);
        for _ in 0..3 {
            assert_eq!(run(&db, language, call), read, "{language}");
        }
        run(&db, "gql", WRITES);
        assert_eq!(run(&db, language, call), wrote, "{language}: now it writes");
        assert_eq!(left(&db), left_after(&open(WRITES), language, call));
        run(&db, "gql", READS);
        let after = [[103, 103]; 3].map(|row| numbers(&row)).to_vec();
        assert_eq!(run(&db, language, call), after, "{language}: now it reads");

        // Writes whose plan has a lookup, with and without its index.
        for write in [
            "MATCH (a:Acc) UNWIND [1, 2, 3] AS x WITH a, x, a.n AS before SET a.n = before + x",
            "UNWIND [1, 2, 1] AS x MATCH (a:Acc {k: x}) SET a.n = a.n + x",
            "UNWIND [1, 2, 1] AS x MATCH (a:Acc {k: x})-[:R]->(b) SET a.k = 7, b.k = 1",
            "MATCH (a:Acc {k: 1}), (b:Acc {k: 2}) MERGE (a)-[r:R]->(b) ON MATCH SET r.n = 1",
            "UNWIND [1, 2] AS x MATCH (a:Acc {k: x}) MERGE (b:Acc {k: x + 1}) \
             ON MATCH SET b.n = 0, b.k = 1",
        ] {
            let reset = "MATCH (a:Acc) DETACH DELETE a";
            let fill = "INSERT (:Acc {k: 1, n: 100})-[:R]->(:Acc {k: 2, n: 200})";
            let expected = left_after(&open(READS), language, write);
            for between in [
                "MATCH (n) RETURN count(n)",
                "CREATE INDEX by_k FOR (a:Acc) ON (a.k)",
                "CREATE NODE TYPE Later (x INTEGER)",
                "DROP INDEX by_k",
            ] {
                run(&db, "gql", between);
                run(&db, "gql", reset);
                run(&db, "gql", fill);
                assert_eq!(
                    left_after(&db, language, write),
                    expected,
                    "{language} `{write}` after `{between}`"
                );
            }
            run(&db, "gql", "DROP NODE TYPE Later");
        }
    }
}

/// What `query` leaves on the `Acc` nodes of `db`.
fn left_after(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    run(db, language, query);
    run(db, "gql", "MATCH (a:Acc) RETURN a.k, a.n ORDER BY a.k, a.n")
}

/// `rows` documents with one text, in a text index.
#[cfg(feature = "text-index")]
fn documents(rows: usize) -> GrafeoDB {
    let db = GrafeoDB::with_config(Config::in_memory().with_query_timeout(SLOW_BUILD)).unwrap();
    run(
        &db,
        "gql",
        &format!("UNWIND range(1, {rows}) AS i INSERT (:Doc {{body: 'lisbon'}})"),
    );
    db.create_text_index("Doc", "body").unwrap();
    db
}

/// A text score weighs every text of the index, so a `SET` of the texts a `WHERE` scores waits for
/// all rows: the rows after the first chunk were scored against the new texts, and stayed as they
/// were.
#[cfg(feature = "text-index")]
#[test]
fn a_text_score_in_a_where_is_read_before_the_texts_change() {
    let write = "MATCH (n:Doc) WHERE text_score(n.body, 'lisbon') < 0.5 SET n.body = 'porto'";
    for language in LANGUAGES {
        for rows in SIZES {
            let db = documents(rows);

            run(&db, language, write);

            assert_eq!(
                number(
                    &db,
                    language,
                    "MATCH (n:Doc) WHERE n.body = 'porto' RETURN count(n)"
                ),
                i64::try_from(rows).unwrap(),
                "{language}, {rows} rows"
            );
        }
    }
}

/// An `INSERT` adds texts to the index, so it waits for the scores of all rows too: it made 2,048
/// documents for 2,049 rows.
#[cfg(feature = "text-index")]
#[test]
fn a_text_score_in_a_where_is_read_before_texts_are_added() {
    let write = "MATCH (n:Doc) WHERE text_score(n.body, 'lisbon') < 0.5 \
                 INSERT (:Doc {body: 'porto'})";
    for rows in SIZES {
        let db = documents(rows);

        run(&db, "gql", write);

        assert_eq!(
            number(
                &db,
                "gql",
                "MATCH (n:Doc) WHERE n.body = 'porto' RETURN count(n)"
            ),
            i64::try_from(rows).unwrap(),
            "{rows} rows"
        );
    }
}

/// A `WITH` before the `SET` reads the score every row has before the first text changes.
#[cfg(feature = "text-index")]
#[test]
fn a_text_score_in_a_with_is_read_before_the_texts_change() {
    let write = "MATCH (n:Doc) WITH n, text_score(n.body, 'lisbon') AS score \
                 SET n.body = 'porto', n.score = score";
    for language in LANGUAGES {
        for rows in SIZES {
            let db = documents(rows);

            run(&db, language, write);

            assert_eq!(
                number(
                    &db,
                    language,
                    "MATCH (n:Doc) RETURN count(DISTINCT n.score)"
                ),
                1,
                "{language}, {rows} rows"
            );
        }
    }
}
