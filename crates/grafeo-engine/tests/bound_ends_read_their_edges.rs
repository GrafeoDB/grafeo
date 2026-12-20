//! A `MATCH` after the rows that bind one of its nodes or its edge reads that row's edges, not
//! the whole label of its other end: the work is bounded by the input rows and the edges they
//! match, in GQL and Cypher, for a bound far end, middle node and edge, in each direction, bound
//! by a whole label and by one row, a null bound node, a self-loop, and a bound node of high
//! degree.
//!
//! Each case states its input (the clauses that bind the variable) and the `MATCH` after it.
//! The reads of the input alone are measured with the same input, so the bound is what the
//! `MATCH` adds: at most [`READS_PER_ITEM`] per input row and matched edge.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main bound_ends_read_their_edges::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::{Config, GrafeoDB};

/// People and cities; the first half of the people live in the city of their number.
const PEOPLE: i64 = 1000;
/// People with a `KNOWS` edge to themselves.
const LOOPS: i64 = 10;
/// People who visit the one hub.
const VISITORS: i64 = 50;
/// Rows that each bind the hub.
const HUB_ROWS: i64 = 200;
/// The reads the `MATCH` may add per input row and per edge it matches.
const READS_PER_ITEM: u64 = 20;

/// `(:Person {i})` and `(:City {i})` for `i` in 1 to [`PEOPLE`]; person `i` of the first half
/// `-[:LIVES_IN {i}]->` city `i` `-[:PART_OF]->` the one `(:Country)`; the first [`LOOPS`]
/// people `-[:KNOWS]->` themselves, and the first [`VISITORS`] `-[:VISITS]->` the one `(:Hub)`.
fn town() -> GrafeoDB {
    // The cases before the planner reads a row's edges take seconds in a debug build.
    let db = GrafeoDB::with_config(Config::in_memory().without_query_timeout()).unwrap();
    let half = PEOPLE / 2;
    for query in [
        format!("UNWIND range(1, {PEOPLE}) AS i CREATE (:Person {{i: i}}), (:City {{i: i}})"),
        "CREATE (:Country), (:Hub)".to_string(),
        format!(
            "MATCH (p:Person), (c:City), (k:Country) WHERE p.i = c.i AND p.i <= {half} \
             CREATE (p)-[:LIVES_IN {{i: p.i}}]->(c), (c)-[:PART_OF]->(k)"
        ),
        format!("MATCH (p:Person) WHERE p.i <= {LOOPS} CREATE (p)-[:KNOWS]->(p)"),
        format!("MATCH (p:Person), (h:Hub) WHERE p.i <= {VISITORS} CREATE (p)-[:VISITS]->(h)"),
    ] {
        db.execute_language(&query, "cypher", None).unwrap();
    }
    db
}

struct Case {
    name: &'static str,
    /// The clauses that bind the variable, ending in a `WITH` or a `CALL`.
    input: String,
    /// The `MATCH` that reads the bound variable, and its count.
    rest: &'static str,
    /// What `count(*)` gives.
    count: i64,
    /// The edges the `MATCH` matches, over all rows.
    edges: i64,
    /// Whether the bound fails today: the case is then an expected failure.
    scans_today: bool,
}

fn cases() -> Vec<Case> {
    let half = PEOPLE / 2;
    let cities = "MATCH (c:City) WITH c".to_string();
    let people = "MATCH (p:Person) WITH p".to_string();
    let roads = "MATCH ()-[x:LIVES_IN]->() WITH x".to_string();
    let city = "MATCH (c:City {i: 1}) WITH c".to_string();
    let road = "MATCH ()-[x:LIVES_IN {i: 1}]->() WITH x".to_string();
    vec![
        Case {
            name: "far end, outgoing",
            input: cities.clone(),
            rest: "MATCH (p:Person)-[:LIVES_IN]->(c)",
            count: half,
            edges: half,
            scans_today: false,
        },
        Case {
            name: "far end, incoming",
            input: people.clone(),
            rest: "MATCH (c:City)<-[:LIVES_IN]-(p)",
            count: half,
            edges: half,
            scans_today: false,
        },
        Case {
            name: "far end, undirected",
            input: cities.clone(),
            rest: "MATCH (p:Person)-[:LIVES_IN]-(c)",
            count: half,
            edges: half,
            scans_today: false,
        },
        Case {
            name: "middle node",
            input: cities,
            rest: "MATCH (p:Person)-[:LIVES_IN]->(c)-[:PART_OF]->(k:Country)",
            count: half,
            edges: 2 * half,
            scans_today: false,
        },
        Case {
            name: "edge, outgoing",
            input: roads.clone(),
            rest: "MATCH (a)-[x]->(b)",
            count: half,
            edges: half,
            scans_today: true,
        },
        Case {
            name: "edge, incoming",
            input: roads.clone(),
            rest: "MATCH (b)<-[x]-(a)",
            count: half,
            edges: half,
            scans_today: true,
        },
        Case {
            name: "edge, undirected",
            input: roads,
            rest: "MATCH (a)-[x]-(b)",
            count: 2 * half,
            edges: 2 * half,
            scans_today: true,
        },
        // One input row: the allowance is then far below a single scan of the other end's
        // label or of the edges, which a whole label as input would allow.
        Case {
            name: "one far end, outgoing",
            input: city.clone(),
            rest: "MATCH (p:Person)-[:LIVES_IN]->(c)",
            count: 1,
            edges: 1,
            scans_today: true,
        },
        Case {
            name: "one far end, incoming",
            input: "MATCH (p:Person {i: 1}) WITH p".to_string(),
            rest: "MATCH (c:City)<-[:LIVES_IN]-(p)",
            count: 1,
            edges: 1,
            scans_today: true,
        },
        Case {
            name: "one far end, undirected",
            input: city.clone(),
            rest: "MATCH (p:Person)-[:LIVES_IN]-(c)",
            count: 1,
            edges: 1,
            scans_today: true,
        },
        Case {
            name: "one middle node",
            input: city,
            rest: "MATCH (p:Person)-[:LIVES_IN]->(c)-[:PART_OF]->(k:Country)",
            count: 1,
            edges: 2,
            scans_today: true,
        },
        Case {
            name: "one edge, outgoing",
            input: road.clone(),
            rest: "MATCH (a)-[x]->(b)",
            count: 1,
            edges: 1,
            scans_today: true,
        },
        Case {
            name: "one edge, incoming",
            input: road.clone(),
            rest: "MATCH (b)<-[x]-(a)",
            count: 1,
            edges: 1,
            scans_today: true,
        },
        Case {
            name: "one edge, undirected",
            input: road,
            rest: "MATCH (a)-[x]-(b)",
            count: 2,
            edges: 2,
            scans_today: true,
        },
        Case {
            name: "null bound node",
            input: "OPTIONAL MATCH (c:Nowhere) WITH c".to_string(),
            rest: "MATCH (p:Person)-[:LIVES_IN]->(c)",
            count: 0,
            edges: 0,
            scans_today: true,
        },
        Case {
            name: "self-loop",
            input: "MATCH (p:Person)-[:KNOWS]->(p) WITH p".to_string(),
            rest: "MATCH (q:Person)-[:KNOWS]->(p)",
            count: LOOPS,
            edges: LOOPS,
            scans_today: true,
        },
        Case {
            name: "rows times degree",
            input: format!("UNWIND range(1, {HUB_ROWS}) AS i MATCH (h:Hub) WITH h"),
            rest: "MATCH (p:Person)-[:VISITS]->(h)",
            count: HUB_ROWS * VISITORS,
            edges: HUB_ROWS * VISITORS,
            scans_today: false,
        },
        // The two shapes of elements_beside_nulls.rs: a far end bound after a batch of nulls,
        // and an edge bound row by row after an OPTIONAL MATCH and a sort.
        Case {
            name: "far end after a batch of nulls",
            input: format!(
                "CALL {{ UNWIND range(1, {PEOPLE}) AS i RETURN null AS x \
                 UNION ALL MATCH (x:City) RETURN x }}"
            ),
            rest: "MATCH (p:Person)-[:LIVES_IN]->(x)",
            count: half,
            edges: half,
            scans_today: false,
        },
        Case {
            name: "edge after an OPTIONAL MATCH and a sort",
            input: "MATCH (p:Person) OPTIONAL MATCH (p)-[x:LIVES_IN]->(c) \
                    WHERE COUNT { MATCH (c)-[:PART_OF]->(k) } > 0 WITH x ORDER BY x.i DESC"
                .to_string(),
            rest: "MATCH ()-[x]->()",
            count: half,
            edges: half,
            scans_today: true,
        },
    ]
}

/// The count and the reads of `query`.
fn run(db: &GrafeoDB, language: &str, query: &str) -> (Value, u64) {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
    (result.rows()[0][0].clone(), result.rows_scanned().unwrap())
}

#[test]
fn a_match_after_a_bound_end_reads_its_rows_edges() {
    let db = town();
    for language in ["gql", "cypher"] {
        for case in cases() {
            let (rows, input_reads) = run(
                &db,
                language,
                &format!("{} RETURN count(*) AS n", case.input),
            );
            let Value::Int64(rows) = rows else {
                panic!("{language}: {}: the input's count is {rows:?}", case.name)
            };
            let query = format!("{} {} RETURN count(*) AS n", case.input, case.rest);
            let (count, reads) = run(&db, language, &query);
            assert_eq!(count, Value::Int64(case.count), "{language}: {query}");

            let items = u64::try_from(rows + case.edges).unwrap();
            let bounded = || {
                assert!(
                    reads <= input_reads + READS_PER_ITEM * items,
                    "{language}: {}: {reads} reads, {input_reads} for the input, \
                     {rows} rows and {} edges: {query}",
                    case.name,
                    case.edges
                );
            };
            if case.scans_today {
                xfail(
                    "a MATCH whose end or edge the input binds reads that row's edges",
                    "fix in 0.6.5",
                    bounded,
                );
            } else {
                bounded();
            }
        }
    }
}

/// A strict expected failure: `body` must panic (the behavior `spec` names is not there yet,
/// `issue` tracks it); if it passes, the test fails so the mark is removed.
fn xfail(spec: &str, issue: &str, body: impl FnOnce()) {
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).is_err();
    assert!(
        failed,
        "XPASS: {spec} ({issue}) holds now; remove the xfail"
    );
}
