//! A name that a clause leaves out is free in the writes behind it: `WITH b
//! INSERT (x)` makes a new node whatever `x` was before, and one that is bound
//! again is the element it is now. Cypher's CREATE says what is right.

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

/// 1 to 2 to 3 by `:F`, with the edges numbered from 11.
fn chain() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:N {k: 1})-[:F {k: 11}]->(:N {k: 2})-[:F {k: 12}]->(:N {k: 3})")
        .unwrap();
    db.execute("MATCH (a:N {k: 2}), (b:N {k: 3}) INSERT (b)-[:F {k: 13}]->(a)")
        .unwrap();
    db
}

/// The nodes and the edges of `db`, sorted.
fn store(db: &GrafeoDB) -> [Vec<String>; 2] {
    [
        "MATCH (n) RETURN n.k AS k, labels(n) AS l",
        "MATCH (a)-[e]->(b) RETURN a.k AS a, type(e) AS t, e.k AS k, b.k AS b",
    ]
    .map(|query| {
        let result = db.execute(query).unwrap();
        let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
        rows.sort();
        rows
    })
}

/// Runs `gql` and `cypher` on a graph each, and expects the same graph with
/// `nodes` and `edges` more than before.
fn same(gql: &str, cypher: &str, nodes: usize, edges: usize) {
    let [by_gql, by_cypher] = [chain(), chain()];
    by_gql
        .execute(gql)
        .unwrap_or_else(|error| panic!("{gql}: {error}"));
    by_cypher
        .execute_cypher(cypher)
        .unwrap_or_else(|error| panic!("{cypher}: {error}"));
    let after = store(&by_gql);
    assert_eq!(after, store(&by_cypher), "{gql}");
    let before = store(&chain());
    assert_eq!(
        [
            after[0].len() - before[0].len(),
            after[1].len() - before[1].len()
        ],
        [nodes, edges],
        "{gql}"
    );
}

/// Three rows, each with a `b`, and `x` left out.
#[test]
fn a_dropped_name_makes_a_new_element() {
    for (kept, rows) in [
        ("WITH b", 3),
        ("WITH DISTINCT b", 3),
        ("WITH b ORDER BY b.k LIMIT 2", 2),
        ("WITH b WHERE b.k > 1", 2),
        ("WITH b, count(*) AS c", 3),
        ("WITH b, x AS y", 3),
        ("WITH b, x WITH b", 3),
    ] {
        for (write, nodes, edges) in [
            ("(x)", 1, 0),
            ("(x:Z {k: b.k})", 1, 0),
            ("(b)-[:R]->(x)", 1, 1),
            ("(x)-[:R]->(b)", 1, 1),
            ("(b)-[:R]->(x:Z {k: b.k})", 1, 1),
            // Twice in one write: one node
            ("(x:Z {k: b.k})-[:R]->(x)", 1, 1),
            ("(x:Z {k: b.k}), (x)-[:R]->(b)", 1, 1),
            ("(b)-[:R]->(x), (x)-[:R]->(b)", 1, 2),
            // The name of the edge
            ("(b)-[e:R {k: b.k}]->(b)", 0, 1),
            ("(e:Z {k: b.k})", 1, 0),
        ] {
            let query = |word: &str| format!("MATCH (b)-[e:F]->(x) {kept} {word} {write}");
            same(
                &query("INSERT"),
                &query("CREATE"),
                rows * nodes,
                rows * edges,
            );
        }
        let merge = format!("MATCH (b)-[e:F]->(x) {kept} MERGE (x:Z {{k: b.k}})");
        same(&merge, &merge, rows, 0);
        let merge = format!("MATCH (b)-[e:F]->(x) {kept} MERGE (b)-[:R]->(x:Z {{k: b.k}})");
        same(&merge, &merge, rows, rows);
    }
}

/// A clause between, a subquery, and a second write.
#[test]
fn a_dropped_name_is_free_behind_other_clauses() {
    let start = "MATCH (b)-[:F]->(x) WITH b";
    for (gql, cypher, nodes, edges) in [
        (
            "FOR i IN [1, 2] INSERT (x:Z {k: i})",
            "UNWIND [1, 2] AS i CREATE (x:Z {k: i})",
            6,
            0,
        ),
        (
            "LET i = b.k INSERT (x:Z {k: i})-[:R]->(b)",
            "WITH b, b.k AS i CREATE (x:Z {k: i})-[:R]->(b)",
            3,
            3,
        ),
        (
            "CALL (b) { INSERT (x:Z {k: b.k}) RETURN 1 AS one } RETURN one",
            "CALL (b) { CREATE (x:Z {k: b.k}) RETURN 1 AS one } RETURN one",
            3,
            0,
        ),
        (
            "CALL (b) { MATCH (b)-[:F]->(y) WITH b INSERT (y:Z {k: b.k}) RETURN 1 AS one } RETURN one",
            "CALL (b) { MATCH (b)-[:F]->(y) WITH b CREATE (y:Z {k: b.k}) RETURN 1 AS one } RETURN one",
            3,
            0,
        ),
        (
            "INSERT (x:Z {k: 1}) WITH b INSERT (x:Z {k: 2})",
            "CREATE (x:Z {k: 1}) WITH b CREATE (x:Z {k: 2})",
            6,
            0,
        ),
        // Bound again: the node it is now, or dropped once more
        (
            "MATCH (x)-[:F]->(b) INSERT (x)-[:R]->(b)",
            "MATCH (x)-[:F]->(b) CREATE (x)-[:R]->(b)",
            0,
            3,
        ),
        (
            "MATCH (x)-[:F]->(b) WITH b INSERT (x:Z {k: b.k})-[:R]->(b)",
            "MATCH (x)-[:F]->(b) WITH b CREATE (x:Z {k: b.k})-[:R]->(b)",
            3,
            3,
        ),
    ] {
        same(
            &format!("{start} {gql}"),
            &format!("{start} {cypher}"),
            nodes,
            edges,
        );
    }
    same(
        "MATCH (b)-[:F]->(x) RETURN b NEXT INSERT (x:Z {k: b.k})",
        "MATCH (b)-[:F]->(x) WITH b CREATE (x:Z {k: b.k})",
        3,
        0,
    );
}

/// A name that the rows still have is the element it was.
#[test]
fn a_kept_name_stays_bound() {
    for (gql, cypher, edges) in [
        (
            "MATCH (b)-[:F]->(x) WITH b, x INSERT (b)-[:R]->(x)",
            "MATCH (b)-[:F]->(x) WITH b, x CREATE (b)-[:R]->(x)",
            3,
        ),
        (
            "MATCH (b)-[:F]->(x) WITH * INSERT (b)-[:R]->(x)",
            "MATCH (b)-[:F]->(x) WITH * CREATE (b)-[:R]->(x)",
            3,
        ),
        (
            "MATCH (b)-[:F]->(x) WITH b AS x INSERT (x)-[:R]->(x)",
            "MATCH (b)-[:F]->(x) WITH b AS x CREATE (x)-[:R]->(x)",
            3,
        ),
        (
            "MATCH (b)-[:F]->(x) CALL (x) { INSERT (x)-[:R]->(x) RETURN 1 AS one } RETURN one",
            "MATCH (b)-[:F]->(x) CALL (x) { CREATE (x)-[:R]->(x) RETURN 1 AS one } RETURN one",
            3,
        ),
    ] {
        same(gql, cypher, 0, edges);
    }
    for clause in [
        "MATCH (b)-[:F]->(x)",
        "MATCH (b)-[:F]->(x) WITH x",
        "MATCH (b)-[:F]->(x) WITH *",
        "MATCH (b)-[:F]->(x) WITH b MATCH (x)",
    ] {
        let db = chain();
        let before = store(&db);
        let query = format!("{clause} INSERT (x:Z)");
        let error = db.execute(&query).unwrap_err().to_string();
        assert!(error.contains("bound variable 'x'"), "{query}: {error}");
        assert_eq!(store(&db), before, "{query}");
    }
}
