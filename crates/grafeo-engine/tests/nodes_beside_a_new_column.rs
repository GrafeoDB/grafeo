//! A node stays known as a node beside a column that a projection adds (a `LET`, or the edge of a
//! part repeated once), and not under a name the projection gives anew.
//!
//! Three rules ask this: whether a condition that may raise waits for the `EXISTS` before it,
//! whether a `DELETE` reads all of its rows first, and whether a filter may skip on what the store
//! knows of a property's values.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main nodes_beside_a_new_column::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// More rows than one batch holds.
const NODES: i64 = 3000;

/// `nodes` nodes, `k` from 0 and `v` twice that, each with an edge to the next one when `ring`.
fn nodes(nodes: i64, ring: bool) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!(
        "FOR i IN range(0, {nodes} - 1) INSERT (:P {{k: i, v: i * 2}})"
    ))
    .unwrap();
    db.create_property_index("k").unwrap();
    if ring {
        db.execute(&format!(
            "MATCH (a:P) MATCH (b:P {{k: (a.k + 1) % {nodes}}}) INSERT (a)-[:R]->(b)"
        ))
        .unwrap();
    }
    db
}

/// The numbers of the one column of `query`, in order.
fn numbers(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<i64>, String> {
    let result = db
        .execute_language(query, language, None)
        .map_err(|error| error.to_string())?;
    let number = |row: &Vec<Value>| {
        row[0]
            .as_int64()
            .unwrap_or_else(|| panic!("{query}: {row:?}"))
    };
    let mut found: Vec<i64> = result.rows().iter().map(number).collect();
    found.sort_unstable();
    Ok(found)
}

fn left(db: &GrafeoDB) -> [i64; 2] {
    [
        "MATCH (n) RETURN count(*) AS c",
        "MATCH ()-[r]->() RETURN count(*) AS c",
    ]
    .map(|query| numbers(db, "gql", query).unwrap()[0])
}

/// What a `LET` reads before a `DELETE` is what the graph held when the statement started, over
/// more rows than one batch, and an edge the clause leaves refuses it with nothing deleted.
#[test]
fn a_let_before_a_delete_reads_the_graph_before_it() {
    let doubled: Vec<i64> = (0..NODES).map(|k| k * 2).collect();
    let of_each = |count: i64| vec![count; usize::try_from(NODES).unwrap()];
    for (let_x, alone, on_a_ring) in [
        ("LET x = a.v", doubled.clone(), doubled.clone()),
        (
            "LET x = COUNT { MATCH (a)-[:R]->() }",
            of_each(0),
            of_each(1),
        ),
        (
            "LET x = COUNT { MATCH (a)<-[:R]-() }",
            of_each(0),
            of_each(1),
        ),
    ] {
        for (pattern, delete, ring) in [
            ("(a:P)", "DELETE a", false),
            ("(a:P)", "DETACH DELETE a", false),
            ("(a:P)", "DETACH DELETE a", true),
            ("(a:P)-[r:R]->()", "DELETE a, r", true),
        ] {
            let db = nodes(NODES, ring);
            let query = format!("MATCH {pattern} {let_x} {delete} RETURN x");
            let wanted = if ring { &on_a_ring } else { &alone };
            assert_eq!(numbers(&db, "gql", &query).as_ref(), Ok(wanted), "{query}");
            assert_eq!(left(&db), [0, 0], "{query}");
        }
        for (pattern, delete) in [
            ("(a:P)", "DELETE a"),
            ("(a:P)-[r:R]->() WHERE a.k < 2500", "DELETE a, r"),
        ] {
            let db = nodes(NODES, true);
            let query = format!("MATCH {pattern} {let_x} {delete} RETURN x");
            let refused = numbers(&db, "gql", &query).unwrap_err();
            assert!(refused.contains("GRAFEO-V001"), "{query}: {refused}");
            assert_eq!(left(&db), [NODES, NODES], "{query}");
        }
    }
}

/// A condition that may raise waits for the `EXISTS` before it, with a `LET` between them and the
/// pattern as without one, also over the null of an `OPTIONAL MATCH`.
#[test]
fn a_condition_that_may_raise_waits_for_an_exists_after_a_let() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {k: 1})-[:R]->(:P {k: 2})-[:R]->(:P {k: 3})")
        .unwrap();
    for let_x in ["", "LET x = a.k "] {
        for (raising, wanted) in [
            ("6 / (a.k - 3) < 0", Some(vec![1])),
            ("6 / (b.k - 3) < 0", Some(vec![1])),
            ("6 / (a.k - 1) > 0", None),
            ("6 / (b.k - 2) > 0", None),
        ] {
            let query = format!(
                "MATCH (a:P) OPTIONAL MATCH (a)-[:R]->(b) {let_x}\
                 FILTER EXISTS {{ MATCH (b)-[:R]->() }} AND {raising} RETURN a.k AS k"
            );
            assert_eq!(numbers(&db, "gql", &query).ok(), wanted, "{query}");
        }
    }
}

/// A name that is given anew is what it is given: a number under it is no node, what the store knows
/// of its nodes says nothing of a map, and a condition that tells the nodes apart comes first.
#[test]
fn a_name_given_anew_is_no_node() {
    let db = nodes(5, true);
    let (of_a_map, of_some) = (vec![200; 5], vec![3, 4]);
    let some = "MATCH (b:P) LET x = b.k LET b = CASE WHEN x > 2 THEN b ELSE x END FILTER";
    for (language, query, wanted) in [
        (
            "gql",
            "MATCH (b:P) LET b = {k: 200} FILTER b.k > 100 RETURN b.k",
            &of_a_map,
        ),
        (
            "cypher",
            "MATCH (b:P) WITH {k: 200} AS b WHERE b.k > 100 RETURN b.k",
            &of_a_map,
        ),
        (
            "gql",
            &format!("{some} x > 2 AND EXISTS {{ MATCH (b)-[:R]->() }} RETURN x"),
            &of_some,
        ),
        (
            "gql",
            &format!("{some} EXISTS {{ MATCH (b)-[:R]->() }} AND x > 2 RETURN x"),
            &of_some,
        ),
    ] {
        assert_eq!(
            numbers(&db, language, query).as_ref(),
            Ok(wanted),
            "{query}"
        );
    }
    for (language, query) in [
        (
            "gql",
            "MATCH (b:P) LET b = b.k FILTER EXISTS { MATCH (b)-[:R]->() } RETURN b",
        ),
        (
            "cypher",
            "MATCH (a:P)-[:R]->(b) WITH a, b.k AS x WITH a, x AS b \
             WHERE EXISTS { MATCH (b)-[:R]->() } RETURN b",
        ),
    ] {
        let error = numbers(&db, language, query).unwrap_err();
        assert!(error.contains("a node is needed here"), "{query}: {error}");
    }
}

/// An edge beside a new column is still an edge the pattern found, so the body of a `CALL` does not
/// check it. What is given under its name is checked there, or refused before the query runs.
#[test]
fn an_edge_beside_a_new_column_needs_no_check() {
    let db = nodes(5, true);
    let query = |between: &str| {
        format!(
            "MATCH ()-[e:R]->() {between} \
             CALL (e) {{ MATCH (x)-[e]->(y) RETURN count(*) AS c }} RETURN c"
        )
    };
    let checks = |query: &str| {
        let plan = db.execute(&format!("EXPLAIN {query}")).unwrap();
        format!("{:?}", plan.rows()).contains("HoldsElements")
    };
    for between in ["", "LET x = e.w", "LET x = e.w LET y = 5 FILTER y = 5"] {
        let query = query(between);
        assert!(!checks(&query), "{query}");
        assert_eq!(numbers(&db, "gql", &query), Ok(vec![1; 5]), "{query}");
    }
    for between in ["LET e = [e, 5][1]", "LET x = [e, 5][1] LET e = x"] {
        let query = query(between);
        assert!(checks(&query), "{query}");
        let error = numbers(&db, "gql", &query).unwrap_err();
        assert!(error.contains("an edge is needed here"), "{query}: {error}");
    }
    let query = query("LET x = e.w LET e = 5");
    let error = numbers(&db, "gql", &query).unwrap_err();
    assert!(
        error.contains("so it cannot be an edge"),
        "{query}: {error}"
    );
}

/// A filter after a `LET` reads what an earlier clause wrote, not what the store held before it.
#[test]
fn a_filter_after_a_let_reads_what_the_statement_wrote() {
    for (query, wanted) in [
        (
            "MATCH (a:P) SET a.k = a.k + 100 LET x = a.k FILTER a.k > 102 RETURN x",
            vec![103, 104],
        ),
        (
            "MATCH (a:P) LET x = a.k SET a.k = a.k + 100 FILTER a.k > 102 RETURN x",
            vec![3, 4],
        ),
        (
            "MATCH (a:P) SET a.z = 7 LET x = a.k FILTER a.z = 7 RETURN x",
            vec![0, 1, 2, 3, 4],
        ),
        (
            "MATCH (a:P) SET a.k = a.k + 100 LET x = a.k FILTER a.k < 100 RETURN x",
            vec![],
        ),
        ("MATCH (a:P) LET x = a.k FILTER a.k > 100 RETURN x", vec![]),
        (
            "MATCH (a:P) LET x = a.k FILTER a.k > 2 RETURN x",
            vec![3, 4],
        ),
    ] {
        assert_eq!(
            numbers(&nodes(5, false), "gql", query),
            Ok(wanted),
            "{query}"
        );
    }
}
