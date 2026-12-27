//! A node or an edge that a GQL `VALUE { }` subquery gives is that node or edge for the query
//! around it. It came out as its record, which equals no node: `z = q`, `labels(q)`, a MATCH from
//! it and `SET q.n` failed, and `WHERE z <> q DETACH DELETE z` deleted `q` too. A Cypher pattern
//! comprehension in a WHERE runs as such a subquery, so `WHERE NOT z IN [(w)-->(x) | x]` kept
//! every `z`.
//!
//! The oracle is a MATCH of the same node or edge, with the readers and writers of
//! [`call_body_sorts`](crate::call_body_sorts).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main value_of_a_node::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;

use crate::call_body_sorts::{
    EDGE_READERS, EDGE_WRITERS, NODE_READERS, NODE_WRITERS, rows, same, triangle,
};

/// The node with `k` 3, once.
const THIRD: &str = "MATCH (q:P {k: 3})";

/// The node with `k` 3 for each of the two that have an edge to it.
const THIRD_PER_ROW: &str = "MATCH (w:P) WHERE w.k < 3 MATCH (q:P {k: 3})";

#[test]
fn a_node_of_a_value_subquery_is_that_node() {
    for (value, plain) in [
        ("LET q = VALUE { MATCH (x:P {k: 3}) RETURN x }", THIRD),
        (
            "LET q = VALUE { MATCH (p:P)-[r:R]->(x:P) RETURN x ORDER BY r.s DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "LET q = VALUE { MATCH (n:P) RETURN n AS x ORDER BY x._id DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "LET q = VALUE { MATCH (p:P)-[r:R]->(x:P {k: 3}) RETURN DISTINCT x }",
            THIRD,
        ),
        (
            "MATCH (w:P {k: 1}) WITH VALUE { MATCH (x:P {k: 3}) RETURN x } AS q",
            THIRD,
        ),
        // Once per row, also for a row it gives no node
        (
            "MATCH (w:P) WHERE w.k < 3 \
             LET q = VALUE { MATCH (w)-[r:R]->(x:P) RETURN x ORDER BY r.s DESC LIMIT 1 }",
            THIRD_PER_ROW,
        ),
        (
            "MATCH (w:P) \
             LET q = VALUE { MATCH (w)-[r:R]->(x:P) RETURN x ORDER BY r.s DESC LIMIT 1 } \
             FILTER q IS NOT NULL",
            THIRD_PER_ROW,
        ),
        // Under the name of another node of the row
        (
            "MATCH (w:P) WHERE w.k < 3 LET q = VALUE { MATCH (x:P {k: 3}) RETURN x AS w }",
            THIRD_PER_ROW,
        ),
        (
            "MATCH (w:P) WHERE w.k < 3 \
             LET q = VALUE { MATCH (x:P) RETURN x AS w ORDER BY x.k DESC LIMIT 1 }",
            THIRD_PER_ROW,
        ),
        // In an expression, and one that runs for some rows only
        (
            "LET q = coalesce(VALUE { MATCH (x:P {k: 9}) RETURN x }, \
             VALUE { MATCH (x:P {k: 3}) RETURN x })",
            THIRD,
        ),
        (
            "MATCH (w:P) LET q = CASE WHEN w.k = 2 THEN \
             VALUE { MATCH (w)-[:R]->(x:P) RETURN x } END FILTER q IS NOT NULL",
            THIRD,
        ),
        // Inside a value
        (
            "LET l = VALUE { MATCH (x:P {k: 3}) RETURN [x] } LET q = l[0]",
            THIRD,
        ),
        (
            "LET m = VALUE { MATCH (x:P {k: 3}) RETURN {n: x} } LET q = m.n",
            THIRD,
        ),
        (
            "LET l = VALUE { MATCH (:P)-[:R]->(x:P {k: 3}) RETURN collect(DISTINCT x) } FOR q IN l",
            THIRD,
        ),
        (
            "LET t = VALUE { MATCH t = (:P {k: 2})-[:R]->(:P) RETURN t } LET q = nodes(t)[1]",
            THIRD,
        ),
    ] {
        same("gql", value, plain, &NODE_READERS, &NODE_WRITERS);
    }
}

/// The name a VALUE gives its result is no variable of the row, also where the row has one.
#[test]
fn a_value_under_the_name_of_a_node_of_the_row_is_its_own() {
    for (value, expected) in [("null", Value::Null), ("x.k", Value::Int64(3))] {
        let query = format!(
            "MATCH (a:P) LET q = VALUE {{ MATCH (x:P {{k: 3}}) RETURN {value} AS a }} \
             RETURN a.k, q ORDER BY a.k"
        );
        assert_eq!(
            rows(&triangle(), "gql", &query),
            [1, 2, 3].map(|k| [Value::Int64(k), expected.clone()]),
            "`{query}`"
        );
    }
}

/// So a body that reads nothing of the row runs once for all rows, whatever name it returns.
/// The `rand()` only counts the runs; that all rows get one number is no promise.
#[test]
fn a_value_that_reads_nothing_of_the_row_runs_once() {
    for name in ["a", "other"] {
        let query = format!(
            "MATCH (a:P) LET q = VALUE {{ MATCH (x:P {{k: 3}}) RETURN rand() AS {name} }} \
             RETURN count(DISTINCT q) AS c"
        );
        assert_eq!(
            rows(&triangle(), "gql", &query),
            [[Value::Int64(1)]],
            "`{query}`"
        );
    }
}

#[test]
fn an_edge_of_a_value_subquery_is_that_edge() {
    for value in [
        "LET e = VALUE { MATCH ()-[x:R {s: 2}]->() RETURN x }",
        "MATCH (w:P {k: 1}) \
         LET e = VALUE { MATCH (w)-[x:R]->() RETURN x ORDER BY x.s DESC LIMIT 1 }",
    ] {
        let plain = "MATCH ()-[e:R {s: 2}]->()";
        same("gql", value, plain, &EDGE_READERS, &EDGE_WRITERS);
    }
}

/// A Cypher pattern comprehension in a WHERE lists the nodes and edges themselves: the ones it
/// lists are found, and a DELETE of the others leaves them.
#[test]
fn a_comprehension_in_a_where_lists_the_nodes_and_edges() {
    for (pattern, condition, expected) in [
        ("(z:P)", "z IN [(w)-->(x) | x]", vec![2, 3]),
        ("(z:P)", "z = head([(w)-->(x {k: 3}) | x])", vec![3]),
        ("(z:P)", "any(y IN [(w)-->(x) | x] WHERE y = z)", vec![2, 3]),
        ("(z:P)", "z.k IN [(w)-->(x) | x.k]", vec![2, 3]),
        ("()-[z:R]->()", "z IN [(w)-[r]->() | r]", vec![1, 2]),
    ] {
        let (key, delete) = if pattern == "(z:P)" {
            ("z.k", "DETACH DELETE z")
        } else {
            ("z.s", "DELETE z")
        };
        let expected: Vec<Vec<Value>> = expected
            .into_iter()
            .map(|value| vec![Value::Int64(value)])
            .collect();
        let db = triangle();
        let query = format!(
            "MATCH (w:P {{k: 1}}) MATCH {pattern} WHERE {condition} RETURN {key} ORDER BY {key}"
        );
        assert_eq!(rows(&db, "cypher", &query), expected, "`{query}`");
        let query =
            format!("MATCH (w:P {{k: 1}}) MATCH {pattern} WHERE NOT ({condition}) {delete}");
        rows(&db, "cypher", &query);
        let left = format!("MATCH {pattern} RETURN {key} ORDER BY {key}");
        assert_eq!(rows(&db, "cypher", &left), expected, "`{query}`");
    }
}

/// A node or an edge is no property value, whichever way it came: each stored its record as a map.
#[test]
fn a_passed_on_node_or_edge_is_no_property_value() {
    let node = ("MATCH (q:P {k: 3})", "(p:P)-[r:R]->(q:P)", "r.s DESC");
    let edge = (
        "MATCH ()-[q:R {s: 2}]->()",
        "(p:P)-[q:R]->(x:P)",
        "p.k, x.k DESC",
    );
    for (matched, pattern, key) in [node, edge] {
        let body = format!("MATCH {pattern} RETURN q ORDER BY {key} LIMIT 1");
        for (language, passed_on) in [
            ("gql", format!("CALL {{ {body} }}")),
            ("cypher", format!("CALL {{ {body} }}")),
            ("gql", format!("LET q = VALUE {{ {body} }}")),
        ] {
            let create = if language == "gql" {
                "INSERT"
            } else {
                "CREATE"
            };
            for write in [
                "MATCH (z:P {k: 1}) SET z.n = q".to_string(),
                "MATCH (z:P {k: 1}) SET z.n = [q]".to_string(),
                format!("{create} (:X {{p: q}})"),
            ] {
                let [expected, found] = [matched, passed_on.as_str()].map(|source| {
                    let db = triangle();
                    let query = format!("{source} {write}");
                    let error = db
                        .execute_language(&query, language, None)
                        .expect_err(&query)
                        .to_string();
                    assert_eq!(
                        rows(&db, "gql", "MATCH (z) RETURN count(z), count(z.n)"),
                        [[Value::Int64(3), Value::Int64(0)]],
                        "{language} `{query}`"
                    );
                    error
                });
                assert!(expected.starts_with("GRAFEO-Q006"), "{expected}");
                assert_eq!(found, expected, "{language} `{passed_on} {write}`");
            }
        }
    }
}

/// Outside a LET: a comparison, a sort key and a function read the node, a RETURN gives its
/// record, a row without a node a null, and a number stays a number.
#[test]
fn a_value_subquery_in_a_clause_gives_the_node() {
    let db = triangle();
    let third = "VALUE { MATCH (x:P {k: 3}) RETURN x }";
    let next = "VALUE { MATCH (z)-[:R]->(x) RETURN x ORDER BY x.k LIMIT 1 }";
    let [one, two, three] = [1, 2, 3].map(Value::Int64);
    for (query, expected) in [
        (
            format!("MATCH (z:P) FILTER z = {third} RETURN z.k"),
            vec![vec![three.clone()]],
        ),
        (
            format!("MATCH (z:P) RETURN z.k ORDER BY z = {third} DESC, z.k"),
            vec![vec![three.clone()], vec![one.clone()], vec![two.clone()]],
        ),
        (
            format!("RETURN labels({third}), {third}.k"),
            vec![vec![
                Value::List(vec![Value::from("P")].into()),
                three.clone(),
            ]],
        ),
        (
            format!("MATCH (z:P) RETURN z.k, {next}.k ORDER BY z.k"),
            vec![
                vec![one.clone(), two.clone()],
                vec![two.clone(), three.clone()],
                vec![three.clone(), Value::Null],
            ],
        ),
        (
            "MATCH (z:P) \
             RETURN z.k, VALUE { MATCH (z)-[r:R]->() RETURN r.s ORDER BY r.s LIMIT 1 } ORDER BY z.k"
                .to_string(),
            vec![
                vec![one.clone(), one.clone()],
                vec![two.clone(), three.clone()],
                vec![three.clone(), Value::Null],
            ],
        ),
    ] {
        assert_eq!(rows(&db, "gql", &query), expected, "`{query}`");
    }
    assert_eq!(
        rows(&db, "gql", &format!("RETURN {third}")),
        rows(&db, "gql", "MATCH (x:P {k: 3}) RETURN x")
    );
    assert_eq!(
        rows(&db, "gql", &format!("MATCH (z:P) RETURN collect({next})")),
        rows(
            &db,
            "gql",
            "MATCH (x:P) WHERE x.k > 1 WITH x ORDER BY x.k RETURN collect(x)"
        )
    );
}
