//! Nodes and edges a statement returns stay records through everything that
//! only orders, cuts, deduplicates or combines rows: `ORDER BY`, `LIMIT`,
//! `SKIP`, `DISTINCT`, `UNION`, `OTHERWISE`, `EXCEPT` and `INTERSECT`, in GQL
//! and Cypher. Edges used to come back as `0` after `ORDER BY`, `SKIP` or a
//! cut `LIMIT` (#482), and a later `UNION` or `OTHERWISE` branch returned raw
//! IDs, so `EXCEPT` and `INTERSECT` compared records with IDs.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main returned_entities::
//! ```

#![cfg(feature = "gql")]

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::{Config, GrafeoDB};

/// `(:A {n: 1})-[:K {w: 1}]->(:B {n: 2})`, and the same with n 3, 4 and w 2,
/// and n 5, 6 and w 3.
fn three_edges(config: Config) -> GrafeoDB {
    let db = GrafeoDB::with_config(config).unwrap();
    for (a, w, b) in [(1, 1, 2), (3, 2, 4), (5, 3, 6)] {
        db.execute(&format!(
            "INSERT (:A {{n: {a}}})-[:K {{w: {w}}}]->(:B {{n: {b}}})"
        ))
        .unwrap();
    }
    db
}

/// A short form of a returned value: `K w=1` for an edge record, `n=1` for
/// a node record, the debug form for anything else.
fn describe(value: &Value) -> String {
    match value {
        Value::Map(map) => {
            let get = |key: &str| map.get(&PropertyKey::new(key));
            match (get("_type"), get("_labels")) {
                (Some(Value::String(edge_type)), _) => {
                    format!(
                        "{edge_type} w={:?}",
                        get("w").cloned().unwrap_or(Value::Null)
                    )
                }
                (None, Some(_)) => format!("n={:?}", get("n").cloned().unwrap_or(Value::Null)),
                _ => format!("{value:?}"),
            }
        }
        Value::List(items) => {
            let items: Vec<String> = items.iter().map(describe).collect();
            format!("[{}]", items.join(", "))
        }
        other => format!("{other:?}"),
    }
}

/// The rows of `query` in `language`, each value described.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<String>> {
    let result = match language {
        "gql" => db.execute(query),
        "cypher" => db.execute_cypher(query),
        #[cfg(feature = "gremlin")]
        "gremlin" => db.execute_gremlin(query),
        other => panic!("unknown language {other}"),
    }
    .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
    result
        .rows()
        .iter()
        .map(|row| row.iter().map(describe).collect())
        .collect()
}

fn edges(ws: &[i64]) -> Vec<Vec<String>> {
    ws.iter().map(|w| vec![format!("K w=Int64({w})")]).collect()
}

fn nodes(ns: &[i64]) -> Vec<Vec<String>> {
    ns.iter().map(|n| vec![format!("n=Int64({n})")]).collect()
}

fn sorted(mut rows: Vec<Vec<String>>) -> Vec<Vec<String>> {
    rows.sort();
    rows
}

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

#[test]
fn edges_through_order_by() {
    let db = three_edges(Config::in_memory());
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (a)-[r]->(b) RETURN r ORDER BY r.w",
                edges(&[1, 2, 3]),
            ),
            (
                "MATCH (a)-[r]->(b) RETURN r ORDER BY a.n DESC",
                edges(&[3, 2, 1]),
            ),
            (
                "MATCH (a)-[r]->(b) RETURN r ORDER BY r.w DESC LIMIT 2",
                edges(&[3, 2]),
            ),
            (
                "MATCH (a)-[r]->(b) RETURN r ORDER BY r.w SKIP 1",
                edges(&[2, 3]),
            ),
            (
                "MATCH (a)-[r]->(b) RETURN DISTINCT r ORDER BY r.w",
                edges(&[1, 2, 3]),
            ),
        ] {
            assert_eq!(rows(&db, language, query), expected, "{language}: {query}");
        }
        assert_eq!(
            rows(&db, language, "MATCH (a)-[r]->(b) RETURN a, r ORDER BY a.n"),
            [(1, 1), (3, 2), (5, 3)]
                .map(|(n, w)| vec![format!("n=Int64({n})"), format!("K w=Int64({w})")])
        );
    }
}

/// A chunk cut by `LIMIT` or `SKIP` keeps its records.
#[test]
fn edges_through_limit_and_skip() {
    let db = three_edges(Config::in_memory());
    for language in LANGUAGES {
        let limited = rows(&db, language, "MATCH (a)-[r]->(b) RETURN r LIMIT 2");
        assert_eq!(limited.len(), 2, "{language}");
        assert!(
            limited.iter().all(|row| row[0].starts_with("K w=")),
            "{language}: {limited:?}"
        );
        let skipped = rows(&db, language, "MATCH (a)-[r]->(b) RETURN r SKIP 1");
        assert_eq!(skipped.len(), 2, "{language}");
        assert!(
            skipped.iter().all(|row| row[0].starts_with("K w=")),
            "{language}: {skipped:?}"
        );
    }
}

/// A sort key on a RETURN alias is not a result column.
#[test]
fn a_sort_key_on_an_alias_is_not_returned() {
    let db = three_edges(Config::in_memory());
    for language in LANGUAGES {
        let query = "MATCH (a)-[r]->(b) RETURN r AS e ORDER BY e.w";
        let result = match language {
            "gql" => db.execute(query),
            _ => db.execute_cypher(query),
        }
        .unwrap();
        assert_eq!(result.columns, ["e"], "{language}");
        assert_eq!(rows(&db, language, query), edges(&[1, 2, 3]), "{language}");
    }
}

/// `RETURN *` with `ORDER BY` returns the pattern's variables as records, in
/// order, and no column for the sort key: a property of a returned variable,
/// the variable itself, and a cut or deduplicated result.
#[test]
fn return_star_with_order_by() {
    let db = three_edges(Config::in_memory());
    let record = |a: i64, w: i64, b: i64| {
        vec![
            format!("n=Int64({a})"),
            format!("K w=Int64({w})"),
            format!("n=Int64({b})"),
        ]
    };
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (a)-[r]->(b) RETURN * ORDER BY r.w DESC",
                vec![record(5, 3, 6), record(3, 2, 4), record(1, 1, 2)],
            ),
            (
                "MATCH (a)-[r]->(b) RETURN * ORDER BY a.n LIMIT 1",
                vec![record(1, 1, 2)],
            ),
            (
                "MATCH (a)-[r]->(b) RETURN * ORDER BY b.n DESC SKIP 1",
                vec![record(3, 2, 4), record(1, 1, 2)],
            ),
            (
                "MATCH (a)-[r]->(b) RETURN DISTINCT * ORDER BY r.w",
                vec![record(1, 1, 2), record(3, 2, 4), record(5, 3, 6)],
            ),
            (
                "MATCH (a)-[r]->(b) RETURN * ORDER BY a DESC",
                vec![record(5, 3, 6), record(3, 2, 4), record(1, 1, 2)],
            ),
        ] {
            let result = match language {
                "gql" => db.execute(query),
                _ => db.execute_cypher(query),
            }
            .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            assert_eq!(result.columns, ["a", "r", "b"], "{language}: {query}");
            assert_eq!(rows(&db, language, query), expected, "{language}: {query}");
        }
    }
}

/// Every branch of a UNION returns records, so the branches' rows compare.
#[test]
fn every_union_branch_returns_records() {
    let db = three_edges(Config::in_memory());
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (a)-[r]->(b) WHERE a.n = 1 RETURN r \
                 UNION MATCH (a)-[r]->(b) WHERE a.n = 3 RETURN r",
                edges(&[1, 2]),
            ),
            (
                "MATCH (a)-[r]->(b) RETURN r \
                 UNION MATCH (a)-[r]->(b) WHERE a.n = 3 RETURN r",
                edges(&[1, 2, 3]),
            ),
            (
                "MATCH (a)-[r]->(b) WHERE a.n = 1 RETURN r \
                 UNION ALL MATCH (a)-[r]->(b) WHERE a.n = 1 RETURN r",
                edges(&[1, 1]),
            ),
            (
                "MATCH (a:A) WHERE a.n = 1 RETURN a UNION MATCH (a:A) WHERE a.n = 3 RETURN a",
                nodes(&[1, 3]),
            ),
        ] {
            assert_eq!(
                sorted(rows(&db, language, query)),
                expected,
                "{language}: {query}"
            );
        }
    }
}

/// GQL's other set operations compare and return records.
#[test]
fn gql_set_operations_on_records() {
    let db = three_edges(Config::in_memory());
    for (query, expected) in [
        (
            "MATCH (a)-[r]->(b) RETURN r EXCEPT MATCH (a)-[r]->(b) WHERE a.n = 3 RETURN r",
            edges(&[1, 3]),
        ),
        (
            "MATCH (a)-[r]->(b) RETURN r INTERSECT MATCH (a)-[r]->(b) WHERE a.n = 3 RETURN r",
            edges(&[2]),
        ),
        (
            "MATCH (a)-[r]->(b) WHERE a.n = 99 RETURN r \
             OTHERWISE MATCH (a)-[r]->(b) WHERE a.n = 3 RETURN r",
            edges(&[2]),
        ),
        (
            "MATCH (a:A) RETURN a EXCEPT MATCH (a:A) WHERE a.n = 3 RETURN a",
            nodes(&[1, 5]),
        ),
        (
            "MATCH (a:A) RETURN a INTERSECT MATCH (a:A) WHERE a.n = 3 RETURN a",
            nodes(&[3]),
        ),
    ] {
        assert_eq!(sorted(rows(&db, "gql", query)), expected, "{query}");
    }
}

/// The `shuffle_unordered` test option reorders records without changing them.
#[test]
fn shuffled_results_keep_their_records() {
    let db = three_edges(Config::in_memory().with_shuffle_unordered(true));
    for language in LANGUAGES {
        assert_eq!(
            sorted(rows(&db, language, "MATCH (a)-[r]->(b) RETURN r")),
            edges(&[1, 2, 3]),
            "{language}"
        );
    }
}

/// A name bound to an edge in one branch and to a node in the other is each
/// in its own branch, in both orders.
#[test]
fn a_name_is_a_node_or_an_edge_per_branch() {
    let db = three_edges(Config::in_memory());
    let expected = vec![
        vec!["K w=Int64(1)".to_string()],
        vec!["n=Int64(3)".to_string()],
    ];
    for language in LANGUAGES {
        for query in [
            "MATCH ()-[x]->() WHERE x.w = 1 RETURN x UNION ALL MATCH (x:A) WHERE x.n = 3 RETURN x",
            "MATCH (x:A) WHERE x.n = 3 RETURN x UNION ALL MATCH ()-[x]->() WHERE x.w = 1 RETURN x",
        ] {
            assert_eq!(
                sorted(rows(&db, language, query)),
                expected,
                "{language}: {query}"
            );
        }
    }
}

/// Edges ordered, cut or skipped before RETURN are still edges: their
/// properties and type read right after.
#[test]
fn edges_ordered_before_return_stay_edges() {
    let db = three_edges(Config::in_memory());
    for query in [
        "MATCH (a)-[r]->(b) WITH r ORDER BY r.w DESC LIMIT 2 RETURN r.w AS w, type(r) AS t",
        "MATCH (a)-[r]->(b) WITH r, a ORDER BY a.n SKIP 1 RETURN r.w AS w, type(r) AS t",
        "MATCH (a)-[r]->(b) WITH DISTINCT r ORDER BY r.w LIMIT 2 RETURN r.w AS w, type(r) AS t",
    ] {
        let result = rows(&db, "cypher", query);
        assert_eq!(result.len(), 2, "{query}");
        for row in &result {
            assert!(row[0].starts_with("Int64("), "{query}: {result:?}");
            assert_eq!(row[1], "String(\"K\")", "{query}: {result:?}");
        }
    }
    let gql = "MATCH (a)-[r]->(b) LET x = r.w RETURN r.w AS w, type(r) AS t, x ORDER BY w";
    assert_eq!(
        rows(&db, "gql", gql),
        [1, 2, 3].map(|w| vec![
            format!("Int64({w})"),
            "String(\"K\")".to_string(),
            format!("Int64({w})")
        ])
    );
}

/// An edge a subquery returns keeps its properties through the outer
/// query's ORDER BY and LIMIT.
#[cfg(feature = "cypher")]
#[test]
fn an_edge_from_a_subquery_keeps_its_properties() {
    let db = three_edges(Config::in_memory());
    let query = "MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) RETURN r }                  RETURN a.n AS n, r.w AS w ORDER BY n DESC LIMIT 2";
    assert_eq!(
        rows(&db, "cypher", query),
        [(5, 3), (3, 2)].map(|(n, w)| vec![format!("Int64({n})"), format!("Int64({w})")])
    );
}

/// Nodes and edges a `CALL` subquery returns are records when the outer
/// query returns them: the subquery passes them on as references (so a later
/// `MATCH` can start from them), whether it reads the outer row or comes
/// first.
#[test]
fn entities_from_a_call_subquery_are_records() {
    let db = three_edges(Config::in_memory());
    let pairs = [(2, 1), (4, 2), (6, 3)]
        .map(|(n, w)| vec![format!("n=Int64({n})"), format!("K w=Int64({w})")]);
    for language in LANGUAGES {
        for (query, expected) in [
            (
                "MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) RETURN b, r } RETURN b, r",
                pairs.to_vec(),
            ),
            (
                "MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) RETURN DISTINCT b } RETURN b",
                nodes(&[2, 4, 6]),
            ),
            ("CALL { MATCH (b:B) RETURN b } RETURN b", nodes(&[2, 4, 6])),
            (
                "CALL { MATCH ()-[r]->() RETURN r } RETURN r",
                edges(&[1, 2, 3]),
            ),
        ] {
            assert_eq!(
                sorted(rows(&db, language, query)),
                sorted(expected),
                "{language}: {query}"
            );
        }
    }
    // A query does not end with such a subquery: a GQL query ends with
    // RETURN, and Cypher rejects it as Neo4j does.
    let error = db
        .execute_cypher("MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) RETURN b, r }")
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("Query cannot conclude with CALL"),
        "{error}"
    );
}

/// Nodes and edges collected into a list, kept as a group key or unwound from
/// a collected list are returned as records: `collect` and grouping used to
/// return their raw IDs, which overlap (edge 0 and node 0 both exist here).
#[test]
fn collected_grouped_and_unwound_entities_are_records() {
    let db = three_edges(Config::in_memory());
    for language in LANGUAGES {
        let sorted_rows = |query: &str| sorted(rows(&db, language, query));
        assert_eq!(
            sorted_rows("MATCH (a)-[r]->(b) WHERE r.w = 2 RETURN collect(r) AS rs"),
            [["[K w=Int64(2)]"]],
            "{language}"
        );
        assert_eq!(
            sorted_rows("MATCH (a:A) WHERE a.n = 3 RETURN collect(a) AS ns"),
            [["[n=Int64(3)]"]],
            "{language}"
        );
        assert_eq!(
            sorted_rows("MATCH (a)-[r]->(b) WITH r, count(*) AS c RETURN r"),
            edges(&[1, 2, 3]),
            "{language}"
        );
        assert_eq!(
            sorted_rows("MATCH (a:A)-[r]->(b) WITH a, count(r) AS c RETURN a"),
            nodes(&[1, 3, 5]),
            "{language}"
        );
        assert_eq!(
            sorted_rows("MATCH (a)-[r]->(b) WITH collect(r) AS rs UNWIND rs AS e RETURN e"),
            edges(&[1, 2, 3]),
            "{language}"
        );
    }
}

/// A step that combines an edge and a node under one name returns each as
/// what it is: the planner knows only that the name holds an edge in one
/// branch, so the result is resolved from each row's own column.
#[cfg(feature = "gremlin")]
#[test]
fn an_edge_and_a_node_from_one_union_step_are_both_records() {
    let db = three_edges(Config::in_memory());
    for query in [
        "g.V().has('n', 1).union(outE('K'), out('K'))",
        "g.V().has('n', 1).union(out('K'), outE('K'))",
    ] {
        assert_eq!(
            sorted(rows(&db, "gremlin", query)),
            [["K w=Int64(1)"], ["n=Int64(2)"]],
            "{query}"
        );
    }
}

/// `group()` gathers the vertices or the edges themselves, as `fold()` does:
/// the lists of its map hold records, not ids.
#[cfg(feature = "gremlin")]
#[test]
fn a_gremlin_group_holds_records() {
    let db = three_edges(Config::in_memory());
    for (query, expected) in [
        (
            "g.V().hasLabel('A').group().by('n')",
            [
                ("1", "[n=Int64(1)]"),
                ("3", "[n=Int64(3)]"),
                ("5", "[n=Int64(5)]"),
            ],
        ),
        (
            "g.E().group().by('w')",
            [
                ("1", "[K w=Int64(1)]"),
                ("2", "[K w=Int64(2)]"),
                ("3", "[K w=Int64(3)]"),
            ],
        ),
    ] {
        let result = db.execute_gremlin(query).unwrap();
        let [row] = result.rows() else {
            panic!("{query}: {:?}", result.rows())
        };
        let [Value::Map(groups)] = row.as_slice() else {
            panic!("{query}: {row:?}")
        };
        let groups: Vec<(String, String)> = groups
            .iter()
            .map(|(key, value)| (key.as_str().to_string(), describe(value)))
            .collect();
        let expected = expected.map(|(key, value)| (key.to_string(), value.to_string()));
        assert_eq!(groups, expected, "{query}");
    }
}

/// A subquery whose parts return an edge and a node under one name returns
/// each as what it is, for every outer row the subquery runs for.
#[test]
fn an_edge_and_a_node_from_one_subquery_are_both_records() {
    let db = three_edges(Config::in_memory());
    for language in LANGUAGES {
        let query = "MATCH (a:A {n: 1})                      CALL (a) { MATCH (a)-[r:K]->() RETURN r AS x                      UNION ALL MATCH (a)-[:K]->(b) RETURN b AS x } RETURN x";
        assert_eq!(
            sorted(rows(&db, language, query)),
            [["K w=Int64(1)"], ["n=Int64(2)"]],
            "{language}"
        );
    }
}

/// A returned edge names its stored endpoints (#268: `RETURN a, r, b` gave
/// `r` as an integer): `_source` is the id of the node it leaves and
/// `_target` of the node it enters, also when the pattern reads it from its
/// target (`(b)<-[r]-(a)`), in GQL and Cypher, with its type and properties.
#[test]
fn edge_records_name_their_endpoints() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS {since: 2020}]->(:Person {name: 'Gus'})")
        .unwrap();
    let id_of = |name: &str| {
        db.execute(&format!("MATCH (p:Person {{name: '{name}'}}) RETURN id(p)"))
            .unwrap()
            .rows()[0][0]
            .clone()
    };
    let (alix, gus) = (id_of("Alix"), id_of("Gus"));
    for (language, query) in [
        ("gql", "MATCH (a)-[r:KNOWS]->(b) RETURN a, r, b"),
        ("gql", "MATCH (b)<-[r:KNOWS]-(a) RETURN a, r, b"),
        ("cypher", "MATCH (a)-[r:KNOWS]->(b) RETURN a, r, b"),
        ("cypher", "MATCH (b)<-[r:KNOWS]-(a) RETURN a, r, b"),
    ] {
        let result = match language {
            "gql" => db.execute(query),
            _ => db.execute_cypher(query),
        }
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
        let row = &result.rows()[0];
        let Value::Map(edge) = &row[1] else {
            panic!(
                "{language}: {query}: the edge is a record, got {:?}",
                row[1]
            );
        };
        let get = |key: &str| edge.get(&PropertyKey::new(key)).cloned();
        assert_eq!(get("_source"), Some(alix.clone()), "{language}: {query}");
        assert_eq!(get("_target"), Some(gus.clone()), "{language}: {query}");
        assert_eq!(
            get("_type"),
            Some(Value::from("KNOWS")),
            "{language}: {query}"
        );
        assert_eq!(
            get("since"),
            Some(Value::Int64(2020)),
            "{language}: {query}"
        );
        for (index, name) in [(0, "Alix"), (2, "Gus")] {
            let Value::Map(node) = &row[index] else {
                panic!("{language}: {query}: node {index} is a record");
            };
            assert_eq!(
                node.get(&PropertyKey::new("name")),
                Some(&Value::from(name)),
                "{language}: {query}"
            );
        }
    }
}
