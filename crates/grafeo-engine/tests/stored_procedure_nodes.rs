//! A node or an edge that a stored procedure yields is that node or edge for the statement around
//! the call, also inside a list, a map or a path, whatever type the procedure declares. It came
//! out as its record, which equals no node: `CALL mine() YIELD q MATCH (z:P) WHERE z <> q DETACH
//! DELETE z` deleted the node to keep, `labels(q)` was null and a MATCH from it failed.
//!
//! The oracle is the same body in an inline `CALL { }`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main stored_procedure_nodes::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

use crate::call_body_sorts::{
    EDGE_READERS, EDGE_WRITERS, NODE_READERS, NODE_WRITERS, rows, triangle,
};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// What each node and edge of the graph holds.
const GRAPH: &str = "MATCH (z:P) OPTIONAL MATCH (z)-[e]->(o) \
                     RETURN z.k, z.n, z.seen, e.s, e.n, o.k ORDER BY z.k, e.s";

/// A [`triangle`] with the procedure `mine`, which declares the column `q` of type `declared`.
fn with_mine(declared: &str, body: &str) -> GrafeoDB {
    let db = triangle();
    define(&db, "mine", declared, body);
    db
}

fn define(db: &GrafeoDB, name: &str, declared: &str, body: &str) {
    let query = format!("CREATE PROCEDURE {name}() RETURNS (q {declared}) AS {{ {body} }}");
    db.execute(&query)
        .unwrap_or_else(|error| panic!("`{query}`: {error}"));
}

/// The `k` of the nodes left after `query`.
fn left_after(db: &GrafeoDB, language: &str, query: &str) -> Vec<i64> {
    rows(db, language, query);
    rows(db, "gql", "MATCH (z:P) RETURN z.k ORDER BY z.k")
        .iter()
        .map(|row| row[0].as_int64().unwrap())
        .collect()
}

/// Asserts that after `CALL mine() YIELD q` each of `readers` gives the rows it gives after the
/// body in an inline `CALL { }`, and each of `writers` leaves the same graph.
fn same_as_inline(declared: &str, body: &str, readers: &[&str], writers: &[&str]) {
    for language in LANGUAGES {
        for (ends, writes) in [(readers, false), (writers, true)] {
            for end in ends {
                let called = with_mine(declared, body);
                let inline = triangle();
                let query = format!("CALL mine() YIELD q {end}");
                let mut got = rows(&called, language, &query);
                let mut expected = rows(&inline, "gql", &format!("CALL {{ {body} }} {end}"));
                if writes {
                    got = rows(&called, "gql", GRAPH);
                    expected = rows(&inline, "gql", GRAPH);
                }
                assert_eq!(got, expected, "{language} {declared} `{body}` `{query}`");
            }
        }
    }
}

/// A procedure without a result gives no rows, whatever its body ends with: a call with nothing
/// before it leaves nothing for what follows, a call for each row leaves the rows. Its writes run
/// once for each call.
#[test]
fn a_procedure_without_a_result_gives_no_rows() {
    for (body, writes) in [
        ("INSERT (:L)", 1),
        ("INSERT (:L) FINISH", 1),
        ("CALL { INSERT (:L) }", 1),
        ("INSERT (:L) UNION ALL INSERT (:L)", 2),
        ("INSERT (:L) UNION INSERT (:L)", 2),
        ("INSERT (:L) OTHERWISE INSERT (:L)", 2),
        ("INSERT (:L) EXCEPT INSERT (:L)", 2),
        ("INSERT (:L) UNION ALL INSERT (:L) UNION ALL INSERT (:L)", 3),
    ] {
        for (language, insert) in [("gql", "INSERT"), ("cypher", "CREATE")] {
            // The query, the rows it gives, its calls and the nodes made after them
            for (query, given, calls, made) in [
                ("CALL w()".to_string(), &[][..], 1, 0),
                ("CALL w() RETURN 1 AS one".to_string(), &[], 1, 0),
                (format!("CALL w() {insert} (:M)"), &[], 1, 0),
                (
                    "MATCH (z:P) CALL w() RETURN z.k ORDER BY z.k".to_string(),
                    &[1, 2, 3],
                    3,
                    0,
                ),
                (format!("MATCH (z:P) CALL w() {insert} (:M)"), &[], 3, 3),
            ] {
                let db = triangle();
                db.execute(&format!("CREATE PROCEDURE w() RETURNS () AS {{ {body} }}"))
                    .unwrap();
                let got: Vec<Value> = (rows(&db, language, &query).into_iter().flatten()).collect();
                let given: Vec<Value> = given.iter().copied().map(Value::Int64).collect();
                assert_eq!(got, given, "{language} `{body}` `{query}`");
                for (label, count) in [("L", writes * calls), ("M", made)] {
                    let counted = format!("MATCH (x:{label}) RETURN count(*)");
                    assert_eq!(
                        rows(&db, "gql", &counted),
                        [[Value::Int64(count)]],
                        "{language} {label} `{body}` `{query}`"
                    );
                }
            }
        }
    }
}

/// Bodies that give the node with `k` 3, bare or inside a value, with a type to declare for it
/// and the condition of every other node.
const HOLDS_THE_THIRD: [(&str, &str, &str); 11] = [
    ("NODE", "MATCH (p:P {k: 3}) RETURN p AS q", "z <> q"),
    (
        "NODE",
        "MATCH ()-[r:R {s: 3}]->() RETURN endNode(r) AS q",
        "z <> q",
    ),
    (
        "NODE",
        "MATCH (p:P {k: 3}) RETURN head(collect(p)) AS q",
        "z <> q",
    ),
    (
        "NODE",
        "MATCH (p:P {k: 3}) RETURN coalesce(p, null) AS q",
        "z <> q",
    ),
    (
        "LIST",
        "MATCH (p:P {k: 3}) RETURN collect(p) AS q",
        "NOT z IN q",
    ),
    (
        "LIST",
        "MATCH (p:P {k: 3}) RETURN collect_list(p) AS q",
        "NOT z IN q",
    ),
    ("LIST", "MATCH (p:P {k: 3}) RETURN [p] AS q", "NOT z IN q"),
    (
        "LIST",
        "MATCH (p:P {k: 3}) RETURN [{n: p}] AS q",
        "z <> q[0].n",
    ),
    ("MAP", "MATCH (p:P {k: 3}) RETURN {n: p} AS q", "z <> q.n"),
    (
        "RECORD",
        "MATCH (p:P {k: 3}) RETURN {l: [p]} AS q",
        "NOT z IN q.l",
    ),
    (
        "PATH",
        "MATCH t = (:P {k: 3}) RETURN t AS q",
        "NOT z IN nodes(q)",
    ),
];

/// A `DELETE` of every node but the one the procedure gives keeps that one, and a `DELETE` of the
/// one it gives deletes only that one.
#[test]
fn a_delete_by_what_a_procedure_yields_keeps_the_right_nodes() {
    for (declared, body, other) in HOLDS_THE_THIRD {
        for language in LANGUAGES {
            for (condition, expected) in [
                (other.to_string(), vec![3]),
                (format!("NOT ({other})"), vec![1, 2]),
            ] {
                let query =
                    format!("CALL mine() YIELD q MATCH (z:P) WHERE {condition} DETACH DELETE z");
                assert_eq!(
                    left_after(&with_mine(declared, body), language, &query),
                    expected,
                    "{language} {declared} `{body}` `{query}`"
                );
            }
        }
    }
}

/// The declared type is any word, and nothing checks it: a node stays a node under each but MAP
/// and RECORD.
#[test]
fn the_declared_type_does_not_make_a_node_a_record() {
    for declared in [
        "NODE", "VERTEX", "node", "ANY", "STRING", "INT64", "PATH", "LIST",
    ] {
        for language in LANGUAGES {
            let db = with_mine(declared, "MATCH (q:P {k: 3}) RETURN q");
            let query = "CALL mine() YIELD q MATCH (z:P) WHERE z <> q DETACH DELETE z";
            assert_eq!(
                left_after(&db, language, query),
                [3],
                "{language} {declared}"
            );
        }
    }
}

/// A node the body returns, by each way it can end, reads and writes as the inline CALL's node:
/// also a MATCH from it, a SET and a DELETE of it.
#[test]
fn a_yielded_node_reads_and_writes_as_that_node() {
    for body in [
        "MATCH (q:P {k: 3}) RETURN q",
        "MATCH (p:P {k: 1}) RETURN p AS q",
        "MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1",
        "MATCH (:P)-[:R]->(q:P {k: 3}) RETURN DISTINCT q",
        "MATCH (q:P {k: 1}) RETURN q UNION ALL MATCH (q:P {k: 3}) RETURN q",
        "OPTIONAL MATCH (q:P {k: 1}) RETURN q",
    ] {
        same_as_inline("NODE", body, &NODE_READERS, &NODE_WRITERS);
    }
}

/// The same for an edge.
#[test]
fn a_yielded_edge_reads_and_writes_as_that_edge() {
    for body in [
        "MATCH ()-[e:R {s: 3}]->() RETURN e",
        "MATCH ()-[e:R]->() RETURN e ORDER BY e.s LIMIT 1",
    ] {
        for (ends, writes) in [(&EDGE_READERS, false), (&EDGE_WRITERS, true)] {
            for (language, end) in LANGUAGES
                .iter()
                .flat_map(|l| ends.iter().map(move |e| (l, e)))
            {
                let called = triangle();
                called
                    .execute(&format!(
                        "CREATE PROCEDURE mine() RETURNS (e EDGE) AS {{ {body} }}"
                    ))
                    .unwrap();
                let inline = triangle();
                let mut got = rows(&called, language, &format!("CALL mine() YIELD e {end}"));
                let mut expected = rows(&inline, "gql", &format!("CALL {{ {body} }} {end}"));
                if writes {
                    got = rows(&called, "gql", GRAPH);
                    expected = rows(&inline, "gql", GRAPH);
                }
                assert_eq!(got, expected, "{language} `{body}` `{end}`");
            }
        }
    }
}

/// The body's columns give the declared ones by name or by position, and `RETURN *` gives them
/// by name: the node is one to match from each time.
#[test]
fn a_node_found_by_name_position_or_star_is_one_to_match_from() {
    for body in [
        "MATCH (q:P {k: 1}) RETURN q",
        "MATCH (z:P {k: 1}) RETURN z",
        "MATCH (q:P {k: 1}) RETURN *",
    ] {
        for language in LANGUAGES {
            for call in ["CALL mine() YIELD q", "CALL mine() YIELD q AS q"] {
                assert_eq!(
                    rows(
                        &with_mine("NODE", body),
                        language,
                        &format!("{call} MATCH (q)-[:R]->(x) RETURN x.k ORDER BY x.k")
                    ),
                    [[Value::Int64(2)], [Value::Int64(3)]],
                    "{language} `{call}` `{body}`"
                );
            }
        }
    }
}

/// Lists, maps and paths of nodes read as those of an inline CALL.
#[test]
fn a_yielded_list_map_or_path_holds_the_nodes() {
    let list = [
        "RETURN q",
        "RETURN q[0].k AS k, labels(q[0]) AS l, id(q[0]) AS i, size(q) AS n",
        "RETURN q[0]._id AS i, q[0]._labels AS l",
        "UNWIND q AS x RETURN x.k AS k, labels(x) AS l",
        "RETURN [x IN q | x.k] AS k",
        "MATCH (z:P) WHERE z IN q RETURN z.k AS k ORDER BY k",
        "MATCH (z:P) WHERE NOT z IN q RETURN z.k AS k ORDER BY k",
    ];
    same_as_inline(
        "LIST",
        "MATCH (p:P) WHERE p.k > 1 WITH p ORDER BY p.k RETURN collect(p) AS q",
        &list,
        &["UNWIND q AS x MATCH (z:P) WHERE z = x SET z.n = 1"],
    );
    // A node and a number.
    same_as_inline(
        "LIST",
        "MATCH (p:P {k: 3}) RETURN [p, 2] AS q",
        &["RETURN q", "RETURN q[0].k AS k, q[1] AS n, size(q) AS s"],
        &[],
    );
    same_as_inline(
        "MAP",
        "MATCH (p:P {k: 3}) RETURN {n: p, i: 2} AS q",
        &[
            "RETURN q",
            "RETURN q.i AS i, labels(q.n) AS l",
            "MATCH (z:P) WHERE z = q.n RETURN z.k AS k",
        ],
        &[],
    );
    same_as_inline(
        "PATH",
        "MATCH t = (:P {k: 1})-[:R {s: 2}]->(:P) RETURN t AS q",
        &[
            "RETURN q",
            "RETURN length(q) AS n",
            "MATCH (z:P) WHERE z IN nodes(q) RETURN z.k AS k ORDER BY k",
        ],
        &["MATCH (z:P) WHERE NOT z IN nodes(q) DETACH DELETE z"],
    );
    let db = with_mine("LIST", "MATCH (p:P {k: 3}) RETURN collect(p) AS q");
    assert_eq!(
        rows(&db, "gql", "CALL mine() YIELD q FOR x IN q RETURN x.k"),
        [[Value::Int64(3)]]
    );
}

/// An edge whose kind only its value says reads as the edge, not as the node with its id: in a
/// [`triangle`] the edge ids are node ids too.
#[test]
fn an_edge_of_an_unknown_kind_is_not_the_node_with_its_id() {
    for body in [
        "MATCH ()-[r:R {s: 3}]->() RETURN head(collect(r)) AS q",
        "MATCH ()-[q:R {s: 3}]->() RETURN q",
    ] {
        for language in LANGUAGES {
            let db = with_mine("EDGE", body);
            let id = rows(&db, "gql", "MATCH ()-[r:R {s: 3}]->() RETURN id(r)").remove(0);
            assert!(
                !rows(
                    &db,
                    "gql",
                    &format!(
                        "MATCH (n) WHERE id(n) = {:?} RETURN n",
                        id[0].as_int64().unwrap()
                    )
                )
                .is_empty(),
                "a node has the edge's id"
            );
            assert_eq!(
                rows(
                    &db,
                    language,
                    "CALL mine() YIELD q RETURN type(q), q.s, id(q), labels(q), q.k"
                ),
                [[
                    Value::from("R"),
                    Value::Int64(3),
                    id[0].clone(),
                    Value::Null,
                    Value::Null
                ]],
                "{language} `{body}`"
            );
        }
    }
    same_as_inline(
        "LIST",
        "MATCH ()-[r:R]->() WHERE r.s > 1 RETURN collect(r) AS q",
        &[
            "MATCH ()-[z]->() WHERE z IN q RETURN z.s AS s ORDER BY s",
            "MATCH (z:P) WHERE z IN q RETURN z.k AS k",
            "RETURN [x IN q | type(x)] AS t",
        ],
        &["MATCH ()-[z]->() WHERE NOT z IN q DELETE z"],
    );
}

/// So does the list of edges a repeated pattern binds, which no `collect` made.
#[test]
fn the_edges_of_a_repeated_pattern_stay_edges() {
    same_as_inline(
        "LIST",
        "MATCH (:P {k: 1})-[q:R]->{1,2}(:P) RETURN q",
        &["RETURN q", "RETURN [x IN q | x.s] AS s, size(q) AS n"],
        &["MATCH ()-[z]->() WHERE NOT z IN q DELETE z"],
    );
    same_as_inline(
        "LIST",
        "MATCH (:P {k: 1})-[q:R]->{2}(:P) RETURN q",
        &["MATCH ()-[z]->() WHERE z IN q RETURN z.s AS s ORDER BY s"],
        &["MATCH ()-[z]->() WHERE NOT z IN q DELETE z"],
    );
}

/// A number in a column declared as a node is that number, never the node with that id.
#[test]
fn a_number_in_a_node_column_is_no_node() {
    let db = with_mine("NODE", "RETURN 2 AS q");
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "CALL mine() YIELD q RETURN q, labels(q), id(q)"
            ),
            [[Value::Int64(2), Value::Null, Value::Null]]
        );
        assert_eq!(
            rows(
                &db,
                language,
                "CALL mine() YIELD q MATCH (z:P) WHERE z = q RETURN z.k"
            ),
            Vec::<Vec<Value>>::new()
        );
    }
    assert_eq!(rows(&db, "gql", "CALL mine()"), [[Value::Int64(2)]]);
}

/// A node in a column declared MAP or RECORD is its record, with `_id` and `_labels`.
#[test]
fn a_node_in_a_map_column_is_its_record() {
    for declared in ["MAP", "RECORD", "map"] {
        for body in [
            "MATCH (q:P {k: 3}) RETURN q",
            "MATCH (p:P {k: 3}) RETURN coalesce(p, null) AS q",
        ] {
            let db = with_mine(declared, body);
            let id = rows(&db, "gql", "MATCH (z:P {k: 3}) RETURN id(z)").remove(0);
            for language in LANGUAGES {
                assert_eq!(
                    rows(
                        &db,
                        language,
                        "CALL mine() YIELD q RETURN q._id, q._labels, q.k, labels(q)"
                    ),
                    [[
                        id[0].clone(),
                        Value::List(vec![Value::from("P")].into()),
                        Value::Int64(3),
                        Value::Null
                    ]],
                    "{language} {declared} `{body}`"
                );
            }
        }
    }
}

/// Also under another name, and for a node the body creates.
#[test]
fn a_map_column_with_another_name_or_a_new_node_is_a_record() {
    for (body, k) in [
        ("MATCH (q:P {k: 3}) RETURN q", 3),
        ("INSERT (q:P {k: 9}) RETURN q", 9),
    ] {
        for language in LANGUAGES {
            assert_eq!(
                rows(
                    &with_mine("MAP", body),
                    language,
                    "CALL mine() YIELD q AS r RETURN r._labels, r.k, labels(r)"
                ),
                [[
                    Value::List(vec![Value::from("P")].into()),
                    Value::Int64(k),
                    Value::Null
                ]],
                "{language} `{body}`"
            );
        }
    }
}

/// A body on another graph gives records, bare and inside a list: their ids name nodes there.
/// So does a procedure that calls it.
#[test]
fn a_body_on_another_graph_gives_records() {
    let db = triangle();
    db.execute("CREATE GRAPH other").unwrap();
    db.execute("USE GRAPH other INSERT (:P {k: 30})").unwrap();
    define(&db, "bare", "NODE", "USE GRAPH other MATCH (q:P) RETURN q");
    define(
        &db,
        "listed",
        "LIST",
        "USE GRAPH other MATCH (p:P) RETURN collect(p) AS q",
    );
    define(&db, "outer", "NODE", "CALL bare() YIELD q RETURN q");
    define(&db, "over", "NODE", "USE GRAPH other CALL inner() YIELD q");
    define(&db, "inner", "NODE", "MATCH (q:P) RETURN q");
    for language in LANGUAGES {
        for (call, node) in [
            ("CALL bare()", "q"),
            ("CALL listed()", "q[0]"),
            ("CALL outer()", "q"),
            ("CALL over()", "q"),
        ] {
            assert_eq!(
                rows(
                    &db,
                    language,
                    &format!("{call} YIELD q RETURN {node}.k, {node}._labels, labels({node})")
                ),
                [[
                    Value::Int64(30),
                    Value::List(vec![Value::from("P")].into()),
                    Value::Null
                ]],
                "{language} `{call}`"
            );
            assert!(
                rows(
                    &db,
                    language,
                    &format!("{call} YIELD q MATCH (z:P) WHERE z = {node} RETURN z")
                )
                .is_empty(),
                "{language} `{call}`"
            );
        }
    }
}

/// A call without a RETURN beside a RETURN in a set operation: the node, edge, list, map or path
/// both give is one value. The oracle is the body in place of the call.
#[test]
fn a_call_and_a_return_give_the_same_values_to_a_set_operation() {
    for (declared, body, every) in [
        (
            "NODE",
            "MATCH (q:P {k: 3}) RETURN q",
            "MATCH (q:P) RETURN q",
        ),
        (
            "EDGE",
            "MATCH ()-[q:R {s: 2}]->() RETURN q",
            "MATCH ()-[q:R]->() RETURN q",
        ),
        (
            "LIST",
            "MATCH (p:P {k: 3}) RETURN [p] AS q",
            "MATCH (p:P) RETURN [p] AS q",
        ),
        (
            "MAP",
            "MATCH (p:P {k: 3}) RETURN {n: p} AS q",
            "MATCH (p:P) RETURN {n: p} AS q",
        ),
        (
            "PATH",
            "MATCH q = (:P)-[:R {s: 2}]->(:P) RETURN q",
            "MATCH q = (:P)-[:R]->(:P) RETURN q",
        ),
    ] {
        let db = with_mine(declared, body);
        for operation in [
            "UNION",
            "UNION ALL",
            "EXCEPT",
            "EXCEPT ALL",
            "INTERSECT",
            "INTERSECT ALL",
            "OTHERWISE",
        ] {
            for call in [
                "CALL mine()",
                "CALL mine() YIELD q",
                "CALL mine() YIELD q WHERE q IS NOT NULL",
                "CALL mine() YIELD q RETURN q",
            ] {
                for query in [
                    format!("{every} {operation} {call}"),
                    format!("{call} {operation} {every}"),
                    format!("{call} {operation} {call}"),
                    // More than two sides, and a set operation as a side of another
                    format!("{call} {operation} {every} {operation} {call}"),
                    format!("{every} {operation} {call} UNION {call}"),
                ] {
                    let sorted = |language: &str, query: &str| {
                        let mut rows: Vec<String> = rows(&db, language, query)
                            .iter()
                            .map(|row| format!("{row:?}"))
                            .collect();
                        rows.sort();
                        rows
                    };
                    let expected = sorted("gql", &query.replace(call, body));
                    assert_eq!(sorted("gql", &query), expected, "{declared} `{query}`");
                    // Of these Cypher has UNION only, and not both of its forms in a query.
                    if operation == "UNION"
                        || operation == "UNION ALL" && !query.contains("UNION CALL")
                    {
                        assert_eq!(sorted("cypher", &query), expected, "{declared} `{query}`");
                    }
                }
            }
        }
        db.execute(&format!("PROFILE {every} UNION CALL mine()"))
            .unwrap_or_else(|error| panic!("{declared}: {error}"));
    }
}

/// The nodes matched before a call that ends a side are the ones a RETURN gives, too: their
/// bare ids came out.
#[test]
fn a_node_beside_the_call_is_the_same_value_on_both_sides() {
    let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
    let returned = "MATCH (w:P), (q:P {k: 3}) RETURN w, q";
    let expected = outcome(&db, returned);
    assert_eq!(expected.len(), 3);
    let call = "MATCH (w:P) CALL mine() YIELD q";
    for query in [
        call.to_string(),
        format!("{call} UNION {returned}"),
        format!("{returned} UNION {call}"),
        format!("{call} UNION {call} RETURN w, q"),
    ] {
        assert_eq!(outcome(&db, &query), expected, "`{query}`");
    }
}

/// The rows of a Cypher query, in any order.
fn outcome(db: &GrafeoDB, query: &str) -> Vec<String> {
    let mut rows: Vec<String> = rows(db, "cypher", query)
        .iter()
        .map(|row| format!("{row:?}"))
        .collect();
    rows.sort();
    rows
}

/// A call as a side of a UNION in a `CALL { }` gives that node or edge to the clauses after it.
#[test]
fn a_call_as_a_side_in_a_subquery_gives_the_node() {
    for (declared, body, every, readers, writers) in [
        (
            "NODE",
            "MATCH (q:P {k: 3}) RETURN q",
            "MATCH (q:P) RETURN q",
            [
                "RETURN q",
                "RETURN q.k AS k, labels(q) AS l",
                "RETURN count(DISTINCT q) AS c",
                "MATCH (q)<-[r]-(m) RETURN m.k AS k",
            ],
            ["MATCH (z:P) WHERE z <> q SET z.n = 1", "DETACH DELETE q"],
        ),
        (
            "EDGE",
            "MATCH ()-[q:R {s: 2}]->() RETURN q",
            "MATCH ()-[q:R]->() RETURN q",
            [
                "RETURN q",
                "RETURN q.s AS s, type(q) AS t",
                "RETURN count(DISTINCT q) AS c",
                "MATCH (n)-[q]->(m) RETURN m.k AS k",
            ],
            ["MATCH ()-[z:R]->() WHERE z <> q SET z.n = 1", "DELETE q"],
        ),
    ] {
        let call = "CALL mine() YIELD q";
        for operation in ["UNION", "UNION ALL"] {
            // Without a RETURN on any side the body runs for its writes and gives no column
            let query = format!("CALL {{ {call} {operation} {call} }} RETURN q");
            let error = with_mine(declared, body)
                .execute_cypher(&query)
                .expect_err(&query)
                .to_string();
            assert!(
                error.contains("Undefined variable 'q'"),
                "`{query}`: {error}"
            );
            for sides in [
                format!("{every} {operation} {call}"),
                format!("{call} {operation} {every}"),
            ] {
                for end in readers {
                    let query = format!("CALL {{ {sides} }} {end}");
                    let db = with_mine(declared, body);
                    let expected = outcome(&db, &query.replace(call, body));
                    assert_eq!(outcome(&db, &query), expected, "{declared} `{query}`");
                }
                for end in writers {
                    let query = format!("CALL {{ {sides} }} {end}");
                    let [called, inline] =
                        [query.clone(), query.replace(call, body)].map(|query| {
                            let db = with_mine(declared, body);
                            rows(&db, "cypher", &query);
                            rows(&db, "gql", GRAPH)
                        });
                    assert_eq!(called, inline, "{declared} `{query}`");
                }
            }
        }
    }
}

/// The same inside a procedure's body, whose node is one to match from, and on another graph,
/// where it is a record.
#[test]
fn a_set_operation_in_a_body_compares_the_nodes() {
    for (operation, expected) in [
        ("UNION", vec![1, 2, 3]),
        ("EXCEPT", vec![1, 2]),
        ("INTERSECT", vec![3]),
    ] {
        let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
        define(
            &db,
            "here",
            "NODE",
            &format!("MATCH (q:P) RETURN q {operation} CALL mine()"),
        );
        db.execute("CREATE GRAPH other").unwrap();
        db.execute("USE GRAPH other INSERT (:P {k: 1}), (:P {k: 2}), (:P {k: 3})")
            .unwrap();
        define(
            &db,
            "there",
            "NODE",
            &format!(
                "USE GRAPH other MATCH (q:P) RETURN q {operation} USE GRAPH other CALL mine()"
            ),
        );
        for language in LANGUAGES {
            for (procedure, labels) in [
                ("here", Value::List(vec![Value::from("P")].into())),
                ("there", Value::Null),
            ] {
                let expected: Vec<_> = expected
                    .iter()
                    .map(|&k| [Value::Int64(k), labels.clone()])
                    .collect();
                assert_eq!(
                    rows(
                        &db,
                        language,
                        &format!("CALL {procedure}() YIELD q RETURN q.k, labels(q) ORDER BY q.k")
                    ),
                    expected,
                    "{language} {procedure} {operation}"
                );
            }
        }
    }
}

/// Everywhere a node leaves the statement it is its record, as the same RETURN run directly
/// gives it: with and without a RETURN after the call.
#[test]
fn a_statement_gives_the_records_of_the_nodes() {
    for (declared, body, _) in HOLDS_THE_THIRD {
        let db = with_mine(declared, body);
        let direct = rows(&db, "gql", body);
        for language in LANGUAGES {
            for call in [
                "CALL mine()",
                "CALL mine() YIELD q",
                "CALL mine() YIELD q RETURN q",
                "CALL mine() YIELD q WHERE q IS NOT NULL RETURN q",
                "CALL mine() YIELD q WITH q RETURN DISTINCT q",
                "CALL mine() YIELD q RETURN q UNION CALL mine() YIELD q RETURN q",
            ] {
                assert_eq!(
                    rows(&db, language, call),
                    direct,
                    "{language} {declared} `{body}` `{call}`"
                );
            }
            let wrapped = rows(
                &db,
                language,
                "CALL mine() YIELD q RETURN [q], {n: q}, collect(q)",
            );
            let list = Value::List(vec![direct[0][0].clone()].into());
            assert_eq!(wrapped[0][0], list, "{language} `{body}`");
            assert_eq!(wrapped[0][2], list, "{language} `{body}`");
        }
    }
    let db = with_mine("NODE", "MATCH (q:P) RETURN q");
    let sorted = rows(&db, "gql", "MATCH (q:P) RETURN q ORDER BY q.k DESC");
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "CALL mine() YIELD q RETURN q ORDER BY q.k DESC"
            ),
            sorted
        );
    }
    // Cypher may end a query of several clauses with the call.
    let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
    assert_eq!(
        rows(&db, "cypher", "MATCH (w:P {k: 1}) CALL mine() YIELD q"),
        rows(&db, "gql", "MATCH (w:P {k: 1}), (q:P {k: 3}) RETURN w, q")
    );
}

#[cfg(feature = "sql-pgq")]
#[test]
fn a_sql_call_gives_the_records_of_the_nodes() {
    let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
    let direct = rows(&db, "gql", "MATCH (q:P {k: 3}) RETURN q");
    assert_eq!(rows(&db, "sql", "CALL mine()"), direct);
}

/// PROFILE runs the call as the statement does, with its record at the end.
#[test]
fn a_call_that_gives_nodes_can_be_profiled() {
    let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
    for query in ["CALL mine()", "CALL mine() YIELD q RETURN q"] {
        db.execute(&format!("PROFILE {query}"))
            .unwrap_or_else(|error| panic!("`{query}`: {error}"));
    }
}

/// A procedure passes on the node of the one it calls, by each way its body can end.
#[test]
fn a_node_passes_through_procedures() {
    for outer in [
        "CALL mine()",
        "CALL mine() YIELD q",
        "CALL mine() YIELD q RETURN q",
        "CALL mine() YIELD q RETURN q ORDER BY q.k",
        "CALL mine() YIELD q AS n RETURN n",
    ] {
        for language in LANGUAGES {
            let db = with_mine("NODE", "MATCH (q:P {k: 1}) RETURN q");
            define(&db, "outer", "NODE", outer);
            assert_eq!(
                rows(
                    &db,
                    language,
                    "CALL outer() YIELD q MATCH (q)-[:R]->(x) RETURN labels(q), x.k ORDER BY x.k"
                ),
                [2, 3].map(|k| [Value::List(vec![Value::from("P")].into()), Value::Int64(k)]),
                "{language} `{outer}`"
            );
            assert_eq!(
                left_after(
                    &db,
                    language,
                    "CALL outer() YIELD q MATCH (z:P) WHERE z <> q DETACH DELETE z"
                ),
                [1],
                "{language} `{outer}`"
            );
        }
    }
}

/// A node the body creates is one to write to after the call.
#[test]
fn a_node_the_body_creates_is_that_node() {
    for language in LANGUAGES {
        let db = with_mine("NODE", "INSERT (q:P {k: 9}) RETURN q");
        assert_eq!(
            rows(
                &db,
                language,
                "CALL mine() YIELD q SET q.n = 1 RETURN q.k, q.n"
            ),
            [[Value::Int64(9), Value::Int64(1)]]
        );
        assert_eq!(
            rows(&db, "gql", "MATCH (z:P {k: 9}) RETURN z.n"),
            [[Value::Int64(1)]]
        );
    }
}

/// A SET reads the properties of a yielded node as those of a matched one.
#[test]
fn a_set_reads_the_properties_of_the_yielded_node() {
    for language in LANGUAGES {
        for (set, read, expected) in [
            ("SET z.k = q.k + 1", "z.k", [4, 4, 4]),
            ("SET z.x = q.k, z.k = z.k + 10", "z.x", [3, 3, 3]),
        ] {
            let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
            rows(
                &db,
                language,
                &format!("CALL mine() YIELD q MATCH (z:P) {set}"),
            );
            assert_eq!(
                rows(&db, "gql", &format!("MATCH (z:P) RETURN {read}")),
                expected.map(|value| [Value::Int64(value)]),
                "{language} `{set}`"
            );
        }
    }
}

/// A null node keeps every node, compared with or deleted.
#[test]
fn a_null_node_deletes_nothing() {
    for language in LANGUAGES {
        for end in [
            "MATCH (z:P) WHERE z <> q DETACH DELETE z",
            "DETACH DELETE q",
        ] {
            let db = with_mine("NODE", "OPTIONAL MATCH (q:P {k: 7}) RETURN q");
            assert_eq!(
                left_after(&db, language, &format!("CALL mine() YIELD q {end}")),
                [1, 2, 3],
                "{language} `{end}`"
            );
        }
    }
}

/// What a node has that its record does not: `id(q)` and `labels(q)`, where the record had the
/// keys `_id` and `_labels`; and neither it nor a list of it is a property value.
#[test]
fn a_yielded_node_has_no_id_key_and_is_no_property_value() {
    let db = with_mine("NODE", "MATCH (q:P {k: 3}) RETURN q");
    define(
        &db,
        "listed",
        "LIST",
        "MATCH (p:P {k: 3}) RETURN collect(p) AS q",
    );
    let id = rows(&db, "gql", "MATCH (z:P {k: 3}) RETURN id(z)").remove(0);
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "CALL mine() YIELD q RETURN id(q), q._id, q._labels, keys(q)"
            ),
            [[
                id[0].clone(),
                Value::Null,
                Value::Null,
                Value::List(vec![Value::from("k")].into())
            ]]
        );
        for procedure in ["mine", "listed"] {
            for write in ["MATCH (z:P {k: 1}) SET z.x = q", "CREATE (:X {p: q})"] {
                let error = db
                    .execute_language(
                        &format!("CALL {procedure}() YIELD q {write}"),
                        language,
                        None,
                    )
                    .expect_err(write)
                    .to_string();
                assert!(
                    error.contains("is no property value"),
                    "{language} {procedure} `{write}`: {error}"
                );
            }
        }
    }
}
