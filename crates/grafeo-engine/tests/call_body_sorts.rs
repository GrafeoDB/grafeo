//! A node or an edge that a `CALL { }` body returns under an `ORDER BY` of something it does not
//! return stays that node or edge for the query around it (#886). It came out as its record, which
//! equals no node: `q IN list`, `labels(q)`, a MATCH from it and `SET q.n` read nothing, and
//! `WHERE NOT z IN collect(q) DETACH DELETE z` deleted the nodes to keep.
//!
//! The oracle is the same query with a body that sorts in a `WITH` before its RETURN, or that
//! matches the rows the sort leaves: each reader gives the same rows, each writer the same graph.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main call_body_sorts::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Three nodes, `k` from 1 to 3, and three edges, `s` from 1 to 3: 1 to 2, 1 to 3 and 2 to 3.
pub(crate) fn triangle() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1}), (b:P {k: 2}), (c:P {k: 3}), \
         (a)-[:R {s: 1}]->(b), (a)-[:R {s: 2}]->(c), (b)-[:R {s: 3}]->(c)",
    )
    .unwrap();
    db
}

pub(crate) fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .to_vec()
}

/// The rows of `query` over a new [`triangle`], or what it leaves of the graph, in any order.
fn outcome(language: &str, query: &str, writes: bool) -> Vec<String> {
    let db = triangle();
    let mut rows = rows(&db, language, query);
    if writes {
        rows = self::rows(
            &db,
            "gql",
            "MATCH (z:P) OPTIONAL MATCH (z)-[e]->(o) \
             RETURN z.k, z.n, z.seen, e.s, e.n, o.k",
        );
    }
    let mut rows: Vec<String> = rows.iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    rows
}

/// Asserts that each of `readers` and `writers` does the same after `sorted` and after `plain`.
pub(crate) fn same(language: &str, sorted: &str, plain: &str, readers: &[&str], writers: &[&str]) {
    let ends = readers.iter().map(|end| (end, false));
    for (end, writes) in ends.chain(writers.iter().map(|end| (end, true))) {
        let query = format!("{sorted} {end}");
        assert_eq!(
            outcome(language, &query, writes),
            outcome(language, &format!("{plain} {end}"), writes),
            "{language} `{query}`"
        );
    }
}

/// A key computed from a returned column beside one that is not returned: both count, and a
/// `DELETE` takes the rows that the `LIMIT` of the body keeps.
#[test]
fn a_key_over_a_column_sorts_beside_one_that_is_not_returned() {
    for (keys, expected) in [
        ("abs(d) DESC, p.g", ["Shosanna", "Mia", "Vincent", "Butch"]),
        ("0 - d, p.g", ["Shosanna", "Vincent", "Butch", "Mia"]),
        (
            "abs(d) DESC, size(p.name) DESC",
            ["Shosanna", "Vincent", "Mia", "Butch"],
        ),
        ("d + p.i DESC, p.g", ["Shosanna", "Vincent", "Butch", "Mia"]),
    ] {
        for language in LANGUAGES {
            let db = GrafeoDB::new_in_memory();
            db.execute(
                "INSERT (:P {name: 'Vincent', i: 3, g: 2}), (:P {name: 'Butch', i: 1, g: 0}), \
                 (:P {name: 'Shosanna', i: 7, g: 3}), (:P {name: 'Mia', i: -3, g: 1})",
            )
            .unwrap();
            let names = |query: &str| -> Vec<Value> {
                let rows = rows(&db, language, query);
                rows.into_iter().map(|row| row[0].clone()).collect()
            };
            let sorted = format!("MATCH (p:P) RETURN p.name AS n, p.i * 2 AS d ORDER BY {keys}");
            let expected = expected.map(Value::from);
            assert_eq!(names(&sorted), expected, "{language} `{sorted}`");
            let delete =
                format!("CALL {{ {sorted} LIMIT 2 }} MATCH (x:P {{name: n}}) DETACH DELETE x");
            rows(&db, language, &delete);
            let mut left = names("MATCH (p:P) RETURN p.name AS n");
            left.sort_by_key(ToString::to_string);
            let mut kept = expected[2..].to_vec();
            kept.sort_by_key(ToString::to_string);
            assert_eq!(left, kept, "{language} `{delete}`");
        }
    }
}

/// What reads the node `q`.
pub(crate) const NODE_READERS: [&str; 6] = [
    "RETURN q",
    "RETURN q AS again, [q] AS list, {n: q} AS map",
    "RETURN labels(q) AS l, q.k AS k",
    "MATCH (z:P) WHERE z = q RETURN z.k AS k",
    "MATCH (q)-[:R]->(x) RETURN x.k AS k",
    "RETURN EXISTS { MATCH (q)-[:R]->() } AS e",
];

/// What writes by the node `q`.
pub(crate) const NODE_WRITERS: [&str; 4] = [
    "MATCH (z:P) WITH z, collect(q) AS kept WHERE NOT z IN kept DETACH DELETE z",
    "MATCH (z:P) WHERE z <> q SET z.n = coalesce(z.n, 0) + 1",
    "SET q.n = 1",
    "DETACH DELETE q",
];

/// What reads the edge `e`.
pub(crate) const EDGE_READERS: [&str; 3] = [
    "RETURN e",
    "RETURN type(e) AS t, e.s AS s",
    "MATCH ()-[z]->() WHERE z = e RETURN z.s AS s",
];

/// What writes by the edge `e`.
pub(crate) const EDGE_WRITERS: [&str; 3] = [
    "MATCH ()-[z]->() WITH z, collect(e) AS kept WHERE NOT z IN kept DELETE z",
    "SET e.n = 1",
    "DELETE e",
];

/// Beside a column `p` that hides the variable `p`, a key `p.k` of a body is the column's, as after
/// a WITH. A RETURN that ends a statement, a procedure or a VALUE reads the column first too, and
/// the variable where that ties. The map's `k` runs against the node's, so the first row is the
/// node with 3 by the column and the node with 1 by the variable.
#[test]
fn a_sorted_body_reads_the_column_that_hides_a_variable() {
    let database = || {
        let db = triangle();
        db.execute("MATCH (p:P) SET p.m = {k: 0 - p.k}").unwrap();
        db.execute(
            "CREATE PROCEDURE w() RETURNS (n INT64, p MAP) AS \
             { MATCH (p:P) RETURN p.k AS n, p.m AS p ORDER BY p.k LIMIT 1 }",
        )
        .unwrap();
        db
    };
    let sorted = "MATCH (p:P) RETURN p.k AS n, p.m AS p ORDER BY p.k LIMIT 1";
    let carried = "MATCH (p:P) WITH p, p.m AS m RETURN p.k AS n, m AS p ORDER BY p.k LIMIT 1";
    let distinct = "MATCH (p:P) RETURN DISTINCT toString(p.k) AS t, p.m AS p ORDER BY p.k LIMIT 1";
    let repeated = "MATCH (p:P) RETURN DISTINCT p.k AS n, p.m AS p ORDER BY p.k LIMIT 1";
    let grouped = "MATCH (p:P) RETURN p.k AS n, p.m AS p, count(*) AS c ORDER BY p.k LIMIT 1";
    for language in LANGUAGES {
        for (query, expected) in [
            (format!("CALL {{ {sorted} }} RETURN n"), &[3][..]),
            (format!("CALL {{ {carried} }} RETURN n"), &[3]),
            (format!("CALL {{ {distinct} }} RETURN toInteger(t)"), &[3]),
            (
                format!("UNWIND [1, 2] AS u CALL (u) {{ {sorted} }} RETURN n"),
                &[3, 3],
            ),
            (
                format!("CALL {{ {sorted} UNION ALL {carried} }} RETURN n"),
                &[3, 3],
            ),
            (
                format!("CALL {{ CALL {{ {sorted} }} RETURN n }} RETURN n"),
                &[3],
            ),
            // After DISTINCT and after an aggregate the key is the item it repeats
            (format!("CALL {{ {repeated} }} RETURN n"), &[1]),
            (format!("CALL {{ {grouped} }} RETURN n"), &[1]),
            (sorted.to_string(), &[3]),
            ("CALL w() YIELD n RETURN n".to_string(), &[3]),
        ] {
            let first: Vec<Value> = (rows(&database(), language, &query).iter())
                .map(|row| row[0].clone())
                .collect();
            let expected: Vec<Value> = expected.iter().copied().map(Value::Int64).collect();
            assert_eq!(first, expected, "{language} `{query}`");
        }
        // What the body keeps is what a write after it reads
        let db = database();
        let body = "MATCH (p:P) RETURN p AS q, p.m AS p ORDER BY p.k LIMIT 1";
        rows(&db, language, &format!("CALL {{ {body} }} DETACH DELETE q"));
        assert_eq!(
            rows(&db, "gql", "MATCH (z:P) RETURN z.k ORDER BY z.k"),
            [[Value::Int64(1)], [Value::Int64(2)]],
            "{language}"
        );
    }
    let value = "RETURN VALUE { MATCH (p:P) RETURN p.m AS p ORDER BY p.k LIMIT 1 } AS v \
                 NEXT RETURN 0 - v.k";
    assert_eq!(rows(&database(), "gql", value), [[Value::Int64(3)]]);
}

/// A body that leaves the node with `k` 3, once.
const THIRD: &str = "CALL { MATCH (q:P {k: 3}) RETURN q }";

/// Each place of the sort in a body, for a returned node.
#[test]
fn a_node_a_sorted_body_returns_stays_that_node() {
    for (sorted, plain) in [
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s }",
            "CALL { MATCH (:P)-[:R]->(q:P) RETURN q }",
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s LIMIT 1 }",
            "CALL { MATCH (p:P)-[r:R]->(q:P) WITH q, r ORDER BY r.s LIMIT 1 RETURN q }",
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s SKIP 2 }",
            "CALL { MATCH (p:P)-[r:R]->(q:P) WITH q, r ORDER BY r.s SKIP 2 RETURN q }",
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s SKIP 1 LIMIT 1 }",
            "CALL { MATCH (p:P)-[r:R]->(q:P) WITH q, r ORDER BY r.s SKIP 1 LIMIT 1 RETURN q }",
        ),
        // A key it returns and one it does not, and only a returned one
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY q.k DESC, p.k LIMIT 2 }",
            "CALL { MATCH (p:P)-[r:R]->(q:P) WITH q, p ORDER BY q.k DESC, p.k LIMIT 2 RETURN q }",
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY q.k DESC LIMIT 2 }",
            "CALL { MATCH (p:P)-[r:R]->(q:P) WITH q ORDER BY q.k DESC LIMIT 2 RETURN q }",
        ),
        // The name before the RETURN renames it
        (
            "CALL { MATCH (:P)-[:R]->(x:P) RETURN x AS q ORDER BY x.k DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) \
             RETURN q ORDER BY COUNT { MATCH (p)-[:R]->() }, r.s LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH t = (:P)-[:R]->(q:P) RETURN q ORDER BY length(t), q.k DESC LIMIT 1 }",
            THIRD,
        ),
        // DISTINCT, whose result comes once for all values of the key
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) \
             RETURN DISTINCT q ORDER BY COUNT { MATCH (p)-[:R]->() } LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN DISTINCT q ORDER BY q.k, rand() }",
            "CALL { MATCH (q:P) WHERE q.k > 1 RETURN q }",
        ),
        // One side of a UNION, a CALL in a CALL, and a body that writes first
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1 \
             UNION ALL MATCH (q:P {k: 1}) RETURN q }",
            "CALL { MATCH (q:P) WHERE q.k <> 2 RETURN q }",
        ),
        (
            "CALL { CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1 } RETURN q }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) SET q.seen = 1 RETURN q ORDER BY r.s DESC LIMIT 1 }",
            "CALL { MATCH (p:P)-[r:R]->(q:P) SET q.seen = 1 WITH q, r ORDER BY r.s DESC LIMIT 1 \
             RETURN q }",
        ),
        // Once for each row, from an imported node
        (
            "MATCH (w:P) WHERE w.k < 3 \
             CALL (w) { MATCH (w)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1 } WITH q",
            "MATCH (w:P) WHERE w.k < 3 MATCH (q:P {k: 3}) WITH q",
        ),
    ] {
        for language in LANGUAGES {
            same(language, sorted, plain, &NODE_READERS, &NODE_WRITERS);
        }
    }
}

/// The bodies only GQL has: the other set operations, an optional CALL, and a `RETURN *` after a
/// procedure whose columns the statement does not name.
#[test]
fn a_node_a_sorted_gql_body_returns_stays_that_node() {
    for (sorted, plain) in [
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1 \
             OTHERWISE MATCH (q:P) RETURN q }",
            THIRD,
        ),
        (
            "CALL { MATCH (q:P {k: 9}) RETURN q \
             OTHERWISE MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s \
             EXCEPT MATCH (q:P {k: 2}) RETURN q }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN q ORDER BY r.s \
             INTERSECT MATCH (q:P {k: 3}) RETURN q }",
            THIRD,
        ),
        // Node 3 has no edge, and its row stays with a null
        (
            "MATCH (w:P) \
             OPTIONAL CALL (w) { MATCH (w)-[r:R]->(q:P) RETURN q ORDER BY r.s DESC LIMIT 1 } \
             FILTER q IS NOT NULL",
            "MATCH (w:P) WHERE w.k < 3 MATCH (q:P {k: 3})",
        ),
        (
            "CALL { MATCH (q:P {k: 3}) CALL { CALL grafeo.labels() RETURN * } RETURN * }",
            THIRD,
        ),
    ] {
        same("gql", sorted, plain, &NODE_READERS, &NODE_WRITERS);
    }
    let db = triangle();
    let nulls = "MATCH (w:P) \
                 OPTIONAL CALL (w) { MATCH (w)-[r:R]->(q:P) RETURN q ORDER BY r.s LIMIT 1 } \
                 RETURN w.k, q.k ORDER BY w.k";
    assert_eq!(
        rows(&db, "gql", nulls),
        [
            [Value::Int64(1), Value::Int64(2)],
            [Value::Int64(2), Value::Int64(3)],
            [Value::Int64(3), Value::Null],
        ]
    );
}

/// A node that an item computes, or that a list, a map or a path holds.
#[test]
fn a_node_in_a_value_of_a_sorted_body_stays_that_node() {
    let ends = "MATCH (q:P) WHERE q.k > 1 WITH q";
    for (sorted, plain) in [
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN coalesce(q, p) AS q ORDER BY r.s DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) \
             RETURN CASE WHEN r.s > 0 THEN q END AS q ORDER BY r.s DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN head([q, p]) AS q ORDER BY r.s DESC LIMIT 1 }",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN [q] AS l ORDER BY r.s DESC LIMIT 1 } \
             WITH l[0] AS q",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) RETURN {n: q} AS m ORDER BY r.s DESC LIMIT 1 } \
             WITH m.n AS q",
            THIRD,
        ),
        (
            "CALL { MATCH (p:P)-[r:R]->(q:P) WITH p, collect(q) AS l RETURN l ORDER BY p.k LIMIT 1 } \
             UNWIND l AS q WITH q",
            ends,
        ),
        (
            "CALL { MATCH t = (:P)-[r:R]->(:P) RETURN nodes(t) AS l ORDER BY r.s DESC LIMIT 1 } \
             UNWIND l AS q WITH q",
            ends,
        ),
        (
            "CALL { MATCH t = (:P)-[r:R]->(:P) RETURN t ORDER BY r.s DESC LIMIT 1 } \
             UNWIND nodes(t) AS q WITH q",
            ends,
        ),
    ] {
        for language in LANGUAGES {
            same(language, sorted, plain, &NODE_READERS, &NODE_WRITERS);
        }
    }
}

/// The same for an edge: `DELETE z` for every edge but the returned one deleted that one too.
#[test]
fn an_edge_a_sorted_body_returns_stays_that_edge() {
    let plain = "MATCH ()-[e:R {s: 2}]->() WITH e";
    for sorted in [
        "CALL { MATCH (p:P)-[e:R]->(q:P) RETURN e ORDER BY p.k, q.k DESC LIMIT 1 }",
        "CALL { MATCH t = (p:P)-[:R]->(q:P) \
         RETURN head(relationships(t)) AS e ORDER BY p.k, q.k DESC LIMIT 1 }",
        "CALL { MATCH t = (p:P)-[:R]->(q:P) \
         RETURN relationships(t) AS l ORDER BY p.k, q.k DESC LIMIT 1 } UNWIND l AS e WITH e",
    ] {
        for language in LANGUAGES {
            same(language, sorted, plain, &EDGE_READERS, &EDGE_WRITERS);
        }
    }
}

/// A key that reads a name only the record of the returned node or edge has (#882): the body
/// passes the node on, and sorts by what the record would say.
#[test]
fn a_sorted_body_reads_the_names_of_the_record() {
    for (key, plain) in [
        ("q._id DESC", "id(n) DESC"),
        ("-q._id", "id(n) DESC"),
        ("q._labels, q._id DESC", "id(n) DESC"),
        // Beside a key that the RETURN leaves out
        ("n.none, q._id DESC", "id(n) DESC"),
        ("COUNT { MATCH (:Q) } + q._id DESC", "id(n) DESC"),
        // The item of a list, not the node
        ("[q IN [{_id: 0}] | q._id], q._id DESC", "id(n) DESC"),
    ] {
        for language in LANGUAGES {
            let sorted = format!("CALL {{ MATCH (n:P) RETURN n AS q ORDER BY {key} LIMIT 1 }}");
            let plain =
                format!("CALL {{ MATCH (n:P) WITH n ORDER BY {plain} LIMIT 1 RETURN n AS q }}");
            same(language, &sorted, &plain, &NODE_READERS, &NODE_WRITERS);
        }
    }
    for (key, plain) in [
        ("e._id DESC", "id(r) DESC"),
        ("e._target DESC, e._source DESC", "id(b) DESC, id(a) DESC"),
        ("e._source DESC", "id(a) DESC"),
        ("e._type, e._id DESC", "id(r) DESC"),
    ] {
        for language in LANGUAGES {
            let from = "MATCH (a:P)-[r:R]->(b:P)";
            let sorted = format!("CALL {{ {from} RETURN r AS e ORDER BY {key} LIMIT 1 }}");
            let plain =
                format!("CALL {{ {from} WITH a, b, r ORDER BY {plain} LIMIT 1 RETURN r AS e }}");
            same(language, &sorted, &plain, &EDGE_READERS, &EDGE_WRITERS);
        }
    }
}

/// The item of a list hides the column of its name in what is read for each item, but not in the
/// list, and no other column; a column may hold a node in some rows and a number in others. The
/// body keeps the node with the highest id, so a DELETE after it deletes that one.
#[test]
fn a_sorted_body_reads_the_record_beside_an_item_of_its_name() {
    for (items, key) in [
        ("n AS q", "[q IN [q._id] | q][0]"),
        ("n AS q", "[q IN [0] WHERE q = 0 | q][0] + q._id"),
        ("n AS q", "reduce(q = q._id, x IN [1] | q + x)"),
        ("n AS q", "reduce(q = 0, x IN [q._id] | q + x)"),
        ("n AS q", "reduce(x = 0, q IN [q._id] | q + x)"),
        ("1 AS o, n AS q", "[o IN [1] | o + q._id][0]"),
        (
            "1 AS o, n AS q",
            "coalesce([o IN [1] WHERE o + q._id > 2 | 1][0], 0)",
        ),
        ("1 AS o, n AS q", "reduce(o = 0, x IN [1] | o + q._id)"),
        (
            "n AS q",
            "CASE WHEN any(q IN [q._id] WHERE q = 2) THEN 1 ELSE 0 END",
        ),
        ("coalesce(n, 0) AS q", "q._id"),
        ("CASE WHEN n.k > 0 THEN n ELSE 0 END AS q", "q._id"),
        ("[n, 1][n.k - n.k] AS q", "q._id"),
    ] {
        for language in LANGUAGES {
            let body = format!("CALL {{ MATCH (n:P) RETURN {items} ORDER BY {key} DESC LIMIT 1 }}");
            let db = triangle();
            assert_eq!(
                rows(&db, language, &format!("{body} RETURN q.k")),
                [[Value::Int64(3)]],
                "{language} `{body}`"
            );
            rows(&db, language, &format!("{body} DETACH DELETE q"));
            assert_eq!(
                rows(&db, "gql", "MATCH (z:P) RETURN z.k ORDER BY z.k"),
                [[Value::Int64(1)], [Value::Int64(2)]],
                "{language} `{body}`"
            );
        }
    }
}

/// A number or a list has no id, so by `_id` it sorts as null, as after the body.
#[test]
fn a_sorted_body_reads_no_id_of_a_value() {
    for language in LANGUAGES {
        for item in ["n.k", "[n]", "'n'"] {
            let query = format!(
                "CALL {{ MATCH (n:P) RETURN {item} AS q, n.k AS k ORDER BY q._id, k DESC LIMIT 1 }} \
                 RETURN k"
            );
            assert_eq!(
                rows(&triangle(), language, &query),
                [[Value::Int64(3)]],
                "{language} `{query}`"
            );
        }
    }
}

/// A map's own `_id`, and a node's property of that name, are read as after the body.
#[test]
fn a_sorted_body_reads_an_id_of_its_own() {
    let db = triangle();
    db.execute("MATCH (z:P) SET z._id = 10 - z.k").unwrap();
    for language in LANGUAGES {
        for (item, read) in [("{_id: 0 - n.k}", "0 - q._id"), ("n", "q.k")] {
            let query = format!(
                "CALL {{ MATCH (n:P) RETURN {item} AS q ORDER BY q._id LIMIT 1 }} RETURN {read}"
            );
            assert_eq!(
                rows(&db, language, &query),
                [[Value::Int64(3)]],
                "{language} `{query}`"
            );
        }
    }
}

/// A side of a set operation that is the call of a procedure, with no RETURN of its own (GQL's
/// `RETURN *` over it adds none), beside one that returns a node: the node stays one, and the
/// procedure's values come as they are.
#[test]
fn a_procedure_beside_a_sorted_side_keeps_the_node() {
    let node = "MATCH (p:P)-[r:R]->(q:P) RETURN q AS label ORDER BY r.s DESC LIMIT 1";
    let all = "CALL grafeo.labels() YIELD label RETURN *";
    let some = "CALL grafeo.labels() YIELD label WHERE label = 'P' RETURN *";
    let none = "CALL grafeo.labels() YIELD label WHERE label = 'Q' RETURN *";
    for (language, body, procedure_rows) in [
        ("gql", format!("{node} UNION ALL {all}"), 1),
        ("gql", format!("{all} UNION ALL {node}"), 1),
        ("gql", format!("{node} UNION ALL {some}"), 1),
        ("gql", format!("{node} EXCEPT {all}"), 0),
        ("gql", format!("{none} OTHERWISE {node}"), 0),
        ("gql", format!("{node} UNION {all}"), 1),
        (
            "cypher",
            format!("{node} UNION ALL CALL grafeo.labels()"),
            1,
        ),
        (
            "cypher",
            format!("{node} UNION ALL CALL grafeo.labels() YIELD label"),
            1,
        ),
    ] {
        let db = triangle();
        let mut values = rows(&db, language, &format!("CALL {{ {body} }} RETURN label"));
        let before = values.len();
        values.retain(|row| row[0] != Value::from("P"));
        assert_eq!(
            (before, values),
            (
                1 + procedure_rows,
                rows(&db, "gql", "MATCH (q:P {k: 3}) RETURN q")
            ),
            "{language} `{body}`"
        );
        let query = format!("CALL {{ {body} }} MATCH (z:P) WHERE z = label RETURN z.k");
        assert_eq!(
            rows(&db, language, &query),
            [[Value::Int64(3)]],
            "{language} `{query}`"
        );
        let query = format!(
            "CALL {{ {body} }} WITH collect(label) AS kept \
             MATCH (z:P) WHERE NOT z IN kept DETACH DELETE z"
        );
        rows(&db, language, &query);
        assert_eq!(
            rows(&db, "gql", "MATCH (z:P) RETURN z.k"),
            [[Value::Int64(3)]],
            "{language} `{query}`"
        );
    }
}

/// A node is no label, so nothing is on both sides, whichever comes first.
#[test]
fn a_node_and_a_procedure_have_no_row_in_common() {
    let node = "MATCH (p:P)-[r:R]->(q:P) RETURN q AS label ORDER BY r.s DESC LIMIT 1";
    let all = "CALL grafeo.labels() YIELD label RETURN *";
    for body in [
        format!("{node} INTERSECT {all}"),
        format!("{all} INTERSECT {node}"),
    ] {
        let query = format!("CALL {{ {body} }} RETURN label");
        assert!(rows(&triangle(), "gql", &query).is_empty(), "`{query}`");
    }
}

/// openCypher wants a RETURN on every side of a UNION or on none. A side without one passed its
/// variables on, so a DELETE after the body would remove every node that side matched.
#[test]
fn a_cypher_side_without_a_return_beside_one_with_is_refused() {
    let node = "MATCH (q:P {k: 1}) RETURN q";
    for bare in [
        "MATCH (q:P) SET q.x = 1",
        "MATCH (q:P)",
        "MATCH (q:P) WITH q WHERE q.k > 1",
        "CREATE (q:P {k: 9})",
        "CALL { MATCH (q:P) RETURN q }",
        "MATCH (q:P) CALL (q) { SET q.x = 1 }",
    ] {
        for (body, columns) in [
            (format!("{node} UNION ALL {bare}"), "[q] vs []"),
            (format!("{node} UNION {bare}"), "[q] vs []"),
            (format!("{bare} UNION ALL {node}"), "[] vs [q]"),
            (
                format!("{node} UNION ALL {node} UNION ALL {bare}"),
                "[q] vs []",
            ),
        ] {
            for end in ["RETURN q", "DETACH DELETE q"] {
                let db = triangle();
                let query = format!("CALL {{ {body} }} {end}");
                let error = db
                    .execute_language(&query, "cypher", None)
                    .expect_err(&query)
                    .to_string();
                assert!(
                    error.contains(&format!(
                        "All UNION branches must return the same columns in the same order: \
                         {columns}"
                    )),
                    "`{query}`: {error}"
                );
                let left = "MATCH (z:P) RETURN z.k, z.x ORDER BY z.k";
                assert_eq!(
                    rows(&db, "gql", left),
                    [1, 2, 3].map(|k| [Value::Int64(k), Value::Null]),
                    "`{query}`"
                );
            }
        }
    }
}

/// What the refusal leaves: a body with no RETURN on any side runs for its writes and passes each
/// row on once, and the call of a procedure gives its columns without a RETURN.
#[test]
fn a_cypher_union_without_a_return_or_with_a_procedure_runs() {
    let db = triangle();
    for union in ["UNION", "UNION ALL"] {
        let query = format!(
            "MATCH (w:P) CALL {{ MATCH (q:P {{k: 1}}) SET q.n = 1 \
             {union} MATCH (q:P {{k: 2}}) SET q.n = 2 }} RETURN w.k ORDER BY w.k"
        );
        assert_eq!(
            rows(&db, "cypher", &query),
            [1, 2, 3].map(|k| [Value::Int64(k)]),
            "`{query}`"
        );
    }
    assert_eq!(
        rows(&db, "gql", "MATCH (z:P) RETURN z.n ORDER BY z.k"),
        [[Value::Int64(1)], [Value::Int64(2)], [Value::Null]]
    );
    for procedure in [
        "CALL grafeo.labels()",
        "CALL grafeo.labels() YIELD label",
        "CALL grafeo.labels() YIELD label WHERE label = 'P'",
        "CALL grafeo.labels() YIELD label WHERE EXISTS { MATCH (p:P) WHERE labels(p) = [label] }",
        "CALL grafeo.labels() YIELD label ORDER BY label LIMIT 1",
    ] {
        let returned = "RETURN 'Q' AS label";
        let query = format!("CALL {{ {returned} UNION ALL {procedure} }} RETURN label");
        let (p, q) = ([Value::from("P")], [Value::from("Q")]);
        assert_eq!(
            rows(&db, "cypher", &query),
            [q.clone(), p.clone()],
            "`{query}`"
        );
        // The names are the first side's, so it needs the YIELD
        if procedure.contains("YIELD") {
            let query = format!("CALL {{ {procedure} UNION ALL {returned} }} RETURN label");
            assert_eq!(rows(&db, "cypher", &query), [p, q], "`{query}`");
        }
        // One side with a RETURN makes the rows the body's, whichever side it is
        let body = format!("CALL {{ {procedure} UNION ALL {returned} }}");
        assert_eq!(
            rows(&db, "cypher", &format!("{body} RETURN 1 AS one")).len(),
            2,
            "`{body}`"
        );
        let error = db
            .execute_language(&body, "cypher", None)
            .expect_err(&body)
            .to_string();
        assert!(
            error.contains("Query cannot conclude with CALL"),
            "`{body}`: {error}"
        );
    }
}

/// The call of a procedure gives its columns without a RETURN only where it is all its side has: a
/// clause before it and a variable the CALL imports are columns too, and a UNION reads columns by
/// their place, so the other side's value was lost.
#[test]
fn a_cypher_procedure_side_with_more_than_the_call_needs_a_return() {
    for (outer, scope, start, times) in [
        ("", "", "MATCH (a:P)", 3),
        ("", "", "UNWIND [7, 8] AS a", 2),
        ("", "", "CREATE (a:P {k: 9})", 1),
        ("MATCH (w:P {k: 2})", "(w)", "", 1),
        ("MATCH (w:P {k: 2})", "(*)", "", 1),
        ("MATCH (w:P {k: 2})", "", "WITH w", 1),
    ] {
        for union in ["UNION", "UNION ALL"] {
            for call in [
                "CALL grafeo.labels()",
                "CALL grafeo.labels() YIELD label",
                "CALL grafeo.labels() YIELD label WHERE label = 'P'",
            ] {
                let (returned, bare) = ("RETURN 'Q' AS label", format!("{start} {call}"));
                for body in [
                    format!("{returned} {union} {bare}"),
                    format!("{bare} {union} {returned}"),
                ] {
                    let db = triangle();
                    let query = format!("{outer} CALL {scope} {{ {body} }} RETURN label");
                    let error = db
                        .execute_language(&query, "cypher", None)
                        .expect_err(&query)
                        .to_string();
                    assert!(
                        error.contains("needs a RETURN after its YIELD"),
                        "`{query}`: {error}"
                    );
                    assert_eq!(rows(&db, "gql", "MATCH (z:P) RETURN z.k").len(), 3);
                }
            }
            let named = format!("{start} CALL grafeo.labels() YIELD label RETURN label");
            let query = format!(
                "{outer} CALL {scope} {{ RETURN 'Q' AS label {union} {named} }} RETURN label"
            );
            let mut expected = vec![[Value::from("Q")]];
            let times = if union == "UNION" { 1 } else { times };
            expected.extend(std::iter::repeat_n([Value::from("P")], times));
            assert_eq!(rows(&triangle(), "cypher", &query), expected, "`{query}`");
        }
    }
    // Each side imports its own: the call's side imports nothing here
    let query = "MATCH (w:P {k: 2}) \
                 CALL { WITH w RETURN w.k AS label UNION ALL CALL grafeo.labels() YIELD label } \
                 RETURN label";
    assert_eq!(
        rows(&triangle(), "cypher", query),
        [[Value::Int64(2)], [Value::from("P")]]
    );
}

/// GQL refuses a side without a RETURN beside one with it as well.
#[test]
fn a_gql_side_without_a_return_beside_one_with_is_refused() {
    let (node, write) = ("MATCH (q:P {k: 1}) RETURN q", "MATCH (q:P) SET q.x = 1");
    for (body, columns) in [
        (format!("{node} UNION ALL {write}"), "[q] vs []"),
        (format!("{write} UNION {node}"), "[] vs [q]"),
    ] {
        let db = triangle();
        let query = format!("CALL {{ {body} }} DETACH DELETE q");
        let error = db.execute(&query).expect_err(&query).to_string();
        assert!(error.contains(columns), "`{query}`: {error}");
        assert_eq!(
            rows(&db, "gql", "MATCH (z:P) RETURN z.k, z.x ORDER BY z.k"),
            [1, 2, 3].map(|k| [Value::Int64(k), Value::Null]),
            "`{query}`"
        );
    }
}

/// More rows than one chunk holds: every row keeps its own node. The rows come in the order of the
/// key right after the CALL; a MATCH after it promises no order.
#[test]
fn every_row_of_a_large_sorted_body_keeps_its_node() {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(1, 5000) AS i INSERT (:N {i: i})-[:R {s: -i}]->(:M {i: i})")
        .unwrap();
    let body = "CALL { MATCH (n:N)-[r:R]->(:M) RETURN n ORDER BY r.s }";
    let label = || Value::List(vec![Value::from("N")].into());
    for language in LANGUAGES {
        let found = rows(&db, language, &format!("{body} RETURN n.i, labels(n)"));
        let expected = (1..=5000).rev().map(|i| vec![Value::Int64(i), label()]);
        assert!(
            found.into_iter().eq(expected),
            "{language}: right after the CALL"
        );

        let query = format!("{body} MATCH (n)-[:R]->(m) RETURN n.i, labels(n), m.i");
        let mut found = rows(&db, language, &query);
        found.sort_by_key(|row| row[0].as_int64());
        let expected = (1..=5000).map(|i| vec![Value::Int64(i), label(), Value::Int64(i)]);
        assert!(
            found.into_iter().eq(expected),
            "{language}: a MATCH from the node"
        );
    }
}

/// The sort with a LIMIT keeps its first rows only, and PROFILE has a line for each step.
#[test]
fn a_sorted_body_with_a_limit_is_one_top_k() {
    let db = triangle();
    for language in LANGUAGES {
        let query = "PROFILE MATCH (w:P) \
                     CALL (w) { MATCH (w)-[r:R]->(q:P) RETURN q ORDER BY r.s LIMIT 1 } RETURN q.k";
        let result = db.execute_language(query, language, None).unwrap();
        let mut steps = vec![result.profile.unwrap().root];
        let mut names = Vec::new();
        while let Some(step) = steps.pop() {
            names.push(step.operator);
            steps.extend(step.children);
        }
        let count = |name: &str| names.iter().filter(|step| *step == name).count();
        assert_eq!(
            (count("TopK"), count("Sort")),
            (1, 0),
            "{language}: {names:?}"
        );
    }
}
