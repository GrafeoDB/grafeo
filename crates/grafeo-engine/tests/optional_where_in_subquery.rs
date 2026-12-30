//! The WHERE of an EXISTS, COUNT or VALUE body belongs to its last MATCH. If
//! that one is optional, the WHERE decides which matches count and keeps every
//! row before it, as in the statement (ISO/IEC 39075 16.4). In GQL it filtered
//! the rows, so a DELETE after a NOT EXISTS removed too many nodes. The
//! oracles: Cypher, and the same body in a CALL.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main optional_where_in_subquery::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

/// A body over `n` and `o` (node 1), the rows it has for `n` 1, 2 and 3, and
/// how many of them have a `b`.
const BODIES: [(&str, [i64; 3], [i64; 3]); 21] = [
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE b.k = 2",
        [1, 1, 1],
        [1, 0, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE b IS NULL",
        [1, 1, 1],
        [0, 0, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE b.k > o.k",
        [1, 1, 1],
        [1, 1, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE o.k = 7",
        [1, 1, 1],
        [0, 0, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE o.k = 7 OR b.k = 2",
        [1, 1, 1],
        [1, 0, 0],
    ),
    (
        "OPTIONAL MATCH (n)-->(b) WHERE b.k = 2",
        [1, 1, 1],
        [1, 0, 0],
    ),
    (
        "OPTIONAL MATCH (x)-->(b) WHERE b.k > 1",
        [2, 2, 2],
        [2, 2, 2],
    ),
    (
        "OPTIONAL MATCH (x)-->(b) WHERE b.k > 7",
        [1, 1, 1],
        [0, 0, 0],
    ),
    (
        "MATCH (x) OPTIONAL MATCH (x)-->(b) WHERE b.k = n.k",
        [3, 3, 3],
        [1, 1, 1],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (x)-->(b) WHERE b.k > n.k",
        [2, 1, 1],
        [2, 1, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) OPTIONAL MATCH (b)-->(c) WHERE b.k = 2",
        [1, 1, 1],
        [1, 1, 1],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE EXISTS { MATCH (b)-->(c {k: 3}) }",
        [1, 1, 1],
        [1, 0, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) \
         WHERE EXISTS { MATCH (b) OPTIONAL MATCH (b)-->(c) WHERE c.k = 3 }",
        [1, 1, 1],
        [1, 1, 1],
    ),
    // The last MATCH is not optional: its WHERE filters
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) MATCH (n)-->(c) WHERE c.k = 1",
        [0, 0, 1],
        [0, 0, 1],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE EXISTS { MATCH (b)-->(c) WHERE c.k = o.k }",
        [1, 1, 1],
        [0, 1, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE EXISTS { MATCH (b)-->(o) }",
        [1, 1, 1],
        [0, 1, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) \
         WHERE COUNT { MATCH (b)-->(c) WHERE c.k = o.k } > 0",
        [1, 1, 1],
        [0, 1, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE b.k = 1 OR EXISTS { MATCH (b)-->(o) }",
        [1, 1, 1],
        [0, 1, 1],
    ),
    (
        "OPTIONAL MATCH (n)-->(b) WHERE EXISTS { MATCH (b)-->(o) }",
        [1, 1, 1],
        [0, 1, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH p = (n)-->(b) WHERE length(p) = 1 AND b.k = 2",
        [1, 1, 1],
        [1, 0, 0],
    ),
    (
        "MATCH (n) OPTIONAL MATCH (n)-->(b), (b)-->(c) WHERE c.k = o.k",
        [1, 1, 1],
        [0, 1, 0],
    ),
];

/// Bodies that only GQL has.
const GQL_BODIES: [(&str, [i64; 3], [i64; 3]); 1] = [(
    "MATCH (n) OPTIONAL MATCH (n)-[e]->{1,2}(b) WHERE b.k = 2",
    [1, 1, 1],
    [1, 0, 1],
)];

/// A triangle of nodes 1, 2 and 3.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (a:N {k: 1})-[:E]->(b:N {k: 2})-[:E]->(c:N {k: 3}), (c)-[:E]->(a)")
        .unwrap();
    db
}

/// The first column of `query`, integers in the order of its rows.
fn column(db: &GrafeoDB, language: &str, query: &str) -> Vec<i64> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .iter()
        .map(|row| {
            row[0]
                .as_int64()
                .unwrap_or_else(|| panic!("{language} `{query}`: {row:?}"))
        })
        .collect()
}

#[test]
fn the_where_of_a_last_optional_match_keeps_the_rows_of_the_body() {
    let db = database();
    let rows = "MATCH (o {k: 1}), (n)";
    let both = BODIES.map(|body| (body, &["gql", "cypher"][..]));
    let gql = GQL_BODIES.map(|body| (body, &["gql"][..]));
    for ((body, counts, found), languages) in both.into_iter().chain(gql) {
        for language in languages {
            for (call, expected) in [("count(*)", counts), ("count(b)", found)] {
                let query = format!(
                    "{rows} CALL (n, o) {{ {body} RETURN {call} AS m }} RETURN m ORDER BY n.k"
                );
                assert_eq!(
                    column(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
            }
            for query in [
                format!("{rows} RETURN COUNT {{ {body} }} AS m ORDER BY n.k"),
                format!(
                    "{rows} CALL (n, o) {{ RETURN COUNT {{ {body} }} AS m }} RETURN m ORDER BY n.k"
                ),
            ] {
                assert_eq!(
                    column(&db, language, &query),
                    counts,
                    "{language} `{query}`"
                );
            }
            for (test, holds) in [("EXISTS", true), ("NOT EXISTS", false)] {
                let kept: Vec<i64> = (1..=3)
                    .zip(counts)
                    .filter(|(_, count)| (*count > 0) == holds)
                    .map(|(k, _)| k)
                    .collect();
                for test in [
                    format!("{test} {{ {body} }}"),
                    format!("n.k = 7 OR {test} {{ {body} }}"),
                ] {
                    let query = format!("{rows} WHERE {test} RETURN n.k AS k ORDER BY k");
                    assert_eq!(column(&db, language, &query), kept, "{language} `{query}`");
                }
            }
        }
        for (call, expected) in [
            ("count(*)", counts),
            ("count(b)", found),
            ("count(DISTINCT o)", counts.map(|count| count.min(1))),
        ] {
            let query =
                format!("{rows} RETURN VALUE {{ {body} RETURN {call} AS c }} AS m ORDER BY n.k");
            assert_eq!(column(&db, "gql", &query), expected, "`{query}`");
        }
    }
}

/// A subquery in the condition reads the rows of the statement, whatever the
/// body returns.
#[test]
fn a_subquery_in_the_where_reads_the_rows_of_the_statement() {
    let db = database();
    for test in [
        "EXISTS { MATCH (b)-->(c) WHERE c.k = o.k }",
        "EXISTS { MATCH (b)-->(o) }",
    ] {
        let query = format!(
            "MATCH (o {{k: 1}}), (n) RETURN VALUE {{ MATCH (n) OPTIONAL MATCH (n)-->(b) \
             WHERE {test} RETURN coalesce(max(b.k), 0) AS c }} AS m ORDER BY n.k"
        );
        assert_eq!(column(&db, "gql", &query), [0, 3, 0], "`{query}`");
    }
}

/// So does one in a comma-separated part that shares a node with the parts
/// before it, wherever the part starts.
#[test]
fn a_subquery_in_a_joined_part_reads_the_parts_before_it() {
    let db = database();
    for (test, found) in [
        ("EXISTS { MATCH (c)-->(a) }", vec![3]),
        ("EXISTS { MATCH (a)-->(c) }", vec![]),
        ("NOT EXISTS { MATCH (a)-->(c) }", vec![3]),
    ] {
        for part in [
            format!("(c WHERE {test})<--(b)"),
            format!("(b)-->(c WHERE {test})"),
        ] {
            let query = format!("MATCH (a {{k: 1}})-->(b), {part} RETURN c.k AS m");
            assert_eq!(column(&db, "gql", &query), found, "`{query}`");
        }
    }
    let query = "MATCH (a {k: 1})-->(b), (b)-->(c WHERE EXISTS { MATCH (a)-->(c) }) \
                 DETACH DELETE c";
    db.execute(query).unwrap();
    let left = column(&db, "gql", "MATCH (n) RETURN n.k AS k ORDER BY k");
    assert_eq!(left, [1, 2, 3], "`{query}`");
}

#[test]
fn a_delete_after_such_a_body_removes_only_what_it_names() {
    let body = "MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE b.k = 2";
    for (language, test, left) in [
        ("gql", format!("NOT EXISTS {{ {body} }}"), vec![1, 2, 3]),
        ("cypher", format!("NOT EXISTS {{ {body} }}"), vec![1, 2, 3]),
        ("gql", format!("COUNT {{ {body} }} = 0"), vec![1, 2, 3]),
        ("cypher", format!("COUNT {{ {body} }} = 0"), vec![1, 2, 3]),
        (
            "gql",
            format!("VALUE {{ {body} RETURN count(*) AS c }} = 0"),
            vec![1, 2, 3],
        ),
        (
            "gql",
            format!("VALUE {{ {body} RETURN count(b) AS c }} = 0"),
            vec![1],
        ),
    ] {
        let db = database();
        let query = format!("MATCH (n) WHERE {test} DETACH DELETE n");
        db.execute_language(&query, language, None).unwrap();
        assert_eq!(
            column(&db, "gql", "MATCH (n) RETURN n.k AS k ORDER BY k"),
            left,
            "{language} `{query}`"
        );
    }
}

/// A misspelled name in such a WHERE is an error: read as null, the EXISTS
/// would hold for every row.
#[test]
fn an_unknown_name_in_such_a_where_is_an_error() {
    for language in ["gql", "cypher"] {
        for test in ["EXISTS", "NOT EXISTS"] {
            let db = database();
            let query = format!(
                "MATCH (n) WHERE {test} {{ MATCH (n) OPTIONAL MATCH (n)-->(b) WHERE q.k = 2 }} \
                 DETACH DELETE n"
            );
            let error = db
                .execute_language(&query, language, None)
                .expect_err(&format!("{language} `{query}`"))
                .to_string();
            assert!(
                error.contains("Undefined variable 'q'"),
                "{language} `{query}`: {error}"
            );
            assert_eq!(
                column(&db, "gql", "MATCH (n) RETURN n.k AS k ORDER BY k"),
                [1, 2, 3],
                "{language} `{query}`"
            );
        }
    }
}
