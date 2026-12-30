//! An EXISTS whose pattern ends at a node of the row while its WHERE reads
//! another name of the row (`EXISTS { MATCH (t)-[:R]->(i) WHERE t.k = p.k }`)
//! asks for this row's `i`. In GQL it matched any node there, so a DELETE
//! after it deleted every row's node. The same went wrong in GQL and Cypher
//! where the second pattern of a COUNT, VALUE or EXISTS reaches the row's node
//! (`COUNT { MATCH (u)-[:R]->(t), (t)-[:R]->(i) }`). The rows are held against
//! those of the same pattern as a second MATCH, which has no subquery.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main exists_reads_two_outer_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    let mut rows = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .to_vec();
    rows.sort_by_key(|row| format!("{row:?}"));
    rows
}

/// Four nodes in a ring of `R` edges with two chords and a loop, every second
/// one a `P`, the others a `Q`.
fn ring() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:N:P {k: 1}), (b:N:Q {k: 2}), (c:N:P {k: 3}), (d:N:Q {k: 4}), \
         (a)-[:R {w: 1}]->(b), (b)-[:R {w: 2}]->(c), (c)-[:R {w: 3}]->(a), \
         (a)-[:R {w: 4}]->(d), (d)-[:R {w: 5}]->(d), (c)-[:R {w: 6}]->(b)",
    )
    .unwrap();
    db
}

#[test]
fn an_exists_keeps_the_rows_its_pattern_matches_as_a_second_match() {
    let db = ring();
    let patterns = [
        "(t)-[:R]->(i)",
        "(t)<-[:R]-(i)",
        "(i)-[:R]->(t)",
        "(t)-[:R]->()-[:R]->(i)",
        "(i)-[:R]->()-[:R]->(t)",
        "(p)-[:R]->(t)-[:R]->(i)",
        "(t)-[:R]->(i)-[:R]->(p)",
        "(t)-[:R]->(i), (t)-[:R]->(u)",
        "(t)-[:R]->(i), (i)-[:R]->(u)",
        "(u)-[:R]->(t), (t)-[:R]->(i)",
        "(u)-[:R]->(t), (t)-[:R]->(i), (i)-[:R]->(v)",
        "(u)-[:R]->(t), (p)-[:R]->(t), (t)-[:R]->(i)",
        // The first pattern starts at one node of the row, the second ends at another
        "(p)-[:R]->(t), (u)-[:R]->(i)-[:R]->(t)",
        "(i)-[:R]->(t)-[:R]->(i)",
        "(t), (i)",
        "(t:P), (i:Q)",
        "(t)-[:R]->(i:Q)",
        "(t:Q)-[:R]->(i:P)",
        // An edge of the row, where the outer MATCH has one
        "(t)-[e]->(u)",
        "(t)-[e]->(j)",
        "(t)-[:R]->(i)-[e]->(u)",
        "(u)-[:R]->(t), (t)-[e]->(v)",
    ];
    let conditions = [
        "t.k = p.k",
        "t.k > p.k AND i.k < 4",
        "p.k = 1",
        "i.k > p.k",
        "t.k <> i.k",
        "t.k = 1",
        "t.k IN [p.k, 4]",
        "CASE WHEN p.k = 1 THEN t.k = 3 ELSE t.k = 4 END",
        "EXISTS { MATCH (t)-[:R]->(p) }",
    ];
    for language in LANGUAGES {
        for (outer, returned) in [
            ("MATCH (i:N), (p:P)", "i.k AS i, p.k AS p"),
            ("MATCH (i:N), (p:P), (q:Q)", "i.k AS i, p.k AS p, q.k AS q"),
            (
                "MATCH (i:N)-[e:R]->(j), (p:P)",
                "i.k AS i, p.k AS p, e.w AS e",
            ),
        ] {
            let every = rows(&db, language, &format!("{outer} RETURN {returned}"));
            for pattern in patterns {
                if pattern.contains("[e]") && !outer.contains("[e:R]") {
                    continue;
                }
                for condition in conditions {
                    let body = format!("MATCH {pattern} WHERE {condition}");
                    let matched = rows(&db, language, &format!("{outer} {body} RETURN {returned}"));
                    let four = Value::Int64(4);
                    let three = Value::Int64(3);
                    type Keeps<'a> = &'a dyn Fn(&Vec<Value>) -> bool;
                    let tests: [(String, Keeps<'_>); 6] = [
                        (format!("EXISTS {{ {body} }}"), &|row| matched.contains(row)),
                        (format!("NOT EXISTS {{ {body} }}"), &|row| {
                            !matched.contains(row)
                        }),
                        (format!("i.k = 4 OR EXISTS {{ {body} }}"), &|row| {
                            row[0] == four || matched.contains(row)
                        }),
                        (format!("p.k = 3 AND EXISTS {{ {body} }}"), &|row| {
                            row[1] == three && matched.contains(row)
                        }),
                        (format!("COUNT {{ {body} }} > 0"), &|row| {
                            matched.contains(row)
                        }),
                        (format!("COUNT {{ {body} }} = 0"), &|row| {
                            !matched.contains(row)
                        }),
                    ];
                    for (test, keeps) in tests {
                        let expected: Vec<_> =
                            every.iter().filter(|row| keeps(row)).cloned().collect();
                        let query = format!("{outer} WHERE {test} RETURN {returned}");
                        assert_eq!(
                            rows(&db, language, &query),
                            expected,
                            "{language} `{query}`"
                        );
                    }
                }
            }
        }
    }
}

/// The writes that went wrong: which items a tag of the person's points to.
#[test]
fn a_write_after_such_an_exists_changes_the_matched_nodes_only() {
    let tagged = "EXISTS { MATCH (t:Tag)-[:ON]->(i) WHERE t.k = p.k }";
    let beside = "EXISTS { MATCH (p)-[:HAS]->(t), (u:Person)-[:LIKES]->(i)<-[:ON]-(t) }";
    let owned = "COUNT { MATCH (u:Person)-[:HAS]->(t:Tag), (t)-[:ON]->(i) } > 0";
    for language in LANGUAGES {
        for (test, write, left) in [
            (tagged.to_string(), "DETACH DELETE i", vec![2, 3]),
            (format!("NOT {tagged}"), "DETACH DELETE i", vec![1]),
            (tagged.to_string(), "SET i.k = i.k + 10", vec![11, 2, 3]),
            (format!("NOT {tagged}"), "REMOVE i:Item", vec![1]),
            (beside.to_string(), "DETACH DELETE i", vec![2, 3]),
            (owned.to_string(), "DETACH DELETE i", vec![2, 3]),
            (owned.to_string(), "SET i.k = i.k + 10", vec![11, 2, 3]),
        ] {
            let db = GrafeoDB::new_in_memory();
            db.execute(
                "INSERT (p:Person {k: 1})-[:HAS]->(:Tag {k: 1})-[:ON]->(i:Item {k: 1}), (p)-[:LIKES]->(i), \
                 (:Tag {k: 5})-[:ON]->(:Item {k: 2}), (:Item {k: 3})",
            )
            .unwrap();
            let statement = format!("MATCH (p:Person), (i:Item) WHERE {test} {write}");
            db.execute_language(&statement, language, None)
                .unwrap_or_else(|error| panic!("{language} `{statement}`: {error}"));
            assert_eq!(
                rows(&db, language, "MATCH (i:Item) RETURN i.k"),
                left.into_iter()
                    .map(|k| vec![Value::Int64(k)])
                    .collect::<Vec<_>>(),
                "{language} `{statement}`"
            );
        }
    }
}

/// How many matches a COUNT gives each row, and which a VALUE or CALL collects.
#[test]
fn a_count_of_two_patterns_counts_the_matches_of_its_row() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (t:Tag {k: 1})-[:ON]->(:Item {k: 1}), (:Tag {k: 5})-[:ON]->(:Item {k: 2}), \
         (:Item {k: 3}), (:User)-[:HAS]->(t), (:User)-[:HAS]->(t)",
    )
    .unwrap();
    let body = "MATCH (u:User)-[:HAS]->(t:Tag), (t)-[:ON]->(i)";
    let counts = [[1, 2], [2, 0], [3, 0]].map(|row| row.map(Value::Int64).to_vec());
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                &format!("MATCH (i:Item) RETURN i.k, EXISTS {{ {body} }} AS e")
            ),
            [(1, true), (2, false), (3, false)].map(|(k, e)| vec![Value::Int64(k), Value::Bool(e)]),
            "{language}"
        );
    }
    for (language, query) in [
        ("gql", format!("RETURN i.k, COUNT {{ {body} }} AS c")),
        ("cypher", format!("RETURN i.k, COUNT {{ {body} }} AS c")),
        (
            "gql",
            format!("RETURN i.k, VALUE {{ {body} RETURN count(*) AS n }} AS c"),
        ),
        (
            "gql",
            format!("CALL (i) {{ {body} RETURN count(*) AS c }} RETURN i.k, c"),
        ),
        (
            "cypher",
            format!("CALL (i) {{ {body} RETURN count(*) AS c }} RETURN i.k, c"),
        ),
    ] {
        let query = format!("MATCH (i:Item) {query}");
        assert_eq!(rows(&db, language, &query), counts, "{language} `{query}`");
    }
}
