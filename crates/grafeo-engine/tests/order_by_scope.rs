//! What an ORDER BY reads after a WITH or an aggregating RETURN, in GQL as
//! in Cypher (openCypher 9, ORDER BY). After a WITH that neither aggregates
//! nor is DISTINCT it reads the WITH's input as well (`WITH a.name AS name
//! ORDER BY a.age`; GQL failed with "Undefined variable"). After an
//! aggregating RETURN or WITH a key that repeats a returned expression reads
//! its column (GQL refused `ORDER BY max(a.age)` and failed on `ORDER BY
//! a.name` with an internal error), and a key that reads a variable the
//! clause drops is "Undefined variable" (an internal error in GQL). With
//! DISTINCT, ORDER BY reads only what the clause returns (it returned
//! duplicates). A name that is a returned column's alias reads that column,
//! also where another item reads a variable of the same name.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main order_by_scope::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, QueryErrorKind};
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Alix 30, Gus 25, Mia 41 and a second Gus, 19.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Alix', age: 30}), (:P {name: 'Gus', age: 25}), \
         (:P {name: 'Mia', age: 41}), (:P {name: 'Gus', age: 19})",
    )
    .unwrap();
    db
}

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|e| panic!("{language} `{query}`: {e}"))
        .rows()
        .to_vec()
}

fn names(values: &[&str]) -> Vec<Vec<Value>> {
    values.iter().map(|name| vec![Value::from(*name)]).collect()
}

/// Asserts an invalid reference (GQLSTATUS 42002) whose message holds
/// `says`: the variable the ORDER BY reads is out of its scope.
fn refused(db: &GrafeoDB, language: &str, query: &str, says: &str) {
    refused_as(db, language, query, says, QueryErrorKind::InvalidReference);
}

/// Asserts a query error of `kind` whose message holds `says`.
fn refused_as(db: &GrafeoDB, language: &str, query: &str, says: &str, kind: QueryErrorKind) {
    match db.execute_language(query, language, None) {
        Err(Error::Query(error)) => {
            assert_eq!(error.kind, kind, "{language} `{query}`");
            assert!(
                error.message.contains(says),
                "{language} `{query}`: {}",
                error.message
            );
        }
        other => panic!("{language} `{query}`: expected a semantic error, got {other:?}"),
    }
}

/// An alias that a variable of the input has too is the column in ORDER BY,
/// whichever item reads the variable: after DISTINCT and after an aggregate
/// it sorted by that other item, and a LIMIT kept the wrong row.
#[test]
fn an_order_by_reads_the_column_of_an_alias_a_variable_has_too() {
    let db = GrafeoDB::new_in_memory();
    let row = |m: i64| vec![Value::Int64(-m), Value::Int64(m)];
    let ascending = vec![row(3), row(2), row(1)];
    let descending = vec![row(1), row(2), row(3)];
    for projection in [
        "-m AS m, m AS o",
        "DISTINCT -m AS m, m AS o",
        "DISTINCT m AS o, -m AS m",
        "-m AS m, m AS o, count(*) AS c",
        "m AS o, count(*) AS c, -m AS m",
        "DISTINCT -m AS m, m AS o, count(*) AS c",
    ] {
        for (key, expected) in [
            ("m", &ascending),
            ("m DESC", &descending),
            ("m + 0", &ascending),
            ("o", &descending),
        ] {
            for language in LANGUAGES {
                for limit in ["", " LIMIT 1"] {
                    let expected = &expected[..if limit.is_empty() { 3 } else { 1 }];
                    let input = "UNWIND [2, 1, 3] AS m";
                    let with =
                        format!("{input} WITH {projection} ORDER BY {key}{limit} RETURN m, o");
                    assert_eq!(rows(&db, language, &with), expected, "{language} `{with}`");
                    let query = format!("{input} RETURN {projection} ORDER BY {key}{limit}");
                    let result = db.execute_language(&query, language, None).unwrap();
                    let column = |name: &str| {
                        result
                            .columns
                            .iter()
                            .position(|column| column == name)
                            .unwrap()
                    };
                    let (m, o) = (column("m"), column("o"));
                    let returned: Vec<Vec<Value>> = result
                        .rows()
                        .iter()
                        .map(|row| vec![row[m].clone(), row[o].clone()])
                        .collect();
                    assert_eq!(returned, expected, "{language} `{query}`");
                }
            }
        }
    }
}

/// A `LET` right after such a `WITH` changes nothing in that.
#[test]
fn an_order_by_after_a_let_reads_the_column_of_an_alias() {
    let db = GrafeoDB::new_in_memory();
    for projection in [
        "-m AS m, m AS o, count(*) AS c",
        "m AS o, count(*) AS c, -m AS m",
        "DISTINCT -m AS m, m AS o",
        "DISTINCT m AS o, -m AS m",
    ] {
        for (binding, o) in [("y = 1", 3), ("o = 0 - o", -3)] {
            let query = format!(
                "UNWIND [2, 1, 3] AS m WITH {projection} LET {binding} ORDER BY m LIMIT 1 RETURN m, o"
            );
            let expected = [[Value::Int64(-3), Value::Int64(o)]];
            assert_eq!(rows(&db, "gql", &query), expected, "`{query}`");
        }
    }
}

/// A WITH that neither aggregates nor is DISTINCT lets its ORDER BY read its
/// input, also with a WHERE and a LIMIT after it; the variable is gone
/// again after the sort.
#[test]
fn an_order_by_after_a_plain_with_reads_its_input() {
    let db = people();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name ORDER BY a.age RETURN name"
            ),
            names(&["Gus", "Gus", "Alix", "Mia"]),
            "{language}"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name ORDER BY a.age DESC LIMIT 2 RETURN name"
            ),
            names(&["Mia", "Alix"]),
            "{language}: with a LIMIT"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name WHERE name <> 'Mia' ORDER BY a.age RETURN name"
            ),
            names(&["Gus", "Gus", "Alix"]),
            "{language}: with a WHERE"
        );
        refused(
            &db,
            language,
            "MATCH (a:P) WITH a.name AS name ORDER BY a.age RETURN a.age AS age",
            "'a'",
        );
    }
}

/// After an aggregating RETURN a key that repeats a returned expression, a
/// grouping key or an aggregate, also inside a larger key, reads its column.
#[test]
fn an_order_by_after_an_aggregating_return_reads_its_columns() {
    let db = people();
    for language in LANGUAGES {
        let by_max = [
            [Value::from("Gus"), Value::Int64(25)],
            [Value::from("Alix"), Value::Int64(30)],
            [Value::from("Mia"), Value::Int64(41)],
        ];
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN a.name, max(a.age) ORDER BY max(a.age)"
            ),
            by_max,
            "{language}: unaliased"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN a.name AS name, max(a.age) AS m ORDER BY -max(a.age) DESC"
            ),
            by_max,
            "{language}: inside a key"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN a.name AS name, count(*) AS c ORDER BY a.name DESC"
            ),
            [
                [Value::from("Mia"), Value::Int64(1)],
                [Value::from("Gus"), Value::Int64(2)],
                [Value::from("Alix"), Value::Int64(1)],
            ],
            "{language}: a grouping key"
        );
        refused(
            &db,
            language,
            "MATCH (a:P) RETURN count(*) AS c ORDER BY a.age",
            "Undefined variable 'a': after an aggregating RETURN",
        );
        // A rule of the RETURN, not an unknown name (GQLSTATUS 42000).
        refused_as(
            &db,
            language,
            "MATCH (a:P) RETURN a.name AS name, count(*) AS c ORDER BY min(a.age)",
            "is not an aggregate the RETURN returns",
            QueryErrorKind::Semantic,
        );
    }
}

/// The ORDER BY of an aggregating WITH reads its columns, and of a DISTINCT
/// one too.
#[test]
fn an_order_by_after_an_aggregating_or_distinct_with_reads_its_columns() {
    let db = people();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) WITH a.name AS name, max(a.age) AS m ORDER BY max(a.age) DESC \
                 RETURN name"
            ),
            names(&["Mia", "Alix", "Gus"]),
            "{language}"
        );
        refused(
            &db,
            language,
            "MATCH (a:P) WITH a.name AS name, count(*) AS c ORDER BY a.age RETURN name",
            "Undefined variable 'a': after an aggregating WITH",
        );
        refused(
            &db,
            language,
            "MATCH (a:P) WITH DISTINCT a.name AS name ORDER BY a.age RETURN name",
            "ORDER BY reads 'a', which the WITH DISTINCT does not return",
        );
    }
}

/// With DISTINCT, ORDER BY reads only what the RETURN returns: the two
/// Guses are one row, with two ages, so sorting by the age is refused (it
/// returned both, openCypher TCK ReturnOrderBy2 [13]). A key that repeats a
/// returned expression reads its column.
#[test]
fn an_order_by_after_return_distinct_reads_its_columns() {
    let db = people();
    for language in LANGUAGES {
        refused(
            &db,
            language,
            "MATCH (a:P) RETURN DISTINCT a.name AS name ORDER BY a.age",
            "ORDER BY reads 'a', which the RETURN DISTINCT does not return",
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN DISTINCT a.name AS name ORDER BY a.name DESC"
            ),
            names(&["Mia", "Gus", "Alix"]),
            "{language}: a returned expression"
        );
        assert_eq!(
            rows(
                &db,
                language,
                "MATCH (a:P) RETURN DISTINCT a.name AS name ORDER BY name"
            ),
            names(&["Alix", "Gus", "Mia"]),
            "{language}: an alias"
        );
    }
}

/// In a CALL body too: an aggregating RETURN, and a WITH whose import a key
/// reads.
#[test]
fn an_order_by_in_a_call_body() {
    let db = people();
    for language in LANGUAGES {
        assert_eq!(
            rows(
                &db,
                language,
                "CALL { MATCH (a:P) RETURN a.name AS name, max(a.age) AS m ORDER BY max(a.age) \
                 LIMIT 1 } RETURN name"
            ),
            names(&["Gus"]),
            "{language}"
        );
    }
    assert_eq!(
        rows(
            &db,
            "gql",
            "MATCH (a:P) CALL (a) { WITH a.name AS name ORDER BY a.age RETURN name } \
             RETURN name ORDER BY name"
        ),
        names(&["Alix", "Gus", "Gus", "Mia"]),
        "an import the WITH passes on"
    );
}
