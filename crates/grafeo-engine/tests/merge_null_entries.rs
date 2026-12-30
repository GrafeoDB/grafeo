//! A null in the pattern of a MERGE is an error, in GQL and Cypher.
//!
//! Tests first, from the ruling (openCypher TCK Merge1 [17] and Merge5 [29]; GQL has no MERGE):
//! each value of a property map in a MERGE pattern, of a node or an edge, must not be null when a
//! row is merged, also when the row would have matched. The statement fails with `GRAFEO-Q002`
//! (42000) and leaves nothing, the rows it merged before included. A MERGE over no rows raises
//! nothing. Before, a null matched the elements without the property, so `MERGE (q:Q {key:
//! r.key}) SET ...` with a missing key wrote to every one of them.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main merge_null_entries::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_common::utils::GqlStatus;
use grafeo_common::utils::error::{Error, ErrorCode};
use grafeo_engine::GrafeoDB;
use grafeo_engine::session::Session;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// What binds `u`, a city without a code, `nl`, and `v`, a null of the row.
const ROW: &str = "UNWIND [null] AS v MATCH (u:City {name: 'Utrecht'}), (nl:Country {name: 'NL'}) ";

/// Patterns with a value at `@`, the property it is the value of, whether both languages have the
/// form, and whether it stands without `ROW`.
const FORMS: [(&str, &str, bool, bool); 13] = [
    (
        "MERGE (n:City {name: 'Amsterdam', code: @})",
        "code",
        true,
        true,
    ),
    ("MERGE (n:City {code: @})", "code", true, true),
    (
        "MERGE (n:City {name: 'Amsterdam', code: @}) ON CREATE SET n.x = 1 ON MATCH SET n.x = 2",
        "code",
        true,
        true,
    ),
    (
        "MERGE (a:City {name: 'Amsterdam', code: @})-[:LOCATED_IN]->(c:Country {name: 'NL'})",
        "code",
        true,
        true,
    ),
    (
        "MERGE (a:City {name: 'Amsterdam'})-[:LOCATED_IN]->(c:Country {name: 'NL', code: @})",
        "code",
        true,
        true,
    ),
    (
        "MERGE (a:City {name: 'Amsterdam'})-[:LOCATED_IN {since: @}]->(c:Country {name: 'NL'})",
        "since",
        true,
        true,
    ),
    (
        "MERGE (u)-[:LOCATED_IN {since: @}]->(nl)",
        "since",
        true,
        false,
    ),
    (
        "MERGE (nl)<-[:LOCATED_IN {since: @}]-(u)",
        "since",
        true,
        false,
    ),
    (
        "MERGE (u)-[e:LOCATED_IN {since: @}]-(nl) RETURN e",
        "since",
        true,
        false,
    ),
    (
        "CALL (u, v) { MERGE (n:City {name: 'Amsterdam', code: @}) RETURN n } RETURN n.name AS name",
        "code",
        true,
        false,
    ),
    (
        "MERGE p = (a:City {name: 'Amsterdam', code: @})-[:LOCATED_IN]->(c:Country {name: 'NL'}) \
         RETURN length(p) AS hops",
        "code",
        false,
        true,
    ),
    (
        "MERGE (n:City {name: 'Amsterdam', code: @}) ON CREATE SET n = {name: 'Amsterdam', x: 1}",
        "code",
        false,
        true,
    ),
    (
        "FOREACH (i IN [1] | MERGE (n:City {name: 'Amsterdam', code: @}))",
        "code",
        false,
        true,
    ),
];

/// Values that are null, and whether they read `ROW`.
const NULLS: [(&str, bool); 5] = [
    ("null", false),
    ("$c", false),
    ("CASE WHEN 1 = 2 THEN 'x' END", false),
    ("v", true),
    ("u.code", true),
];

fn run(session: &Session, language: &str, query: &str) -> Result<Vec<Vec<Value>>, Error> {
    let params = HashMap::from([("c".to_string(), Value::Null)]);
    let result = session.execute_language(query, language, Some(params))?;
    Ok(result.rows().to_vec())
}

fn ok(session: &Session, language: &str, query: &str) -> Vec<Vec<Value>> {
    run(session, language, query).unwrap_or_else(|error| panic!("{language} {query}: {error}"))
}

/// Every node and every edge with its properties, as text.
fn elements(session: &Session) -> Vec<String> {
    let mut all = Vec::new();
    for query in [
        "MATCH (n) RETURN labels(n) AS l, properties(n) AS p",
        "MATCH (a)-[e]->(b) RETURN a.name AS a, type(e) AS t, properties(e) AS p, b.name AS b",
    ] {
        all.extend(
            ok(session, "gql", query)
                .iter()
                .map(|row| format!("{row:?}")),
        );
    }
    all.sort();
    all
}

/// Asserts that `query` fails for the null of `property`.
fn refused(session: &Session, language: &str, query: &str, property: &str) {
    let error = run(session, language, query)
        .err()
        .unwrap_or_else(|| panic!("{language} {query}: ran"));
    let text = error.to_string();
    assert_eq!(
        error.error_code(),
        ErrorCode::QuerySemantic,
        "{language} {query}: {text}"
    );
    assert_eq!(GqlStatus::from(&error).as_str(), "42000", "{query}");
    let why = format!(
        "MERGE cannot match on a null: property '{property}' of its pattern is null. Leave such \
         rows out before the MERGE (WHERE ... IS NOT NULL), or take the property out of the \
         pattern and SET it"
    );
    assert!(text.contains(&why), "{language} {query}: {text}");
}

/// Every form with every null, on a graph without the pattern and on one where a null matched:
/// the elements are there without the property. With and without an index on the property.
#[test]
fn each_null_in_each_form_is_an_error_and_writes_nothing() {
    let absent = "INSERT (:City {name: 'Utrecht'}), (:Country {name: 'NL'})";
    let there = "INSERT (:City {name: 'Utrecht'})-[:LOCATED_IN]->(nl:Country {name: 'NL'}), \
                 (:City {name: 'Amsterdam'})-[:LOCATED_IN]->(nl)";
    for (setup, indexed) in [(absent, false), (there, false), (there, true)] {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        ok(&session, "gql", setup);
        if indexed {
            ok(
                &session,
                "gql",
                "CREATE INDEX codes FOR (n:City) ON (n.code)",
            );
        }
        let before = elements(&session);
        for (form, property, both, alone) in FORMS {
            for (value, reads_row) in NULLS {
                let merge = form.replace('@', value);
                for language in LANGUAGES {
                    if language == "gql" && !both {
                        continue;
                    }
                    refused(&session, language, &format!("{ROW}{merge}"), property);
                    if alone && !reads_row {
                        refused(&session, language, &merge, property);
                    }
                }
            }
        }
        assert_eq!(elements(&session), before, "indexed: {indexed}");
    }
}

/// The rows merged before the null go too, by itself and in a transaction, which keeps what it
/// wrote before and goes on.
#[test]
fn the_rows_before_the_null_are_undone() {
    for merge in [
        "MERGE (n:A {k: i})",
        "MERGE (n:A {k: i}) ON MATCH SET n.seen = true",
        "MERGE (a:A {k: 1})-[:R]->(n:B {k: i})",
        "MERGE (a:A {k: 1})-[:R {k: i}]->(n:B)",
    ] {
        for rows in ["[3, null]", "[1, 3, null, 4]", "[null, 3]"] {
            for language in LANGUAGES {
                let db = GrafeoDB::new_in_memory();
                let mut session = db.session();
                ok(&session, "gql", "INSERT (:A {k: 1})");
                let before = elements(&session);
                let query = format!("UNWIND {rows} AS i {merge}");
                refused(&session, language, &query, "k");
                assert_eq!(elements(&session), before, "{language} {query}");

                session.begin_transaction().unwrap();
                ok(&session, "gql", "INSERT (:Kept {k: 1})");
                let written = elements(&session);
                refused(&session, language, &query, "k");
                assert_eq!(elements(&session), written, "{language} {query}");
                session.commit().unwrap();
                assert_eq!(elements(&db.session()), written, "{language} {query}");
            }
        }
    }
}

/// No row is merged, so nothing is refused.
#[test]
fn a_merge_over_no_rows_raises_nothing() {
    let db = GrafeoDB::new_in_memory();
    for language in LANGUAGES {
        for query in [
            "UNWIND [] AS i MERGE (n:A {k: null})",
            "UNWIND [] AS i MERGE (a:A)-[:R]->(n:B {k: null})",
            "MATCH (x:Missing) MERGE (n:A {k: x.k, j: null})",
            "MATCH (x:Missing) MERGE (x)-[:R {k: null}]->(n:B)",
            "UNWIND [1, null] AS i WITH i WHERE i IS NOT NULL MERGE (n:A {k: i})",
        ] {
            ok(&db.session(), language, query);
        }
    }
    assert_eq!(
        elements(&db.session()).len(),
        1,
        "the one row that is not null"
    );
}

/// A null stays legal outside the pattern, in a list, and in an INSERT or CREATE.
#[test]
fn a_null_elsewhere_stays_legal() {
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        for query in [
            "MERGE (n:A {k: 1}) ON CREATE SET n.x = null, n.y = 1",
            "MERGE (n:A {k: 1}) ON MATCH SET n.y = null",
            "MERGE (n:A {k: 1}) SET n.z = null",
            "MERGE (n:A {k: 1})-[e:R {k: 1}]->(m:B {k: 1}) ON CREATE SET e.x = null",
        ] {
            ok(&session, language, query);
        }
        assert_eq!(
            ok(&session, language, "MATCH (n:A) RETURN keys(n) AS k"),
            vec![[Value::List(vec![Value::from("k")].into())]; 2],
            "{language}"
        );
        let nodes = "MATCH (n:C) RETURN count(n) AS c";
        let insert = if language == "gql" {
            "INSERT"
        } else {
            "CREATE"
        };
        ok(&session, language, &format!("{insert} (:C {{k: null}})"));
        assert_eq!(ok(&session, language, nodes), [[Value::Int64(1)]]);
        // Equal to nothing, so it is made each time.
        for made in 2..4 {
            ok(&session, language, "MERGE (:C {k: [1, null]})");
            assert_eq!(ok(&session, language, nodes), [[Value::Int64(made)]]);
        }
    }
}

/// A value that reads another element of the pattern: an element without it is no match, and only
/// when nothing matches is the null of the new element an error.
#[test]
fn a_null_of_another_element_is_no_match() {
    let pair = |a: i64| [[Value::Int64(a), Value::Int64(a)]];
    for language in LANGUAGES {
        for merge in [
            "MERGE (a:P)-[:R]->(b:Q {k: a.k}) RETURN a.k AS a, b.k AS b",
            "MERGE (a:P)-[:R {w: a.k}]->(b:Q) RETURN a.k AS a, b.k AS b",
        ] {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();
            ok(&session, "gql", "INSERT (:P {n: 1})-[:R]->(:Q {n: 1})");
            let property = if merge.contains("w:") { "w" } else { "k" };
            let before = elements(&session);
            refused(&session, language, merge, property);
            assert_eq!(elements(&session), before, "{language} {merge}");

            ok(
                &session,
                "gql",
                "INSERT (:P {k: 1})-[:R {w: 1}]->(:Q {k: 1})",
            );
            let before = elements(&session);
            assert_eq!(ok(&session, language, merge), pair(1), "{language} {merge}");
            assert_eq!(elements(&session), before, "{language} {merge}");
        }
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        let known = "MERGE (a:P {k: 7})-[:R]->(b:Q {k: a.k}) RETURN a.k AS a, b.k AS b";
        let by_id = "MERGE (a:X)-[:R]->(b:Y {k: id(a)}) RETURN id(a) AS a, b.k AS b";
        for (merge, size) in [(known, 3), (known, 3), (by_id, 6), (by_id, 6)] {
            let rows = ok(&session, language, merge);
            assert_eq!(rows.len(), 1, "{language} {merge}");
            assert_eq!(rows[0][0], rows[0][1], "{language} {merge}");
            assert_eq!(elements(&session).len(), size, "{language} {merge}");
        }
    }
}

/// `LOAD CSV` reads an empty field as null: the load stops at it, and leaves nothing.
#[test]
fn an_empty_field_of_a_csv_file_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.csv");
    std::fs::write(&path, "id,nick\n1,Al\n2,\n").unwrap();
    let load = format!(
        "LOAD CSV WITH HEADERS FROM '{}' AS r ",
        path.display().to_string().replace('\\', "/")
    );
    for language in LANGUAGES {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        refused(
            &session,
            language,
            &format!("{load}MERGE (t:T {{id: r.id, nick: r.nick}})"),
            "nick",
        );
        assert!(elements(&session).is_empty(), "{language}");
        for _ in 0..2 {
            ok(
                &session,
                language,
                &format!(
                    "{load}WITH r WHERE r.id IS NOT NULL MERGE (t:T {{id: r.id}}) SET t.nick = r.nick"
                ),
            );
            assert_eq!(elements(&session).len(), 2, "{language}");
        }
    }
}

/// A path MERGE run again finds its path for a value of every kind, as a parameter, from the row
/// and on a node or an edge, exactly when the value equals itself.
#[test]
fn a_path_merged_again_is_found_for_every_kind_of_value() {
    let mut wrong = Vec::new();
    let mut found_again = 0;
    for (kind, value) in crate::same_value_deciders::values() {
        if value.is_null() {
            continue;
        }
        let params = HashMap::from([("v".to_string(), value.clone())]);
        let db = GrafeoDB::new_in_memory();
        // A kind a property cannot hold.
        if db
            .execute_with_params("INSERT (:V {v: $v})", params.clone())
            .is_err()
        {
            continue;
        }
        let same = db.execute_with_params("RETURN $v = $v AS same", params.clone());
        let same = same.unwrap().rows()[0][0] == Value::Bool(true);
        for language in LANGUAGES {
            for merge in [
                "MERGE (a:A {v: $v})-[:R]->(b:B)",
                "MERGE (a:A)-[:R]->(b:B {v: $v})",
                "MERGE (a:A)-[:R {v: $v}]->(b:B)",
                "UNWIND [$v] AS x MERGE (a:A {v: x})-[:R]->(b:B {v: x})",
                "UNWIND [$v] AS x MERGE (a:A)-[:R {v: x}]->(b:B)",
            ] {
                let db = GrafeoDB::new_in_memory();
                for run in 1..=2 {
                    (db.execute_language(merge, language, Some(params.clone())))
                        .unwrap_or_else(|error| panic!("{language} {merge} {value:?}: {error}"));
                    let paths = db
                        .execute("MATCH (:A)-[e:R]->(:B) RETURN count(e)")
                        .unwrap();
                    let wanted = if same { 1 } else { run };
                    if paths.rows()[0][0] != Value::Int64(wanted) {
                        wrong.push(format!(
                            "{kind} {language} {merge} {value:?}: run {run} left {:?} paths, \
                             not {wanted}",
                            paths.rows()[0][0]
                        ));
                    }
                }
                found_again += usize::from(same);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(found_again > 100, "{found_again} values were found again");
}
