//! SPARQL orders solutions before it projects them, and evaluates every
//! aggregate of a HAVING, wherever it stands (SPARQL 1.1, 18.2.4 and 18.2.5).
//! `ORDER BY ?s` of a variable the SELECT leaves out failed with an internal
//! error ("Variable 's' not found"), and an aggregate inside a function call
//! of a HAVING (`CONTAINS(GROUP_CONCAT(...), ...)`, `ABS(SUM(?x))`) evaluated
//! to nothing, so every group was dropped; one the SELECT did not compute was
//! not computed, and one of another argument read the projected one.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main sparql_order_by_and_having::
//! ```

#![cfg(all(feature = "sparql", feature = "triple-store"))]

use grafeo_engine::GrafeoDB;

/// Alix (30, Person), Gus (25, Person) and Prague (City, 1300).
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute_sparql(
        r#"INSERT DATA {
            <http://ex.org/a> a <http://ex.org/Person> ; <http://ex.org/name> "Alix" ; <http://ex.org/v> 30 .
            <http://ex.org/b> a <http://ex.org/Person> ; <http://ex.org/name> "Gus" ; <http://ex.org/v> 25 .
            <http://ex.org/c> a <http://ex.org/City> ; <http://ex.org/name> "Prague" ; <http://ex.org/v> 1300 .
        }"#,
    )
    .unwrap();
    db
}

/// The rows of `query`, each value as text (a literal without its quotes),
/// and its columns.
fn run(db: &GrafeoDB, query: &str) -> (Vec<String>, Vec<Vec<String>>) {
    let result = db
        .execute_sparql(query)
        .unwrap_or_else(|e| panic!("`{query}`: {e}"));
    let rows = result
        .rows()
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| match value {
                    // A term as its lexical form: an IRI's text, a literal's.
                    grafeo_common::types::Value::RdfTerm(term) => match term.as_ref() {
                        grafeo_common::types::rdf::Term::Iri(iri) => iri.as_str().to_string(),
                        grafeo_common::types::rdf::Term::Literal(literal) => {
                            literal.value().to_string()
                        }
                        other => other.to_string(),
                    },
                    other => other.to_string().trim_matches('"').to_string(),
                })
                .collect()
        })
        .collect();
    (result.columns.clone(), rows)
}

fn texts(values: &[&str]) -> Vec<Vec<String>> {
    values
        .iter()
        .map(|value| vec![(*value).to_string()])
        .collect()
}

/// `ORDER BY ?s` orders by the subject, which the SELECT leaves out: the
/// names come in subject order, and only `name` is a column.
#[test]
fn order_by_a_variable_the_select_leaves_out() {
    let db = people();
    let (columns, rows) = run(
        &db,
        "SELECT ?name WHERE { ?s <http://ex.org/name> ?name } ORDER BY DESC(?s)",
    );
    assert_eq!(columns, ["name"]);
    assert_eq!(rows, texts(&["Prague", "Gus", "Alix"]));
    let (_, ascending) = run(
        &db,
        "SELECT ?name WHERE { ?s <http://ex.org/name> ?name } ORDER BY ?s",
    );
    assert_eq!(ascending, texts(&["Alix", "Gus", "Prague"]));
}

/// With DISTINCT, an alias and a LIMIT after it.
#[test]
fn order_by_an_unselected_variable_with_distinct_alias_and_limit() {
    let db = people();
    let (columns, rows) = run(
        &db,
        "SELECT DISTINCT (STRLEN(?name) AS ?len) WHERE { ?s <http://ex.org/name> ?name } \
         ORDER BY ?s LIMIT 2",
    );
    assert_eq!(columns, ["len"]);
    assert_eq!(rows, texts(&["4", "3"]));
}

/// An aggregate inside a function call of a HAVING is the group's aggregate.
#[test]
fn an_aggregate_inside_a_function_of_having() {
    let db = people();
    let (_, rows) = run(
        &db,
        r#"SELECT ?type (GROUP_CONCAT(?name; SEPARATOR=",") AS ?names)
           WHERE { ?s a ?type . ?s <http://ex.org/name> ?name }
           GROUP BY ?type
           HAVING (CONTAINS(GROUP_CONCAT(?name; SEPARATOR=","), "Gus"))"#,
    );
    assert_eq!(rows.len(), 1, "the Person group: {rows:?}");
    assert!(rows[0][0].contains("Person"), "{rows:?}");
    let (_, rows) = run(
        &db,
        "SELECT ?type (SUM(?v) AS ?total) WHERE { ?s a ?type . ?s <http://ex.org/v> ?v } \
         GROUP BY ?type HAVING (ABS(SUM(?v)) > 100)",
    );
    assert_eq!(rows.len(), 1, "the City group: {rows:?}");
    assert!(rows[0][0].contains("City"), "{rows:?}");
}

/// An aggregate the SELECT does not compute is computed for the HAVING, and
/// is not a column.
#[test]
fn an_aggregate_only_the_having_reads() {
    let db = people();
    let (columns, rows) = run(
        &db,
        "SELECT ?type WHERE { ?s a ?type } GROUP BY ?type HAVING (COUNT(?s) > 1)",
    );
    assert_eq!(columns, ["type"]);
    assert_eq!(rows.len(), 1, "the Person group: {rows:?}");
    assert!(rows[0][0].contains("Person"), "{rows:?}");
}

/// The HAVING's `SUM(?n)` is its own, not the projected `SUM(?v)`: names
/// have no number to sum, so no group passes.
#[test]
fn an_aggregate_of_another_argument_is_its_own() {
    let db = people();
    let (_, rows) = run(
        &db,
        "SELECT ?type (SUM(?v) AS ?total) \
         WHERE { ?s a ?type . ?s <http://ex.org/v> ?v . ?s <http://ex.org/name> ?n } \
         GROUP BY ?type HAVING (SUM(?v) > 0 && COUNT(DISTINCT ?n) > 1)",
    );
    assert_eq!(rows.len(), 1, "the Person group has two names: {rows:?}");
    assert!(rows[0][0].contains("Person"), "{rows:?}");
}

/// A HAVING without a GROUP BY or an aggregate in the SELECT groups the
/// solutions into one group (SPARQL 1.1, 18.2.4.1), an empty sequence too,
/// and keeps that group only when the HAVING holds. It was ignored, so each
/// solution was a row.
#[test]
fn a_having_alone_makes_one_group() {
    let db = people();
    for (having, rows) in [
        ("COUNT(*) > 2", texts(&["1"])),
        ("COUNT(*) > 3", Vec::new()),
        ("MAX(?v) = 1300", texts(&["1"])),
        ("SUM(?v) > 2000", Vec::new()),
    ] {
        let (columns, found) = run(
            &db,
            &format!("SELECT (1 AS ?one) WHERE {{ ?s <http://ex.org/v> ?v }} HAVING ({having})"),
        );
        assert_eq!(columns, ["one"], "{having}");
        assert_eq!(found, rows, "{having}");
    }
    let (_, found) = run(
        &db,
        "SELECT (1 AS ?one) WHERE { ?s <http://ex.org/none> ?v } HAVING (COUNT(*) = 0)",
    );
    assert_eq!(found, texts(&["1"]), "no solutions are one group of none");
}

/// SPARQL 1.1 18.2.4.1 makes this query invalid (it projects an ungrouped
/// variable); it answers with the ungrouped variable unbound: one row with
/// `?s` null, and none when the HAVING fails.
#[test]
fn a_having_alone_with_a_plain_variable_gives_one_unbound_row() {
    let db = people();
    for (having, rows) in [
        (
            "COUNT(*) > 2",
            vec![vec![grafeo_common::types::Value::Null]],
        ),
        ("COUNT(*) > 3", Vec::new()),
    ] {
        let query = format!("SELECT ?s WHERE {{ ?s <http://ex.org/v> ?v }} HAVING ({having})");
        let result = db
            .execute_sparql(&query)
            .unwrap_or_else(|e| panic!("`{query}`: {e}"));
        assert_eq!(result.columns, ["s"], "{having}");
        assert_eq!(result.rows(), rows.as_slice(), "{having}");
    }
}

/// SPARQL 1.1 18.2.4.1 makes this query invalid (it projects an ungrouped
/// variable); it answers with the ungrouped column dropped: one row with the
/// count, and none when a HAVING fails.
#[test]
fn an_aggregate_with_a_plain_variable_drops_its_column() {
    let db = people();
    for (having, rows) in [("", texts(&["3"])), (" HAVING (COUNT(*) > 3)", Vec::new())] {
        let (columns, found) = run(
            &db,
            &format!("SELECT ?s (COUNT(*) AS ?c) WHERE {{ ?s <http://ex.org/v> ?v }}{having}"),
        );
        assert_eq!(columns, ["c"], "{having}");
        assert_eq!(found, rows, "{having}");
    }
}
