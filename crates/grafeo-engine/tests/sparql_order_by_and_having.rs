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

/// The error of `query`, which must fail.
fn refused(db: &GrafeoDB, query: &str) -> String {
    match db.execute_sparql(query) {
        Ok(result) => panic!("`{query}` ran: {:?}", result.rows()),
        Err(error) => error.to_string(),
    }
}

/// Asserts that `query` is refused for projecting `variable` ungrouped, and
/// that the error names the variable and both fixes.
fn refused_for(db: &GrafeoDB, query: &str, variable: &str) {
    let error = refused(db, query);
    for part in [variable, "GROUP BY", "SAMPLE"] {
        assert!(error.contains(part), "`{query}`: {error}");
    }
}

/// A query that groups (a GROUP BY, an aggregate, or a HAVING alone) may
/// project only its group keys, aggregates and expressions over them
/// (SPARQL 1.1, 11.4 and 18.2.4.1). A HAVING alone with a plain variable
/// is refused; it answered one row with the variable unbound.
#[test]
fn a_having_alone_with_a_plain_variable_is_refused() {
    let db = people();
    for having in ["COUNT(*) > 2", "COUNT(*) > 3"] {
        refused_for(
            &db,
            &format!("SELECT ?s WHERE {{ ?s <http://ex.org/v> ?v }} HAVING ({having})"),
            "?s",
        );
    }
}

/// An aggregate beside a plain variable, without a GROUP BY, is refused; it
/// answered with the variable's column dropped.
#[test]
fn an_aggregate_with_a_plain_variable_is_refused() {
    let db = people();
    for having in ["", " HAVING (COUNT(*) > 3)"] {
        refused_for(
            &db,
            &format!("SELECT ?s (COUNT(*) AS ?c) WHERE {{ ?s <http://ex.org/v> ?v }}{having}"),
            "?s",
        );
    }
}

/// A variable that is not a group key is refused beside one that is.
#[test]
fn a_variable_beside_the_group_key_is_refused() {
    let db = people();
    refused_for(
        &db,
        "SELECT ?type ?s WHERE { ?s a ?type } GROUP BY ?type",
        "?s",
    );
    refused_for(
        &db,
        "SELECT ?type (COUNT(?s) AS ?n) ?name \
         WHERE { ?s a ?type ; <http://ex.org/name> ?name } GROUP BY ?type",
        "?name",
    );
}

/// An expression over a variable that is not a group key is refused, and
/// names that variable.
#[test]
fn an_expression_over_an_ungrouped_variable_is_refused() {
    let db = people();
    refused_for(
        &db,
        "SELECT ?type (STR(?s) AS ?text) WHERE { ?s a ?type } GROUP BY ?type",
        "?s",
    );
}

/// `BOUND(?s)` reads `?s`: refused when `?s` is not grouped, run when it is.
#[test]
fn bound_of_an_ungrouped_variable_is_refused() {
    let db = people();
    refused_for(
        &db,
        "SELECT ?type (BOUND(?s) AS ?b) WHERE { ?s a ?type } GROUP BY ?type",
        "?s",
    );
    let (columns, rows) = run(
        &db,
        "SELECT ?type (BOUND(?type) AS ?b) WHERE { ?s a ?type } GROUP BY ?type",
    );
    assert_eq!(columns, ["type", "b"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows.iter().all(|row| row[1] == "true"), "{rows:?}");
}

/// An operator reads both its sides: an ungrouped variable on either side is
/// refused; over group keys and aggregates it runs.
#[test]
fn an_operator_over_an_ungrouped_variable_is_refused_on_either_side() {
    let db = people();
    for expression in ["?v + 1", "1 + ?v", "?type = ?s", "?s = ?type"] {
        let variable = if expression.contains("?v") {
            "?v"
        } else {
            "?s"
        };
        refused_for(
            &db,
            &format!(
                "SELECT ?type ({expression} AS ?x) WHERE {{ ?s a ?type ; <http://ex.org/v> ?v }} \
                 GROUP BY ?type"
            ),
            variable,
        );
    }
    let (columns, rows) = run(
        &db,
        "SELECT ?type (?type = <http://ex.org/Person> AS ?person) \
         WHERE { ?s a ?type } GROUP BY ?type ORDER BY ?person",
    );
    assert_eq!(columns, ["type", "person"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!([&rows[0][1], &rows[1][1]], ["false", "true"], "{rows:?}");
}

/// `IF` reads its condition and both branches: an ungrouped variable in any
/// of the three is refused; over a group key it runs.
#[test]
fn if_over_an_ungrouped_variable_is_refused_in_each_position() {
    let db = people();
    for expression in ["IF(?v > 100, 1, 0)", "IF(true, ?v, 0)", "IF(false, 0, ?v)"] {
        refused_for(
            &db,
            &format!(
                "SELECT ?type ({expression} AS ?f) WHERE {{ ?s a ?type ; <http://ex.org/v> ?v }} \
                 GROUP BY ?type"
            ),
            "?v",
        );
    }
    let (columns, rows) = run(
        &db,
        "SELECT ?type (IF(?type = <http://ex.org/City>, \"city\", \"other\") AS ?kind) \
         WHERE { ?s a ?type } GROUP BY ?type ORDER BY ?kind",
    );
    assert_eq!(columns, ["type", "kind"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!([&rows[0][1], &rows[1][1]], ["city", "other"], "{rows:?}");
}

/// `IN` and `NOT IN` read the tested expression and the list: an ungrouped
/// variable in either is refused; over a group key they run.
#[test]
fn in_over_an_ungrouped_variable_is_refused_on_either_side() {
    let db = people();
    for expression in [
        "?v IN (25, 30)",
        "?v NOT IN (25)",
        "30 IN (?v)",
        "30 NOT IN (?v)",
    ] {
        refused_for(
            &db,
            &format!(
                "SELECT ?type ({expression} AS ?hit) WHERE {{ ?s a ?type ; <http://ex.org/v> ?v }} \
                 GROUP BY ?type"
            ),
            "?v",
        );
    }
    let (columns, rows) = run(
        &db,
        "SELECT ?type (?type IN (<http://ex.org/Person>) AS ?person) \
         (?type NOT IN (<http://ex.org/Person>) AS ?other) \
         WHERE { ?s a ?type } GROUP BY ?type ORDER BY ?person",
    );
    assert_eq!(columns, ["type", "person", "other"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[0][1..], ["false", "true"], "{rows:?}");
    assert_eq!(rows[1][1..], ["true", "false"], "{rows:?}");
}

/// `EXISTS` reads its pattern by substitution, not as a projected value, so
/// an ungrouped variable inside it is not refused.
#[test]
fn exists_over_an_ungrouped_variable_still_runs() {
    let db = people();
    let (columns, rows) = run(
        &db,
        "SELECT ?type (EXISTS { ?s <http://ex.org/name> ?n } AS ?named) \
         (NOT EXISTS { ?s <http://ex.org/name> ?n } AS ?unnamed) \
         WHERE { ?s a ?type } GROUP BY ?type",
    );
    assert_eq!(columns, ["type", "named", "unnamed"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    // `?s` is not bound in a group, so the pattern matches any named subject.
    for row in &rows {
        assert_eq!(row[1..], ["true", "false"], "{rows:?}");
    }
}

/// A blank node of the pattern is no variable of the query: a grouped
/// `SELECT *` names the user's ungrouped variable, never the blank node, and
/// with every user variable grouped it is refused as `SELECT *` alone.
#[test]
fn select_star_in_a_grouped_query_ignores_blank_nodes() {
    let db = people();
    for query in [
        "SELECT * WHERE { _:b a ?type . ?s a ?type } GROUP BY ?type",
        "SELECT * WHERE { [] a ?type . ?s a ?type } GROUP BY ?type",
    ] {
        let error = refused(&db, query);
        assert!(!error.contains("_:"), "`{query}`: {error}");
        assert!(
            error.contains("SELECT * projects ?s,"),
            "`{query}`: {error}"
        );
    }
    for query in [
        "SELECT * WHERE { _:b a ?type } GROUP BY ?type",
        "SELECT * WHERE { [] a ?type } GROUP BY ?type",
    ] {
        let error = refused(&db, query);
        assert!(!error.contains("_:"), "`{query}`: {error}");
        assert!(
            error.contains("SELECT * is not allowed in a query with GROUP BY"),
            "`{query}`: {error}"
        );
    }
}

/// `SELECT *` in a query that groups is refused, and the error names a
/// variable it would project ungrouped.
#[test]
fn select_star_in_a_grouped_query_is_refused() {
    let db = people();
    refused_for(&db, "SELECT * WHERE { ?s a ?type } GROUP BY ?type", "?s");
    let error = refused(
        &db,
        "SELECT * WHERE { ?s <http://ex.org/v> ?v } HAVING (COUNT(*) > 1)",
    );
    assert!(error.contains("SELECT *"), "{error}");
}

/// A subquery that projects an ungrouped variable fails the whole query.
#[test]
fn an_ungrouped_variable_in_a_subquery_is_refused() {
    let db = people();
    refused_for(
        &db,
        "SELECT ?s WHERE { { SELECT ?s (COUNT(*) AS ?c) WHERE { ?s ?p ?o } } }",
        "?s",
    );
}

/// What a query that groups may project still runs: group keys, a `GROUP BY`
/// alias, expressions over them, aggregates, `SAMPLE`, constants, and an
/// alias an earlier expression of the SELECT defines.
#[test]
fn group_keys_aggregates_and_expressions_over_them_still_run() {
    let db = people();
    let (columns, rows) = run(
        &db,
        "SELECT ?type (COUNT(?s) AS ?n) WHERE { ?s a ?type } GROUP BY ?type ORDER BY ?n",
    );
    assert_eq!(columns, ["type", "n"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    let (columns, rows) = run(
        &db,
        "SELECT ?t (STR(?type) AS ?text) (SAMPLE(?s) AS ?any) (1 AS ?one) \
         WHERE { ?s a ?type } GROUP BY ?type (STR(?type) AS ?t) ORDER BY ?t",
    );
    assert_eq!(columns, ["t", "text", "any", "one"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[0][0], rows[0][1], "{rows:?}");
    let (columns, rows) = run(
        &db,
        "SELECT (COUNT(*) AS ?c) (?c * 2 AS ?twice) WHERE { ?s <http://ex.org/v> ?v }",
    );
    assert_eq!(columns, ["c", "twice"]);
    assert_eq!(rows, [["3", "6"]]);
}

/// A trailing VALUES joins the groups after the grouping (SPARQL 1.1,
/// 18.2.4.3): its variables may be projected, alone or in an expression.
#[test]
fn a_variable_of_the_trailing_values_may_be_projected() {
    let db = people();
    let (columns, rows) = run(
        &db,
        "SELECT ?type (COUNT(?s) AS ?n) ?tag WHERE { ?s a ?type } \
         GROUP BY ?type ORDER BY ?n VALUES ?tag { \"x\" }",
    );
    assert_eq!(columns, ["type", "n", "tag"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(rows[0][1..], ["1", "x"], "{rows:?}");
    assert_eq!(rows[1][1..], ["2", "x"], "{rows:?}");
    let (columns, rows) = run(
        &db,
        "SELECT ?type (STR(?tag) AS ?text) WHERE { ?s a ?type } \
         GROUP BY ?type VALUES ?tag { \"x\" }",
    );
    assert_eq!(columns, ["type", "text"]);
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert!(rows.iter().all(|row| row[1] == "x"), "{rows:?}");
}

/// The error names the variable and both fixes in one sentence.
#[test]
fn the_error_names_both_fixes() {
    let error = refused(
        &people(),
        "SELECT ?s (COUNT(*) AS ?c) WHERE { ?s <http://ex.org/v> ?v }",
    );
    assert!(
        error.contains(
            "a query with GROUP BY, an aggregate or HAVING projects only its group keys and \
             aggregates; add ?s to GROUP BY or project SAMPLE(?s)"
        ),
        "{error}"
    );
}
