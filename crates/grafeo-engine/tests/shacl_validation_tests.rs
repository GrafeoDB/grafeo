//! SHACL Validation integration tests.
//!
//! Tests the full validation pipeline: SPARQL INSERT DATA → shape parsing →
//! target resolution → constraint evaluation → ValidationReport.

#![cfg(all(feature = "triple-store", feature = "shacl"))]

use grafeo_engine::GrafeoDB;
use grafeo_engine::config::{Config, GraphModel};

fn rdf_db() -> GrafeoDB {
    GrafeoDB::with_config(Config::in_memory().with_graph_model(GraphModel::Rdf)).unwrap()
}

/// Helper: inserts data into the default graph and shapes into a named graph.
fn setup_validation(data_sparql: &str, shapes_sparql: &str) -> GrafeoDB {
    let db = rdf_db();
    let session = db.session();
    if !data_sparql.is_empty() {
        session.execute_sparql(data_sparql).unwrap();
    }
    if !shapes_sparql.is_empty() {
        session.execute_sparql(shapes_sparql).unwrap();
    }
    db
}

const SHAPES_GRAPH: &str = "http://ex.org/shapes";

// =========================================================================
// A. Value Type Constraints
// =========================================================================

#[test]
fn class_valid() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
            <http://ex.org/alix> <http://ex.org/knows> <http://ex.org/gus> .
            <http://ex.org/gus> a <http://ex.org/Person> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/knows> ;
                    <http://www.w3.org/ns/shacl#class> <http://ex.org/Person>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "All known persons are Person: {report}");
}

/// Employees are checked as persons, and count as persons for `sh:class`, when
/// the data graph says that the class is a subclass.
#[test]
fn an_instance_of_a_subclass_is_an_instance_of_the_class() {
    const SUBCLASS: &str = "<http://ex.org/Employee> \
        <http://www.w3.org/2000/01/rdf-schema#subClassOf> <http://ex.org/Person> .";
    let results = |data: &str, shapes: &str| {
        let db = setup_validation(
            &format!(
                r#"INSERT DATA {{ {data}
            <http://ex.org/gus> a <http://ex.org/Employee> .
            <http://ex.org/acme> a <http://ex.org/Company> ;
                <http://ex.org/head> <http://ex.org/gus> .
        }}"#
            ),
            &format!(
                r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{ {shapes}
            <http://ex.org/Named> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> _:name .
            _:name <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                <http://www.w3.org/ns/shacl#minCount> 1 .
            <http://ex.org/Headed> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Company> ;
                <http://www.w3.org/ns/shacl#property> _:head .
            _:head <http://www.w3.org/ns/shacl#path> <http://ex.org/head> ;
                <http://www.w3.org/ns/shacl#class> <http://ex.org/Person> .
        }} }}"#
            ),
        );
        let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
        let mut found: Vec<String> = report
            .results
            .iter()
            .map(|r| {
                let (_, component) = r.source_constraint_component.split_once('#').unwrap();
                format!("{} {component}", r.focus_node)
            })
            .collect();
        found.sort();
        found
    };
    assert_eq!(
        results(SUBCLASS, ""),
        ["<http://ex.org/gus> MinCountConstraintComponent"]
    );
    assert_eq!(
        results("", SUBCLASS),
        ["<http://ex.org/acme> ClassConstraintComponent"],
        "a subclass triple counts in the data graph only"
    );
}

/// Classes are followed in a loop, to any depth.
#[test]
fn a_long_line_of_subclasses_is_followed_to_its_end() {
    const LEVELS: usize = 100_000;
    let db = setup_validation(
        &format!(
            r#"INSERT DATA {{ {}
            <http://ex.org/gus> a <http://ex.org/c{LEVELS}> ; <http://ex.org/knows> <http://ex.org/gus> .
        }}"#,
            (0..LEVELS)
                .map(|i| format!(
                    "<http://ex.org/c{}> <http://www.w3.org/2000/01/rdf-schema#subClassOf> <http://ex.org/c{i}> .",
                    i + 1
                ))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/c0> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/knows> ;
                    <http://www.w3.org/ns/shacl#class> <http://ex.org/c0> ;
                    <http://www.w3.org/ns/shacl#minCount> 2
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert_eq!(report.results.len(), 1, "only the count fails: {report}");
}

#[test]
fn class_invalid() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
            <http://ex.org/alix> <http://ex.org/knows> <http://ex.org/amsterdam> .
            <http://ex.org/amsterdam> a <http://ex.org/City> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/knows> ;
                    <http://www.w3.org/ns/shacl#class> <http://ex.org/Person>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
    assert!(
        report
            .results
            .iter()
            .any(|r| r.source_constraint_component.contains("Class"))
    );
}

#[test]
fn datatype_valid() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/age> "30"^^<http://www.w3.org/2001/XMLSchema#integer> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/age> ;
                    <http://www.w3.org/ns/shacl#datatype> <http://www.w3.org/2001/XMLSchema#integer>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn datatype_mismatch() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/age> "thirty" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/age> ;
                    <http://www.w3.org/ns/shacl#datatype> <http://www.w3.org/2001/XMLSchema#integer>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

#[test]
fn node_kind_iri() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/knows> <http://ex.org/gus> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/knows> ;
                    <http://www.w3.org/ns/shacl#nodeKind> <http://www.w3.org/ns/shacl#IRI>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn node_kind_literal_on_iri_fails() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/knows> <http://ex.org/gus> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/knows> ;
                    <http://www.w3.org/ns/shacl#nodeKind> <http://www.w3.org/ns/shacl#Literal>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

// =========================================================================
// B. Cardinality Constraints
// =========================================================================

#[test]
fn mincount_pass() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn mincount_violation() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
    assert_eq!(report.results.len(), 1);
    assert!(
        report.results[0]
            .source_constraint_component
            .contains("MinCount")
    );
}

#[test]
fn maxcount_pass() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#maxCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn maxcount_violation() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" ;
                <http://ex.org/name> "Alex" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#maxCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

// =========================================================================
// C. Value Range Constraints
// =========================================================================

#[test]
fn min_inclusive_pass() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/age> "30"^^<http://www.w3.org/2001/XMLSchema#integer> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/age> ;
                    <http://www.w3.org/ns/shacl#minInclusive> "18"^^<http://www.w3.org/2001/XMLSchema#integer>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn min_inclusive_fail() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/age> "15"^^<http://www.w3.org/2001/XMLSchema#integer> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/age> ;
                    <http://www.w3.org/ns/shacl#minInclusive> "18"^^<http://www.w3.org/2001/XMLSchema#integer>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

// =========================================================================
// D. String Constraints
// =========================================================================

#[test]
fn minlength_pass() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minLength> 3
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn minlength_fail() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Al" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minLength> 3
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

#[test]
fn pattern_match() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/email> "alix@example.org" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/email> ;
                    <http://www.w3.org/ns/shacl#pattern> "^[^@]+@[^@]+$"
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn pattern_no_match() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/email> "not-an-email" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/email> ;
                    <http://www.w3.org/ns/shacl#pattern> "^[^@]+@[^@]+$"
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

// =========================================================================
// E. Property Pair Constraints
// =========================================================================

#[test]
fn equals_match() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" ;
                <http://ex.org/label> "Alix" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#equals> <http://ex.org/label>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn disjoint_overlap() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" ;
                <http://ex.org/nickname> "Alix" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#disjoint> <http://ex.org/nickname>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

// =========================================================================
// F. Other Constraints
// =========================================================================

#[test]
fn has_value_present() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/status> "active" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/status> ;
                    <http://www.w3.org/ns/shacl#hasValue> "active"
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

#[test]
fn has_value_absent() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/status> "inactive" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/status> ;
                    <http://www.w3.org/ns/shacl#hasValue> "active"
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
}

// =========================================================================
// G. Shape Metadata
// =========================================================================

#[test]
fn deactivated_shape_skipped() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#deactivated> true ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "Deactivated shape should be skipped");
}

#[test]
fn multiple_shapes_partial_conformance() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" .
            <http://ex.org/gus> a <http://ex.org/Person> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms, "Gus is missing name");
    // Only one violation (gus), alix conforms
    assert_eq!(report.results.len(), 1);
}

// =========================================================================
// H. End-to-End
// =========================================================================

#[test]
fn empty_data_conforms() {
    let db = setup_validation(
        "",
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "No targets = no violations");
}

#[test]
fn empty_shapes_conforms() {
    let db = rdf_db();
    let session = db.session();
    session
        .execute_sparql(
            r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
        }"#,
        )
        .unwrap();
    // Create an empty shapes graph
    session
        .execute_sparql(&format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{ <http://ex.org/dummy> <http://ex.org/p> "x" . }} }}"#
        ))
        .unwrap();
    session
        .execute_sparql(&format!(
            r#"DELETE DATA {{ GRAPH <{SHAPES_GRAPH}> {{ <http://ex.org/dummy> <http://ex.org/p> "x" . }} }}"#
        ))
        .unwrap();
    let report = session.validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "No shapes = conforms");
}

#[test]
fn full_person_scenario() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" ;
                <http://ex.org/age> "30"^^<http://www.w3.org/2001/XMLSchema#integer> ;
                <http://ex.org/email> "alix@example.org" .
            <http://ex.org/gus> a <http://ex.org/Person> ;
                <http://ex.org/name> "Gus" ;
                <http://ex.org/age> "12"^^<http://www.w3.org/2001/XMLSchema#integer> ;
                <http://ex.org/email> "bad-email" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/PersonShape> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1 ;
                    <http://www.w3.org/ns/shacl#maxCount> 1
                ] ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/age> ;
                    <http://www.w3.org/ns/shacl#datatype> <http://www.w3.org/2001/XMLSchema#integer> ;
                    <http://www.w3.org/ns/shacl#minInclusive> "18"^^<http://www.w3.org/2001/XMLSchema#integer>
                ] ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/email> ;
                    <http://www.w3.org/ns/shacl#pattern> "^[^@]+@[^@]+$"
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
    // Gus has two violations: age < 18 and bad email
    let gus_violations: Vec<_> = report
        .results
        .iter()
        .filter(|r| r.focus_node.to_string().contains("gus"))
        .collect();
    assert!(
        gus_violations.len() >= 2,
        "Expected at least 2 violations for gus, got {}",
        gus_violations.len()
    );
}

#[test]
fn report_display_format() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    let text = format!("{report}");
    assert!(text.contains("FAILED"));
    assert!(text.contains("Violation"));
}

#[test]
fn report_to_triples_roundtrip() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    let triples = report.to_triples();
    // Report node + conforms + at least one result with its properties
    assert!(
        triples.len() >= 8,
        "Expected >= 8 triples for report with 1 violation, got {}",
        triples.len()
    );
}

#[test]
fn nonexistent_shapes_graph_errors() {
    let db = rdf_db();
    let session = db.session();
    let result = session.validate_shacl("http://ex.org/nonexistent");
    assert!(result.is_err());
}

// =========================================================================
// validate_shacl_graph (named data graph + named shapes graph)
// =========================================================================

#[test]
fn validate_shacl_graph_both_named() {
    let db = rdf_db();
    let session = db.session();

    session
        .execute_sparql(
            r#"INSERT DATA {
                GRAPH <http://ex.org/data> {
                    <http://ex.org/alix> a <http://ex.org/Person> ;
                        <http://ex.org/name> "Alix" .
                }
            }"#,
        )
        .unwrap();

    session
        .execute_sparql(&format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
                <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                    <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                    <http://www.w3.org/ns/shacl#property> [
                        <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                        <http://www.w3.org/ns/shacl#minCount> 1
                    ] .
            }} }}"#
        ))
        .unwrap();

    let report = session
        .validate_shacl_graph("http://ex.org/data", SHAPES_GRAPH)
        .unwrap();
    assert!(report.conforms, "Alix has a name: {report}");
}

#[test]
fn validate_shacl_graph_violation_in_named_graph() {
    let db = rdf_db();
    let session = db.session();

    session
        .execute_sparql(
            r#"INSERT DATA {
                GRAPH <http://ex.org/data> {
                    <http://ex.org/gus> a <http://ex.org/Person> .
                }
            }"#,
        )
        .unwrap();

    session
        .execute_sparql(&format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
                <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                    <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                    <http://www.w3.org/ns/shacl#property> [
                        <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                        <http://www.w3.org/ns/shacl#minCount> 1
                    ] .
            }} }}"#
        ))
        .unwrap();

    let report = session
        .validate_shacl_graph("http://ex.org/data", SHAPES_GRAPH)
        .unwrap();
    assert!(!report.conforms, "Gus missing name in named data graph");
    assert_eq!(report.results.len(), 1);
}

#[test]
fn validate_shacl_graph_nonexistent_data_graph() {
    let db = rdf_db();
    let session = db.session();

    // Create shapes graph
    session
        .execute_sparql(&format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
                <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> .
            }} }}"#
        ))
        .unwrap();

    let result = session.validate_shacl_graph("http://ex.org/nonexistent", SHAPES_GRAPH);
    assert!(result.is_err());
}

// =========================================================================
// GrafeoDB convenience method
// =========================================================================

#[test]
fn grafeo_db_validate_shacl() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "{report}");
}

// =========================================================================
// Additional constraint coverage via integration
// =========================================================================

#[test]
fn node_kind_blank_node_or_iri() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/knows> <http://ex.org/gus> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/knows> ;
                    <http://www.w3.org/ns/shacl#nodeKind> <http://www.w3.org/ns/shacl#BlankNodeOrIRI>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.conforms, "IRI matches BlankNodeOrIRI: {report}");
}

#[test]
fn max_exclusive_pass_and_fail() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/age> "30"^^<http://www.w3.org/2001/XMLSchema#integer> .
            <http://ex.org/gus> a <http://ex.org/Person> ;
                <http://ex.org/age> "100"^^<http://www.w3.org/2001/XMLSchema#integer> .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/age> ;
                    <http://www.w3.org/ns/shacl#maxExclusive> "100"^^<http://www.w3.org/2001/XMLSchema#integer>
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms, "100 is not < 100");
    assert_eq!(
        report.results.len(),
        1,
        "Only gus (100) should fail maxExclusive 100"
    );
}

#[test]
fn maxlength_pass_and_fail() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" .
            <http://ex.org/gus> a <http://ex.org/Person> ;
                <http://ex.org/name> "Gustav von Trapp" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#maxLength> 10
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms);
    assert_eq!(
        report.results.len(),
        1,
        "Only Gustav von Trapp exceeds maxLength 10"
    );
}

#[test]
fn closed_shape_integration() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/name> "Alix" ;
                <http://ex.org/secret> "hidden" .
        }"#,
        &format!(
            r#"INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a <http://www.w3.org/ns/shacl#NodeShape> ;
                <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
                <http://www.w3.org/ns/shacl#closed> true ;
                <http://www.w3.org/ns/shacl#property> [
                    <http://www.w3.org/ns/shacl#path> <http://ex.org/name> ;
                    <http://www.w3.org/ns/shacl#minCount> 1
                ] .
        }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(
        !report.conforms,
        "secret property should violate closed shape"
    );
    assert!(
        report
            .results
            .iter()
            .any(|r| r.source_constraint_component.contains("Closed")),
        "Should have a Closed violation"
    );
}

// =========================================================================
// Conformance and severity (SHACL 1.0 sections 2.1.5, 3.4 and 3.6.1)
// =========================================================================

/// Alix has no city, Gus has one; the shapes graph holds `shapes`, written with the `sh:` and
/// `ex:` prefixes.
fn alix_and_gus_with(shapes: &str) -> GrafeoDB {
    setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ; <http://ex.org/name> "Alix" .
            <http://ex.org/gus> a <http://ex.org/Person> ; <http://ex.org/name> "Gus" ;
                <http://ex.org/city> "Amsterdam" .
        }"#,
        &format!(
            "PREFIX sh: <http://www.w3.org/ns/shacl#> PREFIX ex: <http://ex.org/> \
             INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{ {shapes} }} }}"
        ),
    )
}

/// A shape that every person without a city fails, with `severity`.
fn city_required(severity: &str) -> String {
    format!(
        "ex:CityShape a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ \
         sh:path ex:city ; sh:minCount 1 ; sh:severity sh:{severity} ] ."
    )
}

/// Data conforms only when validation gives no result at all, whatever its severity.
#[test]
fn a_report_conforms_only_without_any_result() {
    use grafeo_core::graph::rdf::shacl::Severity;
    for (severity, expected) in [
        ("Warning", Severity::Warning),
        ("Info", Severity::Info),
        ("Violation", Severity::Violation),
    ] {
        let db = alix_and_gus_with(&city_required(severity));
        let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
        assert_eq!(
            report
                .results
                .iter()
                .map(|r| (r.focus_node.to_string(), r.severity))
                .collect::<Vec<_>>(),
            [("<http://ex.org/alix>".to_string(), expected)],
            "{severity}"
        );
        assert!(!report.conforms, "{severity}: {report}");
    }
    let db = alix_and_gus_with(
        "ex:NameShape a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ \
         sh:path ex:name ; sh:minCount 1 ; sh:severity sh:Warning ] .",
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(report.results.is_empty(), "{report}");
    assert!(report.conforms, "{report}");
}

/// A value node conforms to a shape only when validating it gives no result, so an inner shape
/// that fails with a warning or an info makes `sh:node` fail and `sh:not` pass.
#[test]
fn an_inner_shape_failing_with_a_warning_does_not_conform() {
    for severity in ["Warning", "Info"] {
        let inner = format!(
            "ex:HasCity a sh:NodeShape ; sh:property [ \
             sh:path ex:city ; sh:minCount 1 ; sh:severity sh:{severity} ] ."
        );
        let db = alix_and_gus_with(&format!(
            "{inner} ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:node ex:HasCity ."
        ));
        let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
        let failing: Vec<String> = report
            .results
            .iter()
            .filter(|r| r.source_constraint_component.contains("Node"))
            .map(|r| r.focus_node.to_string())
            .collect();
        assert_eq!(
            failing,
            ["<http://ex.org/alix>"],
            "sh:node, {severity}: {report}"
        );

        let db = alix_and_gus_with(&format!(
            "{inner} ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:not ex:HasCity ."
        ));
        let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
        let failing: Vec<String> = report
            .results
            .iter()
            .map(|r| r.focus_node.to_string())
            .collect();
        assert_eq!(
            failing,
            ["<http://ex.org/gus>"],
            "sh:not, {severity}: {report}"
        );
    }
}

/// A qualified value shape counts the value nodes that give no result against it.
#[test]
fn a_qualified_value_shape_does_not_count_a_value_with_a_warning() {
    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ;
                <http://ex.org/knows> <http://ex.org/gus>, <http://ex.org/vincent> .
            <http://ex.org/gus> <http://ex.org/city> "Amsterdam" .
        }"#,
        &format!(
            "PREFIX sh: <http://www.w3.org/ns/shacl#> PREFIX ex: <http://ex.org/> \
             INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{ \
             ex:S a sh:NodeShape ; sh:targetClass ex:Person ; sh:property [ \
             sh:path ex:knows ; sh:qualifiedMinCount 2 ; sh:qualifiedValueShape [ \
             sh:property [ sh:path ex:city ; sh:minCount 1 ; sh:severity sh:Warning ] ] ] . \
             }} }}"
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(
        report
            .results
            .iter()
            .any(|r| r.source_constraint_component.contains("QualifiedMinCount")),
        "only Gus has a city: {report}"
    );
    assert!(!report.conforms, "{report}");
}

/// The W3C SHACL test suite's `core/misc/severity-001`: a shape with `sh:severity sh:Warning`
/// whose target node, the string "Hello", is no integer. The file is both the data graph and the
/// shapes graph. The expected report does not conform and holds the one warning.
#[test]
fn w3c_severity_001_a_warning_does_not_conform() {
    use grafeo_core::graph::rdf::Term;
    use grafeo_core::graph::rdf::shacl::Severity;

    let shape = r#"ex:TestShape rdf:type sh:NodeShape ; sh:datatype xsd:integer ;
        sh:severity sh:Warning ; sh:targetNode "Hello" ."#;
    let prefixes = "PREFIX ex: <http://datashapes.org/sh/tests/core/misc/severity-001.test#> \
         PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> \
         PREFIX sh: <http://www.w3.org/ns/shacl#> \
         PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>";
    let db = setup_validation(
        &format!("{prefixes} INSERT DATA {{ {shape} }}"),
        &format!("{prefixes} INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{ {shape} }} }}"),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert!(!report.conforms, "{report}");
    let [result] = report.results.as_slice() else {
        panic!("one result: {report}");
    };
    assert_eq!(result.focus_node, Term::literal("Hello"));
    assert_eq!(result.severity, Severity::Warning);
    assert_eq!(
        result.source_constraint_component,
        "http://www.w3.org/ns/shacl#DatatypeConstraintComponent"
    );
    assert_eq!(
        result.source_shape,
        Term::iri("http://datashapes.org/sh/tests/core/misc/severity-001.test#TestShape")
    );
    assert_eq!(result.value, Some(Term::literal("Hello")));
}

/// A FILTER in a constraint's query reads its own group: `?x` has no value there, so the query
/// gives one row, a violation, for the target.
#[test]
fn a_sparql_constraint_reads_a_filter_in_its_own_group() {
    let db = setup_validation(
        "INSERT DATA { <http://ex.org/alix> a <http://ex.org/Person> }",
        &format!(
            r#"PREFIX sh: <http://www.w3.org/ns/shacl#> INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a sh:NodeShape ; sh:targetClass <http://ex.org/Person> ; sh:sparql [ sh:select
                "SELECT ?x WHERE {{ {{ VALUES ?y {{ 1 }} FILTER(!BOUND(?x)) }} VALUES ?x {{ 2 }} }}" ] }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    assert_eq!(report.results.len(), 1, "{report}");
}

/// `$this` and the data graph are the terms they name, whatever prefix the shape declares
/// (`sh:declare`) or the language predefines: a focus node, the datatype of one, a data graph.
#[test]
fn a_sparql_constraint_reads_terms_whose_scheme_is_a_prefix() {
    for (iri, node, data_graph, prefix) in [
        ("http://ex.org/mia", "i:", "", "http"),
        ("urn:x:1", "i:", "", "urn"),
        ("urn:x:size", "'5'^^i:", "", "urn"),
        ("urn:x:g", "<http://ex.org/mia>", "urn:x:g", "urn"),
        ("xsd:a", "i:", "", "ex"),
        ("xsd:a", "i:", "http://ex.org/data", "ex"),
    ] {
        let case = format!("{node} for {iri} in <{data_graph}> beside {prefix}:");
        let triple = format!("<http://ex.org/butch> <http://ex.org/p> {node}");
        let data = if data_graph.is_empty() {
            triple
        } else {
            format!("GRAPH <{data_graph}> {{ {triple} }}")
        };
        let db = setup_validation(
            &format!("PREFIX i: <{iri}> INSERT DATA {{ {data} }}"),
            &format!(
                r#"PREFIX i: <{iri}> PREFIX sh: <http://www.w3.org/ns/shacl#>
                INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
                    <http://ex.org/S> a sh:NodeShape ; sh:targetNode {node} ; sh:sparql [
                        sh:prefixes [ sh:declare [ sh:prefix "{prefix}" ; sh:namespace "urn:y:" ] ] ;
                        sh:select "SELECT ?s WHERE {{ ?s <http://ex.org/p> $this. }}" ] }} }}"#
            ),
        );
        let session = db.session();
        let report = if data_graph.is_empty() {
            session.validate_shacl(SHAPES_GRAPH)
        } else {
            session.validate_shacl_graph(data_graph, SHAPES_GRAPH)
        };
        let report = report.unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(report.results.len(), 1, "{case}: {report}");
    }
}

/// Only the variable `$this` is the focus node: a string that holds the text and a longer name
/// stay as the constraint wrote them.
#[test]
fn a_sparql_constraint_replaces_no_text_but_the_variable_this() {
    let db = setup_validation(
        "INSERT DATA { <http://ex.org/mia> <http://ex.org/age> 5 }",
        &format!(
            r#"PREFIX sh: <http://www.w3.org/ns/shacl#> INSERT DATA {{ GRAPH <{SHAPES_GRAPH}> {{
            <http://ex.org/S> a sh:NodeShape ; sh:targetNode <http://ex.org/mia> ; sh:sparql [ sh:select
                """SELECT (CONCAT('$this is ', STR($thisAge), ': ', STR($this)) AS ?message)
                 WHERE {{ $this <http://ex.org/age> $thisAge }}""" ] }} }}"#
        ),
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    let [result] = report.results.as_slice() else {
        panic!("one result: {report}");
    };
    let message = result.message.as_deref().unwrap_or_default();
    assert!(
        message.contains("$this is 5: http://ex.org/mia"),
        "{message}"
    );
}

/// The `sh:sparql` example of `docs/model-and-query/sparql/shacl-validation.md` reports the
/// person with a negative age, and no other.
#[test]
fn the_sparql_constraint_of_the_docs_reports_a_negative_age() {
    use grafeo_core::graph::rdf::Term;

    let db = setup_validation(
        r#"INSERT DATA {
            <http://ex.org/alix> a <http://ex.org/Person> ; <http://ex.org/age> 30 .
            <http://ex.org/gus> a <http://ex.org/Person> ; <http://ex.org/age> -1 .
        }"#,
        r#"INSERT DATA {
    GRAPH <http://ex.org/shapes> {
        <http://ex.org/AgeShape> a <http://www.w3.org/ns/shacl#NodeShape> ;
            <http://www.w3.org/ns/shacl#targetClass> <http://ex.org/Person> ;
            <http://www.w3.org/ns/shacl#sparql> [
                <http://www.w3.org/ns/shacl#select> """
                    SELECT ?age WHERE {
                        $this <http://ex.org/age> ?age .
                        FILTER(?age < 0)
                    }
                """ ;
                <http://www.w3.org/ns/shacl#message> "Age must not be negative"
            ] .
    }
}"#,
    );
    let report = db.session().validate_shacl(SHAPES_GRAPH).unwrap();
    let [result] = report.results.as_slice() else {
        panic!("one result: {report}");
    };
    assert_eq!(result.focus_node, Term::iri("http://ex.org/gus"));
    assert_eq!(result.message.as_deref(), Some("Age must not be negative"));
}
