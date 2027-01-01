//! `Session::physical_shape`: the operators a statement would run, as data for tests of plan
//! shapes (#435). That the shape is the tree `PROFILE` ran is `engine_operator_names.rs`'s; here
//! are the index each operator reads, what a fast path absorbed, SPARQL, and the statements that
//! have no shape.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main physical_shape::
//! ```

#![cfg(all(feature = "testing-physical-shape", feature = "gql"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::physical_shape::PhysicalShape;

fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for (name, age) in [("Alix", 34), ("Gus", 28), ("Vincent", 45)] {
        db.execute(&format!("INSERT (:Person {{name: '{name}', age: {age}}})"))
            .unwrap();
    }
    db.execute("INSERT (:Company {name: 'Pied Piper'})")
        .unwrap();
    db
}

fn shape(db: &GrafeoDB, query: &str) -> PhysicalShape {
    db.session().physical_shape(query, "gql", None).unwrap()
}

/// The indexes the plan of `query` reads, in the order of its operators.
fn indexes(db: &GrafeoDB, query: &str) -> Vec<String> {
    shape(db, query)
        .nodes()
        .iter()
        .filter_map(|node| node.index_name().map(ToString::to_string))
        .collect()
}

#[test]
fn a_scan_reads_no_index() {
    let db = people();
    assert_eq!(
        indexes(&db, "MATCH (p:Person) WHERE p.name = 'Alix' RETURN p.age"),
        [""; 0]
    );
}

#[test]
fn a_lookup_names_its_index_and_what_it_absorbed() {
    let db = people();
    db.execute("CREATE INDEX person_name FOR (p:Person) ON (p.name)")
        .unwrap();
    for query in [
        "MATCH (p:Person) WHERE p.name = 'Alix' RETURN p.age",
        "MATCH (p:Person) WHERE p.name IN ['Alix', 'Gus'] RETURN p.age",
    ] {
        let shape = shape(&db, query);
        let lookup = shape
            .nodes()
            .into_iter()
            .find(|node| node.index_name().is_some())
            .unwrap_or_else(|| panic!("{query}: no index in {shape:?}"));
        assert_eq!(lookup.index_name(), Some("Person:name"), "{query}");
        assert_eq!(lookup.absorbed(), ["NodeScan"], "{query}");
        assert!(lookup.children().is_empty(), "{query}: {lookup:?}");
    }
    // The other property and the other label have none.
    for query in [
        "MATCH (p:Person) WHERE p.age = 34 RETURN p.name",
        "MATCH (c:Company) WHERE c.name = 'Pied Piper' RETURN c.name",
    ] {
        assert!(indexes(&db, query).is_empty(), "{query}");
    }
}

/// A key that comes from a row is sought per row; the index is on the seek, not on the filter
/// above it or on the input.
#[test]
fn a_seek_per_row_names_its_index() {
    let db = people();
    db.execute("CREATE INDEX person_name FOR (p:Person) ON (p.name)")
        .unwrap();
    let shape = shape(
        &db,
        "UNWIND ['Alix', 'Gus'] AS name MATCH (p:Person) WHERE p.name = name RETURN p.age",
    );
    let indexed: Vec<(&str, Option<&str>)> = shape
        .nodes()
        .iter()
        .filter(|node| node.index_name().is_some())
        .map(|node| (node.kind_name(), node.index_name()))
        .collect();
    assert_eq!(indexed, [("NodeSeek", Some("Person:name"))], "{shape:?}");
}

/// The subquery scans a node its outer row binds: the filter checks that node and looks nothing
/// up, so no index is named.
#[test]
fn a_node_the_outer_row_binds_is_not_looked_up() {
    let db = people();
    db.execute("CREATE INDEX person_name FOR (p:Person) ON (p.name)")
        .unwrap();
    let query = "UNWIND ['Alix', 'Gus'] AS name MATCH (p:Person) WHERE p.age > 30 \
                 CALL (p, name) { MATCH (p:Person) WHERE p.name = name RETURN p.age AS age } RETURN age";
    assert_eq!(indexes(&db, query), [""; 0]);
}

#[test]
fn nodes_lists_each_operator_before_its_inputs() {
    let db = people();
    let shape = shape(&db, "MATCH (p:Person) RETURN p.name AS name ORDER BY name");
    let nodes = shape.nodes();
    assert_eq!(nodes[0], shape.root());
    let mut below = vec![shape.root()];
    let mut walked = Vec::new();
    while let Some(node) = below.pop() {
        walked.push(node);
        below.extend(node.children().iter().rev());
    }
    assert_eq!(nodes, walked);
    assert!(nodes.len() > 1, "{shape:?}");
}

/// `EXPLAIN` shows a plan whose parameters have no values without planning it; a shape of it would
/// be empty, so it is an error, and with the value it is a shape.
#[test]
fn a_parameter_without_a_value_is_an_error() {
    let db = people();
    let session = db.session();
    let query = "MATCH (p:Person) WHERE p.name = $name RETURN p.age";
    let error = session
        .physical_shape(query, "gql", None)
        .expect_err("no value for $name")
        .to_string();
    assert!(error.contains("a parameter has no value"), "{error}");
    let params = HashMap::from([("name".to_string(), Value::from("Alix"))]);
    assert!(session.physical_shape(query, "gql", Some(params)).is_ok());
}

/// A failed statement and one without a shape leave nothing behind for the next.
#[test]
fn an_error_leaves_the_next_shape_as_it_is() {
    let db = people();
    let query = "MATCH (p:Person) RETURN p.name";
    let want = shape(&db, query);
    let session = db.session();
    assert!(
        session
            .physical_shape("MATCH (p:Person", "gql", None)
            .is_err()
    );
    assert!(
        session
            .execute("EXPLAIN MATCH (p:Person) RETURN p.age")
            .is_ok()
    );
    assert_eq!(shape(&db, query), want);
}

#[cfg(all(feature = "sparql", feature = "triple-store"))]
#[test]
fn a_sparql_query_has_the_shape_profile_ran() {
    fn names(node: &grafeo_engine::query::profile::OperatorProfile, into: &mut Vec<String>) {
        into.push(node.operator.clone());
        for child in &node.children {
            names(child, into);
        }
    }
    let db = GrafeoDB::with_config(
        grafeo_engine::Config::in_memory().with_graph_model(grafeo_engine::GraphModel::Rdf),
    )
    .unwrap();
    let session = db.session();
    session
        .execute_sparql(
            "INSERT DATA { <http://example.org/alix> <http://example.org/knows> <http://example.org/gus> . \
             <http://example.org/gus> <http://example.org/name> \"Gus\" }",
        )
        .unwrap();
    let query = "SELECT ?name WHERE { ?a <http://example.org/knows> ?b . ?b <http://example.org/name> ?name } \
                 ORDER BY ?name LIMIT 5";
    let shape = session.physical_shape(query, "sparql", None).unwrap();
    let shape: Vec<String> = shape
        .nodes()
        .iter()
        .map(|node| node.kind_name().to_string())
        .collect();
    let ran = session.execute_sparql(&format!("PROFILE {query}")).unwrap();
    let mut want = Vec::new();
    names(&ran.profile.as_ref().unwrap().root, &mut want);
    assert_eq!(shape, want);
}
