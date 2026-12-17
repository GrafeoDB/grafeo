//! An `ON MATCH SET` or `ON CREATE SET` item that reads a property of the
//! merged node or relationship (`ON MATCH SET m.seen = m.name`) writes the
//! value the merged element holds, at the start of a query and after UNWIND,
//! MATCH or CALL. A plain property read used to be resolved against the input
//! row, where the merged element is not, so it wrote null and removed the
//! target property; a computed read (`coalesce(m.x, 0)`) was right.
//!
//! The oracle: the stored target equals the merged element's own property.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main merge_action_reads::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// What comes before the MERGE, and so how many rows reach it.
const CONTEXTS: [&str; 7] = [
    "",
    "UNWIND [1] AS i ",
    "UNWIND [1, 2] AS i ",
    "MATCH (q:Q) ",
    "CALL db.labels() ",
    "CALL db.labels() YIELD label ",
    "MATCH (q:Q) CALL db.labels() ",
];

fn value_of(db: &GrafeoDB, query: &str) -> Result<Vec<Vec<Value>>, String> {
    db.execute_language(query, "gql", None)
        .map(|result| result.rows().to_vec())
        .map_err(|error| error.to_string())
}

/// Runs `query` in `language` on a fresh graph made by `setup`, then reads the
/// stored target with `check`; a mismatch with `want` is added to `failures`.
fn case(
    failures: &mut Vec<String>,
    setup: &str,
    language: &str,
    query: &str,
    check: &str,
    want: &Value,
) {
    let db = GrafeoDB::new_in_memory();
    db.execute_language(setup, "gql", None)
        .unwrap_or_else(|error| panic!("setup `{setup}` failed: {error}"));
    let returned = match db.execute_language(query, language, None) {
        Ok(result) => result.rows().to_vec(),
        Err(error) => {
            failures.push(format!("{language}: `{query}` failed: {error}"));
            return;
        }
    };
    if let Some(cell) = returned.iter().flatten().find(|cell| *cell != want) {
        failures.push(format!(
            "{language}: `{query}` returned {cell:?}, want {want:?}"
        ));
    }
    match value_of(&db, check) {
        Ok(stored) if !stored.is_empty() && stored.iter().all(|row| row[0] == *want) => {}
        other => failures.push(format!(
            "{language}: `{query}` stored {other:?}, want {want:?}"
        )),
    }
}

#[test]
fn node_actions_read_the_merged_node() {
    let setup = "INSERT (:P {name: 'Alix', age: 30}), (:Q {name: 'Gus'})";
    // (merged name, action, the property the check reads, the value it holds)
    let actions = [
        (
            "Alix",
            "ON MATCH SET m.seen = m.name",
            "seen",
            Value::from("Alix"),
        ),
        (
            "Alix",
            "ON MATCH SET m.seen = m.age",
            "seen",
            Value::from(30_i64),
        ),
        (
            "Alix",
            "ON MATCH SET m.age = m.age",
            "age",
            Value::from(30_i64),
        ),
        (
            "Mia",
            "ON CREATE SET m.seen = m.name",
            "seen",
            Value::from("Mia"),
        ),
    ];
    let mut failures = Vec::new();
    for language in LANGUAGES {
        for context in CONTEXTS {
            for label in [":P ", ""] {
                for (name, action, read, want) in &actions {
                    let query = format!(
                        "{context}MERGE (m{label}{{name: '{name}'}}) {action} RETURN m.{read} AS v"
                    );
                    let check = format!("MATCH (m {{name: '{name}'}}) RETURN m.{read}");
                    case(&mut failures, setup, language, &query, &check, want);
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn relationship_actions_read_the_merged_relationship() {
    let setup = "INSERT (:P {name: 'Alix'})-[:R {w: 5}]->(:Q {name: 'Gus'})";
    // (merged weight, action, the property the check reads, the value it holds)
    let actions = [
        (5, "ON MATCH SET r.seen = r.w", "seen", Value::from(5_i64)),
        (5, "ON MATCH SET r.w = r.w", "w", Value::from(5_i64)),
        (7, "ON CREATE SET r.seen = r.w", "seen", Value::from(7_i64)),
    ];
    let mut failures = Vec::new();
    for language in LANGUAGES {
        // A relationship MERGE after a leading CALL is refused: the rows'
        // bindings are not known there.
        for context in CONTEXTS.iter().filter(|c| !c.starts_with("CALL")) {
            for (w, action, read, want) in &actions {
                let query = format!(
                    "{context}MATCH (a:P), (b:Q) MERGE (a)-[r:R {{w: {w}}}]->(b) {action} RETURN r.{read} AS v"
                );
                let check = format!("MATCH (:P)-[r:R]->(:Q) WHERE r.w = {w} RETURN r.{read}");
                case(&mut failures, setup, language, &query, &check, want);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn after_a_call_the_action_reads_the_merged_node() {
    // After a leading CALL without YIELD the translator does not know the
    // bindings, so a MERGE of a name the MATCH bound runs, and the name is in
    // the action columns twice: the bound node, then the merged one. The
    // action reads the merged node (`val` is 1 there, missing on the bound
    // node).
    let setup = "INSERT (:Old {x: 99})";
    let check = "MATCH (t:Tag) RETURN t.copy";
    let mut failures = Vec::new();
    for language in LANGUAGES {
        for read in ["n.val", "n.val + 0"] {
            let query = format!(
                "CALL db.labels() MATCH (n:Old) MERGE (n:Tag {{val: 1}}) ON CREATE SET n.copy = {read} RETURN n.copy AS v"
            );
            case(
                &mut failures,
                setup,
                language,
                &query,
                check,
                &Value::from(1_i64),
            );
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
