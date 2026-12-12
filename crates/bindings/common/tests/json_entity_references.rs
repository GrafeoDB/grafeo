//! A list of nodes and edges collected from a mixed list reaches the bindings as node and
//! edge records: the JSON form every binding builds on holds their ids, labels, type and
//! properties, never a bare id or a reference.

#![cfg(feature = "gql")]

use grafeo_bindings_common::json::value_to_json;
use grafeo_engine::GrafeoDB;

#[test]
fn a_collected_list_of_nodes_and_edges_converts_to_records() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS {w: 3}]->(:Person {name: 'Gus'})")
        .unwrap();
    let result = db
        .execute(
            "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b) UNWIND [a, r, b] AS x \
             RETURN collect(x) AS l",
        )
        .unwrap();
    let json = value_to_json(&result.rows()[0][0]).unwrap();
    let items = json.as_array().expect("a list");
    let names: Vec<_> = items.iter().map(|item| item.get("name").cloned()).collect();
    let types: Vec<_> = items
        .iter()
        .map(|item| item.get("_type").cloned())
        .collect();
    assert_eq!(
        names,
        [
            Some(serde_json::json!("Alix")),
            None,
            Some(serde_json::json!("Gus"))
        ],
        "{json}"
    );
    assert_eq!(
        types,
        [None, Some(serde_json::json!("KNOWS")), None],
        "{json}"
    );
    let labels: Vec<_> = items
        .iter()
        .map(|item| item.get("_labels").cloned())
        .collect();
    assert_eq!(
        labels,
        [
            Some(serde_json::json!(["Person"])),
            None,
            Some(serde_json::json!(["Person"]))
        ],
        "{json}"
    );
    assert_eq!(items[1].get("w"), Some(&serde_json::json!(3)), "{json}");
    for item in items {
        assert!(
            item.get("_id").is_some_and(serde_json::Value::is_i64),
            "{json}"
        );
    }
}
