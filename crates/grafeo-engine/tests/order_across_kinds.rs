//! GQL's `<`, `<=`, `>` and `>=` between two values of two kinds follow the
//! one order that ORDER BY uses, a node, an edge and a path among them
//! (ISO/IEC 39075 19.3 General Rule 2 with Feature GA04, universal
//! comparison): never an error, and null only for a null.
//!
//! The oracle is ORDER BY over the same values.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main order_across_kinds::
//! ```

#![cfg(feature = "gql")]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// Alix knows Gus. The one `Held` node holds a value of each kind a property
/// can have, under the name it has in [`KINDS`].
fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'}), \
         (:Held {map: {a: 1}, list: [1, 2], date: DATE '2026-03-19', \
         duration: DURATION 'P1D', text: 'Amsterdam', flag: true, whole: 0, part: 1.5})",
    )
    .unwrap();
    db
}

/// What binds `a`, `b`, `e`, `p` and `h`.
const MATCHED: &str = "MATCH p = (a:Person {name: 'Alix'})-[e:KNOWS]->(b) MATCH (h:Held)";

/// A value of each kind, and two of the kinds that have more: its expression,
/// and its property on `h` where a property can hold it.
const KINDS: &[(&str, Option<&str>)] = &[
    ("{a: 1}", Some("h.map")),
    ("a", None),
    ("b", None),
    ("e", None),
    ("[1, 2]", Some("h.list")),
    ("p", None),
    ("DATE '2026-03-19'", Some("h.date")),
    ("DURATION 'P1D'", Some("h.duration")),
    ("'Amsterdam'", Some("h.text")),
    ("true", Some("h.flag")),
    ("0", Some("h.whole")),
    ("1.5", Some("h.part")),
];

/// The positions ORDER BY gives the [`KINDS`].
fn places(db: &GrafeoDB) -> Vec<usize> {
    let pairs: Vec<String> = KINDS
        .iter()
        .enumerate()
        .map(|(index, (value, _))| format!("[{index}, {value}]"))
        .collect();
    let query = format!(
        "{MATCHED} UNWIND [{}] AS pair RETURN pair[0] AS i ORDER BY pair[1]",
        pairs.join(", ")
    );
    let result = db.execute(&query).unwrap();
    let mut places = vec![usize::MAX; KINDS.len()];
    for (place, row) in result.rows().iter().enumerate() {
        places[usize::try_from(row[0].as_int64().unwrap()).unwrap()] = place;
    }
    assert!(
        places.iter().all(|place| *place < KINDS.len()),
        "{places:?}"
    );
    places
}

/// The ways to write a value: as itself, as an item of a list, from a
/// variable, and as a property.
fn forms(value: &str, property: Option<&str>, name: &str) -> Vec<(String, String)> {
    let mut forms = vec![
        (String::new(), value.to_string()),
        (String::new(), format!("[{value}, 1][0]")),
        (format!("LET {name} = {value}"), name.to_string()),
        (format!("UNWIND [{value}] AS {name}"), name.to_string()),
    ];
    if let Some(property) = property {
        forms.push((String::new(), property.to_string()));
    }
    forms
}

/// What `left < right` and the other three give, in this order.
fn compared(db: &GrafeoDB, bind: &str, left: &str, right: &str) -> Vec<Value> {
    let query = format!(
        "{MATCHED} {bind} RETURN {left} < {right} AS lt, {left} <= {right} AS le, \
         {left} > {right} AS gt, {left} >= {right} AS ge"
    );
    let result = db
        .execute(&query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    assert_eq!(result.row_count(), 1, "{query}");
    result.rows()[0].clone()
}

#[test]
fn less_than_is_the_order_of_order_by_for_each_pair_of_kinds() {
    let db = graph();
    let places = places(&db);
    for (i, (left, left_property)) in KINDS.iter().enumerate() {
        for (j, (right, right_property)) in KINDS.iter().enumerate() {
            if i == j {
                continue;
            }
            let less = places[i] < places[j];
            let expected = [less, less, !less, !less].map(Value::Bool);
            for (bind_left, left) in forms(left, *left_property, "x") {
                for (bind_right, right) in forms(right, *right_property, "y") {
                    assert_eq!(
                        compared(&db, &format!("{bind_left} {bind_right}"), &left, &right),
                        expected,
                        "{bind_left} {bind_right}: {left} and {right}"
                    );
                }
            }
        }
    }
}

/// The same order keeps or drops a row, and picks a CASE branch.
#[test]
fn a_node_or_edge_below_a_value_in_a_where_and_a_case() {
    let db = graph();
    let count = |condition: &str| {
        let query = format!("{MATCHED} {condition}");
        db.execute(&query)
            .unwrap_or_else(|error| panic!("{query}: {error}"))
            .scalar::<i64>()
            .unwrap()
    };
    for element in ["a", "e"] {
        for value in ["0", "'Amsterdam'", "h.whole", "h.text", "h.list", "p"] {
            for (condition, rows) in [
                (format!("{element} < {value}"), 1),
                (format!("{value} > {element}"), 1),
                (format!("{element} >= {value}"), 0),
                (format!("NOT {value} <= {element}"), 1),
            ] {
                assert_eq!(
                    count(&format!("WHERE {condition} RETURN count(*)")),
                    rows,
                    "{condition}"
                );
                assert_eq!(
                    count(&format!("RETURN CASE WHEN {condition} THEN 1 ELSE 0 END")),
                    rows,
                    "{condition}"
                );
            }
        }
        // Only a map is below a node
        assert_eq!(
            count(&format!("WHERE h.map < {element} RETURN count(*)")),
            1
        );
        assert_eq!(
            count(&format!("WHERE {element} < {{a: 1}} RETURN count(*)")),
            0
        );
    }
    assert_eq!(
        count("WHERE a < e RETURN count(*)"),
        1,
        "nodes before edges"
    );
}

/// A parameter is a value like another.
#[test]
fn a_node_or_edge_against_a_parameter() {
    let db = graph();
    for (value, less) in [
        (Value::Int64(0), true),
        (Value::from("Amsterdam"), true),
        (Value::Map(std::sync::Arc::default()), false),
    ] {
        for element in ["a", "e", "[a, 1][0]"] {
            let query = format!("{MATCHED} RETURN {element} < $v AS lt, $v < {element} AS gt");
            let result = db
                .execute_with_params(
                    &query,
                    std::collections::HashMap::from([("v".to_string(), value.clone())]),
                )
                .unwrap_or_else(|error| panic!("{query}: {error}"));
            assert_eq!(
                result.rows()[0],
                [Value::Bool(less), Value::Bool(!less)],
                "{query}, {value:?}"
            );
        }
    }
}

/// A null on either side keeps the comparison null.
#[test]
fn a_null_against_a_node_or_edge_is_null() {
    let db = graph();
    for element in ["a", "e", "[a, 1][0]"] {
        for null in ["null", "h.none", "a.none"] {
            assert_eq!(
                compared(&db, "", element, null),
                vec![Value::Null; 4],
                "{element} and {null}"
            );
            assert_eq!(
                compared(&db, "", null, element),
                vec![Value::Null; 4],
                "{null} and {element}"
            );
        }
    }
}

/// A range on an indexed property against a node or an edge gives the rows a
/// scan gives.
#[test]
fn a_range_against_a_node_with_and_without_an_index() {
    for element in ["m", "e"] {
        for (operator, expected) in [("<", 1), ("<=", 1), (">", 4), (">=", 4)] {
            let counts: Vec<i64> = [false, true]
                .into_iter()
                .map(|indexed| {
                    let db = GrafeoDB::new_in_memory();
                    if indexed {
                        db.create_property_index("k").unwrap();
                    }
                    db.execute(
                        "INSERT (:T {k: 1}), (:T {k: 0}), (:T {k: 'Gus'}), (:T {k: [1]}), \
                         (:T {k: {a: 1}}), (:T), (:M)-[:KNOWS]->(:M)",
                    )
                    .unwrap();
                    db.execute(&format!(
                        "MATCH (m:M)-[e:KNOWS]->() MATCH (n:T) WHERE n.k {operator} {element} \
                         RETURN count(n)"
                    ))
                    .unwrap()
                    .scalar::<i64>()
                    .unwrap()
                })
                .collect();
            assert_eq!(counts, [expected; 2], "n.k {operator} {element}");
        }
    }
}
