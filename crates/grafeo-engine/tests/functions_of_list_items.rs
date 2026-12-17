//! A function of a node or an edge (`labels`, `type`, `id`, `properties`,
//! ...) gives the same for an item of a list as for the variable the list was
//! made of, however the list was made (`collect(x)`, `collect(DISTINCT x)`,
//! `[x]`) and however the item is reached (`xs[0]`, `head`, `last`, UNWIND or
//! FOR, a list comprehension). The list comes from a plain MATCH, or from a
//! column whose first thousands of rows are null. Each query runs in GQL and
//! Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main functions_of_list_items::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// More rows than a batch of 2048, none of which finds a city.
const HOMELESS: usize = 2100;
/// The people after them, each with a city.
const HOUSED: usize = 4;

const NODE_FUNCTIONS: &[&str] = &["labels", "id", "elementId", "properties", "keys"];
const EDGE_FUNCTIONS: &[&str] = &[
    "type",
    "id",
    "elementId",
    "properties",
    "keys",
    "startNode",
    "endNode",
];

/// `(:Person {i})`, the last of which `-[:LIVES_IN {i, name}]->
/// (:City:Place {i, name})`. A road has the id of a person, a city the id of
/// no road.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for query in [
        format!("UNWIND range(1, {HOMELESS}) AS i CREATE (:Person {{i: i}})"),
        format!(
            "UNWIND range({}, {}) AS i CREATE (:Person {{i: i}})-[:LIVES_IN {{i: i, name: 'road'}}]->\
             (:City:Place {{i: i, name: 'city'}})",
            HOMELESS + 1,
            HOMELESS + HOUSED
        ),
    ] {
        db.execute_language(&query, "cypher", None).unwrap();
    }
    db
}

/// The rows of `query`, by their first column.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    let mut rows = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
        .rows()
        .to_vec();
    rows.sort_by_key(|row| row[0].as_int64());
    rows
}

/// The calls of `functions` on `item`, as the items of a RETURN.
fn calls(functions: &[&str], item: &str) -> String {
    functions
        .iter()
        .map(|function| format!("{function}({item})"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The clauses that bind `x` to the elements `pattern` finds: at once, and
/// after a batch of rows in which it is null.
fn sources(pattern: &str) -> [String; 3] {
    let nulls = format!("UNWIND range(1, {HOMELESS}) AS n RETURN null AS x");
    [
        format!("MATCH {pattern}"),
        format!("CALL {{ {nulls} UNION ALL MATCH {pattern} RETURN x }}"),
        format!(
            "CALL {{ {nulls} UNION ALL MATCH {pattern} RETURN x }} WITH x ORDER BY x.i DESC LIMIT 100000"
        ),
    ]
}

/// The elements of `pattern`, read by `functions` through every list and
/// every way to an item, against the same functions of the variable itself.
fn items_read_as_their_variable(pattern: &str, functions: &[&str]) {
    let db = people();
    let mut wrong = Vec::new();
    for language in ["gql", "cypher"] {
        let plain = format!("MATCH {pattern} RETURN x.i AS i, {}", calls(functions, "x"));
        let expected = rows(&db, language, &plain);
        assert_eq!(expected.len(), HOUSED, "{language}: {plain}");
        for row in &expected {
            assert!(
                row.iter().all(|value| *value != Value::Null),
                "{language}: {plain}: {row:?}"
            );
        }
        let in_lists: Vec<Vec<Value>> = expected
            .iter()
            .map(|row| {
                let mut lists = vec![row[0].clone()];
                lists.extend(
                    row[1..]
                        .iter()
                        .map(|value| Value::List([value.clone()].into())),
                );
                lists
            })
            .collect();
        for source in sources(pattern) {
            for list in ["collect(x)", "collect(DISTINCT x)", "[x]"] {
                let lists = format!("{source} WITH x.i AS i, {list} AS xs WHERE i > 0");
                let mut ways: Vec<(String, &Vec<Vec<Value>>)> = ["xs[0]", "head(xs)", "last(xs)"]
                    .iter()
                    .map(|item| {
                        let read = format!("{lists} RETURN i, {}", calls(functions, item));
                        (read, &expected)
                    })
                    .collect();
                let unwound = calls(functions, "y");
                ways.push((
                    format!("{lists} UNWIND xs AS y RETURN i, {unwound}"),
                    &expected,
                ));
                if language == "gql" {
                    ways.push((
                        format!("{lists} FOR y IN xs RETURN i, {unwound}"),
                        &expected,
                    ));
                }
                let mapped: Vec<String> = functions
                    .iter()
                    .map(|function| format!("[y IN xs | {function}(y)]"))
                    .collect();
                ways.push((
                    format!("{lists} RETURN i, {}", mapped.join(", ")),
                    &in_lists,
                ));
                for (read, expected) in ways {
                    let found = rows(&db, language, &read);
                    for (column, function) in functions.iter().enumerate() {
                        let of = |rows: &[Vec<Value>]| -> Vec<Value> {
                            rows.iter().map(|row| row[column + 1].clone()).collect()
                        };
                        let (found, expected) = (of(&found), of(expected));
                        if found != expected {
                            wrong.push(format!(
                                "{language}: {function}: {read}\n  found {:?}, not {:?}",
                                found.first(),
                                expected.first()
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_function_of_a_node_in_a_list_gives_what_the_node_gives() {
    items_read_as_their_variable("(x:City)", NODE_FUNCTIONS);
}

#[test]
fn a_function_of_an_edge_in_a_list_gives_what_the_edge_gives() {
    items_read_as_their_variable("()-[x:LIVES_IN]->()", EDGE_FUNCTIONS);
}

/// `collect(DISTINCT x)` of values that are all different is the list
/// `collect(x)` gives: equal to it, to `[x]`, and the same to a write.
#[test]
fn a_distinct_collect_is_the_list_a_collect_gives() {
    let db = people();
    for language in ["gql", "cypher"] {
        for pattern in ["(x:City)", "()-[x:LIVES_IN]->()"] {
            let query = format!(
                "MATCH {pattern} WITH x.i AS i, x, collect(x) AS xs, collect(DISTINCT x) AS ys \
                 RETURN i, xs = ys, ys = [x], x IN ys, ys[0] = x, ys[0] = xs[0], ys IN [xs]"
            );
            for row in rows(&db, language, &query) {
                assert!(
                    row[1..].iter().all(|value| *value == Value::Bool(true)),
                    "{language}: {query}: {row:?}"
                );
            }
            let stored = |list: &str| {
                let write = format!(
                    "MATCH {pattern} WITH {list} AS xs MATCH (p:Person {{i: 1}}) SET p.xs = xs"
                );
                db.execute_language(&write, language, None)
                    .map_err(|error| error.error_code())
                    .map(|_| rows(&db, language, "MATCH (p:Person {i: 1}) RETURN 1, p.xs"))
            };
            assert_eq!(
                stored("collect(DISTINCT x)"),
                stored("collect(x)"),
                "{language}: {pattern}"
            );
        }
    }
}

/// A node or an edge from a column that starts with nulls is of its type, as
/// an item of a list too.
#[test]
fn an_element_after_a_batch_of_nulls_is_typed() {
    let db = people();
    for (pattern, kind) in [("(x:City)", "NODE"), ("()-[x:LIVES_IN]->()", "EDGE")] {
        for source in sources(pattern) {
            for item in ["x", "[x][0]", "head([x])"] {
                let query = format!(
                    "{source} WITH x WHERE x IS NOT NULL \
                     RETURN x.i, {item} IS TYPED {kind}, {item} IS TYPED INT64"
                );
                for row in rows(&db, "gql", &query) {
                    assert_eq!(row[1..], [Value::Bool(true), Value::Bool(false)], "{query}");
                }
            }
        }
    }
}
