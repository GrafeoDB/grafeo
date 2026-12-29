//! A variable, column, property or map key may be called `*` in backquotes. It is that name and
//! no more: until 0.6.5 the engine read it as all variables, all properties or the whole map, so
//! a statement could delete and write what it did not name.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main names_called_star::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::{PropertyKey, Value};
use grafeo_engine::GrafeoDB;

/// `{n}` is the name, in both languages.
const STATEMENTS: &[&str] = &[
    // A variable
    "MATCH ({n}:P) WHERE {n}.k > 2 DETACH DELETE {n}",
    "MATCH (x:P), ({n}:P {k: 2}) WITH * WHERE EXISTS { MATCH (x)-[:F]->({n}) } DETACH DELETE x",
    "MATCH (x:P), ({n}:P {k: 2}) CALL (x, {n}) { MATCH (x)-[:F]->({n}) RETURN 1 AS i } DETACH DELETE x",
    "MATCH ({n}:P), (y:P {k: 1}) CALL ({n}) { RETURN y.k AS i } RETURN i",
    "MATCH (x:P) CALL ({n}) { RETURN 1 AS i } RETURN i",
    "MATCH (x:P), ({n}:P {k: 2}) RETURN *",
    // A column
    "MATCH (a:P) WITH a, 1 AS {n} WITH DISTINCT {n} CREATE (:Z)",
    "MATCH (x:P) WITH x.k > 2 AS {n} RETURN DISTINCT {n}",
    "MATCH (x:P) WITH x.k > 2 AS {n}, x WITH {n} AS s RETURN DISTINCT s",
    "MATCH (x:P) WITH x.k > 2 AS {n}, count(*) AS c RETURN {n} AS s, c",
    "MATCH (x:P) RETURN x.k AS {n} ORDER BY {n} DESC LIMIT 2",
    "MATCH (x:P) RETURN x.k AS {n} UNION MATCH (x:P) RETURN x.k + 1 AS {n}",
    // A property
    "MATCH (x:P) SET x.{n} = 6",
    "MATCH (x:P) SET x.{n} = {k: 99}",
    "MATCH (x:P) SET x.{n} = {k: 99}, x.a = 8",
    "MATCH (x:P) SET x.a = 8, x.{n} = 6",
    "MATCH (x:P) SET x.{n} = null",
    "MATCH (x:P) REMOVE x.{n}",
    "MATCH ()-[r:F]->() SET r.{n} = {k: 99}",
    "MATCH ()-[r:F]->() SET r.{n} = null",
    "MATCH (x:P) SET x = {{n}: 6}",
    "MATCH (x:P) SET x += {{n}: {k: 99}}",
    "MATCH (x:P), (y:P {k: 1}) SET x += y",
    "MERGE (x:P {k: 1}) ON MATCH SET x.{n} = {k: 99}",
    "MERGE (x:P {k: 5}) ON CREATE SET x.{n} = {k: 99}",
    "MATCH (x:P {{n}: 5}) RETURN x.k AS k, x.{n} AS v",
    // A map key
    "RETURN {{n}: {b: 1}, c: 2} AS v",
    "RETURN {{n}: 3, c: 2} AS v",
    "MATCH (x:P) RETURN {{n}: x.k, c: 2} AS v",
];

/// Statements only Cypher has.
const CYPHER: &[&str] = &[
    "MATCH (x:P), ({n}:P {k: 2}) WHERE size([(x)-[:F]->({n}) | 1]) > 0 DETACH DELETE x",
    "MATCH (x:P), ({n}:P {k: 2}) CALL (*) { MATCH (x)-[:F]->({n}) RETURN 1 AS i } DETACH DELETE x",
    "MATCH (x:P) RETURN *, x.k AS {n}",
    "WITH 1 AS a, null AS {n} RETURN {n}",
    "WITH 1 AS a, 2 AS {n} RETURN {n} AS s",
    "MATCH (x:P) RETURN x {.{n}} AS v",
    "MATCH (x:P) RETURN x {.*, c: 2} AS v",
    "MATCH (x:P), ({n}:P {k: 2}) WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "MATCH (x:P), ({n}:P {k: 2}) WITH * WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "MATCH (x:P), ({n}:P {k: 2}) FOREACH (i IN [1] | SET x.z = 1) WITH * WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "MATCH (x:P), ({n}:P {k: 2}) FOREACH (i IN [1] | CREATE (x)-[:F]->({n}))",
    "MATCH (x:P), (m:P {k: 2}) FOREACH ({n} IN [m] | MERGE (x)-[:F]->({n}))",
    // A procedure's column beside a name that ends with its body or clause
    "CALL two() MATCH (x:P) WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "CALL two() MATCH (x:P) CALL (*) { WITH x WHERE (x)-[:F]->({n}) RETURN 1 AS i } DETACH DELETE x",
    "CALL two() MATCH (x:P) FOREACH (i IN [1] | SET x.z = 1) WITH * WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "CALL two() MATCH (x:P) FOREACH ({n} IN [1] | SET x.z = 1) WITH x MATCH (x) WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "CALL two() MATCH (x:P) CALL (*) { FOREACH ({n} IN [1] | SET x.z = 1) WITH x WHERE (x)-[:F]->({n}) RETURN 1 AS i } DETACH DELETE x",
    "CALL two() MATCH (x:P) CALL (*) { FOREACH ({n} IN [1] | SET x.z = 1) WITH x MATCH (x) WHERE (x)-[:F]->({n}) RETURN 1 AS i } DETACH DELETE x",
    "MATCH ({n}:P {k: 1}) CALL two() MATCH (x:P) WHERE (x)-[:F]->({n}) DETACH DELETE x",
    "MATCH ({n}:P {k: 1}) CALL two() DETACH DELETE {n}",
];

/// The rows of `statement` with `name` for `{n}`, or its error, and the graph after it; the name
/// itself is written as `{n}`.
fn outcome(language: &str, statement: &str, name: &str) -> (bool, String) {
    let db = GrafeoDB::new_in_memory();
    let with = |text: &str| text.replace("{n}", &format!("`{name}`"));
    for setup in [
        "INSERT (:P {k: 1, {n}: 5})-[:F {k: 1, {n}: 5}]->(:P {k: 2, {n}: 6})-[:F]->(:P {k: 3})",
        "CREATE PROCEDURE two() RETURNS ({n} NODE) AS { MATCH (m:P {k: 2}) RETURN m AS {n} }",
    ] {
        db.execute(&with(setup)).unwrap();
    }
    let result = db.execute_language(&with(statement), language, None);
    let ran = result.is_ok();
    let rows = match result {
        Ok(result) => format!("{:?} {:?}", result.columns, result.rows()),
        Err(error) => error.to_string(),
    };
    let after = |query| format!("{:?}", db.execute(query).unwrap().rows());
    let graph = [
        "MATCH (x) RETURN labels(x), properties(x) ORDER BY x.k, id(x)",
        "MATCH (a)-[r]->(b) RETURN a.k, b.k, properties(r) ORDER BY a.k, b.k, id(r)",
    ];
    let text = format!("{rows}\n  {}", graph.map(after).join(" "));
    let quoted = [
        format!("\"{name}\""),
        format!("'{name}'"),
        format!("`{name}`"),
    ];
    let text = quoted
        .iter()
        .fold(text, |text, name| text.replace(name, "{n}"));
    (ran, text)
}

/// Each statement does with the name `*` what it does with `#`, which stands at the same place in
/// the order of names.
#[test]
fn a_name_called_star_is_a_name() {
    let mut wrong = Vec::new();
    let cypher = STATEMENTS
        .iter()
        .chain(CYPHER)
        .map(|text| ("cypher", *text));
    for (language, statement) in STATEMENTS.iter().map(|text| ("gql", *text)).chain(cypher) {
        let (star, plain) = (
            outcome(language, statement, "*"),
            outcome(language, statement, "#"),
        );
        if star != plain {
            wrong.push(format!(
                "{language}: {statement}\n  {star:?}\n  not {plain:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// The comparison is with statements that run.
#[test]
fn the_statements_run_with_a_plain_name() {
    let refused = |language: &str, statements: &[&'static str]| -> Vec<&'static str> {
        let fails = |statement: &&str| !outcome(language, statement, "#").0;
        statements.iter().copied().filter(fails).collect()
    };
    let not_in_scope = [
        "MATCH ({n}:P), (y:P {k: 1}) CALL ({n}) { RETURN y.k AS i } RETURN i",
        "MATCH (x:P) CALL ({n}) { RETURN 1 AS i } RETURN i",
    ];
    assert_eq!(refused("cypher", STATEMENTS), not_in_scope);
    assert_eq!(refused("gql", STATEMENTS), not_in_scope);
    // The `WITH x` drops the column of the call
    let dropped = "CALL two() MATCH (x:P) FOREACH ({n} IN [1] | SET x.z = 1) WITH x MATCH (x) WHERE (x)-[:F]->({n}) DETACH DELETE x";
    assert_eq!(refused("cypher", CYPHER), [dropped]);
}

/// In the direct API, a property `*` of a map sets each entry, as it did; `update_nodes` stores
/// a field `*` of a row under its name.
#[test]
fn the_direct_api_takes_a_star_as_before() {
    let entries = || {
        Value::Map(
            [(PropertyKey::new("a"), Value::Int64(1))]
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>()
                .into(),
        )
    };
    let db = GrafeoDB::new_in_memory();
    let node = db
        .create_node_with_props(&["P"], [("k", Value::Int64(1))])
        .unwrap();
    db.set_node_property(node, "*", entries()).unwrap();
    let edge = db.create_edge(node, node, "F").unwrap();
    db.set_edge_property(edge, "*", entries()).unwrap();
    let row = HashMap::from([
        (PropertyKey::new("k"), Value::Int64(1)),
        (PropertyKey::new("*"), entries()),
    ]);
    db.update_nodes(&["P"], "k", vec![row]).unwrap();
    let rows = db
        .execute("MATCH (x)-[r]->() RETURN x.a, x.`*`, r.a, r.`*`")
        .unwrap();
    assert_eq!(
        rows.rows(),
        [vec![
            Value::Int64(1),
            entries(),
            Value::Int64(1),
            Value::Null
        ]]
    );
}
