//! A value where a pattern or a write needs a node or an edge. A variable
//! known to hold a value (bound by `WITH` or `LET`, or the item of a list,
//! written or passed as a parameter, none of whose items can be a node or an
//! edge) is refused before the statement runs (openCypher TCK Match1 [11],
//! VariableTypeConflict). A value found as the statement runs (an item of
//! `[n, 1]`) is refused as an operand of the wrong kind (GQLSTATUS 22G12),
//! never read as an id; a null matches nothing. Each query runs in GQL and
//! Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main values_where_elements_belong::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_common::utils::error::ErrorCode;
use grafeo_engine::GrafeoDB;

/// `(:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})-[:LIVES_IN]->
/// (:City {name: 'Amsterdam'})`: node ids 0 to 2 and edge ids 0 and 1, so an
/// integer read as an id would find one.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})\
         -[:LIVES_IN]->(:City {name: 'Amsterdam'})",
    )
    .unwrap();
    db
}

/// The rows of `query` in `language`, each value written out, or the
/// GQLSTATUS of its error.
fn outcome(
    db: &GrafeoDB,
    language: &str,
    query: &str,
    params: Option<HashMap<String, Value>>,
) -> Result<Vec<Vec<String>>, String> {
    db.execute_language(query, language, params)
        .map(|result| {
            result
                .rows()
                .iter()
                .map(|row| row.iter().map(|value| format!("{value:?}")).collect())
                .collect()
        })
        .map_err(|error| {
            grafeo_common::utils::gqlstatus::GqlStatus::from(&error)
                .as_str()
                .to_string()
        })
}

/// Asserts `query` is refused before it runs, as a variable that holds a
/// value where a node or an edge belongs.
fn assert_refused_statically(db: &GrafeoDB, language: &str, query: &str) {
    let error = db
        .execute_language(query, language, None)
        .expect_err(&format!("{language}: {query} should be refused"));
    assert_eq!(
        error.error_code(),
        ErrorCode::QuerySemantic,
        "{language}: {query}: {error}"
    );
    assert!(
        error.to_string().contains("holds a value"),
        "{language}: {query}: {error}"
    );
}

/// The values of openCypher TCK Match1 [11].
const TCK_VALUES: &[&str] = &[
    "true", "123", "123.4", "'foo'", "[]", "[10]", "{x: 1}", "{x: []}",
];

#[test]
fn a_value_bound_by_with_or_let_is_refused_where_a_node_or_edge_belongs() {
    let db = people();
    for value in TCK_VALUES {
        for pattern in ["(n)", "()-[n]->()"] {
            assert_refused_statically(
                &db,
                "gql",
                &format!("LET n = {value} MATCH {pattern} RETURN 1 AS one"),
            );
            assert_refused_statically(
                &db,
                "cypher",
                &format!("WITH {value} AS n MATCH {pattern} RETURN 1 AS one"),
            );
        }
    }
}

#[test]
fn an_unwound_value_is_refused_where_a_node_or_edge_belongs() {
    let db = people();
    let lists = TCK_VALUES
        .iter()
        .map(|value| format!("[{value}]"))
        .chain(["[1, 'a']".to_string(), "[0, null]".to_string()]);
    for list in lists {
        for language in ["gql", "cypher"] {
            for pattern in ["(n)-->(m)", "(m)-->(n)", "()-[n]->()"] {
                assert_refused_statically(
                    &db,
                    language,
                    &format!("UNWIND {list} AS n MATCH {pattern} RETURN 1 AS one"),
                );
            }
        }
        assert_refused_statically(
            &db,
            "cypher",
            &format!("UNWIND {list} AS n RETURN [(n)-->(m) | m] AS ms"),
        );
    }
}

/// An OPTIONAL MATCH runs once per row only from a variable that can hold a
/// value of any kind; one from a node joins, whatever else the row holds.
#[test]
fn an_optional_match_from_a_node_joins_beside_a_mixed_list() {
    fn operators(node: &grafeo_engine::database::OperatorProfile, names: &mut Vec<String>) {
        names.push(node.operator.clone());
        for child in &node.children {
            operators(child, names);
        }
    }
    let db = people();
    for (list, start, per_row) in [("[a, 1]", "a", false), ("[a, null]", "x", true)] {
        let query = format!(
            "PROFILE MATCH (a:Person) UNWIND {list} AS x \
             OPTIONAL MATCH ({start})-[:KNOWS]->(b) RETURN count(b) AS c"
        );
        let profile = db.execute(&query).unwrap().profile.unwrap();
        let mut names = Vec::new();
        operators(&profile.root, &mut names);
        assert_eq!(
            names.iter().any(|name| name == "CorrelatedSubplan"),
            per_row,
            "{query}: {names:?}"
        );
    }
}

#[test]
fn a_null_item_matches_nothing() {
    let db = people();
    for language in ["gql", "cypher"] {
        for query in [
            "UNWIND [null] AS n MATCH (n)-->(m) RETURN m.name AS name",
            "UNWIND [null] AS r MATCH ()-[r]->(m) RETURN m.name AS name",
        ] {
            assert_eq!(
                outcome(&db, language, query, None),
                Ok(Vec::new()),
                "{language}: {query}"
            );
        }
        let alix = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b)";
        for (query, name) in [
            (
                format!("{alix} UNWIND [a, null] AS n MATCH (n)-->(m) RETURN m.name AS name"),
                "Gus",
            ),
            // The node the pattern comes back to, and the edge it binds again
            (
                format!("{alix} UNWIND [b, null] AS n MATCH (m)-->(n) RETURN m.name AS name"),
                "Alix",
            ),
            (
                format!("{alix} UNWIND [r, null] AS e MATCH ()-[e]->(m) RETURN m.name AS name"),
                "Gus",
            ),
            (
                format!(
                    "{alix} UNWIND [r, null] AS e WITH b, e WHERE EXISTS {{ {} ()-[e]->() }} RETURN b.name AS name",
                    if language == "gql" { "MATCH" } else { "" }
                ),
                "Gus",
            ),
        ] {
            assert_eq!(
                outcome(&db, language, &query, None),
                Ok(vec![vec![format!("String(\"{name}\")")]]),
                "{language}: {query}"
            );
        }
    }
}

#[test]
fn a_value_beside_a_node_is_refused_when_its_row_is_matched() {
    let db = people();
    let alix = "MATCH (a:Person {name: 'Alix'})-[r:KNOWS]->(b)";
    let refused: &[(&str, String)] = &[
        (
            "gql",
            format!("{alix} UNWIND [a, 1] AS n MATCH (n)-->(m) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, 1] AS n MATCH (n)-->(m) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, 'a'] AS n MATCH (n)-->(m) RETURN m.name AS name"),
        ),
        // The node the pattern comes back to
        (
            "gql",
            format!("{alix} UNWIND [b, 0] AS n MATCH (m)-->(n) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [b, 0] AS n MATCH (m)-->(n) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, 1] AS n OPTIONAL MATCH (n)-->(m) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, 1] AS n RETURN [(n)-->(m) | m.name] AS names"),
        ),
        // The edge form: a value, and a node, where an edge belongs
        (
            "gql",
            format!("{alix} UNWIND [r, 1] AS e MATCH ()-[e]->(m) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [r, 1] AS e MATCH ()-[e]->(m) RETURN m.name AS name"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, r] AS e MATCH ()-[e]->(m) RETURN m.name AS name"),
        ),
        // A pattern that shares only the item with the row, joined on it
        (
            "gql",
            format!("{alix} UNWIND [r, 1] AS e WITH e WHERE EXISTS {{ MATCH ()-[e]->() }} RETURN 1 AS one"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [r, 1] AS e WITH e WHERE EXISTS {{ ()-[e]->() }} RETURN 1 AS one"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [r, 1] AS e WITH e WHERE NOT EXISTS {{ ()-[e]->() }} RETURN 1 AS one"),
        ),
        // A node where the edge of a pattern between two unnamed nodes belongs
        (
            "gql",
            format!("{alix} UNWIND [a, r, b] AS x WITH x WHERE x:Person AND EXISTS {{ ()-[x]->() }} RETURN 1 AS one"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, r, b] AS x WITH x WHERE x:Person AND EXISTS {{ ()-[x]->() }} RETURN 1 AS one"),
        ),
        (
            "gql",
            format!("{alix} UNWIND [a, r, b] AS x WITH x WHERE NOT EXISTS {{ ()-[x]->() }} RETURN 1 AS one"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, r, b] AS x WITH x WHERE NOT EXISTS {{ ()-[x]->() }} RETURN 1 AS one"),
        ),
        (
            "cypher",
            format!("{alix} UNWIND [a, r, b] AS x WITH x WHERE COUNT {{ ()-[x]->() }} = 0 RETURN 1 AS one"),
        ),
        // Only the statement's run tells that a stored list holds no edge
        (
            "gql",
            "LET l = [0] UNWIND tail([0] || l) AS e OPTIONAL MATCH ()-[e]->(m) RETURN m.name AS name"
                .to_string(),
        ),
        (
            "cypher",
            "WITH [0] AS l UNWIND tail([0] + l) AS e OPTIONAL MATCH ()-[e]->(m) RETURN m.name AS name"
                .to_string(),
        ),
    ];
    for (language, query) in refused {
        assert_eq!(
            outcome(&db, language, query, None),
            Err("22G12".to_string()),
            "{language}: {query}"
        );
    }
}

/// A parameter is filled in before the statement is checked, so a list of
/// values passed as `$xs` is refused as the same list written in the
/// statement is; a list of nulls matches nothing.
#[test]
fn a_parameter_list_is_refused_as_its_written_list_is() {
    let db = people();
    let params = |items: Vec<Value>| {
        Some(HashMap::from([(
            "xs".to_string(),
            Value::List(items.into()),
        )]))
    };
    for language in ["gql", "cypher"] {
        for query in [
            "UNWIND $xs AS n MATCH (n)-->(m) RETURN m.name AS name",
            "UNWIND $xs AS n MATCH ()-[n]->(m) RETURN m.name AS name",
        ] {
            for items in [vec![Value::Int64(0)], vec![Value::String("a".into())]] {
                let error = db
                    .execute_language(query, language, params(items.clone()))
                    .expect_err(&format!("{language}: {query} with {items:?}"));
                assert_eq!(
                    error.error_code(),
                    ErrorCode::QuerySemantic,
                    "{language}: {query} with {items:?}: {error}"
                );
            }
            assert_eq!(
                outcome(&db, language, query, params(vec![Value::Null])),
                Ok(Vec::new()),
                "{language}: {query} with null"
            );
        }
    }
}

/// [`people`] and Vincent, a person with no edges, so a DELETE of him needs
/// no DETACH.
fn people_and_vincent() -> GrafeoDB {
    let db = people();
    db.execute("INSERT (:Person {name: 'Vincent'})").unwrap();
    db
}

/// Every node with its labels and properties, and its outgoing edges.
fn graph(db: &GrafeoDB) -> Vec<Vec<String>> {
    let mut rows = outcome(
        db,
        "cypher",
        "MATCH (n) OPTIONAL MATCH (n)-[e]->(m) \
         RETURN labels(n) AS l, properties(n) AS p, type(e) AS t, properties(e) AS q, m.name AS m",
        None,
    )
    .unwrap();
    rows.sort();
    rows
}

/// A write to an integer where a node or an edge belongs is refused as an
/// operand of the wrong kind (22G12), and the statement writes nothing: the
/// integer is never read as the id of node 0 or edge 0. A MERGE from a
/// variable known to hold a value is refused before it runs, as a MATCH is
/// (42000).
#[test]
fn a_write_to_a_value_is_refused_and_writes_nothing() {
    let writes = [
        ("SET x:Tagged", "22G12"),
        ("SET x.p = 1", "22G12"),
        ("SET x += {p: 1}", "22G12"),
        ("REMOVE x:Person", "22G12"),
        ("REMOVE x.name", "22G12"),
        ("DELETE x", "22G12"),
        ("DETACH DELETE x", "22G12"),
        ("MERGE (x)-[:VISITS]->(c)", "42000"),
        ("CREATE (x)-[:VISITS]->(c)", "22G12"),
    ];
    let params = Some(HashMap::from([(
        "xs".to_string(),
        Value::List(vec![Value::Int64(0)].into()),
    )]));
    for (write, from_a_value) in writes {
        // The node first, so a row is written before the value's row
        for (source, status) in [
            (
                "MATCH (c:City) MATCH (a:Person {name: 'Vincent'}) UNWIND [a, 0] AS x",
                "22G12",
            ),
            ("MATCH (c:City) UNWIND $xs AS x", from_a_value),
        ] {
            let db = people_and_vincent();
            let before = graph(&db);
            let query = format!("{source} {write}");
            assert_eq!(
                outcome(&db, "cypher", &query, params.clone()),
                Err(status.to_string()),
                "{query}"
            );
            assert_eq!(graph(&db), before, "{query}");
        }
    }
    let gql_writes = [
        "SET x:Tagged",
        "SET x.p = 1",
        "REMOVE x.name",
        "DETACH DELETE x",
    ];
    for write in gql_writes {
        let db = people_and_vincent();
        let before = graph(&db);
        let query = format!("MATCH (a:Person {{name: 'Vincent'}}) UNWIND [a, 0] AS x {write}");
        assert_eq!(
            outcome(&db, "gql", &query, None),
            Err("22G12".to_string()),
            "{query}"
        );
        assert_eq!(graph(&db), before, "{query}");
    }
}

/// The refusal names what it found: an edge where a node belongs, or a node
/// where an edge belongs, not the integer its id is.
#[test]
fn the_refusal_names_the_kind_of_what_it_found() {
    let db = people();
    for (query, found) in [
        (
            "MATCH ()-[r:KNOWS]->() WITH {k: r} AS m WITH m.k AS x \
             WHERE EXISTS { MATCH (c:Person)-[]->(x) } RETURN x",
            "EDGE",
        ),
        (
            "MATCH ()-[r:KNOWS]->() WITH {k: r} AS m WITH m.k AS x MATCH (x)-->(y) RETURN y",
            "EDGE",
        ),
        (
            "MATCH (n:City) WITH {k: n} AS m WITH m.k AS x MATCH ()-[x]->(y) RETURN y",
            "NODE",
        ),
        (
            "MATCH (n:City) WITH {k: 1} AS m WITH m.k AS x MATCH (x)-->(y) RETURN y",
            "INT64",
        ),
    ] {
        for language in ["gql", "cypher"] {
            let error = db
                .execute_language(query, language, None)
                .expect_err(&format!("{language}: {query}"))
                .to_string();
            assert!(
                error.contains(&format!("not a value of type {found}")),
                "{language}: {query}: {error}"
            );
        }
    }
}

/// Two collected lists joined, `collect(r) + collect(b)`, hold an edge and a
/// node, where the edge `r` has the id of the node `a`: a write to an item
/// writes to `r` and `b`, as a write to the variables does, and not to `a`.
#[test]
fn a_write_to_an_item_of_two_joined_collects_writes_to_the_elements() {
    let path = "MATCH (a:Person)-[r:KNOWS]->(b)-[s:LIVES_IN]->(c)";
    for language in ["gql", "cypher"] {
        for (write, plain) in [
            ("SET x.seen = 1", "SET r.seen = 1, b.seen = 1"),
            ("DETACH DELETE x", "DETACH DELETE r, b"),
        ] {
            let expected = people();
            outcome(&expected, language, &format!("{path} {plain}"), None).unwrap();
            for collect in ["collect(r) + collect(b)", "collect(b) + collect(r)"] {
                let db = people();
                let query = format!("{path} WITH {collect} AS xs UNWIND xs AS x {write}");
                outcome(&db, language, &query, None).unwrap();
                assert_eq!(graph(&db), graph(&expected), "{language}: {query}");
            }
        }
    }
}

/// Gremlin: the unfolded values of a property are no vertices, though each is
/// the id of one: a step that walks from them or writes to them is refused,
/// before the traversal runs or as it runs, and writes nothing.
#[cfg(feature = "gremlin")]
#[test]
fn a_gremlin_step_on_an_unfolded_value_is_refused() {
    let db = people();
    db.execute("MATCH (n) SET n.k = id(n)").unwrap();
    let before = graph(&db);
    for step in [
        "out()",
        "in()",
        "both()",
        "outE()",
        "inE()",
        "bothE()",
        "property('seen', 1)",
        "drop()",
    ] {
        let traversal = format!("g.V().values('k').fold().unfold().{step}");
        let status = outcome(&db, "gremlin", &traversal, None).expect_err(&traversal);
        assert!(
            ["22G12", "42000"].contains(&status.as_str()),
            "{traversal}: {status}"
        );
        assert_eq!(graph(&db), before, "{traversal}");
    }
}
