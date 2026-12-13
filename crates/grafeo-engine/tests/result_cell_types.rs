//! Every cell of a result has the type it was built with, and that type says
//! where its nodes and edges are, inside lists, maps and paths too: a value is
//! a node exactly where its type says `Node`. A map that only looks like a
//! node (`{_id: 1, _labels: []}`) is a map, and an edge with a property named
//! `_labels` is an edge. Readers used to guess from the keys of the map.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main result_cell_types::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::{LogicalType, PropertyKey, Value};
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::database::QueryResult;
use grafeo_engine::{Config, GrafeoDB};

/// `(:A {n: 1})-[:K {w: 1}]->(:B {n: 2})`, and the same with n 3, 4 and w 2,
/// and n 5, 6 and w 3.
fn three_edges() -> GrafeoDB {
    let db = GrafeoDB::with_config(Config::in_memory()).unwrap();
    for (a, w, b) in [(1, 1, 2), (3, 2, 4), (5, 3, 6)] {
        db.execute(&format!(
            "INSERT (:A {{n: {a}}})-[:K {{w: {w}}}]->(:B {{n: {b}}})"
        ))
        .unwrap();
    }
    db
}

fn key<'a>(map: &'a std::collections::BTreeMap<PropertyKey, Value>, name: &str) -> &'a Value {
    map.get(&PropertyKey::new(name)).unwrap_or(&Value::Null)
}

/// The nodes and edges in `value` where its type `ty` says they are (the
/// reading rule), as `n=1` for a node and `w=1` for an edge.
fn by_type(value: &Value, ty: &LogicalType, found: &mut Vec<String>) {
    match (ty, value) {
        (LogicalType::Node, Value::Map(map)) => found.push(format!("n={:?}", key(map, "n"))),
        (LogicalType::Edge, Value::Map(map)) => found.push(format!("w={:?}", key(map, "w"))),
        (LogicalType::List(item), Value::List(items)) => {
            for value in items.iter() {
                by_type(value, item, found);
            }
        }
        (LogicalType::Tuple(types), Value::List(items)) => {
            for (value, ty) in items.iter().zip(types) {
                by_type(value, ty, found);
            }
        }
        (LogicalType::Struct(fields), Value::Map(map)) => {
            for (name, ty) in fields {
                by_type(key(map, name), ty, found);
            }
        }
        (LogicalType::Map { value: item, .. }, Value::Map(map)) => {
            for value in map.values() {
                by_type(value, item, found);
            }
        }
        (LogicalType::Path, Value::Path { nodes, edges }) => {
            for node in nodes.iter() {
                by_type(node, &LogicalType::Node, found);
            }
            for edge in edges.iter() {
                by_type(edge, &LogicalType::Edge, found);
            }
        }
        _ => {}
    }
}

/// The nodes and edges in `value` by the shape of its maps (the old rule):
/// a map with `_id` and `_labels` is a node, one with `_id` and `_type` an
/// edge, and the values of any other map are searched.
fn by_shape(value: &Value, found: &mut Vec<String>) {
    match value {
        Value::Map(map) => match (key(map, "_id"), key(map, "_labels"), key(map, "_type")) {
            (Value::Int64(_), Value::List(_), _) => found.push(format!("n={:?}", key(map, "n"))),
            (Value::Int64(_), _, Value::String(_)) => {
                found.push(format!("w={:?}", key(map, "w")));
            }
            _ => map.values().for_each(|value| by_shape(value, found)),
        },
        Value::List(items) => items.iter().for_each(|value| by_shape(value, found)),
        Value::Path { nodes, edges } => {
            nodes
                .iter()
                .chain(edges.iter())
                .for_each(|value| by_shape(value, found));
        }
        _ => {}
    }
}

/// Per row, the nodes and edges every cell holds by its type.
fn typed(result: &QueryResult) -> Vec<Vec<String>> {
    result
        .rows()
        .iter()
        .enumerate()
        .map(|(row, values)| {
            let mut found = Vec::new();
            for (column, value) in values.iter().enumerate() {
                by_type(value, result.cell_type(row, column), &mut found);
            }
            found.sort();
            found
        })
        .collect()
}

/// Per row, the nodes and edges every cell holds by the shape of its maps.
fn shaped(result: &QueryResult) -> Vec<Vec<String>> {
    result
        .rows()
        .iter()
        .map(|values| {
            let mut found = Vec::new();
            for value in values {
                by_shape(value, &mut found);
            }
            found.sort();
            found
        })
        .collect()
}

fn run(db: &GrafeoDB, language: &str, query: &str) -> QueryResult {
    match language {
        "gql" => db.execute(query),
        "cypher" => db.execute_cypher(query),
        other => panic!("unknown language {other}"),
    }
    .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
}

/// Queries that return real nodes and edges, alone and inside lists, maps and
/// paths, through ordering, cuts, deduplication and set operations: the typed
/// rule finds what the shape rule finds, and finds something in every row.
#[test]
fn the_types_find_every_returned_node_and_edge() {
    let db = three_edges();
    let queries = [
        "MATCH (a:A) RETURN a",
        "MATCH (a)-[r]->(b) RETURN r",
        "MATCH (a)-[r]->(b) RETURN a, r, b",
        "MATCH (a)-[r]->(b) RETURN [a, 1, r] AS l",
        "MATCH (a)-[r]->(b) RETURN {k: a, e: r, x: 1} AS m",
        "MATCH (a)-[r]->(b) RETURN [{k: a}] AS l",
        "MATCH p = (a)-[r]->(b) RETURN p",
        "MATCH p = (a)-[r]->(b) RETURN nodes(p) AS ns, relationships(p) AS rs",
        "MATCH (a:A) RETURN collect(a) AS all",
        "MATCH (a)-[r]->(b) RETURN collect(r) AS all",
        "MATCH (a)-[r*1..1]->(b) RETURN r",
        "MATCH (a)-[r]->(b) RETURN r ORDER BY r.w DESC LIMIT 2",
        "MATCH (a)-[r]->(b) RETURN DISTINCT a ORDER BY a.n SKIP 1",
        "MATCH (a:A) RETURN a AS x UNION ALL MATCH (b:B) RETURN b AS x",
    ];
    for language in ["gql", "cypher"] {
        for query in queries {
            let result = run(&db, language, query);
            let typed = typed(&result);
            assert!(
                !typed.is_empty() && typed.iter().all(|row| !row.is_empty()),
                "{language}: {query}: {typed:?}"
            );
            assert_eq!(typed, shaped(&result), "{language}: {query}");
        }
    }
}

/// A map that looks like a node or an edge is a map: only the real node next
/// to it is one.
#[test]
fn a_map_shaped_like_a_node_is_a_map() {
    let db = three_edges();
    for (query, expected) in [
        ("RETURN {_id: 1, _labels: []} AS m", vec![]),
        (
            "RETURN {_id: 1, _type: 'K', _source: 1, _target: 2} AS m",
            vec![],
        ),
        (
            "MATCH (a:A {n: 1}) RETURN [a, {_id: 9, _labels: ['A'], n: 9}] AS l",
            vec!["n=Int64(1)".to_string()],
        ),
        (
            "MATCH (a:A {n: 1}) RETURN {real: a, fake: {_id: 9, _labels: [], n: 9}} AS m",
            vec!["n=Int64(1)".to_string()],
        ),
    ] {
        for language in ["gql", "cypher"] {
            let result = run(&db, language, query);
            assert_eq!(
                typed(&result),
                std::slice::from_ref(&expected),
                "{language}: {query}"
            );
        }
    }
}

/// An edge with a property named `_labels` is an edge (the shape rule took it
/// for a node), and a node with a property named `_type` is a node; both keep
/// the property.
#[test]
fn structural_names_of_the_other_kind_stay_properties() {
    let db = GrafeoDB::with_config(Config::in_memory()).unwrap();
    db.execute("INSERT (:A {n: 1, _type: 'x'})-[:K {w: 7, _labels: ['L']}]->(:B {n: 2})")
        .unwrap();
    let result = run(&db, "gql", "MATCH (a:A)-[r]->(b) RETURN a, r");
    assert_eq!(typed(&result), [vec!["n=Int64(1)", "w=Int64(7)"]]);
    let row = &result.rows()[0];
    let (Value::Map(node), Value::Map(edge)) = (&row[0], &row[1]) else {
        panic!("{row:?}");
    };
    assert_eq!(key(node, "_type"), &Value::from("x"));
    assert_eq!(
        key(edge, "_labels"),
        &Value::List(vec![Value::from("L")].into())
    );
}

/// A set operation whose branches return nodes in one and edges in the other
/// gives each row the type of its own branch.
#[test]
fn each_branch_of_a_union_keeps_its_types() {
    let db = three_edges();
    for language in ["gql", "cypher"] {
        let result = run(
            &db,
            language,
            "MATCH (a:A) RETURN a AS x UNION ALL MATCH ()-[r]->() RETURN r AS x",
        );
        let kinds: Vec<&LogicalType> = (0..result.row_count())
            .map(|row| result.cell_type(row, 0))
            .collect();
        assert_eq!(kinds.len(), 6, "{language}");
        assert!(
            kinds[..3].iter().all(|ty| **ty == LogicalType::Node),
            "{language}: {kinds:?}"
        );
        assert!(
            kinds[3..].iter().all(|ty| **ty == LogicalType::Edge),
            "{language}: {kinds:?}"
        );
    }
}

/// The nodes of a path read in an expression carry the node's id under `_id`
/// and its labels under `_labels`, also when a property has that name: the
/// structural keys win everywhere, as for a returned node (#254). A property
/// read (`a._id`) still reads the property.
#[test]
fn path_nodes_keep_their_id_over_a_property_of_that_name() {
    let db = GrafeoDB::with_config(Config::in_memory()).unwrap();
    db.execute("INSERT (:A {n: 1, _id: 'prop'})-[:K]->(:B {n: 2})")
        .unwrap();
    let id = run(&db, "gql", "MATCH (a:A) RETURN id(a) AS id").rows()[0][0].clone();
    for (language, query) in [
        ("gql", "MATCH p = (a:A)-[]->() RETURN nodes(p)[0] AS first"),
        ("cypher", "MATCH p = (a:A)-->() RETURN nodes(p)[0] AS first"),
    ] {
        let result = run(&db, language, query);
        let Value::Map(first) = &result.rows()[0][0] else {
            panic!("{language}: {query}: {:?}", result.rows());
        };
        assert_eq!(key(first, "_id"), &id, "{language}: {query}");
        assert_eq!(typed(&result), [vec!["n=Int64(1)"]], "{language}: {query}");
    }
    let property = run(&db, "gql", "MATCH (a:A) RETURN a._id AS v");
    assert_eq!(property.rows()[0][0], Value::from("prop"));
}

/// An expression that builds a value from typed parts has the type it builds:
/// a list comprehension the list of what its projection gives (with its
/// variable an item of its list), `CASE` and `coalesce` what all their
/// results give (a null result aside), `+` of lists the list both sides make,
/// and `reduce` what its accumulator keeps through every step. Each gave
/// `Any`, so its nodes and edges came back as maps (or, from a list
/// comprehension over `nodes(p)`, as their ids).
#[test]
fn expressions_built_from_typed_parts_keep_their_types() {
    let db = three_edges();
    for query in [
        "MATCH (a:A) WITH collect(a) AS l RETURN [x IN l | x] AS m",
        "MATCH (a:A) RETURN [x IN collect(a) | x] AS m",
        "MATCH p = (a)-[r]->(b) WITH collect(p) AS ps RETURN [x IN ps | head(nodes(x))] AS m",
        "MATCH p = (a)-[r]->(b) RETURN [x IN nodes(p) | x][0] AS m",
        "MATCH p = (a)-[r]->(b) RETURN [x IN relationships(p) WHERE x.w > 0] AS m",
        "MATCH (a)-[r]->(b) RETURN [x IN range(1, 2) | a] AS m",
        "MATCH (a)-[r]->(b) RETURN [x IN [a, b] | {node: x}] AS m",
        "MATCH (a)-[r]->(b) RETURN last([x IN [a, b] | x]) AS m",
        "MATCH (a)-[r]->(b) RETURN [x IN [a, b] | x][0..1] AS m",
        "MATCH (a)-[r]->(b) RETURN CASE WHEN a.n > 2 THEN a ELSE b END AS m",
        "MATCH (a)-[r]->(b) RETURN CASE a.n WHEN 100 THEN null ELSE r END AS m",
        "MATCH (a)-[r]->(b) RETURN coalesce(null, a) AS m",
        "MATCH p = (a)-[r]->(b) RETURN nodes(p) + [a] AS m",
        "MATCH p = (a)-[r]->(b) RETURN [] + relationships(p) AS m",
        "MATCH p = (a)-[r]->(b) RETURN reduce(acc = [], x IN nodes(p) | acc + [x]) AS m",
        "MATCH (a)-[r]->(b) RETURN reduce(acc = a, x IN [1] | acc) AS m",
    ] {
        for language in ["gql", "cypher"] {
            let result = run(&db, language, query);
            let typed = typed(&result);
            assert!(
                !typed.is_empty() && typed.iter().all(|row| !row.is_empty()),
                "{language}: {query}: {typed:?} {:?}",
                result.rows()
            );
            assert_eq!(typed, shaped(&result), "{language}: {query}");
        }
    }
}

/// GQL's list concatenation `||` builds what `+` builds, with the same types:
/// a list of nodes or edges, with an empty side, a list of mixed items (of a
/// fixed length, or typed per row) and what `reduce` collects with it. `||`
/// gave the ids.
#[test]
fn a_list_concatenation_keeps_its_nodes_and_edges() {
    let db = three_edges();
    // The rows in an order the two languages share.
    let sorted = |result: &QueryResult| {
        let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
        rows.sort();
        rows
    };
    let sorted_typed = |result: &QueryResult| {
        let mut rows = typed(result);
        rows.sort();
        rows
    };
    for concatenation in [
        "MATCH p = (a)-[r]->(b) RETURN nodes(p) || [a] AS m",
        "MATCH p = (a)-[r]->(b) RETURN [] || relationships(p) AS m",
        "MATCH p = (a)-[r]->(b) RETURN relationships(p) || [] AS m",
        "MATCH (a)-[r]->(b) RETURN [a] || [b] AS m",
        "MATCH (a)-[r]->(b) RETURN [a] || [1] AS m",
        "MATCH (a)-[r]->(b) RETURN [1, 2] || [r] AS m",
        "MATCH p = (a)-[r]->(b) RETURN nodes(p) || [1] AS m",
        "MATCH p = (a)-[r]->(b) RETURN [1] || relationships(p) AS m",
        "MATCH p = (a)-[r]->(b) RETURN reduce(acc = [], x IN nodes(p) | acc || [x]) AS m",
    ] {
        let concatenated = run(&db, "gql", concatenation);
        let typed_rows = typed(&concatenated);
        assert!(
            typed_rows.len() == 3 && typed_rows.iter().all(|row| !row.is_empty()),
            "{concatenation}: {typed_rows:?} {:?}",
            concatenated.rows()
        );
        assert_eq!(typed_rows, shaped(&concatenated), "{concatenation}");
        let added = run(&db, "cypher", &concatenation.replace(" || ", " + "));
        assert_eq!(sorted(&concatenated), sorted(&added), "{concatenation}");
        assert_eq!(
            sorted_typed(&concatenated),
            sorted_typed(&added),
            "{concatenation}"
        );
    }
}

/// A join of lists whose lengths the query fixes (list literals, and joins of
/// them) holds each item as the side it came from holds it, also in a chain
/// and with a side of mixed items, for `||` and `+` alike: each gave the ids
/// of the nodes and edges in a side of mixed items.
#[test]
fn a_join_of_fixed_lists_keeps_its_nodes_and_edges() {
    let db = three_edges();
    for (concatenation, per_row) in [
        ("MATCH (a)-[r]->(b) RETURN [a] || [1] || [r] AS m", 2),
        ("MATCH (a)-[r]->(b) RETURN [1] || ([a] || [r]) AS m", 2),
        ("MATCH (a)-[r]->(b) RETURN [a, 1] || [2] AS m", 1),
        ("MATCH (a)-[r]->(b) RETURN [a, 1] || [r, b] AS m", 3),
        (
            "MATCH (a)-[r]->(b) RETURN [a] || [1] || [r] || [b, 2] AS m",
            3,
        ),
    ] {
        let plus = concatenation.replace(" || ", " + ");
        for (language, query) in [
            ("gql", concatenation),
            ("gql", plus.as_str()),
            ("cypher", plus.as_str()),
        ] {
            let result = run(&db, language, query);
            let typed_rows = typed(&result);
            assert!(
                typed_rows.len() == 3 && typed_rows.iter().all(|row| row.len() == per_row),
                "{language}: {query}: {typed_rows:?} {:?}",
                result.rows()
            );
            assert_eq!(typed_rows, shaped(&result), "{language}: {query}");
        }
    }
}

/// A strict expected failure that pins what happens instead: `observed`
/// must be `wrong`, the outcome until `issue` fixes it. When it is `right`
/// the test fails so the mark is removed, and so does any other outcome.
fn xfail<T: PartialEq + std::fmt::Debug>(spec: &str, issue: &str, observed: T, right: T, wrong: T) {
    assert_ne!(
        observed, right,
        "XPASS: {spec} ({issue}) holds now; remove the xfail"
    );
    assert_eq!(
        observed, wrong,
        "{spec} ({issue}): neither the known outcome nor the right one"
    );
}

fn list(items: impl IntoIterator<Item = Value>) -> Value {
    Value::List(items.into_iter().collect::<Vec<_>>().into())
}

/// Each item a chain of list joins takes from a node or an edge is that node
/// or edge as `RETURN a` and `RETURN r` give it, for GQL's `||` and for `+`
/// in GQL and Cypher: in a chain, nested on both sides, with an empty list
/// inside, and read through a literal index. A null side makes the join
/// null in GQL, and Cypher's `+` keeps it as an item.
#[test]
fn a_chain_of_joins_gives_the_node_and_edge_values() {
    let db = three_edges();
    // (the join with `{op}` for its operator, what it gives in Cypher or not,
    // from a, r and b)
    type Expected = fn(bool, &Value, &Value, &Value) -> Value;
    let cases: [(&str, Expected); 7] = [
        ("[a] {op} [1] {op} [r]", |_, a, r, _| {
            list([a.clone(), Value::Int64(1), r.clone()])
        }),
        ("([a] {op} [1]) {op} ([2] {op} [r])", |_, a, r, _| {
            list([a.clone(), Value::Int64(1), Value::Int64(2), r.clone()])
        }),
        ("[a] {op} [] {op} [r]", |_, a, r, _| {
            list([a.clone(), r.clone()])
        }),
        ("[] {op} [a, 1] {op} []", |_, a, _, _| {
            list([a.clone(), Value::Int64(1)])
        }),
        ("[a, 1] {op} [r, b]", |_, a, r, b| {
            list([a.clone(), Value::Int64(1), r.clone(), b.clone()])
        }),
        ("([a] {op} [1] {op} [r])[2]", |_, _, r, _| r.clone()),
        ("[a] {op} null {op} [r]", |cypher, a, r, _| {
            if cypher {
                list([a.clone(), Value::Null, r.clone()])
            } else {
                Value::Null
            }
        }),
    ];
    for (join, expected) in cases {
        for (language, op) in [("gql", "||"), ("gql", "+"), ("cypher", "+")] {
            let query = format!(
                "MATCH (a)-[r]->(b) RETURN {} AS m, a, r, b",
                join.replace("{op}", op)
            );
            let result = run(&db, language, &query);
            assert_eq!(result.row_count(), 3, "{language}: {query}");
            for row in result.rows() {
                assert_eq!(
                    row[0],
                    expected(language == "cypher", &row[1], &row[2], &row[3]),
                    "{language}: {query}"
                );
            }
        }
    }
}

/// GQL's `+` appends no value to a list (openCypher's `+` does): a chain that
/// adds a number or a node gives what the same chain of plain values gives
/// (a null or the same error, of the same type), not a list with the node in
/// it.
#[test]
fn gql_plus_appends_no_value_to_a_list_in_a_chain() {
    let db = three_edges();
    // Each row's value and cell type, or the error's status.
    let outcome = |query: String| match db.execute(&query) {
        Ok(result) => Ok((0..result.row_count())
            .map(|row| {
                (
                    result.rows()[row][0].clone(),
                    result.cell_type(row, 0).clone(),
                )
            })
            .collect::<Vec<_>>()),
        Err(error) => Err(GqlStatus::from(&error).as_str().to_string()),
    };
    for (join, plain) in [
        ("[a] + 1 + [r]", "[a.n] + 1 + [r.w]"),
        ("[a] + b + [r]", "[a.n] + b.n + [r.w]"),
    ] {
        let joined = outcome(format!("MATCH (a)-[r]->(b) RETURN {join} AS m"));
        if let Ok(rows) = &joined {
            assert!(
                rows.len() == 3 && rows.iter().all(|(value, _)| value.is_null()),
                "{join}: {rows:?}"
            );
        }
        assert_eq!(
            joined,
            outcome(format!("MATCH (a)-[r]->(b) RETURN {plain} AS m")),
            "{join}"
        );
    }
}

/// A chain whose first join has a side of a length known only when the query
/// runs and items of another kind gives the nodes of that side as values, but
/// not typed as nodes: the per-row type of a join has one boundary, so only
/// the items after it (the edge) have their kind.
#[test]
fn a_chain_with_a_side_of_run_time_length_gives_its_nodes() {
    let db = three_edges();
    for (language, op) in [("gql", "||"), ("cypher", "+")] {
        let join = format!("nodes(p) {op} [1] {op} [r]");
        let result = run(
            &db,
            language,
            &format!("MATCH p = (a)-[r]->(b) RETURN {join} AS m, a, b, r"),
        );
        for row in result.rows() {
            let right = list([
                row[1].clone(),
                row[2].clone(),
                Value::Int64(1),
                row[3].clone(),
            ]);
            assert_eq!(row[0], right, "{language}: {join}");
        }
        let alone = run(
            &db,
            language,
            &format!("MATCH p = (a)-[r]->(b) RETURN {join} AS m"),
        );
        let shapes = shaped(&alone);
        let edges_only = shapes
            .iter()
            .map(|row| {
                row.iter()
                    .filter(|found| found.starts_with("w="))
                    .cloned()
                    .collect()
            })
            .collect();
        xfail(
            "a node built into a value is the node (typed result values)",
            "fix in 0.6.4",
            typed(&alone),
            shapes,
            edges_only,
        );
    }
}

/// A list comprehension's variable is what its list holds, also when it has
/// the name of a node column, and a projection that reads no node gives no
/// node.
#[test]
fn a_comprehension_over_plain_values_holds_no_node() {
    let db = three_edges();
    for query in [
        "MATCH (a:A) RETURN [a IN [1, 2] | a] AS m",
        "MATCH (a:A) RETURN [x IN [a] | x.n] AS m",
        "UNWIND [1, 2] AS i RETURN [x IN [i] | x] AS m",
        "MATCH (a:A) RETURN reduce(s = 0, x IN [a] | s + x.n) AS m",
        // The inner `x` hides the outer one, which is a node.
        "MATCH (a:A) RETURN [x IN [a] | [x IN [1] | x]] AS m",
    ] {
        for language in ["gql", "cypher"] {
            let result = run(&db, language, query);
            for row in 0..result.row_count() {
                for column in 0..result.columns.len() {
                    let ty = result.cell_type(row, column);
                    assert!(!holds_node_or_edge(ty), "{language}: {query}: {ty:?}");
                }
            }
        }
    }
}

/// Whether a cell of type `ty` holds a node or an edge somewhere inside.
fn holds_node_or_edge(ty: &LogicalType) -> bool {
    match ty {
        LogicalType::Node | LogicalType::Edge | LogicalType::Path => true,
        LogicalType::List(item) | LogicalType::Map { value: item, .. } => holds_node_or_edge(item),
        LogicalType::Tuple(items) => items.iter().any(holds_node_or_edge),
        LogicalType::Struct(fields) => fields.iter().any(|(_, field)| holds_node_or_edge(field)),
        _ => false,
    }
}

/// A node or edge taken from a list comprehension, by index or by `UNWIND`,
/// is the node or edge, not its id.
#[test]
fn an_entity_taken_from_a_list_comprehension_is_the_entity() {
    let db = three_edges();
    for language in ["gql", "cypher"] {
        for query in [
            "MATCH p = (a)-[r]->(b) RETURN [x IN nodes(p) | x][0] AS m",
            "MATCH p = (a)-[r]->(b) RETURN [x IN relationships(p) | x][0] AS m",
            "MATCH p = (a)-[r]->(b) UNWIND [x IN nodes(p) | x] AS y RETURN y",
            "MATCH p = (a)-[r]->(b) UNWIND [x IN relationships(p) | x] AS y RETURN y",
        ] {
            let result = run(&db, language, query);
            let typed = typed(&result);
            assert!(
                !typed.is_empty() && typed.iter().all(|row| !row.is_empty()),
                "{language}: {query}: {:?}",
                result.rows()
            );
            assert_eq!(typed, shaped(&result), "{language}: {query}");
        }
    }
}

/// An item of a list of mixed kinds is typed as the node or edge it is, alone and inside a list
/// or a map, and the plain value beside it as no entity.
#[test]
fn an_item_of_a_mixed_list_keeps_its_type() {
    let db = three_edges();
    for language in ["gql", "cypher"] {
        for tail in ["x AS v", "[x] AS v", "{k: x} AS v"] {
            let query =
                format!("MATCH (a:A {{n: 1}})-[r:K]->(b:B) UNWIND [a, r, 1] AS x RETURN {tail}");
            assert_eq!(
                typed(&run(&db, language, &query)),
                [vec!["n=Int64(1)"], vec!["w=Int64(1)"], vec![]],
                "{language}: {query}"
            );
        }
    }
}

/// What a subquery gives keeps the types of its nodes and edges: a pattern
/// comprehension, a `VALUE` subquery and a `CALL` subquery, whose columns
/// join the outer rows.
#[test]
fn a_subquery_output_keeps_its_types() {
    let db = three_edges();
    for (language, query) in [
        (
            "cypher",
            "MATCH (a)-[r]->(b) RETURN [(a)-[s]->(c) | c] AS m",
        ),
        (
            "gql",
            "MATCH (a:A) RETURN VALUE { MATCH (b:B) RETURN b } AS m",
        ),
        (
            "cypher",
            "MATCH (a:A) CALL { WITH a MATCH (a)-->(b) RETURN b } RETURN b",
        ),
        // An ORDER BY on a variable the RETURN leaves out.
        (
            "cypher",
            "MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) WITH r, collect(b) AS bs \
             RETURN bs ORDER BY r.w } RETURN bs",
        ),
        (
            "cypher",
            "MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) RETURN b ORDER BY r.w } RETURN b",
        ),
        (
            "cypher",
            "MATCH (a:A) CALL { WITH a MATCH (a)-[r]->(b) RETURN r ORDER BY b.n } RETURN r",
        ),
    ] {
        let result = run(&db, language, query);
        let typed = typed(&result);
        assert!(
            !typed.is_empty() && typed.iter().all(|row| !row.is_empty()),
            "{language}: {query}: {typed:?}"
        );
        assert_eq!(typed, shaped(&result), "{language}: {query}");
    }
}
