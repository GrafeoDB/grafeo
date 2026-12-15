//! `RETURN ... ORDER BY` sorts nodes, edges and values that hold them as
//! `WITH ... ORDER BY` does: in the documented order of the kinds (maps, nodes,
//! edges, lists, paths, then the rest), nodes and edges by id, and each row
//! keeps its kind. RETURN made the record of a node first and the sort compared
//! those maps, the smaller one first, so `LIMIT` kept other rows and a column of
//! mixed kinds lost its types.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main order_by_elements::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::{LogicalType, Value};
use grafeo_engine::database::QueryResult;
use grafeo_engine::{Config, GrafeoDB};

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Three nodes and two edges whose ids rise while their number of properties
/// falls, so an order by the size of a record is the reverse of one by id.
fn shrinking() -> GrafeoDB {
    let db = GrafeoDB::with_config(Config::in_memory()).unwrap();
    fill(&db);
    db
}

fn fill(db: &GrafeoDB) {
    db.execute(
        "INSERT (a:A {i: 3, u: 1, v: 1, w: 1}), (b:B {i: 2, u: 1}), (c:C {i: 1}), \
         (a)-[:K {i: 2, u: 1, v: 1}]->(b), (b)-[:L {i: 1}]->(c)",
    )
    .unwrap();
}

/// The rows in order, each cell with its type.
fn cells(result: &QueryResult) -> Vec<Vec<String>> {
    result
        .rows()
        .iter()
        .enumerate()
        .map(|(row, values)| {
            values
                .iter()
                .enumerate()
                .map(|(column, value)| format!("{:?} {value:?}", result.cell_type(row, column)))
                .collect()
        })
        .collect()
}

fn outcome(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<String>>, String> {
    db.execute_language(query, language, None)
        .map(|result| cells(&result))
        .map_err(|error| error.to_string())
}

/// The plain values of a result's only column.
fn column(db: &GrafeoDB, language: &str, query: &str) -> Vec<Value> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
        .rows()
        .iter()
        .map(|row| row[0].clone())
        .collect()
}

const PAGES: [&str; 4] = ["", " LIMIT 2", " SKIP 1", " SKIP 1 LIMIT 2"];
const PATH: &str = "MATCH p = (a:A)-[r:K]->(b:B)-[s:L]->(c:C) ";

/// The returned value and the clauses that give it, for every kind a value can
/// have.
fn returned() -> Vec<(String, &'static str)> {
    let mixed = [
        "[c, r, a, b, 1, {i: 0, t: 1, u: 1, v: 1, w: 1, x: 1, y: 1}]",
        "[c, s, b, r, a, null, 'x', {i: 0}]",
        "[[c], [a, b], [r], [1], p, [p], {k: a}, {k: b}]",
    ];
    let mut returned = vec![
        ("MATCH (n) ".to_string(), "n"),
        ("MATCH ()-[n]->() ".to_string(), "n"),
        ("MATCH (n) ".to_string(), "[n]"),
        ("MATCH (n) ".to_string(), "{k: n}"),
        (
            "MATCH (n) ".to_string(),
            "CASE WHEN n.i > 1 THEN n ELSE n.i END",
        ),
        ("MATCH (n) ".to_string(), "CASE WHEN n.i > 1 THEN n END"),
        ("MATCH (n) ".to_string(), "coalesce(n.v, n)"),
        ("MATCH (n)-[r]->() ".to_string(), "[n, r, 1][n.i % 3]"),
        ("MATCH (n) ".to_string(), "[n] + [1]"),
        ("MATCH (n) ".to_string(), "collect(n)"),
        ("MATCH p = ()-[*0..2]->() ".to_string(), "p"),
        ("MATCH p = ()-[*0..2]->() ".to_string(), "nodes(p)"),
        ("MATCH p = ()-[*0..2]->() ".to_string(), "relationships(p)"),
        ("MATCH (n) OPTIONAL MATCH (n)-[]->(m) ".to_string(), "m"),
    ];
    for list in mixed {
        returned.push((format!("{PATH}UNWIND {list} AS x "), "x"));
    }
    returned
}

#[test]
fn a_return_sorts_as_a_with_does() {
    let db = shrinking();
    let mut wrong = Vec::new();
    for (clauses, value) in returned() {
        for distinct in ["", "DISTINCT "] {
            for direction in ["", " DESC"] {
                for page in PAGES {
                    for language in LANGUAGES {
                        // GQL writes a repeated edge as a quantifier.
                        let clauses = if language == "gql" {
                            clauses.replace("-[*0..2]->", "-[]->{0,2}")
                        } else {
                            clauses.clone()
                        };
                        let returned = format!(
                            "{clauses}RETURN {distinct}{value} AS v ORDER BY v{direction}{page}"
                        );
                        let with = format!(
                            "{clauses}WITH {distinct}{value} AS v ORDER BY v{direction}{page} RETURN v"
                        );
                        let expected = outcome(&db, language, &with);
                        let found = outcome(&db, language, &returned);
                        if found != expected || expected.is_err() {
                            wrong.push(format!(
                                "{language}: {returned}\n     found {found:?}\n  expected {expected:?}"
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
        wrong[..wrong.len().min(20)].join("\n")
    );
}

/// The order itself, written out: by id, whatever the names and the number of
/// properties.
#[test]
fn nodes_and_edges_sort_by_id() {
    let db = shrinking();
    let ids = |query: &str, language: &str| -> Vec<Value> {
        column(&db, language, query)
            .iter()
            .map(|value| match value {
                Value::Map(map) => map
                    .iter()
                    .find(|(key, _)| key.as_str() == "i")
                    .map_or(Value::Null, |(_, value)| value.clone()),
                other => other.clone(),
            })
            .collect()
    };
    for language in LANGUAGES {
        for (query, expected) in [
            ("MATCH (n) RETURN n ORDER BY n", vec![3, 2, 1]),
            ("MATCH (n) RETURN n ORDER BY n DESC", vec![1, 2, 3]),
            ("MATCH (n) RETURN n ORDER BY n LIMIT 1", vec![3]),
            ("MATCH (n) RETURN * ORDER BY n", vec![3, 2, 1]),
            ("MATCH (n) RETURN n AS m ORDER BY m", vec![3, 2, 1]),
            ("MATCH (n) RETURN DISTINCT n ORDER BY n", vec![3, 2, 1]),
            ("MATCH ()-[r]->() RETURN r ORDER BY r", vec![2, 1]),
            ("MATCH ()-[r]->() RETURN r ORDER BY r DESC LIMIT 1", vec![1]),
        ] {
            let expected: Vec<Value> = expected.into_iter().map(Value::Int64).collect();
            assert_eq!(ids(query, language), expected, "{language}: {query}");
        }
    }
}

/// A key may read the returned column: the functions of a node, its
/// properties, and the names its record has (`m._id`), which it has only as a
/// record.
#[test]
fn a_key_reads_the_returned_column_by_its_alias() {
    let db = shrinking();
    for language in LANGUAGES {
        for (key, expected) in [
            ("id(m)", [3, 2, 1]),
            ("id(m) DESC", [1, 2, 3]),
            ("-id(m)", [1, 2, 3]),
            ("labels(m)", [3, 2, 1]),
            ("labels(m)[0] DESC", [1, 2, 3]),
            ("size(keys(m))", [1, 2, 3]),
            ("m.i", [1, 2, 3]),
            ("m.i DESC", [3, 2, 1]),
            ("m._id", [3, 2, 1]),
            ("m._id DESC", [1, 2, 3]),
            ("-m._id", [1, 2, 3]),
            ("CASE WHEN m.i = 2 THEN 0 ELSE 1 END, id(m)", [2, 3, 1]),
            ("coalesce(m.v, 0), id(m)", [2, 1, 3]),
        ] {
            let query = format!("MATCH (n) RETURN n AS m, n.i AS i ORDER BY {key}");
            let found: Vec<Value> = db
                .execute_language(&query, language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
                .rows()
                .iter()
                .map(|row| row[1].clone())
                .collect();
            assert_eq!(found, expected.map(Value::Int64), "{language}: {query}");
        }
        for (key, expected) in [
            ("type(e)", [2, 1]),
            ("type(e) DESC", [1, 2]),
            ("id(e) DESC", [1, 2]),
            ("e.i", [1, 2]),
            ("e._id DESC", [1, 2]),
            ("e._source DESC", [1, 2]),
        ] {
            let query = format!("MATCH ()-[r]->() RETURN r AS e, r.i AS i ORDER BY {key}");
            let found: Vec<Value> = db
                .execute_language(&query, language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"))
                .rows()
                .iter()
                .map(|row| row[1].clone())
                .collect();
            assert_eq!(found, expected.map(Value::Int64), "{language}: {query}");
        }
    }
}

/// A column that passes through the sort keeps its place before a node or an
/// edge, with the type a WITH gives it, and the node or edge after it comes
/// back as its record.
#[test]
fn a_column_before_a_node_or_an_edge_keeps_its_place() {
    let db = shrinking();
    for language in LANGUAGES {
        for (query, kind, expected) in [
            (
                "MATCH (n) RETURN n.i AS i, n ORDER BY i LIMIT 2",
                LogicalType::Node,
                vec![1, 2],
            ),
            (
                "MATCH (n) RETURN n.i AS i, n ORDER BY n LIMIT 2",
                LogicalType::Node,
                vec![3, 2],
            ),
            (
                "MATCH ()-[r]->() RETURN r.i AS i, r ORDER BY i LIMIT 2",
                LogicalType::Edge,
                vec![1, 2],
            ),
            (
                "MATCH ()-[r]->() RETURN r.i AS i, r ORDER BY r LIMIT 1",
                LogicalType::Edge,
                vec![2],
            ),
        ] {
            let result = db
                .execute_language(query, language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            assert_eq!(result.columns.len(), 2, "{language}: {query}");
            assert_eq!(result.rows().len(), expected.len(), "{language}: {query}");
            for (row, (values, i)) in result.rows().iter().zip(expected).enumerate() {
                assert_eq!(values.len(), 2, "{language}: {query}");
                assert_eq!(values[0], Value::Int64(i), "{language}: {query}");
                let Value::Map(record) = &values[1] else {
                    panic!("{language}: {query}: {:?} is no record", values[1]);
                };
                assert_eq!(
                    record
                        .iter()
                        .find(|(key, _)| key.as_str() == "i")
                        .map(|(_, value)| value),
                    Some(&Value::Int64(i)),
                    "{language}: {query}"
                );
                assert_eq!(result.cell_type(row, 1), &kind, "{language}: {query}");
            }
            // Every cell's type, the scalar column's too, as the same rows sorted by a WITH.
            let (columns, order) = query
                .split_once(" RETURN ")
                .and_then(|(_, returned)| returned.split_once(" ORDER BY "))
                .unwrap();
            let with = query.replace(
                &format!("RETURN {columns} ORDER BY {order}"),
                &format!("WITH {columns} ORDER BY {order} RETURN *"),
            );
            assert_eq!(
                Ok(cells(&result)),
                outcome(&db, language, &with),
                "{language}: {query}"
            );
        }
    }
}

/// A key that is not returned leaves the returned node whole, and is not in
/// the result.
#[test]
fn a_key_that_is_not_returned_stays_out_of_the_result() {
    let db = shrinking();
    for language in LANGUAGES {
        for query in [
            "MATCH (n)-[r]->(m) RETURN n, [r, 1] AS l ORDER BY m, m.i",
            "MATCH (n)-[r]->(m) RETURN n, [r, 1] AS l ORDER BY id(m)",
        ] {
            let result = db.execute_language(query, language, None).unwrap();
            assert_eq!(result.columns, ["n", "l"], "{language}: {query}");
            let expected = outcome(
                &db,
                language,
                "MATCH (n)-[r]->(m) WITH n, [r, 1] AS l, m ORDER BY m RETURN n, l",
            );
            assert_eq!(Ok(cells(&result)), expected, "{language}: {query}");
        }
    }
}

/// RETURN reads what the write before it left, also for the record it makes
/// after the sort.
#[test]
fn a_sorted_return_after_a_write_reads_what_it_left() {
    for language in LANGUAGES {
        for (write, returned) in [
            ("MATCH (n) SET n.i = 10 - n.i", "n, n.i AS i ORDER BY n.i"),
            ("MATCH (n) SET n.i = 10 - n.i", "n ORDER BY n DESC"),
            ("MATCH (n) REMOVE n.i", "n ORDER BY n"),
            ("MATCH ()-[n]->() DELETE n", "n ORDER BY n"),
        ] {
            let sorted = format!("{write} RETURN {returned}");
            let (columns, order) = returned.split_once(" ORDER BY ").unwrap();
            let with = format!("{write} WITH {columns} ORDER BY {order} RETURN *");
            let with = with.replace(
                "WITH n, n.i AS i ORDER BY n.i",
                "WITH n, n.i AS i ORDER BY i",
            );
            assert_eq!(
                outcome(&shrinking(), language, &sorted),
                outcome(&shrinking(), language, &with),
                "{language}: {sorted}"
            );
        }
    }
}

/// Inside a subquery the outer query goes on from the node.
#[test]
fn a_sorted_return_of_a_subquery_gives_the_node() {
    let db = shrinking();
    for language in LANGUAGES {
        let query = "CALL { MATCH (n) RETURN n ORDER BY n LIMIT 2 } MATCH (n)-[r]->(m) \
                     RETURN m.i AS i ORDER BY i";
        assert_eq!(
            column(&db, language, query),
            [Value::Int64(1), Value::Int64(2)],
            "{language}"
        );
    }
}

/// PROFILE shows the sort on its own line, whose time includes the records
/// made of the sorted rows.
#[test]
fn profile_shows_the_sort() {
    let db = shrinking();
    for language in LANGUAGES {
        for (query, operator, rows) in [
            ("MATCH (n) RETURN n ORDER BY n", "Sort", 3),
            ("MATCH (n) RETURN n ORDER BY n.i", "Sort", 3),
            ("MATCH (n) RETURN n AS m ORDER BY m._id", "Sort", 3),
            ("MATCH (n) RETURN DISTINCT n ORDER BY n LIMIT 2", "TopK", 2),
            ("UNWIND [1, 2] AS x RETURN x ORDER BY x", "Sort", 2),
            ("RETURN 1 AS x ORDER BY x", "Sort", 1),
        ] {
            let result = db
                .execute_language(&format!("PROFILE {query}"), language, None)
                .unwrap_or_else(|error| panic!("{language}: {query}: {error}"));
            let root = result.profile.unwrap().root;
            assert_eq!(
                (root.operator.as_str(), root.rows, root.children.len()),
                (operator, rows, 1),
                "{language}: {query}"
            );
        }
    }
}

/// A sort that spills writes ids and references, and its rows come back as
/// the records in the same order.
#[cfg(feature = "spill")]
#[test]
fn a_spilled_sort_gives_the_same_rows() {
    let dir = tempfile::tempdir().unwrap();
    let open = |limit: Option<usize>| {
        let mut config = Config::in_memory();
        if let Some(limit) = limit {
            config = config
                .with_query_memory_limit(limit)
                .with_spill_path(dir.path());
        }
        let db = GrafeoDB::with_config(config).unwrap();
        db.execute(
            "UNWIND range(1, 6000) AS i INSERT (:N {i: i, k: (i * 7919) % 6007, \
             t: 'a text of some length ' + toString(i)})",
        )
        .unwrap();
        db
    };
    let (roomy, tight) = (open(None), open(Some(128 << 10)));
    // The SKIP keeps the result itself below the limit.
    for query in [
        "MATCH (n:N) RETURN n ORDER BY n.k SKIP 5900",
        "MATCH (n:N) RETURN CASE WHEN n.i % 2 = 0 THEN n ELSE n.i END AS v \
             ORDER BY v DESC SKIP 5900",
    ] {
        let expected = outcome(&roomy, "gql", query);
        assert_eq!(expected.as_ref().map(Vec::len), Ok(100), "{query}");
        assert_eq!(outcome(&tight, "gql", query), expected, "{query}");
        let profiled = tight.execute(&format!("PROFILE {query}")).unwrap();
        let sort = &profiled.profile.unwrap().root.children[0];
        assert!(
            sort.operator == "Sort" && sort.detail.contains("spilled"),
            "{query}: {sort:?}"
        );
        assert_eq!(sort.rows, 6000, "{query}");
    }
}
