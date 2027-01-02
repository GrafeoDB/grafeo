//! Every session path answers a statement the same (#435, the path-parity baseline).
//!
//! One query set (scan, filter, projection, one and two hops, aggregates with and without groups,
//! sort, top-k, skip and limit, distinct, union, OPTIONAL, EXISTS, COUNT and VALUE subqueries,
//! UNWIND, CALL, writes with RETURN) runs through every way a statement reaches the engine:
//! `Session::execute` (GQL), `GrafeoDB::execute`, `execute_with_params` (the literal as a
//! parameter), `execute_streaming` where it streams, `PROFILE` (its root reports the rows the
//! statement returns), openCypher, SQL/PGQ where the query has a form there, and the body of a
//! procedure. Each path answers the rows GQL `execute` answers, in order under `ORDER BY`; a write
//! runs on a database of its own per path and leaves the same state. While the engine moves to one
//! push pipeline (#435), these hold at every step, at the usual
//! chunk size and in chunks of 1, 2 and 3 rows.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main engine_paths::
//! ```

#![cfg(all(feature = "gql", feature = "cypher", feature = "sql-pgq"))]

use std::collections::HashMap;

use grafeo_common::testing::with_execution_chunk_size;
use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// A statement and its forms. `{min}` stands for the literal 30 (or `$min` for the parameter path).
struct Case {
    name: &'static str,
    gql: &'static str,
    /// The openCypher form: `Some(gql)` when the text is the same.
    cypher: Option<&'static str>,
    sql: Option<&'static str>,
    /// Whether the rows come in a defined order.
    ordered: bool,
    /// The procedure body's `RETURNS` list, empty for a statement no procedure wraps.
    returns: &'static str,
    writes: bool,
}

const CASES: &[Case] = &[
    Case {
        name: "scan",
        gql: "MATCH (p:Person) RETURN p.name AS name",
        cypher: Some("MATCH (p:Person) RETURN p.name AS name"),
        sql: Some("SELECT name FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name))"),
        ordered: false,
        returns: "name STRING",
        writes: false,
    },
    Case {
        name: "filter",
        gql: "MATCH (p:Person) WHERE p.age >= {min} RETURN p.name AS name",
        cypher: Some("MATCH (p:Person) WHERE p.age >= {min} RETURN p.name AS name"),
        sql: Some(
            "SELECT name FROM GRAPH_TABLE (MATCH (p:Person) WHERE p.age >= {min} COLUMNS (p.name AS name))",
        ),
        ordered: false,
        returns: "name STRING",
        writes: false,
    },
    Case {
        name: "projection",
        gql: "MATCH (p:Person) RETURN p.name AS name, p.age * 2 + {min} AS x",
        cypher: Some("MATCH (p:Person) RETURN p.name AS name, p.age * 2 + {min} AS x"),
        sql: None,
        ordered: false,
        returns: "name STRING, x INTEGER",
        writes: false,
    },
    Case {
        name: "one hop",
        gql: "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.age >= {min} RETURN a.name AS a, b.name AS b",
        cypher: Some(
            "MATCH (a:Person)-[:KNOWS]->(b:Person) WHERE a.age >= {min} RETURN a.name AS a, b.name AS b",
        ),
        sql: Some(
            "SELECT a, b FROM GRAPH_TABLE (MATCH (x:Person)-[:KNOWS]->(y:Person) WHERE x.age >= {min} \
             COLUMNS (x.name AS a, y.name AS b))",
        ),
        ordered: false,
        returns: "a STRING, b STRING",
        writes: false,
    },
    Case {
        name: "two hops",
        gql: "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN a.name AS a, c.name AS c",
        cypher: Some(
            "MATCH (a:Person)-[:KNOWS]->(b)-[:KNOWS]->(c) RETURN a.name AS a, c.name AS c",
        ),
        sql: None,
        ordered: false,
        returns: "a STRING, c STRING",
        writes: false,
    },
    Case {
        name: "aggregate without groups",
        gql: "MATCH (p:Person) WHERE p.age >= {min} RETURN count(*) AS n, sum(p.age) AS s, min(p.age) AS lo",
        cypher: Some(
            "MATCH (p:Person) WHERE p.age >= {min} RETURN count(*) AS n, sum(p.age) AS s, min(p.age) AS lo",
        ),
        sql: Some(
            "SELECT count(*) AS n, sum(age) AS s, min(age) AS lo FROM GRAPH_TABLE \
             (MATCH (p:Person) WHERE p.age >= {min} COLUMNS (p.age AS age))",
        ),
        ordered: false,
        returns: "n INTEGER, s INTEGER, lo INTEGER",
        writes: false,
    },
    Case {
        name: "aggregate with groups",
        gql: "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN c.name AS city, count(*) AS n, max(p.age) AS oldest",
        cypher: Some(
            "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN c.name AS city, count(*) AS n, max(p.age) AS oldest",
        ),
        sql: Some(
            "SELECT city, count(*) AS n, max(age) AS oldest FROM GRAPH_TABLE \
             (MATCH (p:Person)-[:LIVES_IN]->(c:City) COLUMNS (c.name AS city, p.age AS age)) GROUP BY city",
        ),
        ordered: false,
        returns: "city STRING, n INTEGER, oldest INTEGER",
        writes: false,
    },
    Case {
        name: "sort",
        gql: "MATCH (p:Person) RETURN p.name AS name, p.age AS age ORDER BY age DESC, name",
        cypher: Some(
            "MATCH (p:Person) RETURN p.name AS name, p.age AS age ORDER BY age DESC, name",
        ),
        sql: Some(
            "SELECT name, age FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name, p.age AS age)) \
             ORDER BY age DESC, name",
        ),
        ordered: true,
        returns: "name STRING, age INTEGER",
        writes: false,
    },
    Case {
        name: "top-k",
        gql: "MATCH (p:Person) RETURN p.name AS name, p.age AS age ORDER BY age DESC, name LIMIT 3",
        cypher: Some(
            "MATCH (p:Person) RETURN p.name AS name, p.age AS age ORDER BY age DESC, name LIMIT 3",
        ),
        sql: Some(
            "SELECT name, age FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name, p.age AS age)) \
             ORDER BY age DESC, name LIMIT 3",
        ),
        ordered: true,
        returns: "name STRING, age INTEGER",
        writes: false,
    },
    Case {
        name: "skip and limit",
        gql: "MATCH (p:Person) RETURN p.name AS name ORDER BY name SKIP 1 LIMIT 3",
        cypher: Some("MATCH (p:Person) RETURN p.name AS name ORDER BY name SKIP 1 LIMIT 3"),
        sql: None,
        ordered: true,
        returns: "name STRING",
        writes: false,
    },
    Case {
        name: "grouping under a top-k",
        gql: "MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN q.name AS name, count(*) AS n ORDER BY n DESC, name LIMIT 2",
        cypher: Some(
            "MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN q.name AS name, count(*) AS n ORDER BY n DESC, name LIMIT 2",
        ),
        sql: None,
        ordered: true,
        returns: "name STRING, n INTEGER",
        writes: false,
    },
    Case {
        name: "distinct",
        gql: "MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN DISTINCT q.name AS name",
        cypher: Some("MATCH (p:Person)-[:KNOWS]->(q:Person) RETURN DISTINCT q.name AS name"),
        sql: Some(
            "SELECT DISTINCT name FROM GRAPH_TABLE (MATCH (p:Person)-[:KNOWS]->(q:Person) COLUMNS (q.name AS name))",
        ),
        ordered: false,
        returns: "name STRING",
        writes: false,
    },
    Case {
        name: "union",
        gql: "MATCH (p:Person) WHERE p.age < {min} RETURN p.name AS name UNION MATCH (c:City) RETURN c.name AS name",
        cypher: Some(
            "MATCH (p:Person) WHERE p.age < {min} RETURN p.name AS name UNION MATCH (c:City) RETURN c.name AS name",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING",
        writes: false,
    },
    Case {
        name: "optional match",
        gql: "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(c:City) RETURN p.name AS name, c.name AS city",
        cypher: Some(
            "MATCH (p:Person) OPTIONAL MATCH (p)-[:LIVES_IN]->(c:City) RETURN p.name AS name, c.name AS city",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING, city STRING",
        writes: false,
    },
    Case {
        name: "exists subquery",
        gql: "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q:Person) WHERE q.age >= {min} } RETURN p.name AS name",
        cypher: Some(
            "MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q:Person) WHERE q.age >= {min} } RETURN p.name AS name",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING",
        writes: false,
    },
    Case {
        name: "count subquery",
        gql: "MATCH (p:Person) RETURN p.name AS name, COUNT { MATCH (p)-[:KNOWS]->() } AS friends",
        cypher: Some(
            "MATCH (p:Person) RETURN p.name AS name, COUNT { MATCH (p)-[:KNOWS]->() } AS friends",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING, friends INTEGER",
        writes: false,
    },
    Case {
        name: "value subquery",
        gql: "MATCH (p:Person) RETURN p.name AS name, VALUE { MATCH (p)-[:LIVES_IN]->(c:City) RETURN c.name } AS city",
        cypher: None,
        sql: None,
        ordered: false,
        returns: "name STRING, city STRING",
        writes: false,
    },
    Case {
        name: "unwind",
        gql: "UNWIND [3, 1, 2] AS i RETURN i, i * {min} AS x",
        cypher: Some("UNWIND [3, 1, 2] AS i RETURN i, i * {min} AS x"),
        sql: None,
        ordered: false,
        returns: "i INTEGER, x INTEGER",
        writes: false,
    },
    Case {
        name: "call subquery",
        gql: "MATCH (p:Person) CALL (p) { MATCH (p)-[:KNOWS]->(q) RETURN count(q) AS k } RETURN p.name AS name, k",
        cypher: Some(
            "MATCH (p:Person) CALL { WITH p MATCH (p)-[:KNOWS]->(q) RETURN count(q) AS k } RETURN p.name AS name, k",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING, k INTEGER",
        writes: false,
    },
    Case {
        name: "insert with return",
        gql: "INSERT (n:Person {name: 'Harm', age: {min}}) RETURN n.name AS name, n.age AS age",
        cypher: Some(
            "CREATE (n:Person {name: 'Harm', age: {min}}) RETURN n.name AS name, n.age AS age",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING, age INTEGER",
        writes: true,
    },
    Case {
        name: "set with return",
        gql: "MATCH (p:Person) WHERE p.age >= {min} SET p.age = p.age + 1 RETURN p.name AS name, p.age AS age",
        cypher: Some(
            "MATCH (p:Person) WHERE p.age >= {min} SET p.age = p.age + 1 RETURN p.name AS name, p.age AS age",
        ),
        sql: None,
        ordered: false,
        returns: "name STRING, age INTEGER",
        writes: true,
    },
];

const PEOPLE: [(&str, i64, Option<&str>); 8] = [
    ("Alix", 34, Some("Amsterdam")),
    ("Gus", 28, Some("Prague")),
    ("Vincent", 45, Some("Lyon")),
    ("Jules", 31, Some("Amsterdam")),
    ("Mia", 26, Some("Prague")),
    ("Butch", 52, None),
    ("Django", 39, Some("Lyon")),
    ("Beatrix", 30, Some("Amsterdam")),
];

const KNOWS: [(&str, &str); 10] = [
    ("Alix", "Gus"),
    ("Alix", "Vincent"),
    ("Gus", "Vincent"),
    ("Vincent", "Jules"),
    ("Jules", "Alix"),
    ("Mia", "Alix"),
    ("Butch", "Mia"),
    ("Django", "Vincent"),
    ("Beatrix", "Butch"),
    ("Beatrix", "Vincent"),
];

fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for city in ["Amsterdam", "Prague", "Lyon"] {
        db.execute(&format!("INSERT (:City {{name: '{city}'}})"))
            .unwrap();
    }
    for (name, age, city) in PEOPLE {
        db.execute(&format!("INSERT (:Person {{name: '{name}', age: {age}}})"))
            .unwrap();
        if let Some(city) = city {
            db.execute(&format!(
                "MATCH (p:Person {{name: '{name}'}}), (c:City {{name: '{city}'}}) INSERT (p)-[:LIVES_IN]->(c)"
            ))
            .unwrap();
        }
    }
    for (from, to) in KNOWS {
        db.execute(&format!(
            "MATCH (a:Person {{name: '{from}'}}), (b:Person {{name: '{to}'}}) INSERT (a)-[:KNOWS]->(b)"
        ))
        .unwrap();
    }
    db
}

/// The state a write leaves, for comparing paths.
fn state(db: &GrafeoDB) -> Vec<String> {
    rows(
        &db.execute("MATCH (p:Person) RETURN p.name AS name, p.age AS age")
            .unwrap(),
        false,
    )
}

fn rows(result: &grafeo_engine::database::QueryResult, ordered: bool) -> Vec<String> {
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    if !ordered {
        rows.sort();
    }
    rows
}

fn literal(text: &str) -> String {
    text.replace("{min}", "30")
}

fn parameter(text: &str) -> String {
    text.replace("{min}", "$min")
}

/// The rows of `PROFILE`'s root line.
fn profiled_rows(db: &GrafeoDB, text: &str) -> Result<usize, String> {
    let result = db
        .session()
        .execute(&format!("PROFILE {text}"))
        .map_err(|error| error.to_string())?;
    let Some(Value::String(root)) = result.rows().first().and_then(|row| row.first()) else {
        return Err(format!("no root line: {:?}", result.rows()));
    };
    let count = root
        .split("rows=")
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|number| number.parse().ok())
        .ok_or_else(|| format!("no rows= on the root line: {root}"))?;
    Ok(count)
}

/// What GQL `execute` answers for `case`, and the state a write leaves.
fn wanted(case: &Case) -> (Vec<String>, Option<Vec<String>>) {
    let db = people();
    let answer = rows(
        &db.session().execute(&literal(case.gql)).unwrap(),
        case.ordered,
    );
    (answer, case.writes.then(|| state(&db)))
}

/// The answer of each path for `case`, whose rows are to be `want`: (path, its rows or error). A
/// path whose write leaves another state than `want_state` gives an error.
fn paths(
    case: &Case,
    number: usize,
    want: &[String],
    want_state: Option<&[String]>,
) -> Vec<(&'static str, Result<Vec<String>, String>)> {
    let want = want.to_vec();
    let text = literal(case.gql);
    let mut got: Vec<(&'static str, Result<Vec<String>, String>)> = Vec::new();
    let mut check = |path: &'static str, db: &GrafeoDB, result: Result<Vec<String>, String>| {
        let result = match (result, want_state) {
            (Ok(rows), Some(want_state)) if state(db) != want_state => {
                Err(format!("rows {rows:?}, state {:?}", state(db)))
            }
            (result, _) => result,
        };
        got.push((path, result));
    };

    let db = people();
    let result = db
        .session()
        .execute(&text)
        .map(|result| rows(&result, case.ordered))
        .map_err(|error| error.to_string());
    check("Session::execute", &db, result);

    let db = people();
    let result = db
        .execute(&text)
        .map(|result| rows(&result, case.ordered))
        .map_err(|error| error.to_string());
    check("GrafeoDB::execute", &db, result);

    let db = people();
    let result = db
        .session()
        .execute_with_params(
            &parameter(case.gql),
            HashMap::from([("min".to_string(), Value::Int64(30))]),
        )
        .map(|result| rows(&result, case.ordered))
        .map_err(|error| error.to_string());
    check("execute_with_params", &db, result);

    if !case.writes {
        let db = people();
        match db.execute_streaming(&text) {
            Ok(stream) => {
                let result = stream
                    .collect()
                    .map(|result| rows(&result, case.ordered))
                    .map_err(|error| error.to_string());
                check("execute_streaming", &db, result);
            }
            Err(error) if error.to_string().contains("cannot be streamed") => {}
            Err(error) => check("execute_streaming", &db, Err(error.to_string())),
        }
    }

    let db = people();
    let result = profiled_rows(&db, &text).and_then(|count| {
        if count == want.len() {
            Ok(want.clone())
        } else {
            Err(format!(
                "PROFILE's root reports {count} rows, want {}",
                want.len()
            ))
        }
    });
    check("PROFILE", &db, result);

    if let Some(cypher) = case.cypher {
        let db = people();
        let result = db
            .session()
            .execute_cypher(&literal(cypher))
            .map(|result| rows(&result, case.ordered))
            .map_err(|error| error.to_string());
        check("openCypher", &db, result);
    }

    if let Some(sql) = case.sql {
        let db = people();
        let result = db
            .session()
            .execute_sql(&literal(sql))
            .map(|result| rows(&result, case.ordered))
            .map_err(|error| error.to_string());
        check("SQL/PGQ", &db, result);
    }

    if !case.returns.is_empty() {
        let db = people();
        let name = format!("path_{number}");
        db.execute(&format!(
            "CREATE PROCEDURE {name}() RETURNS ({}) AS {{ {text} }}",
            case.returns
        ))
        .unwrap();
        let columns: Vec<&str> = case
            .returns
            .split(',')
            .map(|column| column.split_whitespace().next().unwrap())
            .collect();
        let columns = columns.join(", ");
        // A procedure's rows come in its body's order; compared as a multiset.
        let result = db
            .execute(&format!("CALL {name}() YIELD {columns} RETURN {columns}"))
            .map(|result| rows(&result, false))
            .map_err(|error| error.to_string());
        let mut sorted = want.clone();
        sorted.sort();
        let result = result.and_then(|rows| {
            if rows == sorted {
                Ok(want.clone())
            } else {
                Err(format!("{rows:?}"))
            }
        });
        check("procedure body", &db, result);
    }
    got
}

/// Every path answers each case as GQL `execute` does, at the usual chunk size and in chunks of a
/// row, two and three: a result never depends on where a chunk ends.
#[test]
fn every_path_answers_as_gql_execute() {
    let mut wrong = Vec::new();
    for (number, case) in CASES.iter().enumerate() {
        let (want, want_state) = wanted(case);
        assert!(!want.is_empty(), "{}: GQL answers rows", case.name);
        for chunk_rows in [None, Some(1), Some(2), Some(3)] {
            let run = || paths(case, number, &want, want_state.as_deref());
            let got = match chunk_rows {
                Some(rows) => with_execution_chunk_size(rows, run),
                None => run(),
            };
            for (path, result) in got {
                if result.as_ref() != Ok(&want) {
                    wrong.push(format!(
                        "{} through {path} in chunks of {chunk_rows:?}: {result:?}, want {want:?}",
                        case.name
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
