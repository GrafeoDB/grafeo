//! A variable whose name starts with `_` is one like any other, though the
//! names the engine makes up start with `_` too, and those stay hidden:
//! `RETURN *` lost such a variable, a write after it ran too few times, and a
//! subquery in the `WHERE` of a `WITH` was not tied to its row.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main underscore_variables::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::{BTreeMap, HashMap};

use grafeo_common::types::Value;
use grafeo_engine::{GrafeoDB, database::QueryResult};

/// Statements with a variable `VAR`: a node, an edge, a path, a value or a
/// list, in every clause that binds, passes on or returns one.
const CYPHER: &[&str] = &[
    "MATCH (VAR:X) RETURN VAR.n AS n ORDER BY n",
    "MATCH (VAR:X)-->(b) RETURN *",
    "MATCH (a:X)-[VAR]->(b) RETURN *",
    "MATCH VAR = (a:X)-[*1..2]->(b) RETURN *",
    "MATCH VAR = (a:X)-->(b) RETURN length(VAR) AS l, nodes(VAR) AS ns",
    "MATCH (a:X)-[VAR*1..2]->(b) RETURN size(VAR) AS s ORDER BY s",
    "WITH [1, 2] AS l UNWIND l AS VAR RETURN *",
    "MATCH (VAR:X) WITH VAR ORDER BY VAR.n DESC LIMIT 1 RETURN VAR.n AS n",
    "MATCH (VAR:X) WITH DISTINCT VAR RETURN count(VAR) AS c",
    "MATCH (VAR:X) RETURN VAR.n % 2 AS k, count(*) AS c ORDER BY k",
    "MATCH (VAR:X) WITH *, count(*) AS c RETURN VAR.n AS n, c ORDER BY n",
    "MATCH (VAR:X) OPTIONAL MATCH (VAR)-->(b:Y) RETURN VAR.n AS n, b.n AS m ORDER BY n",
    "MATCH (VAR:X) WHERE EXISTS { MATCH (VAR)-->(:Y) } RETURN VAR.n AS n",
    "MATCH (VAR:X) RETURN VAR.n AS n, COUNT { MATCH (VAR)-->(b) WHERE b.n > VAR.n } AS c ORDER BY n",
    "MATCH (VAR:X) RETURN VAR.n AS n, [(VAR)-->(b) | b.n] AS l ORDER BY n",
    "MATCH (VAR:X) WITH VAR.n AS n WHERE EXISTS { MATCH (VAR)-->(:Y) } RETURN n",
    "MATCH (VAR:X) WITH VAR.n AS n WHERE any(i IN [1] WHERE EXISTS { MATCH (VAR)-->(:Y) }) RETURN n",
    "MATCH (VAR:X) CALL { WITH VAR MATCH (VAR)-->(b) RETURN count(b) AS c } RETURN VAR.n AS n, c ORDER BY n",
    "MATCH (VAR:X) CALL { WITH * MATCH (VAR)-->(b) RETURN count(b) AS c } RETURN * ORDER BY c",
    "CALL { MATCH (VAR:X) RETURN * } RETURN VAR.n AS n ORDER BY n",
    "MATCH (VAR:X) SET VAR.k = VAR.n + 1 RETURN VAR.k AS k ORDER BY k",
    "MATCH (VAR:X) FOREACH (i IN [1] | SET VAR.k = i) RETURN VAR.k AS k",
    "MATCH (VAR:X) CREATE (VAR)-[:Q]->(c:C {m: VAR.n}) RETURN c.m AS m ORDER BY m",
    "MERGE (VAR:X {n: 1}) ON MATCH SET VAR.k = 5 RETURN VAR.k AS k",
    "MATCH (VAR:X)-[r]->() DELETE r RETURN count(VAR) AS c",
    "MATCH (VAR:X)-->(b)-->(VAR) RETURN count(*) AS c",
    "MATCH (VAR:X)-->(b)-->(VAR) RETURN *",
    "MATCH (VAR:X)-->(b) MATCH (VAR)-->(c) RETURN count(*) AS c",
    "MATCH (VAR:X), (b:Y) WHERE (VAR)-->(b) RETURN VAR.n AS n ORDER BY n",
    "MATCH (VAR:X {n: 1}), (b:Y) MATCH q = shortestPath((VAR)-[*]->(b)) RETURN length(q) AS l",
    "MATCH (a:X {n: 1}), (b:Y) MATCH VAR = shortestPath((a)-[*]->(b)) RETURN *",
    "UNWIND [{a: 1}] AS VAR RETURN VAR.a AS a, VAR",
    "WITH 1 AS VAR RETURN VAR UNION ALL WITH 2 AS VAR RETURN VAR",
    "WITH 1 AS VAR RETURN * UNION ALL WITH 2 AS VAR RETURN *",
    "WITH [3, 1] AS l RETURN [VAR IN l WHERE VAR > 1 | VAR * 2] AS o, any(VAR IN l WHERE VAR = 1) AS a, reduce(s = 0, VAR IN l | s + VAR) AS r",
    "MATCH (VAR:X) REMOVE VAR.n RETURN count(VAR.n) AS c",
    "MATCH (VAR:X) RETURN collect(VAR.n) AS l",
    "MATCH (VAR:X) RETURN VAR{.n} AS m ORDER BY m.n",
    "MATCH (VAR:X) RETURN labels(VAR) AS l, id(VAR) >= 0 AS i",
    "MATCH (VAR:X) SET VAR.k = size([i IN [1] | i]) + VAR.n RETURN *",
    "MATCH (VAR:X) WITH VAR ORDER BY VAR.n + 1 RETURN *",
    "MATCH (VAR:X)-[r]->(b) RETURN DISTINCT * ORDER BY b.n",
    "MATCH (VAR:X) WITH *, COUNT { MATCH (VAR)-->(b) WHERE b.n > 1 } AS s RETURN *",
];

const GQL: &[&str] = &[
    "MATCH (VAR:X) RETURN VAR.n AS n ORDER BY n",
    "MATCH (VAR:X)-[]->(b) RETURN *",
    "MATCH (a:X)-[VAR]->(b) RETURN *",
    "MATCH VAR = (a:X)-[]->{1,2}(b) RETURN *",
    "MATCH VAR = (a:X)-[]->(b) RETURN path_length(VAR) AS l",
    "MATCH (a:X)-[VAR]->{1,2}(b) RETURN size(VAR) AS s ORDER BY s",
    "FOR VAR IN [1, 2] RETURN *",
    "FOR VAR IN [5, 6] WITH ORDINALITY o RETURN *",
    "FOR a IN [5, 6] WITH OFFSET VAR RETURN *",
    "LET VAR = 1 RETURN *",
    "MATCH (VAR:X) LET y = VAR.n RETURN y ORDER BY y",
    "MATCH (VAR:X) FILTER VAR.n > 1 RETURN VAR.n AS n",
    "MATCH (VAR:X) RETURN VAR.n AS n, count(*) AS c GROUP BY n ORDER BY n",
    "MATCH (VAR:X) OPTIONAL MATCH (VAR)-[]->(b:Y) RETURN VAR.n AS n, b.n AS m ORDER BY n",
    "MATCH (VAR:X) WHERE EXISTS { MATCH (VAR)-[]->(:Y) } RETURN VAR.n AS n",
    "MATCH (VAR:X) RETURN VAR.n AS n, COUNT { MATCH (VAR)-[]->(b) WHERE b.n > VAR.n } AS c ORDER BY n",
    "MATCH (VAR:X) RETURN VAR.n AS n, VALUE { MATCH (VAR)-[]->(b) RETURN count(b) } AS c ORDER BY n",
    "MATCH (VAR:X) LET s = VALUE { MATCH (VAR)-[]->(b) RETURN count(b) } RETURN * ORDER BY s",
    "MATCH (VAR:X) CALL { MATCH (VAR)-[]->(b) RETURN count(b) AS c } RETURN * ORDER BY c",
    "CALL { MATCH (VAR:X) RETURN * } RETURN VAR.n AS n ORDER BY n",
    "MATCH (VAR:X) RETURN VAR NEXT RETURN VAR.n AS n ORDER BY n",
    "MATCH (VAR:X) RETURN * NEXT MATCH (VAR)-[]->(b) RETURN b.n AS n",
    "MATCH (VAR:X) SET VAR.k = VAR.n + 1 RETURN VAR.k AS k ORDER BY k",
    "MATCH (VAR:X) INSERT (VAR)-[:Q]->(c:C {m: VAR.n}) RETURN c.m AS m ORDER BY m",
    "MATCH (VAR:X)-[r]->() DELETE r RETURN count(VAR) AS c",
    "MATCH (VAR:X)-[]->(b)-[]->(VAR) RETURN *",
    "MATCH (VAR:X)-[]->(b) MATCH (VAR)-[]->(c) RETURN count(*) AS c",
    "MATCH ANY SHORTEST VAR = (a:X {n: 1})-[]->{1,3}(b:Y) RETURN *",
    "MATCH ((VAR:X)-[]->(b)){1,2} RETURN size(VAR) AS s",
    "MATCH (VAR:X)-[]->(b) | (VAR:Y)-[]->(b) RETURN count(VAR) AS c",
    "MATCH (VAR:X) RETURN VAR.n AS n UNION ALL MATCH (VAR:Y) RETURN VAR.n AS n",
    "LET VAR = 1 RETURN * UNION ALL LET VAR = 2 RETURN *",
    "MATCH (VAR:X) SET VAR.k = VAR.n + 1 RETURN *",
    "MATCH (VAR:X)-[r]->() LET l = [r] DELETE l[0] RETURN *",
    "MATCH (VAR:X) RETURN * ORDER BY VAR.n + 1",
];

/// Columns the engine adds for itself, spelled in a comment.
const MADE_UP: &str = "// _path_length_x _path_nodes_x _path_edges_x _path_length_q _path_nodes_q \
    _path_edges_q _anon_0 _anon_1 _anon_2 _anon_edge_0 _anon_edge_1 _anon_edge_2 _agg_0 \
    _cycle_end_0 _cycle_end_1 _bound_edge_0 _edge_count __counted \
    __subquery_0 __subquery_1 __delete_expr_0 __set_expr_k __list__ __unwind_list__ __mark_0 \
    __tp_0 _rep_0 _rep_1 _let_values_0 _anon_path_0 _auto_path_0 _cycle_0 _union_path_0";

fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute_cypher(
        "CREATE (a:X {n: 1})-[:R]->(:Y {n: 2}), (b:X {n: 3})-[:R]->(a), \
         (c:X {n: 4})-[:R]->(d:X {n: 5})-[:R]->(c)",
    )
    .unwrap();
    db
}

fn run(cypher: bool, query: &str) -> QueryResult {
    let db = database();
    if cypher {
        db.execute_cypher(query)
    } else {
        db.execute(query)
    }
    .unwrap_or_else(|error| panic!("{query}: {error}"))
}

fn statements() -> impl Iterator<Item = (bool, &'static str)> {
    let cypher = CYPHER.iter().map(|&query| (true, query));
    cypher.chain(GQL.iter().map(|&query| (false, query)))
}

/// The rows as column to value, with the column `variable` called `x`, in an
/// order of their own: `*` puts `_x` and `x` at different places.
fn rows(result: &QueryResult, variable: &str) -> Vec<BTreeMap<String, String>> {
    let named = |name: &String| {
        if name == variable {
            "x".to_string()
        } else {
            name.clone()
        }
    };
    let of_row = |row: &Vec<Value>| {
        let values = row.iter().map(|value| format!("{value:?}"));
        result.columns.iter().map(named).zip(values).collect()
    };
    let mut rows: Vec<_> = result.rows().iter().map(of_row).collect();
    rows.sort();
    rows
}

#[test]
fn a_variable_gives_the_same_rows_under_any_name() {
    for (cypher, statement) in statements() {
        let query = statement.replace("VAR", "x");
        let expected = rows(&run(cypher, &query), "x");
        assert!(!expected.is_empty(), "{query}");
        for variable in ["_x", "__x", "_"] {
            let query = statement.replace("VAR", variable);
            let result = run(cypher, &query);
            assert_eq!(rows(&result, variable), expected, "{query}");
        }
    }
}

/// A statement given with parameters is prepared: its second call runs the
/// plan the first one left.
#[test]
fn a_prepared_statement_gives_the_same_rows_under_any_name() {
    let prepared = [
        "MATCH (VAR:X {n: $n})-[r]->(b) RETURN *",
        "MATCH (VAR:X {n: $n})-[r]->(b) RETURN VAR.n AS n, b.n AS m",
        "MATCH (a:X {n: $n})-[VAR]->(b) RETURN *",
        "MATCH (VAR:X) WHERE VAR.n >= $n RETURN *",
        "MATCH (VAR:X) WHERE VAR.n >= $n RETURN * ORDER BY VAR.n LIMIT 1",
    ];
    let prepared = prepared.into_iter().flat_map(|q| [(true, q), (false, q)]);
    for (cypher, statement) in statements().chain(prepared) {
        let calls = |variable: &str| {
            let db = database();
            let query = statement.replace("VAR", variable);
            [1, 3].map(|n| {
                let values = HashMap::from([("n".to_string(), Value::Int64(n))]);
                let result = if cypher {
                    db.execute_cypher_with_params(&query, values)
                } else {
                    db.execute_with_params(&query, values)
                };
                let result = result.unwrap_or_else(|error| panic!("{query}, {n}: {error}"));
                rows(&result, variable)
            })
        };
        let expected = calls("x");
        for variable in ["_x", "__x", "_"] {
            assert_eq!(calls(variable), expected, "{statement} with {variable}");
        }
    }
}

/// A word in a comment is no variable: the columns the engine adds stay
/// hidden when the statement spells their names.
#[test]
fn the_columns_the_engine_adds_stay_hidden() {
    for (cypher, statement) in statements() {
        for variable in ["x", "_x"] {
            let query = statement.replace("VAR", variable);
            let made_up = MADE_UP.replace("_x ", &format!("_{variable} "));
            let expected = run(cypher, &query);
            let result = run(cypher, &format!("{query} {made_up}"));
            assert_eq!(result.columns, expected.columns, "{query}");
        }
    }
}

/// How many nodes `statement` creates, which makes one `Log` per row it reads.
fn logs(cypher: bool, statement: &str, variable: &str) -> Value {
    let db = GrafeoDB::new_in_memory();
    let procedure = "CREATE PROCEDURE twice() RETURNS (VAR INTEGER) AS \
                     { UNWIND [1, 2, 2] AS y RETURN y AS VAR }";
    db.execute(&procedure.replace("VAR", variable)).unwrap();
    let query = statement.replace("VAR", variable);
    let result = if cypher {
        db.execute_cypher(&query)
    } else {
        db.execute(&query)
    };
    result.unwrap_or_else(|error| panic!("{query}: {error}"));
    let count = db.execute("MATCH (l:Log) RETURN count(l) AS c").unwrap();
    count.rows()[0][0].clone()
}

/// A write after a star runs once for each different row, under any name.
#[test]
fn a_write_after_a_star_runs_once_per_row() {
    for (statement, expected, languages) in [
        (
            "CALL { UNWIND [1, 2, 2] AS VAR RETURN DISTINCT * } CREATE (:Log)",
            2,
            &[true, false][..],
        ),
        (
            "CALL { UNWIND [1, 2] AS VAR RETURN * UNION UNWIND [2, 3] AS VAR RETURN * } \
             CREATE (:Log)",
            3,
            &[true, false],
        ),
        (
            "UNWIND [1, 2, 2] AS VAR WITH *, count(*) AS c CREATE (:Log)",
            2,
            &[true],
        ),
        (
            "CALL twice() RETURN DISTINCT * NEXT CREATE (:Log)",
            2,
            &[false],
        ),
        ("CALL { CALL twice() RETURN * } CREATE (:Log)", 3, &[false]),
    ] {
        for &cypher in languages {
            for variable in ["x", "_x", "__x"] {
                assert_eq!(
                    logs(cypher, statement, variable),
                    Value::Int64(expected),
                    "{statement} with {variable}, cypher: {cypher}"
                );
            }
        }
    }
}

/// The column a procedure declares is in a star too, though the statement
/// does not spell it.
#[test]
fn a_star_returns_the_columns_of_a_procedure() {
    for (statement, expected, languages) in [
        ("CALL twice() RETURN *", &[1, 2, 2][..], &[true, false][..]),
        ("CALL twice() RETURN DISTINCT *", &[1, 2], &[true, false]),
        (
            "CALL twice() RETURN * UNION CALL twice() RETURN *",
            &[1, 2],
            &[true, false],
        ),
        (
            "CALL twice() RETURN * ORDER BY 1 LIMIT 3",
            &[1, 2, 2],
            &[true, false],
        ),
        ("CALL twice() RETURN *, 7 AS k", &[1, 2, 2], &[true]),
    ] {
        for &cypher in languages {
            for variable in ["x", "_x", "`_x y`"] {
                let db = GrafeoDB::new_in_memory();
                db.execute(&format!(
                    "CREATE PROCEDURE twice() RETURNS ({variable} INTEGER) AS \
                     {{ UNWIND [1, 2, 2] AS y RETURN y AS {variable} }}"
                ))
                .unwrap();
                let result = if cypher {
                    db.execute_cypher(statement)
                } else {
                    db.execute(statement)
                }
                .unwrap_or_else(|error| panic!("{statement}: {error}"));
                let at = format!("{statement} with {variable}, cypher: {cypher}");
                assert_eq!(result.columns[0], variable.trim_matches('`'), "{at}");
                let mut values: Vec<i64> = result
                    .rows()
                    .iter()
                    .map(|row| row[0].as_int64().unwrap())
                    .collect();
                values.sort_unstable();
                assert_eq!(values, expected, "{at}");
            }
        }
    }
}

/// A `*` that ends the body of a procedure gives the body's variable under any name.
#[test]
fn a_star_in_the_body_of_a_procedure_returns_its_columns() {
    for (body, expected) in [
        ("UNWIND [1, 2, 2] AS VAR RETURN *", &[1, 2, 2][..]),
        ("UNWIND [1, 2, 2] AS VAR RETURN DISTINCT *", &[1, 2]),
    ] {
        for variable in ["x", "_x", "`_x y`"] {
            let db = GrafeoDB::new_in_memory();
            let body = body.replace("VAR", variable);
            db.execute(&format!(
                "CREATE PROCEDURE own() RETURNS ({variable} INTEGER) AS {{ {body} }}"
            ))
            .unwrap();
            let by_name = format!("CALL own() YIELD {variable} RETURN {variable}");
            for statement in ["CALL own() RETURN *", &by_name] {
                for language in ["gql", "cypher"] {
                    let at = format!("{language} `{statement}` of {{ {body} }}");
                    let result = db
                        .execute_language(statement, language, None)
                        .unwrap_or_else(|error| panic!("{at}: {error}"));
                    assert_eq!(result.columns, [variable.trim_matches('`')], "{at}");
                    let values = result.rows().iter().map(|row| row[0].as_int64().unwrap());
                    let mut values: Vec<i64> = values.collect();
                    values.sort_unstable();
                    assert_eq!(values, expected, "{at}");
                }
            }
        }
    }
}

/// What a `RETURN` without an alias gives, and the same with one.
const ITEMS: &[(&str, &str)] = &[
    ("n.i", "n.i AS v"),
    ("n.i + 1", "n.i + 1 AS v"),
    ("abs(n.i)", "abs(n.i) AS v"),
    ("-n.i", "-n.i AS v"),
    ("n.i > 1", "n.i > 1 AS v"),
    (
        "CASE WHEN n.i > 1 THEN 'a' END",
        "CASE WHEN n.i > 1 THEN 'a' END AS v",
    ),
    ("[n.i]", "[n.i] AS v"),
    ("{k: n.i}", "{k: n.i} AS v"),
    ("1", "1 AS v"),
    ("'x'", "'x' AS v"),
    ("n.i + $one", "n.i + $one AS v"),
    (
        "COUNT { MATCH (n)-[:E]->() }",
        "COUNT { MATCH (n)-[:E]->() } AS v",
    ),
    (
        "EXISTS { MATCH (n)-[:E]->() }",
        "EXISTS { MATCH (n)-[:E]->() } AS v",
    ),
    ("n.i, n.i + 1", "n.i AS v, n.i + 1 AS w"),
];

/// Cypher collects a pattern comprehension into a column it makes a name up for.
const COMPREHENSIONS: &[(&str, &str)] = &[
    ("[(n)-[e:E]->(m) | e.k]", "[(n)-[e:E]->(m) | e.k] AS v"),
    (
        "[(n)-[e:E]->(m) | e.k][0]",
        "[(n)-[e:E]->(m) | e.k][0] AS v",
    ),
    (
        "[(n)-[e:E]->(m) | e.k] + [1]",
        "[(n)-[e:E]->(m) | e.k] + [1] AS v",
    ),
    (
        "size([(n)-[e:E]->(m) | e.k])",
        "size([(n)-[e:E]->(m) | e.k]) AS v",
    ),
    (
        "n.i, [(n)-[e:E]->(m) | e.k]",
        "n.i AS v, [(n)-[e:E]->(m) | e.k] AS w",
    ),
];

/// Runs `statement` over three nodes, two of them alike, and gives the values
/// of each row, sorted, and how many `Log` nodes it created.
fn values_and_logs(cypher: bool, statement: &str) -> (Vec<Vec<String>>, Value) {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:W {i: 1}), (b:W {i: 2}), (c:W {i: 2}), \
         (a)-[:E {k: 1}]->(b), (b)-[:E {k: 2}]->(a), (c)-[:E {k: 2}]->(a)",
    )
    .unwrap();
    let values = HashMap::from([("one".to_string(), Value::Int64(1))]);
    let result = if cypher {
        db.execute_cypher_with_params(statement, values)
    } else {
        db.execute_with_params(statement, values)
    }
    .unwrap_or_else(|error| panic!("{statement}: {error}"));
    let of_row = |row: &Vec<Value>| {
        let mut values: Vec<String> = row.iter().map(|value| format!("{value:?}")).collect();
        values.sort();
        values
    };
    let mut rows: Vec<_> = result.rows().iter().map(of_row).collect();
    rows.sort();
    let logs = db.execute("MATCH (l:Log) RETURN count(l) AS c").unwrap();
    (rows, logs.rows()[0][0].clone())
}

/// A `*` stands for every column a body returns, also for one without an
/// alias: the rows, and what a write after it creates, are those of the same
/// statement with an alias.
#[test]
fn a_star_keeps_a_column_without_an_alias() {
    const BOTH: &[bool] = &[true, false];
    for (statement, languages) in [
        ("BODY RETURN *", BOTH),
        ("BODY RETURN DISTINCT *", BOTH),
        ("CALL { BODY RETURN * } RETURN *", BOTH),
        ("CALL { BODY RETURN DISTINCT * } RETURN *", BOTH),
        ("CALL { BODY RETURN * UNION BODY RETURN * } RETURN *", BOTH),
        (
            "CALL { CALL { MATCH (n:W) RETURN ITEM ORDER BY n.i LIMIT 2 } RETURN * } RETURN *",
            BOTH,
        ),
        ("BODY MATCH (m:W {i: 1}) RETURN *", BOTH),
        ("CALL { BODY RETURN * } CREATE (:Log)", BOTH),
        ("CALL { BODY RETURN DISTINCT * } CREATE (:Log)", BOTH),
        (
            "CALL { BODY RETURN * UNION BODY RETURN * } CREATE (:Log)",
            BOTH,
        ),
        ("BODY WITH * RETURN *", &[true]),
        ("BODY WITH DISTINCT * RETURN *", &[true]),
        ("BODY WITH *, count(*) AS c RETURN *", &[true]),
        ("BODY RETURN *, count(*) AS c", &[true]),
        ("CALL { BODY RETURN *, count(*) AS c } RETURN *", &[true]),
        ("BODY WITH *, count(*) AS c CREATE (:Log)", &[true]),
        ("BODY RETURN * NEXT RETURN *", &[false]),
        ("BODY RETURN DISTINCT * NEXT RETURN *", &[false]),
        ("BODY RETURN DISTINCT * NEXT CREATE (:Log)", &[false]),
    ] {
        let statement = statement.replace("BODY", "CALL { MATCH (n:W) RETURN ITEM }");
        for &cypher in languages {
            let comprehensions = if cypher { COMPREHENSIONS } else { &[] };
            for (item, named) in ITEMS.iter().chain(comprehensions) {
                let query = statement.replace("ITEM", item);
                // Each side makes up its own name for a comprehension, so the columns of a UNION
                // have two names until they get an alias.
                if query.contains("UNION") && item.contains("| e.k]") {
                    let error = database().execute_cypher(&query).expect_err(&query);
                    let text = "must return the same columns";
                    assert!(error.to_string().contains(text), "{query}: {error}");
                    continue;
                }
                let expected = values_and_logs(cypher, &statement.replace("ITEM", named));
                assert_ne!(expected, (Vec::new(), Value::Int64(0)), "{query}");
                assert_eq!(
                    values_and_logs(cypher, &query),
                    expected,
                    "{query}, cypher: {cypher}"
                );
            }
        }
    }
}

/// The column a `WHERE` or a `WITH` collects a pattern comprehension into is
/// none of the statement's.
#[test]
fn a_star_hides_the_column_of_a_comprehension_in_a_where() {
    let list = "[(n)-[e:E]->(m) | e.k]";
    for (query, columns) in [
        (
            format!("MATCH (n:W) WHERE size({list}) > 0 RETURN *"),
            &["n"][..],
        ),
        (
            format!("MATCH (n:W) WITH n, {list} AS l RETURN *"),
            &["l", "n"],
        ),
        (
            format!("MATCH (n:W) WITH * WHERE size({list}) > 0 RETURN DISTINCT *"),
            &["n"],
        ),
        (
            format!("CALL {{ MATCH (n:W) WHERE size({list}) > 0 RETURN * }} RETURN *"),
            &["n"],
        ),
        (
            format!("CALL {{ MATCH (n:W) RETURN size({list}) AS s }} RETURN *"),
            &["s"],
        ),
    ] {
        let mut returned = run(true, &query).columns;
        returned.sort();
        assert_eq!(returned, columns, "{query}");
    }
}

/// Two bodies may return the same expression without an alias. A clause that
/// reads no `*` by name keeps every row, and a `*` that has to tell the rows
/// apart by name is refused.
#[test]
fn two_bodies_that_return_one_expression() {
    const BOTH: &[bool] = &[true, false];
    const TWICE: &str = "CALL { MATCH (n:W) RETURN ITEM } CALL { MATCH (n:W) RETURN ITEM }";
    // The rows a `CREATE` runs for, over three nodes, or `None` for an error
    for (statement, expected, languages) in [
        ("TWICE CREATE (:Log)", Some(9), BOTH),
        ("TWICE MATCH (m:W {i: 1}) CREATE (:Log)", Some(9), BOTH),
        ("CALL { TWICE RETURN * } CREATE (:Log)", Some(9), BOTH),
        (
            "CALL { TWICE RETURN * UNION ALL TWICE RETURN * } CREATE (:Log)",
            Some(18),
            BOTH,
        ),
        (
            "CALL { CALL { MATCH (n:W) RETURN ITEM } RETURN * } \
             CALL { CALL { MATCH (n:W) RETURN ITEM } RETURN * } CREATE (:Log)",
            Some(9),
            BOTH,
        ),
        ("TWICE WITH * CREATE (:Log)", Some(9), &[true]),
        ("TWICE RETURN * NEXT CREATE (:Log)", Some(9), &[false]),
        // At the top level a DISTINCT compares both columns by position
        ("TWICE WITH DISTINCT * CREATE (:Log)", Some(4), &[true]),
        (
            "TWICE RETURN DISTINCT * NEXT CREATE (:Log)",
            Some(4),
            &[false],
        ),
        ("TWICE RETURN *", None, BOTH),
        ("CALL { TWICE RETURN DISTINCT * } CREATE (:Log)", None, BOTH),
        (
            "CALL { TWICE RETURN * UNION TWICE RETURN * } CREATE (:Log)",
            None,
            BOTH,
        ),
        ("TWICE WITH *, count(*) AS c CREATE (:Log)", None, &[true]),
        ("TWICE RETURN *, count(*) AS c", None, &[true]),
    ] {
        for item in ["n.i + 1", "abs(n.i)", "[n.i]"] {
            let query = statement.replace("TWICE", TWICE).replace("ITEM", item);
            for &cypher in languages {
                let db = GrafeoDB::new_in_memory();
                db.execute("INSERT (:W {i: 1}), (:W {i: 2}), (:W {i: 2})")
                    .unwrap();
                let result = if cypher {
                    db.execute_cypher(&query)
                } else {
                    db.execute(&query)
                };
                let at = format!("{query}, cypher: {cypher}");
                if let Some(expected) = expected {
                    result.unwrap_or_else(|error| panic!("{at}: {error}"));
                    let logs = db.execute("MATCH (l:Log) RETURN count(l) AS c").unwrap();
                    assert_eq!(logs.rows()[0][0], Value::Int64(expected), "{at}");
                } else {
                    let error = result.expect_err(&at).to_string();
                    let text = format!("duplicate column name '{item}'");
                    assert!(error.contains(&text), "{at}: {error}");
                }
            }
        }
    }
}

/// A variable, a property and an aggregate that two bodies return stay refused.
#[test]
fn two_bodies_do_not_return_one_name() {
    for item in ["n", "n.i", "count(n)", "n.i + 1 AS v"] {
        let body = format!("CALL {{ MATCH (n:X) RETURN {item} }}");
        let query = format!("{body} {body} CREATE (:Log)");
        for cypher in [true, false] {
            let db = database();
            let result = if cypher {
                db.execute_cypher(&query)
            } else {
                db.execute(&query)
            };
            let error = result.expect_err(&query).to_string();
            assert!(error.contains("already declared"), "{query}: {error}");
        }
    }
}
