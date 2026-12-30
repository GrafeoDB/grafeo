//! `WITH DISTINCT *` compares what a `*` stands for: the variables of the statement, and not the
//! columns the engine adds for its unnamed nodes and edges or for the parts of a path.
//! `MATCH (a)-->() WITH DISTINCT * RETURN a.name` gave `a` once per edge.
//!
//! The oracle is the same clause with every variable by name.
//!
//! Reported by weeksie in #873.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main distinct_star::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const GQL: &[&str] = &["gql"];
const CYPHER: &[&str] = &["cypher"];
const BOTH: &[&str] = &["gql", "cypher"];

/// Two nodes with two edges one way and one back, and procedures that return the numbers 1 to 3
/// as `m`, as `_m` and as `_m n`, and the numbers 1, 2 and 2 as `_x`.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (a:W {i: 1})-[:E {k: 1}]->(b:W {i: 2}), (b)-[:E {k: 2}]->(a), \
         (a)-[:E {k: 3}]->(b)",
        "CREATE PROCEDURE three() RETURNS (m INTEGER) AS { UNWIND [1, 2, 3] AS m RETURN m }",
        "CREATE PROCEDURE hidden() RETURNS (_m INTEGER) AS { UNWIND [1, 2, 3] AS _m RETURN _m }",
        "CREATE PROCEDURE quoted() RETURNS (`_m n` INTEGER) AS \
         { UNWIND [1, 2, 3] AS m RETURN m AS `_m n` }",
        "CREATE PROCEDURE twice() RETURNS (_x INTEGER) AS { UNWIND [1, 2, 2] AS y RETURN y AS _x }",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// The rows of `query`, sorted by their text.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    rows
}

fn value(db: &GrafeoDB, language: &str, query: &str) -> Value {
    let result = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    result.rows()[0][0].clone()
}

/// Clauses with the variables they give and how many different rows those have.
const CLAUSES: &[(&str, &str, usize, &[&str])] = &[
    // An unnamed node, edge or both
    ("MATCH (n:W)-[:E]->()", "n", 2, BOTH),
    ("MATCH ()-[:E]->(n)", "n", 2, BOTH),
    ("MATCH ()-[e:E]->()", "e", 3, BOTH),
    ("MATCH (n:W)-[:E]->(m)", "n, m", 2, BOTH),
    // A name of the form the engine gives its own columns, spelled by the statement
    ("MATCH ()-[_anon_edge_0:E]->()", "_anon_edge_0", 3, BOTH),
    ("MATCH (n:W)-[e:E]->()", "n, e", 3, BOTH),
    ("MATCH (n:W), ()", "n", 2, BOTH),
    ("MATCH (n:W)-[:E]->()-[:E]->(m)", "n, m", 2, BOTH),
    ("MATCH (n:W) OPTIONAL MATCH (n)-[:E]->()", "n", 2, BOTH),
    ("OPTIONAL MATCH (n:W {i: 7})-[:E]->()", "n", 1, BOTH),
    ("MATCH (n:W)-[:E]->() MATCH (m)-[:E]->()", "n, m", 4, BOTH),
    // An unnamed variable-length edge
    ("MATCH (n:W)-[:E*0..1]-()", "n", 2, CYPHER),
    ("MATCH (n:W)-[:E*1..2]->(m)", "n, m", 4, CYPHER),
    ("MATCH (n:W)-[:E]-{0,1}()", "n", 2, GQL),
    // A path stays apart by its own nodes and edges
    ("MATCH p = (n:W)-[:E]->()", "n, p", 3, BOTH),
    ("MATCH p = (n:W)-[:E*1..2]->()", "n, p", 7, CYPHER),
    ("MATCH p = ()-[:E]->{1,2}()", "p", 7, GQL),
    (
        "MATCH p = allShortestPaths((n:W {i: 1})-[:E*]->(m:W {i: 2}))",
        "n, m, p",
        2,
        CYPHER,
    ),
    // Values, a property among them
    (
        "MATCH (n:W)-[:E]->() WITH n, n.i % 1 AS z MATCH (n)-->()",
        "n, z",
        2,
        BOTH,
    ),
    (
        "UNWIND [1, 1.0, 2, null, null] AS x MATCH (:W)",
        "x",
        3,
        BOTH,
    ),
    ("MATCH (n:W)-[:E]->() LET z = 5", "n, z", 2, GQL),
    ("FOR x IN [1, 1, 2] MATCH (:W)", "x", 2, GQL),
    // A name of the statement that starts like the engine's own
    ("MATCH (_n:W)-[:E]->()", "_n", 2, BOTH),
    ("UNWIND [1, 2, 2] AS _x MATCH (:W)", "_x", 2, BOTH),
    (
        "UNWIND [1, 2, 2] AS _anon_0 MATCH (:W)-[:E]->()",
        "_anon_0",
        2,
        BOTH,
    ),
    (
        "UNWIND [1, 2, 2] AS _anon_edge_0 MATCH (:W)-[:E]->()",
        "_anon_edge_0",
        2,
        BOTH,
    ),
    ("UNWIND [1, 2, 2] AS `_a b` MATCH (:W)", "`_a b`", 2, BOTH),
    (
        "UNWIND [1, 2, 2] AS x UNWIND [1, 2] AS _y MATCH (:W)",
        "x, _y",
        4,
        BOTH,
    ),
    // A condition with a subquery, which adds a column of its own
    (
        "MATCH (n:W)-[:E]->() WHERE EXISTS { MATCH (n)-[:E {k: 2}]->() } OR n.i = 1",
        "n",
        2,
        BOTH,
    ),
    // What a subquery and a procedure return
    (
        "MATCH (n:W)-[:E]->() CALL (n) { RETURN n.i AS k }",
        "n, k",
        2,
        BOTH,
    ),
    ("MATCH (n:W)-[:E]->() CALL three() YIELD m", "n, m", 6, BOTH),
    (
        "MATCH (n:W)-[:E]->() CALL hidden() YIELD _m",
        "n, _m",
        6,
        BOTH,
    ),
];

/// `WITH DISTINCT *` gives the rows of `WITH DISTINCT` and every variable by name, whatever comes
/// after it.
#[test]
fn a_star_is_every_variable_by_name() {
    let db = database();
    for &(clause, variables, different, languages) in CLAUSES {
        for language in languages {
            let named = format!("{clause} WITH DISTINCT {variables} RETURN {variables}");
            let named = rows(&db, language, &named);
            assert_eq!(named.len(), different, "{language} `{clause}`");
            for end in [
                format!("RETURN {variables}"),
                format!("WITH * RETURN {variables}"),
                format!("WITH DISTINCT * RETURN {variables}"),
                format!("ORDER BY {variables} LIMIT 50 RETURN {variables}"),
            ] {
                let star = format!("{clause} WITH DISTINCT * {end}");
                assert_eq!(rows(&db, language, &star), named, "{language} `{star}`");
            }
            let counted = format!("{clause} WITH DISTINCT * RETURN count(*) AS c");
            assert_eq!(
                value(&db, language, &counted),
                Value::Int64(i64::try_from(different).unwrap()),
                "{language} `{counted}`"
            );
        }
    }
}

/// The rows a GQL statement hands to the one after `NEXT` are as different.
#[test]
fn a_returned_star_hands_different_rows_to_the_next_statement() {
    let db = database();
    for &(clause, variables, different, languages) in CLAUSES {
        if !languages.contains(&"gql") {
            continue;
        }
        let named = format!("{clause} WITH DISTINCT {variables} RETURN {variables}");
        for page in ["", " ORDER BY 1 LIMIT 50"] {
            let next = format!("{clause} RETURN DISTINCT *{page} NEXT RETURN {variables}");
            let next = rows(&db, "gql", &next);
            assert_eq!(next.len(), different, "`{clause}`{page}");
            assert_eq!(next, rows(&db, "gql", &named), "`{clause}`{page}");
        }
    }
}

/// Patterns that close a cycle, also through an unnamed node, where the optimizer binds a node or
/// an edge a second time under a name of its own.
#[test]
fn a_cycle_through_an_unnamed_node() {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(1, 5) AS i INSERT (:W {i: i})")
        .unwrap();
    db.execute("MATCH (a:W), (b:W) WHERE a.i <> b.i INSERT (a)-[:E]->(b)")
        .unwrap();
    for (pattern, variables, different) in [
        ("(a:W)-[:E]->()-[:E]->(a)", "a", 5),
        ("(a:W)-[:E]->()-[:E]->()-[:E]->(a)", "a", 5),
        ("(a:W)-[:E]->()-[:E]->(b)-[:E]->(a)", "a, b", 20),
        ("()-[:E]->(a:W {i: 1})-[:E]->(b)-[:E]->(a)", "a, b", 4),
        (
            "(a:W)-[:E]->()-[:E]->(b:W)-[:E]->(c)-[:E]->(a)",
            "a, b, c",
            80,
        ),
        ("(a:W)-[e:E]->()-[:E]->(b), (b)-[:E]->(a)", "a, b, e", 60),
    ] {
        for language in BOTH {
            let named = rows(
                &db,
                language,
                &format!("MATCH {pattern} WITH DISTINCT {variables} RETURN {variables}"),
            );
            assert_eq!(named.len(), different, "{language} `{pattern}`");
            assert_eq!(
                rows(
                    &db,
                    language,
                    &format!("MATCH {pattern} WITH DISTINCT * RETURN {variables}")
                ),
                named,
                "{language} `{pattern}`"
            );
        }
    }
}

/// With no variable every row is the same one.
#[test]
fn rows_without_a_variable_are_one_row() {
    let db = database();
    for language in BOTH {
        for (clause, expected) in [
            ("MATCH (:W)-[:E]->()", 1),
            ("MATCH ()", 1),
            ("MATCH (:Nobody)", 0),
        ] {
            let query = format!("{clause} WITH DISTINCT * RETURN count(*) AS c");
            assert_eq!(
                value(&db, language, &query),
                Value::Int64(expected),
                "{language} `{query}`"
            );
        }
    }
}

/// The columns of a `CALL` without `YIELD` count, also one that starts with an underscore: the
/// procedure declares it, the engine did not make it up.
#[test]
fn a_call_without_a_yield() {
    let db = database();
    for (call, expected) in [
        ("CALL three()", 6),
        ("CALL hidden()", 6),
        ("CALL quoted()", 6),
        ("CALL twice()", 4),
    ] {
        for language in BOTH {
            let clause = format!("MATCH (n:W)-[:E]->() {call}");
            assert_eq!(
                rows(&db, language, &format!("{clause} RETURN DISTINCT *")).len(),
                expected,
                "{language} `{clause}`"
            );
            assert_eq!(
                value(
                    &db,
                    language,
                    &format!("{clause} WITH DISTINCT * RETURN count(n) AS c")
                ),
                Value::Int64(i64::try_from(expected).unwrap()),
                "{language} `{clause}`"
            );
        }
    }
}

/// A procedure's `_x` keeps its different rows where the call stands alone, after another clause,
/// in a body and behind an alias, and a write runs once for each of them.
#[test]
fn a_procedure_column_with_an_underscore() {
    let db = database();
    for (query, expected, languages) in [
        ("CALL twice() WITH DISTINCT * RETURN count(*) AS c", 2, BOTH),
        (
            "CALL twice() RETURN DISTINCT * NEXT RETURN count(*) AS c",
            2,
            GQL,
        ),
        (
            "CALL twice() WITH * WITH DISTINCT * RETURN count(*) AS c",
            2,
            BOTH,
        ),
        (
            "CALL twice() YIELD _x AS `_q r` WITH DISTINCT * RETURN count(*) AS c",
            2,
            BOTH,
        ),
        (
            "CALL { CALL twice() YIELD _x RETURN _x } WITH DISTINCT * RETURN count(*) AS c",
            2,
            BOTH,
        ),
        (
            "MATCH (n:W) OPTIONAL CALL twice() WITH DISTINCT * RETURN count(*) AS c",
            4,
            GQL,
        ),
        (
            "CALL twice() CALL (*) { MATCH (n)-[:E {k: 1}]->(m) RETURN m.i AS j } \
             WITH DISTINCT * RETURN count(*) AS c",
            2,
            CYPHER,
        ),
        // The two nodes, not a row per edge
        (
            "MATCH (n:W)-[:E]->() CALL { CALL twice() RETURN 1 AS o } \
             WITH DISTINCT * RETURN count(*) AS c",
            2,
            BOTH,
        ),
        (
            "CALL twice() MATCH (n:W {i: 1})-[:E]->() WITH DISTINCT * \
             SET n.c = coalesce(n.c, 0) + 1 RETURN max(n.c) AS c",
            2,
            BOTH,
        ),
    ] {
        for language in languages {
            db.execute("MATCH (n:W) REMOVE n.c").unwrap();
            assert_eq!(
                value(&db, language, query),
                Value::Int64(expected),
                "{language} `{query}`"
            );
        }
    }
}

/// A write after the star runs once for each row a procedure's `_x` tells apart.
#[test]
fn a_write_after_a_procedure_column_with_an_underscore() {
    for language in BOTH {
        let db = database();
        db.execute_language("CALL twice() WITH DISTINCT * CREATE (:Log)", language, None)
            .unwrap();
        assert_eq!(
            value(&db, language, "MATCH (l:Log) RETURN count(l) AS c"),
            Value::Int64(2),
            "{language}"
        );
    }
}

/// A name written with an escape is the statement's own: `"\u005fa"` is `_a`.
#[test]
fn a_name_written_with_an_escape() {
    let db = database();
    for (query, expected) in [
        (
            r#"FOR "\u005fa" IN [1, 2, 2] WITH DISTINCT * RETURN count(*) AS c"#,
            2,
        ),
        (
            r#"FOR "\u005fa b" IN [1, 2, 2] WITH DISTINCT * RETURN count(*) AS c"#,
            2,
        ),
        // The unnamed node gets another name: this was "Variable '_anon_0' holds a value"
        (
            r#"LET "\u005fanon_0" = 5 MATCH (:W)-[:E]->(b) RETURN count(b.i) AS c"#,
            3,
        ),
    ] {
        assert_eq!(
            value(&db, "gql", query),
            Value::Int64(expected),
            "`{query}`"
        );
    }
}

/// A `WHERE`, the items beside the `*` and the clauses before it take part.
#[test]
fn what_stands_around_the_star() {
    for (query, expected, languages) in [
        (
            "WITH DISTINCT * WHERE n.i = 1 RETURN count(*) AS c",
            1,
            BOTH,
        ),
        (
            "WITH DISTINCT * MATCH (n)-[e:E]->() RETURN count(e) AS c",
            3,
            BOTH,
        ),
        ("WITH DISTINCT *, 5 AS z RETURN count(*) AS c", 2, CYPHER),
        ("WITH DISTINCT *, n.i AS _z RETURN sum(_z) AS c", 3, CYPHER),
        (
            "WITH *, 1 AS z WITH DISTINCT * RETURN count(*) AS c",
            2,
            CYPHER,
        ),
        (
            "SET n.c = coalesce(n.c, 0) + 1 WITH DISTINCT * RETURN count(*) AS c",
            2,
            BOTH,
        ),
        // The DISTINCT reads every row, so every write before it is done
        (
            "CREATE (:Log) WITH DISTINCT * MATCH (l:Log) RETURN count(l) AS c",
            6,
            CYPHER,
        ),
    ] {
        for language in languages {
            let query = format!("MATCH (n:W)-[:E]->() {query}");
            assert_eq!(
                value(&database(), language, &query),
                Value::Int64(expected),
                "{language} `{query}`"
            );
        }
    }
}

/// A write after it runs once for each different row, and a `SKIP` counts those: it deleted the
/// first node too.
#[test]
fn a_write_after_the_star_runs_once_per_row() {
    let starts = [
        ("MATCH (n:W)-[:E]->() WITH DISTINCT *", BOTH),
        ("MATCH (n:W)-[:E]->() RETURN DISTINCT * NEXT", GQL),
    ];
    for (start, languages) in starts {
        for language in languages {
            for (write, read, expected) in [
                (
                    "MATCH (n)-[e:E]->() SET e.c = coalesce(e.c, 0) + 1",
                    "MATCH ()-[e:E]->() RETURN e.c",
                    vec![1, 1, 1],
                ),
                (
                    "CREATE (:Seen {i: n.i})",
                    "MATCH (s:Seen) RETURN s.i ORDER BY s.i",
                    vec![1, 2],
                ),
                (
                    "WITH n ORDER BY n.i SKIP 1 DETACH DELETE n",
                    "MATCH (n:W) RETURN n.i",
                    vec![1],
                ),
            ] {
                // No WITH may follow NEXT
                if start.ends_with("NEXT") && write.starts_with("WITH") {
                    continue;
                }
                let db = database();
                let query = format!("{start} {write}");
                db.execute_language(&query, language, None)
                    .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
                let left: Vec<Value> = db
                    .execute(read)
                    .unwrap()
                    .rows()
                    .iter()
                    .map(|row| row[0].clone())
                    .collect();
                let expected: Vec<Value> = expected.into_iter().map(Value::Int64).collect();
                assert_eq!(left, expected, "{language} `{query}`");
            }
        }
    }
}

/// Two routes from `a:S` to `b:T` over another node, two of three steps from `a:A` to `c:C` that
/// share their last edge, and two parallel edges from `a:P`.
fn routes() -> GrafeoDB {
    let db = database();
    for statement in [
        "INSERT (s:S {i: 10}), (t:T {i: 20}), (u:U {i: 31}), (v:U {i: 32}), \
         (s)-[:F]->(u), (s)-[:F]->(v), (u)-[:F]->(t), (v)-[:F]->(t)",
        "INSERT (a:A {i: 41}), (p:M {i: 42}), (q:M {i: 43}), (b:M {i: 44}), (c:C {i: 45}), \
         (a)-[:G]->(p), (a)-[:G]->(q), (p)-[:G]->(b), (q)-[:G]->(b), (b)-[:G]->(c)",
        "INSERT (a:P {i: 50})-[:H {k: 1}]->(b:Q {i: 51}), (a)-[:H {k: 2}]->(b)",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// How often a write behind each star over `clause` runs.
fn writes_behind_a_star(clause: &str, language: &str) -> Vec<(String, i64)> {
    let mut ends = vec!["WITH DISTINCT * CREATE (:Log)"];
    if language == "gql" {
        ends.push("RETURN DISTINCT * NEXT INSERT (:Log)");
    }
    ends.into_iter()
        .map(|end| {
            let db = routes();
            let query = format!("{clause} {end}");
            db.execute_language(&query, language, None)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
            match value(&db, "gql", "MATCH (l:Log) RETURN count(l) AS c") {
                Value::Int64(count) => (query, count),
                other => panic!("{language} `{query}`: {other:?}"),
            }
        })
        .collect()
}

/// No variable tells apart the routes of a repeated pattern that names nothing, nor two parallel
/// edges of one in parentheses.
#[test]
fn a_repeated_pattern_without_a_name_is_no_difference() {
    for (clause, expected) in [
        ("MATCH (a:S)-[:F]->{2}(b:T)", 1),
        ("MATCH (a:S) (()-[:F]->()){2} (b:T)", 1),
        ("MATCH (:A) (()-[:G]->()){3} (:C)", 1),
        ("MATCH (x:A)-[:G]->{3}(t:C)", 1),
        ("MATCH (a:S) (()-[:F]->()-[:F]->()){1} (b:T)", 1),
        ("MATCH DIFFERENT EDGES (:S) (()-[:F]->()){2} (:T)", 1),
        // Conditions, for which the edge or the path gets a name
        ("MATCH (:P) (()-[:H WHERE 1 = 1]->()){1,2} (b)", 1),
        ("MATCH (:S) (()-[:F]->(:U|T)){2} (:T)", 1),
        // The edges or the path have a name
        ("MATCH (:S) (()-[f:F]->()){2} (:T)", 2),
        ("MATCH (:A)-[g:G]->{3}(:C)", 2),
        ("MATCH (a:S) (q = ()-[:F]->()){2} (b:T)", 2),
        // Parallel edges
        ("MATCH (a:P)-[:H]->(b)", 1),
        ("MATCH ((x:P)-[:H]->(y))", 1),
        ("MATCH (a:P)-[h:H]->(b)", 2),
    ] {
        for (query, count) in writes_behind_a_star(clause, "gql") {
            assert_eq!(count, expected, "`{query}`");
        }
    }
}

/// A name in a repeated pattern is the list of its elements (ISO/IEC 39075:2024 16.7), so the rows
/// differ by the route.
#[test]
fn a_repeated_pattern_differs_by_the_elements_it_names() {
    for (clause, expected) in [
        ("MATCH (a:S) ((x)-[:F]->(y)){2} (b:T)", 2),
        ("MATCH (a:S) (()-[:F]->(y)){2} (b:T)", 2),
        ("MATCH (a:S) ((x)-[:F]->()){2} (b:T)", 2),
        ("MATCH (a:S) ((x)-[:F]->(y)){1,2} (b)", 4),
        ("MATCH (a:S) ((x)-[:F]->(y) WHERE x.i < 40){2} (b:T)", 2),
        ("MATCH TRAIL (a:S) ((x)-[:F]->(y)){2} (b:T)", 2),
        ("MATCH (a:S) ((x)-[:F]->(y)){2} (b:T), (a)-[:F]->(c)", 4),
        ("MATCH (a:S) OPTIONAL MATCH (a) ((x)-[:F]->(y)){2} (b:T)", 2),
        ("MATCH ((x)-[:F]->(y)){2}", 2),
        ("MATCH (:P) ((x)-[:H {k: 1}]->(y)){1,2} (b)", 1),
        ("MATCH (:S) ((x)-[f:F]->(y)){2} (:T)", 2),
        ("MATCH DIFFERENT EDGES (:S) ((x)-[:F]->(y)){2} (:T)", 2),
        // The routes share their last edge
        ("MATCH (:A) ((x)-[:G]->(y)){3} (:C)", 2),
        ("MATCH (:A) (()-[:G]->(y)){3} (:C)", 2),
        ("MATCH (:A) ((x)-[:G]->(y)){1,3} (:C)", 2),
        // Two edges in the pattern
        ("MATCH (a:S) (()-[:F]->(y)-[:F]->()){1} (b:T)", 2),
        ("MATCH (a:S) ((x)-[:F]->(y)-[:F]->(z)){1,2} (b:T)", 2),
        // The lists of two parallel edges' nodes are the same
        ("MATCH (a:P) ((x)-[:H]->(y)){1} (b)", 1),
        // The names of a pattern in a body stay there
        (
            "MATCH (a:S) CALL (a) { MATCH (a) ((x)-[:F]->(y)){2} (b:T) RETURN b }",
            1,
        ),
    ] {
        for (query, count) in writes_behind_a_star(clause, "gql") {
            assert_eq!(count, expected, "`{query}`");
        }
    }
}

/// The lists are columns of a returned `*`, and nothing else the engine adds is.
#[test]
fn a_star_returns_the_lists_of_a_repeated_pattern() {
    let db = routes();
    for (query, columns) in [
        (
            "MATCH (a:S) ((x)-[:F]->(y)){2} (b:T) WITH DISTINCT * RETURN *",
            &["a", "b", "x", "y"][..],
        ),
        (
            "MATCH (a:S) ((x)-[:F]->(y)){2} (b:T) RETURN DISTINCT * NEXT RETURN *",
            &["a", "b", "x", "y"],
        ),
        (
            "MATCH (a:S) ((x)-[:F]->(y)-[:F]->()){1} (b:T) WITH DISTINCT * RETURN *",
            &["a", "b", "x", "y"],
        ),
        (
            "MATCH (a:S) CALL (a) { MATCH (a) ((x)-[:F]->(y)){2} (b:T) WITH DISTINCT * RETURN x, y } \
             RETURN *",
            &["a", "x", "y"],
        ),
        (
            "MATCH (u:S) OPTIONAL MATCH ((x)-[:F]->(y) WHERE x.i = u.i){1} WITH DISTINCT * RETURN *",
            &["u", "x", "y"],
        ),
    ] {
        let result = db
            .execute(query)
            .unwrap_or_else(|error| panic!("`{query}`: {error}"));
        let mut found = result.columns.clone();
        found.sort();
        assert_eq!(found, columns, "`{query}`");
        assert_eq!(result.rows().len(), 2, "`{query}`");
    }
}

/// The path of a search, a path of its own, a hop that may be absent, and a longer Cypher hop.
#[test]
fn a_path_without_a_name_is_no_difference() {
    for (clause, expected, languages) in [
        ("MATCH (a:S)-[:F]->()-[:F]->(b:T)", 1, BOTH),
        ("MATCH p = (a:S)-[:F]->()-[:F]->(b:T)", 2, BOTH),
        ("MATCH ALL SHORTEST (a:S)-[:F]->{1,3}(b:T)", 1, GQL),
        ("MATCH p = ALL SHORTEST (a:S)-[:F]->{1,3}(b:T)", 2, GQL),
        ("MATCH (a:S)-[:F]->?(b)", 3, GQL),
        ("MATCH (a:S)-[:F*2]->(b:T)", 1, CYPHER),
        ("MATCH (a:S)-[f:F*2]->(b:T)", 2, CYPHER),
        ("MATCH p = (a:S)-[:F*2]->(b:T)", 2, CYPHER),
        ("MATCH (a:A)-[f:G*3]->(b:C)", 2, CYPHER),
    ] {
        for language in languages {
            for (query, count) in writes_behind_a_star(clause, language) {
                assert_eq!(count, expected, "{language} `{query}`");
            }
        }
    }
}

/// A body returns its columns whatever the engine calls them: a pattern comprehension without an
/// alias is `_anon_0`.
#[test]
fn a_column_of_a_body_without_an_alias() {
    const LIST: &str = "[(n)-[e:E]->(m) | e.k]";
    for item in [
        LIST.to_string(),
        format!("{LIST}[0]"),
        format!("{LIST} + [1]"),
        format!("size({LIST})"),
        format!("[{LIST}]"),
        format!("{{a: {LIST}}}"),
        format!("{LIST}, {LIST}[0] AS f"),
        "n.i".to_string(),
        "COUNT { (n)-->() }".to_string(),
    ] {
        let clause = format!("CALL {{ MATCH (n:W) RETURN {item} }}");
        for (query, count) in writes_behind_a_star(&clause, "cypher") {
            assert_eq!(count, 2, "`{query}`");
        }
    }
}

/// The body of a `CALL (*)` has the columns of the row it runs for: six rows with `_x` and `n.i`
/// of 1 or 2 for each, the row of `_x = 2` twice.
#[test]
fn a_star_in_a_body_that_imports_every_column() {
    assert_eq!(
        value(
            &database(),
            "cypher",
            "CALL twice() CALL (*) { MATCH (n:W)-[:E]->() WITH DISTINCT * RETURN n.i AS j } \
             RETURN count(*) AS c"
        ),
        Value::Int64(6)
    );
}
