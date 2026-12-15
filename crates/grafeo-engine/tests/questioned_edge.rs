//! GQL's questioned edge pattern (`->?`): zero or one edge, both of them
//! (ISO/IEC 39075:2024 22.3 GR 3 d) iii)). The match without the edge is there
//! also when an edge exists, and binds both ends to one node. The one
//! difference from `{0,1}` is the edge variable: a single edge, or null for
//! the match without one, where `{0,1}` binds a list (16.7).
//!
//! The oracle of the matrix is the same pattern with `{0,1}`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main questioned_edge::
//! ```

#![cfg(feature = "gql")]

use grafeo_engine::GrafeoDB;

/// Alix knows Gus twice (`w` 1 and 2) and Gus knows Alix (3); Gus likes
/// Vincent (4), who knows himself (5); Alix lives in Amsterdam (6). Mia has
/// no edge.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (:Person {name: 'Alix', n: 0}), (:Person {name: 'Gus', n: 0}), \
         (:Person {name: 'Vincent', n: 0}), (:Person {name: 'Mia', n: 0}), \
         (:City {name: 'Amsterdam', n: 0})",
        "MATCH (a {name: 'Alix'}), (g {name: 'Gus'}), (v {name: 'Vincent'}), \
         (c {name: 'Amsterdam'}) \
         INSERT (a)-[:KNOWS {w: 1}]->(g), (a)-[:KNOWS {w: 2}]->(g), (g)-[:KNOWS {w: 3}]->(a), \
         (g)-[:LIKES {w: 4}]->(v), (v)-[:KNOWS {w: 5}]->(v), (a)-[:LIVES_IN {w: 6}]->(c)",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

/// The rows of `query`, each value written out, sorted.
fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<String>> {
    let result = db
        .execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"));
    let mut rows: Vec<Vec<String>> = result
        .rows()
        .iter()
        .map(|row| row.iter().map(|value| value.to_string()).collect())
        .collect();
    rows.sort();
    rows
}

/// Asserts the rows of `query`, in any order.
fn assert_rows(db: &GrafeoDB, query: &str, expected: &[&[&str]]) {
    let mut expected: Vec<Vec<String>> = expected
        .iter()
        .map(|row| row.iter().map(|value| (*value).to_string()).collect())
        .collect();
    expected.sort();
    assert_eq!(rows(db, query), expected, "{query}");
}

/// The standard's own example: Alix knows Gus. Three rows, the two without
/// the edge among them.
#[test]
fn the_match_without_the_edge_is_there_also_when_an_edge_exists() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:Person {name: 'Alix'})-[:KNOWS]->(:Person {name: 'Gus'})")
        .unwrap();
    assert_rows(
        &db,
        "MATCH (a:Person)-[:KNOWS]->?(b:Person) RETURN a.name, b.name",
        &[
            &["\"Alix\"", "\"Alix\""],
            &["\"Alix\"", "\"Gus\""],
            &["\"Gus\"", "\"Gus\""],
        ],
    );
}

/// Every place a questioned edge can stand in a pattern, with the columns
/// that do not read the edge: the rows of `{0,1}`.
const PATTERNS: &[&str] = &[
    // The ends
    "MATCH (a)-[:KNOWS]->?(b) RETURN a.name, b.name",
    "MATCH (a:Person)-[:KNOWS]->?(b:Person) RETURN a.name, b.name",
    "MATCH (a:Person)-[:LIVES_IN]->?(b:City) RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]->?(b {name: 'Gus'}) RETURN a.name, b.name",
    "MATCH (a {name: 'Gus'})-[:KNOWS]->?(b) RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]->?(b WHERE b.name <> 'Gus') RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]->?(b IS Person|City) RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]->?(b) WHERE b.name = 'Alix' RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]->?(b) WHERE a.name = 'Alix' RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]->?(b) WHERE a <> b RETURN a.name, b.name",
    "MATCH ()-[:KNOWS]->?(b) RETURN b.name",
    "MATCH (a)-[:KNOWS]->?() RETURN a.name",
    // The edge: direction, types, none of the type
    "MATCH (a)<-[:KNOWS]-?(b) RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS]-?(b) RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS|LIKES]->?(b) RETURN a.name, b.name",
    "MATCH (a)-[]->?(b) RETURN a.name, b.name",
    "MATCH (a)-[:NEVER]->?(b) RETURN a.name, b.name",
    "MATCH (a)-[:KNOWS {w: 2}]->?(b) RETURN a.name, b.name",
    "MATCH (a)-[x:KNOWS WHERE x.w > 2]->?(b) RETURN a.name, b.name",
    // Both ends one node
    "MATCH (a)-[:KNOWS]->?(a) RETURN a.name",
    "MATCH (a)-[:KNOWS]-?(a) RETURN a.name",
    // A further edge, before and after
    "MATCH (a)-[:KNOWS]->?(b)-[:LIKES]->(c) RETURN a.name, b.name, c.name",
    "MATCH (a)-[:KNOWS]->(b)-[:LIKES]->?(c) RETURN a.name, b.name, c.name",
    "MATCH (a)-[:KNOWS]->?(b)-[:LIKES]->?(c) RETURN a.name, b.name, c.name",
    "MATCH (a)-[:KNOWS]->?(b)-[:KNOWS]->{1,2}(c) RETURN a.name, b.name, c.name",
    "MATCH (a)-[:KNOWS]->?(b)-[:KNOWS]->(a) RETURN a.name, b.name",
    // A bound target
    "MATCH (b {name: 'Gus'}) MATCH (a)-[:KNOWS]->?(b) RETURN a.name, b.name",
    "MATCH (a {name: 'Alix'}), (b {name: 'Gus'}) MATCH (a)-[:KNOWS]->?(b) \
     RETURN a.name, b.name",
    "MATCH (a {name: 'Alix'}) WITH a, a AS b MATCH (a)-[:KNOWS]->?(b) RETURN a.name, b.name",
    "MATCH (a)-[:LIKES]->(b), (a)-[:KNOWS]->?(b) RETURN a.name, b.name",
    // Beside another part, and in an optional match and a subquery
    "MATCH (a)-[:KNOWS]->?(b), (b)-[:LIKES]->(c) RETURN a.name, b.name, c.name",
    "MATCH (a) OPTIONAL MATCH (a)-[:LIVES_IN]->?(b:City) RETURN a.name, b.name",
    "MATCH (a) WHERE EXISTS { (a)-[:LIVES_IN]->?(:City) } RETURN a.name",
    "MATCH (a) RETURN a.name, COUNT { (a)-[:KNOWS]->?(b) } AS n",
    // Equal rows before it stay as many
    "UNWIND [1, 1] AS i MATCH (a {name: 'Alix'})-[:KNOWS]->?(b) RETURN i, b.name",
    "UNWIND [1, 1] AS i MATCH (a {name: 'Mia'})-[:KNOWS]->?(b) RETURN i, b.name",
    // Counted, distinct, grouped, ordered and cut
    "MATCH (a)-[:KNOWS]->?(b) RETURN count(*)",
    "MATCH (a)-[:KNOWS]->?(b) RETURN DISTINCT b.name",
    "MATCH (a)-[:KNOWS]->?(b) RETURN a.name, count(b) AS n",
    "MATCH (a)-[:KNOWS]->?(b) RETURN a.name, b.name ORDER BY a.name, b.name LIMIT 4",
    // The path
    "MATCH p = (a)-[:KNOWS]->?(b) RETURN length(p), [n IN nodes(p) | n.name] AS names, \
     size(edges(p)) AS n",
    "MATCH p = (a)-[:KNOWS]->?(b)-[:LIKES]->?(c) \
     RETURN length(p), [n IN nodes(p) | n.name] AS names, [x IN edges(p) | x.w] AS ws",
    "MATCH p = (a)-[:KNOWS]->(b)-[:KNOWS]->?(c) \
     RETURN length(p), [n IN nodes(p) | n.name] AS names, [x IN edges(p) | x.w] AS ws",
];

/// `query` with the quantifier `{0,1}` in place of each `?`.
fn zero_or_one(query: &str) -> String {
    query.replace("->?", "->{0,1}").replace("-?", "-{0,1}")
}

#[test]
fn a_questioned_edge_matches_the_rows_of_zero_or_one() {
    let db = people();
    for query in PATTERNS {
        let expected = rows(&db, &zero_or_one(query));
        assert_eq!(rows(&db, query), expected, "{query}");
    }
}

/// The path modes and DIFFERENT EDGES hold for the whole path, the match
/// without the edge included: a node alone breaks none of them.
#[test]
fn a_questioned_edge_in_each_path_mode() {
    let db = people();
    for mode in ["WALK", "TRAIL", "SIMPLE", "ACYCLIC", "DIFFERENT EDGES"] {
        for pattern in [
            "(a)-[:KNOWS]->?(b)",
            "(a)-[:KNOWS]-?(b)",
            "(a)-[:KNOWS]->?(a)",
            "(a)-[:KNOWS]->(b)-[:KNOWS]->?(c)",
            "(a)-[:KNOWS]-?(b)-[:KNOWS]-?(c)",
            "(a)-[:KNOWS]->?(b)-[:KNOWS]->{1,2}(c)",
        ] {
            let query = format!(
                "MATCH {mode} p = {pattern} RETURN [n IN nodes(p) | n.name] AS names, [x IN edges(p) | x.w] AS ws"
            );
            let expected = rows(&db, &zero_or_one(&query));
            assert!(
                !expected.is_empty(),
                "{query}: a case with no rows shows nothing"
            );
            assert_eq!(rows(&db, &query), expected, "{query}");
        }
    }
}

/// The edge variable is the edge itself, or null for the match without one:
/// the one item of the list `{0,1}` binds.
#[test]
fn the_edge_variable_is_one_edge_or_null() {
    let db = people();
    for (questioned, quantified) in [
        ("e.w", "CASE WHEN size(e) = 0 THEN null ELSE e[0].w END"),
        ("e IS NULL", "size(e) = 0"),
        (
            "type(e)",
            "CASE WHEN size(e) = 0 THEN null ELSE type(e[0]) END",
        ),
    ] {
        for pattern in [
            "(a)-[e:KNOWS]->?(b)",
            "(a)-[e:KNOWS|LIKES]-?(b)",
            "(a)-[e:KNOWS]->?(a)",
            "(a)-[:LIKES]->(b)-[e:KNOWS]->?(c)",
            "(a)-[e:KNOWS]->?(b)-[:LIKES]->(c)",
            "(a)-[e:KNOWS {w: 1}]->?(b)",
            "(a)-[e:KNOWS WHERE e.w > 2]->?(b)",
        ] {
            let query = format!("MATCH {pattern} RETURN a.name, {questioned} AS x");
            let oracle = zero_or_one(&format!("MATCH {pattern} RETURN a.name, {quantified} AS x"));
            assert_eq!(rows(&db, &query), rows(&db, &oracle), "{query}");
        }
    }
    assert_rows(
        &db,
        "MATCH ({name: 'Alix'})-[e:KNOWS]->?(b) RETURN b.name, e.w, e IS NULL",
        &[
            &["\"Alix\"", "NULL", "true"],
            &["\"Gus\"", "1", "false"],
            &["\"Gus\"", "2", "false"],
        ],
    );
}

/// What reads the edge variable after the pattern sees an edge and nulls.
#[test]
fn the_edge_variable_in_the_clauses_after_the_pattern() {
    let db = people();
    let matched = "MATCH (a:Person)-[e:KNOWS]->?(b)";
    // Four people without an edge, four KNOWS edges
    assert_rows(
        &db,
        &format!("{matched} RETURN count(*), count(e), count(DISTINCT e), sum(e.w)"),
        &[&["8", "4", "4", "11"]],
    );
    assert_rows(
        &db,
        &format!("{matched} WHERE e.w > 1 RETURN b.name, e.w"),
        &[&["\"Gus\"", "2"], &["\"Alix\"", "3"], &["\"Vincent\"", "5"]],
    );
    // Every KNOWS edge has a `w`, so only the nulls have none.
    for no_edge in ["e IS NULL", "e.w IS NULL"] {
        assert_rows(
            &db,
            &format!("{matched} WHERE {no_edge} RETURN a.name, b.name"),
            &[
                &["\"Alix\"", "\"Alix\""],
                &["\"Gus\"", "\"Gus\""],
                &["\"Vincent\"", "\"Vincent\""],
                &["\"Mia\"", "\"Mia\""],
            ],
        );
    }
    assert_rows(
        &db,
        &format!("{matched} WITH e WHERE e IS NOT NULL RETURN type(e), e.w ORDER BY e.w LIMIT 1"),
        &[&["\"KNOWS\"", "1"]],
    );
    // The edge of one pattern read by a later one
    assert_rows(
        &db,
        &format!("{matched} WHERE e.w = 3 MATCH (x)-[e]->(y) RETURN x.name, y.name"),
        &[&["\"Gus\"", "\"Alix\""]],
    );
    // Returned whole: an edge with its type, or null
    let result = db.execute(&format!("{matched} RETURN e")).unwrap();
    let edges = result.rows().iter().filter(|row| !row[0].is_null()).count();
    assert_eq!((result.row_count(), edges), (8, 4));
    for row in result.rows().iter().filter(|row| !row[0].is_null()) {
        assert!(row[0].to_string().contains("KNOWS"), "{}", row[0]);
    }
}

/// Writes through the variables of a questioned edge: SET and DELETE skip the
/// null edge.
#[test]
fn a_write_after_a_questioned_edge() {
    let db = people();
    db.execute("MATCH (:Person)-[e:KNOWS]->?() SET e.w = e.w + 10")
        .unwrap();
    assert_rows(
        &db,
        "MATCH ()-[e:KNOWS]->() RETURN e.w",
        &[&["11"], &["12"], &["13"], &["15"]],
    );
    db.execute("MATCH (:Person)-[e:KNOWS WHERE e.w > 12]->?() DELETE e")
        .unwrap();
    assert_rows(
        &db,
        "MATCH ()-[e:KNOWS]->() RETURN e.w",
        &[&["11"], &["12"]],
    );
}

/// A write before the pattern runs once: the rows before the pattern are read
/// once, not once for the matches and once for the rows without one.
#[test]
fn a_write_before_a_questioned_edge_runs_once() {
    for (write, read) in [
        (
            "MATCH (a {name: 'Alix'}) SET a.n = a.n + 1",
            "MATCH (a {name: 'Alix'}) RETURN a.n",
        ),
        (
            "MATCH (a {name: 'Alix'}) INSERT (:Log {name: 'written'})",
            "MATCH (l:Log) RETURN count(l)",
        ),
    ] {
        let db = people();
        let read_on = rows(
            &db,
            &format!("{write} WITH a MATCH (a)-[:KNOWS]->?(b) RETURN b.name"),
        );
        assert_eq!(read_on, [["\"Alix\""], ["\"Gus\""], ["\"Gus\""]], "{write}");
        assert_rows(&db, read, &[&["1"]]);
    }
}

/// `?` is a quantifier of its own: no other one stands beside it.
#[test]
fn a_question_mark_beside_a_quantifier_is_refused() {
    let db = people();
    for pattern in [
        "(a)-[:KNOWS]->?{1,2}(b)",
        "(a)-[:KNOWS]->?+(b)",
        "(a)-[:KNOWS]->?*(b)",
        "(a)-[:KNOWS*1..2]->?(b)",
    ] {
        let error = db
            .execute(&format!("MATCH {pattern} RETURN a"))
            .expect_err(pattern)
            .to_string();
        assert!(
            error.contains("An edge pattern takes one quantifier"),
            "{pattern}: {error}"
        );
    }
}

/// SQL/PGQ's GRAPH_TABLE takes GQL's path patterns, and with them its rows.
#[cfg(feature = "sql-pgq")]
#[test]
fn sql_pgq_reads_a_questioned_edge_as_gql_does() {
    let db = people();
    let table = |quantifier: &str| {
        let query = format!(
            "SELECT * FROM GRAPH_TABLE (MATCH (a:Person)-[:KNOWS]->{quantifier}(b) \
             COLUMNS (a.name AS a, b.name AS b))"
        );
        let mut rows: Vec<String> = db
            .session()
            .execute_language(&query, "sql", None)
            .unwrap_or_else(|error| panic!("{query}: {error}"))
            .rows()
            .iter()
            .map(|row| format!("{row:?}"))
            .collect();
        rows.sort();
        rows
    };
    assert_eq!(table("?").len(), 8);
    assert_eq!(table("?"), table("{0,1}"));
}
