//! A path has a name of its own. Two paths of one `MATCH` with one name are an
//! error (ISO/IEC 39075 4.11), and so is a Cypher `MATCH`, `CREATE` or `MERGE`
//! that names a path after a bound variable (openCypher's
//! VariableAlreadyBound). A later GQL `MATCH p = ...` keeps the rows with the
//! same path (ISO/IEC 39075 16.3): its oracle is the query with a new name and
//! `WHERE p = q`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main path_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

const BOTH: &[&str] = &["gql", "cypher"];

/// A triangle of nodes 1, 2 and 3.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:N {k: 1})-[:E {w: 1}]->(b:N {k: 2})-[:E {w: 2}]->(c:N {k: 3}), \
         (c)-[:E {w: 3}]->(a)",
    )
    .unwrap();
    db
}

/// The rows of `query`, sorted by their text, or its error.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<String>, String> {
    let result = db
        .execute_language(query, language, None)
        .map_err(|error| error.to_string())?;
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    Ok(rows)
}

/// Every node with what a query here writes to it, and the number of edges.
fn graph(db: &GrafeoDB) -> [Vec<String>; 2] {
    [
        "MATCH (n) RETURN n.k AS k, n.hit AS hit",
        "MATCH ()-[e]->() RETURN count(e) AS edges",
    ]
    .map(|query| rows(db, "gql", query).unwrap())
}

/// Asserts that `query` fails with an error on the name `p` and leaves the
/// graph as it was.
fn refused(language: &str, query: &str) {
    let db = database();
    let before = graph(&db);
    let error = rows(&db, language, query).expect_err(&format!("{language} `{query}`"));
    assert!(
        error.contains("GRAFEO-Q002") && error.contains("Variable 'p'"),
        "{language} `{query}`: {error}"
    );
    assert_eq!(graph(&db), before, "{language} `{query}`");
}

/// Asserts the integers in the first column of `query`, sorted.
fn gives(language: &str, query: &str, expected: &[i64]) {
    let result = database()
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    let mut found: Vec<i64> = result
        .rows()
        .iter()
        .map(|row| row[0].as_int64().unwrap())
        .collect();
    found.sort_unstable();
    assert_eq!(found, expected, "{language} `{query}`");
}

/// Paths both languages write alike.
const PATHS: [&str; 4] = [
    "(c {k: 1})-->(d)",
    "(c {k: 1})-->()-->(d)",
    "(c {k: 1})",
    "shortestPath((c {k: 1})-[:E*]->(d {k: 3}))",
];

/// Paths of GQL alone.
const GQL_PATHS: [&str; 5] = [
    "(c {k: 1})-[:E]->{1,2}(d)",
    "ANY SHORTEST (c {k: 1})-[:E]->*(d)",
    "ALL SHORTEST (c {k: 1})-[:E]->*(d)",
    "TRAIL (c {k: 1})-[:E]->*(d)",
    "((c {k: 1})-->(d) | (c)<--(d))",
];

#[test]
fn two_paths_of_one_match_have_two_names() {
    for clause in ["MATCH", "MATCH (x) OPTIONAL MATCH"] {
        for path in PATHS {
            for language in BOTH {
                for end in ["RETURN length(p) AS l", "SET c.hit = 1", "DETACH DELETE c"] {
                    refused(
                        language,
                        &format!("{clause} p = (a)-->(b), p = {path} {end}"),
                    );
                    let between = format!("{clause} p = {path}, (y), p = (a)-->(b) {end}");
                    refused(language, &between);
                }
                let query = format!(
                    "MATCH (n) WHERE EXISTS {{ MATCH p = (n)-->(b), p = {path} }} DETACH DELETE n"
                );
                refused(language, &query);
            }
        }
    }
    for path in GQL_PATHS {
        refused(
            "gql",
            &format!("MATCH p = (a)-->(b), p = {path} RETURN length(p) AS l"),
        );
    }
}

/// What gives `p` a value before the clause: a path, a value of a kind not
/// known before it runs, and a null.
const BOUND: [&str; 6] = [
    "MATCH p = (a)-->(b)",
    "MATCH p = (a)-->(b) WITH p, a",
    "MATCH p = (a)-->(b) WITH *",
    "MATCH (a) WITH a, a.k AS p",
    "MATCH (a) WITH a, a.none AS p",
    "MATCH (a) OPTIONAL MATCH p = (a)-[:NONE]->()",
];

#[test]
fn cypher_refuses_a_path_of_a_bound_name() {
    for bound in BOUND {
        for clause in ["MATCH", "OPTIONAL MATCH"] {
            for path in PATHS {
                refused(
                    "cypher",
                    &format!("{bound} {clause} p = {path} DETACH DELETE c"),
                );
            }
        }
        for clause in [
            "CREATE p = (a)-[:X]->(:Z)",
            "CREATE p = (:Z)",
            "MERGE p = (a)-[:X]->(:Z)",
            "MERGE p = (:Z)",
            "FOREACH (x IN [1] | CREATE p = (:Z))",
            "CALL (p) { MATCH p = (c)-->(d) DETACH DELETE c }",
            "CALL (*) { MATCH p = (c)-->(d) DETACH DELETE c }",
            "CALL { WITH p MATCH p = (c)-->(d) DETACH DELETE c }",
        ] {
            refused("cypher", &format!("{bound} {clause}"));
        }
    }
    refused("cypher", "CREATE p = (:Z), p = (:Z)-[:X]->(:Z)");
}

/// The name holds what no path is: this is an error in both languages.
#[test]
fn a_node_an_edge_or_a_list_is_no_path() {
    for bound in [
        "MATCH (p {k: 1})",
        "MATCH ()-[p]->()",
        "MATCH (a) WITH a AS p",
        "MATCH (a) WITH [a] AS p",
        "UNWIND [1] AS p",
        "UNWIND ['W'] AS p",
    ] {
        for language in BOTH {
            for path in PATHS {
                refused(
                    language,
                    &format!("{bound} MATCH p = {path} DETACH DELETE c"),
                );
            }
            refused(
                language,
                &format!("{bound} CALL (p) {{ MATCH p = (c)-->(d) RETURN d }} RETURN d"),
            );
        }
    }
}

/// The rows, and the graph after a write, are those of the query with a new
/// name and `WHERE p = q`.
#[test]
fn a_later_gql_match_keeps_the_rows_with_the_same_path() {
    let mut firsts = vec!["(a)-->(b)", "(a)-->()-->(b)", "(a)"];
    firsts.extend(GQL_PATHS.map(|path| match path {
        "((c {k: 1})-->(d) | (c)<--(d))" => "((a)-->(b) | (a)<--(b))",
        "ANY SHORTEST (c {k: 1})-[:E]->*(d)" => "ANY SHORTEST (a)-[:E]->*(b)",
        "ALL SHORTEST (c {k: 1})-[:E]->*(d)" => "ALL SHORTEST (a)-[:E]->*(b)",
        "TRAIL (c {k: 1})-[:E]->*(d)" => "TRAIL (a)-[:E]->*(b)",
        _ => "(a)-[:E]->{1,2}(b)",
    }));
    let mut found = 0;
    let mut wrong = Vec::new();
    for first in firsts {
        for between in ["", "WITH p, a", "LET y = 1", "UNWIND [1, 2] AS y"] {
            for path in PATHS.into_iter().chain(GQL_PATHS) {
                for (end, after) in [
                    ("RETURN a.k AS a, c.k AS c, length(p) AS l, p AS p", ""),
                    ("SET a.hit = c.k", ""),
                    ("DETACH DELETE c", ""),
                    ("WHERE a.k < 3", "RETURN count(*) AS n"),
                ] {
                    let start = format!("MATCH p = {first} {between}");
                    let used = format!("{start} MATCH p = {path} {end} {after}");
                    let new = match end.strip_prefix("WHERE") {
                        Some(end) => {
                            format!("{start} MATCH q = {path} WHERE p = q AND {end} {after}")
                        }
                        None => format!("{start} MATCH q = {path} FILTER p = q {end}"),
                    };
                    let [used, new] = [used, new].map(|query| {
                        let db = database();
                        let rows = rows(&db, "gql", &query);
                        (query, rows, graph(&db))
                    });
                    let expected = new.1.unwrap_or_else(|error| panic!("`{}`: {error}", new.0));
                    found += expected.len();
                    if used.1.as_ref() != Ok(&expected) || used.2 != new.2 {
                        wrong.push(format!(
                            "`{}`\n  gives    {:?}\n  expected {expected:?}",
                            used.0, used.1
                        ));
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
    assert!(
        found > 100,
        "only {found} rows: the oracle compares nothing"
    );
}

/// A path in parentheses has a name of its own too: no other part of the MATCH
/// gives it, and no row before has it.
#[test]
fn a_parenthesized_path_has_its_own_name() {
    let subpaths = ["(p = (c {k: 1})-->(d))", "(p = (c {k: 1})-->(d)){1,2}"];
    for path in subpaths {
        for end in ["RETURN c AS c", "DETACH DELETE c"] {
            for first in ["p = (a)-->(b)", "(p = (a)-->(b))", "(p = (a)-->(b)){1,2}"] {
                refused("gql", &format!("MATCH {first}, {path} {end}"));
                refused("gql", &format!("MATCH {path}, (x), {first} {end}"));
            }
            for bound in BOUND
                .into_iter()
                .chain(["MATCH (p {k: 1})", "MATCH (p = (a)-->(b))"])
            {
                for clause in ["MATCH", "MATCH (x),", "OPTIONAL MATCH"] {
                    refused("gql", &format!("{bound} {clause} {path} {end}"));
                }
            }
        }
        let query = format!("MATCH p = (a)-->(b) CALL (p) {{ MATCH {path} RETURN d }} RETURN d");
        refused("gql", &query);
    }
    // One part may name it on each side of a union, and twice for one path
    for (query, expected) in [
        (
            "MATCH ((p = (a)-->(b)) | (p = (a)<--(b))) RETURN a.k AS k",
            vec![1, 1, 2, 2, 3, 3],
        ),
        ("MATCH p = (p = (a)-->(b)) RETURN a.k AS k", vec![1, 2, 3]),
        (
            "MATCH p = (a)-->(b) WITH a MATCH (p = (c {k: 1})-->(d)) RETURN a.k AS k",
            vec![1, 2, 3],
        ),
        (
            "MATCH p = (a)-->(b) WHERE EXISTS { MATCH (p = (b)-->(c {k: 1})) } RETURN a.k AS k",
            vec![2],
        ),
        (
            "MATCH p = (a)-->(b) RETURN COUNT { MATCH (p = (b)-->(c {k: 1})) } AS n",
            vec![0, 0, 1],
        ),
    ] {
        gives("gql", query, &expected);
    }
}

/// The reported statements, with what they leave.
#[test]
fn a_write_after_the_same_path_is_to_that_path() {
    let db = database();
    let query = "MATCH p = (a)-->(b) MATCH p = (c {k: 1})-->(d) SET a.hit = 1";
    rows(&db, "gql", query).unwrap();
    let hit = "MATCH (n) WHERE n.hit = 1 RETURN n.k AS k";
    assert_eq!(rows(&db, "gql", hit).unwrap(), ["[Int64(1)]"]);
    let query = "MATCH p = (a)-->(b) MATCH p = (c {k: 1})-->(d) DETACH DELETE a";
    rows(&db, "gql", query).unwrap();
    assert_eq!(
        rows(&db, "gql", "MATCH (n) RETURN n.k AS k").unwrap(),
        ["[Int64(2)]", "[Int64(3)]"]
    );
}

/// A value of a kind not known before it runs is no path, and neither is a
/// null: no row is left.
#[test]
fn a_gql_path_of_the_name_of_a_value_gives_no_row() {
    for bound in &BOUND[3..] {
        for path in PATHS.into_iter().chain(GQL_PATHS) {
            gives(
                "gql",
                &format!("{bound} MATCH p = {path} RETURN c.k AS k"),
                &[],
            );
        }
    }
}

/// The row has the name once.
#[test]
fn a_star_has_the_path_once() {
    let db = database();
    for query in [
        "MATCH p = (a)-->(b) MATCH p = (c {k: 1})-->(d) RETURN *",
        "MATCH p = (a)-->(b) MATCH p = (c {k: 1})-->(d) WITH DISTINCT * RETURN *",
    ] {
        let result = db.execute(query).unwrap();
        let mut columns = result.columns.clone();
        columns.sort();
        assert_eq!(columns, ["a", "b", "c", "d", "p"], "`{query}`");
        assert_eq!(result.row_count(), 1, "`{query}`");
    }
}

/// An OPTIONAL MATCH joins on the path and keeps the rows without it.
#[test]
fn a_gql_optional_match_joins_on_the_path() {
    let end = "RETURN CASE WHEN c IS NULL THEN 0 ELSE a.k END AS k";
    for path in ["(c {k: 1})-->(d)", "((c {k: 1})-->(d) | (c {k: 1})<--(d))"] {
        let query = format!("MATCH p = (a)-->(b) OPTIONAL MATCH p = {path} {end}");
        gives("gql", &query, &[0, 0, 1]);
    }
}

/// A name that the rows no longer have is free.
#[test]
fn a_name_left_behind_is_free_again() {
    let again = "MATCH p = (c {k: 1})-->(d) RETURN c.k AS k";
    for language in BOTH {
        gives(
            language,
            &format!("MATCH p = (a)-->(b) WITH a {again}"),
            &[1, 1, 1],
        );
        gives(
            language,
            &format!("MATCH p = (a)-->(b) WITH count(p) AS n {again}"),
            &[1],
        );
        let union = format!("MATCH p = (a) RETURN a.k AS k UNION ALL {again}");
        gives(language, &union, &[1, 1, 2, 3]);
    }
    let next = format!("MATCH p = (a)-->(b) RETURN a NEXT {again}");
    gives("gql", &next, &[1, 1, 1]);
}

/// The path of a subquery stays its own where the row around it has the name;
/// two clauses inside the subquery are as two clauses anywhere.
#[test]
fn a_subquery_has_its_own_path() {
    for language in BOTH {
        gives(
            language,
            "MATCH p = (a)-->(b) WHERE EXISTS { MATCH p = (b)-->(c {k: 1}) } RETURN a.k AS k",
            &[2],
        );
        gives(
            language,
            "MATCH p = (a)-->(b) RETURN COUNT { MATCH p = (b)-->(c {k: 1}) } AS n",
            &[0, 0, 1],
        );
        for call in ["CALL", "CALL ()"] {
            let query = format!(
                "MATCH p = (a)-->(b) {call} {{ MATCH p = (c {{k: 1}})-->(d) RETURN d }} \
                 RETURN a.k * 10 + d.k AS k"
            );
            gives(language, &query, &[12, 22, 32]);
        }
    }
    gives(
        "gql",
        "MATCH p = (a)-->(b) RETURN VALUE { MATCH p = (b)-->(c) RETURN max(c.k) AS m } AS k",
        &[1, 2, 3],
    );
    gives(
        "gql",
        "MATCH p = (a)-->(b) RETURN VALUE { MATCH (p = (b)-->(c)) RETURN max(c.k) AS m } AS k",
        &[1, 2, 3],
    );
    gives(
        "gql",
        "MATCH p = (a)-->(b) CALL (p) { MATCH p = (c {k: 1})-->(d) RETURN d } RETURN d.k AS k",
        &[2],
    );
    let two = "MATCH p = (a)-->(b) MATCH p = (c {k: 1})-->(d)";
    gives("gql", &format!("RETURN COUNT {{ {two} }} AS n"), &[1]);
    gives(
        "gql",
        &format!("RETURN VALUE {{ {two} RETURN max(b.k) AS m }} AS m"),
        &[2],
    );
    refused("cypher", &format!("RETURN COUNT {{ {two} }} AS n"));
}

/// The path of a subquery is its own whatever its pattern: one edge, more, a
/// variable-length, repeated or searched path, or a union. A body with two edges
/// asked for the path of the row, so a DELETE after `NOT EXISTS` removed nodes.
#[test]
fn a_subquery_has_its_own_path_of_every_form() {
    let own = |languages: &[&str], pattern: &str, length: i64, matches: i64| {
        let body = format!("MATCH p = {pattern} WHERE length(p)");
        for language in languages {
            let rows_with = |test: &str| format!("MATCH p = (a)-->(b) WHERE {test}");
            let found = format!("EXISTS {{ {body} = {length} }}");
            let missed = format!("EXISTS {{ {body} = 9 }}");
            for (test, expected) in [
                (format!("EXISTS {{ MATCH p = {pattern} }}"), &[1, 1, 1][..]),
                (format!("NOT EXISTS {{ MATCH p = {pattern} }}"), &[]),
                (found.clone(), &[1, 1, 1]),
                (format!("NOT {found}"), &[]),
                (missed.clone(), &[]),
                (format!("NOT {missed}"), &[1, 1, 1]),
                (format!("({found} OR a.k = 7)"), &[1, 1, 1]),
            ] {
                let query = format!("{} RETURN length(p) AS n", rows_with(&test));
                gives(language, &query, expected);
            }
            let query = format!("{} DETACH DELETE a", rows_with(&format!("NOT {found}")));
            let db = database();
            rows(&db, language, &query).unwrap();
            assert_eq!(graph(&db), graph(&database()), "{language} `{query}`");
            gives(
                language,
                &format!("MATCH p = (a)-->(b) RETURN COUNT {{ {body} = {length} }} AS n"),
                &[matches; 3],
            );
        }
        if languages.contains(&"gql") {
            let nodes = length + 1;
            let query = format!(
                "MATCH p = (a)-->(b) RETURN VALUE {{ {body} = {length} \
                 RETURN max(size(nodes(p))) AS m }} * 10 + length(p) AS n"
            );
            gives("gql", &query, &[nodes * 10 + 1; 3]);
            let query = format!(
                "MATCH p = (a)-->(b) CALL {{ {body} = {length} RETURN size(nodes(p)) AS m }} \
                 RETURN m * 10 + length(p) AS n"
            );
            let row_count = usize::try_from(matches * 3).unwrap();
            gives("gql", &query, &vec![nodes * 10 + 1; row_count]);
        }
    };
    own(BOTH, "(c {k: 1})-->(d)", 1, 1);
    own(BOTH, "(b)-->(d)", 1, 1);
    own(BOTH, "(c {k: 1})-->()-->(d)", 2, 1);
    own(BOTH, "(b)-->()-->(d)", 2, 1);
    own(BOTH, "(a)-->()-->()-->(d)", 3, 1);
    for pattern in [
        "(c {k: 1})-->{2,2}(d)",
        "(c {k: 1})-->{1,2}(d)",
        "(b)-->{2,2}(d)",
        "ANY SHORTEST (c {k: 1})-->*(d {k: 3})",
        "((c {k: 1})-->(d) | (c {k: 1})-->()-->(d))",
    ] {
        own(&["gql"], pattern, 2, 1);
    }
    own(&["gql"], "((c)-[:E]->(m)-[:E]->(d)){1}", 2, 3);
    own(&["gql"], "((c)-[:E]->(m)-[:E]->(d)){1,2}", 2, 3);
    for pattern in [
        "(c {k: 1})-[*2..2]->(d)",
        "(b)-[*1..2]->(d)",
        "shortestPath((c {k: 1})-[*1..]->(d {k: 3}))",
    ] {
        own(&["cypher"], pattern, 2, 1);
    }
}

/// A body reads the path of the row it does not name itself, at each level.
#[test]
fn a_nested_subquery_reads_the_path_around_it() {
    for language in BOTH {
        for (test, expected) in [
            (
                "EXISTS { MATCH p = (b)-->()-->(c) WHERE length(p) = 2 AND a.k = 1 }",
                &[1][..],
            ),
            (
                "EXISTS { MATCH q = (b)-->()-->(c) WHERE length(q) = 2 AND length(p) = 1 }",
                &[1, 2, 3],
            ),
            (
                "EXISTS { MATCH (b)-->(c) \
                 WHERE length(p) = 1 AND EXISTS { MATCH p = (c)-->()-->() } }",
                &[1, 2, 3],
            ),
            (
                "EXISTS { MATCH p = (b)-->()-->(c) \
                 WHERE EXISTS { MATCH (c)<--(d) WHERE length(p) = 2 } }",
                &[1, 2, 3],
            ),
            (
                "EXISTS { MATCH p = (b)-->()-->(c) \
                 WHERE EXISTS { MATCH (c)<--(d) WHERE length(p) = 1 } }",
                &[],
            ),
        ] {
            let query = format!("MATCH p = (a)-->(b) WHERE {test} RETURN a.k AS k");
            gives(language, &query, expected);
        }
        // Beside an aggregate the row's path is gone; the body needs none
        gives(
            language,
            "MATCH p = (a)-->(b) \
             RETURN count(*) + COUNT { MATCH p = (c {k: 1})-->()-->(d) } AS n, a.k AS k",
            &[2, 2, 2],
        );
    }
}

/// A GQL CALL without a scope clause sees every variable of its row. A path it
/// names is its own all the same, whatever the form of the pattern; what only
/// reads the name reads the row's. A node or an edge of the name is the row's.
#[test]
fn a_call_without_a_scope_has_its_own_path() {
    let two_hops = "p = (c {k: 1})-->()-->(d)";
    for (body, k, expected) in [
        // The path of the body, and after the CALL that of the row
        (
            format!("MATCH {two_hops} RETURN length(p) AS n"),
            "n * 10 + length(p)",
            [21, 21, 21],
        ),
        ("RETURN length(p) AS n".to_string(), "n", [1, 1, 1]),
        (
            format!("WITH length(p) AS m MATCH {two_hops} RETURN m * 10 + length(p) AS n"),
            "n",
            [12, 12, 12],
        ),
        (
            format!("WITH p MATCH {two_hops} RETURN length(p) AS n"),
            "n",
            [2, 2, 2],
        ),
        (
            format!("MATCH {two_hops} WITH p, d RETURN length(p) AS n"),
            "n",
            [2, 2, 2],
        ),
        (
            "MATCH p = ANY SHORTEST (c {k: 1})-->*(d {k: 3}) RETURN length(p) AS n".to_string(),
            "n",
            [2, 2, 2],
        ),
        (
            "MATCH p = (c {k: 1})-->{2}(d) RETURN length(p) AS n".to_string(),
            "n",
            [2, 2, 2],
        ),
        (
            "MATCH (c {k: 1})-->(e), p = (e)-->(d) RETURN d".to_string(),
            "a.k * 10 + d.k",
            [13, 23, 33],
        ),
        (
            "MATCH (p = (c {k: 1})-->(d)) RETURN d".to_string(),
            "a.k * 10 + d.k",
            [12, 22, 32],
        ),
        (
            "CALL { MATCH p = (c {k: 1})-->(d) RETURN d } RETURN d".to_string(),
            "a.k * 10 + d.k",
            [12, 22, 32],
        ),
        // A second path of the name in the body is the same as its first
        (
            "MATCH p = (c {k: 1})-->(d) MATCH p = (e)-->(f) RETURN e.k * 10 + f.k AS n".to_string(),
            "n",
            [12, 12, 12],
        ),
        // Those of a subquery in the body are its own
        (
            "MATCH (c {k: 1}) WHERE COUNT { MATCH p = (c)-->(d) MATCH p = (e)-->(f) } = 1 \
             MATCH p = (c)-->(d) RETURN d"
                .to_string(),
            "a.k * 10 + d.k",
            [12, 22, 32],
        ),
        (
            "MATCH (c {k: 1}) \
             WHERE VALUE { MATCH p = (c)-->(d) MATCH p = (e)-->(f) RETURN max(f.k) AS m } = 2 \
             MATCH p = (c)-->(d) RETURN d"
                .to_string(),
            "a.k * 10 + d.k",
            [12, 22, 32],
        ),
    ] {
        let query = format!("MATCH p = (a)-->(b) CALL {{ {body} }} RETURN {k} AS k");
        gives("gql", &query, &expected);
    }
    // Each part of a union starts anew
    let query = "MATCH p = (a)-->(b) CALL { MATCH p = (c {k: 1})-->(d) RETURN d \
                 UNION ALL MATCH p = (c {k: 2})-->(d) RETURN d } RETURN a.k * 10 + d.k AS k";
    gives("gql", query, &[12, 13, 22, 23, 32, 33]);
    // The first path of the body is given once
    refused(
        "gql",
        "MATCH p = (a)-->(b) CALL { MATCH p = (c)-->(d) MATCH (p = (e)-->(f)) RETURN d } RETURN d",
    );
    // With a scope clause the path is the row's, also in such a CALL
    for query in [
        "MATCH p = (a)-->(b) CALL { CALL (p) { MATCH p = (c {k: 1})-->(d) RETURN d } RETURN d } \
         RETURN a.k * 10 + d.k AS k",
        "MATCH p = (a)-->(b), (a)-[e]->() CALL { MATCH (c {k: 1})-[e]->(d) RETURN d } \
         RETURN a.k * 10 + d.k AS k",
    ] {
        gives("gql", query, &[12]);
    }
    let node = "MATCH (a)-->(b) CALL { MATCH (a {k: 1})-->(d) RETURN d } \
                RETURN b.k * 10 + d.k AS k";
    gives("gql", node, &[22]);
}

/// The row has two paths: the body names one again and reads the other.
#[test]
fn a_call_with_its_own_path_reads_the_other_path_of_the_row() {
    gives(
        "gql",
        "MATCH p = (a)-->(b) MATCH q = (b)-->()-->(c) \
         CALL { MATCH p = (x)-->()-->(y) RETURN max(length(p) * 10 + length(q)) AS m } \
         RETURN length(p) * 10000 + length(q) * 100 + m AS n",
        &[10222; 3],
    );
}

/// A path the body names ends the import of that name, as LET and FOR do: what
/// drops the body's path, or groups by something else, does not read the row's.
#[test]
fn a_path_of_a_call_body_ends_the_import_of_its_name() {
    for (body, message) in [
        ("WITH d RETURN length(p) AS n", "Undefined variable 'p'"),
        (
            "WITH count(*) AS c RETURN length(p) AS n",
            "Undefined variable 'p'",
        ),
        (
            "RETURN count(*) + length(p) AS n",
            "p is not a grouping key",
        ),
        (
            "RETURN length(p) AS n, count(*) AS c GROUP BY d",
            "reads p, which is not a grouping key",
        ),
    ] {
        let body = format!("MATCH p = (c {{k: 1}})-->()-->(d) {body}");
        // The body alone gives the same error.
        for query in [
            body.clone(),
            format!("MATCH p = (a)-->(b) CALL {{ {body} }} RETURN n"),
        ] {
            let error = rows(&database(), "gql", &query).expect_err(&query);
            assert!(error.contains(message), "`{query}`: {error}");
        }
    }
    for (body, expected) in [
        (
            "MATCH p = (c {k: 1})-->()-->(d) WITH p, d RETURN length(p) AS n",
            2,
        ),
        (
            "MATCH p = (c {k: 1})-->()-->(d) RETURN max(length(p)) + count(*) AS n",
            3,
        ),
        // An OPTIONAL MATCH joins on the row's path, and ends nothing
        (
            "OPTIONAL MATCH p = (c)-->(d) WITH count(*) AS c RETURN length(p) AS n",
            1,
        ),
        ("WITH count(*) AS c RETURN length(p) AS n", 1),
    ] {
        let query = format!("MATCH p = (a)-->(b) CALL {{ {body} }} RETURN n");
        gives("gql", &query, &[expected; 3]);
    }
}

/// The MATCH clauses of a VALUE body go on from the ones before, as those of
/// an EXISTS or a COUNT do.
#[test]
fn the_matches_of_a_value_share_their_variables() {
    let two = "MATCH (a:N {k: 1}) MATCH (a)-->(b)";
    for (end, expected) in [
        ("RETURN max(b.k) AS m", 2),
        ("RETURN sum(b.k) AS m", 2),
        ("RETURN b.k AS m ORDER BY m DESC LIMIT 1", 2),
        ("MATCH (b)-->(c) RETURN max(c.k) AS m", 3),
        ("OPTIONAL MATCH (b)-->(c) RETURN max(c.k) AS m", 3),
    ] {
        gives(
            "gql",
            &format!("RETURN VALUE {{ {two} {end} }} AS m"),
            &[expected],
        );
    }
    for (matches, expected) in [
        (
            "MATCH (n)-->(b) MATCH (b)-->(c) RETURN max(c.k) AS m",
            [13, 21, 32],
        ),
        (
            "MATCH (x {k: 1}) MATCH (n)-->(b) RETURN max(b.k) AS m",
            [12, 23, 31],
        ),
    ] {
        let query = format!("MATCH (n) RETURN n.k * 10 + VALUE {{ {matches} }} AS k");
        gives("gql", &query, &expected);
    }
    let db = database();
    let query =
        format!("MATCH (n:N) WHERE VALUE {{ {two} RETURN max(b.k) AS m }} = 3 DETACH DELETE n");
    rows(&db, "gql", &query).unwrap();
    assert_eq!(graph(&db), graph(&database()), "`{query}`");

    let query = "MATCH (n) WHERE VALUE { MATCH (n)-->(b) MATCH (b)-->(c) RETURN max(c.k) AS m } = 3 \
                 DETACH DELETE n";
    rows(&db, "gql", query).unwrap();
    let left = rows(&db, "gql", "MATCH (n) RETURN n.k AS k").unwrap();
    assert_eq!(left, ["[Int64(2)]", "[Int64(3)]"], "`{query}`");
}

/// SQL/PGQ takes its graph patterns from GQL.
#[test]
#[cfg(feature = "sql-pgq")]
fn two_paths_of_one_sql_match_have_two_names() {
    refused(
        "sql",
        "SELECT * FROM GRAPH_TABLE (MATCH p = (a)-[:E]->(b), p = (c {k: 1})-[:E]->(d) \
         COLUMNS (a.k AS a, c.k AS c))",
    );
}
