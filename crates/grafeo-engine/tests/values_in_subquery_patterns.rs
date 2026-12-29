//! A name of the row that holds a value, an edge, a path or a list, where the pattern of a
//! subquery, a `CALL` or an `OPTIONAL MATCH` uses it as a node (or a value as an edge): an
//! error, however the pattern is written and whatever it would find. A condition on the name,
//! or a pattern beside it without a match, ended the pattern before it came to the name, so a
//! `NOT EXISTS` was true and the `DELETE` after it took every node.
//!
//! A null matches nothing, a name of unknown kind that holds a node is that node, and a row
//! that a guard keeps from the subquery is not looked at.
//!
//! The same for a longer edge, which needs a list of edges, and for one name that a body itself
//! gives to two of a node, an edge and a path.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main values_in_subquery_patterns::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_common::utils::error::Result;
use grafeo_engine::GrafeoDB;

/// Four nodes `N` with `k` from 1 to 4 in a ring of `R` edges with `k` 7, and two procedures of
/// one row, whose column is `d` and `z`.
fn ring() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:N {k: 1})-[:R {k: 7}]->(:N {k: 2})-[:R {k: 7}]->(:N {k: 3})\
         -[:R {k: 7}]->(d:N {k: 4}), (d)-[:R {k: 7}]->(a)",
    )
    .unwrap();
    for (name, column) in [("seven", "d"), ("other", "z")] {
        db.execute(&format!(
            "CREATE PROCEDURE {name}() RETURNS ({column} INT64) AS {{ RETURN 7 AS {column} }}"
        ))
        .unwrap();
    }
    db
}

/// The integers of the first column of `query`, sorted; a null is -1.
fn run(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<i64>> {
    let parameters = query
        .contains("$x")
        .then(|| HashMap::from([("x".to_string(), Value::Int64(5))]));
    let mut found: Vec<i64> = db
        .execute_language(query, language, parameters)?
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::Int64(number) => *number,
            Value::Null => -1,
            other => panic!("{language} `{query}` gives {other:?}"),
        })
        .collect();
    found.sort_unstable();
    Ok(found)
}

/// How many nodes there are, and how many have a `hit`.
fn left(db: &GrafeoDB) -> Vec<Value> {
    let result = db
        .execute("MATCH (n) RETURN count(*) AS nodes, count(n.hit) AS hits")
        .unwrap();
    result.rows()[0].clone()
}

/// Rows with a node `a` and a `d` that is no node, in GQL and in Cypher.
const NOT_NODES: [[&str; 2]; 14] = [
    ["MATCH (a:N) LET d = 2", "MATCH (a:N) WITH a, 2 AS d"],
    ["MATCH (a:N) LET d = a.k", "MATCH (a:N) WITH a, a.k AS d"],
    ["MATCH (a:N) LET d = $x", "MATCH (a:N) WITH a, $x AS d"],
    [
        "MATCH (a:N) FOR d IN [a.k]",
        "MATCH (a:N) UNWIND [a.k] AS d",
    ],
    [
        "MATCH (a:N) LET d = CASE WHEN a.k > 0 THEN a.k ELSE a END",
        "MATCH (a:N) WITH a, CASE WHEN a.k > 0 THEN a.k ELSE a END AS d",
    ],
    [
        "MATCH (a:N) LET d = COALESCE(a.k, a)",
        "MATCH (a:N) WITH a, coalesce(a.k, a) AS d",
    ],
    [
        "MATCH (a:N) LET d = [a, 5][1]",
        "MATCH (a:N) WITH a, [a, 5][1] AS d",
    ],
    ["MATCH (a:N)-[d]->()", "MATCH (a:N)-[d]->()"],
    [
        "MATCH (a:N)-[r]->() FOR d IN [a, r]",
        "MATCH (a:N)-[r]->() UNWIND [a, r] AS d",
    ],
    [
        "MATCH (a:N) FOR d IN [a, 5]",
        "MATCH (a:N) UNWIND [a, 5] AS d",
    ],
    [
        "MATCH p = (a:N)-[]->() FOR d IN nodes(p) || relationships(p)",
        "MATCH p = (a:N)-[]->() UNWIND nodes(p) + relationships(p) AS d",
    ],
    ["MATCH d = (a:N)-[]->()", "MATCH d = (a:N)-[]->()"],
    [
        "MATCH (a:N) WITH a, collect(a) AS d",
        "MATCH (a:N) WITH a, collect(a) AS d",
    ],
    [
        "MATCH (a:N) LET d = a.k MATCH (f:N)",
        "MATCH (a:N) WITH a, a.k AS d MATCH (f:N)",
    ],
];

/// Patterns that use `d` as a node, at every place: alone, with a label, a property map and a
/// WHERE, at the start and the end of an edge, behind and before a comma, beside a pattern
/// that finds nothing, and in a subquery of their own.
const AS_A_NODE: [&str; 21] = [
    "MATCH (d)",
    "MATCH (d) WHERE d.k = 2",
    "MATCH (d:N)",
    "MATCH (d:Nope)",
    "MATCH (d {k: 2})",
    "MATCH (d)-[]->()",
    "MATCH (d)-[]->() WHERE d.k = 99",
    "MATCH (d:Nope)-[]->()",
    "MATCH (d)-[]->()-[]->()",
    "MATCH (c)-[]->(d)",
    "MATCH (c)-[]->(d) WHERE d.k = 99",
    "MATCH (c:Nope)-[]->(d)",
    "MATCH (c)-[]->(d {k: 99})",
    "MATCH (a)-[]->(d)",
    "MATCH (a)-[:NOPE]->(d)",
    "MATCH (c), (d)",
    "MATCH (c), (d) WHERE d.k = 2",
    "MATCH (d), (c)",
    "MATCH (c:Nope), (d)",
    "MATCH (c) MATCH (d)",
    "MATCH (c) WHERE EXISTS { MATCH (d) WHERE d.k = 2 }",
];

/// Patterns only GQL has: `d` read in a repeated part and bound after it, at the end of a
/// part, behind a union, and with a WHERE of its own before a repeated edge.
const IN_PARTS: [&str; 5] = [
    "MATCH (c) (()-[]->() WHERE d.k = 2){2} (e), (d)",
    "MATCH (d), (c) (()-[]->() WHERE d.k = 2){2} (e)",
    "MATCH (c) (()-[]->() WHERE d.k = 2){1,2} (d)",
    "MATCH (c), ((x WHERE d.k = 2)-[]->(c) | (x)<-[]-(c)), (d)",
    "MATCH (d WHERE d.k > 1)-[s:R]->{1}(y:Nope)",
];

/// Patterns that use `d` as an edge.
const AS_AN_EDGE: [&str; 4] = [
    "MATCH ()-[d]->()",
    "MATCH ()-[d]->() WHERE d.k = 99",
    "MATCH (c), ()-[d]->(c)",
    "MATCH (:Nope)-[d]->()",
];

/// Patterns that use `d` as a longer edge, a list of edges.
const AS_A_LONG_EDGE: [&str; 8] = [
    "MATCH ()-[d]->{1,2}()",
    "MATCH ()-[d]->{1}()",
    "MATCH ()-[d:R]->{1,2}(c) WHERE c.k = 99",
    "MATCH (a)-[d:R]->{1,2}()",
    "MATCH (c:Nope)-[d]->{1,2}()",
    "MATCH ()-[d:NOPE]->{1,2}()",
    "MATCH (c), ()-[d]->{1,2}(c)",
    "MATCH (c) WHERE EXISTS { MATCH ()-[d]->{1,2}(c) }",
];

/// `pattern`, written for GQL, in `language`: Cypher has the lengths of an edge in its brackets.
fn written_in(language: &str, pattern: &str) -> String {
    if language == "gql" {
        return pattern.to_string();
    }
    pattern
        .replace("]->{1,2}", "*1..2]->")
        .replace("]->{1}", "*1..1]->")
}

/// What follows the rows, with `{}` for the pattern: every form that runs it, each with a
/// write that must not happen.
const FORMS: [[&str; 2]; 8] = [
    [
        "FILTER EXISTS { {} } SET a.hit = 1",
        "WITH * WHERE EXISTS { {} } SET a.hit = 1",
    ],
    [
        "FILTER NOT EXISTS { {} } DETACH DELETE a",
        "WITH * WHERE NOT EXISTS { {} } DETACH DELETE a",
    ],
    [
        "FILTER a.k < 0 OR NOT EXISTS { {} } DETACH DELETE a",
        "WITH * WHERE a.k < 0 OR NOT EXISTS { {} } DETACH DELETE a",
    ],
    [
        "FILTER COUNT { {} } = 0 DETACH DELETE a",
        "WITH * WHERE COUNT { {} } = 0 DETACH DELETE a",
    ],
    [
        "LET n = COUNT { {} } SET a.hit = n",
        "WITH a, COUNT { {} } AS n SET a.hit = n",
    ],
    [
        "FILTER VALUE { {} RETURN count(*) AS n } = 0 DETACH DELETE a",
        "",
    ],
    [
        "CALL (d, a) { {} RETURN count(*) AS n } FILTER n = 0 DETACH DELETE a",
        "CALL (d, a) { {} RETURN count(*) AS n } WITH a, n WHERE n = 0 DETACH DELETE a",
    ],
    ["OPTIONAL {} DETACH DELETE a", "OPTIONAL {} DETACH DELETE a"],
];

/// Asserts that `query` is refused for the kind of a name, and writes nothing.
fn assert_error(language: &str, query: &str) {
    let db = ring();
    let error = run(&db, language, query)
        .err()
        .unwrap_or_else(|| panic!("{language} `{query}` ran"))
        .to_string();
    assert!(
        // A repeated part names an edge the row has already
        [
            "is needed here, not",
            "so it cannot",
            "has no property",
            "bound outside it"
        ]
        .iter()
        .any(|part| error.contains(part)),
        "{language} `{query}`: {error}"
    );
    assert_eq!(
        left(&db),
        [Value::Int64(4), Value::Int64(0)],
        "{language} `{query}` wrote before its error"
    );
}

/// Asserts that no row of `rows` runs a body of `bodies`, in any form, and that nothing is
/// written.
fn assert_refused(rows: [&str; 2], bodies: &[&str], gql_only: bool) {
    for (at, language) in ["gql", "cypher"].into_iter().enumerate() {
        if gql_only && language != "gql" {
            continue;
        }
        for body in bodies {
            for form in FORMS {
                // An OPTIONAL MATCH is one clause.
                let two = body.contains(") MATCH (") || form[at].is_empty();
                if two && (form[at].is_empty() || form[at].starts_with("OPTIONAL")) {
                    continue;
                }
                // A `CALL` may find that no node has the label or the property before it reads the
                // row: it gives as little for a node then.
                if form[at].starts_with("CALL") && (body.contains("Nope") || body.contains("99")) {
                    continue;
                }
                let body = written_in(language, body);
                let query = format!("{} {}", rows[at], form[at].replace("{}", &body));
                assert_error(language, &query);
            }
        }
    }
}

#[test]
fn a_name_that_is_no_node_is_refused_at_every_place_of_a_pattern() {
    for rows in NOT_NODES {
        assert_refused(rows, &AS_A_NODE, false);
        assert_refused(rows, &IN_PARTS, true);
    }
}

#[test]
fn a_name_that_is_no_edge_is_refused_as_an_edge() {
    for rows in NOT_NODES {
        // An edge is one, and a list of mixed items has some.
        if !rows[0].contains("[d]") && !rows[0].contains("[a, r]") && !rows[0].contains("nodes(p)")
        {
            assert_refused(rows, &AS_AN_EDGE, false);
        }
    }
    assert_refused(
        ["MATCH (a:N) LET d = a", "MATCH (a:N) WITH a, a AS d"],
        &AS_AN_EDGE,
        false,
    );
}

#[test]
fn a_name_that_is_no_list_of_edges_is_refused_as_a_longer_edge() {
    for rows in NOT_NODES
        .into_iter()
        .chain([["MATCH (a:N) LET d = a", "MATCH (a:N) WITH a, a AS d"]])
    {
        assert_refused(rows, &AS_A_LONG_EDGE, false);
        assert_refused(rows, &["MATCH (c) ((x)-[d:R]->(z)){1,2} (e)"], true);
    }
}

/// The WHERE of a WITH reads a name that the WITH drops, so such a name is refused there too.
#[test]
fn a_name_the_with_drops_is_refused_as_a_longer_edge() {
    let gql = [
        "MATCH (a:N), (z:N)",
        "MATCH (a:N) LET z = 1",
        "MATCH (a:N) LET z = a.k",
    ];
    for row in gql {
        for clause in ["WITH a WHERE", "FILTER"] {
            for part in [
                "((x)-[z:R]->(y)){1,2}",
                "((x)-[z:R]->(y)){1}",
                "-[z:R]->{1,2}()",
            ] {
                let query =
                    format!("{row} {clause} NOT EXISTS {{ MATCH (a) {part} }} DETACH DELETE a");
                assert_error("gql", &query);
            }
        }
    }
    for row in ["MATCH (a:N), (z:N)", "MATCH (a:N) WITH a, a.k AS z"] {
        let query =
            format!("{row} WITH a WHERE NOT EXISTS {{ MATCH (a)-[z:R*1..2]->() }} DETACH DELETE a");
        assert_error("cypher", &query);
    }
}

/// A value that a condition of a `CALL` body lets through to a longer edge is an error, as it is
/// for a node and for one edge.
#[test]
fn a_value_past_a_condition_is_refused_as_a_longer_edge() {
    for (language, query) in [
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL (d) { FILTER d > 0 MATCH ()-[d:R]->{1,2}() \
             RETURN count(*) AS c } FILTER c = 0 DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d CALL (d) { WITH d WHERE d > 0 \
             MATCH ()-[d:R*1..2]->() RETURN count(*) AS c } WITH a, c WHERE c = 0 DETACH DELETE a",
        ),
    ] {
        assert_error(language, query);
    }
}

/// One edge, or a literal, is known not to be a list of edges before anything runs, also where
/// no row comes to the pattern.
#[test]
fn one_edge_is_no_longer_edge_before_the_query_runs() {
    for (language, query) in [
        (
            "gql",
            "MATCH ()-[d:X]->() OPTIONAL MATCH ()-[d]->{1,2}() RETURN 1",
        ),
        (
            "gql",
            "MATCH ()-[d:X]->() CALL (d) { MATCH ()-[d]->{1,2}() RETURN 1 AS o } RETURN o",
        ),
        (
            "gql",
            "MATCH (:X) LET d = 1 CALL (d) { MATCH ()-[d]->{1,2}() RETURN 1 AS o } RETURN o",
        ),
        (
            "cypher",
            "MATCH ()-[d:X]->() OPTIONAL MATCH ()-[d*1..2]->() RETURN 1",
        ),
        (
            "cypher",
            "MATCH ()-[d:X]->() CALL { WITH d MATCH ()-[d*1..2]->() RETURN 1 AS o } RETURN o",
        ),
        (
            "cypher",
            "MATCH (:X) WITH 1 AS d OPTIONAL MATCH ()-[d*1..2]->() RETURN 1",
        ),
    ] {
        let error = run(&ring(), language, query).expect_err(query).to_string();
        assert!(
            error.contains("GRAFEO-Q002"),
            "{language} `{query}`: {error}"
        );
    }
}

/// The same in a pattern comprehension, wherever it stands and whatever the edge comes from. A
/// clause that matched the edge just before proves no list.
#[test]
fn one_edge_is_no_longer_edge_of_a_pattern_comprehension() {
    let size = "size([()-[s:R*1..2]->(b) | b.k])";
    let forms = [
        format!("RETURN {size} AS n"),
        format!("WITH {size} AS n RETURN n"),
        format!("WITH s WHERE {size} > 0 RETURN 1 AS n"),
    ];
    for rows in [
        "MATCH ()-[s:R]->()",
        "MATCH ()-[q:R]->() WITH q AS s",
        "MATCH ()-[q:R]->() UNWIND [q] AS s",
    ] {
        for form in &forms {
            assert_error("cypher", &format!("{rows} {form}"));
        }
    }
    for form in &forms {
        let query = format!("MATCH ()-[q:R]->() WITH [q] AS s {form}");
        assert_eq!(run(&ring(), "cypher", &query).unwrap(), [1; 4], "{query}");
    }
}

/// A list expression runs its subquery once per item, and a pattern comprehension is a
/// subquery too.
#[test]
fn a_longer_edge_in_a_list_expression_is_checked_too() {
    for rows in NOT_NODES {
        for (language, condition) in [
            (
                "gql",
                "any(i IN [1] WHERE NOT EXISTS { MATCH (a)-[d:R]->{1,2}() })",
            ),
            (
                "cypher",
                "any(i IN [1] WHERE NOT EXISTS { (a)-[d:R*1..2]->() })",
            ),
            (
                "cypher",
                "none(i IN [1] WHERE EXISTS { MATCH (a)-[d:R*1..2]->() })",
            ),
            ("cypher", "size([(a)-[d:R*1..2]->() | 1]) = 0"),
            (
                "cypher",
                "size([()-[d:R*1..2]->(c) WHERE c.k = 99 | c.k]) = 0",
            ),
        ] {
            let (row, after) = if language == "gql" {
                (rows[0], "FILTER")
            } else {
                (rows[1], "WITH * WHERE")
            };
            let query = format!("{row} {after} {condition} DETACH DELETE a");
            let db = ring();
            let ran = run(&db, language, &query);
            assert!(ran.is_err(), "{language} `{query}` ran");
            assert_eq!(
                left(&db),
                [Value::Int64(4), Value::Int64(0)],
                "{language} `{query}` wrote before its error"
            );
        }
    }
}

/// Bodies whose pattern gives one name to a node and to an edge; `s` is a node of the row.
const TWO_KINDS: [(&str, &str); 24] = [
    ("gql cypher", "(k)-[k:R]->{1,2}(b)"),
    ("gql cypher", "(a)-[k:R]->{1,2}(k)"),
    ("gql cypher", "(k)-[k:R]->{1}(b)"),
    ("gql cypher", "(k)-[k:R]->(b)"),
    ("gql cypher", "(a)-[k:R]->(k)"),
    ("gql cypher", "(s)-[k:R]->{1,2}(k)"),
    ("gql cypher", "(a)-[k:R]->(b)-[:R]->(k)"),
    ("gql cypher", "(s)-[s:R]->{1,2}(b)"),
    ("gql cypher", "()-[s:R]->{1,2}(b)"),
    ("gql cypher", "()-[s:R]->(b)"),
    ("gql", "(k)-[k:R]->?(b)"),
    ("gql", "(k), ()-[k:R]->{1,2}()"),
    ("gql", "()-[k:R]->{1,2}(), (k)"),
    ("gql", "(k) ((x)-[:R]->(z)){1,2} (c), (c)-[k:R]->(b)"),
    ("gql", "(k) ((x)-[k:R]->(z)){1,2} (c)"),
    ("gql", "((k)-[k:R]->(b)){1,2}"),
    ("gql", "((k)-[:R]->(b) | (a)-[k:R]->(b))"),
    ("gql", "ANY SHORTEST (k)-[k:R]->{1,2}(b)"),
    ("gql", "ANY SHORTEST (a)-[k:R]->(b)-[:R]->(c), (k)"),
    ("gql", "ANY SHORTEST (a)-[:R]->(k)-[:R]->(b), ()-[k:R]->()"),
    ("gql", "ANY SHORTEST (a)-[s:R]->{1,2}(b)"),
    ("gql", "ANY SHORTEST (a)-[:R]->(b)-[s:R]->{1,2}(c)"),
    ("cypher", "q = shortestPath((k)-[k:R*1..2]->(b))"),
    ("cypher", "q = shortestPath((a)-[s:R*1..2]->(b))"),
];

/// Bodies whose path has the name of a node or an edge in them.
const PATH_AND_ELEMENT: [(&str, &str); 23] = [
    ("gql cypher", "p = (p)-[:R]->(b)"),
    ("gql cypher", "p = (a)-[:R]->(p)"),
    ("gql cypher", "p = (a)-[p:R]->(b)"),
    ("gql cypher", "p = (a)-[p:R]->{1,2}(b)"),
    ("gql cypher", "p = (p)-[:R]->{1,2}(b)"),
    ("gql cypher", "p = (p:N)"),
    ("gql cypher", "p = (a)-[:R]->(p)-[:R]->(b)"),
    ("gql cypher", "p = (a)-[:R]->(b), (p)"),
    ("gql cypher", "(p), p = (a)-[:R]->(b)"),
    ("gql cypher", "p = (a)-[:R]->(b) MATCH (p)"),
    ("gql cypher", "(p) MATCH p = (a)-[:R]->(b)"),
    ("gql cypher", "()-[p:R]->() MATCH p = (a)-[:R]->(b)"),
    ("gql cypher", "s = (s)-[:R]->(b)"),
    ("gql", "((p = (p)-[:R]->(b)))"),
    ("gql", "p = (a) ((x)-[:R]->(p)){1,2} (b)"),
    ("gql", "p = (a) ((x)-[p:R]->(y)){1,2} (b)"),
    ("gql", "p = ANY SHORTEST (p:N)-[:R]->{1,2}(b)"),
    ("gql", "p = ANY SHORTEST (a)-[p:R]->{1,2}(b)"),
    ("gql", "p = ANY SHORTEST (a)-[p:R]->(b)"),
    ("gql", "p = ANY SHORTEST (a)-[:R]->(p)-[:R]->(b)"),
    ("cypher", "p = shortestPath((p)-[:R*1..2]->(b))"),
    ("cypher", "p = shortestPath((a)-[p:R*1..2]->(b))"),
    ("cypher", "p = allShortestPaths((a)-[:R*1..2]->(p))"),
];

/// Conditions on `s` with a body, true of a row for which the pattern `{}` has no match.
const NO_MATCH: [(&str, &str); 9] = [
    ("gql cypher", "NOT EXISTS { MATCH {} }"),
    ("cypher", "NOT EXISTS { {} }"),
    ("gql cypher", "COUNT { MATCH {} } = 0"),
    ("gql", "VALUE { MATCH {} RETURN count(*) } = 0"),
    ("cypher", "size([{} | 1]) = 0"),
    (
        "gql cypher",
        "EXISTS { MATCH (z) WHERE NOT EXISTS { MATCH {} } }",
    ),
    ("gql cypher", "any(i IN [1] WHERE NOT EXISTS { MATCH {} })"),
    (
        "gql cypher",
        "size([i IN [1] WHERE EXISTS { MATCH {} } | i]) = 0",
    ),
    (
        "gql cypher",
        "CASE WHEN EXISTS { MATCH {} } THEN false ELSE true END",
    ),
];

#[test]
fn one_name_for_a_node_and_an_edge_is_refused_in_every_body() {
    assert_two_kinds_refused(&TWO_KINDS);
}

#[test]
fn one_name_for_a_path_and_an_element_is_refused_in_every_body() {
    assert_two_kinds_refused(&PATH_AND_ELEMENT);
}

/// Each of `patterns`, a pattern with the languages that have it, in each condition of
/// [`NO_MATCH`] is refused before anything is written.
fn assert_two_kinds_refused(patterns: &[(&str, &str)]) {
    let mut wrong = Vec::new();
    for (languages, pattern) in patterns {
        for (hosts, condition) in NO_MATCH {
            // A path name, a search and a second MATCH stand behind MATCH only
            let bare = !["=", "ANY", "MATCH"]
                .iter()
                .any(|word| pattern.contains(word));
            if !bare && !condition.contains("MATCH {}") {
                continue;
            }
            let comprehension = condition.contains("[{}");
            for language in languages.split(' ').filter(|name| hosts.contains(name)) {
                let condition = condition.replace("{}", &written_in(language, pattern));
                let mut queries = vec![
                    format!("MATCH (s) WHERE {condition} DETACH DELETE s"),
                    format!("MATCH (s) RETURN {condition} AS none"),
                ];
                // A pattern comprehension is not supported in these two
                if !comprehension {
                    queries.push(format!("MATCH (s) SET s.hit = ({condition})"));
                    queries.push(format!("MATCH (s) RETURN s.k AS k ORDER BY {condition}"));
                }
                for query in queries {
                    let db = ring();
                    match db.execute_language(&query, language, None) {
                        Ok(_) => wrong.push(format!("{language}, ran: {query}")),
                        Err(error) if !error.to_string().contains("GRAFEO-Q002") => {
                            wrong.push(format!("{language}, {error}: {query}"));
                        }
                        Err(_) => {}
                    }
                    if left(&db) != [Value::Int64(4), Value::Int64(0)] {
                        wrong.push(format!("{language}, wrote: {query}"));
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

/// A path of the body may have a name that only the row around it, or a body around it, has.
#[test]
fn a_path_may_have_the_name_of_something_around_its_body() {
    for (language, query, wanted) in [
        (
            "gql cypher",
            "MATCH (p:N) RETURN COUNT { MATCH p = (a)-[:R]->(b) WHERE length(p) = 1 }",
            vec![4; 4],
        ),
        (
            "gql cypher",
            "MATCH ()-[p]->() RETURN COUNT { MATCH p = (a)-[:R]->(b) WHERE length(p) = 1 }",
            vec![4; 4],
        ),
        (
            "gql",
            "MATCH (n) LET p = 1 RETURN COUNT { MATCH p = (a)-[:R]->(b) WHERE length(p) = 1 }",
            vec![4; 4],
        ),
        (
            "gql cypher",
            "MATCH p = (c)-[:R]->(d) RETURN COUNT { MATCH p = (a)-[:R]->(b) }",
            vec![4; 4],
        ),
        (
            "gql cypher",
            "MATCH (n) RETURN COUNT { MATCH (p:N) WHERE EXISTS { MATCH p = (a)-[:R]->(b) } }",
            vec![4; 4],
        ),
        (
            "gql",
            "MATCH (p) RETURN COUNT { MATCH p = ANY SHORTEST (a)-[:R]->{1,2}(b) }",
            vec![8; 4],
        ),
    ] {
        for language in language.split(' ') {
            let found = run(&ring(), language, query);
            let found = found.unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
            assert_eq!(found, wanted, "{language} `{query}`");
        }
    }
}

/// A body inside another sees the path of the outer one, not what the row calls by its name.
#[test]
fn a_path_of_the_body_around_is_no_node() {
    for row in ["MATCH (s)", "MATCH (p)"] {
        for language in ["gql", "cypher"] {
            let query = format!(
                "{row} WHERE NOT EXISTS {{ MATCH p = (a)-[:R]->(b) \
                 WHERE EXISTS {{ MATCH (p)-[:R]->(b) }} }} DETACH DELETE {}",
                &row[7..8]
            );
            let db = ring();
            let error = (db.execute_language(&query, language, None))
                .expect_err(&query)
                .to_string();
            assert!(
                error.contains("is a path, so it cannot also be a node"),
                "{language} `{query}`: {error}"
            );
            assert_eq!(left(&db), [Value::Int64(4), Value::Int64(0)], "{query}");
        }
    }
}

/// The variable of a list expression hides a name of the row, and a filter that moves below a
/// `WITH` still reads what the `WITH` leaves out.
#[test]
fn names_in_a_list_expression_are_its_own() {
    for (language, query, wanted) in [
        (
            "gql",
            "MATCH (n:N)-[s]->() LET l = [n] FILTER any(s IN l WHERE EXISTS { MATCH (s)-[:R]->() }) \
             RETURN n.k",
            vec![1, 2, 3, 4],
        ),
        (
            "cypher",
            "MATCH (n:N)-[s]->() WITH n, s, [n] AS l \
             WHERE any(s IN l WHERE EXISTS { (s)-[:R]->() }) RETURN n.k",
            vec![1, 2, 3, 4],
        ),
        (
            "gql",
            "MATCH (p:N) WITH p.k AS n WHERE any(x IN [2] WHERE p.k > x) RETURN n",
            vec![3, 4],
        ),
    ] {
        let found = run(&ring(), language, query);
        let found = found.unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
        assert_eq!(found, wanted, "{language} `{query}`");
    }
}

/// A plain `MATCH` of a name that holds a value finds nothing, so what follows it does not run.
/// In a `CALL`, whose result may say that nothing was found, the value is an error.
#[test]
fn a_name_matched_alone_is_a_node() {
    for (language, rows, alone) in [
        ("gql", "MATCH (a:N) LET d = {}", "MATCH (d)"),
        (
            "gql",
            "MATCH (a:N) LET d = {}",
            "FILTER d IS NOT NULL MATCH (d)",
        ),
        (
            "gql",
            "MATCH (a:N) LET d = {}",
            "CALL db.labels() MATCH (d)",
        ),
        ("gql", "MATCH (a:N) LET d = {}", "MATCH (c:N), (d)"),
        ("cypher", "MATCH (a:N) WITH a, {} AS d", "MATCH (d)"),
        ("cypher", "MATCH (a:N) WITH a, {} AS d", "MATCH (c:N), (d)"),
    ] {
        for (value, nodes) in [("a.k", 4), ("a", 0)] {
            let db = ring();
            let query = format!("{} {alone} DETACH DELETE a", rows.replace("{}", value));
            run(&db, language, &query)
                .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
            assert_eq!(left(&db)[0], Value::Int64(nodes), "{language} `{query}`");
        }
    }
    assert_error(
        "cypher",
        "MATCH (a:N) WITH a, a.k AS d CALL { WITH d WITH d AS e MATCH (d) \
         RETURN count(*) AS c } DETACH DELETE a",
    );
}

/// A `CALL` body that comes to its pattern with a value is refused, whatever its conditions on
/// other names say, and also for a value it has made itself. Where no row comes to the pattern,
/// it finds as little for a node, and the statement runs.
#[test]
fn a_call_checks_the_rows_that_come_to_each_pattern() {
    let gql = "FILTER c = 0 DETACH DELETE n";
    let cypher = "WITH n, c WHERE c = 0 DETACH DELETE n";
    for (language, rows, body, after) in [
        ("gql", MIXED[0], "CALL (x, n) { FILTER {} MATCH (x:N)", gql),
        (
            "gql",
            MIXED[0],
            "CALL (x, n) { FILTER {} MATCH (c)-[]->(x)",
            gql,
        ),
        (
            "gql",
            MIXED[0],
            "CALL (x, n) { MATCH (o:N) WHERE o.k = 1 AND {} MATCH (x:N)",
            gql,
        ),
        (
            "gql",
            MIXED[0],
            "CALL (x, n) { MATCH (o:N) WHERE o.k = n.k AND {} MATCH (x:N)",
            gql,
        ),
        ("gql", MIXED[0], "CALL (x, n) { MATCH (x:N) WHERE {}", gql),
        (
            "gql",
            MIXED[0],
            "CALL (x, n) { MATCH (o:N), (x:N) WHERE {}",
            gql,
        ),
        (
            "cypher",
            MIXED[1],
            "CALL { WITH x, n WITH x, n WHERE {} MATCH (x:N)",
            cypher,
        ),
        (
            "gql",
            "MATCH (n:N)",
            "CALL (n) { LET d = n.k FILTER {} MATCH (d:N)",
            gql,
        ),
        (
            "gql",
            "MATCH (n:N)",
            "CALL (n) { LET d = n.k FILTER {} MATCH (d)-[]->()",
            gql,
        ),
        (
            "cypher",
            "MATCH (n:N)",
            "CALL { WITH n WITH n, n.k AS d WHERE {} MATCH (d:N)",
            cypher,
        ),
    ] {
        let query = |condition| {
            let body = body.replace("{}", condition);
            format!("{rows} {body} RETURN count(*) AS c }} {after}")
        };
        assert_error(language, &query("n.k > 0"));

        let (db, query) = (ring(), query("n.k > 9"));
        run(&db, language, &query).unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
        assert_eq!(left(&db)[0], Value::Int64(0), "{language} `{query}`");
    }
}

/// A condition on the name after its `MATCH` in a `CALL` does not take the value from the check.
#[test]
fn a_condition_after_the_match_of_a_call_does_not_hide_a_value() {
    for after in [
        "MATCH (d) FILTER d.on",
        "MATCH (d) FILTER d IS LABELED N",
        "MATCH (d) WHERE d.on",
        "MATCH (d) FILTER d IS NULL",
        "MATCH (d)-[:R]->(y) FILTER d.on",
    ] {
        assert_error(
            "gql",
            &format!(
                "MATCH (a:N) CALL (a) {{ LET d = a.k {after} RETURN count(*) AS c }} \
                 FILTER c = 0 DETACH DELETE a"
            ),
        );
    }
    for after in ["MATCH (d) WHERE d.on", "MATCH (d) WITH d WHERE d > 9"] {
        assert_error(
            "cypher",
            &format!(
                "MATCH (a:N) CALL {{ WITH a WITH a, a.k AS d {after} RETURN count(*) AS c }} \
                 WITH a, c WHERE c = 0 DETACH DELETE a"
            ),
        );
    }
}

/// A pattern in a list and a `MERGE` are refused as well.
#[test]
fn a_pattern_comprehension_and_a_merge_refuse_a_value() {
    for (language, query) in [
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d WHERE size([(d)-->() | 1]) = 0 DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d WHERE size([(:Nope)-->(d) | 1]) = 0 DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d MERGE (d)-[:X]->(:B) DETACH DELETE a",
        ),
        (
            "gql",
            "MATCH (a:N) LET d = a.k MERGE (d)-[:X]->(:B) DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d MERGE (:B)-[:X]->(d) DETACH DELETE a",
        ),
        (
            "gql",
            "MATCH (a:N) LET d = a.k MERGE (:B)-[:X]->(d) DETACH DELETE a",
        ),
    ] {
        assert_error(language, query);
    }
}

/// A condition on a node that the body has found still picks the nodes to start from.
#[test]
fn a_check_in_a_call_keeps_a_condition_at_its_scan() {
    let db = ring();
    let plan = db
        .execute_language(
            "EXPLAIN MATCH (x:N) CALL { WITH x MATCH (c:N) MATCH (x)-[:R]->(c) WHERE c.k = 2 \
             RETURN c.k AS k } RETURN k",
            "cypher",
            None,
        )
        .unwrap();
    let Value::String(plan) = &plan.rows()[0][0] else {
        panic!("no plan: {:?}", plan.rows());
    };
    let lines: Vec<&str> = plan.lines().map(str::trim).collect();
    let scan = (lines.iter()).position(|line| line.starts_with("NodeScan (c:N)"));
    let scan = scan.unwrap_or_else(|| panic!("{plan}"));
    assert_eq!(lines[scan - 1], "Filter (c.k Eq 2)", "{plan}");
}

/// A hop or a path from a name that holds a value is an error, also where a condition stands
/// between them, as in 0.6.4; from the nodes that a clause before it found, it is not.
#[test]
fn a_hop_or_a_path_from_a_value_is_refused() {
    for (language, after) in [
        (0, "MATCH (x)-[]->(y) RETURN y.k"),
        (0, "MATCH (x)-[]->()-[]->(y) RETURN y.k"),
        (0, "MATCH (x WHERE n.k > 0)-[]->(y) RETURN y.k"),
        (0, "MATCH ANY SHORTEST (x)-[]->*(y:N {k: 1}) RETURN y.k"),
        (1, "MATCH (x)-[]->(y) RETURN y.k"),
    ] {
        let language_name = ["gql", "cypher"][language];
        assert_error(language_name, &format!("{} {after}", MIXED[language]));
    }
    // A shortest path of Cypher has two ends that differ, which drops an integer.
    assert_error(
        "cypher",
        "MATCH (n:N)-[r]->() UNWIND [n, r] AS x MATCH p = shortestPath((x)-[*]->(y:N {k: 1})) \
         RETURN y.k",
    );
    assert_counts(&[
        (0, "MATCH (x) MATCH (x)-[]->(y)", 4),
        (0, "MATCH (x) RETURN x NEXT MATCH (x)-[]->(y)", 4),
        (1, "MATCH (x) WITH x MATCH (x)-[]->(y)", 4),
    ]);
}

/// The joined route of `EXISTS` starts from the distinct values of all rows, and a value among
/// many nodes is found there too.
#[test]
fn one_value_among_many_nodes_is_refused() {
    let db = GrafeoDB::new_in_memory();
    db.execute("FOR i IN range(1, 5000) INSERT (:N {k: i})-[:R]->(:M {k: i})")
        .unwrap();
    for body in ["(d:N)", "(d)-[]->() WHERE d.k = 1", "(c:Nope)-[]->(d)"] {
        for exists in ["EXISTS", "NOT EXISTS"] {
            let query = format!(
                "MATCH (a:N) LET d = CASE WHEN a.k = 4321 THEN a.k ELSE a END \
                 FILTER {exists} {{ MATCH {body} }} DETACH DELETE a"
            );
            let error = run(&db, "gql", &query).expect_err(&query).to_string();
            assert!(error.contains("a node is needed here"), "{query}: {error}");
            assert_eq!(left(&db)[0], Value::Int64(10_000), "{query}");
        }
    }
}

/// A plan kept for a parameter's first value is not used for one of another kind.
#[test]
fn a_kept_plan_checks_each_value_of_a_parameter() {
    let db = ring();
    for (language, query) in [
        (
            "gql",
            "MATCH (a:N) LET d = $x FILTER NOT EXISTS { MATCH (d:N) } DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, $x AS d WHERE NOT EXISTS { MATCH (d:N) } DETACH DELETE a",
        ),
    ] {
        for value in [
            Value::Int64(5),
            Value::from("a"),
            Value::Bool(true),
            Value::Int64(5),
        ] {
            let parameters = HashMap::from([("x".to_string(), value.clone())]);
            let ran = db.execute_language(query, language, Some(parameters));
            assert!(ran.is_err(), "{language} `{query}` with {value:?}");
            assert_eq!(left(&db)[0], Value::Int64(4), "{language} with {value:?}");
        }
    }
}

/// What keeps running, with its values: nodes, however the row came by them, nulls, names the
/// body binds or gives itself, and values its conditions read.
#[test]
fn nodes_nulls_and_names_of_the_body_run_as_before() {
    let mut wrong = Vec::new();
    for (language, query, wanted) in [
        ("gql", "MATCH (d:N) RETURN COUNT { MATCH (d) }", vec![1; 4]),
        (
            "gql",
            "MATCH (q:N) LET d = q RETURN COUNT { MATCH (c), (d) WHERE d.k = 2 }",
            vec![0, 0, 0, 4],
        ),
        (
            "gql",
            "MATCH (q:N) WITH collect(q) AS l FOR d IN l RETURN COUNT { MATCH (d)-[]->() }",
            vec![1; 4],
        ),
        (
            "gql",
            "MATCH (q:N) LET d = COALESCE(q, 1) RETURN COUNT { MATCH (d)-[]->() }",
            vec![1; 4],
        ),
        (
            "gql",
            "MATCH (q:N) LET d = [q, 5][0] RETURN COUNT { MATCH (d:N) }",
            vec![1; 4],
        ),
        (
            "gql",
            "MATCH (q:N) LET d = VALUE { MATCH (q)-[]->(z) RETURN z } \
             RETURN COUNT { MATCH (d)-[]->() }",
            vec![1; 4],
        ),
        (
            "gql",
            "MATCH (q:N) CALL (q) { MATCH (q)-[]->(d) RETURN d } RETURN COUNT { MATCH (d) }",
            vec![1; 4],
        ),
        (
            "gql",
            "MATCH (q:N) OPTIONAL MATCH (q)-[:X]->(d) RETURN COUNT { MATCH (c), (d) }",
            vec![0; 4],
        ),
        (
            "gql",
            "MATCH (q:N) LET d = null RETURN COUNT { MATCH (d:N) }",
            vec![0; 4],
        ),
        (
            "gql",
            "MATCH (q:N) OPTIONAL MATCH (q)-[:X]->(d) OPTIONAL MATCH (d)-[]->(e) RETURN e.k",
            vec![-1; 4],
        ),
        (
            "gql",
            "MATCH ()-[d]->() RETURN COUNT { MATCH ()-[d]->() }",
            vec![1; 4],
        ),
        (
            "gql",
            "MATCH ()-[d]->() RETURN COUNT { MATCH (c) WHERE d.k = 7 }",
            vec![4; 4],
        ),
        (
            "gql",
            "LET d = 2 RETURN COUNT { MATCH (c {k: d}) }",
            vec![1],
        ),
        (
            "gql",
            "LET d = 2 RETURN COUNT { MATCH d = ()-[]->() }",
            vec![4],
        ),
        (
            "gql",
            "MATCH (d:N) WITH d.k AS k RETURN COUNT { MATCH (d) }",
            vec![4; 4],
        ),
        (
            "gql",
            "MATCH ()-[d:R]->{2}() RETURN COUNT { MATCH ()-[d:R]->{1,2}() }",
            vec![1; 4],
        ),
        (
            "cypher",
            "MATCH ()-[d:R*2]->() RETURN COUNT { MATCH ()-[d:R*1..2]->() }",
            vec![1; 4],
        ),
        (
            "cypher",
            "MATCH ()-[r:R]->() WITH [r] AS d RETURN COUNT { MATCH ()-[d:R*1..2]->() }",
            vec![1; 4],
        ),
        (
            "cypher",
            "MATCH (q:N)-[r:R]->() WITH q, collect(r) AS d \
             RETURN COUNT { MATCH (q)-[d:R*1..2]->() }",
            vec![1; 4],
        ),
        (
            "cypher",
            "MATCH p = ()-[:R*2]->() WITH relationships(p) AS d \
             RETURN COUNT { MATCH ()-[d:R*1..2]->() }",
            vec![1; 4],
        ),
        (
            "cypher",
            "MATCH (q:N) WITH q, [] AS d RETURN COUNT { MATCH ()-[d:R*1..2]->() }",
            vec![0; 4],
        ),
        (
            "cypher",
            "MATCH (q:N) WITH q, null AS d RETURN COUNT { MATCH ()-[d:R*1..2]->() }",
            vec![0; 4],
        ),
        (
            "cypher",
            "MATCH ()-[r:R]->() WITH [r, null] AS d RETURN COUNT { MATCH ()-[d:R*1..2]->() }",
            vec![0; 4],
        ),
        // A condition before the pattern drops the value, or another branch of a union has the name.
        (
            "gql",
            "MATCH ()-[r:R]->() FOR d IN [[r], 5] CALL (d) { FILTER NOT d IS TYPED INTEGER \
             MATCH ()-[d:R]->{1,2}() RETURN count(*) AS c } RETURN c",
            vec![0, 0, 0, 0, 1, 1, 1, 1],
        ),
        (
            "gql",
            "MATCH ()-[r:R]->() FOR d IN [[r], 5] CALL (d) { LET t = d IS TYPED INTEGER \
             FILTER NOT t MATCH ()-[d:R]->{1,2}() RETURN count(*) AS c } RETURN c",
            vec![0, 0, 0, 0, 1, 1, 1, 1],
        ),
        (
            "gql",
            "MATCH ()-[r:R]->() FOR d IN [[r], 5] FILTER d IS TYPED INTEGER \
             OR (NOT d IS TYPED INTEGER AND EXISTS { MATCH ()-[d:R]->{1,2}() }) RETURN count(*)",
            vec![8],
        ),
        (
            "cypher",
            "WITH 2 AS d CALL { WITH d RETURN d AS e UNION ALL \
             MATCH ()-[d:R*1..2]->() RETURN size(d) AS e } RETURN sum(e)",
            vec![14],
        ),
        // No row gets past such a condition to the pattern.
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL (d) { FILTER d < 0 MATCH ()-[d:R]->{1,2}() \
             RETURN count(*) AS c } RETURN c",
            vec![0; 4],
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a.k AS d CALL (d) { WITH d WHERE d < 0 MATCH ()-[d:R*1..2]->() \
             RETURN count(*) AS c } RETURN c",
            vec![0; 4],
        ),
        // A condition that compares the edges with a value is no pattern of that name.
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL (d) { MATCH ()-[r:R]->{1,2}() WHERE r = d \
             RETURN count(*) AS c } RETURN c",
            vec![0; 4],
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a.k AS d CALL (d) { MATCH ()-[r:R*1..2]->() WHERE r = d \
             RETURN count(*) AS c } RETURN c",
            vec![0; 4],
        ),
        // The body gives the name something else before a pattern uses it.
        (
            "cypher",
            "WITH 2 AS d CALL { WITH d MATCH (c) WITH c AS d MATCH (d)-[]->() \
             RETURN count(*) AS n } RETURN n",
            vec![4],
        ),
        (
            "cypher",
            "WITH 2 AS d CALL { WITH d MATCH (c) UNWIND [c] AS e WITH e AS d \
             WHERE EXISTS { MATCH (d)-[]->()-[]->() } RETURN count(*) AS n } RETURN n",
            vec![4],
        ),
        (
            "cypher",
            "WITH 2 AS d CALL { WITH d MATCH (c) WITH c AS d MATCH (e), (d)-[]->(e) \
             RETURN count(*) AS n } RETURN n",
            vec![4],
        ),
        (
            "cypher",
            "WITH 2 AS d CALL { WITH d MATCH (c) WITH c AS d OPTIONAL MATCH (d)-[]->(e) \
             RETURN count(e) AS n } RETURN n",
            vec![4],
        ),
        (
            "cypher",
            "WITH 2 AS d CALL { MATCH (c) UNWIND [c] AS d MATCH (d)-[]->() \
             RETURN count(*) AS n } RETURN n",
            vec![4],
        ),
        (
            "gql",
            "LET d = 2 CALL (d) { MATCH (c) WHERE c.k <> d WITH c AS d MATCH (d)-[]->() \
             RETURN count(*) AS n } RETURN n",
            vec![3],
        ),
    ] {
        match run(&ring(), language, query) {
            Ok(found) if found == wanted => {}
            found => wrong.push(format!("{language} `{query}`: {found:?}, not {wanted:?}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// What to write for the nodes of a mixed list: the label test, and a plain `MATCH`.
#[test]
fn a_label_test_and_a_plain_match_take_the_nodes_of_a_mixed_list() {
    for (language, items) in [
        ("gql", "MATCH (n:N) FOR x IN [n, 5]"),
        (
            "gql",
            "MATCH p = (:N {k: 1})-[]->()-[]->() FOR x IN nodes(p) || relationships(p)",
        ),
        ("cypher", "MATCH (n:N) UNWIND [n, 5] AS x"),
        (
            "cypher",
            "MATCH p = (:N {k: 1})-[]->()-[]->() UNWIND nodes(p) + relationships(p) AS x",
        ),
    ] {
        let nodes = if items.contains("[n, 5]") {
            vec![1, 2, 3, 4]
        } else {
            vec![1, 2, 3]
        };
        for after in ["WITH x WHERE x:N", "MATCH (x:N)"] {
            let query = format!("{items} {after} RETURN x.k");
            assert_eq!(
                run(&ring(), language, &query).unwrap(),
                nodes,
                "{language} `{query}`"
            );
        }
    }
}

/// A kind test in front keeps a value from the subquery with `AND`, also inside an `OR` or a
/// `CASE`; `x IS TYPED INTEGER OR EXISTS { .. }` alone does not.
#[test]
fn a_guard_keeps_a_value_from_the_subquery() {
    const VALUE: &str = "x IS TYPED INTEGER";
    let items = "MATCH (n:N) FOR x IN [n, 5] WITH x WHERE";
    for body in ["(x:N)", "(x)", "(x)-[:R]->()-[:R]->()", "(c)-[]->(x)"] {
        for subquery in [
            format!("EXISTS {{ MATCH {body} }}"),
            format!("COUNT {{ MATCH {body} }} > 0"),
        ] {
            for (condition, wanted) in [
                (format!("NOT {VALUE} AND {subquery}"), 4),
                (format!("{VALUE} OR (NOT {VALUE} AND {subquery})"), 8),
                (
                    format!("CASE WHEN NOT {VALUE} AND {subquery} THEN false ELSE true END"),
                    4,
                ),
            ] {
                let query = format!("{items} {condition} RETURN count(*)");
                let found = run(&ring(), "gql", &query);
                let found = found.unwrap_or_else(|error| panic!("`{query}`: {error}"));
                assert_eq!(found, [wanted], "`{query}`");
            }
        }
    }
    let query = format!("{items} {VALUE} OR x:N RETURN count(*)");
    assert_eq!(run(&ring(), "gql", &query).unwrap(), [8]);

    for condition in [
        format!("{VALUE} OR EXISTS {{ MATCH (x:N) }}"),
        format!("CASE WHEN {VALUE} THEN true ELSE EXISTS {{ MATCH (x:N) }} END"),
        format!("{VALUE} OR EXISTS {{ MATCH (x)-[:R]->()-[:R]->() }}"),
    ] {
        let query = format!("{items} {condition} RETURN count(*)");
        let error = run(&ring(), "gql", &query).expect_err(&query).to_string();
        assert!(
            error.contains("a node is needed here"),
            "`{query}`: {error}"
        );
    }
}

/// The rows of a mixed list, each `x` a node or 5, in GQL and in Cypher.
const MIXED: [&str; 2] = [
    "MATCH (n:N) FOR x IN [n, 5]",
    "MATCH (n:N) UNWIND [n, 5] AS x",
];

/// Asserts how many rows each query gives over the [`MIXED`] rows.
fn assert_counts(cases: &[(usize, &str, i64)]) {
    let mut wrong = Vec::new();
    for (language, after, wanted) in cases {
        let query = format!("{} {after} RETURN count(*) AS c", MIXED[*language]);
        match run(&ring(), ["gql", "cypher"][*language], &query) {
            Ok(found) if found == [*wanted] => {}
            found => wrong.push(format!("`{query}` gives {found:?}, not {wanted}")),
        }
    }
    assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
}

/// A plain `MATCH` of a name finds the nodes only: alone, and with a property map, a WHERE (of
/// the element or of the clause), a label expression, a condition on another pattern of the
/// clause, a subquery, or a projection after it.
#[test]
fn a_plain_match_finds_no_value() {
    const GQL: usize = 0;
    const CYPHER: usize = 1;
    assert_counts(&[
        (GQL, "MATCH (x)", 4),
        (CYPHER, "MATCH (x)", 4),
        (GQL, "MATCH (x) WHERE n.k = 1", 1),
        (GQL, "MATCH (x), (c:N) WHERE c.k = 1", 4),
        (GQL, "MATCH (x) WHERE x IS TYPED INTEGER", 0),
        (
            GQL,
            "MATCH (x) WHERE EXISTS { MATCH (c:N) WHERE c.k = 1 }",
            4,
        ),
        (GQL, "RETURN x NEXT MATCH (x)", 4),
        (GQL, "WITH x AS y MATCH (y)", 4),
        (GQL, "WITH x LIMIT 8 MATCH (x)", 4),
        (GQL, "MATCH (x) WITH x AS y WHERE y:N", 4),
        (CYPHER, "MATCH (x) WITH x AS y WHERE y:N", 4),
        (GQL, "MATCH (x) WITH x LIMIT 8 WHERE x:N", 4),
        (CYPHER, "MATCH (x) WITH x LIMIT 8 WHERE x:N", 4),
        (CYPHER, "MATCH (x) WITH x ORDER BY n.k LIMIT 8 WHERE x:N", 4),
        (GQL, "MATCH (x) WITH x, count(*) AS many WHERE x:N", 4),
        (CYPHER, "MATCH (x) WITH x, count(*) AS many WHERE x:N", 4),
        (GQL, "MATCH (x {k: 1})", 1),
        (CYPHER, "MATCH (x {k: 1})", 1),
        (GQL, "MATCH (x) WHERE x.k = 1", 1),
        (CYPHER, "MATCH (x) WHERE x.k = 1", 1),
        (GQL, "MATCH (x WHERE x.k = 1)", 1),
        (GQL, "MATCH (x:N|M)", 4),
        (GQL, "MATCH (x:!M)", 4),
        (GQL, "MATCH (x:%)", 4),
        (GQL, "MATCH (x) WHERE NOT x IS TYPED INTEGER", 4),
        (CYPHER, "MATCH (x) WHERE x:N", 4),
        (GQL, "MATCH (x) FILTER x IS LABELED N", 4),
        (GQL, "MATCH (x) WITH x WHERE x:N", 4),
        (CYPHER, "MATCH (x) WITH x WHERE x:N", 4),
        (GQL, "MATCH (x), (c:N {k: 1}) WHERE x IS LABELED N", 4),
        (GQL, "MATCH (x), (c:N) WHERE x.k = c.k", 4),
        (GQL, "MATCH (c:N), (x) WHERE x.k = c.k", 4),
        (GQL, "MATCH (x), (c)-[]->(e) WHERE x.k = e.k", 4),
        (GQL, "MATCH (c)-[]->(e), (x) WHERE x.k = e.k", 4),
        (CYPHER, "MATCH (x), (c:N) WHERE x.k = c.k", 4),
        (CYPHER, "MATCH (x) MATCH (c:N) WHERE c.k = x.k", 4),
        (
            GQL,
            "MATCH (x) WHERE EXISTS { MATCH (c:N) WHERE c.k = x.k }",
            4,
        ),
        (
            CYPHER,
            "MATCH (x) WHERE EXISTS { MATCH (c:N) WHERE c.k = x.k }",
            4,
        ),
        (
            GQL,
            "MATCH (x) WHERE COUNT { MATCH (c:N) WHERE c.k = x.k } = 1",
            4,
        ),
        (
            GQL,
            "MATCH (x WHERE NOT x IS TYPED INTEGER AND EXISTS { MATCH (x)-[]->()-[]->() })",
            4,
        ),
        (GQL, "MATCH (x {k: 1})-[]->(z)", 1),
        (GQL, "MATCH (x {k: 1}) (()-[]->()){2} (y)", 1),
        (GQL, "MATCH (x:N) (()-[]->()){1,2} (y)", 8),
        (GQL, "MATCH ((x:N)-[]->(y) | (x:N)<-[]-(y))", 8),
        (GQL, "RETURN x NEXT MATCH (x {k: 1})", 1),
    ]);
}

/// The body of a `CALL` that keeps a value from its patterns with a condition on the row alone
/// runs for the nodes: before the pattern, beside one that does not use the name, on a name
/// computed from it or on another name of the row, and in each branch of a union.
#[test]
fn a_call_that_filters_first_runs_its_patterns_for_the_nodes() {
    const GQL: usize = 0;
    const CYPHER: usize = 1;
    let filtered = "FILTER NOT x IS TYPED INTEGER";
    let hop = "MATCH (x)-[:R]->(y) RETURN y.k AS k";
    let gql = |body: &str| format!("CALL (x) {{ {body} }}");
    let cypher = |body: &str| format!("CALL {{ {body} }}");
    let cases = [
        (GQL, gql(&format!("FILTER x IS LABELED N {hop}")), 4),
        (GQL, gql(&format!("{filtered} {hop}")), 4),
        (
            GQL,
            gql(&format!("{filtered} MATCH (x:N) RETURN x.k AS k")),
            4,
        ),
        (
            GQL,
            gql(&format!("{filtered} MATCH (x) RETURN x.k AS k")),
            4,
        ),
        (
            GQL,
            gql(&format!(
                "{filtered} MATCH ((x)-[]->(y) | (x)<-[]-(y)) RETURN y.k AS k"
            )),
            8,
        ),
        (GQL, gql(&format!("{filtered} OPTIONAL {hop}")), 4),
        (
            GQL,
            gql(&format!("{filtered} CALL (x) {{ {hop} }} RETURN k")),
            4,
        ),
        (
            GQL,
            gql(&format!(
                "{filtered} MATCH (c) WHERE EXISTS {{ MATCH (x)-[:R]->(c) }} RETURN c.k AS k"
            )),
            4,
        ),
        (
            GQL,
            gql(&format!("LET t = x IS TYPED INTEGER FILTER NOT t {hop}")),
            4,
        ),
        (
            GQL,
            gql(&format!(
                "MATCH (c:N {{k: 1}}), (e:N {{k: 2}}) WHERE NOT x IS TYPED INTEGER {hop}"
            )),
            4,
        ),
        (
            GQL,
            format!("LET a = x IS LABELED N CALL (x, a) {{ FILTER a {hop} }}"),
            4,
        ),
        (
            GQL,
            format!("OPTIONAL {}", gql(&format!("{filtered} {hop}"))),
            8,
        ),
        (CYPHER, cypher(&format!("WITH x WITH x WHERE x:N {hop}")), 4),
        (
            CYPHER,
            cypher(&format!("WITH x WITH x WHERE x <> 5 {hop}")),
            4,
        ),
        (CYPHER, gql(&format!("WITH x WHERE x:N {hop}")), 4),
        (
            CYPHER,
            cypher(&format!(
                "WITH x WITH x WHERE EXISTS {{ MATCH (c:N) WHERE c.k = x.k }} {hop}"
            )),
            4,
        ),
        (
            CYPHER,
            cypher(&format!(
                "WITH x WITH x WHERE x:N {hop} \
                 UNION ALL WITH n MATCH (n)-->(x:N) RETURN x.k AS k"
            )),
            12,
        ),
        (
            CYPHER,
            cypher(&format!(
                "WITH x WITH x WHERE x:N {hop} \
                 UNION ALL WITH x WITH x WHERE NOT x:N RETURN 0 AS k"
            )),
            4,
        ),
    ];
    let cases: Vec<(usize, &str, i64)> = (cases.iter())
        .map(|(language, after, wanted)| (*language, after.as_str(), *wanted))
        .collect();
    assert_counts(&cases);
}

/// A branch of a union in a Cypher `CALL` has only the names it imports: any other is a node or
/// an edge of its own, whatever the row has under that name.
#[test]
fn a_branch_that_does_not_import_a_name_has_its_own() {
    for (query, wanted) in [
        (
            "WITH 2 AS d CALL { WITH d RETURN d AS e UNION ALL MATCH (d:N) RETURN d.k AS e } \
             RETURN sum(e)",
            12,
        ),
        (
            "WITH 2 AS d CALL { MATCH (d:N) RETURN d.k AS e UNION ALL WITH d RETURN d AS e } \
             RETURN sum(e)",
            12,
        ),
        (
            "WITH 2 AS d, 3 AS f CALL { WITH d MATCH (f:N) RETURN f.k + d AS e \
             UNION ALL WITH f MATCH (d:N) RETURN d.k + f AS e } RETURN sum(e)",
            40,
        ),
        (
            "MATCH (a:N) WITH a, a.k AS d CALL { WITH d RETURN d AS e \
             UNION MATCH (z)-->(d:N) RETURN d.k AS e } RETURN sum(e)",
            40,
        ),
        (
            "WITH 2 AS d CALL { WITH d MATCH (c:N) RETURN c AS e \
             UNION ALL MATCH ()-[d:R]->(e) RETURN e } RETURN count(e)",
            8,
        ),
        (
            "MATCH ()-[d]->() CALL { WITH d RETURN d.k AS e \
             UNION ALL MATCH (d:N) RETURN d.k AS e } RETURN sum(e)",
            68,
        ),
        (
            "MATCH (d:N) CALL { WITH d RETURN d.k AS e \
             UNION ALL MATCH ()-[d:R]->() RETURN d.k AS e } RETURN sum(e)",
            122,
        ),
        (
            "WITH 2 AS d CALL { WITH d CALL { MATCH (d:N) RETURN count(*) AS c } RETURN c } \
             RETURN c",
            4,
        ),
    ] {
        let found = run(&ring(), "cypher", query);
        let found = found.unwrap_or_else(|error| panic!("`{query}`: {error}"));
        assert_eq!(found, [wanted], "`{query}`");
    }
}

/// Where the rows of a union hold a node or an edge under one name, a plain `MATCH` of it finds
/// the nodes.
#[test]
fn a_union_of_nodes_and_edges_has_its_nodes_only() {
    for language in ["gql", "cypher"] {
        let query = "CALL { MATCH (x:N) RETURN x UNION ALL MATCH ()-[x:R]->() RETURN x } \
                     MATCH (x) RETURN count(*)";
        assert_eq!(run(&ring(), language, query).unwrap(), [4], "{language}");
    }
}

/// A condition that lets the value through changes nothing: the value is an error, and nothing
/// is written.
#[test]
fn a_value_that_the_conditions_let_through_is_refused() {
    for (language, after) in [
        // The condition is on a name that a pattern before it uses.
        (
            0,
            "CALL (x) { MATCH (c)-[]->(x {k: 99}) RETURN count(*) AS c } \
             FILTER c = 0 DETACH DELETE n",
        ),
        (
            0,
            "CALL (x) { MATCH (x) LET t = x.k FILTER t = 99 MATCH (x)-[]->(y) \
             RETURN count(*) AS c } FILTER c = 0 DETACH DELETE n",
        ),
        // It is in one branch, and the other has none.
        (
            1,
            "CALL { WITH x WITH x WHERE x:N MATCH (x)-->(y) RETURN count(y) AS c \
             UNION ALL WITH x MATCH (x:N) RETURN count(x) AS c } \
             WITH n, c WHERE c = 0 DETACH DELETE n",
        ),
        // It is in an optional pattern, which drops no row.
        (
            1,
            "CALL { WITH x OPTIONAL MATCH (c:N) WHERE x.k = 99 MATCH (x:N) \
             RETURN count(x) AS c } WITH n, c WHERE c = 0 DETACH DELETE n",
        ),
        // It is before a count, which gives a row all the same.
        (
            1,
            "CALL { WITH x WITH x WHERE x:N WITH count(*) AS many MATCH (x:N) \
             RETURN count(x) AS c } WITH n, c WHERE c = 0 DETACH DELETE n",
        ),
    ] {
        assert_error(
            ["gql", "cypher"][language],
            &format!("{} {after}", MIXED[language]),
        );
    }
}

/// An item made null first is no error in any form, and its row stays.
#[test]
fn an_item_made_null_keeps_its_row_in_every_form() {
    let gql = "LET y = CASE WHEN x IS LABELED N THEN x END";
    let cypher = "WITH n, x, CASE WHEN x:N THEN x END AS y";
    for (language, after, wanted) in [
        (
            0,
            "FILTER x IS TYPED INTEGER OR EXISTS { MATCH (y:N) } RETURN count(*)",
            8,
        ),
        (0, "OPTIONAL MATCH (y:N)-[:R]->(z) RETURN count(*)", 8),
        (
            0,
            "CALL (y) { MATCH (y:N) RETURN count(*) AS c } RETURN sum(c)",
            4,
        ),
        (0, "MATCH (y) RETURN count(*)", 4),
        (
            1,
            "WHERE x = 5 OR EXISTS { MATCH (y:N) } RETURN count(*)",
            8,
        ),
        (1, "OPTIONAL MATCH (y:N)-[:R]->(z) RETURN count(*)", 8),
        (1, "RETURN sum(size([(y:N)-->() | 1]))", 4),
    ] {
        let query = format!("{} {} {after}", MIXED[language], [gql, cypher][language]);
        let found = run(&ring(), ["gql", "cypher"][language], &query);
        let found = found.unwrap_or_else(|error| panic!("`{query}`: {error}"));
        assert_eq!(found, [wanted], "`{query}`");
    }
}

/// After or before a `CALL` without `YIELD`, whose columns the statement does not know, a value
/// is refused as without it, also when the procedure gives a column with the name.
#[test]
fn a_call_without_yield_beside_a_value_does_not_hide_it() {
    for rows in [
        [
            "MATCH (a:N) LET d = a.k CALL seven()",
            "MATCH (a:N) WITH a, a.k AS d CALL seven()",
        ],
        [
            "MATCH (a:N) FOR d IN [a, 5] CALL other()",
            "MATCH (a:N) UNWIND [a, 5] AS d CALL other()",
        ],
        [
            "CALL other() MATCH (a:N) LET d = a.k",
            "CALL other() MATCH (a:N) WITH *, a.k AS d",
        ],
        [
            "CALL seven() MATCH (a:N) FOR d IN [a, 5]",
            "CALL seven() MATCH (a:N) UNWIND [a, 5] AS d",
        ],
    ] {
        assert_refused(rows, &AS_A_NODE, false);
    }
    for (language, query) in [
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL (d) { CALL seven() MATCH (d:N) RETURN count(*) AS c } \
             FILTER c = 0 DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d \
             CALL { WITH d CALL seven() MATCH (d:N) RETURN count(*) AS c } \
             WITH a, c WHERE c = 0 DETACH DELETE a",
        ),
    ] {
        assert_error(language, query);
    }
}

/// Beside such a call a plain `MATCH` finds the nodes and no value, and a name that only the
/// pattern has is no name of the row, whatever the procedure calls its column.
#[test]
fn a_call_without_yield_beside_a_match_keeps_its_nodes() {
    for (language, query, hits) in [
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL seven() MATCH (d) SET a.hit = 1",
            0,
        ),
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL other() MATCH (d) DETACH DELETE a",
            0,
        ),
        (
            "gql",
            "CALL seven() MATCH (a:N) LET d = a.k MATCH (d), (c) SET a.hit = 1",
            0,
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d CALL seven() MATCH (d) SET a.hit = 1",
            0,
        ),
        (
            "gql",
            "MATCH (a:N) LET d = a CALL seven() MATCH (d) SET d.hit = 1",
            4,
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a AS d CALL other() MATCH (d) SET d.hit = 1",
            4,
        ),
        (
            "gql",
            "CALL seven() CALL { MATCH (d:N) RETURN d.k AS k } MATCH (c:N {k: k}) SET c.hit = 1",
            4,
        ),
        (
            "gql",
            "MATCH (c:N) CALL seven() CALL (c) { MATCH (d:N)-[]->(c) RETURN d.k AS k } SET c.hit = 1",
            4,
        ),
        (
            "cypher",
            "MATCH (c:N) CALL seven() CALL { WITH * MATCH (d:N)-[]->(c) RETURN d.k AS k } SET c.hit = 1",
            4,
        ),
        (
            "cypher",
            "MATCH (c:N) CALL { CALL seven() } CALL { WITH * MATCH (e:N)-[]->(c) RETURN e.k AS k } SET c.hit = 1",
            4,
        ),
        (
            "cypher",
            "MATCH (c:N) CALL seven() CALL (*) { MATCH (d:N)-[]->(c) RETURN d.k AS k } SET c.hit = 1",
            4,
        ),
        (
            "gql",
            "CALL seven() MATCH (c:N) OPTIONAL MATCH (d:N)-[]->(c) SET d.hit = 1",
            4,
        ),
        (
            "gql",
            "CALL other() CALL seven() MATCH (c:N) OPTIONAL MATCH (e:N)-[]->(c) SET e.hit = 1",
            4,
        ),
        (
            "gql",
            "CALL other() CALL { MATCH (c:N) RETURN * } OPTIONAL MATCH (d:N)-[]->(c) SET d.hit = 1",
            4,
        ),
        (
            "cypher",
            "MATCH (c:N) CALL seven() WITH c, size([(x:N)-->(c) | 1]) AS n SET c.hit = n",
            4,
        ),
    ] {
        let db = ring();
        if let Err(error) = run(&db, language, query) {
            panic!("{language} `{query}`: {error}");
        }
        assert_eq!(
            left(&db),
            [Value::Int64(4), Value::Int64(hits)],
            "{language} `{query}`"
        );
    }
}

/// Whether the plan of `query` checks the rows of the body of a `CALL`.
fn checks_a_body(db: &GrafeoDB, language: &str, query: &str) -> bool {
    let plan = db
        .execute_language(&format!("EXPLAIN {query}"), language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
    format!("{:?}", plan.rows()).contains("HoldsElements")
}

/// A name that the rows around a `CALL` have matched is what it is, so its body does not check
/// it: with a scope clause, without one and with an importing `WITH`, for nodes and for edges.
#[test]
fn a_call_does_not_check_a_name_matched_around_it() {
    let db = ring();
    for (language, query) in [
        (
            "gql",
            "MATCH (d:N) CALL (d) { MATCH (d)-[]->(x) RETURN count(x) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (d:N) CALL { MATCH (d)-[]->(x) RETURN count(x) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (d:N) FILTER d.k > 1 CALL (d) { MATCH (d:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (:N)-[]->(d) CALL (d) { MATCH (c), (d) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH ()-[e:R]->() CALL (e) { MATCH (x)-[e]->(y) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (d:N) CALL (d) { MATCH (d)-[]->(x) RETURN x UNION ALL MATCH (d)<-[]-(x) RETURN x } RETURN x.k AS c",
        ),
        (
            "cypher",
            "MATCH (d:N) CALL (d) { MATCH (d)-[]->(x) RETURN count(x) AS c } RETURN c",
        ),
        (
            "cypher",
            "MATCH (d:N) CALL (*) { MATCH (d)-[]->(x) RETURN count(x) AS c } RETURN c",
        ),
        (
            "cypher",
            "MATCH (d:N) CALL { WITH d MATCH (d)-[]->(x) RETURN count(x) AS c } RETURN c",
        ),
        (
            "cypher",
            "MATCH ()-[e:R]->() CALL { WITH e MATCH (x)-[e]->(y) RETURN count(*) AS c } RETURN c",
        ),
        (
            "cypher",
            "MATCH (n:N) WITH n AS d CALL { WITH d MATCH (d)-[]->(x) RETURN count(x) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (n:N) LET d = n CALL (d) { MATCH (d:N) RETURN count(*) AS c } RETURN c",
        ),
        // A branch of a UNION is no body of a CALL.
        (
            "cypher",
            "MATCH (n:N) UNWIND [n] AS d MATCH (d:N) RETURN count(*) AS c UNION ALL RETURN 1 AS c",
        ),
    ] {
        assert!(!checks_a_body(&db, language, query), "{language} `{query}`");
        assert!(
            !run(&db, language, query).unwrap().is_empty(),
            "{language} `{query}`"
        );
    }
}

/// The body checks every other name: one it binds itself, one of a `CALL` in it, one that a
/// write, a procedure or a list gave, and one that an `OPTIONAL MATCH` may have left a value.
#[test]
fn a_call_checks_a_name_that_nothing_around_it_matched() {
    let db = ring();
    db.execute("CREATE PROCEDURE node() RETURNS (n NODE) AS { MATCH (n:N {k: 1}) RETURN n }")
        .unwrap();
    for (language, query) in [
        (
            "gql",
            "MATCH (d:N) CALL (d) { WITH d AS e MATCH (e:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (d:N) CALL (d) { LET e = d MATCH (e:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (d:N) CALL (d) { FOR e IN [d] MATCH (e:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "MATCH (d:N) CALL (d) { CALL (d) { MATCH (d:N) RETURN count(*) AS c } RETURN c } RETURN c",
        ),
        (
            "gql",
            "MATCH (n:N) FOR d IN [n] CALL (d) { MATCH (d:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "gql",
            "CALL node() YIELD n AS d CALL (d) { MATCH (d:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "cypher",
            "MATCH (d:N) CALL { WITH d WITH d.k AS d MATCH (d:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "cypher",
            "MATCH (d:N) CALL { WITH d UNWIND [d] AS e MATCH (e:N) RETURN count(*) AS c } RETURN c",
        ),
        (
            "cypher",
            "CREATE (d:Made) WITH d CALL { WITH d MATCH (d:Made) RETURN count(*) AS c } RETURN c",
        ),
    ] {
        assert!(checks_a_body(&db, language, query), "{language} `{query}`");
    }
    for (language, query) in [
        (
            "gql",
            "MATCH (d:N) CALL (d) { LET e = d.k MATCH (e:N) RETURN count(*) AS c } FILTER c = 0 DETACH DELETE d",
        ),
        (
            "gql",
            "MATCH (a:N) LET d = a.k CALL (a, d) { MATCH (a)-[]->(b) CALL (d) { MATCH (d:N) RETURN count(*) AS n } RETURN sum(n) AS c } FILTER c = 0 DETACH DELETE a",
        ),
        (
            "gql",
            "MATCH (a:N) LET d = a.k OPTIONAL MATCH (d) CALL (d) { MATCH (d:N) RETURN count(*) AS c } FILTER c = 0 DETACH DELETE a",
        ),
        (
            "gql",
            "MATCH (d:N) CALL (d) { MATCH ()-[d]->() RETURN count(*) AS c } FILTER c = 0 DETACH DELETE d",
        ),
        (
            "gql",
            "MATCH ()-[d]->() CALL (d) { MATCH (d:N) RETURN count(*) AS c } FILTER c = 0 MATCH (a:N) DETACH DELETE a",
        ),
        (
            "cypher",
            "MATCH (d:N) CALL { WITH d WITH d, d.k AS e MATCH (e:N) RETURN count(*) AS c } WITH d, c WHERE c = 0 DETACH DELETE d",
        ),
        (
            "cypher",
            "MATCH (a:N) WITH a, a.k AS d CALL (*) { MATCH (a)-[]->(b) CALL (d) { MATCH (d:N) RETURN count(*) AS n } RETURN sum(n) AS c } WITH a, c WHERE c = 0 DETACH DELETE a",
        ),
    ] {
        assert_error(language, query);
    }
}

/// A pattern in the ORDER BY of a RETURN reads the returned column of its name, as after a WITH: a
/// computed column is no node or edge, and a null has no edges. `k` 1 has no edge out, 2 has one
/// and 3 has two.
#[test]
fn a_pattern_in_an_order_by_reads_the_column_that_hides_a_node() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (a:N {k: 1}), (b:N {k: 2})-[:R {k: 5}]->(a), (c:N {k: 3})-[:R {k: 6}]->(a), (c)-[:R {k: 7}]->(b)")
        .unwrap();
    let order = |language: &str, query: &str| -> Vec<i64> {
        db.execute_language(query, language, None)
            .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
            .rows()
            .iter()
            .map(|row| row[0].as_int64().unwrap())
            .collect()
    };
    for language in ["gql", "cypher"] {
        for distinct in ["", "DISTINCT "] {
            let nodes = format!("MATCH (p:N) RETURN {distinct}p.k AS k");
            let edges = format!("MATCH ()-[p:R]->() RETURN {distinct}p.k AS k");
            let of_an_edge = "EXISTS { MATCH (:N {k: 2})-[p]->() } DESC, k";
            for key in [
                "COUNT { MATCH (p)-[:R]->() } DESC, k",
                "COUNT { MATCH (p)-[:R]->() } DESC, k LIMIT 1",
                "EXISTS { MATCH (p)-[:R]->() }, k",
                "COUNT { MATCH (:N)-[:R]->(p) } DESC, k",
            ] {
                for hiding in ["1", "'a'", "[1]", "{z: 1}", "p.k", "p.k + 1"] {
                    let query = format!("{nodes}, {hiding} AS p ORDER BY {key}");
                    assert!(
                        db.execute_language(&query, language, None).is_err(),
                        "{language} `{query}`"
                    );
                }
                let query = format!("{nodes}, null AS p ORDER BY {key}");
                let found = &[1, 2, 3][..if key.contains("LIMIT") { 1 } else { 3 }];
                assert_eq!(order(language, &query), found, "{language} `{query}`");
            }
            for hiding in ["1", "'a'", "[1]", "{z: 1}", "p.k", "p.k + 1"] {
                let query = format!("{edges}, {hiding} AS p ORDER BY {of_an_edge}");
                assert!(
                    db.execute_language(&query, language, None).is_err(),
                    "{language} `{query}`"
                );
            }
            let query = format!("{edges}, null AS p ORDER BY {of_an_edge}");
            assert_eq!(order(language, &query), [5, 6, 7], "{language} `{query}`");
        }
    }
    // A column that is a node is read itself.
    for language in ["gql", "cypher"] {
        let nodes = "MATCH (p:N), (q:N) WHERE q.k = 4 - p.k RETURN p.k AS k, q AS p \
                     ORDER BY COUNT { MATCH (p)-[:R]->() }";
        assert_eq!(order(language, nodes), [3, 2, 1], "{language} `{nodes}`");
    }
    for hiding in ["1", "'a'", "[1]", "{z: 1}", "p.k"] {
        assert_error(
            "cypher",
            &format!(
                "MATCH (p:N) WITH p.k AS k, {hiding} AS p ORDER BY COUNT {{ MATCH (p)-[:R]->() }} RETURN k"
            ),
        );
    }
    // The variable is no node either, and the column does not change that.
    assert_error(
        "cypher",
        "UNWIND [1] AS p MATCH (q:N) RETURN q.k AS k, 2 AS p ORDER BY COUNT { MATCH (p)-[:R]->() }",
    );
    // The statement after a NEXT reads the column.
    assert_error(
        "gql",
        "MATCH (p:N) RETURN p.k AS k, 1 AS p NEXT RETURN k ORDER BY COUNT { MATCH (p)-[:R]->() }",
    );
}
