//! A name that `CALL ... YIELD` binds in the middle of a statement is bound as
//! any other: no later clause binds it again, a pattern that comes back to it
//! reads it, and a `*` passes it on.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main yielded_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_common::utils::error::Error;
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;

/// Two nodes with an edge between them, a procedure that returns the text `W`,
/// which is also the one label, and one that returns two numbers.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for statement in [
        "INSERT (:W {i: 1})-[:E {k: 7}]->(:W {i: 2})",
        "CREATE PROCEDURE one() RETURNS (m STRING) AS { RETURN 'W' AS m }",
        "CREATE PROCEDURE two() RETURNS (x INTEGER) AS { UNWIND [1, 2] AS x RETURN x }",
    ] {
        db.execute(statement).unwrap();
    }
    db
}

const GQL: &[&str] = &["gql"];
const CYPHER: &[&str] = &["cypher"];
const BOTH: &[&str] = &["gql", "cypher"];

fn run(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<Value>>, Error> {
    match language {
        "gql" => db.execute(query),
        _ => db.execute_cypher(query),
    }
    .map(|result| result.rows().to_vec())
}

fn answer(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    run(db, language, query).unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
}

/// The nodes, the edges and the sum of `i`.
fn graph(db: &GrafeoDB) -> Vec<Vec<Value>> {
    let mut rows = answer(db, "gql", "MATCH (n) RETURN count(n) AS c, sum(n.i) AS i");
    rows.extend(answer(db, "gql", "MATCH ()-[r]->() RETURN count(r) AS c"));
    rows
}

/// The ways a `CALL ... YIELD` after another clause gives a row `m`, a text.
const YIELDS: &[(&str, &[&str])] = &[
    ("CALL one() YIELD m", BOTH),
    ("CALL grafeo.labels() YIELD label AS m", BOTH),
    ("CALL one() YIELD m WHERE m = 'W'", BOTH),
    ("OPTIONAL CALL one() YIELD m", GQL),
];

/// The other ways a clause gives a row `m`, a text.
const VALUES: &[(&str, &[&str])] = &[
    ("UNWIND ['W'] AS m", BOTH),
    ("WITH n, 'W' AS m", BOTH),
    ("CALL (n) { RETURN 'W' AS m }", BOTH),
    ("FOR m IN ['W']", GQL),
    ("LET m = 'W'", GQL),
];

/// What binds a name anew: the clause, its languages and the status it fails
/// with after a `YIELD` (empty: refused as a name that is bound already). Every
/// other bound name is refused there too.
const BINDS_AGAIN: &[(&str, &[&str], &str)] = &[
    ("CREATE (m:Q) RETURN m", BOTH, ""),
    ("CREATE (:Q)-[:R]->(m:Q) RETURN m", BOTH, ""),
    ("INSERT (m:Q) RETURN m", GQL, ""),
    ("INSERT (m {i: 5}) RETURN m", GQL, ""),
    ("MERGE (m:Q) RETURN m", BOTH, ""),
    ("MERGE (n)-[:R]->(m:Q) RETURN m", BOTH, ""),
    ("MERGE (n)-[:R]->(m {i: 5}) RETURN m", BOTH, ""),
    ("MERGE (m:Q)-[:R]->(n) RETURN m", BOTH, ""),
    ("MERGE (n)-[m:R]->(:Q) RETURN m", BOTH, ""),
    ("MERGE (n)-[m:E]->(:W) RETURN m", BOTH, ""),
    ("CREATE (n)-[m:R]->(:Q) RETURN m", CYPHER, ""),
    ("FOREACH (x IN [1] | CREATE (m:Q))", CYPHER, ""),
    ("FOREACH (x IN [1] | MERGE (m:Q))", CYPHER, ""),
    ("SET n.i = 5 CREATE (m:Q) RETURN m", BOTH, ""),
    ("CALL one() YIELD m RETURN m", BOTH, ""),
    ("CALL (n) { RETURN 1 AS m } RETURN m", BOTH, ""),
    ("WITH *, 5 AS m RETURN m", CYPHER, ""),
    ("WITH *, m AS m RETURN m", CYPHER, ""),
    ("MATCH (n)-[:E]->(m) RETURN m", BOTH, "22G12"),
    ("MATCH (m)-[:E]->(n) RETURN m", BOTH, "22G12"),
    ("MATCH (n)-[m:E]->() RETURN m", BOTH, "22G12"),
    ("MATCH (n)-[:E*1..2]->(m) RETURN m", BOTH, "22G12"),
    ("OPTIONAL MATCH (n)-[:E]->(m) RETURN m", BOTH, "22G12"),
    ("MERGE (n)-[:R]->(m) RETURN m", BOTH, "22G12"),
    ("RETURN [(n)-[:E]->(m) | m.i] AS l", CYPHER, "22G12"),
];

/// `clause` after `binder` is refused, with nothing written; after a `YIELD`
/// (`status` given), with that status or, where it is empty, as a name that is
/// bound already. Returns what is wrong.
fn refused(language: &str, binder: &str, clause: &str, status: Option<&str>) -> Option<String> {
    let db = database();
    let before = graph(&db);
    let query = format!("MATCH (n:W {{i: 1}}) {binder} {clause}");
    let wrong = match (run(&db, language, &query), status) {
        (Ok(rows), _) => Some(format!("ran: {rows:?}")),
        (Err(_), None) => None,
        (Err(error), Some("")) => {
            let text = error.to_string();
            let says = [
                "already bound",
                "bound variable 'm'",
                "already declared outside",
                "already one of the variables",
            ];
            (!text.starts_with("GRAFEO-Q002") || !says.iter().any(|said| text.contains(said)))
                .then_some(text)
        }
        (Err(error), Some(status)) => {
            let found = GqlStatus::from(&error);
            (found.as_str() != status).then(|| format!("{}: {error}", found.as_str()))
        }
    };
    let after = graph(&db);
    let wrong = wrong.or_else(|| (after != before).then(|| format!("wrote: {after:?}")));
    wrong.map(|wrong| format!("{language} `{query}`: {wrong}"))
}

#[test]
fn a_yielded_name_is_not_bound_again() {
    let mut wrong = Vec::new();
    for &(clause, languages, status) in BINDS_AGAIN {
        for &language in languages {
            let binders = |all: &'static [(&str, &[&str])]| {
                all.iter()
                    .filter(move |(_, spoken)| spoken.contains(&language))
                    .map(|(binder, _)| *binder)
            };
            for binder in binders(YIELDS) {
                wrong.extend(refused(language, binder, clause, Some(status)));
                let between = format!("{binder} CALL two() YIELD x");
                wrong.extend(refused(language, &between, clause, Some(status)));
            }
            for binder in binders(VALUES) {
                wrong.extend(refused(language, binder, clause, None));
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

fn text(text: &str) -> Value {
    Value::from(text)
}

/// What still runs after a `YIELD`, and its answer.
#[test]
fn a_yielded_name_is_read_and_passed_on() {
    let w = || text("W");
    let one = || Value::Int64(1);
    let two = || Value::Int64(2);
    let cases: Vec<(&str, &[&str], Vec<Value>)> = vec![
        // The name is dropped, so it is free.
        ("WITH n CREATE (m:Q) RETURN n.i AS i", BOTH, vec![one()]),
        ("CREATE (q:Q {k: m}) RETURN q.k AS k", BOTH, vec![w()]),
        (
            "MERGE (n)-[:R]->(q:Q {k: m}) RETURN q.k AS k",
            BOTH,
            vec![w()],
        ),
        (
            "MATCH (n)-[:E]->(z) RETURN m, z.i AS i",
            BOTH,
            vec![w(), two()],
        ),
        (
            "OPTIONAL MATCH (z:X {k: m}) RETURN m, z.i AS i",
            BOTH,
            vec![w(), Value::Null],
        ),
        (
            "OPTIONAL MATCH (n)-[:E]->(z) WHERE m = 'W' RETURN m, z.i AS i",
            BOTH,
            vec![w(), two()],
        ),
        (
            "CALL (n, m) { RETURN m + '!' AS p } RETURN p",
            BOTH,
            vec![text("W!")],
        ),
        ("RETURN m ORDER BY m LIMIT 1", BOTH, vec![w()]),
        // A subquery of a condition reads the name.
        (
            "MATCH (n)-[:E]->(z) WHERE EXISTS { MATCH (z)<-[:E]-(a) WHERE m = 'W' } \
             RETURN count(*) AS c",
            BOTH,
            vec![one()],
        ),
        (
            "MATCH (n)-[:E]->(z) WHERE NOT EXISTS { MATCH (z)<-[:E]-(a) WHERE m = 'W' } \
             RETURN count(*) AS c",
            BOTH,
            vec![Value::Int64(0)],
        ),
        (
            "MATCH (n)-[:E]->(z) WHERE z.i > 5 OR EXISTS { MATCH (z)<-[:E]-(a) WHERE m = 'W' } \
             RETURN count(*) AS c",
            BOTH,
            vec![one()],
        ),
        (
            "RETURN 7 AS m, m AS o GROUP BY m, o",
            GQL,
            vec![Value::Int64(7), w()],
        ),
        (
            "RETURN upper(m) AS m, count(*) AS c GROUP BY m",
            GQL,
            vec![w(), one()],
        ),
        // GQL names the new edge, whatever had the name before.
        (
            "INSERT (n)-[m:R]->(q:Q) RETURN type(m) AS t",
            GQL,
            vec![text("R")],
        ),
        (
            "MATCH ((n)-[:E]->(z) | (z)-[:E]->(n)) RETURN m, z.i AS i",
            GQL,
            vec![w(), two()],
        ),
        (
            "WITH *, count(*) AS c RETURN m, c",
            CYPHER,
            vec![w(), one()],
        ),
        (
            "WITH *, count(*) AS c MATCH (n)-[:E]->(z) RETURN z.i AS i, m",
            CYPHER,
            vec![two(), w()],
        ),
        ("WITH *, 1 AS y RETURN m, y", CYPHER, vec![w(), one()]),
        (
            "WITH m, [(n)-[:E]->(z) WHERE m = 'W' | z.i] AS l RETURN m, l[0] AS i",
            CYPHER,
            vec![w(), two()],
        ),
    ];
    let mut wrong = Vec::new();
    for (clause, languages, expected) in &cases {
        for (binder, spoken) in YIELDS {
            for language in languages
                .iter()
                .filter(|language| spoken.contains(language))
            {
                let query = format!("MATCH (n:W {{i: 1}}) {binder} {clause}");
                match run(&database(), language, &query) {
                    Ok(rows) if rows == std::slice::from_ref(expected) => {}
                    found => wrong.push(format!("{language} `{query}`: {found:?}")),
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong: {wrong:#?}", wrong.len());
}

/// A clause that gives a yielded name a new value leaves one variable of that
/// name, bound as before.
#[test]
fn a_yielded_name_given_again_is_one_variable() {
    let db = database();
    let int = Value::Int64;
    let node = "MATCH (n:W {i: 1}) CALL two() YIELD x";
    for (query, languages, expected) in [
        (
            format!("{node} UNWIND [n] AS x WITH *, count(*) AS c RETURN x.i AS i, c"),
            CYPHER,
            vec![vec![int(1), int(2)]],
        ),
        (
            format!(
                "{node} UNWIND [n.i] AS x MATCH (n)-[:E]->(b) \
                 WHERE EXISTS {{ MATCH (b)<-[:E]-(c) WHERE x = 1 }} RETURN count(*) AS c"
            ),
            BOTH,
            vec![vec![int(2)]],
        ),
        (
            "MATCH (n:W) CALL two() YIELD x LET x = n.i \
             RETURN x AS x, count(*) AS c GROUP BY x ORDER BY x"
                .to_string(),
            GQL,
            vec![vec![int(1), int(2)], vec![int(2), int(2)]],
        ),
    ] {
        for language in languages {
            assert_eq!(
                answer(&db, language, &query),
                expected,
                "{language} `{query}`"
            );
        }
    }
    for (clause, languages) in [
        ("UNWIND ['V'] AS m", BOTH),
        ("FOR m IN ['V']", GQL),
        ("LET m = 'V'", GQL),
    ] {
        for language in languages {
            let binder = format!("CALL one() YIELD m {clause}");
            let wrong = refused(language, &binder, "CREATE (m:Q) RETURN m", Some(""));
            assert_eq!(wrong, None, "{language} `{binder}`");
        }
    }
}

/// The name before `AS` is not bound, and a call without `YIELD` binds none.
#[test]
fn the_other_names_of_a_call_stay_free() {
    for language in BOTH {
        for tail in [
            "CALL grafeo.labels() YIELD label AS m CREATE (label:Q) RETURN m",
            "CALL grafeo.labels() MERGE (n)-[:R]->(o:Q) RETURN o.i AS i",
        ] {
            let db = database();
            let query = format!("MATCH (n:W {{i: 1}}) {tail}");
            assert_eq!(answer(&db, language, &query).len(), 1, "{language}");
            let made = answer(&db, "gql", "MATCH (q:Q) RETURN count(q) AS c");
            assert_eq!(made, [[Value::Int64(1)]], "{language} `{query}`");
        }
    }
}

/// A `*` beside an aggregate groups by the yielded name too: two nodes and two
/// property keys are four groups.
#[test]
fn a_star_beside_an_aggregate_groups_by_a_yielded_name() {
    let db = database();
    let calls = "MATCH (n:W) CALL grafeo.propertyKeys() YIELD propertyKey AS m";
    for tail in [
        "WITH *, count(*) AS c RETURN c",
        "WITH *, count(*) AS c RETURN c, m",
    ] {
        let rows = answer(&db, "cypher", &format!("{calls} {tail}"));
        let counts: Vec<&Value> = rows.iter().map(|row| &row[0]).collect();
        assert_eq!(counts, [&Value::Int64(1); 4], "{tail}");
    }
    let result = db
        .execute_cypher(&format!("{calls} RETURN *, count(*) AS c"))
        .unwrap();
    assert_eq!(result.columns, ["m", "n", "c"]);
    assert_eq!(result.rows().len(), 4);
}

/// A `RETURN *` of a subquery returns the name its own call yields.
#[test]
fn a_subquery_returns_a_yielded_name_with_a_star() {
    for language in BOTH {
        for body in [
            "CALL one() YIELD m",
            "MATCH (n)-[:E]->(z) CALL one() YIELD m",
        ] {
            let query = format!("MATCH (n:W {{i: 1}}) CALL (n) {{ {body} RETURN * }} RETURN m");
            assert_eq!(
                answer(&database(), language, &query),
                [[text("W")]],
                "{language} `{query}`"
            );
        }
    }
}

/// A `*` passes on an unnamed property a subquery returns, as it does a yielded
/// name.
#[test]
fn a_star_passes_on_an_unnamed_property_of_a_subquery() {
    let start = "MATCH (n:W {i: 1}) CALL (n)";
    let unnamed = "{ RETURN n.i }";
    let cases = [
        (
            "cypher",
            format!("{unnamed} WITH *, count(*) AS c RETURN *"),
            true,
        ),
        ("cypher", format!("{unnamed} RETURN *, count(*) AS c"), true),
        (
            "cypher",
            format!("{{ CALL (n) {unnamed} RETURN * }} RETURN *"),
            false,
        ),
        (
            "gql",
            format!("{{ CALL (n) {unnamed} RETURN * }} RETURN *"),
            false,
        ),
    ];
    for (language, tail, counts) in cases {
        let query = format!("{start} {tail}");
        let result = database()
            .session()
            .execute_language(&query, language, None)
            .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"));
        let columns: &[&str] = if counts {
            &["n", "n.i", "c"]
        } else {
            &["n", "n.i"]
        };
        assert_eq!(result.columns, columns, "{language} `{query}`");
        assert_eq!(result.rows().len(), 1, "{language} `{query}`");
        assert_eq!(result.rows()[0][1], Value::Int64(1), "{language} `{query}`");
    }
}

/// A Cypher subquery without a `RETURN` adds nothing to its row, so the name
/// its own call yields stays free after it.
#[test]
fn a_subquery_without_a_result_keeps_its_yielded_name() {
    let one = || vec![vec![Value::Int64(1)]];
    let two = || vec![vec![Value::Int64(2)]];
    let cases = [
        ("CREATE (m:Q) RETURN n.i AS i", one(), 3),
        ("MERGE (m:Q) RETURN n.i AS i", one(), 3),
        ("MATCH (n)-[:E]->(m) RETURN m.i AS i", two(), 2),
        ("OPTIONAL MATCH (n)-[:E]->(m) RETURN m.i AS i", two(), 2),
        ("CALL one() YIELD m RETURN m", vec![vec![text("W")]], 2),
        ("WITH *, count(*) AS c RETURN c", one(), 2),
        ("WITH *, 5 AS m RETURN m", vec![vec![Value::Int64(5)]], 2),
    ];
    for subquery in [
        "CALL { CALL one() YIELD m }",
        "CALL (n) { CALL one() YIELD m }",
        "CALL (n) { CALL one() YIELD m WHERE m = 'W' }",
    ] {
        for (clause, expected, nodes) in &cases {
            let db = database();
            let query = format!("MATCH (n:W {{i: 1}}) {subquery} {clause}");
            assert_eq!(&answer(&db, "cypher", &query), expected, "`{query}`");
            let count = answer(&db, "gql", "MATCH (a) RETURN count(a) AS c");
            assert_eq!(count, [[Value::Int64(*nodes)]], "`{query}`");
        }
        let start = format!("MATCH (n:W {{i: 1}}) {subquery}");
        let result = database()
            .execute_cypher(&format!("{start} RETURN *"))
            .unwrap();
        assert_eq!(result.columns, ["n"], "{start}");
        let error = run(&database(), "cypher", &format!("{start} RETURN m")).unwrap_err();
        assert!(
            error.to_string().contains("Undefined variable 'm'"),
            "{start}: {error}"
        );
    }
    // An outer variable of the name is not in its way.
    let query = "MATCH (m:W {i: 1}) CALL { CALL one() YIELD m } RETURN m.i AS i";
    assert_eq!(answer(&database(), "cypher", query), one());
}

/// The path `MERGE` of GQL makes nothing new for a node or an edge that is
/// bound, as Cypher's; a bound node's name alone is an end of the path.
#[test]
fn a_path_merge_makes_nothing_of_a_bound_name() {
    let nodes = "MATCH (n:W {i: 1}), (a:W {i: 2})";
    let edge = "MATCH (n)-[m:E]->(b)";
    for language in BOTH {
        for (start, merge) in [
            (nodes, "MERGE (n)-[:R]->(a:W)"),
            (nodes, "MERGE (n)-[:R]->(a:Q)"),
            (nodes, "MERGE (n)-[:R]->(a {k: 9})"),
            (nodes, "MERGE (n:W)-[:R]->(a)"),
            (nodes, "MERGE (n)-[:R]->(:Q)-[:R]->(a:W)"),
            (edge, "MERGE (b)-[m:R]->(n) ON CREATE SET m.z = 1"),
            (edge, "MERGE (n)-[m:E]->(b) ON MATCH SET m.z = 1"),
        ] {
            let db = database();
            let before = graph(&db);
            let query = format!("{start} {merge}");
            let error = run(&db, language, &query).expect_err(&query).to_string();
            assert!(
                error.starts_with("GRAFEO-Q002") && error.contains("already bound"),
                "{language} `{query}`: {error}"
            );
            assert_eq!(graph(&db), before, "{language} `{query}`");
            let written = answer(&db, "gql", "MATCH ()-[r]->() RETURN r.z AS z");
            assert_eq!(written, [[Value::Null]], "{language} `{query}`");
        }
        let db = database();
        let query = format!("{nodes} MERGE (n)-[:R]->(a) RETURN a.i AS i");
        assert_eq!(answer(&db, language, &query), [[Value::Int64(2)]]);
        let count = answer(&db, "gql", "MATCH (a) RETURN count(a) AS c");
        assert_eq!(count, [[Value::Int64(2)]], "{language}");
        // A name the pattern itself repeats is new, not bound.
        let query = "MERGE (q:Q)-[:R]->(q) RETURN 1 AS one";
        assert_eq!(
            answer(&db, language, query),
            [[Value::Int64(1)]],
            "{language}"
        );
    }
}
