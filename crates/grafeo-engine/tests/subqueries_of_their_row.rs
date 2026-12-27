//! What a subquery, a list pattern and an OPTIONAL MATCH read of the row they
//! run for (#863 to #867): a condition stays with the rows it was written for,
//! a name is one element wherever it stands, and a null is a value a subquery
//! can ask about, but no node. Each class is held against the same question
//! asked without the subquery, or with a WITH between two clauses.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main subqueries_of_their_row::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<Vec<Value>> {
    let mut rows = db
        .execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .to_vec();
    rows.sort_by_key(|row| format!("{row:?}"));
    rows
}

/// Alix and Gus know each other, Gus knows Vincent, Mia nobody; Alix and Gus
/// live in Oslo.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:Person {name: 'Alix', age: 30})-[:KNOWS]->(g:Person {name: 'Gus', age: 40}), \
         (g)-[:KNOWS]->(a), (g)-[:KNOWS]->(:Person {name: 'Vincent', age: 50}), \
         (:Person {name: 'Mia', age: 60}), (a)-[:LIVES_IN]->(o:City {name: 'Oslo'}), \
         (g)-[:LIVES_IN]->(o)",
    )
    .unwrap();
    db
}

/// #863: a WHERE decides which rows go on to the OPTIONAL MATCH, whatever it
/// holds beside a condition on the row.
/// Reported by weeksie in #863.
#[test]
fn an_optional_match_finds_the_matches_of_the_rows_a_where_keeps() {
    let db = people();
    for language in LANGUAGES {
        for test in [
            "p.age < 45 AND NOT EXISTS { MATCH (q)-[:LIVES_IN]->() }",
            "p.age < 45 AND EXISTS { MATCH (q)-[:LIVES_IN]->() }",
            "NOT EXISTS { MATCH (q)-[:LIVES_IN]->() } AND p.age < 45",
            "NOT EXISTS { MATCH (p)-[:KNOWS]->(x) WHERE p.age = 99 }",
            "NOT EXISTS { MATCH (p)-[:KNOWS]->(x) WHERE p.age = 99 } AND p.age < 45",
            "p.age = 99 OR NOT EXISTS { MATCH (p)-[:KNOWS]->(x) WHERE p.age = 99 }",
            "p.age < 45 AND COUNT { MATCH (q)-[:LIVES_IN]->() } = 0",
        ] {
            let matched = format!("MATCH (p:Person)-[:KNOWS]->(q) WHERE {test}");
            let optional = "OPTIONAL MATCH (p)-[:KNOWS]->(f) RETURN p.name, q.name, f.name";
            // Everyone who knows somebody has a match, so the plain MATCH finds the same.
            let expected = rows(
                &db,
                language,
                &format!("{matched} MATCH (p)-[:KNOWS]->(f) RETURN p.name, q.name, f.name"),
            );
            assert!(!expected.is_empty(), "{language} `{test}`");
            for between in ["", "WITH p, q "] {
                let query = format!("{matched} {between}{optional}");
                assert_eq!(
                    rows(&db, language, &query),
                    expected,
                    "{language} `{query}`"
                );
            }
        }
        // A random value is drawn once per row
        for row in rows(
            &db,
            language,
            "UNWIND range(1, 100) AS i MATCH (p:Person {name: 'Gus'}) WHERE p.age > 80 * rand() \
             OPTIONAL MATCH (p)-[:KNOWS]->(f) RETURN i, f.name",
        ) {
            assert_ne!(row[1], Value::Null, "{language}");
        }
    }
}

/// #864: whatever a list pattern reads of its row, in its WHERE or its item,
/// it reads of this row.
/// Reported by weeksie in #864.
#[test]
fn a_list_pattern_reads_its_row_inside_a_subquery() {
    let db = people();
    let names = |names: &[&str]| Value::List(names.iter().map(|&name| name.into()).collect());
    let pairs = [("Alix", "Gus"), ("Gus", "Alix"), ("Gus", "Vincent")];
    for (test, alix, gus) in [
        ("(p)-[:KNOWS]->(:Person {name: 'Vincent'})", false, true),
        ("NOT (p)-[:KNOWS]->(:Person {name: 'Vincent'})", true, false),
        (
            "EXISTS { MATCH (x:Person) WHERE x.age = p.age + 20 }",
            true,
            true,
        ),
        ("COUNT { (p)-[:KNOWS]->() } = 2", false, true),
        ("size([(p)-[:KNOWS]->(x) | x.name]) = 1", true, false),
    ] {
        let list = format!("[(q)<-[:KNOWS]-(r) WHERE {test} | r.name]");
        let expected: Vec<Vec<Value>> = pairs
            .iter()
            .map(|&(p, q)| {
                let kept = if p == "Alix" { alix } else { gus };
                let list = names(&[p][..usize::from(kept)]);
                vec![p.into(), q.into(), list]
            })
            .collect();
        for query in [
            format!("MATCH (p:Person)-[:KNOWS]->(q) RETURN p.name, q.name, {list} AS l"),
            format!("MATCH (p:Person)-[:KNOWS]->(q) WITH *, {list} AS l RETURN p.name, q.name, l"),
            format!(
                "MATCH (p:Person)-[:KNOWS]->(q) CALL {{ WITH p, q RETURN {list} AS l }} \
                 RETURN p.name, q.name, l"
            ),
        ] {
            assert_eq!(rows(&db, "cypher", &query), expected, "`{query}`");
        }
    }
    assert_eq!(
        rows(
            &db,
            "cypher",
            "MATCH (p:Person)-[:KNOWS]->(q {name: 'Alix'}) \
             RETURN [(q)-[:KNOWS]->(r) | COUNT { (p)-[:KNOWS]->() }] AS l"
        ),
        [[Value::List(vec![Value::Int64(2)].into())]]
    );
    // After a subquery that returns `*` the names of the row are not known
    // before the plan; a list named as a node of the next pattern is no node
    for (items, expected) in [
        (
            "[(q)<-[:KNOWS]-(r) WHERE r.age < p.age + 1 | r.name] AS l, 0 AS n",
            [&["Alix"][..], &["Gus"], &["Gus"]],
        ),
        (
            "[(q)<-[:KNOWS]-(r) WHERE EXISTS { (p)-[:KNOWS]->(:Person {name: 'Vincent'}) } \
             | r.name] AS l, 0 AS n",
            [&[], &["Gus"], &["Gus"]],
        ),
        (
            "[(x)<-[:KNOWS]-(q) | x.name] AS r, [(q)<-[:KNOWS]-(r) | r.name] AS l",
            [&["Alix"][..], &["Gus"], &["Gus"]],
        ),
    ] {
        let query = format!(
            "MATCH (p:Person)-[:KNOWS]->(q) CALL {{ MATCH (c:City) RETURN * }} \
             WITH p, q, {items} RETURN p.name, q.name, l"
        );
        let expected: Vec<Vec<Value>> = pairs
            .iter()
            .zip(expected)
            .map(|(&(p, q), list)| vec![p.into(), q.into(), names(list)])
            .collect();
        assert_eq!(rows(&db, "cypher", &query), expected, "`{query}`");
    }
}

/// #865: a node named twice in the body of an EXISTS is one node, whether or
/// not the body reads the row.
/// Reported by weeksie in #865.
#[test]
fn an_exists_that_comes_back_to_a_node_of_its_own_finds_that_node() {
    let db = people();
    for language in LANGUAGES {
        // One edge there and back is a match in GQL, unless its edges must differ
        let gql = language == "gql";
        let different = if gql { "DIFFERENT EDGES " } else { "" };
        let there_and_back = format!("MATCH {different}(n)<-[:KNOWS]-()-[:KNOWS]->(n)");
        let there_and_back_of_the_row = format!("{there_and_back} WHERE p.name <> 'Nobody'");
        for (body, found) in [
            (there_and_back.as_str(), false),
            (there_and_back_of_the_row.as_str(), false),
            ("MATCH (n)<-[:KNOWS]-()-[:KNOWS]->(n)", gql),
            (
                "MATCH (n)-[:KNOWS]->()-[:KNOWS]->(n) WHERE p.name <> 'Nobody'",
                true,
            ),
            ("MATCH (n)-[:KNOWS]->()-[:KNOWS]->(n)", true),
            ("MATCH (n:City)<-[:LIVES_IN]-()-[:KNOWS]->(n)", false),
            ("MATCH (n)-[:KNOWS]->(m), (m)-[:KNOWS]->(n)", true),
            (
                "MATCH (n:Person {name: 'Vincent'})-[:KNOWS]->()-[:KNOWS]->(n)",
                false,
            ),
        ] {
            for (test, kept) in [("EXISTS", found), ("NOT EXISTS", !found)] {
                // The outer cycle makes a name for its own check
                for outer in ["(p:City)", "(p:Person)-[:KNOWS]->()-[:KNOWS]->(p)"] {
                    let every = rows(&db, language, &format!("MATCH {outer} RETURN p.name"));
                    let query = format!("MATCH {outer} WHERE {test} {{ {body} }} RETURN p.name");
                    let expected = if kept { every } else { Vec::new() };
                    assert_eq!(
                        rows(&db, language, &query),
                        expected,
                        "{language} `{query}`"
                    );
                }
            }
        }
    }
}

/// #866: an OPTIONAL MATCH after another finds what it finds with a WITH of the named
/// columns between them, and a name the planner made is no column.
/// Reported by weeksie in #866.
#[test]
fn an_optional_match_after_another_finds_what_it_finds_alone() {
    let db = people();
    let patterns = [
        "(p)-[:LIVES_IN]->(c)",
        "(p)-[:KNOWS]->(p)",
        "(p)-[:KNOWS]->(q1)-[:KNOWS]->(p)",
        "(p)-[:LIVES_IN]->(c)<-[:LIVES_IN]-(q2)",
        "(p)-[:KNOWS]->(q3)",
        "(c)<-[:LIVES_IN]-(p)-[:KNOWS]->(q4)-[:LIVES_IN]->(c)",
    ];
    for language in LANGUAGES {
        for (i, first) in patterns.iter().enumerate() {
            for (j, second) in patterns.iter().enumerate() {
                if i == j {
                    continue;
                }
                let named: Vec<String> = (1..=4)
                    .map(|n| format!("q{n}"))
                    .filter(|name| first.contains(name) || second.contains(name))
                    .collect();
                let returned = named.iter().map(|name| format!(", {name}.name AS {name}"));
                let returned: String = returned.collect();
                let mut bound = String::new();
                for name in named.iter().filter(|name| first.contains(name.as_str())) {
                    bound.push_str(", ");
                    bound.push_str(name);
                }
                let query = |between: &str, returned: &str| {
                    format!(
                        "MATCH (c:City), (p:Person) OPTIONAL MATCH {first} {between}\
                         OPTIONAL MATCH {second} RETURN {returned}"
                    )
                };
                let columns = format!("p.name AS p{returned}");
                let expected = rows(
                    &db,
                    language,
                    &query(&format!("WITH c, p{bound} "), &columns),
                );
                for between in ["", "WITH * "] {
                    let query = query(between, &columns);
                    assert_eq!(
                        rows(&db, language, &query),
                        expected,
                        "{language} `{query}`"
                    );
                }
                let every = db
                    .execute_language(&query("", "*"), language, None)
                    .unwrap_or_else(|error| panic!("{language} `{first}` `{second}`: {error}"));
                let mut expected: Vec<&str> = vec!["c", "p"];
                expected.extend(named.iter().map(String::as_str));
                let mut given: Vec<&str> = every.columns.iter().map(String::as_str).collect();
                given.sort_unstable();
                assert_eq!(given, expected, "{language} `{first}` `{second}`");
            }
        }
    }
}

/// #867: with one node to find, an EXISTS around a condition on a value of the
/// row is that condition, for every kind of value and for a null.
/// Reported by weeksie in #867.
#[test]
fn an_exists_about_a_value_of_the_row_is_the_condition_itself() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P)").unwrap();
    let values = "[null, 0, 1, 1.0, -0.0, 0.0, 1.5, '', '1', true, false, [], [1], [1.0], [null], \
                  {a: 1}, {a: null}, date('1970-01-02'), localdatetime('1970-01-01T00:00:01'), \
                  datetime('2024-01-01T12:00:00+02:00'), datetime('2024-01-01T10:00:00Z'), \
                  time('12:00:00+02:00'), time('10:00:00Z'), localtime('12:00:00'), \
                  [time('12:00:00+02:00')], [time('10:00:00Z')], duration('P1D'), duration('PT24H')]";
    for language in LANGUAGES {
        for condition in [
            "x IS NULL",
            "x IS NOT NULL",
            "toString(x) CONTAINS '1'",
            "toString(x) CONTAINS '+02:00'",
            "coalesce(x, 7) = 7",
            "x = 1",
            "x IN [1, null]",
        ] {
            let query = |test: &str| {
                format!("UNWIND range(0, 27) AS i WITH i, {values}[i] AS x WHERE {test} RETURN i")
            };
            let body = format!("{{ MATCH (:P) WHERE {condition} }}");
            for (with, without) in [
                (format!("EXISTS {body}"), format!("({condition})")),
                (
                    format!("NOT EXISTS {body}"),
                    format!("NOT coalesce({condition}, false)"),
                ),
                (
                    format!("i = 3 OR EXISTS {body}"),
                    format!("i = 3 OR ({condition})"),
                ),
                (format!("COUNT {body} > 0"), format!("({condition})")),
            ] {
                assert_eq!(
                    rows(&db, language, &query(&with)),
                    rows(&db, language, &query(&without)),
                    "{language} `{with}`"
                );
            }
        }
    }
}

/// A null is no node: a pattern that names one alone finds nothing, as one
/// with a label or an edge does.
#[test]
fn a_pattern_of_a_node_that_is_null_finds_nothing() {
    let db = people();
    let start = "MATCH (a:Person) OPTIONAL MATCH (a)-[:LIVES_IN]->(b)";
    let known = [[Value::from("Alix")], [Value::from("Gus")]];
    let all = ["Alix", "Gus", "Mia", "Vincent"].map(|name| [Value::from(name)]);
    let others = [[Value::from("Mia")], [Value::from("Vincent")]];
    for language in LANGUAGES {
        for (rest, expected) in [
            ("MATCH (b)", &known[..]),
            ("MATCH (b:City)", &known[..]),
            ("MATCH x = (b)", &known[..]),
            ("MATCH (b)<-[:LIVES_IN]-(:Person {name: 'Gus'})", &known[..]),
            ("MATCH (a), (b)", &known[..]),
            ("MATCH (b), (x:City)", &known[..]),
            ("OPTIONAL MATCH (b)", &all[..]),
            ("WITH a, b WHERE EXISTS { MATCH (b), (a) }", &known[..]),
            (
                "WITH a, b WHERE NOT EXISTS { MATCH (x:City), (b) }",
                &others[..],
            ),
            (
                "WITH a, b WHERE COUNT { MATCH (b), (x:Person) } = 0",
                &others[..],
            ),
            ("WITH a, b WHERE EXISTS { MATCH (b) }", &known[..]),
            ("WITH a, b WHERE NOT EXISTS { MATCH (b) }", &others[..]),
            (
                "WITH a, b WHERE a.age > 99 OR EXISTS { MATCH (b) }",
                &known[..],
            ),
            ("WITH a, b WHERE COUNT { MATCH (b) } = 0", &others[..]),
            (
                "WITH a, b WHERE COUNT { MATCH (b) WHERE b:City } = 0",
                &others[..],
            ),
            (
                "WITH a, b WHERE COUNT { MATCH (b) WHERE NOT b:Person } = 0",
                &others[..],
            ),
            (
                "WITH a, b WHERE NOT EXISTS { MATCH (b) WHERE b:City }",
                &others[..],
            ),
            (
                "WITH a, b WHERE EXISTS { MATCH (b) WHERE NOT b:Person }",
                &known[..],
            ),
            (
                "WITH a, b WHERE EXISTS { MATCH (b)<-[:LIVES_IN]-() }",
                &known[..],
            ),
            // A path of no edge starts at a node too
            (
                "WITH a, b WHERE EXISTS { MATCH (b)-[:LIVES_IN*0..1]->(x) }",
                &known[..],
            ),
            (
                "WITH a, b WHERE NOT EXISTS { MATCH (b)-[:LIVES_IN*0..1]->(x) }",
                &others[..],
            ),
        ] {
            let query = format!("{start} {rest} RETURN a.name");
            assert_eq!(
                rows(&db, language, &query),
                expected,
                "{language} `{query}`"
            );
        }
        // Without an edge in the statement
        assert_eq!(
            rows(
                &db,
                language,
                "OPTIONAL MATCH (b:Nobody) MATCH (b) RETURN b"
            ),
            Vec::<Vec<Value>>::new()
        );
        let written = people();
        let statement = format!("{start} MATCH (b) SET a.seen = true");
        written
            .execute_language(&statement, language, None)
            .unwrap();
        assert_eq!(
            rows(
                &written,
                language,
                "MATCH (a:Person) WHERE a.seen RETURN a.name"
            ),
            known,
            "{language} `{statement}`"
        );
    }
}

/// A COUNT of an edge of the row is the number of rows a second MATCH of its
/// pattern gives: an undirected loop is one match, any other edge two.
#[test]
fn a_count_of_an_edge_of_the_row_counts_the_matches_of_its_pattern() {
    let graph = || {
        let db = GrafeoDB::new_in_memory();
        db.execute("INSERT (a:P {k: 0})-[:K {k: 0}]->(a), (a)-[:K {k: 1}]->(:P:Q {k: 1})")
            .unwrap();
        db
    };
    let db = graph();
    for language in LANGUAGES {
        for outer in ["()-[e]->()", "(a)-[e]->()", "()-[e]->(a)", "(a)-[e]->(b)"] {
            for ends in [
                "()-[e]-()",
                "()-[e]-(c)",
                "(c)-[e]-()",
                "(c)-[e]-(d)",
                "()-[e]-(c:P)",
                "()-[e]-(:Q)",
                "()-[e:K]-(c)",
                "()-[e]->(c)",
                "(c)<-[e]-()",
                "(a)-[e]-()",
                "(a)-[e]-(c)",
                "(c)-[e]-(a)",
                "(a)-[e]->(c)",
                "(a)-[e]-(b)",
                "(b)-[e]-(a)",
            ] {
                let matched = rows(
                    &db,
                    language,
                    &format!("MATCH {outer} MATCH {ends} RETURN e.k, count(*)"),
                );
                let query = format!("MATCH {outer} RETURN e.k, COUNT {{ MATCH {ends} }} AS n");
                let counted: Vec<Vec<Value>> = rows(&db, language, &query)
                    .into_iter()
                    .filter(|row| row[1] != Value::Int64(0))
                    .collect();
                assert_eq!(counted, matched, "{language} `{query}`");
            }
        }
        let written = graph();
        let statement = "MATCH ()-[e]->() WHERE COUNT { MATCH ()-[e]-(c) } = 2 DELETE e";
        written.execute_language(statement, language, None).unwrap();
        assert_eq!(
            rows(&written, language, "MATCH ()-[e]->() RETURN e.k"),
            [[Value::Int64(0)]],
            "{language} `{statement}`"
        );
    }
}
