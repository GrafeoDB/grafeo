//! The columns of an aggregation keep apart what the statement keeps apart: an
//! aggregate whose alias is the name of a variable the clause groups by or reads
//! (`RETURN x AS y, count(*) AS x`), and a quoted name that reads like an
//! expression (`` count(*) AS `a.name` ``, #877). Each has the values it has with
//! another alias.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main aggregate_names::
//! ```

#![cfg(all(feature = "gql", feature = "cypher", feature = "sql-pgq"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Three nodes `P` (`k` 1 to 3, `v` 10 to 30, `g` a, a, b) in a chain of two
/// edges `E` (`w` 2 and 5).
fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {k: 1, v: 10, g: 'a'})-[:E {w: 2}]->(:P {k: 2, v: 20, g: 'a'})\
         -[:E {w: 5}]->(:P {k: 3, v: 30, g: 'b'})",
    )
    .unwrap();
    db
}

fn text(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(value) => value.to_string(),
        Value::Int64(value) => value.to_string(),
        Value::Float64(value) => value.to_string(),
        Value::String(value) => value.to_string(),
        Value::List(items) => {
            let mut items: Vec<String> = items.iter().map(text).collect();
            items.sort();
            format!("[{}]", items.join(","))
        }
        Value::Map(entries) => entries
            .get("k")
            .map_or_else(|| format!("{entries:?}"), |k| format!("(k {})", text(k))),
        other => format!("{other:?}"),
    }
}

/// The rows of `query`, each as the text of its values, in their order.
fn rows(db: &GrafeoDB, language: &str, query: &str) -> Vec<String> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|e| panic!("{language} `{query}`: {e}"))
        .rows()
        .iter()
        .map(|row| row.iter().map(text).collect::<Vec<_>>().join(" "))
        .collect()
}

/// Asserts the rows of each query, in any order, in each language.
fn assert_rows(languages: &[&str], cases: &[(&str, &[&str])]) {
    for (query, expected) in cases {
        for language in languages {
            let mut found = rows(&graph(), language, query);
            found.sort();
            let mut expected = expected.to_vec();
            expected.sort_unstable();
            assert_eq!(found, expected, "{language} `{query}`");
        }
    }
}

#[test]
fn an_aggregate_may_have_the_name_of_a_grouped_variable() {
    assert_rows(
        &LANGUAGES,
        &[
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x",
                &["5 2", "7 1"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN count(*) AS x, x AS y",
                &["2 5", "1 7"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, sum(x) AS x",
                &["5 10", "7 7"],
            ),
            (
                "UNWIND [5,5,7] AS x WITH x AS y, sum(x) AS x RETURN y, x",
                &["5 10", "7 7"],
            ),
            (
                "UNWIND [5,5,7] AS x WITH sum(x) AS x, x AS y RETURN y, x",
                &["5 10", "7 7"],
            ),
            (
                "UNWIND [5,5,7] AS x WITH x AS y, collect(x) AS x RETURN y, x",
                &["5 [5,5]", "7 [7]"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN DISTINCT x AS y, count(*) AS x",
                &["5 2", "7 1"],
            ),
            (
                "UNWIND [5,5,7] AS x WITH DISTINCT x AS y, count(*) AS x RETURN y, x",
                &["5 2", "7 1"],
            ),
            // Two keys and two aggregates that swap names
            (
                "UNWIND [1,1,2] AS x WITH x, x * 10 AS y RETURN x AS a, y AS b, sum(x) AS y, sum(y) AS x",
                &["1 10 2 20", "2 20 2 20"],
            ),
            // A node, and what a later clause reads of it
            (
                "MATCH (n:P) RETURN n AS a, count(*) AS n",
                &["(k 1) 1", "(k 2) 1", "(k 3) 1"],
            ),
            (
                "MATCH (n:P) WITH n AS a, count(*) AS n RETURN a.k, n",
                &["1 1", "2 1", "3 1"],
            ),
            (
                "MATCH (n:P)-[:E]->(m:P) WITH m AS a, collect(n) AS m UNWIND m AS q RETURN a.k, q.k",
                &["2 1", "3 2"],
            ),
            // An edge, and an aggregate over its property
            (
                "MATCH (:P)-[e:E]->(b:P) WITH e AS q, sum(e.w) AS e RETURN q.w, e",
                &["2 2", "5 5"],
            ),
            // An edge list, whose aggregate has an operator of its own
            (
                "MATCH (a:P {k: 1})-[e:E*1..2]->(b:P) WITH size(e) AS s, count(e) AS e RETURN s, e",
                &["1 1", "2 1"],
            ),
            // The key is not the variable alone
            (
                "UNWIND [5,5,7] AS x RETURN x + 1 AS y, count(*) AS x",
                &["6 2", "8 1"],
            ),
            (
                "MATCH (n:P) RETURN n.g AS a, max(n.v) AS n",
                &["a 20", "b 30"],
            ),
            // The aggregate wrapped, and beside a wrapped one that reads the key
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) + 0 AS x",
                &["5 2", "7 1"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x, x + count(*) AS z",
                &["5 2 7", "7 1 8"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x, x + sum(x) AS _agg_0",
                &["5 2 15", "7 1 14"],
            ),
        ],
    );
}

#[test]
fn an_edge_list_and_its_aggregate_keep_their_names_apart() {
    assert_rows(
        &["cypher"],
        &[(
            "MATCH (a:P {k: 1})-[e:E*1..2]->(b:P) WITH e AS q, count(*) AS e RETURN size(q), e",
            &["1 1", "2 1"],
        )],
    );
    assert_rows(
        &["gql"],
        &[(
            "MATCH (a:P {k: 1})-[e:E]->{1,2}(b:P) RETURN size(e) AS q, sum(e.w) AS e",
            &["1 2", "2 7"],
        )],
    );
}

#[test]
fn a_reused_name_sorts_and_filters_as_the_column() {
    let cases: &[(&str, &[&str])] = &[
        (
            "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x ORDER BY x",
            &["7 1", "5 2"],
        ),
        (
            "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x ORDER BY y DESC",
            &["7 1", "5 2"],
        ),
        (
            "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x ORDER BY count(*) DESC",
            &["5 2", "7 1"],
        ),
        (
            "UNWIND [5,5,7] AS x WITH x AS y, count(*) AS x ORDER BY y DESC RETURN y, x",
            &["7 1", "5 2"],
        ),
        (
            "UNWIND [5,5,7] AS x WITH x AS y, count(*) AS x ORDER BY count(*) DESC LIMIT 1 \
             RETURN y, x",
            &["5 2"],
        ),
        (
            "UNWIND [5,5,7] AS x WITH x AS y, count(*) AS x WHERE x > 1 RETURN y, x",
            &["5 2"],
        ),
        (
            "UNWIND [5,5,7] AS x WITH x AS y, count(*) AS x WHERE y > 5 RETURN y, x",
            &["7 1"],
        ),
        (
            "UNWIND [5,5,7] AS x WITH x AS y, count(*) AS x WHERE x > 1 AND y = 7 RETURN y, x",
            &[],
        ),
    ];
    for (query, expected) in cases {
        for language in LANGUAGES {
            assert_eq!(
                rows(&graph(), language, query),
                *expected,
                "{language} `{query}`"
            );
        }
    }
}

/// The variable has a new name, `q`, and its own is the count's.
#[test]
fn a_sort_key_reads_the_grouped_variable_by_its_new_name() {
    let sorted: [(&str, [&str; 3]); 4] = [
        (
            "RETURN p AS q, count(*) AS p ORDER BY q.k DESC",
            ["(k 3) 1", "(k 2) 1", "(k 1) 1"],
        ),
        (
            "RETURN DISTINCT p AS q, count(*) AS p ORDER BY q.k DESC",
            ["(k 3) 1", "(k 2) 1", "(k 1) 1"],
        ),
        (
            "WITH p AS q, count(*) AS p ORDER BY q.k DESC RETURN q.k AS k, p",
            ["3 1", "2 1", "1 1"],
        ),
        (
            "WITH DISTINCT p AS q, count(*) AS p ORDER BY q.k DESC RETURN q.k AS k, p",
            ["3 1", "2 1", "1 1"],
        ),
    ];
    for language in LANGUAGES {
        for (clause, expected) in sorted {
            let query = format!("MATCH (p:P) {clause}");
            assert_eq!(
                rows(&graph(), language, &query),
                expected,
                "{language} `{query}`"
            );
        }
        for clause in [
            "RETURN p AS q, count(*) AS p ORDER BY p.k",
            "RETURN DISTINCT p AS q, count(*) AS p ORDER BY p.k",
            "WITH p AS q, count(*) AS p ORDER BY p.k RETURN q",
            "WITH DISTINCT p AS q, count(*) AS p ORDER BY p.k RETURN q",
        ] {
            let query = format!("MATCH (p:P) {clause}");
            let error = graph()
                .execute_language(&query, language, None)
                .expect_err(&query)
                .to_string();
            assert!(
                error.contains("reads the column p, which hides the variable p"),
                "{language} `{query}`: {error}"
            );
        }
    }
}

#[test]
fn an_explicit_group_by_keeps_a_reused_name_apart() {
    assert_rows(
        &["gql"],
        &[
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x GROUP BY y",
                &["5 2", "7 1"],
            ),
            // The key is not returned
            (
                "MATCH (n:P) LET x = n.g RETURN upper(x) AS u, count(*) AS n GROUP BY x",
                &["A 2", "B 1"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x GROUP BY y HAVING x > 1",
                &["5 2"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x GROUP BY y HAVING count(*) = 1",
                &["7 1"],
            ),
            (
                "UNWIND [5,5,7] AS x RETURN x AS y, count(*) AS x GROUP BY y HAVING y = 7",
                &["7 1"],
            ),
        ],
    );
}

#[test]
fn an_import_keeps_its_value_beside_an_aggregate_of_its_name() {
    assert_rows(
        &LANGUAGES,
        &[(
            "UNWIND [5,6] AS x CALL (x) { MATCH (n:P) WITH count(n) AS x, x + count(n) AS y \
             RETURN y, x AS z } RETURN x, y, z",
            &["5 8 3", "6 9 3"],
        )],
    );
}

/// The groups have the column `c`, and no row has a variable `c`.
#[test]
fn an_item_may_read_the_alias_of_an_aggregate_that_no_variable_has() {
    assert_rows(
        &LANGUAGES,
        &[(
            "MATCH (n:P) RETURN count(*) AS c, c + count(*) AS d",
            &["3 6"],
        )],
    );
    assert_rows(
        &["gql"],
        &[(
            "MATCH (n:P) RETURN n.g AS g, count(*) AS c, c + 1 AS d GROUP BY g",
            &["a 2 3", "b 1 2"],
        )],
    );
}

/// It gave the count's value for `x`; with another alias it was this error.
#[test]
fn a_variable_that_is_no_key_is_not_the_aggregate_of_its_name() {
    for language in LANGUAGES {
        for query in [
            "UNWIND [5,6] AS x RETURN count(*) AS x, x + count(*) AS z",
            "UNWIND [5,6] AS x RETURN x + count(*) AS z, count(*) AS x",
        ] {
            let error = graph()
                .execute_language(query, language, None)
                .expect_err(query)
                .to_string();
            assert!(
                error.contains("reads x beside an aggregate"),
                "{language} `{query}`: {error}"
            );
        }
    }
    let error = graph()
        .execute("UNWIND [5,6] AS x UNWIND [1] AS z RETURN x + 1 AS y, count(*) AS x GROUP BY z")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("reads x, which is not a grouping key"),
        "{error}"
    );
}

#[test]
fn a_write_after_a_reused_name_reaches_the_right_nodes() {
    for language in LANGUAGES {
        let db = graph();
        db.execute_language(
            "UNWIND [2,2,3] AS x WITH x AS y, count(*) AS x MATCH (n:P {k: y}) DETACH DELETE n",
            language,
            None,
        )
        .unwrap();
        assert_eq!(
            rows(&db, "gql", "MATCH (n:P) RETURN n.k"),
            ["1"],
            "{language}"
        );

        let db = graph();
        db.execute_language(
            "MATCH (n:P)-[:E]->(m:P) WITH m AS a, count(n) + 1 AS b, count(n) AS m SET a.c = b + m",
            language,
            None,
        )
        .unwrap();
        assert_eq!(
            rows(&db, "gql", "MATCH (n:P) RETURN n.k, n.c ORDER BY n.k"),
            ["1 null", "2 3", "3 3"],
            "{language}"
        );
    }
}

/// The alias is a name, not the expression it reads like. Reported by weeksie
/// in #877.
#[test]
fn a_quoted_alias_is_not_the_expression_it_reads_like() {
    assert_rows(
        &LANGUAGES,
        &[
            (
                "MATCH (a:P) RETURN a.k AS x, count(*) AS `a.k`",
                &["1 1", "2 1", "3 1"],
            ),
            (
                "MATCH (a:P) RETURN count(*) AS `a.g`, a.g AS x",
                &["2 a", "1 b"],
            ),
            (
                "MATCH (a:P) RETURN a.g AS x, sum(a.v) AS `a.g`",
                &["a 30", "b 30"],
            ),
            (
                "MATCH (a:P) WITH a.g AS x, count(*) AS `a.g` RETURN x, `a.g`",
                &["a 2", "b 1"],
            ),
            (
                "MATCH (a:P) RETURN upper(a.g) AS x, count(*) AS `upper(a.g)`",
                &["A 2", "B 1"],
            ),
            // An aggregate that reads like another one
            (
                "MATCH (a:P) RETURN sum(a.v) AS s, count(*) AS `sum(a.v)`",
                &["60 3"],
            ),
            // The variable and the property as two keys
            (
                "MATCH (a:P) WITH a, a.k * 10 AS `a.k` RETURN `a.k` AS v, a.k AS p, count(*) AS c",
                &["10 1 1", "20 2 1", "30 3 1"],
            ),
            (
                "MATCH (a:P) WITH a, a.k * 10 AS `a.k` RETURN a.k AS p, `a.k` AS v, count(*) AS c",
                &["1 10 1", "2 20 1", "3 30 1"],
            ),
            (
                "MATCH (a:P) WITH a, 5 AS `a.k` RETURN a.k + 1 AS p, `a.k` + 1 AS v, count(*) AS c",
                &["2 6 1", "3 6 1", "4 6 1"],
            ),
            // Two aggregates of it, one of the variable and one of the property
            (
                "MATCH (a:P) WITH a, 5 AS `a.v` RETURN sum(`a.v`) + 0 AS v, sum(a.v) + 0 AS p",
                &["15 60"],
            ),
            // A key and an aggregate that read alike, with no alias
            (
                "UNWIND [5,5,7] AS x WITH x, 9 AS `count(*)` RETURN `count(*)` AS y, count(*)",
                &["9 3"],
            ),
            // A name that reads like a literal
            (
                "UNWIND [0] AS z WITH 5 AS `1` RETURN `1` AS v, 1 AS w, count(*) AS c",
                &["5 1 1"],
            ),
            (
                "UNWIND [0] AS z WITH 5 AS `1` RETURN 1 AS w, `1` AS v, count(*) AS c",
                &["1 5 1"],
            ),
            (
                "UNWIND [0] AS z WITH 5 AS `true` RETURN true AS w, `true` AS v, count(*) AS c",
                &["true 5 1"],
            ),
            (
                "UNWIND [0] AS z WITH 5 AS `false` RETURN `false` AS v, false AS w, count(*) AS c",
                &["5 false 1"],
            ),
            (
                "UNWIND [0] AS z WITH 5 AS `NULL` RETURN `NULL` AS v, null AS w, count(*) AS c",
                &["5 null 1"],
            ),
            // The mark of all rows
            (
                "MATCH (a:P) WITH a, null AS `*` RETURN count(`*`) AS c, count(*) AS d",
                &["0 3"],
            ),
            (
                "MATCH (a:P) WITH a, a.g AS `*` RETURN count(DISTINCT `*`) AS c",
                &["2"],
            ),
        ],
    );
}

#[test]
fn a_quoted_alias_sorts_and_groups_apart_from_the_expression() {
    let cases: &[(&str, &[&str])] = &[
        (
            "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` ORDER BY `a.g`",
            &["b 1", "a 2"],
        ),
        (
            "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` ORDER BY a.g",
            &["a 2", "b 1"],
        ),
        (
            "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` ORDER BY a.g DESC",
            &["b 1", "a 2"],
        ),
        (
            "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` ORDER BY upper(a.g) DESC",
            &["b 1", "a 2"],
        ),
        (
            "MATCH (a:P) RETURN DISTINCT a.k AS x, -a.k AS `a.k` ORDER BY a.k",
            &["1 -1", "2 -2", "3 -3"],
        ),
        (
            "MATCH (a:P) RETURN DISTINCT a.k AS x, -a.k AS `a.k` ORDER BY `a.k`",
            &["3 -3", "2 -2", "1 -1"],
        ),
    ];
    for (query, expected) in cases {
        for language in LANGUAGES {
            assert_eq!(
                rows(&graph(), language, query),
                *expected,
                "{language} `{query}`"
            );
        }
    }
    assert_rows(
        &["gql"],
        &[
            (
                "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` GROUP BY a.g",
                &["a 2", "b 1"],
            ),
            (
                "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` GROUP BY a.g HAVING a.g = 'a'",
                &["a 2"],
            ),
            (
                "MATCH (a:P) RETURN a.g AS x, count(*) AS `a.g` GROUP BY a.g HAVING `a.g` = 1",
                &["b 1"],
            ),
            (
                "MATCH (a:P) LET `a.g` = a.k % 2 RETURN a.g AS x, `a.g` AS y, count(*) AS c \
                 GROUP BY a.g, `a.g`",
                &["a 1 1", "a 0 1", "b 1 1"],
            ),
            (
                "MATCH (a:P) RETURN a.g AS x, count(*) AS \"a.g\"",
                &["a 2", "b 1"],
            ),
        ],
    );
}

/// The quotes of a statement are read from its text, where a quote may stand in
/// a name or in a string.
#[test]
fn a_quote_in_a_name_or_a_string_changes_no_value() {
    assert_rows(
        &LANGUAGES,
        &[
            (
                "MATCH (`a``b`:P) RETURN `a``b`.g AS x, count(*) AS `a``b.g`",
                &["a 2", "b 1"],
            ),
            (
                "MATCH (a:P) RETURN '`a.g`' AS s, a.g AS x, count(*) AS c",
                &["`a.g` a 2", "`a.g` b 1"],
            ),
            (
                "MATCH (a:P) RETURN '`' AS s, a.g AS x, count(*) AS `a.g`",
                &["` a 2", "` b 1"],
            ),
        ],
    );
}

/// The variable is a key and the property, which reads like it, is none.
#[test]
fn a_property_is_not_the_key_with_its_text() {
    for language in LANGUAGES {
        let query = "MATCH (a:P) WITH a, 1 AS `a.k` RETURN `a.k` AS v, a.k + count(*) AS c";
        let error = graph()
            .execute_language(query, language, None)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("reads a beside an aggregate"),
            "{language}: {error}"
        );
    }
}

/// `(a + b)[0]` and `a + b[0]` have one text and are two keys: both columns had the value of one
/// of them, and a write after the clause stored it.
#[test]
fn an_access_to_a_sum_is_not_the_sum_with_an_access() {
    let given = "UNWIND [[1]] AS a UNWIND [[[2]]] AS b";
    let both = "(a + b)[0] AS x, a + b[0] AS y";
    for language in LANGUAGES {
        for (clause, expected) in [
            (format!("RETURN {both}, count(*) AS c"), "1 [1,2] 1"),
            (
                "RETURN a + b[0] AS y, (a + b)[0] AS x, count(*) AS c".into(),
                "[1,2] 1 1",
            ),
            (
                format!("RETURN {both}, count(*) AS c ORDER BY (a + b)[0], a + b[0]"),
                "1 [1,2] 1",
            ),
            (
                "RETURN [(a + b)[0]] AS x, [a + b[0]] AS y, count(*) AS c".into(),
                "[1] [[1,2]] 1",
            ),
            (
                "RETURN (a + b)[0..1] AS x, a + b[0..1] AS y, count(*) AS c".into(),
                "[1] [1,[2]] 1",
            ),
            (
                "RETURN size(collect((a + b)[0..1])[0]) AS x, size(collect(a + b[0..1])[0]) AS y"
                    .into(),
                "1 2",
            ),
            (
                format!("WITH {both}, count(*) AS c RETURN x, y, c"),
                "1 [1,2] 1",
            ),
        ] {
            let query = format!("{given} {clause}");
            assert_eq!(
                rows(&graph(), language, &query),
                [expected],
                "{language} `{query}`"
            );
        }
        let db = graph();
        let write = format!("{given} WITH {both}, count(*) AS c CREATE (:K {{x: x, y: y}})");
        db.execute_language(&write, language, None).unwrap();
        assert_eq!(
            rows(&db, "gql", "MATCH (n:K) RETURN n.x, n.y"),
            ["1 [1,2]"],
            "{language}"
        );
    }
}

/// The headings of items without an alias, as they are for plain names.
#[test]
fn an_item_without_an_alias_keeps_its_heading() {
    for language in LANGUAGES {
        for (query, headings) in [
            ("MATCH (a:P) RETURN a.g, count(*) AS `a.k`", ["a.g", "a.k"]),
            (
                "MATCH (a:P) RETURN a.k + 1, count(*) AS `a.k`",
                ["a.k + 1", "a.k"],
            ),
            (
                "MATCH (a:P) WITH a, 9 AS `count(*)` RETURN `count(*)` AS y, count(*)",
                ["y", "count(*)"],
            ),
            (
                "UNWIND [[1]] AS a UNWIND [[2]] AS b RETURN (a + b)[0], count(*)",
                ["a + b[0]", "count(*)"],
            ),
        ] {
            let result = graph().execute_language(query, language, None).unwrap();
            assert_eq!(result.columns, headings, "{language} `{query}`");
        }
    }
    // Cypher writes the star of a count inside an item, as in the statement
    let query = "MATCH (a:P) RETURN count(*) + 1, -count(*), [count(*)], count(*) > 1, \
                 coalesce(count(*), 0), [count(*), count(*) + 1]";
    let result = graph().execute_language(query, "cypher", None).unwrap();
    assert_eq!(
        result.columns,
        [
            "count(*) + 1",
            "-count(*)",
            "[count(*)]",
            "count(*) > 1",
            "coalesce(count(*), 0)",
            "[count(*), count(*) + 1]",
        ]
    );
}

#[test]
fn a_sql_aggregate_may_have_the_name_of_a_grouped_column() {
    let table = "FROM GRAPH_TABLE (MATCH (a:P) COLUMNS (a.k AS k, a.v AS v, a.g AS g))";
    for (select, rest, expected) in [
        ("g AS y, COUNT(*) AS g", "GROUP BY g", vec!["a 2", "b 1"]),
        ("COUNT(*) AS g, g AS y", "GROUP BY g", vec!["1 b", "2 a"]),
        ("g AS y, SUM(v) AS g", "GROUP BY g", vec!["a 30", "b 30"]),
        (
            "g AS y, COUNT(*) AS g, COUNT(*) + 1 AS n",
            "GROUP BY g",
            vec!["a 2 3", "b 1 2"],
        ),
        // HAVING reads the table's column, not the alias
        (
            "g AS y, COUNT(*) AS g",
            "GROUP BY g HAVING g = 'a'",
            vec!["a 2"],
        ),
        (
            "g AS y, COUNT(*) AS g",
            "GROUP BY g HAVING COUNT(*) = 1",
            vec!["b 1"],
        ),
    ] {
        let query = format!("SELECT {select} {table} {rest}");
        let mut found = rows(&graph(), "sql", &query);
        found.sort();
        assert_eq!(found, expected, "`{query}`");
    }
}

/// `*` is the argument of `count` alone, in any case and without `DISTINCT`.
#[test]
fn only_count_takes_a_star() {
    let table = "FROM GRAPH_TABLE (MATCH (a:P) COLUMNS (a.k AS k))";
    for (language, start, end) in [
        ("gql", "MATCH (a:P) RETURN ", ""),
        ("cypher", "MATCH (a:P) RETURN ", ""),
        ("sql", "SELECT ", table),
    ] {
        for call in ["count(*)", "COUNT(*)", "cOuNt( * )"] {
            let query = format!("{start}{call} AS c {end}");
            assert_eq!(
                rows(&graph(), language, &query),
                ["3"],
                "{language} `{query}`"
            );
        }
        for call in [
            "date(*)",
            "rand(*)",
            "toLower(*)",
            "UPPER(*)",
            "coalesce(*)",
            "SUM(*)",
            "collect(*)",
            "COUNT(DISTINCT *)",
        ] {
            let query = format!("{start}{call} AS c {end}");
            let error = graph()
                .execute_language(&query, language, None)
                .expect_err(&query)
                .to_string();
            assert!(
                error.contains("GRAFEO-Q001"),
                "{language} `{query}`: {error}"
            );
        }
    }
}

/// A clause whose names do not clash has the plan it had.
#[test]
fn a_clause_without_a_clash_keeps_its_plan() {
    for language in LANGUAGES {
        let query = "EXPLAIN MATCH (a:P) RETURN a.g AS x, count(*) AS c, sum(a.v) AS s";
        let plan = rows(&graph(), language, query).join("\n");
        assert!(!plan.contains("_agg_"), "{language}: {plan}");
        assert!(!plan.contains("_key_"), "{language}: {plan}");
        let query = "EXPLAIN MATCH (a:P) RETURN a.g AS x, count(*) AS a";
        let plan = rows(&graph(), language, query).join("\n");
        assert!(plan.contains("Aggregate"), "{language}: {plan}");
    }
}
