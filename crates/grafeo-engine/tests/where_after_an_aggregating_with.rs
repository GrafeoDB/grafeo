//! The WHERE of an aggregating WITH reads the columns the WITH returns, by
//! their names, in GQL as in Cypher: `WITH a.k AS k, count(*) AS c WHERE k < c`
//! gave no rows in GQL, since a condition with the aggregate ran before the
//! other columns had their names, and one over two swapped names read the old
//! ones. A GQL condition that reads a renamed variable by its old name beside
//! an aggregate gave the right rows and still does.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main where_after_an_aggregating_with::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// The groups of `:P` by `k`, and how many nodes each has.
const GROUPS: [(i64, i64); 4] = [(1, 3), (2, 2), (3, 1), (5, 6)];

/// The nodes of [`GROUPS`], and a `:Q` with `n` 2, 3 and 6.
fn grouped() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for (k, count) in GROUPS {
        for _ in 0..count {
            db.execute(&format!("INSERT (:P {{k: {k}}})")).unwrap();
        }
    }
    db.execute("INSERT (:Q {n: 2}), (:Q {n: 3}), (:Q {n: 6})")
        .unwrap();
    db
}

fn run(db: &GrafeoDB, language: &str, query: &str) -> Result<Vec<Vec<Value>>, String> {
    let result = match language {
        "gql" => db.execute(query),
        _ => db.execute_cypher(query),
    };
    result
        .map(|result| result.rows().to_vec())
        .map_err(|error| error.to_string())
}

#[track_caller]
fn gives(db: &GrafeoDB, language: &str, query: &str, expected: &[(i64, i64)]) {
    let expected: Vec<Vec<Value>> = expected
        .iter()
        .map(|(k, c)| vec![Value::Int64(*k), Value::Int64(*c)])
        .collect();
    assert_eq!(
        run(db, language, query),
        Ok(expected),
        "{language}: `{query}`"
    );
}

type Holds = fn(i64, i64) -> bool;

/// Conditions over the grouping column `k` and the count `c`, and the same in Rust.
const CONDITIONS: [(&str, Holds); 26] = [
    ("k < c", |k, c| k < c),
    ("c > k", |k, c| c > k),
    ("c > k + 0", |k, c| c > k),
    ("c - k > 0", |k, c| c - k > 0),
    ("k = c", |k, c| k == c),
    ("k <> c", |k, c| k != c),
    ("c > 1", |_, c| c > 1),
    ("k > 1", |k, _| k > 1),
    ("k > 1 AND c > 1", |k, c| k > 1 && c > 1),
    ("k > 2 OR c > 2", |k, c| k > 2 || c > 2),
    ("k < c AND k > 1", |k, c| k < c && k > 1),
    ("k < c OR k = 3", |k, c| k < c || k == 3),
    ("NOT k < c", |k, c| k >= c),
    ("k > 1 XOR c > 1", |k, c| (k > 1) != (c > 1)),
    ("CASE WHEN k < c THEN true ELSE false END", |k, c| k < c),
    ("CASE WHEN k = 3 THEN true ELSE c > 5 END", |k, c| {
        k == 3 || c > 5
    }),
    ("abs(k - c) = 2", |k, c| (k - c).abs() == 2),
    ("coalesce(k, 0) < c", |k, c| k < c),
    ("k IN [c, 3]", |k, c| k == c || k == 3),
    ("c IN [k, k + 2]", |k, c| c == k || c == k + 2),
    ("[k, c] = [1, 3]", |k, c| (k, c) == (1, 3)),
    ("k + c = 4", |k, c| k + c == 4),
    ("(k < c) = true", |k, c| k < c),
    ("k < c AND c > 2 AND k < 5", |k, c| k < c && c > 2 && k < 5),
    ("EXISTS { MATCH (q:Q) WHERE q.n = c AND k < c }", |k, c| {
        k < c && [2, 3, 6].contains(&c)
    }),
    (
        "COUNT { MATCH (q:Q) WHERE q.n > k AND q.n <= c } > 0",
        |k, c| [2, 3, 6].iter().any(|n| k < *n && *n <= c),
    ),
];

/// Every condition keeps the groups it holds for, wherever the groups come from.
#[test]
fn a_condition_reads_a_column_beside_an_aggregate() {
    let db = grouped();
    let both = [
        "MATCH (a:P) WITH a.k AS k, count(*) AS c WHERE {} RETURN k, c ORDER BY k",
        "MATCH (a:P) WITH a.k AS k, count(a) AS c WHERE {} RETURN k, c ORDER BY k",
        "MATCH (a:P) WITH a.k AS k WITH k, count(*) AS c WHERE {} RETURN k, c ORDER BY k",
        "MATCH (a:P) WITH a.k AS x WITH x AS k, count(*) AS c WHERE {} RETURN k, c ORDER BY k",
        "MATCH (a:P) WITH DISTINCT a.k AS k, count(*) AS c WHERE {} RETURN k, c ORDER BY k",
        "MATCH (a:P) WITH a.k AS k, count(*) AS c WITH k, c WHERE {} RETURN k, c ORDER BY k",
        "MATCH (a:P) WITH a.k AS k, count(*) AS c ORDER BY k LIMIT 9 WHERE {} \
         RETURN k, c ORDER BY k",
        "CALL { MATCH (a:P) WITH a.k AS k, count(*) AS c WHERE {} RETURN k, c } \
         RETURN k, c ORDER BY k",
        "UNWIND [0] AS z CALL (z) { MATCH (a:P) WITH a.k + z AS k, count(*) AS c WHERE {} \
         RETURN k, c } RETURN k, c ORDER BY k",
    ];
    let gql = [
        "MATCH (a:P) WITH a.k AS k, count(*) AS c FILTER {} RETURN k, c ORDER BY k",
        "MATCH (a:P) RETURN a.k AS k, count(*) AS c NEXT FILTER {} RETURN k, c ORDER BY k",
        "MATCH (a:P) RETURN a.k AS k, count(*) AS c GROUP BY a.k NEXT FILTER {} \
         RETURN k, c ORDER BY k",
    ];
    for (condition, holds) in CONDITIONS {
        let expected: Vec<(i64, i64)> = GROUPS.into_iter().filter(|(k, c)| holds(*k, *c)).collect();
        for language in LANGUAGES {
            let more: &[&str] = if language == "gql" { &gql } else { &[] };
            for place in both.iter().chain(more) {
                let query = place.replacen("{}", condition, 1);
                gives(&db, language, &query, &expected);
            }
        }
    }
}

/// A sort after such a WITH reads the same names.
#[test]
fn a_sort_key_reads_a_column_beside_an_aggregate() {
    let db = grouped();
    for (key, expected) in [
        ("k - c, k", [(1, 3), (5, 6), (2, 2), (3, 1)]),
        ("c - k DESC, k", [(1, 3), (5, 6), (2, 2), (3, 1)]),
        ("k * c, k", [(1, 3), (3, 1), (2, 2), (5, 6)]),
        (
            "CASE WHEN k < c THEN 1 ELSE 0 END, k",
            [(2, 2), (3, 1), (1, 3), (5, 6)],
        ),
    ] {
        for language in LANGUAGES {
            let groups = "MATCH (a:P) WITH a.k AS k, count(*) AS c";
            let all = format!("{groups} ORDER BY {key} RETURN k, c");
            gives(&db, language, &all, &expected);
            let first = format!("{groups} ORDER BY {key} LIMIT 2 RETURN k, c");
            gives(&db, language, &first, &expected[..2]);
        }
    }
}

/// Alix (1) and Mia (3) know each other, and Gus (2) knows nobody.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:Person {name: 'Alix', k: 1}), (m:Person {name: 'Mia', k: 3}), \
         (:Person {name: 'Gus', k: 2}), (a)-[:KNOWS]->(m), (m)-[:KNOWS]->(a)",
    )
    .unwrap();
    db
}

/// After `WITH a AS b, b AS a` the condition reads the new `a`, so a write
/// takes the nodes it holds for.
#[test]
fn a_condition_reads_swapped_names_as_the_with_gives_them() {
    let left = "MATCH (p:Person) RETURN p.name AS name ORDER BY name";
    for language in LANGUAGES {
        for (with, node) in [
            ("WITH a AS b, b AS a, count(*) AS c WHERE a.k > c", "a"),
            ("WITH b AS a, count(*) AS c WHERE a.k > c", "a"),
            ("WITH b AS p, count(*) AS c WHERE p.k > c", "p"),
            ("WITH a AS a, a.k AS k, count(*) AS c WHERE k > c", "a"),
        ] {
            let db = people();
            let query = format!("MATCH (a)-[:KNOWS]->(b) {with} DETACH DELETE {node}");
            run(&db, language, &query).unwrap();
            assert_eq!(
                run(&db, "gql", left),
                Ok(vec![vec![Value::from("Alix")], vec![Value::from("Gus")]]),
                "{language}: `{query}`"
            );

            let db = people();
            let query = format!("MATCH (a)-[:KNOWS]->(b) {with} SET {node}.k = 9");
            run(&db, language, &query).unwrap();
            assert_eq!(
                run(
                    &db,
                    "gql",
                    "MATCH (p:Person) RETURN p.name, p.k ORDER BY p.k"
                ),
                Ok(vec![
                    vec![Value::from("Alix"), Value::Int64(1)],
                    vec![Value::from("Gus"), Value::Int64(2)],
                    vec![Value::from("Mia"), Value::Int64(9)],
                ]),
                "{language}: `{query}`"
            );
        }
    }
}

/// A group whose column is null: a comparison with it holds for no group.
#[test]
fn a_condition_over_a_null_column_is_neither_true_nor_false() {
    let db = grouped();
    db.execute("INSERT (:P), (:P)").unwrap();
    let group =
        |(k, c): (Option<i64>, i64)| vec![k.map_or(Value::Null, Value::Int64), Value::Int64(c)];
    let less = [(Some(1), 3), (Some(5), 6)];
    let less_or_null = [(Some(1), 3), (Some(5), 6), (None, 2)];
    let both: [(&str, &str, &[(Option<i64>, i64)]); 5] = [
        ("a.k AS k", "k < c", &less),
        ("a.k AS k", "k IS NULL OR k < c", &less_or_null),
        ("a.k AS k", "coalesce(k, 0) < c", &less_or_null),
        ("a.k AS k", "NOT k < c", &[(Some(2), 2), (Some(3), 1)]),
        ("a.k AS k", "k IS NULL AND c = 2", &[(None, 2)]),
    ];
    let gql: [(&str, &str, &[(Option<i64>, i64)]); 2] = [
        ("x AS k", "x < c", &less),
        ("x AS k", "x IS NULL OR x < c", &less_or_null),
    ];
    for language in LANGUAGES {
        let more = if language == "gql" { &gql[..] } else { &[] };
        for (column, condition, expected) in both.iter().chain(more) {
            let query = format!(
                "MATCH (a:P) WITH a, a.k AS x WITH {column}, count(*) AS c WHERE {condition} \
                 RETURN k, c ORDER BY coalesce(k, 9)"
            );
            let expected: Vec<Vec<Value>> = expected.iter().copied().map(group).collect();
            assert_eq!(
                run(&db, language, &query),
                Ok(expected),
                "{language}: `{query}`"
            );
        }
    }
}

/// In GQL, a renamed variable may still be read by its old name in one
/// condition with an aggregate, as in 0.6.4. Cypher refuses it.
#[test]
fn an_old_name_beside_an_aggregate_still_reads_the_variable() {
    let db = grouped();
    for (with, expected) in [
        ("x AS k, count(*) AS c WHERE x < c", &[(1, 3), (5, 6)][..]),
        ("x AS k, count(*) AS c WHERE x < c AND k > 1", &[(5, 6)]),
        (
            "x AS k, count(*) AS c WHERE x = 3 OR c > 5",
            &[(3, 1), (5, 6)],
        ),
        (
            "x AS k, count(*) AS c, sum(x) + 0 AS s WHERE x < c",
            &[(1, 3), (5, 6)],
        ),
        (
            "x AS k, y, count(*) AS c WHERE x < c + y",
            &[(1, 3), (5, 6)],
        ),
        (
            "x AS k, count(*) AS c WHERE any(i IN [0] WHERE x < c + i)",
            &[(1, 3), (5, 6)],
        ),
        (
            "x AS k, count(*) AS c WHERE size([i IN [1, 2] WHERE i * x < c]) = 1",
            &[(5, 6)],
        ),
        (
            "x AS k, count(*) AS c, collect_list(x) AS l WHERE x IN l AND c > 2",
            &[(1, 3), (5, 6)],
        ),
    ] {
        let query = format!("MATCH (a:P) LET x = a.k, y = 0 WITH {with} RETURN k, c ORDER BY k");
        gives(&db, "gql", &query, expected);
    }
    let query = "MATCH (a:P) LET x = a.k WITH DISTINCT x AS k, count(*) AS c WHERE x < c \
                 RETURN k, c ORDER BY k";
    gives(&db, "gql", query, &[(1, 3), (5, 6)]);
    // Beside an import the WITH leaves out
    let query = "UNWIND [4] AS z CALL (z) { MATCH (a:P) LET x = a.k \
                 WITH x AS k, count(*) AS c WHERE x < c AND c > z RETURN k, c } RETURN k, c";
    gives(&db, "gql", query, &[(5, 6)]);
    let query = "MATCH (a:P) WITH a.k AS x WITH x AS k, count(*) AS c WHERE x < c RETURN k, c";
    let error = run(&db, "cypher", query).unwrap_err();
    assert!(error.contains("Undefined variable 'x'"), "{error}");
}

/// A name the WITH or the condition itself gives to something else is that.
#[test]
fn a_condition_does_not_read_a_variable_whose_name_is_taken() {
    let db = grouped();
    for language in LANGUAGES {
        for (with, expected) in [
            ("x AS k, count(*) AS x WHERE x > 2", &[(1, 3), (5, 6)][..]),
            ("x AS k, count(*) AS x WHERE k < x", &[(1, 3), (5, 6)]),
            (
                "x AS k, count(*) + 1 AS x WHERE x - 1 > k",
                &[(1, 4), (5, 7)],
            ),
            (
                "x AS k, count(*) AS x WHERE any(x IN [2] WHERE x > k)",
                &[(1, 3)],
            ),
            (
                "x AS k, count(*) AS x WHERE size([k IN [1, 2] WHERE k < x]) = 2",
                &[(1, 3), (5, 6)],
            ),
        ] {
            let query = format!("MATCH (a:P) WITH a.k AS x WITH {with} RETURN k, x ORDER BY k");
            gives(&db, language, &query, expected);
        }
    }
}

/// A condition over the aggregate alone still filters inside the aggregation.
#[test]
fn a_condition_over_the_aggregate_alone_stays_with_the_aggregation() {
    let db = grouped();
    for (condition, filters) in [("c > 1", 0), ("c > 1 AND k > 1", 1), ("k < c", 1)] {
        let query = format!(
            "EXPLAIN MATCH (a:P) WITH a.k AS k, count(*) AS c WHERE {condition} RETURN k, c"
        );
        let plan = format!("{:?}", run(&db, "gql", &query).unwrap());
        assert_eq!(
            plan.matches("Filter (").count(),
            filters,
            "{condition}: {plan}"
        );
    }
}

/// Everything else the WITH leaves out is gone, and the error names a column:
/// these gave no rows, or lost some.
#[test]
fn a_condition_that_reads_what_the_with_leaves_out_is_an_error() {
    let db = grouped();
    for (with, name) in [
        ("a.k AS k, count(*) AS c WHERE a.k < c", "a"),
        ("a.k AS k, count(*) AS c WHERE a.k = 1 OR c > 2", "a"),
        ("a.k AS k, count(*) AS c WHERE k < c AND a.k = 1", "a"),
        ("a.k + 1 AS k, count(*) AS c WHERE a.k + 1 < c", "a"),
        ("x AS k, count(*) AS c WHERE x + k < c", "x"),
        ("x AS k, count(*) AS c WHERE y < c", "y"),
        ("x AS k, count(*) + 1 AS c WHERE x < c", "x"),
        ("x AS k, count(*) AS c WHERE x = 1", "x"),
    ] {
        for language in LANGUAGES {
            let query = format!("MATCH (a:P) WITH a, a.k AS x WITH {with} RETURN k, c");
            let error = run(&db, language, &query).unwrap_err();
            assert!(
                error.contains(&format!("Undefined variable '{name}'")),
                "{language}: `{query}`: {error}"
            );
        }
    }
}

/// The imports of a CALL body stay in scope for the condition.
#[test]
fn a_condition_in_a_call_body_reads_the_imports() {
    let db = grouped();
    for language in LANGUAGES {
        for (condition, expected) in [
            ("c > z", &[(1, 3), (5, 6)][..]),
            ("k + z < c + 1", &[(1, 3)]),
            ("k < c AND k > z", &[(5, 6)]),
            ("k = z OR c = z", &[(2, 2)]),
        ] {
            let query = format!(
                "UNWIND [2] AS z CALL (z) {{ MATCH (a:P) WITH a.k AS k, count(*) AS c \
                 WHERE {condition} RETURN k, c }} RETURN k, c ORDER BY k"
            );
            gives(&db, language, &query, expected);
        }
    }
}
