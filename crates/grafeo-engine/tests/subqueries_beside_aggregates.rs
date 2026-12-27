//! A subquery beside an aggregate has a value of its own, as a grouping key, in
//! an item that also aggregates, in `HAVING` and in `ORDER BY`, whatever other
//! subqueries the clause has. Each statement gives what it gives with its
//! subqueries computed by a `LET` or `WITH` before the aggregation.
//! Reported by Meehai in #860 and #862.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main subqueries_beside_aggregates::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_common::utils::error::{Error, ErrorCode};
use grafeo_engine::GrafeoDB;

/// How many edges of each type every `(:X)` has.
const EDGES: [(i64, [(&str, i64); 3]); 7] = [
    (1, [("R", 1), ("S", 0), ("T", 0)]),
    (2, [("R", 2), ("S", 1), ("T", 0)]),
    (3, [("R", 0), ("S", 2), ("T", 1)]),
    (4, [("R", 1), ("S", 0), ("T", 0)]),
    (5, [("R", 1), ("S", 3), ("T", 2)]),
    (6, [("R", 0), ("S", 0), ("T", 0)]),
    (7, [("R", 2), ("S", 1), ("T", 3)]),
];

/// Each `(n:X)` of [`EDGES`] with its edges, to nodes with `v` from 0 up; from
/// every other one an edge of the same type goes on.
fn database() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for (n, types) in EDGES {
        db.execute_cypher(&format!("CREATE (:X {{n: {n}, v: {}}})", n % 3))
            .unwrap();
        for (edge_type, count) in types {
            for v in 0..count {
                let further = if v % 2 == 0 {
                    format!("-[:{edge_type}]->(:Z)")
                } else {
                    String::new()
                };
                db.execute_cypher(&format!(
                    "MATCH (n:X {{n: {n}}}) CREATE (n)-[:{edge_type}]->(:Y {{v: {v}}}){further}"
                ))
                .unwrap();
            }
        }
    }
    db
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Language {
    Gql,
    Cypher,
}
use Language::{Cypher, Gql};

impl Language {
    fn run(self, db: &GrafeoDB, query: &str) -> Result<Vec<Vec<Value>>, Error> {
        match self {
            Gql => db.execute(query),
            Cypher => db.execute_cypher(query),
        }
        .map(|result| result.rows().to_vec())
    }

    fn rows(self, db: &GrafeoDB, query: &str) -> Vec<Vec<Value>> {
        self.run(db, query)
            .unwrap_or_else(|error| panic!("{self:?} {query}: {error}"))
    }

    /// The clause that computes `values` (as `a`, `b` and so on) for each `n`.
    fn computed(self, values: &[String]) -> String {
        let named = |separator: &str| {
            values
                .iter()
                .zip(NAMES)
                .map(|(value, name)| match self {
                    Gql => format!("{name} = {value}"),
                    Cypher => format!("{value} AS {name}"),
                })
                .collect::<Vec<_>>()
                .join(separator)
        };
        match self {
            Gql => format!("LET {}", named(", ")),
            Cypher => format!("WITH n, {}", named(", ")),
        }
    }
}

const NAMES: [&str; 3] = ["a", "b", "d"];

/// The kinds of expression with a subquery over the edges of type `t`: its
/// language, `None` for both, and its text.
fn kinds() -> Vec<(Option<Language>, &'static str)> {
    vec![
        (None, "COUNT { MATCH (n)-[:t]->() }"),
        (None, "EXISTS { MATCH (n)-[:t]->() }"),
        (None, "COUNT { MATCH (n)-[:t]->(m) WHERE m.v > 0 }"),
        (None, "EXISTS { MATCH (n)-[:t]->(m) WHERE m.v > 0 }"),
        (None, "COUNT { MATCH (n)-[:t]->()-[:t]->() }"),
        (None, "COUNT { MATCH (n)-[:t]->() } > 1"),
        (None, "COUNT { MATCH (n)-[:t]->() } * 2 + 1"),
        (None, "NOT EXISTS { MATCH (n)-[:t]->() }"),
        (
            None,
            "CASE WHEN EXISTS { MATCH (n)-[:t]->() } THEN 'some' ELSE 'none' END",
        ),
        (
            None,
            "COUNT { MATCH (n)-->(m) WHERE EXISTS { MATCH (m)-[:t]->() } }",
        ),
        (None, "[COUNT { MATCH (n)-[:t]->() }, n.v]"),
        (Some(Gql), "VALUE { MATCH (n)-[:t]->(m) RETURN count(m) }"),
        (Some(Gql), "VALUE { MATCH (n)-[:t]->(m) RETURN max(m.v) }"),
        (Some(Cypher), "exists((n)-[:t]->())"),
        (Some(Cypher), "(n)-[:t]->()"),
        (Some(Cypher), "size([(n)-[:t]->(m) WHERE m.v > 0 | m.v])"),
        (Some(Cypher), "[(n)-[:t]->(m) | 1]"),
        (
            Some(Cypher),
            "size([(n)-[:t]->(m) | m]) + COUNT { MATCH (n)-[:t]->() }",
        ),
    ]
}

/// Which edge types the subqueries of one clause read: different ones, the
/// same one twice, and both orders.
const TYPES: [&[&str]; 6] = [
    &["R", "S"],
    &["S", "R"],
    &["R", "R"],
    &["R", "S", "T"],
    &["T", "R", "T"],
    &["S"],
];

const AGGREGATES: [&str; 8] = [
    "count(*)",
    "count(n)",
    "count(DISTINCT n.v)",
    "sum(n.n)",
    "avg(n.n)",
    "min(n.n)",
    "max(n.n)",
    "sum(COUNT { MATCH (n)-[:S]->() })",
];

/// Every language with every list of expressions of one kind in it.
fn each_list(mut check: impl FnMut(Language, &[String])) {
    for (only, kind) in kinds() {
        for language in [Gql, Cypher] {
            if only.is_some_and(|only| only != language) {
                continue;
            }
            for types in TYPES {
                let values: Vec<String> = types
                    .iter()
                    .map(|edge_type| kind.replace(":t]", &format!(":{edge_type}]")))
                    .collect();
                check(language, &values);
            }
        }
    }
}

fn aliased(values: &[String]) -> String {
    values
        .iter()
        .zip(NAMES)
        .map(|(value, name)| format!("{value} AS {name}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sorted(mut rows: Vec<Vec<Value>>) -> Vec<Vec<Value>> {
    rows.sort_by_key(|row| format!("{row:?}"));
    rows
}

#[test]
fn each_subquery_is_a_grouping_key_of_its_own() {
    let db = database();
    each_list(|language, values| {
        let names = NAMES[..values.len()].join(", ");
        for aggregate in AGGREGATES {
            let expected = sorted(language.rows(
                &db,
                &format!(
                    "MATCH (n:X) {} RETURN {names}, {aggregate} AS c",
                    language.computed(values)
                ),
            ));
            let items = aliased(values);
            let mut queries = vec![
                format!("MATCH (n:X) RETURN {items}, {aggregate} AS c"),
                format!("MATCH (n:X) WITH {items}, {aggregate} AS c RETURN {names}, c"),
            ];
            if language == Gql {
                queries.extend([
                    format!("MATCH (n:X) RETURN {items}, {aggregate} AS c GROUP BY {names}"),
                    format!(
                        "MATCH (n:X) RETURN {items}, {aggregate} AS c GROUP BY {}",
                        values.join(", ")
                    ),
                    format!("MATCH (n:X) RETURN {items}, {aggregate} AS c NEXT RETURN {names}, c"),
                ]);
            }
            for query in queries {
                assert_eq!(
                    sorted(language.rows(&db, &query)),
                    expected,
                    "{language:?} {query}"
                );
            }
            // The aggregate first: the items keep their order.
            let query = format!("MATCH (n:X) RETURN {aggregate} AS c, {items}");
            let mut turned: Vec<Vec<Value>> = language.rows(&db, &query);
            for row in &mut turned {
                row.rotate_left(1);
            }
            assert_eq!(sorted(turned), expected, "{language:?} {query}");
        }
    });
}

/// `GROUP BY` one subquery makes its groups only, and a subquery that is no
/// key does not stand in for it.
#[test]
fn group_by_one_of_two_subqueries() {
    let db = database();
    for (kind, value) in kinds()
        .into_iter()
        .filter(|(only, _)| *only != Some(Cypher))
    {
        let [a, b] = ["R", "S"].map(|t| value.replace(":t]", &format!(":{t}]")));
        let expected = sorted(Gql.rows(
            &db,
            &format!("MATCH (n:X) LET a = {a} RETURN a, count(*) AS c"),
        ));
        let query = format!("MATCH (n:X) RETURN {a} AS a, count(*) AS c GROUP BY {a}");
        assert_eq!(sorted(Gql.rows(&db, &query)), expected, "{kind:?} {query}");

        let query = format!("MATCH (n:X) RETURN {b} AS b, count(*) AS c GROUP BY {a}");
        let error = Gql.run(&db, &query).expect_err(&query);
        assert_eq!(
            error.error_code(),
            ErrorCode::QuerySemantic,
            "{query}: {error}"
        );
        assert!(error.to_string().contains("reads n,"), "{query}: {error}");
    }
}

/// With `GROUP BY n` an item's subquery is no key: it runs per group, whatever
/// other subqueries the list has, and also where an item repeats it.
#[test]
fn a_subquery_that_is_no_key_of_the_group_by_runs_per_group() {
    let db = database();
    for (_, kind) in kinds()
        .into_iter()
        .filter(|(only, _)| *only != Some(Cypher))
    {
        let values = ["R", "S"].map(|t| kind.replace(":t]", &format!(":{t}]")));
        let [a, b] = &values;
        let expected = Gql.rows(
            &db,
            &format!(
                "MATCH (n:X) {} RETURN n.n AS k, a, b, 1 AS c ORDER BY k",
                Gql.computed(&values)
            ),
        );
        for query in [
            format!(
                "MATCH (n:X) RETURN n.n AS k, {a} AS a, {b} AS b, count(*) AS c \
                 GROUP BY n ORDER BY k"
            ),
            format!(
                "MATCH (n:X) RETURN n.n AS k, {a} AS a, {b} AS b, count(*) AS c \
                 GROUP BY n, {b} ORDER BY k"
            ),
        ] {
            assert_eq!(Gql.rows(&db, &query), expected, "{query}");
        }
        let query = format!("MATCH (n:X) RETURN {a} AS a, count(*) AS c GROUP BY n");
        let alone = expected
            .iter()
            .map(|row| vec![row[1].clone(), row[3].clone()]);
        assert_eq!(
            sorted(Gql.rows(&db, &query)),
            sorted(alone.collect()),
            "{query}"
        );
    }

    let a = "COUNT { MATCH (n)-[:R]->() }";
    for (query, expected) in [
        (
            format!("MATCH (n:X) RETURN {a} AS a, {a} * 10 + count(*) AS x GROUP BY n"),
            vec![[0, 1], [0, 1], [1, 11], [1, 11], [1, 11], [2, 21], [2, 21]],
        ),
        (
            format!("MATCH (n:X) RETURN {a} AS a, count(*) AS c GROUP BY n HAVING a > 1"),
            vec![[2, 1], [2, 1]],
        ),
        (
            format!("MATCH (n:X) RETURN {a} AS a, count(*) AS c GROUP BY n HAVING {a} > 1"),
            vec![[2, 1], [2, 1]],
        ),
    ] {
        let expected: Vec<Vec<Value>> = expected
            .iter()
            .map(|row| row.map(Value::Int64).to_vec())
            .collect();
        assert_eq!(sorted(Gql.rows(&db, &query)), expected, "{query}");
    }
}

/// A key whose value is a node, or a list of nodes or edges, returns them and
/// not their ids.
#[test]
fn a_subquery_key_that_is_a_node_stays_one() {
    let db = database();
    let first = "VALUE { MATCH (n)-[:R]->(m) RETURN m ORDER BY m.v LIMIT 1 }";
    let mut statements = vec![(Gql, first)];
    statements.extend(
        [
            "[(n)-[:R]->(m) | m]",
            "[(n)-[r:R]->() | r]",
            "[(n)-[r:R]->(m) | {edge: r, node: m}]",
        ]
        .map(|list| (Cypher, list)),
    );
    for (language, value) in statements {
        let computed = language.computed(&[value.to_string()]);
        let expected = sorted(language.rows(
            &db,
            &format!("MATCH (n:X) {computed} RETURN a, count(*) AS c"),
        ));
        let mut queries = vec![format!("MATCH (n:X) RETURN {value} AS a, count(*) AS c")];
        if language == Gql {
            assert!(
                expected
                    .iter()
                    .any(|row| matches!(&row[0], Value::Map(node) if node.contains_key("_labels"))),
                "{expected:?}"
            );
            queries.extend(["a", "n", value].map(|key| {
                format!("MATCH (n:X) RETURN {value} AS a, count(*) AS c GROUP BY {key}")
            }));
        }
        for query in queries {
            let mut rows = sorted(language.rows(&db, &query));
            if query.ends_with("GROUP BY n") {
                // Two of the groups are nodes without an `R` edge.
                rows.dedup();
                for row in rows.iter_mut().filter(|row| row[0] == Value::Null) {
                    row[1] = Value::Int64(2);
                }
            }
            assert_eq!(rows, expected, "{language:?} {query}");
        }
    }
}

/// An item with an aggregate reads the subquery it repeats, not another one.
#[test]
fn an_item_with_an_aggregate_reads_the_subquery_it_repeats() {
    let db = database();
    for language in [Gql, Cypher] {
        for value in [
            "COUNT { MATCH (n)-[:t]->() }",
            "COUNT { MATCH (n)-[:t]->(m) WHERE m.v > 0 }",
            "CASE WHEN EXISTS { MATCH (n)-[:t]->() } THEN 1 ELSE 0 END",
        ] {
            let values = ["R", "S"].map(|t| value.replace(":t]", &format!(":{t}]")));
            let [a, b] = &values;
            let expected = sorted(language.rows(
                &db,
                &format!(
                    "MATCH (n:X) {} RETURN a, b, a * 100 + count(*) AS x, sum(n.n) + b * 100 AS y",
                    language.computed(&values)
                ),
            ));
            for query in [
                format!(
                    "MATCH (n:X) RETURN {a} AS a, {b} AS b, {a} * 100 + count(*) AS x, \
                     sum(n.n) + {b} * 100 AS y"
                ),
                // The items with the aggregates before the keys they read
                format!(
                    "MATCH (n:X) WITH {a} * 100 + count(*) AS x, {a} AS a, \
                     sum(n.n) + {b} * 100 AS y, {b} AS b RETURN a, b, x, y"
                ),
            ] {
                assert_eq!(
                    sorted(language.rows(&db, &query)),
                    expected,
                    "{language:?} {query}"
                );
            }
        }
    }
}

/// `ORDER BY` a subquery the clause returns sorts by its column, after an
/// aggregation and after a `DISTINCT`, aliased or not.
#[test]
fn order_by_reads_the_subquery_it_repeats() {
    let db = database();
    each_list(|language, values| {
        let items = aliased(values);
        let names = NAMES[..values.len()].join(", ");
        for (index, value) in values.iter().enumerate() {
            let key = NAMES[index];
            for direction in ["ASC", "DESC"] {
                let expected = language.rows(
                    &db,
                    &format!(
                        "MATCH (n:X) {} RETURN {names}, min(n.n) AS c ORDER BY {key} {direction}, c",
                        language.computed(values)
                    ),
                );
                let query = format!(
                    "MATCH (n:X) RETURN {items}, min(n.n) AS c ORDER BY {value} {direction}, c"
                );
                assert_eq!(language.rows(&db, &query), expected, "{language:?} {query}");

                let expected = language.rows(
                    &db,
                    &format!(
                        "MATCH (n:X) {} RETURN DISTINCT {names} \
                         ORDER BY {key} {direction}, {names}",
                        language.computed(values)
                    ),
                );
                let query = format!(
                    "MATCH (n:X) RETURN DISTINCT {items} ORDER BY {value} {direction}, {names}"
                );
                assert_eq!(language.rows(&db, &query), expected, "{language:?} {query}");
            }
        }
    });
    // An aggregate over a subquery, repeated in the ORDER BY
    let (r, s) = (
        "sum(COUNT { MATCH (n)-[:R]->() })",
        "sum(COUNT { MATCH (n)-[:S]->() })",
    );
    for language in [Gql, Cypher] {
        let query =
            format!("MATCH (n:X) RETURN n.n AS k, {r} AS a, {s} AS b ORDER BY {s} DESC, k LIMIT 3");
        assert_eq!(
            language.rows(&db, &query),
            [[5, 1, 3], [3, 0, 2], [2, 2, 1]].map(|row| row.map(Value::Int64).to_vec()),
            "{language:?} {query}"
        );
    }
}

#[test]
fn having_reads_the_subquery_it_repeats() {
    let db = database();
    let [a, b] = ["R", "S"].map(|t| format!("COUNT {{ MATCH (n)-[:{t}]->() }}"));
    let [filtered_a, filtered_b] =
        ["R", "S"].map(|t| format!("COUNT {{ MATCH (n)-[:{t}]->(m) WHERE m.v > 0 }}"));
    for [a, b] in [[a, b], [filtered_a, filtered_b]] {
        let computed = Gql.computed(&[a.clone(), b.clone()]);
        for (condition, repeated) in [
            ("b > 0".to_string(), format!("{b} > 0")),
            ("a > b".to_string(), format!("{a} > {b}")),
            (
                "b = 0 AND count(*) > 1".to_string(),
                format!("{b} = 0 AND count(*) > 1"),
            ),
            ("a = 1 OR b > 1".to_string(), format!("a = 1 OR {b} > 1")),
        ] {
            let expected = sorted(Gql.rows(
                &db,
                &format!(
                    "MATCH (n:X) {computed} RETURN a, b, count(*) AS c \
                     GROUP BY a, b HAVING {condition}"
                ),
            ));
            assert!(!expected.is_empty(), "{condition}");
            for grouping in ["", " GROUP BY a, b"] {
                let query = format!(
                    "MATCH (n:X) RETURN {a} AS a, {b} AS b, count(*) AS c{grouping} \
                     HAVING {repeated}"
                );
                assert_eq!(sorted(Gql.rows(&db, &query)), expected, "{query}");
            }
        }
    }
}

/// Places for a count (`{}`) inside a list comprehension or a `reduce`, each of
/// which gives the count itself, up to 5.
const IN_A_BODY: [&str; 4] = [
    "[x IN [1] | {}][0]",
    "size([x IN range(1, 5) WHERE x <= {} | x])",
    "reduce(total = 0, x IN [1] | total + {})",
    "[x IN [1] | [y IN [x] | y - 1 + {}][0]][0]",
];

/// A subquery that reads a variable without one value per group is refused, as
/// the variable itself is, also in the body of a list comprehension; it had the
/// value of another subquery, or counted the edges of every node.
#[test]
fn a_subquery_that_reads_an_ungrouped_variable_is_refused() {
    let db = database();
    let a = "COUNT { MATCH (n)-[:R]->() }";
    let b = "COUNT { MATCH (n)-[:S]->() }";
    let any = format!("any(x IN [1] WHERE {b} > x)");
    let both = [
        format!("MATCH (n:X) RETURN {b} + count(*) AS x"),
        format!("MATCH (n:X) RETURN n.n AS k, {b} + count(*) AS x"),
        format!("MATCH (n:X) RETURN {a} AS a, {b} + count(*) AS x"),
        format!("MATCH (n:X) WITH {a} AS a, {b} + count(*) AS x RETURN x"),
        format!("MATCH (n:X) RETURN n.n AS k, CASE WHEN {any} THEN 1 ELSE 0 END + count(*) AS x"),
    ];
    let both = both.into_iter().chain(IN_A_BODY.iter().flat_map(|body| {
        let b = body.replace("{}", b);
        [
            format!("MATCH (n:X) RETURN n.n AS k, {b} + count(*) AS x"),
            format!("MATCH (n:X) RETURN {a} AS a, {b} + count(*) AS x"),
            format!("MATCH (n:X) WITH n.n AS k, {b} + count(*) AS x RETURN x"),
        ]
    }));
    let both: Vec<String> = both.collect();
    let cypher = [
        "MATCH (n:X) RETURN n.n AS k, size([(n)-[:S]->() | 1]) + count(*) AS x",
        "MATCH (n:X) RETURN n.n AS k, size([(:X)-[:S]->(m) | n.v]) + count(*) AS x",
    ]
    .map(str::to_string);
    let gql = [
        format!("MATCH (n:X) RETURN n.n AS k, {a} AS a, count(*) AS c GROUP BY n.n"),
        format!("MATCH (n:X) RETURN {b} AS b, count(*) AS c GROUP BY {a}"),
        format!("MATCH (n:X) RETURN {a} AS a, count(*) AS c HAVING {b} > 0"),
        format!("MATCH (n:X) RETURN n.n AS k, count(*) AS c GROUP BY n.n HAVING {b} > 0"),
        format!("MATCH (n:X) RETURN n.n AS k, count(*) AS c GROUP BY n.n HAVING {any}"),
    ];
    let queries = [Gql, Cypher]
        .into_iter()
        .flat_map(|language| both.iter().map(move |query| (language, query)))
        .chain(gql.iter().map(|query| (Gql, query)))
        .chain(cypher.iter().map(|query| (Cypher, query)));
    for (language, query) in queries {
        let error = language.run(&db, query).expect_err(query);
        assert_eq!(
            error.error_code(),
            ErrorCode::QuerySemantic,
            "{language:?} {query}: {error}"
        );
        let message = error.to_string();
        assert!(
            message.contains("reads n") && !message.contains("_anon_"),
            "{language:?} {query}: {message}"
        );
    }
}

/// A subquery over a key, or one that shares nothing with the rows, has one
/// value per group and needs no key of its own.
#[test]
fn a_subquery_over_a_key_or_over_nothing_runs_per_group() {
    let db = database();
    let a = "COUNT { MATCH (n)-[:R]->() }";
    let expected: Vec<Vec<Value>> = EDGES
        .iter()
        .map(|(n, types)| vec![Value::Int64(*n), Value::Int64(types[0].1 + 1)])
        .collect();
    for place in std::iter::once("{}").chain(IN_A_BODY) {
        let a = place.replace("{}", a);
        for (language, query) in [
            (
                Gql,
                format!(
                    "MATCH (n:X) RETURN n, {a} + count(*) AS x NEXT RETURN n.n AS k, x ORDER BY k"
                ),
            ),
            (
                Cypher,
                format!("MATCH (n:X) WITH n, {a} + count(*) AS x RETURN n.n AS k, x ORDER BY k"),
            ),
            (
                Gql,
                format!("MATCH (n:X) RETURN n.n AS k, {a} + count(*) AS x GROUP BY n ORDER BY k"),
            ),
        ] {
            assert_eq!(language.rows(&db, &query), expected, "{language:?} {query}");
        }
    }
    // The variable a list comprehension binds is its own, whatever the rows
    // have under its name.
    let query = format!("MATCH (n:X) RETURN size([n IN collect(n) WHERE {a} > 1]) AS x");
    for language in [Gql, Cypher] {
        assert_eq!(
            language.rows(&db, &query),
            [[Value::Int64(2)].to_vec()],
            "{language:?} {query}"
        );
    }
    let query = format!("MATCH (n:X) RETURN n.n AS k, count(*) AS c GROUP BY n HAVING {a} > 1");
    assert_eq!(
        sorted(Gql.rows(&db, &query)),
        [[2, 1], [7, 1]].map(|row| row.map(Value::Int64).to_vec()),
        "{query}"
    );
    for language in [Gql, Cypher] {
        let hubs: i64 = EDGES
            .iter()
            .flat_map(|(_, types)| types.map(|(_, count)| (count + 1) / 2))
            .sum();
        for query in [
            "MATCH (n:X) RETURN COUNT { MATCH (z:Z) } * 100 + count(*) AS x",
            // The `n` in the subquery is the list predicate's own.
            "MATCH (n:X) RETURN COUNT { MATCH (z:Z) WHERE any(n IN [1] WHERE n > 0) } * 100 \
             + count(*) AS x",
        ] {
            assert_eq!(
                language.rows(&db, query),
                [[Value::Int64(hubs * 100 + 7)].to_vec()],
                "{language:?} {query}"
            );
        }
    }
}

/// The ways to open a `CALL` body that imports `n`.
const CALLS: [(Language, &str); 5] = [
    (Gql, "CALL (n) {"),
    (Gql, "CALL {"),
    (Cypher, "CALL (n) {"),
    (Cypher, "CALL (*) {"),
    (Cypher, "CALL { WITH *"),
];

/// In a `CALL` body a subquery may read an import, which has one value per call.
#[test]
fn a_subquery_beside_an_aggregate_reads_an_import() {
    let db = database();
    let [r, s] = ["R", "S"].map(|t| format!("COUNT {{ MATCH (n)-[:{t}]->() }}"));
    for (language, call) in CALLS {
        let query = format!(
            "MATCH (n:X) {call} MATCH (m:X) \
             RETURN {r} AS a, {s} AS b, {s} * 100 + count(*) AS x, count(*) AS c }} \
             RETURN n.n AS k, a, b, x, c ORDER BY k"
        );
        let expected: Vec<Vec<Value>> = EDGES
            .iter()
            .map(|(n, types)| {
                let (r, s) = (types[0].1, types[1].1);
                [*n, r, s, s * 100 + 7, 7].map(Value::Int64).to_vec()
            })
            .collect();
        assert_eq!(language.rows(&db, &query), expected, "{language:?} {query}");

        let query = format!(
            "MATCH (n:X) {call} MATCH (m:X) RETURN {s} * 100 + count(*) AS x }} \
             RETURN n.n AS k, x ORDER BY k"
        );
        let expected: Vec<Vec<Value>> = EDGES
            .iter()
            .map(|(n, types)| [*n, types[1].1 * 100 + 7].map(Value::Int64).to_vec())
            .collect();
        assert_eq!(language.rows(&db, &query), expected, "{language:?} {query}");
    }
}

/// A condition on the groups of a `CALL` body reads an import too: in `HAVING`,
/// and in the `WHERE` of a `WITH` that aggregates, with a subquery or without.
#[test]
fn a_condition_on_groups_reads_an_import() {
    let db = database();
    // The groups of the seven `(:X)` by `v`, and how many each has.
    const GROUPS: [(i64, i64); 3] = [(0, 2), (1, 3), (2, 2)];
    // Whether the condition keeps a group: from `n.n`, the `S` edges of `n`
    // and the size of the group.
    type Keeps = fn(i64, i64, i64) -> bool;
    let conditions: [(Option<Language>, &str, Keeps); 9] = [
        (None, "COUNT { MATCH (n)-[:S]->() } > 0", |_, s, _| s > 0),
        (None, "EXISTS { MATCH (n)-[:S]->() }", |_, s, _| s > 0),
        (None, "NOT EXISTS { MATCH (n)-[:S]->() }", |_, s, _| s == 0),
        (
            None,
            "COUNT { MATCH (n)-[:S]->(y) WHERE y.v >= 0 } > 1",
            |_, s, _| s > 1,
        ),
        (None, "c > COUNT { MATCH (n)-[:S]->() }", |_, s, c| c > s),
        (
            None,
            "c > 2 AND COUNT { MATCH (n)-[:S]->() } = 1",
            |_, s, c| c > 2 && s == 1,
        ),
        (None, "c >= n.n", |n, _, c| c >= n),
        (
            Some(Gql),
            "VALUE { MATCH (n)-[:S]->(y) RETURN count(y) } = c",
            |_, s, c| s == c,
        ),
        (Some(Cypher), "size([(n)-[:S]->(y) | y]) = c", |_, s, c| {
            s == c
        }),
    ];
    let bodies = [
        (Some(Gql), "RETURN m.v AS v, count(*) AS c HAVING {}"),
        (
            Some(Gql),
            "RETURN m.v AS v, count(*) AS c GROUP BY v HAVING {}",
        ),
        // An item that reads the import beside it.
        (
            Some(Gql),
            "RETURN m.v AS v, count(*) + 0 * n.n AS c HAVING {}",
        ),
        (None, "WITH m.v AS v, count(*) AS c WHERE {} RETURN v, c"),
        (None, "WITH n, m.v AS v, count(*) AS c WHERE {} RETURN v, c"),
    ];
    for (language, call) in CALLS {
        let runs = |only: Option<Language>| only.is_none_or(|only| only == language);
        for (_, body) in bodies.iter().filter(|(only, _)| runs(*only)) {
            for (_, condition, keeps) in conditions.iter().filter(|(only, ..)| runs(*only)) {
                let query = format!(
                    "MATCH (n:X) {call} MATCH (m:X) {} }} \
                     RETURN n.n AS k, v, c ORDER BY k, v",
                    body.replace("{}", condition)
                );
                let mut expected = Vec::new();
                for (n, types) in EDGES {
                    for (v, c) in GROUPS {
                        if keeps(n, types[1].1, c) {
                            expected.push([n, v, c].map(Value::Int64).to_vec());
                        }
                    }
                }
                assert_eq!(language.rows(&db, &query), expected, "{language:?} {query}");
            }
        }
    }
}

/// The names a statement spells tell its subqueries apart, also where they
/// look like the ones made up for its unnamed nodes.
#[test]
fn names_that_look_made_up_tell_subqueries_apart() {
    for language in [Gql, Cypher] {
        let db = GrafeoDB::new_in_memory();
        db.execute_cypher(
            "CREATE (a:X)-[:_anon_1]->(:_rep_1 {_v_1: 1}), (a)-[:_anon_2]->(:_rep_2), \
             (a)-[:_anon_2]->(:_rep_2 {_v_2: 1}), (a)-[:_anon_2]->(:_rep_1)",
        )
        .unwrap();
        for ([a, b], counts) in [
            (
                [
                    "COUNT { MATCH (n)-[:_anon_1]->() }",
                    "COUNT { MATCH (n)-[:_anon_2]->() }",
                ],
                [1, 3],
            ),
            (
                [
                    "COUNT { MATCH (n)-->(:_rep_1) }",
                    "COUNT { MATCH (n)-->(:_rep_2) }",
                ],
                [2, 2],
            ),
            (
                [
                    "COUNT { MATCH (n)-->(m) WHERE m._v_1 = 1 }",
                    "COUNT { MATCH (n)-->(m:_rep_1) WHERE m._v_2 = 1 }",
                ],
                [1, 0],
            ),
        ] {
            let query = format!("MATCH (n:X) RETURN {a} AS a, {b} AS b, count(*) AS c");
            assert_eq!(
                language.rows(&db, &query),
                [[counts[0], counts[1], 1].map(Value::Int64).to_vec()],
                "{language:?} {query}"
            );
        }
        let query = "MATCH (_anon_1:X), (_anon_2:_rep_1 {_v_1: 1}) \
                     RETURN COUNT { MATCH (_anon_1)-->() } AS a, \
                     COUNT { MATCH (_anon_2)-->() } AS b, count(*) AS c";
        assert_eq!(
            language.rows(&db, query),
            [[4, 0, 1].map(Value::Int64).to_vec()],
            "{language:?} {query}"
        );
    }
}

/// A parameter in a subquery has the value of the call, and two subqueries
/// that differ in the parameter they read are two keys, also when a call
/// gives both the same value.
#[test]
fn subqueries_that_read_parameters() {
    let db = database();
    let [a, b] =
        ["low", "high"].map(|p| format!("COUNT {{ MATCH (n)-[:S]->(m) WHERE m.v >= ${p} }}"));
    let query = format!(
        "MATCH (n:X {{n: 5}}) RETURN {a} AS a, {b} AS b, {b} * 10 + count(*) AS x ORDER BY {b}"
    );
    for language in [Gql, Cypher] {
        for (low, high) in [(0, 2), (2, 0), (1, 1), (0, 2)] {
            let params: HashMap<String, Value> = [("low", low), ("high", high)]
                .map(|(name, value)| (name.to_string(), Value::Int64(value)))
                .into_iter()
                .collect();
            let result = match language {
                Gql => db.execute_with_params(&query, params),
                Cypher => db.execute_cypher_with_params(&query, params),
            }
            .unwrap_or_else(|error| panic!("{language:?} {query}: {error}"));
            let (a, b) = (3 - low, 3 - high);
            assert_eq!(
                result.rows(),
                [[a, b, b * 10 + 1].map(Value::Int64).to_vec()],
                "{language:?} {low} {high}"
            );
        }
    }
}

/// An unaliased subquery keeps its column's name, and two in one result are
/// refused as before: they would be two columns of one name.
#[test]
fn an_unaliased_subquery_keeps_its_name() {
    let db = database();
    let query = "MATCH (n:X) RETURN COUNT { MATCH (n)-[:R]->() }, COUNT { MATCH (n)-[:S]->() } AS b, \
                 count(*) ORDER BY COUNT { MATCH (n)-[:R]->() } DESC, b LIMIT 1";
    for language in [Gql, Cypher] {
        let result = match language {
            Gql => db.execute(query),
            Cypher => db.execute_cypher(query),
        }
        .unwrap();
        let columns = result.columns.clone();
        assert_eq!(columns[1..], ["b".to_string(), "count(*)".to_string()]);
        assert!(columns[0].starts_with("COUNT {"), "{columns:?}");
        assert_eq!(
            result.rows(),
            [[2, 1, 2].map(Value::Int64).to_vec()],
            "{language:?}"
        );
    }
    let twice = "MATCH (n:X) RETURN COUNT { MATCH (n)-[:R]->() }, COUNT { MATCH (n)-[:S]->() }, \
                 count(*)";
    let error = Gql.run(&db, twice).expect_err(twice);
    assert!(
        error.to_string().contains("duplicate column name"),
        "{error}"
    );
}

/// `ORDER BY` a subquery the clause does not return, where the variable it
/// reads is gone: an error that says how to write it. 0.6.4 sorted by the
/// column of another subquery or not at all.
#[test]
fn order_by_a_subquery_over_a_variable_that_is_gone_is_refused() {
    let db = database();
    let returned = "COUNT { MATCH (n)-[:R]->(x) }";
    let others = [
        // The same subquery with another name in it
        "COUNT { MATCH (n)-[:R]->(y) }",
        "COUNT { MATCH (n)<-[:R]-(x) }",
        "COUNT { MATCH (n)-[:S]->(x) }",
        "1 + COUNT { MATCH (n)-[:S]->(x) }",
        "abs(COUNT { MATCH (n)-[:S]->(x) })",
    ];
    let mut queries = Vec::new();
    for key in others {
        queries.push(format!(
            "MATCH (n:X) RETURN {returned} AS d, count(*) AS c ORDER BY {key} DESC"
        ));
        for items in [
            format!("{returned} AS d, count(*) AS c"),
            format!("DISTINCT {returned} AS d"),
        ] {
            queries.push(format!(
                "MATCH (n:X) WITH {items} ORDER BY {key} DESC RETURN d"
            ));
        }
    }
    for key in others.into_iter().chain([returned]) {
        queries.push(format!(
            "MATCH (n:X) RETURN n.v AS d, count(*) AS c ORDER BY {key} DESC"
        ));
        for items in [
            "n.v AS d, count(*) AS c",
            "DISTINCT n.v AS d",
            "n AS d, count(*) AS c",
            "DISTINCT n AS d",
        ] {
            queries.push(format!(
                "MATCH (n:X) WITH {items} ORDER BY {key} DESC RETURN d"
            ));
        }
    }
    for query in queries {
        for language in [Gql, Cypher] {
            let error = language.run(&db, &query).expect_err(&query).to_string();
            assert!(
                error.contains("reads 'n'") && error.contains("sort by its alias"),
                "{language:?} {query}: {error}"
            );
        }
    }

    let query = "MATCH (n:X) RETURN COUNT { MATCH (n)-[:R]->(x) } AS d, count(*) AS c \
                 GROUP BY COUNT { MATCH (n)-[:R]->(y) }";
    let error = Gql.run(&db, query).expect_err(query).to_string();
    assert!(
        error.contains("repeats it with the same names"),
        "{query}: {error}"
    );
}

/// `ORDER BY` a subquery sorts wherever the sort has what it reads: the
/// clause's columns, and in a `RETURN` also its grouping keys, returned or not,
/// and every variable when it does not aggregate.
#[test]
fn order_by_a_subquery_that_has_what_it_reads() {
    let db = database();
    let degree = |n: &i64| EDGES.iter().find(|(id, _)| id == n).unwrap().1[0].1;
    let mut by_degree: Vec<i64> = EDGES.iter().map(|(n, _)| *n).collect();
    by_degree.sort_by_key(|n| (-degree(n), *n));
    let by_degree: Vec<Vec<Value>> = by_degree
        .into_iter()
        .map(|n| vec![Value::Int64(n)])
        .collect();
    let degrees: Vec<Vec<Value>> = [2, 1, 0].map(|d| vec![Value::Int64(d)]).to_vec();
    let mut queries: Vec<(Option<Language>, String, &Vec<Vec<Value>>)> = Vec::new();
    for key in [
        "COUNT { MATCH (n)-[:R]->(y) } DESC",
        "abs(COUNT { MATCH (n)-[:R]->(y) }) DESC",
        "1 - COUNT { MATCH (n)-[:R]->(y) }",
    ] {
        for (language, query) in [
            (None, format!("RETURN n.n AS k ORDER BY {key}, k")),
            (None, format!("RETURN DISTINCT n.n AS k ORDER BY {key}, k")),
            (
                None,
                format!("WITH n, count(*) AS c ORDER BY {key}, n.n RETURN n.n AS k"),
            ),
            (
                None,
                format!("WITH DISTINCT n ORDER BY {key}, n.n RETURN n.n AS k"),
            ),
            // A grouping key that has another name, or is not returned
            (
                None,
                format!("RETURN n AS m, n.n AS k, count(*) AS c ORDER BY {key}, k"),
            ),
            (
                Some(Gql),
                format!("RETURN n.n AS k, count(*) AS c GROUP BY n ORDER BY {key}, k"),
            ),
        ] {
            queries.push((language, query, &by_degree));
        }
    }
    let returned = "COUNT { MATCH (n)-[:R]->(x) }";
    for query in [
        format!("RETURN {returned} AS d, count(*) AS c ORDER BY abs({returned}) DESC"),
        format!("RETURN {returned} AS d, count(*) AS c ORDER BY 1 - {returned}"),
        // Inside an expression that holds no aggregate
        format!(
            "RETURN {returned} AS d, count(*) AS c \
             ORDER BY CASE WHEN {returned} > 1 THEN 0 ELSE 5 - {returned} END"
        ),
        format!("RETURN {returned} AS d, count(*) AS c ORDER BY [{returned}, 1][0] DESC"),
        format!("RETURN DISTINCT {returned} AS d ORDER BY abs({returned}) DESC"),
        format!("RETURN DISTINCT {returned} ORDER BY abs({returned}) DESC"),
        format!("WITH DISTINCT {returned} AS d ORDER BY abs({returned}) DESC RETURN d"),
        format!("WITH {returned} AS d, count(*) AS c ORDER BY abs({returned}) DESC RETURN d"),
        format!("WITH {returned} AS d, count(*) AS c ORDER BY d DESC RETURN d"),
        // Anonymous elements have no name that could differ
        "WITH COUNT { MATCH (n)-[:R]->() } AS d, count(*) AS c \
         ORDER BY COUNT { MATCH (n)-[:R]->() } DESC RETURN d"
            .to_string(),
        // Another name in it, where no row is gone yet
        format!("RETURN DISTINCT {returned} AS d ORDER BY COUNT {{ MATCH (n)-[:R]->(y) }} DESC"),
        // No variable of the rows: one value for all of them
        format!(
            "WITH {returned} AS d, count(*) AS c ORDER BY COUNT {{ MATCH (z:Z) }}, d DESC RETURN d"
        ),
    ] {
        queries.push((None, query, &degrees));
    }
    for (only, query, expected) in queries {
        let query = format!("MATCH (n:X) {query}");
        // `k` or `d`, the column all of them have
        let column = usize::from(query.contains("n AS m"));
        for language in [Gql, Cypher] {
            if only.is_some_and(|only| only != language) {
                continue;
            }
            let rows: Vec<Vec<Value>> = language
                .rows(&db, &query)
                .into_iter()
                .map(|row| vec![row[column].clone()])
                .collect();
            assert_eq!(&rows, expected, "{language:?} {query}");
        }
    }
}

/// After an aggregation the variables it does not keep are gone, so a subquery
/// that reads one it keeps can use such a name for a variable of its own: in an
/// item beside the aggregate, in `HAVING`, in `ORDER BY` and in the `WHERE` of a
/// `WITH`.
#[test]
fn a_subquery_can_reuse_the_name_of_a_variable_that_is_gone() {
    let db = database();
    let rows = |rows: &[&[i64]]| -> Vec<Vec<Value>> {
        rows.iter()
            .map(|row| row.iter().copied().map(Value::Int64).collect())
            .collect()
    };
    // The nodes with an `R` edge, by their `S` edges: 3, 1, 1, 0, 0
    let by_count = rows(&[&[5], &[2], &[7], &[1], &[4]]);
    let some = rows(&[&[2], &[5], &[7]]);
    // `R` edges plus ten times `S` edges, and both beside each other
    let sums = rows(&[&[1, 1], &[2, 12], &[4, 1], &[5, 31], &[7, 12]]);
    let both = rows(&[&[1, 0, 1], &[2, 1, 2], &[4, 0, 1], &[5, 3, 1], &[7, 1, 2]]);
    let own = "COUNT { MATCH (n)-[:S]->(x) }";
    for count in [
        own,
        "COUNT { MATCH (n)-[:S]->(x) WHERE x.v >= 0 }",
        "abs(COUNT { MATCH (n)-[:S]->(x) })",
        // In a subquery of its own
        "COUNT { MATCH (n)-[:S]->(z) WHERE EXISTS { MATCH (n)-[:S]->(x) } }",
        "COUNT { MATCH (x)<-[:S]-(z) WHERE z.n = n.n }",
        // In a comprehension, a list predicate and a `reduce`
        "COUNT { MATCH (n)-[:S]->(z) WHERE size([(z)<-[:S]-(x) | x.n]) > 0 }",
        "COUNT { MATCH (n)-[:S]->(z) \
         WHERE size([i IN [1] WHERE COUNT { MATCH (z)<-[:S]-(x) } > 0]) > 0 }",
        "COUNT { MATCH (n)-[:S]->(z) WHERE [i IN [1] | COUNT { MATCH (z)<-[:S]-(x) }][0] > 0 }",
        "COUNT { MATCH (n)-[:S]->(z) WHERE any(i IN [1] WHERE EXISTS { MATCH (z)<-[:S]-(x) }) }",
        "COUNT { MATCH (n)-[:S]->(z) WHERE any(x IN [0, 1, 2] WHERE z.v = x) }",
        "COUNT { MATCH (n)-[:S]->(z) \
         WHERE size([(z)<-[:S]-(y) | COUNT { MATCH (y)-[:R]->(x) }]) > 0 }",
        "COUNT { MATCH (n)-[:S]->(z) WHERE size([(z)<-[:S]-(y) | [(y)-[:R]->(x) | 1]]) > 0 }",
        "COUNT { MATCH (n)-[:S]->(z) \
         WHERE reduce(t = 0, i IN [1] | t + COUNT { MATCH (z)<-[:S]-(x) }) > 0 }",
    ] {
        for (only, query, expected) in [
            (
                None,
                format!("RETURN n.n AS k, n, count(x) AS c ORDER BY {count} DESC, k"),
                &by_count,
            ),
            (
                None,
                format!("WITH n, count(x) + 10 * {count} AS t RETURN n.n AS k, t ORDER BY k"),
                &sums,
            ),
            (
                Some(Gql),
                format!("RETURN n.n AS k, {count} AS s, count(x) AS c GROUP BY n ORDER BY k"),
                &both,
            ),
            (
                Some(Gql),
                format!("RETURN n.n AS k, count(x) AS c GROUP BY n ORDER BY {count} DESC, k"),
                &by_count,
            ),
            (
                None,
                format!("WITH n, count(x) AS c WHERE {count} > 0 RETURN n.n AS k ORDER BY k"),
                &some,
            ),
        ] {
            let query = format!("MATCH (n:X)-[:R]->(x) {query}");
            for language in [Gql, Cypher] {
                // GQL has no pattern comprehension.
                let runs = language == Cypher || !count.contains("size([(z)");
                if only.is_some_and(|only| only != language) || !runs {
                    continue;
                }
                let rows: Vec<Vec<Value>> = language
                    .rows(&db, &query)
                    .into_iter()
                    .map(|row| row[..expected[0].len()].to_vec())
                    .collect();
                assert_eq!(&rows, expected, "{language:?} {query}");
            }
        }
    }
    // HAVING and a sort after a WITH take a count without a condition only.
    for count in [own, "abs(COUNT { MATCH (n)-[:S]->(x) })"] {
        for with in ["WITH n, count(x) AS c", "WITH DISTINCT n"] {
            let query =
                format!("MATCH (n:X)-[:R]->(x) {with} ORDER BY {count} DESC, n.n RETURN n.n AS k");
            for language in [Gql, Cypher] {
                assert_eq!(language.rows(&db, &query), by_count, "{language:?} {query}");
            }
        }
        let query = format!("MATCH (n:X)-[:R]->(x) RETURN n.n AS k GROUP BY n HAVING {count} > 0");
        assert_eq!(sorted(Gql.rows(&db, &query)), some, "{query}");
    }

    // So does one in the projection of a pattern comprehension.
    for projection in [
        "COUNT { MATCH (z)<-[:S]-(x) }",
        "[(z)<-[:S]-(x) | 1]",
        "[(z)<-[:S]-(x) | x.n]",
    ] {
        let query = format!(
            "MATCH (n:X)-[:R]->(x) WITH n, count(x) AS c \
             WHERE size([(n)-[:S]->(z) | {projection}]) > 0 RETURN n.n AS k ORDER BY k"
        );
        assert_eq!(Cypher.rows(&db, &query), some, "{query}");
    }

    // What reads the variable and does not bind the name has nothing to read,
    // and neither has a pattern that shares no name with the clause.
    let unbound = "COUNT { MATCH (n)-[:S]->(z) WHERE z.v >= x.v }";
    let beside = "COUNT { MATCH (n)-[:S]->(z) WHERE z.v >= x.v AND EXISTS { MATCH (z)-->(x) } }";
    let alone = format!("{own} + COUNT {{ MATCH (x)-[:S]->(z) }}");
    for count in [unbound, beside, &alone] {
        for (only, query) in [
            (None, format!("RETURN n, count(x) AS c ORDER BY {count}")),
            (
                None,
                format!("WITH n, count(x) AS c ORDER BY {count} RETURN c"),
            ),
            (
                None,
                format!("WITH DISTINCT n ORDER BY {count} RETURN n.n AS k"),
            ),
            (None, format!("WITH n, count(x) + {count} AS t RETURN t")),
            (
                Some(Gql),
                format!("RETURN n, {count} AS s, count(x) AS c GROUP BY n"),
            ),
            (
                Some(Gql),
                format!("RETURN n, count(x) AS c GROUP BY n HAVING {count} > 0"),
            ),
        ] {
            let query = format!("MATCH (n:X)-[:R]->(x) {query}");
            for language in [Gql, Cypher] {
                if only.is_some_and(|only| only != language) {
                    continue;
                }
                let error = language.run(&db, &query).expect_err(&query).to_string();
                assert!(
                    error.contains("reads 'x'") || error.contains("reads x"),
                    "{language:?} {query}: {error}"
                );
            }
        }
    }
    // In the WHERE of a WITH a pattern that shares no name has a variable of its
    // own: one value for all rows is a condition like any other.
    for language in [Gql, Cypher] {
        let condition = |count: &str| {
            let query =
                format!("MATCH (n:X)-[:R]->(x) WITH n, count(x) AS c WHERE {count} > 0 RETURN c");
            language.run(&db, &query)
        };
        for count in [unbound, beside] {
            let error = condition(count).expect_err(count).to_string();
            assert!(error.contains("reads 'x'"), "{language:?} {count}: {error}");
        }
        let kept = condition(&alone).unwrap_or_else(|error| panic!("{language:?}: {error}"));
        assert_eq!(
            sorted(kept),
            rows(&[&[1], &[1], &[1], &[2], &[2]]),
            "{language:?}"
        );
    }
}

/// In the `WHERE` of a `WITH` that aggregates, a name the `WITH` does not return
/// is free: a subquery that binds it has a variable of its own, and one that only
/// reads it has nothing to read.
#[test]
fn a_condition_after_a_with_over_a_variable_that_is_gone() {
    let db = database();
    for (items, groups) in [
        ("n.v AS d", vec![2, 2, 3]),
        ("n AS m", vec![1; 7]),
        ("COUNT { MATCH (n)-[:R]->(y) } AS a", vec![2, 2, 3]),
    ] {
        let kept: Vec<Vec<Value>> = groups.iter().map(|c| vec![Value::Int64(*c)]).collect();
        for (condition, rows) in [
            ("COUNT { MATCH (n)-[:R]->(y) } > 0", Some(kept.clone())),
            ("EXISTS { MATCH (n)-[:R]->() }", Some(kept.clone())),
            ("COUNT { MATCH (n)-[:NONE]->(y) } > 0", Some(Vec::new())),
            ("c > 0 AND COUNT { MATCH (z:X) WHERE z.v = n.v } > 1", None),
            ("EXISTS { MATCH (z:X) WHERE z.v = n.v }", None),
        ] {
            let query =
                format!("MATCH (n:X) WITH {items}, count(*) AS c WHERE {condition} RETURN c");
            for language in [Gql, Cypher] {
                let result = language.run(&db, &query);
                match &rows {
                    Some(rows) => {
                        let result =
                            result.unwrap_or_else(|error| panic!("{language:?} {query}: {error}"));
                        assert_eq!(&sorted(result), rows, "{language:?} {query}");
                    }
                    None => {
                        let error = result.expect_err(&query).to_string();
                        assert!(
                            error.contains("WHERE has a subquery that reads 'n'"),
                            "{language:?} {query}: {error}"
                        );
                    }
                }
            }
        }
    }
}

/// A guard after an aggregation that has nothing to do with the rows can use the
/// name of a variable that is gone.
#[test]
fn a_guard_after_a_with_reuses_the_name_of_a_variable_that_is_gone() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:X {v: 1}), (:X {v: 1}), (:X {v: 2})")
        .unwrap();
    let rows = |row: &[i64]| -> Vec<Vec<Value>> {
        if row.is_empty() {
            return Vec::new();
        }
        vec![row.iter().copied().map(Value::Int64).collect()]
    };
    let guards: [(&str, &[i64], &[i64]); 4] = [
        (
            "WITH count(n) AS c WHERE NOT EXISTS { MATCH (n:Lock) } RETURN c",
            &[3],
            &[],
        ),
        (
            "WITH count(n) AS c WHERE EXISTS { MATCH (n:Lock) } RETURN c",
            &[],
            &[3],
        ),
        (
            "WITH n.v AS v, count(*) AS c WHERE COUNT { MATCH (n:Lock) } = 0 AND c > 1 RETURN v, c",
            &[1, 2],
            &[],
        ),
        (
            "WITH count(n) AS c WHERE c > 1 AND EXISTS { MATCH (n:Lock {k: 6}) } RETURN c",
            &[],
            &[3],
        ),
    ];
    for locked in [false, true] {
        if locked {
            db.execute("INSERT (:Lock {k: 6})").unwrap();
        }
        for (guard, open, with_lock) in guards {
            let query = format!("MATCH (n:X) {guard}");
            let expected = rows(if locked { with_lock } else { open });
            for language in [Gql, Cypher] {
                assert_eq!(
                    language.rows(&db, &query),
                    expected,
                    "{language:?} locked: {locked} {query}"
                );
            }
        }
    }
}

/// A count in a `VALUE` body is of its group, and null where the body has no row.
#[test]
fn a_count_in_a_value_body_keeps_its_group_by_skip_and_limit() {
    let db = database();
    let [all, own] = ["MATCH (z:X)", "MATCH (z:X) WHERE z.v = n.v"];
    for (start, end, expected) in [
        (all, "GROUP BY z.v ORDER BY c DESC LIMIT 1", Some(3)),
        (all, "GROUP BY z.v ORDER BY c LIMIT 1", Some(2)),
        (all, "GROUP BY z.v ORDER BY c DESC SKIP 1 LIMIT 1", Some(2)),
        (own, "GROUP BY z.v", Some(3)),
        ("MATCH (z:X) WHERE z.v = n.v + 9", "GROUP BY z.v", None),
        ("MATCH (z:X) WHERE z.v = n.v + 9", "", Some(0)),
        (all, "LIMIT 1", Some(7)),
        (own, "ORDER BY c LIMIT 1", Some(3)),
        (all, "SKIP 0", Some(7)),
        (all, "SKIP 1", None),
        (own, "SKIP 1", None),
        (all, "LIMIT 0", None),
        (own, "LIMIT 0", None),
    ] {
        for count in ["count(*)", "count(z)", "count(DISTINCT z.n)"] {
            let query = format!(
                "MATCH (n:X {{n: 1}}) RETURN VALUE {{ {start} RETURN {count} AS c {end} }} AS x"
            );
            let expected = expected.map_or(Value::Null, Value::Int64);
            assert_eq!(Gql.rows(&db, &query), [[expected]], "{query}");
        }
    }
}

/// A `VALUE` that is no plain count has no plan as a written value, in a `FOR`
/// list or for each item of a list: the error says so before anything is
/// written, and a `LET` before the clause gives the value.
#[test]
fn a_value_without_a_plan_in_its_place_is_refused_and_a_let_gives_it() {
    let written = "MATCH (n) WHERE n.c IS NOT NULL OR n:W RETURN n.c AS c";
    let grouped = "count(*) AS c GROUP BY z.v ORDER BY c DESC LIMIT 1";
    for (pattern, body, expected) in [
        ("(n)-[:S]->(z)", grouped, Value::Int64(1)),
        ("(n)-[:S]->(z)", "count(*) AS c LIMIT 0", Value::Null),
        ("(n)-[:S]->(z)", "count(*) AS c SKIP 1", Value::Null),
        ("(n)-[:S]->(z)", "max(z.v) AS c", Value::Int64(2)),
        ("(z:X)", grouped, Value::Int64(3)),
        ("(z:X)", "sum(z.n) AS c", Value::Int64(28)),
    ] {
        let value = format!("VALUE {{ MATCH {pattern} RETURN {body} }}");
        for clause in [
            format!("SET n.c = {value}"),
            format!("SET n = {{c: {value}}}"),
            format!("SET n += {{c: {value}}}"),
            format!("INSERT (:W {{c: {value}}})"),
            format!("MERGE (:W {{c: {value}}})"),
            format!("MERGE (w:W {{d: 1}}) ON CREATE SET w.c = {value}"),
            format!("INSERT (:W {{c: 1}}) SET n.c = {value}"),
            format!("FOR y IN [{value}] RETURN y"),
            format!("RETURN [i IN [1] | {value}] AS y"),
            format!("RETURN any(i IN [1] WHERE {value} = i) AS y"),
        ] {
            let db = database();
            let query = format!("MATCH (n:X {{n: 5}}) {clause}");
            let error = Gql.run(&db, &query).expect_err(&query).to_string();
            assert!(
                error.contains("a VALUE subquery is not supported here; compute it in a LET"),
                "{query}: {error}"
            );
            assert!(!error.contains("Internal error"), "{query}: {error}");
            assert_eq!(Gql.rows(&db, written).len(), 0, "{query}");
        }
        let db = database();
        let query = format!("MATCH (n:X {{n: 5}}) LET w = {value} INSERT (:W {{c: w}})");
        Gql.rows(&db, &query);
        assert_eq!(Gql.rows(&db, written), [[expected]], "{query}");
    }
}

/// A plain count of the edges of the row's node has a plan there, also with a
/// `SKIP` or a `LIMIT` that keeps its row.
#[test]
fn a_plain_count_as_a_written_value_keeps_its_plan() {
    for end in ["", "SKIP 0", "LIMIT 1", "SKIP 0 LIMIT 5"] {
        let db = database();
        let query = format!(
            "MATCH (n:X {{n: 5}}) SET n.c = VALUE {{ MATCH (n)-[:S]->(z) RETURN count(*) AS c {end} }}"
        );
        Gql.rows(&db, &query);
        let written = Gql.rows(&db, "MATCH (n:X) WHERE n.c IS NOT NULL RETURN n.c AS c");
        assert_eq!(written, [[Value::Int64(3)]], "{query}");
    }
}

/// A name a `VALUE` body gives a column of its own, and what then reads that
/// column, is no variable of the rows that has the same name.
#[test]
fn a_name_the_body_gives_itself_is_its_own() {
    let db = database();
    for (body, expected) in [
        ("MATCH (z:X) RETURN z.n AS n ORDER BY n DESC LIMIT 1", 7),
        ("MATCH (z:X) RETURN max(z.n) AS n ORDER BY n", 7),
        (
            "MATCH (z:X) RETURN count(*) AS n GROUP BY z.v ORDER BY n DESC LIMIT 1",
            3,
        ),
        (
            "MATCH (z:X) WHERE z.n = VALUE { MATCH (y:X) RETURN y.n AS n ORDER BY n LIMIT 1 } \
             RETURN z.n",
            1,
        ),
    ] {
        let query = format!(
            "MATCH (n:X) RETURN n.v AS v, count(*) AS c, VALUE {{ {body} }} AS x \
             GROUP BY n.v ORDER BY v"
        );
        let rows: Vec<Vec<Value>> = [(0, 2), (1, 3), (2, 2)]
            .map(|(v, c)| [v, c, expected].map(Value::Int64).to_vec())
            .to_vec();
        assert_eq!(Gql.rows(&db, &query), rows, "{query}");
    }
    // Below its alias the body reads the variable of the rows.
    let query = "MATCH (n:X) RETURN n.v AS v, count(*) AS c, \
                 VALUE { MATCH (n)-[:R]->(z) RETURN count(z) AS n } AS x GROUP BY n.v";
    let error = Gql.run(&db, query).expect_err(query).to_string();
    assert!(error.contains("reads n,"), "{query}: {error}");
}
