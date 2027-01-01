//! A per-row guard keeps its rows away from what it guards in every clause, not only in
//! `WHERE`: `CASE`, `coalesce`, `AND` and `OR` evaluate a branch only on the rows that reach
//! it, in `RETURN` and `WITH` items, list comprehensions, quantifiers, `reduce`, `UNWIND`
//! lists, `ORDER BY` keys, grouping keys, aggregate arguments and `SET` values. The data holds
//! more rows than a chunk, with the guarded rows inside chunks, and each answer is checked
//! against the values worked out row by row, in GQL and in Cypher. A division that a run row by
//! row reaches before its guard raises: a conjunct before the one that guards it, a `WHEN`
//! condition, and a quantifier's item after the one that decides it (every item is evaluated).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main guards_outside_where::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::BTreeMap;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

const ROWS: i64 = 5000;

/// `v` of row `i`: 0 on rows 500, 1500, 2500 and so on, 1 to 7 on the others. A row whose `v`
/// is 0 also has `x`, equal to its `i`.
fn v_of(i: i64) -> i64 {
    if i % 1000 == 500 { 0 } else { 1 + i % 7 }
}

fn db() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!(
        "UNWIND range(0, {}) AS i \
         INSERT (:R {{i: i, v: CASE WHEN i % 1000 = 500 THEN 0 ELSE 1 + i % 7 END}})",
        ROWS - 1
    ))
    .unwrap();
    db.execute("MATCH (n:R) WHERE n.v = 0 SET n.x = n.i")
        .unwrap();
    db
}

/// The guarded expressions, over `{v}` (the divisor) and `{x}`, with the value each gives for a
/// row's `i` and `v`.
const FORMS: [(&str, fn(i64, i64) -> Value); 5] = [
    ("CASE WHEN {v} = 0 THEN 0 ELSE 10 / {v} END", |_, v| {
        Value::Int64(if v == 0 { 0 } else { 10 / v })
    }),
    ("CASE {v} WHEN 0 THEN -1 ELSE 10 % {v} END", |_, v| {
        Value::Int64(if v == 0 { -1 } else { 10 % v })
    }),
    ("coalesce({x}, 10 / {v})", |i, v| {
        Value::Int64(if v == 0 { i } else { 10 / v })
    }),
    ("{v} <> 0 AND 10 / {v} > 1", |_, v| {
        Value::Bool(v != 0 && 10 / v > 1)
    }),
    ("{v} = 0 OR 10 / {v} > 1", |_, v| {
        Value::Bool(v == 0 || 10 / v > 1)
    }),
];

/// What a query gives, as the checks compare it.
#[derive(Debug, PartialEq)]
enum Seen {
    /// `(i, x)` rows, sorted by `i`.
    ByRow(Vec<(i64, Value)>),
    /// The `i` of each row, in the order returned.
    Order(Vec<i64>),
    /// The values, sorted by how they print.
    Values(Vec<String>),
}

fn int(value: &Value) -> i64 {
    value
        .as_int64()
        .unwrap_or_else(|| panic!("an integer, not {value:?}"))
}

fn by_row(rows: &[Vec<Value>]) -> Seen {
    let mut rows: Vec<(i64, Value)> = rows
        .iter()
        .map(|row| (int(&row[0]), row[1].clone()))
        .collect();
    rows.sort_by_key(|(i, _)| *i);
    Seen::ByRow(rows)
}

fn sorted(values: impl Iterator<Item = String>) -> Seen {
    let mut values: Vec<String> = values.collect();
    values.sort();
    Seen::Values(values)
}

/// An order key for the values the forms give: integers by value, `false` before `true`.
fn key(value: &Value) -> i64 {
    match value {
        Value::Bool(flag) => i64::from(*flag),
        other => int(other),
    }
}

/// A clause position: the query with the guard in it (`{e}` on `n`, `{w}` on a comprehension's,
/// quantifier's or `reduce`'s `w`), what it must give from the form's values row by row
/// (`(i, value)` in `i` order), and how its rows read.
struct Position {
    name: &'static str,
    query: &'static str,
    expected: fn(&[(i64, Value)]) -> Seen,
    seen: fn(&[Vec<Value>]) -> Seen,
}

const POSITIONS: [Position; 9] = [
    Position {
        name: "a RETURN item",
        query: "MATCH (n:R) RETURN n.i AS i, {e} AS x",
        expected: |values| Seen::ByRow(values.to_vec()),
        seen: by_row,
    },
    Position {
        name: "a WITH item",
        query: "MATCH (n:R) WITH n.i AS i, {e} AS x RETURN i, x",
        expected: |values| Seen::ByRow(values.to_vec()),
        seen: by_row,
    },
    Position {
        name: "a list comprehension",
        query: "MATCH (n:R) RETURN n.i AS i, [w IN [n.v] | {w}] AS x",
        expected: |values| {
            Seen::ByRow(
                values
                    .iter()
                    .map(|(i, value)| (*i, Value::List(vec![value.clone()].into())))
                    .collect(),
            )
        },
        seen: by_row,
    },
    Position {
        name: "a quantifier",
        query: "MATCH (n:R) RETURN n.i AS i, any(w IN [n.v] WHERE ({w}) IS NOT NULL) AS x",
        expected: |values| {
            Seen::ByRow(
                values
                    .iter()
                    .map(|(i, _)| (*i, Value::Bool(true)))
                    .collect(),
            )
        },
        seen: by_row,
    },
    Position {
        name: "a reduce step",
        query: "MATCH (n:R) RETURN n.i AS i, reduce(a = 0, w IN [n.v] | {w}) AS x",
        expected: |values| Seen::ByRow(values.to_vec()),
        seen: by_row,
    },
    Position {
        name: "an UNWIND list",
        query: "MATCH (n:R) UNWIND [{e}] AS x RETURN n.i AS i, x",
        expected: |values| Seen::ByRow(values.to_vec()),
        seen: by_row,
    },
    Position {
        name: "an ORDER BY key",
        query: "MATCH (n:R) RETURN n.i AS i ORDER BY {e}, n.i",
        expected: |values| {
            let mut order: Vec<(i64, i64)> =
                values.iter().map(|(i, value)| (key(value), *i)).collect();
            order.sort_unstable();
            Seen::Order(order.into_iter().map(|(_, i)| i).collect())
        },
        seen: |rows| Seen::Order(rows.iter().map(|row| int(&row[0])).collect()),
    },
    Position {
        name: "a grouping key",
        query: "MATCH (n:R) RETURN {e} AS g, count(n) AS c",
        expected: |values| {
            let mut counts = BTreeMap::<String, i64>::new();
            for (_, value) in values {
                *counts.entry(format!("{value:?}")).or_default() += 1;
            }
            sorted(
                counts
                    .into_iter()
                    .map(|(value, count)| format!("{value} {count}")),
            )
        },
        seen: |rows| {
            sorted(
                rows.iter()
                    .map(|row| format!("{:?} {}", row[0], int(&row[1]))),
            )
        },
    },
    Position {
        name: "an aggregate argument",
        query: "MATCH (n:R) RETURN collect({e}) AS l",
        expected: |values| sorted(values.iter().map(|(_, value)| format!("{value:?}"))),
        seen: |rows| match &rows[0][0] {
            Value::List(items) => sorted(items.iter().map(|value| format!("{value:?}"))),
            other => panic!("a list, not {other:?}"),
        },
    },
];

/// The form's values row by row, `(i, value)` in `i` order.
fn values_of(value_of: fn(i64, i64) -> Value) -> Vec<(i64, Value)> {
    (0..ROWS).map(|i| (i, value_of(i, v_of(i)))).collect()
}

#[test]
fn a_guard_outside_where_keeps_its_rows_from_the_division() {
    let db = db();
    let mut failures = Vec::new();
    for (form, value_of) in FORMS {
        let values = values_of(value_of);
        let on_n = form.replace("{v}", "n.v").replace("{x}", "n.x");
        let on_w = form.replace("{v}", "w").replace("{x}", "n.x");
        for position in &POSITIONS {
            let query = position.query.replace("{e}", &on_n).replace("{w}", &on_w);
            for language in ["gql", "cypher"] {
                let place = format!("{language}, {}: `{query}`", position.name);
                match db.execute_language(&query, language, None) {
                    Ok(result)
                        if (position.seen)(result.rows()) == (position.expected)(&values) => {}
                    Ok(_) => failures.push(format!("{place} answers wrongly")),
                    Err(error) => failures.push(format!("{place} fails: {error}")),
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A guarded `SET` value writes, row by row, what the guard gives.
#[test]
fn a_guarded_set_value_writes_each_row() {
    let db = db();
    let mut failures = Vec::new();
    for (form, value_of) in FORMS {
        let expected = Seen::ByRow(values_of(value_of));
        let value = form.replace("{v}", "n.v").replace("{x}", "n.x");
        for language in ["gql", "cypher"] {
            let set = format!("MATCH (n:R) SET n.y = {value}");
            if let Err(error) = db.execute_language(&set, language, None) {
                failures.push(format!("{language}: `{set}` fails: {error}"));
                continue;
            }
            let written = db.execute("MATCH (n:R) RETURN n.i AS i, n.y AS y").unwrap();
            if by_row(written.rows()) != expected {
                failures.push(format!("{language}: `{set}` writes wrongly"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// A division reached before its guard raises, row by row as in a chunk: the guard is not moved
/// in front of a conjunct that can raise, a `WHEN` condition is evaluated on every row that
/// reaches it, and a quantifier evaluates every item.
#[test]
fn a_division_before_its_guard_raises() {
    let db = db();
    let mut failures = Vec::new();
    for query in [
        "MATCH (n:R) WHERE n.i > 1 AND 10 / n.v > 1 AND n.v <> 0 RETURN n.i AS i",
        "MATCH (n:R) RETURN n.i AS i, CASE WHEN 10 / n.v > 1 THEN 1 WHEN n.v = 0 THEN 0 END AS x",
        "MATCH (n:R) RETURN n.i AS i, any(w IN [1, n.v] WHERE 10 / w > 0) AS x",
    ] {
        for language in ["gql", "cypher"] {
            match db.execute_language(query, language, None) {
                Err(error) if error.to_string().contains("division by zero") => {}
                Err(error) => failures.push(format!("{language}: `{query}` fails with {error}")),
                Ok(result) => failures.push(format!(
                    "{language}: `{query}` answers {} rows",
                    result.row_count()
                )),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
