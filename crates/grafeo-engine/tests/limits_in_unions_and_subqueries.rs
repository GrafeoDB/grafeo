//! A `LIMIT` above a union keeps one count across its branches: filled by the first branch, it
//! reads nothing of the second, a `SKIP` spans the boundary in branch order, and a `LIMIT`
//! inside a branch ends that branch only; a writing branch still writes every row. A subquery
//! runs once per outer row: its `LIMIT`, `ORDER BY ... LIMIT` and aggregate count that row's
//! rows only, an empty run gives what it gives alone, a division its `LIMIT` does not reach
//! never raises for any row, and it reads the statement's clock. Each side holds more rows than
//! a chunk, or several outer rows share one. GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main limits_in_unions_and_subqueries::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

use crate::errors_past_a_limit::{SIZES, in_chunks_of, shares_a_chunk, xfail};

const BOTH: &[&str] = &["gql", "cypher"];

/// The rows of each union branch.
const BRANCH: i64 = 3000;

/// The first `i` of the second branch.
const B_FROM: i64 = 10_000;

/// The outer rows that have neighbours, `0..WITH_NEIGHBOURS`.
const WITH_NEIGHBOURS: i64 = 50;

const UNION: &str = "CALL { MATCH (a:A) RETURN a.i AS i UNION ALL MATCH (b:B) RETURN b.i AS i }";

/// [`BRANCH`] `:A` rows (`i` from 0) and as many `:B` rows (`i` from [`B_FROM`]); `:P` rows
/// `0..WITH_NEIGHBOURS`, each with six `:H` neighbours `:Q` of `i` `10 * p + j`, the fourth (`j`
/// 3) of every fifth row with `v` 0, the others 1; and one `:P` row more without neighbours.
fn db() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!(
        "UNWIND range(0, {}) AS i INSERT (:A {{i: i}})",
        BRANCH - 1
    ))
    .unwrap();
    db.execute(&format!(
        "UNWIND range(0, {}) AS i INSERT (:B {{i: {B_FROM} + i}})",
        BRANCH - 1
    ))
    .unwrap();
    db.execute(&format!(
        "UNWIND range(0, {}) AS p INSERT (:P {{i: p}})",
        WITH_NEIGHBOURS - 1
    ))
    .unwrap();
    db.execute(
        "MATCH (x:P) UNWIND range(0, 5) AS j \
         INSERT (x)-[:H]->(:Q {i: x.i * 10 + j, v: CASE WHEN x.i % 5 = 0 AND j = 3 THEN 0 ELSE 1 END})",
    )
    .unwrap();
    db.execute(&format!("INSERT (:P {{i: {WITH_NEIGHBOURS}}})"))
        .unwrap();
    db
}

/// The first column of `query`'s rows, in the order returned.
fn ints(db: &GrafeoDB, language: &str, query: &str) -> Vec<i64> {
    db.execute_language(query, language, None)
        .unwrap_or_else(|error| panic!("{language} `{query}`: {error}"))
        .rows()
        .iter()
        .map(|row| row[0].as_int64().expect("an integer first"))
        .collect()
}

#[test]
fn a_limit_above_a_union_filled_by_the_first_branch_reads_nothing_of_the_second() {
    let db = db();
    for &language in BOTH {
        let query = format!("{UNION} RETURN i LIMIT 5");
        assert_eq!(
            ints(&db, language, &query),
            (0..5).collect::<Vec<_>>(),
            "{language}"
        );
        let scanned = |query: &str| {
            db.execute_language(query, language, None)
                .unwrap()
                .rows_scanned()
        };
        // Today a subquery runs to its end for each outer row, with a union in it or not.
        let needed = scanned("MATCH (a:A) RETURN a.i AS i LIMIT 5");
        xfail(
            "#435: a CALL subquery under a filled LIMIT reads no further",
            "fix in 0.6.7",
            scanned("CALL { MATCH (a:A) RETURN a.i AS i } RETURN i LIMIT 5"),
            needed,
            Some(BRANCH.unsigned_abs()),
        );
        xfail(
            "#435: a CALL subquery under a LIMIT its first union branch fills reads nothing of the second",
            "fix in 0.6.7",
            scanned(&query),
            needed,
            Some(2 * BRANCH.unsigned_abs()),
        );
    }
}

#[test]
fn a_skip_across_the_branch_boundary_and_a_limit_inside_a_branch_keep_branch_order() {
    let db = db();
    for &language in BOTH {
        let query = format!("{UNION} RETURN i SKIP {} LIMIT 4", BRANCH - 2);
        assert_eq!(
            ints(&db, language, &query),
            [BRANCH - 2, BRANCH - 1, B_FROM, B_FROM + 1],
            "{language} `{query}`"
        );
        let query = "CALL { MATCH (a:A) RETURN a.i AS i LIMIT 2 \
                     UNION ALL MATCH (b:B) RETURN b.i AS i LIMIT 2 } RETURN i";
        assert_eq!(
            ints(&db, language, query),
            [0, 1, B_FROM, B_FROM + 1],
            "{language} `{query}`"
        );
    }
}

#[test]
fn a_writing_branch_after_a_filled_limit_still_writes() {
    for &language in BOTH {
        let db = db();
        let query = "CALL { MATCH (a:A) RETURN a.i AS i \
                     UNION ALL MATCH (b:B) SET b.w = true RETURN b.i AS i } RETURN i LIMIT 5";
        assert_eq!(
            ints(&db, language, query),
            (0..5).collect::<Vec<_>>(),
            "{language}"
        );
        assert_eq!(
            ints(
                &db,
                "gql",
                "MATCH (b:B) WHERE b.w = true RETURN count(b) AS c"
            ),
            [BRANCH],
            "{language} `{query}`"
        );
    }
}

/// The division the subquery's `LIMIT` does not reach never raises, for any outer row.
#[test]
fn a_subquery_limit_filled_before_the_failing_row_ends_without_its_error() {
    let db = db();
    let query = "MATCH (p:P) CALL (p) { MATCH (p)-[:H]->(q) RETURN 10 / q.v AS r LIMIT 2 } \
                 RETURN p.i AS pi, r";
    let right = Ok(per_outer_row(
        |p| vec![vec![Value::Int64(p), Value::Int64(10)]; 2],
        &[],
    ));
    for size in SIZES {
        for &language in BOTH {
            let answer = in_chunks_of(size, || db.execute_language(query, language, None))
                .map(|result| sorted(result.rows().to_vec()))
                .map_err(|error| error.to_string());
            if shares_a_chunk(size, 3, 2) {
                xfail(
                    "#435: a subquery's LIMIT filled before the failing row ends without its error",
                    "fix in 0.6.7",
                    answer,
                    right.clone(),
                    Err("GRAFEO-Q006: division by zero: 10 / 0".to_string()),
                );
            } else {
                assert_eq!(answer, right, "{language} in chunks of {size:?}");
            }
        }
    }
}

/// Rows sorted by how they print, for answers without an order.
fn sorted(mut rows: Vec<Vec<Value>>) -> Vec<Vec<Value>> {
    rows.sort_by_key(|row| format!("{row:?}"));
    rows
}

/// Per outer row with neighbours `p`, the rows `per_row(p)` gives; then `alone` for the row
/// without neighbours.
fn per_outer_row(per_row: impl Fn(i64) -> Vec<Vec<Value>>, alone: &[Value]) -> Vec<Vec<Value>> {
    let mut rows: Vec<Vec<Value>> = (0..WITH_NEIGHBOURS).flat_map(per_row).collect();
    if !alone.is_empty() {
        rows.push(alone.to_vec());
    }
    sorted(rows)
}

#[test]
fn a_subquery_runs_once_per_outer_row() {
    let db = db();
    let int = Value::Int64;
    let cases: [(&[&str], &str, Vec<Vec<Value>>); 5] = [
        (
            BOTH,
            "MATCH (p:P) CALL (p) { MATCH (p)-[:H]->(q) RETURN q.i AS qi ORDER BY qi DESC LIMIT 2 } \
             RETURN p.i AS pi, qi",
            per_outer_row(
                |p| vec![vec![int(p), int(10 * p + 5)], vec![int(p), int(10 * p + 4)]],
                &[],
            ),
        ),
        (
            BOTH,
            "MATCH (p:P) CALL (p) { MATCH (p)-[:H]->(q) RETURN count(q) AS c } RETURN p.i AS pi, c",
            per_outer_row(
                |p| vec![vec![int(p), int(6)]],
                &[int(WITH_NEIGHBOURS), int(0)],
            ),
        ),
        (
            BOTH,
            "MATCH (p:P) WHERE EXISTS { MATCH (p)-[:H]->(q) WHERE q.v = 0 } RETURN p.i AS pi",
            sorted(
                (0..WITH_NEIGHBOURS)
                    .filter(|p| p % 5 == 0)
                    .map(|p| vec![int(p)])
                    .collect(),
            ),
        ),
        (
            &["gql"],
            "MATCH (p:P) RETURN p.i AS pi, \
             VALUE { MATCH (p)-[:H]->(q) RETURN q.i ORDER BY q.i DESC LIMIT 1 } AS top",
            per_outer_row(
                |p| vec![vec![int(p), int(10 * p + 5)]],
                &[int(WITH_NEIGHBOURS), Value::Null],
            ),
        ),
        (
            &["cypher"],
            "MATCH (p:P) RETURN p.i AS pi, size([(p)-[:H]->(q) | q.i]) AS c",
            per_outer_row(
                |p| vec![vec![int(p), int(6)]],
                &[int(WITH_NEIGHBOURS), int(0)],
            ),
        ),
    ];
    let mut failures = Vec::new();
    for (languages, query, expected) in &cases {
        for &language in *languages {
            match db.execute_language(query, language, None) {
                Ok(result) if sorted(result.rows().to_vec()) == *expected => {}
                Ok(result) => failures.push(format!(
                    "{language} `{query}` answers {} rows, not the {} expected",
                    result.row_count(),
                    expected.len()
                )),
                Err(error) => failures.push(format!("{language} `{query}` fails: {error}")),
            }
        }
    }
    for &language in BOTH {
        let query =
            "MATCH (p:P) CALL (p) { MATCH (p)-[:H]->(q) RETURN 10 / q.v AS r } RETURN p.i AS pi, r";
        match db.execute_language(query, language, None) {
            Err(error) if error.to_string().contains("division by zero") => {}
            other => failures.push(format!(
                "{language} `{query}` gives {:?}, not the division by zero",
                other.map(|result| result.row_count())
            )),
        }
        let query = "UNWIND range(1, 3000) AS i CALL { RETURN localdatetime() AS t } \
                     RETURN count(DISTINCT t) AS c";
        let instants = ints(&db, language, query);
        if instants != [1] {
            failures.push(format!("{language} `{query}` reads {instants:?} instants"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
