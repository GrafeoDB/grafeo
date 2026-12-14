//! Results of more than 65,535 rows out of a grouping or a sort, cut by a
//! `LIMIT`, `SKIP`, `DISTINCT` or `WHERE` after it, on a database without
//! memory limits (a breaker hands on its whole output at once); and the rows
//! of a key scan and of a top-k under a `DISTINCT` and a second filter, end
//! to end. A push filter or distinct over a chunk that keeps only some of its
//! rows is covered by grafeo-core's `execution::large_chunk_tests`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main large_results::
//! ```

#![cfg(feature = "gql")]

use std::collections::BTreeSet;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// The query's rows, its integer columns.
fn integers(db: &GrafeoDB, query: &str) -> Vec<Vec<i64>> {
    db.execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| match value {
                    Value::Int64(value) => *value,
                    other => panic!("{query}: an integer, got {other:?}"),
                })
                .collect()
        })
        .collect()
}

/// 90,000 groups (keys 1 to 10,000 twice, the others once) cut by a LIMIT
/// above 65,535 give that many groups, each once with its count.
#[test]
fn a_grouped_result_past_65535_rows_takes_its_limit() {
    let db = GrafeoDB::new_in_memory();
    let rows = integers(
        &db,
        "UNWIND range(1, 100000) AS i RETURN i % 90000 AS k, count(*) AS c LIMIT 70000",
    );
    assert_eq!(rows.len(), 70_000);
    let keys: BTreeSet<i64> = rows.iter().map(|row| row[0]).collect();
    assert_eq!(keys.len(), 70_000, "each group once");
    for row in &rows {
        let want = if (1..=10_000).contains(&row[0]) { 2 } else { 1 };
        assert_eq!(row[1], want, "the count of {}", row[0]);
    }
}

/// The same groups cut by a SKIP, and by a SKIP with a LIMIT, past 65,535
/// rows: what is left of the 90,000.
#[test]
fn a_grouped_result_past_65535_rows_takes_its_skip() {
    let db = GrafeoDB::new_in_memory();
    let grouped = "UNWIND range(1, 100000) AS i RETURN i % 90000 AS k, count(*) AS c";
    assert_eq!(
        integers(&db, &format!("{grouped} SKIP 70000")).len(),
        20_000
    );
    assert_eq!(
        integers(&db, &format!("{grouped} SKIP 70000 LIMIT 5")).len(),
        5
    );
}

/// A sorted result of 200,000 rows cut by a LIMIT, a SKIP, a DISTINCT and a
/// WHERE after the sort gives the rows of the sorted order.
#[test]
fn a_sorted_result_past_65535_rows_is_cut_in_its_order() {
    let db = GrafeoDB::new_in_memory();
    let sorted = "UNWIND range(1, 200000) AS i WITH i % 100000 AS k ORDER BY k";
    let column = |rows: Vec<Vec<i64>>| rows.into_iter().map(|row| row[0]).collect::<Vec<_>>();
    assert_eq!(
        column(integers(&db, &format!("{sorted} RETURN k SKIP 199995"))),
        vec![99_997, 99_998, 99_998, 99_999, 99_999]
    );
    assert_eq!(
        column(integers(&db, &format!("{sorted} RETURN k LIMIT 70000"))),
        (0..35_000).flat_map(|k| [k, k]).collect::<Vec<_>>()
    );
    assert_eq!(
        column(integers(&db, &format!("{sorted} RETURN DISTINCT k"))),
        (0..100_000).collect::<Vec<_>>()
    );
    assert_eq!(
        column(integers(
            &db,
            &format!("{sorted} WHERE k >= 99998 RETURN k")
        )),
        vec![99_998, 99_998, 99_999, 99_999]
    );
}

/// A scan that reads a key's column, with the rest of its WHERE checked row
/// by row, under a DISTINCT and under a second filter gives the rows the
/// whole WHERE keeps.
#[test]
fn a_key_scan_under_a_distinct_or_a_filter_keeps_its_rows() {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(0, 4999) AS i INSERT (:Person {team: 1, n: i})")
        .unwrap();
    let scan = "MATCH (p:Person) WHERE p.team = 1 AND p.n % 3 <> 0";
    let distinct = db
        .execute(&format!("{scan} RETURN DISTINCT p"))
        .unwrap()
        .rows()
        .len();
    assert_eq!(distinct, (0..5000).filter(|n| n % 3 != 0).count());
    let mut filtered: Vec<i64> = integers(
        &db,
        &format!("{scan} WITH p WHERE p.n % 2 = 0 RETURN p.n AS n"),
    )
    .into_iter()
    .map(|row| row[0])
    .collect();
    filtered.sort_unstable();
    assert_eq!(
        filtered,
        (0..5000)
            .filter(|n| n % 3 != 0 && n % 2 == 0)
            .collect::<Vec<_>>()
    );
}

/// A top-k (ORDER BY with a LIMIT) under a DISTINCT and under a second
/// filter gives its rows in its order.
#[test]
fn a_top_k_under_a_distinct_or_a_filter_keeps_its_rows() {
    let db = GrafeoDB::new_in_memory();
    let top = "UNWIND range(1, 5000) AS i WITH i ORDER BY i DESC LIMIT 3000";
    let column = |rows: Vec<Vec<i64>>| rows.into_iter().map(|row| row[0]).collect::<Vec<_>>();
    assert_eq!(
        column(integers(&db, &format!("{top} RETURN DISTINCT i"))),
        (2001..=5000).rev().collect::<Vec<_>>()
    );
    assert_eq!(
        column(integers(
            &db,
            &format!("{top} WITH i WHERE i % 2 = 0 RETURN i")
        )),
        (2001..=5000)
            .rev()
            .filter(|i| i % 2 == 0)
            .collect::<Vec<_>>()
    );
}
