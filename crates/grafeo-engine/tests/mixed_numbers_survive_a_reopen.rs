//! A column that mixes a whole float from 2^53 on with an integer and a decimal
//! whose exact values are neighbours but whose nearest float is the same must,
//! after a close and a reopen, answer a cold `=`, `<`, `>`, `<=`, `>=` or `<>`
//! lookup on the first statement with the row-by-row answer, whatever order the
//! rows were written in.
//!
//! A query compares numbers of several kinds by their exact value (#907). The
//! bounds of a chunk in a file, its least and greatest value, order such a
//! decimal and the float by the float's text, which is part of the format. So
//! a decimal whose exact value is past the float can stand outside the bounds
//! of its own chunk. `share_a_large_float` in `rowgroup/column.rs` keeps the
//! range prune from skipping that chunk, and the lookup scans it.
//!
//! A gtest cannot reopen a file, so this is an engine test. The expected counts
//! are the exact-value answer (float 2^60 = 1152921504606846976 exactly; the
//! int is 2^60+1; the decimal 1152921504606847000 is 24 larger than the float
//! yet rounds to it), not taken from running the engine.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main mixed_numbers_survive_a_reopen::
//! ```

#![cfg(all(feature = "gql", feature = "grafeo-file", feature = "wal"))]

use std::path::Path;

use grafeo_engine::{Config, GrafeoDB};

/// Writes one node per value, in the order given, then closes so the next open
/// reads the chunk cold from its stored bounds.
fn seed(path: &Path, values: &[&str]) {
    let db = GrafeoDB::with_config(Config::persistent(path)).unwrap();
    for value in values {
        db.execute(&format!("INSERT (:N {{v: {value}}})")).unwrap();
    }
    db.close().unwrap();
}

/// Rows of `MATCH (n:N) WHERE n.v <op> <lit>` as the first statement after a
/// fresh reopen, so the bounds are read cold.
fn cold_count(path: &Path, op: &str, lit: &str) -> i64 {
    let db = GrafeoDB::open(path)
        .unwrap_or_else(|error| panic!("reopen refused for {op} {lit}: {error}"));
    let count = db
        .execute(&format!(
            "MATCH (n:N) WHERE n.v {op} {lit} RETURN count(n) AS c"
        ))
        .unwrap()
        .rows()[0][0]
        .as_int64()
        .unwrap();
    db.close().unwrap();
    count
}

/// The six orders of three rows; the stored bounds depend on the order, the
/// answer must not.
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// The operators checked for each probe, in the order of the oracle columns.
/// `<=` and `>=` end a range exactly on the probe, the boundary where a prune
/// decides whether the chunk is scanned; `<>` never prunes (it must stay a
/// scan) and pins that the count is still right.
const OPS: [&str; 6] = ["=", "<", ">", "<=", ">=", "<>"];

/// Checks every operator of `OPS` against `oracle` for every write order of
/// `trio`. `oracle[i]` holds the `OPS`-ordered counts when the probe is
/// `trio[i]`.
fn trio_reads_the_same_in_every_order(trio: [&str; 3], oracle: [[i64; 6]; 3]) {
    for order in ORDERS {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trio.grafeo");
        seed(&path, &[trio[order[0]], trio[order[1]], trio[order[2]]]);
        for (probe, counts) in oracle.iter().enumerate() {
            let lit = trio[probe];
            for (op, expected) in OPS.iter().zip(counts) {
                assert_eq!(
                    cold_count(&path, op, lit),
                    *expected,
                    "order {order:?}, {op} {lit}"
                );
            }
        }
    }
}

#[test]
fn a_float_int_decimal_trio_reads_the_same_in_every_row_order() {
    // 1.152921504606846976e18 = 2^60 exactly; the int is 2^60+1; the decimal is
    // above both. Exact order: float (...976) < int (...977) < decimal (...000).
    let trio = [
        "1.152921504606846976e18",
        "1152921504606846977",
        "1152921504606847000M",
    ];
    // Columns: =, <, >, <=, >=, <>.
    trio_reads_the_same_in_every_order(
        trio,
        [
            [1, 0, 2, 1, 3, 2], // float: least; nothing below; int and decimal above
            [1, 1, 1, 2, 2, 2], // int: middle
            [1, 2, 0, 3, 1, 2], // decimal: greatest; float and int below
        ],
    );
}

#[test]
fn a_negated_float_int_decimal_trio_reads_the_same_in_every_row_order() {
    // Negated, the order reverses: -decimal < -int < -float.
    let trio = [
        "-1.152921504606846976e18",
        "-1152921504606846977",
        "-1152921504606847000M",
    ];
    // Columns: =, <, >, <=, >=, <>.
    trio_reads_the_same_in_every_order(
        trio,
        [
            [1, 2, 0, 3, 1, 2], // -float is the greatest
            [1, 1, 1, 2, 2, 2], // -int in the middle
            [1, 0, 2, 1, 3, 2], // -decimal is the least
        ],
    );
}

/// A control: a column of plain integers has no float and decimal that tie at a
/// bound.
#[test]
fn a_plain_integer_column_is_unaffected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ints.grafeo");
    seed(&path, &["1", "5", "9"]);
    assert_eq!(cold_count(&path, "=", "5"), 1);
    assert_eq!(cold_count(&path, "<", "5"), 1);
    assert_eq!(cold_count(&path, ">", "5"), 1);
}
