//! A write below a `LIMIT` writes every row it matches, not only the rows the `LIMIT` returns:
//! `SET`, `DELETE`, `INSERT` (`CREATE` in Cypher) and `MERGE`, each over more rows than a chunk,
//! return one row and leave the graph the write leaves without the `LIMIT`. GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main writes_below_a_limit::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_engine::GrafeoDB;

const ROWS: i64 = 5000;

/// [`ROWS`] `:R` nodes, `i` from 0.
fn db() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(&format!(
        "UNWIND range(0, {}) AS i INSERT (:R {{i: i}})",
        ROWS - 1
    ))
    .unwrap();
    db
}

/// A write with `LIMIT 1` above it, the languages it runs in, the query that counts what it
/// leaves, and that count.
struct Write {
    languages: &'static [&'static str],
    write: &'static str,
    check: &'static str,
    expected: i64,
}

const BOTH: &[&str] = &["gql", "cypher"];

const WRITES: [Write; 6] = [
    Write {
        languages: BOTH,
        write: "MATCH (n:R) SET n.y = n.i RETURN n.i AS i LIMIT 1",
        check: "MATCH (n:R) WHERE n.y = n.i RETURN count(n) AS c",
        expected: ROWS,
    },
    Write {
        languages: BOTH,
        write: "MATCH (n:R) WHERE n.i % 2 = 0 WITH n, n.i AS i DETACH DELETE n RETURN i LIMIT 1",
        check: "MATCH (n:R) RETURN count(n) AS c",
        expected: ROWS / 2,
    },
    Write {
        languages: &["gql"],
        write: "MATCH (n:R) INSERT (:C {i: n.i}) RETURN n.i AS i LIMIT 1",
        check: "MATCH (c:C) RETURN count(c) AS c",
        expected: ROWS,
    },
    Write {
        languages: &["cypher"],
        write: "MATCH (n:R) CREATE (:C {i: n.i}) RETURN n.i AS i LIMIT 1",
        check: "MATCH (c:C) RETURN count(c) AS c",
        expected: ROWS,
    },
    Write {
        languages: BOTH,
        write: "MATCH (n:R) MERGE (m:M {k: n.i % 100}) RETURN n.i AS i LIMIT 1",
        check: "MATCH (m:M) RETURN count(m) AS c",
        expected: 100,
    },
    Write {
        languages: BOTH,
        write: "MATCH (n:R) WHERE n.i >= 10 SET n.late = true RETURN n.i AS i LIMIT 1",
        check: "MATCH (n:R) WHERE n.late = true RETURN count(n) AS c",
        expected: ROWS - 10,
    },
];

#[test]
fn a_write_below_a_limit_writes_every_matched_row() {
    let mut failures = Vec::new();
    for Write {
        languages,
        write,
        check,
        expected,
    } in WRITES
    {
        for &language in languages {
            let db = db();
            match db.execute_language(write, language, None) {
                Ok(result) if result.row_count() == 1 => {}
                Ok(result) => failures.push(format!(
                    "{language} `{write}` returns {} rows",
                    result.row_count()
                )),
                Err(error) => {
                    failures.push(format!("{language} `{write}` fails: {error}"));
                    continue;
                }
            }
            let left = db.execute(check).unwrap().rows()[0][0].as_int64();
            if left != Some(expected) {
                failures.push(format!(
                    "{language} `{write}` leaves {left:?}, not {expected}"
                ));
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
