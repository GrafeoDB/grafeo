//! A read moved above a write (a sort, DISTINCT, a grouping or a CALL body) must hand the write
//! each row's value as the read produced it, not a value the same statement has since changed.
//!
//! The fault this guards against: a sort read a projected column late, one batch of rows at a time,
//! while the write behind it already ran, so rows past the first batch read the column as the write
//! had just changed it and stored the wrong value without an error. The node leaves the read under a
//! new name and its property under the old name, so the write has a node to change and a value to
//! read. Each case is checked against a written-out expected state, not against a reference query:
//! the statement and any reference would run on the same engine, so a fault that hit both would pass.
//!
//! The boundary is the 2,048-row execution batch (`DEFAULT_CHUNK_SIZE`), not storage chunking:
//! `grafeo_common::testing::with_chunk_caps` resizes storage sections and does not move it. Hence
//! 2,060 rows (1,030 per node). Sorted by `p.k` the rows group by node, so node `a` stays within
//! the first batch and node `b` crosses it; sorted by `i` both nodes have rows past the batch.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main moved_read_write_class::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

/// The node names (by `k`), the log rows and the merged `:M` ids a statement leaves.
type State = (Vec<Vec<Value>>, Vec<Vec<Value>>, Vec<Vec<Value>>);

/// Two nodes, each with a self-edge carrying its name.
fn fresh() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:P {name: 'a', k: 1}), (:P {name: 'b', k: 2})")
        .unwrap();
    db.execute("MATCH (p:P) INSERT (p)-[:R {w: p.name}]->(p)")
        .unwrap();
    db
}

/// The node names (by `k`), the log rows and the merged `:M` ids now in the database.
fn final_state(db: &GrafeoDB) -> State {
    let two = |query: &str| -> Vec<Vec<Value>> {
        db.execute(query)
            .unwrap_or_else(|error| panic!("{query}: {error}"))
            .rows()
            .iter()
            .map(|row| vec![row[0].clone(), row[1].clone()])
            .collect()
    };
    (
        two("MATCH (p:P) RETURN p.k AS k, p.name AS n ORDER BY k"),
        two("MATCH (l:Log) RETURN l.n AS n, count(*) AS c ORDER BY n"),
        two("MATCH (m:M) RETURN m.id AS id, count(*) AS c ORDER BY id"),
    )
}

/// Runs `statement` in `language` on a fresh graph and returns the state it leaves.
fn after(language: &str, statement: &str) -> State {
    let db = fresh();
    db.execute_language(statement, language, None)
        .unwrap_or_else(|error| panic!("{language} `{statement}`: {error}"));
    final_state(&db)
}

/// Node names `(k, name)`, a null name written as `None`.
fn names(rows: &[(i64, Option<&str>)]) -> Vec<Vec<Value>> {
    rows.iter()
        .map(|(k, n)| vec![Value::from(*k), n.map_or(Value::Null, Value::from)])
        .collect()
}

/// Rows of `(name, count)` for the logs or the merged ids.
fn counts(rows: &[(&str, i64)]) -> Vec<Vec<Value>> {
    rows.iter()
        .map(|(n, c)| vec![Value::from(*n), Value::from(*c)])
        .collect()
}

/// A write behind a read that a sort, DISTINCT, a grouping or a CALL body moved above it reads each
/// row as it was before the write, past the 2,048-row batch. Each form and each write is covered at
/// least once. The three cases that read the property under the variable's own name (`p.name AS p`)
/// and sort by `p.k` (the plain sort, the sort with a LIMIT, the INSERT that reads the late column)
/// are the ones the fault broke: on the buggy build node `b`, whose rows cross the batch, reads the
/// value the write had just stored. The rest guard the neighbouring forms and pass on both builds.
#[test]
fn a_write_behind_a_moved_read_takes_the_rows_as_they_were() {
    // (form label, language, statement, expected: node names, log counts, merged ids)
    let cases: [(&str, &str, &str, State); 10] = [
        (
            "sort reads the column late, set",
            "gql",
            "MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN p AS q, p.name AS nm, i AS i ORDER BY p.k \
             NEXT FILTER i >= 0 SET q.name = nm || '!'",
            (names(&[(1, Some("a!")), (2, Some("b!"))]), vec![], vec![]),
        ),
        (
            "sort with a limit reads the column late, set",
            "gql",
            "MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN p AS q, p.name AS nm, i AS i ORDER BY p.k \
             LIMIT 2059 NEXT FILTER i >= 0 SET q.name = nm || '!'",
            (names(&[(1, Some("a!")), (2, Some("b!"))]), vec![], vec![]),
        ),
        (
            "insert reads the column late, then set",
            "gql",
            "MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN p AS q, p.name AS nm, i AS i ORDER BY p.k \
             NEXT INSERT (:Log {n: nm, i: i}) SET q.name = 'z'",
            (
                names(&[(1, Some("z")), (2, Some("z"))]),
                counts(&[("a", 1030), ("b", 1030)]),
                vec![],
            ),
        ),
        (
            "gql sort, insert then set",
            "gql",
            "MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN p AS q, p.name AS nm, i AS i ORDER BY i \
             NEXT INSERT (:Log {n: nm, i: i}) SET q.name = 'z'",
            (
                names(&[(1, Some("z")), (2, Some("z"))]),
                counts(&[("a", 1030), ("b", 1030)]),
                vec![],
            ),
        ),
        (
            "gql distinct, insert then remove",
            "gql",
            "MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN DISTINCT p AS q, p.name AS nm, i AS i \
             ORDER BY i NEXT INSERT (:Log {n: nm, i: i}) REMOVE q.name",
            (
                names(&[(1, None), (2, None)]),
                counts(&[("a", 1030), ("b", 1030)]),
                vec![],
            ),
        ),
        (
            "gql grouped, merge then set",
            "gql",
            "MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN p AS q, p.name AS nm, i AS i, count(*) AS c \
             ORDER BY i NEXT MERGE (:M {id: nm}) SET q.name = 'z'",
            (
                names(&[(1, Some("z")), (2, Some("z"))]),
                vec![],
                counts(&[("a", 1), ("b", 1)]),
            ),
        ),
        (
            "gql call body, insert then delete",
            "gql",
            "CALL { MATCH (p:P) FOR i IN RANGE(1, 1030) RETURN p AS q, p.name AS nm, i AS i } \
             INSERT (:Log {n: nm, i: i}) DETACH DELETE q",
            (vec![], counts(&[("a", 1030), ("b", 1030)]), vec![]),
        ),
        (
            "cypher sort, set",
            "cypher",
            "MATCH (p:P) UNWIND range(1, 1030) AS i WITH p AS q, p.name AS nm, i ORDER BY i \
             SET q.name = nm + '!'",
            (names(&[(1, Some("a!")), (2, Some("b!"))]), vec![], vec![]),
        ),
        (
            "cypher distinct, create then set",
            "cypher",
            "MATCH (p:P) UNWIND range(1, 1030) AS i WITH DISTINCT p AS q, p.name AS nm, i \
             ORDER BY i CREATE (:Log {n: nm, i: i}) SET q.name = 'z'",
            (
                names(&[(1, Some("z")), (2, Some("z"))]),
                counts(&[("a", 1030), ("b", 1030)]),
                vec![],
            ),
        ),
        (
            "cypher grouped, create then delete",
            "cypher",
            "MATCH (p:P) UNWIND range(1, 1030) AS i WITH p AS q, p.name AS nm, i, count(*) AS c \
             ORDER BY i CREATE (:Log {n: nm, i: i}) DETACH DELETE q",
            (vec![], counts(&[("a", 1030), ("b", 1030)]), vec![]),
        ),
    ];
    let mut failures = Vec::new();
    for (label, language, statement, expected) in &cases {
        let got = after(language, statement);
        if &got != expected {
            failures.push(format!("`{label}`: got {got:?}, expected {expected:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} form(s) stored a value the statement had since changed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
