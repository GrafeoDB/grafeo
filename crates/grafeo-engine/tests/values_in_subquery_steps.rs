//! A name in a statement may hold something other than a node or an edge (`UNWIND [a, item] AS x`).
//! A subquery that reads it as a node runs the kind check (`ElementCheckOperator`, 22G12) on the
//! rows it runs for. When two or more subqueries over their own names run as a chain of steps over
//! one row stream, a check sits inside a step, and the value a step refuses is the one the step
//! before it kept: a filter of an `EXISTS` on one name, a `NOT EXISTS` over an empty relation on a
//! second, and an `EXISTS` on a third leaves two of them as hash semi-joins in a chain, each over
//! the rows the one before keeps; two `COUNT` subqueries each lift to a correlated `Apply` run as a
//! step. The chain reads its input a chunk at a time, so every row of a later chunk must still
//! reach the subqueries: the rows a statement returns may not depend on the chunk size. A single
//! `EXISTS` alone is checked inline instead, a third route that the chain does not cover. A `null`
//! item matches nothing and keeps its row out without an error; an integer item is refused (22G12),
//! which both shows the check is in the plan and pins the refusal. GQL and Cypher.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main values_in_subquery_steps::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use crate::errors_past_a_limit::{SIZES, in_chunks_of, run};
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::profile::OperatorProfile;

const LANGUAGES: [&str; 2] = ["gql", "cypher"];

/// Two `:F` chains, an isolated node, and a `:G` edge out of `b` and of `c`, so the outer match
/// gives seven rows (several chunks at sizes 1, 2 and 3). `b` (`k` 2) and `c` (`k` 3) are the only
/// nodes with an incoming `:F`, an outgoing `:F` and an outgoing `:G` edge all three.
fn graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (a:P {k: 1})-[:F]->(b:P {k: 2})-[:F]->(c:P {k: 3})-[:F]->(d:P {k: 4}), \
         (b)-[:G]->(c), (c)-[:G]->(d), (e:P {k: 5})-[:F]->(f:P {k: 6}), (:P {k: 7})",
    )
    .unwrap();
    db
}

/// The operators of a profile, each before the ones it reads from.
fn names(node: &OperatorProfile) -> Vec<String> {
    std::iter::once(node.operator.clone())
        .chain(node.children.iter().flat_map(names))
        .collect()
}

/// The operator names of `PROFILE query` in GQL (the physical route is language independent).
fn profile_names(db: &GrafeoDB, query: &str) -> Vec<String> {
    let result = db
        .execute_language(&format!("PROFILE {query}"), "gql", None)
        .unwrap();
    names(&result.profile.expect("PROFILE gives a profile").root)
}

/// The same rows at every chunk size (no row of a later chunk is lost), and an integer item refused
/// with 22G12 in the same plan (the check runs there). `survive` is the query with a `null` item,
/// `refused` with an integer; `expected` is the surviving `k`s in order.
fn rows_through(db: &GrafeoDB, survive: &str, refused: &str, expected: &[i64]) {
    for language in LANGUAGES {
        for size in SIZES {
            assert_eq!(
                in_chunks_of(size, || run(db, language, survive)),
                Ok(expected.to_vec()),
                "{language} in chunks of {size:?}"
            );
        }
        assert_eq!(
            run(db, language, refused),
            Err("22G12".to_string()),
            "{language}: an integer where a node belongs is refused"
        );
    }
}

/// An `EXISTS` on `x`, a `NOT EXISTS` over an empty relation on `y`, and an `EXISTS` on `a` in one
/// filter: two of the three stay as hash semi-joins run as a chain of steps, each with its kind
/// check. The integer is in `y`, which a later step checks: the step before it keeps the row, and
/// the empty relation leaves nothing on the join's build side, so only the step's own check refuses
/// it. The chain must read every chunk.
#[test]
fn values_across_semi_join_steps_read_every_row() {
    let db = graph();
    let survive = "MATCH (a:P) UNWIND [a, null] AS x UNWIND [a, null] AS y WITH a, x, y \
                   WHERE EXISTS { MATCH (x)-[:F]->() } \
                   AND NOT EXISTS { MATCH ()-[:NONE]->(y) } \
                   AND EXISTS { MATCH (a)-[:G]->() } \
                   RETURN a.k AS k ORDER BY k";
    let refused = survive.replace("[a, null] AS y", "[a, 1] AS y");
    let plan = profile_names(&db, survive);
    assert!(
        plan.iter().any(|n| n == "Steps") && !plan.iter().any(|n| n == "DelimScan"),
        "expected a chain of steps, got:\n{plan:?}"
    );
    rows_through(&db, survive, &refused, &[2, 2, 3, 3]);
}

/// Two `COUNT` subqueries, one on `x` and one on `y`, each lift to a correlated `Apply` run as a
/// step over one row stream (two steps, a chain), with its kind check on the step's rows. A chain
/// through `Apply`, not the hash semi-joins of the filter above. The integer is in `y`, checked by
/// the second step. The chain must read every chunk. The lifted chain does not surface as `Steps`
/// in `PROFILE`, so only its rows are pinned here (they are not a `DelimScan`, the other way two
/// subqueries may run).
#[test]
fn values_across_apply_steps_read_every_row() {
    let db = graph();
    let survive = "MATCH (a:P) UNWIND [a, null] AS x UNWIND [a, null] AS y WITH a, x, y \
                   WHERE COUNT { MATCH (x)-[:F]->(m) WHERE m.k > 0 } > 0 \
                   AND COUNT { MATCH (p)-[:F]->(y) WHERE y.k = 99 } = 0 \
                   RETURN a.k AS k ORDER BY k";
    let refused = survive.replace("[a, null] AS y", "[a, 1] AS y");
    let plan = profile_names(&db, survive);
    assert!(
        !plan.iter().any(|n| n == "DelimScan"),
        "expected a per-row chain, not a delim join, got:\n{plan:?}"
    );
    rows_through(&db, survive, &refused, &[1, 1, 2, 2, 3, 3, 5, 5]);
}

/// A single `EXISTS` alone is checked inline, not as a step and not as a hash semi-join: neither
/// `Steps` nor `HashJoin`. This pins the third route the chain does not cover.
#[test]
fn one_exists_is_checked_inline() {
    let db = graph();
    let survive = "MATCH (a:P) UNWIND [a, null] AS x WITH a, x \
                   WHERE EXISTS { MATCH (x)-[:F]->() } \
                   RETURN a.k AS k ORDER BY k";
    let refused = survive.replace("[a, null]", "[a, 1]");
    let plan = profile_names(&db, survive);
    assert!(
        !plan.iter().any(|n| n == "Steps" || n == "HashJoin"),
        "expected an inline check, not a chain or a semi-join, got:\n{plan:?}"
    );
    rows_through(&db, survive, &refused, &[1, 2, 3, 5]);
}

/// A repeated part of a path pattern whose condition holds two subqueries over the part's own names
/// (`u` and `v`): the condition runs for each repeat, so the rows a statement returns may not
/// depend on the chunk size. Only `a` (`k` 2) starts a step `(u)-[:F]->(v)` whose `u` has an
/// outgoing `:G` and whose `v` has an outgoing `:F`. The names of a repeated part are always nodes,
/// so this reads every chunk without an integer to refuse. GQL only: Cypher has no repeated part in
/// parentheses.
#[test]
fn a_repeated_pattern_with_two_subqueries_reads_every_row() {
    let db = graph();
    let query = "MATCH (a:P) MATCH (a) \
                 ((u)-[:F]->(v) WHERE EXISTS { MATCH (u)-[:G]->() } \
                                AND EXISTS { MATCH (v)-[:F]->() }){1,3} (z) \
                 RETURN a.k AS k ORDER BY k";
    for size in SIZES {
        assert_eq!(
            in_chunks_of(size, || run(&db, "gql", query)),
            Ok(vec![2]),
            "gql in chunks of {size:?}"
        );
    }
}
