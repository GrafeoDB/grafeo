//! Zone-map pruning: skip a filter's input when statistics prove nothing can
//! match, but only when the statistics describe what the variable is bound to.
//!
//! Node statistics used to be applied to edge and map variables that shared a
//! property key with nodes, silently returning no rows. The spec cases in
//! `tests/spec/lpg/cypher/regression.gtest` cover the wrong-result side; these
//! tests pin that pruning still happens where it is valid.
//!
//! ```bash
//! cargo test -p grafeo-engine --features full --test main zone_map_pruning::
//! ```

#![allow(missing_docs)]

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;

fn db() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.session()
        .execute_cypher("CREATE (:N {id: 'a', w: 1})-[:T {id: 'e1', w: 50}]->(:N {id: 'b', w: 2})")
        .unwrap();
    db
}

fn profile(db: &GrafeoDB, query: &str) -> String {
    let result = db
        .session()
        .execute_cypher(&format!("PROFILE {query}"))
        .unwrap();
    match &result.rows()[0][0] {
        Value::String(text) => text.to_string(),
        other => panic!("expected a profile string, got {other:?}"),
    }
}

/// Whether a filter was replaced by an empty result: the pruned filter shows as
/// `Empty (<predicate>)`; `Empty ()` is the single-row source of UNWIND.
fn pruned(plan: &str) -> bool {
    plan.lines().any(|line| {
        let line = line.trim_start();
        line.starts_with("Empty (") && !line.starts_with("Empty ()")
    })
}

#[test]
fn node_statistics_still_prune_node_filters() {
    let db = db();
    let plan = profile(&db, "MATCH (n:N) WHERE n.w = 1000 RETURN n.id");
    assert!(plan.contains("Empty (n.w Eq 1000)"), "{plan}");
}

#[test]
fn edge_statistics_prune_edge_filters() {
    let db = db();
    let plan = profile(&db, "MATCH ()-[r]->() WHERE r.w = 1000 RETURN r.id");
    assert!(plan.contains("Empty (r.w Eq 1000)"), "{plan}");

    // A value inside the edge range (and outside the node range) is not pruned.
    let plan = profile(&db, "MATCH ()-[r]->() WHERE r.w = 50 RETURN r.id");
    assert!(!pruned(&plan), "{plan}");
}

/// A range past every value prunes the filter whatever else it holds: a vector condition, whose
/// search is not run, or an equality with another pattern's value, whose join is not built. The
/// same filter with a range inside the values is not pruned.
#[cfg(feature = "vector-index")]
#[test]
fn a_range_no_value_meets_prunes_beside_a_vector_search_and_a_value_join() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {name: 'Alix', k: 1, t: 10, e: [1.0, 0.0]}), \
                (:P {name: 'Gus', k: 2, t: 20, e: [0.9, 0.1]}), (:Q {k: 1}), (:Q {k: 2})",
    )
    .unwrap();
    db.execute("CREATE VECTOR INDEX p_e ON :P(e) DIMENSION 2 METRIC 'cosine'")
        .unwrap();
    for (query, kept) in [
        (
            "MATCH (p:P) WHERE p.t > $t AND cosine_similarity(p.e, [1.0, 0.0]) > 0.5 RETURN p.name AS name",
            2,
        ),
        (
            "MATCH (q:Q) MATCH (p:P) WHERE p.k = q.k AND p.t > $t RETURN p.name AS name",
            2,
        ),
    ] {
        for (bound, rows) in [("1000", 0), ("5", kept)] {
            let query = query.replace("$t", bound);
            let plan = profile(&db, &query);
            assert_eq!(pruned(&plan), rows == 0, "{query}\n{plan}");
            assert_eq!(
                db.session().execute_cypher(&query).unwrap().rows().len(),
                rows,
                "{query}"
            );
        }
    }
}

#[test]
fn map_and_projected_values_are_never_pruned() {
    let db = db();
    for query in [
        "UNWIND [{w: 1000}] AS u WITH u WHERE u.w = 1000 RETURN u.w",
        "MATCH (n:N) WITH n.w AS w WHERE w = 1000 RETURN w",
        "MATCH (n:N {id: 'a'}) SET n.w = 1000 WITH n WHERE n.w = 1000 RETURN n.id",
    ] {
        let plan = profile(&db, query);
        assert!(!pruned(&plan), "{query}\n{plan}");
    }
}

#[test]
fn values_written_earlier_in_the_query_are_not_pruned() {
    // `b` is a plain node scan, but the zone map was built before the SET, so
    // it does not know about w = 999 yet.
    let db = db();
    let rows = db
        .session()
        .execute_cypher(
            "MATCH (a:N {id: 'a'}) SET a.w = 999 WITH a MATCH (b:N) WHERE b.w = 999 RETURN b.id",
        )
        .unwrap();
    assert_eq!(rows.rows(), [[Value::from("a")]]);
}

/// A count from a query that returns one.
#[cfg(feature = "grafeo-file")]
fn count(
    result: grafeo_common::utils::error::Result<grafeo_engine::database::QueryResult>,
) -> Value {
    result.unwrap().rows()[0][0].clone()
}

/// A reopened database file reads its columns encoded, and its chunks' bounds prune as the
/// decoded column's did: a range past every value of a mixed-number column, or of a text
/// column, is pruned, one inside it is not, and a column holding a nested value keeps no
/// bound, so nothing on it is pruned.
#[cfg(feature = "grafeo-file")]
#[test]
fn a_reopened_column_prunes_by_its_chunks_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bounds.grafeo");
    {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(
            "INSERT (:L {k: 1, s: 'Dinesh', m: 3}), (:L {k: 2.5, s: 'Richard', m: [1, 2]}), \
             (:L {k: 5, s: 'Gilfoyle', m: 9})",
        )
        .unwrap();
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    for (query, prunes) in [
        ("MATCH (n:L) WHERE n.k > 100 RETURN n", true),
        ("MATCH (n:L) WHERE n.k < -1 RETURN n", true),
        ("MATCH (n:L) WHERE n.k > 2 RETURN n", false),
        ("MATCH (n:L) WHERE n.s > 'Z' RETURN n", true),
        ("MATCH (n:L) WHERE n.s < 'Gus' RETURN n", false),
        ("MATCH (n:L) WHERE n.m > 100 RETURN n", false),
    ] {
        let plan = profile(&db, query);
        assert_eq!(pruned(&plan), prunes, "{query}\n{plan}");
    }
    assert_eq!(
        count(db.execute("MATCH (n:L) WHERE n.k > 2 RETURN count(n)")),
        Value::Int64(2)
    );
    db.close().unwrap();
}

/// The bounds of a reopened chunk of mixed values prune nothing it holds: an integer past
/// 2^53 next to a float keeps its exact value as the bound (a float would round it down), and
/// numbers next to text keep no range at all. Each query answers as on the same data never
/// reopened, which has no bounds to prune with.
#[cfg(feature = "grafeo-file")]
#[test]
fn a_reopened_chunk_of_mixed_values_prunes_nothing_it_holds() {
    const DATA: &str = "INSERT (:L {k: 9007199254740993, j: 1}), (:L {k: 0.5, j: 'Monica'}), \
                        (:L {k: 3, j: 2.5})";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mixed.grafeo");
    {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(DATA).unwrap();
        db.close().unwrap();
    }
    let unpruned = GrafeoDB::new_in_memory();
    unpruned.execute(DATA).unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    for (query, found) in [
        (
            "MATCH (n:L) WHERE n.k = 9007199254740993 RETURN count(n)",
            Some(1),
        ),
        (
            "MATCH (n:L) WHERE n.k > 9007199254740992 RETURN count(n)",
            Some(1),
        ),
        (
            "MATCH (n:L) WHERE n.k > 9007199254740993 RETURN count(n)",
            Some(0),
        ),
        ("MATCH (n:L) WHERE n.j > 100 RETURN count(n)", None),
        ("MATCH (n:L) WHERE n.j = 'Monica' RETURN count(n)", Some(1)),
        ("MATCH (n:L) WHERE n.j < 2 RETURN count(n)", None),
    ] {
        // A count folds into one operator; the pruned filter shows on the rows.
        let plan = profile(&db, &query.replace("count(n)", "n"));
        let pruned_away = query.contains("> 9007199254740993");
        assert_eq!(pruned(&plan), pruned_away, "{query}\n{plan}");
        let expected = count(unpruned.execute(query));
        assert_eq!(count(db.execute(query)), expected, "{query}");
        if let Some(found) = found {
            assert_eq!(expected, Value::Int64(found), "{query}: the oracle");
        }
    }
    db.close().unwrap();
}

/// What a cold column's bounds prune is never what a time-travel read or an open
/// transaction still reads: a value written over before a reopen and a compact is found at
/// its epoch, and one written over while a transaction is open is found in that transaction,
/// though the current values lie elsewhere.
#[cfg(feature = "grafeo-file")]
#[test]
fn earlier_values_outside_the_current_bounds_are_still_read() {
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    let before = {
        let db = open();
        db.execute("INSERT (:L {k: 1}), (:L {k: 2.5})").unwrap();
        let before = db.current_epoch();
        db.execute("MATCH (n:L) WHERE n.k = 1 SET n.k = 500")
            .unwrap();
        db.close().unwrap();
        before
    };
    let mut db = open();
    db.compact().unwrap();
    let below_two = "MATCH (n:L) WHERE n.k < 2 RETURN count(n)";
    assert_eq!(count(db.execute(below_two)), Value::Int64(0));
    assert_eq!(
        count(db.execute_at_epoch(below_two, before)),
        Value::Int64(1)
    );

    let mut reader = db.session();
    reader.begin_transaction().unwrap();
    let equal = "MATCH (n:L) WHERE n.k = 2.5 RETURN count(n)";
    assert_eq!(count(reader.execute(equal)), Value::Int64(1));
    db.execute("MATCH (n:L) WHERE n.k = 2.5 SET n.k = -50")
        .unwrap();
    db.compact().unwrap();
    assert_eq!(count(db.execute(equal)), Value::Int64(0));
    assert_eq!(count(reader.execute(equal)), Value::Int64(1));
    reader.commit().unwrap();
    db.close().unwrap();
}
