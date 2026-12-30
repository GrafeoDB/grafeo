//! `PROFILE` runs the plan the query runs (#794): a plain run executes its sort, grouping,
//! distinct, skip and limit as push operators in a pipeline, and so does `PROFILE`, each on its own
//! line, with the rows it produced and its own time; a sort that spills in a run spills under
//! `PROFILE` too, and one the run refuses is refused there as well.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main profile_runs_the_pipeline::
//! ```

#![cfg(feature = "gql")]

use grafeo_engine::database::{OperatorProfile, QueryResult};
use grafeo_engine::{Config, GrafeoDB};

const MIB: usize = 1024 * 1024;

/// Alix (30), Gus (25), Vincent (35), Jules (40) and Mia (28), all `:Person`.
fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:Person {name: 'Alix', age: 30}), (:Person {name: 'Gus', age: 25}), \
         (:Person {name: 'Vincent', age: 35}), (:Person {name: 'Jules', age: 40}), \
         (:Person {name: 'Mia', age: 28})",
    )
    .unwrap();
    db
}

fn profile(db: &GrafeoDB, query: &str) -> OperatorProfile {
    let result: QueryResult = db
        .execute(&format!("PROFILE {query}"))
        .unwrap_or_else(|error| panic!("PROFILE {query}: {error}"));
    result
        .profile()
        .expect("PROFILE carries a profile")
        .root
        .clone()
}

/// The operators in pre-order.
fn operators(node: &OperatorProfile) -> Vec<&OperatorProfile> {
    let mut out = vec![node];
    for child in &node.children {
        out.extend(operators(child));
    }
    out
}

/// The first operator named `name`, from the top.
fn line<'a>(root: &'a OperatorProfile, name: &str) -> &'a OperatorProfile {
    operators(root)
        .into_iter()
        .find(|operator| operator.operator == name)
        .unwrap_or_else(|| panic!("a {name} line in {root:#?}"))
}

/// A sort past the query memory limit, with a spill path: the run spills and answers (the skip keeps
/// its result small), and so does `PROFILE`, whose `Sort` line says it spilled. It profiled the
/// in-memory sort, which the limit refused.
#[cfg(feature = "spill")]
#[test]
fn a_sort_that_spills_in_the_run_spills_under_profile() {
    let root = tempfile::tempdir().unwrap();
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(2 * MIB)
            .with_spill_path(root.path().join("spill"))
            .without_query_timeout(),
    )
    .unwrap();
    let query = "UNWIND range(1, 300000) AS i RETURN i % 7919 AS k, i ORDER BY k, i SKIP 299990";
    assert_eq!(db.execute(query).unwrap().rows().len(), 10);
    let plan = profile(&db, query);
    let sort = line(&plan, "Sort");
    assert_eq!(sort.rows, 300_000, "{plan:#?}");
    assert!(sort.detail.contains("spilled"), "{plan:#?}");
}

/// The same with the RETURN's properties read after the limit (#890): the sort below that
/// projection spills under `PROFILE` as in the run, and the projection has its own line and rows.
#[cfg(feature = "spill")]
#[test]
fn a_sort_below_a_later_projection_spills_under_profile() {
    let root = tempfile::tempdir().unwrap();
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(MIB)
            .with_spill_path(root.path().join("spill"))
            .without_query_timeout(),
    )
    .unwrap();
    db.execute(
        "UNWIND range(1, 30000) AS i INSERT (:Person {name: 'Mia ' || toString(i), age: i})",
    )
    .unwrap();
    let query = "MATCH (n:Person) RETURN n.name AS name ORDER BY n.age SKIP 29990 LIMIT 10";
    assert_eq!(db.execute(query).unwrap().rows().len(), 10);
    let plan = profile(&db, query);
    assert_eq!(plan.rows, 10, "{plan:#?}");
    let spilled = operators(&plan)
        .into_iter()
        .any(|operator| operator.detail.contains("spilled"));
    assert!(spilled, "{plan:#?}");
    // The steps and their rows are those of a run with room for the whole sort.
    let roomy = GrafeoDB::new_in_memory();
    roomy
        .execute(
            "UNWIND range(1, 30000) AS i INSERT (:Person {name: 'Mia ' || toString(i), age: i})",
        )
        .unwrap();
    let in_memory = profile(&roomy, query);
    let steps = |plan: &OperatorProfile| -> Vec<(String, u64)> {
        (operators(plan).into_iter())
            .map(|step| (step.operator.clone(), step.rows))
            .collect()
    };
    assert_eq!(steps(&plan), steps(&in_memory));
}

/// Without a spill path the same sort is refused at the query memory limit, by the run and by
/// `PROFILE` alike.
#[test]
fn a_sort_the_run_refuses_is_refused_under_profile() {
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(2 * MIB)
            .without_query_timeout(),
    )
    .unwrap();
    let query = "UNWIND range(1, 300000) AS i RETURN i % 7919 AS k, i ORDER BY k, i SKIP 299990";
    let code = |result: grafeo_common::utils::error::Result<QueryResult>| {
        result
            .expect_err("refused")
            .error_code()
            .as_str()
            .to_string()
    };
    assert_eq!(code(db.execute(query)), "GRAFEO-S001");
    assert_eq!(code(db.execute(&format!("PROFILE {query}"))), "GRAFEO-S001");
}

/// Each operator of the pipeline has its line, under the name users read, with the rows it
/// produced: a grouping under a sort, a skip over a sort, a distinct under a sort, a limit.
#[test]
fn each_push_operator_has_its_line_and_its_rows() {
    let db = people();
    let grouped = profile(
        &db,
        "MATCH (p:Person) RETURN p.age % 2 AS parity, count(*) AS n ORDER BY parity",
    );
    assert_eq!(line(&grouped, "Sort").rows, 2, "{grouped:#?}");
    assert_eq!(line(&grouped, "HashAggregate").rows, 2, "{grouped:#?}");
    let skipped = profile(&db, "MATCH (p:Person) RETURN p.name ORDER BY p.name SKIP 2");
    assert_eq!(line(&skipped, "Skip").rows, 3, "{skipped:#?}");
    assert_eq!(line(&skipped, "Sort").rows, 5, "{skipped:#?}");
    let distinct = profile(
        &db,
        "MATCH (p:Person) RETURN DISTINCT p.age > 28 AS older ORDER BY older",
    );
    assert_eq!(line(&distinct, "Distinct").rows, 2, "{distinct:#?}");
    let limited = profile(&db, "MATCH (p:Person) RETURN p.name LIMIT 2");
    assert_eq!(line(&limited, "Limit").rows, 2, "{limited:#?}");
    let filtered = profile(
        &db,
        "MATCH (p:Person) WHERE p.age % 2 = 0 RETURN p.name ORDER BY p.name",
    );
    assert_eq!(line(&filtered, "Filter").rows, 3, "{filtered:#?}");
}

/// A pull operator between push operators: the projection over the grouping stays a source of the
/// pipeline, the sort above it is pushed, and each line has its rows.
#[test]
fn a_pull_operator_between_push_operators_keeps_its_line() {
    let db = people();
    let plan = profile(
        &db,
        "MATCH (p:Person) WITH p.age % 2 AS parity, count(*) AS n \
         RETURN parity * 10 AS tens, n ORDER BY tens",
    );
    assert_eq!(line(&plan, "Sort").rows, 2, "{plan:#?}");
    assert_eq!(line(&plan, "HashAggregate").rows, 2, "{plan:#?}");
    assert!(
        operators(&plan)
            .iter()
            .any(|operator| operator.operator == "Project" || operator.operator == "Return"),
        "{plan:#?}"
    );
}

/// Every line's time holds its children's, in the pipeline as in the pull tree: a push operator
/// records its own time, and the tree adds its children's.
#[test]
fn every_line_takes_at_least_its_childrens_time() {
    let db = people();
    for query in [
        "MATCH (p:Person) RETURN p.name ORDER BY p.name",
        "MATCH (p:Person) RETURN p.age % 2 AS parity, count(*) AS n ORDER BY parity",
        "MATCH (p:Person) RETURN DISTINCT p.age > 28 AS older ORDER BY older SKIP 1",
        "MATCH (p:Person) WHERE p.age > 26 RETURN p.name LIMIT 3",
    ] {
        let plan = profile(&db, query);
        for operator in operators(&plan) {
            let children: f64 = operator.children.iter().map(|child| child.time_ms).sum();
            assert!(
                operator.time_ms + 1e-6 >= children,
                "{query}: {} takes {} ms, its children {children} ms",
                operator.operator,
                operator.time_ms
            );
            assert!(operator.self_time_ms >= 0.0, "{query}: {operator:#?}");
        }
    }
}

/// `PROFILE` answers what the run answers: the result rows the root line counts are the run's.
#[test]
fn the_root_line_counts_the_rows_of_the_run() {
    let db = people();
    for query in [
        "MATCH (p:Person) RETURN p.name ORDER BY p.name SKIP 1 LIMIT 3",
        "MATCH (p:Person) RETURN DISTINCT p.age % 3 AS r ORDER BY r",
    ] {
        let rows = db.execute(query).unwrap().rows().len() as u64;
        assert_eq!(profile(&db, query).rows, rows, "{query}");
    }
}

/// A Cypher query runs its pull tree, and its `PROFILE` keeps it: the sort that a GQL run spills is
/// refused at the query memory limit by a Cypher run and by its `PROFILE` alike, as before.
#[cfg(all(feature = "cypher", feature = "spill"))]
#[test]
fn a_cypher_profile_keeps_the_pull_sort() {
    let root = tempfile::tempdir().unwrap();
    let db = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(2 * MIB)
            .with_spill_path(root.path().join("spill"))
            .without_query_timeout(),
    )
    .unwrap();
    let query = "UNWIND range(1, 300000) AS i RETURN i % 7919 AS k, i ORDER BY k, i SKIP 299990";
    let code = |result: grafeo_common::utils::error::Result<QueryResult>| {
        result
            .expect_err("refused")
            .error_code()
            .as_str()
            .to_string()
    };
    assert_eq!(code(db.execute_cypher(query)), "GRAFEO-S001");
    assert_eq!(
        code(db.execute_cypher(&format!("PROFILE {query}"))),
        "GRAFEO-S001"
    );
}
