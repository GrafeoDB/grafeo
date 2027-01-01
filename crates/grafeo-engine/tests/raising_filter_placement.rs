//! Where a filter that can raise runs once the join search has chosen an order (#714).
//!
//! Tests first, from the ruling: a filter on one relation stays with that relation, right above
//! its hop, wherever the search puts the relation. It stays below any later hop, above the
//! relation's own label checks, and in its written order among that relation's other filters.
//! A filter that reads two relations stays above both. A tree with a raising filter under a
//! `LIMIT` is not reordered. The written plan runs the filter on every row of the relation, so
//! a chosen plan that reads a subset of them cannot raise where the written plan did not.
//!
//! The one exception, decided by the user: when another part of the pattern is empty, the written
//! plan's hash join skips its other side and returns no rows, and a chosen plan may raise. It
//! is pinned here by name and in `planner_rules_results.rs`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main raising_filter_placement::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "test graphs of a few thousand nodes"
)]

use grafeo_common::types::{NodeId, Value};
#[cfg(feature = "sql-pgq")]
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::optimizer::{PlannerRule, PlannerRules};
use grafeo_engine::session::Session;

fn node(db: &GrafeoDB, label: &str, key: i64) -> NodeId {
    db.create_node_with_props(&[label], [("k", Value::Int64(key))])
        .unwrap()
}

fn plan_of(session: &Session, query: &str) -> String {
    let result = session.execute(&format!("EXPLAIN {query}")).unwrap();
    match &result.rows()[0][0] {
        Value::String(text) => text.to_string(),
        other => format!("{other:?}"),
    }
}

fn sorted(session: &Session, query: &str) -> Result<Vec<String>, String> {
    session
        .execute(query)
        .map(|result| {
            let mut rows: Vec<String> =
                result.rows().iter().map(|row| format!("{row:?}")).collect();
            rows.sort();
            rows
        })
        .map_err(|error| error.to_string())
}

fn written(db: &GrafeoDB) -> Session {
    let mut session = db.session();
    session.set_planner_rules(PlannerRules::all().with(PlannerRule::JoinOrder, false));
    session
}

fn plain(db: &GrafeoDB) -> Session {
    let mut session = db.session();
    session.set_planner_rules(PlannerRules::plain());
    session
}

/// The chosen plan answers as the written one does, and a plan that runs the query at all.
fn same_as_written(db: &GrafeoDB, query: &str) -> Vec<String> {
    let want = sorted(&written(db), query).unwrap_or_else(|error| panic!("written: {error}"));
    let got = sorted(&db.session(), query).unwrap_or_else(|error| {
        panic!(
            "{query}: the chosen plan fails: {error}\n{}",
            plan_of(&db.session(), query)
        )
    });
    assert_eq!(got, want, "{query}\n{}", plan_of(&db.session(), query));
    want
}

/// Line numbers of the plan's lines holding `needle`, the first first.
fn line_of(plan: &str, needle: &str) -> usize {
    plan.lines()
        .position(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("no {needle} in\n{plan}"))
}

/// Many rows through each part, so that where the filter runs shows in the reads and the clock.
fn far_end_graph() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let left: Vec<NodeId> = (0..2_000).map(|key| node(&db, "A", key + 1)).collect();
    let right: Vec<NodeId> = (0..2_000).map(|key| node(&db, "B", key + 1)).collect();
    let far: Vec<NodeId> = (0..200).map(|key| node(&db, "M", key + 1)).collect();
    let mut state = 5_u64;
    let mut next = move |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((state >> 33) % bound as u64).unwrap()
    };
    for node in &left {
        for _ in 0..3 {
            db.create_edge(*node, far[next(200)], "X").unwrap();
        }
    }
    for node in &right {
        for _ in 0..3 {
            db.create_edge(*node, far[next(200)], "Y").unwrap();
        }
    }
    db
}

// ---------------------------------------------------------------------------
// It stays with its relation
// ---------------------------------------------------------------------------

/// `lower(a.k)`-style conditions were lifted to the top of the plan, so the plan listed everything
/// first: 203 ms against 6.5 ms written. The filter sits below the other part's hop.
#[test]
fn a_raising_filter_runs_before_the_other_parts_hop() {
    let db = far_end_graph();
    for (query, variable, other_hop) in [
        (
            "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k = 100 RETURN id(a), id(b)",
            "100",
            "(b)",
        ),
        (
            "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / b.k = 100 RETURN id(a), id(b)",
            "100",
            "(a)",
        ),
    ] {
        let session = db.session();
        let plan = plan_of(&session, query);
        let filter = line_of(&plan, variable);
        let hops_above_the_filter = plan
            .lines()
            .take(filter)
            .filter(|line| line.contains("Expand") && line.contains(other_hop))
            .count();
        let reads = session.execute(query).unwrap().rows_scanned().unwrap();
        let rows_listed_in_full = 2_000 * 3 * 3;
        assert!(reads <= rows_listed_in_full, "{reads} reads\n{plan}");
        assert!(
            hops_above_the_filter > 0,
            "the other part ran first:\n{plan}"
        );
        same_as_written(&db, query);
    }
}

/// Where the chosen order starts elsewhere, the rows that reach the filter are the relation's,
/// not the whole pattern's. Three parts in a line, written first the one with the filter.
#[test]
fn the_filter_runs_early_in_a_longer_pattern() {
    let db = GrafeoDB::new_in_memory();
    let first: Vec<NodeId> = (0..500).map(|key| node(&db, "A", key + 1)).collect();
    let one: Vec<NodeId> = (0..100).map(|key| node(&db, "M", key + 1)).collect();
    let two: Vec<NodeId> = (0..20).map(|key| node(&db, "N", key + 1)).collect();
    let last: Vec<NodeId> = (0..500).map(|key| node(&db, "B", key + 1)).collect();
    for (index, node) in first.iter().enumerate() {
        db.create_edge(*node, one[index % 100], "X").unwrap();
    }
    for (index, node) in one.iter().enumerate() {
        db.create_edge(*node, two[index % 20], "Y").unwrap();
    }
    for (index, node) in last.iter().enumerate() {
        db.create_edge(*node, two[index % 20], "Z").unwrap();
    }
    let query = "MATCH (a:A)-[:X]->(m:M), (m)-[:Y]->(n:N), (b:B)-[:Z]->(n) WHERE 100 / a.k = 100 RETURN id(a), id(b)";
    let rows = same_as_written(&db, query);
    assert_ne!(rows.len(), 0);
    let session = db.session();
    let plan = plan_of(&session, query);
    let filter = line_of(&plan, "100");
    let every_hop = plan.lines().filter(|line| line.contains("Expand")).count();
    let above = plan
        .lines()
        .take(filter)
        .filter(|line| line.contains("Expand"))
        .count();
    assert!(
        above > 0,
        "every one of {every_hop} hops ran before the filter:\n{plan}"
    );
}

/// The case the ruling names: the search may start from the second hop, whose scan is not limited
/// to the label. A node without the label has the value that raises. The filter runs above the
/// label check of `a`, so it never reads that node.
#[test]
fn a_filter_does_not_overtake_the_label_it_was_written_under() {
    let db = GrafeoDB::new_in_memory();
    let people: Vec<NodeId> = (0..20).map(|key| node(&db, "Person", key + 1)).collect();
    let robots: Vec<NodeId> = (0..20).map(|_| node(&db, "Robot", 0)).collect();
    let far: Vec<NodeId> = (0..1_000).map(|key| node(&db, "Far", key + 1)).collect();
    let few = node(&db, "Few", 1);
    // Many K edges and few L edges, so that starting from the L hop is the cheap way.
    for (index, far_node) in far.iter().enumerate() {
        db.create_edge(people[index % 20], *far_node, "K").unwrap();
    }
    for person in &people {
        db.create_edge(*person, few, "L").unwrap();
    }
    for robot in &robots {
        db.create_edge(*robot, few, "L").unwrap();
        db.create_edge(*robot, far[0], "K").unwrap();
    }
    for query in [
        "MATCH (a:Person)-[:K]->(b), (a)-[:L]->(c) WHERE 100 / a.k > 0 RETURN id(a), id(b), id(c)",
        "MATCH (a:Person)-[:K]->(b:Far), (a)-[:L]->(c:Few) WHERE 100 / a.k > 0 RETURN id(a), id(b), id(c)",
        "MATCH (c:Few)<-[:L]-(a:Person), (a)-[:K]->(b) WHERE 100 / a.k > 0 RETURN id(a), id(b), id(c)",
    ] {
        same_as_written(&db, query);
        let cypher = db.session().execute_cypher(query);
        assert!(cypher.is_ok(), "Cypher: {:?}", cypher.err());
    }
}

/// Written `(a:Person)` in a `WHERE` too: a label check written first is a check written first.
#[test]
fn a_label_check_written_in_the_where_still_guards() {
    let db = GrafeoDB::new_in_memory();
    let person = node(&db, "Person", 1);
    let robot = node(&db, "Robot", 0);
    let far = node(&db, "Far", 1);
    for start in [person, robot] {
        db.create_edge(start, far, "K").unwrap();
        db.create_edge(start, far, "L").unwrap();
    }
    let query = "MATCH (a)-[:K]->(b), (a)-[:L]->(c) WHERE a:Person AND 100 / a.k > 0 RETURN id(a), id(b), id(c)";
    assert_eq!(same_as_written(&db, query).len(), 1);
}

// ---------------------------------------------------------------------------
// The order within a relation
// ---------------------------------------------------------------------------

/// Written checks only: a guard written before a raising filter on the same relation still runs
/// first, whichever part starts the plan.
#[test]
fn a_filter_keeps_its_place_among_the_relations_filters() {
    let db = far_end_graph();
    let zero = node(&db, "A", 0);
    db.create_edge(zero, node(&db, "M", 999), "X").unwrap();
    for query in [
        "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE a.k <> 0 AND 100 / a.k > 50 RETURN id(a), id(b)",
        "MATCH (a:A {k: 3})-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b)",
        "MATCH (a:A)-[:X]->(m:M) WHERE a.k <> 0 AND 100 / a.k > 50 MATCH (b:B)-[:Y]->(m) RETURN id(a), id(b)",
    ] {
        same_as_written(&db, query);
    }
}

/// In the plan: the two conditions in their written order, the guard below the one that raises.
#[test]
fn the_guard_stays_under_what_it_guards_in_the_plan() {
    let db = far_end_graph();
    let query = "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE a.k <> 7 AND 100 / a.k > 50 RETURN id(a), id(b)";
    let plan = plan_of(&db.session(), query);
    let raising = line_of(&plan, "100");
    let guard = line_of(&plan, "Ne 7");
    assert!(
        guard >= raising,
        "the guard runs after what it guards:\n{plan}"
    );
}

/// A filter that reads two relations stays above both, also one that can raise.
#[test]
fn a_filter_over_two_relations_stays_above_both() {
    let db = far_end_graph();
    for (query, near, far_side) in [
        (
            "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / (a.k + b.k) > 0 RETURN id(a), id(b)",
            "(a)",
            "(b)",
        ),
        (
            "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE a.k < b.k AND 100 / (a.k + b.k) > 0 RETURN id(a), id(b)",
            "(a)",
            "(b)",
        ),
    ] {
        same_as_written(&db, query);
        let plan = plan_of(&db.session(), query);
        let filter = line_of(&plan, "100");
        for side in [near, far_side] {
            let lines: Vec<&str> = plan.lines().collect();
            let below = lines[filter..].iter().any(|line| {
                (line.contains("Expand") || line.contains("Scan")) && line.contains(side)
            });
            assert!(below, "{side} is not bound under the filter:\n{plan}");
        }
    }
}

/// One relation's filter and a two-relation filter together: each at its own place.
#[test]
fn filters_of_different_reach_keep_their_own_places() {
    let db = far_end_graph();
    let query = "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k = 100 AND 100 / (a.k + b.k) > 0 RETURN id(a), id(b)";
    same_as_written(&db, query);
    let plan = plan_of(&db.session(), query);
    let two = line_of(&plan, "Add").min(line_of(&plan.replace("Plus", "Add"), "Add"));
    let lines: Vec<&str> = plan.lines().collect();
    let one = lines
        .iter()
        .rposition(|line| line.contains("Filter") && line.contains("100"))
        .unwrap();
    assert!(
        two <= one,
        "the filter over both is below the one over a:\n{plan}"
    );
}

// ---------------------------------------------------------------------------
// A LIMIT
// ---------------------------------------------------------------------------

/// Under a `LIMIT` the written plan may stop before the row that raises, so a tree with a raising
/// filter under one keeps the written order, and a query that returned rows still does.
#[test]
fn a_limit_keeps_the_written_order_when_a_filter_can_raise() {
    let db = GrafeoDB::new_in_memory();
    let first = node(&db, "A", 1);
    let far = node(&db, "M", 1);
    let other = node(&db, "B", 1);
    db.create_edge(first, far, "X").unwrap();
    db.create_edge(other, far, "Y").unwrap();
    for _ in 0..200 {
        let zero = node(&db, "A", 0);
        db.create_edge(zero, far, "X").unwrap();
    }
    for query in [
        "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b) LIMIT 1",
        "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b) OFFSET 0 LIMIT 1",
    ] {
        let written_session = written(&db);
        let want = plan_of(&written_session, query);
        assert_eq!(plan_of(&db.session(), query), want, "{query}");
        match (
            sorted(&written_session, query),
            sorted(&db.session(), query),
        ) {
            (Ok(_), Err(error)) => {
                panic!("{query}: the written plan runs, the chosen fails: {error}")
            }
            (Ok(left), Ok(right)) => assert_eq!(left, right, "{query}"),
            _ => {}
        }
    }
}

/// With nothing that can raise a `LIMIT` does not stop the search, and any row may come back: a
/// row of the pattern, and as many as the limit asks.
#[test]
fn a_limit_with_nothing_that_raises_may_reorder() {
    let db = far_end_graph();
    let query = "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) RETURN id(a), id(b) LIMIT 5";
    let rows = db.session().execute(query).unwrap();
    assert_eq!(rows.row_count(), 5);
}

/// The `LIMIT` of a later clause holds too: it is what stops the rows the filter reads.
#[test]
fn a_limit_after_a_with_also_counts() {
    let db = GrafeoDB::new_in_memory();
    let first = node(&db, "A", 1);
    let far = node(&db, "M", 1);
    let other = node(&db, "B", 1);
    db.create_edge(first, far, "X").unwrap();
    db.create_edge(other, far, "Y").unwrap();
    for _ in 0..50 {
        db.create_edge(node(&db, "A", 0), far, "X").unwrap();
    }
    let query = "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k > 0 WITH a, b LIMIT 1 RETURN id(a), id(b)";
    let written_session = written(&db);
    if let Ok(left) = sorted(&written_session, query) {
        assert_eq!(sorted(&db.session(), query), Ok(left), "{query}");
    }
}

// ---------------------------------------------------------------------------
// The documented exception
// ---------------------------------------------------------------------------

/// User's decision. With another part empty the plain plan's hash join sees an empty build side
/// and never reads the part with the filter, so it returns no rows. A chosen plan may run that
/// filter first and raise. Either answer is allowed here, and nothing else: no rows, or the error
/// of that filter.
#[test]
fn an_empty_other_part_may_let_a_filter_raise() {
    let db = GrafeoDB::new_in_memory();
    let zero = node(&db, "A", 0);
    let far = node(&db, "M", 1);
    db.create_edge(zero, far, "X").unwrap();
    db.create_node(&["B"]).unwrap();
    for query in [
        "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b)",
        "MATCH (b:B)-[:Y]->(m:M), (a:A)-[:X]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b)",
        "MATCH (a:A)-[:X]->(m:M), (b:Nobody)-[:Y]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b)",
    ] {
        for (name, session) in [("usual", db.session()), ("plain", plain(&db))] {
            match sorted(&session, query) {
                Ok(rows) => assert!(rows.is_empty(), "{name}: {query}: {rows:?}"),
                Err(error) => assert!(
                    error.to_lowercase().contains("division")
                        || error.to_lowercase().contains("zero"),
                    "{name}: {query}: another error: {error}"
                ),
            }
        }
    }
}

/// With no part empty it is no exception: the plan that fails is the written one, never only the
/// chosen one.
#[test]
fn with_no_part_empty_the_chosen_plan_never_fails_alone() {
    let db = GrafeoDB::new_in_memory();
    let zero = node(&db, "A", 0);
    let good = node(&db, "A", 1);
    let far = node(&db, "M", 1);
    let lonely = node(&db, "M", 2);
    db.create_edge(good, far, "X").unwrap();
    db.create_edge(zero, lonely, "X").unwrap();
    db.create_edge(node(&db, "B", 1), far, "Y").unwrap();
    let query = "MATCH (a:A)-[:X]->(m:M), (b:B)-[:Y]->(m) WHERE 100 / a.k > 0 RETURN id(a), id(b)";
    // The written plan reads every A first, so it fails, and a plan reading fewer may succeed.
    match (sorted(&written(&db), query), sorted(&db.session(), query)) {
        (Ok(_), Err(error)) => panic!("only the chosen plan fails: {error}"),
        (Ok(left), Ok(right)) => assert_eq!(left, right),
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// A filter is not copied to both sides of a join
// ---------------------------------------------------------------------------

/// A label on one side only, and a node without it on the other that holds the value that raises.
fn with_a_robot() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let vincent = node(&db, "Person", 1);
    let jules = node(&db, "Person", 2);
    let robot = node(&db, "Robot", 0);
    let far = node(&db, "Far", 5);
    let few = node(&db, "Few", 7);
    for start in [vincent, jules, robot] {
        db.create_edge(start, far, "K").unwrap();
        db.create_edge(start, few, "L").unwrap();
    }
    db
}

/// 0.6.1 copied the filter to the side without the label, which read the robot and raised. Written
/// either way round, it gives one answer and never raises on a node that is no Person.
#[test]
fn the_side_without_the_label_does_not_raise_written_either_way() {
    let db = with_a_robot();
    let want = vec![
        "[Int64(1), Int64(5), Int64(7)]".to_string(),
        "[Int64(2), Int64(5), Int64(7)]".to_string(),
    ];
    for query in [
        "MATCH (a:Person)-[:K]->(b), (a)-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.k, b.k, c.k",
        "MATCH (a)-[:L]->(c), (a:Person)-[:K]->(b) WHERE 100 / a.k > 0 RETURN a.k, b.k, c.k",
    ] {
        for (name, session) in [
            ("usual", db.session()),
            ("written", written(&db)),
            ("plain", plain(&db)),
        ] {
            assert_eq!(sorted(&session, query), Ok(want.clone()), "{name}: {query}");
            let cypher = session
                .execute_cypher(query)
                .unwrap_or_else(|error| panic!("{name}, Cypher: {query}: {error}"));
            assert_eq!(cypher.row_count(), 2, "{name}, Cypher: {query}");
        }
    }
}

/// Checks split across the two sides: the label on one, a property on the other. Each bad node
/// fails one check and passes the other, so the filter must run above both, above the join.
#[test]
fn checks_on_two_sides_keep_the_filter_above_the_join() {
    let db = GrafeoDB::new_in_memory();
    let good = db
        .create_node_with_props(
            &["Person"],
            [("k", Value::Int64(1)), ("live", Value::Bool(true))],
        )
        .unwrap();
    // A Person that is not live, and a live node that is no Person: both raise if they get there.
    let not_live = db
        .create_node_with_props(
            &["Person"],
            [("k", Value::Int64(0)), ("live", Value::Bool(false))],
        )
        .unwrap();
    let no_person = db
        .create_node_with_props(
            &["Robot"],
            [("k", Value::Int64(0)), ("live", Value::Bool(true))],
        )
        .unwrap();
    let far = node(&db, "Far", 5);
    let few = node(&db, "Few", 7);
    for start in [good, not_live, no_person] {
        db.create_edge(start, far, "K").unwrap();
        db.create_edge(start, few, "L").unwrap();
    }
    for query in [
        "MATCH (a:Person)-[:K]->(b), (a {live: true})-[:L]->(c) WHERE 100 / a.k > 0 RETURN a.k, b.k, c.k",
        "MATCH (a {live: true})-[:L]->(c), (a:Person)-[:K]->(b) WHERE 100 / a.k > 0 RETURN a.k, b.k, c.k",
    ] {
        for (name, session) in [
            ("usual", db.session()),
            ("written", written(&db)),
            ("plain", plain(&db)),
        ] {
            assert_eq!(
                sorted(&session, query),
                Ok(vec!["[Int64(1), Int64(5), Int64(7)]".to_string()]),
                "{name}: {query}"
            );
        }
    }
}

/// With nothing that can raise the filter still narrows both sides, so no query pays for this.
#[test]
fn a_filter_that_cannot_raise_still_narrows_both_sides() {
    let db = far_end_graph();
    let query = "MATCH (a:A)-[:X]->(m:M), (a)-[:Y]->(n:M) WHERE a.k = 7 RETURN id(a)";
    let plan = plan_of(&written(&db), query);
    let filters = plan
        .lines()
        .filter(|line| line.contains("a.k Eq 7"))
        .count();
    assert!(filters >= 1, "{plan}");
    same_as_written(&db, query);
}

// ---------------------------------------------------------------------------
// Written checks guard a filter that raises (the user's "written checks only")
// ---------------------------------------------------------------------------

/// A person whose age raises, and the one the written check keeps.
fn guarded_people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.session()
        .execute(
            "INSERT (:Person {name: 'Gus', age: 40})-[:KNOWS]->(:Person {name: 'Mia', age: 30}),
                    (:Person {name: 'Hans', age: 0})-[:KNOWS]->(:Person {name: 'Jules', age: 20})",
        )
        .unwrap();
    db
}

/// A check written before the filter guards it, written as a `FILTER` or inline, on every plan.
#[test]
fn a_written_check_guards_a_filter_on_every_plan() {
    let db = guarded_people();
    for query in [
        "MATCH (a:Person)-[:KNOWS]->(b) FILTER a.name = 'Gus' FILTER 100 / a.age > 0 RETURN b.name",
        "MATCH (a:Person {name: 'Gus'})-[:KNOWS]->(b) FILTER 100 / a.age > 0 RETURN b.name",
        "MATCH (a:Person {name: 'Gus'})-[:KNOWS]->(b) WHERE 100 / a.age > 0 RETURN b.name",
    ] {
        for (name, session) in [
            ("usual", db.session()),
            ("written", written(&db)),
            ("plain", plain(&db)),
        ] {
            assert_eq!(
                sorted(&session, query),
                Ok(vec!["[String(\"Mia\")]".to_string()]),
                "{name}: {query}"
            );
        }
    }
}

/// Decided by the user: a filter may run below an expand, so with no check written before it, a
/// node with no edges may still raise. Either answer is allowed: this pins that no other is.
#[test]
fn with_no_check_written_before_it_a_filter_may_raise() {
    let db = guarded_people();
    db.session()
        .execute("INSERT (:Person {name: 'Butch', age: 0})")
        .unwrap();
    db.session()
        .execute("MATCH (a {name: 'Hans'}) DETACH DELETE a")
        .unwrap();
    let query = "MATCH (a:Person)-[:KNOWS]->(b) FILTER 100 / a.age > 0 RETURN b.name";
    for session in [db.session(), written(&db), plain(&db)] {
        match sorted(&session, query) {
            Ok(rows) => assert_eq!(rows, vec!["[String(\"Mia\")]".to_string()]),
            Err(error) => assert!(error.contains("GRAFEO-Q006"), "{error}"),
        }
    }
}

// ---------------------------------------------------------------------------
// A repeated edge's own condition waits for the far node's checks
// ---------------------------------------------------------------------------

/// Jules reaches Mia over an edge with numbers and a place over one that both conditions below
/// raise on, and Mia reaches Jules.
fn edge_to_a_place() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (j:Person {k: 1})-[:R {w: 200, z: 10}]->(m:Person {k: 2}),
                (j)-[:R {w: 'far', z: 0}]->(:Place {k: 3}), (m)-[:R {w: 50, z: 20}]->(j)",
    )
    .unwrap();
    db
}

/// The answers of `far` as the far node, once and in up to two steps: a division in GQL and, under
/// SQL/PGQ, a comparison of two kinds.
fn over_a_repeated_edge(db: &GrafeoDB, far: &str) -> Vec<(String, Result<Value, String>)> {
    let mut answers = Vec::new();
    for times in ["{1}", "{1,2}"] {
        let part = |own: &str| format!("(a:Person)-[r:R WHERE {own}]->{times}{far}");
        let gql = part("100 / r.z > 6");
        for before in ["", "MATCH (b:Person) "] {
            let query = format!("{before}MATCH {gql} RETURN count(*) AS c");
            answers.push((query.clone(), db.execute(&query)));
        }
        #[cfg(feature = "sql-pgq")]
        {
            let query = format!(
                "SELECT count(*) AS c FROM GRAPH_TABLE (MATCH {} COLUMNS (a.k AS k))",
                part("r.w > 100")
            );
            answers.push((query.clone(), db.execute_sql(&query)));
        }
    }
    let count = |result: grafeo_engine::database::QueryResult| result.rows()[0][0].clone();
    answers
        .into_iter()
        .map(|(query, answer)| (query, answer.map(count).map_err(|error| error.to_string())))
        .collect()
}

/// An edge whose far node a label, a map or the node bound before drops is not asked, and one that
/// reaches a node that fits still raises.
#[test]
fn a_repeated_edges_own_condition_waits_for_its_far_node() {
    let db = edge_to_a_place();
    let fits = ["(b:Person)", "(b:Person {k: 2})"];
    for far in fits {
        for (query, answer) in over_a_repeated_edge(&db, far) {
            assert_eq!(answer, Ok(Value::Int64(1)), "{query}");
        }
    }
    for (query, answer) in over_a_repeated_edge(&db, "(b)") {
        if query.starts_with("MATCH (b:Person)") {
            assert_eq!(answer, Ok(Value::Int64(1)), "{query}");
        } else {
            assert!(answer.is_err_and(|e| e.contains("GRAFEO-Q006")), "{query}");
        }
    }
    db.execute("MATCH (j:Person {k: 1}), (m:Person {k: 2}) INSERT (j)-[:R {w: 'near', z: 0}]->(m)")
        .unwrap();
    for far in fits {
        for (query, answer) in over_a_repeated_edge(&db, far) {
            assert!(answer.is_err_and(|e| e.contains("GRAFEO-Q006")), "{query}");
        }
    }
}

/// So it does for an edge that matches at most once, also in parentheses, after an `EXISTS` and in a
/// longer pattern, and for a write after it. The match without the edge meets no condition of the
/// edge itself, and the `WHERE` of the parentheses drops it.
#[test]
fn an_edge_that_matches_at_most_once_waits_for_its_far_node() {
    let own = "(a:Person)-[r:R WHERE COND]->TIMES(b:Person)";
    let longer = "(a:Person)-[r:R WHERE COND]->TIMES(b:Person)-[:R]->(c)";
    let around = "((a:Person)-[r:R]->TIMES(b:Person) WHERE COND)";
    let after_exists =
        "((a:Person)-[r:R]->TIMES(b:Person) WHERE EXISTS { MATCH (b)-[:R]->() } AND COND)";
    for (form, times, rows, reached) in [
        (own, "{1}", 1, 1),
        (own, "{1,1}", 1, 1),
        (own, "{0,1}", 3, 2),
        (own, "?", 3, 2),
        (longer, "{1}", 1, 1),
        (longer, "{0,1}", 4, 2),
        (longer, "?", 4, 2),
        (around, "{1}", 1, 1),
        (around, "{1,1}", 1, 1),
        (around, "?", 1, 1),
        (after_exists, "{1}", 1, 1),
        (after_exists, "?", 1, 1),
    ] {
        let db = edge_to_a_place();
        let count = |result: grafeo_engine::database::QueryResult| result.rows()[0][0].clone();
        let part = |condition| form.replace("TIMES", times).replace("COND", condition);
        #[cfg(feature = "sql-pgq")]
        {
            let query = format!(
                "SELECT count(*) AS c FROM GRAPH_TABLE (MATCH {} COLUMNS (a.k AS k))",
                part("r.w > 100")
            );
            let found = db.execute_sql(&query).unwrap();
            assert_eq!(count(found), Value::Int64(rows), "{query}");
        }
        let pattern = part("100 / r.z > 6");
        let found = db.execute(&format!("MATCH {pattern} RETURN count(*) AS c"));
        assert_eq!(count(found.unwrap()), Value::Int64(rows), "{pattern}");
        db.execute(&format!("MATCH {pattern} SET b.seen = 1"))
            .unwrap();
        let seen = db.execute("MATCH (n {seen: 1}) RETURN count(*) AS c");
        assert_eq!(count(seen.unwrap()), Value::Int64(reached), "{pattern}");
    }
}

/// The search still stops at an edge the comparison drops without an error: the walks of this graph
/// are more than any memory holds.
#[cfg(feature = "sql-pgq")]
#[test]
fn a_comparison_that_waits_for_a_label_still_ends_the_search() {
    let db = GrafeoDB::new_in_memory();
    db.execute("FOR i IN range(1, 12) INSERT (:Person {k: i})")
        .unwrap();
    db.execute("MATCH (a:Person), (b:Person) INSERT (a)-[:R {w: 1}]->(b)")
        .unwrap();
    let found = db
        .execute_sql(
            "SELECT count(*) AS c FROM GRAPH_TABLE (
                MATCH (a:Person)-[r:R WHERE r.w > 5]->{1,12}(b:Person) COLUMNS (a.k AS k))",
        )
        .unwrap();
    assert_eq!(found.rows()[0][0], Value::Int64(0));
}

/// A filter that can raise, written after an EXISTS that runs as a join, reads only the rows the
/// EXISTS keeps: `100 / a.k` met the `a.k = 0` that the FILTER before it drops.
#[test]
fn a_filter_after_an_exists_reads_only_the_rows_it_keeps() {
    for (exists, with_path, alone) in [("EXISTS", 5, 0), ("NOT EXISTS", 0, 5)] {
        let db = GrafeoDB::new_in_memory();
        db.execute(&format!(
            "INSERT (:P {{k: {alone}}}), (:P {{k: {with_path}}})-[:R]->(:Q)-[:R]->(:Q)"
        ))
        .unwrap();

        let found = db
            .execute(&format!(
                "MATCH (a:P) FILTER {exists} {{ MATCH (a)-[:R]->()-[:R]->() }} \
                 FILTER 100 / a.k > 1 RETURN a.k"
            ))
            .unwrap_or_else(|error| panic!("{exists}: {error}"));

        assert_eq!(found.rows(), [vec![Value::Int64(5)]], "{exists}");
    }
}

/// `:P` nodes with a two-hop path, one per kind of `k`, and one of `k = 5` without it.
fn paths_from_every_kind() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    for k in ["0", "5", "'x'", "true", "1.5", "[5]", "null"] {
        db.execute(&format!(
            "INSERT (:P {{k: {k}, name: \"{k}\"}})-[:R]->(:Q)-[:R]->(:Q)"
        ))
        .unwrap();
    }
    db.execute("INSERT (:P {k: 5, name: 'alone'})").unwrap();
    db
}

/// The query of `filter`, written after an EXISTS that runs as a join.
fn after_an_exists(filter: &str) -> String {
    format!(
        "MATCH (a:P) FILTER EXISTS {{ MATCH (a)-[:R]->()-[:R]->() }} FILTER {filter} \
         RETURN a.name"
    )
}

/// An `IN` over values raises on no kind of value, so it filters the rows before the EXISTS
/// starts from them: it waited for the EXISTS of every node.
#[test]
fn an_in_after_an_exists_runs_before_it() {
    let session = paths_from_every_kind().session();
    let depth = |plan: &str, text: &str| {
        let line = plan.lines().find(|line| line.contains(text));
        let line = line.unwrap_or_else(|| panic!("no `{text}` in {plan}"));
        line.len() - line.trim_start().len()
    };
    for (filter, runs_before) in [
        ("a.k IN [5, 'x']", true),
        ("NOT a.k IN [5, 'x']", true),
        ("id(a) IN [0, 1]", true),
        ("a.k IN [5, 100 / a.j]", false),
    ] {
        let plan = plan_of(&session, &after_an_exists(filter));
        assert_eq!(
            depth(&plan, " In ") > depth(&plan, "Semi"),
            runs_before,
            "{filter}: {plan}"
        );
    }
}

/// The rows of such an `IN` over every kind of value, and beside a check that raises on a row it
/// drops, which stays after it.
#[test]
fn an_in_after_an_exists_keeps_its_rows() {
    let session = paths_from_every_kind().session();
    for (filter, expected) in [
        ("a.k IN [5, 'x', null]", vec!["'x'", "5"]),
        ("NOT a.k IN [5, 'x']", vec!["0", "1.5", "[5]", "true"]),
        ("NOT a.k IN [5, null]", vec![]),
        ("a.k IN [[5], true]", vec!["[5]", "true"]),
        ("a.k IN []", vec![]),
        ("a.k IN [5, 1.5] AND 100 / a.k > 1", vec!["1.5", "5"]),
    ] {
        let expected: Vec<String> = (expected.iter())
            .map(|name| format!("{:?}", [Value::from(*name)]))
            .collect();
        assert_eq!(
            sorted(&session, &after_an_exists(filter)),
            Ok(expected),
            "{filter}"
        );
    }
}

/// SQL/PGQ compares no string with a number, so an `IN` raises there: it keeps its place after
/// the check written before it, and its error on a row that check keeps.
#[cfg(feature = "sql-pgq")]
#[test]
fn an_in_of_sql_pgq_keeps_its_place_and_its_error() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:P {k: 5, name: 'Gus'})-[:R]->(:Q {k: 1}), (:P {k: 'x', name: 'Mia'})-[:R]->(:Q {k: 1})",
    )
    .unwrap();
    for check in ["a.k IN [5, 7]", "NOT a.k IN [6, 7]"] {
        for pattern in ["(a:P)", "(a:P)-[:R]->(b:Q)"] {
            let names = |before: &str| {
                db.execute_sql(&format!(
                    "SELECT name FROM GRAPH_TABLE (MATCH {pattern} WHERE {before}{check} \
                     COLUMNS (a.name AS name))"
                ))
                .map(|found| found.rows().to_vec())
                .map_err(|error| GqlStatus::from(&error).as_str().to_string())
            };
            assert_eq!(
                names("a.name = 'Gus' AND "),
                Ok(vec![vec![Value::from("Gus")]]),
                "{pattern} {check}"
            );
            for before in ["", "a.name = 'Mia' AND "] {
                assert_eq!(
                    names(before),
                    Err("22G04".to_string()),
                    "{pattern} {before}{check}"
                );
            }
        }
    }
}
