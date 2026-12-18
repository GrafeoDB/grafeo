//! A comparison of two values of two kinds raises in SQL/PGQ (22G04, ISO/IEC 9075-2 8.2 Syntax
//! Rule 3) and does not in GQL or Cypher. A rewrite that moves a check (predicate push-down, the
//! checks lifted over an intersection, the early checks of the join search) may move only what
//! cannot raise under the statement's rule, so under SQL/PGQ a comparison counts as raising unless
//! both sides' kinds are known at plan time (two literals of one kind).
//!
//! Errors may disappear, never appear: with a rewrite on and off (or optimized against written),
//! a statement gives the same rows, or rows where the other raises; never an error where the
//! other gives rows. The one exception is a part row: a comparison that no written check of
//! another relation precedes may run where its relation is matched, before the rest of the
//! pattern, as a check below an expand may, so it can raise on a part row the whole pattern never
//! matches (`the_join_search_starts_at_no_comparison_written_second`). It never raises on a row
//! that fails a check written before it. GQL and Cypher keep their moves.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main sql_pgq_comparisons_in_rewrites::
//! ```

#![cfg(all(feature = "gql", feature = "cypher", feature = "sql-pgq"))]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "test graphs of a few hundred nodes"
)]

use std::collections::HashMap;
use std::time::Duration;

use grafeo_common::types::{NodeId, Value};
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::database::QueryResult;
use grafeo_engine::query::optimizer::{PlannerRule, PlannerRules};
use grafeo_engine::query::{QueryLanguage, QueryProcessor};
use grafeo_engine::session::Session;
use grafeo_engine::{Config, GrafeoDB};

/// The rows are what these tests read, not the query timeout.
const SLOW_BUILD: Duration = Duration::from_secs(600);

const NOT_COMPARABLE: &str = "22G04";

const MARK: &str = "[IntersectExpand into:";

/// A square from `a` over its few friends `b` and `d`, closed over the many people they follow
/// (`early_checks.rs`'s, anchored on `n`, which the odd person lacks).
const SQUARE: &str = "(a:Person {n: 3})-[:KNOWS]-(b:Person)-[:FOLLOWS]-(c:Person)-[:FOLLOWS]-(d:Person)-[:KNOWS]-(a)";

/// Rows, sorted, or the error's GQLSTATUS.
type Answer = Result<Vec<String>, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Language {
    Gql,
    Cypher,
    Sql,
}

const LANGUAGES: [Language; 3] = [Language::Gql, Language::Cypher, Language::Sql];
const NOT_SQL: [Language; 2] = [Language::Gql, Language::Cypher];

/// `pattern` with `condition`, returning `columns`, in `language`.
fn statement(language: Language, pattern: &str, condition: &str, columns: &[&str]) -> String {
    match language {
        Language::Gql | Language::Cypher => {
            let items: Vec<String> = columns.iter().map(|c| format!("{c}.id")).collect();
            format!(
                "MATCH {pattern} WHERE {condition} RETURN {}",
                items.join(", ")
            )
        }
        Language::Sql => {
            let items: Vec<String> = columns.iter().map(|c| format!("{c}.id AS {c}")).collect();
            format!(
                "SELECT * FROM GRAPH_TABLE (MATCH {pattern} WHERE {condition} COLUMNS ({}))",
                items.join(", ")
            )
        }
    }
}

fn square(language: Language, condition: &str) -> String {
    statement(language, SQUARE, condition, &["b", "c", "d"])
}

fn answer(result: grafeo_common::utils::error::Result<QueryResult>) -> Answer {
    match result {
        Ok(result) => {
            let mut rows: Vec<String> =
                result.rows().iter().map(|row| format!("{row:?}")).collect();
            rows.sort();
            Ok(rows)
        }
        Err(error) => Err(GqlStatus::from(&error).as_str().to_string()),
    }
}

fn run(session: &Session, language: Language, query: &str) -> Answer {
    answer(match language {
        Language::Gql => session.execute(query),
        Language::Cypher => session.execute_cypher(query),
        Language::Sql => session.execute_sql(query),
    })
}

fn explain(session: &Session, language: Language, query: &str) -> String {
    let result = match language {
        Language::Gql => session.execute(&format!("EXPLAIN {query}")),
        Language::Cypher => session.execute_cypher(&format!("EXPLAIN {query}")),
        Language::Sql => session.execute_sql(&format!("EXPLAIN {query}")),
    }
    .unwrap_or_else(|error| panic!("EXPLAIN {query}: {error}"));
    plan_text(&result)
}

fn plan_text(result: &QueryResult) -> String {
    result
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::String(line) => line.to_string(),
            other => format!("{other:?}"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn with_rules(db: &GrafeoDB, rules: PlannerRules) -> Session {
    let mut session = db.session();
    session.set_planner_rules(rules);
    session
}

fn without(db: &GrafeoDB, rule: PlannerRule) -> Session {
    with_rules(db, PlannerRules::all().with(rule, false))
}

/// The line of `plan` that holds every one of `words`, the first from the top.
fn line_of(plan: &str, words: &[&str]) -> Option<usize> {
    plan.lines()
        .position(|line| words.iter().all(|word| line.contains(word)))
}

/// Whether the filter holding `check` runs below an intersection in `plan`.
fn below_an_intersection(plan: &str, check: &str) -> bool {
    match (line_of(plan, &[MARK]), line_of(plan, &["Filter", check])) {
        (Some(mark), Some(line)) => line > mark,
        _ => false,
    }
}

/// Errors may disappear, never appear: `on` gives the rows of `off`, or rows where `off` raises,
/// or the error `off` raises; never an error where `off` gives rows.
fn no_error_appears(on: &Answer, off: &Answer) -> bool {
    match (on, off) {
        (Ok(on), Ok(off)) => on == off,
        (Ok(_), Err(_)) => true,
        (Err(on), Err(off)) => on == off,
        (Err(_), Ok(_)) => false,
    }
}

/// `size` people (`id` and `n` their number, a name and a vector), each who knows `knows`
/// others and follows `follows` others at random, and the odd person: a string `id`, an integer
/// `name` and a string `v`, no `n`, who knows person 3 and follows no one, so lies on no square.
fn people(size: u64, knows: u64, follows: u64) -> GrafeoDB {
    let db = GrafeoDB::with_config(Config::in_memory().with_query_timeout(SLOW_BUILD)).unwrap();
    let ids: Vec<NodeId> = (0..size)
        .map(|id| {
            db.create_node_with_props(
                &["Person"],
                [
                    ("id", Value::Int64(id as i64)),
                    ("n", Value::Int64(id as i64)),
                    ("name", Value::from(format!("p{id}").as_str())),
                    ("v", Value::Vector(vec![id as f32 + 1.0, 1.0].into())),
                ],
            )
            .unwrap()
        })
        .collect();
    let mut state = 17_u64;
    let mut next = |bound: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % bound
    };
    for id in 0..size {
        for (kind, count) in [("KNOWS", knows), ("FOLLOWS", follows)] {
            for _ in 0..count {
                db.create_edge(ids[id as usize], ids[next(size) as usize], kind)
                    .unwrap();
            }
        }
    }
    let odd = db
        .create_node_with_props(
            &["Person"],
            [
                ("id", Value::from("x")),
                ("name", Value::Int64(7)),
                ("v", Value::from("x")),
            ],
        )
        .unwrap();
    db.create_edge(odd, ids[3], "KNOWS").unwrap();
    db
}

fn squares() -> GrafeoDB {
    people(200, 4, 12)
}

/// The rows GQL gives the square: the odd person is on none of them, so every comparison the
/// written statement makes is of two integers, in every language.
fn written_rows(db: &GrafeoDB, condition: &str) -> Vec<String> {
    let rows = run(
        &without(db, PlannerRule::EarlyChecks),
        Language::Gql,
        &square(Language::Gql, condition),
    )
    .unwrap();
    assert!(!rows.is_empty(), "the test needs rows: {condition}");
    rows
}

// 1. The early checks of the join search.

/// The square's `b.id < d.id` moves under the intersection, where it meets the
/// odd person, a friend of `a` on no square, whom the written statement never compares. SQL/PGQ
/// gives the written rows with the rule on and off: no 22G04 appears.
#[test]
fn the_graph_table_square_gives_its_rows_with_the_early_checks_on_and_off() {
    let db = squares();
    let condition = "b.id < d.id AND c.n <> 3";
    let want = Ok(written_rows(&db, condition));
    let query = square(Language::Sql, condition);
    let on = run(&db.session(), Language::Sql, &query);
    let off = run(
        &without(&db, PlannerRule::EarlyChecks),
        Language::Sql,
        &query,
    );
    assert_eq!(off, want, "early checks off");
    assert_eq!(on, want, "early checks on");
}

// 2. Predicate push-down and the checks lifted over an intersection.

/// Alix (1), Gus (2) and Jules (7) know each other's way; Mia ('m') knows Jules and Vincent
/// ('v') knows no one. Alix likes Gus.
fn few() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:Person {id: 1}), (gus:Person {id: 2}), (jules:Person {id: 7}), \
                (mia:Person {id: 'm'}), (:Person {id: 'v'}), \
                (alix)-[:KNOWS]->(gus), (gus)-[:KNOWS]->(alix), (alix)-[:KNOWS]->(jules), \
                (mia)-[:KNOWS]->(jules), (alix)-[:LIKES]->(gus)",
    )
    .unwrap();
    db
}

/// The written rows: the pairs whose ids are `pairs`.
fn pairs(pairs: &[(i64, i64)]) -> Answer {
    let mut rows: Vec<String> = pairs
        .iter()
        .map(|&(a, b)| format!("{:?}", [Value::Int64(a), Value::Int64(b)]))
        .collect();
    rows.sort();
    Ok(rows)
}

/// A comparison of the near end alone may move below the expand onto Vincent and Mia, who like
/// no one: push-down may put a filter that can raise below an expand when no check is written
/// before it (decided 2026-11-02, "written checks only"), so the statement either answers Alix's
/// row or raises the comparison's error (22G04). It never answers other rows; neither outcome is
/// asserted over the other.
#[test]
fn a_comparison_of_the_near_end_alone_answers_its_row_or_raises() {
    let db = few();
    let query = statement(
        Language::Sql,
        "(a:Person)-[:LIKES]->(b:Person)",
        "a.id < 5",
        &["a", "b"],
    );
    let answer = run(&db.session(), Language::Sql, &query);
    assert!(
        answer == pairs(&[(1, 2)]) || answer == Err("22G04".to_string()),
        "Alix's row or 22G04: {answer:?}"
    );
}

/// A check between the two hops a triangle closes over is lifted above the intersection, where
/// it sees only the rows that close: errors may disappear, never appear. Vincent, whom Gus
/// knows, closes no triangle: with the intersection off, the push-down leaves `c.id < 5` between
/// the hops, where SQL/PGQ meets him and raises.
#[test]
fn the_checks_lifted_over_an_intersection_raise_no_new_error() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:Person {id: 1, n: 1}), (gus:Person {id: 2, n: 2}), \
                (jules:Person {id: 4, n: 4}), (vincent:Person {id: 'v'}), \
                (alix)-[:KNOWS]->(gus), (gus)-[:KNOWS]->(jules), (jules)-[:KNOWS]->(alix), \
                (gus)-[:KNOWS]->(vincent)",
    )
    .unwrap();
    let pattern = "(a:Person {n: 1})-[:KNOWS]-(b:Person)-[:KNOWS]-(c:Person)-[:KNOWS]-(a)";
    for language in LANGUAGES {
        let query = statement(language, pattern, "c.id < 5", &["b", "c"]);
        let on = run(&db.session(), language, &query);
        let off = run(
            &without(&db, PlannerRule::IntersectExpand),
            language,
            &query,
        );
        assert!(
            no_error_appears(&on, &off),
            "{language:?}: on {on:?}, off {off:?}"
        );
    }
}

// 3. GQL and Cypher keep the move.

/// With the odd person in the graph, the GQL and Cypher squares still check `b` against `d`
/// below the intersection, and give the rows of the rule off.
#[test]
fn the_gql_and_cypher_squares_still_check_below_the_intersection() {
    let db = squares();
    let condition = "b.id < d.id AND c.n <> 3";
    for language in [Language::Gql, Language::Cypher] {
        let query = square(language, condition);
        let on = explain(&db.session(), language, &query);
        assert!(
            below_an_intersection(&on, "b.id Lt d.id"),
            "{language:?}:\n{on}"
        );
        let off = explain(&without(&db, PlannerRule::EarlyChecks), language, &query);
        assert!(
            !below_an_intersection(&off, "b.id Lt d.id"),
            "{language:?}:\n{off}"
        );
        let rows = run(&db.session(), language, &query);
        assert!(rows.as_ref().is_ok_and(|rows| !rows.is_empty()), "{rows:?}");
        assert_eq!(
            rows,
            run(&without(&db, PlannerRule::EarlyChecks), language, &query),
            "{language:?}"
        );
    }
}

// 4. Every operator `cannot_raise` lists, in every language.

/// The checks over `b` and `d` the early checks move under the intersection, where the odd
/// person meets each with a value of another kind (a string `id`, an integer `name`, a string
/// `v`). SQL/PGQ's `WHERE` has no label test and no `STARTS WITH`, `ENDS WITH` or `CONTAINS`
/// (its parser refuses them, 42001). A check whose rule-off run raises tells nothing, so every
/// rule-off run gives rows.
const CHECKS: &[(&str, &str, &[Language])] = &[
    ("=", "b.id = d.id", &LANGUAGES),
    ("<>", "b.id <> d.id", &LANGUAGES),
    ("<", "b.id < d.id", &LANGUAGES),
    ("<=", "b.id <= d.id", &LANGUAGES),
    (">", "b.id > d.id", &LANGUAGES),
    (">=", "b.id >= d.id", &LANGUAGES),
    ("STARTS WITH", "b.name STARTS WITH d.name", &NOT_SQL),
    ("ENDS WITH", "b.name ENDS WITH d.name", &NOT_SQL),
    ("CONTAINS", "b.name CONTAINS d.name", &NOT_SQL),
    ("IS NULL", "NOT (b.name IS NULL OR d.v IS NULL)", &LANGUAGES),
    (
        "IS NOT NULL",
        "b.name IS NOT NULL AND d.v IS NOT NULL",
        &LANGUAGES,
    ),
    ("hasLabel", "(b:Person OR d:Robot)", &NOT_SQL),
    (
        "cosine_similarity",
        "cosine_similarity(b.v, d.v) > 0.5",
        &LANGUAGES,
    ),
    (
        "cosine_distance",
        "cosine_distance(b.v, d.v) < 0.5",
        &LANGUAGES,
    ),
    (
        "euclidean_distance",
        "euclidean_distance(b.v, d.v) > 1.0",
        &LANGUAGES,
    ),
    ("dot_product", "dot_product(b.v, d.v) > 1.0", &LANGUAGES),
    (
        "manhattan_distance",
        "manhattan_distance(b.v, d.v) > 1.0",
        &LANGUAGES,
    ),
];

/// Each check, in each language, with the early checks on and off: errors may disappear, never
/// appear. Under SQL/PGQ the six comparisons raise on the odd person, so they must not move.
#[test]
fn every_listed_operator_raises_no_new_error_in_any_language() {
    let db = squares();
    let mut wrong = Vec::new();
    for (operator, check, languages) in CHECKS {
        for language in languages.iter().copied() {
            let query = square(language, check);
            let on = run(&db.session(), language, &query);
            let off = run(&without(&db, PlannerRule::EarlyChecks), language, &query);
            assert!(off.is_ok(), "{operator} in {language:?}, rule off: {off:?}");
            if !no_error_appears(&on, &off) {
                wrong.push(format!(
                    "{operator} in {language:?}: on {on:?}, off {off:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// 5. Every path that optimizes a SQL/PGQ statement plans it under SQL/PGQ's rule.

const PATH_CHECK: &str = "b.id < d.id";

fn sql_square() -> String {
    square(Language::Sql, PATH_CHECK)
}

/// `Session::execute_sql`, twice: the optimized plan and the cached one.
#[test]
fn execute_plans_the_square_under_the_sql_rule() {
    let db = squares();
    let want = Ok(written_rows(&db, PATH_CHECK));
    let session = db.session();
    for call in ["first", "cached"] {
        assert_eq!(run(&session, Language::Sql, &sql_square()), want, "{call}");
    }
    assert_eq!(
        answer(db.execute_language(&sql_square(), "sql", None)),
        want,
        "execute_language"
    );
}

/// `Session::execute_sql_with_params`: the prepared plan, on its first and later calls.
#[test]
fn a_prepared_statement_plans_the_square_under_the_sql_rule() {
    let db = squares();
    let want = Ok(written_rows(&db, PATH_CHECK));
    let query = sql_square().replace("{n: 3}", "{n: $anchor}");
    let session = db.session();
    for call in ["first", "prepared"] {
        let params = HashMap::from([("anchor".to_string(), Value::Int64(3))]);
        assert_eq!(
            answer(session.execute_sql_with_params(&query, params)),
            want,
            "{call}"
        );
    }
}

/// `EXPLAIN SELECT ...`: the comparison is not below the intersection.
#[test]
fn explain_plans_the_square_under_the_sql_rule() {
    let db = squares();
    let plan = explain(&db.session(), Language::Sql, &sql_square());
    assert!(!below_an_intersection(&plan, "b.id Lt d.id"), "{plan}");
}

/// `QueryProcessor::process` with `QueryLanguage::SqlPgq`.
#[test]
fn a_query_processor_plans_the_square_under_the_sql_rule() {
    let db = squares();
    let want = Ok(written_rows(&db, PATH_CHECK));
    let processor = QueryProcessor::for_lpg(db.store().unwrap());
    assert_eq!(
        answer(processor.process(&sql_square(), QueryLanguage::SqlPgq, None)),
        want
    );
}

/// The planner's key-column read (an equality on a key no index serves) answers as the scan's
/// filter does: the odd person's string `id` raises.
#[test]
fn a_key_column_read_raises_as_the_scan_does() {
    let db = squares();
    let query = "SELECT * FROM GRAPH_TABLE (MATCH (p:Person) WHERE p.id = 3 COLUMNS (p.n AS n))";
    for (route, session) in [
        ("planner", db.session()),
        ("plain", with_rules(&db, PlannerRules::plain())),
    ] {
        assert_eq!(
            answer(session.execute_sql(query)),
            Err(NOT_COMPARABLE.to_string()),
            "{route}"
        );
    }
}

/// The planner's per-row key seek through an index answers as the scan's filter does: the odd
/// person's string `id`, in the index, raises; so does the hash join on `p.id = b.n` with the seek
/// off.
#[test]
fn a_key_seek_raises_as_the_scan_does() {
    let db = squares();
    db.execute("CREATE INDEX person_id FOR (p:Person) ON (p.id)")
        .unwrap();
    let query = "SELECT * FROM GRAPH_TABLE (MATCH (a:Person {n: 3})-[:KNOWS]-(b:Person), (p:Person) \
         WHERE p.id = b.n COLUMNS (p.n AS n))";
    let seek = |session: &Session| explain(session, Language::Sql, query).contains("[index: id]");
    assert!(seek(&db.session()), "the route under test");
    assert!(!seek(&without(&db, PlannerRule::KeySeek)), "the route off");
    for (route, session) in [
        ("planner", db.session()),
        ("hash join", without(&db, PlannerRule::KeySeek)),
        ("plain", with_rules(&db, PlannerRules::plain())),
    ] {
        assert_eq!(
            answer(session.execute_sql(query)),
            Err(NOT_COMPARABLE.to_string()),
            "{route}"
        );
    }
}

// 6. A join on an equality of two values answers as the comparison of every pair does.

/// The answer of `query` under every plan: all rules, each rule a value join can give way to off,
/// and none. They agree, and one of them joins by hash.
fn every_plan_answers(db: &GrafeoDB, query: &str, want: &Answer) {
    let hashed = without(db, PlannerRule::KeySeek);
    let plan = explain(&hashed, Language::Sql, query);
    assert!(plan.contains("[hash join"), "the route under test:\n{plan}");
    for (route, session) in [
        ("all rules", db.session()),
        ("hash join", hashed),
        ("no hash join", without(db, PlannerRule::ValueJoin)),
        ("plain", with_rules(db, PlannerRules::plain())),
    ] {
        assert_eq!(
            &run(&session, Language::Sql, query),
            want,
            "{route}: {query}"
        );
    }
}

/// Files and their readers, joined by values: `f.k` against `r.k`.
fn joined(condition: &str) -> String {
    format!(
        "SELECT * FROM GRAPH_TABLE (MATCH (f:File), (r:Reader) WHERE {condition} \
         COLUMNS (f.id AS f, r.id AS r))"
    )
}

/// Two kinds meet in one pair: the join raises, whichever side holds the other kind, and
/// wherever in its rows; numbers of two numeric kinds are one kind, and a null meets nothing.
#[test]
fn a_hash_join_raises_where_two_kinds_meet() {
    let raises = || Err(NOT_COMPARABLE.to_string());
    let files = "(:File {id: 1, k: 1}), (:File {id: 2, k: 2.0})";
    let readers = "(:Reader {id: 1, k: 1.0}), (:Reader {id: 2, k: 2}), (:Reader {id: 3})";
    for (graph, want) in [
        (format!("{files}, {readers}"), pairs(&[(1, 1), (2, 2)])),
        (
            format!("{files}, {readers}, (:File {{id: 3, k: 'x'}})"),
            raises(),
        ),
        (
            format!("{files}, {readers}, (:Reader {{id: 4, k: true}})"),
            raises(),
        ),
        (
            format!("{files}, (:File {{id: 3, k: 'x'}}), (:Reader {{id: 3}})"),
            pairs(&[]),
        ),
        (
            "(:File {id: 1, k: 'x'}), (:Reader {id: 1, k: 'x'}), (:Reader {id: 2, k: 'y'})"
                .to_string(),
            pairs(&[(1, 1)]),
        ),
    ] {
        let db = GrafeoDB::new_in_memory();
        db.execute(&format!("INSERT {graph}")).unwrap();
        every_plan_answers(&db, &joined("f.k = r.k"), &want);
    }
}

/// A check written before the equality, on either side, on both or beside another key, rejects
/// the pairs of two kinds first, as the comparison of every pair does: the join raises no new
/// error. Written after it, it comes too late.
#[test]
fn a_check_written_before_the_key_comes_first() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:File {id: 1, k: 1, s: 1, t: 1}), (:File {id: 2, k: 'x', s: 2, t: 2}), \
                (:Reader {id: 1, k: 1, s: 1, t: 0}), (:Reader {id: 2, k: 'x', s: 2, t: 2})",
    )
    .unwrap();
    for (condition, want) in [
        ("f.s = 1 AND r.s = 1 AND f.k = r.k", pairs(&[(1, 1)])),
        ("f.s = r.s AND f.k = r.k", pairs(&[(1, 1), (2, 2)])),
        ("f.s + r.s <> 3 AND f.k = r.k", pairs(&[(1, 1), (2, 2)])),
        ("f.t > r.t AND f.s = r.s AND f.k = r.k", pairs(&[(1, 1)])),
        ("f.k = r.k AND f.s = r.s", Err(NOT_COMPARABLE.to_string())),
    ] {
        every_plan_answers(&db, &joined(condition), &want);
    }
}

/// GQL and Cypher find two kinds unequal: their joins keep the rows they had.
#[test]
fn gql_and_cypher_join_two_kinds_without_an_error() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (:File {id: 1, k: 1}), (:File {id: 2, k: 'x'}), \
                (:Reader {id: 1, k: 1.0}), (:Reader {id: 2, k: 'x'})",
    )
    .unwrap();
    for language in NOT_SQL {
        let query = "MATCH (f:File), (r:Reader) WHERE f.k = r.k RETURN f.id, r.id";
        for session in [db.session(), with_rules(&db, PlannerRules::plain())] {
            assert_eq!(
                run(&session, language, query),
                pairs(&[(1, 1), (2, 2)]),
                "{language:?}"
            );
        }
    }
}

// 7. A comparison never overtakes a check written before it.

/// Mia knows Alix and Gus; Gus, who is no `active` person and no `Member`, has a string `k`.
fn members() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (mia:Person {id: 0, k: 'm', active: 1}), \
                (alix:Person&Member {id: 1, k: 5, active: 1}), \
                (gus:Person {id: 2, k: 'x', active: 0}), \
                (mia)-[:KNOWS]->(alix), (mia)-[:KNOWS]->(gus), \
                (alix)-[:KNOWS]->(mia), (gus)-[:KNOWS]->(mia)",
    )
    .unwrap();
    db
}

/// A comparison that meets two kinds only on rows a check before it rejects answers the rows:
/// the check on the same node, on the other end of the hop, the pattern's own label at the far
/// end, and a check of a node three hops on.
#[test]
fn a_comparison_stays_behind_the_checks_written_before_it() {
    let db = members();
    for (pattern, condition, columns, want) in [
        (
            "(a:Person)-[:KNOWS]->(b:Person)",
            "b.active = 1 AND b.id > 0 AND b.k = 5",
            ["a", "b"],
            pairs(&[(0, 1)]),
        ),
        (
            "(a:Person)-[:KNOWS]->(b:Person)",
            "b.id = 0 AND a.active = 1 AND a.k = 5",
            ["a", "b"],
            pairs(&[(1, 0)]),
        ),
        (
            "(a:Person {id: 0})-[:KNOWS]->(b:Member)",
            "b.k = 5",
            ["a", "b"],
            pairs(&[(0, 1)]),
        ),
        (
            "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)",
            "c.id > 0 AND c.active = 1 AND c.k = 5",
            ["b", "c"],
            pairs(&[(0, 1), (0, 1)]),
        ),
    ] {
        let query = statement(Language::Sql, pattern, condition, &columns);
        for (route, session) in [
            ("all rules", db.session()),
            ("plain", with_rules(&db, PlannerRules::plain())),
        ] {
            assert_eq!(
                run(&session, Language::Sql, &query),
                want,
                "{route}: {query}"
            );
        }
    }
}

/// In a cycle whose second relation is the cheap one, a comparison on that relation is written
/// after a check of the first: the search may not start there when it would meet the odd kind
/// the check rejects. A lone comparison, on the first relation, keeps its place at the start.
/// With `c.n >= 0 AND b.id = 3` both checks sit on the hop from `b` to `c`, which no written check
/// of another relation precedes: it may start there, and so compare the odd person's id on a part
/// row the whole pattern never matches, as a check below an expand may. That statement gives its
/// rows or 22G04.
#[test]
fn the_join_search_starts_at_no_comparison_written_second() {
    let db = squares();
    let cycle = "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)-[:KNOWS]->(a:Person)";
    let gql = statement(
        Language::Gql,
        cycle,
        "c.n >= 0 AND b.id = 3",
        &["a", "b", "c"],
    );
    let want = run(&db.session(), Language::Gql, &gql);
    let query = statement(
        Language::Sql,
        cycle,
        "c.n >= 0 AND b.id = 3",
        &["a", "b", "c"],
    );
    let on = run(&db.session(), Language::Sql, &query);
    assert!(
        on == want || on == Err(NOT_COMPARABLE.to_string()),
        "{on:?}, GQL {want:?}"
    );
    for condition in [
        "a.n >= 0 AND b.id = 3",
        "c.n >= 0 AND b.n >= 0 AND a.id < 9",
    ] {
        let gql = statement(Language::Gql, cycle, condition, &["a", "b", "c"]);
        let want = run(&db.session(), Language::Gql, &gql);
        let query = statement(Language::Sql, cycle, condition, &["a", "b", "c"]);
        let plain = run(
            &with_rules(&db, PlannerRules::plain()),
            Language::Sql,
            &query,
        );
        let on = run(&db.session(), Language::Sql, &query);
        assert!(
            no_error_appears(&on, &plain),
            "{condition}: {on:?}, plain {plain:?}"
        );
        assert!(
            on == want || on.is_err(),
            "{condition}: {on:?}, GQL {want:?}"
        );
    }
}

/// graph-bench's SQL/PGQ triangle (`early_checks.rs`'s `sql_cycles_keep_their_pinned_start`),
/// with `b` and `c` as written in `nodes`, under `condition`.
fn triangle(nodes: [&str; 2], condition: &str) -> String {
    let [b, c] = nodes;
    format!(
        "SELECT count(*) AS triangles FROM GRAPH_TABLE (\
         MATCH (a:Person)-[k1:KNOWS]-({b})-[k2:KNOWS]-({c})-[k3:KNOWS]-(a:Person) \
         WHERE {condition} COLUMNS (c.id AS cid))"
    )
}

/// The plan of `query` with `$personId` 3.
fn explain_pinned(session: &Session, query: &str) -> String {
    let params = HashMap::from([("personId".to_string(), Value::Int64(3))]);
    plan_text(
        &session
            .execute_sql_with_params(&format!("EXPLAIN {query}"), params)
            .unwrap_or_else(|error| panic!("EXPLAIN {query}: {error}")),
    )
}

/// Where `check` is evaluated in `plan`, in the order the plan runs: lower lines first, and
/// within a line, left first.
fn run_place(plan: &str, check: &str) -> Option<(usize, usize)> {
    let lines: Vec<&str> = plan.lines().collect();
    lines
        .iter()
        .enumerate()
        .find_map(|(at, line)| line.find(check).map(|column| (lines.len() - at, column)))
}

/// Whether the filter on `check` reads `variable` right off its scan, by its key: the pinned start.
fn starts_pinned(plan: &str, check: &str, variable: &str) -> bool {
    let scan = format!("NodeScan ({variable}:Person)");
    plan.lines().collect::<Vec<_>>().windows(2).any(|pair| {
        pair[0].contains(check)
            && (pair[0].contains("[key column") || pair[0].contains("[index"))
            && pair[1].contains(&scan)
    })
}

/// A pin at `a` written after a check of another node, in `WHERE` or as the inline property map
/// of `b` or `c` (written checks both; labels and the pattern's shape are none), may raise under
/// SQL/PGQ, so it runs after that check: the search does not start at `a` with it. The lone pin
/// keeps its start, as `sql_cycles_keep_their_pinned_start` pins.
#[test]
fn a_pin_written_after_another_check_does_not_lead() {
    let db = squares();
    let plain = ["b:Person", "c:Person"];
    for (nodes, condition, first) in [
        (plain, "b.code = 5 AND a.id = $personId", "b.code Eq 5"),
        (
            ["b:Person {active: 1}", "c:Person"],
            "a.id = $personId",
            "b.active Eq 1",
        ),
        (
            ["b:Person", "c:Person {active: 1}"],
            "a.id = $personId",
            "c.active Eq 1",
        ),
    ] {
        let query = triangle(nodes, condition);
        for session in [db.session(), without(&db, PlannerRule::EarlyChecks)] {
            let plan = explain_pinned(&session, &query);
            let pin = run_place(&plan, "a.id Eq 3").expect(&plan);
            let check = run_place(&plan, first).expect(&plan);
            assert!(check < pin, "{first} runs before the pin:\n{plan}");
            assert!(!starts_pinned(&plan, "a.id Eq 3", "a"), "{plan}");
        }
    }
}

/// A lone pin on a node the pattern reaches later is written before every other check: the search
/// may start there, read by its key, as GQL does.
#[test]
fn a_lone_pin_on_a_later_node_keeps_its_start() {
    let db = squares();
    let query = triangle(["b:Person", "c:Person"], "c.id = $personId");
    let gql = "MATCH (a:Person)-[k1:KNOWS]-(b:Person)-[k2:KNOWS]-(c:Person)-[k3:KNOWS]-(a:Person) \
         WHERE c.id = 3 RETURN count(*)";
    let oracle = explain(&db.session(), Language::Gql, gql);
    assert!(starts_pinned(&oracle, "c.id Eq 3", "c"), "GQL:\n{oracle}");
    for session in [db.session(), without(&db, PlannerRule::EarlyChecks)] {
        let plan = explain_pinned(&session, &query);
        assert!(starts_pinned(&plan, "c.id Eq 3", "c"), "{plan}");
    }
}

/// The check written first on a hop holds for the comparison after it on that hop, wherever the
/// search starts: Mia's string id meets `b.id = 3` only on her triangle, whose `c` (Butch, n -1)
/// fails `c.n >= 0`. Every plan gives Jules's row and no error.
#[test]
fn a_check_written_first_on_a_hop_still_guards_the_comparison_after_it() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:Person {id: 1, n: 1}), (mia:Person {id: 'm', n: 2}), \
                (butch:Person {id: 4, n: -1}), \
                (alix)-[:KNOWS]->(mia), (mia)-[:KNOWS]->(butch), (butch)-[:KNOWS]->(alix), \
                (gus:Person {id: 5, n: 5}), (jules:Person {id: 3, n: 3}), \
                (vincent:Person {id: 6, n: 6}), \
                (gus)-[:KNOWS]->(jules), (jules)-[:KNOWS]->(vincent), (vincent)-[:KNOWS]->(gus)",
    )
    .unwrap();
    let cycle = "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)-[:KNOWS]->(a:Person)";
    let query = statement(
        Language::Sql,
        cycle,
        "c.n >= 0 AND b.id = 3",
        &["a", "b", "c"],
    );
    let want = Ok(vec![format!(
        "{:?}",
        [Value::Int64(5), Value::Int64(3), Value::Int64(6)]
    )]);
    for (route, session) in [
        ("all rules", db.session()),
        ("no early checks", without(&db, PlannerRule::EarlyChecks)),
        ("plain", with_rules(&db, PlannerRules::plain())),
    ] {
        assert_eq!(run(&session, Language::Sql, &query), want, "{route}");
    }
}

/// A check that may raise stays behind a check written before it on another node, in every
/// language: Vincent's `k` is 0, and his one friend, Gus, fails the inline `{active: 1}`, so the
/// written statement never divides by it. Jules's row, and no error.
#[test]
fn a_division_stays_behind_an_inline_check_of_another_node() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (vincent:Person {id: 1, k: 0}), (gus:Person {id: 2, active: 0}), \
                (jules:Person {id: 3, k: 5}), (mia:Person {id: 4, active: 1}), \
                (vincent)-[:KNOWS]->(gus), (jules)-[:KNOWS]->(mia)",
    )
    .unwrap();
    for language in LANGUAGES {
        let query = statement(
            language,
            "(a:Person)-[:KNOWS]->(b:Person {active: 1})",
            "10 / a.k > 0",
            &["a", "b"],
        );
        for (route, session) in [
            ("all rules", db.session()),
            ("plain", with_rules(&db, PlannerRules::plain())),
        ] {
            assert_eq!(
                run(&session, language, &query),
                pairs(&[(3, 4)]),
                "{language:?}, {route}"
            );
        }
    }
}

// 8. The early guard of a comparison that may raise.

/// The routes every guard test runs: the guard is the optimizer's, so the plain plan is the
/// written statement.
fn routes(db: &GrafeoDB) -> [(&'static str, Session); 3] {
    [
        ("all rules", db.session()),
        ("no early checks", without(db, PlannerRule::EarlyChecks)),
        ("plain", with_rules(db, PlannerRules::plain())),
    ]
}

/// Mia's string id meets Butch's integer one at the written `b.id < c.id`: the early guard keeps
/// a row of two kinds, so the comparison in its written place still raises, on every route.
#[test]
fn a_row_of_two_kinds_still_raises_at_the_written_comparison() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:Person {id: 1}), (mia:Person {id: 'm'}), (butch:Person {id: 4}), \
                (alix)-[:KNOWS]->(mia), (mia)-[:KNOWS]->(butch), (butch)-[:KNOWS]->(alix)",
    )
    .unwrap();
    let cycle = "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)-[:KNOWS]->(a:Person)";
    let query = statement(
        Language::Sql,
        cycle,
        "a.id = 1 AND b.id < c.id",
        &["a", "b", "c"],
    );
    for (route, session) in routes(&db) {
        assert_eq!(
            run(&session, Language::Sql, &query),
            Err(NOT_COMPARABLE.to_string()),
            "{route}"
        );
    }
}

/// Vincent's `k` is 0, so the division written first raises on his row, where `a.n < b.n`
/// is false. A guard cannot keep the rows a division raises on, so `a.n < b.n` gets none and
/// waits in its written place: the statement raises the division's error (22012) on every
/// route, as with the rules off.
#[test]
fn a_division_written_first_still_raises_where_the_comparison_is_false() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (gus:Person {id: 1, n: 5}), (mia:Person {id: 2, n: 1}), \
                (vincent:Person {id: 3, k: 0}), \
                (gus)-[:KNOWS]->(mia), (mia)-[:KNOWS]->(vincent), \
                (jules:Person {id: 4, n: 1}), (butch:Person {id: 5, n: 2}), \
                (django:Person {id: 6, k: 5}), \
                (jules)-[:KNOWS]->(butch), (butch)-[:KNOWS]->(django)",
    )
    .unwrap();
    let path = "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)";
    let query = statement(
        Language::Sql,
        path,
        "10 / c.k > 0 AND a.n < b.n",
        &["a", "b", "c"],
    );
    for (route, session) in routes(&db) {
        let answer = run(&session, Language::Sql, &query);
        assert_eq!(answer, Err("22012".to_string()), "{route}");
    }
}

/// Mia's integer id meets Vincent's string `k` at `b.id < c.k`, written first, on the row where
/// `a.n < b.n` is false. The guard of `a.n < b.n` keeps the rows the comparison written before
/// it raises on, so the statement raises 22G04 on every route instead of giving no rows.
#[test]
fn a_comparison_of_two_kinds_written_first_still_raises_where_the_later_one_is_false() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (gus:Person {id: 1, n: 5}), (mia:Person {id: 2, n: 1}), \
                (vincent:Person {id: 3, k: 'x'}), \
                (gus)-[:KNOWS]->(mia), (mia)-[:KNOWS]->(vincent)",
    )
    .unwrap();
    let path = "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)";
    let query = statement(
        Language::Sql,
        path,
        "b.id < c.k AND a.n < b.n",
        &["a", "b", "c"],
    );
    for (route, session) in routes(&db) {
        let answer = run(&session, Language::Sql, &query);
        assert_eq!(answer, Err("22G04".to_string()), "{route}");
    }
}

/// `rand() < 0`, written first, is false on every row and stays where it is written (a volatile
/// call), so Gus's string `k` never reaches `b.k = 5`: SQL/PGQ gives no rows on every route. A
/// call may raise, so no guard is made after it and the comparison waits in place; the test pins
/// that order should a guard ever be made after a check that stays in place.
#[test]
fn a_comparison_stays_behind_a_volatile_check_written_before_it() {
    let db = members();
    let query = statement(
        Language::Sql,
        "(a:Person)-[:KNOWS]->(b:Person)",
        "rand() < 0 AND b.k = 5",
        &["a", "b"],
    );
    for (route, session) in routes(&db) {
        assert_eq!(
            run(&session, Language::Sql, &query),
            Ok(Vec::new()),
            "{route}"
        );
    }
}

/// Gus has no `n`: `a.n < b.n` is null on his rows. The comparison waits behind
/// `c.k IS NOT NULL`, written before it, which cannot raise, while its guard drops Gus's rows
/// right after `b`'s hop; the comparison would drop them in place. SQL/PGQ gives GQL's rows on
/// every route.
#[test]
fn a_null_is_dropped_by_the_guard_and_by_the_comparison() {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (alix:Person {id: 1, n: 1}), (gus:Person {id: 2}), (mia:Person {id: 3, k: 1}), \
                (jules:Person {id: 4, n: 2}), (butch:Person {id: 5, k: 1}), \
                (alix)-[:KNOWS]->(gus), (gus)-[:KNOWS]->(mia), \
                (alix)-[:KNOWS]->(jules), (jules)-[:KNOWS]->(butch)",
    )
    .unwrap();
    let path = "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)";
    let condition = "c.k IS NOT NULL AND a.n < b.n";
    let want = run(
        &db.session(),
        Language::Gql,
        &statement(Language::Gql, path, condition, &["a", "b", "c"]),
    );
    assert_eq!(
        want,
        Ok(vec![format!(
            "{:?}",
            [Value::Int64(1), Value::Int64(4), Value::Int64(5)]
        )])
    );
    let query = statement(Language::Sql, path, condition, &["a", "b", "c"]);
    for (route, session) in routes(&db) {
        assert_eq!(run(&session, Language::Sql, &query), want, "{route}");
    }
    let plan = explain(&db.session(), Language::Sql, &query);
    let guard = run_place(&plan, "a.n OfTwoKinds b.n").expect(&plan);
    let check = run_place(&plan, "IsNotNull c.k").expect(&plan);
    assert!(guard < check, "the guard runs before c's check:\n{plan}");
}

/// graph-bench's SQL/PGQ square: `b.id < d.id` may raise, so it waits for the checks written
/// before it, while its guard runs as soon as `b` and `d` are bound, as GQL runs the comparison,
/// and the search closes the square on `c` by intersection, as GQL does.
#[test]
fn the_square_guards_its_comparison_before_the_intersection() {
    let db = squares();
    let query = "SELECT count(*) AS cycles FROM GRAPH_TABLE (\
         MATCH (a:Person)-[k1:KNOWS]-(b:Person)-[k2:KNOWS]-(c:Person)-[k3:KNOWS]-(d:Person)-[k4:KNOWS]-(a:Person) \
         WHERE a.id = $personId AND b.id < d.id AND c.id <> $personId COLUMNS (c.id AS cid))";
    let plan = explain_pinned(&db.session(), query);
    let mark = run_place(&plan, MARK).expect(&plan);
    let guard = run_place(&plan, "b.id OfTwoKinds d.id").expect(&plan);
    assert!(
        guard < mark,
        "the guard runs before the intersection:\n{plan}"
    );
    assert!(starts_pinned(&plan, "a.id Eq 3", "a"), "{plan}");
}

// 9. A lookup by key raises only where no written check runs before its equality.

/// Mia knows every person; the odd person, Vincent, has a string `id`, an `n` that leaves
/// `10 / p.n` at 0 and an `s` of 0, so each check written before the key drops him. Butch is a
/// member and no person: an index on people leaves him to the column.
fn keyed(indexed: bool) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute(
        "INSERT (mia:Hub {n: 3}), \
                (alix:Person {id: 1, n: 1, s: 1}), (gus:Person {id: 3, n: 1, s: 1}), \
                (jules:Person {id: 5, n: 3, s: 1}), (vincent:Person {id: 'v', n: 100, s: 0}), (:Member {id: 7, n: 1, s: 1}), \
                (mia)-[:KNOWS]->(alix), (mia)-[:KNOWS]->(gus), (mia)-[:KNOWS]->(jules), \
                (mia)-[:KNOWS]->(vincent)",
    )
    .unwrap();
    if indexed {
        db.execute("CREATE INDEX person_id FOR (p:Person) ON (p.id)")
            .unwrap();
    }
    db
}

/// One way the planner reads a key.
struct Lookup {
    name: &'static str,
    /// Whether the graph has the index on `id`.
    indexed: bool,
    /// The statement, with `{}` for its condition.
    shape: &'static str,
    /// The condition the lookup reads.
    key: &'static str,
    /// The hint `EXPLAIN` shows for the route (another equality written first may be the key it
    /// reads).
    hint: &'static str,
}

const PEOPLE: &str = "SELECT * FROM GRAPH_TABLE (MATCH (p:Person) WHERE {} COLUMNS (p.n AS n))";

const LOOKUPS: [Lookup; 7] = [
    Lookup {
        name: "key column",
        indexed: false,
        shape: PEOPLE,
        key: "p.id = 3",
        hint: "[key column:",
    },
    Lookup {
        name: "key column of a list",
        indexed: false,
        shape: PEOPLE,
        key: "p.id IN [3]",
        hint: "[key column:",
    },
    Lookup {
        name: "index",
        indexed: true,
        shape: PEOPLE,
        key: "p.id = 3",
        hint: "[index:",
    },
    Lookup {
        name: "index of a list",
        indexed: true,
        shape: PEOPLE,
        key: "p.id IN [3]",
        hint: "[index:",
    },
    Lookup {
        name: "indexes and remainder",
        indexed: true,
        shape: "SELECT * FROM GRAPH_TABLE (MATCH (p:Person|Member) WHERE {} COLUMNS (p.n AS n))",
        key: "p.id = 3",
        hint: "[indexes and remainder:",
    },
    Lookup {
        name: "expand to key",
        indexed: true,
        shape: "SELECT * FROM GRAPH_TABLE (MATCH (h:Hub)-[:KNOWS]->(p:Person) WHERE {} \
                COLUMNS (p.n AS n))",
        key: "p.id = 3",
        hint: "[expand to key:",
    },
    Lookup {
        name: "seek",
        indexed: true,
        shape: "SELECT * FROM GRAPH_TABLE (MATCH (h:Hub)-[:KNOWS]->(b:Person), (p:Person) \
                WHERE {} COLUMNS (p.n AS n, b.n AS b))",
        key: "p.id = b.n",
        hint: "[index:",
    },
];

impl Lookup {
    /// The statement with `condition`, which still reads the key: `EXPLAIN` shows the route.
    fn statement(&self, db: &GrafeoDB, condition: &str) -> String {
        let query = self.shape.replace("{}", condition);
        let plan = explain(&db.session(), Language::Sql, &query);
        assert!(
            plan.contains(self.hint),
            "{} is still chosen: {query}\n{plan}",
            self.name
        );
        query
    }
}

/// The checks written beside the key, all on the node the key reads, and whether they drop the
/// odd person: a division, a comparison, another equality, and a check that holds everywhere.
const CHECKS_BESIDE_THE_KEY: [(&str, bool); 4] = [
    ("10 / p.n > 0", true),
    ("p.s > 0", true),
    (ANOTHER_EQUALITY, true),
    (ALWAYS_TRUE, false),
];

const ANOTHER_EQUALITY: &str = "p.s = 1";

/// The check beside the key that reads no variable, and holds everywhere.
const ALWAYS_TRUE: &str = "false IS NOT NULL";

/// A written check before the key on the same node runs first in the written plan: where it drops
/// the odd person, every route answers the written rows, never the key's 22G04; where it keeps
/// him, a route answers the written error or rows. Each route still reads the key.
#[test]
fn a_check_written_before_the_key_runs_before_its_lookup() {
    for lookup in LOOKUPS {
        let db = keyed(lookup.indexed);
        for (check, drops) in CHECKS_BESIDE_THE_KEY {
            let query = lookup.statement(&db, &format!("{check} AND {}", lookup.key));
            let written = run(
                &with_rules(&db, PlannerRules::plain()),
                Language::Sql,
                &query,
            );
            if drops {
                assert!(
                    written.is_ok(),
                    "{}: the written plan answers: {written:?}",
                    lookup.name
                );
            } else {
                assert_eq!(
                    written,
                    Err(NOT_COMPARABLE.to_string()),
                    "{}: {query}",
                    lookup.name
                );
            }
            for (route, session) in [
                ("all rules", db.session()),
                ("no early checks", without(&db, PlannerRule::EarlyChecks)),
            ] {
                let on = run(&session, Language::Sql, &query);
                assert!(
                    no_error_appears(&on, &written),
                    "{}, {route}: {query}\n  on {on:?}\n  written {written:?}",
                    lookup.name
                );
            }
        }
    }
}

/// With nothing written before it, alone or with a check after it, the key's lookup raises on
/// the odd person as the scan does, on every route: a check after the key is never taken for
/// one before it.
#[test]
fn a_key_written_first_still_raises_on_every_lookup() {
    for lookup in LOOKUPS {
        let db = keyed(lookup.indexed);
        // Another equality after the key may be the key read instead: an index declines on two
        // kinds, and an equality outranks a list.
        let conditions = std::iter::once(lookup.key.to_string()).chain(
            CHECKS_BESIDE_THE_KEY
                .iter()
                .filter(|(check, _)| *check != ANOTHER_EQUALITY)
                .map(|(check, _)| format!("{} AND {check}", lookup.key)),
        );
        for condition in conditions {
            let query = lookup.statement(&db, &condition);
            let written = run(
                &with_rules(&db, PlannerRules::plain()),
                Language::Sql,
                &query,
            );
            assert_eq!(
                written,
                Err(NOT_COMPARABLE.to_string()),
                "{}, plain: {query}",
                lookup.name
            );
            // The planner places a condition that reads no variable first on the label-union
            // shape, so it comes before the key there and the error may only disappear.
            let first_there = lookup.shape.contains('|') && condition.ends_with(ALWAYS_TRUE);
            for (route, session) in [
                ("all rules", db.session()),
                ("no early checks", without(&db, PlannerRule::EarlyChecks)),
            ] {
                let on = run(&session, Language::Sql, &query);
                if first_there {
                    assert!(
                        no_error_appears(&on, &written),
                        "{}, {route}: {query}\n  on {on:?}",
                        lookup.name
                    );
                } else {
                    assert_eq!(on, written, "{}, {route}: {query}", lookup.name);
                }
            }
        }
    }
}

/// [`keyed`], but with the one odd `id` on a node no pattern reads: Vincent's `id` is an integer,
/// and `(:Other {id: 'x'})` is outside every pattern, the label union included.
fn keyed_apart(indexed: bool) -> GrafeoDB {
    let db = keyed(indexed);
    db.execute("MATCH (p:Person {n: 100}) SET p.id = 9")
        .unwrap();
    db.execute("INSERT (:Other {id: 'x', n: 1, s: 1})").unwrap();
    db
}

/// With the key first and the only odd `id` on a node outside the pattern, every route answers
/// the written plan's rows: a lookup that checks kinds meets only the nodes the pattern reads.
#[test]
fn a_key_written_first_raises_on_no_node_outside_the_pattern() {
    for lookup in LOOKUPS {
        let db = keyed_apart(lookup.indexed);
        let query = lookup.statement(&db, lookup.key);
        let written = run(
            &with_rules(&db, PlannerRules::plain()),
            Language::Sql,
            &query,
        );
        assert!(
            written.is_ok(),
            "{}: the written plan answers: {written:?}",
            lookup.name
        );
        for (route, session) in [
            ("all rules", db.session()),
            ("no early checks", without(&db, PlannerRule::EarlyChecks)),
        ] {
            assert_eq!(
                run(&session, Language::Sql, &query),
                written,
                "{}, {route}: {query}",
                lookup.name
            );
        }
    }
}

/// Nine people of mixed kinds (`k` an integer, a float, a string, a boolean or missing; `id` now
/// and then a string; some also `Member`), who know 27 others at random, drawn from `seed`.
fn mixed(seed: u64) -> GrafeoDB {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut next = move |bound: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % bound
    };
    let db = GrafeoDB::new_in_memory();
    let size = 9;
    for i in 0..size {
        let k = match next(6) {
            0 => format!(", k: {}", next(5)),
            1 => format!(", k: {}.0", next(5)),
            2 => ", k: 'x'".to_string(),
            3 => ", k: true".to_string(),
            _ => String::new(),
        };
        let n = if next(4) == 0 {
            String::new()
        } else {
            format!(", n: {}", next(5))
        };
        let active = format!(", active: {}", next(2));
        let id = if next(7) == 0 {
            format!("'s{i}'")
        } else {
            i.to_string()
        };
        let label = if next(3) == 0 {
            "Person&Member"
        } else {
            "Person"
        };
        db.execute(&format!(
            "INSERT (:{label} {{id: {id}, i: {i}{k}{n}{active}}})"
        ))
        .unwrap();
    }
    for _ in 0..(size * 3) {
        let (a, b) = (next(size), next(size));
        db.execute(&format!(
            "MATCH (a:Person {{i: {a}}}), (b:Person {{i: {b}}}) INSERT (a)-[:KNOWS]->(b)"
        ))
        .unwrap();
    }
    db
}

/// Every pair of checks (and some triples) over one hop, two hops, a pinned hop and a triangle, on
/// six mixed graphs: the optimized statement raises no error where the written one gives rows,
/// and gives its rows otherwise, with the early checks on and off.
#[test]
fn optimized_statements_raise_no_new_error_on_mixed_graphs() {
    let patterns: [(&str, &[&str]); 4] = [
        ("(a:Person)-[:KNOWS]->(b:Person)", &["a", "b"]),
        ("(a:Person)-[:KNOWS]->(b:Person {active: 1})", &["a", "b"]),
        (
            "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)",
            &["a", "b", "c"],
        ),
        (
            "(a:Person)-[:KNOWS]->(b:Person)-[:KNOWS]->(c:Person)-[:KNOWS]->(a:Person)",
            &["a", "b", "c"],
        ),
    ];
    let two = [
        "a.k < b.k",
        "b.active = 1",
        "a.k = 1",
        "b.k = a.k",
        "b.k <> 2",
        "a.n < b.n",
        "b.k IS NOT NULL",
        "10 / a.n > 0",
        "a.id = 3",
    ];
    let three = [
        "c.n >= 0",
        "b.k < c.k",
        "c.active = 1",
        "a.k = c.k",
        "c.k = 'x'",
        "c.id < b.id",
    ];
    let (mut runs, mut bad) = (0, Vec::new());
    for seed in 1..=6 {
        let db = mixed(seed);
        let plain = with_rules(&db, PlannerRules::plain());
        for (pattern, columns) in patterns {
            let mut pool: Vec<&str> = two.to_vec();
            if columns.len() == 3 {
                pool.extend(three);
            }
            let mut conditions = Vec::new();
            for x in &pool {
                for y in &pool {
                    if x != y {
                        conditions.push(format!("{x} AND {y}"));
                    }
                }
            }
            for (i, x) in pool.iter().enumerate() {
                let y = pool[(i * 7 + 3) % pool.len()];
                let z = pool[(i * 5 + 1) % pool.len()];
                if x != &y && y != z && x != &z {
                    conditions.push(format!("{x} AND {y} AND {z}"));
                }
            }
            for condition in conditions {
                let query = statement(Language::Sql, pattern, &condition, columns);
                let written = run(&plain, Language::Sql, &query);
                for (route, session) in [
                    ("all rules", db.session()),
                    ("no early checks", without(&db, PlannerRule::EarlyChecks)),
                ] {
                    runs += 1;
                    let on = run(&session, Language::Sql, &query);
                    if !no_error_appears(&on, &written) {
                        bad.push(format!(
                            "seed {seed}, {route}: {query}\n  on {on:?}\n  written {written:?}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {runs}:\n{}",
        bad.len(),
        bad.join("\n")
    );
}
