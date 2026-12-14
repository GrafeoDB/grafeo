//! A `STARTS WITH` on a key no index serves reads the key's column for the strings that start with
//! the text, instead of reading every node's value in the scan's filter.
//!
//! The answer is the scan's and its filter's, for every kind of value and every prefix, hot,
//! reopened and thawed; the plan shows the read and the rule or an index takes it away; and
//! `rows_scanned` says the column's bounds rule out what cannot start with the text.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main key_column_prefix::
//! ```

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use grafeo_engine::query::optimizer::{PlannerRule, PlannerRules};
use grafeo_engine::session::Session;

/// Rows of a row group: a column past this spans groups.
const GROUP: i64 = 65_536;

/// Strings of every shape a prefix meets, and values of other kinds, which start with nothing.
fn every_value() -> Vec<Value> {
    vec![
        Value::from(""),
        Value::from("A"),
        Value::from("Alix"),
        Value::from("Alixander"),
        Value::from("alix"),
        Value::from("42"),
        Value::from("420"),
        Value::from("Zürich"),
        Value::from("Zug"),
        Value::from("東京"),
        Value::from("東"),
        Value::from("Pied Piper"),
        Value::from("Hooli 300"),
        Value::from(format!("{}{}", "a".repeat(20), "01").as_str()),
        Value::from(format!("{}{}", "a".repeat(20), "02").as_str()),
        Value::Int64(42),
        Value::Float64(4.2),
        Value::Bool(true),
        Value::List(vec![Value::from("Alix")].into()),
    ]
}

/// The columns a read must read alike: strings alone (a dictionary), and with other kinds.
fn columns() -> Vec<(&'static str, Vec<Value>)> {
    let values = every_value();
    let strings = values
        .iter()
        .filter(|value| value.as_str().is_some())
        .cloned()
        .collect();
    vec![("strings", strings), ("all kinds", values)]
}

fn prefixes() -> Vec<Value> {
    let mut prefixes: Vec<Value> = [
        "",
        "A",
        "Alix",
        "Alixander!",
        "a",
        "4",
        "42",
        "Zü",
        "東",
        "Hooli",
        "\u{10FFFF}",
    ]
    .map(Value::from)
    .to_vec();
    prefixes.push(Value::from("a".repeat(17).as_str()));
    prefixes.push(Value::from(format!("{}0", "a".repeat(20)).as_str()));
    // Not text: the planner reads no column for it, and the answer is still the scan's.
    prefixes.push(Value::Int64(4));
    prefixes.push(Value::Null);
    prefixes
}

fn hold(db: &GrafeoDB, values: &[Value]) {
    for (row, value) in values.iter().enumerate() {
        let row = Value::Int64(i64::try_from(row).unwrap());
        db.create_node_with_props(&["L"], [("row", row), ("k", value.clone())])
            .unwrap();
    }
    // A node of another label holds each too: the label decides.
    for value in values {
        db.create_node_with_props(
            &["Other"],
            [("row", Value::Int64(-1)), ("k", value.clone())],
        )
        .unwrap();
    }
    // A node with no value at all.
    db.create_node_with_props(&["L"], [("row", Value::Int64(-2))])
        .unwrap();
    // A node of both labels: `(n:L:Other)` checks a label above the prefix's filter.
    db.create_node_with_props(
        &["L", "Other"],
        [("row", Value::Int64(-4)), ("k", Value::from("Alix"))],
    )
    .unwrap();
}

fn session_with(db: &GrafeoDB, rules: PlannerRules) -> Session {
    let mut session = db.session();
    session.set_planner_rules(rules);
    session
}

fn rows_of(session: &Session, query: &str, prefix: &Value) -> Vec<String> {
    let params = HashMap::from([("v".to_string(), prefix.clone())]);
    let result = session
        .execute_with_params(query, params)
        .unwrap_or_else(|error| panic!("{query} with {prefix:?}: {error}"));
    result.rows().iter().map(|row| format!("{row:?}")).collect()
}

fn plan(session: &Session, query: &str) -> String {
    session.execute(&format!("EXPLAIN {query}")).unwrap().rows()[0][0]
        .as_str()
        .unwrap()
        .to_string()
}

/// Every query form over `db`: the column read's rows are the scan's, in the scan's order.
fn agrees_with_the_scan(db: &GrafeoDB, stage: &str) {
    let read = db.session();
    let scan = session_with(db, PlannerRules::plain());
    for prefix in &prefixes() {
        for query in [
            "MATCH (n:L) WHERE n.k STARTS WITH $v RETURN n.row",
            "MATCH (n) WHERE n.k STARTS WITH $v RETURN n.row",
            "MATCH (n:L) WHERE n.k STARTS WITH $v AND n.row > 1 RETURN n.row",
            "MATCH (n:L) WHERE n.row > 1 AND n.k STARTS WITH $v RETURN n.row",
            "MATCH (n:L:Other) WHERE n.k STARTS WITH $v RETURN n.row",
            "MATCH (n:L) WHERE n.k STARTS WITH $v RETURN n.row LIMIT 1",
            "MATCH (n:L) WHERE n.k STARTS WITH $v RETURN count(n) AS n",
            "OPTIONAL MATCH (n:L) WHERE n.k STARTS WITH $v RETURN n.row",
        ] {
            assert_eq!(
                rows_of(&read, query, prefix),
                rows_of(&scan, query, prefix),
                "{stage}: {query} with {prefix:?}"
            );
        }
    }
}

#[test]
fn a_prefix_finds_what_the_scan_finds_hot() {
    for (name, values) in columns() {
        let db = GrafeoDB::new_in_memory();
        hold(&db, &values);
        agrees_with_the_scan(&db, name);
    }
}

#[test]
fn a_prefix_finds_what_the_scan_finds_reopened() {
    for (name, values) in columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prefix.grafeo");
        {
            let db = GrafeoDB::open(&path).unwrap();
            hold(&db, &values);
            db.close().unwrap();
        }
        let db = GrafeoDB::open(&path).unwrap();
        agrees_with_the_scan(&db, name);
        db.close().unwrap();
    }
}

/// A write thaws the column it writes to: the values held before it read the same, and the new
/// row is found.
#[test]
fn a_prefix_finds_what_the_scan_finds_thawed() {
    for (name, values) in columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("thawed.grafeo");
        {
            let db = GrafeoDB::open(&path).unwrap();
            hold(&db, &values);
            db.close().unwrap();
        }
        let db = GrafeoDB::open(&path).unwrap();
        db.create_node_with_props(
            &["L"],
            [("row", Value::Int64(-3)), ("k", Value::from("Alixia"))],
        )
        .unwrap();
        agrees_with_the_scan(&db, name);
        assert!(
            rows_of(
                &db.session(),
                "MATCH (n:L) WHERE n.k STARTS WITH $v RETURN n.row",
                &Value::from("Alixi")
            ) == ["[Int64(-3)]"],
            "{name}: the new row is found"
        );
        db.close().unwrap();
    }
}

/// A text prefix, with a label, two or none and beside other conditions, reads the column; the rule
/// off, the plain rules, a parameter that is not text and an index each leave the scan's filter.
#[test]
fn a_prefix_shows_the_read_and_the_rule_takes_it_away() {
    let db = GrafeoDB::new_in_memory();
    hold(&db, &every_value());
    let usual = db.session();
    let off = session_with(
        &db,
        PlannerRules::all().with(PlannerRule::KeyColumnLookup, false),
    );
    let plain = session_with(&db, PlannerRules::plain());
    for query in [
        "MATCH (n:L) WHERE n.k STARTS WITH 'Al' RETURN n.row",
        "MATCH (n) WHERE n.k STARTS WITH 'Al' RETURN n.row",
        "MATCH (n:L) WHERE n.row > 1 AND n.k STARTS WITH 'Al' RETURN n.row",
        "MATCH (n:L:Other) WHERE n.k STARTS WITH 'Al' RETURN n.row",
    ] {
        let on = plan(&usual, query);
        assert!(on.contains("[key column: k]"), "{query}\n{on}");
        for session in [&off, &plain] {
            let without = plan(session, query);
            assert!(!without.contains("[key column"), "{query}\n{without}");
            assert_eq!(
                session.execute(query).unwrap().rows(),
                usual.execute(query).unwrap().rows(),
                "{query}"
            );
        }
    }
    // Two labels: the read takes both, and scans only the node that has them and the prefix.
    let both = "MATCH (n:L:Other) WHERE n.k STARTS WITH 'Al' RETURN n.row";
    assert_eq!(scanned(&usual, both), 1);
    assert_eq!(usual.execute(both).unwrap().rows(), [[Value::Int64(-4)]]);
    for query in [
        "MATCH (n:L) WHERE n.k STARTS WITH 4 RETURN n.row",
        "MATCH (n:L) WHERE n.k STARTS WITH n.row RETURN n.row",
        "MATCH (n:L) WHERE n.k STARTS WITH 'Al' OR n.row = 1 RETURN n.row",
        "MATCH (n:L) WHERE NOT n.k STARTS WITH 'Al' RETURN n.row",
        "MATCH (n:L) WHERE n.k ENDS WITH 'x' RETURN n.row",
    ] {
        let shown = plan(&usual, query);
        assert!(!shown.contains("[key column"), "{query}\n{shown}");
    }
    usual
        .execute("CREATE INDEX on_l FOR (n:L) ON (n.k)")
        .unwrap();
    let query = "MATCH (n:L) WHERE n.k STARTS WITH 'Al' RETURN n.row";
    let shown = plan(&usual, query);
    assert!(!shown.contains("[key column"), "an index: {shown}");
    assert_eq!(
        usual.execute(query).unwrap().rows(),
        plain.execute(query).unwrap().rows()
    );
}

fn scanned(session: &Session, query: &str) -> u64 {
    session.execute(query).unwrap().rows_scanned().unwrap()
}

/// Names in order across three groups: a prefix in one group reads no other, and one past them
/// all, or one no name starts with, reads nothing, hot and reopened.
#[test]
fn a_group_the_bounds_rule_out_adds_nothing() {
    let fill = |db: &GrafeoDB| {
        for row in 0..GROUP * 3 {
            let name = format!("city {row:06}");
            db.create_node_with_props(&["L"], [("k", Value::from(name.as_str()))])
                .unwrap();
        }
    };
    let one = "MATCH (n:L) WHERE n.k STARTS WITH 'city 00001' RETURN count(n) AS n";
    let none = [
        "MATCH (n:L) WHERE n.k STARTS WITH 'town' RETURN count(n) AS n",
        "MATCH (n:L) WHERE n.k STARTS WITH 'city 9' RETURN count(n) AS n",
        "MATCH (n:L) WHERE n.k STARTS WITH 'ci!' RETURN count(n) AS n",
    ];
    let count =
        |session: &Session, query: &str| session.execute(query).unwrap().rows()[0][0].clone();

    let db = GrafeoDB::new_in_memory();
    fill(&db);
    let session = db.session();
    assert_eq!(count(&session, one), Value::Int64(10));
    assert_eq!(
        scanned(&session, one),
        GROUP.unsigned_abs(),
        "hot, one group"
    );
    for query in none {
        assert_eq!(scanned(&session, query), 0, "hot: {query}");
    }
    // With the rule off the scan's filter reads every row.
    let off = session_with(
        &db,
        PlannerRules::all().with(PlannerRule::KeyColumnLookup, false),
    );
    for query in none {
        assert_eq!(
            scanned(&off, query),
            (GROUP * 3).unsigned_abs(),
            "rule off: {query}"
        );
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("prefix.grafeo");
    {
        let db = GrafeoDB::open(&path).unwrap();
        fill(&db);
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    assert_eq!(count(&session, one), Value::Int64(10));
    let read = scanned(&session, one);
    assert!(
        read > 0 && read <= GROUP.unsigned_abs(),
        "reopened, one chunk or group: {read}"
    );
    for query in none {
        assert_eq!(scanned(&session, query), 0, "reopened: {query}");
    }
    db.close().unwrap();
}
