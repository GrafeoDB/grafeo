//! History retention and time travel through the database API (H2c): the
//! stored setting, reads at an epoch and at a time, the floor before which
//! a read is refused, a reopen, a backup and its restore, and a crash in a
//! checkpoint.
//!
//! The row-group store keeps the values and labels of every retained epoch,
//! across a reopen too; these tests read which nodes exist at an epoch and a
//! time, and the epochs and times the database records. Crashes run in a
//! child process that exits without `close()`:
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main history_retention::
//! ```

#![cfg(feature = "gql")]
#![allow(
    deprecated,
    reason = "the test reaches the row-group store itself, which only the deprecated GrafeoDB::store() gives, until 0.7.0 removes it"
)]

use grafeo_common::types::{EpochId, Timestamp, Value, ZonedDatetime};
use grafeo_engine::{Config, GrafeoDB, HistoryRetention, TimePoint};

/// The rows are what this test reads, not the query timeout: a slow coverage
/// build over the many-row case must not turn it into a test of the 30s
/// default, while a far slower plan still fails the test by name well inside
/// the job's own limit. Gated to its one user, the reopen test.
#[cfg(all(feature = "grafeo-file", feature = "wal"))]
const SLOW_BUILD: std::time::Duration = std::time::Duration::from_secs(600);

/// Inserts a person named `name` in a statement of its own (one commit),
/// then waits a few milliseconds so the next commit takes a later time.
fn insert(db: &GrafeoDB, name: &str) -> (EpochId, Timestamp) {
    db.execute(&format!("INSERT (:Person {{name: '{name}'}})"))
        .unwrap_or_else(|e| panic!("insert {name}: {e}"));
    let epoch = db.current_epoch();
    std::thread::sleep(std::time::Duration::from_millis(3));
    let after = Timestamp::now();
    std::thread::sleep(std::time::Duration::from_millis(3));
    (epoch, after)
}

/// The names of the people a result lists.
fn names(result: &grafeo_engine::database::QueryResult) -> Vec<String> {
    result
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::String(name) => name.to_string(),
            other => panic!("a name is a string, got {other:?}"),
        })
        .collect()
}

const PEOPLE: &str = "MATCH (p:Person) RETURN p.name ORDER BY p.name";

/// How many people a reader sees.
const COUNT: &str = "MATCH (p:Person) RETURN count(p)";

/// Checks that a reopened `db` reads `people` people at `at`, an earlier
/// commit's time: the rows of an epoch before the reopen as they were.
fn reads_after_reopen(db: &GrafeoDB, at: Timestamp, people: i64, what: &str) {
    let seen = count(&db.execute_as_of(COUNT, at).unwrap());
    assert_eq!(seen, people, "{what}");
}

fn count(result: &grafeo_engine::database::QueryResult) -> i64 {
    match result.rows()[0][0] {
        Value::Int64(count) => count,
        ref other => panic!("a count, got {other:?}"),
    }
}

fn keeping(retention: HistoryRetention) -> GrafeoDB {
    GrafeoDB::with_config(Config::in_memory().with_history_retention(retention)).unwrap()
}

fn not_retained(error: grafeo_common::utils::error::Error) -> String {
    let text = error.to_string();
    assert!(text.contains("is not retained"), "{text}");
    text
}

/// A read at a time reads at the last epoch committed at or before it; a
/// view at an epoch or a time reads what was committed then and refuses
/// writes; a time before the history starts is refused.
#[test]
fn a_read_at_a_time_reads_the_last_commit_at_or_before_it() {
    let started = Timestamp::now();
    std::thread::sleep(std::time::Duration::from_millis(3));
    let db = keeping(HistoryRetention::Forever);
    let (alix, after_alix) = insert(&db, "Alix");
    let (gus, after_gus) = insert(&db, "Gus");
    let (_, after_vincent) = insert(&db, "Vincent");

    assert_eq!(
        names(&db.execute_as_of(PEOPLE, after_alix).unwrap()),
        ["Alix"]
    );
    assert_eq!(
        names(&db.execute_as_of(PEOPLE, after_gus).unwrap()),
        ["Alix", "Gus"]
    );
    assert_eq!(
        names(&db.execute_as_of(PEOPLE, after_vincent).unwrap()),
        ["Alix", "Gus", "Vincent"]
    );
    assert_eq!(db.epoch_as_of(after_gus).unwrap(), gus);
    assert_eq!(
        db.epoch_as_of(alix).unwrap(),
        alix,
        "an epoch reads at itself"
    );

    let view = db.as_of(after_alix).unwrap();
    assert_eq!(view.epoch(), alix);
    assert_eq!(names(&view.execute(PEOPLE).unwrap()), ["Alix"]);
    assert!(
        view.execute("INSERT (:Person {name: 'Mia'})").is_err(),
        "a view in the past is read-only"
    );
    assert_eq!(
        names(&db.as_of(gus).unwrap().execute(PEOPLE).unwrap()),
        ["Alix", "Gus"]
    );
    not_retained(db.execute_as_of(PEOPLE, started).unwrap_err());
}

/// A point in time is also a GQL `ZONED DATETIME` (its instant, whatever
/// its offset) or a duration ago (Snowflake's `OFFSET`, CockroachDB's
/// `'-10s'`): each reads at the last epoch committed at or before it.
#[test]
fn a_zoned_datetime_and_a_duration_ago_name_points_in_time() {
    let db = keeping(HistoryRetention::Forever);
    let (alix, after_alix) = insert(&db, "Alix");
    std::thread::sleep(std::time::Duration::from_millis(400));
    let (gus, _) = insert(&db, "Gus");

    // After Alix's commit, written in Amsterdam summer time (+02:00).
    let amsterdam = ZonedDatetime::from_timestamp_offset(after_alix, 7_200);
    assert_eq!(db.epoch_as_of(amsterdam).unwrap(), alix);
    assert_eq!(
        names(&db.execute_as_of(PEOPLE, amsterdam).unwrap()),
        ["Alix"]
    );
    assert_eq!(
        names(&db.as_of(amsterdam).unwrap().execute(PEOPLE).unwrap()),
        ["Alix"]
    );

    // 200 ms ago falls between the two commits; no time ago is now.
    let before_gus = TimePoint::ago(std::time::Duration::from_millis(200));
    assert_eq!(db.epoch_as_of(before_gus).unwrap(), alix);
    assert_eq!(
        names(&db.execute_as_of(PEOPLE, before_gus).unwrap()),
        ["Alix"]
    );
    assert_eq!(
        db.epoch_as_of(TimePoint::ago(std::time::Duration::ZERO))
            .unwrap(),
        gus
    );
    not_retained(
        db.as_of(TimePoint::ago(std::time::Duration::from_secs(3_600)))
            .unwrap_err(),
    );
}

/// Without history a read at a time is refused, and a read at an epoch
/// before the floor (the horizon garbage collection last ran at) is refused
/// with the floor named; with history kept forever the same read is
/// answered.
#[test]
fn a_read_before_the_floor_is_refused_never_answered() {
    let db = keeping(HistoryRetention::Off);
    let (alix, after_alix) = insert(&db, "Alix");
    insert(&db, "Gus");
    db.gc();
    let floor = db.current_epoch();
    let refused = not_retained(db.execute_at_epoch(PEOPLE, alix).unwrap_err());
    assert!(
        refused.contains(&format!(
            "history before epoch {} is not retained",
            floor.as_u64()
        )),
        "{refused}"
    );
    not_retained(db.as_of(alix).unwrap_err());
    assert!(
        db.execute_as_of(PEOPLE, after_alix).is_err(),
        "no time index"
    );
    assert_eq!(
        names(&db.execute_at_epoch(PEOPLE, floor).unwrap()),
        ["Alix", "Gus"],
        "a read at the floor"
    );
    // The direct reads are refused the same way, never answered with nothing.
    let id = match db
        .execute("MATCH (p:Person {name: 'Alix'}) RETURN id(p)")
        .unwrap()
        .rows()[0][0]
    {
        Value::Int64(id) => grafeo_common::types::NodeId::new(u64::try_from(id).unwrap()),
        ref other => panic!("an id, got {other:?}"),
    };
    not_retained(db.get_node_at_epoch(id, alix).unwrap_err());
    not_retained(db.get_node_property_at_epoch(id, "name", alix).unwrap_err());
    not_retained(
        db.get_edge_at_epoch(grafeo_common::types::EdgeId::new(0), alix)
            .unwrap_err(),
    );
    assert!(
        db.get_node_at_epoch(id, floor).unwrap().is_some(),
        "a direct read at the floor"
    );
    assert_eq!(
        db.get_node_property_at_epoch(id, "name", floor).unwrap(),
        Some(Value::String("Alix".into()))
    );

    let db = keeping(HistoryRetention::Forever);
    let (alix, _) = insert(&db, "Alix");
    insert(&db, "Gus");
    db.gc();
    assert_eq!(names(&db.execute_at_epoch(PEOPLE, alix).unwrap()), ["Alix"]);
}

fn transaction_history_fixture(
    retention: HistoryRetention,
) -> (GrafeoDB, grafeo_common::types::NodeId, EpochId) {
    let db = keeping(retention);
    let result = db
        .execute("INSERT (p:Person {age: 1}) RETURN id(p)")
        .unwrap();
    let Value::Int64(id) = result.rows()[0][0] else {
        panic!("expected a node ID");
    };
    let id = grafeo_common::types::NodeId::new(u64::try_from(id).unwrap());
    let earlier = db.current_epoch();
    db.execute("MATCH (p:Person) SET p.age = 5").unwrap();
    assert!(db.current_epoch() > earlier);
    (db, id, earlier)
}

#[test]
fn transaction_history_query_refuses_an_expired_epoch() {
    let (db, _, earlier) = transaction_history_fixture(HistoryRetention::Off);
    db.gc();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.set_viewing_epoch(earlier);
    for query in [
        "MATCH (p:Person) RETURN p.age",
        "PROFILE MATCH (p:Person) RETURN p.age",
    ] {
        not_retained(session.execute(query).expect_err("expired history"));
    }
    session
        .execute("EXPLAIN MATCH (p:Person) RETURN p.age")
        .unwrap();
    session.clear_viewing_epoch();
    assert_eq!(
        session
            .execute("MATCH (p:Person) RETURN p.age")
            .unwrap()
            .rows(),
        &[vec![Value::Int64(5)]]
    );
    session.rollback().unwrap();
}

#[test]
fn transaction_history_direct_read_refuses_an_expired_epoch() {
    let (db, id, earlier) = transaction_history_fixture(HistoryRetention::Off);
    db.gc();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.set_viewing_epoch(earlier);
    not_retained(
        session
            .get_node_property(id, "age")
            .expect_err("expired history"),
    );
    session.clear_viewing_epoch();
    assert_eq!(
        session.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(5))
    );
    session.rollback().unwrap();
}

#[test]
fn transaction_history_stream_refuses_an_expired_epoch() {
    let (db, _, earlier) = transaction_history_fixture(HistoryRetention::Off);
    db.gc();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.set_viewing_epoch(earlier);
    not_retained(
        session
            .execute_streaming("MATCH (p:Person) RETURN p.age")
            .err()
            .expect("expired history"),
    );
    session.clear_viewing_epoch();
    session.rollback().unwrap();
}

#[test]
fn transaction_history_retained_reads_keep_pending_writes_separate() {
    let (db, id, earlier) = transaction_history_fixture(HistoryRetention::Forever);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.execute("MATCH (p:Person) SET p.age = 99").unwrap();
    let pending = session.create_node(&["Pending"]).unwrap();
    session.set_viewing_epoch(earlier);
    assert_eq!(
        session
            .execute("MATCH (p:Person) RETURN p.age")
            .unwrap()
            .rows(),
        &[vec![Value::Int64(1)]]
    );
    assert_eq!(
        session.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(1))
    );
    assert!(!session.node_exists(pending).unwrap());
    session.clear_viewing_epoch();
    assert_eq!(
        session.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(99))
    );
    assert!(session.node_exists(pending).unwrap());
    session.rollback().unwrap();
    assert_eq!(
        db.session().get_node_property(id, "age").unwrap(),
        Some(Value::Int64(5))
    );
}

#[test]
fn transaction_history_all_direct_readers_refuse_expired_epochs() {
    use grafeo_common::types::{EdgeId, NodeId};
    use grafeo_core::graph::Direction;

    let (db, id, earlier) = transaction_history_fixture(HistoryRetention::Off);
    db.gc();
    let floor = db.current_epoch();
    assert!(floor > earlier);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session.set_viewing_epoch(earlier);
    let missing_node = NodeId::new(1_000_000);
    let missing_edge = EdgeId::new(1_000_000);
    let checks = [
        (
            "property lookup with no matches",
            session
                .find_nodes_by_property("age", &Value::Int64(-1))
                .map(drop),
        ),
        ("existing node", session.get_node(id).map(drop)),
        ("missing node", session.get_node(missing_node).map(drop)),
        (
            "existing property",
            session.get_node_property(id, "age").map(drop),
        ),
        (
            "missing property",
            session.get_node_property(id, "missing").map(drop),
        ),
        ("missing edge", session.get_edge(missing_edge).map(drop)),
        (
            "missing node adjacency",
            session
                .get_node_edges(missing_node, Direction::Both, &[])
                .map(drop),
        ),
        (
            "missing node visibility",
            session.node_exists(missing_node).map(drop),
        ),
        (
            "missing edge visibility",
            session.edge_exists(missing_edge).map(drop),
        ),
        (
            "missing node degree",
            session.get_degree(missing_node).map(drop),
        ),
        ("empty batch", session.get_nodes_batch(&[]).map(drop)),
        (
            "batch with missing node",
            session.get_nodes_batch(&[id, missing_node]).map(drop),
        ),
    ];
    for (caller, result) in checks {
        let error = result.expect_err(caller);
        let error = not_retained(error);
        assert!(
            error.contains(&format!(
                "history before epoch {} is not retained",
                floor.as_u64()
            )),
            "{caller}: {error}"
        );
    }
    session.clear_viewing_epoch();
    assert_eq!(
        session.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(5))
    );
    let empty = session.get_nodes_batch(&[]).unwrap();
    assert!(empty.is_empty(), "{empty:?}");
    session.rollback().unwrap();
}

#[test]
fn transaction_history_retained_direct_and_epoch_reads_exclude_pending_state() {
    use grafeo_common::types::NodeId;
    use grafeo_core::graph::Direction;
    use std::collections::HashMap;

    let (db, id, _) = transaction_history_fixture(HistoryRetention::Forever);
    let other = db.create_node(&["Other"]).unwrap();
    let edge = db
        .create_edge_with_props(id, other, "LINK", [("weight", Value::Int64(1))])
        .unwrap();
    let earlier = db.current_epoch();
    db.set_node_property(id, "age", Value::Int64(9)).unwrap();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .set_node_property(id, "age", Value::Int64(99))
        .unwrap();
    let pending = session
        .create_node_with_props(&["Person"], [("age", Value::Int64(77))])
        .unwrap();
    let pending_edge = session.create_edge(id, pending, "PENDING").unwrap();
    session.set_viewing_epoch(earlier);

    let historical = session.get_node(id).unwrap().unwrap();
    assert_eq!(historical.id, id);
    assert!(historical.has_label("Person"));
    assert_eq!(historical.get_property("age"), Some(&Value::Int64(5)));
    assert_eq!(
        session.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(5))
    );
    assert_eq!(
        session
            .find_nodes_by_property("age", &Value::Int64(5))
            .unwrap(),
        [id]
    );
    let pending_matches = session
        .find_nodes_by_property("age", &Value::Int64(99))
        .unwrap();
    assert!(pending_matches.is_empty(), "{pending_matches:?}");
    let historical_edge = session.get_edge(edge).unwrap().unwrap();
    assert_eq!(
        (historical_edge.id, historical_edge.src, historical_edge.dst),
        (edge, id, other)
    );
    assert_eq!(historical_edge.edge_type.as_str(), "LINK");
    assert_eq!(
        historical_edge.get_property("weight"),
        Some(&Value::Int64(1))
    );
    assert_eq!(
        session
            .get_node_edges(id, Direction::Outgoing, &[])
            .unwrap(),
        [(other, edge)]
    );
    assert!(session.node_exists(id).unwrap());
    assert!(session.edge_exists(edge).unwrap());
    assert!(!session.node_exists(pending).unwrap());
    assert!(!session.edge_exists(pending_edge).unwrap());
    assert!(session.get_node(pending).unwrap().is_none());
    assert!(session.get_edge(pending_edge).unwrap().is_none());
    assert_eq!(session.get_degree(id).unwrap(), (1, 0));
    let batch: Vec<_> = session
        .get_nodes_batch(&[id, other, pending, NodeId::new(1_000_000)])
        .unwrap()
        .into_iter()
        .map(|node| node.map(|node| (node.id, node.get_property("age").cloned())))
        .collect();
    assert_eq!(
        batch,
        [
            Some((id, Some(Value::Int64(5)))),
            Some((other, None)),
            None,
            None
        ]
    );

    let query = "MATCH (p:Person) RETURN p.age ORDER BY p.age";
    let parameter_query = "MATCH (p:Person) WHERE p.age >= $minimum RETURN p.age ORDER BY p.age";
    for _ in 0..2 {
        assert_eq!(
            session.execute(query).unwrap().rows(),
            &[vec![Value::Int64(5)]]
        );
        assert_eq!(
            session
                .execute_with_params(
                    parameter_query,
                    HashMap::from([("minimum".to_string(), Value::Int64(0))])
                )
                .unwrap()
                .rows(),
            &[vec![Value::Int64(5)]]
        );
    }
    let profile = session
        .execute("PROFILE MATCH (p:Person) RETURN p.age")
        .unwrap();
    assert_eq!(profile.profile.unwrap().root.rows, 1);
    session.clear_viewing_epoch();
    for _ in 0..2 {
        assert_eq!(
            session.execute_at_epoch(query, earlier).unwrap().rows(),
            &[vec![Value::Int64(5)]]
        );
        assert_eq!(session.viewing_epoch(), None);
        assert_eq!(
            session
                .execute_at_epoch_with_params(
                    parameter_query,
                    earlier,
                    Some(HashMap::from([("minimum".to_string(), Value::Int64(0))])),
                )
                .unwrap()
                .rows(),
            &[vec![Value::Int64(5)]]
        );
        assert_eq!(session.viewing_epoch(), None);
        assert_eq!(
            session.execute(query).unwrap().rows(),
            &[vec![Value::Int64(77)], vec![Value::Int64(99)]]
        );
    }
    assert_eq!(
        session.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(99))
    );
    assert!(session.node_exists(pending).unwrap());
    assert!(session.edge_exists(pending_edge).unwrap());
    assert_eq!(session.get_degree(id).unwrap(), (2, 0));
    session.rollback().unwrap();
    let reader = db.session();
    assert_eq!(
        reader.get_node_property(id, "age").unwrap(),
        Some(Value::Int64(9))
    );
    assert!(!reader.node_exists(pending).unwrap());
    assert!(!reader.edge_exists(pending_edge).unwrap());
}

#[test]
fn transaction_history_stream_pin_lives_until_collection_or_drop() {
    for collect in [false, true] {
        let db = keeping(HistoryRetention::Off);
        let result = db
            .execute("INSERT (p:Person {age: 1}) RETURN id(p)")
            .unwrap();
        let Value::Int64(id) = result.rows()[0][0] else {
            panic!("expected a node ID");
        };
        let id = grafeo_common::types::NodeId::new(u64::try_from(id).unwrap());
        let earlier = db.current_epoch();
        let bootstrap = db.as_of(earlier).unwrap();
        db.execute("MATCH (p:Person) SET p.age = 5").unwrap();
        let transaction_epoch = db.current_epoch();
        let mut session = db.session();
        session.begin_transaction().unwrap();
        session.set_viewing_epoch(earlier);
        let query = "MATCH (p:Person) RETURN p.age";
        let stream = session.execute_streaming(query).unwrap();
        drop(bootstrap);
        session.clear_viewing_epoch();
        db.set_node_property(id, "age", Value::Int64(9)).unwrap();
        db.gc();
        assert_eq!(
            db.execute_at_epoch(query, earlier).unwrap().rows(),
            &[vec![Value::Int64(1)]],
            "the live stream pins its captured historical epoch"
        );
        assert_eq!(
            session.get_node_property(id, "age").unwrap(),
            Some(Value::Int64(5))
        );
        if collect {
            assert_eq!(stream.collect().unwrap().rows(), &[vec![Value::Int64(1)]]);
        } else {
            drop(stream);
        }
        db.gc();
        not_retained(
            db.execute_at_epoch(query, earlier)
                .expect_err("stream pin was released"),
        );
        assert_eq!(
            session.execute(query).unwrap().rows(),
            &[vec![Value::Int64(5)]],
            "the transaction retains its newer start snapshot"
        );
        assert_eq!(
            db.execute_at_epoch(query, transaction_epoch)
                .unwrap()
                .rows(),
            &[vec![Value::Int64(5)]]
        );
        session.rollback().unwrap();
        db.gc();
        not_retained(
            db.execute_at_epoch(query, transaction_epoch)
                .expect_err("transaction snapshot pin was released"),
        );
        assert_eq!(db.execute(query).unwrap().rows(), &[vec![Value::Int64(9)]]);
    }
}

/// A view pins its epoch: garbage collection keeps it while it lives, so a
/// view outlives a window that moved past it, and a new view at that epoch
/// is refused once it is gone.
#[test]
fn a_view_pins_its_epoch_while_it_lives() {
    let db = keeping(HistoryRetention::Off);
    let (alix, _) = insert(&db, "Alix");
    let view = db.as_of(alix).unwrap();
    insert(&db, "Gus");
    db.gc();
    assert_eq!(names(&view.execute(PEOPLE).unwrap()), ["Alix"]);
    assert!(
        db.as_of(alix).is_ok(),
        "the view holds the floor at its epoch"
    );
    drop(view);
    insert(&db, "Vincent");
    db.gc();
    not_retained(db.as_of(alix).unwrap_err());
}

/// The retention is a stored setting: a database file keeps it, a reopen
/// applies it, and `set_stored_config` changes it from then on.
#[cfg(feature = "grafeo-file")]
#[test]
fn the_retention_is_stored_and_changes_from_then_on() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    let (_, after_alix) = insert(&db, "Alix");
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(db.config().history_retention(), HistoryRetention::Forever);
    assert_eq!(
        names(&db.execute_as_of(PEOPLE, after_alix).unwrap()),
        ["Alix"],
        "the time index came back"
    );
    assert!(
        db.store().unwrap().keeps_history(),
        "the store keeps history too"
    );
    db.set_stored_config(&Config::in_memory().with_history_retention(HistoryRetention::Off))
        .unwrap();
    assert!(
        db.execute_as_of(PEOPLE, after_alix).is_err(),
        "off from now on"
    );
    assert!(
        !db.store().unwrap().keeps_history(),
        "and the store keeps none from now on (a replay keeps no history)"
    );
    db.set_stored_config(&Config::in_memory().with_history_retention(HistoryRetention::Forever))
        .unwrap();
    assert!(db.store().unwrap().keeps_history(), "on again");
    db.set_stored_config(&Config::in_memory().with_history_retention(HistoryRetention::Off))
        .unwrap();
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(db.config().history_retention(), HistoryRetention::Off);
    assert!(db.execute_as_of(PEOPLE, after_alix).is_err());
    db.close().unwrap();
}

/// A reopen keeps the history: the time index of the file and of the WAL
/// groups after its checkpoint maps every time to the epoch it mapped to
/// before, and the reads at those epochs read what they read.
#[cfg(all(feature = "grafeo-file", feature = "wal"))]
#[test]
fn a_reopen_keeps_the_history() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    let mut times = vec![insert(&db, "Alix"), insert(&db, "Gus")];
    db.wal_checkpoint().unwrap();
    times.push(insert(&db, "Vincent"));
    let before: Vec<i64> = times
        .iter()
        .map(|(_, at)| count(&db.execute_as_of(COUNT, *at).unwrap()))
        .collect();
    assert_eq!(before, [1, 2, 3]);
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    for ((epoch, at), people) in times.iter().zip(&before) {
        assert_eq!(
            db.epoch_as_of(*at).unwrap(),
            *epoch,
            "the time index came back"
        );
        reads_after_reopen(&db, *at, *people, "the reopen");
    }
    let (next, _) = insert(&db, "Mia");
    assert!(next > times[2].0, "the epochs continue");
    db.close().unwrap();
}

/// The `n` nodes `P` and the edge `R` from each to itself: each query with
/// its answer as of the epoch before every value changed (one node also
/// lost its label and one was deleted), and its answer now.
#[cfg(all(feature = "grafeo-file", feature = "wal"))]
fn older_and_newest(n: i64) -> Vec<(String, Value, Value)> {
    // A filter, whether it met every row then, and whether it does now.
    let filters = [
        ("p.n = 100", true, false),
        ("p.n + 0 = 100", true, false),
        ("p.n IN [100, 101]", true, false),
        ("p.n > 50", true, false),
        ("p.n < 50", false, true),
        ("p.n <> 1", true, false),
        ("p.s = 'zz'", true, false),
        ("p.s IN ['zz', 'zy']", true, false),
        ("p.s STARTS WITH 'z'", true, false),
        ("p.s <> 'a'", true, false),
        ("p.s IS NULL", false, false),
        ("p.b = true", true, false),
        ("p.f = 1.5", true, false),
        // Removed since, added since, a text since then a number.
        ("p.x = 5", true, false),
        ("p.x IS NULL", false, true),
        ("p.y = 7", false, true),
        ("p.y IS NULL", true, false),
        ("p.m = 'text'", true, false),
        ("p.m > 5", false, true),
        // A float since then an integer.
        ("p.w = 1.5", true, false),
        ("p.w IN [1.5, 7]", true, false),
        ("p.w = 1", false, true),
    ];
    let count = |all: bool, rows: i64| Value::Int64(if all { rows } else { 0 });
    let mut cases = Vec::new();
    for (filter, then, now) in filters {
        for (pattern, rows_now) in [("(p:P)", n - 2), ("()-[p:R]->()", n - 1)] {
            cases.push((
                format!("MATCH {pattern} WHERE {filter} RETURN count(*)"),
                count(then, n),
                count(now, rows_now),
            ));
        }
    }
    for (query, then, now) in [
        (
            "MATCH (p:P) RETURN min(p.n)",
            Value::Int64(100),
            Value::Int64(1),
        ),
        (
            "MATCH (p:P) RETURN max(p.s)",
            Value::from("zz"),
            Value::from("a"),
        ),
        (
            "MATCH (p:P) RETURN p.n ORDER BY p.n DESC LIMIT 1",
            Value::Int64(100),
            Value::Int64(1),
        ),
        (
            "MATCH (p:P), (q:P {i: 3}) WHERE p.s = q.s AND p.n = q.n RETURN count(*)",
            Value::Int64(n),
            Value::Int64(n - 2),
        ),
    ] {
        cases.push((query.to_string(), then, now));
    }
    cases
}

/// A filter as of an older version finds the rows of then after a reopen,
/// too: on nodes and edges, with a few rows and with more than one vector,
/// with and without a property index, on a property since removed or of
/// another type, and again after a write, a second reopen and a compact.
#[cfg(all(feature = "grafeo-file", feature = "wal"))]
#[test]
fn filters_of_an_older_version_read_alike_after_a_reopen() {
    for (n, indexed) in [(3, false), (3, true), (2_100, true)] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("filters.grafeo");
        let mut db = GrafeoDB::with_config(
            Config::persistent(&path)
                .with_history_retention(HistoryRetention::Forever)
                .with_query_timeout(SLOW_BUILD),
        )
        .unwrap();
        if indexed {
            db.create_property_index("n").unwrap();
        }
        let values = "n: 100, s: 'zz', b: true, f: 1.5, x: 5, m: 'text', w: 1.5";
        db.execute(&format!(
            "UNWIND range(1, {n}) AS i INSERT (p:P {{i: i, {values}}})"
        ))
        .unwrap();
        db.execute(&format!("MATCH (p:P) INSERT (p)-[:R {{{values}}}]->(p)"))
            .unwrap();
        let then = db.current_epoch();
        for pattern in ["(p:P)", "()-[p:R]->()"] {
            db.execute(&format!(
                "MATCH {pattern} SET p.n = 1, p.s = 'a', p.b = false, p.f = 0.5, p.y = 7, p.m = 9, p.w = 1 REMOVE p.x"
            ))
            .unwrap();
        }
        db.execute("MATCH (p:P {i: 1}) REMOVE p:P").unwrap();
        db.execute("MATCH (p:P {i: 2}) DETACH DELETE p").unwrap();

        let cases = older_and_newest(n);
        let check = |db: &GrafeoDB, stage: &str| {
            // Once with many rows: a debug build takes long over them.
            if n > 3 && stage != "reopened" {
                return;
            }
            let wrong: Vec<String> = cases
                .iter()
                .flat_map(|(query, older, newest)| {
                    let then = db.execute_at_epoch(query, then).unwrap().rows()[0][0].clone();
                    let now = db.execute(query).unwrap().rows()[0][0].clone();
                    [("then", then, older), ("now", now, newest)]
                        .into_iter()
                        .filter(|(_, found, expected)| found != *expected)
                        .map(|(when, found, expected)| {
                            format!("{when}: {query}: {found:?}, not {expected:?}")
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            assert!(
                wrong.is_empty(),
                "{n} nodes, index {indexed}, {stage}:\n{}",
                wrong.join("\n")
            );
        };
        check(&db, "before the reopen");
        db.close().unwrap();
        // The many-row queries run only at this stage (check returns early for
        // the others), on a reopened database, so the timeout has to be set on
        // this open: it is not stored in the file. Retention still comes from
        // the file, as it would with GrafeoDB::open.
        db = GrafeoDB::with_config(Config::persistent(&path).with_query_timeout(SLOW_BUILD))
            .unwrap();
        check(&db, "reopened");
        // Writes to both columns' groups, of no row the queries count.
        db.execute("INSERT (:Q {n: 1, s: 'a', x: 6, m: 9})-[:S {n: 1, s: 'a'}]->(:Q)")
            .unwrap();
        check(&db, "reopened, then written");
        db.close().unwrap();
        db = GrafeoDB::open(&path).unwrap();
        check(&db, "reopened twice");
        db.compact().unwrap();
        check(&db, "compacted");
        db.close().unwrap();
        db = GrafeoDB::open(&path).unwrap();
        check(&db, "compacted, then reopened");
        db.close().unwrap();
    }
}

/// Values that all went and came back as another type: a lookup of an old
/// one finds it, as of the older version and in a transaction that began
/// before, without a reopen too.
#[test]
fn an_older_value_of_another_type_is_found_after_every_row_lost_its_value() {
    let cases: [(&str, &str, &[&str]); 4] = [
        (
            "'text'",
            "9",
            &[
                "p.m = 'text'",
                "p.m IN ['text', 'b']",
                "p.m STARTS WITH 't'",
            ],
        ),
        ("1.5", "1", &["p.m = 1.5", "p.m IN [1.5, 7]"]),
        ("9", "'a'", &["p.m = 9", "p.m IN [9, 10]"]),
        ("true", "1", &["p.m = true"]),
    ];
    // Alone, and beside a list, which orders against none of the values.
    for ((older, newer, filters), beside_a_list) in cases
        .into_iter()
        .flat_map(|case| [(case, false), (case, true)])
    {
        let db = keeping(HistoryRetention::Forever);
        db.execute(&format!(
            "UNWIND range(1, 5) AS i INSERT (:P {{i: i, m: {older}}})"
        ))
        .unwrap();
        if beside_a_list {
            db.execute("INSERT (:Other {m: [1]})").unwrap();
        }
        let then = db.current_epoch();
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        db.execute("MATCH (p) REMOVE p.m").unwrap();
        db.execute(&format!("MATCH (p:P) SET p.m = {newer}"))
            .unwrap();
        for filter in filters {
            let query = format!("MATCH (p:P) WHERE {filter} RETURN count(*)");
            assert_eq!(count(&db.execute(&query).unwrap()), 0, "now: {query}");
            assert_eq!(
                count(&db.execute_at_epoch(&query, then).unwrap()),
                5,
                "{older}, then {newer}, as of then: {query}"
            );
            assert_eq!(
                count(&reader.execute(&query).unwrap()),
                5,
                "{older}, then {newer}, in the older transaction: {query}"
            );
        }
        reader.rollback().unwrap();
    }
}

/// A transaction reads the values of its snapshot when another one removes
/// them all and sets another type, without history kept: a delete behind a
/// `NOT EXISTS` over them deletes nothing. With and without a property index,
/// from texts to numbers and back, and when the other change is rolled back.
#[test]
fn a_change_of_type_elsewhere_deletes_nothing_in_an_open_transaction() {
    for (older, newer) in [("'text'", "7"), ("7", "'text'"), ("1.5", "1")] {
        for indexed in [false, true] {
            for commits in [true, false] {
                let what = format!("{older}, then {newer}, index {indexed}, commit {commits}");
                let db = GrafeoDB::new_in_memory();
                if indexed {
                    db.create_property_index("m").unwrap();
                }
                db.execute(&format!(
                    "UNWIND range(1, 5) AS i INSERT (:P {{i: i, m: {older}}}), (:Q {{i: i}})"
                ))
                .unwrap();
                let mut reader = db.session();
                reader.begin_transaction().unwrap();
                let mut writer = db.session();
                writer.begin_transaction().unwrap();
                writer.execute("MATCH (p:P) REMOVE p.m").unwrap();
                writer
                    .execute(&format!("MATCH (p:P) SET p.m = {newer}"))
                    .unwrap();
                if commits {
                    writer.commit().unwrap();
                } else {
                    writer.rollback().unwrap();
                }

                let find = format!("MATCH (p:P) WHERE p.m = {older} RETURN count(*)");
                assert_eq!(count(&reader.execute(&find).unwrap()), 5, "{what}");
                reader
                    .execute(&format!(
                        "MATCH (q:Q) WHERE NOT EXISTS {{ MATCH (p:P) WHERE p.m = {older} }} DELETE q"
                    ))
                    .unwrap();
                reader.commit().unwrap();
                let left = db.execute("MATCH (q:Q) RETURN count(*)").unwrap();
                assert_eq!(count(&left), 5, "{what}: no node is deleted");
                let now = count(&db.execute(&find).unwrap());
                assert_eq!(now, if commits { 0 } else { 5 }, "{what}: now");
            }
        }
    }
}

/// SQL/PGQ's `=` raises across kinds, so a lookup may stand in for the
/// comparison only where every value is of one kind: as of a version whose
/// values were texts it raises after a reopen as before, and now it answers.
#[cfg(all(feature = "grafeo-file", feature = "wal", feature = "sql-pgq"))]
#[test]
fn an_older_value_of_another_kind_raises_in_sql_after_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kinds.grafeo");
    let db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    db.execute("UNWIND range(1, 5) AS i INSERT (:P {i: i, m: 'text'})")
        .unwrap();
    db.execute("MATCH (a:P), (b:P) INSERT (a)-[:R]->(b)")
        .unwrap();
    let then = db.current_epoch();
    db.execute("MATCH (p:P) SET p.m = 9").unwrap();
    let check = |db: &GrafeoDB, stage: &str| {
        for pattern in ["(b:P)", "(a:P {i: 1})-[:R]->(b)", "(a:P)-[:R]->(b:P)"] {
            let query = format!(
                "SELECT * FROM GRAPH_TABLE (MATCH {pattern} WHERE b.m = 9 COLUMNS (b.i AS i))"
            );
            let session = db.session();
            assert!(session.execute_sql(&query).is_ok(), "{stage}, now: {query}");
            session.set_viewing_epoch(then);
            let error = session
                .execute_sql(&query)
                .expect_err(&format!("{stage}, then: {query}"));
            assert!(
                error.to_string().contains("not comparable"),
                "{stage}: {error}"
            );
        }
    };
    check(&db, "before the reopen");
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    check(&db, "reopened");
    db.close().unwrap();
}

/// A backup and its restore keep the history: the restored database maps
/// the times of the backed up commits to their epochs.
#[cfg(all(feature = "grafeo-file", feature = "wal"))]
#[test]
fn a_restore_keeps_the_history_of_its_backup() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let backups = dir.path().join("backups");
    let restored_path = dir.path().join("restored.grafeo");
    let db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    let times = [insert(&db, "Alix"), insert(&db, "Gus")];
    db.backup_full(&backups).unwrap();
    let last = db.current_epoch();
    db.close().unwrap();

    GrafeoDB::restore_to_epoch(&backups, last, &restored_path).unwrap();
    let restored = GrafeoDB::open(&restored_path).unwrap();
    assert_eq!(
        restored.config().history_retention(),
        HistoryRetention::Forever
    );
    for ((epoch, at), people) in times.iter().zip([1, 2]) {
        assert_eq!(
            restored.epoch_as_of(*at).unwrap(),
            *epoch,
            "the time index came back"
        );
        reads_after_reopen(&restored, *at, people, "the restore");
    }
    restored.close().unwrap();
}

#[cfg(all(
    feature = "grafeo-file",
    feature = "wal",
    feature = "testing-crash-injection"
))]
mod crash {
    use std::path::PathBuf;

    use grafeo_common::testing::child_process;
    use grafeo_common::types::Timestamp;
    use grafeo_engine::{Config, GrafeoDB, HistoryRetention};

    use super::{insert, reads_after_reopen};

    const POINT_VAR: &str = "GRAFEO_HISTORY_RETENTION_CRASH_POINT";
    const PATH_VAR: &str = "GRAFEO_HISTORY_RETENTION_CRASH_PATH";
    /// What a child prints per commit: its epoch and a time after it.
    const COMMIT: &str = "commit ";
    const COMPLETED: &str = "the checkpoint completed";

    /// Child-process entry: commits, a checkpoint, more commits, then a
    /// crash at injection point N of the next checkpoint; exits without
    /// `close()`. A no-op when run directly.
    #[test]
    fn crash_child() {
        let Ok(point) = std::env::var(POINT_VAR) else {
            return;
        };
        let point: u64 = point.parse().unwrap();
        let path = PathBuf::from(std::env::var_os(PATH_VAR).unwrap());
        let db = GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap();
        let mut commits = vec![insert(&db, "Alix"), insert(&db, "Gus")];
        db.wal_checkpoint().unwrap();
        commits.push(insert(&db, "Vincent"));
        for (epoch, at) in &commits {
            println!("{COMMIT}{} {}", epoch.as_u64(), at.as_millis());
        }
        let target = std::panic::AssertUnwindSafe(&db);
        let result =
            grafeo_common::testing::crash::with_crash_at(point, move || target.wal_checkpoint());
        if let grafeo_common::testing::crash::CrashResult::Completed(checkpoint) = result {
            checkpoint.unwrap();
            println!("{COMPLETED}");
        }
        // Crash: no close(), no destructors.
        std::process::exit(0);
    }

    /// A crash at every point of a checkpoint after commits the WAL logs:
    /// the reopen maps every commit's time to its epoch and reads there
    /// what was committed, whichever image the crash left.
    #[test]
    fn a_crash_in_a_checkpoint_keeps_the_history() {
        // A ceiling on a checkpoint's crash points (17 with the WAL
        // retention release): the first point past the last completes.
        const MOST_POINTS: u64 = 24;
        let mut completed = false;
        for point in 1..=MOST_POINTS {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("history.grafeo");
            let output = child_process::output(
                grafeo_common::child_test!("crash_child")
                    .env(POINT_VAR, point.to_string())
                    .env(PATH_VAR, &path),
            )
            .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success(), "point {point}: {stdout}");
            let commits: Vec<(u64, i64)> = stdout
                .lines()
                .filter_map(|line| line.strip_prefix(COMMIT))
                .map(|line| {
                    let (epoch, at) = line.split_once(' ').unwrap();
                    (epoch.parse().unwrap(), at.trim().parse().unwrap())
                })
                .collect();
            assert_eq!(commits.len(), 3, "point {point}: {stdout}");

            let db = GrafeoDB::open(&path).unwrap();
            for (people, (epoch, at)) in (1..).zip(&commits) {
                let at = Timestamp::from_millis(*at);
                assert_eq!(
                    db.epoch_as_of(at).unwrap().as_u64(),
                    *epoch,
                    "point {point}"
                );
                reads_after_reopen(&db, at, people, &format!("point {point}"));
            }
            db.close().unwrap();
            if stdout.contains(COMPLETED) {
                completed = true;
                break;
            }
        }
        assert!(
            completed,
            "a checkpoint has fewer than {MOST_POINTS} crash points"
        );
    }
}

/// A viewing epoch inside an open transaction reads no later than the
/// transaction's own snapshot: a commit made after the transaction began
/// stays out of sight, as it does without the viewing epoch.
#[test]
fn transaction_history_never_reads_past_the_transaction_snapshot() {
    let (db, id, _) = transaction_history_fixture(HistoryRetention::Forever);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    db.execute("MATCH (p:Person) SET p.age = 9").unwrap();
    for epoch in [db.current_epoch(), EpochId::new(u64::MAX)] {
        session.set_viewing_epoch(epoch);
        assert_eq!(
            session
                .execute("MATCH (p:Person) RETURN p.age")
                .unwrap()
                .rows(),
            &[vec![Value::Int64(5)]],
            "a query at {epoch:?}"
        );
        assert_eq!(
            session.get_node_property(id, "age").unwrap(),
            Some(Value::Int64(5)),
            "a direct read at {epoch:?}"
        );
    }
    session.clear_viewing_epoch();
    session.rollback().unwrap();
}

/// A snapshot of three people, inserted one commit each into a database that
/// keeps its history: the snapshot holds the state, none of the history.
fn three_people_snapshot() -> Vec<u8> {
    let source = keeping(HistoryRetention::Forever);
    for name in ["Alix", "Gus", "Vincent"] {
        insert(&source, name);
    }
    source.export_snapshot().unwrap()
}

/// A commit after a snapshot arrived: its epoch, the people a read at it
/// counts, and a time after it.
type Later = (EpochId, i64, Timestamp);

/// Checks what `db` answers, which holds the three-people snapshot since the
/// epoch `arrived`, and lists what is wrong in `failures` under `row`:
/// - every read before `arrived` (a query at each epoch, a direct read at
///   epoch 1) is refused with `GRAFEO-V001`, "history before epoch
///   `arrived` is not retained";
/// - a query at `before`, a time before the arrival, is refused (a database
///   that keeps no history refuses every time);
/// - a query at `arrived` counts the snapshot's three people;
/// - each commit in `later` keeps its history, by epoch and by time.
fn check_arrival(
    db: &GrafeoDB,
    row: &str,
    arrived: EpochId,
    before: Timestamp,
    later: &[Later],
    failures: &mut Vec<String>,
) {
    let floor = format!("history before epoch {} is not retained", arrived.as_u64());
    let refused = |error: &grafeo_common::utils::error::Error| {
        let text = error.to_string();
        text.contains("GRAFEO-V001") && text.contains(&floor)
    };
    // Every epoch before the arrival: the source's, and for a restore over
    // history the database's own.
    for epoch in (1..arrived.as_u64()).map(EpochId::new) {
        match db.execute_at_epoch(COUNT, epoch) {
            Err(error) if refused(&error) => {}
            other => failures.push(format!(
                "{row}: a query at {epoch:?} gave {other:?}, not \"{floor}\""
            )),
        }
    }
    let early = EpochId::new(1);
    match db.get_node_at_epoch(grafeo_common::types::NodeId::new(0), early) {
        Err(error) if refused(&error) => {}
        other => failures.push(format!(
            "{row}: a direct read at {early:?} gave {other:?}, not \"{floor}\""
        )),
    }
    if let Ok(result) = db.execute_as_of(COUNT, before) {
        failures.push(format!(
            "{row}: a query at a time before the arrival counted {}",
            count(&result)
        ));
    }
    let epochs = std::iter::once((arrived, 3)).chain(later.iter().map(|&(e, p, _)| (e, p)));
    for (epoch, people) in epochs {
        match db.execute_at_epoch(COUNT, epoch) {
            Ok(result) if count(&result) == people => {}
            other => failures.push(format!(
                "{row}: a query at {epoch:?} gave {other:?}, not {people} people"
            )),
        }
    }
    for &(epoch, people, after) in later {
        match db.execute_as_of(COUNT, after) {
            Ok(result) if count(&result) == people => {}
            other => failures.push(format!(
                "{row}: a query at the time after {epoch:?} gave {other:?}, not {people} people"
            )),
        }
    }
}

/// Two commits after a snapshot arrived, then a collect: the commits that a
/// database keeping history must answer reads at.
fn two_later_commits(db: &GrafeoDB) -> Vec<Later> {
    let (beatrix, after_beatrix) = insert(db, "Beatrix");
    let (hans, after_hans) = insert(db, "Hans");
    db.gc();
    vec![(beatrix, 4, after_beatrix), (hans, 5, after_hans)]
}

/// A time now, then a pause, so that what follows commits later.
fn a_time_before() -> Timestamp {
    let before = Timestamp::now();
    std::thread::sleep(std::time::Duration::from_millis(3));
    before
}

/// Five commits of a database's own; the time after the last.
fn five_own_commits(db: &GrafeoDB) -> Timestamp {
    let mut before = Timestamp::now();
    for name in ["Jules", "Mia", "Butch", "Django", "Shosanna"] {
        (_, before) = insert(db, name);
    }
    before
}

/// A snapshot carries no history, so a database that holds one answers no
/// read before the epoch it arrived at, with history retention on or off,
/// and the commits after it keep their history as any other (see
/// `check_arrival`). Every in-memory arrival: an import, a restore into a new
/// database, and a restore over a database's own history, whose commit
/// times name states the restore replaced. The failures are listed together,
/// so one run shows each path that answers a read it cannot know.
#[test]
fn a_read_before_a_snapshot_arrived_is_refused() {
    let bytes = three_people_snapshot();
    let mut failures = Vec::new();
    for retention in [
        HistoryRetention::Off,
        HistoryRetention::Forever,
        HistoryRetention::Duration(std::time::Duration::from_secs(3600)),
    ] {
        let config = || Config::in_memory().with_history_retention(retention);
        let imported = || {
            let before = a_time_before();
            let db = GrafeoDB::import_snapshot_with_config(&bytes, config()).unwrap();
            (db, before)
        };
        let restored_into_new = || {
            let db = GrafeoDB::with_config(config()).unwrap();
            let before = a_time_before();
            db.restore_snapshot(&bytes).unwrap();
            (db, before)
        };
        let restored_over_history = || {
            let db = GrafeoDB::with_config(config()).unwrap();
            let before = five_own_commits(&db);
            db.restore_snapshot(&bytes).unwrap();
            (db, before)
        };
        let arrivals: [(&str, &dyn Fn() -> (GrafeoDB, Timestamp)); 3] = [
            ("an import", &imported),
            ("a restore into a new database", &restored_into_new),
            ("a restore over five commits", &restored_over_history),
        ];
        for (arrival, arrive) in arrivals {
            let row = format!("{arrival} with retention {retention:?}");
            let (db, before) = arrive();
            let arrived = db.current_epoch();
            assert!(arrived.as_u64() > 1, "{row}: arrived at {arrived:?}");
            assert_eq!(count(&db.execute(COUNT).unwrap()), 3, "{row}");
            // Without history a collect moves the floor past the arrival, so
            // only a database that keeps history answers the later commits.
            let later = if retention == HistoryRetention::Off {
                Vec::new()
            } else {
                two_later_commits(&db)
            };
            check_arrival(&db, &row, arrived, before, &later, &mut failures);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// What a database file answers after a snapshot arrived stays so after a
/// reopen, which reads the floor and the commit times from the checkpoint:
/// a restore over the file's own history, reopened right after the restore
/// and again after two later commits and the checkpoint of a close. (An
/// import opens in memory only, and `save` copies the state, not the
/// history.)
#[cfg(feature = "grafeo-file")]
#[test]
fn a_read_before_a_snapshot_arrived_stays_refused_after_a_reopen() {
    let bytes = three_people_snapshot();
    let dir = tempfile::tempdir().unwrap();
    let mut failures = Vec::new();

    let path = dir.path().join("restored.grafeo");
    let db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    let before = five_own_commits(&db);
    db.restore_snapshot(&bytes).unwrap();
    let arrived = db.current_epoch();
    assert!(arrived.as_u64() > 1, "arrived at {arrived:?}");
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    let row = "a restore over five commits, reopened";
    check_arrival(&db, row, arrived, before, &[], &mut failures);
    let later = two_later_commits(&db);
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    let row = "a restore over five commits, two commits later, reopened";
    check_arrival(&db, row, arrived, before, &later, &mut failures);
    db.close().unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
