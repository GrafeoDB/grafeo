//! A write that moves a column's extreme inward, or takes it out, leaves the column's bound
//! stale on that side, and a range past the old extreme reads the whole column. The first filter
//! that meets it asks for the bound, and the end of its read rebuilds it: the second reads
//! nothing, though no write came in between. `rows_scanned` says what each read: of a lone range
//! only the rows it found, so the filters on nodes have a second side that no id meets, and a
//! filter the bounds do not rule out reads every person.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main stale_bounds::
//! ```

#![cfg(feature = "gql")]

use std::time::Duration;

use grafeo_common::types::Value;
use grafeo_engine::session::Session;
use grafeo_engine::{Config, GrafeoDB, HistoryRetention};

/// Ten people aged 0 to 9 and Vincent, 100, each knowing the next since a year of the same
/// number, in `graph`; collected, so every bound is live.
fn fill(db: &GrafeoDB, graph: &str) {
    for statement in [
        "UNWIND range(0, 9) AS i INSERT (:Person {id: i, age: i})",
        "INSERT (:Person {id: 10, age: 100})",
        "MATCH (a:Person), (b:Person) WHERE b.id = a.id + 1 INSERT (a)-[:KNOWS {since: b.age}]->(b)",
    ] {
        db.execute(&format!("{graph}{statement}")).unwrap();
    }
    db.gc();
}

fn people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    fill(&db, "");
    db
}

/// The rows `query` gives and how many it read.
fn read(session: &Session, query: &str) -> (Vec<Vec<Value>>, u64) {
    let result = session.execute(query).unwrap();
    (result.rows().to_vec(), result.rows_scanned().unwrap())
}

/// `query` finds nothing: the first run reads for it, the second does not.
fn rebuilt_after_one_read(session: &Session, query: &str, what: &str) {
    let (rows, reads) = read(session, query);
    assert!(rows.is_empty(), "{what}: {rows:?}");
    assert!(reads > 0, "{what}: the first read meets the stale side");
    assert_eq!(read(session, query), (vec![], 0), "{what}: the second");
}

const NO_ROWS: [Vec<Value>; 0] = [];

const OLDER: &str = "MATCH (p:Person) WHERE p.age > 50 OR p.id > 50 RETURN p.id";

/// Every way a side goes stale, in the default and in a named graph, with the filter run for
/// the first time after the write and with its plan cached by a run before it.
#[test]
fn the_second_filter_after_the_write_reads_nothing() {
    let cases = [
        (
            "the greatest falls",
            "MATCH (p:Person {id: 10}) SET p.age = 5",
            OLDER,
        ),
        (
            "the greatest is removed",
            "MATCH (p:Person {id: 10}) REMOVE p.age",
            OLDER,
        ),
        (
            "the least rises",
            "MATCH (p:Person {id: 0}) SET p.age = 5",
            "MATCH (p:Person) WHERE p.age < 1 OR p.id > 50 RETURN p.id",
        ),
        (
            "an edge's greatest falls",
            "MATCH (:Person)-[k:KNOWS]->(:Person {id: 10}) SET k.since = 5",
            "MATCH (:Person)-[k:KNOWS]->(:Person) WHERE k.since > 50 RETURN k.since",
        ),
    ];
    for (what, write, query) in cases {
        for graph in ["", "USE GRAPH trips "] {
            for cached in [false, true] {
                let what = format!("{what}, graph '{graph}', cached {cached}");
                let db = GrafeoDB::new_in_memory();
                if !graph.is_empty() {
                    db.execute("CREATE GRAPH trips").unwrap();
                }
                fill(&db, graph);
                let query = format!("{graph}{query}");
                let session = db.session();
                if cached {
                    assert_eq!(read(&session, &query).0.len(), 1, "{what}: before");
                }
                session.execute(&format!("{graph}{write}")).unwrap();
                rebuilt_after_one_read(&session, &query, &what);
            }
        }
    }
}

/// An older transaction stays open: it still reads the old age, the others' filters read, and
/// once it ends the next filter reads nothing, with no write and no filter in between.
#[test]
fn an_older_transaction_s_end_rebuilds_the_bound() {
    for commits in [false, true] {
        let db = people();
        let mut older = db.session();
        older.begin_transaction().unwrap();
        let old = vec![vec![Value::Int64(10)]];
        assert_eq!(read(&older, OLDER).0, old);
        db.execute("MATCH (p:Person {id: 10}) SET p.age = 5")
            .unwrap();

        let session = db.session();
        for _ in 0..3 {
            let (rows, reads) = read(&session, OLDER);
            assert!(rows.is_empty() && reads > 0, "{rows:?}, {reads} read");
            assert_eq!(read(&older, OLDER).0, old, "its snapshot");
        }
        if commits {
            older.commit().unwrap();
        } else {
            older.rollback().unwrap();
        }
        assert_eq!(read(&session, OLDER), (vec![], 0), "commits: {commits}");
    }
}

/// A transaction that lowered the greatest age rolls back, and nothing commits: the age is back,
/// and the second filter past it reads nothing, whether or not another session's filter ran (and
/// collected at the same epoch) while the transaction was open.
#[test]
fn a_rollback_s_stale_bound_is_rebuilt() {
    const PAST: &str = "MATCH (p:Person) WHERE p.age > 100 OR p.id > 50 RETURN p.id";
    for filtered_meanwhile in [false, true] {
        let db = people();
        let session = db.session();
        assert_eq!(read(&session, PAST), (vec![], 0), "100 is the greatest");
        let mut writer = db.session();
        writer.begin_transaction().unwrap();
        writer
            .execute("MATCH (p:Person {id: 10}) SET p.age = 5")
            .unwrap();
        if filtered_meanwhile {
            for _ in 0..3 {
                assert_eq!(read(&session, PAST).0, NO_ROWS);
                assert_eq!(read(&session, OLDER).0, [[Value::Int64(10)]]);
            }
        }
        writer.rollback().unwrap();
        // The end of a writer that a filter asked during rebuilds it already.
        assert_eq!(read(&session, PAST).0, NO_ROWS);
        assert_eq!(
            read(&session, PAST),
            (vec![], 0),
            "filtered meanwhile: {filtered_meanwhile}"
        );
        assert_eq!(read(&session, OLDER).0, [[Value::Int64(10)]]);
    }
}

/// A history window that holds the old age: the filters read, and a read in the window finds it.
/// Once the window passed, the second filter reads nothing.
#[test]
fn a_history_window_keeps_the_old_value_until_it_passes() {
    let kept = |retention| {
        let db =
            GrafeoDB::with_config(Config::in_memory().with_history_retention(retention)).unwrap();
        fill(&db, "");
        let before = db.current_epoch();
        db.execute("MATCH (p:Person {id: 10}) SET p.age = 5")
            .unwrap();
        (db, before)
    };

    let (db, before) = kept(HistoryRetention::Forever);
    let session = db.session();
    for _ in 0..3 {
        let (rows, reads) = read(&session, OLDER);
        assert!(rows.is_empty() && reads > 0, "{rows:?}, {reads} read");
        assert_eq!(
            session.execute_at_epoch(OLDER, before).unwrap().rows(),
            [[Value::Int64(10)]],
            "in the window"
        );
    }

    let window = Duration::from_millis(20);
    let (db, _) = kept(HistoryRetention::Duration(window));
    std::thread::sleep(window * 5);
    let session = db.session();
    assert_eq!(read(&session, OLDER).0, NO_ROWS);
    assert_eq!(read(&session, OLDER), (vec![], 0), "the window passed");
}

/// SQL/PGQ finds the last hop's far end by its key only over a column of one kind. A SET that
/// leaves a side stale hides the kinds: the first run lists the edges, the second takes the key
/// again, and the rows are the same throughout.
#[cfg(feature = "sql-pgq")]
#[test]
fn sql_pgq_takes_the_key_again_on_the_second_run() {
    let db = GrafeoDB::new_in_memory();
    db.create_property_index("id").unwrap();
    db.execute("UNWIND range(0, 399) AS i INSERT (:Person {n: i, id: 'p' || CAST(i AS STRING)})")
        .unwrap();
    for step in [1, 7, 31, 83] {
        db.execute(&format!(
            "MATCH (a:Person), (b:Person) WHERE b.n = (a.n + {step}) % 400 INSERT (a)-[:KNOWS]->(b)"
        ))
        .unwrap();
    }
    db.gc();
    let session = db.session();
    let run = || {
        let result = session
            .execute_sql(
                "SELECT count(*) AS n FROM GRAPH_TABLE (MATCH (a:Person)-[k1:KNOWS]-(c:Person)\
                 -[k2:KNOWS]-(b:Person) WHERE a.id = 'p1' AND b.id = 'p9' COLUMNS (c.id AS c))",
            )
            .unwrap();
        (result.rows().to_vec(), result.rows_scanned().unwrap())
    };
    let (rows, by_key) = run();
    assert_ne!(rows, [[Value::Int64(0)]], "p1 and p9 share p2 and p8");

    // 'p99' is the greatest id.
    db.execute("MATCH (p:Person {id: 'p99'}) SET p.id = 'p5x'")
        .unwrap();
    let (first, listed) = run();
    assert_eq!(first, rows);
    assert!(
        listed > by_key,
        "the kinds are hidden: {listed} read, {by_key} by key"
    );
    assert_eq!(run(), (rows, by_key), "the key again");
}

#[cfg(all(feature = "wal", feature = "grafeo-file"))]
mod after_a_crash {
    use std::path::PathBuf;

    use grafeo_common::testing::child_process;
    use grafeo_engine::GrafeoDB;

    use super::{OLDER, fill, read};

    const PATH_VAR: &str = "GRAFEO_STALE_BOUNDS_PATH";
    const WRITE_VAR: &str = "GRAFEO_STALE_BOUNDS_WRITE";

    /// Child-process entry: a checkpoint holds the greatest age, the WAL the write that takes it
    /// away, and the process exits without closing. A no-op when run directly.
    #[test]
    fn stale_bounds_child() {
        let (Some(path), Ok(write)) = (std::env::var_os(PATH_VAR), std::env::var(WRITE_VAR)) else {
            return;
        };
        let db = GrafeoDB::open(PathBuf::from(path)).unwrap();
        fill(&db, "");
        db.wal_checkpoint().unwrap();
        db.execute(&write).unwrap();
        std::process::exit(0);
    }

    /// The write replayed over the checkpoint's values keeps nothing for older readers, yet the
    /// open leaves the bound rebuilt: the first filter reads nothing.
    #[test]
    fn a_replayed_write_leaves_no_stale_bound() {
        for write in [
            "MATCH (p:Person {id: 10}) SET p.age = 5",
            "MATCH (p:Person {id: 10}) REMOVE p.age",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("people.grafeo");
            let status = child_process::run(
                grafeo_common::child_test!("stale_bounds_child")
                    .env(PATH_VAR, &path)
                    .env(WRITE_VAR, write),
            )
            .unwrap();
            assert!(status.success(), "{write}: {status}");

            let db = GrafeoDB::open(&path).unwrap();
            let session = db.session();
            assert_eq!(read(&session, OLDER), (vec![], 0), "{write}");
            let (rows, _) = read(&session, "MATCH (p:Person) RETURN p.id");
            assert_eq!(rows.len(), 11, "{write}");
            drop(session);
            db.close().unwrap();
        }
    }
}
