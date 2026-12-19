//! The rows a bulk write keeps for the write-ahead log or change data capture count against the
//! memory limit as each chunk is written (#450): a batch whose rows fit under the limit, but
//! whose rows and the copy kept of them do not, fails with the memory-limit error and changes
//! nothing; without a log the same batch fits.
//!
//! The limits come from a database without one holding the same batch: what the batch's rows
//! add once committed, and what the copy adds while its transaction is open.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main bulk_rows_memory_limit::
//! ```

#![cfg(all(feature = "grafeo-file", feature = "wal"))]

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use grafeo_common::types::{NodeId, PropertyKey, Value};
use grafeo_engine::database::BatchEdge;
use grafeo_engine::{Config, GrafeoDB, Session};

/// The rows of a batch: enough that its bytes are many grant steps.
const ROWS: usize = 20_000;

/// The nodes a batch of edges connects, created before it.
const PEOPLE: usize = 2_000;

/// Which bulk write a case runs.
#[derive(Clone, Copy, Debug)]
enum Batch {
    Nodes,
    Edges,
}

/// A distinct text of 120 characters, so no row shares another's value.
fn text(i: usize) -> Value {
    Value::from(format!("{i:0>120}"))
}

fn people(count: usize) -> Vec<HashMap<PropertyKey, Value>> {
    (0..count)
        .map(|i| {
            HashMap::from([
                (PropertyKey::new("name"), text(i)),
                (
                    PropertyKey::new("n"),
                    Value::Int64(i64::try_from(i).unwrap()),
                ),
            ])
        })
        .collect()
}

/// What the batch needs before it runs: the people a batch of edges connects.
fn set_up(db: &GrafeoDB, batch: Batch) -> Vec<NodeId> {
    match batch {
        Batch::Nodes => Vec::new(),
        Batch::Edges => db
            .batch_create_nodes_with_props("Person", people(PEOPLE))
            .unwrap(),
    }
}

/// Runs the batch in `session`: its own transaction, or the open one.
fn run(
    session: &Session,
    batch: Batch,
    people_ids: &[NodeId],
) -> grafeo_common::utils::error::Result<usize> {
    match batch {
        Batch::Nodes => session
            .batch_create_nodes_with_props("Person", people(ROWS))
            .map(|ids| ids.len()),
        Batch::Edges => {
            let edges = (0..ROWS)
                .map(|i| {
                    BatchEdge::new(
                        people_ids[i % PEOPLE],
                        people_ids[(i * 7 + 1) % PEOPLE],
                        "KNOWS",
                    )
                    .with_properties([("note", text(i))])
                })
                .collect();
            session.batch_create_edges(edges).map(|ids| ids.len())
        }
    }
}

/// The nodes and edges of `db`.
fn counts(db: &GrafeoDB) -> (usize, usize) {
    (db.node_count().unwrap(), db.edge_count().unwrap())
}

fn allocated(db: &GrafeoDB) -> usize {
    db.buffer_manager().allocated()
}

/// What a batch counts in a database file without a limit.
struct Measured {
    /// Counted once the set-up ran, before the batch.
    before: usize,
    /// What the batch's rows add once committed.
    rows: usize,
    /// What the copy kept of them adds while the transaction is open.
    copy: usize,
    /// What the batch still counts once its transaction rolled back: the store keeps the room
    /// its rows took, with or without a log.
    rolled_back: usize,
}

fn measure(dir: &Path, batch: Batch) -> Measured {
    let db = GrafeoDB::with_config(Config::persistent(dir.join("measured.grafeo"))).unwrap();
    let people_ids = set_up(&db, batch);
    let before = allocated(&db);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    assert_eq!(run(&session, batch, &people_ids).unwrap(), ROWS);
    let open = allocated(&db);
    session.commit().unwrap();
    let after = allocated(&db);
    drop(session);
    db.close().unwrap();
    Measured {
        before,
        rows: after.saturating_sub(before),
        copy: open.saturating_sub(after),
        rolled_back: measure_rolled_back(dir, batch),
    }
}

/// What the batch still counts in a database file once its transaction rolled back.
fn measure_rolled_back(dir: &Path, batch: Batch) -> usize {
    let db = GrafeoDB::with_config(Config::persistent(dir.join("rolled_back.grafeo"))).unwrap();
    let people_ids = set_up(&db, batch);
    let before = allocated(&db);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    assert_eq!(run(&session, batch, &people_ids).unwrap(), ROWS);
    session.rollback().unwrap();
    let after = allocated(&db);
    drop(session);
    db.close().unwrap();
    after.saturating_sub(before)
}

/// Runs the batch in a session of its own while another thread samples the counted bytes: the
/// batch's result and the most bytes a sample saw (a sample can miss a short peak, never invent
/// one).
fn run_sampled(
    db: &GrafeoDB,
    batch: Batch,
    people_ids: &[NodeId],
) -> (grafeo_common::utils::error::Result<usize>, usize) {
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let result = run(&db.session(), batch, people_ids);
            done.store(true, Ordering::Release);
            result
        });
        let mut peak = allocated(db);
        while !done.load(Ordering::Acquire) {
            peak = peak.max(allocated(db));
            std::thread::yield_now();
        }
        (worker.join().unwrap(), peak.max(allocated(db)))
    })
}

/// A database with `config` and the batch's set-up.
fn limited(config: Config, batch: Batch) -> (GrafeoDB, Vec<NodeId>) {
    let db = GrafeoDB::with_config(config).unwrap();
    let people_ids = set_up(&db, batch);
    (db, people_ids)
}

/// Under a limit the rows fit but the rows and their copy do not, a database with a log refuses
/// the batch with the memory-limit error; it changes nothing, it counts no more than the same
/// batch rolled back leaves (its reservation goes with it), and its bytes never stand past the
/// limit.
fn refused_when_rows_and_copy_pass_the_limit(batch: Batch) {
    let dir = tempfile::tempdir().unwrap();
    let measured = measure(dir.path(), batch);
    refused_at(
        batch,
        &measured,
        Config::persistent(dir.path().join("limited.grafeo")),
    );
}

/// [`refused_when_rows_and_copy_pass_the_limit`] for a database made with `config`, under the
/// limit `measured` gives.
fn refused_at(batch: Batch, measured: &Measured, config: Config) {
    let limit = measured.before + measured.rows + measured.copy / 2;
    let (db, people_ids) = limited(config.with_memory_limit(limit), batch);
    let step = db.buffer_manager().grant_step();
    assert!(
        measured.copy / 2 > 8 * step,
        "{batch:?}: the copy ({} bytes) must be many grant steps ({step}) for the case to decide",
        measured.copy
    );
    let start = (counts(&db), allocated(&db));
    let (result, peak) = run_sampled(&db, batch, &people_ids);
    let error = result.unwrap_err();
    assert_eq!(
        error.error_code().as_str(),
        "GRAFEO-S001",
        "{batch:?}: {error}"
    );
    assert_eq!(
        counts(&db),
        start.0,
        "{batch:?}: the refused batch changed nothing"
    );
    let now = allocated(&db);
    assert!(
        now <= start.1 + measured.rolled_back + 2 * step,
        "{batch:?}: {now} bytes counted after the refusal, {} before; the batch rolled back \
         leaves {}",
        start.1,
        measured.rolled_back
    );
    assert!(
        now <= limit,
        "{batch:?}: {now} bytes counted past the limit of {limit}"
    );
    assert!(
        peak <= limit,
        "{batch:?}: {peak} bytes counted during the batch, past the limit of {limit}"
    );
}

#[test]
fn a_batch_of_nodes_whose_kept_rows_pass_the_limit_is_refused() {
    refused_when_rows_and_copy_pass_the_limit(Batch::Nodes);
}

#[test]
fn a_batch_of_edges_whose_kept_rows_pass_the_limit_is_refused() {
    refused_when_rows_and_copy_pass_the_limit(Batch::Edges);
}

/// What a batch counts in a database in memory with change data capture and no log: the rows
/// from the same database without capture (a commit would add the capture's events too), the
/// copy and the rollback's residue from the one with capture.
#[cfg(feature = "cdc")]
fn measure_with_capture(batch: Batch) -> Measured {
    let plain = GrafeoDB::with_config(Config::in_memory()).unwrap();
    let people_ids = set_up(&plain, batch);
    let plain_before = allocated(&plain);
    assert_eq!(run(&plain.session(), batch, &people_ids).unwrap(), ROWS);
    let rows = allocated(&plain).saturating_sub(plain_before);
    let db = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
    let people_ids = set_up(&db, batch);
    let before = allocated(&db);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    assert_eq!(run(&session, batch, &people_ids).unwrap(), ROWS);
    let open = allocated(&db);
    session.rollback().unwrap();
    Measured {
        before,
        rows,
        copy: open.saturating_sub(before + rows),
        rolled_back: allocated(&db).saturating_sub(before),
    }
}

/// Change data capture without a log keeps the rows as a log does, so a batch reserves them: in
/// an open transaction of a database in memory with capture on, the batch is refused, or what
/// the database counts stays within the limit (the memory it can free may make room). The
/// commit's events are not checked: the capture log keeps its newest commit whole.
#[cfg(feature = "cdc")]
#[test]
fn a_batch_reserves_its_kept_rows_with_capture_and_no_log() {
    for batch in [Batch::Nodes, Batch::Edges] {
        let measured = measure_with_capture(batch);
        let limit = measured.before + measured.rows + measured.copy / 2;
        let (db, people_ids) = limited(
            Config::in_memory().with_cdc().with_memory_limit(limit),
            batch,
        );
        let step = db.buffer_manager().grant_step();
        assert!(
            measured.copy / 2 > 8 * step,
            "{batch:?}: the copy ({} bytes) must be many grant steps ({step}) for the case to decide",
            measured.copy
        );
        let start = counts(&db);
        let mut session = db.session();
        session.begin_transaction().unwrap();
        match run(&session, batch, &people_ids) {
            Ok(rows) => assert_eq!(rows, ROWS, "{batch:?}"),
            Err(error) => assert_eq!(
                error.error_code().as_str(),
                "GRAFEO-S001",
                "{batch:?}: {error}"
            ),
        }
        let open = allocated(&db);
        assert!(
            open <= limit,
            "{batch:?}: {open} bytes counted in the open transaction, past the limit of {limit}"
        );
        session.rollback().unwrap();
        assert_eq!(counts(&db), start, "{batch:?}: the rollback left nothing");
    }
}

/// A batch refused inside an open transaction gives its reservation back at once, not when the
/// transaction ends: the transaction stays open, counts no more than the batch rolled back
/// leaves, and commits nothing.
#[test]
fn a_batch_refused_in_an_open_transaction_gives_its_reservation_back() {
    for batch in [Batch::Nodes, Batch::Edges] {
        let dir = tempfile::tempdir().unwrap();
        let measured = measure(dir.path(), batch);
        let limit = measured.before + measured.rows + measured.copy / 2;
        let (db, people_ids) = limited(
            Config::persistent(dir.path().join("open.grafeo")).with_memory_limit(limit),
            batch,
        );
        let step = db.buffer_manager().grant_step();
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let start = (counts(&db), allocated(&db));
        let error = run(&session, batch, &people_ids).unwrap_err();
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-S001",
            "{batch:?}: {error}"
        );
        let now = allocated(&db);
        assert!(
            now <= start.1 + measured.rolled_back + 2 * step,
            "{batch:?}: {now} bytes counted after the refusal in the open transaction, {} \
             before; the batch rolled back leaves {}",
            start.1,
            measured.rolled_back
        );
        session.commit().unwrap();
        assert_eq!(counts(&db), start.0, "{batch:?}: the commit wrote nothing");
    }
}

/// Under the same limit, a database without a log keeps no copy, so the batch fits.
#[test]
fn the_same_batch_without_a_log_fits() {
    for batch in [Batch::Nodes, Batch::Edges] {
        let dir = tempfile::tempdir().unwrap();
        let measured = measure(dir.path(), batch);
        let limit = measured.before + measured.rows + measured.copy / 2;
        let (db, people_ids) = limited(Config::in_memory().with_memory_limit(limit), batch);
        let start = counts(&db);
        assert_eq!(
            run(&db.session(), batch, &people_ids).unwrap(),
            ROWS,
            "{batch:?}"
        );
        let added = match batch {
            Batch::Nodes => (ROWS, 0),
            Batch::Edges => (0, ROWS),
        };
        assert_eq!(
            counts(&db),
            (start.0 + added.0, start.1 + added.1),
            "{batch:?}"
        );
        assert!(
            allocated(&db) <= limit,
            "{batch:?}: past the limit of {limit}"
        );
    }
}

/// Under a limit that holds the rows and their copy, a database with a log writes the batch and
/// commits it.
#[test]
fn a_batch_whose_rows_and_copy_fit_commits() {
    for batch in [Batch::Nodes, Batch::Edges] {
        let dir = tempfile::tempdir().unwrap();
        let measured = measure(dir.path(), batch);
        let limit = measured.before + measured.rows + 2 * measured.copy + (16 << 20);
        let path = dir.path().join("roomy.grafeo");
        let (db, people_ids) = limited(Config::persistent(&path).with_memory_limit(limit), batch);
        let start = counts(&db);
        assert_eq!(
            run(&db.session(), batch, &people_ids).unwrap(),
            ROWS,
            "{batch:?}"
        );
        assert!(
            allocated(&db) <= limit,
            "{batch:?}: past the limit of {limit}"
        );
        let written = counts(&db);
        assert_eq!(written.0 + written.1, start.0 + start.1 + ROWS, "{batch:?}");
        db.close().unwrap();
        let reopened = GrafeoDB::open(&path).unwrap();
        assert_eq!(
            counts(&reopened),
            written,
            "{batch:?}: the commit is on file"
        );
    }
}
