//! Two threads that use one `Session`: a statement that returned `Ok` keeps its rows, whatever
//! happens to a statement that runs on the other thread at the same time.
//!
//! The overlap is certain, not likely: the first thread stops right after its first write and
//! goes on once the second thread's statement has returned. A session that runs one statement
//! at a time makes the second thread wait instead, so the first goes on after `PATIENCE`.
//!
//! The tests below the first seven hold the wait itself: no call waits for its own thread, and a
//! wait ends when the running call does, however it ends.

#![cfg(all(feature = "gql", feature = "testing-statement-injection"))]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;
use std::time::Duration;

use grafeo_common::testing::commit_hook::after_next_data_write;
use grafeo_common::testing::statement_failure::InjectedFailure;
use grafeo_common::types::Value;
use grafeo_common::utils::error::Result as GrafeoResult;
use grafeo_engine::procedures::{
    AlgorithmResult, ExternalAccess, GraphAccess, ParameterDef, Prepared, Procedure,
    ProcedureContext,
};
use grafeo_engine::{Config, GrafeoDB, HistoryRetention, Session};

const PATIENCE: Duration = Duration::from_secs(1);

/// What the two threads saw.
struct Seen {
    first: Result<(), String>,
    second: Result<(), String>,
    /// The second statement returned while the first one still ran.
    overlapped: bool,
    /// What another session counted of `:B` right after that.
    others_saw: Option<i64>,
    /// `:A` and `:B` when both were done.
    left: (i64, i64),
}

fn count(session: &Session, label: &str) -> i64 {
    let result = session
        .execute(&format!("MATCH (n:{label}) RETURN count(n) AS c"))
        .unwrap();
    match result.rows()[0][0] {
        Value::Int64(count) => count,
        ref other => panic!("a count, not {other:?}"),
    }
}

/// Runs `statement` on `one` and, after its first write, `INSERT (:B)` on `two` from another
/// thread. `fails` ends the first statement with an error once the second is done.
fn overlap(
    db: &GrafeoDB,
    one: Arc<Session>,
    two: Arc<Session>,
    statement: &str,
    fails: bool,
) -> Seen {
    let insert = |session: &Session| session.execute("INSERT (:B)").map(drop);
    overlap_with(db, one, two, statement, fails, insert)
}

/// [`overlap`] with another way to insert the `:B`.
fn overlap_with(
    db: &GrafeoDB,
    one: Arc<Session>,
    two: Arc<Session>,
    statement: &str,
    fails: bool,
    insert: fn(&Session) -> GrafeoResult<()>,
) -> Seen {
    let watcher = db.session();
    let (start, started) = mpsc::channel::<()>();
    let (finish, finished) = mpsc::channel::<()>();
    let (report, reported) = mpsc::channel::<(bool, Option<i64>)>();
    let second = thread::spawn(move || {
        started.recv().expect("the first statement wrote");
        let result = insert(&two);
        // The first thread may have stopped waiting.
        let _ = finish.send(());
        result.map_err(|error| error.to_string())
    });
    after_next_data_write(move || {
        start.send(()).unwrap();
        let overlapped = finished.recv_timeout(PATIENCE).is_ok();
        let others_saw = overlapped.then(|| count(&watcher, "B"));
        report.send((overlapped, others_saw)).unwrap();
        if fails { Err(InjectedFailure) } else { Ok(()) }
    });
    let first = one
        .execute(statement)
        .map(drop)
        .map_err(|error| error.to_string());
    let second = second.join().unwrap();
    let (overlapped, others_saw) = reported.recv().expect("the first statement wrote");
    let after = db.session();
    let seen = Seen {
        first,
        second,
        overlapped,
        others_saw,
        left: (count(&after, "A"), count(&after, "B")),
    };
    println!(
        "{statement}: first {:?}, second {:?}, overlapped {}, another session saw {:?} :B, left {:?} (:A, :B)",
        seen.first, seen.second, seen.overlapped, seen.others_saw, seen.left
    );
    seen
}

/// The second statement returned `Ok`, and its row is there.
fn assert_second_kept(seen: &Seen) {
    assert_eq!(seen.second, Ok(()), "the second thread's INSERT");
    assert_eq!(seen.left.1, 1, "rows of the second thread's INSERT");
}

#[test]
fn a_failed_statement_leaves_the_row_another_thread_inserted_on_the_session() {
    let db = GrafeoDB::new_in_memory();
    let session = Arc::new(db.session());
    let seen = overlap(
        &db,
        Arc::clone(&session),
        session,
        "UNWIND range(1, 100) AS i INSERT (:A {i: i})",
        true,
    );
    assert!(seen.first.is_err());
    assert_eq!(seen.left.0, 0, "the failed statement's own rows");
    assert_second_kept(&seen);
}

/// The same row written with a direct call instead of a statement.
#[test]
fn a_failed_statement_leaves_the_node_another_thread_created_on_the_session() {
    let db = GrafeoDB::new_in_memory();
    let session = Arc::new(db.session());
    let seen = overlap_with(
        &db,
        Arc::clone(&session),
        session,
        "UNWIND range(1, 100) AS i INSERT (:A {i: i})",
        true,
        |session| session.create_node(&["B"]).map(drop),
    );
    assert!(seen.first.is_err());
    assert_eq!(seen.left.0, 0, "the failed statement's own rows");
    assert_second_kept(&seen);
}

/// The same with an error a user's data can give: a division by zero in the last row.
#[test]
fn an_error_in_the_last_row_leaves_the_row_another_thread_inserted_on_the_session() {
    let db = GrafeoDB::new_in_memory();
    let session = Arc::new(db.session());
    let statement = "UNWIND range(1, 5000) AS i INSERT (:A {i: 1 / (5000 - i)})";
    let seen = overlap(&db, Arc::clone(&session), session, statement, false);
    assert!(seen.first.is_err(), "the last row divides by zero");
    assert_eq!(seen.left.0, 0, "the failed statement's own rows");
    assert_second_kept(&seen);
}

/// `Ok` outside a transaction means committed: another session sees the row at once.
#[test]
fn a_statement_that_returned_is_committed_while_another_thread_still_writes() {
    let db = GrafeoDB::new_in_memory();
    let session = Arc::new(db.session());
    let seen = overlap(
        &db,
        Arc::clone(&session),
        session,
        "UNWIND range(1, 100) AS i INSERT (:A {i: i})",
        false,
    );
    assert_eq!(seen.first, Ok(()));
    assert_eq!(seen.left.0, 100);
    assert_second_kept(&seen);
    if seen.overlapped && seen.second.is_ok() {
        assert_eq!(seen.others_saw, Some(1), "a row whose INSERT returned Ok");
    }
}

/// The control: with a session per thread, both guarantees hold, so the tests above fail for
/// the shared session alone.
#[test]
fn a_session_per_thread_keeps_the_row_of_the_other_thread() {
    let db = GrafeoDB::new_in_memory();
    let (one, two) = (Arc::new(db.session()), Arc::new(db.session()));
    let seen = overlap(
        &db,
        one,
        two,
        "UNWIND range(1, 100) AS i INSERT (:A {i: i})",
        true,
    );
    assert!(seen.first.is_err());
    assert!(seen.overlapped, "sessions do not wait for each other");
    assert_eq!(seen.others_saw, Some(1));
    assert_eq!((seen.second.clone(), seen.left), (Ok(()), (0, 1)));
}

/// `USE g` holds for its own statement: another thread's INSERT goes to the session's graph.
#[test]
fn the_graph_of_one_statement_is_not_the_graph_of_another_threads_statement() {
    let db = GrafeoDB::new_in_memory();
    let session = Arc::new(db.session());
    session.execute("CREATE GRAPH g").unwrap();
    let statement = "USE GRAPH g UNWIND range(1, 100) AS i INSERT (:A {i: i})";
    let seen = overlap(&db, Arc::clone(&session), session, statement, false);
    assert_eq!((seen.first.clone(), seen.second.clone()), (Ok(()), Ok(())));
    assert_eq!(
        seen.left,
        (0, 1),
        "`:A` in `g` and `:B` in the default graph"
    );
    let in_g = db
        .session()
        .execute("USE GRAPH g MATCH (a:A) RETURN count(a) AS c")
        .unwrap();
    assert_eq!(in_g.rows(), [[Value::Int64(100)]], "`:A` in `g`");
}

/// `execute_at_epoch` holds for its own statement: a read on another thread reads the present.
#[test]
fn the_epoch_of_one_statement_is_not_the_epoch_of_another_threads_statement() {
    let config = Config::in_memory().with_history_retention(HistoryRetention::Forever);
    let db = GrafeoDB::with_config(config).unwrap();
    let session = Arc::new(db.session());
    let before = db.current_epoch();
    session
        .execute("UNWIND range(1, 2000) AS i INSERT (:B {i: i})")
        .unwrap();
    let past = Arc::clone(&session);
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop = Arc::clone(&done);
    let reader = thread::spawn(move || {
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            let then = past
                .execute_at_epoch("MATCH (n:B) RETURN count(n) AS c", before)
                .unwrap();
            assert_eq!(then.rows(), [[Value::Int64(0)]], "the past");
        }
    });
    let counts: std::collections::BTreeSet<i64> = (0..2000).map(|_| count(&session, "B")).collect();
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    reader.join().unwrap();
    println!("counts of the present: {counts:?}");
    assert_eq!(counts.into_iter().collect::<Vec<_>>(), [2000]);
}

/// Fails when `body` does not return: a call that waits for ever must not hang the suite.
fn returns<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, wait) = mpsc::channel();
    let thread = thread::spawn(move || {
        let result = body();
        let _ = done.send(());
        result
    });
    let waited = wait.recv_timeout(Duration::from_secs(60));
    assert_ne!(
        waited,
        Err(mpsc::RecvTimeoutError::Timeout),
        "a call waits for ever"
    );
    match thread.join() {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    }
}

/// Runs `call` on another thread once this thread's next statement wrote its first row, and
/// gives the statement up to `PATIENCE` for it. The receiver tells whether it returned meanwhile.
fn during_the_next_write<T: Send + 'static>(
    call: impl FnOnce() -> T + Send + 'static,
) -> (thread::JoinHandle<T>, mpsc::Receiver<bool>) {
    let (start, started) = mpsc::channel::<()>();
    let (finish, finished) = mpsc::channel::<()>();
    let (report, reported) = mpsc::channel();
    let thread = thread::spawn(move || {
        started.recv().expect("the statement wrote");
        let result = call();
        let _ = finish.send(());
        result
    });
    after_next_data_write(move || {
        start.send(()).unwrap();
        report
            .send(finished.recv_timeout(PATIENCE).is_ok())
            .unwrap();
        Ok(())
    });
    (thread, reported)
}

/// Outside a transaction the write is refused, as its commit would end what the stream reads.
#[test]
fn a_write_beside_an_open_stream_of_its_own_thread_returns() {
    returns(|| {
        for in_transaction in [false, true] {
            let db = GrafeoDB::new_in_memory();
            let session = db.session();
            session
                .execute("UNWIND range(1, 5000) AS i INSERT (:A {i: i})")
                .unwrap();
            if in_transaction {
                session.execute("START TRANSACTION").unwrap();
            }
            let mut stream = session
                .execute_streaming("MATCH (n:A) RETURN n.i AS i")
                .unwrap();
            let mut rows = stream
                .next_chunk()
                .unwrap()
                .expect("a first chunk")
                .row_count();
            let written = session.execute("INSERT (:B)");
            assert_eq!(written.is_ok(), in_transaction, "{written:?}");
            while let Some(chunk) = stream.next_chunk().unwrap() {
                rows += chunk.row_count();
            }
            drop(stream);
            assert_eq!(rows, 5000);
            if in_transaction {
                session.execute("COMMIT").unwrap();
            }
            assert_eq!(count(&db.session(), "B"), i64::from(in_transaction));
        }
    });
}

/// A stream in a transaction reads what the transaction wrote: its pull waits for the write.
#[test]
fn a_pull_in_a_transaction_waits_for_the_write_of_another_thread() {
    returns(|| {
        let db = GrafeoDB::new_in_memory();
        let session = db.session();
        session.execute("INSERT (:A)").unwrap();
        session.execute("START TRANSACTION").unwrap();
        let mut stream = session
            .execute_streaming_owned("MATCH (n:A) RETURN n")
            .unwrap();
        let (puller, returned_meanwhile) = during_the_next_write(move || {
            stream.next_chunk().unwrap().map(|chunk| chunk.row_count())
        });
        session
            .execute("UNWIND range(1, 100) AS i INSERT (:B {i: i})")
            .unwrap();
        assert!(
            !returned_meanwhile.recv().unwrap(),
            "the pull ran beside the write"
        );
        assert_eq!(puller.join().unwrap(), Some(1));
        session.execute("COMMIT").unwrap();
    });
}

#[test]
fn a_commit_on_another_thread_waits_for_the_running_statement() {
    returns(|| {
        let db = GrafeoDB::new_in_memory();
        let session = Arc::new(db.session());
        session.execute("START TRANSACTION").unwrap();
        let other = Arc::clone(&session);
        let (commit, returned_meanwhile) =
            during_the_next_write(move || other.execute("COMMIT").map(drop));
        session
            .execute("UNWIND range(1, 100) AS i INSERT (:A {i: i})")
            .unwrap();
        assert!(
            !returned_meanwhile.recv().unwrap(),
            "COMMIT ran inside the statement"
        );
        commit.join().unwrap().unwrap();
        assert!(!session.in_transaction());
        assert_eq!(count(&db.session(), "A"), 100);
    });
}

#[test]
fn a_panic_in_the_running_statement_ends_the_wait_of_another_thread() {
    returns(|| {
        let db = GrafeoDB::new_in_memory();
        let session = Arc::new(db.session());
        let other = Arc::clone(&session);
        let (start, started) = mpsc::channel::<()>();
        let second = thread::spawn(move || {
            started.recv().unwrap();
            other.execute("INSERT (:B)").map(drop)
        });
        after_next_data_write(move || {
            start.send(()).unwrap();
            thread::sleep(Duration::from_millis(200));
            panic!("injected panic");
        });
        let first = catch_unwind(AssertUnwindSafe(|| {
            session.execute("INSERT (:A)").map(drop)
        }));
        assert!(first.is_err(), "the panic reaches the caller");
        // The waiting call returns; what it returns is not this test's.
        println!("after the panic: {:?}", second.join().unwrap());
    });
}

/// A close waits for the running statement alone; a call that waited for its turn then fails.
#[test]
fn a_close_ends_the_wait_of_another_thread() {
    returns(|| {
        let db = Arc::new(GrafeoDB::new_in_memory());
        let session = Arc::new(db.session());
        let (other, closer) = (Arc::clone(&session), Arc::clone(&db));
        let (waiting, _returned_meanwhile) = during_the_next_write(move || {
            let close = thread::spawn(move || closer.close());
            let inserted = other.execute("INSERT (:B)").map(drop);
            close.join().unwrap().unwrap();
            inserted
        });
        session
            .execute("UNWIND range(1, 100) AS i INSERT (:A {i: i})")
            .unwrap();
        if let Err(error) = waiting.join().unwrap() {
            assert!(error.to_string().contains("GRAFEO-T007"), "{error}");
        }
    });
}

/// The caller's iterator runs outside the turn: it may wait for a thread that uses the session.
#[test]
fn an_iterator_that_waits_for_another_thread_on_the_session_ends() {
    returns(|| {
        let db = GrafeoDB::new_in_memory();
        let session = Arc::new(db.session());
        let insert = |label: &'static str| {
            let other = Arc::clone(&session);
            std::iter::once_with(move || {
                thread::spawn(move || other.execute(&format!("INSERT (:{label})")).map(drop))
                    .join()
                    .unwrap()
                    .unwrap();
                ("k", 1_i64)
            })
        };
        let node = session.create_node_with_props(&["A"], insert("B")).unwrap();
        session
            .create_edge_with_props(node, node, "R", insert("C"))
            .unwrap();
        assert_eq!(
            (
                count(&session, "A"),
                count(&session, "B"),
                count(&session, "C")
            ),
            (1, 1, 1)
        );
        #[cfg(feature = "triple-store")]
        {
            use grafeo_core::graph::rdf::{Term, Triple};

            let iri = |name: &str| Term::iri(format!("http://ex.org/{name}"));
            let knows = Triple::new(iri("mia"), iri("knows"), iri("jules"));
            let triples = insert("D").map(|_| knows.clone());
            assert_eq!(session.insert_triples(None, triples).unwrap(), 1);
            let quads = insert("E").map(|_| (Some("http://ex.org/paris"), knows.clone()));
            assert_eq!(session.insert_rdf_quads(quads).unwrap(), 1);
            assert_eq!((count(&session, "D"), count(&session, "E")), (1, 1));
        }
    });
}

/// Counts `:A` through the session that calls it, once per call, after `before` ran.
struct CountsAgain {
    session: Arc<OnceLock<Arc<Session>>>,
    before: fn(),
}

impl Procedure for CountsAgain {
    fn name(&self) -> &str {
        "myapp.again"
    }

    fn description(&self) -> &str {
        "Runs a statement on the session that calls it"
    }

    fn parameters(&self) -> &[ParameterDef] {
        &[]
    }

    fn external_access(&self) -> ExternalAccess {
        ExternalAccess::None
    }

    fn graph_access(&self) -> GraphAccess {
        GraphAccess::Reads
    }

    fn output_columns(&self) -> Vec<String> {
        vec!["c".to_string()]
    }

    fn compute(&self, _: &ProcedureContext<'_>, _: &Prepared) -> GrafeoResult<AlgorithmResult> {
        (self.before)();
        let session = self.session.get().expect("set by the test");
        let mut result = AlgorithmResult::new(self.output_columns());
        result.add_row(vec![Value::Int64(count(session, "A"))]);
        Ok(result)
    }
}

fn with_counts_again(before: fn()) -> (Arc<GrafeoDB>, Arc<Session>) {
    let slot = Arc::new(OnceLock::new());
    let procedure = CountsAgain {
        session: Arc::clone(&slot),
        before,
    };
    let config = Config::in_memory().with_procedure(Arc::new(procedure));
    let db = Arc::new(GrafeoDB::with_config(config).unwrap());
    let session = Arc::new(db.session());
    session.execute("INSERT (:A), (:A)").unwrap();
    assert!(slot.set(Arc::clone(&session)).is_ok());
    (db, session)
}

#[test]
fn a_procedure_uses_the_session_that_calls_it() {
    returns(|| {
        let (_db, session) = with_counts_again(|| ());
        let result = session
            .execute("CALL myapp.again() YIELD c RETURN c")
            .unwrap();
        assert_eq!(result.rows(), [[Value::Int64(2)]]);
    });
}

/// The call inside the call goes on while a `close()` waits for the outer one.
#[test]
fn a_procedure_uses_its_session_while_another_thread_closes_the_database() {
    static IN_THE_CALL: std::sync::Barrier = std::sync::Barrier::new(2);
    returns(|| {
        let (db, session) = with_counts_again(|| {
            IN_THE_CALL.wait();
            // The close has begun; by now it waits for the slot of this session.
            thread::sleep(Duration::from_millis(500));
        });
        let close = thread::spawn(move || {
            IN_THE_CALL.wait();
            db.close()
        });
        let result = session.execute("CALL myapp.again() YIELD c RETURN c");
        close.join().unwrap().unwrap();
        assert_eq!(result.unwrap().rows(), [[Value::Int64(2)]], "the call");
    });
}
