//! A statement outside a transaction never leaves one open, however it ends: with a panic the
//! program catches, or refused beside an open stream. A write after it that returns `Ok` is seen
//! by another session. In an open transaction, a statement that panicked is undone and the rest
//! commits.

#![cfg(all(feature = "gql", feature = "testing-statement-injection"))]

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind, panic_any};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread;
use std::time::Duration;

use grafeo_common::testing::commit_hook::after_next_data_write;
use grafeo_common::types::{EpochId, PropertyKey, Value};
use grafeo_common::utils::error::Result as GrafeoResult;
use grafeo_engine::database::{EdgeUpsertOptions, QueryResult};
use grafeo_engine::procedures::{
    AlgorithmResult, ExternalAccess, GraphAccess, ParameterDef, Prepared, Procedure,
    ProcedureContext,
};
use grafeo_engine::{Config, GrafeoDB, HistoryRetention, OwnedResultStream, ResultStream, Session};

const PANIC: &str = "injected panic";

/// Runs `call`, which must panic with `PANIC`: the caller gets the panic that was raised.
fn panics<T>(call: impl FnOnce() -> T) {
    let raised = catch_unwind(AssertUnwindSafe(|| drop(call()))).expect_err("a panic");
    assert_eq!(raised.downcast_ref::<&str>(), Some(&PANIC));
}

/// Runs `statement` and panics right after its first write.
fn panics_after_a_write(session: &Session, statement: &str) {
    after_next_data_write(|| panic_any(PANIC));
    panics(|| session.execute(statement));
}

fn count(session: &Session, pattern: &str) -> i64 {
    let result = session
        .execute(&format!("MATCH {pattern} RETURN count(*) AS c"))
        .unwrap();
    match result.rows()[0][0] {
        Value::Int64(count) => count,
        ref other => panic!("a count, not {other:?}"),
    }
}

/// Every `:A` as another session sees it: its `i` and its `k`.
fn people(db: &GrafeoDB) -> Vec<Vec<Value>> {
    db.execute("MATCH (n:A) RETURN n.i AS i, n.k AS k ORDER BY i")
        .unwrap()
        .rows()
        .to_vec()
}

fn with_people() -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(1, 3) AS i INSERT (:A {i: i, k: 0})")
        .unwrap();
    db
}

/// One write of each kind, over several rows: the panic comes with the first row written.
const WRITES: [&str; 5] = [
    "UNWIND range(4, 9) AS i INSERT (:A {i: i})",
    "MATCH (n:A) SET n.k = 1",
    "MATCH (n:A) DETACH DELETE n",
    "MATCH (n:A) CALL (n) { INSERT (:A {i: n.i + 10}) }",
    "MATCH (n:A) REMOVE n.k",
];

/// The next write after the statement is committed when it returned.
fn assert_next_write_is_kept(db: &GrafeoDB, session: &Session, what: &str) {
    assert!(!session.in_transaction(), "{what}: a transaction is open");
    let before = count(&db.session(), "(:Next)");
    session.execute("INSERT (:Next)").unwrap();
    assert_eq!(count(&db.session(), "(:Next)"), before + 1, "{what}");
}

#[test]
fn a_statement_that_panicked_leaves_nothing_and_the_next_write_is_kept() {
    for statement in WRITES {
        let db = with_people();
        let before = people(&db);
        let session = db.session();
        panics_after_a_write(&session, statement);
        assert_eq!(people(&db), before, "{statement}");
        assert_next_write_is_kept(&db, &session, statement);
        assert_eq!(people(&db), before, "{statement}, after the next write");
    }
}

#[test]
fn a_statement_that_panicked_in_a_transaction_is_undone_and_the_rest_commits() {
    for statement in WRITES {
        let db = with_people();
        let before = people(&db);
        let session = db.session();
        session.execute("START TRANSACTION").unwrap();
        session.execute("INSERT (:First)").unwrap();
        panics_after_a_write(&session, statement);
        assert!(session.in_transaction(), "{statement}: it goes on");
        session.execute("INSERT (:Last)").unwrap();
        session.execute("COMMIT").unwrap();
        assert_eq!(people(&db), before, "{statement}");
        let watcher = db.session();
        let kept = (count(&watcher, "(:First)"), count(&watcher, "(:Last)"));
        assert_eq!(kept, (1, 1), "{statement}");
        assert_next_write_is_kept(&db, &session, statement);
    }
}

#[test]
fn a_savepoint_from_before_the_panic_still_works() {
    for statement in WRITES {
        let db = with_people();
        let before = people(&db);
        let session = db.session();
        session.execute("START TRANSACTION").unwrap();
        session.execute("INSERT (:First)").unwrap();
        session.savepoint("s").unwrap();
        session.execute("INSERT (:Undone)").unwrap();
        panics_after_a_write(&session, statement);
        session.rollback_to_savepoint("s").unwrap();
        session.execute("COMMIT").unwrap();
        assert_eq!(people(&db), before, "{statement}");
        let watcher = db.session();
        let kept = (count(&watcher, "(:First)"), count(&watcher, "(:Undone)"));
        assert_eq!(kept, (1, 0), "{statement}");
    }
}

/// `USE g` holds for its own statement, also when it panics.
#[test]
fn a_panic_puts_the_graph_back() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    session.execute("CREATE GRAPH g").unwrap();
    panics_after_a_write(&session, "USE GRAPH g INSERT (:A)");
    assert_next_write_is_kept(&db, &session, "after USE GRAPH");
}

/// `execute_at_epoch` reads the past for its own statement, also when it panics.
#[test]
fn a_panic_puts_the_epoch_back() {
    const CALL: &str = "CALL myapp.runs() YIELD c RETURN c";
    let calls: [fn(&Session, EpochId) -> GrafeoResult<QueryResult>; 2] = [
        |session, past| session.execute_at_epoch(CALL, past),
        |session, past| session.execute_at_epoch_with_params(CALL, past, Some(HashMap::new())),
    ];
    for call in calls {
        let config = Config::in_memory().with_history_retention(HistoryRetention::Forever);
        let (db, session) = with_procedure(config, |_| panic_any(PANIC));
        let past = db.current_epoch();
        session.execute("INSERT (:A)").unwrap();
        panics(|| call(&session, past));
        assert_eq!(count(&session, "(:A)"), 1);
        assert_next_write_is_kept(&db, &session, "after a read at an epoch");
    }
}

/// `CALL myapp.runs()` runs `body` on the session that calls it, and gives one row of 1.
struct Runs {
    session: Arc<OnceLock<Arc<Session>>>,
    body: fn(&Session) -> GrafeoResult<()>,
}

/// A database with `myapp.runs()`, and the session to call it on.
fn with_procedure(
    config: Config,
    body: fn(&Session) -> GrafeoResult<()>,
) -> (GrafeoDB, Arc<Session>) {
    let session = Arc::new(OnceLock::new());
    let runs = Runs {
        session: Arc::clone(&session),
        body,
    };
    let db = GrafeoDB::with_config(config.with_procedure(Arc::new(runs))).unwrap();
    let caller = Arc::new(db.session());
    assert!(session.set(Arc::clone(&caller)).is_ok());
    (db, caller)
}

impl Procedure for Runs {
    fn name(&self) -> &str {
        "myapp.runs"
    }

    fn description(&self) -> &str {
        "Runs a function on the session that calls it"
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
        (self.body)(self.session.get().expect("set by the test"))?;
        let mut result = AlgorithmResult::new(self.output_columns());
        result.add_row(vec![Value::Int64(1)]);
        Ok(result)
    }
}

/// A write of several statements: nothing of it is left, and the same call then works.
#[test]
fn an_edge_upsert_that_panicked_leaves_nothing() {
    let db = GrafeoDB::new_in_memory();
    db.execute("INSERT (:A {id: 1}), (:A {id: 2})").unwrap();
    let rows = || {
        let row = |id: i64| {
            [("id", id), ("src", 1), ("dst", 2)]
                .map(|(key, value)| (PropertyKey::new(key), Value::Int64(value)))
                .into_iter()
                .collect::<HashMap<_, _>>()
        };
        vec![row(1), row(2)]
    };
    let upsert = || db.upsert_edges("R", rows(), &EdgeUpsertOptions::new());
    after_next_data_write(|| panic_any(PANIC));
    panics(upsert);
    assert_eq!(count(&db.session(), "()-[:R]->()"), 0);
    upsert().unwrap();
    assert_eq!(count(&db.session(), "()-[:R]->()"), 2);
}

/// The write of another thread that waited for its turn starts after the undo.
#[test]
fn a_write_that_waited_for_a_statement_that_panicked_is_kept() {
    let db = GrafeoDB::new_in_memory();
    let session = Arc::new(db.session());
    let other = Arc::clone(&session);
    let (start, started) = mpsc::channel::<()>();
    let second = thread::spawn(move || {
        started.recv().unwrap();
        other.execute("INSERT (:Next)").map(drop)
    });
    after_next_data_write(move || {
        start.send(()).unwrap();
        thread::sleep(Duration::from_millis(200));
        panic_any(PANIC)
    });
    panics(|| session.execute("INSERT (:A)"));
    second.join().unwrap().unwrap();
    let watcher = db.session();
    let kept = (count(&watcher, "(:A)"), count(&watcher, "(:Next)"));
    assert_eq!(kept, (0, 1));
    assert_next_write_is_kept(&db, &session, "after both");
}

/// A stream of either kind: the borrowed one, and the owned one the bindings use.
enum Stream<'a> {
    Borrowed(ResultStream<'a>),
    Owned(OwnedResultStream),
}

impl Stream<'_> {
    fn open<'a>(session: &'a Session, query: &str, owned: bool) -> Stream<'a> {
        if owned {
            Stream::Owned(session.execute_streaming_owned(query).unwrap())
        } else {
            Stream::Borrowed(session.execute_streaming(query).unwrap())
        }
    }

    /// The rows of the next chunk; 0 at the end.
    fn pull(&mut self) -> usize {
        match self {
            Stream::Borrowed(stream) => stream.next_chunk(),
            Stream::Owned(stream) => stream.next_chunk(),
        }
        .unwrap()
        .map_or(0, |chunk| chunk.row_count())
    }
}

/// `result` is the refusal beside an open stream.
fn assert_refused<T>(result: GrafeoResult<T>, what: &str) {
    let Err(error) = result else {
        panic!("{what}: not refused");
    };
    let error = error.to_string();
    assert!(
        error.contains("while streaming results are active"),
        "{what}: {error}"
    );
}

type Write = fn(&Session) -> GrafeoResult<()>;

/// Writes that each would leave a `:B`, a `k` of 1 or a triple.
const BESIDE_A_STREAM: [(&str, Write); 5] = [
    ("INSERT", |session| session.execute("INSERT (:B)").map(drop)),
    ("SET", |session| {
        session.execute("MATCH (n:A) SET n.k = 1").map(drop)
    }),
    ("a statement that fails", |session| {
        session
            .execute("UNWIND [1, 0] AS i INSERT (:B {i: 1 / i})")
            .map(drop)
    }),
    ("create_node", |session| {
        session.create_node(&["B"]).map(drop)
    }),
    ("a SPARQL update", |session| {
        session
            .execute_sparql("INSERT DATA { <urn:a> <urn:b> <urn:c> }")
            .map(drop)
    }),
];

/// Outside a transaction a write beside an open stream is refused, however often. It leaves
/// nothing, the stream gives all its rows, and the writes after the stream are kept.
#[test]
fn a_write_refused_beside_a_stream_leaves_no_transaction() {
    for (name, write) in BESIDE_A_STREAM {
        for owned in [false, true] {
            let what = format!("{name}, owned {owned}");
            let db = GrafeoDB::new_in_memory();
            let session = db.session();
            session
                .execute("UNWIND range(1, 5000) AS i INSERT (:A {i: i, k: 0})")
                .unwrap();
            let mut stream = Stream::open(&session, "MATCH (n:A) RETURN n.k AS k", owned);
            let mut rows = stream.pull();
            for _ in 0..2 {
                assert_refused(write(&session), &what);
                assert!(!session.in_transaction(), "{what}: a transaction is open");
            }
            loop {
                let more = stream.pull();
                rows += more;
                if more == 0 {
                    break;
                }
            }
            assert_eq!(rows, 5000, "{what}: rows of the stream");
            drop(stream);
            assert_next_write_is_kept(&db, &session, &what);
            let watcher = db.session();
            let left = (count(&watcher, "(:B)"), count(&watcher, "(:A {k: 1})"));
            assert_eq!(left, (0, 0), "{what}");
            let triples = watcher
                .execute_sparql("SELECT ?s WHERE { ?s ?p ?o }")
                .unwrap();
            assert_eq!(triples.rows().len(), 0, "{what}");
        }
    }
}

/// In an open transaction nothing changed: a write runs beside the stream, and `COMMIT` waits.
#[test]
fn a_transaction_goes_on_beside_its_stream() {
    for owned in [false, true] {
        let db = with_people();
        let session = db.session();
        session.execute("START TRANSACTION").unwrap();
        let mut stream = Stream::open(&session, "MATCH (n:A) RETURN n.i AS i", owned);
        assert_eq!(stream.pull(), 3);
        session.execute("INSERT (:B)").unwrap();
        assert_refused(session.execute("COMMIT"), "COMMIT");
        assert!(session.in_transaction());
        drop(stream);
        session.execute("COMMIT").unwrap();
        assert_eq!(count(&db.session(), "(:B)"), 1);
    }
}

/// A stream the statement itself opened refuses its commit: the statement is undone, and the
/// stream shows none of its rows.
#[test]
fn a_statement_that_leaves_a_stream_open_is_undone() {
    static KEPT: Mutex<Option<OwnedResultStream>> = Mutex::new(None);
    let (db, session) = with_procedure(Config::in_memory(), |session| {
        let stream = session.execute_streaming_owned("MATCH (n:B) RETURN n.i AS i")?;
        *KEPT.lock().unwrap() = Some(stream);
        Ok(())
    });
    let statement = "CALL myapp.runs() YIELD c INSERT (:B {i: c})";
    assert_refused(session.execute(statement), statement);
    assert!(!session.in_transaction(), "a transaction is open");
    let mut stream = KEPT.lock().unwrap().take().expect("a stream");
    let pulled = stream
        .next_chunk()
        .map(|chunk| chunk.map_or(0, |chunk| chunk.row_count()));
    assert!(!matches!(pulled, Ok(1..)), "rows of the undone statement");
    drop(stream);
    assert_next_write_is_kept(&db, &session, "after the stream");
    assert_eq!(count(&db.session(), "(:B)"), 0);
}

/// A transaction the statement itself began, once or twice, ends with the statement: committed
/// with it, or undone when it fails or panics.
#[test]
fn a_statement_that_leaves_a_transaction_open_ends_it() {
    let bodies: [fn(&Session) -> GrafeoResult<()>; 2] = [
        |session| session.execute("START TRANSACTION").map(drop),
        |session| {
            session.execute("START TRANSACTION")?;
            session.execute("INSERT (:B)")?;
            session.execute("START TRANSACTION").map(drop)
        },
    ];
    for (body, inner) in bodies.into_iter().zip([0, 1]) {
        let (db, session) = with_procedure(Config::in_memory(), body);
        let watcher = db.session();
        let write = "CALL myapp.runs() YIELD c INSERT (:B {i: c})";

        session.execute(write).unwrap();
        assert_eq!(count(&watcher, "(:B)"), 1 + inner, "it returned");
        assert_next_write_is_kept(&db, &session, "it returned");

        let fails = "CALL myapp.runs() YIELD c UNWIND [1, 0] AS i INSERT (:B {i: c / i})";
        session.execute(fails).expect_err("a division by zero");
        assert_eq!(count(&watcher, "(:B)"), 1 + inner, "it failed");
        assert_next_write_is_kept(&db, &session, "it failed");

        let panics_at_a_write = "CALL myapp.runs() YIELD c MATCH (n:B) SET n.k = c";
        panics_after_a_write(&session, panics_at_a_write);
        assert_eq!(count(&watcher, "(:B {k: 1})"), 0, "it panicked");
        assert_eq!(count(&watcher, "(:B)"), 1 + inner, "it panicked");
        assert_next_write_is_kept(&db, &session, "it panicked");
    }
}
