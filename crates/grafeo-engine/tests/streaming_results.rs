//! Integration tests for `execute_streaming()` / `OwnedResultStream`.
//!
//! Focus of this first pass:
//! - Equivalence: a streamed result collected back matches the materialized one.
//! - Early drop does not leak (counter returns to 0, subsequent commit is fine).
//! - Non-streamable queries (mutations, EXPLAIN, ORDER BY, aggregate, session
//!   commands) are rejected with a clear error.

use grafeo_common::types::{LogicalType, Value};
use grafeo_engine::GrafeoDB;

/// Seeds a small Person/KNOWS graph. Test data names follow the repo
/// convention (Alix, Gus, Tarantino characters).
fn seed_people(db: &GrafeoDB) {
    let alix = db.create_node(&["Person"]).unwrap();
    let gus = db.create_node(&["Person"]).unwrap();
    let vincent = db.create_node(&["Person"]).unwrap();
    let jules = db.create_node(&["Person"]).unwrap();
    let mia = db.create_node(&["Person"]).unwrap();

    db.set_node_property(alix, "name", Value::String("Alix".into()))
        .unwrap();
    db.set_node_property(alix, "age", Value::Int64(32)).unwrap();
    db.set_node_property(gus, "name", Value::String("Gus".into()))
        .unwrap();
    db.set_node_property(gus, "age", Value::Int64(28)).unwrap();
    db.set_node_property(vincent, "name", Value::String("Vincent".into()))
        .unwrap();
    db.set_node_property(vincent, "age", Value::Int64(45))
        .unwrap();
    db.set_node_property(jules, "name", Value::String("Jules".into()))
        .unwrap();
    db.set_node_property(jules, "age", Value::Int64(40))
        .unwrap();
    db.set_node_property(mia, "name", Value::String("Mia".into()))
        .unwrap();
    db.set_node_property(mia, "age", Value::Int64(24)).unwrap();

    db.create_edge(alix, gus, "KNOWS").unwrap();
    db.create_edge(vincent, jules, "KNOWS").unwrap();
    db.create_edge(jules, mia, "KNOWS").unwrap();
}

#[test]
fn streaming_matches_materialized_scan() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    let query = "MATCH (p:Person) RETURN p.name AS name, p.age AS age";

    let materialized = db.execute(query).expect("execute");
    let streamed = db
        .execute_streaming(query)
        .expect("execute_streaming")
        .collect()
        .expect("collect");

    // Streaming does not guarantee a specific row order vs materialized in the
    // absence of ORDER BY, but it must yield the same multiset of rows.
    let mut mat_sorted = materialized.rows().to_vec();
    let mut str_sorted = streamed.rows().to_vec();
    mat_sorted.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    str_sorted.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));

    assert_eq!(
        mat_sorted, str_sorted,
        "streaming must produce the same rows as materialized execution"
    );
    assert_eq!(
        streamed.columns,
        vec!["name".to_string(), "age".to_string()]
    );
}

#[test]
fn streaming_matches_materialized_filter() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    let query = "MATCH (p:Person) WHERE p.age > 30 RETURN p.name AS name";

    let materialized = db.execute(query).expect("execute");
    let streamed = db
        .execute_streaming(query)
        .expect("execute_streaming")
        .collect()
        .expect("collect");

    assert_eq!(materialized.rows().len(), streamed.rows().len());

    let mut mat_sorted = materialized.rows().to_vec();
    let mut str_sorted = streamed.rows().to_vec();
    mat_sorted.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    str_sorted.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(mat_sorted, str_sorted);
}

#[test]
fn streaming_row_iter_yields_every_row() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    let stream = db
        .execute_streaming("MATCH (p:Person) RETURN p.name")
        .expect("execute_streaming");
    let cols = stream.columns().to_vec();
    assert_eq!(cols, vec!["p.name".to_string()]);

    let rows: Vec<_> = stream
        .into_row_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("row iter");
    assert_eq!(rows.len(), 5);
}

#[test]
fn streaming_early_drop_releases_counter() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    // Build a stream, pull one chunk, then drop the stream without exhausting.
    {
        let mut stream = db
            .execute_streaming("MATCH (p:Person) RETURN p.name")
            .expect("execute_streaming");
        let _first = stream.next_chunk().expect("first chunk");
        // stream drops here mid-iteration
    }

    // A subsequent full execute must still work and return all five rows.
    let result = db
        .execute("MATCH (p:Person) RETURN p.name")
        .expect("execute");
    assert_eq!(result.rows().len(), 5);
}

#[test]
fn streaming_rejects_mutation() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    let err = db
        .execute_streaming("INSERT (:Person {name: 'Butch'})")
        .expect_err("should reject mutations");
    let msg = err.to_string();
    assert!(
        msg.to_lowercase().contains("mutat")
            || msg.to_lowercase().contains("execute() instead")
            || msg.to_lowercase().contains("cannot be streamed"),
        "expected rejection message, got: {msg}"
    );
}

#[test]
fn streaming_rejects_order_by() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    // ORDER BY compiles to a push-based pipeline (Sort is a pipeline breaker).
    let err = db
        .execute_streaming("MATCH (p:Person) RETURN p.name AS n ORDER BY n")
        .expect_err("should reject push pipelines");
    assert!(
        err.to_string().to_lowercase().contains("push")
            || err
                .to_string()
                .to_lowercase()
                .contains("cannot be streamed"),
        "expected push-pipeline rejection, got: {err}"
    );
}

#[test]
fn streaming_rejects_session_command() {
    let db = GrafeoDB::new_in_memory();
    let err = db
        .execute_streaming("SESSION SET GRAPH analytics")
        .expect_err("should reject session commands");
    assert!(err.to_string().to_lowercase().contains("session"));
}

#[test]
fn streaming_rejects_explain() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let err = db
        .execute_streaming("EXPLAIN MATCH (p:Person) RETURN p.name")
        .expect_err("should reject EXPLAIN");
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("explain") || msg.contains("cannot be streamed"),
        "expected EXPLAIN rejection, got: {msg}"
    );
}

#[test]
fn streaming_empty_result_yields_no_rows() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);

    let rows: Vec<_> = db
        .execute_streaming("MATCH (p:Person) WHERE p.age > 999 RETURN p.name")
        .expect("execute_streaming")
        .into_row_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("row iter");
    assert!(rows.is_empty(), "{rows:?}");
}

// -------- Session-scoped streaming (ResultStream<'s> / RowIterator<'s>) ----

#[test]
fn session_streaming_yields_expected_rows() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let session = db.session();

    let stream = session
        .execute_streaming("MATCH (p:Person) RETURN p.name")
        .expect("session execute_streaming");
    assert_eq!(stream.columns(), &["p.name".to_string()]);

    let rows: Vec<_> = stream
        .into_row_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("rows");
    assert_eq!(rows.len(), 5);
}

#[test]
fn session_streaming_row_iterator_exposes_columns() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let session = db.session();

    let iter = session
        .execute_streaming("MATCH (p:Person) RETURN p.name AS n, p.age AS a")
        .expect("execute_streaming")
        .into_row_iter();
    assert_eq!(iter.columns(), &["n".to_string(), "a".to_string()]);
}

#[test]
fn session_streaming_next_chunk_then_exhaustion_returns_none() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let session = db.session();

    let mut stream = session
        .execute_streaming("MATCH (p:Person) RETURN p.name")
        .expect("execute_streaming");

    let first = stream.next_chunk().expect("first chunk");
    assert!(first.is_some(), "first chunk should yield rows");

    while stream.next_chunk().expect("chunk").is_some() {}
    // Exhaustion is idempotent: further next_chunk calls stay at None.
    assert!(stream.next_chunk().expect("post-exhaustion").is_none());
}

#[test]
fn session_streaming_collect_matches_execute() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let session = db.session();

    let materialized = session
        .execute("MATCH (p:Person) RETURN p.name")
        .expect("execute");
    let streamed = session
        .execute_streaming("MATCH (p:Person) RETURN p.name")
        .expect("execute_streaming")
        .collect()
        .expect("collect");
    assert_eq!(materialized.rows().len(), streamed.rows().len());
}

#[test]
fn session_streaming_rejects_schema_command() {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();
    // ResultStream doesn't impl Debug, so we can't use expect_err here.
    let Err(err) = session.execute_streaming("CREATE GRAPH analytics") else {
        panic!("schema DDL must not be streamable");
    };
    let msg = err.to_string().to_lowercase();
    assert!(
        msg.contains("schema") || msg.contains("cannot be streamed"),
        "expected schema DDL rejection, got: {msg}"
    );
}

#[test]
fn session_streaming_second_call_hits_plan_cache() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let session = db.session();

    let query = "MATCH (p:Person) WHERE p.age > 30 RETURN p.name";
    let first: Vec<_> = session
        .execute_streaming(query)
        .expect("first")
        .into_row_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("first rows");
    // Second call goes through the cache-hit branch in build_streaming_plan.
    let second: Vec<_> = session
        .execute_streaming(query)
        .expect("second")
        .into_row_iter()
        .collect::<Result<Vec<_>, _>>()
        .expect("second rows");
    assert_eq!(first.len(), second.len());
}

// -------- OwnedResultStream / OwnedRowIterator specifics ------------------

#[test]
fn owned_stream_column_types_start_as_any() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let stream = db
        .execute_streaming("MATCH (p:Person) RETURN p.name AS name, p.age AS age")
        .expect("execute_streaming");
    let types = stream.column_types();
    assert_eq!(types.len(), 2);
    assert!(types.iter().all(|t| matches!(t, LogicalType::Any)));
}

#[test]
fn owned_stream_column_types_refine_after_first_chunk() {
    // refine_column_types runs after every non-empty chunk. Property accesses
    // like `p.name` stay as `Any` because GQL values are dynamically typed per
    // row, so we only assert that the slot count stays consistent and the
    // refinement path is actually exercised.
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let mut stream = db
        .execute_streaming("MATCH (p:Person) RETURN p.name AS name, p.age AS age")
        .expect("execute_streaming");
    let _ = stream.next_chunk().expect("chunk");
    assert_eq!(stream.column_types().len(), 2);
}

#[test]
fn owned_stream_debug_lists_columns() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let stream = db
        .execute_streaming("MATCH (p:Person) RETURN p.name AS name")
        .expect("execute_streaming");
    let dbg = format!("{stream:?}");
    assert!(dbg.contains("OwnedResultStream"));
    assert!(dbg.contains("name"));
}

#[test]
fn owned_row_iterator_exposes_columns() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let iter = db
        .execute_streaming("MATCH (p:Person) RETURN p.name AS n")
        .expect("execute_streaming")
        .into_row_iter();
    assert_eq!(iter.columns(), &["n".to_string()]);
}

#[test]
fn owned_stream_next_chunk_exhaustion_is_idempotent() {
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let mut stream = db
        .execute_streaming("MATCH (p:Person) RETURN p.name")
        .expect("execute_streaming");
    while stream.next_chunk().expect("chunk").is_some() {}
    assert!(stream.next_chunk().expect("after exhaustion").is_none());
    assert!(
        stream
            .next_chunk()
            .expect("after exhaustion again")
            .is_none()
    );
}

/// An open stream reads the transaction, so COMMIT and ROLLBACK wait for it: refused while it is
/// open, whichever kind of stream (the borrowed one and the owned one the bindings use) and
/// whichever form (the method, the statement). Dropped or read to the end, the stream lets the
/// transaction end. Outside a transaction an owned stream reads as before.
#[test]
fn an_open_stream_holds_off_the_transactions_end() {
    const READ: &str = "MATCH (p:Person) RETURN p.name";
    let refused = |result: grafeo_common::utils::error::Result<()>, what: &str| {
        let error = result.expect_err(what);
        assert!(
            error
                .to_string()
                .contains("while streaming results are active"),
            "{what}: {error}"
        );
    };

    // The borrowed stream, through the statement forms (the methods need the session itself).
    for end in ["COMMIT", "ROLLBACK"] {
        let db = GrafeoDB::new_in_memory();
        seed_people(&db);
        let mut session = db.session();
        session.begin_transaction().unwrap();
        {
            let _stream = session.execute_streaming(READ).unwrap();
            refused(
                session.execute(end).map(|_| ()),
                &format!("borrowed, {end}"),
            );
        }
        session.rollback().unwrap();
    }

    // The owned stream, through the methods and the statements.
    for (end, by_statement) in [
        ("commit", false),
        ("rollback", false),
        ("COMMIT", true),
        ("ROLLBACK", true),
    ] {
        let db = GrafeoDB::new_in_memory();
        seed_people(&db);
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let mut stream = session.execute_streaming_owned(READ).unwrap();
        let _first = stream.next_chunk().unwrap();
        let attempt = |session: &mut grafeo_engine::session::Session| {
            if by_statement {
                session.execute(end).map(|_| ())
            } else if end == "commit" {
                session.commit()
            } else {
                session.rollback()
            }
        };
        refused(attempt(&mut session), &format!("owned, {end}"));
        drop(stream);
        attempt(&mut session).unwrap_or_else(|error| panic!("owned, {end}, dropped: {error}"));
    }

    // An owned stream read to the end no longer holds the transaction.
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    let mut stream = session.execute_streaming_owned(READ).unwrap();
    while stream.next_chunk().unwrap().is_some() {}
    session
        .commit()
        .unwrap_or_else(|error| panic!("an exhausted stream: {error}"));
    drop(stream);

    // Outside a transaction an owned stream reads all rows, and the session goes on.
    let db = GrafeoDB::new_in_memory();
    seed_people(&db);
    let session = db.session();
    let stream = session.execute_streaming_owned(READ).unwrap();
    let rows = stream
        .into_row_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(session.execute(READ).unwrap().rows().len(), 5);
}

/// A session dropped under an open owned stream ends: its transaction, every nested level
/// included, rolls back (a new session sees none of its writes, and the write it held no longer
/// conflicts), and the stream's next pull fails with the ended-session error; dropping the
/// stream afterwards is fine.
#[cfg(feature = "gql")]
#[test]
fn dropping_the_session_under_an_open_owned_stream_rolls_its_transaction_back() {
    const READ: &str = "MATCH (p:Person) RETURN p.name";
    for levels in [1, 2] {
        let what = format!("{levels} transaction level(s)");
        let db = GrafeoDB::new_in_memory();
        seed_people(&db);
        let mut session = db.session();
        for _ in 0..levels {
            session.begin_transaction().unwrap();
        }
        let mut stream = session.execute_streaming_owned(READ).unwrap();
        assert!(
            stream.next_chunk().unwrap().is_some(),
            "{what}: a first chunk"
        );
        session
            .execute("INSERT (:Person {name: 'Butch'})")
            .unwrap_or_else(|error| panic!("{what}: the insert: {error}"));
        session
            .execute("MATCH (p:Person {name: 'Alix'}) SET p.age = 1")
            .unwrap_or_else(|error| panic!("{what}: the update: {error}"));
        drop(session);

        let butch = db
            .session()
            .execute("MATCH (p:Person {name: 'Butch'}) RETURN p")
            .unwrap()
            .rows()
            .len();
        assert_eq!(
            butch, 0,
            "{what}: the dropped session's insert is rolled back"
        );
        db.session()
            .execute("MATCH (p:Person {name: 'Alix'}) SET p.age = 2")
            .unwrap_or_else(|error| {
                panic!("{what}: the dropped session's write on Alix still conflicts: {error}")
            });
        db.gc();

        let error = stream
            .next_chunk()
            .expect_err("the stream of an ended session reads no more");
        assert!(
            error
                .to_string()
                .contains("the session that opened this stream ended"),
            "{what}: {error}"
        );
        drop(stream);
    }
}

/// Outside a transaction a session's owned stream outlives the session: dropped at once (as a
/// binding's temporary session is) or after a first pull, the stream reads every row to its end.
#[cfg(feature = "gql")]
#[test]
fn an_owned_stream_outside_a_transaction_reads_on_after_its_session_drops() {
    const READ: &str = "MATCH (p:Person) RETURN p.name";
    for pulled_first in [false, true] {
        let db = GrafeoDB::new_in_memory();
        seed_people(&db);
        let session = db.session();
        let mut stream = session.execute_streaming_owned(READ).unwrap();
        let mut rows = 0;
        if pulled_first {
            let chunk = stream.next_chunk().unwrap().expect("a first chunk");
            rows += chunk.len();
        }
        drop(session);
        while let Some(chunk) = stream
            .next_chunk()
            .unwrap_or_else(|error| panic!("pulled first {pulled_first}: {error}"))
        {
            rows += chunk.len();
        }
        assert_eq!(rows, 5, "pulled first {pulled_first}: every row");
    }
}

/// Which statements stream: a sort, a limit or a skip below a projection runs inside the stream's
/// source, and one nothing hides is refused, as in 0.6.4. Streamed since #890 reads the RETURN's
/// properties after the limit: `ORDER BY ... SKIP ... LIMIT`. So do a sort with a limit and an
/// aggregate without groups as the result, and a grouping below an expression.
#[test]
fn what_a_projection_covers_streams() {
    let db = GrafeoDB::new_in_memory();
    db.execute("UNWIND range(1, 20) AS i INSERT (:P {k: i, s: 't' || toString(i)})")
        .unwrap();
    let text = |from: usize, to: usize| -> Vec<Vec<Value>> {
        (from..=to)
            .map(|i| vec![Value::from(format!("t{i}"))])
            .collect()
    };
    let numbers =
        |of: &[i64]| -> Vec<Vec<Value>> { of.iter().map(|i| vec![Value::Int64(*i)]).collect() };
    for (query, want) in [
        ("RETURN p.s AS s SKIP 5", text(6, 20)),
        ("WITH p LIMIT 5 RETURN p.s AS s", text(1, 5)),
        ("WITH p SKIP 5 RETURN p.s AS s", text(6, 20)),
        ("WITH p SKIP 5 LIMIT 5 RETURN p.s AS s", text(6, 10)),
        ("WITH p LIMIT 5 RETURN p.s AS s SKIP 2", text(3, 5)),
        ("WITH p LIMIT 0 RETURN p.s AS s", vec![]),
        ("WITH p LIMIT 5 MATCH (p) RETURN p.s AS s", text(1, 5)),
        ("WITH p LIMIT 5 WHERE p.k > 0 RETURN p.s AS s", text(1, 5)),
        ("WITH p ORDER BY p.k RETURN p.s AS s", text(1, 20)),
        ("WITH p ORDER BY p.k LIMIT 5 RETURN p.s AS s", text(1, 5)),
        ("WITH p ORDER BY p.k SKIP 2 RETURN p.s AS s", text(3, 20)),
        (
            "WITH p ORDER BY p.k SKIP 2 LIMIT 5 RETURN p.s AS s",
            text(3, 7),
        ),
        (
            "WITH p ORDER BY p.k LIMIT 5 RETURN p.s AS s SKIP 2",
            text(3, 5),
        ),
        ("RETURN p.s AS s ORDER BY p.k LIMIT 5", text(1, 5)),
        ("RETURN p.s AS s ORDER BY p.k SKIP 2 LIMIT 5", text(3, 7)),
        ("RETURN p.k AS k ORDER BY k LIMIT 3", numbers(&[1, 2, 3])),
        (
            "WHERE p.k > 3 RETURN p.k AS k ORDER BY k DESC LIMIT 2",
            numbers(&[20, 19]),
        ),
        ("RETURN count(*) AS c", numbers(&[20])),
        ("WHERE p.k > 3 RETURN count(*) AS c", numbers(&[17])),
        ("RETURN sum(p.k) AS c", numbers(&[210])),
        ("RETURN min(p.k) AS c", numbers(&[1])),
        ("RETURN count(DISTINCT p.k % 7) AS c", numbers(&[7])),
        (
            "WHERE p.k < 4 RETURN collect(p.k) AS c",
            vec![vec![Value::List([1, 2, 3].map(Value::Int64).into())]],
        ),
        ("WITH count(*) AS c WHERE c > 1 RETURN c", numbers(&[20])),
        (
            "WITH p.k % 2 AS g, count(*) AS c RETURN g + c AS x",
            numbers(&[11, 10]),
        ),
        (
            "WHERE p.k < 4 WITH p.k AS k ORDER BY k DESC RETURN k + 1 AS x",
            numbers(&[4, 3, 2]),
        ),
    ] {
        let query = format!("MATCH (p:P) {query}");
        let streamed = db
            .execute_streaming(&query)
            .unwrap_or_else(|error| panic!("{query}: {error}"))
            .collect()
            .unwrap();
        assert_eq!(streamed.rows(), want, "{query}");
        assert_eq!(
            db.execute(&query).unwrap().rows(),
            want,
            "{query}, not streamed"
        );
    }
    for query in [
        "RETURN p.s AS s LIMIT 5",
        "RETURN p.s AS s LIMIT 0",
        "RETURN p.s AS s ORDER BY p.k",
        "RETURN p.s AS s, p.k AS k ORDER BY k",
        "RETURN p.s AS s ORDER BY p.k SKIP 2",
        "WITH DISTINCT p.s AS s RETURN s",
        "RETURN DISTINCT p.s AS s",
        "RETURN p.k AS k ORDER BY k SKIP 2 LIMIT 5",
        "RETURN p.k % 2 AS g, count(*) AS c",
        "RETURN p.k % 2 AS g, count(*) AS c ORDER BY g",
        "RETURN p.k AS k UNION MATCH (p:P) RETURN p.k AS k",
    ] {
        let Err(refused) = db.execute_streaming(&format!("MATCH (p:P) {query}")) else {
            panic!("{query}: streamed");
        };
        assert!(
            refused.to_string().contains("cannot be streamed"),
            "{query}: {refused}"
        );
    }
}
