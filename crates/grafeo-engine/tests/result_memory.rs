//! The memory of a query's result (#674): a result counts against the memory
//! limit while the query produces it and stops counting when the query
//! returns; results a program holds sit outside the limit.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main result_memory::
//! ```

#![cfg(feature = "gql")]

use grafeo_common::utils::error::{LimitBound, LimitRefusal};
use grafeo_engine::{Config, GrafeoDB};

const MIB: usize = 1024 * 1024;

/// A database with a memory limit of 8 MiB.
fn limited() -> GrafeoDB {
    GrafeoDB::with_config(Config::in_memory().with_memory_limit(8 * MIB)).unwrap()
}

/// What the database's statements hold in execution buffers.
fn execution(db: &GrafeoDB) -> usize {
    db.memory_usage().buffer_manager.execution_buffers_bytes
}

/// `result` is the S001 refusal of `bound`, naming its setting, and the
/// refusal holds no execution buffers after.
fn assert_refused<T: std::fmt::Debug>(
    db: &GrafeoDB,
    before: usize,
    bound: LimitBound,
    result: Result<T, grafeo_common::utils::error::Error>,
) {
    let error = result.expect_err("refused while the result is produced");
    let text = error.to_string();
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{text}");
    match error.limit_refusal() {
        Some(LimitRefusal::Memory { bound: refused, .. }) => assert_eq!(*refused, bound, "{text}"),
        other => panic!("a memory bound's refusal, got {other:?}: {text}"),
    }
    assert!(text.contains(bound.setting()), "names the setting: {text}");
    assert_eq!(execution(db), before, "the refusal holds nothing after");
}

/// Held results sit outside the limit: once a query returns, its rows count
/// nothing, and a program may hold results well past the limit (sixteen of
/// 25,000 rows, each about 104 bytes a row, so about five times the limit)
/// while the next query answers.
#[test]
fn a_returned_result_counts_nothing_while_the_program_holds_it() {
    let db = limited();
    let before = execution(&db);
    let mut held = Vec::new();
    for _ in 0..16 {
        let result = db
            .execute("UNWIND range(1, 25000) AS i RETURN i, i * 2 AS j")
            .unwrap();
        assert_eq!(result.rows().len(), 25_000);
        assert_eq!(execution(&db), before, "a returned result counts nothing");
        held.push(result);
    }
    let next = db
        .execute("UNWIND range(1, 1000) AS i RETURN count(*) AS n")
        .unwrap();
    assert_eq!(next.rows().len(), 1);
    assert_eq!(execution(&db), before);
    assert_eq!(held.iter().map(|r| r.rows().len()).sum::<usize>(), 400_000);
}

/// A result counts while the query produces it: with no query memory limit
/// set, a result past the memory limit (400,000 rows of two integers) is
/// refused with `GRAFEO-S001` naming the memory limit, and the refusal holds
/// nothing after. A plain projection runs as
/// a pull plan, one under a `LIMIT` as a pipeline: both count.
#[test]
fn a_result_past_the_limit_is_refused_while_it_is_produced() {
    let db = limited();
    let before = execution(&db);
    for query in [
        "UNWIND range(1, 400000) AS i RETURN i, i * 2 AS j",
        "UNWIND range(1, 400000) AS i RETURN i, i * 2 AS j LIMIT 1000000",
    ] {
        assert_refused(&db, before, LimitBound::MemoryLimit, db.execute(query));
    }
    let rows = db
        .execute("UNWIND range(1, 400000) AS i RETURN i, i * 2 AS j LIMIT 10")
        .unwrap();
    assert_eq!(
        rows.rows().len(),
        10,
        "a small result under the limit answers"
    );
}

/// The query memory limit bounds a result too: past it the statement fails
/// naming the query memory limit and a writing statement changes nothing; a
/// higher limit gives the whole result.
#[test]
fn a_result_past_the_query_limit_is_refused_and_writes_nothing() {
    let query = "UNWIND range(1, 30000) AS i CREATE (:Row {i: i}) RETURN i, i * 2 AS j";
    let db = GrafeoDB::with_config(Config::in_memory().with_query_memory_limit(MIB)).unwrap();
    let before = execution(&db);
    assert_refused(&db, before, LimitBound::QueryMemoryLimit, db.execute(query));
    assert_eq!(
        db.node_count().unwrap(),
        0,
        "the refused statement wrote nothing"
    );

    let higher =
        GrafeoDB::with_config(Config::in_memory().with_query_memory_limit(64 * MIB)).unwrap();
    assert_eq!(higher.execute(query).unwrap().rows().len(), 30_000);
    assert_eq!(higher.node_count().unwrap(), 30_000);
}

/// A full result past an explicit query memory limit is refused, a spill path set or not (the
/// rows themselves are in memory, whatever the sort spills), and answers once the limit is
/// raised.
#[test]
fn a_full_sorted_result_past_an_explicit_query_limit_answers_once_raised() {
    let query = "UNWIND range(1, 200000) AS i RETURN i ORDER BY i DESC";
    let spill = tempfile::tempdir().unwrap();
    let spilling = GrafeoDB::with_config(
        Config::in_memory()
            .with_query_memory_limit(MIB)
            .with_spill_path(spill.path()),
    )
    .unwrap();
    let before = execution(&spilling);
    assert_refused(
        &spilling,
        before,
        LimitBound::QueryMemoryLimit,
        spilling.execute(query),
    );

    let raised =
        GrafeoDB::with_config(Config::in_memory().with_query_memory_limit(64 * MIB)).unwrap();
    let rows = raised.execute(query).unwrap();
    assert_eq!(rows.rows().len(), 200_000);
    assert_eq!(
        rows.rows()[0][0],
        grafeo_common::types::Value::Int64(200_000)
    );
}

/// A streamed result holds no rows, so it is not bounded by the limit a returned result is:
/// the result `execute` refuses streams whole, a chunk at a time.
#[test]
fn a_streamed_result_past_the_limit_answers() {
    let query = "UNWIND range(1, 400000) AS i RETURN i, i * 2 AS j";
    let db = limited();
    assert_refused(
        &db,
        execution(&db),
        LimitBound::MemoryLimit,
        db.execute(query),
    );
    let mut stream = db.execute_streaming(query).unwrap();
    let mut rows = 0;
    while let Some(chunk) = stream.next_chunk().unwrap() {
        rows += chunk.row_count();
    }
    assert_eq!(rows, 400_000);
}
