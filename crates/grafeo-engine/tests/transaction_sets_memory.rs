//! The conflict sets of a long transaction (what it wrote, deleted, read and claimed, the
//! values of its key claims included) and the claim indexes they are looked up in are
//! counted in the memory report and under the memory limit (#450): a transaction that writes
//! past the limit fails at the claim with `GRAFEO-S001` and can still roll back, a delete
//! passes the limit, and the count goes when the sets do: at the rollback, and after a commit
//! once no transaction that began before it is open.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main transaction_sets_memory::
//! ```

#![cfg(feature = "gql")]

use grafeo_common::memory::{MemoryGrant, MemoryRegion};
use grafeo_common::types::Value;
use grafeo_common::utils::error::{LimitBound, LimitRefusal};
use grafeo_engine::{Config, GrafeoDB};

/// The nodes the long transaction writes.
const NODES: i64 = 100_000;
/// The nodes one statement of it writes.
const BATCH: i64 = 10_000;

/// A database holding `NODES` employees, `id` 0 up.
fn employees(config: Config) -> GrafeoDB {
    let db = GrafeoDB::with_config(config).expect("a database");
    for start in (0..NODES).step_by(usize::try_from(BATCH).unwrap()) {
        db.execute(&format!(
            "UNWIND range({start}, {}) AS i INSERT (:Employee {{id: i, company: 'Hooli'}})",
            start + BATCH - 1
        ))
        .expect("the employees");
    }
    db
}

/// The bytes the memory report gives the transactions' conflict sets.
fn sets(db: &GrafeoDB) -> usize {
    db.memory_usage().mvcc.transaction_sets_bytes
}

/// Sets `remote` on every employee in one transaction of `session`, a batch a statement; the
/// first refusal, if any.
fn write_all(
    session: &mut grafeo_engine::Session,
) -> Result<(), grafeo_common::utils::error::Error> {
    for start in (0..NODES).step_by(usize::try_from(BATCH).unwrap()) {
        session.execute(&format!(
            "MATCH (e:Employee) WHERE e.id >= {start} AND e.id < {} SET e.remote = true",
            start + BATCH
        ))?;
    }
    Ok(())
}

/// The sets of a transaction rise while it writes and go at its rollback.
#[test]
fn a_transactions_sets_are_counted_while_it_writes_and_go_at_its_rollback() {
    let db = employees(Config::in_memory());
    let start = sets(&db);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    write_all(&mut session).unwrap();
    let written = sets(&db);
    assert!(
        written > start + usize::try_from(NODES).unwrap(),
        "{written} bytes counted for {NODES} written nodes (from {start})"
    );
    session.rollback().unwrap();
    assert_eq!(sets(&db), start, "after the rollback");
}

/// A commit's sets stay while a transaction that began before it is open (its commit is
/// checked against them), and go once that one ends and the claims are trimmed.
#[test]
fn a_commits_sets_stay_while_an_older_transaction_is_open() {
    let db = employees(Config::in_memory());
    let start = sets(&db);
    let mut older = db.session();
    older.begin_transaction().unwrap();
    older
        .execute("MATCH (e:Employee {id: 0}) RETURN e.company")
        .unwrap();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    write_all(&mut session).unwrap();
    let written = sets(&db);
    assert!(
        written > start,
        "{written} counted while it writes (from {start})"
    );
    session.commit().unwrap();
    let kept = sets(&db);
    assert!(
        kept > start,
        "{kept} counted after the commit while an older transaction is open (from {start})"
    );
    older.rollback().unwrap();
    assert_eq!(sets(&db), start, "after the older transaction ended");
}

/// Past the memory limit, the claim of a write fails with `GRAFEO-S001`, and the transaction
/// rolls back: the limit is set below what the same transaction holds in a database without
/// one, by half of what its sets count, so without counting them it would fit.
#[test]
fn a_long_transaction_past_the_memory_limit_fails_at_its_claims_and_rolls_back() {
    let measured = employees(Config::in_memory());
    let mut session = measured.session();
    session.begin_transaction().unwrap();
    write_all(&mut session).unwrap();
    let usage = measured.memory_usage();
    let (allocated, counted) = (
        usage.buffer_manager.allocated_bytes,
        usage.mvcc.transaction_sets_bytes,
    );
    session.rollback().unwrap();
    drop(session);
    drop(measured);
    assert!(counted > 0, "the sets are counted");

    let db = employees(Config::in_memory().with_memory_limit(allocated - counted / 2));
    let start = sets(&db);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    let error = write_all(&mut session).expect_err("refused at the memory limit");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    session.rollback().unwrap();
    assert_eq!(sets(&db), start, "after the rollback");
    // Nothing of it was kept: the rows read as before.
    let remote = db
        .execute("MATCH (e:Employee) WHERE e.remote = true RETURN count(e)")
        .unwrap();
    assert_eq!(remote.rows()[0][0], Value::Int64(0));
}

/// The claim indexes' grant goes with the database: after a commit beside an older
/// transaction (which fills the open and the committed index), dropping the database frees
/// its buffer manager.
#[test]
fn the_claim_indexes_grant_goes_with_the_database() {
    let db = employees(Config::in_memory());
    let mut older = db.session();
    older.begin_transaction().unwrap();
    older
        .execute("MATCH (e:Employee {id: 0}) RETURN e.company")
        .unwrap();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    write_all(&mut session).unwrap();
    session.commit().unwrap();
    assert!(sets(&db) > 0, "the indexes are counted");
    older.rollback().unwrap();
    let buffers = std::sync::Arc::downgrade(&db.buffer_manager());
    drop((session, older));
    drop(db);
    assert!(
        buffers.upgrade().is_none(),
        "the buffer manager went with the database"
    );
}

/// The files one transaction inserts under the unique rule on `path`.
const FILES: usize = 2_000;

/// A database with a unique rule on `(:File).path`.
fn files(config: Config) -> GrafeoDB {
    let db = GrafeoDB::with_config(config).expect("a database");
    db.execute("CREATE CONSTRAINT FOR (n:File) ON (n.path) UNIQUE")
        .expect("the rule");
    db
}

/// Inserts `FILES` files in one transaction of `session`, each path `length` bytes of
/// padding and its number; the first refusal, if any.
fn insert_files(
    session: &mut grafeo_engine::Session,
    length: usize,
) -> Result<(), grafeo_common::utils::error::Error> {
    session.execute(&format!(
        "UNWIND range(0, {}) AS i INSERT (:File {{path: '{}' + toString(i)}})",
        FILES - 1,
        "x".repeat(length)
    ))?;
    Ok(())
}

/// The key claims a transaction makes under a unique rule count their values: the figure
/// grows with the length of the values.
#[test]
fn a_unique_rules_key_claims_count_their_values() {
    let figure = |length: usize| {
        let db = files(Config::in_memory());
        let mut session = db.session();
        session.begin_transaction().unwrap();
        insert_files(&mut session, length).unwrap();
        let counted = sets(&db);
        session.rollback().unwrap();
        counted
    };
    let short = figure(8);
    let long = figure(2_008);
    assert!(
        long >= short + FILES * 2_000,
        "{long} counted for {FILES} paths 2,000 bytes longer than those of {short}"
    );
}

/// Past the memory limit, the key claim of an insert under a unique rule fails with
/// `GRAFEO-S001` and the transaction rolls back: the limit is set below what the same
/// transaction holds in a database without one, by half of what its sets count.
#[test]
fn long_unique_values_past_the_memory_limit_fail_at_their_claims() {
    const LENGTH: usize = 4_000;
    let measured = files(Config::in_memory());
    let mut session = measured.session();
    session.begin_transaction().unwrap();
    insert_files(&mut session, LENGTH).unwrap();
    let usage = measured.memory_usage();
    let (allocated, counted) = (
        usage.buffer_manager.allocated_bytes,
        usage.mvcc.transaction_sets_bytes,
    );
    session.rollback().unwrap();
    drop(session);
    drop(measured);
    assert!(
        counted > FILES * LENGTH,
        "{counted}: the values are counted"
    );

    let db = files(Config::in_memory().with_memory_limit(allocated - counted / 2));
    let mut session = db.session();
    session.begin_transaction().unwrap();
    let error = insert_files(&mut session, LENGTH).expect_err("refused at the memory limit");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    session.rollback().unwrap();
    let kept = db.execute("MATCH (f:File) RETURN count(f)").unwrap();
    assert_eq!(kept.rows()[0][0], Value::Int64(0), "nothing of it was kept");
}

/// A database under a 16 MiB memory limit, filled with pairs of people (a KNOWS each, from
/// the first to the second) round after round until the limit refuses a round with
/// `GRAFEO-S001`; with how many rounds it holds.
fn filled() -> (GrafeoDB, i64) {
    let db = GrafeoDB::with_config(Config::in_memory().with_memory_limit(16 << 20)).unwrap();
    let mut round = 0;
    loop {
        let pairs = format!(
            "UNWIND range(1, 500) AS i \
             INSERT (:Person {{round: {round}, text: '{}'}})-[:KNOWS {{round: {round}}}]->\
             (:Person {{round: {round}}})",
            "x".repeat(400)
        );
        match db.execute(&pairs) {
            Ok(_) => round += 1,
            Err(error) => {
                assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
                return (db, round);
            }
        }
        assert!(round < 10_000, "the limit never bound");
    }
}

/// One count of `query`'s single value.
fn count(db: &GrafeoDB, query: &str) -> Value {
    db.execute(query).unwrap().rows()[0][0].clone()
}

/// At the memory limit a delete passes: of a quarter of the rounds' nodes with their edges
/// (`DETACH`), whose claims pass the limit, then of one more round's edges and of the nodes
/// that left alone. A write past the limit gets `GRAFEO-S001` and changes nothing (#450).
#[test]
fn a_full_database_deletes_and_refuses_writes() {
    let (db, rounds) = filled();
    let quarter = rounds / 4;
    assert!(quarter > 1, "{rounds} rounds");
    let error = db
        .execute("MATCH (p:Person) SET p.seen = true")
        .expect_err("a write past the limit");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    assert_eq!(
        count(
            &db,
            "MATCH (p:Person) WHERE p.seen IS NOT NULL RETURN count(p)"
        ),
        Value::Int64(0),
        "the refused write left nothing"
    );
    db.execute(&format!(
        "MATCH (p:Person) WHERE p.round < {} DETACH DELETE p",
        quarter - 1
    ))
    .expect("nodes deleted with their edges");
    let last = quarter - 1;
    db.execute(&format!(
        "MATCH ()-[k:KNOWS]->() WHERE k.round = {last} DELETE k"
    ))
    .expect("edges deleted");
    db.execute(&format!("MATCH (p:Person) WHERE p.round = {last} DELETE p"))
        .expect("nodes deleted");
    assert_eq!(
        count(&db, "MATCH (p:Person) RETURN count(p)"),
        Value::Int64((rounds - quarter) * 1_000)
    );
    assert_eq!(
        count(&db, "MATCH ()-[k:KNOWS]->() RETURN count(k)"),
        Value::Int64((rounds - quarter) * 500)
    );
}

/// In one transaction at the memory limit, a delete passes and a later write gets
/// `GRAFEO-S001`; the transaction goes on, and its commit keeps the delete (#450).
#[test]
fn a_transaction_at_a_full_limit_deletes_then_is_refused_a_write() {
    let (db, rounds) = filled();
    let quarter = rounds / 4;
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .execute(&format!(
            "MATCH (p:Person) WHERE p.round < {quarter} DETACH DELETE p"
        ))
        .expect("the delete passes");
    let error = session
        .execute("MATCH (p:Person) SET p.seen = true")
        .expect_err("the write is refused");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    assert!(session.in_transaction(), "the transaction goes on");
    session.commit().unwrap();
    assert_eq!(
        count(&db, "MATCH (p:Person) RETURN count(p)"),
        Value::Int64((rounds - quarter) * 1_000)
    );
    assert_eq!(
        count(
            &db,
            "MATCH (p:Person) WHERE p.seen IS NOT NULL RETURN count(p)"
        ),
        Value::Int64(0)
    );
}

/// A database under a 16 MiB memory limit holding four rounds of 500 pairs of people (a KNOWS
/// each, numbered `i` in its round), with the rest of the limit taken by the returned grant:
/// the next byte any write asks for is past the limit, and no write was refused before.
fn full_to_the_last_byte() -> (GrafeoDB, MemoryGrant) {
    full_but(0)
}

/// The database of [`full_to_the_last_byte`] with `room` bytes of its limit left free.
fn full_but(room: usize) -> (GrafeoDB, MemoryGrant) {
    let db = GrafeoDB::with_config(Config::in_memory().with_memory_limit(16 << 20)).unwrap();
    for round in 0..4 {
        db.execute(&format!(
            "UNWIND range(1, 500) AS i \
             INSERT (:Person {{round: {round}}})-[:KNOWS {{round: {round}, i: i}}]->\
             (:Person {{round: {round}}})"
        ))
        .unwrap();
    }
    let manager = db.buffer_manager();
    let rest = manager.hard_limit().saturating_sub(manager.allocated());
    let full = manager.reserve_forced(rest.saturating_sub(room), MemoryRegion::ExecutionBuffers);
    (db, full)
}

/// `delete` passes a limit full to the last byte, and leaves `people` and `knows`; once a
/// collect takes the deleted rows, nothing of it is left past the limit (#450).
fn deletes_at_the_last_byte(delete: &str, people: i64, knows: i64) -> (GrafeoDB, usize) {
    let (db, full) = full_to_the_last_byte();
    let limit = db.buffer_manager().allocated();
    db.execute(delete)
        .unwrap_or_else(|error| panic!("{delete}: {error}"));
    assert_eq!(
        count(&db, "MATCH (p:Person) RETURN count(p)"),
        Value::Int64(people)
    );
    assert_eq!(
        count(&db, "MATCH ()-[k:KNOWS]->() RETURN count(k)"),
        Value::Int64(knows)
    );
    db.gc();
    let after = db.buffer_manager().allocated();
    assert!(after <= limit, "{after} bytes past the {limit} full");
    drop(full);
    (db, limit - after)
}

/// One edge's delete passes a limit full to the last byte (#450).
#[test]
fn an_edge_delete_passes_a_limit_full_to_the_last_byte() {
    deletes_at_the_last_byte(
        "MATCH ()-[k:KNOWS {round: 0, i: 1}]->() DELETE k",
        4_000,
        1_999,
    );
}

/// A bulk edge delete passes a limit full to the last byte, and frees memory once the deleted
/// edges are collected (#450).
#[test]
fn a_bulk_edge_delete_passes_a_limit_full_to_the_last_byte() {
    let (_, freed) = deletes_at_the_last_byte(
        "MATCH ()-[k:KNOWS]->() WHERE k.round = 1 DELETE k",
        4_000,
        1_500,
    );
    assert!(freed > 0, "the collected edges free memory");
}

/// A detach delete passes a limit full to the last byte, and frees memory once the deleted
/// nodes and edges are collected (#450).
#[test]
fn a_detach_delete_passes_a_limit_full_to_the_last_byte() {
    let (_, freed) = deletes_at_the_last_byte(
        "MATCH (p:Person) WHERE p.round = 2 DETACH DELETE p",
        3_000,
        1_500,
    );
    assert!(freed > 0, "the collected rows free memory");
}

/// A delete of edges with their nodes, which reads all its rows before it deletes, passes a
/// limit full to the last byte, and frees memory once the deleted rows are collected (#450).
#[test]
fn a_delete_of_edges_and_their_nodes_passes_a_limit_full_to_the_last_byte() {
    let (_, freed) = deletes_at_the_last_byte(
        "MATCH (a:Person)-[k:KNOWS]->(b:Person) WHERE k.round = 3 DELETE k, a, b",
        3_000,
        1_500,
    );
    assert!(freed > 0, "the collected rows free memory");
}

/// At a limit full to the last byte, a SET, a SET through an expand, a delete with a SET and an
/// INSERT past what the last grant left over get `GRAFEO-S001` and change nothing: only a
/// statement that only deletes passes (#450).
#[test]
fn writes_at_a_limit_full_to_the_last_byte_are_refused() {
    let (db, _full) = full_to_the_last_byte();
    // Long enough that the room a delete's rows took cannot hold it.
    let note = "n".repeat(4_000);
    for write in [
        "MATCH (p:Person) SET p.seen = true".to_string(),
        format!("MATCH (a:Person)-[k:KNOWS]->() WHERE k.round = 0 SET a.note = '{note}'"),
        format!("MATCH (a:Person)-[k:KNOWS]->() WHERE k.round = 0 DELETE k SET a.note = '{note}'"),
        format!("UNWIND range(1, 1000) AS i INSERT (:Person {{round: 9, note: '{note}'}})"),
    ] {
        let error = db.execute(&write).expect_err(&write);
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-S001",
            "{write}: {error}"
        );
    }
    assert_eq!(
        count(
            &db,
            "MATCH (p:Person) WHERE p.seen IS NOT NULL OR p.note IS NOT NULL OR p.round = 9 \
             RETURN count(p)"
        ),
        Value::Int64(0)
    );
    assert_eq!(
        count(&db, "MATCH ()-[k:KNOWS]->() RETURN count(k)"),
        Value::Int64(2_000),
        "the delete went with its statement"
    );
}

/// In a transaction at a limit full to the last byte, a delete that returns values of the rows
/// it deletes reads them like any read and gets `GRAFEO-S001`: none of its deletes stay, and
/// the transaction can still commit or roll back (#450).
#[test]
fn a_delete_returning_values_of_its_rows_at_a_full_limit_is_refused_whole() {
    for commit in [true, false] {
        let (db, _full) = full_to_the_last_byte();
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let delete = "MATCH (p:Person) WHERE p.round = 2 DETACH DELETE p RETURN p.round";
        let error = session.execute(delete).expect_err(delete);
        assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
        assert!(session.in_transaction(), "the transaction goes on");
        let left = session
            .execute("MATCH (p:Person) WHERE p.round = 2 RETURN count(p)")
            .unwrap();
        assert_eq!(
            left.rows()[0][0],
            Value::Int64(1_000),
            "none of its deletes stay"
        );
        if commit {
            session.commit().unwrap();
        } else {
            session.rollback().unwrap();
        }
        assert_eq!(
            count(&db, "MATCH (p:Person) RETURN count(p)"),
            Value::Int64(4_000)
        );
        assert_eq!(
            count(&db, "MATCH ()-[k:KNOWS]->() RETURN count(k)"),
            Value::Int64(2_000)
        );
    }
}

/// In a transaction at a limit full to the last byte, the same delete with no RETURN, or
/// returning only a count, passes and its commit keeps it (#450).
#[test]
fn a_delete_returning_nothing_or_a_count_at_a_full_limit_passes() {
    for delete in [
        "MATCH (p:Person) WHERE p.round = 2 DETACH DELETE p",
        "MATCH (p:Person) WHERE p.round = 2 DETACH DELETE p RETURN count(*)",
    ] {
        let (db, _full) = full_to_the_last_byte();
        let mut session = db.session();
        session.begin_transaction().unwrap();
        session
            .execute(delete)
            .unwrap_or_else(|error| panic!("{delete}: {error}"));
        session.commit().unwrap();
        assert_eq!(
            count(&db, "MATCH (p:Person) RETURN count(p)"),
            Value::Int64(3_000),
            "{delete}"
        );
        assert_eq!(
            count(&db, "MATCH ()-[k:KNOWS]->() RETURN count(k)"),
            Value::Int64(1_500),
            "{delete}"
        );
    }
}

/// At a limit full to the last byte, deletes chained by `WITH`, returning nothing or a count,
/// pass: the rows between the clauses are a delete's (#450).
#[test]
fn chained_deletes_at_a_full_limit_pass() {
    for delete in [
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r WITH b DELETE b",
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r WITH b DELETE b \
         RETURN count(*)",
    ] {
        let (db, _full) = full_to_the_last_byte();
        db.execute(delete)
            .unwrap_or_else(|error| panic!("{delete}: {error}"));
        assert_eq!(
            count(&db, "MATCH (p:Person) RETURN count(p)"),
            Value::Int64(3_500),
            "{delete}"
        );
        assert_eq!(
            count(&db, "MATCH ()-[k:KNOWS]->() RETURN count(k)"),
            Value::Int64(1_500),
            "{delete}"
        );
    }
}

/// In a transaction with `room` bytes of the limit free, `statement` gets `GRAFEO-S001` and
/// none of its deletes, sets or creates stay; the transaction then rolls back. Returns the
/// refusal.
fn refused_whole(room: usize, statement: &str) -> grafeo_common::utils::error::Error {
    let (db, _full) = full_but(room);
    let mut session = db.session();
    session.begin_transaction().unwrap();
    let error = session.execute(statement).expect_err(statement);
    assert_eq!(
        error.error_code().as_str(),
        "GRAFEO-S001",
        "{statement}: {error}"
    );
    for (query, before) in [
        ("MATCH (p:Person) RETURN count(p)", 4_000),
        ("MATCH ()-[k:KNOWS]->() RETURN count(k)", 2_000),
        (
            "MATCH (p:Person) WHERE p.x IS NOT NULL OR p.note IS NOT NULL RETURN count(p)",
            0,
        ),
        ("MATCH (t:Tmp) RETURN count(t)", 0),
    ] {
        let left = session.execute(query).unwrap();
        assert_eq!(left.rows()[0][0], Value::Int64(before), "{statement}");
    }
    session.rollback().unwrap();
    error
}

/// At a limit full to the last byte, a `MATCH` after a delete reads the graph after a write,
/// as a RETURN of values does: deletes chained through one, into a delete of edges and nodes
/// and into a `DETACH DELETE`, get `GRAFEO-S001` and none of their deletes stay (#450).
#[test]
fn deletes_chained_through_a_match_at_a_full_limit_are_refused_whole() {
    for delete in [
        "MATCH (x:Person)-[q:KNOWS]->() WHERE q.round = 0 AND q.i = 1 DELETE q WITH x \
         MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r, a, b",
        "MATCH (x:Person)-[q:KNOWS]->() WHERE q.round = 0 AND q.i = 1 DELETE q WITH x \
         MATCH (p:Person) WHERE p.round = 1 DETACH DELETE p",
    ] {
        refused_whole(0, delete);
    }
}

/// With 4 MiB of the limit free, room for its other writes' claims, a statement that writes
/// besides its deletes, before them or in a subquery, reads the delete's 16 to 32 MB of rows
/// under the limit: it gets `GRAFEO-S001` before they pass it and none of its writes stay
/// (#450).
#[test]
fn a_delete_in_a_statement_that_also_writes_stays_refusable() {
    let pad = "x".repeat(16_000);
    for statement in [
        format!(
            "MATCH (b:Person) WHERE b.round = 0 SET b.x = 1 WITH b, '{pad}' AS pad \
             DETACH DELETE b"
        ),
        format!(
            "UNWIND range(1, 2000) AS i CREATE (n:Tmp {{i: i}}) WITH n, '{pad}' AS pad DELETE n"
        ),
        format!(
            "MATCH (b:Person) WHERE b.round = 0 CALL {{ WITH b CREATE (:Tmp) }} \
             WITH b, '{pad}' AS pad DETACH DELETE b"
        ),
    ] {
        let error = refused_whole(4 << 20, &statement);
        let Some(&LimitRefusal::Memory { used, limit, .. }) = error.limit_refusal() else {
            panic!("a memory refusal: {error}");
        };
        assert!(used <= limit, "{used} bytes in use, past the {limit} limit");
    }
}

/// With 1 MiB of the limit free, a delete before a SET still reads its rows under the limit:
/// the statement gets `GRAFEO-S001` for the delete's 2 MB of rows, before the SET, and none of
/// its deletes stay (#450).
#[test]
fn a_delete_before_a_set_reads_its_rows_under_the_limit() {
    let pad = "x".repeat(4_000);
    let error = refused_whole(
        1 << 20,
        &format!(
            "MATCH (a:Person)-[k:KNOWS]->() WHERE k.round = 0 WITH a, k, '{pad}' AS pad \
             DELETE k SET a.note = 'n'"
        ),
    );
    let Some(&LimitRefusal::Memory { requested, .. }) = error.limit_refusal() else {
        panic!("a memory refusal: {error}");
    };
    assert!(
        requested >= 500 * 4_000,
        "refused for the delete's rows: {error}"
    );
}

/// At a limit full to the last byte, a sort, `DISTINCT` or aggregate written in a delete, or a
/// read of the graph after its first delete (a RETURN of the deleted rows' values, or a WITH,
/// WHERE or UNWIND that reads values), is a read: the statement gets `GRAFEO-S001` and none of
/// its deletes stay in the transaction (#450).
#[test]
fn reads_in_a_delete_at_a_full_limit_are_refused_whole() {
    for delete in [
        "MATCH ()-[k:KNOWS {round: 0, i: 1}]->() DELETE k RETURN k",
        "MATCH (p:Person) WHERE p.round = 1 WITH DISTINCT p DETACH DELETE p",
        "MATCH (p:Person) WHERE p.round = 1 WITH p ORDER BY p.round DETACH DELETE p",
        "MATCH (p:Person) WHERE p.round = 1 WITH p.round AS r, collect(p) AS ps \
         UNWIND ps AS q DETACH DELETE q",
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r \
         WITH b WHERE b.round = 1 DELETE b",
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r \
         WITH b, b.round AS x DELETE b",
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r \
         WITH b UNWIND [b.round] AS x DELETE b",
    ] {
        refused_whole(0, delete);
    }
}

/// At a limit full to the last byte, a SET chained after a delete by `WITH` keeps its refusable
/// step: the statement gets `GRAFEO-S001` and none of its deletes stay (#450).
#[test]
fn a_set_chained_after_a_delete_at_a_full_limit_is_refused_whole() {
    refused_whole(
        0,
        "MATCH (a:Person)-[r:KNOWS]->(b:Person) WHERE r.round = 1 DELETE r WITH b SET b.x = 1",
    );
}

/// Only a delete's rows pass the limit: a SET that reads 8 MB of rows through an expand, with
/// 1 MiB of the limit free, is refused for those rows before they pass the limit, and changes
/// nothing; the same SET of one row read in one pass fits (#450).
#[test]
fn a_sets_rows_read_through_an_expand_stay_refusable() {
    let (db, _full) = full_but(1 << 20);
    let pad = "x".repeat(4_000);
    let write =
        format!("MATCH (a:Person)-[k:KNOWS]->() WITH a, '{pad}' AS pad SET a.seen = size(pad) > 0");
    let error = db.execute(&write).expect_err("rows past the limit");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    let Some(&LimitRefusal::Memory {
        bound: LimitBound::MemoryLimit,
        requested,
        used,
        limit,
        ..
    }) = error.limit_refusal()
    else {
        panic!("the memory limit's refusal: {error}");
    };
    assert!(used <= limit, "{used} bytes in use, past the {limit} limit");
    assert!(requested >= 2_000 * 4_000, "refused for its rows: {error}");
    assert_eq!(
        count(
            &db,
            "MATCH (p:Person) WHERE p.seen IS NOT NULL RETURN count(p)"
        ),
        Value::Int64(0)
    );
    db.execute("MATCH (p:Person) WHERE p.round = 0 WITH p LIMIT 1 SET p.seen = true")
        .expect("the same SET of one row read in one pass fits");
}

/// The rows a delete reads before it deletes still count against the query memory limit,
/// when one is set: a delete that reads 8 MB of rows through an expand under a 1 MiB query
/// limit gets `GRAFEO-S001` naming that limit, for those rows, and deletes nothing (#450).
#[test]
fn a_delete_past_the_query_memory_limit_is_refused() {
    let db = GrafeoDB::with_config(Config::in_memory().with_query_memory_limit(1 << 20)).unwrap();
    db.execute(
        "UNWIND range(1, 2000) AS i \
         INSERT (:Person {round: 0})-[:KNOWS {round: 0, i: i}]->(:Person {round: 0})",
    )
    .unwrap();
    let pad = "x".repeat(4_000);
    let delete = format!("MATCH (a:Person)-[k:KNOWS]->() WITH k, '{pad}' AS pad DELETE k");
    let error = db
        .execute(&delete)
        .expect_err("rows past the query memory limit");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    let Some(&LimitRefusal::Memory {
        bound: LimitBound::QueryMemoryLimit,
        requested,
        ..
    }) = error.limit_refusal()
    else {
        panic!("the query memory limit's refusal: {error}");
    };
    assert!(requested >= 2_000 * 4_000, "refused for its rows: {error}");
    // A count by query would itself pass this limit.
    assert_eq!(db.edge_count().unwrap(), 2_000);
}
