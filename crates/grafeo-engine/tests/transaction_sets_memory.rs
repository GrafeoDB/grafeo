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

use grafeo_common::types::Value;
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
