//! #713, patch 2: what a lazily loaded store holds is granted and counted, and the memory limit
//! holds for loads and writes.
//!
//! - **A loaded chunk is granted through its `Bytes` owner:** a reader's clone keeps the grant
//!   after the store drops the part, and the grant goes when the clone does.
//! - **The account equals the walk** (`counted_breakdown()` against `memory_breakdown()`, every
//!   line, the classes included) after each statement on a store whose clean parts were dropped
//!   before it, and the grants cover what is counted.
//! - **The store by class:** `memory_usage().store` gives the clean resident bytes and the pinned
//!   bytes (parts changed since their chunks, or holding chains). Parts on file count nothing.
//! - **A load at the limit:** a read whose load cannot get a grant after eviction takes it all the
//!   same, so it answers; a write whose load cannot get one fails with `GRAFEO-S001` naming the
//!   memory limit and changes nothing (in a transaction, the transaction goes on); a rollback's
//!   load is never refused.
//! - **A write past the limit** after the parts were dropped fails with `GRAFEO-S001` and changes
//!   nothing.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main lazy_parts_memory::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "grafeo-file",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams and the account walk are on the raw store, which no session shows"
)]

use std::path::{Path, PathBuf};

use grafeo_common::memory::{MemoryGrant, MemoryRegion};
use grafeo_common::types::Value;
use grafeo_engine::config::HistoryRetention;
use grafeo_engine::{Config, GrafeoDB};

/// Cities: two store row groups (65,536 rows each).
const CITIES: i64 = 66_000;

/// The most bytes outside every class a drop of the fixture adds or keeps (973 measured, after the
/// checkpoint): the file chunks of the columns it leaves only on file, and the room of a column map
/// that keeps some of its columns.
const COLUMN_LISTS: usize = 1_024;

/// A closed database file in `dir`: two row groups of cities with an integer, a float and a
/// string column, people with edges, a property index, and a named graph.
fn fixture(dir: &Path) -> PathBuf {
    let path = dir.join("cities.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    for statement in [
        "CREATE INDEX city_name FOR (c:City) ON (c.name)",
        &format!(
            "UNWIND range(1, {CITIES}) AS i INSERT (:City {{id: i, name: 'city ' || CAST(i AS STRING), \
             pop: CAST(i AS FLOAT) / 4.0}})"
        ),
        "INSERT (:Person {name: 'Alix'})-[:KNOWS {since: 2019}]->(:Person {name: 'Gus'})",
        "MATCH (p:Person {name: 'Alix'}), (c:City {id: 65990}) INSERT (p)-[:LIVES_IN]->(c)",
        "CREATE GRAPH branch",
        "USE branch INSERT (:City {id: 1, name: 'branch city'})",
    ] {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
    db.close().unwrap();
    path
}

fn open(path: &Path, limit: Option<usize>) -> GrafeoDB {
    let config = Config::persistent(path);
    let config = match limit {
        Some(limit) => config.with_memory_limit(limit),
        None => config,
    };
    GrafeoDB::with_config(config).unwrap()
}

fn rows(db: &GrafeoDB, query: &str) -> String {
    format!(
        "{:?}",
        db.execute(query)
            .unwrap_or_else(|error| panic!("{query}: {error}"))
            .rows()
    )
}

/// The account against the walk, every line and class, and the grants covering the walk.
fn assert_counted_is_walked(db: &GrafeoDB, what: &str) {
    let store = db.store().unwrap();
    assert_eq!(
        format!("{:?}", store.counted_breakdown()),
        format!("{:?}", store.memory_breakdown()),
        "{what}: the account equals the walk"
    );
    let (parts, indexes, versions, strings) = store.memory_breakdown();
    let walked =
        parts.total_bytes + indexes.total_bytes + versions.total_bytes + strings.total_bytes;
    let usage = db.memory_usage();
    let granted =
        usage.buffer_manager.graph_storage_bytes + usage.buffer_manager.index_buffers_bytes;
    assert!(
        granted >= walked,
        "{what}: {granted} bytes granted for {walked} bytes held"
    );
}

/// Drops the clean parts: what that frees is what the report called clean, and nothing pinned goes.
/// A part in no class, or in the wrong one, makes the two differ. A column that goes is clean with
/// its entry and chunk list; what is outside every class only grows, by `lists` bytes at most: the
/// file chunks of the columns the drop leaves only on file, and the room a column map keeps.
fn drop_what_is_clean(db: &GrafeoDB, lists: usize, what: &str) {
    let store = db.store().unwrap();
    let before = store.memory();
    store.drop_clean_parts();
    let after = store.memory();
    let freed = before.total_bytes() - after.total_bytes();
    assert!(
        freed <= before.clean_bytes && before.clean_bytes - freed <= lists,
        "{what}: {freed} bytes freed, {} clean: {before:?}, {after:?}",
        before.clean_bytes
    );
    assert_eq!(
        (after.clean_bytes, after.pinned_bytes),
        (0, before.pinned_bytes),
        "{what}: the classes after the drop"
    );
}

/// A reader's clone of a loaded chunk keeps its grant after the store drops the part: the grants
/// hold at least the clone's bytes more than with no clone, and give them back when it goes.
#[test]
fn a_readers_clone_keeps_its_grant_after_the_part_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&fixture(dir.path()), None);
    let store = db.store().unwrap();
    let granted = |db: &GrafeoDB| db.memory_usage().buffer_manager.graph_storage_bytes;

    store.drop_clean_parts();
    let none = granted(&db);
    let chunk = store
        .held_chunk("nodes", 0, "name")
        .expect("the name chunk of the first group");
    assert!(!chunk.is_empty());
    store.drop_clean_parts();
    let held = granted(&db);
    assert!(
        held >= none + chunk.len(),
        "the clone of {} bytes keeps its grant: {none} without it, {held} with it",
        chunk.len()
    );
    assert_counted_is_walked(&db, "a clone held, the part dropped");
    drop(chunk);
    assert!(
        granted(&db) < held,
        "the grant goes with the clone: {} after, {held} before",
        granted(&db)
    );
    assert_counted_is_walked(&db, "the clone dropped");
}

/// The statements of the account check: reads that load every kind of part (versions, labels,
/// columns, adjacency, edge ends, an index), and writes that change loaded and unloaded parts.
const STATEMENTS: &[&str] = &[
    "MATCH (c:City) RETURN count(c) AS n",
    "MATCH (c:City) WHERE c.id = 65990 RETURN c.name AS name, c.pop AS pop",
    "MATCH (c:City {name: 'city 12345'}) RETURN c.id AS id",
    "MATCH (c:City) WHERE c.pop > 16000.25 RETURN count(c) AS n",
    "MATCH (p:Person)-[k:KNOWS]->(q) RETURN p.name AS p, q.name AS q, k.since AS since",
    "MATCH (c:City)<-[:LIVES_IN]-(p) RETURN c.id AS c, p.name AS p",
    "MATCH (c:City {id: 5}) SET c.pop = 1.5",
    "MATCH (c:City {id: 65901}) SET c.name = 'renamed'",
    "MATCH (c:City {id: 8}) SET c:Capital",
    "MATCH (p:Person {name: 'Gus'}) DETACH DELETE p",
    "INSERT (:City {id: 66001, name: 'city 66001'})",
    "USE branch MATCH (c:City) SET c.pop = 2.0",
];

/// Every statement on a store whose clean parts were dropped before it: the account equals the
/// walk after it, the grants cover it, and a drop frees what the report calls clean. Then a
/// checkpoint and the same.
#[test]
fn the_account_equals_the_walk_with_parts_on_file() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&fixture(dir.path()), None);
    drop_what_is_clean(&db, COLUMN_LISTS, "opened");
    for statement in STATEMENTS {
        assert_counted_is_walked(&db, &format!("dropped, before {statement}"));
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
        assert_counted_is_walked(&db, statement);
        drop_what_is_clean(&db, COLUMN_LISTS, statement);
    }
    db.wal_checkpoint().unwrap();
    assert_counted_is_walked(&db, "after a checkpoint");
    drop_what_is_clean(&db, COLUMN_LISTS, "after a checkpoint");
    assert_counted_is_walked(&db, "after a checkpoint and a drop");
    assert!(
        db.store().unwrap().residency_counts().loads_granted > 0,
        "the loads took grants"
    );
}

/// The sets of rows that wait for a reclamation are in their group's class, nodes and edges: dead
/// rows pin their group; parked ones (their values only in compressed columns) are pinned until a
/// later checkpoint published, then go with the group, unless a changed column stays. The rows
/// deleted are the last of many, so that their sets hold more than the chunk lists `LISTS` allows.
#[cfg(feature = "testing-reclaim")]
#[test]
fn waiting_rows_are_in_the_class_of_their_group() {
    const LISTS: usize = 1_400;

    let dir = tempfile::tempdir().unwrap();
    let deletes = [
        ("nodes", "MATCH (d:Dev) WHERE d.age > 19970 DETACH DELETE d"),
        (
            "edges",
            "MATCH ()-[k:KNOWS]->() WHERE k.since > 21970 DELETE k",
        ),
    ];
    let changes = [
        "MATCH (d:Dev {age: 40}) SET d.age = 41",
        "MATCH ()-[k:KNOWS {since: 2040}]->() SET k.since = 2041",
    ];
    for ((table, delete), change) in deletes.into_iter().zip(changes) {
        for changed in [false, true] {
            let what = |step: &str| format!("{table}, a column changed {changed}: {step}");
            let path = dir.path().join(format!("{table}-{changed}.grafeo"));
            let config = || Config::persistent(&path).with_reclaim_limit(64 << 20);
            let db = GrafeoDB::with_config(config()).unwrap();
            db.execute(
                "UNWIND range(1, 20000) AS i \
                 INSERT (:Dev {age: i})-[:KNOWS {since: 2000 + i}]->(:Project {id: i})",
            )
            .unwrap();
            db.close().unwrap();
            drop(db);
            let mut db = GrafeoDB::with_config(config()).unwrap();
            // Every column compressed: a reclaimed row's values stay in them, parked.
            db.compact().unwrap();
            let store = db.store().unwrap();
            let mut reader = db.session();
            reader.begin_transaction().unwrap();
            reader.execute("MATCH (d:Dev) RETURN count(d)").unwrap();
            db.execute(delete).unwrap();
            // The checkpoint takes the delete's marks; the reader holds the rows from its collect.
            db.wal_checkpoint().unwrap();
            reader.commit().unwrap();
            store.collect(store.current_epoch());
            assert!(store.reclaimable().rows > 0, "{}", what("rows are dead"));
            drop_what_is_clean(&db, 0, &what("dead rows"));

            db.gc();
            assert!(store.parked_rows() > 0, "{}", what("rows are parked"));
            drop_what_is_clean(&db, 0, &what("parked rows, no checkpoint since"));

            db.wal_checkpoint().unwrap();
            if changed {
                db.execute(change).unwrap();
                // Without a version of the change, only its column keeps from going.
                store.collect(store.current_epoch());
            }
            drop_what_is_clean(&db, LISTS, &what("parked rows, a checkpoint since"));
            assert_eq!(store.parked_rows() > 0, changed, "{}", what("still parked"));
            // A changed column stays, its entry with it; else every column went, entries too.
            let after = store.memory();
            let columns = if table == "nodes" {
                after.node_columns_bytes
            } else {
                after.edge_columns_bytes
            };
            assert_eq!(columns > 0, changed, "{}: {after:?}", what("columns left"));
            assert_counted_is_walked(&db, &what("dropped"));
            drop(reader);
            drop(store);
            db.close().unwrap();
        }
    }
}

/// A row group's map of columns is clean only when the drop empties it. Parked rows let a group go
/// while a column changed since its chunks stays: with one or three of the four columns going, the
/// map stays as it was and is in no class, so the drop frees no more than the report called clean;
/// with all four going, the map goes with them and is clean.
#[test]
fn a_column_map_is_clean_only_when_the_drop_empties_it() {
    // The file chunks of the four columns left only on file, 88 bytes each, with room.
    const LISTS: usize = 512;

    let dir = tempfile::tempdir().unwrap();
    for changed in [&["b", "c", "d"][..], &["d"], &[]] {
        let what = |step: &str| format!("{} of 4 columns changed: {step}", changed.len());
        let path = dir.path().join(format!("changed-{}.grafeo", changed.len()));
        let config = || Config::persistent(&path).with_reclaim_limit(64 << 20);
        let db = GrafeoDB::with_config(config()).unwrap();
        db.execute(
            "UNWIND range(1, 20000) AS i INSERT (:Dev {a: i, b: i * 2, c: i * 3, d: i * 4})",
        )
        .unwrap();
        db.close().unwrap();
        drop(db);
        let mut db = GrafeoDB::with_config(config()).unwrap();
        // Every column compressed: a reclaimed row's values stay in them, parked.
        db.compact().unwrap();
        let store = db.store().unwrap();
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        reader.execute("MATCH (d:Dev) RETURN count(d)").unwrap();
        db.execute("MATCH (d:Dev) WHERE d.a > 19970 DETACH DELETE d")
            .unwrap();
        db.wal_checkpoint().unwrap();
        reader.commit().unwrap();
        store.collect(store.current_epoch());
        db.gc();
        assert!(store.parked_rows() > 0, "{}", what("rows are parked"));
        db.wal_checkpoint().unwrap();
        for key in changed {
            db.execute(&format!("MATCH (d:Dev {{a: 40}}) SET d.{key} = 0"))
                .unwrap();
        }
        store.collect(store.current_epoch());
        assert!(store.memory().clean_bytes > 0, "{}", what("chunks to drop"));
        drop_what_is_clean(&db, LISTS, &what("parked rows, a checkpoint since"));
        let columns = store.memory().node_columns_bytes;
        assert_eq!(
            columns > 0,
            !changed.is_empty(),
            "{}",
            what(&format!("{columns} bytes of columns left"))
        );
        assert_counted_is_walked(&db, &what("dropped"));
        drop(reader);
        drop(store);
        db.close().unwrap();
    }
}

/// The store by class: nothing resident after a drop; a read makes clean bytes; a write makes
/// pinned bytes; a checkpoint makes them clean; a drop takes the clean ones again.
#[test]
fn the_report_gives_the_store_by_class() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&fixture(dir.path()), None);
    let store = db.store().unwrap();
    let classes = |db: &GrafeoDB| {
        let usage = db.memory_usage();
        (usage.store.clean_bytes, usage.store.pinned_bytes)
    };

    store.drop_clean_parts();
    assert_eq!(classes(&db), (0, 0), "a dropped store from a closed file");
    rows(
        &db,
        "MATCH (c:City) WHERE c.pop > 16000.25 RETURN count(c) AS n",
    );
    let (clean, pinned) = classes(&db);
    assert!(clean > 0, "a read loads clean parts");
    assert_eq!(pinned, 0, "a read pins nothing");

    db.execute("MATCH (c:City) WHERE c.id < 100 SET c.pop = 0")
        .unwrap();
    let (_, pinned) = classes(&db);
    assert!(pinned > 0, "a write pins what it changed");
    store.drop_clean_parts();
    assert_eq!(classes(&db).1, pinned, "a drop keeps the pinned parts");
    assert_eq!(
        rows(&db, "MATCH (c:City {id: 50}) RETURN c.pop AS pop"),
        format!("{:?}", [[Value::Int64(0)]]),
        "the pinned change reads back"
    );

    db.wal_checkpoint().unwrap();
    let (clean, pinned) = classes(&db);
    assert_eq!(pinned, 0, "a checkpoint writes the changes: nothing pinned");
    assert!(clean > 0, "what it wrote is clean now");
    store.drop_clean_parts();
    assert_eq!(classes(&db), (0, 0), "and a drop takes it");
    assert_counted_is_walked(&db, "by class");
}

/// What [`at_the_limit`] leaves free: less than a column of a full row group, so no such column
/// fits after eviction.
const ROOM: usize = 16 * 1024;

/// A database at `path` with its parts dropped and all but `ROOM` of its limit taken, with the
/// grant that takes it. A grant, not a limit close to what the store holds: grants round up by a
/// share of the limit, which would leave no room at all.
fn at_the_limit(path: &Path) -> (GrafeoDB, MemoryGrant) {
    const LIMIT: usize = 64 << 20;
    let db = open(path, Some(LIMIT));
    db.store().unwrap().drop_clean_parts();
    let rest = LIMIT - ROOM - db.buffer_manager().allocated();
    let full = db
        .buffer_manager()
        .reserve_forced(rest, MemoryRegion::ExecutionBuffers);
    (db, full)
}

/// What a drop frees leaves the buffer manager's count with it, read after read: a load the next
/// write needs finds the room.
#[test]
fn a_drop_gives_the_grants_back() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&fixture(dir.path()), Some(64 << 20));
    let store = db.store().unwrap();
    store.drop_clean_parts();
    let dropped = db.buffer_manager().allocated();
    for id in [40_000, 65_990, 40_000] {
        rows(
            &db,
            &format!("MATCH (c:City {{id: {id}}}) RETURN c.pop AS pop"),
        );
        assert!(
            db.buffer_manager().allocated() > dropped,
            "city {id}: its parts are granted"
        );
        store.drop_clean_parts();
        assert_eq!(
            db.buffer_manager().allocated(),
            dropped,
            "city {id}: the drop gave them back"
        );
    }
}

/// A read's load that cannot get a grant after eviction takes it all the same: the read answers as
/// an unlimited open does, and the load is counted as forced.
#[test]
fn a_read_at_the_limit_answers() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let query = "MATCH (c:City) WHERE c.id = 40000 RETURN c.name AS name, c.pop AS pop";
    let want = rows(&open(&path, None), query);
    let (db, _full) = at_the_limit(&path);
    let store = db.store().unwrap();
    let before = store.residency_counts();

    assert_eq!(rows(&db, query), want, "the read answers");
    let after = store.residency_counts();
    assert!(
        after.loads_forced > before.loads_forced,
        "a load past the limit: {before:?} then {after:?}"
    );
    assert_eq!(
        after.loads_refused, before.loads_refused,
        "no read is refused"
    );
    assert_eq!(
        after.parts_loaded - before.parts_loaded,
        (after.loads_granted - before.loads_granted) + (after.loads_forced - before.loads_forced),
        "each part loaded within the limit or past it: {before:?} then {after:?}"
    );
    assert_counted_is_walked(&db, "reads at the limit");
}

/// A load a write needs that cannot get a grant fails the statement with
/// `GRAFEO-S001` naming the memory limit, and nothing changes. In a transaction the statement is
/// undone and the transaction goes on. An auto-commit write there is refused at its claim
/// first: its read went past the limit, and its conflict set has no grant yet (#450).
#[test]
fn a_write_whose_load_is_refused_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let (db, mut full) = at_the_limit(&path);
    let store = db.store().unwrap();
    let read = "MATCH (c:City {id: 40000}) RETURN c.pop AS pop";
    let before = rows(&db, read);

    // The read left the column the write changes in memory.
    store.drop_clean_parts();
    let refused = store.residency_counts().loads_refused;
    let error = db
        .execute("MATCH (c:City {id: 40000}) SET c.pop = 1.0")
        .expect_err("the write's claim is refused");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    assert!(error.to_string().contains("memory limit"), "{error}");
    assert_eq!(
        store.residency_counts().loads_refused,
        refused,
        "refused at its claim, before its load"
    );
    assert_eq!(rows(&db, read), before, "nothing changed");

    // The read went past the limit, which refuses the next write until its parts are gone.
    store.drop_clean_parts();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    // Room for the transaction's first writes while they run: the set of the branch's city
    // claims it, and the conflict sets' grant that covers the later claim is taken then (#450).
    let lent = 1 << 20;
    full.shrink(lent);
    for write in [
        "USE branch INSERT (:Person {name: 'Django'})",
        "USE branch MATCH (c:City {id: 1}) SET c.mayor = 'Django'",
    ] {
        session.execute(write).unwrap();
    }
    full.grow_forced(lent);
    store.drop_clean_parts();
    let refused = store.residency_counts().loads_refused;
    let error = session
        .execute("MATCH (c:City {id: 40000}) SET c.pop = 1.0")
        .expect_err("the write's load is refused");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    assert!(
        store.residency_counts().loads_refused > refused,
        "the claim fit the grant the insert took, the load did not"
    );
    assert!(session.in_transaction(), "the transaction goes on");
    session.commit().unwrap();
    assert_eq!(
        rows(&db, read),
        before,
        "the refused statement left nothing"
    );
    assert_eq!(
        rows(
            &db,
            "USE branch MATCH (p:Person {name: 'Django'}) RETURN count(p) AS n"
        ),
        format!("{:?}", [[Value::Int64(1)]]),
        "the transaction's other write committed"
    );
}

/// A delete whose parts are on file loads them past a limit full to the last byte and commits:
/// a delete is never refused, its loads included (#450).
#[test]
fn a_delete_at_the_limit_loads_its_parts_past_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let (db, _full) = at_the_limit(&path);
    let manager = db.buffer_manager();
    let rest = manager.hard_limit().saturating_sub(manager.allocated());
    let _rest = manager.reserve_forced(rest, MemoryRegion::ExecutionBuffers);
    let store = db.store().unwrap();
    store.drop_clean_parts();
    let refused = store.residency_counts().loads_refused;
    db.execute("MATCH (c:City {id: 40000}) DETACH DELETE c")
        .expect("the delete passes the limit");
    assert_eq!(
        store.residency_counts().loads_refused,
        refused,
        "no load of the delete was refused"
    );
    assert_eq!(
        rows(&db, "MATCH (c:City {id: 40000}) RETURN count(c) AS n"),
        format!("{:?}", [[Value::Int64(0)]]),
        "the city is deleted"
    );
}

/// A write past the limit after the parts were dropped (rows it adds, not a load) fails with
/// `GRAFEO-S001` and changes nothing.
#[test]
fn a_write_past_the_limit_after_a_drop_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let (db, _full) = at_the_limit(&path);
    let count = "USE branch MATCH (c:City) RETURN count(c) AS n";
    let before = rows(&db, count);
    let error = db
        .execute(&format!(
            "USE branch UNWIND range(1, 50000) AS i INSERT (:City {{id: i, name: '{}'}})",
            "x".repeat(64)
        ))
        .expect_err("past the limit");
    assert_eq!(error.error_code().as_str(), "GRAFEO-S001", "{error}");
    assert_eq!(rows(&db, count), before, "nothing changed");
    assert_counted_is_walked(&db, "a refused write");
}

/// A rollback at the limit, whose undo reads parts that went back to the file meanwhile: their
/// loads take their grants whatever the limit, so the rollback succeeds and leaves nothing.
#[test]
fn a_rollback_at_the_limit_loads_what_it_needs() {
    const LIMIT: usize = 64 << 20;
    let dir = tempfile::tempdir().unwrap();
    let db = open(&fixture(dir.path()), Some(LIMIT));
    let store = db.store().unwrap();
    let edges = "MATCH (:City)-[r:ROAD]->(:City) RETURN count(r) AS n";
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .execute("MATCH (a:City {id: 5}), (b:City {id: 65990}) INSERT (a)-[:ROAD]->(b)")
        .unwrap();
    // The ends' row groups keep their changed adjacency; their versions go back to the file.
    assert!(store.drop_clean_parts() > 0);
    let full = db
        .buffer_manager()
        .reserve_forced(LIMIT, MemoryRegion::ExecutionBuffers);
    let before = store.residency_counts();
    session.rollback().unwrap();
    let after = store.residency_counts();
    assert!(
        after.loads_forced > before.loads_forced,
        "the undo loaded past the limit: {before:?} then {after:?}"
    );
    assert_eq!(after.loads_refused, before.loads_refused);
    drop(full);
    assert_eq!(
        rows(&db, edges),
        format!("{:?}", [[Value::Int64(0)]]),
        "the edge is gone"
    );
    assert_counted_is_walked(&db, "after the rollback");
}

/// A row group that keeps history loads as one part, and its column chunks hold grants as any
/// other load's do: the grants cover what the store holds.
#[test]
fn a_group_loaded_whole_is_granted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path)
                .with_history_retention(HistoryRetention::Forever)
                .with_memory_limit(32 << 20),
        )
        .unwrap()
    };
    {
        let db = open();
        // Names that share no long run, so their chunk stays about as large as they are.
        db.execute(
            "UNWIND range(1, 5000) AS i INSERT (:City {id: i, pop: i, \
             name: CAST(i * 7919 AS STRING) || '-' || CAST(i * 104729 AS STRING) || '-' \
             || CAST(i * 1299709 AS STRING) || '-' || CAST(i * 15485863 AS STRING) || '-' \
             || CAST(i * 179424673 AS STRING) || '-' || CAST(i * 2038074743 AS STRING) || '-' \
             || CAST(i * 22801763489 AS STRING) || '-' || CAST(i * 252097800623 AS STRING)})",
        )
        .unwrap();
        db.execute("MATCH (c:City) WHERE c.id % 2 = 0 SET c.pop = 0")
            .unwrap();
        db.close().unwrap();
    }
    let db = open();
    let store = db.store().unwrap();
    let before = store.residency_counts();
    // The open left the group on file. A value, as the store keeps a label's count in memory.
    rows(&db, "MATCH (c:City {id: 7}) RETURN c.name AS name");
    assert!(
        store.residency_counts().wholes_loaded > before.wholes_loaded,
        "loaded whole"
    );
    assert_counted_is_walked(&db, "a group loaded whole");
    // It goes as one, with its columns' entries and lists.
    drop_what_is_clean(&db, COLUMN_LISTS, "a group loaded whole");
}

/// A database without a file has nothing to read its parts back from: all of them are pinned.
#[test]
fn a_store_without_a_file_is_pinned_whole() {
    let db = GrafeoDB::new_in_memory();
    let classes = || {
        let store = db.memory_usage().store;
        (store.clean_bytes, store.pinned_bytes)
    };
    db.execute("UNWIND range(1, 5000) AS i INSERT (:City {id: i})")
        .unwrap();
    let (clean, pinned) = classes();
    assert_eq!(clean, 0);
    assert!(pinned > 5000 * 8, "{pinned} bytes pinned");
}
