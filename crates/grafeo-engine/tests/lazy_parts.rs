//! #713, patch 1: the row-group store's parts can be on file, and every read and write loads
//! what it meets there, so a store whose clean parts are dropped (`drop_clean_parts`) answers
//! exactly as one that holds everything. A load never waits for a checkpoint, a load that a
//! checkpoint overtakes tries again, every checkpoint gives each part the chunks of the image it
//! made active, and a crash at any point of a checkpoint that meets parts on file reopens to the
//! committed data. The memory account follows every load (`counted_breakdown` against the walk).
//!
//! The oracle is the same file opened twice: one open keeps every part in memory, the other drops
//! every clean part before each statement, and both give the same results and the same store.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main lazy_parts::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "cypher",
    feature = "sql-pgq",
    feature = "grafeo-file",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams and the account walk are on the raw store, which no session shows"
)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use grafeo_common::storage::SectionType;
use grafeo_common::storage::section::ChunkKind;
use grafeo_common::utils::gqlstatus::GqlStatus;
use grafeo_engine::GrafeoDB;
use grafeo_engine::session::Session;

use crate::common::rewrite::rewrite_section;

/// Cities in the default graph: two store row groups (65,536 rows each).
const CITIES: i64 = 66_000;

/// The statements that build the fixture: two row groups of cities with integer, float, string,
/// mixed and sparse columns and a property index, people with a unique name, edges within and
/// across row groups, and a named graph. A checkpoint is taken halfway, so the close writes an
/// image that reuses some chunks and deletes some rows.
fn build(path: &Path) {
    let db = GrafeoDB::open(path).unwrap();
    for statement in [
        "CREATE CONSTRAINT person_name FOR (p:Person) ON (p.name) UNIQUE",
        "CREATE INDEX city_name FOR (c:City) ON (c.name)",
        &format!(
            "UNWIND range(1, {CITIES}) AS i INSERT (:City {{id: i, name: 'city ' || CAST(i AS STRING), \
             pop: CAST(i AS FLOAT) / 4.0, tag: CASE WHEN i % 2 = 0 THEN 'even' ELSE i END, \
             note: CASE WHEN i % 3 = 0 THEN null ELSE 'n' END}})"
        ),
        "INSERT (:Person {name: 'Alix', age: 30}), (:Person {name: 'Gus', age: 41}), \
         (:Person {name: 'Vincent', age: 35}), (:Person {name: 'Jules', age: 38}), \
         (:Person {name: 'Mia', age: 27}), (:Person {name: 'Butch', age: 44}), \
         (:Person {name: 'Django', age: 33}), (:Person {name: 'Shosanna', age: 29})",
        "UNWIND [['Alix', 'Gus', 2019], ['Gus', 'Vincent', 2020], ['Vincent', 'Jules', 2021], \
         ['Jules', 'Mia', 2022], ['Mia', 'Alix', 2023], ['Butch', 'Django', 2018]] AS k \
         MATCH (a:Person {name: k[0]}), (b:Person {name: k[1]}) \
         INSERT (a)-[:KNOWS {since: k[2]}]->(b)",
        "UNWIND [['Alix', 1], ['Gus', 65600], ['Vincent', 2], ['Mia', 65999]] AS l \
         MATCH (p:Person {name: l[0]}), (c:City {id: l[1]}) INSERT (p)-[:LIVES_IN]->(c)",
        "CREATE GRAPH branch",
        "USE branch INSERT (:City {id: 1, name: 'branch city'})",
    ] {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
    db.wal_checkpoint().unwrap();
    for statement in [
        "MATCH (c:City) WHERE c.id % 1000 = 7 DELETE c",
        "MATCH (c:City {id: 3}) SET c.pop = 0.5",
    ] {
        db.execute(statement).unwrap();
    }
    db.close().unwrap();
}

/// A fixture file in `dir`, built once.
fn fixture(dir: &Path) -> PathBuf {
    let path = dir.join("fixture.grafeo");
    build(&path);
    path
}

/// `db` with every part of its file in memory, as an open reads an older file: the resident side of
/// a comparison, and a store whose next drop finds every part.
fn loaded(db: GrafeoDB) -> GrafeoDB {
    db.store().unwrap().load_every_part().unwrap();
    db
}

/// A copy of the closed database `from` at `to`.
fn copy_of(from: &Path, to: &Path) -> PathBuf {
    std::fs::copy(from, to).unwrap();
    to.to_path_buf()
}

/// What a statement gave: its rows, or its error's GQLSTATUS (the message may name ids).
fn outcome(session: &Session, language: &str, statement: &str) -> String {
    match session.execute_language(statement, language, None) {
        Ok(result) => format!("{:?}", result.rows()),
        Err(error) => format!("error {}", GqlStatus::from(&error).as_str()),
    }
}

/// Every node and edge of the default graph, and the named graph's nodes.
fn dump(session: &Session) -> String {
    let nodes = session
        .execute("MATCH (n) RETURN id(n) AS i, labels(n) AS l, properties(n) AS p ORDER BY i")
        .unwrap();
    let edges = session
        .execute(
            "MATCH (a)-[e]->(b) RETURN id(e) AS i, type(e) AS t, id(a) AS a, id(b) AS b, \
             properties(e) AS p ORDER BY i",
        )
        .unwrap();
    let branch = session
        .execute("USE branch MATCH (n) RETURN id(n) AS i, properties(n) AS p ORDER BY i")
        .unwrap();
    format!(
        "{:?}\n{:?}\n{:?}",
        nodes.rows(),
        edges.rows(),
        branch.rows()
    )
}

/// The account against the walk: each component `memory_usage` reports equals the walk.
fn assert_account_matches_walk(db: &GrafeoDB, what: &str) {
    assert_eq!(db.store().unwrap().account_mismatches(), [], "{what}");
    let (store, indexes, mvcc, strings) = db.store().unwrap().memory_breakdown();
    let usage = db.memory_usage();
    assert_eq!(usage.store.total_bytes, store.total_bytes, "{what}: store");
    assert_eq!(
        usage.indexes.total_bytes, indexes.total_bytes,
        "{what}: indexes"
    );
    assert_eq!(usage.mvcc.total_bytes, mvcc.total_bytes, "{what}: versions");
    assert_eq!(
        usage.string_pool.total_bytes, strings.total_bytes,
        "{what}: string pool"
    );
}

/// A load holds grants for what it puts in memory, as the open does: after every part goes to
/// the file and loads back as it was, the buffer manager's grants cover what the store holds by
/// its walk, and a cold chunk's bytes are granted as at the open.
#[test]
fn loads_are_granted_as_the_open_is() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let granted_covers = |what: &str| {
        let (store, indexes, mvcc, strings) = db.store().unwrap().memory_breakdown();
        let walked =
            store.total_bytes + indexes.total_bytes + mvcc.total_bytes + strings.total_bytes;
        let usage = db.memory_usage();
        let granted =
            usage.buffer_manager.graph_storage_bytes + usage.buffer_manager.index_buffers_bytes;
        assert!(
            granted >= walked,
            "{what}: {granted} bytes granted for {walked} bytes held"
        );
    };
    let granted = || db.memory_usage().buffer_manager.graph_storage_bytes;
    granted_covers("after the open");
    let opened = granted();
    // Every part to the file and back as it was, cold chunks staying cold (a read would
    // decode them and free their bytes).
    db.store().unwrap().reload_and_compare();
    assert!(
        db.store().unwrap().residency_counts().chunks_fetched > 0,
        "the parts loaded back"
    );
    granted_covers("after the loads");
    // A chunk's bytes hold a grant of their own: loaded back, they are granted as at the open.
    let step = db.buffer_manager().grant_step();
    assert!(
        granted() + step >= opened,
        "{} bytes granted after the loads, {opened} after the open",
        granted()
    );
    db.close().unwrap();
}

/// The read forms of the matrix: scans, counts, labels, point reads, filters on every kind of
/// column, an index lookup, expansions both ways and over several hops, deleted rows, a named
/// graph, SQL/PGQ ranges over columns of one kind and of several, in GQL, Cypher and SQL/PGQ.
const READS: &[(&str, &str)] = &[
    ("gql", "MATCH (c:City) RETURN count(c) AS n"),
    (
        "gql",
        "MATCH (n) RETURN labels(n) AS l, count(*) AS n ORDER BY n DESC",
    ),
    ("gql", "MATCH (n) RETURN count(n) AS n"),
    ("gql", "MATCH ()-[e]->() RETURN count(e) AS n"),
    (
        "gql",
        "MATCH (c:City) WHERE c.id = 65990 RETURN c.name AS name, c.pop AS pop, c.tag AS tag",
    ),
    (
        "gql",
        "MATCH (c:City) WHERE c.pop > 16000.25 RETURN count(c) AS n",
    ),
    (
        "gql",
        "MATCH (c:City {name: 'city 12345'}) RETURN c.id AS id",
    ),
    (
        "gql",
        "MATCH (c:City) WHERE c.tag = 'even' RETURN count(c) AS n",
    ),
    (
        "gql",
        "MATCH (c:City) WHERE c.tag > 65000 RETURN count(c) AS n",
    ),
    (
        "gql",
        "MATCH (c:City) WHERE c.note IS NULL RETURN count(c) AS n",
    ),
    (
        "gql",
        "MATCH (c:City) WHERE c.id % 1000 = 7 RETURN count(c) AS n",
    ),
    ("gql", "MATCH (c:City {id: 3}) RETURN c.pop AS pop"),
    (
        "gql",
        "MATCH (a:Person)-[k:KNOWS]->(b) RETURN a.name AS a, b.name AS b, k.since AS since \
         ORDER BY a, b",
    ),
    (
        "gql",
        "MATCH (a:Person)<-[:KNOWS]-(b) RETURN a.name AS a, b.name AS b ORDER BY a, b",
    ),
    (
        "gql",
        "MATCH (p:Person)-[:LIVES_IN]->(c:City) RETURN p.name AS p, c.name AS c ORDER BY p",
    ),
    (
        "gql",
        "MATCH (c:City)<-[:LIVES_IN]-(p) RETURN c.id AS c, p.name AS p ORDER BY c",
    ),
    (
        "cypher",
        "MATCH (:Person {name: 'Alix'})-[:KNOWS*1..3]->(q) RETURN DISTINCT q.name AS q ORDER BY q",
    ),
    (
        "cypher",
        "MATCH (c:City) WHERE c.id < 10 RETURN c.name AS name ORDER BY name",
    ),
    (
        "sql",
        "SELECT name FROM GRAPH_TABLE (MATCH (p:Person) COLUMNS (p.name AS name)) ORDER BY name",
    ),
    // SQL/PGQ ranges (the `sql_pgq_ranges_across_kinds` rows): a column of one kind is read by
    // the range scan, across the row groups' boundary, and a mixed one raises 22G04.
    (
        "sql",
        "SELECT id FROM GRAPH_TABLE (MATCH (c:City) WHERE c.pop >= 100.0 AND c.pop < 200.0 \
         COLUMNS (c.id AS id)) ORDER BY id",
    ),
    (
        "sql",
        "SELECT id FROM GRAPH_TABLE (MATCH (c:City) WHERE c.id >= 65530 AND c.id <= 65540 \
         COLUMNS (c.id AS id)) ORDER BY id",
    ),
    (
        "sql",
        "SELECT id FROM GRAPH_TABLE (MATCH (c:City) WHERE c.tag > 65000 COLUMNS (c.id AS id)) \
         ORDER BY id",
    ),
    ("gql", "USE branch MATCH (c:City) RETURN c.name AS name"),
];

/// The write forms of the matrix, each on parts that start on file: a property set and removed,
/// labels added and removed, a node deleted with its edges, `MERGE` that finds and that creates,
/// an edge between nodes of two row groups, a unique check, an insert, a delete of rows, and a
/// write in a named graph.
const WRITES: &[(&str, &str)] = &[
    ("gql", "MATCH (c:City {id: 5}) SET c.pop = 1.5"),
    ("gql", "MATCH (c:City {id: 65901}) SET c.name = 'renamed'"),
    ("gql", "MATCH (c:City {id: 6}) REMOVE c.tag"),
    ("gql", "MATCH (c:City {id: 8}) SET c:Capital"),
    ("gql", "MATCH (c:City {id: 9}) REMOVE c:City"),
    ("gql", "MATCH (p:Person {name: 'Gus'}) DETACH DELETE p"),
    (
        "cypher",
        "MERGE (p:Person {name: 'Alix'}) ON MATCH SET p.seen = 1",
    ),
    ("cypher", "MERGE (p:Person {name: 'Harm'})"),
    (
        "gql",
        "MATCH (a:City {id: 65800}), (b:City {id: 10}) INSERT (a)-[:ROUTE {km: 3}]->(b)",
    ),
    ("gql", "INSERT (:Person {name: 'Alix'})"),
    ("gql", "INSERT (:City {id: 66001, name: 'city 66001'})"),
    (
        "gql",
        "MATCH (c:City) WHERE c.id > 65990 AND c.id < 65999 DELETE c",
    ),
    ("gql", "USE branch MATCH (c:City) SET c.pop = 2.0"),
];

/// Runs the matrix on the database at `path`: every read, every write followed by a dump, and a
/// transaction that writes, reads its own write and rolls back. With `drop_parts`, every clean
/// part is dropped before each statement and the account is checked after it.
fn run_matrix(path: &Path, drop_parts: bool) -> Vec<(String, String)> {
    let db = loaded(GrafeoDB::open(path).unwrap());
    let store = db.store().unwrap();
    let mut session = db.session();
    let mut seen = Vec::new();
    let mut first = true;
    let mut step = |label: String, run: &mut dyn FnMut(&mut Session) -> String| {
        if drop_parts {
            let dropped = store.drop_clean_parts();
            if first {
                assert!(dropped > 0, "the first drop finds parts in memory");
                first = false;
            }
        }
        let result = run(&mut session);
        // An open transaction's writes reach the account at its commit or rollback.
        if !session.in_transaction() {
            let mode = if drop_parts { "dropped" } else { "resident" };
            assert_account_matches_walk(&db, &format!("{mode}, {label}"));
        }
        seen.push((label, result));
    };
    for (language, statement) in READS {
        step(format!("read {statement}"), &mut |session| {
            outcome(session, language, statement)
        });
    }
    for (language, statement) in WRITES {
        step(format!("write {statement}"), &mut |session| {
            outcome(session, language, statement)
        });
        step(format!("store after {statement}"), &mut |session| {
            dump(session)
        });
    }
    step("begin and write".to_string(), &mut |session| {
        session.begin_transaction().unwrap();
        outcome(session, "gql", "MATCH (c:City {id: 11}) SET c.pop = 9.5")
    });
    step("the transaction's own write".to_string(), &mut |session| {
        outcome(
            session,
            "gql",
            "MATCH (c:City {id: 11}) RETURN c.pop AS pop",
        )
    });
    step("rollback".to_string(), &mut |session| {
        session.rollback().unwrap();
        outcome(
            session,
            "gql",
            "MATCH (c:City {id: 11}) RETURN c.pop AS pop",
        )
    });
    step("store after the rollback".to_string(), &mut |session| {
        dump(session)
    });
    drop(session);
    if drop_parts {
        assert!(
            store.residency_counts().chunks_fetched > 0,
            "the dropped parts were read back from the file"
        );
    }
    drop(store);
    db.close().unwrap();
    seen
}

/// Every read and write form of the matrix answers the same with every clean part on file as
/// with every part in memory, and leaves the same store.
#[test]
fn every_form_after_drop_clean_parts_equals_the_resident_store() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let resident = run_matrix(&copy_of(&path, &dir.path().join("resident.grafeo")), false);
    let dropped = run_matrix(&copy_of(&path, &dir.path().join("dropped.grafeo")), true);
    assert_eq!(resident.len(), dropped.len());
    for ((label, expected), (_, got)) in resident.iter().zip(&dropped) {
        assert_eq!(got, expected, "{label}");
    }
    assert!(
        resident.iter().any(
            |(label, result)| label.contains("INSERT (:Person {name: 'Alix'})")
                && result.starts_with("error")
        ),
        "the unique check refused the duplicate"
    );
}

/// The default graph's node column chunks of key `key`, as `(group, resident)`, one per chunk.
fn column_chunks(db: &GrafeoDB, key: u32) -> Vec<(u64, bool)> {
    let prefix = format!("column {key} chunk ");
    db.store()
        .unwrap()
        .part_refs()
        .iter()
        .filter(|part| part.graph.is_none() && part.table == "nodes")
        .filter(|part| part.part.starts_with(&prefix))
        .map(|part| (part.group, part.resident))
        .collect()
}

/// The key of the one node column `run` loads with every clean part dropped first.
fn key_loaded_by(db: &GrafeoDB, run: impl FnOnce()) -> u32 {
    let column_parts = |db: &GrafeoDB| -> HashMap<String, bool> {
        db.store()
            .unwrap()
            .part_refs()
            .into_iter()
            .filter(|part| part.graph.is_none() && part.table == "nodes")
            .filter(|part| part.part.starts_with("column "))
            .map(|part| (format!("{} {}", part.group, part.part), part.resident))
            .collect()
    };
    db.store().unwrap().drop_clean_parts();
    let before = column_parts(db);
    run();
    let after = column_parts(db);
    let keys: std::collections::BTreeSet<u32> = before
        .iter()
        .filter(|(part, resident)| !**resident && after.get(*part).copied().unwrap_or(false))
        .map(|(part, _)| part.split(' ').nth(2).unwrap().parse().unwrap())
        .collect();
    assert_eq!(keys.len(), 1, "one column loaded: {keys:?}");
    *keys.first().unwrap()
}

/// A column the open decodes whole (`name`: indexed, and unique for people) owns its chunks while
/// nothing changes it: it drops back to them and reads back the same, and the index lookup and
/// the unique check answer as on a resident store, loading what they meet. A write to it keeps it
/// in memory with no chunks until a checkpoint writes it; then it owns the new image's chunks
/// and reads back from them.
#[test]
fn a_column_decoded_at_the_open_drops_back_to_its_chunks_until_written() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let resident = copy_of(&path, &dir.path().join("resident.grafeo"));
    let resident = loaded(GrafeoDB::open(resident).unwrap());
    let resident_session = resident.session();
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    let store = db.store().unwrap();
    assert_parts_name_the_active_image(&db, "after the open");
    store.reload_and_compare();

    let grafeo_common::types::Value::Int64(node) = session
        .execute("MATCH (c:City {id: 12}) RETURN id(c) AS n")
        .unwrap()
        .rows()[0][0]
    else {
        panic!("a node id");
    };
    // By node id, so the read meets the versions and the name chunk only.
    let name = key_loaded_by(&db, || {
        session
            .execute(&format!(
                "MATCH (c) WHERE id(c) = {node} RETURN c.name AS name"
            ))
            .unwrap();
    });
    let chunks = column_chunks(&db, name);
    assert!(
        chunks.iter().any(|(group, _)| *group == 0) && chunks.iter().any(|(group, _)| *group == 1),
        "the name column owns its chunks in both groups: {chunks:?}"
    );
    store.drop_clean_parts();
    assert!(
        column_chunks(&db, name)
            .iter()
            .all(|(_, resident)| !resident),
        "the drop put every name chunk on file"
    );
    for statement in [
        "MATCH (c:City {name: 'city 12'}) RETURN c.id AS id",
        "MATCH (c:City) WHERE c.name STARTS WITH 'city 6599' RETURN count(*) AS n",
        "MATCH (p:Person {name: 'Gus'}) RETURN p.age AS age",
        "INSERT (:Person {name: 'Alix', age: 1})",
    ] {
        store.drop_clean_parts();
        assert_eq!(
            outcome(&session, "gql", statement),
            outcome(&resident_session, "gql", statement),
            "{statement}"
        );
    }

    // A reader begun before the rename holds its old value.
    let mut reader = db.session();
    reader.begin_transaction().unwrap();
    reader
        .execute("MATCH (c:City {id: 3}) RETURN c.name AS name")
        .unwrap();
    session
        .execute("MATCH (c:City {id: 3}) SET c.name = 'renamed'")
        .unwrap();
    assert!(
        !column_chunks(&db, name)
            .iter()
            .any(|(group, _)| *group == 0),
        "a written column owns no chunks"
    );
    store.drop_clean_parts();
    assert_eq!(
        outcome(
            &session,
            "gql",
            "MATCH (c:City {id: 3}) RETURN c.name AS name"
        ),
        "[[String(\"renamed\")]]",
        "the write stays in memory"
    );

    // The reader holds the rename's old value, so the checkpoint's collect leaves it: the
    // checkpoint gives the written column no chunks, and it stays in memory through a drop.
    db.wal_checkpoint().unwrap();
    assert!(
        !column_chunks(&db, name)
            .iter()
            .any(|(group, _)| *group == 0),
        "a column with a live old value names no chunk after the checkpoint"
    );
    store.drop_clean_parts();
    assert_eq!(
        outcome(
            &session,
            "gql",
            "MATCH (c:City {id: 3}) RETURN c.name AS name"
        ),
        "[[String(\"renamed\")]]",
        "the pinned column reads from memory"
    );

    // The reader done, the next checkpoint collects the old value first and gives the column
    // the new image's chunks.
    reader.commit().unwrap();
    db.wal_checkpoint().unwrap();
    assert_parts_name_the_active_image(&db, "after the checkpoint");
    assert!(
        column_chunks(&db, name)
            .iter()
            .any(|(group, _)| *group == 0),
        "the checkpoint gave the written column the new image's chunks"
    );
    store.drop_clean_parts();
    assert!(
        column_chunks(&db, name)
            .iter()
            .all(|(_, resident)| !resident),
        "the checkpointed column drops back to its new chunks"
    );
    assert_eq!(
        outcome(
            &session,
            "gql",
            "MATCH (c:City {id: 3}) RETURN c.name AS name"
        ),
        "[[String(\"renamed\")]]",
        "read back from the new image"
    );
    store.reload_and_compare();
    assert_account_matches_walk(&db, "after the drops");
    drop(reader);
    drop(session);
    drop(store);
    db.close().unwrap();
    drop(resident_session);
    resident.close().unwrap();
}

/// Only caps whose row count does not divide the store's row group (65,536 rows) cut a file row
/// group across two store groups, and only a test sets such caps (`with_chunk_caps`): every
/// build writes the default caps, whose row count is the store's group.
#[test]
fn only_test_caps_cut_a_file_row_group_across_two_store_groups() {
    use grafeo_common::storage::ChunkCaps;

    assert_eq!(
        ChunkCaps::current(),
        ChunkCaps::DEFAULT,
        "no caps set on this thread"
    );
    assert_eq!(
        u64::from(ChunkCaps::DEFAULT.max_rows),
        STORE_GROUP_ROWS,
        "the default file row group is the store's"
    );
}

/// The rows of one of the store's row groups.
const STORE_GROUP_ROWS: u64 = 65_536;

/// Under caps of 3,000 rows a property chunk runs across the two store groups. The open decodes
/// it into its columns of both groups: no part owns it, those columns stay in memory through a
/// drop, and every other part of the two groups goes to the file and reads back.
#[test]
fn a_property_chunk_across_two_store_groups_stays_in_memory() {
    use grafeo_common::storage::{ChunkCaps, ChunkNamespace};
    use grafeo_common::testing::chunk_caps::with_chunk_caps;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("crossing.grafeo");
    let caps = ChunkCaps {
        max_rows: 3_000,
        ..ChunkCaps::DEFAULT
    };
    with_chunk_caps(caps, || {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute("UNWIND range(1, 66000) AS i INSERT (:City {id: i, pop: CAST(i AS FLOAT)})")
            .unwrap();
        db.close().unwrap();
    });
    let db = GrafeoDB::open(&path).unwrap();
    let crossing: Vec<String> = db
        .active_section_chunks(SectionType::LpgStore)
        .into_iter()
        .filter(|(meta, _)| {
            meta.namespace == ChunkNamespace::NodeProperties
                && meta.row_start / STORE_GROUP_ROWS
                    != (meta.row_start + u64::from(meta.row_count) - 1) / STORE_GROUP_ROWS
        })
        .map(|(meta, place)| format!("{meta:?} at {place:?}"))
        .collect();
    assert!(
        !crossing.is_empty(),
        "the caps cut property chunks across the groups"
    );
    let store = db.store().unwrap();
    let owned: Vec<String> = store
        .part_refs()
        .iter()
        .flat_map(|part| {
            part.refs
                .iter()
                .map(|(meta, place)| format!("{meta:?} at {place:?}"))
        })
        .collect();
    assert!(
        crossing.iter().all(|chunk| !owned.contains(chunk)),
        "no part owns a chunk across the groups"
    );
    let query = "MATCH (c:City) WHERE c.id > 65000 AND c.id < 66000 RETURN sum(c.pop) AS s";
    let expected = format!("{:?}", db.execute(query).unwrap().rows());

    assert!(store.drop_clean_parts() > 0);
    let parts = store.part_refs();
    let nodes = |group: u64| {
        parts.iter().filter(move |part| {
            part.graph.is_none() && part.table == "nodes" && part.group == group
        })
    };
    for group in [0, 1] {
        assert!(
            nodes(group).any(|part| part.part == "versions" && !part.resident),
            "group {group}: its versions went to the file"
        );
        assert!(
            !nodes(group).any(|part| part.part.starts_with("column ")),
            "group {group}: the columns holding the crossing chunk own no chunks, so stay in memory"
        );
    }
    assert_eq!(format!("{:?}", db.execute(query).unwrap().rows()), expected);
    store.reload_and_compare();
    assert_eq!(format!("{:?}", db.execute(query).unwrap().rows()), expected);
    drop(store);
    db.close().unwrap();
}

/// A read-only open with every clean part dropped reads what a resident one reads.
#[test]
fn a_read_only_open_reads_its_parts_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let read_all = |drop_parts: bool| {
        let db = GrafeoDB::open_read_only(&path).unwrap();
        let store = db.store().unwrap();
        let session = db.session();
        let seen: Vec<String> = READS
            .iter()
            .map(|(language, statement)| {
                if drop_parts {
                    store.drop_clean_parts();
                }
                outcome(&session, language, statement)
            })
            .collect();
        drop(session);
        drop(store);
        db.close().unwrap();
        seen
    };
    let resident = read_all(false);
    let dropped = read_all(true);
    let differ: Vec<String> = READS
        .iter()
        .zip(&resident)
        .zip(&dropped)
        .filter(|((_, expected), got)| got != expected)
        .map(|(((_, statement), expected), got)| {
            format!(
                "{statement}
  resident {expected}
  dropped  {got}"
            )
        })
        .collect();
    assert!(
        differ.is_empty(),
        "reads that differ:
{}",
        differ.join(
            "
"
        )
    );
}

/// A group whose deleted rows wait for their reclamation (#660) stays in memory through a drop
/// of clean parts: its data is not the file's until the reclamation took them out. A reader
/// holds the delete back from the checkpoint, which takes its marks; once the reader ends, a
/// collect leaves the rows waiting, with no mark on their group. The reclamation then reads as
/// a delete taken out at once.
#[test]
fn a_group_whose_rows_wait_stays_in_memory_through_a_drop() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("waiting.grafeo");
    let names = |db: &GrafeoDB| {
        let result = db
            .execute("MATCH (p:Person) RETURN p.name AS name ORDER BY name")
            .unwrap();
        format!("{:?}", result.rows())
    };
    {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(
            "UNWIND range(1, 200) AS i \
             INSERT (:Person {name: 'person ' || CAST(i AS STRING), age: i % 60})",
        )
        .unwrap();
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    store.set_reclaim_limit(usize::MAX);
    let mut reader = db.session();
    reader.begin_transaction().unwrap();
    reader.execute("MATCH (p:Person) RETURN count(p)").unwrap();
    db.execute("MATCH (p:Person) WHERE p.age < 30 DELETE p")
        .unwrap();
    let expected = names(&db);
    db.wal_checkpoint().unwrap();
    reader.commit().unwrap();
    store.collect(store.current_epoch());
    assert!(store.reclaimable().rows > 0, "the deleted rows wait");

    store.drop_clean_parts();
    let on_file: Vec<String> = store
        .part_refs()
        .into_iter()
        .filter(|part| part.graph.is_none() && part.table == "nodes" && !part.resident)
        .map(|part| format!("group {} {}", part.group, part.part))
        .collect();
    assert!(on_file.is_empty(), "parts dropped: {on_file:?}");

    db.gc();
    assert_eq!(store.reclaimable().rows, 0, "reclaimed");
    assert_eq!(names(&db), expected);
    drop(store);
    db.close().unwrap();
    let reopened = GrafeoDB::open(&path).unwrap();
    assert_eq!(names(&reopened), expected);
    reopened.close().unwrap();
}

/// A database that keeps history reads its old states the same with its parts on file.
#[test]
fn history_reads_back_from_parts_on_file() {
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    let query = "MATCH (c:City) RETURN c.id AS id, c.pop AS pop ORDER BY id";
    let (epoch, then) = {
        let db = open();
        db.execute("UNWIND range(1, 100) AS i INSERT (:City {id: i, pop: i})")
            .unwrap();
        let epoch = db.current_epoch();
        let then = format!("{:?}", db.execute(query).unwrap().rows());
        db.execute("MATCH (c:City) WHERE c.id % 2 = 0 SET c.pop = 0")
            .unwrap();
        db.execute("MATCH (c:City) WHERE c.id > 90 DELETE c")
            .unwrap();
        db.close().unwrap();
        (epoch, then)
    };
    let db = open();
    let now = format!("{:?}", db.execute(query).unwrap().rows());
    let store = db.store().unwrap();
    // The group keeps history, so its chains pin it: this drop takes it too, whole.
    assert!(store.drop_every_part() > 0);
    let before = store.residency_counts();
    assert_eq!(
        format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows()),
        then,
        "the old state"
    );
    let after = store.residency_counts();
    assert_eq!(
        after.wholes_loaded,
        before.wholes_loaded + 1,
        "loaded whole"
    );
    assert_eq!(
        after.parts_loaded,
        before.parts_loaded + 1,
        "and nothing else"
    );
    assert!(store.drop_every_part() > 0);
    assert_eq!(
        format!("{:?}", db.execute(query).unwrap().rows()),
        now,
        "the current state"
    );
    assert_eq!(
        store.residency_counts().wholes_loaded,
        after.wholes_loaded + 1,
        "loaded whole again"
    );
    assert_account_matches_walk(&db, "history");
    drop(store);
    db.close().unwrap();
}

/// A deleted edge leaves the history while the row groups that hold it are on file, where a
/// checkpoint cannot see it: whichever group is written next, also after a collect that could not
/// see it either, the file opens with the same rows.
#[test]
fn a_delete_leaves_the_history_with_its_groups_on_file() {
    use grafeo_engine::config::{Config, HistoryRetention};
    use std::time::Duration;

    // Long enough to write, close, open and drop the parts of one case, on a busy machine.
    const WINDOW: Duration = Duration::from_secs(5);
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| {
        GrafeoDB::with_config(
            Config::persistent(path).with_history_retention(HistoryRetention::Duration(WINDOW)),
        )
        .unwrap()
    };
    let rows = |db: &GrafeoDB| {
        [
            "MATCH (c:City) RETURN c.id AS id, c.pop AS pop ORDER BY id",
            "MATCH (a:City)-[r:ROAD]->(b:City) RETURN r.km AS km, a.id AS a, b.id AS b ORDER BY a",
            "MATCH (b:City)<-[r:ROAD]-(a:City) RETURN r.km AS km, a.id AS a, b.id AS b ORDER BY a",
        ]
        .map(|query| format!("{:?}", db.execute(query).unwrap().rows()))
    };
    let writes = [
        "MATCH (c:City {id: 3}) SET c.pop = 7",
        "MATCH (:City {id: 3})-[r:ROAD]->() SET r.km = 7",
        "INSERT (:City {id: 101, pop: 101})",
    ];
    let cases: Vec<(PathBuf, GrafeoDB, &str, bool)> = writes
        .into_iter()
        .flat_map(|write| [(write, false), (write, true)])
        .enumerate()
        .map(|(case, (write, collected))| {
            let path = dir.path().join(format!("{case}.grafeo"));
            let db = open(&path);
            db.execute(
                "UNWIND range(1, 50) AS i \
                 INSERT (:City {id: i, pop: i})-[:ROAD {km: i}]->(:City {id: i + 50, pop: i})",
            )
            .unwrap();
            db.execute("MATCH (:City {id: 11})-[r:ROAD]->() DELETE r")
                .unwrap();
            db.close().unwrap();
            drop(db);
            // Inside the window: a later open takes the delete out itself.
            let db = open(&path);
            let store = db.store().unwrap();
            store.drop_every_part();
            assert!(
                store.part_refs().iter().all(|part| !part.resident),
                "{write}: every part is on file"
            );
            drop(store);
            (path, db, write, collected)
        })
        .collect();
    std::thread::sleep(WINDOW + Duration::from_millis(500));
    for (path, db, write, collected) in cases {
        let what = format!("{write}, collected before {collected}");
        if collected {
            db.gc();
        }
        db.execute(write).unwrap();
        db.wal_checkpoint().unwrap();
        let expected = rows(&db);
        db.close().unwrap();
        drop(db);
        let reopened = GrafeoDB::open(&path).unwrap_or_else(|error| panic!("{what}: {error}"));
        assert_eq!(rows(&reopened), expected, "{what}");
        reopened.close().unwrap();
    }
}

/// A read whose parts are on file completes while a checkpoint holds its write: the load reads
/// the file with a positioned read and takes no lock the checkpoint holds.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_cold_read_does_not_wait_for_a_checkpoint() {
    use std::sync::Mutex;
    use std::sync::mpsc;
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = Arc::new(loaded(GrafeoDB::open(&path).unwrap()));
    // A change in the first row group, so the checkpoint has a group to write.
    db.execute("MATCH (c:City {id: 4}) SET c.pop = 7.25")
        .unwrap();
    let store = db.store().unwrap();
    assert!(store.drop_clean_parts() > 0);
    let fetched_before = store.residency_counts().chunks_fetched;

    let seen: Arc<Mutex<Option<Result<String, String>>>> = Arc::new(Mutex::new(None));
    let (hook_db, hook_seen) = (Arc::clone(&db), Arc::clone(&seen));
    grafeo_common::testing::commit_hook::during_next_checkpoint_write(move || {
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let read = hook_db
                .execute("MATCH (c:City) WHERE c.id = 65990 RETURN c.name AS name")
                .map(|result| format!("{:?}", result.rows()))
                .map_err(|error| error.to_string());
            let _ = sender.send(read);
        });
        let read = receiver
            .recv_timeout(Duration::from_secs(60))
            .unwrap_or_else(|_| Err("the read waited for the checkpoint".to_string()));
        *hook_seen.lock().unwrap() = Some(read);
    });
    db.wal_checkpoint().unwrap();

    let read = seen
        .lock()
        .unwrap()
        .take()
        .expect("the checkpoint ran the hook while it wrote");
    assert_eq!(
        read,
        Ok(format!(
            "{:?}",
            [[grafeo_common::types::Value::from("city 65990")]]
        ))
    );
    assert!(
        store.residency_counts().chunks_fetched > fetched_before,
        "the read loaded its parts from the file"
    );
    assert_account_matches_walk(&db, "after the checkpoint");
}

/// A load that a checkpoint overtakes, moving the chunks it read to new places between its fetch
/// and its install, installs nothing it read and loads again: the read returns the right value,
/// with no error, and one move counted. The checkpoint loads the group it writes, so an eviction
/// after it (here a drop) puts the part back on file under the new image's chunks, as the
/// install then finds it.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_load_that_a_checkpoint_overtakes_loads_again() {
    use grafeo_common::testing::crash::with_failure_at_point;

    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = Arc::new(loaded(GrafeoDB::open(&path).unwrap()));
    let store = db.store().unwrap();
    assert!(store.drop_clean_parts() > 0);
    // The second node group's versions and `id` column in memory, its `name` chunk on file: the
    // read below loads that chunk alone, and the hook runs between its fetch and its install.
    db.execute("MATCH (c:City) WHERE c.id = 65990 RETURN c.id AS id")
        .unwrap();
    // A row in that group without a name, so the `name` chunk stays on file, collected before
    // the read (whose snapshot would pin it): the next checkpoint writes the group again, at new
    // places (the other groups keep their chunks).
    db.execute("INSERT (:City {id: 66500})").unwrap();
    settle(&db);
    let before = group_places(&db, 1);
    let counts_before = store.residency_counts();

    // The hook runs on the reading thread, inside a statement that holds `live()`'s read lock: no
    // `close()` may run in this test, or its write lock would queue the hook's second read lock.
    let hook_db = Arc::clone(&db);
    grafeo_common::testing::residency::before_next_install(move || {
        // A failure of the checkpoint's own writing (the WAL's would refuse the writes after it):
        // it holds the group's marks (design C2, diverged), so the next checkpoint writes it.
        let failed = with_failure_at_point("checkpoint:", || hook_db.wal_checkpoint());
        assert!(failed.is_err(), "the injected failure");
        hook_db.wal_checkpoint().unwrap();
        hook_db.store().unwrap().drop_clean_parts();
    });
    let read = db
        .execute("MATCH (c:City) WHERE c.id = 65990 RETURN c.name AS name")
        .unwrap();
    assert_eq!(
        read.rows(),
        [[grafeo_common::types::Value::from("city 65990")]]
    );

    let after = group_places(&db, 1);
    assert!(
        !before.is_empty() && before.iter().all(|place| !after.contains(place)),
        "the checkpoint in the hook wrote the second node group again: {before:?} then {after:?}"
    );
    let counts = store.residency_counts();
    assert!(
        counts.moved_retries > counts_before.moved_retries,
        "the overtaken load was counted as moved and tried again: {counts_before:?} then {counts:?}"
    );
    assert_eq!(counts.duplicate_installs, counts_before.duplicate_installs);
    assert_account_matches_walk(&db, "after the retried load");
}

/// With every part on file, `EXPLAIN` of each of `explains` fetches no chunk (Q4): it plans from
/// the chunk directory's zone maps and kinds, so `chunks_fetched` is unchanged, and it plans as
/// the warm store does. `first` runs before the warm plans: the first use that builds an index.
fn assert_explains_fetch_nothing_and_plan_as_warm(first: Option<&str>, explains: &[(&str, &str)]) {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    let store = db.store().unwrap();
    // Warm: every part loaded by a dump.
    let _all = dump(&session);
    if let Some(query) = first {
        session.execute(query).unwrap();
    }
    let warm: Vec<String> = explains
        .iter()
        .map(|(language, statement)| outcome(&session, language, statement))
        .collect();
    assert!(store.drop_clean_parts() > 0, "the parts go to the file");
    let on_file = || -> Vec<String> {
        store
            .part_refs()
            .into_iter()
            .filter(|part| !part.resident)
            .map(|part| {
                format!(
                    "{:?} {} group {} {}",
                    part.graph, part.table, part.group, part.part
                )
            })
            .collect()
    };
    let before = on_file();
    let fetched = store.residency_counts().chunks_fetched;
    let mut loaded = Vec::new();
    let mut cold = Vec::new();
    for (language, statement) in explains {
        let was = on_file();
        cold.push(outcome(&session, language, statement));
        let now = on_file();
        loaded.extend(
            was.into_iter()
                .filter(|part| !now.contains(part))
                .map(|part| format!("{statement}: {part}")),
        );
    }
    assert_eq!(
        store.residency_counts().chunks_fetched,
        fetched,
        "planning fetched a chunk ({} parts on file before): {loaded:#?}",
        before.len()
    );
    for (((_, statement), warm), cold) in explains.iter().zip(&warm).zip(&cold) {
        assert!(!warm.starts_with("error"), "{statement}: {warm}");
        assert_eq!(cold, warm, "{statement}: cold and warm plan alike");
    }
    drop(store);
    drop(session);
    db.close().unwrap();
}

/// Plans that read the bounds and kinds of a column: a key read, and ranges over a column of one
/// kind and a mixed one.
const COLUMN_PLANS: [(&str, &str); 3] = [
    (
        "gql",
        "EXPLAIN MATCH (c:City) WHERE c.id = 65990 RETURN c.name AS name",
    ),
    (
        "sql",
        "EXPLAIN SELECT id FROM GRAPH_TABLE (MATCH (c:City) WHERE c.pop >= 100.0              AND c.pop < 200.0 COLUMNS (c.id AS id))",
    ),
    (
        "sql",
        "EXPLAIN SELECT id FROM GRAPH_TABLE (MATCH (c:City) WHERE c.tag > 65000              COLUMNS (c.id AS id))",
    ),
];

/// Planning fetches no chunk (Q4): `EXPLAIN` of a key read and of the ranges over a column of one
/// kind and a mixed one.
#[test]
fn explain_with_every_part_on_file_fetches_nothing_and_plans_as_warm() {
    assert_explains_fetch_nothing_and_plan_as_warm(None, &COLUMN_PLANS);
}

/// A file whose graph section is of version 4, as 0.6.0 to 0.6.3 wrote it, answers every form of
/// the matrix, plans and takes the memory as the same file of version 5 does; its first checkpoint
/// writes version 5, chunk for chunk what the other file holds.
#[test]
fn a_file_of_version_4_is_as_one_of_version_5() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let older = copy_of(&path, &dir.path().join("older.grafeo"));
    rewrite_section(&older, SectionType::LpgStore, |section| {
        assert_eq!(section.version, 5);
        section.version = 4;
        let chunks = section.chunks.len();
        section
            .chunks
            .retain(|(meta, _)| meta.kind != ChunkKind::Stream);
        assert_eq!(
            section.chunks.len() + 6,
            chunks,
            "three streams for each graph"
        );
    });

    let current_forms = run_matrix(&copy_of(&path, &dir.path().join("a.grafeo")), true);
    let older_forms = run_matrix(&copy_of(&older, &dir.path().join("b.grafeo")), true);
    for ((label, expected), (_, got)) in current_forms.iter().zip(&older_forms) {
        assert_eq!(got, expected, "{label}");
    }

    let planned = |path: &Path| {
        let db = GrafeoDB::open(path).unwrap();
        db.store().unwrap().drop_clean_parts();
        let session = db.session();
        let plans = COLUMN_PLANS.map(|(language, query)| outcome(&session, language, query));
        assert!(
            !plans.iter().any(|plan| plan.starts_with("error")),
            "{plans:?}"
        );
        let store = db.memory_usage().store.total_bytes;
        let cold = db.store().unwrap().memory().node_cold_bytes;
        drop(session);
        (db, plans, store, cold)
    };
    let graph_section = |db: &GrafeoDB| {
        let version = db
            .file_manager()
            .unwrap()
            .read_image(|image| {
                Ok(image
                    .section_source(SectionType::LpgStore)
                    .unwrap()
                    .section_version())
            })
            .unwrap();
        let chunks: Vec<_> = db
            .active_section_chunks(SectionType::LpgStore)
            .into_iter()
            .map(|(meta, _)| meta)
            .collect();
        (version, chunks)
    };
    let (current, current_plans, current_bytes, current_cold) = planned(&path);
    let (reopened, older_plans, older_bytes, older_cold) = planned(&older);
    assert_eq!(older_plans, current_plans);
    // The zone stream of version 5 keeps the range of a chunk of mixed values (the `tag`
    // column), which a file of version 4 has no place for: with every part on file the two
    // differ by that range, held with the cold chunks, and by nothing else.
    let range = current_cold - older_cold;
    assert!(
        range > 0 && range <= 64,
        "the range of the mixed chunk: {range} bytes"
    );
    assert_eq!(
        current_bytes - older_bytes,
        range,
        "the memory with every part on file"
    );
    assert_eq!(graph_section(&reopened).0, 4, "an open writes nothing");
    reopened.wal_checkpoint().unwrap();
    assert_eq!(graph_section(&reopened), graph_section(&current));
    reopened.close().unwrap();
    current.close().unwrap();
}

const INDEXED_EQUALITY: &str = "MATCH (c:City {name: 'city 12345'}) RETURN c.id AS id";

/// The same for an indexed equality whose index waits for its first use after the open: `EXPLAIN`
/// does not build it.
#[test]
fn explain_of_an_equality_on_a_waiting_index_fetches_nothing() {
    let explain = format!("EXPLAIN {INDEXED_EQUALITY}");
    assert_explains_fetch_nothing_and_plan_as_warm(None, &[("gql", &explain)]);
}

/// The same once the index is built: the planner runs the index seek while it plans, and the
/// seek reads each candidate again, which loads its group's parts. The seek moves into an
/// operator that looks up when it opens, planning by the index's candidate count.
#[test]
fn explain_of_an_indexed_equality_fetches_nothing() {
    xfail(
        "lazy parts: EXPLAIN of an indexed equality fetches nothing",
        "fix in 0.6.5",
        || {
            let explain = format!("EXPLAIN {INDEXED_EQUALITY}");
            assert_explains_fetch_nothing_and_plan_as_warm(
                Some(INDEXED_EQUALITY),
                &[("gql", &explain)],
            );
        },
    );
}

/// The places of the chunks the parts of node group `group` of the default graph name.
fn group_places(db: &GrafeoDB, group: u64) -> Vec<String> {
    db.store()
        .unwrap()
        .part_refs()
        .iter()
        .filter(|part| part.graph.is_none() && part.table == "nodes" && part.group == group)
        .flat_map(|part| part.refs.iter().map(|(_, place)| format!("{place:?}")))
        .collect()
}

/// Every data chunk of the active image's LPG section (no metadata and no stream), with how
/// many parts name it; panics when a part names a chunk the image does not hold, or is on file
/// with no chunk to read.
fn chunk_owners(
    db: &GrafeoDB,
    stage: &str,
) -> HashMap<String, (grafeo_common::storage::ChunkMeta, usize)> {
    let mut chunks: HashMap<String, (grafeo_common::storage::ChunkMeta, usize)> = db
        .active_section_chunks(SectionType::LpgStore)
        .into_iter()
        .filter(|(meta, _)| !matches!(meta.kind, ChunkKind::Meta | ChunkKind::Stream))
        .map(|(meta, place)| (format!("{meta:?} at {place:?}"), (meta, 0)))
        .collect();
    assert!(!chunks.is_empty(), "{stage}: the image has data chunks");
    for part in db.store().unwrap().part_refs() {
        let name = format!(
            "{:?} {} group {} {}",
            part.graph, part.table, part.group, part.part
        );
        assert!(
            part.resident || !part.refs.is_empty(),
            "{stage}: {name} is on file with no chunk to read"
        );
        for (meta, place) in &part.refs {
            let key = format!("{meta:?} at {place:?}");
            let (_, count) = chunks
                .get_mut(&key)
                .unwrap_or_else(|| panic!("{stage}: {name} names {key}, no chunk of the image"));
            *count += 1;
        }
    }
    chunks
}

/// Every part's refs are chunks of the active image, and every data chunk of its LPG section
/// (every chunk but the metadata) belongs to exactly one part. A part without refs is in memory.
fn assert_parts_name_the_active_image(db: &GrafeoDB, stage: &str) {
    let chunks = chunk_owners(db, stage);
    let unowned: Vec<&String> = chunks
        .iter()
        .filter(|(_, (_, n))| *n != 1)
        .map(|(k, _)| k)
        .collect();
    assert_eq!(
        unowned,
        Vec::<&String>::new(),
        "{stage}: chunks not named by exactly one part: {unowned:?}"
    );
}

/// After a replay with no checkpoint since: every part's refs are chunks of the active image,
/// no chunk is named twice, and a chunk no part names lies in a node row group in `changed`,
/// whose parts the replay changed (a changed part names no chunk until a checkpoint).
fn assert_refs_after_a_replay(db: &GrafeoDB, stage: &str, changed: &[u64]) {
    use grafeo_common::storage::ChunkNamespace;

    let stray: Vec<String> = chunk_owners(db, stage)
        .into_iter()
        .filter(|(_, (meta, n))| {
            let in_changed_node_group = matches!(
                meta.namespace,
                ChunkNamespace::NodeStructure
                    | ChunkNamespace::NodeProperties
                    | ChunkNamespace::NodeLabels
                    | ChunkNamespace::OutgoingAdjacency
                    | ChunkNamespace::IncomingAdjacency
            ) && changed.contains(&(meta.row_start / 65_536));
            *n > 1 || (*n == 0 && !in_changed_node_group)
        })
        .map(|(key, (_, n))| format!("{key} named {n} times"))
        .collect();
    assert!(
        stray.is_empty(),
        "{stage}: chunks named twice, or unnamed outside a changed group: {stray:#?}"
    );
}

/// A commit after the last write, then a collect: the read horizon passes that write, so the
/// collect takes its old values and stamps, and the parts it changed are clean for the next
/// checkpoint (a write's own old value lives until a later commit). The commit goes to a graph
/// of its own, so the graphs the tests read keep their rows.
fn settle(db: &GrafeoDB) {
    db.execute("CREATE GRAPH IF NOT EXISTS settle").unwrap();
    db.execute("USE settle INSERT (:Tick)").unwrap();
    db.gc();
}

/// A strict expected failure: `body` must panic (the behavior `spec` names is not there yet,
/// `issue` tracks it); if it passes, the test fails so the mark is removed.
fn xfail(spec: &str, issue: &str, body: impl FnOnce()) {
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).is_err();
    assert!(
        failed,
        "XPASS: {spec} ({issue}) holds now; remove the xfail"
    );
}

/// After the open and after every kind of checkpoint, each part's refs move to the image the
/// checkpoint made active, and the parts read back from it.
#[test]
fn every_checkpoint_gives_each_part_the_new_images_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    assert_parts_name_the_active_image(&db, "after the open");
    let stages: &[(&str, &[&str])] = &[
        (
            "one column of the first group changed",
            &["MATCH (c:City {id: 20}) SET c.pop = 20.5"],
        ),
        (
            "labels and rows in the second group",
            &[
                "MATCH (c:City {id: 65700}) SET c:Capital",
                "UNWIND range(66001, 66100) AS i INSERT (:City {id: i, name: 'late'})",
            ],
        ),
        (
            "an edge and a delete across groups",
            &[
                "MATCH (a:City {id: 21}), (b:City {id: 65701}) INSERT (a)-[:ROUTE]->(b)",
                "MATCH (c:City {id: 22}) DETACH DELETE c",
            ],
        ),
        (
            "a named graph",
            &["USE branch INSERT (:City {id: 2, name: 'second'})"],
        ),
    ];
    for (stage, statements) in stages {
        db.store().unwrap().drop_clean_parts();
        for statement in *statements {
            session.execute(statement).unwrap();
        }
        // The stage's writes collected, so each part is clean and takes the new image's chunks.
        settle(&db);
        db.wal_checkpoint().unwrap();
        assert_parts_name_the_active_image(&db, stage);
        let before = dump(&session);
        db.store().unwrap().drop_clean_parts();
        assert_eq!(dump(&session), before, "{stage}: the parts read back");
        assert_parts_name_the_active_image(&db, &format!("{stage}, read back"));
    }
    drop(session);
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// A collect decides from the parts in memory
// ---------------------------------------------------------------------------

/// Whether node group `group` of the default graph has a part on file.
fn has_part_on_file(db: &GrafeoDB, group: u64) -> bool {
    db.store().unwrap().part_refs().iter().any(|part| {
        part.graph.is_none() && part.table == "nodes" && part.group == group && !part.resident
    })
}

/// The version bytes after each of `rounds` rounds of `statements`, each statement its own
/// commit and a collect after it, on a fixture opened at `path`: with every clean part dropped
/// first (`drop_parts`), so the writes meet groups with parts on file, or with every part in
/// memory.
fn version_bytes_by_round(
    path: &Path,
    drop_parts: bool,
    statements: &[&str],
    rounds: usize,
) -> Vec<usize> {
    let db = loaded(GrafeoDB::open(path).unwrap());
    if drop_parts {
        assert!(db.store().unwrap().drop_clean_parts() > 0);
    }
    let mut bytes = Vec::new();
    for _ in 0..rounds {
        for statement in statements {
            db.execute(statement).unwrap();
            db.gc();
        }
        bytes.push(db.memory_usage().mvcc.total_bytes);
    }
    if drop_parts {
        assert!(
            has_part_on_file(&db, 0),
            "the writes left a part of their group on file"
        );
    }
    db.close().unwrap();
    bytes
}

/// What each round adds to the version bytes, from the first round's.
fn growth(bytes: &[usize]) -> Vec<isize> {
    bytes
        .iter()
        .map(|&b| b.cast_signed() - bytes[0].cast_signed())
        .collect()
}

/// Updates to one row over many commits, with a collect after each, keep one version of it,
/// whatever of its group is on file: the kept values go, and the version bytes stay flat. The
/// same for a label added and removed, and for the stamps of rows created and deleted.
#[test]
fn chains_and_stamps_stay_bounded_with_parts_on_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    for (what, statements, flat) in [
        (
            "a value",
            &["MATCH (c:City {id: 20}) SET c.pop = c.pop + 1.0"][..],
            true,
        ),
        (
            "a label",
            &[
                "MATCH (c:City {id: 20}) SET c:Capital",
                "MATCH (c:City {id: 20}) REMOVE c:Capital",
            ][..],
            true,
        ),
        (
            "stamps",
            &["INSERT (:Marker {at: 1})", "MATCH (m:Marker) DELETE m"][..],
            false,
        ),
    ] {
        let dropped = version_bytes_by_round(&path, true, statements, 12);
        let resident = version_bytes_by_round(&path, false, statements, 12);
        assert_eq!(
            growth(&dropped),
            growth(&resident),
            "{what}: grows as with every part in memory"
        );
        if flat {
            assert!(
                growth(&dropped).iter().all(|&g| g == 0),
                "{what}: one version kept: {dropped:?}"
            );
        }
    }
}

/// An unindexed label's write in a group whose `name` chunks are on file: the collect takes its
/// chain without loading them, since no version it drops gave the node the label of the index on
/// `City.name`, and that index stays exact. A `City` label added to a person and removed again
/// leaves it once collected.
#[test]
fn a_label_chain_goes_without_the_columns_of_other_label_indexes() {
    use grafeo_common::types::{NodeId, Value};

    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    let id_of = |query: &str| {
        let Value::Int64(id) = db.execute(query).unwrap().rows()[0][0] else {
            panic!("{query}: a node id");
        };
        NodeId::new(u64::try_from(id).unwrap())
    };
    let city = id_of("MATCH (c:City {id: 21}) RETURN id(c) AS n");
    let gus = id_of("MATCH (p:Person {name: 'Gus'}) RETURN id(p) AS n");
    let holds = |name: &str| store.label_index_holds("City", "name", &Value::from(name));
    // The first lookup after the open builds the index.
    db.execute("MATCH (c:City {name: 'city 21'}) RETURN c.id")
        .unwrap();
    assert_eq!(holds("city 21"), Some(vec![city]));

    assert!(store.drop_clean_parts() > 0);
    assert!(db.add_node_label(city, "Marked").unwrap());
    let fetched = store.residency_counts().chunks_fetched;
    settle(&db);
    assert_eq!(
        store.residency_counts().chunks_fetched,
        fetched,
        "the collect loaded nothing"
    );
    assert!(
        store.drop_clean_parts() > 0,
        "the chain went, so the group's parts drop again"
    );
    assert_eq!(holds("city 21"), Some(vec![city]), "the index stays exact");

    assert!(db.add_node_label(gus, "City").unwrap());
    assert_eq!(holds("Gus"), Some(vec![gus]), "a City named Gus is indexed");
    settle(&db);
    assert!(db.remove_node_label(gus, "City").unwrap());
    settle(&db);
    assert_eq!(
        holds("Gus"),
        Some(Vec::new()),
        "the label's removal, collected, unindexes it"
    );
    drop(store);
    db.close().unwrap();
}

/// A delete after a lazy open loads every part of its group, and a group with a listed vector
/// keeps its parts, so the row a collect takes out never waits for a load (the collect would
/// keep it listed until its group is in memory). The row goes, every read, count, index lookup
/// and expand answers as with every part in memory, and so does what `compact()` leaves in the
/// file.
#[test]
fn a_deleted_row_goes_as_with_every_part_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let delete = "MATCH (c:City {id: 65999}) DETACH DELETE c";
    let oracle_path = copy_of(&fixture, &dir.path().join("oracle.grafeo"));
    let mut oracle = loaded(GrafeoDB::open(&oracle_path).unwrap());
    oracle.execute(delete).unwrap();
    oracle.gc();
    let oracle_session = oracle.session();

    let path = copy_of(&fixture, &dir.path().join("dropped.grafeo"));
    let mut db = loaded(GrafeoDB::open(&path).unwrap());
    let store = db.store().unwrap();
    assert!(store.drop_clean_parts() > 0);
    db.execute(delete).unwrap();
    assert!(!has_part_on_file(&db, 1), "the delete loaded its group");
    store.drop_clean_parts();
    assert!(
        !has_part_on_file(&db, 1),
        "the listed group keeps its parts"
    );
    db.gc();
    {
        let session = db.session();
        for (language, statement) in READS {
            store.drop_clean_parts();
            assert_eq!(
                outcome(&session, language, statement),
                outcome(&oracle_session, language, statement),
                "{statement}"
            );
        }
        assert_eq!(dump(&session), dump(&oracle_session), "the store");
    }
    drop(store);
    drop(oracle_session);
    oracle.compact().unwrap();
    oracle.close().unwrap();
    db.compact().unwrap();
    db.close().unwrap();
    // The deleted name's copies in a compacted file, as with every part in memory.
    let copies = |path: &Path| {
        let needle = b"city 65999";
        std::fs::read(path)
            .unwrap()
            .windows(needle.len())
            .filter(|window| *window == needle)
            .count()
    };
    assert_eq!(
        copies(&path),
        copies(&oracle_path),
        "compact() as with every part in memory"
    );
}

/// How the database goes on after a checkpoint fails at a point.
#[cfg(feature = "testing-crash-injection")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterFailure {
    /// A point of the checkpoint's own writing: the next checkpoint runs in the same process.
    Retried,
    /// A point of the WAL: it takes no more writes, as documented, until the database reopens.
    Reopened,
    /// A point between the header's write and its sync: the file takes no more checkpoints
    /// until the database reopens, and the WAL goes on taking writes.
    CheckpointsRefused,
    /// The cut of the file after the new image: the checkpoint succeeds, and the next one cuts.
    Absorbed,
}

/// Every failure point a checkpoint reaches, with how the database goes on after it. A point
/// that is not listed fails the test: a new one picks its kind here.
#[cfg(feature = "testing-crash-injection")]
const CHECKPOINT_FAILURE_POINTS: &[(&str, AfterFailure)] = &[
    ("checkpoint:after_chunks", AfterFailure::Retried),
    ("checkpoint:after_data_sync", AfterFailure::Retried),
    ("checkpoint:after_header", AfterFailure::CheckpointsRefused),
    ("checkpoint:header_sync", AfterFailure::CheckpointsRefused),
    // The image could not be read back: no part is remapped, as at a header sync's failure.
    ("checkpoint:read_back", AfterFailure::CheckpointsRefused),
    ("checkpoint:before_trim", AfterFailure::Absorbed),
    ("checkpoint:trim", AfterFailure::Absorbed),
    // Fails before the frame or header reaches the file: the WAL takes the next write.
    ("wal:write", AfterFailure::Retried),
    ("wal:sync", AfterFailure::Reopened),
    ("wal:dir_sync", AfterFailure::Reopened),
    ("wal:truncate", AfterFailure::Reopened),
    ("wal:remove_segment", AfterFailure::Absorbed),
];

/// After a checkpoint fails at any of its points, the database goes on as that point's kind
/// says: after a failure of the checkpoint's own writing, the next checkpoint writes again the
/// groups the failed one held, and each part names a chunk of the image it made active; after a
/// failure of the WAL, the next write is refused with the WAL's error, and a reopen checkpoints
/// to a new image with every committed change there. Each point runs on a fresh copy of the
/// fixture with its parts dropped and a change in a dropped group.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_checkpoint_after_a_failed_one_names_the_new_image() {
    use grafeo_common::testing::crash::{fired_failure, with_failure_at};

    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let mut kinds_met = Vec::new();
    let mut ran_through = false;
    for count in 1..=64u64 {
        let path = copy_of(
            &fixture,
            &dir.path().join(format!("failure-{count}.grafeo")),
        );
        let db = GrafeoDB::open(&path).unwrap();
        let session = db.session();
        db.store().unwrap().drop_clean_parts();
        session
            .execute("MATCH (c:City {id: 30}) SET c.pop = 30.5")
            .unwrap();
        session
            .execute(&format!("INSERT (:Marker {{point: {count}}})"))
            .unwrap();
        let committed = dump(&session);
        let failed = with_failure_at(count, || db.wal_checkpoint());
        let Some(point) = fired_failure() else {
            // Past the last point: the checkpoint ran through.
            failed.unwrap();
            drop(session);
            db.close().unwrap();
            ran_through = true;
            break;
        };
        let stage = format!("failure at {point} (count {count})");
        let kind = CHECKPOINT_FAILURE_POINTS
            .iter()
            .find(|(name, _)| point.contains(name))
            .map_or_else(
                || panic!("{stage}: a point not in CHECKPOINT_FAILURE_POINTS"),
                |(_, kind)| *kind,
            );
        assert_eq!(
            failed.is_err(),
            kind != AfterFailure::Absorbed,
            "{stage}: the checkpoint reports it unless it absorbs it"
        );
        kinds_met.push(kind);
        match kind {
            AfterFailure::Retried | AfterFailure::Absorbed => {
                // The change and the marker collected, so every part takes the new chunks.
                settle(&db);
                db.wal_checkpoint().unwrap();
                assert_parts_name_the_active_image(&db, &stage);
                db.store().unwrap().drop_clean_parts();
                assert_eq!(dump(&session), committed, "{stage}: read back");
                drop(session);
                db.close().unwrap();
            }
            AfterFailure::Reopened | AfterFailure::CheckpointsRefused => {
                if kind == AfterFailure::Reopened {
                    assert!(
                        session.execute("INSERT (:Marker {point: 0})").is_err(),
                        "{stage}: the WAL refuses the next write"
                    );
                } else {
                    assert!(
                        db.wal_checkpoint().is_err(),
                        "{stage}: the file refuses the next checkpoint"
                    );
                }
                drop(session);
                drop(db);
                let db = GrafeoDB::open(&path).unwrap();
                // The replayed changes collected, so every part takes the new chunks.
                settle(&db);
                db.wal_checkpoint().unwrap();
                assert_parts_name_the_active_image(&db, &format!("{stage}, reopened"));
                let session = db.session();
                assert_eq!(dump(&session), committed, "{stage}: reopened");
                db.store().unwrap().drop_clean_parts();
                assert_eq!(dump(&session), committed, "{stage}: reopened, read back");
                drop(session);
                db.close().unwrap();
            }
        }
    }
    assert!(
        ran_through,
        "the sweep ended on a count that injected nothing: {kinds_met:?}"
    );
    for kind in [
        AfterFailure::Retried,
        AfterFailure::Reopened,
        AfterFailure::CheckpointsRefused,
        AfterFailure::Absorbed,
    ] {
        assert!(
            kinds_met.contains(&kind),
            "the sweep met every kind of point, {kind:?} too: {kinds_met:?}"
        );
    }
}

/// A checkpoint whose image cannot be read back after its header's sync leaves every part as it
/// was: it fails naming the read-back, no part changes its refs, parts dropped to the file read
/// back from the chunks they knew, the next checkpoint is refused, and after a reopen every
/// committed change is there and every part names the active image.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_checkpoint_whose_image_cannot_be_read_back_leaves_every_part_as_it_was() {
    use grafeo_common::testing::crash::with_failure_at_point;

    let refs = |db: &GrafeoDB| -> Vec<String> {
        let mut refs: Vec<String> = db
            .store()
            .unwrap()
            .part_refs()
            .into_iter()
            .map(|part| {
                format!(
                    "{:?} {} group {} {}: {:?}",
                    part.graph, part.table, part.group, part.part, part.refs
                )
            })
            .collect();
        refs.sort();
        refs
    };
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    db.store().unwrap().drop_clean_parts();
    session
        .execute("MATCH (c:City {id: 30}) SET c.pop = 30.5")
        .unwrap();
    let committed = dump(&session);
    settle(&db);
    let before = refs(&db);

    let failed = with_failure_at_point("checkpoint:read_back", || db.wal_checkpoint());
    let error = failed.expect_err("the injected failure");
    assert!(error.to_string().contains("read back"), "{error}");
    assert_eq!(refs(&db), before, "no part changed its refs");
    db.store().unwrap().drop_every_part();
    assert_eq!(
        dump(&session),
        committed,
        "read back from the chunks they knew"
    );
    assert!(
        db.wal_checkpoint().is_err(),
        "the next checkpoint is refused"
    );

    drop(session);
    drop(db);
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(dump(&db.session()), committed, "after the reopen");
    assert_parts_name_the_active_image(&db, "after the reopen");
    db.close().unwrap();
}

/// A publish that misses the second graph after the first took the new image (#713): the
/// default graph's parts take the new image's chunks, the named graph's image lacks its parts on
/// file, so the checkpoint fails naming it and that graph keeps the chunks it knew. Reads of both
/// graphs equal the committed dump before a reopen, the next checkpoint is refused, and after the
/// reopen every part names the active image.
#[test]
fn a_publish_missing_the_second_graph_leaves_both_graphs_readable() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    let store = db.store().unwrap();
    let branch = store
        .part_refs()
        .into_iter()
        .find(|part| part.graph.as_deref() == Some("branch") && !part.refs.is_empty())
        .map(|part| part.refs[0].0.graph_id)
        .expect("the named graph has parts on file");
    assert_ne!(branch, 0, "the named graph is not the default one");
    // A change in the default graph only, so the checkpoint has one to write.
    session
        .execute("MATCH (c:City {id: 30}) SET c.pop = 30.5")
        .unwrap();
    let committed = dump(&session);
    settle(&db);
    store.drop_every_part();

    grafeo_common::testing::residency::hide_from_next_publish(branch);
    let error = db.wal_checkpoint().expect_err("the publish refuses");
    let message = error.to_string();
    assert!(
        message.contains("holds no chunks") && message.contains(&format!("graph {branch}")),
        "names the graph and the part: {message}"
    );
    store.drop_every_part();
    assert_eq!(dump(&session), committed, "both graphs read back");
    assert!(
        db.wal_checkpoint().is_err(),
        "the next checkpoint is refused"
    );

    drop(store);
    drop(session);
    drop(db);
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(dump(&db.session()), committed, "after the reopen");
    assert_parts_name_the_active_image(&db, "after the reopen");
    db.close().unwrap();
}

#[cfg(feature = "testing-crash-injection")]
mod crash {
    use super::*;

    const PATH_VAR: &str = "GRAFEO_LAZY_PARTS_CRASH_PATH";
    const POINT_VAR: &str = "GRAFEO_LAZY_PARTS_CRASH_POINT";
    /// The child's exit code when the checkpoint completed before the crash point.
    const COMPLETED: i32 = 10;

    /// The writes the child makes before its checkpoint, on parts it dropped.
    const CHANGES: &[&str] = &[
        "MATCH (c:City {id: 12}) SET c.pop = 12.5",
        "MATCH (c:City {id: 65650}) SET c:Capital",
        "INSERT (:City {id: 66002, name: 'city 66002'})",
    ];

    /// Opens the database at `GRAFEO_LAZY_PARTS_CRASH_PATH`, drops its clean parts, writes
    /// `CHANGES`, and checkpoints with every clean part dropped again at each crash point,
    /// crashing at point `GRAFEO_LAZY_PARTS_CRASH_POINT`: the process exits there with the
    /// database open (exit code 0), or with `COMPLETED` when the checkpoint finished first.
    #[test]
    fn crash_child() {
        let Some(path) = std::env::var_os(PATH_VAR) else {
            return;
        };
        let point: u64 = std::env::var(POINT_VAR).unwrap().parse().unwrap();
        let db = GrafeoDB::open(PathBuf::from(path)).unwrap();
        let store = db.store().unwrap();
        store.drop_clean_parts();
        for change in CHANGES {
            db.execute(change).unwrap();
        }
        std::panic::set_hook(Box::new(|info| {
            eprintln!("{info}");
            std::process::exit(0);
        }));
        let at_points = Arc::clone(&store);
        let _hook = grafeo_common::testing::crash::at_each_point(move |_point| {
            at_points.drop_clean_parts();
        });
        grafeo_common::testing::crash::enable_crash_at(point);
        db.wal_checkpoint().unwrap();
        grafeo_common::testing::crash::disable_crash();
        std::process::exit(COMPLETED);
    }

    /// A crash at every point of a checkpoint whose gathers meet parts on file reopens to the
    /// committed data, whose every part reads back from the image the reopen found.
    #[test]
    fn a_crash_at_any_point_of_a_checkpoint_with_parts_on_file_reopens_committed() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = fixture(dir.path());
        let expected = {
            let path = copy_of(&fixture, &dir.path().join("expected.grafeo"));
            let db = GrafeoDB::open(&path).unwrap();
            for change in CHANGES {
                db.execute(change).unwrap();
            }
            let expected = dump(&db.session());
            db.close().unwrap();
            expected
        };
        let mut crashed = 0;
        for point in 1..=64u64 {
            let path = copy_of(&fixture, &dir.path().join(format!("crash-{point}.grafeo")));
            let status = grafeo_common::testing::child_process::run(
                grafeo_common::child_test!("crash_child")
                    .env(PATH_VAR, &path)
                    .env(POINT_VAR, point.to_string()),
            )
            .unwrap();
            match status.code() {
                Some(0) => crashed += 1,
                Some(COMPLETED) => break,
                other => panic!("crash point {point}: the child failed with {other:?}"),
            }
            let db = GrafeoDB::open(&path).unwrap();
            // `CHANGES` touch both node groups; the replay leaves their changed parts unnamed.
            assert_refs_after_a_replay(&db, &format!("crash point {point}, replayed"), &[0, 1]);
            let session = db.session();
            assert_eq!(dump(&session), expected, "crash point {point}");
            db.store().unwrap().drop_clean_parts();
            assert_eq!(dump(&session), expected, "crash point {point}: read back");
            // The replayed changes collected, so the checkpoint gives every part its chunks.
            settle(&db);
            db.wal_checkpoint().unwrap();
            assert_parts_name_the_active_image(&db, &format!("crash point {point}"));
            drop(session);
            db.close().unwrap();
        }
        assert!(
            crashed >= 4,
            "the checkpoint passed {crashed} crash points: fewer than the file manager has"
        );
    }
}

/// A degree over edges in two edge row groups, with a deleted edge in each, counts the same with
/// every part on file: each group's versions load when the count reaches its first edge.
#[test]
fn a_degree_across_two_edge_groups_counts_the_same_with_its_parts_on_file() {
    use grafeo_common::types::{NodeId, ReadView};
    use grafeo_core::graph::{Direction, GraphStore};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("degree.grafeo");
    let single = |db: &GrafeoDB, query: &str| -> i64 {
        match db.execute(query).unwrap().rows()[0][0] {
            grafeo_common::types::Value::Int64(n) => n,
            ref other => panic!("{query}: {other:?}"),
        }
    };
    let db = GrafeoDB::open(&path).unwrap();
    db.execute("INSERT (:Hub {name: 'Pied Piper'})").unwrap();
    db.execute("MATCH (h:Hub) UNWIND range(1, 65600) AS i INSERT (:Leaf {i: i})-[:IN]->(h)")
        .unwrap();
    let last = single(&db, "MATCH (:Leaf {i: 65600})-[r:IN]->() RETURN id(r)");
    assert!(last >= 65_536, "the last edge is in the second edge group");
    db.execute("MATCH (l:Leaf)-[r:IN]->() WHERE l.i % 1000 = 7 OR l.i = 65600 DELETE r")
        .unwrap();
    let hub = single(&db, "MATCH (h:Hub) RETURN id(h)");
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    let degree = || {
        store
            .degree(
                NodeId::new(u64::try_from(hub).unwrap()),
                Direction::Incoming,
                ReadView::latest(),
            )
            .unwrap()
    };
    let resident = degree();
    assert_eq!(resident, 65_600 - 66 - 1);
    assert!(store.drop_every_part() > 0, "the parts go to the file");
    let before = store.residency_counts();
    assert_eq!(degree(), resident);
    assert!(
        store.residency_counts().parts_loaded >= before.parts_loaded + 2,
        "both edge groups' versions load"
    );
    drop(store);
    db.close().unwrap();
}

/// A query's rows, as text.
fn rows_of(db: &GrafeoDB, query: &str) -> String {
    format!("{:?}", db.execute(query).unwrap().rows())
}

/// Whether every column part of node group `group` of the default graph is on file.
fn columns_on_file(db: &GrafeoDB, group: u64) -> bool {
    let parts = db.store().unwrap().part_refs();
    let columns: Vec<_> = parts
        .iter()
        .filter(|part| {
            part.graph.is_none()
                && part.table == "nodes"
                && part.group == group
                && part.part.starts_with("column ")
        })
        .collect();
    !columns.is_empty() && columns.iter().all(|part| !part.resident)
}

/// A file of a hundred cities with a label index on their names, written and closed.
fn named_cities(path: &Path) {
    let db = GrafeoDB::open(path).unwrap();
    db.execute("CREATE INDEX city_name FOR (c:City) ON (c.name)")
        .unwrap();
    db.execute(
        "UNWIND range(1, 100) AS i INSERT (:City {id: i, name: 'Amsterdam ' || CAST(i AS STRING)})",
    )
    .unwrap();
    db.close().unwrap();
}

/// A create whose properties leave out a key a label index covers loads, before it writes, the
/// column its index maintenance reads, so it succeeds with that column on file and the store
/// equals one built in memory.
#[test]
fn a_create_without_an_indexed_key_loads_the_indexed_column_first() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("create.grafeo");
    named_cities(&path);
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    store.drop_clean_parts();
    assert!(columns_on_file(&db, 0), "the group's columns are on file");
    db.execute("INSERT (:City {id: 101})").unwrap();
    assert_eq!(
        rows_of(&db, "MATCH (c:City {id: 101}) RETURN c.id AS id"),
        "[[Int64(101)]]"
    );
    assert_eq!(
        rows_of(
            &db,
            "MATCH (c:City {name: 'Amsterdam 7'}) RETURN c.id AS id"
        ),
        "[[Int64(7)]]"
    );
    store.reload_and_compare();
    drop(store);
    db.close().unwrap();
}

/// A pending label write keeps every part of its group in memory through a drop of clean
/// parts, so its rollback, which brings every label index in line, meets no part on file and
/// leaves the labels and the index as they were.
#[test]
fn a_pending_label_write_keeps_its_group_in_memory_for_the_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("undo.grafeo");
    named_cities(&path);
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    let labels = "MATCH (c:City {id: 7}) RETURN labels(c) AS l";
    let by_name = "MATCH (c:City {name: 'Amsterdam 7'}) RETURN c.id AS id";
    let (labels_before, found_before) = (rows_of(&db, labels), rows_of(&db, by_name));
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .execute("MATCH (c:City {id: 7}) SET c:Capital")
        .unwrap();
    store.drop_clean_parts();
    let parts: Vec<(String, bool)> = store
        .part_refs()
        .into_iter()
        .filter(|part| part.graph.is_none() && part.table == "nodes" && part.group == 0)
        .map(|part| (part.part, part.resident))
        .collect();
    assert!(
        parts.iter().all(|(_, resident)| *resident),
        "the group stays in memory: {parts:?}"
    );
    session.rollback().unwrap();
    assert_eq!(rows_of(&db, labels), labels_before);
    assert_eq!(rows_of(&db, by_name), found_before);
    store.reload_and_compare();
    drop(session);
    drop(store);
    db.close().unwrap();
}

/// A rollback takes a new node and a new edge out of row groups whose other parts are on file, and
/// reads none of them: after a lazy open, and after a checkpoint and a drop beside a commit that
/// gave the same groups later rows with other properties.
#[test]
fn a_rollback_of_new_rows_reads_no_part_of_their_groups() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    for beside in [false, true] {
        let path = copy_of(&path, &dir.path().join(format!("{beside}.grafeo")));
        let db = GrafeoDB::open(&path).unwrap();
        let store = db.store().unwrap();
        let mut writer = db.session();
        writer.begin_transaction().unwrap();
        for statement in [
            "INSERT (:City {id: 70001})",
            "UNWIND range(70002, 70300) AS i INSERT (:City {id: i})",
            "INSERT (:Person {name: 'Hans'})-[:KNOWS {since: 2024}]->(:Person {name: 'Beatrix'})",
        ] {
            writer.execute(statement).unwrap();
        }
        if beside {
            db.execute(
                "INSERT (:City {id: 80001, name: 'Prague', pop: 1.5, tag: 'even', note: 'n'}), \
                 (:Person {name: 'Harm', age: 50})-[:KNOWS {km: 3}]->(:Person {name: 'Lucas'})",
            )
            .unwrap();
            db.wal_checkpoint().unwrap();
            store.drop_clean_parts();
        }
        let fetched = store.residency_counts().chunks_fetched;
        writer.rollback().unwrap();
        assert_eq!(
            store.residency_counts().chunks_fetched,
            fetched,
            "beside a commit: {beside}"
        );
        drop(writer);
        assert_account_matches_walk(&db, &format!("beside a commit: {beside}"));
        let got = dump(&db.session());
        for gone in ["Hans", "Beatrix", "70001", "70300"] {
            assert!(!got.contains(gone), "{gone}, beside a commit: {beside}");
        }
        assert_eq!(got.contains("Prague"), beside);
        drop(store);
        db.close().unwrap();
        let reopened = GrafeoDB::open_in_memory(&path).unwrap();
        assert_eq!(dump(&reopened.session()), got, "beside a commit: {beside}");
    }
}

/// A checkpoint after a collect that only settled a vector of a group that keeps history (its
/// LPG state unchanged) leaves every part naming the active image, and the group reads back from
/// the file now and at an earlier epoch.
#[cfg(feature = "vector-index")]
#[test]
fn a_checkpoint_after_a_settle_alone_keeps_the_history_groups_chunks() {
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settle.grafeo");
    let db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 3 METRIC 'euclidean'")
        .unwrap();
    db.execute(
        "UNWIND range(1, 50) AS i INSERT (:Doc {n: i, emb: vector([CAST(i AS FLOAT), 1.0, 2.0])})",
    )
    .unwrap();
    let epoch = db.current_epoch();
    let query = "MATCH (d:Doc) RETURN d.n AS n ORDER BY n";
    let then = rows_of(&db, query);
    db.execute("MATCH (d:Doc) WHERE d.n % 2 = 0 SET d.n = d.n + 100")
        .unwrap();
    db.wal_checkpoint().unwrap();
    // A reader holds the horizon, so the vector written next is still unsettled at the
    // checkpoint after it.
    let mut reader = db.session();
    reader.begin_transaction().unwrap();
    reader.execute("MATCH (d:Doc) RETURN count(d)").unwrap();
    db.execute("MATCH (d:Doc {n: 1}) SET d.emb = vector([9.0, 9.0, 9.0])")
        .unwrap();
    db.wal_checkpoint().unwrap();
    assert_parts_name_the_active_image(&db, "after the vector's checkpoint");
    reader.commit().unwrap();
    let store = db.store().unwrap();
    db.gc();
    let now = rows_of(&db, query);
    assert_eq!(
        format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows()),
        then,
        "in memory, the old state"
    );
    db.wal_checkpoint().unwrap();
    assert_parts_name_the_active_image(&db, "after the settle's checkpoint");
    store.drop_every_part();
    assert_eq!(
        format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows()),
        then
    );
    store.drop_every_part();
    assert_eq!(rows_of(&db, query), now);
    drop(reader);
    drop(store);
    db.close().unwrap();
}

/// A history chunk that runs across the two store groups (only test caps cut one) reads back
/// when one of the groups loads whole: the reload takes that group's rows of the chunk alone.
#[test]
fn a_history_chunk_across_two_store_groups_reads_back_with_its_group() {
    use grafeo_common::storage::ChunkCaps;
    use grafeo_common::testing::chunk_caps::with_chunk_caps;
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history-crossing.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    let caps = ChunkCaps {
        max_rows: 3_000,
        ..ChunkCaps::DEFAULT
    };
    let query = "MATCH (c:City) WHERE c.id > 64000 RETURN sum(c.pop) AS s";
    let (epoch, then) = with_chunk_caps(caps, || {
        let db = open();
        db.execute("UNWIND range(1, 66000) AS i INSERT (:City {id: i, pop: i})")
            .unwrap();
        let epoch = db.current_epoch();
        let then = rows_of(&db, query);
        db.execute("MATCH (c:City) WHERE c.id > 64000 SET c.pop = 0")
            .unwrap();
        db.close().unwrap();
        (epoch, then)
    });
    let db = open();
    let crossing = db
        .active_section_chunks(SectionType::LpgStore)
        .into_iter()
        .filter(|(meta, _)| {
            meta.kind == ChunkKind::History
                && meta.row_start / STORE_GROUP_ROWS
                    != (meta.row_start + u64::from(meta.row_count) - 1) / STORE_GROUP_ROWS
        })
        .count();
    assert!(
        crossing > 0,
        "the caps cut a history chunk across the groups"
    );
    let now = rows_of(&db, query);
    assert_eq!(
        format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows()),
        then,
        "in memory, the old state"
    );
    let store = db.store().unwrap();
    store.drop_every_part();
    assert_eq!(
        format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows()),
        then
    );
    store.drop_every_part();
    assert_eq!(rows_of(&db, query), now);
    drop(store);
    db.close().unwrap();
}

/// Every read of a group that holds history and loads whole gives at an old epoch with the group
/// on file what it gives with the group in memory: range folds, filters, lookups, label scans.
#[test]
fn every_read_at_an_old_epoch_is_the_same_with_a_whole_group_on_file() {
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history-whole.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    let queries = [
        "MATCH (c:City) WHERE c.id > 1500 RETURN sum(c.pop) AS s",
        "MATCH (c:City) WHERE c.id > 1500 RETURN count(c) AS n, min(c.pop) AS lo",
        "MATCH (c:City) WHERE c.pop > 1900 RETURN count(c) AS n",
        "MATCH (c:City) RETURN count(c) AS n, sum(c.pop) AS s",
        "MATCH (c:City {id: 1600}) RETURN c.pop AS p",
        "MATCH (c:City) WHERE c.id >= 1998 RETURN c.id AS id, c.pop AS p ORDER BY id",
    ];
    let (epoch, then) = {
        let db = open();
        db.execute("UNWIND range(1, 2000) AS i INSERT (:City {id: i, pop: i})")
            .unwrap();
        let epoch = db.current_epoch();
        let then: Vec<String> = queries.iter().map(|query| rows_of(&db, query)).collect();
        db.execute("MATCH (c:City) WHERE c.id > 1500 SET c.pop = 0")
            .unwrap();
        db.close().unwrap();
        (epoch, then)
    };
    let db = open();
    let store = db.store().unwrap();
    for (query, then) in queries.iter().zip(&then) {
        let read = || format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows());
        assert_eq!(&read(), then, "{query}");
        assert!(
            store.drop_every_part() > 0,
            "{query}: the parts go to the file"
        );
        assert_eq!(&read(), then, "{query}, on file");
    }
    drop(store);
    db.close().unwrap();
}

/// A write while a checkpoint writes a group's history for the first time (the image before kept
/// none) leaves no part of the group naming a chunk of the image before it, and the group reads
/// back from the file now and at an earlier epoch.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_write_during_a_groups_first_history_checkpoint_leaves_no_older_chunk_named() {
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history-first.grafeo");
    {
        let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
        db.execute("UNWIND range(1, 100) AS i INSERT (:City {id: i, pop: i})")
            .unwrap();
        db.execute(
            "MATCH (a:City), (b:City) WHERE b.id = a.id + 1 INSERT (a)-[:ROAD {km: a.id}]->(b)",
        )
        .unwrap();
        db.close().unwrap();
    }
    let db = Arc::new(
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap(),
    );
    let queries = [
        "MATCH (c:City) RETURN count(c) AS n, sum(c.pop) AS s",
        "MATCH (a:City)-[r:ROAD]->(b:City) RETURN count(r) AS n, sum(r.km) AS s, sum(b.id) AS t",
        "MATCH (a:City)<-[r:ROAD]-(b:City) WHERE a.id > 90 RETURN a.id AS a, b.id AS b ORDER BY a",
    ];
    let epoch = db.current_epoch();
    let then: Vec<String> = queries.iter().map(|query| rows_of(&db, query)).collect();
    db.execute("UNWIND range(101, 120) AS i INSERT (:City {id: i, pop: i})")
        .unwrap();
    db.execute("MATCH (a:City {id: 100}), (b:City {id: 101}) INSERT (a)-[:ROAD {km: 100}]->(b)")
        .unwrap();
    db.execute("MATCH (c:City) WHERE c.id > 50 SET c.pop = 0")
        .unwrap();
    db.execute("MATCH ()-[r:ROAD]->() WHERE r.km > 50 SET r.km = 0")
        .unwrap();
    let hook_db = Arc::clone(&db);
    grafeo_common::testing::commit_hook::during_next_checkpoint_write(move || {
        std::thread::spawn(move || {
            hook_db
                .execute("MATCH (c:City {id: 1})-[r:ROAD]->() SET c.pop = 7, r.km = 7")
                .map(drop)
                .map_err(|error| error.to_string())
        })
        .join()
        .unwrap()
        .unwrap();
    });
    db.wal_checkpoint().unwrap();
    chunk_owners(&db, "after the checkpoint that first wrote the history");
    db.gc();
    let store = db.store().unwrap();
    for (query, then) in queries.iter().zip(&then) {
        let now = rows_of(&db, query);
        store.drop_every_part();
        assert_eq!(rows_of(&db, query), now, "{query}");
        store.drop_every_part();
        assert_eq!(
            &format!("{:?}", db.execute_at_epoch(query, epoch).unwrap().rows()),
            then,
            "{query}, at the old epoch"
        );
    }
    drop(store);
    db.close().unwrap();
}

/// Where a load is overtaken: after its fetch, before its install, or in its fetch, which fails.
#[derive(Debug, Clone, Copy)]
enum Overtaken {
    BeforeInstall,
    InFetch,
}

/// Runs `hook` once, `at` the load this thread does after `skipped` others.
fn overtake_load(at: Overtaken, skipped: usize, hook: impl FnOnce() + 'static) {
    use grafeo_common::testing::residency::{before_next_install, instead_of_next_fetch};

    match (at, skipped) {
        (Overtaken::BeforeInstall, 0) => before_next_install(hook),
        (Overtaken::BeforeInstall, _) => {
            before_next_install(move || overtake_load(at, skipped - 1, hook));
        }
        // A hook in a fetch fails it, so the fetches before are let through by place, not by hook.
        (Overtaken::InFetch, _) => instead_of_next_fetch(skipped, hook),
    }
}

/// Lets go of an [`overtake_load`] hook no load reached, and of the database it holds.
fn disarm_overtake() {
    use grafeo_common::testing::residency::{
        before_next_install, instead_of_next_fetch, run_before_install, run_instead_of_fetch,
    };

    before_next_install(|| ());
    run_before_install();
    instead_of_next_fetch(0, || ());
    assert!(run_instead_of_fetch().is_err());
}

/// A load that the first checkpoint with its group's history overtakes, with the group dropped to
/// the file after it, reads the group as one.
#[test]
fn a_load_overtaken_by_a_groups_first_history_reads_the_group_whole() {
    every_overtaken_load_reads_the_rows(&[]);
}

/// The same for a group the file holds history of already: the overtaken load is the one of the
/// whole group, which the checkpoint moved.
#[test]
fn a_whole_load_overtaken_by_a_checkpoint_loads_again() {
    every_overtaken_load_reads_the_rows(&[
        "MATCH (c:City) WHERE c.id > 80 SET c.pop = 1",
        "MATCH ()-[r:ROAD]->() WHERE r.km > 80 SET r.km = 1",
    ]);
}

/// Writes `history` to a file and has a checkpoint overtake a load of it, at every load of every
/// query, between the fetch and the install and in a fetch that fails: the read it runs for gives
/// what it gives undisturbed, and nothing of the group goes missing, then, after the next
/// checkpoint and after a reopen.
fn every_overtaken_load_reads_the_rows(history: &[&str]) {
    use grafeo_engine::config::{Config, HistoryRetention};
    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("first-history.grafeo");
    {
        let db = GrafeoDB::open(&path).unwrap();
        for statement in [
            "UNWIND range(1, 100) AS i INSERT (:City {id: i, pop: i})",
            "MATCH (c:City) WHERE c.id % 4 = 0 SET c:Port",
            "MATCH (a:City), (b:City) WHERE b.id = a.id + 1 INSERT (a)-[:ROAD {km: a.id}]->(b)",
        ] {
            db.execute(statement).unwrap();
        }
        db.close().unwrap();
    }
    let open = |path: &Path| {
        GrafeoDB::with_config(
            Config::persistent(path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    if !history.is_empty() {
        let db = open(&path);
        for write in history {
            db.execute(write).unwrap();
        }
        db.close().unwrap();
    }
    let queries = [
        "MATCH (c:City) RETURN count(c) AS n, sum(c.pop) AS s",
        "MATCH (c:Port) RETURN c.id AS id, labels(c) AS l ORDER BY id",
        "MATCH (a:City {id: 60})-[r:ROAD]->(b:City) RETURN b.id AS b, r.km AS km",
        "MATCH (a:City {id: 60})<-[r:ROAD]-(b:City) RETURN b.id AS b, r.km AS km",
        "MATCH ()-[r:ROAD]->() RETURN count(r) AS n, sum(r.km) AS s",
    ];
    let writes = [
        "MATCH (c:City) WHERE c.id > 50 SET c.pop = 0",
        "MATCH (c:City) WHERE c.id % 8 = 0 REMOVE c:Port",
        "MATCH ()-[r:ROAD]->() WHERE r.km > 50 SET r.km = 0",
    ];
    // What each query gives before and after the writes, with every part in memory.
    let (then, now) = {
        let db = loaded(open(&copy_of(&path, &dir.path().join("oracle.grafeo"))));
        let all = || queries.map(|query| rows_of(&db, query));
        let then = all();
        for write in writes {
            db.execute(write).unwrap();
        }
        (then, all())
    };

    // A read's rows or its error, so that one difference does not hide the next.
    let read = |db: &GrafeoDB, query: &str| match db.execute(query) {
        Ok(result) => format!("{:?}", result.rows()),
        Err(error) => error.to_string(),
    };
    let wrong = RefCell::new(Vec::new());
    for at in [Overtaken::BeforeInstall, Overtaken::InFetch] {
        for (query, then) in queries.iter().zip(&then) {
            let mut overtaken = 0;
            loop {
                let copy = copy_of(&path, &dir.path().join("overtaken.grafeo"));
                let db = Arc::new(loaded(open(&copy)));
                let store = db.store().unwrap();
                // Also a group with history, which a drop of the clean parts leaves in memory.
                assert!(store.drop_every_part() > 0);
                let ran = Arc::new(AtomicBool::new(false));
                let (hook_db, hook_ran) = (Arc::clone(&db), Arc::clone(&ran));
                overtake_load(at, overtaken, move || {
                    // On a thread of its own: its loads are not this thread's.
                    std::thread::spawn(move || {
                        for write in writes {
                            hook_db.execute(write).unwrap();
                        }
                        hook_db.wal_checkpoint().unwrap();
                        assert!(hook_db.store().unwrap().drop_every_part() > 0);
                        hook_ran.store(true, Ordering::Release);
                    })
                    .join()
                    .unwrap();
                });
                let compare = |stage: &str, query: &str, is: String, expected: &String| {
                    if &is != expected {
                        wrong.borrow_mut().push(format!(
                            "{at:?} of load {overtaken}, {stage}, {query}\n  is {is}\n  not {expected}"
                        ));
                    }
                };
                compare("the read itself", query, read(&db, query), then);
                if !ran.load(Ordering::Acquire) {
                    disarm_overtake();
                    db.close().unwrap();
                    break;
                }
                for (query, now) in queries.iter().zip(&now) {
                    compare("the next read", query, read(&db, query), now);
                }
                if wrong.borrow().is_empty() {
                    assert_account_matches_walk(&db, query);
                }
                db.wal_checkpoint().unwrap();
                db.close().unwrap();
                drop((store, db));
                let db = open(&copy);
                for (query, now) in queries.iter().zip(&now) {
                    compare("after a reopen", query, read(&db, query), now);
                }
                db.close().unwrap();
                overtaken += 1;
            }
            // A group read as one is one load, its parts are several.
            assert!(
                overtaken > usize::from(history.is_empty()),
                "{query}, {at:?}: {overtaken} loads overtaken"
            );
        }
    }
    let wrong = wrong.into_inner();
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The superseded states a database keeps for its history are the same with every part on file:
/// a group whose versions are on file still counts the deletes it keeps, of nodes and of edges.
#[test]
fn kept_superseded_states_are_the_same_with_every_part_on_file() {
    use grafeo_engine::config::{Config, HistoryRetention};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kept.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    {
        let db = open();
        db.execute("UNWIND range(1, 100) AS i INSERT (:City {id: i, pop: i})")
            .unwrap();
        db.execute(
            "MATCH (a:City), (b:City) WHERE b.id = a.id + 1 INSERT (a)-[:ROAD {km: a.id}]->(b)",
        )
        .unwrap();
        db.execute("MATCH ()-[r:ROAD]->() WHERE r.km % 10 = 5 DELETE r")
            .unwrap();
        db.execute("MATCH (c:City) WHERE c.id % 10 = 3 DETACH DELETE c")
            .unwrap();
        db.close().unwrap();
    }
    let db = open();
    let store = db.store().unwrap();
    let kept = || {
        let mut kept = store.kept_superseded().unwrap();
        kept.sort_unstable();
        kept
    };
    let resident = kept();
    assert!(!resident.is_empty(), "the deletes are kept");
    assert!(store.drop_every_part() > 0, "the parts go to the file");
    assert_eq!(kept(), resident);
    drop(store);
    db.close().unwrap();
}

/// A compaction under other caps, which cuts every chunk again, leaves no column with a chunk on
/// file and nothing to read it from: every part names the new image and reads back.
#[test]
fn a_compaction_under_other_caps_leaves_every_column_readable() {
    use grafeo_common::storage::ChunkCaps;
    use grafeo_common::testing::chunk_caps::with_chunk_caps;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recut.grafeo");
    {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute("UNWIND range(1, 66000) AS i INSERT (:City {id: i, pop: CAST(i AS FLOAT)})")
            .unwrap();
        db.close().unwrap();
    }
    let mut db = GrafeoDB::open(&path).unwrap();
    let query = "MATCH (c:City) WHERE c.id > 64000 RETURN sum(c.pop) AS s";
    let expected = rows_of(&db, query);
    db.store().unwrap().drop_clean_parts();
    assert!(columns_on_file(&db, 0), "the group's columns are on file");
    let caps = ChunkCaps {
        max_rows: 3_000,
        ..ChunkCaps::DEFAULT
    };
    with_chunk_caps(caps, || db.compact().map(|_| ())).unwrap();
    chunk_owners(&db, "after the compaction");
    assert_eq!(rows_of(&db, query), expected);
    db.store().unwrap().reload_and_compare();
    db.close().unwrap();
}

/// What a drop of every clean part must not change: the rows, the edges and both directions of
/// the adjacency, in the default graph and in `branch`, a graph created after the open.
fn assert_reads_back_after_a_checkpoint(db: &GrafeoDB, what: &str) {
    let reads = [
        "MATCH (c:City) RETURN count(c) AS n, sum(c.id) AS s",
        "MATCH (:City)-[r:ROAD]->(:City) RETURN count(r) AS n, sum(r.km) AS s",
        "MATCH (c:City {id: 5})-[:ROAD]->(d) RETURN d.id AS id ORDER BY id",
        "MATCH (c:City {id: 5})<-[:ROAD]-(d) RETURN d.id AS id ORDER BY id",
        "USE branch MATCH (:City {id: 5})-[:ROAD]->(d) RETURN d.id AS id",
        "USE branch MATCH (:City {id: 5})<-[:ROAD]-(d) RETURN d.id AS id",
    ];
    let expected: Vec<String> = reads.iter().map(|read| rows_of(db, read)).collect();
    db.wal_checkpoint().unwrap();
    let store = db.store().unwrap();
    for (read, expected) in reads.iter().zip(&expected) {
        assert!(
            store.drop_clean_parts() > 0,
            "{what}, {read}: parts on file"
        );
        assert_eq!(&rows_of(db, read), expected, "{what}, {read}");
    }
}

/// Roads between 1,000 cities, and a smaller map in the graph `branch`.
fn roads(db: &GrafeoDB) {
    for statement in [
        "UNWIND range(1, 1000) AS i INSERT (:City {id: i})",
        "MATCH (a:City), (b:City) WHERE b.id = a.id + 1 INSERT (a)-[:ROAD {km: a.id}]->(b)",
        "CREATE GRAPH branch",
        "USE branch UNWIND range(1, 400) AS i INSERT (:City {id: i})",
        "USE branch MATCH (a:City), (b:City) WHERE b.id = a.id + 1 INSERT (a)-[:ROAD]->(b)",
    ] {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
}

/// A database created and never opened again reads its parts back from the image its own
/// checkpoint wrote.
#[test]
fn a_new_databases_parts_read_back_after_its_first_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(dir.path().join("new.grafeo")).unwrap();
    roads(&db);
    assert_reads_back_after_a_checkpoint(&db, "a new database");
    db.close().unwrap();
}

/// A checkpoint with a higher row cap than the file was opened with writes chunks of more rows
/// than that open's cap, and they read back.
#[test]
fn parts_read_back_after_a_checkpoint_with_a_higher_row_cap() {
    use grafeo_common::storage::ChunkCaps;
    use grafeo_common::testing::chunk_caps::with_chunk_caps;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("caps.grafeo");
    let small = ChunkCaps {
        max_rows: 300,
        ..ChunkCaps::DEFAULT
    };
    with_chunk_caps(small, || {
        let db = GrafeoDB::open(&path).unwrap();
        roads(&db);
        db.close().unwrap();
    });
    let db = GrafeoDB::open(&path).unwrap();
    for graph in ["", "USE branch "] {
        db.execute(&format!(
            "{graph}MATCH (a:City {{id: 5}}), (b:City {{id: 9}}) INSERT (a)-[:ROAD {{km: 1}}]->(b)"
        ))
        .unwrap();
    }
    assert_reads_back_after_a_checkpoint(&db, "a higher cap");
    db.close().unwrap();
}

/// The cities of [`index_fixture`] with a note and a vector: four at the start of each row group.
const NOTED_CITIES: [i64; 8] = [1, 2, 3, 4, 65_537, 65_538, 65_539, 65_540];

/// Opens `path` with `history`.
fn open_keeping(path: &Path, history: grafeo_engine::config::HistoryRetention) -> GrafeoDB {
    GrafeoDB::with_config(
        grafeo_engine::config::Config::persistent(path).with_history_retention(history),
    )
    .unwrap()
}

/// A closed database of two row groups of cities without an index: a number, a tag, and eight
/// cities with a note and a vector. Past the checkpoint, a city of the first group gets new
/// values, one is deleted, and one of the second group loses its label: with history, versions
/// an index of the current values alone lacks.
fn index_fixture(path: &Path, history: grafeo_engine::config::HistoryRetention) {
    let db = open_keeping(path, history);
    let run = |statement: &str| {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    };
    run(&format!(
        "UNWIND range(1, {CITIES}) AS i \
         INSERT (:City {{id: i, pop: CAST(i AS FLOAT) / 4.0, tag: i % 100}})"
    ));
    for id in NOTED_CITIES {
        run(&format!(
            "MATCH (c:City {{id: {id}}}) \
             SET c.note = 'hooli campus {id}', c.vec = vector([{id}.0, 1.0])"
        ));
    }
    db.wal_checkpoint().unwrap();
    run(
        "MATCH (c:City {id: 3}) SET c.pop = -1.0, c.tag = 500, c.note = 'raviga office', \
         c.vec = vector([900.0, 1.0])",
    );
    run("MATCH (c:City {id: 65538}) REMOVE c:City");
    run("MATCH (c:City {id: 4}) DELETE c");
    db.close().unwrap();
}

/// What the indexes the tests below create hold or answer, old versions' values included.
fn indexes_hold(db: &GrafeoDB) -> Vec<String> {
    use grafeo_common::types::Value;

    let store = db.store().unwrap();
    let mut held = Vec::new();
    // City 3's number now and before, city 65538's, one of the second group's.
    for pop in [-1.0, 0.75, 16_384.5, 16_384.25] {
        let pop = Value::Float64(pop);
        held.push(format!(
            "pop {pop:?}: {:?}, of cities {:?}",
            store.property_index_entries("pop", &pop).unwrap(),
            store.label_index_holds("City", "pop", &pop),
        ));
    }
    for tag in [500, 3, 38] {
        held.push(format!(
            "tag {tag}: {:?}",
            store.label_index_holds("City", "tag", &Value::Int64(tag))
        ));
    }
    held.push(format!(
        "distinct: {:?} and {:?}",
        store.indexed_distinct_values(&[], "pop"),
        store.indexed_distinct_values(&["City"], "tag"),
    ));
    held
}

/// What a search through the text and the vector index on cities finds.
#[cfg(all(feature = "text-index", feature = "vector-index"))]
fn searches_find(db: &GrafeoDB) -> Vec<String> {
    let mut found = Vec::new();
    for query in ["hooli", "raviga", "aviato"] {
        let nodes = db.text_search("City", "note", query, 10, None).unwrap();
        found.push(format!("{query}: {nodes:?}"));
    }
    for at in [[3.0, 1.0], [65_538.0, 1.0], [900.0, 1.0]] {
        let nodes = db.vector_search("City", "vec", &at, 8, None, None).unwrap();
        found.push(format!("{at:?}: {nodes:?}"));
    }
    found
}

/// An index created while every part it reads is on file holds what the same index holds when
/// every part was in memory: on a property, on a label's property (at once, and at the commit of
/// a transaction), of text and of vectors, also in a database that keeps history, whose groups
/// load whole.
#[test]
fn an_index_created_with_its_parts_on_file_holds_what_one_in_memory_does() {
    use grafeo_engine::config::HistoryRetention;

    // Creates the index, with the parts dropped again before a later commit when set.
    type Create = fn(&GrafeoDB, bool);
    let creates: &[(&str, Create)] = &[
        ("a property index", |db, _| {
            db.create_property_index("pop").unwrap();
        }),
        ("a label's index", |db, _| {
            db.execute("CREATE INDEX city_tag FOR (c:City) ON (c.tag)")
                .unwrap();
        }),
        ("a label's index in a transaction", |db, drop_parts| {
            let mut session = db.session();
            session.begin_transaction().unwrap();
            session
                .execute("CREATE INDEX city_pop FOR (c:City) ON (c.pop)")
                .unwrap();
            if drop_parts {
                db.store().unwrap().drop_every_part();
            }
            session.commit().unwrap();
        }),
        #[cfg(feature = "text-index")]
        ("a text index", |db, _| {
            db.create_text_index("City", "note").unwrap();
        }),
        #[cfg(feature = "vector-index")]
        ("a vector index", |db, _| {
            db.create_vector_index("City", "vec", Some(2), Some("euclidean"), None, None, None)
                .unwrap();
        }),
    ];
    for history in [HistoryRetention::Off, HistoryRetention::Forever] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.grafeo");
        index_fixture(&path, history);
        let resident = loaded(open_keeping(
            &copy_of(&path, &dir.path().join("resident.grafeo")),
            history,
        ));
        let lazy = copy_of(&path, &dir.path().join("lazy.grafeo"));
        let lazy = loaded(open_keeping(&lazy, history));
        for (what, create) in creates {
            assert!(
                lazy.store().unwrap().drop_every_part() > 0,
                "{what}, {history:?}: parts on file"
            );
            create(&lazy, true);
            create(&resident, false);
            assert_eq!(
                indexes_hold(&lazy),
                indexes_hold(&resident),
                "{what}, {history:?}"
            );
            assert_account_matches_walk(&lazy, what);
        }
        #[cfg(all(feature = "text-index", feature = "vector-index"))]
        assert_eq!(
            searches_find(&lazy),
            searches_find(&resident),
            "{history:?}"
        );
        resident.close().unwrap();
        lazy.close().unwrap();
    }
}

/// The last node with a label lost it and no collect ran yet, so a reader at an earlier epoch
/// may still see it there: an index on the label created then loads and holds that node's value.
#[test]
fn an_index_on_a_label_its_last_node_just_lost_loads_the_value_it_had() {
    use grafeo_common::change::DataOp;
    use grafeo_common::types::{EpochId, NodeId, Value};
    use grafeo_core::graph::apply::{GraphBackend, Writer};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("landmark.grafeo");
    named_cities(&path);
    {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute("MATCH (c:City {id: 7}) SET c:Landmark").unwrap();
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    let store = db.store().unwrap();
    let seen = db.execute("MATCH (l:Landmark) RETURN id(l)").unwrap();
    let [Value::Int64(id)] = seen.rows()[0][..] else {
        panic!("one landmark: {:?}", seen.rows());
    };
    let city = NodeId::new(u64::try_from(id).unwrap());
    store.drop_clean_parts();
    // In the store itself: a removal through the engine reads the node first, every column of
    // its row.
    let removal = DataOp::RemoveNodeLabel {
        id: city,
        label: "Landmark".into(),
    };
    let writer = Writer::Immediate {
        epoch: EpochId::new(db.current_epoch().as_u64() + 1),
        before_images: false,
    };
    store.apply(&removal, writer).unwrap();
    assert!(columns_on_file(&db, 0), "the group's columns are on file");

    store.create_label_index("Landmark", "name").unwrap();
    assert_eq!(
        store.label_index_holds("Landmark", "name", &Value::from("Amsterdam 7")),
        Some(vec![city])
    );
}

/// A label that only the kept history names, in a group whose parts are all on file: an index
/// on it holds the value of the node that had it, and a read at that epoch finds the node.
#[test]
fn an_index_on_a_label_only_the_history_names_loads_the_group() {
    use grafeo_common::types::Value;
    use grafeo_engine::config::HistoryRetention;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("past-landmark.grafeo");
    let open = || open_keeping(&path, HistoryRetention::Forever);
    let epoch = {
        let db = open();
        db.execute("UNWIND range(1, 100) AS i INSERT (:City {id: i, name: 'Utrecht ' || CAST(i AS STRING)})")
            .unwrap();
        db.execute("MATCH (c:City {id: 7}) SET c:Landmark").unwrap();
        let epoch = db.current_epoch();
        db.execute("MATCH (c:City {id: 7}) REMOVE c:Landmark")
            .unwrap();
        db.close().unwrap();
        epoch
    };
    // Opened again: the group has no rows of the label.
    let db = loaded(open());
    let store = db.store().unwrap();
    assert!(store.drop_every_part() > 0);
    assert!(has_part_on_file(&db, 0), "the group is on file, as one");
    db.execute("CREATE INDEX landmark_name FOR (l:Landmark) ON (l.name)")
        .unwrap();
    let held = store.label_index_holds("Landmark", "name", &Value::from("Utrecht 7"));
    assert_eq!(held.map(|nodes| nodes.len()), Some(1));
    let landmark = "MATCH (l:Landmark {name: 'Utrecht 7'}) RETURN l.id AS id";
    let then = db.execute_at_epoch(landmark, epoch).unwrap();
    assert_eq!(format!("{:?}", then.rows()), "[[Int64(7)]]");
    assert_eq!(rows_of(&db, landmark), "[]");
    drop(store);
    db.close().unwrap();
}

/// Creating an index loads the column it reads and no other, of the groups that have its label.
#[test]
fn an_index_creation_loads_only_the_column_it_reads() {
    use grafeo_engine::config::HistoryRetention;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.grafeo");
    index_fixture(&path, HistoryRetention::Off);
    let db = open_keeping(&path, HistoryRetention::Off);
    let pop = key_loaded_by(&db, || db.create_property_index("pop").unwrap());
    let tag = key_loaded_by(&db, || {
        db.execute("CREATE INDEX city_tag FOR (c:City) ON (c.tag)")
            .unwrap();
    });
    assert_ne!(pop, tag);

    // A label of the second group alone: the first group stays on file.
    db.execute("MATCH (c:City {id: 65540}) SET c:Landmark")
        .unwrap();
    db.store().unwrap().drop_clean_parts();
    assert!(columns_on_file(&db, 0), "the first group is on file");
    db.execute("CREATE INDEX landmark_tag FOR (l:Landmark) ON (l.tag)")
        .unwrap();
    assert!(columns_on_file(&db, 0), "it has no landmark to read");
    db.close().unwrap();
}

/// The load ahead of logging an index brings in every part the creation reads, so a part that
/// cannot be read shows before the log: the creation after it loads nothing.
#[test]
fn the_load_ahead_of_an_index_leaves_its_creation_nothing_to_load() {
    use grafeo_engine::config::HistoryRetention;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.grafeo");
    index_fixture(&path, HistoryRetention::Off);
    let db = open_keeping(&path, HistoryRetention::Off);
    let store = db.store().unwrap();
    let on_file = || -> Vec<String> {
        let parts = store.part_refs().into_iter();
        parts
            .filter(|part| !part.resident)
            .map(|part| format!("{} {} {}", part.table, part.group, part.part))
            .collect()
    };
    for label in [None, Some("City")] {
        store.drop_clean_parts();
        let dropped = on_file();
        store.load_index_parts(label, "pop").unwrap();
        let left = on_file();
        assert!(left.len() < dropped.len(), "{label:?}: parts were loaded");
        match label {
            None => store.create_property_index("pop").unwrap(),
            Some(label) => store.create_label_index(label, "pop").unwrap(),
        }
        assert_eq!(on_file(), left, "{label:?}");
    }
    drop(store);
    db.close().unwrap();
}

/// A text and a vector index built before a transaction wrote is brought in line with what it
/// wrote when the store takes it, with the other members' parts on file: the writer's change
/// and its new member are in, and every search answers as with every part in memory, before and
/// after the commit.
#[cfg(all(feature = "text-index", feature = "vector-index"))]
#[test]
fn a_search_index_taken_with_its_members_on_file_gets_an_open_transactions_writes() {
    use grafeo_common::types::{NodeId, Value};
    use grafeo_engine::config::HistoryRetention;

    for history in [HistoryRetention::Off, HistoryRetention::Forever] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("index.grafeo");
        index_fixture(&path, history);
        let [resident, lazy] = [false, true].map(|drop_parts| {
            let db = open_keeping(
                &copy_of(&path, &dir.path().join(format!("{drop_parts}.grafeo"))),
                history,
            );
            let store = db.store().unwrap();
            db.create_text_index("City", "note").unwrap();
            db.create_vector_index("City", "vec", Some(2), Some("euclidean"), None, None, None)
                .unwrap();
            let text = store.get_text_index("City", "note").unwrap();
            let vectors = store.get_vector_index("City", "vec").unwrap();
            assert!(store.remove_text_index("City", "note"));
            assert!(store.remove_vector_index("City", "vec"));

            // Before the writes: the drop takes a group that keeps history whole, an open
            // transaction's writes with it. Both writes are in the second group and load it;
            // members 1 to 3 are in the first.
            if drop_parts {
                assert!(store.drop_every_part() > 0);
            }
            let mut session = db.session();
            session.begin_transaction().unwrap();
            let member = NodeId::new(65_538);
            session
                .set_node_property(member, "note", Value::from("aviato garage"))
                .unwrap();
            session
                .set_node_property(member, "vec", Value::Vector(vec![2.0, 1.0].into()))
                .unwrap();
            session
                .execute(
                    "INSERT (:City {id: 70000, note: 'aviato tower', vec: vector([3.0, 1.0])})",
                )
                .unwrap();
            if drop_parts {
                assert!(has_part_on_file(&db, 0), "the first group is on file");
            }
            store.add_text_index("City", "note", text).unwrap();
            store.add_vector_index("City", "vec", vectors).unwrap();
            let open = searches_find(&db);
            session.commit().unwrap();
            let committed = searches_find(&db);
            drop(session);
            assert_account_matches_walk(&db, "the indexes taken");
            drop(store);
            db.close().unwrap();
            (open, committed)
        });
        assert_eq!(lazy.0, resident.0, "{history:?}: while it is open");
        assert_eq!(lazy.1, resident.1, "{history:?}: after its commit");
        assert_ne!(lazy.0, lazy.1, "{history:?}: the commit shows its writes");
    }
}

/// Parts an eviction takes back while the creation still loads others load again: the index is
/// complete.
#[test]
fn an_index_creation_whose_parts_go_back_to_the_file_meanwhile_loads_them_again() {
    use grafeo_common::testing::residency::before_next_install;
    use grafeo_common::types::Value;
    use grafeo_core::graph::rowgroup::RowGroupStore;
    use grafeo_engine::config::HistoryRetention;

    /// Drops every clean part before the `nth` next install on this thread.
    fn drop_at_install(store: Arc<RowGroupStore>, nth: usize) {
        before_next_install(move || match nth {
            0 => assert!(store.drop_clean_parts() > 0, "parts were loaded"),
            _ => drop_at_install(store, nth - 1),
        });
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.grafeo");
    index_fixture(&path, HistoryRetention::Off);
    let db = open_keeping(&path, HistoryRetention::Off);
    let store = db.store().unwrap();
    store.create_property_index("pop").unwrap();
    let distinct = store.indexed_distinct_values(&[], "pop");
    assert!(store.drop_property_index("pop"));

    store.drop_clean_parts();
    // The first group's versions and first chunk are in by then.
    drop_at_install(Arc::clone(&store), 2);
    store.create_property_index("pop").unwrap();
    assert_eq!(store.indexed_distinct_values(&[], "pop"), distinct);
    for city in [1_i32, 65_537] {
        let pop = Value::Float64(f64::from(city) / 4.0);
        let found = store.property_index_entries("pop", &pop).unwrap().unwrap();
        assert_eq!(found.len(), 1, "city {city}");
    }
    drop(store);
    db.close().unwrap();
}

/// An index whose parts cannot be read from the file is refused before it is logged: no index
/// comes of it, and the database takes writes on. Once the file reads again, so does the
/// creation. Unix only: Windows locks the open file against the write that damages it.
#[cfg(unix)]
#[test]
fn an_index_whose_parts_cannot_be_read_is_refused_and_changes_nothing() {
    use grafeo_engine::config::HistoryRetention;
    use std::os::unix::fs::FileExt;

    type Create = fn(&GrafeoDB) -> grafeo_common::utils::error::Result<()>;
    let creates: [(&str, Create); 3] = [
        ("a property index", |db| db.create_property_index("pop")),
        ("a label's index", |db| {
            db.execute("CREATE INDEX city_pop FOR (c:City) ON (c.pop)")
                .map(|_| ())
        }),
        ("a label's index in a transaction", |db| {
            let mut session = db.session();
            session.begin_transaction()?;
            session.execute("CREATE INDEX city_pop FOR (c:City) ON (c.pop)")?;
            session.commit()
        }),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("index.grafeo");
    index_fixture(&path, HistoryRetention::Off);
    let db = open_keeping(&path, HistoryRetention::Off);
    let store = db.store().unwrap();
    let key = key_loaded_by(&db, || {
        db.execute("MATCH (c:City) RETURN sum(c.pop)").unwrap();
    });
    // The second group's numbers, so the first group's load before the error.
    let place = store
        .part_refs()
        .into_iter()
        .find(|part| {
            part.graph.is_none()
                && part.table == "nodes"
                && part.group == 1
                && part.part == format!("column {key} chunk 0")
        })
        .expect("the second group's numbers are in the file")
        .refs[0]
        .1;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let at = place.offset + place.length / 2;
    let mut byte = [0_u8];
    file.read_exact_at(&mut byte, at).unwrap();
    file.write_all_at(&[!byte[0]], at).unwrap();

    for (what, create) in creates {
        store.drop_clean_parts();
        let error = create(&db).expect_err(what);
        assert!(
            !store.has_property_index("pop"),
            "{what} was refused ({error}), yet there is an index"
        );
        db.execute("INSERT (:Tick)")
            .unwrap_or_else(|later| panic!("{what}, then a write: {later} (after {error})"));
    }

    file.write_all_at(&byte, at).unwrap();
    store.drop_clean_parts();
    db.create_property_index("pop").unwrap();
    assert!(store.has_property_index("pop"));
    drop(store);
    db.close().unwrap();
}
