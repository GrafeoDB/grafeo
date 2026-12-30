//! #713, patch 3: the lazy open. An open reads a file's metadata and counts and nothing else;
//! every part loads at its first use.
//!
//! - **The open:** no part is in memory after it, read-write or read-only, and the counts, the
//!   statistics and the plans come from the metadata. The first read loads what it reads.
//! - **The counts** saved in the file, moved by a replayed WAL, equal a full count in every graph;
//!   a file without them, or with damaged ones, is counted.
//! - **Damage** in a part fails the statement that reads it, names the part, and leaves the rest
//!   of the file readable.
//! - **The history limit** counts what the reopened file holds, and loads only the row groups
//!   with history for it.
//! - **An upgraded file** opens so from the open after its first checkpoint on.
//!
//! The oracle is the same file loaded whole (`open_in_memory`). `lazy_indexes.rs` tests the
//! indexes, `kept_copy.rs` the copy an upgrade keeps.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main lazy_open::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "cypher",
    feature = "sql-pgq",
    feature = "wal",
    feature = "grafeo-file",
    feature = "text-index",
    feature = "vector-index",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams and the store's counts are on the raw store, which no session shows"
)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use grafeo_common::storage::{ChunkPlace, SectionType};
use grafeo_common::types::{NodeId, ReadView, Value};
use grafeo_common::utils::error::{Error, ErrorCode};
use grafeo_core::graph::{Direction, GraphStore};
use grafeo_engine::config::HistoryRetention;
use grafeo_engine::{Config, GrafeoDB};

use crate::common::chunks::{column_chunk, damage};
use crate::common::image::image_holds;
use crate::common::replay::reopened_after_crash;
use crate::kept_copy::{full_counts, kept_counts, released, released_answers};
use crate::lazy_indexes::{
    COMMITS, READS, answers, assert_account_matches_walk, fixture, index_bytes, rows, write_fixture,
};
use crate::saved_vector_index_after_upgrade::read_saved;

/// The parts of the store that are in memory though the file holds them, by name.
fn resident(db: &GrafeoDB) -> Vec<String> {
    db.store()
        .unwrap()
        .part_refs()
        .iter()
        .filter(|part| part.resident)
        .map(|part| {
            format!(
                "{:?} {} group {} {}",
                part.graph, part.table, part.group, part.part
            )
        })
        .collect()
}

#[track_caller]
fn assert_nothing_resident(db: &GrafeoDB, when: &str) {
    assert_eq!(resident(db), Vec::<String>::new(), "{when}");
}

/// The node of commit `id`.
fn commit(db: &GrafeoDB, id: i64) -> NodeId {
    let found = db
        .execute(&format!("MATCH (c:Commit {{id: {id}}}) RETURN id(c) AS i"))
        .unwrap();
    match found.rows()[0][0] {
        Value::Int64(node) => NodeId::new(u64::try_from(node).unwrap()),
        ref other => panic!("commit {id}: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The open
// ---------------------------------------------------------------------------

/// After an open, read-write or read-only, every part is on file, and it stays there while the
/// counts, the statistics and the list of indexes are read.
#[test]
fn an_open_reads_the_metadata_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let want = full_counts(&GrafeoDB::open_in_memory(&path).unwrap());
    for read_only in [false, true] {
        let db = if read_only {
            GrafeoDB::open_read_only(&path).unwrap()
        } else {
            GrafeoDB::open(&path).unwrap()
        };
        let when = format!("after an open, read_only: {read_only}");
        assert!(!db.store().unwrap().part_refs().is_empty(), "{when}");
        assert_nothing_resident(&db, &when);
        assert_eq!(db.store().unwrap().residency_counts().parts_loaded, 0);
        assert_eq!(kept_counts(&db), want, "{when}");
        assert_eq!(db.node_count().unwrap(), want[0].nodes, "{when}");
        assert_eq!(db.edge_count().unwrap(), want[0].edges, "{when}");
        assert_eq!(
            db.list_indexes().len(),
            4,
            "{when}: {:?}",
            db.list_indexes()
        );
        assert_nothing_resident(&db, "after the counts and the list of indexes");
        assert_account_matches_walk(&db, &when);
        db.close().unwrap();
    }
}

/// What an open may hold for one chunk of this fixture's file: its place and, for a property, its
/// bounds. Not a bound for any file: a chunk of long strings takes 131 bytes, and a label's chunk a
/// share of a hash table with spare buckets.
const CHUNK_BYTES: usize = 128;

/// What an open may hold for one row group: its entry in its table, which a group in memory has too
/// (measured: 1,128 bytes for nodes, 600 for edges).
const NODE_GROUP_BYTES: usize = 1_152;
const EDGE_GROUP_BYTES: usize = 640;

/// What an open holds is a small part of what the file does, and grows with the file's chunks and
/// row groups only, over what the open of an empty file holds. The indexes' declarations are the
/// catalog's, so they are left out.
#[test]
fn an_open_takes_memory_for_the_metadata_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let held = |db: &GrafeoDB| {
        // The store's account: `memory_usage` reads rows to count the items of an index that waits.
        let (store, indexes, ..) = db.store().unwrap().counted_breakdown();
        store.total_bytes + indexes.total_bytes
    };
    let opened = held(&db);
    let empty = {
        let path = dir.path().join("empty.grafeo");
        GrafeoDB::open(&path).unwrap().close().unwrap();
        held(&GrafeoDB::open(&path).unwrap())
    };
    let chunks = db.active_section_chunks(SectionType::LpgStore).len();
    let memory = db.store().unwrap().memory();
    let groups = (memory.node_groups, memory.edge_groups);
    let allowed = CHUNK_BYTES * chunks + NODE_GROUP_BYTES * groups.0 + EDGE_GROUP_BYTES * groups.1;
    let declared: usize = index_bytes(&db).iter().sum();
    assert!(
        opened <= empty + declared + allowed,
        "{opened} bytes after the open of {chunks} chunks in {groups:?} row groups, {empty} after \
         that of an empty file, {declared} for the declared indexes"
    );
    let _all = answers(&db);
    let read = held(&db);
    assert!(
        opened * 10 < read,
        "{opened} bytes after the open, {read} once everything was read"
    );
    db.close().unwrap();
}

/// The first read loads what it reads: a property its row group's rows and one chunk of its
/// column, a label scan the rows of each group and that label.
#[test]
fn the_first_read_loads_only_its_parts() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let node = commit(&GrafeoDB::open_in_memory(&path).unwrap(), 69_000);
    let view = ReadView::latest();

    let db = GrafeoDB::open(&path).unwrap();
    let size = db
        .store()
        .unwrap()
        .node_property(node, "size", view)
        .unwrap();
    assert_eq!(size, Some(Value::Float64(17_250.0)));
    let loaded = resident(&db);
    assert_eq!(loaded.len(), 2, "{loaded:?}");
    assert!(
        loaded
            .iter()
            .all(|part| part.starts_with("None nodes group 1 ")),
        "{loaded:?}"
    );
    assert!(
        loaded.iter().any(|part| part.ends_with(" versions"))
            && loaded.iter().any(|part| part.contains(" column ")),
        "{loaded:?}"
    );
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    let people = db.store().unwrap().nodes_by_label("Person", view).unwrap();
    assert_eq!(people.len(), 8);
    let loaded = resident(&db);
    let labels = loaded.iter().filter(|part| part.contains(" label "));
    assert_eq!(labels.count(), 1, "people are in one group: {loaded:?}");
    assert!(
        loaded.iter().all(|part| {
            part.starts_with("None nodes group ")
                && (part.ends_with(" versions") || part.contains(" label "))
        }),
        "{loaded:?}"
    );
    db.close().unwrap();
}

/// Every read answers as the file loaded whole does: each from an open of its own, all from one
/// open, and all again after the next checkpoint and after a reopen.
#[test]
fn a_lazy_open_answers_as_the_file_loaded_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let want = answers(&GrafeoDB::open_in_memory(&path).unwrap());
    for ((language, statement), want) in READS.iter().zip(&want) {
        let db = GrafeoDB::open(&path).unwrap();
        assert_eq!(&rows(&db, language, statement), want, "alone: {statement}");
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(answers(&db), want);
    assert_account_matches_walk(&db, "after every read");
    db.execute("INSERT (:Note {text: 'a change'})").unwrap();
    db.wal_checkpoint().unwrap();
    assert_eq!(answers(&db), want, "after a checkpoint");
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    assert_nothing_resident(&db, "after the reopen");
    assert_eq!(answers(&db), want, "after a reopen");
    db.close().unwrap();
}

/// A key no row has finds nothing as the first read of an open: one past the column's bounds, one
/// within them and NULL, by an index (`author`) and without one (`id`), as a parameter, from an
/// `UNWIND` and at the far end of a hop. A key that rows have is found in the same open after it.
#[test]
fn a_key_no_row_has_finds_nothing_as_the_first_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let keys = [
        // Commit 2,007 was deleted.
        (
            "id",
            [Value::Int64(123_456), Value::Int64(2_007), Value::Null],
        ),
        (
            "author",
            [Value::from("zebra"), Value::from("person 5x"), Value::Null],
        ),
    ];
    for (property, absent) in keys {
        let present = match property {
            "id" => Value::Int64(69_000),
            _ => Value::from("person 0"),
        };
        for pattern in [
            format!("MATCH (c:Commit {{{property}: $v}})"),
            format!("UNWIND [$v] AS x MATCH (c:Commit {{{property}: x}})"),
            format!("MATCH (:Person)-[:WROTE]->(c:Commit {{{property}: $v}})"),
            format!("UNWIND [$v] AS x MATCH (:Person)-[:WROTE]->(c:Commit {{{property}: x}})"),
        ] {
            let found = |db: &GrafeoDB, key: &Value| {
                let query = format!("{pattern} RETURN c.id AS id");
                let params = HashMap::from([("v".to_string(), key.clone())]);
                db.session()
                    .execute_with_params(&query, params)
                    .unwrap_or_else(|error| panic!("{query}, {key:?}: {error}"))
                    .rows()
                    .iter()
                    .map(|row| row[0].as_int64().unwrap())
                    .collect::<Vec<_>>()
            };
            for key in &absent {
                let db = GrafeoDB::open_read_only(&path).unwrap();
                assert_eq!(found(&db, key), [0_i64; 0], "{pattern}, {key:?}");
                assert!(
                    found(&db, &present).contains(&69_000),
                    "{pattern}, {present:?} after {key:?}"
                );
                db.close().unwrap();
            }
        }
    }
}

/// A fresh open plans every read as a store with everything in memory does, and planning reads
/// nothing from the file and builds no index.
#[test]
fn a_fresh_open_plans_as_a_warm_store_and_reads_nothing_for_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let explain = |db: &GrafeoDB| -> Vec<String> {
        READS
            .iter()
            .filter(|(_, statement)| !statement.starts_with("USE"))
            .map(|(language, statement)| rows(db, language, &format!("EXPLAIN {statement}")))
            .collect()
    };
    let db = GrafeoDB::open(&path).unwrap();
    let declared = index_bytes(&db);
    let cold = explain(&db);
    assert_nothing_resident(&db, "after the plans");
    assert_eq!(index_bytes(&db), declared, "planning builds no index");
    let _warm = answers(&db);
    assert_eq!(explain(&db), cold, "the warm store plans alike");
    db.close().unwrap();
}

/// The plan of a hop, from whichever end it starts, loads no part, neither after an open nor once a
/// read has loaded some: it samples what is in memory, and else has what the open read.
#[test]
fn the_plan_of_a_hop_loads_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    for read in [
        None,
        Some("MATCH (p:Person) RETURN count(p.city) AS n"),
        Some("MATCH (p:Person {name: 'Dinesh'})-[:WROTE]->(c) RETURN count(c) AS n"),
        Some("MATCH ()-[w:WROTE]->() RETURN sum(w.at) AS n"),
        Some("MATCH (c:Commit {author: 'person 3'}) RETURN count(c) AS n"),
    ] {
        let db = GrafeoDB::open(&path).unwrap();
        if let Some(read) = read {
            rows(&db, "gql", read);
        }
        let before = resident(&db);
        assert_eq!(before.is_empty(), read.is_none(), "{read:?}");
        for pattern in [
            "(p:Person)-[:WROTE]->(c:Commit {author: 'person 3'})",
            "(p:Person {name: 'Dinesh'})-[:WROTE]->(c:Commit {author: 'person 0'})",
            "(p:Person)-[:WROTE]->(c:Commit) WHERE c.author = 'person 3' AND p.city = 'Berlin'",
            "(c:Commit {author: 'person 3'})<-[:WROTE]-(p:Person)",
            "(p:Person)-[:KNOWS]-(c:Person {name: 'Jared'})",
            "(p:Person)-[:KNOWS|WROTE]->(c {name: 'Jared'})",
            "(p)-[:WROTE]->(c:Commit {author: 'person 0'})",
            "(p:Person)-[:KNOWS]->(q:Person), (q)-[:WROTE]->(c:Commit {author: 'person 12'})",
        ] {
            rows(
                &db,
                "gql",
                &format!("EXPLAIN MATCH {pattern} RETURN p.name"),
            );
            assert_eq!(resident(&db), before, "{pattern}, after {read:?}");
        }
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// The counts
// ---------------------------------------------------------------------------

/// The counts the file holds, moved by the replay of writes after the checkpoint, equal a full
/// count in both graphs: rows added and deleted, labels added and removed, an edge type of no row
/// any more, and new ones.
#[test]
fn the_counts_after_a_replay_equal_a_full_count() {
    let (_dir, db) = reopened_after_crash(
        &grafeo_common::test_path!("the_counts_after_a_replay_equal_a_full_count"),
        |path| GrafeoDB::open(path).unwrap(),
        |db| {
            write_fixture(db);
            db.wal_checkpoint().unwrap();
            for statement in [
                "UNWIND range(1, 3000) AS i INSERT (:Commit:Draft {id: 100000 + i})",
                "MATCH (c:Commit) WHERE c.id % 5000 = 11 DETACH DELETE c",
                "MATCH (c:Commit) WHERE c.id % 5000 = 13 SET c:Reverted",
                "MATCH (c:Draft) WHERE c.id % 2 = 0 REMOVE c:Draft",
                "MATCH (:Person)-[k:KNOWS]->() DELETE k",
                "MATCH (p:Person {name: 'Laurie'}), (c:Commit {id: 12}) INSERT (p)-[:REVIEWED]->(c)",
                "USE hooli MATCH (e:Executive) DETACH DELETE e",
                "USE hooli INSERT (:Product {name: 'Hooli Box'})",
            ] {
                db.execute(statement)
                    .unwrap_or_else(|error| panic!("{statement}: {error}"));
            }
        },
    );
    let kept = kept_counts(&db);
    assert_eq!(kept, full_counts(&db));
    assert!(!kept[0].types.contains_key("KNOWS"), "{kept:?}");
    // The odd half, but the one the DETACH DELETE took (id 100011).
    assert_eq!(kept[0].labels["Draft"], 1_499);
    assert_eq!(kept[1].labels.keys().collect::<Vec<_>>(), ["Product"]);
    db.close().unwrap();
}

/// The lengths of the lists of edges the file holds, by type and direction, equal a walk over every
/// edge: after a checkpoint that writes every row group, one that takes over the group it did not
/// change, a delete of edges and of nodes, `compact()` and a reopen after each. Without history,
/// since the lists of the file keep a deleted edge while its window lasts.
#[test]
fn the_saved_list_lengths_equal_a_walk_over_every_edge() {
    const TYPES: [&str; 5] = ["WROTE", "KNOWS", "REVIEWED", "FOLLOWS", "SELF"];

    /// For each type and direction, the number of lists and the sum of their squared lengths.
    fn walked(db: &GrafeoDB) -> Vec<(u64, u64)> {
        let mut lengths = Vec::new();
        for edge_type in TYPES {
            let query = format!("MATCH (a)-[e:{edge_type}]->(b) RETURN id(a), id(b)");
            let edges = db.execute(&query).unwrap();
            for end in [0, 1] {
                let mut lists: HashMap<i64, u64> = HashMap::new();
                for edge in edges.rows() {
                    *lists.entry(edge[end].as_int64().unwrap()).or_default() += 1;
                }
                let squares = lists.values().map(|length| length * length).sum();
                lengths.push((lists.len() as u64, squares));
            }
        }
        lengths
    }
    fn saved(db: &GrafeoDB) -> Vec<(u64, u64)> {
        let store = db.store().unwrap();
        TYPES
            .iter()
            .flat_map(|edge_type| {
                [Direction::Outgoing, Direction::Incoming].map(|direction| {
                    store
                        .list_lengths(edge_type, direction)
                        .map_or((0, 0), |found| (found.lists, found.squares))
                })
            })
            .collect()
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("lists.grafeo");
    let open = || {
        let config = Config::persistent(&path).with_history_retention(HistoryRetention::Off);
        GrafeoDB::with_config(config).unwrap()
    };
    let db = open();
    write_fixture(&db);
    // A long list in one group to both, and short ones in both.
    for statement in [
        "MATCH (p:Person {name: 'Richard'}), (c:Commit) WHERE c.id % 100 = 3 \
         INSERT (p)-[:REVIEWED]->(c)",
        "MATCH (a:Commit), (b:Commit) WHERE a.id % 7000 = 1 AND b.id % 7000 < 3 \
         INSERT (a)-[:FOLLOWS]->(b)",
        "MATCH (p:Person) INSERT (p)-[:SELF]->(p)",
    ] {
        db.execute(statement).unwrap();
    }
    db.close().unwrap();
    drop(db);

    for (what, statements) in [
        ("every group", &[][..]),
        (
            "the second group alone",
            &[
                "MATCH (p:Person {name: 'Jared'}), (q:Person {name: 'Monica'}) \
               INSERT (p)-[:KNOWS]->(q), (p)-[:KNOWS]->(q)",
            ],
        ),
        (
            "deleted edges and nodes",
            &[
                "MATCH (:Person)-[e:REVIEWED]->(c:Commit) WHERE c.id % 200 = 3 DELETE e",
                "MATCH ()-[e:WROTE]->() DELETE e",
                "MATCH (c:Commit {id: 7001}) DETACH DELETE c",
            ],
        ),
    ] {
        for compact in [false, true] {
            let when = format!("{what}, compacted: {compact}");
            let mut db = open();
            if compact {
                db.compact().unwrap();
            } else {
                for statement in statements {
                    db.execute(statement).unwrap();
                }
                db.wal_checkpoint().unwrap();
            }
            let want = walked(&db);
            assert_eq!(saved(&db), want, "{when}");
            db.close().unwrap();
            drop(db);
            let db = open();
            assert_eq!(saved(&db), want, "{when}, reopened");
            assert_nothing_resident(&db, &when);
            db.close().unwrap();
        }
    }
    let wrote = walked(&open())[0];
    assert_eq!(wrote, (0, 0), "every edge of the type was deleted");
}

/// Counts that cannot be read are counted again from the rows, and the open succeeds, with one
/// warning for each graph. The next checkpoint writes them whole.
#[cfg(feature = "tracing")]
#[test]
fn damaged_counts_are_counted_again() {
    use grafeo_common::storage::{ChunkKind, ChunkNamespace};

    use crate::lazy_indexes::logged_warnings;

    /// Where the active image keeps the counts, one chunk per graph: stream 1 of the section's own.
    fn counts_places(db: &GrafeoDB) -> Vec<ChunkPlace> {
        db.active_section_chunks(SectionType::LpgStore)
            .into_iter()
            .filter(|(meta, _)| {
                meta.kind == ChunkKind::Stream
                    && meta.namespace == ChunkNamespace::Section
                    && meta.column_id == 1
            })
            .map(|(_, place)| place)
            .collect()
    }

    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let want = full_counts(&db);
    let places = counts_places(&db);
    db.close().unwrap();
    assert_eq!(places.len(), 2, "counts for each graph");
    for place in places {
        damage(&path, place);
    }
    let (db, logged) = logged_warnings(|| GrafeoDB::open(&path).unwrap());
    assert_eq!(logged.len(), 2, "one for each graph: {logged:?}");
    let named = logged.iter().filter(|warning| warning.contains("hooli"));
    assert_eq!(named.count(), 1, "{logged:?}");
    assert_eq!(kept_counts(&db), want);
    // Both graphs change, so both counts are written again.
    for statement in [
        "INSERT (:Note {text: 'a change'}), (:Note {text: 'another'})",
        "USE hooli INSERT (:Product {name: 'Hooli Box'})",
    ] {
        db.execute(statement).unwrap();
    }
    db.close().unwrap();
    let (db, logged) = logged_warnings(|| GrafeoDB::open(&path).unwrap());
    assert_eq!(logged, [""; 0], "the counts are whole again");
    assert_nothing_resident(&db, "the counts are whole again");
    let kept = kept_counts(&db);
    assert_eq!(
        [kept[0].nodes, kept[1].nodes],
        [want[0].nodes + 2, want[1].nodes + 1]
    );
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Damage
// ---------------------------------------------------------------------------

/// A damaged chunk fails the read that meets it, each time alike, with the file, the section and
/// the chunk's rows in the message; the open and every other read go on.
#[test]
fn a_damaged_part_fails_only_the_reads_that_meet_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let view = ReadView::latest();
    let db = GrafeoDB::open(&path).unwrap();
    let want = answers(&db);
    let (first, last) = (commit(&db, 3), commit(&db, 69_000));
    let (_, place) = column_chunk(&db, last, "size");
    db.close().unwrap();
    damage(&path, place);

    for read_only in [true, false] {
        let db = if read_only {
            GrafeoDB::open_read_only(&path).unwrap()
        } else {
            GrafeoDB::open(&path).unwrap()
        };
        let read = |node| db.store().unwrap().node_property(node, "size", view);
        let error = read(last).expect_err("the chunk is damaged");
        assert!(matches!(error, Error::Corruption(_)), "{error:?}");
        let text = error.to_string();
        assert!(text.contains("fixture.grafeo"), "the file: {text}");
        assert!(text.to_lowercase().contains("lpg"), "the section: {text}");
        assert!(text.contains("row"), "the chunk: {text}");
        assert_eq!(
            read(last).expect_err("still damaged").to_string(),
            text,
            "the same read fails alike"
        );
        db.execute("MATCH (c:Commit) WHERE c.size > 17000.0 RETURN c.id AS id")
            .expect_err("a statement that reads the chunk");
        assert_eq!(
            read(first).unwrap(),
            Some(Value::Float64(0.75)),
            "another chunk of the column"
        );
        for ((language, statement), want) in READS.iter().zip(&want) {
            if !statement.contains("c.size") {
                assert_eq!(&rows(&db, language, statement), want, "{statement}");
            }
        }
        db.close().unwrap();
    }
}

/// The fixture in `dir`, with the rows of `size` that commit 69,000 is in damaged.
fn with_damaged_sizes(dir: &Path) -> PathBuf {
    let path = fixture(dir);
    damage_sizes(&path);
    path
}

/// Damages the rows of `size` that commit 69,000 is in, in the file at `path`.
fn damage_sizes(path: &Path) {
    let db = GrafeoDB::open_read_only(path).unwrap();
    let (_, place) = column_chunk(&db, commit(&db, 69_000), "size");
    db.close().unwrap();
    damage(path, place);
}

/// A commit beside the damaged rows, without the property they are of.
const NEW_COMMIT: &str = "INSERT (:Commit {id: 80000, author: 'person 1'})";

fn count(db: &GrafeoDB, pattern: &str) -> String {
    rows(db, "gql", &format!("MATCH {pattern} RETURN count(c) AS n"))
}

#[track_caller]
fn assert_storage_corrupted(error: &Error, what: &str) {
    assert_eq!(
        error.error_code(),
        ErrorCode::StorageCorrupted,
        "{what}: {error}"
    );
}

/// A new row beside damaged ones is accepted, but no checkpoint can write its row group: the close
/// fails with the damage and keeps the image it found. The WAL keeps the row, and the change another
/// row group took since, so every later open has both.
#[test]
fn a_new_row_beside_damaged_ones_stays_in_the_wal() {
    let dir = tempfile::tempdir().unwrap();
    let path = with_damaged_sizes(dir.path());
    let image = |db: &GrafeoDB| db.file_manager().unwrap().active_header();
    let check = |db: &GrafeoDB| {
        for pattern in ["(c:Commit {id: 80000})", "(c:Commit {id: 3, size: -1.0})"] {
            assert_eq!(count(db, pattern), "[[Int64(1)]]", "{pattern}");
        }
    };

    let db = GrafeoDB::open(&path).unwrap();
    let opened = image(&db);
    db.execute(NEW_COMMIT).unwrap();
    db.execute("MATCH (c:Commit {id: 3}) SET c.size = -1.0")
        .unwrap();
    let error = db.close().expect_err("the damaged rows cannot be written");
    assert_storage_corrupted(&error, "the close");
    drop(db);

    for _ in 0..2 {
        let db = GrafeoDB::open_read_only(&path).unwrap();
        assert_eq!(image(&db), opened, "the image");
        check(&db);
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    check(&db);
    let error = db.close().expect_err("the replayed row is beside them");
    assert_storage_corrupted(&error, "the close after the replay");
}

/// A statement that writes the damaged property of a row, or deletes a row in its chunk, which may
/// have a value of it, is refused as it runs. It leaves nothing behind: the close that follows has
/// nothing to save.
#[test]
fn a_write_that_meets_the_damage_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = with_damaged_sizes(dir.path());
    for statement in [
        "INSERT (:Commit {id: 80000, size: 1.0})",
        "MATCH (c:Commit {id: 68999}) SET c.size = 1.0",
        "MATCH (c:Commit {id: 68999}) REMOVE c.size",
        "MATCH (c:Commit {id: 68999}) DETACH DELETE c",
        "MATCH (p:Person {name: 'Nelson'}) DETACH DELETE p",
    ] {
        let db = GrafeoDB::open(&path).unwrap();
        let nodes = count(&db, "(c)");
        let error = db.execute(statement).expect_err(statement);
        assert_storage_corrupted(&error, statement);
        assert_eq!(count(&db, "(c)"), nodes, "{statement}");
        db.close().unwrap();
    }
}

/// `compact()` takes deleted values whose history may go out of the file. When the chunk that holds
/// one is damaged it cannot, and says so: it never reports success with the value still there.
#[test]
fn compact_fails_when_the_damage_holds_a_value_it_must_remove() {
    compact_a_damaged_history(HistoryRetention::Forever, HistoryRetention::Off);
}

/// The same with a history that goes on, once the value is older than its window. The window still
/// holds a commit, of another graph, and no write marks the row group: only the time that passed
/// makes the value one to remove.
#[test]
fn compact_fails_when_the_damage_holds_a_value_past_the_window() {
    let window = HistoryRetention::Duration(Duration::from_secs(2));
    compact_a_damaged_history(window, window);
}

/// The same when the window gets shorter between the checkpoint and the `compact()`.
#[test]
fn compact_fails_when_the_damage_holds_a_value_past_a_shorter_window() {
    let window = HistoryRetention::Duration(Duration::from_millis(1));
    compact_a_damaged_history(HistoryRetention::Forever, window);
}

/// Writes a value, takes it away and keeps it in the file as history under the retention
/// `written`, then compacts with the retention `compacted`, which lets it go, right after a commit
/// in another graph: in a sound file, and in one whose chunks with the value are damaged.
fn compact_a_damaged_history(written: HistoryRetention, compacted: HistoryRetention) {
    const VALUE: &str = "java and gold chains";
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path, history: HistoryRetention| {
        GrafeoDB::with_config(Config::persistent(path).with_history_retention(history)).unwrap()
    };
    let mut cases = Vec::new();
    for change in [
        "MATCH (p:Person {name: 'Dinesh'}) REMOVE p.motto",
        "MATCH (p:Person {name: 'Dinesh'}) SET p.motto = 'ship it'",
        "MATCH (p:Person {name: 'Dinesh'}) DELETE p",
    ] {
        for damaged in [false, true] {
            let what = format!("{change}, damaged: {damaged}");
            let path = dir.path().join(format!("history-{}.grafeo", cases.len()));
            let db = open(&path, written);
            db.execute("CREATE GRAPH trips").unwrap();
            db.execute(&format!(
                "INSERT (:Person {{name: 'Dinesh', motto: '{VALUE}'}}), (:Person {{name: 'Jared'}})"
            ))
            .unwrap();
            db.execute(change).unwrap();
            db.wal_checkpoint().unwrap();
            let chunks = db.active_section_chunks(SectionType::LpgStore);
            db.close().unwrap();
            drop(db);

            let bytes = std::fs::read(&path).unwrap();
            let held: Vec<ChunkPlace> = chunks
                .into_iter()
                .map(|(_, place)| place)
                .filter(|place| {
                    let start = usize::try_from(place.offset).unwrap();
                    let end = start + usize::try_from(place.length).unwrap();
                    bytes[start..end]
                        .windows(VALUE.len())
                        .any(|window| window == VALUE.as_bytes())
                })
                .collect();
            assert!(!held.is_empty(), "{what}: the history holds the value");
            if damaged {
                for place in held {
                    damage(&path, place);
                }
            }
            cases.push((what, path, damaged));
        }
    }

    if let HistoryRetention::Duration(window) = compacted {
        std::thread::sleep(window + Duration::from_millis(500));
    }
    for (what, path, damaged) in cases {
        let mut db = open(&path, compacted);
        let trips = db.graph("trips").unwrap();
        trips.execute("INSERT (:City {name: 'Paris'})").unwrap();
        let result = db.compact();
        if damaged {
            let error = result.map(|_| ()).expect_err(&what);
            assert_storage_corrupted(&error, &what);
        } else {
            result.unwrap_or_else(|error| panic!("{what}: {error}"));
            assert!(!image_holds(&db, VALUE), "{what}: the value is gone");
            let jared = count(&db, "(c:Person {name: 'Jared'})");
            assert_eq!(jared, "[[Int64(1)]]", "{what}");
        }
    }
}

/// Without a WAL nothing keeps such a change but the open database: the close fails and says so,
/// and the same handle still reads the row.
#[test]
fn without_a_wal_a_failed_close_leaves_the_new_row_readable() {
    let dir = tempfile::tempdir().unwrap();
    let path = with_damaged_sizes(dir.path());
    let db = GrafeoDB::with_config(Config::persistent(&path).without_wal()).unwrap();
    db.execute(NEW_COMMIT).unwrap();
    let error = db.close().expect_err("the damaged rows cannot be written");
    assert_storage_corrupted(&error, "the close");
    assert_eq!(count(&db, "(c:Commit {id: 80000})"), "[[Int64(1)]]");
}

/// The way out of damaged rows is the backup: a full one from before the damage, and an incremental
/// one with the change that no checkpoint could write, restore to a whole file with every row.
#[test]
fn a_backup_from_before_the_damage_restores_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let backups = dir.path().join("backups");
    let db = GrafeoDB::open(&path).unwrap();
    let want = answers(&db);
    db.backup_full(&backups).unwrap();
    db.close().unwrap();
    damage_sizes(&path);

    let db = GrafeoDB::open(&path).unwrap();
    db.execute(NEW_COMMIT).unwrap();
    let last = db.backup_incremental(&backups).unwrap();
    let error = db.close().expect_err("the damaged rows cannot be written");
    assert_storage_corrupted(&error, "the close");
    drop(db);

    let restored = dir.path().join("restored.grafeo");
    GrafeoDB::restore_to_epoch(&backups, last.end_epoch, &restored).unwrap();
    let db = GrafeoDB::open(&restored).unwrap();
    assert_eq!(count(&db, "(c:Commit {id: 80000})"), "[[Int64(1)]]");
    db.execute("MATCH (c:Commit {id: 80000}) DELETE c").unwrap();
    assert_eq!(answers(&db), want, "every row of before the damage");
    let checked = db.validate().unwrap();
    assert!(
        checked.errors.is_empty() && checked.warnings.is_empty(),
        "{checked:?}"
    );
    db.close().unwrap();
}

/// `length` letters in an order `seed` gives, so they do not compress away.
fn letters(seed: usize, length: usize) -> String {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::try_from(seed + 1).unwrap();
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            char::from(b'a' + u8::try_from(state % 26).unwrap())
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The history limit, and `compact()`
// ---------------------------------------------------------------------------

/// The history limit forgets the same epochs after a reopen as before it, and the reopen loads
/// for it only the row group whose rows have a history. Without the limit it loads nothing.
#[test]
fn the_history_limit_loads_only_the_groups_with_history() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let open = |limit: Option<u64>| {
        let mut config =
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever);
        if let Some(bytes) = limit {
            config = config.with_history_retention_limit(bytes);
        }
        GrafeoDB::with_config(config).unwrap()
    };
    let limit = Some(256 * 1024);
    let db = open(limit);
    db.execute(&format!(
        "UNWIND range(1, {COMMITS}) AS i INSERT (:Commit {{id: i}})"
    ))
    .unwrap();
    let mut epochs = Vec::new();
    for round in 0..12 {
        db.execute(&format!(
            "MATCH (c:Commit {{id: 3}}) SET c.message = '{}'",
            letters(round, 48 * 1024)
        ))
        .unwrap();
        epochs.push(db.current_epoch());
    }
    db.gc();
    let at_every_epoch = |db: &GrafeoDB| -> Vec<String> {
        let read = "MATCH (c:Commit {id: 3}) RETURN c.message AS m";
        epochs
            .iter()
            .map(|epoch| match db.execute_at_epoch(read, *epoch) {
                Ok(result) => format!("{:?}", result.rows()),
                Err(error) => format!("refused: {error}"),
            })
            .collect()
    };
    let want = at_every_epoch(&db);
    let refused = want.iter().filter(|a| a.starts_with("refused")).count();
    assert!(0 < refused && refused < epochs.len(), "{refused} refused");
    db.close().unwrap();

    let db = open(limit);
    let loaded = resident(&db);
    assert!(
        !loaded.is_empty()
            && loaded
                .iter()
                .all(|part| part.starts_with("None nodes group 0 ")),
        "{loaded:?}"
    );
    assert_eq!(at_every_epoch(&db), want, "after the reopen");
    db.close().unwrap();
    let db = open(None);
    assert_nothing_resident(&db, "an open without the limit");
    db.close().unwrap();
}

/// `compact()` right after an open takes a deleted row's data out of the file, also where the
/// row's neighbours and the rest of its row group were never read.
#[test]
fn compact_after_an_open_takes_the_deleted_data_out_of_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let mut whole = GrafeoDB::open_in_memory(&path).unwrap();
    let mut db = GrafeoDB::open(&path).unwrap();
    assert!(image_holds(&db, "java and gold chains"));
    for db in [&mut whole, &mut db] {
        db.execute("MATCH (p:Person {name: 'Dinesh'}) DETACH DELETE p")
            .unwrap();
        db.compact().unwrap();
    }
    assert!(!image_holds(&db, "java and gold chains"));
    assert_eq!(answers(&db), answers(&whole));
    assert_eq!(kept_counts(&db), full_counts(&db));
    db.close().unwrap();
}

/// `compact()` right after an open, with no read before it, takes the vector of a node deleted
/// before that open out of the file: its numbers out of the rows, and what the saved index keeps of
/// it (a hash, its links, its code) out of the pieces. The checkpoint after the delete only listed
/// the node there.
#[test]
fn compact_after_an_open_takes_a_deleted_vector_out_of_the_file() {
    compact_a_deleted_vector(None);
}

/// The same when the file keeps the delete as history and it leaves the window after the open,
/// while a commit of another graph is still inside: nothing has loaded the node's row group then.
#[test]
fn compact_after_an_open_takes_a_deleted_vector_past_the_window_out_of_the_file() {
    compact_a_deleted_vector(Some(Duration::from_secs(2)));
}

/// Deletes a node with a vector, opens the file again after the history window (`None` for no
/// history) and compacts right after a commit in another graph.
fn compact_a_deleted_vector(window: Option<Duration>) {
    const FAR: [f32; 3] = [-50.123, -50.877, -51.377];
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("scenes.grafeo");
    let history = window.map_or(HistoryRetention::Off, HistoryRetention::Duration);
    let open = || {
        let config = Config::persistent(&path).with_history_retention(history);
        GrafeoDB::with_config(config).unwrap()
    };
    let numbers = || {
        let bytes = std::fs::read(&path).unwrap();
        FAR.iter()
            .filter(|number| {
                bytes
                    .windows(4)
                    .any(|window| window == number.to_le_bytes())
            })
            .count()
    };
    let in_index = |node: NodeId| {
        let (members, listed) = read_saved(&path, 0);
        members.contains_key(&node.as_u64()) || listed.contains(&node)
    };

    let db = open();
    db.execute("CREATE GRAPH trips").unwrap();
    db.create_vector_index(
        "Scene",
        "look",
        Some(3),
        Some("euclidean"),
        None,
        None,
        None,
    )
    .unwrap();
    for statement in [
        "UNWIND range(1, 200) AS i INSERT (:Scene {id: i, \
         look: vector([i / 201.0, i / 203.0, i / 207.0])})"
            .to_string(),
        format!("INSERT (:Scene {{id: 500, look: vector({FAR:?})}})"),
    ] {
        db.execute(&statement).unwrap();
    }
    let found = db
        .execute("MATCH (s:Scene {id: 500}) RETURN id(s)")
        .unwrap();
    let node = NodeId::new(u64::try_from(found.rows()[0][0].as_int64().unwrap()).unwrap());
    db.close().unwrap();
    drop(db);
    assert_eq!(numbers(), 3, "the vector before the delete");

    let db = open();
    db.execute("MATCH (s:Scene {id: 500}) DELETE s").unwrap();
    db.close().unwrap();
    drop(db);
    assert!(
        in_index(node),
        "the checkpoint after the delete keeps the pieces"
    );

    if let Some(window) = window {
        std::thread::sleep(window + Duration::from_millis(500));
    }
    let mut db = open();
    let trips = db.graph("trips").unwrap();
    trips.execute("INSERT (:City {name: 'Paris'})").unwrap();
    assert_nothing_resident(&db, "before the compact");
    db.compact().unwrap();
    db.close().unwrap();
    drop(db);
    assert_eq!(
        (numbers(), in_index(node)),
        (0, false),
        "the deleted vector's numbers in the file, and whether the saved index has its node"
    );

    let db = open();
    let near = db
        .vector_search("Scene", "look", &FAR, 201, None, None)
        .unwrap();
    assert_eq!(near.len(), 200, "the others are all found");
    db.close().unwrap();
}

/// A released file opens lazily from the first open after the checkpoint that upgraded it.
#[test]
fn an_upgraded_file_opens_lazily() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = released(dir.path());
    let want = released_answers(&GrafeoDB::open_in_memory(&path).unwrap());
    let db = GrafeoDB::open(&path).unwrap();
    db.wal_checkpoint().unwrap();
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    assert_nothing_resident(&db, "the upgraded file");
    assert_eq!(kept_counts(&db), full_counts(&db));
    assert_eq!(released_answers(&db), want);
    db.close().unwrap();
}
