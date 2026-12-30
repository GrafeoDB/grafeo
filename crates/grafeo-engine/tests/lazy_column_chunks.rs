//! #713, patch 1, step 4b: a property column's chunks are parts, on file after a lazy open and
//! loaded by the reads and writes that meet them.
//!
//! - **Every read kind answers as in memory:** a point get, `has_value` (`IS NULL`), a whole row,
//!   a key-column scan and an index lookup's check, each after every clean part was dropped,
//!   equal the same reads on an open that keeps everything; each loads a column chunk, so the
//!   chunks were on file.
//! - **A group that keeps history is one part:** it lists no column chunks of its own, and an
//!   as-of read of an old version loads it whole, once.
//! - **A loaded chunk is charged:** a column chunk read back from the file counts in the
//!   database's graph storage until it is dropped again.
//! - **Zone maps stay in memory:** a range scan loads only the chunks of its column whose rows it
//!   overlaps, and a range past every value loads none.
//! - **A write loads exactly what its op reads:** a store write after a checkpoint and a drop
//!   loads the parts its op names (every chunk of each column it reads or writes, in the row's
//!   group), plus the superset ruled for index maintenance (an indexed key's write: the label
//!   part of each index's label; a label write: every label part, and every chunk of each key an
//!   index on that label covers; a vector-indexed key's write: also the versions and the key's
//!   chunks of every group holding a member).
//! - **Reads are never refused:** under a small memory limit, reads that load more than the limit
//!   leaves answer as in memory, round after round, with no `GRAFEO-S001`.
//!
//! Parts are named as `part_refs()` shows them (`versions`, `label N`, `column K chunk C`), and a
//! part is loaded by a statement when it was on file before it and is in memory after it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main lazy_column_chunks::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "sql-pgq",
    feature = "grafeo-file",
    feature = "vector-index",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams are on the raw store, which no session shows"
)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use grafeo_common::storage::ChunkCaps;
use grafeo_common::testing::chunk_caps::with_chunk_caps;
use grafeo_common::types::{EpochId, NodeId, Value};
use grafeo_engine::GrafeoDB;
use grafeo_engine::config::{Config, HistoryRetention};

/// Cities: two store row groups (65,536 rows each), ids 1 to 65,536 in the first.
const CITIES: i64 = 66_000;

/// Rows per column chunk in the fixture's file: 16 chunks to a row group, so a range can skip
/// some of a group's chunks.
const CHUNK_ROWS: u32 = 4096;

/// The cities that hold a vector: four at the start of each row group.
const VECTOR_CITIES: [i64; 8] = [1, 2, 3, 4, 65_537, 65_538, 65_539, 65_540];

/// A closed fixture and the epoch its old versions are read at.
struct Fixture {
    path: PathBuf,
    /// Before the changes the as-of reads look behind.
    epoch: EpochId,
}

/// `db` with every part of its file in memory, as an open reads an older file: the resident side of
/// a comparison.
fn loaded(db: GrafeoDB) -> GrafeoDB {
    db.store().unwrap().load_every_part().unwrap();
    db
}

/// Opens `path` without history, under `limit` when given.
fn open(path: &Path, limit: Option<usize>) -> GrafeoDB {
    open_with(path, limit, HistoryRetention::Off)
}

/// Opens `path` keeping every old version.
fn open_with_history(path: &Path) -> GrafeoDB {
    open_with(path, None, HistoryRetention::Forever)
}

/// Opens `path` with `history`, under `limit` when given.
fn open_with(path: &Path, limit: Option<usize>, history: HistoryRetention) -> GrafeoDB {
    let config = Config::persistent(path).with_history_retention(history);
    let config = match limit {
        Some(limit) => config.with_memory_limit(limit),
        None => config,
    };
    GrafeoDB::with_config(config).unwrap()
}

/// Two row groups of cities with an integer, a string, a float and a sparse column; a property
/// index on `:City(name)` and one on `:Capital(name)`; a vector index on `:City(vec)` whose
/// members sit in both groups; one capital in the first group. After the epoch it returns, a
/// rename, two new values and a removed one, so old versions differ from the current ones.
/// Written with `CHUNK_ROWS` rows to a column chunk, without history.
fn fixture(dir: &Path) -> Fixture {
    fixture_with(dir, HistoryRetention::Off)
}

/// [`fixture`] keeping every old version, so the groups it changes keep history.
fn history_fixture(dir: &Path) -> Fixture {
    fixture_with(dir, HistoryRetention::Forever)
}

/// [`fixture`] with `history`.
fn fixture_with(dir: &Path, history: HistoryRetention) -> Fixture {
    let caps = ChunkCaps {
        max_rows: CHUNK_ROWS,
        ..ChunkCaps::DEFAULT
    };
    with_chunk_caps(caps, || build(dir, history))
}

/// The statements of [`fixture`], run on this thread.
fn build(dir: &Path, history: HistoryRetention) -> Fixture {
    let path = dir.join("columns.grafeo");
    let db = open_with(&path, None, history);
    let mut statements = vec![
        "CREATE INDEX city_name FOR (c:City) ON (c.name)".to_string(),
        "CREATE INDEX capital_name FOR (c:Capital) ON (c.name)".to_string(),
        "CREATE VECTOR INDEX city_vec ON :City(vec) DIMENSION 2 METRIC 'euclidean'".to_string(),
        format!(
            "UNWIND range(1, {CITIES}) AS i INSERT (:City {{id: i, name: 'city ' || CAST(i AS STRING), \
             pop: CAST(i AS FLOAT) / 4.0, note: CASE WHEN i % 3 = 0 THEN null ELSE 'n' END}})"
        ),
        "MATCH (c:City {id: 30}) SET c:Capital".to_string(),
    ];
    statements.extend(
        VECTOR_CITIES
            .iter()
            .map(|id| format!("MATCH (c:City {{id: {id}}}) SET c.vec = vector([{id}.0, 1.0])")),
    );
    for statement in &statements {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
    db.wal_checkpoint().unwrap();
    let epoch = db.current_epoch();
    for statement in [
        "MATCH (c:City {id: 40000}) SET c.name = 'moved'",
        "MATCH (c:City) WHERE c.id IN [5, 65545] SET c.pop = -1.0",
        "MATCH (c:City {id: 7}) REMOVE c.note",
    ] {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
    db.close().unwrap();
    Fixture { path, epoch }
}

/// A copy of the closed fixture at `name` in `dir`.
fn copy_of(fixture: &Fixture, dir: &Path, name: &str) -> PathBuf {
    let to = dir.join(name);
    std::fs::copy(&fixture.path, &to).unwrap();
    to
}

/// The node ids of the cities `ids`, by city id.
fn node_ids(db: &GrafeoDB, ids: &[i64]) -> BTreeMap<i64, NodeId> {
    let list = ids
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let found: BTreeMap<i64, NodeId> = db
        .execute(&format!(
            "MATCH (c:City) WHERE c.id IN [{list}] RETURN c.id AS city, id(c) AS node"
        ))
        .unwrap()
        .rows()
        .iter()
        .map(|row| match row.as_slice() {
            [Value::Int64(city), Value::Int64(node)] => {
                (*city, NodeId::new(u64::try_from(*node).unwrap()))
            }
            other => panic!("a city and its node id: {other:?}"),
        })
        .collect();
    assert_eq!(found.len(), ids.len(), "every city: {found:?}");
    found
}

/// A part of a node row group of the default graph, as `part_refs()` names it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum NodePart {
    Versions { group: u64 },
    Label { group: u64, label: u32 },
    Column { group: u64, key: u32, chunk: u32 },
    Other { group: u64, name: String },
}

impl NodePart {
    fn parse(group: u64, name: &str) -> Self {
        let words: Vec<&str> = name.split(' ').collect();
        match words.as_slice() {
            ["versions"] => Self::Versions { group },
            ["label", label] => Self::Label {
                group,
                label: label.parse().unwrap(),
            },
            ["column", key, "chunk", chunk] => Self::Column {
                group,
                key: key.parse().unwrap(),
                chunk: chunk.parse().unwrap(),
            },
            _ => Self::Other {
                group,
                name: name.to_string(),
            },
        }
    }

    fn is_label(&self) -> bool {
        matches!(self, Self::Label { .. })
    }
}

/// The parts of the default graph's node groups, each with whether it is in memory.
fn node_parts(db: &GrafeoDB) -> BTreeMap<NodePart, bool> {
    db.store()
        .unwrap()
        .part_refs()
        .iter()
        .filter(|part| part.graph.is_none() && part.table == "nodes")
        .map(|part| (NodePart::parse(part.group, &part.part), part.resident))
        .collect()
}

/// The node parts on file once every clean part is dropped.
fn on_file(db: &GrafeoDB) -> BTreeSet<NodePart> {
    db.store().unwrap().drop_clean_parts();
    node_parts(db)
        .into_iter()
        .filter(|(_, resident)| !resident)
        .map(|(part, _)| part)
        .collect()
}

/// The parts `run` loads: on file after every clean part is dropped, in memory after `run`, or
/// no longer listed (a write loaded it and changed it: a changed part names no chunk).
fn loaded_by(db: &GrafeoDB, run: impl FnOnce()) -> BTreeSet<NodePart> {
    let before = on_file(db);
    run();
    let after = node_parts(db);
    before
        .into_iter()
        .filter(|part| after.get(part).copied().unwrap_or(true))
        .collect()
}

/// A commit after the last write, then a collect: the read horizon passes that write, so the
/// collect takes its old values and stamps (a write's own old value lives until a later commit).
/// The commit goes to a graph of its own, so the graphs the tests read keep their rows.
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

/// The column chunks among `parts`, as (group, key, chunk).
fn columns(parts: &BTreeSet<NodePart>) -> BTreeSet<(u64, u32, u32)> {
    parts
        .iter()
        .filter_map(|part| match part {
            NodePart::Column { group, key, chunk } => Some((*group, *key, *chunk)),
            _ => None,
        })
        .collect()
}

/// The one property key whose chunks `parts` holds, with those chunks as (group, chunk).
fn one_key(parts: &BTreeSet<NodePart>, what: &str) -> (u32, BTreeSet<(u64, u32)>) {
    let chunks = columns(parts);
    let keys: BTreeSet<u32> = chunks.iter().map(|(_, key, _)| *key).collect();
    assert_eq!(keys.len(), 1, "{what} reads one column: {chunks:?}");
    let key = *keys.first().unwrap();
    let chunks = chunks
        .into_iter()
        .map(|(group, _, chunk)| (group, chunk))
        .collect();
    (key, chunks)
}

/// The key id of property `key`: the one column a point read of it on `node` loads.
fn key_id(db: &GrafeoDB, node: NodeId, key: &str) -> u32 {
    let query = format!(
        "MATCH (c) WHERE id(c) = {} RETURN c.{key} AS v",
        node.as_u64()
    );
    let parts = loaded_by(db, || {
        db.execute(&query).unwrap();
    });
    one_key(&parts, &query).0
}

/// The label id of `label`: the one label part a scan of its nodes loads.
fn label_id(db: &GrafeoDB, label: &str) -> u32 {
    let query = format!("MATCH (n:{label}) RETURN min(n.id) AS m");
    let parts = loaded_by(db, || {
        db.execute(&query).unwrap();
    });
    let labels: BTreeSet<u32> = parts
        .iter()
        .filter_map(|part| match part {
            NodePart::Label { label, .. } => Some(*label),
            _ => None,
        })
        .collect();
    assert_eq!(labels.len(), 1, "{query} reads one label: {parts:?}");
    *labels.first().unwrap()
}

// ---------------------------------------------------------------------------
// Every read kind after a lazy open
// ---------------------------------------------------------------------------

/// A read of condition 6 and what it answered.
type Read<'a> = (&'static str, Box<dyn Fn() -> String + 'a>);

/// The read kinds of condition 6 on `db`.
fn read_kinds(db: &GrafeoDB) -> Vec<Read<'_>> {
    let ids = node_ids(db, &[3, 7, 20, 65_545, 65_990]);
    let node = |city: i64| ids[&city];
    let (n3, n7, n20) = (node(3), node(7), node(20));
    let (n65545, n65990) = (node(65_545), node(65_990));
    let rows = move |query: String| {
        format!(
            "{:?}",
            db.execute(&query)
                .unwrap_or_else(|error| panic!("{query}: {error}"))
                .rows()
        )
    };
    let whole_row = move |node: NodeId| {
        let found = db.get_node(node).unwrap().expect("the city");
        let mut properties: Vec<String> = found
            .properties
            .iter()
            .map(|(key, value)| format!("{key:?}={value:?}"))
            .collect();
        properties.sort();
        format!("{:?} {properties:?}", found.labels)
    };
    vec![
        (
            "a point get in each group",
            Box::new(move || {
                rows(format!(
                    "MATCH (c) WHERE id(c) IN [{}, {}] RETURN c.id AS id, c.pop AS pop \
                     ORDER BY id",
                    n20.as_u64(),
                    n65990.as_u64()
                ))
            }),
        ),
        (
            "has_value: a value, an absent one, a removed one",
            Box::new(move || {
                rows(format!(
                    "MATCH (c) WHERE id(c) IN [{}, {}, {}] RETURN c.id AS id, \
                     c.note IS NULL AS absent ORDER BY id",
                    n20.as_u64(),
                    n3.as_u64(),
                    n7.as_u64()
                ))
            }),
        ),
        (
            "a whole row in each group",
            Box::new(move || format!("{} | {}", whole_row(n20), whole_row(n65545))),
        ),
        (
            "a whole row through GQL",
            Box::new(move || {
                rows(format!(
                    "MATCH (c) WHERE id(c) = {} RETURN properties(c) AS p",
                    n65990.as_u64()
                ))
            }),
        ),
        (
            "a key-column scan",
            Box::new(move || rows("MATCH (c:City) RETURN sum(c.pop) AS s".to_string())),
        ),
        (
            "a vector search, whose walk measures members in both groups",
            Box::new(move || {
                format!(
                    "{:?}",
                    db.vector_search("City", "vec", &[3.0, 1.0], 5, None, None)
                        .unwrap()
                )
            }),
        ),
        (
            "a batch vector search",
            Box::new(move || {
                format!(
                    "{:?}",
                    db.batch_vector_search(
                        "City",
                        "vec",
                        &[vec![3.0, 1.0], vec![65_539.0, 1.0]],
                        3,
                        None,
                        None
                    )
                    .unwrap()
                )
            }),
        ),
        (
            "an index lookup's check: the new name, the old one, an unchanged one",
            Box::new(move || {
                rows(
                    "UNWIND ['moved', 'city 40000', 'city 65990'] AS n \
                     MATCH (c:City {name: n}) RETURN n, c.id AS id ORDER BY id"
                        .to_string(),
                )
            }),
        ),
    ]
}

/// After a lazy open with every column chunk on file, each read kind answers as on an open that
/// keeps every part, and loads a column chunk (so the chunk was on file before it).
#[test]
fn every_read_kind_with_column_chunks_on_file_equals_in_memory() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let resident = copy_of(&fixture, dir.path(), "resident.grafeo");
    let resident = loaded(open(&resident, None));
    let lazy = open(&copy_of(&fixture, dir.path(), "lazy.grafeo"), None);
    let store = lazy.store().unwrap();

    let expected: Vec<String> = read_kinds(&resident)
        .into_iter()
        .map(|(_, read)| read())
        .collect();
    for ((kind, read), want) in read_kinds(&lazy).into_iter().zip(&expected) {
        assert!(
            on_file(&lazy)
                .iter()
                .any(|part| matches!(part, NodePart::Column { .. })),
            "{kind}: the drop puts column chunks on file"
        );
        let fetched = store.residency_counts().chunks_fetched;
        let mut got = String::new();
        let loaded = loaded_by(&lazy, || got = read());
        assert_eq!(&got, want, "{kind}");
        assert!(
            !columns(&loaded).is_empty(),
            "{kind}: the read loaded a column chunk from the file"
        );
        assert!(store.residency_counts().chunks_fetched > fetched, "{kind}");
    }
    drop(store);
    resident.close().unwrap();
    lazy.close().unwrap();
}

/// The undo of a vector member's write with the index's other group on file: a create, rolled
/// back and rolled back to a savepoint, a bulk create of members (one range) and a set of a
/// member's vector (its before-image goes back into the index). The undo loads what the index
/// reads, as the write did, so the rollback succeeds and a search answers as on an open that
/// never saw the write.
#[test]
fn a_rolled_back_vector_member_leaves_the_index_while_its_other_group_is_on_file() {
    type Write = fn(&grafeo_engine::Session);
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let resident = copy_of(&fixture, dir.path(), "resident.grafeo");
    let resident = loaded(open(&resident, None));
    let lazy = open(&copy_of(&fixture, dir.path(), "lazy.grafeo"), None);
    let search = |db: &GrafeoDB| {
        format!(
            "{:?}",
            db.vector_search("City", "vec", &[3.0, 1.0], 5, None, None)
                .unwrap()
        )
    };
    let want = search(&resident);
    // Each write is in the second group; the members 1 to 4 are in the first.
    let create: Write = |session| {
        session
            .execute("INSERT (:City {id: 70000, vec: vector([3.0, 1.0])})")
            .unwrap();
    };
    let cases: [(&str, bool, Write); 4] = [
        ("a create", false, create),
        ("a create, to a savepoint", true, create),
        ("a bulk create", false, |session| {
            session
                .batch_create_nodes("City", "vec", vec![vec![3.0, 1.0], vec![4.0, 1.0]])
                .unwrap();
        }),
        ("a set of a member's vector", false, |session| {
            session
                .execute("MATCH (c:City {id: 65538}) SET c.vec = vector([3.0, 1.0])")
                .unwrap();
        }),
    ];
    for (case, savepoint, write) in cases {
        let mut session = lazy.session();
        session.begin_transaction().unwrap();
        if savepoint {
            session.savepoint("before").unwrap();
        }
        write(&session);
        assert!(
            on_file(&lazy).iter().any(|part| matches!(
                part,
                NodePart::Versions { group: 0 } | NodePart::Column { group: 0, .. }
            )),
            "{case}: the first group's members are on file"
        );
        if savepoint {
            session
                .rollback_to_savepoint("before")
                .unwrap_or_else(|error| panic!("{case}: the rollback to it: {error}"));
            assert_eq!(search(&lazy), want, "{case}: after the rollback to it");
        }
        session
            .rollback()
            .unwrap_or_else(|error| panic!("{case}: the rollback: {error}"));
        assert_eq!(search(&lazy), want, "{case}: after the rollback");
    }
    resident.close().unwrap();
    lazy.close().unwrap();
}

/// A part's load that meets damage in the file sets the file's damage latch, as a read of the
/// image does: a read-write open of a file 0.6.3 wrote builds its vector index and counts the
/// build as a change, and once a load met damage its close leaves the file byte for byte as it
/// was. Unix only: Windows locks the open file against the write that damages it.
#[cfg(unix)]
#[test]
fn a_load_that_meets_damage_leaves_the_file_as_it_was_at_the_close() {
    use std::io::{Seek, SeekFrom, Write};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vectors.grafeo");
    std::fs::copy("tests/fixtures/released/0.6.3/vectors.grafeo", &path).unwrap();
    let db = open(&path, None);
    let store = db.store().unwrap();
    store.drop_clean_parts();
    // A part the read below loads: the versions, a label or a column of the docs.
    let place = store
        .part_refs()
        .into_iter()
        .find(|part| {
            part.graph.is_none()
                && part.table == "nodes"
                && !part.resident
                && (part.part == "versions"
                    || part.part.starts_with("label ")
                    || part.part.starts_with("column "))
        })
        .expect("a part of the docs on file")
        .refs[0]
        .1;
    drop(store);
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.seek(SeekFrom::Start(place.offset + place.length / 2))
        .unwrap();
    let mut byte = [0u8];
    std::io::Read::read_exact(&mut file, &mut byte).unwrap();
    file.seek(SeekFrom::Start(place.offset + place.length / 2))
        .unwrap();
    file.write_all(&[!byte[0]]).unwrap();
    file.sync_all().unwrap();
    drop(file);
    let damaged = std::fs::read(&path).unwrap();

    db.execute("MATCH (d:Doc) RETURN d.n, d.emb")
        .expect_err("the read meets the damaged chunk");
    db.close().unwrap();
    assert!(
        std::fs::read(&path).unwrap() == damaged,
        "the close leaves the damaged file as it was"
    );
}

/// A column chunk loaded from the file is charged to the database's graph storage, as an
/// open's chunks are, until it is dropped again: a whole row read loads chunks its columns read
/// through point views, which stay chunks, and dropping them gives their charge back.
#[test]
fn a_loaded_column_chunk_is_charged_until_it_is_dropped() {
    use grafeo_common::memory::buffer::MemoryRegion;
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let db = open(&copy_of(&fixture, dir.path(), "charged.grafeo"), None);
    let store = db.store().unwrap();
    let storage = || {
        db.buffer_manager()
            .stats()
            .region_usage(MemoryRegion::GraphStorage)
    };
    let node = node_ids(&db, &[20])[&20].as_u64();
    let loaded = loaded_by(&db, || {
        db.execute(&format!(
            "MATCH (c) WHERE id(c) = {node} RETURN properties(c)"
        ))
        .unwrap();
    });
    assert!(
        !columns(&loaded).is_empty(),
        "the read loads column chunks: {loaded:?}"
    );
    let held = storage();
    assert!(store.drop_clean_parts() > 0, "the loaded chunks drop");
    let dropped = storage();
    assert!(
        dropped < held,
        "the drop gives the loaded chunks' charge back: {held} bytes, then {dropped}"
    );
    drop(store);
    db.close().unwrap();
}

/// A filtered count and average over one column (read as one fold over the column's range)
/// with the column on file answers as in memory, counting each row once however its chunks
/// load. Today a group's column loads whole at the fold's first miss in it; once a range loads
/// only the chunks it overlaps (the expected failures above), loads come between rows.
#[test]
fn a_range_fold_over_chunks_on_file_counts_each_row_once() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let resident = copy_of(&fixture, dir.path(), "resident.grafeo");
    let resident = loaded(open(&resident, None));
    let lazy = open(&copy_of(&fixture, dir.path(), "lazy.grafeo"), None);
    let query = "MATCH (c:City) WHERE c.pop > 100.0 RETURN count(*) AS n, avg(c.pop) AS mean";
    let answer = |db: &GrafeoDB| format!("{:?}", db.execute(query).unwrap().rows());
    let want = answer(&resident);
    let mut got = String::new();
    let loaded = loaded_by(&lazy, || got = answer(&lazy));
    assert_eq!(got, want);
    assert!(
        columns(&loaded).len() > 1,
        "the fold meets more than one chunk on file: {loaded:?}"
    );
    resident.close().unwrap();
    lazy.close().unwrap();
}

/// A fold over a column with a hole (a chunk on file between two in memory, as point reads of rows
/// of the outer chunks leave it) answers as in memory: it stops at the hole, the load brings the
/// middle chunk, and the fold goes on from the row it stopped at, each row once. The hole lies in
/// the range's column, in a column the fold reads beside it, or the read column is only on file in
/// the group while its chunks hold a few rows only.
#[test]
fn a_range_fold_over_a_hole_counts_each_row_once() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let resident = loaded(open(
        &copy_of(&fixture, dir.path(), "resident.grafeo"),
        None,
    ));
    let lazy = open(&copy_of(&fixture, dir.path(), "lazy.grafeo"), None);
    let ids = node_ids(&lazy, &[100, 9_000, VECTOR_CITIES[0]]);
    let pop = key_id(&lazy, ids[&100], "pop");
    let city = key_id(&lazy, ids[&100], "id");
    let vec = key_id(&lazy, ids[&VECTOR_CITIES[0]], "vec");
    let query = "MATCH (c:City) WHERE c.pop > 100.0 \
                 RETURN count(*) AS n, avg(c.pop) AS mean, sum(c.id) AS ids, \
                 count(c.vec) AS vectors";
    let answer = |db: &GrafeoDB| format!("{:?}", db.execute(query).unwrap().rows());
    let want = answer(&resident);
    let read_whole = |name: &str| {
        lazy.execute(&format!(
            "MATCH (c:City) WHERE c.{name} IS NOT NULL RETURN count(*) AS n"
        ))
        .unwrap();
    };
    let read_at = |name: &str, city: i64| {
        lazy.execute(&format!(
            "MATCH (c) WHERE id(c) = {} RETURN c.{name} AS v",
            ids[&city].as_u64()
        ))
        .unwrap();
    };
    // (what the hole is in, its key, the chunks of the first group it leaves on file, the
    // columns read whole).
    let cases: [(&str, u32, &[u32], &[&str]); 3] = [
        ("the range's column", pop, &[1], &["id", "vec"]),
        ("a column read beside it", city, &[1], &["pop", "vec"]),
        ("a column only on file", vec, &[0], &["pop", "id"]),
    ];
    for (what, key, holes, whole) in cases {
        lazy.store().unwrap().drop_clean_parts();
        if key != vec {
            let name = if key == pop { "pop" } else { "id" };
            read_at(name, 100);
            read_at(name, 9_000);
        }
        for name in whole {
            read_whole(name);
        }
        let parts = node_parts(&lazy);
        let chunk = |chunk: u32| {
            parts.get(&NodePart::Column {
                group: 0,
                key,
                chunk,
            })
        };
        for hole in holes {
            assert_eq!(chunk(*hole), Some(&false), "{what}: the hole is on file");
        }
        if key != vec {
            assert_eq!(chunk(0), Some(&true), "{what}: the chunk before the hole");
            assert_eq!(chunk(2), Some(&true), "{what}: the chunk after the hole");
        }
        assert_eq!(answer(&lazy), want, "{what}");
        let parts = node_parts(&lazy);
        for hole in holes {
            assert_ne!(
                parts.get(&NodePart::Column {
                    group: 0,
                    key,
                    chunk: *hole,
                }),
                Some(&false),
                "{what}: the fold loaded the hole"
            );
        }
    }
    resident.close().unwrap();
    lazy.close().unwrap();
}

/// One visit over a column hot in its first group (its numbers, tested in place), cold in the
/// second (its chunks) and with update chains in the third (each value read at the view): the
/// range fold and both range scans answer as the filter does, under a snapshot older than the
/// chained writes and after it.
#[test]
fn a_range_read_switches_its_test_per_group() {
    use std::collections::HashMap;

    use grafeo_engine::query::optimizer::{PlannerRule, PlannerRules};

    const GROUP: i64 = 65_536;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("switch.grafeo");
    {
        let db = open(&path, None);
        db.execute(&format!(
            "UNWIND range(1, {}) AS i INSERT (:L {{row: i, k: i % 1000}})",
            2 * GROUP + 1_000
        ))
        .unwrap();
        db.close().unwrap();
    }
    let db = open(&path, None);
    // A write thaws the first group's column; the settle takes the write's old value.
    db.execute("MATCH (n:L {row: 1}) SET n.k = 999").unwrap();
    settle(&db);
    let fold = "MATCH (n:L) WHERE n.k > $v RETURN count(*), sum(n.row), min(n.k), max(n.k)";
    let unlabeled = "MATCH (n) WHERE n.k > $v RETURN count(*), sum(n.row), min(n.k), max(n.k)";
    let all = PlannerRules::all();
    // (reader, rules, query): the fold, the label's range scan, the range scan of every node.
    let readers = [
        ("fold", all, fold),
        ("label scan", all.with(PlannerRule::RangeFold, false), fold),
        ("node scan", all, unlabeled),
    ];
    let bounds = [
        Value::Int64(500),
        Value::Int64(-1),
        Value::Float64(499.5),
        Value::Float64(f64::NAN),
        Value::from("5"),
    ];
    let run = |session: &mut grafeo_engine::session::Session,
               rules: PlannerRules,
               query: &str,
               bound: &Value| {
        session.set_planner_rules(rules);
        let rows = session
            .execute_with_params(query, HashMap::from([("v".to_string(), bound.clone())]))
            .map_or_else(
                |error| format!("error: {error}"),
                |result| format!("{:?}", result.rows()),
            );
        session.set_planner_rules(PlannerRules::all());
        rows
    };
    let agree = |session: &mut grafeo_engine::session::Session, when: &str| {
        let mut answers = Vec::new();
        for bound in &bounds {
            let wanted = run(session, PlannerRules::plain(), fold, bound);
            for (reader, rules, query) in readers {
                let got = run(session, rules, query, bound);
                assert_eq!(got, wanted, "{when}: the {reader} with {bound:?}");
            }
            answers.push(wanted);
        }
        answers
    };
    let mut reader = db.session();
    for (reader_name, rules, query) in readers {
        reader.set_planner_rules(rules);
        let plan = reader
            .execute(&format!("EXPLAIN {}", query.replace("$v", "500")))
            .unwrap()
            .rows()[0][0]
            .as_str()
            .unwrap()
            .to_string();
        let shows = if reader_name == "fold" {
            "RangeFold"
        } else {
            "[range: k]"
        };
        assert!(plan.contains(shows), "the {reader_name} runs: {plan}");
    }
    reader.set_planner_rules(PlannerRules::all());
    reader.begin_transaction().unwrap();
    let before = agree(&mut reader, "before the writes");
    // Writes the reader does not see in the third group, into the range and out of it.
    db.execute(&format!(
        "MATCH (n:L) WHERE n.row > {} AND n.row <= {} SET n.k = (n.k + 500) % 1000",
        2 * GROUP,
        2 * GROUP + 200
    ))
    .unwrap();
    // A point read of a row in the second group, whose column is chunks.
    let node = node_ids_of(&db, GROUP + 5);
    let k = key_id(&db, node, "k");
    let chunked: BTreeSet<u64> = node_parts(&db)
        .into_keys()
        .filter_map(|part| match part {
            NodePart::Column { group, key, .. } if key == k => Some(group),
            _ => None,
        })
        .collect();
    assert_eq!(
        chunked,
        BTreeSet::from([1]),
        "only the second group's column is chunks; the writes thawed the others"
    );
    assert_eq!(
        agree(&mut reader, "under the old snapshot"),
        before,
        "the old snapshot reads what it saw"
    );
    reader.rollback().unwrap();
    let after = agree(&mut reader, "after it");
    assert_ne!(after, before, "the writes show after the snapshot");
    db.close().unwrap();
}

/// The node of the `:L` node whose `row` is `row`.
fn node_ids_of(db: &GrafeoDB, row: i64) -> NodeId {
    match db
        .execute(&format!("MATCH (n:L {{row: {row}}}) RETURN id(n) AS node"))
        .unwrap()
        .rows()
    {
        [found] => match found.as_slice() {
            [Value::Int64(node)] => NodeId::new(u64::try_from(*node).unwrap()),
            other => panic!("a node id: {other:?}"),
        },
        other => panic!("one node: {other:?}"),
    }
}

/// A node group that keeps history lists no column chunks of its own: it is one part, and an
/// as-of read of an old version with it on file loads it once, whole, and reads the old values.
/// The fixture changes a city in each group after the epoch, so both groups keep history and
/// the scan loads each whole.
#[test]
fn a_group_that_keeps_history_loads_whole_for_an_old_version() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = history_fixture(dir.path());
    // Cities 5, 7 and 40,000 lie in the first group, whose changes after the epoch it keeps.
    let query = "MATCH (c:City) WHERE c.id IN [5, 7, 40000] RETURN c.id AS id, c.name AS name, \
                 c.pop AS pop, c.note AS note ORDER BY id";
    let expected = {
        let path = copy_of(&fixture, dir.path(), "resident.grafeo");
        let db = loaded(open_with_history(&path));
        let rows = format!(
            "{:?}",
            db.execute_at_epoch(query, fixture.epoch).unwrap().rows()
        );
        db.close().unwrap();
        rows
    };
    assert!(
        expected.contains("city 40000") && expected.contains("1.25"),
        "the old name and pop: {expected}"
    );
    let path = copy_of(&fixture, dir.path(), "lazy.grafeo");
    let db = loaded(open_with_history(&path));
    let store = db.store().unwrap();
    // Its chains pin it to memory; this drop takes such groups too.
    assert!(store.drop_every_part() > 0);
    let first_group: Vec<NodePart> = node_parts(&db)
        .into_keys()
        .filter(|part| match part {
            NodePart::Versions { group }
            | NodePart::Label { group, .. }
            | NodePart::Column { group, .. }
            | NodePart::Other { group, .. } => *group == 0,
        })
        .collect();
    assert_eq!(
        first_group,
        [NodePart::Other {
            group: 0,
            name: "whole".to_string()
        }],
        "the group is one part"
    );
    let before = store.residency_counts();
    let got = format!(
        "{:?}",
        db.execute_at_epoch(query, fixture.epoch).unwrap().rows()
    );
    let after = store.residency_counts();
    assert_eq!(got, expected);
    assert_eq!(
        after.wholes_loaded,
        before.wholes_loaded + 2,
        "each group loaded whole"
    );
    assert_eq!(
        after.parts_loaded,
        before.parts_loaded + 2,
        "no other part loaded"
    );
    let again = format!(
        "{:?}",
        db.execute_at_epoch(query, fixture.epoch).unwrap().rows()
    );
    assert_eq!(again, expected);
    assert_eq!(
        store.residency_counts(),
        after,
        "the second read loads nothing: once"
    );
    assert!(
        !node_parts(&db)
            .keys()
            .any(|part| matches!(part, NodePart::Column { group: 0, .. })),
        "a loaded group lists no column chunks either"
    );
    drop(store);
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Zone maps stay in memory
// ---------------------------------------------------------------------------

/// The range scans over column `key`, whose city `i` holds `value_of(i)`: the whole range loads
/// every chunk of the column, cities 65,530 to 65,540 lie in the first group's last chunk and the
/// second group's first (`CHUNK_ROWS` rows each), and a range past every value loads no chunk.
fn assert_range_scans_load_only_what_they_overlap(key: &str, value_of: impl Fn(i64) -> String) {
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let resident = copy_of(&fixture, dir.path(), "resident.grafeo");
    let resident = loaded(open(&resident, None));
    let db = open(&fixture.path, None);
    let range = |low: i64, high: i64| {
        let (low, high) = (value_of(low), value_of(high));
        format!(
            "SELECT v FROM GRAPH_TABLE (MATCH (c:City) WHERE c.{key} >= {low} AND c.{key} <= {high} \
             COLUMNS (c.{key} AS v)) ORDER BY v"
        )
    };
    let answer = |db: &GrafeoDB, query: &str| {
        format!(
            "{:?}",
            db.session()
                .execute_language(query, "sql", None)
                .unwrap_or_else(|error| panic!("{query}: {error}"))
                .rows()
        )
    };

    let whole = loaded_by(&db, || {
        answer(&db, &range(0, 1_000_000));
    });
    let (id_key, every) = one_key(&whole, "the whole column");
    let last_of_first = every
        .iter()
        .filter(|(group, _)| *group == 0)
        .map(|(_, chunk)| *chunk)
        .max()
        .expect("the first group's chunks");
    assert!(last_of_first > 0, "the first group has several chunks");
    assert!(every.contains(&(1, 0)), "the second group's first chunk");

    let query = range(65_530, 65_540);
    let mut got = String::new();
    let narrow = loaded_by(&db, || got = answer(&db, &query));
    assert_eq!(got, answer(&resident, &query), "the narrow range answers");
    assert_eq!(
        columns(&narrow),
        BTreeSet::from([(0, id_key, last_of_first), (1, id_key, 0)]),
        "the narrow range loads the two chunks it overlaps"
    );

    let past = range(70_000, 80_000);
    let mut got = String::new();
    let none = loaded_by(&db, || got = answer(&db, &past));
    assert_eq!(got, "[]");
    assert_eq!(
        columns(&none),
        BTreeSet::new(),
        "a range past every value loads no chunk"
    );
    resident.close().unwrap();
    db.close().unwrap();
}

/// A range scan after a lazy open loads only the chunks of its column it overlaps, skipping the
/// others by their zone maps: over `pop`, whose codec reads a row without decoding its chunk. The
/// scan's filter reads the key row by row, and the store's range read prunes by no zone map of a
/// chunk on file, so every chunk loads: the pruning comes with eviction.
#[test]
fn a_range_scan_loads_only_the_chunks_it_overlaps() {
    xfail(
        "lazy column chunks: a range scan loads only the chunks it overlaps (#713, eviction)",
        "fix in 0.6.5",
        || {
            #[expect(clippy::cast_precision_loss, reason = "city ids stay far below 2^52")]
            assert_range_scans_load_only_what_they_overlap("pop", |city| {
                format!("{:?}", city as f64 / 4.0)
            });
        },
    );
}

/// The same over `id`, a column of integers: as over `pop`, the store's range read prunes by no
/// zone map of a chunk on file, so every chunk of the group loads; the pruning comes with
/// eviction.
#[test]
fn a_range_scan_over_integers_loads_only_the_chunks_it_overlaps() {
    xfail(
        "lazy column chunks: a range scan over integers loads only the chunks it overlaps (#713, eviction)",
        "fix in 0.6.5",
        || assert_range_scans_load_only_what_they_overlap("id", |city| city.to_string()),
    );
}

// ---------------------------------------------------------------------------
// A write loads exactly what its op reads, plus the ruled superset
// ---------------------------------------------------------------------------

/// Store writes after a lazy open, one per op kind, each after a checkpoint and a drop, so every
/// part it meets is on file. A write loads every on-file chunk of each column its op reads or
/// writes in the row's group (a write thaws the whole column). Cities 20 and 21 sit in the first group, city 65,560 in the second; none holds a
/// vector.
#[test]
fn a_writes_loads_are_its_ops_parts_and_the_ruled_superset() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = fixture(dir.path());
    let db = open(&fixture.path, None);
    let store = db.store().unwrap();
    let ids = node_ids(&db, &[1, 20, 21, 65_560]);
    let (pop, name, vec) = (
        key_id(&db, ids[&20], "pop"),
        key_id(&db, ids[&20], "name"),
        key_id(&db, ids[&1], "vec"),
    );
    let (city, capital) = (label_id(&db, "City"), label_id(&db, "Capital"));
    // The parts among `on_file` of `group` (any group when `None`) that `pick` takes.
    let pick =
        |on_file: &BTreeSet<NodePart>, group: Option<u64>, take: &dyn Fn(&NodePart) -> bool| {
            on_file
                .iter()
                .filter(|part| {
                    let in_group = match part {
                        NodePart::Versions { group: g }
                        | NodePart::Label { group: g, .. }
                        | NodePart::Column { group: g, .. }
                        | NodePart::Other { group: g, .. } => group.is_none_or(|group| *g == group),
                    };
                    in_group && take(part)
                })
                .cloned()
                .collect::<BTreeSet<_>>()
        };
    let column = |on_file: &BTreeSet<NodePart>, group: Option<u64>, of: u32| {
        pick(
            on_file,
            group,
            &|part| matches!(part, NodePart::Column { key, .. } if *key == of),
        )
    };
    let versions = |group| NodePart::Versions { group };
    let label = |group, label| NodePart::Label { group, label };
    // A checkpoint and a drop put every part on file; `expected` names, from those, what the
    // write must load; then the write runs, and what it loaded is compared.
    let write = |what: &str,
                 expected: &dyn Fn(&BTreeSet<NodePart>) -> BTreeSet<NodePart>,
                 run: &dyn Fn()| {
        // The earlier writes collected, so the drop puts every part of their groups on file.
        settle(&db);
        db.wal_checkpoint().unwrap();
        let want = expected(&on_file(&db));
        assert!(
            want.iter()
                .any(|part| matches!(part, NodePart::Column { .. })),
            "{what}: the write meets a column chunk on file"
        );
        assert_eq!(loaded_by(&db, run), want, "{what}");
    };

    // A key no index covers: the row's versions and that key's column, no label part, and no
    // chunk of the vector-indexed key.
    write(
        "an unindexed key's write",
        &|on_file| {
            let mut want = column(on_file, Some(0), pop);
            want.insert(versions(0));
            want
        },
        &|| store.set_node_property(ids[&20], "pop", Value::Float64(2.5)),
    );
    write(
        "the same write in the second group",
        &|on_file| {
            let mut want = column(on_file, Some(1), pop);
            want.insert(versions(1));
            want
        },
        &|| store.set_node_property(ids[&65_560], "pop", Value::Float64(2.5)),
    );

    // A key with a property index on :City and one on :Capital, both waiting for their first use
    // after the open: as a key no index covers.
    write(
        "a write to a key whose indexes wait",
        &|on_file| {
            let mut want = column(on_file, Some(0), name);
            want.insert(versions(0));
            want
        },
        &|| store.set_node_property(ids[&20], "name", Value::from("first")),
    );

    // Once a lookup built both: also the group's label part of each index's label.
    for label in ["City", "Capital"] {
        let query = format!("MATCH (c:{label} {{name: 'city 21'}}) RETURN c.id");
        db.execute(&query).unwrap();
        let held = store.label_index_holds(label, "name", &Value::from("city 21"));
        assert!(held.is_some(), "the lookup built the index on :{label}");
    }
    write(
        "an indexed key's write",
        &|on_file| {
            let mut want = column(on_file, Some(0), name);
            want.extend([versions(0), label(0, city), label(0, capital)]);
            want
        },
        &|| store.set_node_property(ids[&20], "name", Value::from("renamed")),
    );

    // A label no index names: the versions and every label part of the group, no column. The
    // new label's part is made by the write, not loaded.
    let every_label_of_first =
        |on_file: &BTreeSet<NodePart>| pick(on_file, Some(0), &NodePart::is_label);
    settle(&db);
    db.wal_checkpoint().unwrap();
    let mut unindexed = every_label_of_first(&on_file(&db));
    unindexed.insert(versions(0));
    assert_eq!(
        loaded_by(&db, || assert!(store.add_label(ids[&21], "Marked"))),
        unindexed,
        "an unindexed label's write"
    );

    // A label an index on `name` names: also the group's `name` column.
    write(
        "an indexed label's write",
        &|on_file| {
            let mut want = every_label_of_first(on_file);
            want.extend(column(on_file, Some(0), name));
            want.insert(versions(0));
            want
        },
        &|| assert!(store.add_label(ids[&21], "Capital")),
    );

    // The first search builds the vector index, which no write above did.
    let searched = db
        .vector_search("City", "vec", &[20.0, 1.0], 1, None, None)
        .unwrap();
    assert_eq!(searched.len(), 1);
    // A key with a vector index whose members sit in both groups: the row as for an indexed key,
    // and the versions and `vec` columns of every group holding a member.
    let vector = || Value::Vector(Arc::from([20.0_f32, 1.0].as_slice()));
    write(
        "a vector-indexed key's write",
        &|on_file| {
            let mut want = column(on_file, None, vec);
            assert!(
                !column(on_file, Some(1), vec).is_empty(),
                "the second group holds vec chunks"
            );
            want.extend([versions(0), versions(1), label(0, city)]);
            want
        },
        &|| store.set_node_property(ids[&20], "vec", vector()),
    );

    // Each write took: the store reads them back.
    db.store().unwrap().drop_clean_parts();
    let got = db
        .execute(
            "MATCH (c:City) WHERE c.id IN [20, 21, 65560] RETURN c.id AS id, c.pop AS pop,              c.name AS name, 'Marked' IN labels(c) AS marked, 'Capital' IN labels(c) AS capital              ORDER BY id",
        )
        .unwrap();
    let row = |id: i64, pop: f64, name: &str, labelled: bool| {
        vec![
            Value::Int64(id),
            Value::Float64(pop),
            Value::from(name),
            Value::Bool(labelled),
            Value::Bool(labelled),
        ]
    };
    assert_eq!(
        got.rows(),
        [
            row(20, 2.5, "renamed", false),
            row(21, 5.25, "city 21", true),
            row(65_560, 2.5, "city 65560", false),
        ]
    );
    // A store write is seen by the database's reads after its next commit (`store()`'s doc): the
    // commit goes to a graph of its own, then the row and the vector index hold the value.
    db.execute("CREATE GRAPH IF NOT EXISTS settle").unwrap();
    db.execute("USE settle INSERT (:Tick)").unwrap();
    assert_eq!(
        db.execute("MATCH (c:City {id: 20}) RETURN c.vec AS vec")
            .unwrap()
            .rows(),
        [vec![vector()]],
        "a store write of a vector-indexed key reads back after the next commit"
    );
    let searched = db
        .vector_search("City", "vec", &[20.0, 1.0], 1, None, None)
        .unwrap();
    assert_eq!(
        searched.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        [ids[&20]],
        "a vector search finds the store-written vector after the next commit"
    );
    assert!(searched[0].1.abs() < 1e-6, "at distance 0: {searched:?}");
    drop(store);
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Reads under a small limit are never refused
// ---------------------------------------------------------------------------

/// Above what the open holds with its parts dropped: room for some column chunks, far less than
/// the columns the reads meet.
const ROOM: usize = 256 * 1024;

/// Under a limit `ROOM` above the dropped footprint, three rounds of every read kind answer as
/// in memory, none is refused, every round fetches chunks (what an earlier round loaded did not
/// all stay), and the store stays within the limit.
#[test]
fn reads_under_a_small_limit_answer_as_in_memory() {
    // A read is never refused at the read itself, but its loads stay until loads take grants:
    // the next statement's admission refuses with S001 past the limit.
    xfail(
        "lazy column chunks: reads under a small limit answer as in memory, each round fetching again (#713, the limit for loads)",
        "fix in 0.6.5",
        || {
            let dir = tempfile::tempdir().unwrap();
            let fixture = fixture(dir.path());
            let resident = copy_of(&fixture, dir.path(), "resident.grafeo");
            let resident = loaded(open(&resident, None));
            let expected: Vec<String> = read_kinds(&resident)
                .into_iter()
                .map(|(_, read)| read())
                .collect();
            resident.close().unwrap();

            let footprint = {
                let db = open(&fixture.path, None);
                db.store().unwrap().drop_clean_parts();
                let footprint = db.memory_usage().total_bytes;
                db.close().unwrap();
                footprint
            };
            let limit = footprint + ROOM;
            let db = open(&fixture.path, Some(limit));
            let store = db.store().unwrap();
            store.drop_clean_parts();
            let reads = read_kinds(&db);
            for round in 0..3 {
                let fetched = store.residency_counts().chunks_fetched;
                for ((kind, read), want) in reads.iter().zip(&expected) {
                    // A refused read panics inside `read` with its error (`GRAFEO-S001` among them).
                    assert_eq!(&read(), want, "round {round}: {kind}");
                }
                assert!(
                    store.residency_counts().chunks_fetched > fetched,
                    "round {round} fetched chunks"
                );
                assert!(
                    db.memory_usage().total_bytes <= limit,
                    "round {round}: the store stays within the limit"
                );
            }
            drop(reads);
            drop(store);
            db.close().unwrap();
        },
    );
}
