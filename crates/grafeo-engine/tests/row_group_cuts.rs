//! Checkpoints after rows were created and deleted, over database files whose row groups hold
//! many cuts (a cut is the chunks of one run of rows): a crash at every step of a checkpoint that
//! reuses cuts, writes some again and appends others, random changes in plain and encrypted
//! files, and the size of a file that gets a few rows per checkpoint.
//!
//! What a checkpoint writes of a row group is tested case by case in grafeo-core
//! (`rowgroup/checkpoint/tests/cuts.rs`).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main row_group_cuts::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "wal",
    feature = "grafeo-file",
    feature = "encryption",
    feature = "testing-crash-injection"
))]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use grafeo_common::encryption::KeyChain;
use grafeo_common::storage::ChunkCaps;
use grafeo_common::testing::child_process;
use grafeo_common::testing::chunk_caps::with_chunk_caps;
use grafeo_common::testing::crash::{at_each_point, enable_crash_at};
use grafeo_common::types::Value;
use grafeo_engine::config::{DurabilityMode, EncryptionConfig};
use grafeo_engine::{Config, GrafeoDB};

/// About 25 rows to a cut.
const CAPS: ChunkCaps = ChunkCaps {
    max_rows: 65_536,
    max_bytes: 2_048,
};

/// The rows of a database: the people with their names, and who knows whom
/// since when.
#[derive(Debug, Clone, Default, PartialEq)]
struct Rows {
    people: BTreeMap<i64, String>,
    knows: BTreeSet<(i64, i64, i64)>,
}

fn open(path: &Path, encrypted: bool) -> GrafeoDB {
    let mut config = Config::persistent(path).with_wal_durability(DurabilityMode::Sync);
    if encrypted {
        config = config.with_encryption(EncryptionConfig::new(Arc::new(KeyChain::new([19; 32]))));
    }
    GrafeoDB::with_config(config).unwrap()
}

fn int(value: &Value) -> i64 {
    match value {
        Value::Int64(int) => *int,
        other => panic!("{other:?}"),
    }
}

fn list(rows: impl IntoIterator<Item = Vec<Value>>) -> HashMap<String, Value> {
    let rows: Vec<Value> = rows
        .into_iter()
        .map(|row| Value::List(row.into()))
        .collect();
    HashMap::from([("rows".to_string(), Value::List(rows.into()))])
}

impl Rows {
    /// People `ids`, each knowing the one before, written into `db` and noted.
    fn insert(&mut self, db: &GrafeoDB, ids: std::ops::Range<i64>) {
        let name = |i: i64| format!("Vincent {i} {}", "Vega ".repeat(8));
        db.execute_with_params(
            "UNWIND $rows AS row INSERT (:Person {i: row[0], name: row[1]})",
            list(
                ids.clone()
                    .map(|i| vec![Value::Int64(i), Value::from(name(i))]),
            ),
        )
        .unwrap();
        self.people.extend(ids.clone().map(|i| (i, name(i))));
        let pairs: Vec<(i64, i64, i64)> = ids
            .map(|i| (i, i - 1, 1988 + i))
            .filter(|(_, before, _)| self.people.contains_key(before))
            .collect();
        db.execute_with_params(
            "UNWIND $rows AS row MATCH (a:Person {i: row[0]}), (b:Person {i: row[1]}) \
             INSERT (a)-[:KNOWS {since: row[2]}]->(b)",
            list(
                pairs
                    .iter()
                    .map(|(a, b, since)| [*a, *b, *since].map(Value::Int64).to_vec()),
            ),
        )
        .unwrap();
        self.knows.extend(pairs);
    }

    fn rename(&mut self, db: &GrafeoDB, i: i64, name: &str) {
        if let Some(held) = self.people.get_mut(&i) {
            db.execute(&format!(
                "MATCH (p:Person {{i: {i}}}) SET p.name = '{name}'"
            ))
            .unwrap();
            *held = name.to_string();
        }
    }

    fn delete(&mut self, db: &GrafeoDB, ids: std::ops::Range<i64>) {
        db.execute(&format!(
            "MATCH (p:Person) WHERE p.i >= {} AND p.i < {} DETACH DELETE p",
            ids.start, ids.end
        ))
        .unwrap();
        self.people.retain(|i, _| !ids.contains(i));
        self.knows
            .retain(|(a, b, _)| !ids.contains(a) && !ids.contains(b));
    }

    /// Who knows whom in `ids`, forgotten.
    fn part(&mut self, db: &GrafeoDB, ids: std::ops::Range<i64>) {
        db.execute(&format!(
            "MATCH (a:Person)-[k:KNOWS]->(:Person) WHERE a.i >= {} AND a.i < {} DELETE k",
            ids.start, ids.end
        ))
        .unwrap();
        self.knows.retain(|(a, _, _)| !ids.contains(a));
    }

    /// The rows `db` holds, each edge found from both of its ends.
    fn of(db: &GrafeoDB) -> Self {
        let mut rows = Self::default();
        let people = db.execute("MATCH (p:Person) RETURN p.i, p.name").unwrap();
        for row in people.rows() {
            let Value::String(name) = &row[1] else {
                panic!("{row:?}")
            };
            let held = rows.people.insert(int(&row[0]), name.to_string());
            assert_eq!(held, None, "{row:?} once");
        }
        for query in [
            "MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.i, b.i, k.since",
            "MATCH (b:Person)<-[k:KNOWS]-(a:Person) RETURN a.i, b.i, k.since",
        ] {
            let knows = db.execute(query).unwrap();
            let found: BTreeSet<(i64, i64, i64)> = knows
                .rows()
                .iter()
                .map(|row| (int(&row[0]), int(&row[1]), int(&row[2])))
                .collect();
            assert_eq!(found.len(), knows.rows().len(), "each edge once");
            if rows.knows.is_empty() {
                rows.knows = found;
            } else {
                assert_eq!(rows.knows, found, "{query}");
            }
        }
        rows
    }
}

/// Changes of every kind between two checkpoints: an early row and a run of
/// them gone, a value set in another cut, edges gone, and rows appended.
fn change(rows: &mut Rows, db: &GrafeoDB) {
    rows.delete(db, 3..4);
    rows.delete(db, 100..160);
    rows.rename(db, 200, "Jules");
    rows.part(db, 220..225);
    let next = rows.people.keys().last().unwrap() + 1;
    rows.insert(db, next..next + 40);
}

const PATH_VAR: &str = "GRAFEO_ROW_GROUP_CUTS_PATH";
const POINT_VAR: &str = "GRAFEO_ROW_GROUP_CUTS_POINT";
const ENCRYPTED_VAR: &str = "GRAFEO_ROW_GROUP_CUTS_ENCRYPTED";

/// Changes the database and checkpoints it, and exits at a crash point of the
/// checkpoint, noted in the file `point`, without running a destructor. A
/// no-op when run directly.
#[test]
fn crash_child() {
    let Some(path) = std::env::var_os(PATH_VAR).map(PathBuf::from) else {
        return;
    };
    let point: usize = std::env::var(POINT_VAR).unwrap().parse().unwrap();
    let encrypted = std::env::var(ENCRYPTED_VAR).unwrap() == "true";
    let db = open(&path, encrypted);
    let mut rows = Rows::of(&db);
    change(&mut rows, &db);
    let note = path.with_file_name("point");
    let reached = std::cell::Cell::new(0);
    let _hook = at_each_point(move |name| {
        reached.set(reached.get() + 1);
        if reached.get() == point {
            std::fs::write(&note, name).unwrap();
            std::process::exit(0);
        }
    });
    enable_crash_at(u64::MAX);
    with_chunk_caps(CAPS, || db.wal_checkpoint()).unwrap();
    let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
    assert!(
        stats.bytes_reused > 0 && stats.bytes_written > 0,
        "{stats:?}"
    );
    std::process::exit(0);
}

fn copy_files(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.path().is_dir() {
            copy_files(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A crash at any step of a checkpoint after rows came and went loses
/// nothing: the reopened database holds them, takes more, and holds those
/// after a checkpoint and a reopen too.
#[test]
fn a_crash_at_any_step_after_rows_came_and_went_loses_nothing() {
    for encrypted in [false, true] {
        let start = tempfile::tempdir().unwrap();
        let mut expected = Rows::default();
        {
            let db = open(&start.path().join("people.grafeo"), encrypted);
            expected.insert(&db, 0..300);
            with_chunk_caps(CAPS, || db.close()).unwrap();
            // What the child writes.
            let twin = GrafeoDB::new_in_memory();
            expected = Rows::default();
            expected.insert(&twin, 0..300);
            change(&mut expected, &twin);
        }
        let mut reached = BTreeSet::new();
        for point in 1.. {
            let dir = tempfile::tempdir().unwrap();
            copy_files(start.path(), dir.path());
            let path = dir.path().join("people.grafeo");
            let status = child_process::run(
                grafeo_common::child_test!("crash_child")
                    .env(PATH_VAR, &path)
                    .env(POINT_VAR, point.to_string())
                    .env(ENCRYPTED_VAR, encrypted.to_string()),
            )
            .unwrap();
            assert!(status.success(), "point {point}");
            let name = std::fs::read_to_string(dir.path().join("point")).ok();
            let what = format!("encrypted {encrypted}, point {point}, {name:?}");
            let mut rows = expected.clone();
            let db = open(&path, encrypted);
            assert_eq!(Rows::of(&db), rows, "{what}: after the reopen");
            change(&mut rows, &db);
            with_chunk_caps(CAPS, || {
                db.wal_checkpoint().unwrap();
                db.close().unwrap();
            });
            drop(db);
            assert_eq!(
                Rows::of(&open(&path, encrypted)),
                rows,
                "{what}: after more changes"
            );
            let Some(name) = name else {
                break;
            };
            reached.insert(name);
        }
        for step in [
            "checkpoint:after_chunks",
            "checkpoint:after_data_sync",
            "checkpoint:after_header",
        ] {
            assert!(reached.contains(step), "{step}: {reached:?}");
        }
    }
}

/// Random changes, checkpoints, compactions and reopens of a plain and an
/// encrypted file: the rows are those written, and those of a copy.
#[test]
fn random_rows_that_come_and_go_stay_right() {
    for seed in 1..=8_u64 {
        let encrypted = seed.is_multiple_of(2);
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut below = |bound: i64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound.unsigned_abs()).cast_signed()
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        let mut db = open(&path, encrypted);
        let mut rows = Rows::default();
        let mut next = 0;
        with_chunk_caps(CAPS, || {
            for step in 0..60 {
                let what = format!("seed {seed}, step {step}");
                match below(12) {
                    0..=2 => {
                        let count = [1, 5, 80][usize::try_from(below(3)).unwrap()];
                        rows.insert(&db, next..next + count);
                        next += count;
                    }
                    3 | 4 => {
                        let from = below(next.max(1));
                        rows.delete(
                            &db,
                            from..from + [1, 4, 60][usize::try_from(below(3)).unwrap()],
                        );
                    }
                    5 => {
                        let from = below(next.max(1));
                        rows.part(&db, from..from + 1 + below(30));
                    }
                    6 => rows.rename(&db, below(next.max(1)), "Mia"),
                    7 | 8 => db.wal_checkpoint().unwrap(),
                    9 => {
                        db.compact().unwrap();
                    }
                    _ => {
                        db.close().unwrap();
                        drop(std::mem::replace(&mut db, GrafeoDB::new_in_memory()));
                        db = open(&path, encrypted);
                    }
                }
                assert_eq!(Rows::of(&db), rows, "{what}");
            }
            if !encrypted {
                let copy = dir.path().join("copy.grafeo");
                db.save(&copy).unwrap();
                assert_eq!(Rows::of(&open(&copy, false)), rows, "seed {seed}, a copy");
            }
            db.close().unwrap();
        });
        drop(db);
        assert_eq!(Rows::of(&open(&path, encrypted)), rows, "seed {seed}");
    }
}

/// Five rows a checkpoint, 40 times: after each one the file is at most a
/// copy, what the checkpoint wrote, and a quarter of the copy.
#[test]
fn a_few_rows_per_checkpoint_keep_the_file_near_a_copy() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.grafeo");
    let db = open(&path, false);
    let mut rows = Rows::default();
    // The caps of a real file, so rows enough for several cuts of the names.
    let long = |i: i64| format!("Shosanna {i} {}", "Dreyfus ".repeat(120));
    db.execute_with_params(
        "UNWIND $rows AS row INSERT (:Person {i: row[0], name: row[1]})",
        list((0..4_000).map(|i| vec![Value::Int64(i), Value::from(long(i))])),
    )
    .unwrap();
    rows.people.extend((0..4_000).map(|i| (i, long(i))));
    db.wal_checkpoint().unwrap();
    for step in 0..40 {
        rows.insert(&db, 4_000 + step * 5..4_005 + step * 5);
        db.wal_checkpoint().unwrap();
        let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
        let file = std::fs::metadata(&path).unwrap().len();
        let copy = dir.path().join(format!("copy-{step}.grafeo"));
        db.save(&copy).unwrap();
        let copied = std::fs::metadata(&copy).unwrap().len();
        std::fs::remove_file(&copy).unwrap();
        assert!(
            file <= copied + stats.bytes_written + copied / 4,
            "step {step}: {file} bytes, a copy {copied}, {stats:?}"
        );
    }
    assert_eq!(Rows::of(&db), rows);
}

/// A file 0.6.4 wrote, both of whose tables are in several runs of chunks, goes
/// on after rows came and went: a checkpoint keeps the chunks of the runs no row
/// came to or went from, and a reopen finds what was written.
///
/// With `GRAFEO_KEEP_CONTINUED` set the file is copied to that path, for a
/// check that 0.6.4 reads it.
#[test]
fn a_file_of_0_6_4_goes_on_with_its_chunks() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/released/0.6.4/many-cuts.grafeo");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.grafeo");
    std::fs::copy(fixture, &path).unwrap();
    // What `write_many_cuts.py` wrote.
    let text = |i: i64| match i % 3 {
        0 => "Vincent Vega ".repeat(30),
        1 => "Jules Winnfield ".repeat(30),
        _ => "Mia Wallace ".repeat(30),
    };
    let mut people: BTreeMap<i64, String> = (0..8_000).map(|i| (i, text(i))).collect();
    let mut knows: BTreeMap<i64, String> = (0..7_999).map(|i| (i, text(i))).collect();
    let held = |db: &GrafeoDB| {
        [
            "MATCH (p:Person) RETURN p.i, p.bio",
            "MATCH (a:Person)-[k:KNOWS]->(b:Person) WHERE b.i <> a.i RETURN k.i, k.note",
        ]
        .map(|query| {
            let result = db.execute(query).unwrap();
            let rows: BTreeMap<i64, String> = result
                .rows()
                .iter()
                .map(|row| match &row[1] {
                    Value::String(text) => (int(&row[0]), text.to_string()),
                    other => panic!("{other:?}"),
                })
                .collect();
            assert_eq!(rows.len(), result.rows().len(), "{query}: each once");
            rows
        })
    };
    let db = open(&path, false);
    assert_eq!(held(&db), [people.clone(), knows.clone()], "as written");
    db.execute("MATCH (p:Person) WHERE p.i >= 100 AND p.i < 103 DETACH DELETE p")
        .unwrap();
    people.retain(|i, _| !(100..103).contains(i));
    knows.retain(|i, _| !(99..103).contains(i));
    db.execute("MATCH (p:Person {i: 6000}) SET p.bio = 'Django'")
        .unwrap();
    people.insert(6_000, "Django".to_string());
    for i in 8_000..8_005 {
        db.execute(&format!(
            "MATCH (a:Person {{i: 7999}}) INSERT (a)-[:KNOWS {{i: {i}, note: 'new'}}]->(:Person {{i: {i}, bio: 'Hans'}})"
        ))
        .unwrap();
        people.insert(i, "Hans".to_string());
        knows.insert(i, "new".to_string());
    }
    db.wal_checkpoint().unwrap();
    // Both tables are in four runs of rows, a run in nine chunks: four of
    // nodes, five of edges. The rows that came and went are in the first, the
    // third and the last run, so the second one's chunks stay.
    let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
    assert!(stats.chunks_reused >= 9, "one run is kept: {stats:?}");
    // The next one follows a file of its own: only the first run changes.
    db.execute("MATCH (p:Person {i: 40}) DETACH DELETE p")
        .unwrap();
    people.remove(&40);
    knows.retain(|i, _| !(39..41).contains(i));
    db.wal_checkpoint().unwrap();
    let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
    assert!(stats.chunks_reused >= 27, "three runs are kept: {stats:?}");
    db.close().unwrap();
    drop(db);
    if let Some(kept) = std::env::var_os("GRAFEO_KEEP_CONTINUED") {
        std::fs::copy(&path, kept).unwrap();
    }
    assert_eq!(held(&open(&path, false)), [people, knows], "continued");
}
