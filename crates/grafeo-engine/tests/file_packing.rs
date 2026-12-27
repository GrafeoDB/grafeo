//! `compact()` and `close()` give the file's free space back.
//!
//! A checkpoint writes beside the image before it, so one that writes most of the data leaves the
//! file at about twice its size. `compact()` and a `close()` after a checkpoint then write a few
//! more, whose chunks move towards the start of the file: `compact()` until the free pages are
//! worth at most a tenth of the used ones, `close()` a quarter. The image before them stands
//! whole at every step, so these tests crash and fail at each one, refuse one for want of disk
//! space, commit during one, damage the file before one, and compare the file with a `save()` copy
//! after random changes.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main file_packing::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "wal",
    feature = "grafeo-file",
    feature = "testing-crash-injection",
    feature = "testing-statement-injection"
))]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use grafeo_common::testing::child_process;
use grafeo_common::testing::commit_hook::during_next_checkpoint_write;
use grafeo_common::testing::crash::{
    at_each_point, disable_crash, enable_crash_at, fired_failure, with_failure_at,
};
#[cfg(all(unix, feature = "vector-index", feature = "testing-residency"))]
use grafeo_common::types::NodeId;
use grafeo_common::types::Value;
use grafeo_engine::config::DurabilityMode;
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::space::with_free_space;
use grafeo_storage::wal::DEFAULT_SEGMENT_BYTES;

use crate::compact_removes_deleted_values::{holds, unclean_pages};

/// The columns of a person, each a chunk or more of its own.
const COLUMNS: usize = 8;
/// Free bytes no close and no `compact()` packs for.
const FREE_LEFT: u64 = 256 * 1024;

/// How long one side of a test with two threads waits for the other.
#[cfg(feature = "testing-residency")]
const READ_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// What the database holds: each person's columns by number.
type People = BTreeMap<i64, Vec<String>>;

/// A small generator with a fixed seed (xorshift).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    /// `length` characters no codec makes much smaller.
    fn text(&mut self, length: usize) -> String {
        let mut text = String::with_capacity(length + 16);
        while text.len() < length {
            write!(text, "{:016x}", self.next()).unwrap();
        }
        text.truncate(length);
        text
    }
}

fn open(path: &Path) -> GrafeoDB {
    GrafeoDB::with_config(Config::persistent(path).with_wal_durability(DurabilityMode::Sync))
        .unwrap()
}

/// `people` as the parameter of a statement.
fn rows_of(people: &People) -> HashMap<String, Value> {
    let rows: Vec<Value> = people
        .iter()
        .map(|(i, texts)| {
            let row: Vec<Value> = std::iter::once(Value::Int64(*i))
                .chain(texts.iter().map(|text| Value::from(text.as_str())))
                .collect();
            Value::List(row.into())
        })
        .collect();
    HashMap::from([("rows".to_string(), Value::List(rows.into()))])
}

/// `c0: row[1], c1: row[2], ...`
fn columns(before: &str, between: &str) -> String {
    (0..COLUMNS)
        .map(|column| format!("{before}c{column}{between}row[{}]", column + 1))
        .collect::<Vec<_>>()
        .join(", ")
}

fn insert_statement() -> String {
    format!(
        "UNWIND $rows AS row INSERT (:Person {{i: row[0], {}}})",
        columns("", ": ")
    )
}

fn insert(db: &GrafeoDB, people: &People) {
    db.execute_with_params(&insert_statement(), rows_of(people))
        .unwrap();
}

fn update(db: &GrafeoDB, people: &People) {
    db.execute_with_params(
        &format!(
            "UNWIND $rows AS row MATCH (p:Person {{i: row[0]}}) SET {}",
            columns("p.", " = ")
        ),
        rows_of(people),
    )
    .unwrap();
}

fn people_of(db: &GrafeoDB) -> People {
    let returned: Vec<String> = (0..COLUMNS).map(|column| format!("p.c{column}")).collect();
    let result = db
        .execute(&format!(
            "MATCH (p:Person) RETURN p.i, {}",
            returned.join(", ")
        ))
        .unwrap();
    let mut people = People::new();
    for row in result.rows() {
        let Value::Int64(i) = row[0] else {
            panic!("{row:?}")
        };
        let texts = row[1..]
            .iter()
            .map(|value| match value {
                Value::String(text) => text.to_string(),
                other => panic!("person {i}: {other:?}"),
            })
            .collect();
        assert_eq!(people.insert(i, texts), None, "person {i} once");
    }
    people
}

/// People `0..count` whose texts have `length` characters.
fn people(seed: u64, count: i64, length: usize) -> People {
    let mut random = Random(seed);
    (0..count)
        .map(|i| (i, (0..COLUMNS).map(|_| random.text(length)).collect()))
        .collect()
}

/// The people the file holds first, about 1.2 MB.
fn before() -> People {
    people(19, 300, 500)
}

/// The same people written again a little larger, so the pages of the first
/// do not hold them all, and one pass is not enough.
fn after() -> People {
    people(88, 300, 530)
}

/// The same people written again a little smaller: one pass moves them all
/// into the pages of the first.
fn smaller() -> People {
    people(88, 300, 470)
}

/// The same people written once more, so large that three of their columns
/// fit where [`before`] was and not all others where [`after`] was.
fn larger() -> People {
    people(7, 300, 1_300)
}

/// A small write, and `people` with it.
const DJANGO: &str = "MATCH (p:Person {i: 7}) SET p.c0 = 'Django'";

fn with_django(mut people: People) -> People {
    people.get_mut(&7).unwrap()[0] = "Django".to_string();
    people
}

fn after_django() -> People {
    with_django(after())
}

/// The used and free bytes of the file's image.
fn image_bytes(db: &GrafeoDB) -> (u64, u64) {
    let (used, free) = db.file_manager().unwrap().image_pages();
    (used * 4096, free * 4096)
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

/// A closed database that holds [`before`].
fn dense_database() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir.path().join("people.grafeo"));
    insert(&db, &before());
    db.close().unwrap();
    dir
}

/// The database at `path` holds `expected`, takes a write, and holds both
/// after a checkpoint and a reopen.
fn assert_whole(path: &Path, expected: &People, what: &str) {
    let db = open(path);
    assert_eq!(people_of(&db), *expected, "{what}: after the reopen");
    let mut more = expected.clone();
    let one = People::from([(9_001, vec!["Shosanna".to_string(); COLUMNS])]);
    insert(&db, &one);
    more.extend(one);
    db.wal_checkpoint().unwrap();
    db.close().unwrap();
    drop(db);
    assert_eq!(people_of(&open(path)), more, "{what}: after a write");
}

const CALL_VAR: &str = "GRAFEO_FILE_PACKING_CALL";
const PATH_VAR: &str = "GRAFEO_FILE_PACKING_PATH";
const POINT_VAR: &str = "GRAFEO_FILE_PACKING_POINT";

/// A checkpoint of a sparse file after a small write, which moves the chunks
/// that did not change and writes the others.
const CHECKPOINT: &str = "checkpoint";
/// A `compact()` with a commit during each pack, which only the end of a pack
/// ends.
const COMMITS: &str = "commits";

/// A `compact()` whose first pass, which moves chunks down, makes the file
/// dense.
const COMPACT_ONCE: &str = "compact once";
/// One that packs the chunks past the end of the file and then back.
const COMPACT_PAST_THE_END: &str = "compact past the end";

/// What is written over the file before `call`, a checkpoint after each but
/// the last.
fn people_before(call: &str) -> Vec<People> {
    match call {
        COMPACT_ONCE | CHECKPOINT => vec![smaller()],
        COMPACT_PAST_THE_END | COMMITS => vec![after(), larger()],
        _ => vec![after()],
    }
}

/// The people `call` finds in the file.
fn people_for(call: &str) -> People {
    people_before(call).pop().unwrap()
}

/// Writes `writes` over the file, a checkpoint after each but the last.
fn write_over(db: &GrafeoDB, writes: &[People]) {
    for (number, people) in writes.iter().enumerate() {
        if number > 0 {
            db.wal_checkpoint().unwrap();
        }
        update(db, people);
    }
}

/// The person who arrives during pack `pack` of [`COMMITS`].
fn arrival(pack: i64) -> People {
    People::from([(9_100 + pack, vec!["Beatrix".to_string(); COLUMNS])])
}

/// Writes [`people_before`] over the file and calls `compact()` or `close()`, or does
/// [`CHECKPOINT`] or [`COMMITS`], and exits at a crash point of it, noted in
/// the file `points`, without running a destructor. A no-op when run directly.
#[test]
fn crash_child() {
    let Ok(call) = std::env::var(CALL_VAR) else {
        return;
    };
    let path = PathBuf::from(std::env::var_os(PATH_VAR).unwrap());
    let point: usize = std::env::var(POINT_VAR).unwrap().parse().unwrap();
    let mut db = open(&path);
    write_over(&db, &people_before(&call));
    if call == CHECKPOINT {
        db.wal_checkpoint().unwrap();
        db.execute(DJANGO).unwrap();
    }
    let note = path.with_file_name("points");
    let reached = RefCell::new(Vec::new());
    let arrivals = (call == COMMITS).then(|| (Rc::new(db.session()), Cell::new(0)));
    let _hook = at_each_point(move |name| {
        if let Some((session, packs)) = &arrivals {
            // Behind the header of one checkpoint, so during the next.
            if name == "checkpoint:after_header" {
                packs.set(packs.get() + 1);
                let (session, person) = (Rc::clone(session), arrival(packs.get()));
                during_next_checkpoint_write(move || {
                    session
                        .execute_with_params(&insert_statement(), rows_of(&person))
                        .unwrap();
                });
            }
            if name != "pack:after_pass" {
                return;
            }
        }
        let mut reached = reached.borrow_mut();
        reached.push(name);
        if reached.len() == point {
            std::fs::write(&note, reached.join("\n")).unwrap();
            std::process::exit(0);
        }
    });
    enable_crash_at(u64::MAX);
    match call.as_str() {
        "compact" | COMPACT_ONCE | COMPACT_PAST_THE_END | COMMITS => {
            db.compact().unwrap();
        }
        CHECKPOINT => {
            db.wal_checkpoint().unwrap();
            let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
            assert!(
                stats.chunks_moved > 0 && stats.chunks_written > 0,
                "{stats:?}"
            );
        }
        "close" => db.close().unwrap(),
        other => panic!("{other}"),
    }
    std::process::exit(0);
}

/// Crashes `call` at each of its points in turn, until it completes; the
/// database holds `expected` after each. Returns the points it reached.
fn crash_at_each_point_of(call: &str, expected: &People) -> Vec<String> {
    let start = dense_database();
    let mut last = Vec::new();
    for point in 1.. {
        let dir = tempfile::tempdir().unwrap();
        copy_files(start.path(), dir.path());
        let path = dir.path().join("people.grafeo");
        let status = child_process::run(
            grafeo_common::child_test!("crash_child")
                .env(CALL_VAR, call)
                .env(PATH_VAR, &path)
                .env(POINT_VAR, point.to_string()),
        )
        .unwrap();
        assert!(status.success(), "{call}, point {point}");
        let Ok(reached) = std::fs::read_to_string(dir.path().join("points")) else {
            assert_whole(&path, expected, &format!("{call} completed"));
            break;
        };
        last = reached.lines().map(str::to_string).collect();
        let what = format!("{call}, point {point}, {}", last[last.len() - 1]);
        assert_whole(&path, expected, &what);
    }
    last
}

/// How often `points` holds `point`.
fn times(points: &[String], point: &str) -> usize {
    points.iter().filter(|reached| *reached == point).count()
}

/// The steps every checkpoint of a pack takes, crashed at in the sweeps, and
/// that there were `passes`.
fn assert_every_step(points: &[String], passes: usize) {
    let reached: BTreeSet<&str> = points.iter().map(String::as_str).collect();
    for step in [
        "checkpoint:move_chunk",
        "checkpoint:after_chunks",
        "checkpoint:after_data_sync",
        "checkpoint:after_header",
        "checkpoint:before_trim",
        "pack:after_pass",
    ] {
        assert!(reached.contains(step), "{step}: {reached:?}");
    }
    assert_eq!(times(points, "pack:after_pass"), passes, "{points:?}");
    assert_eq!(times(points, "checkpoint:after_header"), passes + 1);
}

#[test]
fn a_crash_at_any_step_of_compact_loses_nothing() {
    for (call, passes) in [(COMPACT_ONCE, 1), ("compact", 2), (COMPACT_PAST_THE_END, 3)] {
        assert_every_step(&crash_at_each_point_of(call, &people_for(call)), passes);
    }
}

#[test]
fn a_crash_at_any_step_of_close_loses_nothing() {
    assert_every_step(&crash_at_each_point_of("close", &after()), 2);
}

/// The same for a checkpoint that moves chunks and writes new ones.
#[test]
fn a_crash_at_any_step_of_a_checkpoint_that_moves_and_writes_loses_nothing() {
    let points = crash_at_each_point_of(CHECKPOINT, &with_django(smaller()));
    for (step, count) in [
        ("checkpoint:after_chunks", 1),
        ("checkpoint:after_header", 1),
        ("pack:after_pass", 0),
    ] {
        assert_eq!(times(&points, step), count, "{step}: {points:?}");
    }
    assert!(times(&points, "checkpoint:move_chunk") > 0, "{points:?}");
}

/// A commit during a pack is in the log the pack leaves, also after a crash
/// right behind it.
#[test]
fn a_commit_during_each_pack_outlives_a_crash_after_it() {
    let start = dense_database();
    let mut expected = people_for(COMMITS);
    for pack in 1..=3 {
        let dir = tempfile::tempdir().unwrap();
        copy_files(start.path(), dir.path());
        let path = dir.path().join("people.grafeo");
        let status = child_process::run(
            grafeo_common::child_test!("crash_child")
                .env(CALL_VAR, COMMITS)
                .env(PATH_VAR, &path)
                .env(POINT_VAR, pack.to_string()),
        )
        .unwrap();
        assert!(status.success(), "pack {pack}");
        assert!(dir.path().join("points").exists(), "pack {pack} is reached");
        expected.extend(arrival(pack));
        assert_whole(&path, &expected, &format!("a crash after pack {pack}"));
    }
}

/// A step that fails, instead of a crash: what the call returns, the
/// database is whole after a reopen. A pack that fails before its header is
/// written fails neither call.
#[test]
fn a_failure_at_any_step_loses_nothing() {
    let start = dense_database();
    for (call, passes) in [
        (COMPACT_ONCE, 1),
        ("compact", 2),
        (COMPACT_PAST_THE_END, 3),
        ("close", 2),
    ] {
        let (close, expected) = (call == "close", people_for(call));
        let mut after_a_pack_failed = 0;
        for count in 1.. {
            let dir = tempfile::tempdir().unwrap();
            copy_files(start.path(), dir.path());
            let path = dir.path().join("people.grafeo");
            let mut db = open(&path);
            write_over(&db, &people_before(call));
            let result = with_failure_at(count, || {
                if close {
                    db.close()
                } else {
                    db.compact().map(drop)
                }
            });
            let Some(point) = fired_failure() else {
                result.unwrap();
                break;
            };
            if result.is_ok() && point == "checkpoint:after_chunks" {
                after_a_pack_failed += 1;
            }
            if !close {
                assert_eq!(people_of(&db), expected, "{call}, {count}, {point}");
            }
            drop(db);
            assert_whole(&path, &expected, &format!("{call}, {count}, {point}"));
        }
        assert_eq!(after_a_pack_failed, passes, "{call}: each pass failed once");
    }
}

/// After `compact()` the free pages are worth at most a tenth of the used
/// ones, after `close()` a quarter; one of a database that did not change
/// packs nothing.
#[test]
fn a_rewritten_file_is_near_its_live_size() {
    let start = dense_database();
    for (close, part) in [(false, 10), (true, 4)] {
        let dir = tempfile::tempdir().unwrap();
        copy_files(start.path(), dir.path());
        let path = dir.path().join("people.grafeo");
        let mut db = open(&path);
        update(&db, &after());
        db.wal_checkpoint().unwrap();
        let (used, free) = image_bytes(&db);
        assert!(
            free * 2 > used,
            "the new image lies past the old: {used}, {free}"
        );
        if close {
            db.close().unwrap();
        } else {
            db.compact().unwrap();
            db.close().unwrap();
        }
        drop(db);
        let mut db = open(&path);
        let (used, free) = image_bytes(&db);
        assert!(
            free * part <= used,
            "close {close}: {used} used, {free} free"
        );
        assert_eq!(people_of(&db), after());
        db.compact().unwrap();
        let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
        assert_eq!(stats.chunks_moved, 0, "dense: {stats:?}");
    }
}

/// A `compact()` writes its own checkpoint only while at most a tenth of the
/// used pages is free, also when that is more than [`FREE_LEFT`].
#[test]
fn compact_writes_no_more_checkpoints_while_a_tenth_is_free() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.grafeo");
    let mut db = open(&path);
    insert(&db, &people(5, 600, 1_300));
    let set = |db: &GrafeoDB, seed: u64, columns: &str| {
        db.execute_with_params(
            &format!("UNWIND $rows AS row MATCH (p:Person {{i: row[0]}}) SET {columns}"),
            rows_of(&people(seed, 600, 700)),
        )
        .unwrap();
        db.wal_checkpoint().unwrap();
    };
    let both = "p.c0 = row[1], p.c1 = row[2]";
    set(&db, 6, both);
    db.compact().unwrap();
    for (seed, columns, packs) in [(7, "p.c0 = row[1]", false), (8, both, true)] {
        set(&db, seed, columns);
        let (used, free) = image_bytes(&db);
        assert!(free > FREE_LEFT, "{columns}: {free} free");
        assert_eq!(free * 10 > used, packs, "{columns}: {used} used, {free}");
        let checkpoints = lengths_of_a_compact(&mut db, &path).len();
        assert_eq!(checkpoints > 1, packs, "{columns}: {checkpoints}");
    }
}

/// A pack the disk has no room for fails neither call, and is refused before
/// it takes what changed: the next checkpoint still reuses the chunks that
/// did not change.
#[test]
fn a_pack_without_room_costs_the_next_checkpoint_nothing() {
    let start = dense_database();
    let path = start.path().join("people.grafeo");
    let mut db = open(&path);
    update(&db, &after());
    // Room for the checkpoint, but not once the file is twice as long.
    let length = std::fs::metadata(&path).unwrap().len();
    let room = length + DEFAULT_SEGMENT_BYTES + length / 2;
    with_free_space(Some(room), || db.compact()).unwrap();
    let (used, free) = image_bytes(&db);
    assert!(free * 10 > used, "not packed: {used} used, {free} free");

    db.execute(DJANGO).unwrap();
    db.wal_checkpoint().unwrap();
    let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
    assert!(
        stats.bytes_reused > 4 * stats.bytes_written,
        "the other columns are reused: {stats:?}"
    );
    db.close().unwrap();
    drop(db);
    assert_whole(&path, &after_django(), "after a refused pack");
}

/// A `close()` whose pack has no room is a whole one: it removes the log, and
/// the file, sparse as it is, holds the rows.
#[test]
fn a_close_whose_pack_has_no_room_removes_the_log() {
    let start = dense_database();
    let path = start.path().join("people.grafeo");
    let db = open(&path);
    update(&db, &after());
    let length = std::fs::metadata(&path).unwrap().len();
    let room = length + DEFAULT_SEGMENT_BYTES + length / 2;
    with_free_space(Some(room), || db.close()).unwrap();
    drop(db);
    assert!(
        !path.with_extension("grafeo.wal").exists(),
        "no log is left"
    );
    let db = open(&path);
    let (used, free) = image_bytes(&db);
    assert!(free * 4 > used, "not packed: {used} used, {free} free");
    db.close().unwrap();
    drop(db);
    assert_whole(&path, &after(), "after a close without a pack");
}

/// `compact()` on a disk with room for a checkpoint but not for two more
/// copies leaves the file no longer than it was, so the next checkpoint,
/// which asks for as much room as the file is long, still runs. With room for
/// two it packs the file, and that makes the file longer first, as it would
/// in the other rows. The faked room does not shrink as the file grows, so
/// that last row does not show that two copies are enough.
#[test]
fn compact_never_takes_the_room_of_the_next_checkpoint() {
    let start = dense_database();
    for halves in 0..=4 {
        let what = format!("room for {halves} half copies");
        let dir = tempfile::tempdir().unwrap();
        copy_files(start.path(), dir.path());
        let path = dir.path().join("people.grafeo");
        let mut db = open(&path);
        for people in [after(), larger()] {
            update(&db, &people);
            db.wal_checkpoint().unwrap();
        }
        let length = std::fs::metadata(&path).unwrap().len();
        let (used, free) = image_bytes(&db);
        assert!(
            free * 10 > used && free > FREE_LEFT,
            "{what}: sparse, {used} used, {free} free"
        );
        // A few pages for what the first checkpoint of `compact()` adds.
        let copies = used / 2 * halves + if halves == 4 { 64 * 1024 } else { 0 };
        with_free_space(Some(length + DEFAULT_SEGMENT_BYTES + copies), || {
            let lengths = lengths_of_a_compact(&mut db, &path);
            let compacted = std::fs::metadata(&path).unwrap().len();
            assert!(compacted <= length, "{what}: {length}, now {compacted}");
            let longest = lengths.into_iter().max().unwrap();
            assert_eq!(longest > length, halves == 4, "{what}: {length}, {longest}");
            if halves == 4 {
                let (used, free) = image_bytes(&db);
                assert!(free * 10 <= used, "{what}: {used} used, {free} free");
            }
            db.execute(DJANGO).unwrap();
            db.wal_checkpoint()
                .unwrap_or_else(|error| panic!("{what}: {error}"));
        });
        db.close().unwrap();
        drop(db);
        assert_whole(&path, &with_django(larger()), &what);
    }
}

/// A `close()` leaves a sparse file a read met damage in byte for byte as it
/// was, for a repair. Unix only: Windows locks the open file against the
/// write that damages it.
#[cfg(all(unix, feature = "vector-index", feature = "testing-residency"))]
#[test]
fn a_close_packs_no_file_a_read_met_damage_in() {
    use crate::common::chunks::{column_chunk, damage};

    let start = dense_database();
    let path = start.path().join("people.grafeo");
    let db = open(&path);
    update(&db, &after());
    db.wal_checkpoint().unwrap();
    let (used, free) = image_bytes(&db);
    assert!(free * 4 > used, "sparse: {used} used, {free} free");
    let ids = db.execute("MATCH (p:Person {i: 7}) RETURN id(p)").unwrap();
    let Value::Int64(id) = ids.rows()[0][0] else {
        panic!("{ids:?}")
    };
    let (_, place) = column_chunk(&db, NodeId::new(id.cast_unsigned()), "c0");
    db.store().unwrap().drop_every_part();
    damage(&path, place);
    let damaged = std::fs::read(&path).unwrap();
    db.execute("MATCH (p:Person) RETURN p.c0")
        .expect_err("the read meets the damaged chunk");
    db.close().unwrap();
    assert!(
        std::fs::read(&path).unwrap() == damaged,
        "the close leaves the damaged file as it was"
    );
}

/// The file's length after each checkpoint of a `compact()`: its own, and
/// those that pack.
fn lengths_of_a_compact(db: &mut GrafeoDB, path: &Path) -> Vec<u64> {
    let lengths = Rc::new(RefCell::new(Vec::new()));
    let (noted, file) = (Rc::clone(&lengths), path.to_path_buf());
    let hook = at_each_point(move |name| {
        if name == "flush:after_write" {
            let length = std::fs::metadata(&file).unwrap().len();
            noted.borrow_mut().push(length);
        }
    });
    enable_crash_at(u64::MAX);
    db.compact().unwrap();
    drop(hook);
    disable_crash();
    lengths.take()
}

/// One column of every person, as `session` reads it.
#[cfg(feature = "testing-residency")]
fn texts(session: &grafeo_engine::Session, column: usize) -> BTreeMap<i64, String> {
    let result = session
        .execute(&format!("MATCH (p:Person) RETURN p.i, p.c{column}"))
        .unwrap();
    let rows = result.rows().iter();
    rows.map(|row| match (&row[0], &row[1]) {
        (Value::Int64(i), Value::String(text)) => (*i, text.to_string()),
        _ => panic!("{row:?}"),
    })
    .collect()
}

/// One column of `people`.
#[cfg(feature = "testing-residency")]
fn column_of(people: &People, column: usize) -> BTreeMap<i64, String> {
    let people = people.iter();
    people
        .map(|(i, texts)| (*i, texts[column].clone()))
        .collect()
}

/// A read from the file at every step of a `compact()` that moves its chunks
/// past the end and back returns what was written: at each step another
/// thread drops every part the file holds and reads two columns. A transaction
/// from before the writes keeps the parts in memory: with one, this checks
/// that it still reads its own rows once the chunks have moved.
#[cfg(feature = "testing-residency")]
#[test]
fn a_read_from_the_file_during_each_step_of_compact_returns_the_rows() {
    let start = dense_database();
    for with_an_old_reader in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        copy_files(start.path(), dir.path());
        let path = dir.path().join("people.grafeo");
        let mut db = open(&path);
        let mut old = db.session();
        if with_an_old_reader {
            old.begin_transaction().unwrap();
            assert_eq!(texts(&old, 0), column_of(&before(), 0));
        }
        write_over(&db, &people_before(COMPACT_PAST_THE_END));
        db.wal_checkpoint().unwrap();
        let sparse = std::fs::metadata(&path).unwrap().len();

        let (ask, asked) = std::sync::mpsc::channel::<&'static str>();
        let (answer, answered) = std::sync::mpsc::channel::<usize>();
        let (store, session) = (db.store().unwrap(), db.session());
        let reader = std::thread::spawn(move || {
            let expected = people_for(COMPACT_PAST_THE_END);
            let mut loaded = 0;
            for (step, point) in asked.iter().enumerate() {
                store.drop_clean_parts();
                let before = store.residency_counts().parts_loaded;
                for column in [step % COLUMNS, (step + 1) % COLUMNS] {
                    let read = texts(&session, column) == column_of(&expected, column);
                    assert!(read, "column {column} at {point}, step {step}");
                }
                loaded += store.residency_counts().parts_loaded - before;
                answer.send(step).unwrap();
            }
            loaded
        });
        let steps = Rc::new(Cell::new(0));
        let counted = Rc::clone(&steps);
        let hook = at_each_point(move |point| {
            ask.send(point).unwrap();
            let step = answered.recv_timeout(READ_WAIT);
            counted.set(step.unwrap_or_else(|error| panic!("no read at {point}: {error}")) + 1);
        });
        enable_crash_at(u64::MAX);
        db.compact().unwrap();
        drop(hook);
        disable_crash();
        let loaded = reader.join().unwrap();
        assert!(steps.get() > COLUMNS, "{} steps", steps.get());
        assert!(
            with_an_old_reader || loaded > COLUMNS as u64,
            "the reads came from the file: {loaded} parts loaded"
        );
        let packed = std::fs::metadata(&path).unwrap().len();
        assert!(packed < sparse, "{sparse}, now {packed}");

        if with_an_old_reader {
            for column in 0..COLUMNS {
                assert!(
                    texts(&old, column) == column_of(&before(), column),
                    "column {column} of the old reader"
                );
            }
            old.rollback().unwrap();
        }
        drop(old);
        db.close().unwrap();
        drop(db);
        assert_whole(&path, &people_for(COMPACT_PAST_THE_END), "after the reads");
    }
}

/// A read a whole `compact()` overtakes reads the chunk again from where it
/// went: after a fetch that fails, or between the fetch and the install.
#[cfg(feature = "testing-residency")]
#[test]
fn a_read_overtaken_by_compact_reads_the_moved_chunk() {
    use grafeo_common::testing::residency::{before_next_install, instead_of_next_fetch};

    let start = dense_database();
    for in_the_fetch in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        copy_files(start.path(), dir.path());
        let mut db = open(&dir.path().join("people.grafeo"));
        write_over(&db, &people_before(COMPACT_PAST_THE_END));
        db.wal_checkpoint().unwrap();

        let (pause, paused) = std::sync::mpsc::channel();
        let (resume, resumed) = std::sync::mpsc::channel();
        let (store, session) = (db.store().unwrap(), db.session());
        let reader = std::thread::spawn(move || {
            let expected = people_for(COMPACT_PAST_THE_END);
            // The other parts the read needs are in memory: the load that
            // waits is one of the column's.
            assert!(store.drop_clean_parts() > 0);
            texts(&session, 0);
            let before = store.residency_counts().moved_retries;
            let wait = move || {
                pause.send(()).unwrap();
                resumed.recv_timeout(READ_WAIT).unwrap();
            };
            if in_the_fetch {
                instead_of_next_fetch(0, wait);
            } else {
                before_next_install(wait);
            }
            assert!(
                texts(&session, 7) == column_of(&expected, 7),
                "in the fetch: {in_the_fetch}"
            );
            store.residency_counts().moved_retries - before
        });
        paused.recv_timeout(READ_WAIT).unwrap();
        db.compact().unwrap();
        resume.send(()).unwrap();
        let retries = reader.join().unwrap();
        assert!(retries > 0, "read again, in the fetch: {in_the_fetch}");
        db.close().unwrap();
    }
}

/// `lengths` are those of a checkpoint, a pass that moves chunks down, a pack
/// past the end of the file and one back to its start.
fn assert_packs_past_the_end(lengths: &[u64], what: &str) {
    assert!(
        matches!(
            lengths,
            [sparse, down, longer, packed]
                if down <= sparse && longer > sparse && packed < sparse
        ),
        "{what}: {lengths:?}"
    );
}

/// A deleted value leaves the file with a `compact()` that packs it, whether
/// the image before it still held the value, or only an older one and the
/// chunks go past the end and back.
#[test]
fn compact_removes_a_deleted_value_from_a_file_it_packs() {
    const SECRET: &str = "marsellusbriefcase6660420";
    let holds_it = |path: &Path| holds(&std::fs::read(path).unwrap(), SECRET.as_bytes());
    for checkpointed in [false, true] {
        let what = format!("a checkpoint after the delete: {checkpointed}");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        let mut db = open(&path);
        insert(&db, &before());
        db.execute(&format!("MATCH (p:Person) SET p.note = '{SECRET}'"))
            .unwrap();
        db.close().unwrap();
        drop(db);
        assert!(holds_it(&path), "{what}: the search finds it at first");

        db = open(&path);
        let mut expected = after();
        update(&db, &expected);
        db.execute("MATCH (p:Person) REMOVE p.note").unwrap();
        if checkpointed {
            db.wal_checkpoint().unwrap();
            expected = larger();
            update(&db, &expected);
        }
        let lengths = lengths_of_a_compact(&mut db, &path);
        if checkpointed {
            assert_packs_past_the_end(&lengths, &what);
        } else {
            assert!(lengths.last() < lengths.first(), "{what}: {lengths:?}");
        }
        db.close().unwrap();
        drop(db);
        assert!(!holds_it(&path), "{what}: the value is still in the file");
        assert_eq!(unclean_pages(&path, None), None, "{what}");
        assert_whole(&path, &expected, &what);
    }
}

/// An encrypted file through a pass that moves chunks down, a pack past its
/// end and one back: every chunk is moved as it is stored, and opens again.
#[cfg(feature = "encryption")]
#[test]
fn an_encrypted_file_is_packed() {
    use std::sync::Arc;

    use grafeo_common::encryption::KeyChain;
    use grafeo_engine::config::EncryptionConfig;
    use grafeo_storage::file::v3::header::FileHeaderV3;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.grafeo");
    let chain = Arc::new(KeyChain::new([88; 32]));
    let open = || {
        let encryption = EncryptionConfig::new(Arc::clone(&chain));
        GrafeoDB::with_config(Config::persistent(&path).with_encryption(encryption)).unwrap()
    };
    let db = open();
    insert(&db, &before());
    db.close().unwrap();
    drop(db);

    let mut db = open();
    write_over(&db, &[after(), larger()]);
    assert_packs_past_the_end(&lengths_of_a_compact(&mut db, &path), "encrypted");
    let stats = db.file_manager().unwrap().last_checkpoint_stats().unwrap();
    assert!(stats.chunks_moved > 0, "{stats:?}");
    db.close().unwrap();
    drop(db);
    assert_eq!(people_of(&open()), larger());
    let id = FileHeaderV3::decode(&std::fs::read(&path).unwrap()[..4096])
        .unwrap()
        .database_id;
    let cipher = chain.encryptor_for("grafeo-container", &id.to_le_bytes());
    assert_eq!(unclean_pages(&path, Some(&cipher)), None);
}

/// Random writes, checkpoints, `compact()` calls and reopens: the rows are
/// those written, and the file is at most 1.10 times a `save()` copy after
/// each `compact()`.
#[test]
fn random_changes_keep_the_rows_and_compact_the_size_of_a_copy() {
    for seed in 1..=6_u64 {
        let mut random = Random(seed * 7_919);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        let mut db = open(&path);
        let mut expected = People::new();
        let mut next = 0;
        let mut compacted = 0;
        for step in 0..40 {
            let what = format!("seed {seed}, step {step}");
            match random.below(10) {
                0..=2 => {
                    let length = 20 + usize::try_from(random.below(900)).unwrap();
                    let new: People = (0..=random.below(200))
                        .map(|_| {
                            next += 1;
                            let texts = (0..COLUMNS).map(|_| random.text(length)).collect();
                            (next, texts)
                        })
                        .collect();
                    insert(&db, &new);
                    expected.extend(new);
                }
                3 | 4 => {
                    let one_in = 1 + random.below(4);
                    let mut changed = expected.clone();
                    changed.retain(|_, _| random.below(one_in) == 0);
                    for texts in changed.values_mut() {
                        for text in texts {
                            let length = 20 + usize::try_from(random.below(900)).unwrap();
                            *text = random.text(length);
                        }
                    }
                    update(&db, &changed);
                    expected.extend(changed);
                }
                5 => {
                    let from = random.below(400).cast_signed();
                    let to = from + random.below(120).cast_signed();
                    db.execute(&format!(
                        "MATCH (p:Person) WHERE p.i >= {from} AND p.i < {to} DELETE p"
                    ))
                    .unwrap();
                    expected.retain(|i, _| !(from..to).contains(i));
                }
                6 | 7 => db.wal_checkpoint().unwrap(),
                8 => {
                    db.compact().unwrap();
                    let copy = dir.path().join(format!("copy-{step}.grafeo"));
                    db.save(&copy).unwrap();
                    let copy = std::fs::metadata(&copy).unwrap().len();
                    let file = std::fs::metadata(&path).unwrap().len();
                    assert!(
                        file <= copy + (copy / 10).max(FREE_LEFT),
                        "{what}: {file} bytes, a copy {copy}"
                    );
                    compacted += 1;
                }
                _ => {
                    db.close().unwrap();
                    drop(db);
                    db = open(&path);
                }
            }
            assert_eq!(people_of(&db), expected, "{what}");
        }
        assert!(compacted > 0, "seed {seed} compacts");
        db.close().unwrap();
        drop(db);
        assert_eq!(people_of(&open(&path)), expected, "seed {seed}, at the end");
    }
}
