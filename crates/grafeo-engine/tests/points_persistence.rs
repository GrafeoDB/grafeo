//! Points survive every way a database is saved and read back (#534): a
//! checkpoint and a reopen, a read-only open, a crash with WAL replay, and a
//! snapshot export and import. A database that holds a point is marked for
//! older versions: its file has format revision 2, its WAL segments the
//! points flag and its snapshots version 6, so 0.6.0 to 0.6.3 refuse them as
//! a newer version's instead of failing on a value they do not know. A
//! database that never held a point keeps revision 1, unflagged segments and
//! version 5 snapshots.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main points_persistence::
//! ```

#![cfg(all(feature = "gql", feature = "grafeo-file", feature = "wal"))]

use crate::common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use grafeo_common::types::{Crs, Point, Value};
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;
use grafeo_storage::wal::{SegmentHeader, list_wal_directory};

fn open(path: &Path) -> GrafeoDB {
    GrafeoDB::with_config(Config::persistent(path)).unwrap()
}

fn point(crs: Crs, x: f64, y: f64, z: Option<f64>) -> Value {
    Value::Point(Point::new(crs, x, y, z).unwrap())
}

/// The places and their points: one of each coordinate system, and the
/// same city twice.
fn places() -> Vec<(&'static str, Value)> {
    vec![
        ("Amsterdam", point(Crs::Wgs84, 4.9041, 52.3676, None)),
        ("Berlin", point(Crs::Wgs84, 13.405, 52.52, None)),
        ("Paris", point(Crs::Wgs84, 2.3522, 48.8566, None)),
        ("Paris again", point(Crs::Wgs84, 2.3522, 48.8566, None)),
        (
            "Summit",
            point(Crs::Wgs84_3d, 6.8652, 45.8326, Some(4808.0)),
        ),
        ("Table", point(Crs::Cartesian, 1.5, -2.0, None)),
        ("Shelf", point(Crs::Cartesian3d, 1.5, -2.0, Some(0.75))),
    ]
}

fn insert_place(db: &GrafeoDB, name: &str, at: Value) {
    let params = HashMap::from([
        ("name".to_string(), Value::from(name)),
        ("at".to_string(), at),
    ]);
    db.execute_with_params("INSERT (:Place {name: $name, at: $at})", params)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
}

/// The places, and a trip whose stops are a list of points.
fn write_places(db: &GrafeoDB) {
    for (name, at) in places() {
        insert_place(db, name, at);
    }
    let stops = Value::List(
        vec![
            point(Crs::Wgs84, 4.9041, 52.3676, None),
            point(Crs::Wgs84, 2.3522, 48.8566, None),
        ]
        .into(),
    );
    let params = HashMap::from([("stops".to_string(), stops)]);
    db.execute_with_params(
        "INSERT (:Trip {name: 'Amsterdam to Paris', stops: $stops})",
        params,
    )
    .unwrap();
}

fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<Value>> {
    db.execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .to_vec()
}

fn rows_with(db: &GrafeoDB, query: &str, at: Value) -> Vec<Vec<Value>> {
    db.execute_with_params(query, HashMap::from([("at".to_string(), at)]))
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .to_vec()
}

fn names(rows: &[Vec<Value>]) -> Vec<String> {
    rows.iter()
        .map(|row| match &row[0] {
            Value::String(name) => name.to_string(),
            other => panic!("not a name: {other:?}"),
        })
        .collect()
}

/// Every place keeps its point, and points compare, sort, group and filter
/// as the same values do before a save.
fn assert_places(db: &GrafeoDB) {
    let found = rows(db, "MATCH (p:Place) RETURN p.name, p.at ORDER BY p.name");
    let mut expected: Vec<Vec<Value>> = places()
        .into_iter()
        .map(|(name, at)| vec![Value::from(name), at])
        .collect();
    expected.sort_by_key(|row| names(std::slice::from_ref(row)));
    assert_eq!(found, expected);
    // By system (SRID 4326, 4979, 7203, 9157), then x, y and z.
    assert_eq!(
        names(&rows(
            db,
            "MATCH (p:Place) RETURN p.name ORDER BY p.at, p.name"
        )),
        [
            "Paris",
            "Paris again",
            "Amsterdam",
            "Berlin",
            "Summit",
            "Table",
            "Shelf"
        ]
    );
    assert_eq!(
        rows(db, "MATCH (p:Place) RETURN count(DISTINCT p.at)"),
        [[Value::Int64(6)]]
    );
    let paris = point(Crs::Wgs84, 2.3522, 48.8566, None);
    assert_eq!(
        rows(
            db,
            "MATCH (p:Place) WITH p.at AS at, count(*) AS n WHERE n > 1 RETURN at, n"
        ),
        [[paris.clone(), Value::Int64(2)]]
    );
    assert_eq!(
        names(&rows_with(
            db,
            "MATCH (p:Place) WHERE p.at = $at RETURN p.name ORDER BY p.name",
            paris.clone()
        )),
        ["Paris", "Paris again"]
    );
    // Points have no order of their own in a comparison: unknown, so no row.
    assert_eq!(
        rows_with(db, "MATCH (p:Place) WHERE p.at < $at RETURN p.name", paris),
        Vec::<Vec<Value>>::new()
    );
    assert_eq!(
        rows(db, "MATCH (t:Trip) RETURN t.stops"),
        [[Value::List(
            vec![
                point(Crs::Wgs84, 4.9041, 52.3676, None),
                point(Crs::Wgs84, 2.3522, 48.8566, None),
            ]
            .into()
        )]]
    );
}

/// The format revision of the closed database file at `path`.
fn format_revision(path: &Path) -> u32 {
    GrafeoFileManager::open_read_only(path, None)
        .unwrap()
        .active_header()
        .format_revision
}

fn sidecar_wal(path: &Path) -> PathBuf {
    let mut sidecar = path.as_os_str().to_owned();
    sidecar.push(".wal");
    PathBuf::from(sidecar)
}

/// Whether each segment of the WAL at `dir` carries the points flag, in log
/// order.
fn segment_flags(dir: &Path) -> Vec<bool> {
    list_wal_directory(dir)
        .unwrap()
        .segments
        .iter()
        .map(|(_, path)| {
            let bytes = std::fs::read(path).unwrap();
            SegmentHeader::decode(&bytes, path).unwrap().points
        })
        .collect()
}

#[test]
fn points_survive_a_checkpoint_a_reopen_and_a_read_only_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("places.grafeo");
    let db = open(&path);
    write_places(&db);
    assert_places(&db);
    db.close().unwrap();
    drop(db);
    assert_eq!(format_revision(&path), 2, "the file holds points");

    let db = open(&path);
    assert_places(&db);
    // A copy of the reopened database holds the points it loaded.
    let copy = dir.path().join("copy.grafeo");
    db.save(&copy).unwrap();
    db.close().unwrap();
    drop(db);
    assert_eq!(format_revision(&path), 2, "and keeps saying so");
    assert_eq!(format_revision(&copy), 2, "the copy");

    let db = GrafeoDB::with_config(Config::read_only(&path)).unwrap();
    assert_places(&db);
}

/// A copy saved from a database that only loaded its points, through a
/// read-only open, `to_memory` or `open_in_memory`, is marked as the file is.
#[test]
fn a_copy_of_loaded_points_has_revision_2_however_it_was_opened() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("places.grafeo");
    let db = open(&path);
    write_places(&db);
    db.close().unwrap();
    drop(db);

    let read_only = GrafeoDB::with_config(Config::read_only(&path)).unwrap();
    let in_memory = GrafeoDB::open_in_memory(&path).unwrap();
    let reopened = saved_revision(read_only, dir.path().join("read_only.grafeo"));
    let loaded = saved_revision(in_memory, dir.path().join("in_memory.grafeo"));
    let written = GrafeoDB::new_in_memory();
    write_places(&written);
    let copied = saved_revision(
        written.to_memory().unwrap(),
        dir.path().join("to_memory.grafeo"),
    );
    assert_eq!(
        [
            ("read-only", reopened),
            ("in memory", loaded),
            ("to_memory", copied)
        ],
        [("read-only", 2), ("in memory", 2), ("to_memory", 2)]
    );
}

/// The format revision of the copy `db` saves at `copy`.
fn saved_revision(db: GrafeoDB, copy: PathBuf) -> u32 {
    db.save(&copy).unwrap();
    drop(db);
    format_revision(&copy)
}

/// A database that never held a point keeps the formats 0.6.0 to 0.6.3
/// read: revision 1, unflagged segments, version 5 snapshots.
#[test]
fn a_database_that_never_held_a_point_keeps_the_older_formats() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cities.grafeo");
    let db = open(&path);
    db.execute("INSERT (:City {name: 'Amsterdam', lat: 52.3676, lon: 4.9041})")
        .unwrap();
    assert_eq!(db.export_snapshot().unwrap()[0], 5, "a version 5 snapshot");
    db.close().unwrap();
    drop(db);
    assert_eq!(format_revision(&path), 1);
}

#[test]
fn points_survive_a_crash_and_a_wal_replay() {
    let (_dir, db) = common::replay::reopened_after_crash(
        &grafeo_common::test_path!("points_survive_a_crash_and_a_wal_replay"),
        open,
        write_places,
    );
    assert_places(&db);
}

#[test]
fn points_survive_a_snapshot_of_version_6() {
    let db = GrafeoDB::new_in_memory();
    write_places(&db);
    let snapshot = db.export_snapshot().unwrap();
    assert_eq!(snapshot[0], 6, "a snapshot that holds a point");
    let imported = GrafeoDB::import_snapshot(&snapshot).unwrap();
    assert_places(&imported);
}

/// A snapshot of version 6 restored into a database file makes it revision 2.
#[test]
fn a_file_restored_from_a_points_snapshot_has_revision_2() {
    let db = GrafeoDB::new_in_memory();
    write_places(&db);
    let snapshot = db.export_snapshot().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("restored.grafeo");
    let restored = open(&path);
    restored.restore_snapshot(&snapshot).unwrap();
    restored.close().unwrap();
    drop(restored);
    assert_eq!(format_revision(&path), 2);
    assert_places(&open(&path));
}

/// A point-in-time restore writes the backed-up log as the restored file's
/// WAL: a point in it puts the WAL in flagged segments.
#[test]
fn a_restore_through_a_logged_point_writes_a_flagged_wal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("source.grafeo");
    let backups = dir.path().join("backups");
    let db = open(&path);
    insert_place(&db, "Gus's", Value::from("no point"));
    db.backup_full(&backups).unwrap();
    insert_place(&db, "Amsterdam", point(Crs::Wgs84, 4.9041, 52.3676, None));
    db.wal().unwrap().rotate().unwrap();
    let incremental = db.backup_incremental(&backups).unwrap();
    db.close().unwrap();
    drop(db);

    let restored = dir.path().join("restored.grafeo");
    GrafeoDB::restore_to_epoch(&backups, incremental.end_epoch, &restored).unwrap();
    let flags = segment_flags(&sidecar_wal(&restored));
    assert!(
        !flags.is_empty() && flags.iter().all(|&flagged| flagged),
        "{flags:?}"
    );
    let db = open(&restored);
    assert_eq!(
        rows(&db, "MATCH (p:Place) RETURN p.name ORDER BY p.name").len(),
        2
    );
    db.close().unwrap();
    drop(db);
    assert_eq!(format_revision(&restored), 2);
}

/// Crash points of the matrix, by name; each child crashes there and the
/// test reopens the database.
mod crashes {
    use super::*;

    use grafeo_common::testing::child_process;

    const SCENARIO_VAR: &str = "GRAFEO_POINTS_CRASH_SCENARIO";
    const PATH_VAR: &str = "GRAFEO_POINTS_CRASH_PATH";

    /// Runs `scenario` in a child process that exits without closing the
    /// database, as a crash does.
    fn crash_in(scenario: &str, path: &Path) {
        let status = child_process::run(
            grafeo_common::child_test!("crash_child")
                .env(SCENARIO_VAR, scenario)
                .env(PATH_VAR, path),
        )
        .unwrap();
        assert!(status.success(), "scenario {scenario} failed");
    }

    /// Runs `write` with crash injection armed, and exits the process at the
    /// crash point `at`: a real crash, which unwinds into no `Drop`.
    #[cfg(feature = "testing-crash-injection")]
    fn exiting_at(at: &str, write: impl FnOnce()) {
        use grafeo_common::testing::crash;

        let target = at.to_owned();
        let _hook = crash::at_each_point(move |point| {
            if point == target {
                std::process::exit(0);
            }
        });
        let _ = crash::with_crash_at(u64::MAX, std::panic::AssertUnwindSafe(write));
        panic!("the write never reached {at}");
    }

    /// Child-process entry for [`crash_in`]; a no-op when run directly.
    #[test]
    fn crash_child() {
        let Ok(scenario) = std::env::var(SCENARIO_VAR) else {
            return;
        };
        let path = PathBuf::from(std::env::var_os(PATH_VAR).unwrap());
        let db = open(&path);
        insert_place(&db, "Gus's", Value::from("no point"));
        match scenario.as_str() {
            // No point anywhere: the log keeps the older format.
            "no_point" => {}
            // The point's group is written: replay restores it.
            "after_the_record" => insert_place(&db, "Amsterdam", amsterdam()),
            // A copy of a graph that holds a point no logged group wrote.
            "copy_of_a_raw_point" => {
                let session = db.session();
                session.execute("CREATE GRAPH h").unwrap();
                #[allow(
                    deprecated,
                    reason = "a raw write is how a point reaches a graph without a log group"
                )]
                let raw = db.store().unwrap().graph("h").unwrap();
                let node = raw.create_node(&["Place"]);
                raw.set_node_property(node, "at", amsterdam());
                insert_place(&db, "Mia's", Value::from("no point"));
                session.execute("CREATE GRAPH g AS COPY OF h").unwrap();
            }
            #[cfg(feature = "testing-crash-injection")]
            at @ ("wal:before_points_rotation" | "wal:after_points_rotation") => {
                exiting_at(at, || insert_place(&db, "Amsterdam", amsterdam()));
            }
            #[cfg(feature = "testing-crash-injection")]
            at @ ("checkpoint:after_data_sync" | "checkpoint:after_header") => {
                insert_place(&db, "Amsterdam", amsterdam());
                exiting_at(at, || db.wal_checkpoint().unwrap());
            }
            other => panic!("unknown scenario {other}"),
        }
        // Crash: no close(), no destructors.
        std::process::exit(0);
    }

    fn amsterdam() -> Value {
        point(Crs::Wgs84, 4.9041, 52.3676, None)
    }

    /// The places of the reopened database, by name.
    fn reopened(path: &Path) -> Vec<Vec<Value>> {
        let db = open(path);
        let found = rows(&db, "MATCH (p:Place) RETURN p.name, p.at ORDER BY p.name");
        db.close().unwrap();
        found
    }

    fn without_the_point() -> Vec<Vec<Value>> {
        vec![vec![Value::from("Gus's"), Value::from("no point")]]
    }

    fn with_the_point() -> Vec<Vec<Value>> {
        vec![
            vec![Value::from("Amsterdam"), amsterdam()],
            vec![Value::from("Gus's"), Value::from("no point")],
        ]
    }

    #[test]
    fn a_log_that_never_held_a_point_has_no_flagged_segment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        crash_in("no_point", &path);
        let flags = segment_flags(&sidecar_wal(&path));
        assert!(
            !flags.is_empty() && flags.iter().all(|flagged| !flagged),
            "{flags:?}"
        );
        assert_eq!(reopened(&path), without_the_point());
    }

    #[test]
    fn a_crash_after_the_points_record_replays_the_point_from_a_flagged_segment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        crash_in("after_the_record", &path);
        assert_eq!(
            segment_flags(&sidecar_wal(&path)),
            [false, true],
            "the group before the point stays in an unflagged segment"
        );
        assert_eq!(reopened(&path), with_the_point());
        assert_eq!(format_revision(&path), 2);
    }

    /// A graph copy logs the values of the graph it copies: a point among
    /// them puts its group into a flagged segment.
    #[test]
    fn a_copy_of_a_graph_that_holds_a_point_is_logged_in_a_flagged_segment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        crash_in("copy_of_a_raw_point", &path);
        assert_eq!(segment_flags(&sidecar_wal(&path)), [false, true]);
        let db = open(&path);
        let session = db.session();
        session.use_graph("g");
        assert_eq!(
            session
                .execute("MATCH (p:Place) RETURN p.at")
                .unwrap()
                .rows()
                .to_vec(),
            [[amsterdam()]]
        );
    }

    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_crash_before_the_rotation_to_a_flagged_segment_loses_only_the_point() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        crash_in("wal:before_points_rotation", &path);
        assert_eq!(segment_flags(&sidecar_wal(&path)), [false]);
        assert_eq!(reopened(&path), without_the_point());
        assert_eq!(format_revision(&path), 1);
    }

    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_crash_after_the_rotation_leaves_an_empty_flagged_segment() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db.grafeo");
        crash_in("wal:after_points_rotation", &path);
        assert_eq!(segment_flags(&sidecar_wal(&path)), [false, true]);
        assert_eq!(reopened(&path), without_the_point());
    }

    /// The first checkpoint whose image holds a point: until its header is
    /// written the old image, of revision 1, is active and replay restores
    /// the point; once written the new image, of revision 2, holds it.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_crash_in_the_first_checkpoint_with_a_point_keeps_revision_and_image_together() {
        for (at, revision) in [
            ("checkpoint:after_data_sync", 1),
            ("checkpoint:after_header", 2),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("db.grafeo");
            crash_in(at, &path);
            assert_eq!(format_revision(&path), revision, "{at}");
            assert_eq!(reopened(&path), with_the_point(), "{at}");
            assert_eq!(format_revision(&path), 2, "{at}: after the reopen's close");
        }
    }
}
