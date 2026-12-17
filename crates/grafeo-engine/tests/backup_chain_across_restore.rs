//! `restore_snapshot` ends the backup chain: an incremental backup after it fails with
//! `GRAFEO-S005` until a new full backup.
//!
//! A restore replaces the graph whole and is durable through a checkpoint, with no record in the
//! WAL, while an incremental backup copies the WAL from where the last backup ended. So a chain
//! that went on would lack the restore. The measure of every test here: an incremental backup
//! either fails with `GRAFEO-S005`, or its chain restores to the graph it was taken of. A restore
//! that is refused changes nothing, so the chain goes on after it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main backup_chain_across_restore::
//! ```

// Miri cannot interpret the AES-NI intrinsics aes-gcm uses.
#![cfg(all(
    feature = "wal",
    feature = "grafeo-file",
    feature = "gql",
    feature = "encryption",
    not(miri)
))]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use grafeo_common::encryption::KeyChain;
use grafeo_common::types::{EpochId, Value};
use grafeo_common::utils::error::{Error, ErrorCode};
use grafeo_engine::config::EncryptionConfig;
use grafeo_engine::database::backup::BackupSegment;
use grafeo_engine::{Config, GrafeoDB};

type Contents = Vec<Vec<Value>>;

fn execute(db: &GrafeoDB, statement: &str) {
    db.execute(statement)
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
}

/// Every node and relationship of the default graph, and the nodes of the graph `trips`.
fn contents(db: &GrafeoDB) -> Contents {
    let mut all = Vec::new();
    for query in [
        "MATCH (n) RETURN labels(n) AS l, n.name AS name, n.age AS age ORDER BY name",
        "MATCH (a)-[k]->(b) RETURN a.name AS a, k.since AS since, b.name AS b ORDER BY a, b",
    ] {
        all.extend(db.execute(query).unwrap().rows().to_vec());
    }
    let trips = db
        .graph("trips")
        .map(|graph| graph.execute("MATCH (c) RETURN c.name AS name ORDER BY name"));
    match trips {
        Ok(result) => all.extend(result.unwrap().rows().to_vec()),
        Err(_) => all.push(vec![Value::from("no graph trips")]),
    }
    all
}

/// Vincent, who knows Jules, and Paris in the graph `trips`: more nodes than the base has, so an
/// id of the base means another node here.
fn snapshot() -> Vec<u8> {
    let db = GrafeoDB::new_in_memory();
    execute(
        &db,
        "INSERT (:Person {name: 'Mia', age: 27}), \
         (:Person {name: 'Vincent', age: 40})-[:KNOWS {since: 1994}]->(:Person {name: 'Jules'})",
    );
    execute(&db, "CREATE GRAPH trips");
    db.graph("trips")
        .unwrap()
        .execute("INSERT (:City {name: 'Paris'})")
        .unwrap();
    db.export_snapshot().unwrap()
}

/// A directory with a database file and its backups.
struct Site {
    dir: tempfile::TempDir,
    key: Option<Arc<KeyChain>>,
}

impl Site {
    fn new(encrypted: bool) -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            key: encrypted.then(|| Arc::new(KeyChain::new([7; 32]))),
        }
    }

    fn encryption(&self) -> Option<EncryptionConfig> {
        self.key
            .as_ref()
            .map(|key| EncryptionConfig::new(Arc::clone(key)))
    }

    fn try_open(&self, path: &Path) -> Result<GrafeoDB, Error> {
        let mut config = Config::persistent(path);
        if let Some(encryption) = self.encryption() {
            config = config.with_encryption(encryption);
        }
        GrafeoDB::with_config(config)
    }

    fn open(&self, path: &Path) -> GrafeoDB {
        self.try_open(path).unwrap()
    }

    fn path(&self) -> PathBuf {
        self.dir.path().join("live.grafeo")
    }

    /// The backup directory `name`.
    fn backups(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// A new database with Alix and Gus, and a full backup of it in the directory `backups`.
    fn backed_up(&self) -> GrafeoDB {
        let db = self.open(&self.path());
        execute(
            &db,
            "INSERT (:Person {name: 'Alix', age: 31})\
             -[:KNOWS {since: 2015}]->(:Person {name: 'Gus'})",
        );
        db.backup_full(&self.backups("backups")).unwrap();
        db
    }

    /// The graph that the chain in `backups` restores to at `epoch`, or why it does not restore.
    fn rebuilt(&self, backups: &Path, epoch: EpochId) -> Result<Contents, String> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rebuilt.grafeo");
        match self.encryption() {
            Some(encryption) => GrafeoDB::restore_to_epoch_with(backups, epoch, &path, &encryption),
            None => GrafeoDB::restore_to_epoch(backups, epoch, &path),
        }
        .map_err(|error| error.to_string())?;
        let rebuilt = self.try_open(&path).map_err(|error| error.to_string())?;
        let found = contents(&rebuilt);
        rebuilt.close().map_err(|error| error.to_string())?;
        Ok(found)
    }

    /// The chain in `backups` restores to what `db` holds now.
    fn assert_whole(&self, backups: &Path, db: &GrafeoDB, what: &str) {
        let found = self.rebuilt(backups, db.current_epoch());
        assert_eq!(found, Ok(contents(db)), "{what}");
    }

    /// What is wrong with `outcome`, an incremental backup of `db` into `backups` that a restore
    /// came before: anything but the refusal.
    fn not_refused(
        &self,
        outcome: &Result<BackupSegment, Error>,
        backups: &Path,
        db: &GrafeoDB,
    ) -> Option<String> {
        match outcome {
            Ok(_) => Some(format!(
                "accepted\n  live  {:?}\n  chain {:?}",
                contents(db),
                self.rebuilt(backups, db.current_epoch())
            )),
            Err(error) if error.error_code() == ErrorCode::BackupChainBroken => None,
            Err(error) => Some(format!("another error: {error}")),
        }
    }
}

/// Fails the test with every wrong case, so one run names them all.
fn assert_none(wrong: &[String]) {
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

// ---------------------------------------------------------------------------
// One backup directory
// ---------------------------------------------------------------------------

/// When there are commits after the last backup.
#[derive(Debug, Clone, Copy)]
struct Writes {
    before_restore: bool,
    /// Without these the log holds nothing new.
    after_restore: bool,
}

/// What happens around the restore.
#[derive(Debug, Clone, Copy)]
struct Case {
    /// An incremental backup between the full one and the restore.
    increment_before: bool,
    writes: Writes,
    /// The database is closed and opened again before the backup.
    reopen: bool,
    /// The file and its backups are encrypted.
    encrypted: bool,
}

fn cases() -> impl Iterator<Item = Case> {
    (0..32).map(|bits| Case {
        increment_before: bits & 1 != 0,
        writes: Writes {
            before_restore: bits & 2 != 0,
            after_restore: bits & 4 != 0,
        },
        reopen: bits & 8 != 0,
        encrypted: bits & 16 != 0,
    })
}

/// A database whose graph a restore replaced, after a full backup in `backups`; with the end of
/// the chain from before the restore, and what it held there.
fn restored_after_a_backup(site: &Site, case: Case) -> (GrafeoDB, EpochId, Contents) {
    let mut db = site.backed_up();
    if case.increment_before {
        execute(&db, "INSERT (:Person {name: 'Butch'})");
        db.backup_incremental(&site.backups("backups")).unwrap();
    }
    let (epoch, backed_up) = (db.current_epoch(), contents(&db));
    if case.writes.before_restore {
        execute(&db, "INSERT (:Person {name: 'Django'})");
        execute(&db, "MATCH (p:Person {name: 'Alix'}) SET p.age = 32");
    }
    db.restore_snapshot(&snapshot()).unwrap();
    if case.writes.after_restore {
        execute(&db, "INSERT (:Person {name: 'Shosanna'})");
        execute(&db, "MATCH (p:Person {name: 'Vincent'}) SET p.age = 41");
    }
    if case.reopen {
        db.close().unwrap();
        drop(db);
        db = site.open(&site.path());
    }
    (db, epoch, backed_up)
}

/// With nothing written after the restore too: that is a chain without the restore, not one with
/// nothing new to add. The refusal changes neither the database nor the chain, which still
/// restores to its own end.
#[test]
fn an_incremental_backup_after_a_restore_is_refused() {
    let mut wrong = Vec::new();
    for case in cases() {
        let site = Site::new(case.encrypted);
        let backups = site.backups("backups");
        let (db, epoch, backed_up) = restored_after_a_backup(&site, case);
        let live = contents(&db);
        // The second call finds what the first left.
        for time in 1..=2 {
            let outcome = db.backup_incremental(&backups);
            let what = site.not_refused(&outcome, &backups, &db);
            wrong.extend(what.map(|what| format!("{case:?}, time {time}: {what}")));
        }
        assert_eq!(contents(&db), live, "{case:?}: the live graph");
        let old = site.rebuilt(&backups, epoch);
        if old.as_ref() != Ok(&backed_up) {
            wrong.push(format!("{case:?}: the chain before the restore: {old:?}"));
        }
        db.close().unwrap();
    }
    assert_none(&wrong);
}

/// A full backup after the restore starts a chain that goes on as any other.
#[test]
fn a_full_backup_after_a_restore_starts_a_whole_chain() {
    for case in cases() {
        let site = Site::new(case.encrypted);
        let backups = site.backups("backups");
        let (db, ..) = restored_after_a_backup(&site, case);
        db.backup_full(&backups).unwrap();
        site.assert_whole(&backups, &db, &format!("{case:?}: full"));
        execute(&db, "INSERT (:Person {name: 'Hans'})");
        db.backup_incremental(&backups).unwrap();
        site.assert_whole(&backups, &db, &format!("{case:?}: increment"));
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Two backup directories
// ---------------------------------------------------------------------------

/// A full backup into a second directory after the restore gives the database a chain again, but
/// not the first directory's: that one still lacks the restore. Without writes before the restore
/// both full backups end at the same commit. The second directory's chain goes on, and a full
/// backup into the first starts a good one there.
#[test]
fn a_full_backup_into_another_directory_does_not_continue_the_first() {
    let mut wrong = Vec::new();
    for bits in 0..16 {
        let [writes_before, writes_between, writes_after, reopen] =
            [1, 2, 4, 8].map(|bit| bits & bit != 0);
        let case = format!(
            "writes before the restore: {writes_before}, between it and the second backup: \
             {writes_between}, after that: {writes_after}, reopened: {reopen}"
        );
        let site = Site::new(false);
        let (first, second) = (site.backups("backups"), site.backups("other"));
        let mut db = site.backed_up();
        if writes_before {
            execute(&db, "INSERT (:Person {name: 'Django'})");
        }
        db.restore_snapshot(&snapshot()).unwrap();
        if writes_between {
            execute(&db, "INSERT (:Person {name: 'Shosanna'})");
        }
        if reopen {
            db.close().unwrap();
            drop(db);
            db = site.open(&site.path());
        }
        db.backup_full(&second).unwrap();
        if writes_after {
            execute(&db, "MATCH (p:Person {name: 'Vincent'}) SET p.age = 41");
        }
        let outcome = db.backup_incremental(&first);
        let refused = outcome.is_err();
        let what = site.not_refused(&outcome, &first, &db);
        wrong.extend(what.map(|what| format!("{case}: {what}")));
        // A backup the first directory took moved the cursor past the second's chain.
        if refused {
            db.backup_incremental(&second).unwrap();
            site.assert_whole(&second, &db, &format!("{case}: the second directory"));
        }
        db.backup_full(&first).unwrap();
        execute(&db, "INSERT (:Person {name: 'Hans'})");
        db.backup_incremental(&first).unwrap();
        site.assert_whole(&first, &db, &format!("{case}: a new chain in the first"));
        db.close().unwrap();
    }
    assert_none(&wrong);
}

/// Without a restore between them, two full backups at the same commit are both the start of the
/// next incremental backup, whichever directory it goes to.
#[test]
fn two_directories_without_a_restore_both_go_on() {
    for into in ["backups", "other"] {
        let site = Site::new(false);
        let db = site.backed_up();
        db.backup_full(&site.backups("other")).unwrap();
        execute(&db, "INSERT (:Person {name: 'Hans'})");
        db.backup_incremental(&site.backups(into)).unwrap();
        site.assert_whole(&site.backups(into), &db, into);
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// A restore that is refused or cut off
// ---------------------------------------------------------------------------

/// A refused restore changes nothing, so the chain goes on: beside an open transaction, of bytes
/// that are no snapshot, of a snapshot cut short, and in a read-only database.
#[test]
fn a_refused_restore_leaves_the_chain() {
    let whole = snapshot();
    let cut = &whole[..whole.len() - 1];
    for refused_by in [
        "a transaction",
        "no snapshot",
        "a cut snapshot",
        "read-only",
    ] {
        let site = Site::new(false);
        let backups = site.backups("backups");
        let mut db = site.backed_up();
        execute(&db, "INSERT (:Person {name: 'Django'})");
        let mut session = db.session();
        let outcome = match refused_by {
            "a transaction" => {
                session.begin_transaction().unwrap();
                session.execute("INSERT (:Person {name: 'Hans'})").unwrap();
                let outcome = db.restore_snapshot(&whole);
                session.commit().unwrap();
                outcome
            }
            "no snapshot" => db.restore_snapshot(b"Hooli"),
            "a cut snapshot" => db.restore_snapshot(cut),
            _ => {
                db.close().unwrap();
                let reader = GrafeoDB::open_read_only(site.path()).unwrap();
                let outcome = reader.restore_snapshot(&whole);
                reader.close().unwrap();
                outcome
            }
        };
        outcome.expect_err(refused_by);
        drop(session);
        if refused_by == "read-only" {
            db = site.open(&site.path());
        }
        execute(&db, "INSERT (:Person {name: 'Shosanna'})");
        db.backup_incremental(&backups)
            .unwrap_or_else(|error| panic!("{refused_by}: {error}"));
        site.assert_whole(&backups, &db, refused_by);
        db.close().unwrap();
    }
}

/// A crash at any point of the restore: the reopened database holds the graph from before it or
/// the restored one, and an incremental backup of it is refused, or its chain restores to it. A
/// full backup starts a good chain either way.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_crash_during_a_restore_leaves_no_wrong_chain() {
    use std::panic::AssertUnwindSafe;

    use grafeo_common::testing::crash::{CrashResult, with_crash_at};

    let sidecar = |path: &Path| PathBuf::from(format!("{}.wal", path.display()));
    let (mut wrong, mut points, mut states) = (Vec::new(), 0, Vec::new());
    for point in 1..=256 {
        let site = Site::new(false);
        let backups = site.backups("backups");
        let db = site.backed_up();
        execute(&db, "INSERT (:Person {name: 'Django'})");
        let before = contents(&db);
        let bytes = snapshot();
        let crashing = AssertUnwindSafe(&db);
        match with_crash_at(point, move || crashing.restore_snapshot(&bytes)) {
            CrashResult::Completed(outcome) => {
                outcome.unwrap();
                points = point - 1;
                db.close().unwrap();
                break;
            }
            CrashResult::Crashed => {}
            _ => unreachable!("a run completes or crashes"),
        }
        // The files as the crash leaves them, read through the open handle.
        let crashed = site.dir.path().join("crashed.grafeo");
        db.file_manager().unwrap().copy_to(&crashed).unwrap();
        std::fs::create_dir_all(sidecar(&crashed)).unwrap();
        for entry in std::fs::read_dir(sidecar(&site.path())).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), sidecar(&crashed).join(entry.file_name())).unwrap();
        }
        drop(db.close());

        let db = site.open(&crashed);
        let live = contents(&db);
        states.push(live == before);
        match db.backup_incremental(&backups) {
            Ok(_) => {
                let found = site.rebuilt(&backups, db.current_epoch());
                if found.as_ref() != Ok(&live) {
                    wrong.push(format!(
                        "point {point}:\n  live  {live:?}\n  chain {found:?}"
                    ));
                }
            }
            Err(error) => assert_eq!(
                error.error_code(),
                ErrorCode::BackupChainBroken,
                "point {point}: {error}"
            ),
        }
        db.backup_full(&backups).unwrap();
        site.assert_whole(&backups, &db, &format!("point {point}: a new chain"));
        db.close().unwrap();
    }
    assert!(points > 0, "no crash landed in the restore");
    assert!(
        states.contains(&true) && states.contains(&false),
        "crashes before and after the restore is durable: {states:?}"
    );
    assert_none(&wrong);
}

/// An I/O error at any point of the restore that fails it: after a reopen an incremental backup is
/// refused, or its chain restores to the graph that is there. One that meets the log before anything
/// is replaced costs no chain: the graph is the old one, and the chain goes on.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_failed_restore_leaves_no_wrong_chain() {
    use grafeo_common::testing::crash::{fired_failure, with_failure_at};

    let mut wrong = Vec::new();
    for count in 1..=256 {
        let site = Site::new(false);
        let backups = site.backups("backups");
        let db = site.backed_up();
        execute(&db, "INSERT (:Person {name: 'Django'})");
        let before = contents(&db);
        let outcome = with_failure_at(count, || db.restore_snapshot(&snapshot()));
        let Some(point) = fired_failure() else {
            outcome.unwrap();
            assert!(count > 1, "no failure landed in the restore");
            return assert_none(&wrong);
        };
        let replaced = contents(&db) != before;
        // A log or a checkpoint that failed refuses the close.
        drop(db.close());
        drop(db);

        let db = site.open(&site.path());
        let live = contents(&db);
        let what = format!("failure {count}, {point}");
        match db.backup_incremental(&backups) {
            Ok(_) => {
                let found = site.rebuilt(&backups, db.current_epoch());
                if found.as_ref() != Ok(&live) {
                    wrong.push(format!("{what}:\n  live  {live:?}\n  chain {found:?}"));
                }
            }
            Err(error) => {
                assert_eq!(error.error_code(), ErrorCode::BackupChainBroken, "{what}");
                if point == "wal:write" && !replaced {
                    wrong.push(format!("{what}: nothing was replaced, but {error}"));
                }
            }
        }
        db.close().unwrap();
    }
    panic!("the restore still failed after 256 points");
}

// ---------------------------------------------------------------------------
// A backup and a restore at the same time
// ---------------------------------------------------------------------------

#[cfg(feature = "testing-statement-injection")]
mod at_once {
    use std::sync::mpsc;
    use std::thread::JoinHandle;
    use std::time::Duration;

    use grafeo_common::testing::commit_hook;
    use parking_lot::Mutex;

    use super::*;

    type Slot<T> = Arc<Mutex<Option<JoinHandle<Result<T, Error>>>>>;

    /// A hook that starts `work` on a thread of its own and goes on once it is done, or once it
    /// waits for the caller; with the slot its thread is left in.
    fn starts<T: Send + 'static>(
        work: impl FnOnce() -> Result<T, Error> + Send + 'static,
    ) -> (impl FnOnce() + 'static, Slot<T>) {
        let slot: Slot<T> = Arc::default();
        let started = Arc::clone(&slot);
        let hook = move || {
            let (done, finished) = mpsc::channel();
            *started.lock() = Some(std::thread::spawn(move || {
                let outcome = work();
                let _ = done.send(());
                outcome
            }));
            let _ = finished.recv_timeout(Duration::from_millis(500));
        };
        (hook, slot)
    }

    fn joined<T>(slot: &Slot<T>) -> Result<T, Error> {
        let started = slot.lock().take().expect("the hook ran");
        started.join().unwrap()
    }

    /// After both ended, the chain from before the restore takes no increment.
    fn assert_ended(site: &Site, db: &GrafeoDB, what: &str) {
        let backups = site.backups("backups");
        execute(db, "INSERT (:Person {name: 'Shosanna'})");
        let outcome = db.backup_incremental(&backups);
        let wrong = site.not_refused(&outcome, &backups, db);
        assert_eq!(wrong, None, "{what}: the next incremental backup");
        db.backup_full(&backups).unwrap();
        site.assert_whole(&backups, db, what);
    }

    /// An incremental backup that starts during a restore holds the graph from before it or is
    /// refused, and does not put the cursor back that the restore took away.
    #[test]
    fn a_backup_started_during_a_restore_leaves_no_wrong_chain() {
        for refill in [false, true] {
            let what = format!("while the restore replaces the graph: {refill}");
            let site = Site::new(false);
            let backups = site.backups("backups");
            let db = Arc::new(site.backed_up());
            execute(&db, "INSERT (:Person {name: 'Django'})");
            let before = contents(&db);
            let (hook, backup) = starts({
                let (db, backups) = (Arc::clone(&db), backups.clone());
                move || db.backup_incremental(&backups)
            });
            if refill {
                commit_hook::during_next_restore_refill(hook);
            } else {
                commit_hook::during_next_restore_window(hook);
            }
            db.restore_snapshot(&snapshot()).unwrap();
            match joined(&backup) {
                Ok(segment) => {
                    let found = site.rebuilt(&backups, segment.end_epoch);
                    assert_eq!(found, Ok(before), "{what}: the increment");
                }
                Err(error) => {
                    assert_eq!(error.error_code(), ErrorCode::BackupChainBroken, "{error}");
                }
            }
            assert_ended(&site, &db, &what);
            db.close().unwrap();
        }
    }

    /// A restore that starts during an incremental backup waits for it: the backup holds the graph
    /// from before the restore, and the chain ends there.
    #[test]
    fn a_restore_started_during_a_backup_ends_the_chain() {
        for copied in [false, true] {
            let what = format!("once a segment is copied: {copied}");
            let site = Site::new(false);
            let backups = site.backups("backups");
            let db = Arc::new(site.backed_up());
            execute(&db, "INSERT (:Person {name: 'Django'})");
            let before = contents(&db);
            let (hook, restore) = starts({
                let db = Arc::clone(&db);
                move || db.restore_snapshot(&snapshot())
            });
            if copied {
                commit_hook::after_next_backup_segment_copied(hook);
            } else {
                commit_hook::after_next_backup_state_read(hook);
            }
            let segment = db.backup_incremental(&backups).unwrap();
            joined(&restore).unwrap();
            let found = site.rebuilt(&backups, segment.end_epoch);
            assert_eq!(found, Ok(before), "{what}: the increment");
            assert_ended(&site, &db, &what);
            db.close().unwrap();
        }
    }
}
