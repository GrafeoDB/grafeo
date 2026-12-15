//! A full backup of a database that has no backup cursor starts a chain of its own: no chain from
//! before it goes on, in whichever directory it is.
//!
//! An incremental backup copies the WAL from the cursor on, and a chain may go on when it reaches
//! the cursor. A database loses its cursor when it is released, when the sidecar WAL is removed (a
//! session with the WAL off) or when its file is damaged, and what changed since may be in no log.
//! So the next full backup moves the log on, which puts every earlier chain behind the new cursor.
//! The measure: an incremental backup fails with `GRAFEO-S005`, or its chain restores to the
//! people who are there.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main backup_chain_without_cursor::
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
use grafeo_common::utils::error::ErrorCode;
use grafeo_engine::config::EncryptionConfig;
use grafeo_engine::database::backup::{read_backup_cursor, write_backup_cursor};
use grafeo_engine::{Config, DurabilityMode, GrafeoDB};
use grafeo_storage::wal::{BACKUP_CURSOR_FILE, SEGMENT_HEADER_BYTES, parse_segment_file_name};

type Names = Vec<String>;

fn insert(db: &GrafeoDB, name: &str) {
    db.execute(&format!("INSERT (:Person {{name: '{name}'}})"))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
}

fn names(db: &GrafeoDB) -> Names {
    db.execute("MATCH (p:Person) RETURN p.name AS name ORDER BY name")
        .unwrap()
        .rows()
        .iter()
        .map(|row| row[0].to_string())
        .collect()
}

fn sidecar(path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.wal", path.display()))
}

/// The logs that read-write opens set aside beside the database at `path`, each with its name
/// after the file's: `.wal.damaged`, then `.wal.damaged-<n>`, as one is never overwritten.
fn set_asides(path: &Path) -> Vec<(PathBuf, String)> {
    let file = path.file_name().unwrap().to_string_lossy().into_owned();
    let Ok(entries) = std::fs::read_dir(path.parent().unwrap()) else {
        return Vec::new();
    };
    let mut found: Vec<_> = entries
        .map(|entry| entry.unwrap().path())
        .filter_map(|dir| {
            let suffix = dir
                .file_name()?
                .to_string_lossy()
                .strip_prefix(&file)?
                .to_string();
            let n = suffix.strip_prefix(".wal.damaged")?;
            let numbered = n
                .strip_prefix('-')
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
            (dir.is_dir() && (n.is_empty() || numbered)).then_some((dir, suffix))
        })
        .collect();
    found.sort();
    found
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let target = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_dir(&path, &target);
        } else {
            std::fs::copy(&path, &target).unwrap();
        }
    }
}

/// The files of `db`, open at `from`, as a crash leaves them, copied to `to`: the image, the log
/// and what a salvage set aside. Then `db` closes.
fn crash_copy(db: GrafeoDB, from: &Path, to: &Path) {
    db.file_manager().unwrap().copy_to(to).unwrap();
    if sidecar(from).is_dir() {
        copy_dir(&sidecar(from), &sidecar(to));
    }
    for (dir, suffix) in set_asides(from) {
        copy_dir(&dir, &PathBuf::from(format!("{}{suffix}", to.display())));
    }
    drop(db.close());
}

fn key() -> EncryptionConfig {
    EncryptionConfig::new(Arc::new(KeyChain::new([7; 32])))
}

/// A directory with a database file and two backup directories.
struct Site {
    dir: tempfile::TempDir,
    encrypted: bool,
}

impl Site {
    fn new(encrypted: bool) -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            encrypted,
        }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().join("live.grafeo")
    }

    fn first(&self) -> PathBuf {
        self.dir.path().join("first")
    }

    fn second(&self) -> PathBuf {
        self.dir.path().join("second")
    }

    fn config(&self, path: &Path) -> Config {
        let config = Config::persistent(path);
        if self.encrypted {
            config.with_encryption(key())
        } else {
            config
        }
    }

    /// Opens `path` with its WAL on, whatever the file keeps.
    fn open(&self, path: &Path) -> GrafeoDB {
        GrafeoDB::with_config(self.config(path).with_wal()).unwrap()
    }

    fn open_without_wal(&self, path: &Path) -> GrafeoDB {
        GrafeoDB::with_config(self.config(path).without_wal()).unwrap()
    }

    /// The database as a crash of `db` leaves its files: what no checkpoint wrote and no log holds
    /// is gone.
    fn crash(&self, db: GrafeoDB, name: &str) -> PathBuf {
        let crashed = self.dir.path().join(name);
        crash_copy(db, &self.path(), &crashed);
        crashed
    }

    /// What is wrong when an incremental backup of `db` into `backups` is not refused with
    /// `GRAFEO-S005`: after a salvage no chain goes on, whatever it holds.
    fn refused_chain(&self, db: &GrafeoDB, backups: &Path) -> Option<String> {
        match db.backup_incremental(backups) {
            Err(error) if error.error_code() == ErrorCode::BackupChainBroken => None,
            Ok(_) => Some(format!(
                "\n  goes on: live {:?}, chain {:?}",
                names(db),
                self.rebuilt(backups)
            )),
            Err(error) => Some(format!("\n  another error: {error}")),
        }
    }

    /// The people that the chain in `backups` restores to at its end.
    fn rebuilt(&self, backups: &Path) -> Result<Names, String> {
        let manifest = GrafeoDB::read_backup_manifest(backups).unwrap().unwrap();
        let epoch = manifest.segments.last().unwrap().end_epoch;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rebuilt.grafeo");
        if self.encrypted {
            GrafeoDB::restore_to_epoch_with(backups, epoch, &path, &key())
        } else {
            GrafeoDB::restore_to_epoch(backups, epoch, &path)
        }
        .map_err(|error| error.to_string())?;
        let rebuilt = self.open(&path);
        let found = names(&rebuilt);
        rebuilt.close().map_err(|error| error.to_string())?;
        Ok(found)
    }

    /// An incremental backup of `db` into `backups`: what is wrong when it is accepted and its
    /// chain does not hold the people who are there, or when it fails with another error.
    fn wrong_chain(&self, db: &GrafeoDB, backups: &Path) -> Option<String> {
        match db.backup_incremental(backups) {
            Ok(_) => {
                let (live, chain) = (names(db), self.rebuilt(backups));
                (chain.as_ref() != Ok(&live))
                    .then(|| format!("\n  live  {live:?}\n  chain {chain:?}"))
            }
            Err(error) => (error.error_code() != ErrorCode::BackupChainBroken)
                .then(|| format!("\n  another error: {error}")),
        }
    }

    /// The chain in `first` is refused, twice, and the one in `second` goes on.
    fn assert_only_the_second_goes_on(&self, db: &GrafeoDB, what: &str) {
        for time in 1..=2 {
            let outcome = db.backup_incremental(&self.first());
            let code = outcome.as_ref().map_err(|error| error.error_code()).err();
            assert_eq!(
                code,
                Some(ErrorCode::BackupChainBroken),
                "{what}, time {time}: {outcome:?}"
            );
        }
        insert(db, "Shosanna");
        db.backup_incremental(&self.second())
            .unwrap_or_else(|error| panic!("{what}: the second directory: {error}"));
        assert_eq!(self.rebuilt(&self.second()), Ok(names(db)), "{what}");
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
// A session with the WAL off
// ---------------------------------------------------------------------------

/// With logged writes or none around a session that writes with the WAL off, with a full backup
/// into a second directory after it, which gives the database a cursor again, and without.
#[test]
fn no_chain_goes_on_past_a_session_without_the_wal() {
    let mut wrong = Vec::new();
    for bits in 0..16 {
        let [logged_before, logged_after, second, logged_last] =
            [1, 2, 4, 8].map(|bit| bits & bit != 0);
        let case = format!(
            "logged writes before it: {logged_before}, after it: {logged_after}, a second \
             directory: {second}, then logged writes: {logged_last}"
        );
        let site = Site::new(false);
        let db = site.open(&site.path());
        insert(&db, "Alix");
        db.backup_full(&site.first()).unwrap();
        if logged_before {
            insert(&db, "Gus");
        }
        db.close().unwrap();

        let db = site.open_without_wal(&site.path());
        insert(&db, "Vincent");
        db.close().unwrap();

        let db = site.open(&site.path());
        if logged_after {
            insert(&db, "Jules");
        }
        if second {
            db.backup_full(&site.second()).unwrap();
        }
        if logged_last {
            insert(&db, "Mia");
        }
        assert!(
            names(&db).iter().any(|name| name.contains("Vincent")),
            "{case}"
        );
        let what = site.wrong_chain(&db, &site.first());
        wrong.extend(what.map(|what| format!("{case}:{what}")));
        db.close().unwrap();
    }
    assert_none(&wrong);
}

/// A full backup taken with the WAL off holds commits that a crash then loses, as the file does not
/// have them yet. So no chain goes on from it: for a file whose log has a position, and for one
/// whose log never held a commit.
#[test]
fn a_full_backup_without_the_wal_is_never_continued() {
    for (logged, written_after) in [(true, false), (true, true), (false, false), (false, true)] {
        let what = format!("a log before: {logged}, written after the crash: {written_after}");
        let site = Site::new(false);
        let db = if logged {
            site.open(&site.path())
        } else {
            site.open_without_wal(&site.path())
        };
        insert(&db, "Alix");
        db.close().unwrap();

        let db = site.open_without_wal(&site.path());
        insert(&db, "Gus");
        db.backup_full(&site.first()).unwrap();
        let crashed = site.crash(db, "crashed.grafeo");

        let db = site.open(&crashed);
        assert!(
            !names(&db).iter().any(|name| name.contains("Gus")),
            "{what}: the crash lost Gus"
        );
        if written_after {
            insert(&db, "Vincent");
        }
        db.backup_full(&site.second()).unwrap();
        site.assert_only_the_second_goes_on(&db, &what);
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// A cursor that is gone or of no use
// ---------------------------------------------------------------------------

/// A released cursor, one that cannot be read and one of the first WAL format, without a log
/// position, all count as none.
#[test]
fn a_cursor_of_no_use_counts_as_none() {
    for how in ["released", "unreadable", "without a position"] {
        let site = Site::new(false);
        let db = site.open(&site.path());
        insert(&db, "Alix");
        db.backup_full(&site.first()).unwrap();
        let wal = sidecar(&site.path());
        match how {
            "released" => assert!(db.release_backup_cursor().unwrap()),
            "unreadable" => {
                std::fs::write(wal.join(BACKUP_CURSOR_FILE), [b'{', 3, 19]).unwrap();
            }
            _ => {
                let mut cursor = read_backup_cursor(&wal).unwrap().unwrap();
                cursor.wal_lsn = None;
                write_backup_cursor(&wal, &cursor).unwrap();
            }
        }
        db.backup_full(&site.second())
            .unwrap_or_else(|error| panic!("{how}: {error}"));
        site.assert_only_the_second_goes_on(&db, how);
        db.close().unwrap();
    }
}

/// A full backup without a cursor that fails at any point leaves no wrong chain: the next full
/// backup starts one that goes on, and the first directory's stays refused.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_full_backup_that_fails_leaves_no_wrong_chain() {
    use grafeo_common::testing::crash::{fired_failure, with_failure_at};

    for count in 1..=256 {
        let site = Site::new(false);
        let db = site.open(&site.path());
        insert(&db, "Alix");
        db.backup_full(&site.first()).unwrap();
        db.release_backup_cursor().unwrap();
        let outcome = with_failure_at(count, || db.backup_full(&site.second()));
        let Some(point) = fired_failure() else {
            outcome.unwrap();
            assert!(count > 1, "no failure landed in the backup");
            return;
        };
        let what = format!("failure {count}, {point}");
        // A log that failed refuses the close and what comes after; the drop lets the file go.
        drop(db.close());
        drop(db);
        let db = site.open(&site.path());
        assert_eq!(names(&db).len(), 1, "{what}: the data");
        assert_none(Vec::from_iter(site.wrong_chain(&db, &site.first())).as_slice());
        db.backup_full(&site.second())
            .unwrap_or_else(|error| panic!("{what}: the next full backup: {error}"));
        site.assert_only_the_second_goes_on(&db, &what);
        db.close().unwrap();
    }
    panic!("the backup still failed after 256 points");
}

/// A restore that fails after it replaced the graph may leave the restored graph in memory and the
/// old one in the file, so a full backup is refused until the reopen. One that fails before it
/// replaced anything backs up the old graph, and a failure the checkpoint absorbs leaves a restore
/// that succeeded and a backup of the restored graph. At every point the restore can fail, no
/// chain goes on over the graph that the next open finds.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_full_backup_after_a_failed_restore_is_not_continued_over_the_old_graph() {
    use grafeo_common::testing::crash::{fired_failure, with_failure_at};

    let (snapshot, restored) = {
        let db = GrafeoDB::new_in_memory();
        for name in ["Vincent", "Jules", "Mia"] {
            insert(&db, name);
        }
        (db.export_snapshot().unwrap(), names(&db))
    };
    let mut wrong = Vec::new();
    for count in 1..=256 {
        for other_directory in [false, true] {
            let site = Site::new(false);
            let db = site.open(&site.path());
            insert(&db, "Alix");
            let old = names(&db);
            db.backup_full(&site.first()).unwrap();
            let outcome = with_failure_at(count, || db.restore_snapshot(&snapshot));
            let Some(point) = fired_failure() else {
                outcome.unwrap();
                assert!(count > 1, "no failure landed in the restore");
                return assert_none(&wrong);
            };
            let into = if other_directory {
                site.second()
            } else {
                site.first()
            };
            let what = format!("failure {count}, {point}, another directory: {other_directory}");
            // A failure the checkpoint absorbs is no failure: the restore succeeds, the file holds the
            // restored graph, and a full backup holds it too. A restore that fails after it replaced
            // the graph leaves a database that cannot say what its file holds: it refuses the
            // backup, as it does a commit, until the reopen. One that fails before it replaced
            // anything leaves the old graph, and a full backup of it.
            let succeeded = outcome.is_ok();
            let replaced = names(&db) != old;
            let backup = db.backup_full(&into).map_err(|error| error.error_code());
            let refused = [
                ErrorCode::IncompleteCommit,
                ErrorCode::CheckpointOutcomeUnknown,
            ];
            match (succeeded, replaced, &backup) {
                (true, _, Ok(_)) => {
                    if site.rebuilt(&into).as_ref() != Ok(&restored) {
                        wrong.push(format!("{what}: the full backup is not the restored graph"));
                    }
                }
                (true, _, Err(code)) => {
                    wrong.push(format!(
                        "{what}: the restore succeeded, the backup failed: {code:?}"
                    ));
                }
                (false, true, Ok(_)) => {
                    wrong.push(format!("{what}: a full backup after a failed restore"));
                }
                (false, true, Err(code)) => {
                    if !refused.contains(code) {
                        wrong.push(format!("{what}: refused with {code:?}"));
                    }
                }
                (false, false, Ok(_)) => {
                    if site.rebuilt(&into).as_ref() != Ok(&old) {
                        wrong.push(format!("{what}: the full backup is not the old graph"));
                    }
                }
                (false, false, Err(code)) => {
                    wrong.push(format!(
                        "{what}: nothing was replaced, the backup failed: {code:?}"
                    ));
                }
            }
            let backed_up = backup.is_ok();
            let crashed = site.crash(db, "crashed.grafeo");

            let db = site.open(&crashed);
            let after = names(&db);
            if (succeeded && after != restored) || (!succeeded && !replaced && after != old) {
                wrong.push(format!("{what}: after the reopen, {after:?}"));
            }
            insert(&db, "Gus");
            let mut directories = vec![site.first()];
            if backed_up && other_directory {
                directories.push(into);
            }
            for directory in directories {
                let found = site.wrong_chain(&db, &directory);
                wrong.extend(found.map(|found| format!("{what}:{found}")));
            }
            db.close().unwrap();
        }
    }
    panic!("the restore still failed after 256 points");
}

// ---------------------------------------------------------------------------
// What a full backup leaves in the log
// ---------------------------------------------------------------------------

/// With nothing else logged, a close or a crash after the full backup reopens to the same data,
/// and the chain goes on.
#[test]
fn the_database_reopens_after_a_full_backup_alone() {
    for (encrypted, crash) in [(false, false), (false, true), (true, false), (true, true)] {
        let what = format!("encrypted: {encrypted}, crash: {crash}");
        let site = Site::new(encrypted);
        let db = site.open(&site.path());
        insert(&db, "Alix");
        db.close().unwrap();
        assert!(!sidecar(&site.path()).exists(), "{what}: no log is left");

        let db = site.open(&site.path());
        let (live, epoch) = (names(&db), db.current_epoch());
        db.backup_full(&site.first()).unwrap();
        assert_eq!(db.current_epoch(), epoch, "{what}: a backup is no commit");
        let path = if crash {
            site.crash(db, "crashed.grafeo")
        } else {
            db.close().unwrap();
            site.path()
        };

        let db = site.open(&path);
        assert_eq!(names(&db), live, "{what}: the data");
        assert_eq!(db.current_epoch(), epoch, "{what}: the epoch");
        for name in [None, Some("Gus")] {
            if let Some(name) = name {
                insert(&db, name);
            }
            db.backup_incremental(&site.first())
                .unwrap_or_else(|error| panic!("{what}, after {name:?}: {error}"));
            assert_eq!(
                site.rebuilt(&site.first()),
                Ok(names(&db)),
                "{what}, after {name:?}"
            );
        }
        db.close().unwrap();
    }
}

/// The change feed reads across full backups without a cursor: the commits around them and nothing
/// else, also after a reopen, and an acknowledgement of each goes on to the next.
#[cfg(feature = "cdc")]
#[test]
fn the_change_feed_reads_across_a_full_backup() {
    use std::num::NonZeroUsize;

    const ALL: NonZeroUsize = NonZeroUsize::new(1_000).unwrap();

    let site = Site::new(false);
    let db = site.open(&site.path());
    db.set_cdc(true).unwrap();
    db.backup_full(&site.first()).unwrap();
    insert(&db, "Alix");
    db.release_backup_cursor().unwrap();
    db.backup_full(&site.first()).unwrap();
    insert(&db, "Gus");
    db.release_backup_cursor().unwrap();
    db.backup_full(&site.first()).unwrap();
    let feed = |db: &GrafeoDB| -> Vec<usize> {
        let batches = db.read_cdc_feed(ALL).unwrap();
        batches.iter().map(|batch| batch.events.len()).collect()
    };
    assert_eq!(feed(&db), [1, 1], "a commit of one node each");
    db.close().unwrap();

    let db = site.open(&site.path());
    assert_eq!(feed(&db), [1, 1], "after a reopen");
    for left in [1, 0] {
        let next = db.read_cdc_feed(ALL).unwrap()[0].position;
        db.acknowledge_cdc_feed(next).unwrap();
        assert_eq!(feed(&db).len(), left);
    }
    insert(&db, "Mia");
    assert_eq!(feed(&db), [1], "the feed goes on");
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// A salvaged log
// ---------------------------------------------------------------------------

/// The database after a crash: Alix, Gus and Mia before a full backup into the first directory and
/// Django after it, also in an incremental one if `incremental`, then Hans. One byte in the middle
/// of the commit of `lost` is damaged in the log, and the bytes around the damage come back. Every
/// commit is synced, so the damage is never a torn tail.
fn damaged(site: &Site, lost: &str, incremental: bool) -> (PathBuf, Vec<u8>) {
    let config = site.config(&site.path()).with_wal();
    let db = GrafeoDB::with_config(config.with_wal_durability(DurabilityMode::Sync)).unwrap();
    let mut commit = None;
    let mut insert_noting = |db: &GrafeoDB, name: &str| {
        let start = log_end(&site.path());
        insert(db, name);
        if name == lost {
            commit = Some((start, log_end(&site.path())));
        }
    };
    for name in ["Alix", "Gus", "Mia"] {
        insert_noting(&db, name);
    }
    db.backup_full(&site.first()).unwrap();
    insert_noting(&db, "Django");
    if incremental {
        db.backup_incremental(&site.first()).unwrap();
    }
    insert_noting(&db, "Hans");
    let crashed = site.crash(db, "crashed.grafeo");
    let around = damage_between(&crashed, commit.expect("a commit of the lost one"));
    (crashed, around)
}

/// The newest segment of the log of `path`, and its length.
fn log_end(path: &Path) -> (PathBuf, u64) {
    let newest = std::fs::read_dir(sidecar(path))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|file| file.is_file() && file.extension().is_some_and(|kind| kind == "log"))
        .max()
        .expect("a segment");
    let length = std::fs::metadata(&newest).unwrap().len();
    (newest, length)
}

/// Damages the byte in the middle of what a commit added to the log, in the log of `crashed`; the
/// 32 bytes around it, as damaged.
fn damage_between(crashed: &Path, (start, end): ((PathBuf, u64), (PathBuf, u64))) -> Vec<u8> {
    assert_eq!(start.0, end.0, "the commit is in one segment");
    let segment = sidecar(crashed).join(end.0.file_name().unwrap());
    let mut bytes = std::fs::read(&segment).unwrap();
    let at = usize::try_from(u64::midpoint(start.1, end.1)).unwrap();
    bytes[at] ^= 1;
    let around = bytes[at - 16..at + 16].to_vec();
    std::fs::write(&segment, bytes).unwrap();
    around
}

/// Damages one byte of `lost` in the log of `path`, a database without encryption.
fn damage(path: &Path, lost: &str) {
    let damaged = std::fs::read_dir(sidecar(path))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find_map(|segment| {
            let mut bytes = std::fs::read(&segment).unwrap();
            let at = bytes
                .windows(lost.len())
                .position(|found| found == lost.as_bytes())?;
            bytes[at] ^= 1;
            std::fs::write(&segment, bytes).unwrap();
            Some(segment)
        });
    assert!(damaged.is_some(), "a segment holds {lost}");
}

/// Whether a file beside the database at `path`, in its log or in what a salvage set aside, at
/// any depth, holds `bytes`.
fn kept_beside(path: &Path, bytes: &[u8]) -> bool {
    fn under(dir: &Path, bytes: &[u8]) -> bool {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return false;
        };
        entries.into_iter().any(|entry| {
            let path = entry.unwrap().path();
            if path.is_dir() {
                under(&path, bytes)
            } else {
                let found = std::fs::read(&path).unwrap();
                found.windows(bytes.len()).any(|window| window == bytes)
            }
        })
    }
    under(&sidecar(path), bytes) || set_asides(path).iter().any(|(dir, _)| under(dir, bytes))
}

/// The directories that salvages set aside beside the database at `path`.
fn set_aside_directories(path: &Path) -> usize {
    std::iter::once(sidecar(path))
        .chain(set_asides(path).into_iter().map(|(dir, _)| dir))
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten()
        .filter(|entry| {
            let entry = entry.as_ref().unwrap();
            entry.path().is_dir() && entry.file_name().to_string_lossy().starts_with("damaged-")
        })
        .count()
}

/// The log of `path`: the start of each segment, in its name, and the end of every position it
/// used: each start plus what follows the segment's header, and the backup cursor.
fn log_reach(path: &Path) -> (Vec<u64>, u64) {
    let segments: Vec<(u64, u64)> = std::fs::read_dir(sidecar(path))
        .unwrap()
        .filter_map(|entry| {
            let file = entry.unwrap();
            let start = parse_segment_file_name(file.file_name().to_str()?)?;
            let length = file.metadata().unwrap().len();
            Some((
                start,
                start + length.saturating_sub(SEGMENT_HEADER_BYTES as u64),
            ))
        })
        .collect();
    // A cursor that cannot be read names no position.
    let cursor = read_backup_cursor(&sidecar(path))
        .ok()
        .flatten()
        .and_then(|cursor| cursor.wal_lsn);
    let reach = segments.iter().map(|&(_, end)| end).chain(cursor).max();
    (
        segments.iter().map(|&(start, _)| start).collect(),
        reach.unwrap_or(0),
    )
}

/// What is wrong when a segment of the log of `path` that the old log, `old` from [`log_reach`],
/// did not have starts before the old log's reach: a position the old log used is used again.
fn used_again(path: &Path, (old, reach): &(Vec<u64>, u64)) -> Option<String> {
    let starts: Vec<u64> = std::fs::read_dir(sidecar(path))
        .unwrap()
        .filter_map(|entry| parse_segment_file_name(entry.unwrap().file_name().to_str()?))
        .collect();
    starts
        .iter()
        .any(|start| start < reach && !old.contains(start))
        .then(|| format!("\n  the log starts at {starts:?}, before {reach}"))
}

/// What is wrong when the first read of the change feed of `db` does not fail with
/// `GRAFEO-S006`: after a salvage the feed starts again.
#[cfg(feature = "cdc")]
fn feed_not_restarted(db: &GrafeoDB) -> Option<String> {
    const ALL: std::num::NonZeroUsize = std::num::NonZeroUsize::new(1_000).unwrap();
    match db.read_cdc_feed(ALL) {
        Err(error) if error.error_code() == ErrorCode::CdcFeedTruncated => None,
        other => Some(format!("\n  the feed goes on: {other:?}")),
    }
}

fn before(lost: &str) -> Vec<String> {
    let all = ["\"Alix\"", "\"Gus\"", "\"Mia\"", "\"Django\""];
    let at = all.iter().position(|name| name.contains(lost)).unwrap();
    all[..at].iter().map(ToString::to_string).collect()
}

/// An open that salvages a damaged log cuts it, and the chain may hold the commits it lost, so the
/// next incremental backup is refused: with a few writes after the salvage or many, which end
/// before or after the old cursor, with a reopen, with a full backup into a second directory, and
/// encrypted. A full backup then starts a chain that goes on, and the log uses no position twice.
#[test]
fn no_chain_goes_on_past_a_salvaged_log() {
    let mut wrong = Vec::new();
    for case in 0..128 {
        let axis = |bit: u32| case >> bit & 1 == 1;
        let (lost, incremental) = [
            ("Gus", false),
            ("Gus", true),
            ("Django", false),
            ("Django", true),
        ][case >> 4 & 3];
        let (many, reopen, second, written) = (axis(0), axis(1), axis(2), axis(3));
        let encrypted = axis(6);
        let what = format!(
            "{lost} lost, an incremental backup before: {incremental}, written after it: \
             {written}, many: {many}, a reopen: {reopen}, a second directory: {second}, \
             encrypted: {encrypted}"
        );
        if many && !written {
            continue;
        }
        let site = Site::new(encrypted);
        let (crashed, around) = damaged(&site, lost, incremental);
        let reach = log_reach(&crashed);
        assert!(
            GrafeoDB::with_config(site.config(&crashed)).is_err(),
            "{what}: the damage refuses a plain open"
        );
        let mut db = GrafeoDB::with_config(site.config(&crashed).with_wal_salvage()).unwrap();
        assert_eq!(names(&db), before(lost), "{what}: the commits before it");
        if reopen {
            db.close().unwrap();
            drop(db);
            db = site.open(&crashed);
            assert_eq!(names(&db), before(lost), "{what}: after a reopen");
        }
        if written {
            insert(&db, "Vincent");
        }
        if many {
            for index in 0..50 {
                insert(&db, &format!("Butch {index}"));
            }
        }
        if second {
            db.backup_full(&site.second()).unwrap();
        }
        let found = site.refused_chain(&db, &site.first());
        wrong.extend(found.map(|found| format!("{what}:{found}")));

        // A full backup starts a chain that goes on, in the first directory too.
        db.backup_full(&site.first()).unwrap();
        insert(&db, "Shosanna");
        if let Err(error) = db.backup_incremental(&site.first()) {
            wrong.push(format!("{what}: after a full backup: {error}"));
        } else if site.rebuilt(&site.first()) != Ok(names(&db)) {
            wrong.push(format!("{what}: after a full backup: another graph"));
        }
        wrong.extend(used_again(&crashed, &reach).map(|found| format!("{what}:{found}")));
        db.close().unwrap();
        // The checkpoints of the close keep what the salvage set aside.
        if !kept_beside(&crashed, &around) {
            wrong.push(format!("{what}: the damaged log is gone after the close"));
        }
    }
    assert_none(&wrong);
}

/// The database the salvage child opens.
#[cfg(feature = "testing-crash-injection")]
const SALVAGE_PATH_VAR: &str = "GRAFEO_SALVAGE_CRASH_PATH";
/// The crash point the salvage child arms, counted from 1.
#[cfg(feature = "testing-crash-injection")]
const SALVAGE_CRASH_VAR: &str = "GRAFEO_SALVAGE_CRASH_AT";
/// Exit code of a salvage child whose open crashed.
#[cfg(feature = "testing-crash-injection")]
const CRASHED: i32 = 29;
/// Exit code of a salvage child whose open completed.
#[cfg(feature = "testing-crash-injection")]
const OPENED: i32 = 31;
/// Exit code of a salvage child that failed for another reason than the injected crash.
#[cfg(feature = "testing-crash-injection")]
const FAILED: i32 = 37;

/// Child-process entry for [`no_chain_goes_on_past_a_salvage_that_crashed`]: the salvaging open
/// with a crash armed. Whatever happens, the process exits without a `Drop` of the database, as a
/// crash leaves it. A no-op when run directly.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn salvage_crash_child() {
    let (Some(path), Ok(crash_at)) = (
        std::env::var_os(SALVAGE_PATH_VAR),
        std::env::var(SALVAGE_CRASH_VAR),
    ) else {
        return;
    };
    std::panic::set_hook(Box::new(|info| {
        let injected = info
            .payload()
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| info.payload().downcast_ref::<&str>().copied())
            .is_some_and(|message| message.contains("crash injection at"));
        eprintln!("{}: {info}", if injected { "crashed" } else { "failed" });
        std::process::exit(if injected { CRASHED } else { FAILED });
    }));
    grafeo_common::testing::crash::enable_crash_at(crash_at.parse().unwrap());
    let opened = GrafeoDB::with_config(Config::persistent(Path::new(&path)).with_wal_salvage());
    grafeo_common::testing::crash::disable_crash();
    let code = if opened.is_ok() { OPENED } else { FAILED };
    std::process::exit(code);
}

/// A crash at any point of the salvaging open, in a child process, keeps the damaged log (in place
/// or set aside) and the commits before the damage, and leaves no chain that goes on over them:
/// with commits after the damage, and with none after an incremental backup that holds the damaged
/// commit, where the old backup cursor and the change feed's are the end of what the log held.
/// The change feed starts again, and the log goes on past every position the old log used.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn no_chain_goes_on_past_a_salvage_that_crashed() {
    crash_sweep("damage inside the log", |site| damaged(site, "Gus", false));
    crash_sweep(
        "the old cursor at the end of the log",
        old_cursor_at_the_end,
    );
}

/// Alix, a full backup, Gus, an incremental backup that seals the segment with Gus, and with the
/// change feed on and acknowledged to its end, then a crash; Gus's commit is damaged, and the
/// empty segment the backup started is gone, so the old cursors are the end of the log. The
/// database, and the bytes around the damage.
fn old_cursor_at_the_end(site: &Site) -> (PathBuf, Vec<u8>) {
    let config = site.config(&site.path()).with_wal();
    let db = GrafeoDB::with_config(config.with_wal_durability(DurabilityMode::Sync)).unwrap();
    #[cfg(feature = "cdc")]
    db.set_cdc(true).unwrap();
    insert(&db, "Alix");
    db.backup_full(&site.first()).unwrap();
    let start = log_end(&site.path());
    insert(&db, "Gus");
    let commit = (start, log_end(&site.path()));
    db.backup_incremental(&site.first()).unwrap();
    #[cfg(feature = "cdc")]
    acknowledge_all(&db);
    let crashed = site.crash(db, "crashed.grafeo");
    let around = damage_between(&crashed, commit);
    // The backup sealed the segment with Gus and started an empty one at its cursor. Without
    // that one the log no longer says how far it went: the cursor is the end of the log.
    let (empty, length) = log_end(&crashed);
    assert_eq!(length, 128, "{}: only a header", empty.display());
    std::fs::remove_file(empty).unwrap();
    (crashed, around)
}

/// Reads the change feed of `db` to its end and acknowledges it there; the position, as a log
/// position.
#[cfg(feature = "cdc")]
fn acknowledge_all(db: &GrafeoDB) -> u64 {
    const ALL: std::num::NonZeroUsize = std::num::NonZeroUsize::new(1_000).unwrap();
    let last = db.read_cdc_feed(ALL).unwrap().last().unwrap().position;
    db.acknowledge_cdc_feed(last).unwrap();
    let token = last.to_token();
    token.split(':').next().unwrap().parse().unwrap()
}

/// Runs the salvaging open of the database `setup` makes in a child process with a crash armed at
/// each point in turn, until it opens. After each crash the database holds Alix alone, the bytes
/// `setup` returns stay beside it, no chain goes on, a change feed that was on starts again, and
/// the log uses no position twice.
#[cfg(feature = "testing-crash-injection")]
fn crash_sweep(case: &str, setup: impl Fn(&Site) -> (PathBuf, Vec<u8>)) {
    use grafeo_common::testing::child_process;

    let mut wrong = Vec::new();
    for count in 1..=256 {
        let mut opened = false;
        for second in [false, true] {
            let what = format!("{case}, a crash at point {count}, a second directory: {second}");
            let site = Site::new(false);
            let (path, around) = setup(&site);
            let reach = log_reach(&path);
            let output = child_process::output(
                grafeo_common::child_test!("salvage_crash_child")
                    .env(SALVAGE_PATH_VAR, &path)
                    .env(SALVAGE_CRASH_VAR, count.to_string()),
            )
            .unwrap();
            opened = match output.status.code() {
                Some(OPENED) => true,
                Some(CRASHED) => false,
                other => panic!(
                    "{what}: the child exited with {other:?}:\n{}",
                    String::from_utf8_lossy(&output.stderr)
                ),
            };
            // What a crash leaves: the damaged bytes, in the log or set aside, never gone.
            if !kept_beside(&path, &around) {
                wrong.push(format!("{what}: the damaged log is gone"));
            }
            // Once the log is cut a plain open takes it; before, it still names the damage.
            let db = GrafeoDB::with_config(site.config(&path))
                .or_else(|_| GrafeoDB::with_config(site.config(&path).with_wal_salvage()))
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(names(&db), before("Gus"), "{what}");
            #[cfg(feature = "cdc")]
            if db.is_cdc_enabled() {
                wrong.extend(feed_not_restarted(&db).map(|found| format!("{what}:{found}")));
            }
            insert(&db, "Vincent");
            if second {
                db.backup_full(&site.second()).unwrap();
            }
            let found = site.refused_chain(&db, &site.first());
            wrong.extend(found.map(|found| format!("{what}:{found}")));
            wrong.extend(used_again(&path, &reach).map(|found| format!("{what}:{found}")));
            db.close().unwrap();
            // A crash between the checkpoint past the old log and the move would lose the bytes at
            // the next checkpoint: the close.
            if !kept_beside(&path, &around) {
                wrong.push(format!("{what}: the damaged log is gone after the close"));
            }
        }
        if opened {
            assert_none(&wrong);
            assert!(count > 5, "only {count} points");
            return;
        }
    }
    panic!("the open still crashed after 256 points");
}

/// Alix, a full backup, Gus, an incremental backup that seals the segment with Gus, Django, and
/// with `feed_ahead` Hans, the change feed acknowledged to its end, else a second incremental
/// backup; then a crash. Gus's commit is damaged and every segment after his is gone, so the
/// cursors lie past what is left of the log. The database, and the feed's position.
#[cfg(feature = "cdc")]
fn cursors_past_the_log(site: &Site, feed_ahead: bool) -> (PathBuf, u64) {
    let config = site.config(&site.path()).with_wal();
    let db = GrafeoDB::with_config(config.with_wal_durability(DurabilityMode::Sync)).unwrap();
    db.set_cdc(true).unwrap();
    insert(&db, "Alix");
    db.backup_full(&site.first()).unwrap();
    let start = log_end(&site.path());
    insert(&db, "Gus");
    let commit = (start, log_end(&site.path()));
    // Seals the segment with Gus: Django goes into the next one.
    db.backup_incremental(&site.first()).unwrap();
    let mut feed = acknowledge_all(&db);
    insert(&db, "Django");
    if feed_ahead {
        // A position is where a commit starts: Hans's lies past the backup cursor.
        insert(&db, "Hans");
        feed = acknowledge_all(&db);
    } else {
        db.backup_incremental(&site.first()).unwrap();
    }
    let crashed = site.crash(db, "crashed.grafeo");
    damage_between(&crashed, commit.clone());
    let last = parse_segment_file_name(commit.1.0.file_name().unwrap().to_str().unwrap());
    for entry in std::fs::read_dir(sidecar(&crashed)).unwrap() {
        let file = entry.unwrap().path();
        let start = parse_segment_file_name(file.file_name().unwrap().to_str().unwrap());
        if start.is_some() && start > last {
            std::fs::remove_file(file).unwrap();
        }
    }
    (crashed, feed)
}

/// The cursor file in the log of `crashed`: the change feed's if `feed`, else the backup cursor.
#[cfg(feature = "cdc")]
fn cursor_file(crashed: &Path, feed: bool) -> PathBuf {
    std::fs::read_dir(sidecar(crashed))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| {
            let name = path.file_name().unwrap().to_string_lossy();
            if feed {
                name.starts_with("cdc_cursor_")
            } else {
                name == BACKUP_CURSOR_FILE
            }
        })
        .unwrap_or_else(|| panic!("{}: a cursor", crashed.display()))
}

/// A cursor that cannot be read may lie past what is left of the log, so the salvaging open
/// cannot tell how far the log went: it warns and names the cursor's file, removes the file, and
/// the log goes on 2^48 past every position it knows. No chain and no feed goes on, and the log
/// uses no position twice.
#[cfg(feature = "cdc")]
#[test]
fn an_unreadable_cursor_moves_the_log_far_past() {
    const MARGIN: u64 = 1 << 48;
    type Setup = fn(&Site) -> (PathBuf, u64);
    let setups: [(&str, Setup); 3] = [
        // The feed's cursor lies inside the log there: its position adds nothing.
        ("the old cursors at the end of the log", |site| {
            (old_cursor_at_the_end(site).0, 0)
        }),
        ("the backup cursor past the log", |site| {
            cursors_past_the_log(site, false)
        }),
        ("the feed's cursor past the log", |site| {
            cursors_past_the_log(site, true)
        }),
    ];
    let mut wrong = Vec::new();
    for (case, setup) in setups {
        for feed in [false, true] {
            let what = format!("{case}, the feed's cursor unreadable: {feed}");
            let site = Site::new(false);
            let (crashed, feed_at) = setup(&site);
            let (old, reach) = log_reach(&crashed);
            let cursor = cursor_file(&crashed, feed);
            std::fs::write(&cursor, b"not a cursor").unwrap();
            let known = log_reach(&crashed).1.max(if feed { 0 } else { feed_at });
            let db = GrafeoDB::with_config(site.config(&crashed).with_wal_salvage())
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            assert_eq!(names(&db), ["\"Alix\""], "{what}");
            let warned = db.open_warnings().iter().any(|warning| {
                matches!(warning, grafeo_engine::OpenWarning::UnreadableCursor { file }
                    if file.file_name() == cursor.file_name())
                    && warning.code() == "UNREADABLE_CURSOR"
            });
            if !warned {
                wrong.push(format!("{what}: no warning names {cursor:?}"));
            }
            // The feed starts again with a new cursor of its own.
            if std::fs::read(&cursor).is_ok_and(|bytes| bytes == b"not a cursor") {
                wrong.push(format!("{what}: {cursor:?} is still there"));
            }
            wrong.extend(feed_not_restarted(&db).map(|found| format!("{what}:{found}")));
            insert(&db, "Vincent");
            let found = site.refused_chain(&db, &site.first());
            wrong.extend(found.map(|found| format!("{what}:{found}")));
            let reach = (old, reach.max(feed_at));
            wrong.extend(used_again(&crashed, &reach).map(|found| format!("{what}:{found}")));
            let new: Vec<u64> = std::fs::read_dir(sidecar(&crashed))
                .unwrap()
                .filter_map(|entry| parse_segment_file_name(entry.unwrap().file_name().to_str()?))
                .filter(|start| !reach.0.contains(start))
                .collect();
            if new.is_empty() || new.iter().any(|&start| start < known + MARGIN) {
                wrong.push(format!(
                    "{what}: the log starts at {new:?}, not past {known} + 2^48"
                ));
            }
            db.close().unwrap();
        }
    }
    assert_none(&wrong);
}

/// A known position within 2^48 of the largest one leaves the log no room to go past a cursor
/// that cannot be read: the salvaging open fails.
#[cfg(feature = "cdc")]
#[test]
fn an_unreadable_cursor_near_the_largest_position_fails_the_open() {
    let site = Site::new(false);
    let crashed = old_cursor_at_the_end(&site).0;
    let wal = sidecar(&crashed);
    let mut cursor = read_backup_cursor(&wal).unwrap().unwrap();
    cursor.wal_lsn = Some(u64::MAX - (1 << 47));
    write_backup_cursor(&wal, &cursor).unwrap();
    std::fs::write(cursor_file(&crashed, true), b"not a cursor").unwrap();
    match GrafeoDB::with_config(site.config(&crashed).with_wal_salvage()) {
        Ok(_) => panic!("the open went through"),
        Err(error) => assert!(error.to_string().contains("largest"), "{error}"),
    }
}

/// The cursors may lie past what is left of the log: segments that are gone no longer say how far
/// it went. The log goes on past the backup cursor and past the change feed's, whichever is ahead,
/// the chain is refused, and the feed starts again.
#[cfg(feature = "cdc")]
#[test]
fn the_log_goes_on_past_both_cursors() {
    let mut wrong = Vec::new();
    for feed_ahead in [false, true] {
        let what = format!("the change feed's cursor ahead: {feed_ahead}");
        let site = Site::new(false);
        let (crashed, feed) = cursors_past_the_log(&site, feed_ahead);
        let (old, reach) = log_reach(&crashed);
        let reach = (old, reach.max(feed));
        let db = GrafeoDB::with_config(site.config(&crashed).with_wal_salvage()).unwrap();
        assert_eq!(names(&db), ["\"Alix\""], "{what}");
        wrong.extend(feed_not_restarted(&db).map(|found| format!("{what}:{found}")));
        insert(&db, "Vincent");
        let found = site.refused_chain(&db, &site.first());
        wrong.extend(found.map(|found| format!("{what}:{found}")));
        wrong.extend(used_again(&crashed, &reach).map(|found| format!("{what}:{found}")));
        db.close().unwrap();
    }
    assert_none(&wrong);
}

/// The change feed may have given the commits a salvage left out, so its next read says that the
/// log is gone, and it goes on from there with the commits after the salvage.
#[cfg(feature = "cdc")]
#[test]
fn the_change_feed_starts_again_after_a_salvage() {
    use grafeo_common::utils::error::{Error, StorageError};
    use grafeo_engine::cdc::CdcPosition;
    use std::num::NonZeroUsize;

    const ALL: NonZeroUsize = NonZeroUsize::new(1_000).unwrap();

    for (lost, acknowledged) in [("Gus", 0), ("Gus", 3), ("Mia", 1), ("Mia", 2), ("Mia", 3)] {
        for reopen in [false, true] {
            let what = format!("{lost} lost, {acknowledged} acknowledged, a reopen: {reopen}");
            let site = Site::new(false);
            let config = site.config(&site.path()).with_wal();
            let db =
                GrafeoDB::with_config(config.with_wal_durability(DurabilityMode::Sync)).unwrap();
            db.set_cdc(true).unwrap();
            for name in ["Alix", "Gus", "Mia"] {
                insert(&db, name);
            }
            let batches = db.read_cdc_feed(ALL).unwrap();
            assert_eq!(batches.len(), 3, "{what}");
            if acknowledged > 0 {
                db.acknowledge_cdc_feed(batches[acknowledged - 1].position)
                    .unwrap();
            }
            // A synced commit after the damaged one, so it is never a torn tail.
            insert(&db, "Hans");
            let path = site.crash(db, "crashed.grafeo");
            damage(&path, lost);

            let mut db = GrafeoDB::with_config(site.config(&path).with_wal_salvage()).unwrap();
            assert_eq!(names(&db), before(lost), "{what}");
            if reopen {
                db.close().unwrap();
                drop(db);
                db = site.open(&path);
            }
            insert(&db, "Vincent");
            let resume = match db.read_cdc_feed(ALL) {
                Err(Error::Storage(storage)) => match *storage {
                    StorageError::CdcFeedTruncated {
                        first_available,
                        epoch,
                    } => CdcPosition::from_token(&format!("{first_available}:{epoch}")).unwrap(),
                    other => panic!("{what}: {other}"),
                },
                other => panic!("{what}: {other:?}"),
            };
            db.acknowledge_cdc_feed(resume).unwrap();
            insert(&db, "Jules");
            let events: usize = db
                .read_cdc_feed(ALL)
                .unwrap()
                .iter()
                .map(|batch| batch.events.len())
                .sum();
            assert_eq!(events, 2, "{what}: Vincent and Jules");
            db.close().unwrap();
        }
    }
}

/// A file that 0.6.3 salvaged keeps `damaged-*` in its log, its backup cursor, and a commit after
/// the salvage. The first read-write open here finishes the salvage, with the WAL on or off: what
/// was set aside goes beside the log, and the old chain is refused. A full backup starts one that
/// goes on.
#[test]
fn a_file_that_0_6_3_salvaged_ends_its_chain() {
    let mut wrong = Vec::new();
    for without_wal in [false, true] {
        let what = format!("the WAL off at the first open: {without_wal}");
        let site = Site::new(false);
        let path = site.path();
        let around = salvaged_by_0_6_3(&site);
        let db = if without_wal {
            site.open_without_wal(&path)
        } else {
            site.open(&path)
        };
        assert_eq!(names(&db), ["\"Alix\"", "\"Vincent\""], "{what}");
        if !kept_beside(&path, &around) {
            wrong.push(format!("{what}: the damaged log is gone"));
        }
        let still = std::fs::read_dir(sidecar(&path)).is_ok_and(|mut entries| {
            entries.any(|entry| {
                let name = entry.unwrap().file_name();
                name.to_string_lossy().starts_with("damaged-")
            })
        });
        if still {
            wrong.push(format!(
                "{what}: the log still holds what the salvage set aside"
            ));
        }
        let db = if without_wal {
            db.close().unwrap();
            drop(db);
            site.open(&path)
        } else {
            db
        };
        insert(&db, "Jules");
        let found = site.refused_chain(&db, &site.first());
        wrong.extend(found.map(|found| format!("{what}:{found}")));
        db.backup_full(&site.first()).unwrap();
        insert(&db, "Shosanna");
        db.backup_incremental(&site.first())
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        assert_eq!(site.rebuilt(&site.first()), Ok(names(&db)), "{what}");
        db.close().unwrap();
        drop(db);
        if !kept_beside(&path, &around) {
            wrong.push(format!("{what}: the damaged log is gone after the close"));
        }
    }
    assert_none(&wrong);
}

/// Copies the file that 0.6.3 salvaged to the site's database, with its log, and its chain to the
/// first directory; the bytes around the damage, as damaged.
fn salvaged_by_0_6_3(site: &Site) -> Vec<u8> {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/salvaged-0.6.3");
    std::fs::copy(fixture.join("salvaged.grafeo"), site.path()).unwrap();
    copy_dir(&fixture.join("salvaged.grafeo.wal"), &sidecar(&site.path()));
    copy_dir(&fixture.join("backups"), &site.first());
    let hex = std::fs::read_to_string(fixture.join("damaged-bytes.txt")).unwrap();
    let hex = hex.trim();
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
        .collect()
}

/// A crash at any point of the first open of the file that 0.6.3 salvaged, in a child process:
/// the next open finishes the salvage. It keeps the rows and what was set aside, also after its
/// close, and refuses the old chain.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_crash_in_the_first_open_of_a_file_that_0_6_3_salvaged_ends_its_chain() {
    use grafeo_common::testing::child_process;

    let mut wrong = Vec::new();
    for count in 1..=256 {
        let what = format!("a crash at point {count}");
        let site = Site::new(false);
        let path = site.path();
        let around = salvaged_by_0_6_3(&site);
        let output = child_process::output(
            grafeo_common::child_test!("salvage_crash_child")
                .env(SALVAGE_PATH_VAR, &path)
                .env(SALVAGE_CRASH_VAR, count.to_string()),
        )
        .unwrap();
        let opened = match output.status.code() {
            Some(OPENED) => true,
            Some(CRASHED) => false,
            other => panic!(
                "{what}: the child exited with {other:?}:\n{}",
                String::from_utf8_lossy(&output.stderr)
            ),
        };
        if !kept_beside(&path, &around) {
            wrong.push(format!("{what}: the damaged log is gone"));
        }
        let db = site.open(&path);
        assert_eq!(names(&db), ["\"Alix\"", "\"Vincent\""], "{what}");
        insert(&db, "Jules");
        let found = site.refused_chain(&db, &site.first());
        wrong.extend(found.map(|found| format!("{what}:{found}")));
        db.close().unwrap();
        drop(db);
        if !kept_beside(&path, &around) {
            wrong.push(format!("{what}: the damaged log is gone after the close"));
        }
        if opened {
            assert_none(&wrong);
            assert!(count > 3, "only {count} points");
            return;
        }
    }
    panic!("the open still crashed after 256 points");
}

/// A newest segment emptied right after a full backup no longer says how far the log went. The
/// salvage still sets it aside and moves past the cursor, so no chain goes on over what it lost.
#[test]
fn no_chain_goes_on_past_an_emptied_newest_segment() {
    let mut wrong = Vec::new();
    for written in [false, true] {
        let what = format!("written after the backup: {written}");
        let site = Site::new(false);
        let config = site.config(&site.path()).with_wal();
        let db = GrafeoDB::with_config(config.with_wal_durability(DurabilityMode::Sync)).unwrap();
        for name in ["Alix", "Gus", "Mia"] {
            insert(&db, name);
        }
        db.backup_full(&site.first()).unwrap();
        if written {
            insert(&db, "Django");
        }
        let crashed = site.crash(db, "crashed.grafeo");
        let (newest, length) = log_end(&crashed);
        std::fs::write(&newest, vec![0; usize::try_from(length).unwrap()]).unwrap();
        assert!(
            GrafeoDB::with_config(site.config(&crashed)).is_err(),
            "{what}: an emptied segment refuses a plain open"
        );
        let db = GrafeoDB::with_config(site.config(&crashed).with_wal_salvage()).unwrap();
        // The full backup's checkpoint wrote the image; what came after it is lost.
        assert_eq!(
            names(&db),
            ["\"Alix\"", "\"Gus\"", "\"Mia\""],
            "{what}: the rows kept"
        );
        insert(&db, "Vincent");
        let found = site.refused_chain(&db, &site.first());
        wrong.extend(found.map(|found| format!("{what}:{found}")));
        db.backup_full(&site.first()).unwrap();
        insert(&db, "Shosanna");
        db.backup_incremental(&site.first())
            .unwrap_or_else(|error| panic!("{what}: {error}"));
        assert_eq!(site.rebuilt(&site.first()), Ok(names(&db)), "{what}");
        db.close().unwrap();
    }
    assert_none(&wrong);
}

/// Damage in a segment before the one the backup cursor points into: the salvage cuts the log
/// there, and the chain, which holds commits after the damage, is refused.
#[test]
fn no_chain_goes_on_past_damage_before_the_cursor() {
    let site = Site::new(false);
    let config = site
        .config(&site.path())
        .with_wal()
        .with_wal_durability(DurabilityMode::Sync)
        .with_wal_segment_size(1 << 20);
    let db = GrafeoDB::with_config(config).unwrap();
    insert(&db, "Alix");
    db.backup_full(&site.first()).unwrap();
    let start = log_end(&site.path());
    insert(&db, "Gus");
    let commit = (start, log_end(&site.path()));
    // Writes until the log goes on in a new segment.
    let mut round = 0;
    while log_end(&site.path()).0 == commit.1.0 {
        db.execute(&format!(
            "UNWIND range(1, 100) AS i INSERT (:Filler {{round: {round}, note: '{}'}})",
            "x".repeat(1000)
        ))
        .unwrap();
        round += 1;
        assert!(round < 50, "the log never went on in a new segment");
    }
    db.backup_incremental(&site.first()).unwrap();
    insert(&db, "Mia");
    let crashed = site.crash(db, "crashed.grafeo");
    damage_between(&crashed, commit);
    assert!(
        GrafeoDB::with_config(site.config(&crashed)).is_err(),
        "the damage refuses a plain open"
    );
    let db = GrafeoDB::with_config(site.config(&crashed).with_wal_salvage()).unwrap();
    assert_eq!(names(&db), ["\"Alix\""], "the commits before the damage");
    insert(&db, "Vincent");
    let wrong: Vec<String> = site.refused_chain(&db, &site.first()).into_iter().collect();
    db.backup_full(&site.first()).unwrap();
    insert(&db, "Shosanna");
    db.backup_incremental(&site.first()).unwrap();
    assert_eq!(site.rebuilt(&site.first()), Ok(names(&db)));
    db.close().unwrap();
    assert_none(&wrong);
}

/// A salvage with the WAL off, a full backup into a second directory, then a reopen with the
/// WAL: the first chain is refused, and the second one is never wrong (a full backup without the
/// WAL is not continued, so it is refused too).
#[test]
fn no_chain_goes_on_past_a_salvage_with_the_wal_off() {
    let site = Site::new(false);
    let (crashed, around) = damaged(&site, "Gus", false);
    let salvage = site.config(&crashed).without_wal().with_wal_salvage();
    let db = GrafeoDB::with_config(salvage).unwrap();
    assert_eq!(names(&db), before("Gus"));
    let mut wrong = Vec::new();
    if !kept_beside(&crashed, &around) {
        wrong.push("the damaged log is gone".to_string());
    }
    db.backup_full(&site.second()).unwrap();
    db.close().unwrap();
    drop(db);
    let db = site.open(&crashed);
    insert(&db, "Vincent");
    wrong.extend(site.refused_chain(&db, &site.first()));
    wrong.extend(site.wrong_chain(&db, &site.second()));
    db.close().unwrap();
    assert_none(&wrong);
}

/// A second salvage of the same file keeps what both salvages set aside, also after a reopen.
#[test]
fn a_second_salvage_keeps_both_set_aside_logs() {
    let site = Site::new(false);
    let (crashed, first) = damaged(&site, "Gus", false);
    let salvage = site.config(&crashed).with_wal_salvage();
    let db = GrafeoDB::with_config(salvage.with_wal_durability(DurabilityMode::Sync)).unwrap();
    insert(&db, "Vincent");
    let start = log_end(&crashed);
    insert(&db, "Jules");
    let commit = (start, log_end(&crashed));
    insert(&db, "Butch");
    let again = site.dir.path().join("again.grafeo");
    crash_copy(db, &crashed, &again);
    let second = damage_between(&again, commit);
    assert!(
        GrafeoDB::with_config(site.config(&again)).is_err(),
        "the second damage refuses a plain open"
    );
    let mut wrong = Vec::new();
    let mut check = |db: &GrafeoDB, when: &str| {
        assert_eq!(names(db), ["\"Alix\"", "\"Vincent\""], "{when}");
        for (which, bytes) in [("first", &first), ("second", &second)] {
            if !kept_beside(&again, bytes) {
                wrong.push(format!(
                    "{when}: what the {which} salvage set aside is gone"
                ));
            }
        }
        let directories = set_aside_directories(&again);
        if directories < 2 {
            wrong.push(format!("{when}: {directories} set-aside directories"));
        }
    };
    let db = GrafeoDB::with_config(site.config(&again).with_wal_salvage()).unwrap();
    check(&db, "after the second salvage");
    db.close().unwrap();
    drop(db);
    let db = site.open(&again);
    check(&db, "after a reopen");
    db.close().unwrap();
    assert_none(&wrong);
}
