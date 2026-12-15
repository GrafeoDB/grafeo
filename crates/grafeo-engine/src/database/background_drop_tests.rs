//! A database dropped without `close()` stops its background threads and frees its store
//! (#660 D3): the checkpoint thread is owned by the open state, `close()` joins it before it
//! persists, and every drop runs `close()`. So once the drop returns, the thread holds nothing,
//! and a drop that meets the thread at work waits for it, then frees.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use grafeo_common::testing::child_process;
use grafeo_common::testing::pause::{FLAG_VAR, POINT_VAR};
use grafeo_core::graph::rowgroup::RowGroupStore;

use crate::config::Config;
use crate::database::GrafeoDB;

/// A file database whose checkpoint thread wakes every 20 ms once a commit changed something.
fn open(path: &Path) -> GrafeoDB {
    GrafeoDB::with_config(
        Config::persistent(path).with_checkpoint_interval(Duration::from_millis(20)),
    )
    .unwrap()
}

/// A weak handle to the database's store: it upgrades while anything holds the store.
fn store_of(db: &GrafeoDB) -> Weak<RowGroupStore> {
    Arc::downgrade(&db.live().unwrap().lpg_store().unwrap())
}

/// Waits until `done` holds, for at most 30 seconds.
fn wait_for(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while !done() {
        assert!(Instant::now() < deadline, "waited 30 s for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A file database whose checkpoint thread has run, dropped without `close()`: the thread
/// is stopped and the store is freed when the drop returns.
#[test]
fn a_dropped_file_database_stops_its_checkpoint_thread_and_frees_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir.path().join("amsterdam.grafeo"));
    db.execute("INSERT (:Person {name: 'Alix'})").unwrap();
    wait_for("a checkpoint on the thread", || {
        db.checkpoint_thread_counts().attempts > 0
    });
    let store = store_of(&db);
    drop(db);
    assert!(store.upgrade().is_none(), "the store outlived the drop");
}

const PATH_VAR: &str = "GRAFEO_BACKGROUND_DROP_PATH";

/// The pause point on the checkpoint thread as it starts a checkpoint, holding no lock: a
/// drop that did not wait for the thread would return while it is paused there.
const BEFORE_CHECKPOINT: &str = "checkpoint_timer:before_checkpoint";

/// The flag file's `<flag><suffix>` sibling, as the pause point names them.
fn flag_file(flag: &Path, suffix: &str) -> PathBuf {
    let mut name = flag.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// Child-process entry: the checkpoint thread pauses as it starts a checkpoint, and the
/// database is dropped meanwhile; the drop returns only after the thread is let go, and the
/// store is freed by then. A no-op when run directly.
#[test]
fn drop_while_the_thread_checkpoints_child() {
    let (Some(path), Some(flag)) = (std::env::var_os(PATH_VAR), std::env::var_os(FLAG_VAR)) else {
        return;
    };
    let flag = PathBuf::from(flag);
    let db = open(Path::new(&path));
    db.execute("INSERT (:Person {name: 'Gus'})").unwrap();
    let paused = flag_file(&flag, ".paused");
    wait_for("the thread to pause as it starts a checkpoint", || {
        paused.exists()
    });
    let store = store_of(&db);
    let resume = flag_file(&flag, ".resume");
    let letting_go = {
        let resume = resume.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            std::fs::write(resume, b"go").unwrap();
        })
    };
    drop(db);
    assert!(
        resume.exists(),
        "the drop returned while the checkpoint thread was still paused"
    );
    assert!(store.upgrade().is_none(), "the store outlived the drop");
    letting_go.join().unwrap();
}

/// A drop that meets the checkpoint thread at work waits for it, then frees the store.
#[test]
fn a_drop_while_the_thread_checkpoints_waits_for_it_then_frees_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("utrecht.grafeo");
    // Created here, so the child's only checkpoints are its thread's: creating a file
    // checkpoints on the opening thread, which would pause the child before it can act.
    drop(open(&path));
    let output = child_process::output(
        grafeo_common::child_test!("drop_while_the_thread_checkpoints_child")
            .env(PATH_VAR, &path)
            .env(POINT_VAR, BEFORE_CHECKPOINT)
            .env(FLAG_VAR, dir.path().join("flag")),
    )
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A thousand people under `config`, with a bound that a few hundred deletes pass half of.
fn people(config: Config) -> GrafeoDB {
    let db = GrafeoDB::with_config(config.with_reclaim_limit(64 * 1024)).unwrap();
    db.execute(
        "UNWIND range(0, 999) AS i \
         INSERT (:Person {i: i, bio: 'rides along the canals of Amsterdam'})",
    )
    .unwrap();
    db
}

/// Deletes people one by one until `done` holds after a delete.
fn delete_until(db: &GrafeoDB, what: &str, mut done: impl FnMut() -> bool) {
    for _ in 0..1_000 {
        db.execute("MATCH (p:Person) WITH p LIMIT 1 DELETE p")
            .unwrap();
        if done() {
            return;
        }
    }
    panic!("1,000 deletes: not {what}");
}

/// An in-memory database whose commits reclaimed, with more deleted rows waiting, dropped
/// without `close()`: nothing holds the store when the drop returns.
#[test]
fn a_dropped_in_memory_database_frees_the_store() {
    let db = people(Config::in_memory());
    let waiting = || db.memory_usage().store.reclaimable_rows;
    let mut most = 0;
    delete_until(&db, "fewer rows waiting", || {
        let fell = waiting() < most;
        most = most.max(waiting());
        fell
    });
    delete_until(&db, "rows waiting again", || waiting() > 0);
    let store = store_of(&db);
    drop(db);
    assert!(store.upgrade().is_none(), "the store outlived the drop");
}

/// The pause point on the checkpoint thread as it starts a reclamation, holding the store
/// and no lock.
const BEFORE_RECLAIM: &str = "checkpoint_timer:before_reclaim";

/// Child-process entry: the checkpoint thread pauses as it starts a reclamation, and the
/// database is dropped meanwhile; the drop returns only after the thread is let go, and the
/// store is freed by then. A no-op when run directly.
#[test]
fn drop_while_the_thread_reclaims_child() {
    let (Some(path), Some(flag)) = (std::env::var_os(PATH_VAR), std::env::var_os(FLAG_VAR)) else {
        return;
    };
    let flag = PathBuf::from(flag);
    // Automatic checkpoints that never come due here: the thread only reclaims.
    let db = people(Config::persistent(Path::new(&path)).with_checkpoint_wal_size(1 << 30));
    let paused = flag_file(&flag, ".paused");
    delete_until(&db, "past half the bound", || {
        db.memory_usage().store.reclaimable_bytes > 32 * 1024
    });
    wait_for("the thread to pause as it starts a reclamation", || {
        paused.exists()
    });
    let store = store_of(&db);
    let resume = flag_file(&flag, ".resume");
    let letting_go = {
        let resume = resume.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            std::fs::write(resume, b"go").unwrap();
        })
    };
    drop(db);
    assert!(
        resume.exists(),
        "the drop returned while the checkpoint thread was still paused"
    );
    assert!(store.upgrade().is_none(), "the store outlived the drop");
    letting_go.join().unwrap();
}

/// A drop that meets the checkpoint thread as it reclaims waits for it, then frees the store.
#[test]
fn a_drop_while_the_thread_reclaims_waits_for_it_then_frees_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let output = child_process::output(
        grafeo_common::child_test!("drop_while_the_thread_reclaims_child")
            .env(PATH_VAR, dir.path().join("lyon.grafeo"))
            .env(POINT_VAR, BEFORE_RECLAIM)
            .env(FLAG_VAR, dir.path().join("flag")),
    )
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
