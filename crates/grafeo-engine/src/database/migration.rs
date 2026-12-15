//! Migration of databases written by 0.5.x to the 0.6 file format.
//!
//! A read-write open of a 0.5.x database migrates it before the normal open:
//! a 0.5.x file (container v1 or v2), or a 0.5.x WAL directory (a directory
//! `<path>/` holding its WAL in `wal/`), which becomes a single file at the
//! same path. [`migrate`] does, under an exclusive lock on
//! `<path>.migrate.lock`:
//!
//! 1. Lock the old database against 0.5.x writers: a shared lock on a file,
//!    which fails while a 0.5.x process has it open for writing and keeps one
//!    from opening it until it has moved; the `LOCK` file of a directory,
//!    taken exclusively as a 0.5.44 writer takes it (0.5.43 and older took no
//!    lock). Open the old database read-only, with the 0.5.x reader (the
//!    sidecar WAL of a file included, every file of a directory's WAL
//!    replayed), write its complete state as a 0.6 image to
//!    `<path>.migrating`, and open the image read-only to check it (its counts
//!    are logged once it is in place).
//! 2. Move the old file, or the whole directory, to `<path>.pre-0.6`, a
//!    sidecar WAL `<path>.wal` to `<path>.pre-0.6.wal`, a checkpoint image
//!    0.5.44 left pending, `<path>.checkpoint`, to `<path>.pre-0.6.checkpoint`
//!    and the spill directory `<path>.spill` to `<path>.pre-0.6.spill` (a
//!    database closed while spilled holds embeddings only there; the read of
//!    step 1 put them in the image), syncing the directory after each move:
//!    a power loss keeps the first moves, never a later one without an
//!    earlier one. The old database stays locked until it has moved, except a
//!    directory on Windows, whose lock is released right before it moves
//!    (there a directory with an open handle inside cannot be renamed).
//! 3. Rename `<path>.migrating` to `<path>` and sync the directory.
//!
//! The old files are kept byte for byte. To go back to 0.5.x, move the 0.6
//! file `<path>` and its sidecar WAL `<path>.wal` aside (they hold what was
//! written since the migration, and 0.5.x would otherwise replay the 0.6
//! WAL), then rename the kept files back. A migration never
//! replaces a kept copy: while one of the `.pre-0.6` names is taken, it fails
//! before it writes anything.
//!
//! A directory that is not a 0.5.x database (no `wal/` inside) is never
//! migrated: the open fails with an error naming it. Neither is a kept copy (a
//! 0.5.x database whose name ends in `.pre-0.6`): a read-write open of it fails
//! and says to open it read-only, or to move it back to its original name.
//!
//! With `Config::encryption` set, the image is encrypted with the keys the key
//! chain derives for its new database id. The kept files stay unencrypted
//! (0.5.x never encrypted them), and a warning names each of them.
//!
//! A 0.5.x sidecar WAL holds changes the file does not. A build without the
//! `wal` feature cannot replay it, so it refuses to read (and so to migrate)
//! a 0.5.x database whose sidecar WAL holds files, and every 0.5.x WAL
//! directory (its WAL is the only copy of its data).
//!
//! ## What a failure leaves
//!
//! - An error in step 1, or in the first rename of step 2, leaves the old
//!   database exactly as it was, and no `<path>.migrating` (an incomplete image
//!   is removed).
//! - An error later in step 2 or in step 3 leaves the old files partly or fully
//!   moved and a complete image: a state the next read-write open finishes, as
//!   after a crash.
//! - A crash leaves one of these states, which [`finish_interrupted`] (or, for
//!   a missing `<path>`, [`lock_if_missing`]) handles on the next read-write
//!   open. `<path>` (0.5.x) is a 0.5.x file or WAL directory, and
//!   `<path>.pre-0.6` the kept file or directory:
//!
//! | Files present | Next read-write open |
//! | --- | --- |
//! | `<path>` (0.5.x) and `<path>.migrating` | removes the image, which may be incomplete, and migrates again |
//! | `<path>` (0.5.x), `<path>.migrating` and a side file under its kept name (`<path>.pre-0.6.wal`, `<path>.pre-0.6.checkpoint` or `<path>.pre-0.6.spill`), no `<path>.pre-0.6` | moves the side file back to its 0.5.x name and syncs, then as above (left by a power loss where the side file's move reached the disk and the database file's did not) |
//! | `<path>.pre-0.6` and `<path>.migrating`, no `<path>` | moves a 0.5.x sidecar WAL, checkpoint image or spill directory still under the old names to the kept names, syncing after each move, then renames the image to `<path>` |
//! | `<path>.migrating`, no `<path>` and no `<path>.pre-0.6` | fails with an error naming the files: the old database is missing, and nothing is guessed |
//! | `<path>` (0.6) and `<path>.pre-0.6` | nothing to do |
//!
//! A crash also leaves the lock file behind, which the next open removes, and
//! a crash while a directory is locked can leave an empty `LOCK` file in it
//! (as a 0.5.44 open creates one), which a crash right after the directory
//! moved (not on Windows, where its lock is released before) leaves in the
//! kept copy; the migration otherwise removes a `LOCK` file it created.
//!
//! Two states are never the result of a migration, and are not acted on: a
//! `<path>.migrating` next to a 0.6 `<path>` is left alone with a warning, and
//! a kept copy without `<path>` and without an image means the migrated file
//! was lost, so every open fails instead of creating an empty database there.
//!
//! A migration in another process holds the lock while `<path>` is missing
//! between its renames. Every read-write open, whatever its storage format,
//! therefore decides what to do with the files ([`decide_read_write`])
//! without the lock only while `<path>` exists: a 0.5.x database is migrated
//! under the lock (which looks at the files again), and a 0.6 file is never
//! moved. Whenever `<path>` turns out missing, the open takes the lock, looks
//! again, and creates a database only while it holds it (the lock is released
//! once the new file exists).
//!
//! A read-only open (and `open_in_memory`) never migrates and never changes
//! these files: it reads a 0.5.x `<path>` in place, and fails for a state
//! without `<path>` and for a 0.5.x `<path>` whose side file a cut-off
//! migration moved to its kept name ([`check_read_only`]).
//!
//! ## The lock
//!
//! A process takes the lock with a retry every 50 ms for up to five seconds,
//! then fails with "database locked: a migration is running". The holder
//! removes the lock file when it is done and then marks its handle (writes to
//! the removed file), so a process that opened the file before it was removed
//! sees the mark once it gets the lock, and tries again with a new file.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use grafeo_common::grafeo_warn;
use grafeo_common::storage::{ImageSource, SectionType};
use grafeo_common::testing::child_process;
use grafeo_common::testing::crash::maybe_crash;
use grafeo_common::testing::pause::maybe_pause;
use grafeo_common::utils::error::{Error, Result};
use grafeo_core::graph::rowgroup::section::LPG_SECTION_VERSION;
use grafeo_storage::file::detect::{
    OnDisk, detect, migrate_lock_path, migrating_path, pre_06_path, sidecar_wal_path,
};

// The migration itself reads the old database into the LPG store; the lock
// protocol, finishing a cut-off migration and the read-only checks need no
// `lpg` and run in every build.
use grafeo_common::grafeo_info;
use grafeo_common::utils::error::StorageError;
use grafeo_storage::file::GrafeoFileManager;
use grafeo_storage::lock::{DirectoryLock, LOCK_FILE_NAME};

use super::encryption::DatabaseKeys;
use crate::config::Config;

/// How long an open waits for a migration another process is running.
const LOCK_WAIT: Duration = Duration::from_secs(5);

/// How often it tries the lock again meanwhile.
const LOCK_RETRY: Duration = Duration::from_millis(50);

/// What the holder writes to the lock file after removing it.
const RELEASED: &[u8] = b"released";

/// The crash point after the image is renamed to the database's name.
const INSTALLED: &str = "migrate:renamed:database";

/// Finishes or undoes a migration a crash cut off, from the files present (the
/// table in the module docs), under the migration lock.
///
/// Does nothing, and takes no lock, when neither `<path>.migrating` nor a lock
/// file exists.
///
/// # Errors
///
/// Returns an error if another process holds the migration lock for longer
/// than the wait, if only `<path>.migrating` is left (the old database is
/// missing), or if a file cannot be inspected, removed or renamed.
pub(super) fn finish_interrupted(path: &Path) -> Result<()> {
    if !exists(&migrating_path(path))? && !exists(&migrate_lock_path(path))? {
        return Ok(());
    }
    let _lock = MigrateLock::acquire(path)?;
    resolve(path)
}

/// Decides what a read-write open finds at `path`: what is on disk, and, when
/// a database is to be created at the missing `path`, the migration lock to
/// hold until it exists. What is on disk is all that decides how an existing
/// path opens; the configured storage format only matters for a missing one.
///
/// First finishes a migration a crash cut off ([`finish_interrupted`]). The
/// files are then looked at without the lock while `path` exists; whenever it
/// turns out missing (a migration in another process may be between its
/// renames), the lock is taken ([`lock_if_missing`]) and the files are looked
/// at again, until `path` exists or the decision is taken holding the lock.
///
/// # Errors
///
/// The errors of [`finish_interrupted`] and [`lock_if_missing`], or a file
/// that cannot be inspected.
pub(super) fn decide_read_write(path: &Path) -> Result<(OnDisk, Option<MigrateLock>)> {
    finish_interrupted(path)?;
    let mut create_lock = lock_if_missing(path)?;
    maybe_pause("open:after_check");
    loop {
        let on_disk = detect(path)?;
        if on_disk != OnDisk::Missing || create_lock.is_some() {
            return Ok((on_disk, create_lock));
        }
        create_lock = lock_if_missing(path)?;
    }
}

/// Settles a missing database path under the migration lock before a
/// read-write open creates a database there.
///
/// A migration in another process holds the lock while `<path>` is missing
/// between its renames, so under the lock this finishes a cut-off migration
/// (as [`finish_interrupted`] does) and looks again. Returns the lock, to be
/// held while the database is created, when `<path>` is still missing and
/// nothing of a migration is next to it (the directory of `path` is created
/// for the lock file first); `None` when `<path>` exists (now).
///
/// # Errors
///
/// Returns an error if another process holds the migration lock for longer
/// than the wait, if only `<path>.migrating` is left, if a kept copy of a
/// migration is left without its 0.6 file (the database was migrated and its
/// new file is missing: nothing is created there), or if a file or the
/// directory cannot be inspected, created or renamed.
pub(super) fn lock_if_missing(path: &Path) -> Result<Option<MigrateLock>> {
    if exists(path)? {
        return Ok(None);
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|error| {
            Error::Internal(format!("cannot create {}: {error}", parent.display()))
        })?;
    }
    let lock = MigrateLock::acquire(path)?;
    resolve(path)?;
    if exists(path)? {
        return Ok(None);
    }
    refuse_kept_copy_without_database(path)?;
    Ok(Some(lock))
}

/// Migrates the 0.5.x database at `path` (a file or a WAL directory) to a
/// single file in the 0.6 format at the same path: a read-only open, the 0.6
/// image written to `<path>.migrating`, then the renames (see the module
/// docs). Nothing to do if, once the lock is held, `<path>` is no longer a
/// 0.5.x database: another process migrated it meanwhile.
///
/// `config` is the configuration of the open that migrates; the read-only
/// open of the old database uses its memory limit and spill path, and the
/// image is encrypted with its key chain, if any.
///
/// # Errors
///
/// Returns an error if another process holds the migration lock for longer
/// than the wait, a kept copy (`<path>.pre-0.6` and its side files) already
/// exists, the old database cannot be read (for example while a 0.5.x process
/// holds it, or in a build without the `wal` feature when its WAL holds
/// files), or the image cannot be written or a rename fails.
pub(super) fn migrate(path: &Path, config: &Config) -> Result<()> {
    refuse_kept_copy(path)?;
    let _lock = MigrateLock::acquire(path)?;
    // While this open waited for the lock, another process may have migrated
    // the database, or crashed while it did.
    resolve(path)?;
    let on_disk = detect(path)?;
    if !is_legacy(on_disk) {
        return Ok(());
    }
    if on_disk == OnDisk::WalDirectory {
        refuse_current_directory(path)?;
    }

    let moves = kept_names(path);
    for (_, kept, _) in &moves {
        if exists(kept)? {
            return Err(Error::Internal(format!(
                "cannot migrate {} to the 0.6 format: {} already exists, and a migration \
                 never replaces a kept copy; move it away and open the database again",
                path.display(),
                kept.display()
            )));
        }
    }

    let failed = |error: Error| with_migration_context(path, error);
    // A 0.5.x process that opened the database for writing after the
    // read-only open would write to the kept copy: a lock keeps it out, and
    // makes the migration fail while one holds the database.
    let old_lock = if on_disk == OnDisk::WalDirectory {
        OldDatabaseLock::Directory(LegacyDirectoryLock::acquire(path).map_err(failed)?)
    } else {
        OldDatabaseLock::File {
            _shared: lock_shared(path)?,
        }
    };
    let migrating = migrating_path(path);
    // The old database is read without a key (a 0.5.x file is never
    // encrypted); the image is encrypted when the open has one, and then no
    // spill file may hold the old data in plaintext meanwhile.
    let keys = DatabaseKeys::from_config(config);
    let mut old_config = Config::read_only(path);
    if let Some(limit) = config.memory_limit() {
        old_config = old_config.with_memory_limit(limit);
    }
    if let Some(spill_path) = config.spill_path() {
        old_config = old_config.with_spill_path(spill_path);
    }
    let old =
        super::Open::with_config_and_spill(old_config, !keys.is_encrypted()).map_err(failed)?;
    old.write_image_with(&migrating, &keys).map_err(failed)?;
    // Tests change the written image here, before it is checked.
    maybe_pause("migrate:image_written");
    let expected = match Contents::of(&old) {
        Ok(contents) => contents,
        Err(error) => {
            remove_after_failure(&migrating);
            return Err(failed(error));
        }
    };
    let (nodes, edges) = (
        old.node_count().map_err(failed)?,
        old.edge_count().map_err(failed)?,
    );
    grafeo_info!(
        "migrating {} to the 0.6 format: {} nodes, {} edges, {} named graphs, {} indexes \
         (as SHOW INDEXES lists them), {} constraints",
        path.display(),
        nodes,
        edges,
        old.list_graphs().len(),
        old.catalog.index_count(),
        old.catalog.constraints().len()
    );
    drop(old);
    // What the written image records, read back from it before the old files
    // move (which also checks its directory and key): an image that does not
    // open is never installed.
    let (written_nodes, written_edges) = match image_counts(&migrating, &keys) {
        Ok(counts) => counts,
        Err(error) => {
            remove_after_failure(&migrating);
            return Err(failed(error));
        }
    };
    // The image opened as a database, as the next open reads it, holds what
    // the old database held: a section writer that lost rows, a graph or a
    // definition is never installed (the old database is still in place).
    if let Err(error) = check_image(&migrating, config, &expected) {
        remove_after_failure(&migrating);
        return Err(failed(error));
    }
    maybe_crash("migrate:after_image");

    // The old database stays locked until it has moved. A directory's lock
    // is its `LOCK` file, inside it, and on Windows a directory with an open
    // handle inside cannot be renamed (the WAL files the load read are closed
    // by now): there it is released right before the move. A 0.5.x process
    // that opens the directory in that window would write to the kept copy;
    // stopping 0.5.x processes before the first 0.6 open is the user's part,
    // as the upgrade notes say.
    let old_lock = old_lock.before_move();
    maybe_pause("migrate:before_move");

    // Up to the first rename the old database is untouched: on failure the
    // image goes, so the database is as it was.
    let [(file, kept_file, file_point), side_files @ ..] = &moves;
    if let Err(error) = rename(file, kept_file, file_point) {
        remove_after_failure(&migrating);
        if on_disk == OnDisk::WalDirectory {
            return Err(directory_cannot_move(error));
        }
        return Err(error);
    }
    // Released now that the old database is out of the way (a `LOCK` file
    // the migration created goes from the kept copy).
    drop(old_lock.map(|lock| lock.moved_to(kept_file)));
    // The move of the old file is durable before a side file moves: a power
    // loss that kept a side file's move without it would leave a 0.5.x
    // `<path>` without its sidecar WAL.
    sync_parent_dir(path)?;
    // The side files go before the image comes: a 0.6 database next to the
    // 0.5.x sidecar WAL would replay it.
    move_side_files(path, side_files)?;
    maybe_crash("migrate:after_old");
    maybe_pause("migrate:after_old");

    rename(&migrating, path, INSTALLED)?;
    sync_parent_dir(path)?;
    maybe_crash("migrate:after_new");
    grafeo_info!(
        "migrated {} to the 0.6 format: its database header records {} nodes and {} edges; \
         the 0.5.x database is kept as {}",
        path.display(),
        written_nodes,
        written_edges,
        kept_file.display()
    );
    if keys.is_encrypted() {
        // Each holds 0.5.x data in plaintext.
        let kept_files: Vec<String> = kept_files_present(path)
            .iter()
            .map(|kept| kept.display().to_string())
            .collect();
        grafeo_warn!(
            "{} is encrypted now, but the 0.5.x files the migration kept are not: {}; \
             remove them once you no longer need to go back to 0.5.x",
            path.display(),
            kept_files.join(", ")
        );
    }
    Ok(())
}

/// The kept copies of the 0.5.x files of `path` that exist, one that cannot
/// be inspected included: what the warning after an encrypting migration
/// names.
fn kept_files_present(path: &Path) -> Vec<PathBuf> {
    kept_names(path)
        .into_iter()
        .filter(|(_, kept, _)| kept.try_exists().unwrap_or(true))
        .map(|(_, kept, _)| kept)
        .collect()
}

/// The suffix of a kept copy: `<path>.pre-0.6`.
const KEPT_SUFFIX: &str = ".pre-0.6";

/// Refuses to migrate a 0.5.x database whose name ends in `.pre-0.6`: it is
/// the copy a migration kept of the database at the name without that
/// suffix. Migrating it would move the old data to `<path>.pre-0.6.pre-0.6`,
/// where nobody looks for it, and the way back to 0.5.x (renaming the kept
/// copy back) would no longer work.
///
/// # Errors
///
/// Returns an error saying so, naming the original name, for such a path.
fn refuse_kept_copy(path: &Path) -> Result<()> {
    // The bytes of the name, not a UTF-8 reading of it: a name that is not
    // valid UTF-8 is a kept copy all the same.
    let name = path.as_os_str().as_encoded_bytes();
    if name.len() <= KEPT_SUFFIX.len() || !name.ends_with(KEPT_SUFFIX.as_bytes()) {
        return Ok(());
    }
    // A lossy reading still ends with the suffix, which is ASCII.
    let lossy = path.to_string_lossy();
    let original = lossy.strip_suffix(KEPT_SUFFIX).unwrap_or(&lossy);
    Err(Error::InvalidValue(format!(
        "{} is the kept copy a migration to the 0.6 format made of the 0.5.x database {original}, \
         and is not migrated itself: open it read-only to read it, or move it back to {original} \
         first to migrate it (see Going Back to 0.5.x)",
        path.display()
    )))
}

/// What a migration checks the image holds, as the old database held it:
/// the nodes and edges of the default graph and of each named graph, the
/// named graphs, the indexes and the constraints.
#[derive(Debug, PartialEq, Eq)]
struct Contents {
    nodes: usize,
    edges: usize,
    /// Each named graph's name, nodes and edges, in name order.
    graphs: Vec<(String, usize, usize)>,
    indexes: usize,
    constraints: usize,
}

impl Contents {
    fn of(db: &super::Open) -> Result<Self> {
        use grafeo_common::types::ReadView;
        use grafeo_core::graph::GraphStore;

        let root = db.lpg_store()?;
        let view = ReadView::latest();
        let mut names = db.list_graphs();
        names.sort();
        let mut graphs = Vec::with_capacity(names.len());
        for name in names {
            if let Some(graph) = root.graph(&name) {
                let (nodes, edges) = (graph.node_count(view)?, graph.edge_count(view)?);
                graphs.push((name, nodes, edges));
            }
        }
        Ok(Self {
            nodes: db.node_count()?,
            edges: db.edge_count()?,
            graphs,
            indexes: db.catalog.index_count(),
            constraints: db.catalog.constraints().len(),
        })
    }
}

/// Opens the image at `image` read-only, with the keys and memory settings
/// of `config`, and checks it holds `expected`.
///
/// # Errors
///
/// The image's open error, or a corruption error naming what differs.
fn check_image(image: &Path, config: &Config, expected: &Contents) -> Result<()> {
    let mut image_config = Config::read_only(image);
    #[cfg(feature = "encryption")]
    if let Some(encryption) = config.encryption() {
        image_config = image_config.with_encryption(encryption.clone());
    }
    if let Some(limit) = config.memory_limit() {
        image_config = image_config.with_memory_limit(limit);
    }
    let found = Contents::of(&super::Open::with_config(image_config)?)?;
    if found == *expected {
        return Ok(());
    }
    Err(Error::corruption(format!(
        "the 0.6 image holds {found:?}, where the 0.5.x database holds {expected:?}; the \
         database stays as it was"
    )))
}

/// The node and edge counts the active database header of the image at
/// `image` records, opened read-only with the keys it was written with.
fn image_counts(image: &Path, keys: &DatabaseKeys) -> Result<(u64, u64)> {
    let manager =
        GrafeoFileManager::open_read_only_with_cipher_for(image, |id| keys.container_cipher(id))?;
    let header = manager.active_header();
    Ok((header.node_count, header.edge_count))
}

/// Refuses a read-only open of a database whose migration was cut off after
/// the old file or directory or one of its side files was moved away (only a
/// read-write open finishes it), or whose migrated file is missing next to its
/// kept copy.
///
/// # Errors
///
/// Returns an error if `<path>` is missing and `<path>.migrating` or a kept
/// copy exists, if a 0.5.x `<path>` exists next to `<path>.migrating` while
/// one of its side files is under its kept name (the 0.5.x database would be
/// read without it, see [`move_side_files_back`]), or a file cannot be
/// inspected.
pub(super) fn check_read_only(path: &Path) -> Result<()> {
    if exists(path)? {
        // Only a 0.5.x `<path>` can be part of a cut-off migration (as in
        // `resolve`): next to a 0.6 file, the leftovers are left alone.
        if !exists(&migrating_path(path))? || !is_legacy(detect(path)?) {
            return Ok(());
        }
        let [(_, kept_file, _), side_files @ ..] = &kept_names(path);
        if exists(kept_file)? {
            return Ok(());
        }
        for (_, kept, _) in side_files {
            if exists(kept)? {
                return Err(Error::Internal(format!(
                    "{} cannot be read: its migration to the 0.6 format was interrupted after \
                     {} was moved away from it; a read-write open finishes the migration",
                    path.display(),
                    kept.display()
                )));
            }
        }
        return Ok(());
    }
    if !exists(&migrating_path(path))? {
        return refuse_kept_copy_without_database(path);
    }
    let kept = pre_06_path(path);
    if exists(&kept)? {
        return Err(Error::Internal(format!(
            "{} is missing: its migration to the 0.6 format was interrupted after the \
             0.5.x database was moved to {}; a read-write open finishes the migration",
            path.display(),
            kept.display()
        )));
    }
    Err(missing_old_database(path))
}

/// Refuses to read the 0.5.x database at `path` when its sidecar WAL holds
/// files and the build cannot replay them (`can_replay` is false without the
/// `wal` feature): reading the file alone would lose the WAL's changes.
///
/// # Errors
///
/// Returns an error naming the sidecar WAL in that case, or if it cannot be
/// inspected.
pub(super) fn refuse_unreplayable_wal(path: &Path, can_replay: bool) -> Result<()> {
    let wal = sidecar_wal_path(path);
    if can_replay || !super::Open::holds_files(&wal)? {
        return Ok(());
    }
    Err(Error::Internal(format!(
        "{} has a 0.5.x sidecar WAL ({}) with changes only a build with the `wal` \
         feature can replay: open or migrate it with such a build",
        path.display(),
        wal.display()
    )))
}

/// Acts on the files a cut-off migration left (the table in the module docs).
/// The caller holds the migration lock.
fn resolve(path: &Path) -> Result<()> {
    let migrating = migrating_path(path);
    if !exists(&migrating)? {
        return Ok(());
    }
    match detect(path)? {
        // The image may be incomplete: the migration runs again, with the
        // side files back under their 0.5.x names.
        OnDisk::LegacyFile | OnDisk::WalDirectory => {
            move_side_files_back(path)?;
            remove_file(&migrating)
        }
        // The old database was moved after the image was complete. Its side
        // files go before the image comes, as in `migrate`. The move of the
        // old file may not be durable yet (an error, not a crash, may have
        // stopped the migration in this process): it is made so first.
        OnDisk::Missing if exists(&pre_06_path(path))? => {
            sync_parent_dir(path)?;
            let [_, side_files @ ..] = &kept_names(path);
            move_side_files(path, side_files)?;
            rename(&migrating, path, INSTALLED)?;
            sync_parent_dir(path)
        }
        OnDisk::Missing => Err(missing_old_database(path)),
        // `<path>` is the database; the image is no part of a migration state.
        _ => {
            grafeo_warn!(
                "{} is not part of a migration (the database {} is not a 0.5.x database) and \
                 is left alone; remove it if it is not needed",
                migrating.display(),
                path.display()
            );
            Ok(())
        }
    }
}

/// Moves each 0.5.x side file of `side_files` (the sidecar WAL, a pending
/// checkpoint image and the spill directory, with their kept names and crash
/// points, from [`kept_names`]) that exists to its kept name, syncing the
/// directory of `path` after each move, so a power loss keeps the first moves
/// and never a later one without an earlier one. The caller has moved the
/// database file and synced the directory.
///
/// # Errors
///
/// Returns an error if a side file and its kept name both exist, or a file
/// cannot be inspected, renamed or synced.
fn move_side_files(path: &Path, side_files: &[(PathBuf, PathBuf, &'static str)]) -> Result<()> {
    for (from, to, point) in side_files {
        if !exists(from)? {
            continue;
        }
        if exists(to)? {
            return Err(Error::Internal(format!(
                "cannot finish the migration of {}: both {} and {} exist",
                path.display(),
                from.display(),
                to.display()
            )));
        }
        rename(from, to, point).map_err(|error| side_file_cannot_move(error, from))?;
        sync_parent_dir(path)?;
    }
    Ok(())
}

/// Adds to the message of a failed move of a side file why it may fail and
/// what to do: on Windows a directory (the sidecar WAL, the spill directory)
/// cannot be renamed while a process has a file in it open, as a 0.5.x
/// process that still has the database open keeps its spill files. The
/// database file has moved by then, so the next read-write open finishes the
/// migration.
fn side_file_cannot_move(error: Error, side_file: &Path) -> Error {
    match error {
        Error::Internal(message) => Error::Internal(format!(
            "{message}; another process may have {} or a file in it open (a 0.5.x process that \
             still has the database open keeps its spill files open): stop it, and the next \
             read-write open finishes the migration",
            side_file.display()
        )),
        other => other,
    }
}

/// Moves the 0.5.x side files (sidecar WAL, pending checkpoint image, spill
/// directory) found under their kept names back to their 0.5.x names while the
/// database file is still `<path>`: a power loss kept their move and lost the
/// earlier move of the database file. The 0.5.x database is then whole again
/// for the migration to run again. Nothing moves while `<path>.pre-0.6` exists
/// (a kept copy that is no part of this state, which `migrate` refuses to
/// replace).
///
/// # Errors
///
/// Returns an error if a side file exists under both names, or a file cannot
/// be inspected, renamed or synced.
fn move_side_files_back(path: &Path) -> Result<()> {
    let [(_, kept_file, _), side_files @ ..] = &kept_names(path);
    if exists(kept_file)? {
        return Ok(());
    }
    let mut moved = false;
    for (original, kept, _) in side_files {
        if !exists(kept)? {
            continue;
        }
        if exists(original)? {
            return Err(Error::Internal(format!(
                "cannot finish the migration of {}: both {} and {} exist",
                path.display(),
                original.display(),
                kept.display()
            )));
        }
        fs::rename(kept, original).map_err(|error| {
            Error::Internal(format!(
                "cannot move {} back to {}: {error}",
                kept.display(),
                original.display()
            ))
        })?;
        grafeo_warn!(
            "{} was moved to {} by a migration whose move of {} was lost; it is moved back \
             and the migration runs again",
            original.display(),
            kept.display(),
            path.display()
        );
        moved = true;
    }
    if moved {
        sync_parent_dir(path)?;
    }
    Ok(())
}

/// Adds that `error` happened while migrating `path` to its message, keeping its
/// variant: an I/O error keeps its kind, a message-carrying error gets the
/// context in front of its message, and an error without a message is
/// returned as it is.
fn with_migration_context(path: &Path, error: Error) -> Error {
    let context = |message: &dyn std::fmt::Display| {
        format!(
            "error while migrating {} to the 0.6 format: {message}",
            path.display()
        )
    };
    match error {
        Error::Io(source) => Error::Io(std::io::Error::new(source.kind(), context(&source))),
        Error::Internal(message) => Error::Internal(context(&message)),
        Error::Serialization(message) => Error::Serialization(context(&message)),
        Error::InvalidValue(message) => Error::InvalidValue(context(&message)),
        // The damaged file is the one being migrated, which it names.
        Error::Corruption(mut corruption) => {
            corruption.what = format!("while migrating it to the 0.6 format: {}", corruption.what);
            Error::Corruption(corruption).in_file(path)
        }
        Error::Storage(storage) => Error::from(match *storage {
            StorageError::InvalidWalEntry(message) => {
                StorageError::InvalidWalEntry(context(&message))
            }
            StorageError::RecoveryFailed(message) => {
                StorageError::RecoveryFailed(context(&message))
            }
            StorageError::CheckpointFailed(message) => {
                StorageError::CheckpointFailed(context(&message))
            }
            other => other,
        }),
        other => other,
    }
}

/// Whether nothing of a database is at `path`: no database, no image or lock
/// file of a migration, and no kept copy. Only then is a database created
/// there; an open that may not create one can refuse at once, without the
/// migration lock (which creates the directory the lock file goes in).
///
/// # Errors
///
/// Returns an error if one of these paths cannot be inspected.
pub(super) fn nothing_at(path: &Path) -> Result<bool> {
    for side in [
        path.to_path_buf(),
        migrating_path(path),
        migrate_lock_path(path),
    ] {
        if exists(&side)? {
            return Ok(false);
        }
    }
    for (_, kept, _) in kept_names(path) {
        if exists(&kept)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Refuses to migrate the 0.5.x directory at `path` when it is, or holds, the
/// current directory of this process (an open of `.` from inside it): on
/// Windows it cannot be renamed at all, and elsewhere the process would go on
/// inside the kept copy.
///
/// # Errors
///
/// Returns an error saying so in that case.
fn refuse_current_directory(path: &Path) -> Result<()> {
    // Canonical forms, so neither `..` nor a symlink or junction hides that
    // the current directory is inside the database directory.
    let (Ok(current), Ok(database)) = (
        std::env::current_dir().and_then(std::fs::canonicalize),
        std::fs::canonicalize(path),
    ) else {
        // Without a current directory, or without the directory, there is
        // nothing it could hold.
        return Ok(());
    };
    if !current.starts_with(&database) {
        return Ok(());
    }
    Err(Error::InvalidValue(format!(
        "cannot migrate {} to the 0.6 format: it is the current directory of this process (or \
         holds it), which cannot be moved; open it read-only, or read-write by its name from \
         outside it",
        path.display()
    )))
}

/// Adds to the message of a failed rename of a 0.5.x directory why it may
/// fail, and what to do: on Windows a directory cannot be renamed while any
/// process has a file in it open, and nowhere can a mount point be renamed.
/// The message is extended, not the formatted error wrapped, so the error
/// keeps one code.
fn directory_cannot_move(error: Error) -> Error {
    const HINT: &str = "; another process may have a file in it open, or the directory cannot \
                        be renamed (for example a mount point): close it, or move the database \
                        into a directory of its own, and open it again";
    match error {
        Error::Internal(message) => Error::Internal(format!("{message}{HINT}")),
        other => other,
    }
}

/// Refuses a missing `<path>` next to a kept copy of a migration: the
/// database was migrated and its 0.6 file is missing, so an empty database
/// there would hide it.
fn refuse_kept_copy_without_database(path: &Path) -> Result<()> {
    for (_, kept, _) in kept_names(path) {
        if exists(&kept)? {
            return Err(Error::Internal(format!(
                "cannot open {}: the database was migrated to the 0.6 format and its \
                 0.5.x files are kept (found {}), but its 0.6 file {} is missing; \
                 nothing was created",
                path.display(),
                kept.display(),
                path.display()
            )));
        }
    }
    Ok(())
}

/// The error for an image without the old database it was migrated from.
fn missing_old_database(path: &Path) -> Error {
    Error::Internal(format!(
        "cannot open {}: {} holds an image of an interrupted migration to the 0.6 \
         format, but the 0.5.x database (neither {} nor {}) is missing, so the \
         migration cannot be finished; nothing was changed",
        path.display(),
        migrating_path(path).display(),
        path.display(),
        pre_06_path(path).display()
    ))
}

/// The 0.5.x files of a database, the names they are kept under, and the
/// crash point after each rename: the file, its sidecar WAL, a pending
/// checkpoint image and the spill directory (#594: a database closed while
/// spilled holds the spilled embeddings only there, which 0.5.x reads back
/// at its next open; 0.5.x derived `<path>.spill` for a file and a WAL
/// directory alike).
fn kept_names(path: &Path) -> [(PathBuf, PathBuf, &'static str); 4] {
    let kept = pre_06_path(path);
    [
        (path.to_path_buf(), kept.clone(), "migrate:renamed:.pre-0.6"),
        (
            sidecar_wal_path(path),
            sidecar_wal_path(&kept),
            "migrate:renamed:.pre-0.6.wal",
        ),
        (
            with_suffix(path, ".checkpoint"),
            with_suffix(&kept, ".checkpoint"),
            "migrate:renamed:.pre-0.6.checkpoint",
        ),
        (
            with_suffix(path, ".spill"),
            with_suffix(&kept, ".spill"),
            "migrate:renamed:.pre-0.6.spill",
        ),
    ]
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

fn exists(path: &Path) -> Result<bool> {
    path.try_exists()
        .map_err(|error| Error::Internal(format!("cannot inspect {}: {error}", path.display())))
}

/// Renames `from` to `to`, then passes the crash point `point`, so a test can
/// crash after each rename and pin their order.
fn rename(from: &Path, to: &Path, point: &'static str) -> Result<()> {
    fs::rename(from, to).map_err(|error| {
        Error::Internal(format!(
            "cannot rename {} to {}: {error}",
            from.display(),
            to.display()
        ))
    })?;
    maybe_crash(point);
    Ok(())
}

fn remove_file(path: &Path) -> Result<()> {
    fs::remove_file(path)
        .map_err(|error| Error::Internal(format!("cannot remove {}: {error}", path.display())))
}

/// Whether `on_disk` is a database written by 0.5.x: a file, or a WAL
/// directory.
fn is_legacy(on_disk: OnDisk) -> bool {
    matches!(on_disk, OnDisk::LegacyFile | OnDisk::WalDirectory)
}

/// What keeps 0.5.x writers away from the old database while a migration
/// reads it.
enum OldDatabaseLock {
    /// A shared lock on a 0.5.x file, released when dropped.
    File { _shared: SharedLock },
    /// The `LOCK` of a 0.5.x WAL directory.
    Directory(LegacyDirectoryLock),
}

impl OldDatabaseLock {
    /// The lock to hold while the old database moves: all of it, except the
    /// lock of a directory on Windows, which is inside it and would keep it
    /// from being renamed there, so it is released now.
    fn before_move(self) -> Option<Self> {
        match self {
            Self::Directory(lock) if cfg!(windows) => {
                drop(lock);
                None
            }
            held => Some(held),
        }
    }

    /// The lock once the old database has moved to `kept`: a `LOCK` file the
    /// migration created in a directory is now in the kept copy, and is
    /// removed from there when the lock is released.
    fn moved_to(self, kept: &Path) -> Self {
        match self {
            Self::Directory(mut lock) => {
                if let Some(created) = &mut lock.created {
                    *created = kept.join(LOCK_FILE_NAME);
                }
                Self::Directory(lock)
            }
            file => file,
        }
    }
}

/// The `LOCK` file of a 0.5.x WAL directory, locked exclusively as a 0.5.44
/// writer locks it (0.5.43 and older took no lock), so a 0.5.44 process that
/// has the directory open makes the migration fail with its "locked" error,
/// and one that starts meanwhile fails to open it. Released when dropped,
/// which also removes a `LOCK` file the lock created, so the kept directory
/// holds the 0.5.x files as they were.
struct LegacyDirectoryLock {
    /// The held lock, taken out when dropped so its handle closes first.
    lock: Option<DirectoryLock>,
    /// The `LOCK` file, when this lock created it.
    created: Option<PathBuf>,
}

impl LegacyDirectoryLock {
    /// Locks the 0.5.x WAL directory at `directory`.
    ///
    /// # Errors
    ///
    /// Returns an error if another process holds the directory's `LOCK` (a
    /// 0.5.44 writer), or it cannot be inspected, created or locked.
    fn acquire(directory: &Path) -> Result<Self> {
        let lock_file = directory.join(LOCK_FILE_NAME);
        let existed = exists(&lock_file)?;
        let lock = DirectoryLock::acquire(directory)?;
        Ok(Self {
            lock: Some(lock),
            created: (!existed).then_some(lock_file),
        })
    }
}

impl Drop for LegacyDirectoryLock {
    fn drop(&mut self) {
        drop(self.lock.take());
        // A panic stands in for a crash (crash injection does this), which
        // leaves the `LOCK` file, as a 0.5.44 open leaves one.
        if std::thread::panicking() {
            return;
        }
        if let Some(lock_file) = &self.created
            && let Err(error) = fs::remove_file(lock_file)
        {
            grafeo_warn!(
                "cannot remove the lock file {} the migration created: {error}",
                lock_file.display()
            );
        }
    }
}

/// A shared lock on the 0.5.x database file, released when dropped. A 0.5.x
/// writer's exclusive lock and this one exclude each other.
struct SharedLock(File);

impl Drop for SharedLock {
    fn drop(&mut self) {
        // Best effort: closing the file, right after, releases the lock too.
        let _ = self.0.unlock();
    }
}

/// Opens the 0.5.x file at `path` under a shared lock.
fn lock_shared(path: &Path) -> Result<SharedLock> {
    let file = File::open(path)
        .map_err(|error| Error::Internal(format!("cannot open {}: {error}", path.display())))?;
    child_process::take_lock(
        || file.try_lock_shared(),
        |error| matches!(error, std::fs::TryLockError::WouldBlock),
    )
    .map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => Error::from(StorageError::Locked(format!(
            "cannot migrate {}: the database file is held by another process, close it there first",
            path.display()
        ))),
        std::fs::TryLockError::Error(error) => {
            Error::Internal(format!("cannot lock {}: {error}", path.display()))
        }
    })?;
    Ok(SharedLock(file))
}

/// The suffix of the copy kept of a 0.6.0-beta.1 file whose RDF sections
/// the open rewrites: `<path>.pre-0.6.0`.
#[cfg(feature = "triple-store")]
pub(super) const KEPT_BETA_SUFFIX: &str = ".pre-0.6.0";

/// The suffix of the copy kept of a file whose graph section an older
/// release wrote, which the first checkpoint writes in the current version:
/// `<path>.pre-0.6.4`.
const KEPT_GRAPH_SUFFIX: &str = ".pre-0.6.4";

/// Keeps a copy of the database in `file` before the first checkpoint that
/// writes its graph section in the current version, which the releases before
/// 0.6.4 cannot read: see [`keep_copy`]. Does nothing once the active image
/// is a current one, nor for a database this release created.
///
/// # Errors
///
/// As [`keep_copy`], and an error when the active image cannot be read.
pub(super) fn keep_copy_before_upgrade(file: &GrafeoFileManager) -> Result<()> {
    let (version, kept_at_open) = file.read_image(|image| {
        #[cfg(feature = "triple-store")]
        let kept_at_open = super::sections::holds_beta_rdf_sections(image);
        #[cfg(not(feature = "triple-store"))]
        let kept_at_open = false;
        Ok((graph_section_version(image), kept_at_open))
    })?;
    if version == Some(LPG_SECTION_VERSION) || kept_at_open {
        return Ok(());
    }
    // Never checkpointed: an older release's only when it left commits.
    if version.is_none() && older_log(file)?.is_empty() {
        return Ok(());
    }
    keep_copy_of_this_state(file, KEPT_GRAPH_SUFFIX)
}

/// Keeps the database in `file` as an older release left it, as
/// [`keep_copy`] does, unless a copy of exactly this state is kept already:
/// the same database, image and older WAL (its files and their lengths), as a
/// retry after a failed first checkpoint finds it. A copy is never replaced:
/// one of another state (another database put at the path, or this one after
/// the older release went on) stays, and this copy goes to the first free
/// `<path><suffix>.1`, `.2`, and so on. A suffix is free without its file; a
/// kept WAL there without its file is a copy a crash cut off, made again.
///
/// # Errors
///
/// As [`keep_copy`].
fn keep_copy_of_this_state(file: &GrafeoFileManager, suffix: &str) -> Result<()> {
    let path = file.path();
    let log = older_log(file)?;
    let mut others = Vec::new();
    let kept = loop {
        let kept = match others.len() {
            0 => with_suffix(path, suffix),
            n => with_suffix(path, &format!("{suffix}.{n}")),
        };
        if !exists(&kept)? {
            break kept;
        }
        if holds_this_state(file, &kept, &log) {
            return Ok(());
        }
        others.push(kept);
    };
    write_copy(file, &kept, &log)?;
    let others: Vec<String> = others
        .iter()
        .map(|other| other.display().to_string())
        .collect();
    grafeo_info!(
        "{} was written by an older release: from its next checkpoint on it is in the current \
         format, and the old database is kept as {}{}",
        path.display(),
        kept.display(),
        if others.is_empty() {
            String::new()
        } else {
            format!(" (the copies of other states stay: {})", others.join(", "))
        }
    );
    Ok(())
}

/// Whether `kept` holds the state of `file` that [`keep_copy`] copies: the
/// same database and image, and a kept WAL of the files of `log` with their
/// lengths. A copy that cannot be read holds another state.
fn holds_this_state(file: &GrafeoFileManager, kept: &Path, log: &[PathBuf]) -> bool {
    let same_image = GrafeoFileManager::read_identity(kept)
        .is_ok_and(|(id, header)| id == file.database_id() && header == file.active_header());
    same_image && holds_files(&sidecar_wal_path(kept), log).unwrap_or(false)
}

/// Whether the directory `dir` holds files of the names and lengths of
/// `files` and nothing else, or does not exist when `files` is empty.
fn holds_files(dir: &Path, files: &[PathBuf]) -> std::io::Result<bool> {
    if files.is_empty() {
        return Ok(!dir.try_exists()?);
    }
    let mut want = files
        .iter()
        .map(|file| {
            Ok((
                file.file_name().map(ToOwned::to_owned),
                fs::metadata(file)?.len(),
            ))
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut found = fs::read_dir(dir)?
        .map(|entry| {
            let entry = entry?;
            Ok((Some(entry.file_name()), entry.metadata()?.len()))
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    want.sort();
    found.sort();
    Ok(want == found)
}

/// The version of the graph section of `image`, `None` without one.
pub(super) fn graph_section_version(image: &dyn ImageSource) -> Option<u8> {
    image
        .section_source(SectionType::LpgStore)
        .map(|section| section.section_version())
}

/// The files of the sidecar WAL of `file` that hold what an older release
/// wrote after the active image: its segments up to the first one of this
/// release, or a WAL of the first format whole (no release since writes one;
/// the releases that did, 0.5.x and 0.6.0-beta.1, put only files there, the
/// log files and `checkpoint.meta`).
///
/// A segment of this release ends the list: segments an older release wrote
/// after it (this release left without a checkpoint, then the older one did
/// too) stay in the live database only, since a copy without the segment
/// before them would have a gap in its log.
///
/// # Errors
///
/// An error when the WAL cannot be listed or a segment cannot be read.
fn older_log(file: &GrafeoFileManager) -> Result<Vec<PathBuf>> {
    #[cfg(feature = "wal")]
    {
        let dir = file.sidecar_wal_path();
        if exists(&dir)? && super::Open::holds_first_format_wal(&dir)? {
            return fs::read_dir(&dir)?.map(|entry| Ok(entry?.path())).collect();
        }
        let image_end = file.active_header().checkpoint_lsn;
        Ok(grafeo_storage::wal::older_release_segments(
            &dir, image_end,
        )?)
    }
    // A build without the `wal` feature opens no database whose WAL holds
    // commits.
    #[cfg(not(feature = "wal"))]
    {
        let _ = file;
        Ok(Vec::new())
    }
}

/// Keeps the database in `file` as an older release left it: the file as
/// `<path><suffix>`, and what that release wrote to the sidecar WAL since its
/// image ([`older_log`]) as `<path><suffix>.wal`, or no WAL without any. For
/// a caller about to write the file in a format that release cannot read.
///
/// Each is copied to `<copy>.partial`, synced and renamed, the WAL first: the
/// kept file says that the copy is whole. One that exists is never replaced,
/// and a kept WAL without its file is a copy a crash cut off, made again.
///
/// The file is read through `file` (Windows refuses a read through another
/// handle while its lock is held). It does not change meanwhile: the caller
/// holds the checkpoint guard, or the database is still opening. Commits may
/// go on, into WAL segments this does not copy.
///
/// # Errors
///
/// `InsufficientSpace` (in `grafeo_storage::file`) without room for the copy
/// and the checkpoint after it, before anything is written; an error if a
/// file cannot be copied, synced, renamed or removed.
#[cfg(feature = "triple-store")]
pub(super) fn keep_copy(file: &GrafeoFileManager, suffix: &str) -> Result<()> {
    let path = file.path();
    let kept = with_suffix(path, suffix);
    if exists(&kept)? {
        return Ok(());
    }
    write_copy(file, &kept, &older_log(file)?)?;
    grafeo_info!(
        "{} was written by an older release: from its next checkpoint on it is in the current \
         format, and the old database is kept as {}",
        path.display(),
        kept.display()
    );
    Ok(())
}

/// Writes the copy [`keep_copy`] keeps to `kept`: the file and the files of
/// `log`, the older release's WAL, as `kept`'s WAL.
///
/// # Errors
///
/// As [`keep_copy`].
fn write_copy(file: &GrafeoFileManager, kept: &Path, log: &[PathBuf]) -> Result<()> {
    let path = file.path();
    let mut length = file.file_size()?;
    for segment in log {
        length = length.saturating_add(fs::metadata(segment)?.len());
    }
    file.check_checkpoint_space_with(length)?;
    let kept_wal = sidecar_wal_path(kept);
    if exists(&kept_wal)? {
        fs::remove_dir_all(&kept_wal).map_err(|error| {
            Error::Internal(format!("cannot remove {}: {error}", kept_wal.display()))
        })?;
    }
    if !log.is_empty() {
        copy_in_place(&sidecar_wal_path(path), &kept_wal, |partial| {
            copy_files(log, partial).map_err(|error| error.to_string())
        })?;
    }
    copy_in_place(path, kept, |partial| {
        file.copy_to(partial)
            .map(|_| ())
            .map_err(|error| error.to_string())
    })
}

/// Makes `to`, a copy of `from`, whole or not at all: `copy` writes it as
/// `<to>.partial`, which is then renamed. What a cut-off copy left there is
/// replaced, and what a failed one wrote is removed.
fn copy_in_place(
    from: &Path,
    to: &Path,
    copy: impl FnOnce(&Path) -> std::result::Result<(), String>,
) -> Result<()> {
    let partial = with_suffix(to, ".partial");
    if let Err(error) = copy(&partial) {
        let _ = if partial.is_dir() {
            fs::remove_dir_all(&partial)
        } else {
            fs::remove_file(&partial)
        };
        return Err(Error::Internal(format!(
            "cannot keep a copy of {} as {}: {error}",
            from.display(),
            to.display()
        )));
    }
    rename(&partial, to, "upgrade:kept")?;
    sync_parent_dir(to)
}

/// Copies `files` into the new directory `to`, each synced, in the place of
/// one already there.
fn copy_files(files: &[PathBuf], to: &Path) -> Result<()> {
    if to.exists() {
        fs::remove_dir_all(to)?;
    }
    fs::create_dir_all(to)?;
    for file in files {
        let copy = to.join(file.file_name().unwrap_or_default());
        fs::copy(file, &copy)?;
        // Windows syncs (FlushFileBuffers) only through a writable handle.
        OpenOptions::new().write(true).open(&copy)?.sync_all()?;
    }
    sync_parent_dir(&to.join("wal"))
}

/// Removes the image of a migration that failed. Best effort: the error that
/// matters is the one returned, and the next open removes a leftover image.
fn remove_after_failure(migrating: &Path) {
    if let Err(error) = fs::remove_file(migrating) {
        grafeo_warn!(
            "cannot remove the image of the failed migration {}: {error}",
            migrating.display()
        );
    }
}

/// Makes the renames in the directory holding `path` durable, as the storage
/// crate does after creating a file. Windows has no directory handles to
/// sync; its directory changes are metadata-journaled.
fn sync_parent_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| {
                Error::Internal(format!("cannot sync {}: {error}", parent.display()))
            })?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// The exclusive lock on `<path>.migrate.lock`, held while the files of a
/// migration change. Dropping it removes the lock file and releases the lock.
pub(super) struct MigrateLock {
    /// The locked lock file.
    file: File,
    /// Where the lock file is.
    path: PathBuf,
}

/// One try to take the migration lock.
enum Attempt {
    Taken(MigrateLock),
    /// Another process holds the lock, or just released it.
    Held,
    /// Windows refuses to open a file that is being removed; anywhere else
    /// this is an error.
    Denied(std::io::Error),
}

impl MigrateLock {
    /// Takes the migration lock of the database at `database`, trying again
    /// every 50 ms while another process holds it, for up to five seconds.
    fn acquire(database: &Path) -> Result<Self> {
        let path = migrate_lock_path(database);
        let deadline = Instant::now() + LOCK_WAIT;
        loop {
            match Self::try_acquire(&path)? {
                Attempt::Taken(lock) => return Ok(lock),
                _ if Instant::now() < deadline => std::thread::sleep(LOCK_RETRY),
                Attempt::Denied(error) => {
                    return Err(Error::Internal(format!(
                        "cannot open the migration lock file {}: {error}",
                        path.display()
                    )));
                }
                Attempt::Held => {
                    return Err(Error::Internal(format!(
                        "database locked: a migration is running ({} is held by another \
                         process); open the database again once it has finished",
                        path.display()
                    )));
                }
            }
        }
    }

    fn try_acquire(path: &Path) -> Result<Attempt> {
        let file = match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
        {
            Ok(file) => file,
            Err(error) if cfg!(windows) && error.kind() == std::io::ErrorKind::PermissionDenied => {
                return Ok(Attempt::Denied(error));
            }
            Err(error) => {
                return Err(Error::Internal(format!(
                    "cannot open the migration lock file {}: {error}",
                    path.display()
                )));
            }
        };
        match child_process::take_lock(
            || file.try_lock(),
            |error| matches!(error, std::fs::TryLockError::WouldBlock),
        ) {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => return Ok(Attempt::Held),
            Err(std::fs::TryLockError::Error(error)) => {
                return Err(Error::Internal(format!(
                    "cannot lock the migration lock file {}: {error}",
                    path.display()
                )));
            }
        }
        // A holder writes to the file only after removing it: this handle
        // is to a file that is no longer at `path`.
        let length = file.metadata().map_err(|error| {
            Error::Internal(format!(
                "cannot inspect the migration lock file {}: {error}",
                path.display()
            ))
        })?;
        if length.len() > 0 {
            return Ok(Attempt::Held);
        }
        Ok(Attempt::Taken(Self {
            file,
            path: path.to_path_buf(),
        }))
    }
}

impl Drop for MigrateLock {
    fn drop(&mut self) {
        // A panic stands in for a crash (crash injection does this), which
        // leaves the lock file: the next open removes it.
        if std::thread::panicking() {
            return;
        }
        match fs::remove_file(&self.path) {
            Ok(()) => {
                // A process waiting on this handle sees the mark once it gets
                // the lock, and tries again with a new file.
                if let Err(error) = self.file.write_all(RELEASED) {
                    grafeo_warn!(
                        "cannot mark the removed migration lock file {}: {error}",
                        self.path.display()
                    );
                }
            }
            Err(error) => grafeo_warn!(
                "cannot remove the migration lock file {}: {error}",
                self.path.display()
            ),
        }
        // Dropping the file releases the lock.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kept copies that exist, in the order the migration keeps them,
    /// the spill directory included: the list the warning after an
    /// encrypting migration names.
    #[test]
    fn the_kept_files_present_include_the_spill_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("amsterdam.grafeo");
        assert_eq!(kept_files_present(&path), Vec::<PathBuf>::new());
        std::fs::write(with_suffix(&path, ".pre-0.6"), b"0.5.x").unwrap();
        std::fs::create_dir(with_suffix(&path, ".pre-0.6.spill")).unwrap();
        assert_eq!(
            kept_files_present(&path),
            vec![
                with_suffix(&path, ".pre-0.6"),
                with_suffix(&path, ".pre-0.6.spill")
            ]
        );
    }

    /// `<path>.pre-0.6` is a kept copy whatever the rest of its name holds,
    /// also when it is not valid UTF-8; a bare `.pre-0.6`, and any other
    /// name, is not. The refusal names the original name.
    #[cfg(any(unix, windows))]
    #[test]
    fn a_kept_copy_is_recognized_by_the_bytes_of_its_name() {
        for (path, kept) in [
            (PathBuf::from("amsterdam.grafeo.pre-0.6"), true),
            (non_utf8_path("berlin", ".pre-0.6"), true),
            (non_utf8_path("berlin", ".grafeo.pre-0.6"), true),
            (PathBuf::from("amsterdam.grafeo"), false),
            (non_utf8_path("berlin", ""), false),
            (non_utf8_path("berlin", ".pre-0.6.wal"), false),
            (PathBuf::from(".pre-0.6"), false),
        ] {
            match refuse_kept_copy(&path) {
                Ok(()) => assert!(
                    !kept,
                    "{} is a kept copy and is not refused",
                    path.display()
                ),
                Err(error) => {
                    assert!(
                        kept,
                        "{} is not a kept copy and is refused: {error}",
                        path.display()
                    );
                    let original = path.to_string_lossy().replace(KEPT_SUFFIX, "");
                    assert!(
                        error.to_string().contains(&format!("database {original},")),
                        "the error names the original name {original}: {error}"
                    );
                }
            }
        }
    }

    /// `prefix`, a byte that is not valid UTF-8, then `suffix`.
    #[cfg(unix)]
    fn non_utf8_path(prefix: &str, suffix: &str) -> PathBuf {
        use std::os::unix::ffi::OsStringExt;

        let mut bytes = prefix.as_bytes().to_vec();
        bytes.push(0xff);
        bytes.extend_from_slice(suffix.as_bytes());
        PathBuf::from(std::ffi::OsString::from_vec(bytes))
    }

    /// `prefix`, an unpaired surrogate (not valid UTF-16), then `suffix`.
    #[cfg(windows)]
    fn non_utf8_path(prefix: &str, suffix: &str) -> PathBuf {
        use std::os::windows::ffi::OsStringExt;

        let mut wide: Vec<u16> = prefix.encode_utf16().collect();
        wide.push(0xD800);
        wide.extend(suffix.encode_utf16());
        PathBuf::from(std::ffi::OsString::from_wide(&wide))
    }

    /// The refusal a build without the `wal` feature applies, tested here with
    /// `can_replay` false: a sidecar WAL with files refuses, an empty or
    /// missing one does not, and a build that replays never refuses.
    #[test]
    fn a_sidecar_wal_with_files_needs_a_build_that_replays_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("amsterdam.grafeo");
        let wal = sidecar_wal_path(&path);

        refuse_unreplayable_wal(&path, false).expect("no sidecar WAL: nothing to replay");
        fs::create_dir(&wal).unwrap();
        refuse_unreplayable_wal(&path, false).expect("an empty sidecar WAL: nothing to replay");

        fs::write(wal.join("wal_00000000.log"), b"Gus").unwrap();
        let error = refuse_unreplayable_wal(&path, false)
            .expect_err("a sidecar WAL with files needs a replay")
            .to_string();
        assert!(
            error.contains(&wal.display().to_string()) && error.contains("`wal` feature"),
            "the error names the WAL and the feature: {error}"
        );
        refuse_unreplayable_wal(&path, true).expect("a build with the `wal` feature replays it");
    }

    /// The migration context keeps an error's variant (and an I/O error's kind)
    /// and puts the context in front of its message.
    #[test]
    fn the_migration_context_keeps_the_variant() {
        let path = Path::new("berlin.grafeo");
        let context = "error while migrating berlin.grafeo to the 0.6 format: ";

        let io = with_migration_context(
            path,
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::StorageFull,
                "no space left",
            )),
        );
        match &io {
            Error::Io(source) => {
                assert_eq!(source.kind(), std::io::ErrorKind::StorageFull);
                assert_eq!(source.to_string(), format!("{context}no space left"));
            }
            other => panic!("an I/O error stays an I/O error, got {other:?}"),
        }

        let internal = with_migration_context(path, Error::Internal("CRC mismatch".into()));
        assert!(
            matches!(&internal, Error::Internal(message) if *message == format!("{context}CRC mismatch")),
            "{internal:?}"
        );
        let corrupt = with_migration_context(path, Error::corruption("torn page"));
        assert!(
            matches!(
                &corrupt,
                Error::Corruption(corruption)
                    if corruption.what == "while migrating it to the 0.6 format: torn page"
                        && corruption.file.as_deref() == Some(path)
            ),
            "{corrupt:?}"
        );
        let full = with_migration_context(path, Error::from(StorageError::Full));
        assert!(
            matches!(&full, Error::Storage(storage) if matches!(**storage, StorageError::Full)),
            "an error without a message stays as it is: {full:?}"
        );
    }
}
