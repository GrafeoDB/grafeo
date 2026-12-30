//! High-level manager for `.grafeo` database files (container format v3).
//!
//! [`GrafeoFileManager`] owns the file handle and its lock. It creates and
//! opens v3 files, writes copy-on-write checkpoints, reads the sections of the
//! active image and manages the sidecar WAL directory. Files written by 0.5.x
//! are read by [`LegacyFile`](super::legacy::LegacyFile) and must be migrated
//! before this manager opens them.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use fs2::FileExt;
use grafeo_common::grafeo_warn;
use grafeo_common::storage::{ImageId, ImageSource, Section};
use grafeo_common::testing::child_process;
use grafeo_common::testing::crash::{maybe_crash, maybe_fail};
use grafeo_common::utils::error::{Error, Result, StorageError};
use grafeo_common::utils::hash::FxHashSet;
use parking_lot::Mutex;

use super::format::MAGIC;
use super::holder::{self, OpenHere};
use super::space::{InsufficientSpace, free_space};
use super::v3::alloc::{PageAllocator, PageRun};
use super::v3::directory::SkippedEntry;
use super::v3::header::{
    DATA_START_PAGE, DbHeaderV3, FORMAT_REVISION, FileHeaderV3, PAGE_SIZE, active_header,
    check_format_revision, new_database_id, slot_offset,
};
use super::v3::{CheckpointStats, CheckpointWriter, ChunkCipher, ImageReader, ReusedChunks};
use grafeo_common::storage::{ChunkFetch, ChunkPlace};
use std::sync::Arc;

/// Size of a page (and of each header) in bytes, as a `usize`.
const PAGE_BYTES: usize = 4096;

/// Pages [`GrafeoFileManager::zero_unused_pages`] writes per call.
const ZERO_BLOCK_PAGES: usize = 64;

/// The values a checkpoint records in its database header. The manager adds
/// the iteration, the root of the new image and the time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckpointHeader {
    /// WAL sequence number the checkpoint covers.
    pub checkpoint_lsn: u64,
    /// MVCC epoch at the checkpoint.
    pub epoch: u64,
    /// Last transaction id at the checkpoint.
    pub last_transaction_id: u64,
    /// Number of nodes at the checkpoint.
    pub node_count: u64,
    /// Number of edges at the checkpoint.
    pub edge_count: u64,
    /// The lowest format revision the image needs ([`FORMAT_REVISION`], or
    /// [`POINTS_FORMAT_REVISION`](super::v3::header::POINTS_FORMAT_REVISION) when its values may use the point tag; 0
    /// counts as needing nothing). The header written has the higher of it
    /// and the revision of the header it replaces.
    pub format_revision: u32,
}

/// What the active image holds, counted from its directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageStats {
    /// Chunks of all sections this version knows, zero-length chunks
    /// included. Chunks skipped as optional (written by a newer version) are
    /// not counted.
    pub chunks: usize,
    /// Blocks of the chained directory (at least one).
    pub directory_blocks: usize,
    /// Pages the chunks (skipped ones included) and the directory blocks
    /// use. The file header and the two database headers are not counted:
    /// they belong to the file, not to an image.
    pub pages: u64,
}

/// The image the active database header points at.
struct ActiveImage {
    /// The active database header.
    header: DbHeaderV3,
    /// Slot (0 or 1) that holds it.
    slot: u8,
    /// Pages the next checkpoint must not write: those of the active image,
    /// plus those of any failed checkpoint whose header may have reached the
    /// disk (a reopen could find that image active).
    runs: Vec<PageRun>,
}

#[cfg(test)]
thread_local! {
    /// Every skipped-entry warning logged on this thread, in order, so a test
    /// can count them.
    static WARNINGS_LOGGED: std::cell::RefCell<Vec<(u8, u8)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Logs one warning per distinct (section type, chunk kind) of the entries
/// the active image skips.
///
/// The manager calls it once, when it opens the file. Every reader it opens
/// later reads that image or one its own checkpoint wrote, which holds no
/// skipped entries (a checkpoint writes only the section types and chunk
/// kinds it knows), so nothing would be warned about again.
fn warn_skipped(skipped: &[SkippedEntry]) {
    for (section_type, kind) in skipped_kinds(skipped) {
        grafeo_warn!(
            "skipping chunks of section type {section_type}, kind {kind}, written by a newer \
             version: they are optional, and the next checkpoint drops them"
        );
        #[cfg(test)]
        WARNINGS_LOGGED.with_borrow_mut(|logged| logged.push((section_type, kind)));
    }
}

/// The distinct (section type, chunk kind) pairs of `skipped`, in the order
/// they first appear.
fn skipped_kinds(skipped: &[SkippedEntry]) -> Vec<(u8, u8)> {
    let mut seen = FxHashSet::default();
    skipped
        .iter()
        .map(|entry| (entry.section_type, entry.kind))
        .filter(|pair| seen.insert(*pair))
        .collect()
}

/// Manages a single `.grafeo` database file in container format v3.
///
/// # Lifecycle
///
/// 1. [`create`](Self::create) or [`open`](Self::open)
/// 2. Mutations flow through a sidecar WAL (managed externally by the engine)
/// 3. [`write_checkpoint`](Self::write_checkpoint) writes the sections as a
///    new image next to the active one and then switches the inactive
///    database header to it; periodic checkpoints retain the sidecar WAL
/// 4. On a clean shutdown, after the final checkpoint, call
///    [`remove_sidecar_wal`](Self::remove_sidecar_wal) to discard the sidecar
/// 5. [`close`](Self::close) (or drop) releases the file handle
///
/// The manager owns the cipher of an encrypted file from construction on:
/// every image it writes is encrypted with it, and every read decrypts.
pub struct GrafeoFileManager {
    /// Path to the `.grafeo` file.
    path: PathBuf,
    /// The file's handle and its lock, shared with every [`ChunkReader`]
    /// (#713): the lock goes with the last share.
    file: Arc<LockedFile>,
    /// Serializes what touches the handle beyond a chunk fetch: image
    /// switches, header writes, length changes, `copy_to`, `close`. Every
    /// access is positioned, so a fetch takes no lock.
    io: Mutex<()>,
    /// File header (read once on open, immutable afterwards).
    file_header: FileHeaderV3,
    /// The active image. Changed only while `file` is locked.
    active: Mutex<ActiveImage>,
    /// Whether this manager was opened in read-only mode.
    read_only: bool,
    /// Held for a whole checkpoint, see [`checkpoint_guard`](Self::checkpoint_guard).
    checkpoint_lock: Mutex<()>,
    /// What the last checkpoint of this manager wrote and reused.
    last_checkpoint: Mutex<Option<CheckpointStats>>,
    /// Encrypts and decrypts the images (`None` for a plain file), shared
    /// with every [`ChunkReader`].
    cipher: Option<Arc<ChunkCipher>>,
    /// The free space a checkpoint leaves for the WAL beyond the file's
    /// size, in bytes (see [`set_checkpoint_headroom`](Self::set_checkpoint_headroom)).
    checkpoint_headroom: AtomicU64,
    /// The free-space probe failed once and said so: later failures skip
    /// the check without another warning.
    space_probe_warned: AtomicBool,
    /// Why this manager takes no more checkpoints, said as "after `what`":
    /// an earlier one failed between the start of its header write and that
    /// header's sync, so only a reopen knows which image the file holds, or
    /// its image could not be read back, so the parts read from the file
    /// keep the chunks they knew (see
    /// [`write_checkpoint`](Self::write_checkpoint)).
    outcome_unknown: Mutex<Option<(std::io::ErrorKind, String)>>,
}

/// The database file's handle and its lock (#713, H3): one owner, shared by
/// the manager and every [`ChunkReader`], so the file stays locked while any
/// of them can read it. The last share's drop unlocks it.
struct LockedFile {
    file: File,
    path: PathBuf,
    /// Set once the lock is released, so the drop does not release it again.
    unlocked: AtomicBool,
    /// Registers the file as open in this process while a share lives, so a
    /// second open of it can say so (see [`holder`](super::holder)).
    _open_here: OpenHere,
    /// A read of the file met damage, once, through the manager or a
    /// [`ChunkReader`]: see
    /// [`corruption_met`](GrafeoFileManager::corruption_met).
    corruption_met: AtomicBool,
}

impl LockedFile {
    /// Locks nothing: takes `file`, locked by the open, as the share's handle.
    fn new(file: File, path: &Path) -> Arc<Self> {
        Arc::new(Self {
            file,
            path: path.to_path_buf(),
            unlocked: AtomicBool::new(false),
            _open_here: OpenHere::register(path),
            corruption_met: AtomicBool::new(false),
        })
    }

    /// Notes `error` when it is damage (see
    /// [`corruption_met`](GrafeoFileManager::corruption_met)), and names this
    /// file in it.
    fn failed_read(&self, error: Error) -> Error {
        if matches!(error, Error::Corruption(_) | Error::Serialization(_)) {
            self.corruption_met.store(true, Ordering::Release);
        }
        error.in_file(&self.path)
    }

    /// Releases the lock, once.
    fn unlock(&self) -> std::io::Result<()> {
        if self.unlocked.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        FileExt::unlock(&self.file)
    }
}

impl Drop for LockedFile {
    fn drop(&mut self) {
        if let Err(error) = self.unlock() {
            grafeo_warn!(
                "could not unlock the database file {}: {error}",
                self.path.display()
            );
        }
    }
}

/// Reads chunks of a database file after its open (#713): a share of the
/// file and its lock, and the file's cipher. A store holds one, never the
/// manager, so what holds the store keeps the file, not the checkpoint lock
/// or the write paths.
#[derive(Clone)]
pub struct ChunkReader {
    file: Arc<LockedFile>,
    cipher: Option<Arc<ChunkCipher>>,
}

impl ChunkFetch for ChunkReader {
    fn fetch(
        &self,
        section_type: grafeo_common::storage::SectionType,
        meta: &grafeo_common::storage::ChunkMeta,
        place: ChunkPlace,
    ) -> Result<bytes::Bytes> {
        super::v3::reader::fetch_stored(
            &self.file.file,
            self.cipher.as_deref(),
            section_type,
            meta,
            place,
        )
    }

    /// A failed load's error, once final (not a fetch the store retries
    /// after a checkpoint moved the chunks): damage sets the manager's
    /// [`corruption_met`](GrafeoFileManager::corruption_met), as a read
    /// through the manager does.
    fn in_file(&self, error: Error) -> Error {
        self.file.failed_read(error)
    }

    fn in_file_remade(&self, error: Error) -> Error {
        error.in_file(&self.file.path)
    }
}

impl GrafeoFileManager {
    /// Creates a new `.grafeo` file at `path`.
    ///
    /// Writes the file header (encrypted when `cipher` is given, with a new
    /// database id), an image without sections (one directory block) and a
    /// valid iteration-0 database header in slot 0 pointing at it; slot 1
    /// stays all zero. Nothing may exist at `path`: no file, directory or
    /// symbolic link (a dangling one included).
    ///
    /// The file is built and synced under `<path>.creating`, then renamed to
    /// `path` (and the directory synced), so `path` never holds a partial
    /// file. A `<path>.creating` that a failed or crashed create left behind
    /// is replaced; one that another create still holds locked is left alone
    /// and this create fails.
    ///
    /// # Errors
    ///
    /// Returns an error if anything exists at `path` (or its metadata cannot
    /// be read), another create of the same path is in progress, or a write,
    /// sync or the rename fails.
    pub fn create(path: impl AsRef<Path>, cipher: Option<ChunkCipher>) -> Result<Self> {
        Self::create_with_id(path, new_database_id(), cipher)
    }

    /// Creates a new `.grafeo` file at `path` with the database id
    /// `database_id`, as [`create`](Self::create) does with a new one.
    ///
    /// For a cipher that depends on the database, such as a key derived from
    /// the id: the caller picks the id with
    /// [`new_database_id`], derives the
    /// cipher from it and passes both.
    ///
    /// # Errors
    ///
    /// The same as [`create`](Self::create).
    pub fn create_with_id(
        path: impl AsRef<Path>,
        database_id: u128,
        cipher: Option<ChunkCipher>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        refuse_existing(&path)?;

        // Ensure parent directory exists
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }

        // The lock on `<path>.creating` makes concurrent creates of one path
        // take turns; it moves with the file to `path` and stays the
        // manager's exclusive lock.
        let creating = creating_path(&path);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&creating)?;
        lock_exclusive(&file, &creating)?;
        if let Err(error) = refuse_existing(&path) {
            // Another create finished between the check above and the lock.
            drop(file);
            remove_if_exists(&creating)?;
            return Err(error);
        }
        // Whatever a failed create left in the file goes.
        file.set_len(0)?;

        let file_header = FileHeaderV3 {
            database_id,
            ..FileHeaderV3::new(cipher.is_some())
        };
        let (root, runs) =
            CheckpointWriter::new(&file, PageAllocator::from_used([])?, cipher.as_ref())
                .finish()?;
        let header = DbHeaderV3 {
            format_revision: FORMAT_REVISION,
            root,
            timestamp_ms: now_ms(),
            ..DbHeaderV3::default()
        };
        write_page(&file, 0, &file_header.encode())?;
        write_page(&file, slot_offset(0), &header.encode())?;
        write_page(&file, slot_offset(1), &[0u8; PAGE_BYTES])?;
        file.set_len(image_end(&runs)?)?;
        file.sync_all()?;
        maybe_crash("create:after_write");
        fs::rename(&creating, &path)?;
        sync_parent_dir(&path)?;

        Ok(Self {
            file: LockedFile::new(file, &path),
            io: Mutex::new(()),
            path,
            file_header,
            active: Mutex::new(ActiveImage {
                header,
                slot: 0,
                runs,
            }),
            read_only: false,
            checkpoint_lock: Mutex::new(()),
            last_checkpoint: Mutex::new(None),
            cipher: cipher.map(Arc::new),
            checkpoint_headroom: AtomicU64::new(0),
            space_probe_warned: AtomicBool::new(false),
            outcome_unknown: Mutex::new(None),
        })
    }

    /// Opens an existing v3 `.grafeo` file for reading and writing, under an
    /// exclusive lock.
    ///
    /// Selects the active database header and reads the directory of its
    /// image once, which checks it (and, for an encrypted file, the key).
    ///
    /// # Errors
    ///
    /// Returns an error if the file does not exist or is locked, was written
    /// by 0.5.x (it must be migrated first), is encrypted and `cipher` is
    /// `None`, is not encrypted and `cipher` is given, has no valid database
    /// header, or its active image cannot be read (for example with the wrong
    /// key).
    pub fn open(path: impl AsRef<Path>, cipher: Option<ChunkCipher>) -> Result<Self> {
        Self::open_existing(path.as_ref(), |_| cipher, false)
    }

    /// Opens an existing v3 `.grafeo` file for reading and writing, as
    /// [`open`](Self::open) does, with the cipher chosen for the database:
    /// `cipher_for` is called once with the database id of the file header,
    /// read under the lock before anything is decrypted, and returns the
    /// cipher, or `None` to open without one.
    ///
    /// For keys derived per database, such as a key chain's
    /// `encryptor_for(context, &database_id.to_le_bytes())`. A file written
    /// by 0.5.x is refused before `cipher_for` is called.
    ///
    /// # Errors
    ///
    /// The same as [`open`](Self::open), with the cipher `cipher_for` chose.
    pub fn open_with_cipher_for(
        path: impl AsRef<Path>,
        cipher_for: impl FnOnce(u128) -> Option<ChunkCipher>,
    ) -> Result<Self> {
        Self::open_existing(path.as_ref(), cipher_for, false)
    }

    /// Opens an existing v3 `.grafeo` file in read-only mode.
    ///
    /// Uses a **shared** file lock (`try_lock_shared`), so several read-only
    /// managers can open the same file at once. A read-write manager's
    /// exclusive lock and these shared locks exclude each other (`flock` on
    /// Unix, `LockFileEx` on Windows): a reader cannot open a file a writer
    /// holds, and a writer cannot open a file a reader holds. The returned
    /// manager refuses [`write_checkpoint`](Self::write_checkpoint).
    ///
    /// # Errors
    ///
    /// The same as [`open`](Self::open); the lock fails while a read-write
    /// manager holds the file.
    pub fn open_read_only(path: impl AsRef<Path>, cipher: Option<ChunkCipher>) -> Result<Self> {
        Self::open_existing(path.as_ref(), |_| cipher, true)
    }

    /// Opens an existing v3 `.grafeo` file in read-only mode, as
    /// [`open_read_only`](Self::open_read_only) does, with the cipher chosen
    /// for the database as [`open_with_cipher_for`](Self::open_with_cipher_for)
    /// chooses it.
    ///
    /// # Errors
    ///
    /// The same as [`open_read_only`](Self::open_read_only), with the cipher
    /// `cipher_for` chose.
    pub fn open_read_only_with_cipher_for(
        path: impl AsRef<Path>,
        cipher_for: impl FnOnce(u128) -> Option<ChunkCipher>,
    ) -> Result<Self> {
        Self::open_existing(path.as_ref(), cipher_for, true)
    }

    fn open_existing(
        path: &Path,
        cipher_for: impl FnOnce(u128) -> Option<ChunkCipher>,
        read_only: bool,
    ) -> Result<Self> {
        let path = path.to_path_buf();
        let mut file = if read_only {
            let file = OpenOptions::new().read(true).open(&path)?;
            lock_shared(&file, &path)?;
            file
        } else {
            let file = OpenOptions::new().read(true).write(true).open(&path)?;
            lock_exclusive(&file, &path)?;
            file
        };
        let (file_header, active, cipher) = read_active_image(&mut file, &path, cipher_for)?;
        Ok(Self {
            file: LockedFile::new(file, &path),
            io: Mutex::new(()),
            path,
            file_header,
            active: Mutex::new(active),
            read_only,
            checkpoint_lock: Mutex::new(()),
            last_checkpoint: Mutex::new(None),
            cipher: cipher.map(Arc::new),
            checkpoint_headroom: AtomicU64::new(0),
            space_probe_warned: AtomicBool::new(false),
            outcome_unknown: Mutex::new(None),
        })
    }

    /// Returns `true` if this manager was opened in read-only mode.
    #[must_use]
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    /// Serializes checkpoints of this file.
    ///
    /// A checkpoint rotates the WAL, takes its snapshot, writes the image and
    /// then marks and truncates the WAL. Two checkpoints interleaving those
    /// steps (for example the periodic timer and an explicit checkpoint) could
    /// delete WAL files the other one still relies on, so the caller holds
    /// this guard for the whole sequence.
    pub fn checkpoint_guard(&self) -> parking_lot::MutexGuard<'_, ()> {
        self.checkpoint_lock.lock()
    }

    /// Writes `sections` as a new image and makes it the active one, and
    /// returns what it wrote and what it took over from the active image.
    ///
    /// Copy-on-write: the chunks and the directory go into pages the active
    /// image does not use, and the file is synced; then the next database
    /// header (iteration + 1, the values of `header`, the new root and the
    /// active header's format revision) is written
    /// into the inactive slot and synced; then the file is cut after the last
    /// page of the new image. Until the header is on disk the active image is
    /// untouched, so a crash at any point opens either the old or the new
    /// image.
    ///
    /// Each section is offered the active image's chunks of it
    /// ([`SectionSink::previous`](grafeo_common::storage::SectionSink::previous),
    /// with the image's [`active_image`](Self::active_image) id): a chunk it
    /// reuses is not written again, the new directory points at its pages,
    /// which the new image then shares with the active one (incremental
    /// checkpoints, #430). An active image whose directory cannot be read
    /// offers nothing, and the sections write every chunk.
    ///
    /// # Errors
    ///
    /// Returns an error if the manager is read-only, the disk has too little
    /// free space ([`InsufficientSpace`], as an [`Error::Io`] of kind
    /// [`StorageFull`](std::io::ErrorKind::StorageFull)), a section fails to
    /// serialize, repeats a section type or writes two chunks with one
    /// identity ([`ChunkMeta::identity`](grafeo_common::storage::ChunkMeta::identity))
    /// in one section, or a write or sync fails.
    ///
    /// Before it writes anything it checks the free space of the disk: a
    /// checkpoint may need the file's size again, plus the
    /// [headroom](Self::set_checkpoint_headroom) the WAL keeps. With less,
    /// it fails with [`InsufficientSpace`] and writes nothing. A probe that
    /// fails skips the check (it warns once).
    ///
    /// The header decides the outcome:
    /// - A failure before the header write stores nothing: the file holds no
    ///   image newer than before the call, and it is cut back to its length
    ///   before the call, so a full disk gets back the room the partial image
    ///   took.
    /// - A failure from the header write up to the header's sync leaves the
    ///   outcome unknown: a reopen finds the new image or the previous one,
    ///   whole. The error ([`StorageError::CheckpointOutcomeUnknown`],
    ///   `GRAFEO-S008`) says so, and the manager takes no
    ///   more checkpoints: every later call fails, naming the first failure,
    ///   until the file is opened again. [`active_header`](Self::active_header)
    ///   and [`read_image`](Self::read_image) keep serving the previous image.
    ///   The caller keeps the WAL from the previous image's `checkpoint_lsn`.
    /// - Once the header is synced the checkpoint is done: the new image is
    ///   active, and a failure to cut the file after it only warns (the next
    ///   checkpoint cuts it).
    pub fn write_checkpoint(
        &self,
        sections: &[&dyn Section],
        header: &CheckpointHeader,
    ) -> Result<CheckpointStats> {
        self.write_checkpoint_releasing(
            sections,
            sections.len(),
            || {},
            |_| Ok(()),
            header,
            ReusedChunks::InPlace,
        )
    }

    /// Writes `sections` as [`write_checkpoint`](Self::write_checkpoint)
    /// does, and calls `release` once the first `held` of them are written,
    /// before the others: a caller that holds writers off while it writes
    /// the sections that have no versions lets them go on there, and writes
    /// the rest as of the snapshot it took. `release` is not called when a
    /// section before it fails (it is dropped). `reused` says where the chunks
    /// the image reuses go.
    ///
    /// # Errors
    ///
    /// As [`write_checkpoint`](Self::write_checkpoint).
    pub fn write_checkpoint_releasing(
        &self,
        sections: &[&dyn Section],
        held: usize,
        release: impl FnOnce(),
        published: impl FnOnce(
            &grafeo_common::storage::PublishedImage<'_>,
        ) -> std::result::Result<(), String>,
        header: &CheckpointHeader,
        reused: ReusedChunks,
    ) -> Result<CheckpointStats> {
        if self.read_only {
            return Err(Error::Internal(
                "cannot write a checkpoint: the database is open in read-only mode".to_string(),
            ));
        }
        let _io = self.io.lock();
        let file: &File = &self.file.file;
        // Under the file lock: a checkpoint that poisons holds it.
        self.check_checkpoint_allowed()?;
        let (iteration, revision, slot, spared, active_root) = {
            let active = self.active.lock();
            (
                active.header.iteration,
                active.header.format_revision,
                active.slot,
                active.runs.clone(),
                active.header.root,
            )
        };
        let next_iteration = iteration.checked_add(1).ok_or_else(|| {
            Error::Internal(format!(
                "database header iteration {iteration} cannot be incremented"
            ))
        })?;
        let length_before = file.metadata()?.len();
        self.check_free_space(length_before, 0)?;

        // Until the header is written, a failure cuts the file back to its
        // length before the call: the new image's pages lie past it or in
        // pages no image uses, and a full disk gets its room back (#726).
        let written = (|| -> Result<_> {
            // The active image's pages are among `spared`, so a chunk the
            // sections reuse is never written over.
            let active = ImageReader::open(file, active_root, self.cipher.as_deref()).ok();
            let mut writer = CheckpointWriter::new(
                file,
                PageAllocator::from_used(spared)?,
                self.cipher.as_deref(),
            );
            if let Some(active) = &active {
                writer = writer.following(
                    ImageId {
                        database_id: self.file_header.database_id,
                        iteration,
                    },
                    active,
                );
            }
            writer = match reused {
                ReusedChunks::InPlace => writer,
                ReusedChunks::MovedDown => writer.moving_down(),
                ReusedChunks::LeavingTails => writer.leaving_tails(),
                ReusedChunks::Packed => writer.packing(),
            };
            let mut release = Some(release);
            for (number, section) in sections.iter().enumerate() {
                if number == held
                    && let Some(release) = release.take()
                {
                    release();
                }
                writer.begin_section(section.section_type(), section.version())?;
                section.write_to(&mut writer)?;
            }
            if let Some(release) = release.take() {
                release();
            }
            let stats = writer.stats();
            let (root, runs) = writer.finish()?;
            maybe_crash("checkpoint:after_chunks");
            maybe_fail("checkpoint:after_chunks")?;
            file.sync_all()?;
            maybe_crash("checkpoint:after_data_sync");
            maybe_fail("checkpoint:after_data_sync")?;
            Ok((root, runs, stats))
        })();
        let (root, runs, stats) = match written {
            Ok(written) => written,
            Err(error) => {
                if let Err(cut) = file.set_len(length_before) {
                    grafeo_warn!(
                        "a failed checkpoint of {} could not cut the file back to \
                         {length_before} bytes ({cut}): the next checkpoint does",
                        self.path.display()
                    );
                }
                return Err(error);
            }
        };

        // From the header write on, a reopen may find the new image active:
        // a later checkpoint of this manager must spare its pages as well.
        // The chunks it reused are spared already, with the very runs.
        {
            let mut active = self.active.lock();
            let spared: FxHashSet<(u64, u64)> = active
                .runs
                .iter()
                .map(|run| (run.first, run.count))
                .collect();
            let added: Vec<PageRun> = runs
                .iter()
                .filter(|run| !spared.contains(&(run.first, run.count)))
                .copied()
                .collect();
            active.runs.extend(added);
        }
        let next_slot = 1 - slot;
        let next = DbHeaderV3 {
            // The highest revision the image needs, never lower.
            format_revision: revision.max(header.format_revision),
            iteration: next_iteration,
            checkpoint_lsn: header.checkpoint_lsn,
            epoch: header.epoch,
            last_transaction_id: header.last_transaction_id,
            root,
            node_count: header.node_count,
            edge_count: header.edge_count,
            timestamp_ms: now_ms(),
        };
        // From the header write to its sync, a failure leaves the outcome to
        // the reopen: this manager takes no more checkpoints.
        let header_synced = (|| -> Result<()> {
            write_page(file, slot_offset(next_slot), &next.encode())?;
            maybe_crash("checkpoint:after_header");
            maybe_fail("checkpoint:after_header")?;
            maybe_fail("checkpoint:header_sync")?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(error) = header_synced {
            let kind = match &error {
                Error::Io(io) => io.kind(),
                _ => std::io::ErrorKind::Other,
            };
            let reason = error.to_string();
            *self.outcome_unknown.lock() = Some((
                kind,
                format!(
                    "one that failed between its header write and the header's sync ({reason})"
                ),
            ));
            return Err(Error::from(StorageError::CheckpointOutcomeUnknown(
                format!(
                    "the checkpoint of {} failed between its header write and the header's sync \
                 ({reason}): the next open finds the new image or the previous one whole; \
                 reopen the database",
                    self.path.display()
                ),
            )));
        }

        // The header is synced: the new image is the active one, and the
        // previous image, unreachable now, spares no pages.
        let end = image_end(&runs);
        *self.active.lock() = ActiveImage {
            header: next,
            slot: next_slot,
            runs,
        };
        *self.last_checkpoint.lock() = Some(stats);

        // The caller learns where the new image's chunks are before the
        // trim cuts the old ones: a part read from the old image is read
        // from the new one from here on (#713). An image that cannot be read
        // back stops the checkpoint here: no part is remapped (each keeps the
        // chunks it reads), the old image is neither cut nor reused, and the
        // caller keeps the WAL; the manager takes no more checkpoints, and a
        // reopen reads the new image.
        maybe_crash("checkpoint:read_back");
        let image = match maybe_fail("checkpoint:read_back")
            .and_then(|()| ImageReader::open(file, root, self.cipher.as_deref()))
        {
            Ok(image) => image,
            Err(error) => {
                let kind = match &error {
                    Error::Io(io) => io.kind(),
                    _ => std::io::ErrorKind::Other,
                };
                let reason = error.to_string();
                *self.outcome_unknown.lock() = Some((
                    kind,
                    format!("one whose image could not be read back ({reason})"),
                ));
                return Err(Error::from(StorageError::CheckpointOutcomeUnknown(
                    format!(
                        "the checkpoint of {} is written, but its image could not be read back \
                         ({reason}): the database reads on from the chunks it knows; reopen the \
                         database",
                        self.path.display()
                    ),
                )));
            }
        };
        let chunks = |section_type: grafeo_common::storage::SectionType| {
            image
                .section_source(section_type)
                .map_or_else(Vec::new, |source| {
                    source
                        .chunks()
                        .iter()
                        .enumerate()
                        .filter_map(|(index, meta)| source.place(index).map(|place| (*meta, place)))
                        .collect()
                })
        };
        // The parts take the new image's chunks; one on file it holds none
        // for stops the checkpoint as an image not read back does.
        let remapped = published(&grafeo_common::storage::PublishedImage {
            image: ImageId {
                database_id: self.file_header.database_id,
                iteration: next_iteration,
            },
            chunks: &chunks,
        });
        if let Err(part) = remapped {
            *self.outcome_unknown.lock() = Some((
                std::io::ErrorKind::InvalidData,
                format!("one whose image holds no chunks for {part}"),
            ));
            return Err(Error::from(StorageError::CheckpointOutcomeUnknown(
                format!(
                    "the checkpoint of {} is written, but its image holds no chunks for {part}: the \
                 database reads on from the chunks it knows; reopen the database",
                    self.path.display()
                ),
            )));
        }

        // Drop the pages after the new image. A failed cut leaves them: the
        // next checkpoint cuts the file.
        maybe_crash("checkpoint:before_trim");
        let trimmed = maybe_fail("checkpoint:before_trim")
            .and_then(|()| maybe_fail("checkpoint:trim"))
            .and_then(|()| Ok(file.set_len(end?)?));
        if let Err(error) = trimmed {
            grafeo_warn!(
                "the checkpoint of {} is written, but the file could not be cut after it \
                 ({error}): the next checkpoint cuts it",
                self.path.display()
            );
        }
        Ok(stats)
    }

    /// Overwrites with zeros every page of the file that the active image
    /// does not use, and returns the number of bytes it wrote that way.
    ///
    /// A checkpoint writes its image next to the previous one, so the pages
    /// of earlier images keep their bytes, deleted values among them, until a
    /// later image reuses them. This removes them.
    ///
    /// The active database header is first copied into the other slot and
    /// synced: the other slot describes the previous image, whose pages are
    /// about to be zeroed, and a reopen that finds the active slot damaged
    /// falls back to it. A crash at any point leaves both slots describing
    /// the active image, or the other slot still describing the previous one
    /// with none of its pages zeroed yet, so the reopen finds a whole image.
    ///
    /// # Errors
    ///
    /// Returns an error when the manager is read-only, when a checkpoint
    /// failed with an unknown outcome (see
    /// [`check_checkpoint_allowed`](Self::check_checkpoint_allowed)), or when
    /// a write or a sync fails.
    pub fn zero_unused_pages(&self) -> Result<u64> {
        if self.read_only {
            return Err(Error::Internal(
                "cannot zero unused pages: the database is open in read-only mode".to_string(),
            ));
        }
        let _io = self.io.lock();
        let file: &File = &self.file.file;
        self.check_checkpoint_allowed()?;
        let (header, slot, runs) = {
            let active = self.active.lock();
            (active.header.clone(), active.slot, active.runs.clone())
        };

        write_page(file, slot_offset(1 - slot), &header.encode())?;
        maybe_crash("zero_unused:after_header_copy");
        maybe_fail("zero_unused:after_header_copy")?;
        file.sync_all()?;
        maybe_crash("zero_unused:after_header_sync");

        let used = PageAllocator::from_used(runs)?;
        let mut unused = used.free_runs();
        let length = file.metadata()?.len();
        let length_pages = length.div_ceil(PAGE_SIZE);
        if length_pages > used.end_page() {
            unused.push(PageRun {
                first: used.end_page(),
                count: length_pages - used.end_page(),
            });
        }
        let block = vec![0u8; ZERO_BLOCK_PAGES * PAGE_BYTES];
        let mut zeroed = 0u64;
        for run in unused {
            let mut offset = run.offset()?;
            // The last page of the file may be short: never grow the file.
            let end = (run.end()? * PAGE_SIZE).min(length);
            while offset < end {
                let bytes =
                    usize::try_from(end - offset).map_or(block.len(), |left| left.min(block.len()));
                write_page(file, offset, &block[..bytes])?;
                maybe_crash("zero_unused:after_write");
                maybe_fail("zero_unused:after_write")?;
                offset += bytes as u64;
                zeroed += bytes as u64;
            }
        }
        file.sync_all()?;
        maybe_crash("zero_unused:after_sync");
        Ok(zeroed)
    }

    /// Refuses a checkpoint after one whose outcome is unknown (it failed
    /// between its header write and the header's sync): only a reopen knows
    /// which image the file holds.
    ///
    /// # Errors
    ///
    /// [`StorageError::CheckpointOutcomeUnknown`] naming the earlier failure
    /// and asking for a reopen.
    pub fn check_checkpoint_allowed(&self) -> Result<()> {
        match &*self.outcome_unknown.lock() {
            Some((_, after)) => Err(Error::from(StorageError::CheckpointOutcomeUnknown(
                format!(
                    "the database file {} takes no more checkpoints after {after}: reopen the \
                     database",
                    self.path.display()
                ),
            ))),
            None => Ok(()),
        }
    }

    /// The failure of a checkpoint of this manager between its header write
    /// and the header's sync, if one failed so, with its kind: the manager
    /// takes no more (see
    /// [`check_checkpoint_allowed`](Self::check_checkpoint_allowed)).
    #[must_use]
    pub fn outcome_unknown(&self) -> Option<std::io::Error> {
        self.outcome_unknown
            .lock()
            .as_ref()
            .map(|(kind, reason)| std::io::Error::new(*kind, reason.clone()))
    }

    /// Sets the free space, in bytes, a checkpoint leaves for the WAL beyond
    /// the size of the file: the engine sets one WAL segment of the
    /// configured size, since a checkpoint starts a new segment and the log
    /// grows on in it. 0 (the default, and a database without a WAL) checks
    /// the file's size alone.
    pub fn set_checkpoint_headroom(&self, bytes: u64) {
        self.checkpoint_headroom.store(bytes, Ordering::Relaxed);
    }

    /// The free space, in bytes, a checkpoint leaves for the WAL beyond the
    /// size of the file (see
    /// [`set_checkpoint_headroom`](Self::set_checkpoint_headroom)).
    #[must_use]
    pub fn checkpoint_headroom(&self) -> u64 {
        self.checkpoint_headroom.load(Ordering::Relaxed)
    }

    /// Checks, before a checkpoint starts, that the disk holding the file
    /// has the free space it may need (see
    /// [`write_checkpoint`](Self::write_checkpoint), which checks again
    /// before it writes). A caller that changes anything for the checkpoint
    /// first (a new WAL segment) checks here, so a refusal changes nothing.
    ///
    /// # Errors
    ///
    /// [`InsufficientSpace`] as an [`Error::Io`] of kind
    /// [`StorageFull`](std::io::ErrorKind::StorageFull), and the error of
    /// reading the file's length.
    pub fn check_checkpoint_space(&self) -> Result<()> {
        self.check_checkpoint_space_with(0)
    }

    /// [`check_checkpoint_space`](Self::check_checkpoint_space) for a
    /// checkpoint before which the caller writes `copy` bytes beside the
    /// file: a copy of the database it keeps.
    ///
    /// # Errors
    ///
    /// As [`check_checkpoint_space`](Self::check_checkpoint_space).
    pub fn check_checkpoint_space_with(&self, copy: u64) -> Result<()> {
        let length = self.file.file.metadata()?.len();
        self.check_free_space(length, copy)
    }

    /// Fails with [`InsufficientSpace`] when the disk holding the file has
    /// less free space than a checkpoint may need: `file_length` (a
    /// copy-on-write checkpoint may write every page again) plus the
    /// headroom and `copy`. A probe that fails skips the check, with one warning per
    /// manager: the check is a guard, and a full disk still fails the write.
    fn check_free_space(&self, file_length: u64, copy: u64) -> Result<()> {
        let headroom = self.checkpoint_headroom.load(Ordering::Relaxed);
        let needed = file_length.saturating_add(headroom).saturating_add(copy);
        match free_space(&self.path) {
            Ok(available) if available < needed => Err(Error::from(InsufficientSpace {
                path: self.path.clone(),
                needed,
                headroom,
                copy,
                available,
            })),
            Ok(_) => Ok(()),
            Err(error) => {
                if !self.space_probe_warned.swap(true, Ordering::Relaxed) {
                    grafeo_warn!(
                        "cannot read the free disk space for {} ({error}): checkpoints go ahead \
                         without the check",
                        self.path.display()
                    );
                }
                Ok(())
            }
        }
    }

    /// What the last checkpoint this manager completed wrote and took over
    /// from the image before it, `None` before the first.
    #[must_use]
    pub fn last_checkpoint_stats(&self) -> Option<CheckpointStats> {
        *self.last_checkpoint.lock()
    }

    /// The pages the active image uses, and the free ones between them.
    #[must_use]
    pub fn image_pages(&self) -> (u64, u64) {
        let active = self.active.lock();
        let used: u64 = active.runs.iter().map(|run| run.count).sum();
        let end = active.runs.iter().map(|run| run.first + run.count).max();
        let span = end.map_or(0, |end| end - super::v3::header::DATA_START_PAGE);
        (used, span.saturating_sub(used))
    }

    /// The id of the active image: this file's database id and the
    /// iteration of the active database header. A checkpoint passes it to
    /// the sections it writes with the image's chunks
    /// ([`write_checkpoint`](Self::write_checkpoint)), and a section that
    /// remembers which image its data was last written to or read from
    /// compares it.
    #[must_use]
    pub fn active_image(&self) -> ImageId {
        ImageId {
            database_id: self.file_header.database_id,
            iteration: self.active.lock().header.iteration,
        }
    }

    /// Runs `read` on the active image under the file lock.
    ///
    /// The image is the one the active header names when the call takes the
    /// lock (decrypted with the file's cipher when it is encrypted), and it
    /// stays that image until `read` returns: a checkpoint takes the same
    /// lock, so it waits. `read` must not call a method of this manager that
    /// takes the file lock (`read_image`, `image_stats`, `write_checkpoint`,
    /// `file_size`, `sync`, `copy_to`, `close`): the lock is held, and that
    /// call would wait for it forever. Nor may it take a lock that a
    /// checkpoint holds while it waits for the file lock
    /// ([`checkpoint_guard`](Self::checkpoint_guard), or a hold the caller
    /// takes around its checkpoints, such as the engine's commit hold): that
    /// inverts the lock order and deadlocks against a concurrent checkpoint.
    ///
    /// # Errors
    ///
    /// Returns an error when the directory of the active image cannot be
    /// read or fails its checks, or the error `read` returns.
    pub fn read_image<T>(&self, read: impl FnOnce(&dyn ImageSource) -> Result<T>) -> Result<T> {
        self.with_active_reader(|reader| read(reader))
    }

    /// Chunk, directory block and page counts of the active image.
    ///
    /// The pages are those of its chunks and directory blocks (see
    /// [`ImageStats::pages`]).
    ///
    /// # Errors
    ///
    /// Returns an error when the directory of the active image cannot be
    /// read or fails its checks.
    pub fn image_stats(&self) -> Result<ImageStats> {
        self.with_active_reader(|reader| {
            Ok(ImageStats {
                chunks: reader.entries().len(),
                directory_blocks: reader.directory_runs().len(),
                pages: reader.used_runs().iter().map(|run| run.count).sum(),
            })
        })
    }

    /// Opens the reader of the active image under the file lock and runs
    /// `read` on it. The lock order (the file, then the active image for as
    /// long as it takes to read its root) is the order of `write_checkpoint`.
    ///
    /// Damage found in the image, by the reader or by `read`, names this
    /// file; it and an undecodable section set
    /// [`corruption_met`](Self::corruption_met).
    fn with_active_reader<T>(&self, read: impl FnOnce(&ImageReader<'_>) -> Result<T>) -> Result<T> {
        let _io = self.io.lock();
        let file = &self.file.file;
        let root = self.active.lock().header.root;
        ImageReader::open(file, root, self.cipher.as_deref())
            .and_then(|reader| read(&reader))
            .map_err(|error| self.file.failed_read(error))
    }

    /// Whether a read of the image met damage since the manager opened the
    /// file, through the manager or a part's load through a
    /// [`ChunkReader`]: a [`Corruption`], or a [`Serialization`] error from a section
    /// whose bytes do not decode (damage behind a valid checksum, which a
    /// reader cannot tell from a newer release's bytes). It stays set:
    /// whoever writes what it rebuilt on its own, rather than what a user
    /// changed, holds off.
    ///
    /// [`Corruption`]: grafeo_common::utils::error::Error::Corruption
    /// [`Serialization`]: grafeo_common::utils::error::Error::Serialization
    #[must_use]
    pub fn corruption_met(&self) -> bool {
        self.file.corruption_met.load(Ordering::Acquire)
    }

    /// The database id and the active header of the database file at
    /// `path`, read from its first pages without opening it (no lock, no
    /// key): what tells copies of a database's states apart.
    ///
    /// # Errors
    ///
    /// An error when the file cannot be read, is not a database of this
    /// format, or has no valid header.
    pub fn read_identity(path: &Path) -> Result<(u128, DbHeaderV3)> {
        let prefix = read_prefix(&mut File::open(path)?, DATA_START_PAGE * PAGE_SIZE)?;
        let file_header = FileHeaderV3::decode(page_of(&prefix, 0))?;
        let slots = [
            DbHeaderV3::decode(page_of(&prefix, 1)),
            DbHeaderV3::decode(page_of(&prefix, 2)),
        ];
        let (_, header) = active_header(slots)?.ok_or_else(|| {
            Error::corruption_at("both database header slots are empty", slot_offset(0))
                .in_file(path)
        })?;
        Ok((file_header.database_id, header))
    }

    /// Returns the path for the sidecar WAL directory.
    ///
    /// For a database at `mydb.grafeo`, the sidecar is `mydb.grafeo.wal/`.
    #[must_use]
    pub fn sidecar_wal_path(&self) -> PathBuf {
        super::detect::sidecar_wal_path(&self.path)
    }

    /// Returns `true` if a sidecar WAL directory exists.
    #[must_use]
    pub fn has_sidecar_wal(&self) -> bool {
        self.sidecar_wal_path().exists()
    }

    /// Removes the sidecar WAL directory after the final checkpoint on a clean
    /// shutdown. Periodic checkpoints retain the sidecar so an unexpected
    /// restart can still recover in-flight mutations; only an orderly `close()`
    /// discards it.
    ///
    /// What a salvaging open set aside in it (its `damaged-<lsn>/`
    /// directories) is not removed: it moves into a new
    /// [`set-aside directory`](Self::new_set_aside_wal_path) first. Before
    /// that the log's own files go: a crash on the way leaves what was set
    /// aside in place, the mark that the next open retires the log, and never
    /// a log that a writer continues past a gap.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory exists but cannot be removed, or
    /// what it set aside cannot be moved.
    pub fn remove_sidecar_wal(&self) -> Result<()> {
        let wal_path = self.sidecar_wal_path();
        if wal_path.exists() {
            let (set_aside, log): (Vec<PathBuf>, Vec<PathBuf>) = fs::read_dir(&wal_path)?
                .filter_map(std::result::Result::ok)
                .map(|entry| entry.path())
                .partition(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("damaged-"))
                });
            if !set_aside.is_empty() {
                for path in log.iter().filter(|path| path.is_file()) {
                    fs::remove_file(path)?;
                    maybe_crash("remove_sidecar_wal:after_log_file_removed");
                }
                sync_parent_dir(&wal_path.join("."))?;
                let target = self.new_set_aside_wal_path();
                fs::create_dir(&target)?;
                for path in &set_aside {
                    if let Some(name) = path.file_name() {
                        fs::rename(path, target.join(name))?;
                        maybe_crash("remove_sidecar_wal:after_set_aside_move");
                    }
                }
                sync_parent_dir(&target.join("."))?;
                sync_parent_dir(&target)?;
                maybe_crash("remove_sidecar_wal:after_set_aside_moved");
                grafeo_warn!(
                    "kept what a salvaging open set aside from the WAL of {} in {}",
                    self.path.display(),
                    target.display()
                );
            }
            fs::remove_dir_all(&wal_path)?;
        }
        Ok(())
    }

    /// Moves the whole sidecar WAL directory aside, to a new
    /// [`set-aside directory`](Self::new_set_aside_wal_path), instead of
    /// removing it: a salvaging open keeps a log it could not replay to its
    /// end. Returns where it went.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory cannot be moved.
    pub fn set_aside_sidecar_wal(&self) -> Result<PathBuf> {
        let target = self.new_set_aside_wal_path();
        fs::rename(self.sidecar_wal_path(), &target)?;
        sync_parent_dir(&target)?;
        Ok(target)
    }

    /// `<file>.wal.damaged`, or `<file>.wal.damaged-<n>` with the first free
    /// `n` from 2 when an earlier salvage made that one: where what a
    /// salvaging open did not replay is kept, never overwritten.
    #[must_use]
    pub fn new_set_aside_wal_path(&self) -> PathBuf {
        let wal_path = self.sidecar_wal_path();
        let name = wal_path
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        (1..=u32::MAX)
            .map(|n| {
                if n == 1 {
                    wal_path.with_file_name(format!("{name}.damaged"))
                } else {
                    wal_path.with_file_name(format!("{name}.damaged-{n}"))
                }
            })
            .find(|path| fs::symlink_metadata(path).is_err())
            .unwrap_or_else(|| wal_path.with_file_name(format!("{name}.damaged-{}", u32::MAX)))
    }

    /// Returns the file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns a clone of the currently active database header (iteration 0
    /// before the first checkpoint).
    #[must_use]
    pub fn active_header(&self) -> DbHeaderV3 {
        self.active.lock().header.clone()
    }

    /// Returns the random id of this database, set when it was created.
    #[must_use]
    pub fn database_id(&self) -> u128 {
        self.file_header.database_id
    }

    /// Returns the file header (written at creation, immutable).
    #[must_use]
    pub fn file_header(&self) -> &FileHeaderV3 {
        &self.file_header
    }

    /// Returns the total file size on disk.
    ///
    /// # Errors
    ///
    /// Returns an error if the file metadata cannot be read.
    pub fn file_size(&self) -> Result<u64> {
        let metadata = self.file.file.metadata()?;
        Ok(metadata.len())
    }

    /// Flushes and syncs the file.
    ///
    /// # Errors
    ///
    /// Returns an error if sync fails.
    pub fn sync(&self) -> Result<()> {
        if !self.read_only {
            let _io = self.io.lock();
            self.file.file.sync_all()?;
        }
        Ok(())
    }

    /// Copies the database file to `dest` using the already-locked file handle.
    ///
    /// `std::fs::copy()` opens the source with a new handle, which fails on
    /// Windows when an exclusive lock is held. This method reads through the
    /// existing handle, avoiding lock conflicts.
    ///
    /// # Errors
    ///
    /// Returns an error if the read or write fails.
    pub fn copy_to(&self, dest: &Path) -> Result<u64> {
        /// The bytes one positioned read copies.
        const BLOCK: u64 = 1 << 20;
        let _io = self.io.lock();
        let file = &self.file.file;
        let length = file.metadata()?.len();
        let mut dest_file = fs::File::create(dest)?;
        let mut offset = 0;
        while offset < length {
            let block = usize::try_from((length - offset).min(BLOCK))
                .map_err(|_| Error::Internal("a copy block past usize".to_string()))?;
            dest_file.write_all(&super::v3::reader::read_at(file, offset, block)?)?;
            offset += BLOCK.min(length - offset);
        }
        dest_file.sync_all()?;
        Ok(length)
    }

    /// A reader of the file's chunks, sharing the file and its lock (#713):
    /// while it lives, the file stays locked, past this manager's `close()`
    /// and drop.
    #[must_use]
    pub fn chunk_reader(&self) -> ChunkReader {
        ChunkReader {
            file: Arc::clone(&self.file),
            cipher: self.cipher.clone(),
        }
    }

    /// Syncs the file and, when no [`ChunkReader`] shares it, releases its
    /// lock; otherwise the last reader's drop releases it.
    ///
    /// # Errors
    ///
    /// Returns an error if sync or unlock fails.
    pub fn close(&self) -> Result<()> {
        let _io = self.io.lock();
        if !self.read_only {
            self.file.file.sync_all()?;
        }
        if Arc::strong_count(&self.file) == 1 {
            self.file
                .unlock()
                .map_err(|e| Error::Internal(format!("failed to unlock database file: {e}")))?;
        }
        Ok(())
    }
}

/// Takes the exclusive lock of a read-write manager. A lock another handle
/// holds is a [`StorageError::Locked`] that says whether this process holds
/// it.
///
/// [`StorageError::Locked`]: grafeo_common::utils::error::StorageError::Locked
fn lock_exclusive(file: &File, path: &Path) -> Result<()> {
    child_process::take_lock(|| file.try_lock_exclusive(), is_lock_contended).map_err(|error| {
        if is_lock_contended(&error) {
            holder::locked_error(path)
        } else {
            Error::Io(error)
        }
    })
}

/// Takes the shared lock of a read-only manager. It coexists with other
/// shared locks and fails while a read-write manager holds the exclusive
/// one, with the error of [`lock_exclusive`].
fn lock_shared(file: &File, path: &Path) -> Result<()> {
    child_process::take_lock(
        || file.try_lock_shared(),
        |e| matches!(e, std::fs::TryLockError::WouldBlock),
    )
    .map_err(|error| match error {
        std::fs::TryLockError::WouldBlock => holder::locked_error(path),
        std::fs::TryLockError::Error(error) => Error::Io(error),
    })
}

/// Whether a failed `fs2` lock attempt failed because another handle holds
/// the lock (as opposed to an I/O error).
fn is_lock_contended(error: &std::io::Error) -> bool {
    error.raw_os_error() == fs2::lock_contended_error().raw_os_error()
}

/// Reads the headers of an existing file, chooses its cipher and checks its
/// active image. Returns the file header, the active image and the cipher.
///
/// Refuses a 0.5.x file (byte 4 is the varint `0x01` of its bincode format
/// version, see [`detect`](super::detect::detect)) before `cipher_for` is
/// called, then a file whose encryption does not match the cipher
/// `cipher_for` returns for its database id, a file without a valid database
/// header, an active header of a format revision this build does not read
/// (see [`check_format_revision`]), an active header without a directory
/// block, and an active image whose directory cannot be read. Nothing is
/// written: a refused file stays as it is.
fn read_active_image(
    file: &mut File,
    path: &Path,
    cipher_for: impl FnOnce(u128) -> Option<ChunkCipher>,
) -> Result<(FileHeaderV3, ActiveImage, Option<ChunkCipher>)> {
    let prefix = read_prefix(file, DATA_START_PAGE * PAGE_SIZE)?;
    if prefix.len() > 4 && prefix[..4] == MAGIC && prefix[4] == 1 {
        return Err(Error::InvalidValue(format!(
            "{} was written by Grafeo 0.5.x and must be migrated to the 0.6 file format \
             before it can be opened",
            path.display()
        )));
    }
    // Damage names the file; anything else says what could not be opened.
    let context = |error: Error| match error {
        Error::Corruption(_) => error.in_file(path),
        other => other.wrapped(format_args!("cannot open {}", path.display())),
    };
    let file_header = FileHeaderV3::decode(page_of(&prefix, 0)).map_err(context)?;
    let cipher = cipher_for(file_header.database_id);
    match (file_header.encrypted, cipher.is_some()) {
        (true, false) => {
            return Err(Error::InvalidValue(format!(
                "the database is encrypted and needs its key: {}",
                path.display()
            )));
        }
        (false, true) => {
            return Err(Error::InvalidValue(format!(
                "the database is not encrypted, open it without a key: {}",
                path.display()
            )));
        }
        _ => {}
    }
    let slots = [
        DbHeaderV3::decode(page_of(&prefix, 1)),
        DbHeaderV3::decode(page_of(&prefix, 2)),
    ];
    // `create` writes a valid header before it returns, so an existing
    // database file never has two empty slots.
    let (slot, header) = active_header(slots).map_err(context)?.ok_or_else(|| {
        Error::corruption_at("both database header slots are empty", slot_offset(0)).in_file(path)
    })?;
    // Before the directory: a revision this build does not know may use a
    // directory or chunks it cannot read.
    check_format_revision(header.format_revision).map_err(context)?;
    // Every image this format writes has a directory block. Without one an
    // encrypted file would open with any key (nothing to decrypt), and the
    // next checkpoint would write with that key.
    if header.root.length == 0 {
        return Err(Error::corruption_at(
            format!(
                "the active database header (iteration {}, slot {slot}) has no directory block",
                header.iteration
            ),
            slot_offset(slot),
        )
        .in_file(path));
    }
    let reader =
        ImageReader::open(file, header.root, cipher.as_ref()).map_err(|error| match error {
            Error::Corruption(_) => error
                .wrapped(format_args!(
                    "the active image (iteration {})",
                    header.iteration
                ))
                .in_file(path),
            other => other.wrapped(format_args!(
                "cannot read the active image of {} (iteration {})",
                path.display(),
                header.iteration
            )),
        })?;
    // The only warning: later readers see this image or one without
    // skipped entries.
    warn_skipped(reader.skipped());
    let runs = reader.used_runs();
    Ok((file_header, ActiveImage { header, slot, runs }, cipher))
}

/// Reads the first `length` bytes of the file, or fewer if it is shorter.
fn read_prefix(file: &mut File, length: u64) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(0))?;
    let mut prefix = Vec::new();
    Read::by_ref(file).take(length).read_to_end(&mut prefix)?;
    Ok(prefix)
}

/// The bytes of page `index` within `prefix`, shorter (or empty) when the
/// file ends inside the page.
fn page_of(prefix: &[u8], index: usize) -> &[u8] {
    prefix
        .get(index * PAGE_BYTES..)
        .map_or(&[], |rest| &rest[..rest.len().min(PAGE_BYTES)])
}

/// Where [`GrafeoFileManager::create`] builds a new file before renaming it
/// into place: `<path>.creating`.
fn creating_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".creating");
    PathBuf::from(name)
}

/// Refuses a create at `path` while anything is there: a file, a directory,
/// a symbolic link (also a dangling one, which `Path::exists` does not see)
/// or an entry whose metadata cannot be read. The rename at the end of a
/// create would replace it.
fn refuse_existing(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(_) => Err(Error::Internal(format!(
            "file already exists: {}",
            path.display()
        ))),
        Err(error) => Err(Error::Internal(format!(
            "cannot create {}: the path cannot be inspected, so it may exist: {error}",
            path.display()
        ))),
    }
}

fn remove_if_exists(path: &Path) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}

/// Makes a rename in the directory holding `path` durable. Windows has no
/// directory handles to sync; its directory changes are metadata-journaled.
fn sync_parent_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        File::open(parent)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Writes `bytes` at `offset`, positioned: no write moves a shared cursor.
fn write_page(file: &File, offset: u64, bytes: &[u8]) -> Result<()> {
    super::v3::writer::write_at(file, offset, bytes)
}

/// The end of the last page an image uses, where the file is cut.
fn image_end(runs: &[PageRun]) -> Result<u64> {
    let mut end_page = DATA_START_PAGE;
    for run in runs {
        end_page = end_page.max(run.end()?);
    }
    end_page.checked_mul(PAGE_SIZE).ok_or_else(|| {
        Error::Internal(format!(
            "image ends at page {end_page}, beyond the file offset range"
        ))
    })
}

/// The current time in milliseconds since the Unix epoch.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "testing-crash-injection")]
    use std::panic::AssertUnwindSafe;

    use grafeo_common::storage::{
        ChunkMeta, Section, SectionSink, SectionSource, SectionType, legacy_bytes, read_raw,
        write_raw,
    };
    use tempfile::TempDir;

    use super::super::v3::directory::{ENTRY_CHUNK_OPTIONAL, ENTRY_SECTION_OPTIONAL};
    use super::super::v3::header::{HeaderSlot, MAX_FORMAT_REVISION, POINTS_FORMAT_REVISION};
    use super::*;

    /// A section holding fixed bytes, written as one raw chunk.
    struct Fixed {
        section_type: SectionType,
        data: Vec<u8>,
    }

    impl Section for Fixed {
        fn section_type(&self) -> SectionType {
            self.section_type
        }

        fn serialize(&self) -> Result<Vec<u8>> {
            Ok(self.data.clone())
        }

        fn deserialize(&mut self, data: &[u8]) -> Result<()> {
            self.data = data.to_vec();
            Ok(())
        }

        fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
            write_raw(self, sink)
        }

        fn read_from(&mut self, source: &dyn SectionSource) -> Result<()> {
            read_raw(self, source)
        }

        fn is_dirty(&self) -> bool {
            true
        }

        fn mark_clean(&self) {}

        fn memory_usage(&self) -> usize {
            self.data.len()
        }
    }

    /// A section that streams two raw chunks, which are not 0.5.x section
    /// bytes.
    struct TwoChunks;

    impl Section for TwoChunks {
        fn section_type(&self) -> SectionType {
            SectionType::LpgStore
        }

        fn serialize(&self) -> Result<Vec<u8>> {
            Ok(b"VincentJules".to_vec())
        }

        fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
            Ok(())
        }

        fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
            sink.write_chunk(ChunkMeta::raw(), b"Vincent")?;
            sink.write_chunk(
                ChunkMeta {
                    row_start: 1,
                    ..ChunkMeta::raw()
                },
                b"Jules",
            )
        }

        fn read_from(&mut self, source: &dyn SectionSource) -> Result<()> {
            read_raw(self, source)
        }

        fn is_dirty(&self) -> bool {
            true
        }

        fn mark_clean(&self) {}

        fn memory_usage(&self) -> usize {
            0
        }
    }

    /// A section writing `n` one-byte stream pieces, each a chunk of its own.
    struct Pieces(usize);

    impl Section for Pieces {
        fn section_type(&self) -> SectionType {
            SectionType::LpgStore
        }

        fn serialize(&self) -> Result<Vec<u8>> {
            Ok(vec![19u8; self.0])
        }

        fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
            Ok(())
        }

        fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
            for offset in 0..u64::try_from(self.0).unwrap() {
                sink.write_chunk(ChunkMeta::stream_piece(0, 3, offset), &[19])?;
            }
            Ok(())
        }

        fn read_from(&mut self, source: &dyn SectionSource) -> Result<()> {
            read_raw(self, source)
        }

        fn is_dirty(&self) -> bool {
            true
        }

        fn mark_clean(&self) {}

        fn memory_usage(&self) -> usize {
            self.0
        }
    }

    fn fixed(section_type: SectionType, data: impl Into<Vec<u8>>) -> Fixed {
        Fixed {
            section_type,
            data: data.into(),
        }
    }

    fn test_dir() -> TempDir {
        TempDir::new().expect("create temp dir")
    }

    fn header(epoch: u64) -> CheckpointHeader {
        CheckpointHeader {
            checkpoint_lsn: 19,
            epoch,
            last_transaction_id: 88,
            node_count: 3,
            edge_count: 319,
            format_revision: 0,
        }
    }

    fn checkpoint(manager: &GrafeoFileManager, sections: &[Fixed], epoch: u64) -> Result<()> {
        let sections: Vec<&dyn Section> = sections.iter().map(|s| s as &dyn Section).collect();
        manager
            .write_checkpoint(&sections, &header(epoch))
            .map(drop)
    }

    /// The bytes of a section of the active image stored as one raw chunk,
    /// `None` when the image has no such section.
    fn raw_section(
        manager: &GrafeoFileManager,
        section_type: SectionType,
    ) -> Result<Option<Vec<u8>>> {
        manager.read_image(|image| match image.section_source(section_type) {
            Some(section) => Ok(legacy_bytes(&*section)?.map(Vec::from)),
            None => Ok(None),
        })
    }

    fn read(manager: &GrafeoFileManager, section_type: SectionType) -> Option<Vec<u8>> {
        raw_section(manager, section_type).unwrap()
    }

    /// The bytes of the database file, read through the locked handle
    /// (reading the path directly fails on Windows while it is locked).
    fn file_bytes(manager: &GrafeoFileManager, dir: &TempDir) -> Vec<u8> {
        let copy = dir.path().join("copy.bin");
        manager.copy_to(&copy).unwrap();
        fs::read(&copy).unwrap()
    }

    /// The pages the image rooted at `root` uses, read from a copy of the file.
    fn image_runs(
        bytes: &[u8],
        root: super::super::v3::header::BlockRef,
        dir: &TempDir,
    ) -> Vec<PageRun> {
        let copy = dir.path().join("runs.bin");
        fs::write(&copy, bytes).unwrap();
        let file = File::open(&copy).unwrap();
        ImageReader::open(&file, root, None).unwrap().used_runs()
    }

    fn slot_bytes(bytes: &[u8], slot: u8) -> &[u8] {
        let start = usize::try_from(slot_offset(slot)).unwrap();
        &bytes[start..start + 4096]
    }

    /// The active slot and header of a file, decided from its bytes alone
    /// (not from the manager's state).
    fn active_slot_of(bytes: &[u8]) -> (u8, DbHeaderV3) {
        active_header([
            DbHeaderV3::decode(slot_bytes(bytes, 0)),
            DbHeaderV3::decode(slot_bytes(bytes, 1)),
        ])
        .unwrap()
        .expect("a valid database header")
    }

    /// Asserts that every page of `runs` holds the same bytes in `now` as in
    /// `before` (a file cut inside a run fails too).
    fn assert_runs_unchanged(now: &[u8], before: &[u8], runs: &[PageRun], what: &str) {
        for run in runs {
            let start = usize::try_from(run.offset().unwrap()).unwrap();
            let end = usize::try_from(run.end().unwrap() * PAGE_SIZE).unwrap();
            assert!(before.get(start..end).is_some(), "{what}: run {run:?}");
            assert!(
                now.get(start..end) == before.get(start..end),
                "{what}: image A's run {run:?} was overwritten or cut"
            );
        }
    }

    /// Asserts that `manager` reads back every section of `image`.
    #[cfg(feature = "testing-crash-injection")]
    fn assert_holds(manager: &GrafeoFileManager, image: &[Fixed], what: &str) {
        for section in image {
            assert_eq!(
                read(manager, section.section_type).as_deref(),
                Some(section.data.as_slice()),
                "{what}: {:?}",
                section.section_type
            );
        }
    }

    fn overwrite(path: &Path, offset: u64, bytes: &[u8]) {
        let mut file = OpenOptions::new().write(true).open(path).unwrap();
        file.seek(SeekFrom::Start(offset)).unwrap();
        file.write_all(bytes).unwrap();
    }

    /// Asserts that `error` is a corruption of the file at `path`, at
    /// `offset`, whose description holds `what`.
    fn assert_corruption(error: &Error, path: &Path, offset: Option<u64>, what: &str) {
        let Error::Corruption(corruption) = error else {
            panic!("damage is a corruption: {error:?}");
        };
        assert_eq!(corruption.file.as_deref(), Some(path), "{error}");
        assert_eq!(corruption.offset, offset, "{error}");
        assert!(corruption.what.contains(what), "{error}");
        let message = error.to_string();
        assert!(
            message.starts_with("GRAFEO-S002") && message.contains(&path.display().to_string()),
            "the message names the code and the file: {message}"
        );
    }

    /// The offset of the first page that holds `needle`.
    fn page_holding(bytes: &[u8], needle: &[u8]) -> u64 {
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .expect("the bytes are in the file");
        let at = u64::try_from(at).unwrap();
        at - at % PAGE_SIZE
    }

    #[test]
    fn a_damaged_chunk_is_a_corruption_naming_the_file_and_its_offset() {
        let dir = test_dir();
        let path = dir.path().join("prague.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Shosanna")], 1).unwrap();
        drop(manager);
        let chunk = page_holding(&fs::read(&path).unwrap(), b"Shosanna");
        overwrite(&path, chunk, b"s");

        // The directory is intact, so the file opens; the chunk does not read.
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        let error = raw_section(&manager, SectionType::Catalog).unwrap_err();
        assert_corruption(&error, &path, Some(chunk), "fails its checksum");
    }

    #[test]
    fn a_damaged_directory_block_is_a_corruption_naming_the_file_and_the_block() {
        let dir = test_dir();
        let path = dir.path().join("barcelona.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Beatrix")], 1).unwrap();
        drop(manager);
        let mut bytes = fs::read(&path).unwrap();
        let root = active_slot_of(&bytes).1.root;
        let at = usize::try_from(root.offset).unwrap() + 30;
        bytes[at] ^= 0xFF;
        overwrite(&path, root.offset + 30, &bytes[at..=at]);

        for read_only in [false, true] {
            let result = if read_only {
                GrafeoFileManager::open_read_only(&path, None)
            } else {
                GrafeoFileManager::open(&path, None)
            };
            let error = result.map(|_| ()).unwrap_err();
            assert_corruption(&error, &path, Some(root.offset), "fails its checksum");
        }
        assert!(
            fs::read(&path).unwrap() == bytes,
            "a refused open writes nothing"
        );
    }

    #[test]
    fn a_new_database_reopens_at_iteration_0_without_sections() {
        let dir = test_dir();
        let path = dir.path().join("alix.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let database_id = manager.database_id();
        assert_eq!(manager.active_header().iteration, 0);
        assert_eq!(read(&manager, SectionType::Catalog), None);
        assert_eq!(
            manager.file_size().unwrap(),
            4 * 4096,
            "three header pages and one directory page"
        );
        drop(manager);

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header().iteration, 0);
        assert_eq!(manager.database_id(), database_id, "the id survives reopen");
        for section_type in [
            SectionType::Catalog,
            SectionType::LpgStore,
            SectionType::RdfStore,
            SectionType::VectorStore,
        ] {
            assert_eq!(read(&manager, section_type), None, "{section_type:?}");
        }
    }

    #[test]
    fn create_writes_a_valid_iteration_0_header_and_leaves_slot_1_empty() {
        let dir = test_dir();
        let path = dir.path().join("gus.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        let bytes = fs::read(&path).unwrap();
        let HeaderSlot::Valid(first) = DbHeaderV3::decode(slot_bytes(&bytes, 0)) else {
            panic!("slot 0 holds a valid header");
        };
        assert_eq!(first.iteration, 0);
        assert_ne!(
            first.root.length, 0,
            "the empty image has a directory block"
        );
        assert_eq!(DbHeaderV3::decode(slot_bytes(&bytes, 1)), HeaderSlot::Empty);
    }

    #[test]
    fn database_ids_differ_between_databases() {
        let dir = test_dir();
        let first = GrafeoFileManager::create(dir.path().join("a.grafeo"), None).unwrap();
        let second = GrafeoFileManager::create(dir.path().join("b.grafeo"), None).unwrap();
        assert_ne!(first.database_id(), second.database_id());
    }

    #[test]
    fn a_second_checkpoint_replaces_the_first_after_reopen() {
        let dir = test_dir();
        let path = dir.path().join("vincent.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(
            &manager,
            &[
                fixed(SectionType::Catalog, "Alix"),
                fixed(SectionType::LpgStore, "Berlin"),
            ],
            3,
        )
        .unwrap();
        let first = manager.active_header();
        assert_eq!(first.iteration, 1);
        assert_eq!(
            (
                first.checkpoint_lsn,
                first.epoch,
                first.last_transaction_id,
                first.node_count,
                first.edge_count
            ),
            (19, 3, 88, 3, 319),
            "the header carries the checkpoint values"
        );
        assert!(first.timestamp_ms > 0);
        drop(manager);

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header(), first);
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Alix".to_vec()));
        assert_eq!(
            read(&manager, SectionType::LpgStore),
            Some(b"Berlin".to_vec())
        );

        checkpoint(&manager, &[fixed(SectionType::Catalog, "Gus")], 19).unwrap();
        assert_eq!(manager.active_header().iteration, 2);
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Gus".to_vec()));
        drop(manager);

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        let second = manager.active_header();
        assert_eq!((second.iteration, second.epoch), (2, 19));
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Gus".to_vec()));
        assert_eq!(
            read(&manager, SectionType::LpgStore),
            None,
            "a section the new image does not hold is gone"
        );
    }

    #[test]
    fn repeated_checkpoints_reuse_space() {
        let dir = test_dir();
        let path = dir.path().join("mia.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let sections = [
            fixed(SectionType::Catalog, vec![3u8; 1024]),
            fixed(SectionType::LpgStore, vec![19u8; 9 * 1024]),
            fixed(SectionType::VectorStore, vec![88u8; 100 * 1024]),
        ];
        let mut after_second = 0;
        for round in 1..=50u64 {
            checkpoint(&manager, &sections, round).unwrap();
            if round == 2 {
                after_second = manager.file_size().unwrap();
            }
        }
        let after_fiftieth = manager.file_size().unwrap();
        assert!(
            after_fiftieth <= 2 * after_second,
            "the file grew from {after_second} to {after_fiftieth} bytes: pages of replaced images are not reused"
        );
        assert_eq!(manager.active_header().iteration, 50);
        drop(manager);
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(
            read(&manager, SectionType::VectorStore),
            Some(vec![88u8; 100 * 1024])
        );
    }

    #[test]
    fn a_torn_inactive_header_opens_the_previous_image() {
        let dir = test_dir();
        let path = dir.path().join("jules.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 1).unwrap();
        drop(manager);
        let before = fs::read(&path).unwrap();
        let (active_slot, active) = active_slot_of(&before);
        assert_eq!(active.iteration, 1, "the checkpoint's header is active");
        let next_slot = 1 - active_slot;

        // A torn write of the next header: half a header, then garbage.
        let mut torn = DbHeaderV3 {
            iteration: 2,
            ..DbHeaderV3::default()
        }
        .encode();
        torn[40..].fill(88);
        overwrite(&path, slot_offset(next_slot), &torn);

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header().iteration, 1);
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Alix".to_vec()));

        // The next checkpoint writes over the torn slot, not the active one.
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Gus")], 2).unwrap();
        drop(manager);
        let after = fs::read(&path).unwrap();
        let (slot, header) = active_slot_of(&after);
        assert_eq!((slot, header.iteration), (next_slot, 2), "the new header");
        assert_eq!(
            slot_bytes(&after, active_slot),
            slot_bytes(&before, active_slot),
            "the previous header is not overwritten"
        );
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header().iteration, 2);
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Gus".to_vec()));
    }

    #[test]
    fn a_file_without_a_valid_header_does_not_open() {
        let dir = test_dir();
        for (name, slot_0, expected) in [
            ("empty", [0u8; 4096], "both database header slots are empty"),
            (
                "damaged",
                [3u8; 4096],
                "slot 0 is damaged and slot 1 was never written",
            ),
        ] {
            let path = dir.path().join(format!("{name}.grafeo"));
            drop(GrafeoFileManager::create(&path, None).unwrap());
            overwrite(&path, slot_offset(0), &slot_0);
            let error = GrafeoFileManager::open(&path, None)
                .map(|_| ())
                .unwrap_err();
            assert_corruption(&error, &path, Some(slot_offset(0)), expected);
        }
    }

    #[test]
    fn a_header_without_a_directory_block_is_refused() {
        let dir = test_dir();
        let path = dir.path().join("mia.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        let empty_root = DbHeaderV3::default();
        assert_eq!(empty_root.root.length, 0);
        overwrite(&path, slot_offset(0), &empty_root.encode());
        for read_only in [false, true] {
            let result = if read_only {
                GrafeoFileManager::open_read_only(&path, None)
            } else {
                GrafeoFileManager::open(&path, None)
            };
            let error = result.map(|_| ()).unwrap_err();
            assert_corruption(&error, &path, Some(slot_offset(0)), "no directory block");
        }

        // Without a block to decrypt, any key would open an encrypted file.
        #[cfg(feature = "encryption")]
        {
            let encrypted = dir.path().join("vincent.grafeo");
            drop(GrafeoFileManager::create(&encrypted, key(3)).unwrap());
            overwrite(&encrypted, slot_offset(0), &empty_root.encode());
            let error = GrafeoFileManager::open(&encrypted, key(19))
                .map(|_| ())
                .unwrap_err()
                .to_string();
            assert!(error.contains("no directory block"), "{error}");
        }
    }

    /// A file whose active header has a format revision this build does not
    /// read (0 from a 0.6.0 development build, or one a newer Grafeo wrote)
    /// is refused by every open, before its directory is read, and the file
    /// keeps every byte.
    #[test]
    fn a_format_revision_this_build_does_not_read_is_refused_and_the_file_kept() {
        let dir = test_dir();
        for revision in [0, MAX_FORMAT_REVISION + 1, u32::MAX] {
            let path = dir.path().join(format!("revision-{revision}.grafeo"));
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 3).unwrap();
            drop(manager);
            let bytes = fs::read(&path).unwrap();
            let (slot, active) = active_slot_of(&bytes);
            let revised = DbHeaderV3 {
                format_revision: revision,
                ..active
            };
            overwrite(&path, slot_offset(slot), &revised.encode());
            let before = fs::read(&path).unwrap();
            for read_only in [false, true] {
                let result = if read_only {
                    GrafeoFileManager::open_read_only(&path, None)
                } else {
                    GrafeoFileManager::open(&path, None)
                };
                let error = result.map(|_| ()).unwrap_err().to_string();
                assert!(
                    error.contains(&path.display().to_string())
                        && error.contains(&format!("format revision {revision}")),
                    "revision {revision}, read-only {read_only}: {error}"
                );
            }
            assert_eq!(
                fs::read(&path).unwrap(),
                before,
                "revision {revision}: a refused file is left as it is"
            );
        }
    }

    /// Every header a manager writes carries a format revision: a new file
    /// the current one, a checkpoint the revision of the header it replaces
    /// when its image needs no higher one.
    #[test]
    fn a_checkpoint_keeps_the_format_revision_of_the_file() {
        let dir = test_dir();
        let path = dir.path().join("jules.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        let created = active_slot_of(&fs::read(&path).unwrap()).1;
        assert_eq!(created.format_revision, FORMAT_REVISION, "a new file");
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 3).unwrap();
        assert_eq!(manager.active_header().format_revision, FORMAT_REVISION);
        drop(manager);
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        // A revision the build reads but does not give new files: the
        // checkpoint writes it again.
        manager.active.lock().header.format_revision = 7;
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Gus")], 19).unwrap();
        assert_eq!(manager.active_header().format_revision, 7);
        drop(manager);
        let bytes = fs::read(&path).unwrap();
        let (slot, written) = active_slot_of(&bytes);
        assert_eq!(
            (written.iteration, written.format_revision),
            (2, 7),
            "slot {slot}: the header on disk keeps the revision"
        );
    }

    /// A checkpoint writes the highest revision its image needs, never
    /// lower: the first image that needs the points revision writes it, the
    /// slot it replaces keeps revision 1, and a later image that needs
    /// nothing more keeps 2.
    #[test]
    fn a_checkpoint_raises_the_revision_to_what_its_image_needs_and_never_lowers_it() {
        let dir = test_dir();
        let path = dir.path().join("mia.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 3).unwrap();
        assert_eq!(manager.active_header().format_revision, FORMAT_REVISION);
        let sections = [fixed(SectionType::Catalog, "Gus")];
        let sections: Vec<&dyn Section> = sections.iter().map(|s| s as &dyn Section).collect();
        manager
            .write_checkpoint(
                &sections,
                &CheckpointHeader {
                    format_revision: POINTS_FORMAT_REVISION,
                    ..header(5)
                },
            )
            .unwrap();
        assert_eq!(manager.active_header().format_revision, 2);
        drop(manager);
        let bytes = fs::read(&path).unwrap();
        let (slot, written) = active_slot_of(&bytes);
        let HeaderSlot::Valid(other) = DbHeaderV3::decode(slot_bytes(&bytes, 1 - slot)) else {
            panic!("the replaced slot holds no header");
        };
        assert_eq!(
            (written.format_revision, other.format_revision),
            (2, 1),
            "the slot the points image replaced keeps revision 1"
        );
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header().format_revision, 2);
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Mia")], 7).unwrap();
        assert_eq!(manager.active_header().format_revision, 2, "never lower");
    }

    /// A section of two chunks is served as both, in order; it is not the
    /// one raw chunk of 0.5.x section bytes.
    #[test]
    fn a_section_of_two_chunks_is_served_as_two_chunks() {
        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("hans.grafeo"), None).unwrap();
        manager.write_checkpoint(&[&TwoChunks], &header(1)).unwrap();
        let chunks = manager
            .read_image(|image| {
                let section = image.section_source(SectionType::LpgStore).unwrap();
                (0..section.chunks().len())
                    .map(|index| Ok(section.fetch(index)?.to_vec()))
                    .collect::<Result<Vec<_>>>()
            })
            .unwrap();
        assert_eq!(chunks, [b"Vincent".to_vec(), b"Jules".to_vec()]);
        let error = raw_section(&manager, SectionType::LpgStore)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("2 raw chunks"),
            "two raw chunks are not 0.5.x section bytes: {error}"
        );
    }

    #[test]
    fn read_image_serves_the_sections_of_the_active_image() {
        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("db.grafeo"), None).unwrap();
        assert_eq!(
            manager.image_stats().unwrap(),
            ImageStats {
                chunks: 0,
                directory_blocks: 1,
                pages: 1
            },
            "a new database: one directory block, no header pages counted"
        );
        checkpoint(
            &manager,
            &[
                fixed(SectionType::Catalog, "Alix"),
                fixed(SectionType::LpgStore, "Gus"),
            ],
            3,
        )
        .unwrap();
        manager
            .read_image(|image| {
                let catalog = image.section_source(SectionType::Catalog).unwrap();
                assert_eq!(
                    (catalog.section_version(), &catalog.fetch(0)?[..]),
                    (1, &b"Alix"[..])
                );
                assert!(image.section_source(SectionType::RdfStore).is_none());
                Ok(())
            })
            .unwrap();
        assert_eq!(
            manager.image_stats().unwrap(),
            ImageStats {
                chunks: 2,
                directory_blocks: 1,
                pages: 3
            }
        );
    }

    #[test]
    fn image_stats_count_every_directory_block() {
        use super::super::v3::directory::ENTRIES_PER_BLOCK;

        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("db.grafeo"), None).unwrap();
        let pieces = Pieces(ENTRIES_PER_BLOCK + 1);
        manager.write_checkpoint(&[&pieces], &header(3)).unwrap();
        let stats = manager.image_stats().unwrap();
        assert_eq!(
            (stats.chunks, stats.directory_blocks),
            (ENTRIES_PER_BLOCK + 1, 2)
        );
    }

    /// An error the closure returns comes back from `read_image`.
    #[test]
    fn read_image_returns_the_error_of_its_closure() {
        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("db.grafeo"), None).unwrap();
        let error = manager
            .read_image(|_| -> Result<()> { Err(Error::Internal("Vincent".to_string())) })
            .unwrap_err()
            .to_string();
        assert!(error.contains("Vincent"), "{error}");
    }

    #[test]
    fn image_stats_count_a_chunk_without_bytes_and_no_page_for_it() {
        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("db.grafeo"), None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "")], 3).unwrap();
        assert_eq!(
            manager.image_stats().unwrap(),
            ImageStats {
                chunks: 1,
                directory_blocks: 1,
                pages: 1
            },
            "an empty chunk counts as a chunk and takes no page"
        );
    }

    /// Writes a newer version's checkpoint through the file itself, as
    /// iteration 1 in slot 1 over the image `create` wrote: the catalog chunk
    /// "Alix" and, after it, the `foreign` chunks as (section type byte, chunk
    /// kind byte, flags, bytes). Returns the entries a reader skips.
    fn checkpoint_as_a_newer_version(
        path: &Path,
        foreign: &[(u8, u8, u8, &[u8])],
    ) -> Vec<SkippedEntry> {
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let prefix = read_prefix(&mut file, DATA_START_PAGE * PAGE_SIZE).unwrap();
        let (active_slot, active) = active_slot_of(&prefix);
        assert_eq!((active_slot, active.iteration), (0, 0));
        let active_runs = ImageReader::open(&file, active.root, None)
            .unwrap()
            .used_runs();
        let mut writer =
            CheckpointWriter::new(&file, PageAllocator::from_used(active_runs).unwrap(), None);
        writer.begin_section(SectionType::Catalog, 1).unwrap();
        writer.write_chunk(ChunkMeta::raw(), b"Alix").unwrap();
        for (section_type, kind, flags, bytes) in foreign {
            writer
                .write_foreign_chunk(*section_type, *kind, *flags, bytes)
                .unwrap();
        }
        let (root, _) = writer.finish().unwrap();
        let next = DbHeaderV3 {
            iteration: 1,
            root,
            ..DbHeaderV3::default()
        };
        write_page(&file, slot_offset(1), &next.encode()).unwrap();
        file.sync_all().unwrap();
        ImageReader::open(&file, root, None)
            .unwrap()
            .skipped()
            .to_vec()
    }

    /// A file a newer version checkpointed with an optional section this
    /// version does not know opens; the section's pages stay spared while its
    /// image is active, and the next checkpoint, which cannot write the
    /// section, drops it.
    #[test]
    fn a_file_with_an_unknown_optional_section_opens_and_its_next_checkpoint_drops_it() {
        let dir = test_dir();
        let path = dir.path().join("amsterdam.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        let skipped = checkpoint_as_a_newer_version(
            &path,
            &[(250, 0, ENTRY_SECTION_OPTIONAL, &[19u8; 9000])],
        );
        assert_eq!(skipped.len(), 1);
        let foreign = skipped[0];

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header().iteration, 1);
        manager
            .read_image(|image| {
                let catalog = image.section_source(SectionType::Catalog).unwrap();
                assert_eq!(&catalog.fetch(0)?[..], b"Alix");
                Ok(())
            })
            .unwrap();
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Alix".to_vec()));
        let with_foreign = manager.image_stats().unwrap();
        assert_eq!(
            with_foreign,
            ImageStats {
                chunks: 1,
                directory_blocks: 1,
                pages: 1 + 3 + 1
            },
            "the chunks count the known chunk; the pages count the skipped section's three"
        );

        checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 2).unwrap();
        drop(manager);
        let bytes = fs::read(&path).unwrap();
        let start = usize::try_from(foreign.offset).unwrap();
        assert_eq!(
            bytes.get(start..start + 9000),
            Some(&[19u8; 9000][..]),
            "the checkpoint wrote no page of the skipped section while its image was active"
        );

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(manager.active_header().iteration, 2);
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Alix".to_vec()));
        assert_eq!(
            manager.image_stats().unwrap().pages,
            with_foreign.pages - 3,
            "the skipped section was not written again"
        );
    }

    /// The open warns about each skipped section type and chunk kind once;
    /// reads of the image after it, and a checkpoint, do not warn again.
    #[test]
    fn each_skipped_section_type_and_kind_is_warned_about_once_at_open() {
        let dir = test_dir();
        let path = dir.path().join("berlin.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        let skipped = checkpoint_as_a_newer_version(
            &path,
            &[
                (250, 0, ENTRY_SECTION_OPTIONAL, b"Vincent"),
                (250, 0, ENTRY_SECTION_OPTIONAL, b"Jules"),
                (
                    SectionType::Catalog.to_u8(),
                    250,
                    ENTRY_CHUNK_OPTIONAL,
                    b"Mia",
                ),
            ],
        );
        assert_eq!(skipped.len(), 3, "three skipped entries, two pairs");
        // Every warning logged on this thread, whichever record logged it.
        WARNINGS_LOGGED.with_borrow_mut(Vec::clear);
        let logged = || WARNINGS_LOGGED.with_borrow(Clone::clone);
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        let warned = vec![(250, 0), (1, 250)];
        assert_eq!(logged(), warned, "the open warns about each pair once");
        for _ in 0..2 {
            manager
                .read_image(|image| {
                    let catalog = image.section_source(SectionType::Catalog).unwrap();
                    assert_eq!(&catalog.fetch(0)?[..], b"Alix");
                    Ok(())
                })
                .unwrap();
        }
        manager.image_stats().unwrap();
        assert_eq!(read(&manager, SectionType::Catalog), Some(b"Alix".to_vec()));
        assert_eq!(
            logged(),
            warned,
            "three read_image calls and image_stats warn about nothing again"
        );
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 2).unwrap();
        manager.image_stats().unwrap();
        assert_eq!(logged(), warned, "nor does a checkpoint or a read after it");
    }

    /// One warning per distinct section type and kind, in the order the
    /// directory lists them.
    #[test]
    fn each_skipped_section_type_and_kind_is_named_once() {
        let entry = |section_type, kind| SkippedEntry {
            section_type,
            kind,
            flags: ENTRY_SECTION_OPTIONAL,
            offset: 12_288,
            length: 19,
        };
        let image = [
            entry(250, 0),
            entry(250, 0),
            entry(2, 250),
            entry(250, 3),
            entry(2, 250),
        ];
        assert_eq!(
            skipped_kinds(&image),
            [(250, 0), (2, 250), (250, 3)],
            "a repeated pair is named once, a new kind of the same type again"
        );
        assert_eq!(
            skipped_kinds(&[]),
            Vec::<(u8, u8)>::new(),
            "no skipped entry, no warning"
        );
    }

    /// `read_image` on one thread and checkpoints on another take turns, and
    /// every read is served the image the active header names, whole. A
    /// deadlock between them fails the test after 60 seconds instead of
    /// hanging it.
    #[test]
    fn read_image_serves_the_active_image_while_checkpoints_run() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        /// Sets its flag when dropped, also when its thread panics.
        struct SetOnDrop(Arc<AtomicBool>);

        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        fn round(n: u64) -> [Fixed; 2] {
            let name = format!("Amsterdam {n}");
            [
                fixed(SectionType::Catalog, name.clone()),
                fixed(SectionType::LpgStore, name),
            ]
        }

        let dir = test_dir();
        let manager =
            Arc::new(GrafeoFileManager::create(dir.path().join("db.grafeo"), None).unwrap());
        checkpoint(&manager, &round(0), 0).unwrap();
        let checkpoints_done = Arc::new(AtomicBool::new(false));
        let (finished, finishes) = mpsc::channel();
        // Plain threads, not scoped ones: a scope joins its threads even while
        // it unwinds, so a deadlock would hang the test.
        let checkpoints = {
            let manager = Arc::clone(&manager);
            let done = SetOnDrop(Arc::clone(&checkpoints_done));
            let finished = finished.clone();
            std::thread::spawn(move || {
                let _done = done;
                for n in 1..=19 {
                    checkpoint(&manager, &round(n), n).unwrap();
                }
                finished.send(()).unwrap();
            })
        };
        let reads = {
            let manager = Arc::clone(&manager);
            std::thread::spawn(move || {
                let mut count = 0u32;
                // The reads go on for as long as the checkpoints do, so the
                // two overlap.
                while count < 88 || !checkpoints_done.load(Ordering::Acquire) {
                    manager
                        .read_image(|image| {
                            let catalog = image
                                .section_source(SectionType::Catalog)
                                .unwrap()
                                .fetch(0)?;
                            let store = image
                                .section_source(SectionType::LpgStore)
                                .unwrap()
                                .fetch(0)?;
                            let active = format!("Amsterdam {}", manager.active_header().epoch);
                            assert_eq!(
                                String::from_utf8_lossy(&catalog),
                                active,
                                "the image served is the active one"
                            );
                            assert_eq!(catalog, store, "both sections come from one image");
                            Ok(())
                        })
                        .unwrap();
                    count += 1;
                }
                finished.send(()).unwrap();
            })
        };
        for _ in 0..2 {
            match finishes.recv_timeout(Duration::from_secs(60)) {
                Ok(()) => {}
                // A thread panicked: its join below reports why.
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => panic!(
                    "read_image and write_checkpoint did not finish within 60 seconds: they \
                     deadlock"
                ),
            }
        }
        for thread in [checkpoints, reads] {
            if let Err(panic) = thread.join() {
                std::panic::resume_unwind(panic);
            }
        }
        assert_eq!(manager.active_header().epoch, 19);
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn read_image_on_an_encrypted_file_serves_the_plaintext() {
        let dir = test_dir();
        let path = dir.path().join("prague.grafeo");
        let manager = GrafeoFileManager::create(&path, key(3)).unwrap();
        checkpoint(
            &manager,
            &[fixed(SectionType::Catalog, "Mia lives in Prague")],
            1,
        )
        .unwrap();
        let served = |manager: &GrafeoFileManager| {
            manager
                .read_image(|image| image.section_source(SectionType::Catalog).unwrap().fetch(0))
                .unwrap()
        };
        assert_eq!(&served(&manager)[..], b"Mia lives in Prague");
        drop(manager);
        assert!(
            !fs::read(&path)
                .unwrap()
                .windows(6)
                .any(|window| window == b"Prague"),
            "the file holds no plaintext"
        );
        let reader = GrafeoFileManager::open_read_only(&path, key(3)).unwrap();
        assert_eq!(
            &served(&reader)[..],
            b"Mia lives in Prague",
            "a reopen decrypts with the key"
        );
    }

    #[test]
    fn a_0_5_file_must_be_migrated_first() {
        let dir = test_dir();
        let path = dir.path().join("closed.grafeo");
        fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../grafeo-engine/tests/fixtures/released/0.5.44/closed.grafeo"
            ),
            &path,
        )
        .unwrap();
        let before = fs::read(&path).unwrap();
        for read_only in [false, true] {
            let result = if read_only {
                GrafeoFileManager::open_read_only(&path, None)
            } else {
                GrafeoFileManager::open(&path, None)
            };
            let error = result.map(|_| ()).unwrap_err().to_string();
            assert!(
                error.contains("0.5") && error.contains("migrat"),
                "read-only {read_only}: {error}"
            );
        }
        assert_eq!(fs::read(&path).unwrap(), before, "the file is untouched");
    }

    /// Runs checkpoint B over image A once per crash point (in the order
    /// `write_checkpoint` reaches them), plus once to completion, and checks
    /// the file's bytes after each run: A's header slot is never written; B's
    /// header lands in the other slot, and only from the header write on;
    /// A's pages are intact until the trim (through `checkpoint:before_trim`;
    /// A stays the durable image through `checkpoint:after_header`, whose
    /// header is not yet synced); a reopen finds A before B's header write and
    /// B after it.
    ///
    /// `before_a` are checkpoints taken before A. Returns the file size after
    /// A and after the completed checkpoint B.
    ///
    /// In-process injection keeps every write in the page cache, so this
    /// checks the order of the writes, not their durability: a missing
    /// `sync_all` cannot be caught this way.
    #[cfg(feature = "testing-crash-injection")]
    fn crash_checkpoint_b_over_a(
        label: &str,
        before_a: &[&[Fixed]],
        image_a: &[Fixed],
        image_b: &[Fixed],
    ) -> (usize, usize) {
        use grafeo_common::testing::crash::{CrashResult, with_crash_at};

        const POINTS: [&str; 5] = [
            "checkpoint:after_chunks",
            "checkpoint:after_data_sync",
            "checkpoint:after_header",
            "checkpoint:read_back",
            "checkpoint:before_trim",
        ];
        let mut sizes = (0, 0);
        for crash_after in 1..=POINTS.len() + 1 {
            let point = POINTS.get(crash_after - 1).copied().unwrap_or("no crash");
            let what = format!("{label}, {point}");
            let dir = test_dir();
            let path = dir.path().join("db.grafeo");
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            for (epoch, image) in (1..).zip(before_a) {
                checkpoint(&manager, image, epoch).unwrap();
            }
            checkpoint(&manager, image_a, 19).unwrap();
            let a_bytes = file_bytes(&manager, &dir);
            let (a_slot, a_header) = active_slot_of(&a_bytes);
            assert_eq!(a_header, manager.active_header(), "{what}: A is active");
            let a_runs = image_runs(&a_bytes, a_header.root, &dir);

            let target = AssertUnwindSafe(&manager);
            let count = u64::try_from(crash_after).unwrap();
            let result = with_crash_at(count, move || checkpoint(*target, image_b, 88));
            match result {
                CrashResult::Crashed => assert!(crash_after <= POINTS.len(), "{what}"),
                CrashResult::Completed(outcome) => {
                    outcome.unwrap();
                    assert_eq!(
                        crash_after,
                        POINTS.len() + 1,
                        "{what}: a checkpoint has four points"
                    );
                }
                _ => unreachable!(),
            }
            drop(manager);

            let now = fs::read(&path).unwrap();
            assert!(
                slot_bytes(&now, a_slot) == slot_bytes(&a_bytes, a_slot),
                "{what}: A's header slot {a_slot} was written"
            );
            let b_slot = 1 - a_slot;
            let b_header_written = crash_after > 2;
            if b_header_written {
                let HeaderSlot::Valid(b_header) = DbHeaderV3::decode(slot_bytes(&now, b_slot))
                else {
                    panic!("{what}: B's header is not in slot {b_slot}");
                };
                assert_eq!(b_header.iteration, a_header.iteration + 1, "{what}");
            } else {
                assert!(
                    slot_bytes(&now, b_slot) == slot_bytes(&a_bytes, b_slot),
                    "{what}: slot {b_slot} was written before the header write"
                );
            }
            if crash_after <= 4 {
                assert_runs_unchanged(&now, &a_bytes, &a_runs, &what);
            }

            let reopened = GrafeoFileManager::open(&path, None).unwrap();
            if b_header_written {
                assert_eq!(
                    reopened.active_header().iteration,
                    a_header.iteration + 1,
                    "{what}"
                );
                assert_holds(&reopened, image_b, &what);
            } else {
                assert_eq!(reopened.active_header(), a_header, "{what}");
                assert_holds(&reopened, image_a, &what);
            }
            sizes = (a_bytes.len(), now.len());
        }
        sizes
    }

    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_checkpoint_never_overwrites_pages_the_active_header_reaches() {
        let image_a = [
            fixed(SectionType::Catalog, "Alix"),
            fixed(SectionType::LpgStore, vec![3u8; 9000]),
        ];
        let image_b = [
            fixed(SectionType::Catalog, "Gus"),
            fixed(SectionType::LpgStore, vec![19u8; 20_000]),
        ];
        crash_checkpoint_b_over_a("B larger than A", &[], &image_a, &image_b);
    }

    /// B fits in the gaps below A (the pages of the image before A), so the
    /// trim after B cuts A's pages: it must come after B's header.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_smaller_checkpoint_cuts_the_file_only_after_its_header() {
        let before_a = [fixed(SectionType::LpgStore, vec![88u8; 100 * 1024])];
        let image_a = [
            fixed(SectionType::Catalog, "Alix"),
            fixed(SectionType::LpgStore, vec![3u8; 9000]),
        ];
        let image_b = [
            fixed(SectionType::Catalog, "Gus"),
            fixed(SectionType::LpgStore, "Paris"),
        ];
        let (after_a, after_b) =
            crash_checkpoint_b_over_a("B smaller than A", &[&before_a], &image_a, &image_b);
        assert!(
            after_b < after_a,
            "B's trim cuts the file from {after_a} to {after_b} bytes, so A's last pages go"
        );
    }

    /// A checkpoint whose header may have reached the disk before it failed
    /// leaves two images that can be active: the next checkpoint of the same
    /// manager overwrites neither. A stays a possible durable image because
    /// B's header was never synced, and B because its header was written.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_checkpoint_after_a_failed_one_spares_both_images() {
        use grafeo_common::testing::crash::{CrashResult, with_crash_at};

        let dir = test_dir();
        let path = dir.path().join("db.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(
            &manager,
            &[fixed(SectionType::LpgStore, vec![3u8; 9000])],
            1,
        )
        .unwrap();
        let a_bytes = file_bytes(&manager, &dir);
        let (a_slot, a_header) = active_slot_of(&a_bytes);
        let a_runs = image_runs(&a_bytes, a_header.root, &dir);

        // B fails right after its header write (count 3: checkpoint:after_header).
        let target = AssertUnwindSafe(&manager);
        let image_b = [fixed(SectionType::LpgStore, vec![19u8; 9000])];
        let result = with_crash_at(3, move || checkpoint(*target, &image_b, 2));
        assert!(matches!(result, CrashResult::Crashed));

        // C fails after writing its chunks (count 1), before its header.
        let target = AssertUnwindSafe(&manager);
        let image_c = [fixed(SectionType::LpgStore, vec![88u8; 9000])];
        let result = with_crash_at(1, move || checkpoint(*target, &image_c, 3));
        assert!(matches!(result, CrashResult::Crashed));
        let copy = dir.path().join("after_c.grafeo");
        manager.copy_to(&copy).unwrap();
        let after_c = fs::read(&copy).unwrap();
        assert!(
            slot_bytes(&after_c, a_slot) == slot_bytes(&a_bytes, a_slot),
            "A's header slot was written"
        );
        assert_runs_unchanged(&after_c, &a_bytes, &a_runs, "after C");
        let reopened = GrafeoFileManager::open(&copy, None).unwrap();
        assert_eq!(
            read(&reopened, SectionType::LpgStore),
            Some(vec![19u8; 9000]),
            "B's header is on disk, so B is active and C did not write over it"
        );
        drop(reopened);

        // D completes, and is what the file holds from then on.
        checkpoint(&manager, &[fixed(SectionType::LpgStore, "Paris")], 4).unwrap();
        assert_eq!(
            read(&manager, SectionType::LpgStore),
            Some(b"Paris".to_vec())
        );
        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(
            read(&reopened, SectionType::LpgStore),
            Some(b"Paris".to_vec())
        );
    }

    /// An injected failure at each point of `write_checkpoint` before its
    /// header write returns an error naming it, as a real I/O error there
    /// would. The manager keeps serving the previous image (its header and
    /// its sections); a reopen finds the previous image; the next checkpoint
    /// of the same manager succeeds. (From the header write on, see
    /// `a_failure_before_the_header_sync_poisons_the_manager` and
    /// `a_failed_trim_after_the_header_sync_is_a_checkpoint_that_succeeded`.)
    ///
    /// The previous image (3 pages of data) ends after the pages the failing
    /// checkpoint's smaller image uses, so a trim before the failure would cut
    /// it off.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_failed_checkpoint_returns_an_error_and_the_next_one_succeeds() {
        use grafeo_common::testing::crash::with_failure_at;

        const POINTS: [&str; 2] = ["checkpoint:after_chunks", "checkpoint:after_data_sync"];
        let previous = vec![3u8; 9000];
        for (count, point) in (1..).zip(POINTS) {
            let dir = test_dir();
            let path = dir.path().join("db.grafeo");
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            checkpoint(&manager, &[fixed(SectionType::Catalog, "Alix")], 1).unwrap();
            checkpoint(
                &manager,
                &[fixed(SectionType::Catalog, previous.clone())],
                2,
            )
            .unwrap();

            let error = with_failure_at(count, || {
                checkpoint(&manager, &[fixed(SectionType::Catalog, "Gus")], 3)
            })
            .unwrap_err()
            .to_string();
            assert!(error.contains(point), "{point}: {error}");
            assert_eq!(
                manager.active_header().epoch,
                2,
                "{point}: the manager serves the previous image"
            );
            match raw_section(&manager, SectionType::Catalog) {
                Ok(Some(bytes)) => assert!(
                    bytes == previous,
                    "{point}: the manager reads {} bytes, not the previous image's section",
                    bytes.len()
                ),
                other => panic!(
                    "{point}: the manager no longer reads the previous image's section: {other:?}"
                ),
            }

            let copy = dir.path().join("copy.grafeo");
            manager.copy_to(&copy).unwrap();
            let found = read(
                &GrafeoFileManager::open(&copy, None).unwrap(),
                SectionType::Catalog,
            );
            assert!(
                found.as_ref() == Some(&previous),
                "{point}: a reopen finds the previous image, found {:?} bytes",
                found.as_ref().map(Vec::len)
            );

            checkpoint(&manager, &[fixed(SectionType::Catalog, "Vincent")], 4).unwrap();
            drop(manager);
            let reopened = GrafeoFileManager::open(&path, None).unwrap();
            assert_eq!(
                read(&reopened, SectionType::Catalog),
                Some(b"Vincent".to_vec()),
                "{point}: the checkpoint after the failed one"
            );
        }
    }

    /// Whether `error` is the typed outcome-unknown error (GRAFEO-S008).
    #[cfg(feature = "testing-crash-injection")]
    fn is_outcome_unknown(error: &Error) -> bool {
        matches!(error, Error::Storage(storage)
            if matches!(**storage, StorageError::CheckpointOutcomeUnknown(_)))
    }

    /// Fails a checkpoint of `image_b` over A (and the image before A, so the file is larger
    /// than B needs) at the failure point named `point`, found by sweeping the counts. Returns
    /// the manager, its directory and what the failed call returned.
    #[cfg(feature = "testing-crash-injection")]
    fn checkpoint_failing_at(
        point: &str,
        image_b: &[Fixed],
    ) -> (GrafeoFileManager, TempDir, Result<()>) {
        use grafeo_common::testing::crash::{fired_failure, with_failure_at};

        for count in 1..=16 {
            let dir = test_dir();
            let path = dir.path().join("db.grafeo");
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            checkpoint(
                &manager,
                &[fixed(SectionType::LpgStore, vec![88u8; 100 * 1024])],
                1,
            )
            .unwrap();
            checkpoint(
                &manager,
                &[fixed(SectionType::LpgStore, vec![3u8; 9000])],
                2,
            )
            .unwrap();
            let result = with_failure_at(count, || checkpoint(&manager, image_b, 3));
            if fired_failure().as_deref() == Some(point) {
                return (manager, dir, result);
            }
            assert!(fired_failure().is_some(), "no failure landed at {point}");
        }
        panic!("no failure landed at {point}")
    }

    /// A trim that fails once the new header is synced fails no checkpoint: the call returns
    /// Ok, the manager serves the new image from the new slot, and the next checkpoint writes
    /// the other slot and cuts the file to its image's end, as a run without the failure does.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_failed_trim_after_the_header_sync_is_a_checkpoint_that_succeeded() {
        let image_b = [fixed(SectionType::LpgStore, "Paris")];
        let image_c = [fixed(SectionType::LpgStore, "Amsterdam")];
        for point in ["checkpoint:before_trim", "checkpoint:trim"] {
            let (manager, dir, result) = checkpoint_failing_at(point, &image_b);
            result.unwrap_or_else(|error| panic!("{point}: {error}"));
            let bytes = file_bytes(&manager, &dir);
            let (slot_b, header_b) = active_slot_of(&bytes);
            assert_eq!(
                manager.active_header(),
                header_b,
                "{point}: the new image is active"
            );
            assert_eq!(header_b.epoch, 3, "{point}");
            assert_holds(&manager, &image_b, point);
            let untrimmed = bytes.len();

            checkpoint(&manager, &image_c, 4).unwrap();
            let bytes = file_bytes(&manager, &dir);
            let (slot_c, header_c) = active_slot_of(&bytes);
            assert_eq!(
                slot_c,
                1 - slot_b,
                "{point}: the next checkpoint writes the other slot"
            );
            assert_eq!(header_c.epoch, 4, "{point}");

            // The same checkpoints without the failure leave a file of the same length.
            let clean_dir = test_dir();
            let clean =
                GrafeoFileManager::create(clean_dir.path().join("db.grafeo"), None).unwrap();
            checkpoint(
                &clean,
                &[fixed(SectionType::LpgStore, vec![88u8; 100 * 1024])],
                1,
            )
            .unwrap();
            checkpoint(&clean, &[fixed(SectionType::LpgStore, vec![3u8; 9000])], 2).unwrap();
            checkpoint(&clean, &image_b, 3).unwrap();
            checkpoint(&clean, &image_c, 4).unwrap();
            let clean_length = file_bytes(&clean, &clean_dir).len();
            assert!(
                untrimmed > clean_length,
                "{point}: the failed trim left the old pages"
            );
            assert_eq!(
                bytes.len(),
                clean_length,
                "{point}: the next checkpoint cut the file to its image's end"
            );
            drop(manager);
            let reopened = GrafeoFileManager::open(dir.path().join("db.grafeo"), None).unwrap();
            assert_holds(&reopened, &image_c, point);
        }
    }

    /// A failure between the start of the header write and the header's sync leaves the
    /// outcome unknown: the call returns an I/O error saying so, the manager keeps serving the
    /// previous image and refuses every later checkpoint until a reopen, and the reopen finds
    /// one of the two images whole.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_failure_before_the_header_sync_poisons_the_manager() {
        let image_b = [fixed(SectionType::LpgStore, "Paris")];
        for point in ["checkpoint:after_header", "checkpoint:header_sync"] {
            let (manager, dir, result) = checkpoint_failing_at(point, &image_b);
            let error = result.expect_err(point);
            assert!(is_outcome_unknown(&error), "{point}: {error:?}");
            assert_eq!(error.error_code().as_str(), "GRAFEO-S008", "{point}");
            assert!(
                error.to_string().contains(point),
                "{point}: names the cause: {error}"
            );
            assert!(manager.outcome_unknown().is_some(), "{point}");
            assert_eq!(
                manager.active_header().epoch,
                2,
                "{point}: the previous image is served"
            );

            let refused = checkpoint(&manager, &[fixed(SectionType::LpgStore, "Rome")], 4)
                .expect_err("a later checkpoint is refused");
            assert!(is_outcome_unknown(&refused), "{point}: {refused:?}");
            assert!(
                refused.to_string().contains(point),
                "{point}: names the cause: {refused}"
            );
            assert!(manager.check_checkpoint_allowed().is_err(), "{point}");

            drop(manager);
            let reopened = GrafeoFileManager::open(dir.path().join("db.grafeo"), None).unwrap();
            let found = read(&reopened, SectionType::LpgStore);
            assert!(
                found.as_deref() == Some(&b"Paris"[..])
                    || found.as_deref() == Some(&[3u8; 9000][..]),
                "{point}: one of the two images, whole: {:?} bytes",
                found.as_ref().map(Vec::len)
            );
            checkpoint(&reopened, &[fixed(SectionType::LpgStore, "Rome")], 5).unwrap();
        }
    }

    /// An image that cannot be read back after its header's sync stops the checkpoint there
    /// (#713): the call returns S008 naming the read-back, the new image is active, the manager
    /// refuses every later checkpoint until a reopen and writes nothing more, and the reopen
    /// reads the new image.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn an_image_that_cannot_be_read_back_stops_the_checkpoint() {
        let point = "checkpoint:read_back";
        let (manager, dir, result) =
            checkpoint_failing_at(point, &[fixed(SectionType::LpgStore, "Paris")]);
        let path = dir.path().join("db.grafeo");
        let error = result.expect_err(point);
        assert!(is_outcome_unknown(&error), "{error:?}");
        assert_eq!(error.error_code().as_str(), "GRAFEO-S008");
        assert!(
            error.to_string().contains("read back") && error.to_string().contains(point),
            "names the read-back: {error}"
        );
        assert_eq!(manager.active_header().epoch, 3, "the new image is active");

        let length = std::fs::metadata(&path).unwrap().len();
        let refused = checkpoint(&manager, &[fixed(SectionType::LpgStore, "Rome")], 4)
            .expect_err("a later checkpoint is refused");
        assert!(is_outcome_unknown(&refused), "{refused:?}");
        assert!(
            refused.to_string().contains("read back"),
            "names the cause: {refused}"
        );
        assert_eq!(
            std::fs::metadata(&path).unwrap().len(),
            length,
            "the refused checkpoint wrote nothing"
        );

        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(
            read(&reopened, SectionType::LpgStore).as_deref(),
            Some(&b"Paris"[..]),
            "the reopen reads the new image"
        );
        checkpoint(&reopened, &[fixed(SectionType::LpgStore, "Rome")], 5).unwrap();
    }

    /// `create_with_id` writes the given id into the file header, and both
    /// kinds of open hand that id to the cipher chooser.
    #[test]
    fn create_with_id_keeps_the_id_and_opens_pass_it_to_the_cipher_chooser() {
        let dir = test_dir();
        let path = dir.path().join("gus.grafeo");
        let id = 0x0003_0019_0088_u128;
        let manager = GrafeoFileManager::create_with_id(&path, id, None).unwrap();
        assert_eq!(manager.database_id(), id);
        drop(manager);
        assert_eq!(
            FileHeaderV3::decode(&fs::read(&path).unwrap()[..PAGE_BYTES])
                .unwrap()
                .database_id,
            id,
            "the id is in the file header"
        );

        for read_only in [false, true] {
            let mut seen = Vec::new();
            let chooser = |database_id| {
                seen.push(database_id);
                None
            };
            let manager = if read_only {
                GrafeoFileManager::open_read_only_with_cipher_for(&path, chooser)
            } else {
                GrafeoFileManager::open_with_cipher_for(&path, chooser)
            }
            .unwrap();
            assert_eq!(manager.database_id(), id);
            drop(manager);
            assert_eq!(
                seen,
                vec![id],
                "read-only {read_only}: the chooser runs once, with the file's id"
            );
        }
    }

    /// A 0.5.x file is refused before a cipher is chosen for it.
    #[test]
    fn a_0_5_file_is_refused_before_a_cipher_is_chosen() {
        let dir = test_dir();
        let path = dir.path().join("old.grafeo");
        let mut old = vec![0u8; 3 * PAGE_BYTES];
        old[..4].copy_from_slice(&MAGIC);
        old[4] = 1;
        fs::write(&path, &old).unwrap();

        let mut chosen = false;
        let error = GrafeoFileManager::open_with_cipher_for(&path, |_| {
            chosen = true;
            None
        })
        .map(|_| ())
        .unwrap_err()
        .to_string();
        assert!(error.contains("must be migrated"), "{error}");
        assert!(!chosen, "no cipher is chosen for a 0.5.x file");
    }

    #[cfg(feature = "encryption")]
    fn key(byte: u8) -> Option<ChunkCipher> {
        Some(grafeo_common::encryption::PageEncryptor::new(&[byte; 32]))
    }

    /// The cipher derived from the database id reads the file it was created
    /// with; one derived from another id, no cipher, or a cipher for a plain
    /// file are refused as `open` refuses them.
    #[cfg(feature = "encryption")]
    #[test]
    fn the_cipher_chosen_for_the_database_id_reads_its_file() {
        let chain = grafeo_common::encryption::KeyChain::new([3; 32]);
        let derive = |id: u128| chain.encryptor_for("grafeo-container", &id.to_le_bytes());
        let dir = test_dir();
        let path = dir.path().join("amsterdam.grafeo");
        let id = 88_u128;
        let manager = GrafeoFileManager::create_with_id(&path, id, Some(derive(id))).unwrap();
        assert!(manager.file_header().encrypted);
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Mia")], 1).unwrap();
        drop(manager);

        for read_only in [false, true] {
            let open = |chooser: &dyn Fn(u128) -> Option<ChunkCipher>| {
                if read_only {
                    GrafeoFileManager::open_read_only_with_cipher_for(&path, chooser)
                } else {
                    GrafeoFileManager::open_with_cipher_for(&path, chooser)
                }
            };
            let manager = open(&|id| Some(derive(id))).unwrap();
            assert_eq!(read(&manager, SectionType::Catalog), Some(b"Mia".to_vec()));
            drop(manager);
            let error =
                |result: Result<GrafeoFileManager>| result.map(|_| ()).unwrap_err().to_string();
            let wrong = error(open(&|id| Some(derive(id + 1))));
            assert!(
                wrong.contains("wrong key"),
                "read-only {read_only}: {wrong}"
            );
            let missing = error(open(&|_| None));
            assert!(
                missing.contains("the database is encrypted and needs its key"),
                "read-only {read_only}: {missing}"
            );
        }

        let plain = dir.path().join("plain.grafeo");
        drop(GrafeoFileManager::create_with_id(&plain, id, None).unwrap());
        let error = GrafeoFileManager::open_with_cipher_for(&plain, |id| Some(derive(id)))
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("the database is not encrypted"), "{error}");
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn an_encrypted_database_round_trips() {
        let dir = test_dir();
        let path = dir.path().join("amsterdam.grafeo");
        let manager = GrafeoFileManager::create(&path, key(3)).unwrap();
        assert!(manager.file_header().encrypted);
        checkpoint(
            &manager,
            &[fixed(SectionType::Catalog, "Alix lives in Amsterdam")],
            1,
        )
        .unwrap();
        drop(manager);

        let bytes = fs::read(&path).unwrap();
        assert!(
            !bytes.windows(9).any(|window| window == b"Amsterdam"),
            "the plaintext is not in the file"
        );
        let manager = GrafeoFileManager::open(&path, key(3)).unwrap();
        assert_eq!(
            read(&manager, SectionType::Catalog),
            Some(b"Alix lives in Amsterdam".to_vec())
        );
        drop(manager);
        let reader = GrafeoFileManager::open_read_only(&path, key(3)).unwrap();
        assert_eq!(
            read(&reader, SectionType::Catalog),
            Some(b"Alix lives in Amsterdam".to_vec())
        );
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn a_missing_or_wrong_key_and_a_key_for_a_plain_database_are_refused() {
        let dir = test_dir();
        let checkpointed = dir.path().join("berlin.grafeo");
        let manager = GrafeoFileManager::create(&checkpointed, key(3)).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Gus")], 1).unwrap();
        drop(manager);
        let never_checkpointed = dir.path().join("paris.grafeo");
        drop(GrafeoFileManager::create(&never_checkpointed, key(3)).unwrap());
        let plain = dir.path().join("prague.grafeo");
        drop(GrafeoFileManager::create(&plain, None).unwrap());

        let cases: [(&Path, Option<u8>, &str); 5] = [
            (
                &checkpointed,
                None,
                "the database is encrypted and needs its key",
            ),
            (&checkpointed, Some(19), "wrong key"),
            (
                &never_checkpointed,
                None,
                "the database is encrypted and needs its key",
            ),
            (&never_checkpointed, Some(19), "wrong key"),
            (&plain, Some(3), "the database is not encrypted"),
        ];
        for (path, key_byte, expected) in cases {
            let before = fs::read(path).unwrap();
            for read_only in [false, true] {
                let cipher = key_byte.and_then(key);
                let result = if read_only {
                    GrafeoFileManager::open_read_only(path, cipher)
                } else {
                    GrafeoFileManager::open(path, cipher)
                };
                let error = result.map(|_| ()).unwrap_err().to_string();
                assert!(
                    error.contains(expected),
                    "{} with key {key_byte:?}, read-only {read_only}: {error}",
                    path.display()
                );
            }
            assert_eq!(
                fs::read(path).unwrap(),
                before,
                "{} is untouched",
                path.display()
            );
        }
    }

    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_crash_during_create_leaves_no_database_and_a_later_create_succeeds() {
        use grafeo_common::testing::crash::{CrashResult, with_crash_at};

        let dir = test_dir();
        let path = dir.path().join("gus.grafeo");
        let creating = creating_path(&path);
        let target = path.clone();
        let result = with_crash_at(1, move || {
            GrafeoFileManager::create(&target, None).map(|_| ())
        });
        assert!(
            matches!(result, CrashResult::Crashed),
            "create reaches create:after_write"
        );
        assert!(
            !path.exists(),
            "the database path never holds a partial file"
        );
        assert!(
            creating.exists(),
            "the partial file is left under its own name"
        );

        let manager = GrafeoFileManager::create(&path, None).unwrap();
        assert!(!creating.exists(), "the leftover is gone");
        assert_eq!(manager.active_header().iteration, 0);
        drop(manager);
        assert_eq!(
            GrafeoFileManager::open(&path, None)
                .unwrap()
                .active_header()
                .iteration,
            0
        );
    }

    #[test]
    fn create_replaces_a_leftover_partial_file() {
        let dir = test_dir();
        let path = dir.path().join("jules.grafeo");
        let creating = creating_path(&path);
        fs::write(&creating, vec![3u8; 3 * 4096 + 19]).unwrap();
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        assert!(!creating.exists());
        assert_eq!(
            manager.file_size().unwrap(),
            4 * 4096,
            "nothing of the leftover remains"
        );
        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(read(&reopened, SectionType::Catalog), None);
    }

    #[test]
    fn create_leaves_a_create_in_progress_elsewhere_alone() {
        let dir = test_dir();
        let path = dir.path().join("vincent.grafeo");
        let creating = creating_path(&path);
        fs::write(&creating, b"Vincent is creating this").unwrap();
        let holder = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&creating)
            .unwrap();
        holder.try_lock_exclusive().unwrap();
        let error = GrafeoFileManager::create(&path, None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("locked"), "{error}");
        drop(holder);
        assert!(!path.exists());
        assert_eq!(fs::read(&creating).unwrap(), b"Vincent is creating this");
    }

    #[test]
    fn create_fails_if_the_file_exists() {
        let dir = test_dir();
        let path = dir.path().join("test.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        assert!(GrafeoFileManager::create(&path, None).is_err());
    }

    /// A create refuses any entry at the path, also one `Path::exists` does
    /// not see: a dangling symbolic link is left as it is, and nothing is
    /// created at its target.
    #[test]
    fn create_refuses_a_dangling_symlink_at_the_path() {
        let dir = test_dir();
        let path = dir.path().join("mia.grafeo");
        let target = dir.path().join("nowhere.grafeo");
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&target, &path);
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&target, &path);
        #[cfg(not(any(unix, windows)))]
        let linked: std::io::Result<()> = Err(std::io::Error::other("no symbolic links"));
        if let Err(error) = linked {
            // Windows creates symbolic links only with the privilege to (or in
            // developer mode).
            eprintln!("skipped: this platform or user cannot create a symbolic link: {error}");
            return;
        }
        assert!(!path.exists(), "Path::exists does not see a dangling link");

        let error = GrafeoFileManager::create(&path, None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("already exists"), "{error}");
        assert!(
            fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink(),
            "the link is left as it was"
        );
        assert!(!target.exists(), "nothing is created at the link's target");
        assert!(
            !creating_path(&path).exists(),
            "the refused create leaves no partial file"
        );
    }

    #[test]
    fn open_fails_if_the_file_does_not_exist() {
        let dir = test_dir();
        let path = dir.path().join("beatrix_missing.grafeo");
        assert!(GrafeoFileManager::open(&path, None).is_err());
        assert!(GrafeoFileManager::open_read_only(&path, None).is_err());
    }

    #[test]
    fn the_exclusive_lock_prevents_a_second_read_write_open() {
        let dir = test_dir();
        let path = dir.path().join("locked.grafeo");
        let _manager = GrafeoFileManager::create(&path, None).unwrap();
        let error = GrafeoFileManager::open(&path, None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("locked"), "{error}");
    }

    #[test]
    fn a_read_only_open_refuses_a_read_write_open() {
        let dir = test_dir();
        let path = dir.path().join("reader_blocks_writer.grafeo");
        GrafeoFileManager::create(&path, None)
            .unwrap()
            .close()
            .unwrap();
        let _reader = GrafeoFileManager::open_read_only(&path, None).unwrap();
        let error = GrafeoFileManager::open(&path, None)
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(error.contains("already open in this process"), "{error}");
    }

    #[test]
    fn read_only_opens_coexist() {
        let dir = test_dir();
        let path = dir.path().join("coexist.grafeo");
        {
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            checkpoint(&manager, &[fixed(SectionType::Catalog, "Mia")], 1).unwrap();
            manager.close().unwrap();
        }
        let first = GrafeoFileManager::open_read_only(&path, None).unwrap();
        let second = GrafeoFileManager::open_read_only(&path, None).unwrap();
        assert!(first.is_read_only() && second.is_read_only());
        assert_eq!(read(&first, SectionType::Catalog), Some(b"Mia".to_vec()));
        assert_eq!(read(&second, SectionType::Catalog), Some(b"Mia".to_vec()));
        assert_eq!(first.active_header().iteration, 1);
    }

    #[test]
    fn a_read_only_manager_refuses_a_checkpoint() {
        let dir = test_dir();
        let path = dir.path().join("ro_write.grafeo");
        GrafeoFileManager::create(&path, None)
            .unwrap()
            .close()
            .unwrap();
        let reader = GrafeoFileManager::open_read_only(&path, None).unwrap();
        let before = fs::read(&path).unwrap();
        let error = checkpoint(&reader, &[fixed(SectionType::Catalog, "nope")], 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("read-only"), "{error}");
        assert_eq!(fs::read(&path).unwrap(), before);
    }

    #[test]
    fn lock_released_after_close() {
        let dir = test_dir();
        let path = dir.path().join("lockclose.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "data")], 1).unwrap();
        manager.close().unwrap();
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(
            read(&reopened, SectionType::Catalog),
            Some(b"data".to_vec())
        );
    }

    #[test]
    fn lock_released_on_drop() {
        let dir = test_dir();
        let path = dir.path().join("lockdrop.grafeo");
        drop(GrafeoFileManager::create(&path, None).unwrap());
        let _reopened = GrafeoFileManager::open(&path, None).unwrap();
    }

    #[test]
    fn sidecar_wal_path_computation() {
        let dir = test_dir();
        let path = dir.path().join("mydb.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        assert_eq!(
            manager
                .sidecar_wal_path()
                .file_name()
                .unwrap()
                .to_str()
                .unwrap(),
            "mydb.grafeo.wal"
        );
        assert!(!manager.has_sidecar_wal());
    }

    #[test]
    fn sidecar_wal_detect_and_remove() {
        let dir = test_dir();
        let path = dir.path().join("test.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        assert!(!manager.has_sidecar_wal());
        fs::create_dir_all(manager.sidecar_wal_path()).unwrap();
        assert!(manager.has_sidecar_wal());
        manager.remove_sidecar_wal().unwrap();
        assert!(!manager.has_sidecar_wal());
        manager.remove_sidecar_wal().unwrap();
        assert!(
            !manager.has_sidecar_wal(),
            "removing an absent sidecar is a no-op"
        );
    }

    #[test]
    fn file_size_grows_with_data() {
        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("test.grafeo"), None).unwrap();
        let empty_size = manager.file_size().unwrap();
        checkpoint(
            &manager,
            &[fixed(SectionType::LpgStore, vec![0xAB; 100_000])],
            1,
        )
        .unwrap();
        let full_size = manager.file_size().unwrap();
        assert!(
            full_size >= empty_size + 100_000,
            "{empty_size} then {full_size}"
        );
        assert!(
            full_size.is_multiple_of(PAGE_SIZE),
            "the file ends on a page"
        );
    }

    #[test]
    fn path_returns_the_database_file_path() {
        let dir = test_dir();
        let path = dir.path().join("alix.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        assert_eq!(manager.path(), path);
    }

    #[test]
    fn sync_succeeds_for_writable_and_read_only_managers() {
        let dir = test_dir();
        let path = dir.path().join("vincent.grafeo");
        {
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            checkpoint(&manager, &[fixed(SectionType::Catalog, "sync")], 1).unwrap();
            manager.sync().unwrap();
            manager.close().unwrap();
        }
        let reader = GrafeoFileManager::open_read_only(&path, None).unwrap();
        reader.sync().unwrap();
        reader.close().unwrap();
    }

    #[test]
    fn copy_to_produces_an_identical_database() {
        let dir = test_dir();
        let src = dir.path().join("copy_src.grafeo");
        let dest = dir.path().join("copy_dest.grafeo");
        let manager = GrafeoFileManager::create(&src, None).unwrap();
        checkpoint(
            &manager,
            &[fixed(SectionType::Catalog, "copy test payload")],
            5,
        )
        .unwrap();
        let bytes = manager.copy_to(&dest).unwrap();
        assert_eq!(bytes, manager.file_size().unwrap());
        assert_eq!(
            read(&manager, SectionType::Catalog),
            Some(b"copy test payload".to_vec()),
            "the original is still usable"
        );
        let database_id = manager.database_id();
        manager.close().unwrap();

        let copy = GrafeoFileManager::open(&dest, None).unwrap();
        assert_eq!(
            read(&copy, SectionType::Catalog),
            Some(b"copy test payload".to_vec())
        );
        assert_eq!(copy.active_header().epoch, 5);
        assert_eq!(copy.database_id(), database_id);
    }

    #[test]
    fn copy_to_from_a_read_only_manager() {
        let dir = test_dir();
        let src = dir.path().join("ro_copy_src.grafeo");
        let dest = dir.path().join("ro_copy_dest.grafeo");
        {
            let manager = GrafeoFileManager::create(&src, None).unwrap();
            checkpoint(
                &manager,
                &[fixed(SectionType::Catalog, "read-only copy")],
                7,
            )
            .unwrap();
            manager.close().unwrap();
        }
        let reader = GrafeoFileManager::open_read_only(&src, None).unwrap();
        assert!(reader.copy_to(&dest).unwrap() > 0);
        let copy = GrafeoFileManager::open(&dest, None).unwrap();
        assert_eq!(
            read(&copy, SectionType::Catalog),
            Some(b"read-only copy".to_vec())
        );
    }

    /// A section of column chunks that reuses those of the image it
    /// follows whose column is in `reuse` (and that image holds), and writes
    /// the others: `(column, bytes)` each.
    struct Reusing {
        version: u8,
        chunks: Vec<(u32, &'static [u8])>,
        reuse: Vec<u32>,
    }

    impl Section for Reusing {
        fn section_type(&self) -> SectionType {
            SectionType::LpgStore
        }

        fn version(&self) -> u8 {
            self.version
        }

        fn serialize(&self) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }

        fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
            Ok(())
        }

        fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
            let previous: Vec<ChunkMeta> = sink
                .previous()
                .map_or_default(|(_, source)| source.chunks().to_vec());
            for (column, bytes) in &self.chunks {
                let meta = ChunkMeta::column(0, *column, 0, 1, 0);
                match previous.iter().position(|old| *old == meta) {
                    Some(index) if self.reuse.contains(column) => sink.reuse_chunk(index)?,
                    _ => sink.write_chunk(meta, bytes)?,
                }
            }
            Ok(())
        }

        fn read_from(&mut self, _source: &dyn SectionSource) -> Result<()> {
            Ok(())
        }

        fn is_dirty(&self) -> bool {
            true
        }

        fn mark_clean(&self) {}

        fn memory_usage(&self) -> usize {
            0
        }
    }

    /// A section that reuses chunk 7 of the image it follows.
    struct OutOfRange;

    impl Section for OutOfRange {
        fn section_type(&self) -> SectionType {
            SectionType::LpgStore
        }

        fn version(&self) -> u8 {
            3
        }

        fn serialize(&self) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }

        fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
            Ok(())
        }

        fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
            sink.reuse_chunk(7)
        }

        fn read_from(&mut self, _source: &dyn SectionSource) -> Result<()> {
            Ok(())
        }

        fn is_dirty(&self) -> bool {
            true
        }

        fn mark_clean(&self) {}

        fn memory_usage(&self) -> usize {
            0
        }
    }

    /// The column, bytes and offset of each chunk of the LPG section of the
    /// active image.
    fn stored_chunks(manager: &GrafeoFileManager) -> Vec<(u32, Vec<u8>, u64)> {
        manager
            .with_active_reader(|reader| {
                let section = reader.section(SectionType::LpgStore).unwrap();
                Ok((0..section.chunks().len())
                    .map(|index| {
                        (
                            section.chunks()[index].column_id,
                            section.fetch(index).unwrap().to_vec(),
                            section.entry(index).unwrap().offset,
                        )
                    })
                    .collect())
            })
            .unwrap()
    }

    fn write(manager: &GrafeoFileManager, section: &Reusing) -> Result<CheckpointStats> {
        manager.write_checkpoint(&[section as &dyn Section], &header(3))
    }

    /// A checkpoint that reuses chunks of the active image points at their
    /// pages: they are not written again, the image reads them, a reopen
    /// reads them, and the pages stay in use as long as an image uses them.
    #[test]
    fn a_reused_chunk_keeps_its_pages_and_reads_back() {
        let dir = test_dir();
        let path = dir.path().join("reuse.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let first = write(
            &manager,
            &Reusing {
                version: 4,
                chunks: vec![(1, b"Alix"), (2, b"Gus")],
                reuse: vec![1, 2],
            },
        )
        .unwrap();
        assert_eq!((first.chunks_written, first.chunks_reused), (2, 0));
        let before = stored_chunks(&manager);
        let image = manager.active_image();

        let second = write(
            &manager,
            &Reusing {
                version: 4,
                chunks: vec![(1, b"Alix"), (2, b"Vincent")],
                reuse: vec![1],
            },
        )
        .unwrap();
        assert_eq!(
            (second.chunks_written, second.chunks_reused),
            (1, 1),
            "Gus's chunk is replaced, Alix's reused"
        );
        assert_eq!(second.bytes_reused, before[0].1.len() as u64);
        assert_eq!(
            manager.active_image(),
            ImageId {
                iteration: image.iteration + 1,
                ..image
            }
        );
        let after = stored_chunks(&manager);
        assert_eq!(after[0], before[0], "the same bytes at the same offset");
        assert_eq!(after[1].1, b"Vincent");
        assert_eq!(manager.last_checkpoint_stats(), Some(second));

        // Every chunk reused: nothing written, and the file keeps its size.
        let size = manager.file_size().unwrap();
        let third = write(
            &manager,
            &Reusing {
                version: 4,
                chunks: vec![(1, b"Alix"), (2, b"Vincent")],
                reuse: vec![1, 2],
            },
        )
        .unwrap();
        assert_eq!((third.chunks_written, third.chunks_reused), (0, 2));
        assert!(
            manager.file_size().unwrap() <= size + PAGE_SIZE,
            "a new directory block at most"
        );
        assert_eq!(stored_chunks(&manager), after);
        drop(manager);

        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(stored_chunks(&reopened), after, "the reopen reads them");
    }

    /// A chunk can be reused only from a section of the same version, and
    /// only one the image holds; a refused checkpoint leaves the image.
    #[test]
    fn a_reuse_across_versions_or_out_of_range_is_refused() {
        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("refused.grafeo"), None).unwrap();
        write(
            &manager,
            &Reusing {
                version: 3,
                chunks: vec![(1, b"Mia")],
                reuse: vec![],
            },
        )
        .unwrap();
        let before = stored_chunks(&manager);
        let error = write(
            &manager,
            &Reusing {
                version: 4,
                chunks: vec![(1, b"Mia")],
                reuse: vec![1],
            },
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("version 3"), "{error}");
        assert_eq!(stored_chunks(&manager), before);

        let error = manager
            .write_checkpoint(&[&OutOfRange], &header(4))
            .unwrap_err()
            .to_string();
        assert!(error.contains("no chunk 7"), "{error}");
        assert_eq!(stored_chunks(&manager), before);
    }

    /// An encrypted chunk reused at its offset still decrypts: its
    /// associated data names its section and place, not its offset.
    #[cfg(feature = "encryption")]
    #[test]
    fn a_reused_encrypted_chunk_decrypts_after_a_reopen() {
        let dir = test_dir();
        let path = dir.path().join("encrypted-reuse.grafeo");
        let manager = GrafeoFileManager::create(&path, key(7)).unwrap();
        for reuse in [vec![], vec![1]] {
            write(
                &manager,
                &Reusing {
                    version: 4,
                    chunks: vec![(1, b"Butch"), (2, b"Hans")],
                    reuse,
                },
            )
            .unwrap();
        }
        assert_eq!(manager.last_checkpoint_stats().unwrap().chunks_reused, 1);
        drop(manager);
        let reopened = GrafeoFileManager::open(&path, key(7)).unwrap();
        let chunks = stored_chunks(&reopened);
        assert_eq!(chunks[0].1, b"Butch");
        assert_eq!(chunks[1].1, b"Hans");
    }

    /// A checkpoint that reused chunks and failed once its header was
    /// written leaves pages both images use. The manager takes no more
    /// checkpoints; the file the failure left opens with the new image whole,
    /// and the next checkpoint after a reopen reuses its chunks and writes.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_failed_checkpoint_that_reused_chunks_leaves_the_next_one_working() {
        use grafeo_common::testing::crash::with_failure_at;

        let dir = test_dir();
        let path = dir.path().join("failed-reuse.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        write(
            &manager,
            &Reusing {
                version: 4,
                chunks: vec![(1, b"Alix"), (2, b"Gus")],
                reuse: vec![],
            },
        )
        .unwrap();
        let failed = Reusing {
            version: 4,
            chunks: vec![(1, b"Alix"), (2, b"Vincent")],
            reuse: vec![1],
        };
        // The third failure point of a checkpoint: after its header.
        let error = with_failure_at(3, || write(&manager, &failed))
            .unwrap_err()
            .to_string();
        assert!(error.contains("checkpoint:after_header"), "{error}");
        let left = dir.path().join("left.grafeo");
        manager.copy_to(&left).unwrap();
        assert!(
            write(&manager, &failed).is_err(),
            "the manager takes no more checkpoints"
        );
        drop(manager);
        let manager = GrafeoFileManager::open(&path, None).unwrap();
        let next = write(
            &manager,
            &Reusing {
                version: 4,
                chunks: vec![(1, b"Alix"), (2, b"Mia")],
                reuse: vec![1],
            },
        )
        .unwrap();
        assert_eq!((next.chunks_written, next.chunks_reused), (1, 1));
        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        let chunks = stored_chunks(&reopened);
        assert_eq!(
            (chunks[0].1.as_slice(), chunks[1].1.as_slice()),
            (&b"Alix"[..], &b"Mia"[..])
        );
        let failure = GrafeoFileManager::open(&left, None).unwrap();
        let chunks = stored_chunks(&failure);
        assert_eq!(
            (chunks[0].1.as_slice(), chunks[1].1.as_slice()),
            (&b"Alix"[..], &b"Vincent"[..]),
            "the header the failure wrote names a whole image"
        );
    }

    /// A section of chunks of `size` bytes each, reusing those the image it
    /// follows holds: (column, fill byte) per chunk.
    struct Sized {
        size: usize,
        chunks: Vec<(u32, u8)>,
    }

    impl Section for Sized {
        fn section_type(&self) -> SectionType {
            SectionType::LpgStore
        }

        fn version(&self) -> u8 {
            4
        }

        fn serialize(&self) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }

        fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
            Ok(())
        }

        fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
            let previous: Vec<ChunkMeta> = sink
                .previous()
                .map_or_default(|(_, source)| source.chunks().to_vec());
            for (column, fill) in &self.chunks {
                let meta = ChunkMeta::column(0, *column, 0, 1, *fill);
                match previous.iter().position(|old| *old == meta) {
                    Some(index) => sink.reuse_chunk(index)?,
                    None => sink.write_chunk(meta, &vec![*fill; self.size])?,
                }
            }
            Ok(())
        }

        fn read_from(&mut self, _source: &dyn SectionSource) -> Result<()> {
            Ok(())
        }

        fn is_dirty(&self) -> bool {
            true
        }

        fn mark_clean(&self) {}

        fn memory_usage(&self) -> usize {
            0
        }
    }

    /// A checkpoint that moves chunks down takes those past the live size,
    /// whatever is free, and no other: moving one before it would not shorten
    /// the file. An ordinary one moves the same from half free on, and none
    /// below.
    #[test]
    fn only_reused_chunks_past_the_live_size_move_down() {
        let dir = test_dir();
        let path = dir.path().join("quarter.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let checkpoint = |chunks: &[(u32, u8)], reused: ReusedChunks| {
            let section = Sized {
                size: 3 * 4096,
                chunks: chunks.to_vec(),
            };
            let stats = manager
                .write_checkpoint_releasing(
                    &[&section as &dyn Section],
                    1,
                    || {},
                    |_| Ok(()),
                    &header(3),
                    reused,
                )
                .unwrap();
            (
                stats.chunks_written,
                stats.chunks_reused,
                stats.chunks_moved,
            )
        };
        let mut chunks: Vec<(u32, u8)> = (0..8).map(|column| (column, 1)).collect();
        checkpoint(&chunks, ReusedChunks::InPlace);
        let dense = manager.file_size().unwrap();

        // Written anew, they lie past the live size: they move into the pages
        // of those they replaced, and the others stay.
        for (count, fill) in [(3, 2), (1, 3)] {
            for (_, now) in &mut chunks[..count] {
                *now = fill;
            }
            assert_eq!(
                checkpoint(&chunks, ReusedChunks::InPlace),
                (count, 8 - count, 0)
            );
            assert!(manager.file_size().unwrap() > dense);
            assert_eq!(checkpoint(&chunks, ReusedChunks::MovedDown), (0, 8, count));
            assert!(manager.file_size().unwrap() <= dense, "as long as a copy");
            assert_eq!(
                checkpoint(&chunks, ReusedChunks::MovedDown),
                (0, 8, 0),
                "dense"
            );
        }

        // All of them: half is free, and an ordinary checkpoint moves them.
        for (_, fill) in &mut chunks {
            *fill = 4;
        }
        assert_eq!(checkpoint(&chunks, ReusedChunks::InPlace), (8, 0, 0));
        assert_eq!(checkpoint(&chunks, ReusedChunks::InPlace), (0, 8, 8));
        assert!(manager.file_size().unwrap() <= dense, "as long as a copy");

        // Six: less than half is free, and it moves none.
        for (_, fill) in &mut chunks[..6] {
            *fill = 5;
        }
        assert_eq!(checkpoint(&chunks, ReusedChunks::InPlace), (6, 2, 0));
        let sparse = manager.file_size().unwrap();
        assert_eq!(checkpoint(&chunks, ReusedChunks::InPlace), (0, 8, 0));
        assert_eq!(manager.file_size().unwrap(), sparse);

        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        let read: Vec<(u32, Vec<u8>)> = stored_chunks(&reopened)
            .into_iter()
            .map(|(column, bytes, _)| (column, bytes))
            .collect();
        let expected: Vec<(u32, Vec<u8>)> = chunks
            .iter()
            .map(|(column, fill)| (*column, vec![*fill; 3 * 4096]))
            .collect();
        assert_eq!(read, expected);
    }

    /// A packing checkpoint moves every chunk behind the dense start of the
    /// file to it when they fit there, else past the end, so the next one
    /// finds the room. The chunks at the dense start stay.
    #[test]
    fn packing_checkpoints_leave_the_file_dense_after_at_most_two() {
        let dir = test_dir();
        let path = dir.path().join("packed.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let checkpoint = |chunks: &[(u32, u8)], reused: ReusedChunks| {
            let section = Sized {
                size: 3 * 4096,
                chunks: chunks.to_vec(),
            };
            let stats = manager
                .write_checkpoint_releasing(
                    &[&section as &dyn Section],
                    1,
                    || {},
                    |_| Ok(()),
                    &header(3),
                    reused,
                )
                .unwrap();
            (stats.chunks_written, stats.chunks_moved)
        };
        let columns = |count: u32, fill: u8| -> Vec<(u32, u8)> {
            (0..count).map(|column| (column, fill)).collect()
        };
        checkpoint(&columns(40, 1), ReusedChunks::InPlace);
        let dense = manager.file_size().unwrap();

        // Written anew as large as before: one is enough.
        let same = columns(40, 2);
        assert_eq!(checkpoint(&same, ReusedChunks::InPlace), (40, 0));
        assert_eq!(manager.image_pages(), (121, 121));
        // The directory it follows lies before them, in the first page.
        assert_eq!(checkpoint(&same, ReusedChunks::Packed), (0, 40));
        assert_eq!(manager.image_pages(), (121, 1));
        assert_eq!(manager.file_size().unwrap(), dense);
        assert_eq!(checkpoint(&same, ReusedChunks::Packed), (0, 0), "dense");

        // One chunk more does not fit into the pages of the forty.
        let larger = columns(41, 3);
        assert_eq!(checkpoint(&larger, ReusedChunks::InPlace), (41, 0));
        assert_eq!(checkpoint(&larger, ReusedChunks::Packed), (0, 41));
        assert_eq!(checkpoint(&larger, ReusedChunks::Packed), (0, 41));
        assert_eq!(manager.image_pages(), (124, 0));

        // The four before the first change stay.
        let mut changed = larger;
        for (_, fill) in &mut changed[4..6] {
            *fill = 4;
        }
        assert_eq!(checkpoint(&changed, ReusedChunks::InPlace), (2, 0));
        for _ in 0..2 {
            assert_eq!(checkpoint(&changed, ReusedChunks::Packed), (0, 37));
        }
        assert_eq!(manager.image_pages(), (124, 0));

        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        for ((column, bytes, _), (expected, fill)) in
            stored_chunks(&reopened).into_iter().zip(&changed)
        {
            assert_eq!((column, bytes), (*expected, vec![*fill; 3 * 4096]));
        }
    }

    /// A chunk left alone past a large free run moves into it, and the file
    /// shrinks; the moved chunk reads back, also after a reopen. Once the file
    /// is dense, it stays.
    #[test]
    fn a_reused_chunk_moves_down_once_the_file_is_mostly_free() {
        let dir = test_dir();
        let path = dir.path().join("shrink.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let checkpoint = |section: &Sized| {
            manager
                .write_checkpoint(&[section as &dyn Section], &header(3))
                .unwrap()
        };
        // Ten chunks of three pages each.
        let many: Vec<(u32, u8)> = (0..10).map(|column| (column, 1)).collect();
        checkpoint(&Sized {
            size: 3 * 4096,
            chunks: many,
        });
        let large = manager.file_size().unwrap();
        // One chunk of the ten stays, written anew past the image.
        let kept = Sized {
            size: 3 * 4096,
            chunks: vec![(42, 7)],
        };
        let first = checkpoint(&kept);
        assert_eq!(first.chunks_written, 1);
        assert!(
            manager.file_size().unwrap() >= large,
            "written past the image"
        );
        // Nothing changed: the chunk is reused, and moves into the free pages
        // near the start, so the file is cut after it.
        let second = checkpoint(&kept);
        assert_eq!(
            (
                second.chunks_reused,
                second.chunks_moved,
                second.chunks_written
            ),
            (1, 1, 0)
        );
        let small = manager.file_size().unwrap();
        assert!(small * 3 < large, "the file shrank from {large} to {small}");
        // Now dense: reused chunks stay.
        let third = checkpoint(&kept);
        assert_eq!((third.chunks_reused, third.chunks_moved), (1, 0));
        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        let chunks = stored_chunks(&reopened);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].1, vec![7u8; 3 * 4096]);
    }

    /// A damaged chunk does not stop a checkpoint that moves chunks: it stays where it is, and every
    /// read of it fails its checksum as before, while the others move and read back. The next
    /// checkpoint leaves it there too.
    #[test]
    fn a_damaged_chunk_stays_where_it_is_when_others_move_down() {
        let dir = test_dir();
        let path = dir.path().join("shrink.grafeo");
        let size = 3 * 4096;
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let checkpoint = |manager: &GrafeoFileManager, chunks: &[(u32, u8)]| {
            let chunks = chunks.to_vec();
            let section = Sized { size, chunks };
            manager
                .write_checkpoint(&[&section as &dyn Section], &header(3))
                .unwrap()
        };
        // Ten chunks, then two others past them.
        let many: Vec<(u32, u8)> = (0..10).map(|column| (column, 1)).collect();
        checkpoint(&manager, &many);
        let kept = [(42, 7), (43, 8)];
        checkpoint(&manager, &kept);
        drop(manager);
        let place = |fill: u8| {
            let bytes = std::fs::read(&path).unwrap();
            let chunk = vec![fill; size];
            bytes.windows(size).rposition(|window| window == chunk)
        };
        let damaged = place(7).expect("the first of the two");
        let sound = place(8).expect("the second of the two");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[damaged + 5] ^= 0xFF;
        std::fs::write(&path, bytes).unwrap();

        let manager = GrafeoFileManager::open(&path, None).unwrap();
        for moved in [1, 0] {
            let stats = checkpoint(&manager, &kept);
            assert_eq!(
                (stats.chunks_reused, stats.chunks_moved),
                (2, moved),
                "the sound one moves once"
            );
        }
        drop(manager);
        assert!(place(8).expect("the sound one") < sound, "it moved");
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        reopened
            .read_image(|image| {
                let source = image.section_source(SectionType::LpgStore).unwrap();
                let error = source.fetch(0).unwrap_err();
                let Error::Corruption(corruption) = &error else {
                    panic!("a corruption, not {error:?}")
                };
                let offset = u64::try_from(damaged).unwrap();
                assert_eq!(corruption.offset, Some(offset), "where it was: {error}");
                assert_eq!(source.fetch(1).unwrap(), vec![8u8; size]);
                Ok(())
            })
            .unwrap();
    }

    /// A chunk that cannot be read for its move is not a damaged one: the checkpoint fails with the
    /// I/O error and keeps the image it followed, and the next one moves the chunk.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_failed_read_of_a_chunk_to_move_fails_the_checkpoint() {
        use grafeo_common::testing::crash::{fired_failure, with_failure_at_point};

        let dir = test_dir();
        let manager = GrafeoFileManager::create(dir.path().join("shrink.grafeo"), None).unwrap();
        let checkpoint = |chunks: &[(u32, u8)]| {
            let section = Sized {
                size: 3 * 4096,
                chunks: chunks.to_vec(),
            };
            manager.write_checkpoint(&[&section as &dyn Section], &header(3))
        };
        let many: Vec<(u32, u8)> = (0..10).map(|column| (column, 1)).collect();
        checkpoint(&many).unwrap();
        checkpoint(&[(42, 7)]).unwrap();
        let before = manager.active_header();

        let point = "checkpoint:move_chunk";
        let error = with_failure_at_point(point, || checkpoint(&[(42, 7)]))
            .expect_err("the chunk cannot be read");
        assert_eq!(fired_failure().as_deref(), Some(point));
        assert!(matches!(error, Error::Io(_)), "{error:?}");
        assert_eq!(manager.active_header(), before, "the image it followed");

        let stats = checkpoint(&[(42, 7)]).unwrap();
        assert_eq!((stats.chunks_reused, stats.chunks_moved), (1, 1));
        assert_eq!(stored_chunks(&manager)[0].1, vec![7u8; 3 * 4096]);
    }

    /// A fetch reads at its chunk's place and moves no shared cursor, so it needs no lock of the
    /// manager (#713): while threads fetch every chunk of the active image without pause through
    /// the manager's chunk reader,
    /// checkpoints that reuse those chunks write their headers and `copy_to` copies the file.
    /// Every fetch returns its chunk's bytes, every copy opens with the image it copied, and the
    /// file reopens with the last checkpoint's header and chunks. On Windows a read moves the
    /// handle's file pointer, so a header written or a copy taken through that pointer would land
    /// at a fetch's offset.
    #[test]
    fn fetches_run_beside_header_writes_and_copies() {
        use grafeo_common::storage::section::{ChunkFetch, ChunkPlace};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let dir = test_dir();
        let path = dir.path().join("fetch.grafeo");
        let manager = Arc::new(GrafeoFileManager::create(&path, None).unwrap());
        // Distinct bytes per chunk, three pages each: a fetch at the wrong offset fails its CRC.
        let chunk_len = usize::try_from(3 * PAGE_SIZE).unwrap();
        let chunks: Vec<(u32, &'static [u8])> = (1..=8u32)
            .map(|column| {
                let bytes: &'static [u8] =
                    Box::leak(vec![u8::try_from(column).unwrap(); chunk_len].into_boxed_slice());
                (column, bytes)
            })
            .collect();
        let section = Reusing {
            version: 4,
            chunks: chunks.clone(),
            reuse: (1..=8).collect(),
        };
        manager
            .write_checkpoint(&[&section as &dyn Section], &header(1))
            .unwrap();
        let expected: Vec<(u32, Vec<u8>)> = chunks
            .iter()
            .map(|(column, bytes)| (*column, bytes.to_vec()))
            .collect();
        let placed: Vec<(ChunkMeta, ChunkPlace, Vec<u8>)> = manager
            .with_active_reader(|reader| {
                let section = reader.section(SectionType::LpgStore).unwrap();
                Ok((0..section.chunks().len())
                    .map(|index| {
                        (
                            section.chunks()[index],
                            section.place(index).expect("a file's chunk has a place"),
                            section.fetch(index).unwrap().to_vec(),
                        )
                    })
                    .collect())
            })
            .unwrap();
        assert_eq!(placed.len(), 8);

        let stop = Arc::new(AtomicBool::new(false));
        let fetchers: Vec<_> = (0..3)
            .map(|_| {
                // The reader a store holds: the file and its cipher, shared with the manager.
                let reader = manager.chunk_reader();
                let placed = placed.clone();
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    let mut fetched = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for (meta, place, bytes) in &placed {
                            let got = reader
                                .fetch(SectionType::LpgStore, meta, *place)
                                .unwrap_or_else(|error| panic!("{meta:?}: {error}"));
                            assert_eq!(&got[..], &bytes[..], "{meta:?}");
                            fetched += 1;
                        }
                    }
                    fetched
                })
            })
            .collect();

        let mut epoch = 1;
        for round in 0..40u64 {
            epoch = round + 2;
            let stats = manager
                .write_checkpoint(&[&section as &dyn Section], &header(epoch))
                .unwrap();
            assert_eq!(
                (
                    stats.chunks_written,
                    stats.chunks_reused,
                    stats.chunks_moved
                ),
                (0, 8, 0),
                "round {round}: every chunk stays where the fetches read it"
            );
            if round % 8 == 0 {
                let copy = dir.path().join(format!("copy-{round}.grafeo"));
                manager.copy_to(&copy).unwrap();
                let opened = GrafeoFileManager::open_read_only(&copy, None).unwrap();
                assert_eq!(opened.active_header().epoch, epoch, "copy {round}");
                let copied: Vec<(u32, Vec<u8>)> = stored_chunks(&opened)
                    .into_iter()
                    .map(|(column, bytes, _)| (column, bytes))
                    .collect();
                assert_eq!(copied, expected, "copy {round}");
                opened.close().unwrap();
            }
        }
        stop.store(true, Ordering::Relaxed);
        for fetcher in fetchers {
            assert!(fetcher.join().unwrap() > 0, "every fetcher fetched");
        }
        manager.close().unwrap();
        drop(manager);

        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(reopened.active_header().epoch, epoch);
        let read: Vec<(u32, Vec<u8>)> = stored_chunks(&reopened)
            .into_iter()
            .map(|(column, bytes, _)| (column, bytes))
            .collect();
        assert_eq!(read, expected);
    }

    /// A chunk reader held past the manager's `close()` keeps the file locked (#713, H3): the
    /// close syncs and returns `Ok`, a second open fails as locked while the reader reads on, and
    /// dropping the reader releases the lock.
    #[test]
    fn a_held_chunk_reader_keeps_the_file_locked_past_close() {
        static BYTES: [u8; 4096] = [5; 4096];
        let dir = test_dir();
        let path = dir.path().join("held.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        let section = Reusing {
            version: 4,
            chunks: vec![(1, &BYTES[..])],
            reuse: Vec::new(),
        };
        manager
            .write_checkpoint(&[&section as &dyn Section], &header(1))
            .unwrap();
        let (meta, place) = manager
            .with_active_reader(|reader| {
                let section = reader.section(SectionType::LpgStore).unwrap();
                Ok((
                    section.chunks()[0],
                    section.place(0).expect("a file's chunk has a place"),
                ))
            })
            .unwrap();

        let reader = manager.chunk_reader();
        manager.close().unwrap();
        drop(manager);
        let Err(locked) = GrafeoFileManager::open(&path, None) else {
            panic!("a second open succeeded: the reader holds the lock");
        };
        assert!(locked.to_string().contains("locked"), "{locked}");
        let fetched = reader.fetch(SectionType::LpgStore, &meta, place).unwrap();
        assert_eq!(&fetched[..], &BYTES[..], "the reader reads on");

        drop(reader);
        GrafeoFileManager::open(&path, None)
            .expect("dropping the reader released the lock")
            .close()
            .unwrap();
    }

    #[test]
    fn a_corruption_a_read_meets_latches_the_manager() {
        let dir = test_dir();
        let path = dir.path().join("lyon.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Gus")], 1).unwrap();
        assert!(!manager.corruption_met());
        manager.read_image(|_| Ok(())).unwrap();
        manager
            .read_image(|_| Err::<(), _>(Error::Internal("not damage".to_string())))
            .unwrap_err();
        assert!(!manager.corruption_met(), "only damage latches");
        manager
            .read_image(|_| Err::<(), _>(Error::corruption("damage")))
            .unwrap_err();
        assert!(manager.corruption_met());

        // A section's bytes that do not decode: damage behind a valid
        // checksum, or a newer release's bytes, which a reader cannot tell
        // apart.
        let fresh = test_dir();
        let fresh_path = fresh.path().join("lyon.grafeo");
        let fresh_manager = GrafeoFileManager::create(&fresh_path, None).unwrap();
        fresh_manager
            .read_image(|_| {
                Err::<(), _>(Error::Serialization(
                    "a chunk that does not decode".to_string(),
                ))
            })
            .unwrap_err();
        assert!(
            fresh_manager.corruption_met(),
            "an undecodable section latches"
        );
        manager.read_image(|_| Ok(())).unwrap();
        assert!(manager.corruption_met(), "it stays");
        drop(manager);

        // A damaged chunk, met by a read of the reopened file.
        let chunk = page_holding(&fs::read(&path).unwrap(), b"Gus");
        overwrite(&path, chunk, b"g");
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert!(!reopened.corruption_met(), "the open read no chunk");
        raw_section(&reopened, SectionType::Catalog).unwrap_err();
        assert!(reopened.corruption_met());
    }

    /// A part's load through a [`ChunkReader`] that meets damage sets the manager's latch, as a
    /// read through the manager does: the store fetches through the reader and, once a load
    /// failed for good, hands its error to the reader's `in_file`.
    #[test]
    fn a_chunk_readers_load_that_meets_damage_latches_the_manager() {
        use grafeo_common::storage::section::ChunkFetch;

        let dir = test_dir();
        let path = dir.path().join("nantes.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &[fixed(SectionType::Catalog, "Beatrix")], 1).unwrap();
        let (meta, place) = manager
            .with_active_reader(|reader| {
                let section = reader.section(SectionType::Catalog).unwrap();
                Ok((section.chunks()[0], section.place(0).unwrap()))
            })
            .unwrap();
        let load = |reader: &ChunkReader| {
            reader
                .fetch(SectionType::Catalog, &meta, place)
                .map_err(|error| reader.in_file(error))
        };
        let reader = manager.chunk_reader();
        load(&reader).unwrap();
        let _ = reader.in_file(Error::Internal("not damage".to_string()));
        assert!(!manager.corruption_met(), "only damage latches");
        drop(reader);
        drop(manager);

        let chunk = page_holding(&fs::read(&path).unwrap(), b"Beatrix");
        overwrite(&path, chunk, b"b");
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert!(!reopened.corruption_met(), "the open read no chunk");
        let reader = reopened.chunk_reader();
        let error = reader
            .fetch(SectionType::Catalog, &meta, place)
            .map_err(|error| reader.in_file_remade(error))
            .unwrap_err();
        assert!(error.to_string().contains("nantes.grafeo"), "{error}");
        assert!(!reopened.corruption_met(), "a chunk that is made again");
        let error = load(&reader).unwrap_err();
        assert!(matches!(error, Error::Corruption(_)), "{error}");
        assert!(reopened.corruption_met(), "the reader's load latches");
    }

    /// Whether `needle` occurs anywhere in `bytes`.
    fn holds(bytes: &[u8], needle: &[u8]) -> bool {
        bytes.windows(needle.len()).any(|window| window == needle)
    }

    /// An image whose pages the next one leaves behind: a large section, and
    /// a name only it holds.
    fn earlier_image() -> [Fixed; 2] {
        [
            fixed(SectionType::Catalog, "Shosanna"),
            fixed(SectionType::LpgStore, vec![88u8; 300 * 1024]),
        ]
    }

    fn later_image() -> [Fixed; 2] {
        [
            fixed(SectionType::Catalog, "Gus"),
            fixed(SectionType::LpgStore, "Paris"),
        ]
    }

    #[test]
    fn zeroing_the_unused_pages_leaves_no_byte_of_an_earlier_image() {
        let dir = test_dir();
        let path = dir.path().join("lyon.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &earlier_image(), 1).unwrap();
        checkpoint(&manager, &later_image(), 2).unwrap();
        let before = file_bytes(&manager, &dir);
        assert!(
            holds(&before, b"Shosanna"),
            "the earlier image's pages keep their bytes after a checkpoint"
        );

        let zeroed = manager.zero_unused_pages().unwrap();
        let after = file_bytes(&manager, &dir);
        assert!(!holds(&after, b"Shosanna"), "the earlier image is gone");
        assert!(zeroed >= 300 * 1024, "zeroed {zeroed} bytes");
        assert_eq!(after.len(), before.len(), "the file keeps its length");
        let (slot, header) = active_slot_of(&after);
        assert_eq!(header, manager.active_header());
        let runs = image_runs(&before, header.root, &dir);
        assert_runs_unchanged(&after, &before, &runs, "the active image");
        let active = usize::try_from(slot_offset(slot)).unwrap();
        assert_eq!(
            after[active..active + PAGE_BYTES],
            before[active..active + PAGE_BYTES],
            "the active slot is not written"
        );
        for section in later_image() {
            assert_eq!(
                read(&manager, section.section_type).as_deref(),
                Some(section.data.as_slice())
            );
        }
        drop(manager);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(
            read(&reopened, SectionType::Catalog).as_deref(),
            Some(&b"Gus"[..])
        );
    }

    #[test]
    fn after_zeroing_both_header_slots_open_the_active_image() {
        let dir = test_dir();
        let path = dir.path().join("lyon.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &earlier_image(), 1).unwrap();
        checkpoint(&manager, &later_image(), 2).unwrap();
        manager.zero_unused_pages().unwrap();
        let bytes = file_bytes(&manager, &dir);
        let (slot, header) = active_slot_of(&bytes);
        let other = DbHeaderV3::decode(slot_bytes(&bytes, 1 - slot));
        assert!(
            matches!(&other, HeaderSlot::Valid(copy) if *copy == header),
            "the other slot describes the active image: {other:?}"
        );
        drop(manager);

        overwrite(&path, slot_offset(slot) + 8, &[0xA5; 16]);
        let reopened = GrafeoFileManager::open(&path, None).unwrap();
        assert_eq!(
            read(&reopened, SectionType::Catalog).as_deref(),
            Some(&b"Gus"[..])
        );
        assert_eq!(
            read(&reopened, SectionType::LpgStore).as_deref(),
            Some(&b"Paris"[..])
        );
    }

    #[test]
    fn a_read_only_manager_zeroes_nothing() {
        let dir = test_dir();
        let path = dir.path().join("lyon.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(&manager, &earlier_image(), 1).unwrap();
        checkpoint(&manager, &later_image(), 2).unwrap();
        drop(manager);
        let before = fs::read(&path).unwrap();
        let reader = GrafeoFileManager::open_read_only(&path, None).unwrap();
        assert!(reader.zero_unused_pages().is_err());
        drop(reader);
        assert!(fs::read(&path).unwrap() == before, "the file is unchanged");
    }

    /// A checkpoint whose cut fails leaves the previous image's pages after
    /// the new image's end: they are zeroed too, and the file keeps its
    /// length.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn zeroing_reaches_the_pages_after_the_image_a_failed_cut_left() {
        use grafeo_common::testing::crash::with_failure_at_point;

        let dir = test_dir();
        let path = dir.path().join("lyon.grafeo");
        let manager = GrafeoFileManager::create(&path, None).unwrap();
        checkpoint(
            &manager,
            &[fixed(SectionType::LpgStore, vec![19u8; 100 * 1024])],
            1,
        )
        .unwrap();
        checkpoint(&manager, &earlier_image(), 2).unwrap();
        // The checkpoint fails before its cut.
        with_failure_at_point("checkpoint:before_trim", || {
            checkpoint(&manager, &later_image(), 3)
        })
        .unwrap();
        let before = file_bytes(&manager, &dir);
        let (_, header) = active_slot_of(&before);
        let end = image_end(&image_runs(&before, header.root, &dir)).unwrap();
        let end = usize::try_from(end).unwrap();
        assert!(
            before.len() > end && before[end..].iter().any(|&byte| byte != 0),
            "earlier images lie after the new one's end"
        );

        manager.zero_unused_pages().unwrap();
        let after = file_bytes(&manager, &dir);
        assert!(
            after[end..].iter().all(|&byte| byte == 0),
            "the tail is zeroed"
        );
        assert!(!holds(&after, b"Shosanna"));
        assert_eq!(after.len(), before.len());
        assert_eq!(
            read(&manager, SectionType::Catalog).as_deref(),
            Some(&b"Gus"[..])
        );
    }

    /// A crash at any point of the zeroing leaves a file that opens the
    /// active image, from either header slot. The database is built outside
    /// the crash, and the on-disk state is checked before the reopen.
    ///
    /// In-process injection keeps every write in the page cache, so this
    /// checks the order of the writes, not their durability.
    #[cfg(feature = "testing-crash-injection")]
    #[test]
    fn a_crash_while_zeroing_leaves_a_file_that_opens_the_active_image() {
        use grafeo_common::testing::crash::{CrashResult, with_crash_at};

        let mut crash_after = 1;
        loop {
            let what = format!("crash at point {crash_after}");
            let dir = test_dir();
            let path = dir.path().join("lyon.grafeo");
            let manager = GrafeoFileManager::create(&path, None).unwrap();
            checkpoint(&manager, &earlier_image(), 1).unwrap();
            checkpoint(&manager, &later_image(), 2).unwrap();
            let before = file_bytes(&manager, &dir);
            let (slot, header) = active_slot_of(&before);
            let runs = image_runs(&before, header.root, &dir);

            let target = AssertUnwindSafe(&manager);
            let completed = match with_crash_at(crash_after, move || target.zero_unused_pages()) {
                CrashResult::Crashed => false,
                CrashResult::Completed(outcome) => {
                    outcome.unwrap();
                    true
                }
                _ => unreachable!(),
            };
            drop(manager);

            let now = fs::read(&path).unwrap();
            assert_eq!(now.len(), before.len(), "{what}: the length");
            assert!(
                slot_bytes(&now, slot) == slot_bytes(&before, slot),
                "{what}: the active slot was written"
            );
            assert_runs_unchanged(&now, &before, &runs, &what);
            let other = DbHeaderV3::decode(slot_bytes(&now, 1 - slot));
            assert!(
                matches!(&other, HeaderSlot::Valid(copy) if *copy == header),
                "{what}: the other slot is copied before any page is zeroed"
            );
            // Either slot alone opens the active image.
            for damaged in [slot, 1 - slot] {
                let copy = dir.path().join(format!("damaged-{damaged}.grafeo"));
                fs::write(&copy, &now).unwrap();
                overwrite(&copy, slot_offset(damaged) + 8, &[0xA5; 16]);
                let reopened = GrafeoFileManager::open(&copy, None).unwrap();
                assert_eq!(
                    read(&reopened, SectionType::Catalog).as_deref(),
                    Some(&b"Gus"[..]),
                    "{what}, slot {damaged} damaged"
                );
            }
            if completed {
                assert!(
                    crash_after > 3,
                    "{what}: the zeroing has more than three points"
                );
                assert!(!holds(&now, b"Shosanna"), "{what}");
                break;
            }
            crash_after += 1;
        }
    }
}
