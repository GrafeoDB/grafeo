//! Incremental backup and point-in-time recovery.
//!
//! Provides `backup_full()`, `backup_incremental()`, and `restore_to_epoch()`
//! APIs on [`GrafeoDB`](super::GrafeoDB). Full backups capture the entire
//! database state; incremental backups export only the WAL records since the
//! last backup. Recovery replays a chain of full + incremental backups to
//! restore the database to any committed epoch.
//!
//! # Backup chain model
//!
//! ```text
//! [Full Snapshot] -> [Incr 1] -> [Incr 2] -> ... -> [Incr N]
//!   epoch 0-100      101-200     201-300              901-1000
//! ```
//!
//! To restore to epoch 750: load full snapshot (epoch 100), replay
//! incrementals 1-7, stop at epoch 750.

use std::io::Write;
use std::path::Path;

use grafeo_common::types::{EpochId, TransactionId};
use grafeo_common::utils::error::{Error, Result, StorageError};
use serde::{Deserialize, Serialize};

// ── Backup types ───────────────────────────────────────────────────

/// The type of a backup segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BackupKind {
    /// A full snapshot of the entire database.
    Full,
    /// WAL records since the last backup checkpoint.
    Incremental,
}

/// Metadata for a single backup segment (full or incremental).
///
/// Read, not built, outside this crate: later releases may add fields. It is
/// stored as JSON in the backup manifest: a release ignores the fields it
/// does not know, and a field added later needs `#[serde(default)]`, so the
/// manifests written before it still read.
///
/// ```compile_fail,E0639
/// use grafeo_common::types::EpochId;
/// use grafeo_engine::database::backup::{BackupKind, BackupSegment};
///
/// let segment = BackupSegment {
///     kind: BackupKind::Full,
///     filename: "backup_full_0000.grafeo".to_string(),
///     start_epoch: EpochId::new(0),
///     end_epoch: EpochId::new(19),
///     checksum: 88,
///     size_bytes: 4096,
///     created_at_ms: 0,
/// };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackupSegment {
    /// Segment type.
    pub kind: BackupKind,
    /// File name (relative to backup directory).
    pub filename: String,
    /// Start epoch (inclusive).
    pub start_epoch: EpochId,
    /// End epoch (inclusive).
    pub end_epoch: EpochId,
    /// CRC-32 checksum of the segment file.
    pub checksum: u32,
    /// Size in bytes.
    pub size_bytes: u64,
    /// Timestamp when this backup was created (ms since UNIX epoch).
    pub created_at_ms: u64,
    /// The log position the segment ends at: every WAL group before it is in
    /// the chain up to this segment, and the next incremental backup starts
    /// there. `None` in a manifest written before 0.6.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_wal_lsn: Option<u64>,
}

/// Tracks the full backup chain for a database.
///
/// Read, not built, outside this crate: later releases may add fields. It is
/// stored as JSON in `backup_manifest.json`: a release ignores the fields it
/// does not know, and a field added later needs `#[serde(default)]`, so the
/// manifests written before it still read. Up to 0.5.x the file held
/// bincode; [`read_manifest`] still reads it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackupManifest {
    /// Manifest format version: 2, the JSON manifest. A 0.5.x manifest
    /// (version 1, bincode) reads as version 2, the format it is written in
    /// next. The version changes only for a change that older releases
    /// cannot read, and [`read_manifest`] refuses a newer one.
    pub version: u32,
    /// Ordered list of backup segments (full first, then incrementals).
    pub segments: Vec<BackupSegment>,
}

impl BackupManifest {
    /// Creates a new empty manifest.
    #[must_use]
    pub fn new() -> Self {
        Self {
            version: MANIFEST_VERSION,
            segments: Vec::new(),
        }
    }

    /// Returns the most recent full backup segment, if any.
    #[must_use]
    pub fn latest_full(&self) -> Option<&BackupSegment> {
        self.segments
            .iter()
            .rev()
            .find(|s| s.kind == BackupKind::Full)
    }

    /// Returns incremental segments after the given epoch, in order.
    pub fn incrementals_after(&self, epoch: EpochId) -> Vec<&BackupSegment> {
        self.segments
            .iter()
            .filter(|s| s.kind == BackupKind::Incremental && s.start_epoch > epoch)
            .collect()
    }

    /// Returns the epoch range covered by this manifest.
    #[must_use]
    pub fn epoch_range(&self) -> Option<(EpochId, EpochId)> {
        let first = self.segments.first()?;
        let last = self.segments.last()?;
        Some((first.start_epoch, last.end_epoch))
    }
}

impl Default for BackupManifest {
    fn default() -> Self {
        Self::new()
    }
}

/// Tracks the WAL position of the last completed backup.
///
/// Persisted as `backup_cursor.meta` in the WAL directory.
///
/// Read, not built, outside this crate: later releases may add fields. It is
/// stored as JSON: a release ignores the fields it does not know, and a field
/// added later needs `#[serde(default)]`, so the cursors written before it
/// still read. Up to 0.5.x the file held bincode; [`read_backup_cursor`]
/// still reads it.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BackupCursor {
    /// The epoch up to which WAL records have been backed up.
    pub backed_up_epoch: EpochId,
    /// The log file sequence of the last backup, in the WAL format of 0.5.x
    /// and 0.6.0-beta.1; 0 in the cursors this release writes (see
    /// [`wal_lsn`](Self::wal_lsn)). Removed in 0.7.0.
    pub log_sequence: u64,
    /// The log position up to which the WAL has been backed up: the next
    /// incremental backup copies the segments from there. `None` in a cursor
    /// of the earlier WAL format, which only a full backup replaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wal_lsn: Option<u64>,
    /// Timestamp of the last backup.
    pub timestamp_ms: u64,
}

// ── Manifest I/O ───────────────────────────────────────────────────

const MANIFEST_FILENAME: &str = "backup_manifest.json";
const BACKUP_CURSOR_FILENAME: &str = grafeo_storage::wal::BACKUP_CURSOR_FILE;

/// The format version of the JSON manifest (0.5.x wrote version 1, in
/// bincode).
const MANIFEST_VERSION: u32 = 2;

/// Reads the backup manifest from a backup directory.
///
/// Returns `None` if no manifest exists. Reads the JSON manifest and the
/// bincode manifest of 0.5.x.
///
/// # Errors
///
/// Returns an error if the manifest file exists but cannot be read, or if a
/// newer release wrote it in a format version this one cannot read, and
/// [`Error::Corruption`] naming it if it does not parse.
pub fn read_manifest(backup_dir: &Path) -> Result<Option<BackupManifest>> {
    let path = backup_dir.join(MANIFEST_FILENAME);
    if !path.exists() {
        return Ok(None);
    }
    let data = std::fs::read(&path)
        .map_err(|e| Error::Internal(format!("failed to read backup manifest: {e}")))?;
    let manifest = decode_manifest(&data).map_err(|e| match e {
        ManifestDecodeError::Newer(reason) => Error::Internal(format!(
            "cannot read backup manifest {}: {reason}",
            path.display()
        )),
        ManifestDecodeError::Invalid(reason) => {
            Error::corruption(format!("the backup manifest does not parse: {reason}"))
                .in_file(&path)
        }
    })?;
    Ok(Some(manifest))
}

/// Why a manifest did not decode: a newer release wrote it (not damage), or it
/// is neither JSON nor a 0.5.x bincode manifest.
#[derive(Debug)]
enum ManifestDecodeError {
    /// A newer release wrote it in a format version this one cannot read.
    Newer(String),
    /// It does not parse.
    Invalid(String),
}

/// Decodes a manifest: JSON, or else the bincode of 0.5.x.
fn decode_manifest(data: &[u8]) -> std::result::Result<BackupManifest, ManifestDecodeError> {
    let json_error = match serde_json::from_slice::<BackupManifest>(data) {
        Ok(manifest) if manifest.version > MANIFEST_VERSION => {
            return Err(ManifestDecodeError::Newer(format!(
                "format version {} was written by a newer release; this one reads up to \
                 version {MANIFEST_VERSION}",
                manifest.version
            )));
        }
        Ok(manifest) => return Ok(manifest),
        Err(e) => e,
    };
    bincode_0_5::manifest(data).map_err(|bincode_error| {
        ManifestDecodeError::Invalid(format!(
            "neither JSON ({json_error}) nor a 0.5.x bincode manifest ({bincode_error})"
        ))
    })
}

/// Writes the backup manifest to a backup directory, as JSON.
///
/// Uses write-to-temp-then-rename for atomicity.
///
/// # Errors
///
/// Returns an error if the manifest cannot be written.
pub fn write_manifest(backup_dir: &Path, manifest: &BackupManifest) -> Result<()> {
    prepare_backup_directory(backup_dir)?;
    write_prepared_manifest(backup_dir, manifest)
}

/// Writes a manifest after this operation has prepared the backup directory.
fn write_prepared_manifest(backup_dir: &Path, manifest: &BackupManifest) -> Result<()> {
    let path = backup_dir.join(MANIFEST_FILENAME);
    let data = serde_json::to_vec_pretty(manifest)
        .map_err(|e| Error::Internal(format!("failed to serialize backup manifest: {e}")))?;

    write_metadata(
        &path,
        &data,
        "backup manifest",
        "backup:manifest_sync",
        "backup:manifest_directory_sync",
    )
}

// ── Backup cursor I/O ──────────────────────────────────────────────

/// Reads the backup cursor from a WAL directory.
///
/// Returns `None` if no cursor exists (no backup has been taken). Reads the
/// JSON cursor and the bincode cursor of 0.5.x.
///
/// # Errors
///
/// Returns an error if the cursor file exists but cannot be read, and
/// [`Error::Corruption`] naming it if it does not parse.
pub fn read_backup_cursor(wal_dir: &Path) -> Result<Option<BackupCursor>> {
    let path = wal_dir.join(BACKUP_CURSOR_FILENAME);
    if !path.exists() {
        return Ok(None);
    }
    let data = std::fs::read(&path).map_err(|e| {
        Error::Internal(format!(
            "failed to read the backup cursor {}: {e}",
            path.display()
        ))
    })?;
    let cursor = decode_cursor(&data).map_err(|reason| {
        Error::corruption(format!("the backup cursor does not parse: {reason}")).in_file(&path)
    })?;
    Ok(Some(cursor))
}

/// Decodes a cursor: JSON, or else the bincode of 0.5.x. The order matters:
/// a bincode cursor can start with `{` (epoch 123), but it is never JSON.
fn decode_cursor(data: &[u8]) -> std::result::Result<BackupCursor, String> {
    serde_json::from_slice::<BackupCursor>(data).or_else(|json_error| {
        bincode_0_5::cursor(data).map_err(|bincode_error| {
            format!("neither JSON ({json_error}) nor a 0.5.x bincode cursor ({bincode_error})")
        })
    })
}

/// Writes the backup cursor to a WAL directory, as JSON.
///
/// Uses write-to-temp-then-rename for atomicity.
///
/// # Errors
///
/// Returns an error if the cursor cannot be written.
pub fn write_backup_cursor(wal_dir: &Path, cursor: &BackupCursor) -> Result<()> {
    let path = wal_dir.join(BACKUP_CURSOR_FILENAME);
    let data = serde_json::to_vec_pretty(cursor)
        .map_err(|e| Error::Internal(format!("failed to serialize backup cursor: {e}")))?;

    write_metadata(
        &path,
        &data,
        "backup cursor",
        "backup:cursor_sync",
        "backup:cursor_directory_sync",
    )
}

/// Removes the backup cursor of a WAL directory, if it has one, and makes
/// the removal durable. Checkpoints then keep no WAL for an incremental
/// backup, and the next backup of the database must be a full one. Returns
/// whether a cursor was removed.
///
/// # Errors
///
/// Returns an error if the cursor exists but cannot be removed, or the
/// directory cannot be synced.
pub fn remove_backup_cursor(wal_dir: &Path) -> Result<bool> {
    let path = wal_dir.join(BACKUP_CURSOR_FILENAME);
    match std::fs::remove_file(&path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(Error::Internal(format!(
                "failed to remove the backup cursor {}: {error}",
                path.display()
            )));
        }
    }
    sync_backup_entry(&path, "backup:cursor_release_sync")?;
    Ok(true)
}

/// Publishes synced metadata, then makes its renamed directory entry durable.
pub(super) fn write_metadata(
    path: &Path,
    data: &[u8],
    kind: &str,
    sync_point: &str,
    directory_sync_point: &str,
) -> Result<()> {
    let mut temp_path = path.as_os_str().to_owned();
    temp_path.push(".tmp");
    let temp_path = std::path::PathBuf::from(temp_path);
    let io = |step: &str, shown: &Path, e: std::io::Error| {
        Error::Io(std::io::Error::new(
            e.kind(),
            format!("failed to {step} {kind} {}: {e}", shown.display()),
        ))
    };
    let written = (|| {
        let mut file =
            std::fs::File::create(&temp_path).map_err(|e| io("create", &temp_path, e))?;
        file.write_all(data)
            .map_err(|e| io("write", &temp_path, e))?;
        grafeo_common::testing::crash::maybe_fail(sync_point)?;
        file.sync_all().map_err(|e| io("sync", &temp_path, e))?;
        drop(file);
        std::fs::rename(&temp_path, path).map_err(|e| io("finalize", path, e))
    })();
    if let Err(error) = written {
        // A half-written file stays out of the directory; the next write
        // creates it anew.
        let _ = std::fs::remove_file(&temp_path);
        return Err(error);
    }
    sync_backup_entry(path, directory_sync_point)
}

/// Persists the directory entry of a backup or restore file or directory. This retains
/// the platform floor of `flush::sync_parent_dir`: no directory fsync off Unix.
pub(super) fn sync_backup_entry(path: &Path, sync_point: &str) -> Result<()> {
    #[cfg(unix)]
    grafeo_common::testing::crash::maybe_fail(sync_point)?;
    #[cfg(not(unix))]
    let _ = sync_point;
    super::flush::sync_parent_dir(path).map_err(|e| {
        Error::Internal(format!(
            "failed to sync the directory containing {}: {e}",
            path.display()
        ))
    })
}

/// Prepares the directory once per backup. Sync the existing directory's
/// parent once, also repairing an entry left by a failed earlier attempt;
/// then persist each new directory entry before creating its children.
/// Keep lexical paths so symlinks and `..` resolve as they do in create_dir_all.
fn prepare_backup_directory(directory: &Path) -> Result<()> {
    let mut existing = if directory.as_os_str().is_empty() {
        Path::new(".")
    } else {
        directory
    };
    let mut missing = Vec::new();
    loop {
        match std::fs::metadata(existing) {
            Ok(metadata) if metadata.is_dir() => break,
            Ok(_) => {
                return Err(Error::Internal(format!(
                    "backup directory {} is not a directory",
                    existing.display()
                )));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                missing.push(existing);
                existing = existing
                    .parent()
                    .filter(|parent| !parent.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
            }
            Err(e) => {
                return Err(Error::Internal(format!(
                    "failed to inspect backup directory {}: {e}",
                    existing.display()
                )));
            }
        }
    }
    sync_backup_entry(existing, "backup:directory_sync")?;
    for directory in missing.into_iter().rev() {
        match std::fs::create_dir(directory) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && directory.is_dir() => {}
            Err(e) => {
                return Err(Error::Internal(format!(
                    "failed to create backup directory {}: {e}",
                    directory.display()
                )));
            }
        }
        sync_backup_entry(directory, "backup:new_directory_sync")?;
    }
    Ok(())
}

/// Holds a destination for one complete backup. The empty lock file stays
/// in place: unlinking or replacing it would let writers lock different files.
/// Incremental calls never create the destination directory.
pub(super) fn lock_backup_directory(backup_dir: &Path, create: bool) -> Result<std::fs::File> {
    if create {
        prepare_backup_directory(backup_dir)?;
    }
    grafeo_storage::lock::try_lock_file(&backup_dir.join("backup.lock"), || {
        format!("backup directory is busy: {}", backup_dir.display())
    })
    .map_err(|error| match error {
        Error::Io(error) if !create && error.kind() == std::io::ErrorKind::NotFound => {
            Error::InvalidValue("no backup manifest found; run a full backup first".to_string())
        }
        other => other,
    })
}

/// The manifest and cursor as 0.5.x wrote them: bincode 2 with the standard
/// configuration, which has no field names, so these frozen copies of the
/// 0.5.x layout read them whatever fields the current types gain. Removed in
/// 0.7.0 with the other 0.5.x readers.
mod bincode_0_5 {
    use serde::Deserialize;

    use super::{BackupCursor, BackupKind, BackupManifest, BackupSegment, MANIFEST_VERSION};
    use grafeo_common::types::EpochId;

    /// The only version 0.5.x wrote.
    const VERSION: u32 = 1;

    /// A cap on what a decode claims, so a damaged file fails to decode
    /// instead of asking for a huge allocation (a 0.5.x manifest of 64 MiB
    /// would hold about a million segments).
    const LIMIT: usize = 64 << 20;

    #[derive(Deserialize)]
    enum Kind {
        Full,
        Incremental,
    }

    #[derive(Deserialize)]
    struct Segment {
        kind: Kind,
        filename: String,
        start_epoch: u64,
        end_epoch: u64,
        checksum: u32,
        size_bytes: u64,
        created_at_ms: u64,
    }

    #[derive(Deserialize)]
    struct Manifest {
        version: u32,
        segments: Vec<Segment>,
    }

    #[derive(Deserialize)]
    struct Cursor {
        backed_up_epoch: u64,
        log_sequence: u64,
        timestamp_ms: u64,
    }

    /// Decodes `data` as a whole: a 0.5.x file is exactly one value, so
    /// bytes left over mean it is something else.
    fn decode<T: serde::de::DeserializeOwned>(data: &[u8]) -> Result<T, String> {
        let config = bincode::config::standard().with_limit::<LIMIT>();
        let (value, read) =
            bincode::serde::decode_from_slice(data, config).map_err(|e| e.to_string())?;
        if read != data.len() {
            return Err(format!(
                "{} bytes left over after the first {read}",
                data.len() - read
            ));
        }
        Ok(value)
    }

    /// A 0.5.x manifest, as the current manifest (format version 2, the
    /// format it is written in next).
    pub(super) fn manifest(data: &[u8]) -> Result<BackupManifest, String> {
        let manifest: Manifest = decode(data)?;
        if manifest.version != VERSION {
            return Err(format!(
                "version {} (0.5.x wrote version {VERSION})",
                manifest.version
            ));
        }
        Ok(BackupManifest {
            version: MANIFEST_VERSION,
            segments: manifest
                .segments
                .into_iter()
                .map(|segment| BackupSegment {
                    kind: match segment.kind {
                        Kind::Full => BackupKind::Full,
                        Kind::Incremental => BackupKind::Incremental,
                    },
                    filename: segment.filename,
                    start_epoch: EpochId::new(segment.start_epoch),
                    end_epoch: EpochId::new(segment.end_epoch),
                    checksum: segment.checksum,
                    size_bytes: segment.size_bytes,
                    created_at_ms: segment.created_at_ms,
                    end_wal_lsn: None,
                })
                .collect(),
        })
    }

    /// A 0.5.x backup cursor.
    pub(super) fn cursor(data: &[u8]) -> Result<BackupCursor, String> {
        let cursor: Cursor = decode(data)?;
        Ok(BackupCursor {
            backed_up_epoch: EpochId::new(cursor.backed_up_epoch),
            log_sequence: cursor.log_sequence,
            wal_lsn: None,
            timestamp_ms: cursor.timestamp_ms,
        })
    }
}

// ── Incremental backup file format ─────────────────────────────────

/// Magic bytes for incremental backup files.
pub const BACKUP_MAGIC: [u8; 4] = *b"GBAK";
/// Current backup file version: 2 holds WAL segments; 1, written by 0.5.x
/// and 0.6.0-beta.1, holds the frames of the earlier WAL format.
pub const BACKUP_VERSION: u32 = 2;

/// The backup file version of the earlier WAL format.
const FIRST_FORMAT_VERSION: u32 = 1;

/// Header for an incremental backup file.
///
/// ```text
/// [magic: 4 bytes "GBAK"]
/// [version: u32 LE]
/// [start_epoch: u64 LE]
/// [end_epoch: u64 LE]
/// [record_count: u64 LE]   (version 2: the groups it holds)
/// version 2: per WAL segment [length: u64 LE][the segment file]
/// version 1: the frames of the earlier WAL format
/// ```
pub const BACKUP_HEADER_SIZE: usize = 32;

/// Writes the incremental backup file header.
pub fn write_backup_header(
    buf: &mut Vec<u8>,
    start_epoch: EpochId,
    end_epoch: EpochId,
    record_count: u64,
) {
    buf.extend_from_slice(&BACKUP_MAGIC);
    buf.extend_from_slice(&BACKUP_VERSION.to_le_bytes());
    buf.extend_from_slice(&start_epoch.as_u64().to_le_bytes());
    buf.extend_from_slice(&end_epoch.as_u64().to_le_bytes());
    buf.extend_from_slice(&record_count.to_le_bytes());
}

/// Reads and validates the incremental backup file header.
///
/// Returns `(start_epoch, end_epoch, record_count)` on success.
///
/// # Errors
///
/// Returns an error if the header is invalid.
///
/// # Panics
///
/// Cannot panic: all slice indexing is bounds-checked by the length guard.
pub fn read_backup_header(data: &[u8]) -> Result<(EpochId, EpochId, u64)> {
    if data.len() < BACKUP_HEADER_SIZE {
        return Err(Error::Internal(
            "incremental backup file too short".to_string(),
        ));
    }
    if data[0..4] != BACKUP_MAGIC {
        return Err(Error::Internal(
            "invalid backup file magic bytes".to_string(),
        ));
    }
    let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
    if version > BACKUP_VERSION {
        return Err(Error::Internal(format!(
            "unsupported backup version {version}, max supported is {BACKUP_VERSION}"
        )));
    }
    let start_epoch = EpochId::new(u64::from_le_bytes(data[8..16].try_into().unwrap()));
    let end_epoch = EpochId::new(u64::from_le_bytes(data[16..24].try_into().unwrap()));
    let record_count = u64::from_le_bytes(data[24..32].try_into().unwrap());
    Ok((start_epoch, end_epoch, record_count))
}

/// The version of a valid incremental backup file (see [`BACKUP_VERSION`]).
fn backup_version(data: &[u8]) -> Result<u32> {
    read_backup_header(data)?;
    Ok(u32::from_le_bytes([data[4], data[5], data[6], data[7]]))
}

/// Returns the timestamp in milliseconds since UNIX epoch.
// reason: millis since UNIX epoch fits u64 for centuries
#[allow(clippy::cast_possible_truncation)]
pub(super) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

// ── Backup operations (called from GrafeoDB) ───────────────────────

use std::io::Read;

use grafeo_storage::file::GrafeoFileManager;
use grafeo_storage::file::detect::{OnDisk, detect};
use grafeo_storage::file::v3::header::{DbHeaderV3, FileHeaderV3, active_header};
use grafeo_storage::wal::{
    CipherForSalt, DurabilityMode, SEGMENT_HEADER_BYTES, ScanOptions, SegmentSource, Wal,
    WalCipher, WalOptions, WalScan, list_wal_directory,
};

use super::encryption::DatabaseKeys;

/// Size of a page (and of each header) of a `.grafeo` file, in bytes.
const PAGE_BYTES: usize = 4096;

impl super::Open {
    /// The log position a full backup of this database covers when it has no
    /// WAL to start a segment in: for a read-only database, the end of the
    /// sidecar WAL its open replayed, whose commits the image holds (the
    /// shared lock keeps writers out, so the WAL still ends there); otherwise
    /// the position the file's last checkpoint recorded. A WAL of the format
    /// before 0.6.0 has no positions of this format: the file's, as its
    /// commits cannot chain to incremental backups anyway.
    pub(super) fn log_end_without_wal(
        &self,
        fm: &GrafeoFileManager,
        keys: &DatabaseKeys,
    ) -> Result<u64> {
        let checkpoint_lsn = fm.active_header().checkpoint_lsn;
        if !self.read_only
            || !fm.has_sidecar_wal()
            || Self::holds_first_format_wal(&fm.sidecar_wal_path())?
        {
            return Ok(checkpoint_lsn);
        }
        let options = Self::scan_options(fm, keys, self.config.wal_salvage());
        let mut scan = WalScan::open(fm.sidecar_wal_path(), options).map_err(Error::from)?;
        while scan.next_group().map_err(Error::from)?.is_some() {}
        let end = scan.finish().map_err(Error::from)?;
        Ok(end.end_lsn.max(checkpoint_lsn))
    }
}

/// Creates a full backup: a complete image of the database at an epoch E
/// (#362).
///
/// The image is written from a snapshot at E, as a checkpoint takes it (see
/// [`write_copy`](super::flush::write_copy)): commits are held off only while
/// the snapshot is taken and the sections without versions are written, and
/// go on while the graph is written. The image has the database's id and
/// keys, and holds every commit up to E and nothing after it. With `wal`, a
/// new WAL segment starts while commits are held: the groups after E are in
/// the segments from that one on, which the next incremental backup copies,
/// so a restore is the image and those segments. Without, `log_end` gives
/// the log position the image covers (a read-only database: the end of the
/// sidecar WAL it replayed, whose commits the image holds). The database's
/// own file is not touched. A backup that finds no backup cursor ends every
/// earlier chain, in any directory.
///
/// The image is written under a temporary name and renamed once complete, so
/// the backup directory never holds a full backup that opens as less than E;
/// the manifest and the cursor are written after it.
///
/// # Errors
///
/// Returns an error if commits cannot be held, a section fails to write, or
/// I/O fails.
pub(super) fn do_backup_full(
    backup_dir: &Path,
    fm: &GrafeoFileManager,
    sources: &super::sections::CheckpointSources,
    keys: &DatabaseKeys,
    wal: Option<&Wal>,
    log_end: impl FnOnce() -> Result<u64>,
) -> Result<BackupSegment> {
    grafeo_common::testing::pause::maybe_pause("backup:before_manifest");

    // Determine backup filename
    let mut manifest = read_manifest(backup_dir)?.unwrap_or_default();
    let segment_idx = manifest.segments.len();
    let filename = format!("backup_full_{segment_idx:04}.grafeo");
    let dest_path = backup_dir.join(&filename);
    grafeo_common::testing::commit_hook::run_after_backup_state_read();
    // The name follows the manifest's segments, so a file under it is none
    // the manifest lists: the image of a backup a crash or an error cut off
    // before its manifest entry, which no restore reads.
    match std::fs::remove_file(&dest_path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(Error::Internal(format!(
                "failed to remove the unlisted backup file {}: {e}",
                dest_path.display()
            )));
        }
    }

    // No checkpoint may remove the WAL segments from the image's log
    // position on before the cursor below names them.
    let _checkpoint = fm.checkpoint_guard();

    // Without a cursor, commits may have reached the file past the log (a
    // restored snapshot, a session with the WAL off), and a chain in another
    // directory may end at the log's end. An empty group, which every scan
    // passes over, moves the log on: each earlier chain then ends before the
    // new cursor, and no incremental backup continues it.
    if let Some(wal) = wal
        && !matches!(read_backup_cursor(wal.dir()), Ok(Some(cursor)) if cursor.wal_lsn.is_some())
    {
        wal.begin_group(TransactionId::SYSTEM)?.finish()?;
    }

    let written =
        super::flush::write_copy(sources, &dest_path, fm.database_id(), keys, || match wal {
            Some(wal) => Ok(wal.rotate()?),
            None => log_end(),
        })?;
    let (end_epoch, wal_lsn) = (written.epoch, written.checkpoint_lsn);
    grafeo_common::testing::crash::maybe_crash("backup:after_image");
    let (checksum, file_size) = file_checksum(&dest_path)?;

    let segment = BackupSegment {
        kind: BackupKind::Full,
        filename,
        start_epoch: EpochId::new(0),
        end_epoch: EpochId::new(end_epoch),
        checksum,
        size_bytes: file_size,
        created_at_ms: now_ms(),
        end_wal_lsn: Some(wal_lsn),
    };

    manifest.segments.push(segment.clone());
    write_prepared_manifest(backup_dir, &manifest)?;
    grafeo_common::testing::crash::maybe_crash("backup:after_manifest");

    // Every WAL group before the image's log position is in the image, and
    // none after it: the next incremental backup starts at that segment.
    if let Some(wal) = wal {
        let cursor = BackupCursor {
            backed_up_epoch: EpochId::new(end_epoch),
            log_sequence: 0,
            wal_lsn: Some(wal_lsn),
            timestamp_ms: now_ms(),
        };
        write_backup_cursor(wal.dir(), &cursor)?;
    }

    Ok(segment)
}

/// Writes into a file, counting the bytes and their CRC-32 as they pass.
struct ChecksummedWriter {
    file: std::fs::File,
    hasher: crc32fast::Hasher,
    bytes: u64,
}

impl ChecksummedWriter {
    fn new(file: std::fs::File) -> Self {
        Self {
            file,
            hasher: crc32fast::Hasher::new(),
            bytes: 0,
        }
    }

    /// The file, and the CRC-32 and the number of the bytes written.
    fn finish(self) -> (std::fs::File, u32, u64) {
        (self.file, self.hasher.finalize(), self.bytes)
    }
}

impl Write for ChecksummedWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.file.write(buf)?;
        self.hasher.update(&buf[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Copies the sealed WAL segment at `path` into `output` as an incremental
/// backup holds it: its length, then its bytes, a piece at a time. A sealed
/// segment takes no more frames, so the length read first is the length
/// copied; a segment that changes anyway fails the copy.
fn copy_segment(path: &Path, output: &mut impl Write) -> std::io::Result<()> {
    let mut source = std::fs::File::open(path)?;
    let length = source.metadata()?.len();
    output.write_all(&length.to_le_bytes())?;
    let copied = std::io::copy(&mut (&mut source).take(length), output)?;
    if copied != length {
        return Err(std::io::Error::other(format!(
            "the segment shrank from {length} to {copied} bytes while it was copied"
        )));
    }
    Ok(())
}

/// The CRC-32 and size of the file at `path`, read in pieces.
fn file_checksum(path: &Path) -> Result<(u32, u64)> {
    use std::io::Read;

    let mut file = std::fs::File::open(path)
        .map_err(|e| Error::Internal(format!("failed to read backup file for checksum: {e}")))?;
    let mut hasher = crc32fast::Hasher::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let read = file.read(&mut buffer).map_err(|e| {
            Error::Internal(format!("failed to read backup file for checksum: {e}"))
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        size += read as u64;
    }
    Ok((hasher.finalize(), size))
}

/// The active database header of a copied `.grafeo` file: the image it opens
/// at, with its epoch and log position (headers are never encrypted).
///
/// The manager's in-memory header can be older: after a checkpoint whose
/// outcome is unknown (it failed between writing its header and syncing it),
/// the manager keeps serving the previous image while the file may open at
/// the new one.
fn copied_header(file_data: &[u8], path: &Path) -> Result<DbHeaderV3> {
    let page = |index: usize| {
        let start = index * PAGE_BYTES;
        file_data.get(start..start + PAGE_BYTES).unwrap_or(&[])
    };
    let (_, header) = active_header([DbHeaderV3::decode(page(1)), DbHeaderV3::decode(page(2))])
        .and_then(|active| {
            active.ok_or_else(|| Error::corruption("both database header slots are empty"))
        })
        .map_err(|e| match e {
            Error::Corruption(_) => e
                .wrapped("full backup: the copied file's database header")
                .in_file(path),
            other => Error::Internal(format!(
                "full backup {}: cannot read the copied file's database header: {other}",
                path.display()
            )),
        })?;
    Ok(header)
}

/// Creates an incremental backup containing the WAL groups since the last
/// backup: it seals the active segment, then copies the segments from the
/// cursor's log position up to it, whole.
///
/// # Errors
///
/// [`Error::InvalidValue`] when no chain exists yet: no manifest in
/// `backup_dir`, or no full backup in it. Once a full backup exists, every
/// refusal that only a new full backup fixes is
/// [`StorageError::BackupChainBroken`] (`GRAFEO-S005`), its message naming
/// the cause: the database has no backup cursor (none was written,
/// [`release_backup_cursor`](super::GrafeoDB::release_backup_cursor)
/// released it, [`restore_snapshot`](super::GrafeoDB::restore_snapshot)
/// replaced the data, or an open salvaged a damaged WAL), the cursor is of
/// the WAL format before 0.6.0, the chain ends before the cursor, the WAL
/// from the cursor on passed the retention limit and was removed, the segment
/// where the last backup ended was removed from outside, or the WAL has a
/// gap. Other errors: reading or
/// writing a file fails.
///
/// The segments are copied into the backup file as they are read, a piece
/// at a time, so memory does not grow with the WAL (#673). From the moment
/// the cursor is read until the backup ends, `retention` keeps the log from
/// the cursor on: a checkpoint in between removes none of it.
pub(super) fn do_backup_incremental(
    backup_dir: &Path,
    wal: &Wal,
    retention: &super::wal_retention::WalRetention,
    current_epoch: EpochId,
) -> Result<BackupSegment> {
    let manifest = read_manifest(backup_dir)?.ok_or_else(|| {
        Error::InvalidValue("no backup manifest found; run a full backup first".to_string())
    })?;

    if manifest.latest_full().is_none() {
        return Err(Error::InvalidValue(
            "no full backup in manifest; run a full backup first".to_string(),
        ));
    }

    // From here on a chain exists, and every refusal is one that only a new
    // full backup fixes: GRAFEO-S005, naming its cause.
    let chain_broken = |what: String| {
        Error::from(StorageError::BackupChainBroken(format!(
            "{what}, so the backup chain in {} cannot continue; take a new full backup to \
             start a new chain",
            backup_dir.display()
        )))
    };
    let cursor = read_backup_cursor(wal.dir())?.ok_or_else(|| {
        chain_broken(
            "the database has no backup cursor (none was written, release_backup_cursor \
             released it, restore_snapshot replaced the data, or an open salvaged a damaged \
             WAL)"
                .to_string(),
        )
    })?;
    let from = cursor.wal_lsn.ok_or_else(|| {
        chain_broken("the backup cursor is of the WAL format before 0.6.0".to_string())
    })?;
    // An incremental backup copies the log from the cursor on, so the chain
    // must reach the cursor: one that ends before it would miss what lies
    // between. A read-only full backup can lead the writer's cursor:
    // overlapping WAL groups are valid. The log position decides; the epoch
    // alone misses a change logged without an epoch of its own (a graph
    // command, a schema statement, the index API), and is all a manifest
    // written before 0.6.1 has.
    if let Some(last) = manifest.segments.last() {
        let behind = match last.end_wal_lsn {
            Some(chain_end) => chain_end < from,
            None => last.end_epoch < cursor.backed_up_epoch,
        };
        if behind {
            return Err(chain_broken(format!(
                "the chain ends at epoch {}, but the database's backup cursor is at epoch {} and \
                 further along the log",
                last.end_epoch.as_u64(),
                cursor.backed_up_epoch.as_u64(),
            )));
        }
    }

    // The chain continues from the segment the last backup ended at: a log
    // that lacks it lost what lies between (removed from outside, or a
    // cursor and a log that disagree), which no retry recovers. Listing such
    // a log finds the gap too.
    //
    // Checkpoints keep the log this backup copies until it ends; one that
    // already removed it past the retention limit broke the chain.
    let Some(_pin) = retention.pin(from) else {
        return Err(chain_broken(format!(
            "the WAL from log position {from}, where the last backup ended, passed the \
             retention limit of {} bytes and was removed (see Config::with_wal_retention_limit)",
            retention.limit
        )));
    };
    let listing = match list_wal_directory(wal.dir()) {
        Ok(listing) => listing,
        Err(grafeo_storage::wal::WalError::Gap { reason }) => {
            return Err(chain_broken(format!("the WAL has a gap ({reason})")));
        }
        Err(other) => return Err(Error::from(other)),
    };
    if listing
        .segments
        .iter()
        .any(|(first_lsn, _)| *first_lsn > from)
        && listing
            .segments
            .iter()
            .all(|(first_lsn, _)| *first_lsn != from)
    {
        return Err(chain_broken(format!(
            "the WAL segment at log position {from}, where the last backup ended, was removed \
             (a checkpoint removes it once the WAL kept for backups passes the retention limit \
             of {} bytes, see Config::with_wal_retention_limit)",
            retention.limit
        )));
    }

    sync_backup_entry(backup_dir, "backup:directory_sync")?;

    // Seal the active segment first: every group logged so far is then in a
    // segment before `sealed`, and groups logged from now on go to later
    // ones, which the next incremental backup reads. Reading the active
    // segment instead lost the groups appended while it was copied. A
    // segment without frames is not sealed, so a poll with nothing new
    // leaves no empty segment.
    let sealed = wal.rotate().map_err(|e| {
        Error::Internal(format!("failed to rotate WAL for incremental backup: {e}"))
    })?;
    let groups = match groups_between(wal, from, sealed) {
        Ok(groups) => groups,
        Err(grafeo_storage::wal::WalError::Gap { reason }) => {
            return Err(chain_broken(format!("the WAL has a gap ({reason})")));
        }
        Err(other) => return Err(Error::from(other)),
    };
    if groups == 0 {
        // Nothing new: the chain already holds everything; nothing is written.
        return Ok(manifest
            .segments
            .last()
            .cloned()
            .expect("the manifest holds a full backup, checked above"));
    }

    let listing = list_wal_directory(wal.dir()).map_err(Error::from)?;
    let segments: Vec<&std::path::PathBuf> = listing
        .segments
        .iter()
        .filter(|(first_lsn, _)| (from..sealed).contains(first_lsn))
        .map(|(_, path)| path)
        .collect();

    let start_epoch = EpochId::new(cursor.backed_up_epoch.as_u64() + 1);
    let end_epoch = current_epoch;

    let mut header = Vec::with_capacity(BACKUP_HEADER_SIZE);
    write_backup_header(&mut header, start_epoch, end_epoch, groups);

    let segment_idx = manifest.segments.len();
    let filename = format!("backup_incr_{segment_idx:04}.wal");
    let path = backup_dir.join(&filename);
    grafeo_common::testing::commit_hook::run_after_backup_state_read();
    let file = std::fs::File::create(&path).map_err(|e| {
        Error::Internal(format!(
            "failed to create incremental backup {}: {e}",
            path.display()
        ))
    })?;
    let write_failed = |e: std::io::Error| {
        Error::Internal(format!(
            "failed to write incremental backup {}: {e}",
            path.display()
        ))
    };
    let mut output = ChecksummedWriter::new(file);
    output.write_all(&header).map_err(write_failed)?;
    for segment in segments {
        copy_segment(segment, &mut output).map_err(|e| {
            Error::Internal(format!(
                "failed to copy WAL segment {} into the backup: {e}",
                segment.display()
            ))
        })?;
        grafeo_common::testing::commit_hook::run_after_backup_segment_copied();
    }
    let (file, checksum, size_bytes) = output.finish();
    grafeo_common::testing::crash::maybe_fail("backup:incremental_sync")?;
    file.sync_all().map_err(|e| {
        Error::Internal(format!(
            "failed to sync incremental backup {}: {e}",
            path.display()
        ))
    })?;
    drop(file);
    sync_backup_entry(&path, "backup:incremental_directory_sync")?;
    grafeo_common::testing::crash::maybe_crash("backup:after_incremental_file");

    let segment = BackupSegment {
        kind: BackupKind::Incremental,
        filename,
        start_epoch,
        end_epoch,
        checksum,
        size_bytes,
        created_at_ms: now_ms(),
        end_wal_lsn: Some(sealed),
    };

    let mut manifest = manifest;
    manifest.segments.push(segment.clone());
    write_prepared_manifest(backup_dir, &manifest)?;
    grafeo_common::testing::crash::maybe_crash("backup:after_incremental_manifest");

    write_backup_cursor(
        wal.dir(),
        &BackupCursor {
            backed_up_epoch: current_epoch,
            log_sequence: 0,
            wal_lsn: Some(sealed),
            timestamp_ms: now_ms(),
        },
    )?;
    grafeo_common::testing::crash::maybe_crash("backup:after_incremental_cursor");

    Ok(segment)
}

/// How many complete groups `wal` holds from `from` up to `until`, both
/// segment boundaries.
fn groups_between(
    wal: &Wal,
    from: u64,
    until: u64,
) -> std::result::Result<u64, grafeo_storage::wal::WalError> {
    let mut scan = WalScan::open(wal.dir(), wal.scan_options(from))?;
    let mut groups = 0;
    while let Some(group) = scan.next_group()? {
        if group.start_lsn() >= until {
            break;
        }
        groups += 1;
    }
    Ok(groups)
}

// ── Restore ────────────────────────────────────────────────────────

/// Restores a database to a specific epoch from a backup chain.
///
/// 1. Finds the most recent full backup with `end_epoch <= target_epoch`
///    and the incremental segments after it, checks the full backup's
///    checksum, and checks `keys` against it ([`restore_ciphers`]).
/// 2. Copies the full backup into a writable file in a temporary sibling directory.
/// 3. Writes the WAL groups of the incremental segments up to `target_epoch`
///    as the sidecar WAL of the restored file, which its next open replays.
///    For an encrypted backup the segments are read, and that WAL written,
///    with the WAL key of the backup's database. A chain of the earlier WAL
///    format (0.5.x, 0.6.0-beta.1) is restored as that format, which the
///    open replays once and retires.
/// 4. Syncs the image and WAL, publishes the sidecar before the image, and
///    syncs their parent. On error, removes the artifacts this attempt owns.
///
/// # Errors
///
/// Returns an error if the backup chain does not cover the target epoch,
/// if `keys` do not fit the backup, if segment checksums fail, or if I/O
/// fails.
pub(super) fn do_restore_to_epoch(
    backup_dir: &Path,
    target_epoch: EpochId,
    output_path: &Path,
    keys: &DatabaseKeys,
) -> Result<()> {
    ensure_restore_fresh(output_path)?;

    let manifest = read_manifest(backup_dir)?
        .ok_or_else(|| Error::InvalidValue("no backup manifest found".to_string()))?;

    // Find the best full backup (latest one that doesn't exceed target)
    let full_index = manifest
        .segments
        .iter()
        .rposition(|s| s.kind == BackupKind::Full && s.end_epoch <= target_epoch)
        .ok_or_else(|| {
            Error::InvalidValue(format!(
                "no full backup covers epoch {}",
                target_epoch.as_u64()
            ))
        })?;
    let full = &manifest.segments[full_index];

    // The incremental segments taken after the full backup, up to the first
    // that starts past the target: the WAL from where the image's log
    // position is on. One can start at or before the full backup's epoch: a
    // read-only database's full backup cannot move the WAL's backup cursor,
    // so the writer's next incremental starts at its own last full backup.
    // Its groups up to the image's log position are in the image too, and
    // the replay starts at that position, past them. An incremental's epochs
    // are read while commits go on, so they select by order, not by range.
    let incrementals: Vec<&BackupSegment> = manifest.segments[full_index + 1..]
        .iter()
        .filter(|s| s.kind == BackupKind::Incremental && s.start_epoch <= target_epoch)
        .collect();

    // The full backup's bytes, then the key, are checked before anything is written.
    let full_path = backup_dir.join(&full.filename);
    let (full_crc, _) = file_checksum(&full_path)
        .map_err(|e| e.wrapped(format_args!("full backup {}", full_path.display())))?;
    refuse_damaged(full, &full_path, full_crc)?;
    let ciphers = restore_ciphers(&full_path, keys, !incrementals.is_empty())?;

    // Keep every intermediate artifact under one owned directory beside the
    // destination, so publication stays on the same filesystem.
    let mut output = RestoreOutput::new(output_path)?;
    let image_path = output.staging.join("image.grafeo");
    let result = (|| {
        let mut image = std::fs::File::create_new(&image_path)?;
        std::io::copy(&mut std::fs::File::open(&full_path)?, &mut image)
            .map_err(|e| Error::Internal(format!("failed to copy full backup to output: {e}")))?;

        if !incrementals.is_empty() {
            // Every incremental's bytes are checked first, read in pieces,
            // before anything of them is written (#673).
            let mut segments = Vec::with_capacity(incrementals.len());
            for incr in &incrementals {
                let incr_path = backup_dir.join(&incr.filename);
                let (crc, _) = file_checksum(&incr_path)
                    .map_err(|e| e.wrapped(format_args!("incremental backup {}", incr.filename)))?;
                refuse_damaged(incr, &incr_path, crc)?;
                let version = backup_file_version(&incr_path)?;
                segments.push((incr.filename.as_str(), version, incr_path));
            }

            match segments.iter().map(|(_, version, _)| *version).max() {
                Some(FIRST_FORMAT_VERSION)
                    if incrementals
                        .iter()
                        .any(|incremental| incremental.start_epoch <= full.end_epoch) =>
                {
                    Err(Error::Internal(format!(
                        "the incremental backups after the full backup {} start before its epoch {} in \
                         the WAL format before 0.6.0, which cannot replay from it",
                        full.filename,
                        full.end_epoch.as_u64()
                    )))
                }
                Some(FIRST_FORMAT_VERSION) => {
                    // The earlier WAL format is restored in memory, as
                    // before; 0.7.0 removes it.
                    let mut loaded = Vec::with_capacity(segments.len());
                    for (filename, version, path) in &segments {
                        let data = std::fs::read(path).map_err(|e| {
                            Error::Internal(format!(
                                "failed to read incremental backup {filename}: {e}"
                            ))
                        })?;
                        loaded.push((*filename, *version, data));
                    }
                    restore_first_format(&loaded, target_epoch, &image_path, ciphers)
                }
                _ if segments
                    .iter()
                    .any(|(_, version, _)| *version == FIRST_FORMAT_VERSION) =>
                {
                    Err(Error::Internal(
                        "the incremental backups after the full backup mix two WAL formats"
                            .to_string(),
                    ))
                }
                _ => restore_segments(&segments, target_epoch, &image_path, ciphers.segments),
            }?;
            grafeo_common::testing::crash::maybe_crash("restore:after_rewrite");
        }

        grafeo_common::testing::crash::maybe_fail("restore:image_sync")?;
        image.sync_all()?;
        // Windows needs writable handles for sync and closed handles for rename.
        // The copy owns this handle and never inherits the source's READONLY bit.
        drop(image);
        output.publish(&image_path)
    })();
    if let Err(error) = result {
        return match output.cleanup() {
            Ok(()) => Err(error),
            Err(cleanup) => Err(Error::Internal(format!("{error}; {cleanup}"))),
        };
    }
    Ok(())
}

/// Refuses the backup `segment`, read from `path`, as damaged when `actual`, the CRC-32 of the bytes
/// read, is not the checksum its manifest entry recorded when it was written: a full backup and an
/// incremental one alike, the file named.
fn refuse_damaged(segment: &BackupSegment, path: &Path, actual: u32) -> Result<()> {
    if actual == segment.checksum {
        return Ok(());
    }
    let kind = match segment.kind {
        BackupKind::Full => "full",
        BackupKind::Incremental => "incremental",
    };
    Err(Error::corruption(format!(
        "{kind} backup {} CRC mismatch: expected {:08x}, got {actual:08x}",
        segment.filename, segment.checksum,
    ))
    .in_file(path))
}

fn restore_sidecar(path: &Path) -> std::path::PathBuf {
    let mut sidecar = path.as_os_str().to_owned();
    sidecar.push(".wal");
    sidecar.into()
}

/// Refuse existing entries, including dangling symlinks. The destination must
/// remain unused by other writers until restore finishes.
fn ensure_restore_fresh(output: &Path) -> Result<()> {
    let sidecar = restore_sidecar(output);
    for path in [output, sidecar.as_path()] {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(Error::InvalidValue(format!(
                    "restore output path already exists: {} (restore must target a fresh path; \
                     move or remove the existing database and its {} sidecar first)",
                    output.display(),
                    sidecar.display(),
                )));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

/// Owns only this attempt's temporary directory and successfully published names.
/// Ordinary failures clean them; an OS failure during cleanup reports the path.
struct RestoreOutput {
    staging: std::path::PathBuf,
    image: std::path::PathBuf,
    sidecar: std::path::PathBuf,
    owns_staging: bool,
    owns_image: bool,
    owns_sidecar: bool,
}

impl RestoreOutput {
    fn new(image: &Path) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = image
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        for _ in 0..64 {
            let staging = parent.join(format!(
                ".grafeo-restore-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            #[cfg(unix)]
            let created = {
                use std::os::unix::fs::DirBuilderExt;
                std::fs::DirBuilder::new().mode(0o700).create(&staging)
            };
            #[cfg(not(unix))]
            let created = std::fs::create_dir(&staging);
            match created {
                Ok(()) => {
                    return Ok(Self {
                        staging,
                        image: image.to_path_buf(),
                        sidecar: restore_sidecar(image),
                        owns_staging: true,
                        owns_image: false,
                        owns_sidecar: false,
                    });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        Err(Error::Internal(
            "no unused restore staging directory".to_string(),
        ))
    }

    fn publish(&mut self, image: &Path) -> Result<()> {
        let sidecar = restore_sidecar(image);
        let has_wal = sidecar.try_exists()?;
        if has_wal {
            for entry in std::fs::read_dir(&sidecar)? {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    let file = std::fs::OpenOptions::new().write(true).open(entry.path())?;
                    grafeo_common::testing::crash::maybe_fail("restore:wal_sync")?;
                    file.sync_all()?;
                }
            }
            #[cfg(unix)]
            {
                grafeo_common::testing::crash::maybe_fail("restore:wal_directory_sync")?;
                std::fs::File::open(&sidecar)?.sync_all()?;
            }
        }
        ensure_restore_fresh(&self.image)?;
        if has_wal {
            grafeo_common::testing::crash::maybe_fail("restore:sidecar_rename")?;
            std::fs::rename(&sidecar, &self.sidecar)?;
            self.owns_sidecar = true;
            sync_backup_entry(&self.sidecar, "restore:output_directory_sync")?;
        }
        grafeo_common::testing::crash::maybe_fail("restore:image_rename")?;
        std::fs::rename(image, &self.image)?;
        self.owns_image = true;
        sync_backup_entry(&self.image, "restore:output_directory_sync")?;
        // The caller owns the complete result after all publication barriers.
        self.owns_image = false;
        self.owns_sidecar = false;
        // Staging cleanup cannot undo a durable published restore. Drop retries
        // only the staging directory if this best-effort removal fails.
        if grafeo_common::testing::crash::maybe_fail("restore:staging_removal").is_ok()
            && std::fs::remove_dir_all(&self.staging).is_ok()
        {
            self.owns_staging = false;
        }
        Ok(())
    }

    fn cleanup(&mut self) -> Result<()> {
        let mut errors = Vec::new();
        for (path, directory, owned) in [
            (&self.image, false, &mut self.owns_image),
            (&self.sidecar, true, &mut self.owns_sidecar),
            (&self.staging, true, &mut self.owns_staging),
        ] {
            if !*owned {
                continue;
            }
            let result = if directory {
                std::fs::remove_dir_all(path)
            } else {
                std::fs::remove_file(path)
            };
            match result {
                Ok(()) => *owned = false,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => *owned = false,
                Err(error) => errors.push(format!(
                    "failed to remove restore output {}: {error}",
                    path.display()
                )),
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(Error::Internal(errors.join("; ")))
        }
    }
}

impl Drop for RestoreOutput {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

/// Writes the WAL groups of the version 2 incremental backups `segments`, up
/// to `target_epoch`, as the sidecar WAL of the restored file at
/// `output_path`, starting at its image's log position.
/// Writes the WAL groups of the incremental backups `segments` (their file
/// names, versions and paths, in chain order) up to `target_epoch` as the
/// sidecar WAL of the restored file at `output_path`.
///
/// The segments are read where they lie in the backup files
/// ([`SegmentSource::region`]), and the groups written into the new WAL a
/// frame at a time, so the restore holds one frame in memory and writes one
/// copy of the log, whatever the size of the chain or of one transaction
/// (#673).
fn restore_segments(
    segments: &[(&str, u32, std::path::PathBuf)],
    target_epoch: EpochId,
    output_path: &Path,
    cipher_for_salt: Option<CipherForSalt>,
) -> Result<()> {
    let image = restored_header(output_path)?;
    let mut sources = Vec::new();
    for (filename, _, path) in segments {
        sources.extend(segment_regions(filename, path)?);
    }
    let scan = WalScan::open_regions(
        sources,
        ScanOptions {
            cipher_for_salt: cipher_for_salt.clone(),
            // Every group is read again frame by frame when it is copied:
            // one frame in memory, however large the transaction.
            group_buffer_bytes: 0,
            ..ScanOptions::new(image.database_id, image.checkpoint_lsn)
        },
    )
    .map_err(Error::from)?;
    rewrite_until(
        scan,
        &restore_sidecar(output_path),
        image.database_id,
        image.checkpoint_lsn,
        target_epoch,
        cipher_for_salt,
    )
}

/// The WAL segments of the version 2 incremental backup `filename` at
/// `path`: after its header, each is its length (u64 LE), then its bytes. A
/// length shorter than a segment header, or longer than the bytes left in
/// the file, is refused before anything is read of it.
fn segment_regions(filename: &str, path: &Path) -> Result<Vec<SegmentSource>> {
    use std::io::{Read, Seek, SeekFrom};

    let failed = |e: std::io::Error| {
        Error::Internal(format!("failed to read incremental backup {filename}: {e}"))
    };
    let mut file = std::fs::File::open(path).map_err(failed)?;
    let file_length = file.metadata().map_err(failed)?.len();
    let mut regions = Vec::new();
    let mut offset = BACKUP_HEADER_SIZE as u64;
    while offset < file_length {
        let left = file_length - offset;
        if left < 8 {
            return Err(Error::Internal(format!(
                "incremental backup {filename} is truncated: {left} bytes at offset {offset} \
                 cannot hold a segment length"
            )));
        }
        let mut length = [0u8; 8];
        file.seek(SeekFrom::Start(offset)).map_err(failed)?;
        file.read_exact(&mut length).map_err(failed)?;
        let length = u64::from_le_bytes(length);
        let left = left - 8;
        if length < SEGMENT_HEADER_BYTES as u64 || length > left {
            return Err(Error::Internal(format!(
                "incremental backup {filename} declares a WAL segment of {length} bytes at \
                 offset {offset}, but a segment holds at least its {SEGMENT_HEADER_BYTES}-byte \
                 header and {left} bytes follow"
            )));
        }
        regions.push(SegmentSource::region(path, offset + 8, length));
        offset += 8 + length;
    }
    Ok(regions)
}

/// The version of the incremental backup file at `path`, from its header.
fn backup_file_version(path: &Path) -> Result<u32> {
    use std::io::Read;

    let mut header = Vec::with_capacity(BACKUP_HEADER_SIZE);
    std::fs::File::open(path)
        .and_then(|file| {
            file.take(BACKUP_HEADER_SIZE as u64)
                .read_to_end(&mut header)
        })
        .map_err(|e| {
            Error::Internal(format!(
                "failed to read incremental backup {}: {e}",
                path.display()
            ))
        })?;
    backup_version(&header)
}

/// Writes the complete groups `scan` yields, up to the first one past
/// `target_epoch`, into a new WAL in `to` of the database `database_id`,
/// starting at `start_lsn`: each group a frame at a time, as it is read,
/// and no group past the target is started. The id is the restored
/// database's, which may differ from the one the backup was taken of.
fn rewrite_until(
    mut scan: WalScan,
    to: &Path,
    database_id: u128,
    start_lsn: u64,
    target_epoch: EpochId,
    cipher_for_salt: Option<CipherForSalt>,
) -> Result<()> {
    use grafeo_common::storage::{LogRecord, read_log_records};

    let write_failed = |e: grafeo_storage::wal::GroupError| {
        Error::Internal(format!("failed to write the restored WAL: {e}"))
    };
    std::fs::create_dir_all(to)
        .map_err(|e| Error::Internal(format!("failed to create the restored WAL: {e}")))?;
    let wal = Wal::open(
        to,
        WalOptions {
            durability: DurabilityMode::NoSync,
            cipher_for_salt,
            points: scan.holds_points(),
            // Not a log an older release wrote, even over its image: the copy
            // kept of that database leaves it out, as this release may have
            // written records the older one refuses.
            over_older_image: true,
            ..WalOptions::new(database_id, start_lsn)
        },
    )
    .map_err(Error::from)?;
    let mut copied_all = true;
    while let Some(mut group) = scan.next_group().map_err(Error::from)? {
        let group_lsn = group.start_lsn();
        let transaction_id = group.transaction_id();
        let not_begun = || {
            Error::Internal(format!(
                "the backed-up group at log position {group_lsn} does not start with its \
                 GroupBegin"
            ))
        };
        // The first payload says the group's epoch: a group past the target
        // is never started.
        let Some(payload) = group.next_payload().map_err(Error::from)? else {
            return Err(not_begun());
        };
        let mut first = None;
        read_log_records(payload, &mut |record| {
            first.get_or_insert(record);
            Ok(())
        })?;
        let Some(LogRecord::GroupBegin(begin)) = first else {
            return Err(not_begun());
        };
        if begin.epoch > target_epoch {
            copied_all = false;
            break;
        }
        let mut writer = wal.begin_group(transaction_id).map_err(write_failed)?;
        writer.push(payload).map_err(write_failed)?;
        while let Some(payload) = group.next_payload().map_err(Error::from)? {
            writer.push(payload).map_err(write_failed)?;
        }
        writer.finish().map_err(write_failed)?;
    }
    if copied_all {
        let end = scan.finish().map_err(Error::from)?;
        if let Some(tail) = end.tail {
            return Err(Error::Internal(format!(
                "the backed-up WAL ends in a damaged group at log position {}: {}",
                tail.lsn, tail.reason
            )));
        }
    }
    wal.sync().map_err(Error::from)?;
    wal.close();
    Ok(())
}

/// The active database header of the restored file at `path`, with the id
/// of its database (from its file header).
struct RestoredImage {
    database_id: u128,
    checkpoint_lsn: u64,
}

/// Reads the [`RestoredImage`] of the file at `path`.
fn restored_header(path: &Path) -> Result<RestoredImage> {
    let mut pages = Vec::with_capacity(3 * PAGE_BYTES);
    std::fs::File::open(path)
        .and_then(|file| file.take(3 * PAGE_BYTES as u64).read_to_end(&mut pages))
        .map_err(|e| {
            Error::Internal(format!(
                "cannot read the restored file {}: {e}",
                path.display()
            ))
        })?;
    let file_header = FileHeaderV3::decode(&pages).map_err(|e| e.wrapped("restore"))?;
    Ok(RestoredImage {
        database_id: file_header.database_id,
        checkpoint_lsn: copied_header(&pages, path)?.checkpoint_lsn,
    })
}

/// The path `<output_path file name>.<suffix>` next to `output_path`.
fn sibling(output_path: &Path, suffix: &str) -> std::path::PathBuf {
    output_path.parent().unwrap_or(Path::new(".")).join(format!(
        "{}.{suffix}",
        output_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("db")
    ))
}

/// Restores the incremental backups `segments` of the WAL format of 0.5.x and
/// 0.6.0-beta.1: replays them up to `target_epoch` with that format's
/// recovery and writes the records as a sidecar WAL of that format, which
/// the restored file's open replays once and retires. Removed in 0.7.0.
fn restore_first_format(
    segments: &[(&str, u32, Vec<u8>)],
    target_epoch: EpochId,
    output_path: &Path,
    ciphers: RestoreCiphers,
) -> Result<()> {
    let wal_dir = sibling(output_path, "restore_wal");
    std::fs::create_dir_all(&wal_dir)
        .map_err(|e| Error::Internal(format!("failed to create restore WAL directory: {e}")))?;

    // Write the frames of each segment to a temp log file for recovery
    for (i, (_, _, incr_data)) in segments.iter().enumerate() {
        if incr_data.len() > BACKUP_HEADER_SIZE {
            let wal_frames = &incr_data[BACKUP_HEADER_SIZE..];
            let wal_file = wal_dir.join(format!("wal_{i:08}.log"));
            std::fs::write(&wal_file, wal_frames).map_err(|e| {
                Error::Internal(format!("failed to write WAL file for restore: {e}"))
            })?;
        }
    }

    // Recover WAL records up to target epoch, then write a trimmed WAL    // Recover WAL records up to target epoch, then write a trimmed WAL
    // that contains only records within the epoch boundary. This ensures
    // that when GrafeoDB::open() replays the sidecar WAL, it does not
    // advance beyond the target epoch.
    let recovery = grafeo_storage::wal::WalRecovery::with_cipher(&wal_dir, ciphers.decrypt);
    let records = recovery.recover_until_epoch(target_epoch)?;

    // Write a single trimmed WAL file containing only the bounded records
    let trimmed_dir = wal_dir.parent().unwrap_or(Path::new(".")).join(format!(
        "{}.trimmed_wal",
        wal_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("wal")
    ));
    std::fs::create_dir_all(&trimmed_dir)
        .map_err(|e| Error::Internal(format!("failed to create trimmed WAL directory: {e}")))?;

    if !records.is_empty() {
        use grafeo_storage::wal::{LpgWal, WalConfig};
        let trimmed_wal =
            LpgWal::with_config_and_cipher(&trimmed_dir, WalConfig::default(), ciphers.encrypt)?;
        for record in &records {
            trimmed_wal.log(record)?;
        }
        trimmed_wal.flush()?;
        drop(trimmed_wal);
    }

    // Remove the original (untrimmed) restore WAL directory
    std::fs::remove_dir_all(&wal_dir)
        .map_err(|e| Error::Internal(format!("failed to remove restore WAL directory: {e}")))?;

    // Move the trimmed WAL to the sidecar location
    let sidecar_dir = restore_sidecar(output_path);
    let sidecar_path = sidecar_dir.as_path();
    if sidecar_path.exists() {
        std::fs::remove_dir_all(sidecar_path)
            .map_err(|e| Error::Internal(format!("failed to remove existing sidecar WAL: {e}")))?;
    }
    std::fs::rename(&trimmed_dir, sidecar_path)
        .map_err(|e| Error::Internal(format!("failed to move WAL to sidecar location: {e}")))?;

    Ok(())
}

/// The WAL ciphers of a restore: one decrypts the segments, the other
/// encrypts the WAL written next to the restored file (the same key, but a
/// cipher cannot be shared between the two).
struct RestoreCiphers {
    decrypt: Option<WalCipher>,
    encrypt: Option<WalCipher>,
    /// The ciphers of the WAL segments, for a chain of the current format.
    segments: Option<CipherForSalt>,
}

/// Checks `keys` against the full backup at `path` before a restore writes
/// anything, and returns the WAL ciphers of the backup's database (`None`
/// for an unencrypted backup).
///
/// An encrypted backup restored without a key is refused when
/// `has_segments` (its segments cannot be read); without segments the
/// restore only copies the encrypted file. A key is checked by opening the
/// backup with it, which decrypts its directory, and is refused for a backup
/// that is not encrypted.
fn restore_ciphers(path: &Path, keys: &DatabaseKeys, has_segments: bool) -> Result<RestoreCiphers> {
    let plain = RestoreCiphers {
        decrypt: None,
        encrypt: None,
        segments: None,
    };
    // A full backup taken by 0.5.x is a 0.5.x file, which is never encrypted.
    let encrypted = match detect(path)? {
        OnDisk::Current => {
            let mut page = Vec::with_capacity(4096);
            std::fs::File::open(path)
                .and_then(|file| file.take(4096).read_to_end(&mut page))
                .map_err(|e| {
                    Error::Internal(format!(
                        "cannot read the full backup {}: {e}",
                        path.display()
                    ))
                })?;
            let header = FileHeaderV3::decode(&page).map_err(|e| match e {
                Error::Corruption(_) => e.wrapped("full backup").in_file(path),
                other => other.wrapped(format_args!("full backup {}", path.display())),
            })?;
            header.encrypted.then_some(header.database_id)
        }
        _ => None,
    };
    match (encrypted, keys.is_encrypted()) {
        (None, false) => Ok(plain),
        (None, true) => Err(Error::InvalidValue(format!(
            "the backup {} is not encrypted: restore it with `GrafeoDB::restore_to_epoch`, \
             without a key",
            path.display()
        ))),
        (Some(_), false) if has_segments => Err(Error::InvalidValue(format!(
            "the backup {} is of an encrypted database, and its incremental segments can only \
             be replayed with its key: restore it with `GrafeoDB::restore_to_epoch_with`",
            path.display()
        ))),
        (Some(_), false) => Ok(plain),
        (Some(database_id), true) => {
            GrafeoFileManager::open_read_only_with_cipher_for(path, |id| keys.container_cipher(id))
                .and_then(|backup| backup.close())
                .map_err(|e| {
                    Error::InvalidValue(format!(
                        "the key does not open the backup {}: {e}",
                        path.display()
                    ))
                })?;
            Ok(RestoreCiphers {
                decrypt: keys.wal_cipher(database_id),
                encrypt: keys.wal_cipher(database_id),
                segments: keys.wal_segment_ciphers(database_id),
            })
        }
    }
}

// ── Tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use grafeo_storage::wal::SegmentHeader;
    use tempfile::TempDir;

    #[test]
    fn test_manifest_new() {
        let manifest = BackupManifest::new();
        assert_eq!(manifest.version, 2, "a new manifest is a JSON manifest");
        assert!(manifest.segments.is_empty());
        assert!(manifest.latest_full().is_none());
        assert!(manifest.epoch_range().is_none());
    }

    #[test]
    fn test_manifest_with_segments() {
        let mut manifest = BackupManifest::new();
        manifest.segments.push(BackupSegment {
            kind: BackupKind::Full,
            filename: "backup_full_0000.grafeo".to_string(),
            start_epoch: EpochId::new(0),
            end_epoch: EpochId::new(100),
            checksum: 12345,
            size_bytes: 1024,
            created_at_ms: 1000,
            end_wal_lsn: None,
        });
        manifest.segments.push(BackupSegment {
            kind: BackupKind::Incremental,
            filename: "backup_incr_0001.wal".to_string(),
            start_epoch: EpochId::new(101),
            end_epoch: EpochId::new(200),
            checksum: 67890,
            size_bytes: 256,
            created_at_ms: 2000,
            end_wal_lsn: None,
        });

        let full = manifest.latest_full().unwrap();
        assert_eq!(full.end_epoch, EpochId::new(100));

        let incrs = manifest.incrementals_after(EpochId::new(100));
        assert_eq!(incrs.len(), 1);
        assert_eq!(incrs[0].start_epoch, EpochId::new(101));

        let (start, end) = manifest.epoch_range().unwrap();
        assert_eq!(start, EpochId::new(0));
        assert_eq!(end, EpochId::new(200));
    }

    /// A chain of a full segment of epochs 0 to 19 and an incremental one of
    /// 20 to 88.
    fn chain() -> BackupManifest {
        let mut manifest = BackupManifest::new();
        manifest.segments.push(BackupSegment {
            kind: BackupKind::Full,
            filename: "backup_full_0000.grafeo".to_string(),
            start_epoch: EpochId::new(0),
            end_epoch: EpochId::new(19),
            checksum: 88,
            size_bytes: 4096,
            created_at_ms: 1_791_331_200_000,
            end_wal_lsn: None,
        });
        manifest.segments.push(BackupSegment {
            kind: BackupKind::Incremental,
            filename: "backup_incr_0001.wal".to_string(),
            start_epoch: EpochId::new(20),
            end_epoch: EpochId::new(88),
            checksum: 3,
            size_bytes: 319,
            created_at_ms: 1_791_331_288_000,
            end_wal_lsn: None,
        });
        manifest
    }

    /// Every field of every segment.
    fn fields(manifest: &BackupManifest) -> Vec<(BackupKind, String, u64, u64, u32, u64, u64)> {
        manifest
            .segments
            .iter()
            .map(|segment| {
                (
                    segment.kind,
                    segment.filename.clone(),
                    segment.start_epoch.as_u64(),
                    segment.end_epoch.as_u64(),
                    segment.checksum,
                    segment.size_bytes,
                    segment.created_at_ms,
                )
            })
            .collect()
    }

    /// `chain()` as `write_manifest` writes it.
    const MANIFEST_JSON: &str = r#"{
  "version": 2,
  "segments": [
    {
      "kind": "Full",
      "filename": "backup_full_0000.grafeo",
      "start_epoch": 0,
      "end_epoch": 19,
      "checksum": 88,
      "size_bytes": 4096,
      "created_at_ms": 1791331200000
    },
    {
      "kind": "Incremental",
      "filename": "backup_incr_0001.wal",
      "start_epoch": 20,
      "end_epoch": 88,
      "checksum": 3,
      "size_bytes": 319,
      "created_at_ms": 1791331288000
    }
  ]
}"#;

    /// A cursor at epoch 88 and log sequence 3, as `write_backup_cursor`
    /// writes it.
    const CURSOR_JSON: &str = r#"{
  "backed_up_epoch": 88,
  "log_sequence": 3,
  "timestamp_ms": 1791331288000
}"#;

    fn cursor_fields(cursor: &BackupCursor) -> (u64, u64, u64) {
        (
            cursor.backed_up_epoch.as_u64(),
            cursor.log_sequence,
            cursor.timestamp_ms,
        )
    }

    /// The manifest is written as JSON, the file its name promises, and
    /// reads back with every field.
    #[test]
    fn a_manifest_is_written_as_json_and_reads_back() {
        let dir = TempDir::new().unwrap();
        write_manifest(dir.path(), &chain()).unwrap();
        let written = std::fs::read_to_string(dir.path().join(MANIFEST_FILENAME)).unwrap();
        assert_eq!(written, MANIFEST_JSON);

        let loaded = read_manifest(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.version, 2);
        assert_eq!(fields(&loaded), fields(&chain()));
    }

    /// A manifest from a later 0.6 release, with fields this one does not
    /// know at the top and in a segment, reads: the unknown fields are
    /// ignored.
    #[test]
    fn a_json_manifest_with_fields_this_release_does_not_know_reads() {
        let dir = TempDir::new().unwrap();
        let later = MANIFEST_JSON
            .replacen(
                r#""version": 2,"#,
                r#""version": 2, "compression": "zstd", "database": {"name": "prague"},"#,
                1,
            )
            .replacen(
                r#""created_at_ms": 1791331200000"#,
                r#""created_at_ms": 1791331200000, "database_id": 19, "parent": null"#,
                1,
            );
        assert_ne!(later, MANIFEST_JSON, "the extra fields are in");
        std::fs::write(dir.path().join(MANIFEST_FILENAME), later).unwrap();

        let loaded = read_manifest(dir.path()).unwrap().unwrap();
        assert_eq!(loaded.version, 2);
        assert_eq!(fields(&loaded), fields(&chain()));
    }

    /// A manifest of a format version above 2 is refused, not read as far as
    /// its fields happen to match.
    #[test]
    fn a_manifest_of_a_newer_format_version_is_refused() {
        let dir = TempDir::new().unwrap();
        let newer = MANIFEST_JSON.replacen(r#""version": 2"#, r#""version": 3"#, 1);
        std::fs::write(dir.path().join(MANIFEST_FILENAME), newer).unwrap();

        let error = read_manifest(dir.path()).unwrap_err().to_string();
        assert!(
            error.contains("format version 3") && error.contains("newer release"),
            "{error}"
        );
    }

    #[test]
    fn test_manifest_not_found() {
        let dir = TempDir::new().unwrap();
        assert!(read_manifest(dir.path()).unwrap().is_none());
    }

    /// The cursor is written as JSON and reads back with every field.
    #[test]
    fn a_cursor_is_written_as_json_and_reads_back() {
        let dir = TempDir::new().unwrap();
        let cursor = BackupCursor {
            backed_up_epoch: EpochId::new(88),
            log_sequence: 3,
            wal_lsn: None,
            timestamp_ms: 1_791_331_288_000,
        };
        write_backup_cursor(dir.path(), &cursor).unwrap();
        let written = std::fs::read_to_string(dir.path().join(BACKUP_CURSOR_FILENAME)).unwrap();
        assert_eq!(written, CURSOR_JSON);

        let loaded = read_backup_cursor(dir.path()).unwrap().unwrap();
        assert_eq!(cursor_fields(&loaded), (88, 3, 1_791_331_288_000));
    }

    /// A cursor with a field this release does not know reads.
    #[test]
    fn a_json_cursor_with_fields_this_release_does_not_know_reads() {
        let dir = TempDir::new().unwrap();
        let later = CURSOR_JSON.replacen(
            r#""log_sequence": 3,"#,
            r#""log_sequence": 3, "wal_format": 2, "segments": [19, 88],"#,
            1,
        );
        assert_ne!(later, CURSOR_JSON, "the extra fields are in");
        std::fs::write(dir.path().join(BACKUP_CURSOR_FILENAME), later).unwrap();

        let loaded = read_backup_cursor(dir.path()).unwrap().unwrap();
        assert_eq!(cursor_fields(&loaded), (88, 3, 1_791_331_288_000));
    }

    /// A backup manifest as 0.5.x wrote it (bincode, standard config): a
    /// full segment of epochs 3 to 19 and an incremental one of 20 to 88.
    const MANIFEST_BINCODE_0_5: [u8; 79] = [
        1, 2, 0, 23, 98, 97, 99, 107, 117, 112, 95, 102, 117, 108, 108, 95, 48, 48, 48, 51, 46,
        103, 114, 97, 102, 101, 111, 3, 19, 88, 251, 0, 16, 253, 0, 236, 168, 19, 161, 1, 0, 0, 1,
        20, 98, 97, 99, 107, 117, 112, 95, 105, 110, 99, 114, 95, 48, 48, 50, 48, 46, 119, 97, 108,
        20, 88, 3, 251, 63, 1, 253, 192, 67, 170, 19, 161, 1, 0, 0,
    ];

    /// A backup cursor as 0.5.x wrote it: epoch 88, log sequence 3.
    const CURSOR_BINCODE_0_5: [u8; 11] = [88, 3, 253, 192, 67, 170, 19, 161, 1, 0, 0];

    /// The bincode manifest and cursor that 0.5.x wrote (under the same file
    /// names) still read, the manifest as format version 2, which it is
    /// written in next. `tests/backup_restore.rs` restores a whole chain
    /// that 0.5.44 wrote.
    #[test]
    fn a_bincode_manifest_and_cursor_as_0_5_x_wrote_them_still_read() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join(MANIFEST_FILENAME), MANIFEST_BINCODE_0_5).unwrap();
        std::fs::write(dir.path().join(BACKUP_CURSOR_FILENAME), CURSOR_BINCODE_0_5).unwrap();

        let manifest = read_manifest(dir.path()).unwrap().unwrap();
        assert_eq!(manifest.version, 2, "read as the format it is written in");
        assert_eq!(
            fields(&manifest),
            [
                (
                    BackupKind::Full,
                    "backup_full_0003.grafeo".to_string(),
                    3,
                    19,
                    88,
                    4096,
                    1_791_331_200_000
                ),
                (
                    BackupKind::Incremental,
                    "backup_incr_0020.wal".to_string(),
                    20,
                    88,
                    3,
                    319,
                    1_791_331_288_000
                ),
            ]
        );

        let cursor = read_backup_cursor(dir.path()).unwrap().unwrap();
        assert_eq!(cursor_fields(&cursor), (88, 3, 1_791_331_288_000));
    }

    /// A bincode cursor of epoch 123 starts with `{`, as JSON does: it is
    /// still read as bincode.
    #[test]
    fn a_bincode_cursor_that_starts_like_json_still_reads() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join(BACKUP_CURSOR_FILENAME), [b'{', 3, 19]).unwrap();

        let cursor = read_backup_cursor(dir.path()).unwrap().unwrap();
        assert_eq!(cursor_fields(&cursor), (123, 3, 19));
    }

    /// A damaged manifest or cursor is refused: a torn JSON file, and bincode
    /// that is not exactly one 0.5.x value.
    #[test]
    fn a_manifest_or_cursor_that_is_neither_json_nor_0_5_x_bincode_is_refused() {
        let dir = TempDir::new().unwrap();
        let manifest = |bytes: &[u8]| {
            std::fs::write(dir.path().join(MANIFEST_FILENAME), bytes).unwrap();
            read_manifest(dir.path())
                .map(|_| ())
                .unwrap_err()
                .to_string()
        };

        let torn = manifest(&MANIFEST_JSON.as_bytes()[..88]);
        assert!(
            torn.contains("neither JSON") && torn.contains("0.5.x bincode manifest"),
            "{torn}"
        );
        let mut trailing = MANIFEST_BINCODE_0_5.to_vec();
        trailing.push(19);
        let trailing = manifest(&trailing);
        assert!(trailing.contains("1 bytes left over"), "{trailing}");
        let mut version_2 = MANIFEST_BINCODE_0_5;
        version_2[0] = 2;
        let version_2 = manifest(&version_2);
        assert!(version_2.contains("0.5.x wrote version 1"), "{version_2}");

        std::fs::write(
            dir.path().join(BACKUP_CURSOR_FILENAME),
            &CURSOR_JSON.as_bytes()[..19],
        )
        .unwrap();
        let cursor = read_backup_cursor(dir.path())
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(
            cursor.contains("neither JSON") && cursor.contains("0.5.x bincode cursor"),
            "{cursor}"
        );
    }

    #[test]
    fn test_backup_cursor_not_found() {
        let dir = TempDir::new().unwrap();
        assert!(read_backup_cursor(dir.path()).unwrap().is_none());
    }

    #[test]
    fn test_backup_header_round_trip() {
        let mut buf = Vec::new();
        write_backup_header(&mut buf, EpochId::new(101), EpochId::new(200), 500);
        assert_eq!(buf.len(), BACKUP_HEADER_SIZE);

        let (start, end, count) = read_backup_header(&buf).unwrap();
        assert_eq!(start, EpochId::new(101));
        assert_eq!(end, EpochId::new(200));
        assert_eq!(count, 500);
    }

    #[test]
    fn test_backup_header_invalid_magic() {
        let data = vec![
            0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
        ];
        assert!(read_backup_header(&data).is_err());
    }

    #[test]
    fn test_backup_header_too_short() {
        let data = vec![0, 0, 0, 0];
        assert!(read_backup_header(&data).is_err());
    }

    /// The kinds are stored by name: a manifest names them as written here.
    #[test]
    fn backup_kinds_are_stored_by_name() {
        for (kind, name) in [
            (BackupKind::Full, r#""Full""#),
            (BackupKind::Incremental, r#""Incremental""#),
        ] {
            assert_eq!(serde_json::to_string(&kind).unwrap(), name);
            assert_eq!(serde_json::from_str::<BackupKind>(name).unwrap(), kind);
        }
    }

    #[test]
    fn test_do_restore_to_epoch_refuses_existing_output() {
        let dir = TempDir::new().unwrap();
        let backup_dir = dir.path().join("backup");
        std::fs::create_dir_all(&backup_dir).unwrap();

        // A pre-existing database file at the restore target must be refused
        // before any copy/overwrite happens (the guard fires ahead of manifest
        // reading, so no real backup chain is needed for this case).
        let output_path = dir.path().join("live.grafeo");
        std::fs::write(&output_path, b"existing database, must not be clobbered").unwrap();

        let err = do_restore_to_epoch(
            &backup_dir,
            EpochId::new(0),
            &output_path,
            &DatabaseKeys::none(),
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("already exists"),
            "expected refuse-if-exists error, got: {msg}"
        );

        // The existing file must be left untouched by the refused restore.
        assert_eq!(
            std::fs::read(&output_path).unwrap(),
            b"existing database, must not be clobbered"
        );
    }

    #[test]
    fn test_do_restore_to_epoch_refuses_existing_sidecar() {
        let dir = TempDir::new().unwrap();
        let backup_dir = dir.path().join("backup");
        std::fs::create_dir_all(&backup_dir).unwrap();

        // No `.grafeo` file, but a leftover sidecar WAL at the target is still a
        // non-fresh path: restoring would delete it.
        let output_path = dir.path().join("live.grafeo");
        let sidecar = dir.path().join("live.grafeo.wal");
        std::fs::create_dir_all(&sidecar).unwrap();

        let err = do_restore_to_epoch(
            &backup_dir,
            EpochId::new(0),
            &output_path,
            &DatabaseKeys::none(),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("already exists"),
            "expected refuse-if-exists error for leftover sidecar, got: {err}"
        );
        assert!(
            sidecar.exists(),
            "refused restore must leave the sidecar in place"
        );
    }

    /// The log a restore writes counts as this release's, so the copy kept of
    /// an older release's full backup never holds an increment of this one.
    #[test]
    fn a_restored_log_is_no_older_release_s() {
        let dir = TempDir::new().unwrap();
        let backups = dir.path().join("backups");
        let db = crate::GrafeoDB::open(dir.path().join("live.grafeo")).unwrap();
        db.execute("INSERT (:City {name: 'Amsterdam'})").unwrap();
        db.backup_full(&backups).unwrap();
        db.execute("INSERT (:City {name: 'Berlin'})").unwrap();
        let epoch = db.backup_incremental(&backups).unwrap().end_epoch;
        db.close().unwrap();

        let restored = dir.path().join("restored.grafeo");
        do_restore_to_epoch(&backups, epoch, &restored, &DatabaseKeys::none()).unwrap();
        let log = dir.path().join("restored.grafeo.wal");
        let segments = list_wal_directory(&log).unwrap().segments;
        assert!(!segments.is_empty(), "the increment is in the log");
        for (_, path) in segments {
            let header = SegmentHeader::decode(&std::fs::read(&path).unwrap(), &path).unwrap();
            assert!(header.over_older_image, "{}", path.display());
        }
    }
}

#[cfg(test)]
mod catalogue {
    //! Class test 0: the catalogue of this file's enums (`tests/catalogue/`), as the class tests
    //! read it.

    use super::BackupKind;

    /// Takes the variant list once: an exhaustive match, which fails to compile when the enum gains a
    /// variant this list does not name, and the names, which the test holds to the checked-in file.
    macro_rules! catalogue {
        ($name_of:ident, $names:ident, $enum:ident: $($variant:ident),+ $(,)?) => {
            fn $name_of(value: &$enum) -> &'static str {
                match value {
                    $($enum::$variant { .. } => stringify!($variant),)+
                }
            }
            const $names: &[&str] = &[$(stringify!($variant)),+];
        };
    }

    /// The names a catalogue file lists: one per line, `#` lines and blank lines aside.
    fn listed(file: &str) -> Vec<&str> {
        file.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect()
    }

    catalogue!(
        backup_kind_name,
        BACKUP_KIND_NAMES,
        BackupKind: Full, Incremental
    );

    #[test]
    fn backup_kind_catalogue_names_every_variant() {
        std::hint::black_box(backup_kind_name as fn(&BackupKind) -> &'static str);
        let file = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/catalogue/backup_kind.txt"
        ));
        assert_eq!(listed(file), BACKUP_KIND_NAMES);
    }
}
