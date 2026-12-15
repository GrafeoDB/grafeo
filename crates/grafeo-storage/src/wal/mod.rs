//! Write-Ahead Log - your safety net for crashes.
//!
//! Every mutation goes to the WAL before being applied to the main store.
//! If you crash mid-transaction, [`WalRecovery`] replays the log to restore
//! a consistent state. No committed data is lost.
//!
//! | Durability mode | What it does | When to use |
//! | --------------- | ------------ | ----------- |
//! | [`Sync`](DurabilityMode::Sync) | fsync after every commit | Can't lose any data |
//! | [`Batch`](DurabilityMode::Batch) | Periodic fsync | Balance of safety and speed |
//! | [`Adaptive`](DurabilityMode::Adaptive) | Self-tuning background sync | Variable disk latency |
//! | [`NoSync`](DurabilityMode::NoSync) | Let OS decide | Testing, when speed matters most |
//!
//! ## Adaptive Mode
//!
//! For workloads with variable disk latency, use [`Adaptive`](DurabilityMode::Adaptive)
//! mode with an [`AdaptiveFlusher`]:
//!
//! ```no_run
//! use grafeo_storage::wal::{WalManager, WalConfig, DurabilityMode, AdaptiveFlusher};
//! use std::sync::Arc;
//!
//! # fn main() -> grafeo_common::utils::error::Result<()> {
//! let config = WalConfig {
//!     durability: DurabilityMode::Adaptive { target_interval_ms: 100 },
//!     ..Default::default()
//! };
//! let wal = Arc::new(WalManager::with_config("wal_dir", config)?);
//! let flusher = AdaptiveFlusher::new(Arc::clone(&wal), 100);
//!
//! // Use wal normally - flusher handles background syncing
//! // Drop flusher for graceful shutdown with final flush
//! # Ok(())
//! # }
//! ```
//!
//! Choose [`WalManager`] for sync code, and `AsyncWalManager` (with the
//! `async-storage` feature, deprecated since 0.6.1) for async.
//!
//! ## WAL v2
//!
//! The 0.6 log, the sidecar WAL the engine writes: segment files named after the
//! log position (LSN) of their first frame, each with a 128-byte header that
//! names its database ([`SegmentHeader`]), holding frames with a 25-byte
//! header ([`FrameHeader`]). A transaction is one contiguous group of frames,
//! FIRST to LAST; the LAST frame is its commit marker. The storage layer
//! treats records as opaque bytes.
//!
//! - [`Wal`] writes groups through a [`GroupWriter`]: a failed write cuts the
//!   group back, a failed sync poisons the writer ([`GroupError`]).
//! - [`WalScan`] returns complete groups in log order, cuts torn tails
//!   ([`ScanEnd::cut_torn_tail`]) and refuses damage, gaps and the WAL of
//!   another database ([`WalError`]).
//! - Encrypted segments derive their key from a per-segment salt
//!   ([`CipherForSalt`]); each frame's associated data binds its position
//!   ([`frame_aad`]), and its checksum covers the ciphertext.

/// The file in a WAL directory where the engine keeps its backup cursor:
/// the log position up to which backups hold the WAL.
pub const BACKUP_CURSOR_FILE: &str = "backup_cursor.meta";

/// The name of a change data capture consumer's cursor, whose file in a WAL
/// directory is `cdc_cursor_<name>.json`: 1 to 64 of `a` to `z`, `0` to `9`,
/// `-` and `_`, so the name never leaves the directory.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CdcCursorName(String);

impl CdcCursorName {
    /// The name of the one cursor there is today.
    pub const DEFAULT: &'static str = "default";

    /// The cursor name `name`.
    ///
    /// # Errors
    ///
    /// [`WalError::InvalidCursorName`] when `name` is empty, longer than 64
    /// characters, or holds a character other than `a` to `z`, `0` to `9`,
    /// `-` and `_`.
    pub fn new(name: &str) -> Result<Self, WalError> {
        if is_cdc_cursor_name(name) {
            Ok(Self(name.to_string()))
        } else {
            Err(WalError::InvalidCursorName {
                name: name.to_string(),
            })
        }
    }

    /// The name of the cursor's file: `cdc_cursor_<name>.json`.
    #[must_use]
    pub fn file_name(&self) -> String {
        format!("cdc_cursor_{}.json", self.0)
    }
}

/// The cursor of the default consumer, [`CdcCursorName::DEFAULT`].
impl Default for CdcCursorName {
    fn default() -> Self {
        Self(Self::DEFAULT.to_string())
    }
}

/// Whether `name` is a valid [`CdcCursorName`].
fn is_cdc_cursor_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| matches!(byte, b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_'))
}

/// Whether `name` is exactly the file name of a CDC cursor
/// ([`CdcCursorName::file_name`]).
#[must_use]
pub fn is_cdc_cursor_file(name: &str) -> bool {
    name.strip_prefix("cdc_cursor_")
        .and_then(|rest| rest.strip_suffix(".json"))
        .is_some_and(is_cdc_cursor_name)
}

#[cfg(feature = "async-storage")]
mod async_log;
#[cfg(feature = "async-storage")]
mod async_typed;
mod cipher;
mod error;
mod flusher;
mod frame;
mod log;
mod reader;
mod record;
mod recovery;
mod segment;
mod typed;
mod writer;

#[cfg(feature = "async-storage")]
pub use async_log::AsyncWalManager;
#[cfg(feature = "async-storage")]
pub use async_typed::{AsyncLpgWal, AsyncTypedWal};
pub use cipher::{CipherForSalt, FRAME_AAD_BYTES, frame_aad};
pub use error::{GroupError, WalError};
pub use flusher::{AdaptiveFlusher, FlusherStats};
pub use frame::{
    FRAME_HEADER_BYTES, FRAME_PROLOGUE_BYTES, FRAME_TARGET, FrameFlags, FrameHeader,
    MAX_FRAME_PAYLOAD, MAX_FRAME_RECORD_BYTES, SEALED_OVERHEAD,
};
pub use log::{CheckpointMetadata, DurabilityMode, WalCipher, WalConfig, WalManager};
pub use reader::{
    GROUP_BUFFER_BYTES, GroupFrames, ScanEnd, ScanOptions, SegmentSource, Tail, TailKind, WalScan,
    set_aside_end,
};
pub use record::{
    GraphTypeAlterationKind, NamedConstraintKind, PropertyAlterationKind, TypeConstraintKind,
    WalEntry, WalRecord,
};
pub use recovery::{RecoveredWal, WalRecovery};
pub use segment::{
    DirectoryLock, KEY_CHECK_AAD_BYTES, KEY_CHECK_BYTES, SALT_BYTES, SEGMENT_HEADER_BYTES,
    SEGMENT_MAGIC, SEGMENT_VERSION, SegmentHeader, WalDirectory, first_segment_header,
    is_segment_temp_file_name, is_unfinished_segment, list_wal_directory, lock_wal_directory,
    older_release_segments, parse_segment_file_name, segment_file_name, segment_may_hold_frames,
    segment_temp_file_name, stored_key_check_aad,
};
pub use typed::{LpgWal, TypedWal};
pub use writer::{DEFAULT_SEGMENT_BYTES, GroupEnd, GroupWriter, Waker, Wal, WalOptions};
