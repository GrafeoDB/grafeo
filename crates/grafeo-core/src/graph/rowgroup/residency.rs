//! Where the parts of a row group are (#713): in memory, or only in the
//! database file, read back at first use.
//!
//! A part is what one store row group holds of one kind ([`PartKind`]), read
//! from the chunks its [`ChunkRefs`] name. A read or a write that meets a
//! part on file stops with [`Missing`] before it changes or returns anything;
//! the store loads the part and runs it again.

use std::num::NonZeroU64;
use std::sync::atomic::Ordering;

use grafeo_common::change::Table;
use grafeo_common::storage::{ChunkFetch, ChunkMeta, ChunkPlace};
use smallvec::SmallVec;

/// A chunk of the database file a part is read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChunkRef {
    /// What the chunk holds, as its directory entry says.
    pub(crate) meta: ChunkMeta,
    /// Where it is stored.
    pub(crate) place: ChunkPlace,
}

/// The chunks a part is read from, rows ascending; empty for a part that has
/// no chunk in the active image (built in memory, or a store without a
/// file).
pub(crate) type ChunkRefs = SmallVec<[ChunkRef; 1]>;

/// Which part of a row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum PartKind {
    /// The rows' versions.
    Versions,
    /// One label's bitmap of a node group.
    Label(u32),
    /// One chunk of a property column.
    ColumnChunk {
        /// The property key's id.
        key: u32,
        /// The chunk's index in the column.
        chunk: u32,
    },
    /// A node group's adjacency in one direction.
    Adjacency {
        /// Outgoing, or incoming.
        outgoing: bool,
    },
    /// An edge group's endpoints and types.
    Ends,
    /// Every part of a group that holds `History` chunks: loaded together,
    /// with its history restored, and pinned while chains or stamps live.
    Whole,
}

impl std::fmt::Display for PartKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Versions => write!(f, "versions"),
            Self::Label(label) => write!(f, "label {label}"),
            Self::ColumnChunk { key, chunk } => write!(f, "column {key} chunk {chunk}"),
            Self::Adjacency { outgoing: true } => write!(f, "outgoing adjacency"),
            Self::Adjacency { outgoing: false } => write!(f, "incoming adjacency"),
            Self::Ends => write!(f, "ends"),
            Self::Whole => write!(f, "whole"),
        }
    }
}

/// A read or a write met a part on file: what to load before trying again.
/// Nothing changed.
///
/// Two words, so a `Result` that carries it stays two words and returns in
/// registers on the read path: `head` holds the kind's tag (bits 0..3, never
/// 0), the table (bit 3) and the group (bits 4..52: every store group is a
/// `u64` id divided by [`ROWS_PER_GROUP`](super::ROWS_PER_GROUP), so below
/// 2^48); `tail` holds the kind's fields, the first in bits 0..32 and a
/// chunk in bits 32..64.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Missing {
    head: NonZeroU64,
    tail: u64,
}

/// The groups `Missing` can name: every group of an id.
const GROUP_LIMIT: u64 = 1 << 48;

const _: () = assert!(u64::MAX / super::ROWS_PER_GROUP < GROUP_LIMIT);

impl Missing {
    /// The miss of part `kind` of row group `group` of `table`.
    #[inline]
    pub(crate) fn new(table: Table, group: u64, kind: PartKind) -> Self {
        debug_assert!(group < GROUP_LIMIT, "group {group} is not an id's group");
        let (tag, first, second): (u64, u32, u32) = match kind {
            PartKind::Versions => (1, 0, 0),
            PartKind::Label(label) => (2, label, 0),
            PartKind::ColumnChunk { key, chunk } => (3, key, chunk),
            PartKind::Adjacency { outgoing } => (4, u32::from(outgoing), 0),
            PartKind::Ends => (5, 0, 0),
            PartKind::Whole => (6, 0, 0),
        };
        let table = match table {
            Table::Nodes => 0,
            Table::Edges => 1 << 3,
        };
        let head = tag | table | group << 4;
        Self {
            head: NonZeroU64::new(head).expect("a tag is never 0"),
            tail: u64::from(first) | u64::from(second) << 32,
        }
    }

    /// The same miss for part `kind` of its group.
    #[inline]
    pub(crate) fn with_kind(self, kind: PartKind) -> Self {
        Self::new(self.table(), self.group(), kind)
    }

    /// The part's table.
    #[inline]
    pub(crate) fn table(self) -> Table {
        if self.head.get() & 1 << 3 == 0 {
            Table::Nodes
        } else {
            Table::Edges
        }
    }

    /// Its store row group.
    #[inline]
    pub(crate) fn group(self) -> u64 {
        self.head.get() >> 4
    }

    /// Which part.
    #[inline]
    pub(crate) fn kind(self) -> PartKind {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "each half of tail is a u32"
        )]
        let (first, second) = (self.tail as u32, (self.tail >> 32) as u32);
        match self.head.get() & 0b111 {
            1 => PartKind::Versions,
            2 => PartKind::Label(first),
            3 => PartKind::ColumnChunk {
                key: first,
                chunk: second,
            },
            4 => PartKind::Adjacency {
                outgoing: first != 0,
            },
            5 => PartKind::Ends,
            _ => PartKind::Whole,
        }
    }
}

impl std::fmt::Debug for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Missing")
            .field("table", &self.table())
            .field("group", &self.group())
            .field("kind", &self.kind())
            .finish()
    }
}

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the {} of {:?} row group {} is on file",
            self.kind(),
            self.table(),
            self.group()
        )
    }
}

impl Missing {
    /// The internal error of a miss where every part is in memory by
    /// construction (the open, before it gives any part refs): a bug.
    pub(crate) fn unexpected(self) -> grafeo_common::utils::error::Error {
        grafeo_common::utils::error::Error::Internal(format!("{self}, where nothing is"))
    }
}

/// What a read that can fail on its own stops on: a part to load before it
/// runs again, or its own error.
#[derive(Debug)]
pub(crate) enum ReadError {
    /// Load this part, then read again.
    OnFile(Missing),
    /// The read failed.
    Failed(grafeo_common::utils::error::Error),
}

impl From<Missing> for ReadError {
    fn from(missing: Missing) -> Self {
        Self::OnFile(missing)
    }
}

impl From<grafeo_common::utils::error::Error> for ReadError {
    fn from(error: grafeo_common::utils::error::Error) -> Self {
        Self::Failed(error)
    }
}

/// A write met a part on file after `missing_for` said every part it
/// touches is in memory: a bug the write reports, refused before or undone
/// with its statement.
impl From<Missing> for crate::graph::apply::ApplyError {
    fn from(missing: Missing) -> Self {
        Self::Refused(format!("{missing}: a write must load it first"))
    }
}

/// What an [`install`](Part::install) did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Installed {
    /// The value is in.
    Done,
    /// A concurrent load put it in first: the value given is dropped.
    Raced,
    /// A checkpoint gave the part other chunks since the load read its refs:
    /// the value given is dropped, and the load reads the new ones.
    Moved,
}

/// A part of a row group: in memory, or only in the file.
#[derive(Debug)]
pub(crate) struct Part<T> {
    /// `None`: on file, read from `refs` at first use.
    value: Option<T>,
    /// The chunks of the active image it is read from.
    refs: ChunkRefs,
}

impl<T> Part<T> {
    /// A part in memory without chunks: pinned until a checkpoint gives it
    /// some.
    pub(crate) fn in_memory(value: T) -> Self {
        Self {
            value: Some(value),
            refs: ChunkRefs::new(),
        }
    }

    /// A part in memory, read from `refs`.
    #[cfg(test)]
    pub(crate) fn loaded(value: T, refs: ChunkRefs) -> Self {
        Self {
            value: Some(value),
            refs,
        }
    }

    /// A part of a group on file that is read with the rest of it
    /// (`PartKind::Whole`), which holds its chunks.
    pub(crate) fn on_file_whole() -> Self {
        Self {
            value: None,
            refs: ChunkRefs::new(),
        }
    }

    /// Adds `chunk` to those an open leaves the part in, whatever it held;
    /// whether it is the first.
    pub(crate) fn leave_on_file(&mut self, chunk: ChunkRef) -> bool {
        self.refs.push(chunk);
        self.value.take().is_some()
    }

    /// The value; `None` when on file.
    #[inline]
    pub(crate) fn get(&self) -> Option<&T> {
        self.value.as_ref()
    }

    /// The value to change; `None` when on file.
    #[inline]
    pub(crate) fn get_mut(&mut self) -> Option<&mut T> {
        self.value.as_mut()
    }

    /// Whether it is in memory.
    pub(crate) fn is_resident(&self) -> bool {
        self.value.is_some()
    }

    /// Whether it is in memory and has chunks to be read from again. The
    /// rest of the clean rule is its group's (`part_load`).
    pub(crate) fn has_file_copy(&self) -> bool {
        self.value.is_some() && !self.refs.is_empty()
    }

    /// The chunks it is read from.
    pub(crate) fn refs(&self) -> &ChunkRefs {
        &self.refs
    }

    /// Gives it the chunks a checkpoint wrote it to: only a part in memory
    /// gets none, as the publish checks first
    /// (`Inner::unplaced_on_file`).
    pub(crate) fn set_refs(&mut self, refs: ChunkRefs) {
        self.refs = refs;
    }

    /// Puts `value` in, when the part is on file and still read from `refs`.
    pub(crate) fn install(&mut self, refs: &ChunkRefs, value: T) -> Installed {
        if self.value.is_some() {
            Installed::Raced
        } else if &self.refs != refs {
            Installed::Moved
        } else {
            self.value = Some(value);
            Installed::Done
        }
    }

    #[cfg(feature = "testing-residency")]
    /// Back to the file with the rest of its group (`PartKind::Whole`),
    /// which holds its chunks: the value, to be dropped outside the lock.
    pub(crate) fn evict_with_group(&mut self) -> Option<T> {
        self.value.take()
    }

    #[cfg(any(test, feature = "testing-residency"))]
    /// Back to the file, when it has chunks to be read from: the value is
    /// returned to be dropped outside the lock.
    pub(crate) fn evict(&mut self) -> Option<T> {
        if !self.has_file_copy() {
            return None;
        }
        self.value.take()
    }
}

/// The database file a store reads its parts on file from, once attached.
#[derive(Default)]
pub(crate) struct Files(pub(crate) std::sync::OnceLock<std::sync::Arc<dyn ChunkFetch>>);

impl std::fmt::Debug for Files {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.get().is_some() {
            "Files(attached)"
        } else {
            "Files(none)"
        })
    }
}

/// What the store's loads did, for tests (`testing-residency`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidencyCounts {
    /// Chunks read from the file.
    pub chunks_fetched: u64,
    /// Parts installed by a load.
    pub parts_loaded: u64,
    /// Of those, `Whole` groups.
    pub wholes_loaded: u64,
    /// Parts dropped back to the file.
    pub parts_evicted: u64,
    /// Loads that found the part installed by another first.
    pub duplicate_installs: u64,
    /// Loads that read chunks a checkpoint had moved since, and read again.
    pub moved_retries: u64,
    /// Parts installed whose grants the memory limit had room for.
    pub loads_granted: u64,
    /// Parts installed past the memory limit: a read's, an undo's or a
    /// replay's load, which is never refused.
    pub loads_forced: u64,
    /// Loads of a write the memory limit refused.
    pub loads_refused: u64,
    /// Indexes an open declared that a first use began to build, or to restore from the file:
    /// one per attempt. An index a statement creates or rebuilds is in neither count.
    pub index_builds: u64,
    /// Of those, the ones that failed and left the index declared.
    pub index_builds_failed: u64,
}

/// The counters behind [`ResidencyCounts`]: relaxed adds, in every build
/// (a few per load, off the resident read path).
#[derive(Debug, Default)]
pub(crate) struct ResidencyCounters {
    pub(crate) chunks_fetched: std::sync::atomic::AtomicU64,
    pub(crate) parts_loaded: std::sync::atomic::AtomicU64,
    pub(crate) wholes_loaded: std::sync::atomic::AtomicU64,
    /// Only the test feature's drops evict.
    #[cfg(feature = "testing-residency")]
    pub(crate) parts_evicted: std::sync::atomic::AtomicU64,
    pub(crate) duplicate_installs: std::sync::atomic::AtomicU64,
    pub(crate) moved_retries: std::sync::atomic::AtomicU64,
    pub(crate) loads_granted: std::sync::atomic::AtomicU64,
    pub(crate) loads_forced: std::sync::atomic::AtomicU64,
    pub(crate) loads_refused: std::sync::atomic::AtomicU64,
    pub(crate) index_builds: std::sync::atomic::AtomicU64,
    pub(crate) index_builds_failed: std::sync::atomic::AtomicU64,
}

impl ResidencyCounters {
    /// Adds `n` to `counter`.
    pub(crate) fn add(counter: &std::sync::atomic::AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    /// What they hold now.
    #[cfg(feature = "testing-residency")]
    pub(crate) fn read(&self) -> ResidencyCounts {
        ResidencyCounts {
            chunks_fetched: self.chunks_fetched.load(Ordering::Relaxed),
            parts_loaded: self.parts_loaded.load(Ordering::Relaxed),
            wholes_loaded: self.wholes_loaded.load(Ordering::Relaxed),
            parts_evicted: self.parts_evicted.load(Ordering::Relaxed),
            duplicate_installs: self.duplicate_installs.load(Ordering::Relaxed),
            moved_retries: self.moved_retries.load(Ordering::Relaxed),
            loads_granted: self.loads_granted.load(Ordering::Relaxed),
            loads_forced: self.loads_forced.load(Ordering::Relaxed),
            loads_refused: self.loads_refused.load(Ordering::Relaxed),
            index_builds: self.index_builds.load(Ordering::Relaxed),
            index_builds_failed: self.index_builds_failed.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refs(offset: u64) -> ChunkRefs {
        let meta = ChunkMeta::meta();
        SmallVec::from_elem(
            ChunkRef {
                meta,
                place: ChunkPlace {
                    offset,
                    length: 8,
                    crc: 1,
                },
            },
            1,
        )
    }

    /// An install fills a part on file read from the same chunks; a part in
    /// memory keeps its value (a raced load), and one whose chunks moved takes
    /// none.
    #[test]
    fn an_install_fills_only_a_part_on_file_read_from_its_chunks() {
        let mut part = Part::loaded(1, refs(4096));
        assert_eq!(part.install(&refs(4096), 2), Installed::Raced);
        assert_eq!(part.evict(), Some(1));
        assert!(!part.is_resident());
        assert_eq!(part.get(), None);
        assert_eq!(part.install(&refs(8192), 3), Installed::Moved);
        assert!(!part.is_resident());
        assert_eq!(part.install(&refs(4096), 4), Installed::Done);
        assert_eq!(part.get(), Some(&4));
    }

    /// A miss gives back the table, group and part it was made of, for
    /// every kind with its fields at their extremes, and its `Display`
    /// names them.
    #[test]
    fn a_miss_gives_back_what_it_names() {
        let kinds = [
            PartKind::Versions,
            PartKind::Label(0),
            PartKind::Label(u32::MAX),
            PartKind::ColumnChunk { key: 0, chunk: 0 },
            PartKind::ColumnChunk {
                key: u32::MAX,
                chunk: u32::MAX,
            },
            PartKind::ColumnChunk {
                key: 7,
                chunk: 0x8000_0001,
            },
            PartKind::Adjacency { outgoing: true },
            PartKind::Adjacency { outgoing: false },
            PartKind::Ends,
            PartKind::Whole,
        ];
        let last_group = u64::MAX / super::super::ROWS_PER_GROUP;
        for table in [Table::Nodes, Table::Edges] {
            for group in [0, 1, 4242, last_group] {
                for kind in kinds {
                    let missing = Missing::new(table, group, kind);
                    assert_eq!(
                        (missing.table(), missing.group(), missing.kind()),
                        (table, group, kind)
                    );
                    assert_eq!(
                        missing.to_string(),
                        format!("the {kind} of {table:?} row group {group} is on file")
                    );
                    assert_eq!(missing.with_kind(PartKind::Whole).kind(), PartKind::Whole);
                    assert_eq!(missing.with_kind(PartKind::Whole).group(), group);
                }
            }
        }
    }

    /// A read's `Result` carrying a miss stays two words, so it returns in
    /// registers.
    #[test]
    fn a_result_with_a_miss_stays_two_words() {
        assert_eq!(size_of::<Missing>(), 16);
        assert_eq!(size_of::<Result<u64, Missing>>(), 16);
        assert_eq!(size_of::<Result<&u8, Missing>>(), 16);
        assert_eq!(size_of::<Result<Option<&u8>, Missing>>(), 16);
        assert_eq!(size_of::<Result<bool, Missing>>(), 16);
    }

    /// A part without chunks is never evicted: it has nowhere to be read
    /// from.
    #[test]
    fn a_part_without_chunks_stays_in_memory() {
        let mut part = Part::in_memory(5);
        assert_eq!(part.evict(), None);
        assert_eq!(part.get(), Some(&5));
        part.set_refs(refs(4096));
        assert_eq!(part.evict(), Some(5));
    }
}
