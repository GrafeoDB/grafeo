//! Checkpoint writer of the v3 container.
//!
//! Streams the chunks of each section into free pages (copy-on-write: the
//! allocator never hands out a page the active image uses), then writes the
//! chained directory.
//!
//! A writer that follows an image (see [`CheckpointWriter::following`]) lets
//! each section put chunks of that image into the new one as they are
//! ([`SectionSink::reuse_chunk`]): the new directory points at the pages the
//! image stores them in, so a checkpoint writes only the chunks that changed
//! (#430). Those pages are the active image's, which the allocator never
//! hands out, and they become the new image's too.

use std::fs::File;

use grafeo_common::storage::{
    ChunkIdentities, ChunkMeta, ImageId, SectionSink, SectionSource, SectionType,
};
use grafeo_common::testing::crash::{maybe_crash, maybe_fail};
use grafeo_common::utils::error::{Error, Result};

use super::alloc::{PageAllocator, PageRun};
use super::cipher::{ChunkCipher, ENCRYPTION_OVERHEAD, chunk_aad_for};
use super::directory::{DirectoryEntry, ENTRY_SIZE, encode_blocks_raw};
use super::header::{BlockRef, PAGE_SIZE};
use super::reader::{ImageReader, SectionChunks, read_at};

/// What a checkpoint wrote: the chunks it stored and the bytes they take,
/// and the chunks it took over from the image it follows, which cost no
/// write.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckpointStats {
    /// Chunks whose bytes the checkpoint wrote (chunks without bytes
    /// included).
    pub chunks_written: usize,
    /// The bytes those chunks are stored in (an encrypted chunk with its
    /// nonce and tag); directory blocks are not counted.
    pub bytes_written: u64,
    /// Chunks of the image it follows that the new image points at as they
    /// are.
    pub chunks_reused: usize,
    /// The bytes those chunks are stored in.
    pub bytes_reused: u64,
    /// Of the reused chunks, those copied as they are stored into free pages:
    /// nearer the start of the file, so the file can shrink (see
    /// [`CheckpointWriter::moving_down`]), off a page with something behind
    /// them (see [`CheckpointWriter::leaving_tails`]), or into one block (see
    /// [`CheckpointWriter::packing`]).
    pub chunks_moved: usize,
    /// The bytes those chunks are stored in.
    pub bytes_moved: u64,
}

/// Where a checkpoint puts the chunks it takes over from the image it follows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReusedChunks {
    /// They stay, but for those that move down once half of the pages the
    /// image spans are free (see [`CheckpointWriter::following`]).
    #[default]
    InPlace,
    /// Those past the live size move down, whatever is free (see
    /// [`CheckpointWriter::moving_down`]).
    MovedDown,
    /// As [`InPlace`](Self::InPlace), and off a page with something behind
    /// them (see [`CheckpointWriter::leaving_tails`]).
    LeavingTails,
    /// Behind a dense start of the file, in one block (see
    /// [`CheckpointWriter::packing`]).
    Packed,
}

/// Where a stored chunk lies: offset, stored length and CRC of the stored
/// bytes.
struct Stored {
    offset: u64,
    length: u64,
    crc: u32,
}

/// An I/O error that names the write it belongs to.
#[cfg(any(unix, windows))]
fn write_error(error: &std::io::Error, length: usize, offset: u64) -> Error {
    Error::Io(std::io::Error::new(
        error.kind(),
        format!("cannot write {length} bytes at offset {offset}: {error}"),
    ))
}

/// Refuses bytes whose length differs from the length their pages were
/// allocated for, so a write never leaves its run.
fn check_stored_length(
    what: impl std::fmt::Display,
    offset: u64,
    stored: usize,
    expected: usize,
) -> Result<()> {
    if stored == expected {
        return Ok(());
    }
    Err(Error::Internal(format!(
        "{what} at offset {offset} is {stored} bytes, expected {expected}: \
         refusing to write outside its pages"
    )))
}

/// Writes `bytes` at `offset`, extending the file when needed.
pub(crate) fn write_at(file: &File, offset: u64, bytes: &[u8]) -> Result<()> {
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::write_all_at(file, bytes, offset)
            .map_err(|error| write_error(&error, bytes.len(), offset))?;
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset, bytes);
        return Err(Error::Internal(
            "positional file I/O is not supported on this platform".to_string(),
        ));
    }
    #[cfg(windows)]
    {
        let mut at = offset;
        let mut rest = bytes;
        while !rest.is_empty() {
            let written = std::os::windows::fs::FileExt::seek_write(file, rest, at)
                .map_err(|error| write_error(&error, bytes.len(), offset))?;
            if written == 0 {
                return Err(Error::Internal(format!(
                    "write of {} bytes at offset {offset} made no progress at offset {at}",
                    bytes.len()
                )));
            }
            at += written as u64;
            rest = &rest[written..];
        }
    }
    Ok(())
}

/// Writes the chunks of one checkpoint into pages the active header does not reach.
pub struct CheckpointWriter<'a> {
    file: &'a File,
    pages: PageAllocator,
    cipher: Option<&'a ChunkCipher>,
    entries: Vec<DirectoryEntry>,
    runs: Vec<PageRun>,
    current: Option<(SectionType, u8)>,
    /// The image the checkpoint follows, whose chunks a section may reuse.
    following: Option<(ImageId, &'a ImageReader<'a>)>,
    /// That image's chunks of the current section.
    previous: Option<SectionChunks<'a>>,
    /// The page that image would end at without free pages.
    live_end: u64,
    /// The page past which a reused chunk moves into a free run before it,
    /// `None` when none moves.
    moves_past: Option<u64>,
    /// Whether it moves past the end of the file instead (see
    /// [`packing`](Self::packing)).
    appends: bool,
    /// Whether a reused chunk moves off a page that holds something else
    /// behind it.
    leaves_tails: bool,
    /// The length the file had: before it, a free page holds what an earlier
    /// image wrote there.
    length_before: u64,
    stats: CheckpointStats,
    /// Section types begun so far, in order.
    begun: Vec<SectionType>,
    /// The identities the current section has used.
    identities: ChunkIdentities,
    /// Encoded entries of a newer version's chunks, which `finish` appends
    /// after the known entries.
    #[cfg(test)]
    foreign: Vec<[u8; ENTRY_SIZE]>,
}

impl<'a> CheckpointWriter<'a> {
    /// Creates a writer allocating from `pages`; `cipher` is `None` for a
    /// plain image. Encrypted blocks get a random nonce each, because a
    /// retried checkpoint reuses the same offsets under the same key.
    pub fn new(file: &'a File, pages: PageAllocator, cipher: Option<&'a ChunkCipher>) -> Self {
        Self {
            file,
            pages,
            cipher,
            entries: Vec::new(),
            runs: Vec::new(),
            current: None,
            following: None,
            previous: None,
            live_end: super::header::DATA_START_PAGE,
            moves_past: None,
            appends: false,
            leaves_tails: false,
            // Unknown: every page may hold something.
            length_before: file.metadata().map_or(u64::MAX, |metadata| metadata.len()),
            stats: CheckpointStats::default(),
            begun: Vec::new(),
            identities: ChunkIdentities::default(),
            #[cfg(test)]
            foreign: Vec::new(),
        }
    }

    /// The same writer following `image`, the image `reader` reads: each
    /// section is offered that image's chunks of it
    /// ([`SectionSink::previous`]) and may reuse them. Every page of
    /// `reader`'s image must be among those the allocator spares (the active
    /// image's are), so no chunk is written over a reused one.
    ///
    /// A reused chunk stays where it is, unless at least half of the pages
    /// the image spans are free: then they move as with
    /// [`moving_down`](Self::moving_down). With less free the next checkpoint
    /// fills those pages, and moving would only write more.
    #[must_use]
    pub fn following(mut self, image: ImageId, reader: &'a ImageReader<'a>) -> Self {
        let runs = reader.used_runs();
        let used: u64 = runs.iter().map(|run| run.count).sum();
        let end = runs
            .iter()
            .map(|run| run.first + run.count)
            .max()
            .unwrap_or(super::header::DATA_START_PAGE);
        self.live_end = super::header::DATA_START_PAGE.saturating_add(used);
        let free = end.saturating_sub(self.live_end);
        self.moves_past = (free >= used).then_some(self.live_end);
        self.following = Some((image, reader));
        self
    }

    /// The same writer, for an image whose reused chunks give free pages
    /// back: one that ends past the pages the image would span without free
    /// ones, and fits a free run before it, is copied there as it is stored
    /// (its bytes, CRC and, for an encrypted file, nonce stay valid: a chunk's
    /// associated data does not name its offset), so the file can be cut after
    /// the new image. A chunk before that page stays: moving it would not
    /// shorten the file.
    #[must_use]
    pub fn moving_down(mut self) -> Self {
        self.moves_past = Some(self.live_end);
        self
    }

    /// The same writer, which also moves a reused chunk whose last page holds
    /// something else than zeros behind it: a release before 0.6.4 left there
    /// what an earlier image held. The page itself is the active image's, so
    /// it is not cleaned in place; once this writer's image is active, no
    /// image uses it.
    #[must_use]
    pub fn leaving_tails(mut self) -> Self {
        self.leaves_tails = true;
        self
    }

    /// The same writer, for an image that reuses its chunks and packs them:
    /// the chunks at the start of the file stay while the gaps between them
    /// are worth at most 1/32 of the chunks' pages, and the others move behind
    /// them. When the free pages there do not hold them all, every block goes
    /// past the end of the file, far enough that the next packing checkpoint
    /// finds the room, so two of them leave the file dense.
    #[must_use]
    pub fn packing(mut self) -> Self {
        let Some((_, reader)) = self.following else {
            return self;
        };
        let mut chunks: Vec<PageRun> = reader
            .entries()
            .iter()
            .map(DirectoryEntry::run)
            .filter(|run| run.count > 0)
            .collect();
        chunks.sort_unstable();
        let allowed = chunks.iter().map(|run| run.count).sum::<u64>() / 32;
        let mut kept_end = super::header::DATA_START_PAGE;
        let mut gaps = 0;
        let mut kept = 0;
        for run in &chunks {
            gaps += run.first - kept_end;
            if gaps > allowed {
                break;
            }
            kept_end = run.first + run.count;
            kept += 1;
        }
        if kept == chunks.len() {
            return self;
        }
        // The directory is written with them.
        let needed: u64 = chunks[kept..]
            .iter()
            .chain(reader.directory_runs())
            .map(|run| run.count)
            .sum();
        let fits = self
            .pages
            .free_runs()
            .iter()
            .any(|gap| gap.first <= kept_end + allowed && gap.count >= needed);
        if !fits {
            self.pages.append_from(kept_end + needed);
            self.appends = true;
        }
        self.moves_past = Some(kept_end);
        self
    }

    /// What the writer wrote and reused so far.
    #[must_use]
    pub fn stats(&self) -> CheckpointStats {
        self.stats
    }

    /// Starts a section; the chunks written next belong to it, and their
    /// identities are checked against each other only.
    ///
    /// # Errors
    ///
    /// Returns an error when `section_type` was already begun in this
    /// writer: the reader gathers every chunk of a type into one section, so
    /// a repeated type would mix two streams, possibly of different versions,
    /// and the identities of its second stream would be checked from
    /// scratch. After the error no section is current, so chunks are refused
    /// until the next successful `begin_section`.
    pub fn begin_section(&mut self, section_type: SectionType, version: u8) -> Result<()> {
        if self.begun.contains(&section_type) {
            self.current = None;
            return Err(Error::Internal(format!(
                "section {section_type:?} was already written in this checkpoint"
            )));
        }
        self.begun.push(section_type);
        self.current = Some((section_type, version));
        self.identities = ChunkIdentities::default();
        self.previous = self
            .following
            .and_then(|(_, reader)| reader.section(section_type));
        Ok(())
    }

    /// Writes the directory and returns its root and every run the new image uses.
    ///
    /// The directory has at least one block, also when no chunk was written,
    /// so the root always names a block. Zero-length runs are left out. The
    /// file is not padded to a page boundary.
    ///
    /// # Errors
    ///
    /// Returns an error when a write or an encryption fails, when the pages
    /// of a block would lie beyond the file offset range, or when the bytes
    /// of a block would not fit the pages allocated for it.
    pub fn finish(mut self) -> Result<(BlockRef, Vec<PageRun>)> {
        // An encrypted block is stored as nonce || ciphertext || tag.
        let stored_extra = if self.cipher.is_some() {
            ENCRYPTION_OVERHEAD
        } else {
            0
        };
        let encoded: Vec<[u8; ENTRY_SIZE]> = self
            .entries
            .iter()
            .map(|entry| {
                let mut bytes = [0u8; ENTRY_SIZE];
                entry.encode(&mut bytes);
                bytes
            })
            .collect();
        #[cfg(test)]
        let encoded = [encoded, std::mem::take(&mut self.foreign)].concat();
        let pages = &mut self.pages;
        let runs = &mut self.runs;
        let (root, blocks) = encode_blocks_raw(&encoded, |length| {
            let stored = u64::try_from(length + stored_extra)
                .map_err(|_| Error::Internal("directory block is too large".to_string()))?;
            let run = pages.allocate(PageRun::for_bytes(stored))?;
            runs.push(run);
            run.offset()
        })?;
        for (offset, block) in blocks {
            let expected = block.len() + stored_extra;
            let stored = match self.cipher {
                #[cfg(feature = "encryption")]
                Some(cipher) => {
                    let nonce = grafeo_common::encryption::random_nonce();
                    cipher.encrypt(&block, &nonce, &super::cipher::directory_aad(offset))?
                }
                #[cfg(not(feature = "encryption"))]
                Some(cipher) => match *cipher {},
                None => block,
            };
            check_stored_length("directory block", offset, stored.len(), expected)?;
            self.write_block(offset, &stored)?;
        }
        Ok((root, self.runs))
    }

    /// Writes `stored` at `offset`, the start of its pages, and zeros behind
    /// it to the end of its last page: what an earlier image held there, a
    /// deleted value maybe, does not stay in a page in use.
    fn write_block(&self, offset: u64, stored: &[u8]) -> Result<()> {
        write_at(self.file, offset, stored)?;
        let (end, length) = self.tail(offset, stored.len() as u64);
        if length > 0 {
            write_at(self.file, end, &vec![0; length])?;
        }
        Ok(())
    }

    /// The bytes of the file, as long as it was, behind a block of `length`
    /// bytes at `offset` on its last page: where they start, and how many.
    fn tail(&self, offset: u64, length: u64) -> (u64, usize) {
        let end = offset + length;
        let page_end = end.next_multiple_of(PAGE_SIZE).min(self.length_before);
        let tail = usize::try_from(page_end.saturating_sub(end)).expect("less than a page");
        (end, tail)
    }

    /// Where a reused chunk stored as `entry` moves to, `None` when it stays.
    fn target_of(&mut self, entry: &DirectoryEntry) -> Result<Option<PageRun>> {
        let run = entry.run();
        if self
            .moves_past
            .is_some_and(|line| run.first + run.count > line)
        {
            if self.appends {
                return self.pages.allocate(run.count).map(Some);
            }
            if let Some(target) = self.pages.allocate_before(run.count, run.first) {
                return Ok(Some(target));
            }
        }
        if self.leaves_tails {
            let (end, length) = self.tail(entry.offset, entry.length);
            if length > 0
                && read_at(self.file, end, length)?
                    .iter()
                    .any(|byte| *byte != 0)
            {
                return self.pages.allocate(run.count).map(Some);
            }
        }
        Ok(None)
    }

    /// Stores the bytes of one chunk in new pages, encrypted with the
    /// associated data `aad` builds when the writer has a cipher (it is not
    /// called otherwise), and records the pages among the image's runs. Empty
    /// bytes take no page: offset 0, length 0 and the CRC of nothing. `what`
    /// names the chunk in errors.
    fn store(&mut self, what: &str, aad: impl FnOnce() -> Vec<u8>, bytes: &[u8]) -> Result<Stored> {
        if bytes.is_empty() {
            return Ok(Stored {
                offset: 0,
                length: 0,
                crc: crc32fast::hash(&[]),
            });
        }
        let stored_extra = if self.cipher.is_some() {
            ENCRYPTION_OVERHEAD
        } else {
            0
        };
        let expected = bytes.len() + stored_extra;
        let stored_length =
            u64::try_from(expected).map_err(|_| Error::Internal(format!("{what} is too large")))?;
        let run = self
            .pages
            .allocate(PageRun::for_bytes(stored_length))
            .map_err(|error| Error::Internal(format!("{what}: {error}")))?;
        let offset = run.offset()?;
        debug_assert!(offset.is_multiple_of(PAGE_SIZE));
        #[cfg(feature = "encryption")]
        let encrypted;
        let stored: &[u8] = match self.cipher {
            #[cfg(feature = "encryption")]
            Some(cipher) => {
                let nonce = grafeo_common::encryption::random_nonce();
                encrypted = cipher
                    .encrypt(bytes, &nonce, &aad())
                    .map_err(|error| Error::Internal(format!("{what}: {error}")))?;
                &encrypted
            }
            #[cfg(not(feature = "encryption"))]
            Some(cipher) => match *cipher {},
            None => bytes,
        };
        #[cfg(not(feature = "encryption"))]
        let _ = aad;
        check_stored_length(what, offset, stored.len(), expected)?;
        let crc = crc32fast::hash(stored);
        self.write_block(offset, stored)?;
        self.runs.push(run);
        self.stats.bytes_written += stored_length;
        Ok(Stored {
            offset,
            length: stored_length,
            crc,
        })
    }

    /// Stands in for a writer of a newer version in tests: writes `bytes` as
    /// a chunk of section type byte `section_type` and chunk kind byte
    /// `kind`, which this version need not know, with the entry flags
    /// `flags`.
    ///
    /// The bytes go into new pages, encrypted with the associated data of
    /// those numbers (graph, column and first row 0) when the writer has a
    /// cipher. The entry carries the current section's version when
    /// `section_type` is its byte, else version 1, and zero in every other
    /// field; `finish` appends it after the known entries. No section needs
    /// to be current, and no identity is checked.
    ///
    /// # Errors
    ///
    /// Returns an error when allocating, encrypting or writing the chunk
    /// fails.
    #[cfg(test)]
    pub(crate) fn write_foreign_chunk(
        &mut self,
        section_type: u8,
        kind: u8,
        flags: u8,
        bytes: &[u8],
    ) -> Result<()> {
        let what = format!("chunk of section type {section_type}, kind {kind}");
        let stored = self.store(
            &what,
            || super::cipher::chunk_aad_parts(section_type, kind, 0, 0, 0, 0),
            bytes,
        )?;
        let version = match self.current {
            Some((current, version)) if current.to_u8() == section_type => version,
            _ => 1,
        };
        let mut entry = [0u8; ENTRY_SIZE];
        entry[0] = section_type;
        entry[1] = version;
        entry[2] = kind;
        entry[24..32].copy_from_slice(&stored.offset.to_le_bytes());
        entry[32..40].copy_from_slice(&stored.length.to_le_bytes());
        entry[40..44].copy_from_slice(&stored.crc.to_le_bytes());
        entry[44] = flags;
        self.foreign.push(entry);
        Ok(())
    }
}

impl SectionSink for CheckpointWriter<'_> {
    /// Writes the chunk into free pages of the current section.
    ///
    /// # Errors
    ///
    /// Returns an error when no section is current, when the section wrote
    /// a chunk with the same identity ([`ChunkMeta::identity`]) already, or
    /// when allocating, encrypting or writing the chunk fails. A chunk
    /// refused for its identity takes no page and writes nothing.
    fn write_chunk(&mut self, meta: ChunkMeta, bytes: &[u8]) -> Result<()> {
        let (section_type, section_version) = self
            .current
            .ok_or_else(|| Error::Internal("chunk written before a section began".to_string()))?;
        // Before a page is allocated or a byte encrypted, so a refused chunk
        // changes nothing.
        self.identities.insert(section_type, &meta)?;
        // The reader rebuilds the same associated data from the entry.
        let stored = self.store(
            &format!("chunk of section {section_type:?}"),
            || chunk_aad_for(section_type, &meta),
            bytes,
        )?;
        self.entries.push(DirectoryEntry {
            section_type,
            section_version,
            meta,
            offset: stored.offset,
            length: stored.length,
            crc: stored.crc,
            flags: DirectoryEntry::flags_for(section_type, meta.kind),
        });
        self.stats.chunks_written += 1;
        Ok(())
    }

    fn previous(&self) -> Option<(ImageId, &dyn SectionSource)> {
        let (image, _) = self.following?;
        let previous = self.previous.as_ref()?;
        Some((image, previous as &dyn SectionSource))
    }

    /// Points the new image at the pages chunk `index` of the followed
    /// image's section is stored in, with its directory entry as it was. A
    /// chunk that can move nearer the start of the file is copied there (see
    /// [`following`](CheckpointWriter::following)), unless it is damaged.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Internal`] when no section is current, the writer
    /// follows no image or the image has no chunk `index` of the section, or
    /// the chunk carries another section version than the current section;
    /// the error of a repeated identity; [`Error::Io`] when a chunk that moves
    /// cannot be read or written. A refused chunk changes nothing.
    fn reuse_chunk(&mut self, index: usize) -> Result<()> {
        let (section_type, section_version) = self
            .current
            .ok_or_else(|| Error::Internal("chunk reused before a section began".to_string()))?;
        let entry = self
            .previous
            .as_ref()
            .and_then(|previous| previous.entry(index))
            .copied()
            .ok_or_else(|| {
                Error::Internal(format!(
                    "section {section_type:?}: the image this checkpoint follows has no chunk \
                     {index} to reuse"
                ))
            })?;
        if entry.section_version != section_version {
            return Err(Error::Internal(format!(
                "section {section_type:?}: chunk {index} of the image this checkpoint follows is \
                 of version {}, the section is written as version {section_version}",
                entry.section_version
            )));
        }
        self.identities.insert(section_type, &entry.meta)?;
        let mut offset = entry.offset;
        if entry.length > 0 {
            let moved = match self.target_of(&entry)? {
                Some(target) => {
                    let previous = self.previous.as_ref().expect("the entry came from it");
                    maybe_crash("checkpoint:move_chunk");
                    match maybe_fail("checkpoint:move_chunk")
                        .and_then(|()| previous.stored_bytes(index))
                    {
                        Ok(stored) => Some((target, stored)),
                        // A damaged chunk stays where it is: its reads tell of it, and moving
                        // chunks is no reason to lose what this checkpoint saves.
                        Err(Error::Corruption(_)) => None,
                        Err(error) => return Err(error),
                    }
                }
                None => None,
            };
            match moved {
                Some((target, stored)) => {
                    offset = target.offset()?;
                    self.write_block(offset, &stored)?;
                    self.runs.push(target);
                    self.stats.chunks_moved += 1;
                    self.stats.bytes_moved += entry.length;
                }
                None => self.runs.push(entry.run()),
            }
        }
        self.stats.chunks_reused += 1;
        self.stats.bytes_reused += entry.length;
        self.entries.push(DirectoryEntry {
            flags: DirectoryEntry::flags_for(section_type, entry.meta.kind),
            offset,
            ..entry
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;

    use super::super::ImageReader;
    use super::super::alloc::{PageAllocator, PageRun};
    use super::super::header::{DATA_START_PAGE, PAGE_SIZE};
    use super::{CheckpointWriter, Error, check_stored_length, write_at};

    fn open(dir: &tempfile::TempDir) -> File {
        File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(dir.path().join("x"))
            .unwrap()
    }

    /// A chunk whose pages would lie beyond the file offset range fails with
    /// its section named, before anything is written.
    #[test]
    fn a_chunk_beyond_the_offset_range_fails_before_it_is_written() {
        use grafeo_common::storage::{ChunkMeta, SectionSink, SectionType};

        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        // Every page up to the last whole page of the offset range is in use.
        let last = u64::MAX / PAGE_SIZE;
        let pages = PageAllocator::from_used([PageRun {
            first: DATA_START_PAGE,
            count: last - DATA_START_PAGE,
        }])
        .unwrap();
        assert!(pages.free_runs().is_empty() && pages.end_page() == last);
        let mut writer = CheckpointWriter::new(&file, pages, None);
        writer.begin_section(SectionType::LpgStore, 1).unwrap();
        let error = writer
            .write_chunk(ChunkMeta::raw(), b"Gus")
            .expect_err("the chunk's page would end past the last byte offset")
            .to_string();
        assert!(
            error.contains("LpgStore") && error.contains("offset range"),
            "the error names the section and says why: {error}"
        );
        drop(writer);
        assert_eq!(file.metadata().unwrap().len(), 0, "nothing was written");
    }

    /// A chunk whose identity its section used already is refused before it
    /// takes a page or writes a byte; another section may use the identity.
    #[test]
    fn a_repeated_chunk_identity_is_refused_before_it_is_written() {
        use grafeo_common::storage::{ChunkMeta, SectionSink, SectionSource, SectionType};

        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        let mut writer = CheckpointWriter::new(&file, PageAllocator::from_used([]).unwrap(), None);
        writer.begin_section(SectionType::LpgStore, 3).unwrap();
        writer
            .write_chunk(ChunkMeta::column(0, 16, 0, 3, 7), b"Alix")
            .unwrap();
        let error = writer
            .write_chunk(ChunkMeta::column(0, 16, 0, 3, 7), b"Gus")
            .unwrap_err();
        assert!(matches!(error, Error::Serialization(_)), "{error:?}");
        let error = error.to_string();
        assert!(
            error.contains("LpgStore") && error.contains("two chunks"),
            "{error}"
        );
        writer.begin_section(SectionType::RdfStore, 3).unwrap();
        // Another section: allowed.
        writer
            .write_chunk(ChunkMeta::column(0, 16, 0, 3, 7), b"Mia")
            .unwrap();
        let (root, runs) = writer.finish().unwrap();
        assert_eq!(
            runs.iter().map(|run| run.count).sum::<u64>(),
            1 + 1 + 1,
            "two chunks and one directory block: the refused chunk took no page"
        );
        assert_eq!(
            runs.iter().map(|run| run.end().unwrap()).max(),
            Some(DATA_START_PAGE + 3),
            "the three pages follow each other: the refused chunk left no gap"
        );
        let bytes = std::fs::read(dir.path().join("x")).unwrap();
        assert!(
            !bytes.windows(3).any(|window| window == b"Gus"),
            "the refused chunk's bytes were not written"
        );
        let reader = ImageReader::open(&file, root, None).unwrap();
        let store = reader.section(SectionType::LpgStore).unwrap();
        assert_eq!(store.chunks(), [ChunkMeta::column(0, 16, 0, 3, 7)]);
        assert_eq!(
            &store.fetch(0).unwrap()[..],
            b"Alix",
            "the first chunk stays"
        );
        let rdf = reader.section(SectionType::RdfStore).unwrap();
        assert_eq!(&rdf.fetch(0).unwrap()[..], b"Mia");
    }

    /// A chunk without bytes is held to the identity rule too, so every
    /// image the writer finishes opens.
    #[test]
    fn a_repeated_identity_of_chunks_without_bytes_is_refused() {
        use grafeo_common::storage::{ChunkMeta, SectionSink, SectionType};

        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        let mut writer = CheckpointWriter::new(&file, PageAllocator::from_used([]).unwrap(), None);
        writer.begin_section(SectionType::LpgStore, 3).unwrap();
        writer.write_chunk(ChunkMeta::meta(), b"").unwrap();
        let error = writer
            .write_chunk(ChunkMeta::meta(), b"")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("LpgStore") && error.contains("two chunks"),
            "{error}"
        );
        let (root, runs) = writer.finish().unwrap();
        assert_eq!(
            runs.iter().map(|run| run.count).sum::<u64>(),
            1,
            "the directory block only: chunks without bytes take no page"
        );
        let reader =
            ImageReader::open(&file, root, None).expect("every image the writer finishes opens");
        assert_eq!(
            reader.entries().len(),
            1,
            "the refused chunk left no entry in the directory"
        );
    }

    #[test]
    fn an_image_without_chunks_still_has_one_directory_block() {
        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        let writer = CheckpointWriter::new(&file, PageAllocator::from_used([]).unwrap(), None);
        let (root, runs) = writer.finish().unwrap();
        assert_eq!(
            runs,
            [PageRun {
                first: DATA_START_PAGE,
                count: 1
            }],
            "one page for the directory block"
        );
        assert_eq!(root.offset, DATA_START_PAGE * PAGE_SIZE);
        assert_ne!(root.length, 0, "the root names a real block");
        assert_eq!(
            file.metadata().unwrap().len(),
            root.offset + u64::from(root.length),
            "the block is on disk"
        );
        let reader = ImageReader::open(&file, root, None).unwrap();
        assert_eq!(reader.entries(), [], "no chunks");
        assert_eq!(reader.used_runs(), runs);
    }

    /// On the last page of a chunk and of the directory, nothing an earlier image wrote
    /// stays behind the block; a page of neither is left alone.
    #[test]
    fn every_block_is_followed_by_zeros_to_the_end_of_its_page() {
        use grafeo_common::storage::{ChunkMeta, SectionSink, SectionType};

        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        let page = usize::try_from(PAGE_SIZE).unwrap();
        let start = usize::try_from(DATA_START_PAGE).unwrap() * page;
        write_at(&file, 0, &vec![0xAB; start + 3 * page]).unwrap();
        let mut writer = CheckpointWriter::new(&file, PageAllocator::from_used([]).unwrap(), None);
        writer.begin_section(SectionType::Catalog, 1).unwrap();
        writer.write_chunk(ChunkMeta::raw(), b"Alix").unwrap();
        let (root, _) = writer.finish().unwrap();
        let bytes = std::fs::read(dir.path().join("x")).unwrap();
        let (chunk, rest) = bytes[start..].split_at(page);
        let (directory, unused) = rest.split_at(page);
        let is_zero = |bytes: &[u8]| bytes.iter().all(|byte| *byte == 0);
        assert_eq!(chunk[..4], *b"Alix");
        assert!(is_zero(&chunk[4..]), "behind the chunk");
        assert_eq!(root.offset, (DATA_START_PAGE + 1) * PAGE_SIZE);
        let length = usize::try_from(root.length).unwrap();
        assert!(!is_zero(&directory[..length]), "the directory block");
        assert!(is_zero(&directory[length..]), "behind the directory");
        assert_eq!(unused, vec![0xAB; page], "a page the image does not use");
    }

    /// A writer that leaves tails behind moves the reused chunk with something else behind
    /// it, and only that one: a chunk with zeros there stays, so a second `compact()` copies
    /// nothing.
    #[test]
    fn only_a_reused_chunk_with_something_behind_it_leaves_its_page() {
        use grafeo_common::storage::{ChunkMeta, ImageId, SectionSink, SectionSource, SectionType};

        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        let mut writer = CheckpointWriter::new(&file, PageAllocator::from_used([]).unwrap(), None);
        writer.begin_section(SectionType::LpgStore, 3).unwrap();
        for (column, name) in [(1, b"Alix".as_slice()), (2, b"Gus")] {
            writer
                .write_chunk(ChunkMeta::column(0, column, 0, 3, 7), name)
                .unwrap();
        }
        let (root, _) = writer.finish().unwrap();
        let first = ImageReader::open(&file, root, None).unwrap();
        let [alix, gus] = [0, 1].map(|index| first.entries()[index].offset);
        write_at(&file, gus + 100, b"Vincent").unwrap();

        let image = ImageId {
            database_id: 19,
            iteration: 1,
        };
        let pages = PageAllocator::from_used(first.used_runs()).unwrap();
        let mut writer = CheckpointWriter::new(&file, pages, None)
            .following(image, &first)
            .leaving_tails();
        writer.begin_section(SectionType::LpgStore, 3).unwrap();
        writer.reuse_chunk(0).unwrap();
        writer.reuse_chunk(1).unwrap();
        let stats = writer.stats();
        assert_eq!((stats.chunks_reused, stats.chunks_moved), (2, 1));
        let (root, _) = writer.finish().unwrap();
        let second = ImageReader::open(&file, root, None).unwrap();
        assert_eq!(second.entries()[0].offset, alix, "nothing behind it");
        assert_ne!(second.entries()[1].offset, gus, "moved off its page");
        let store = second.section(SectionType::LpgStore).unwrap();
        assert_eq!(&store.fetch(0).unwrap()[..], b"Alix");
        assert_eq!(&store.fetch(1).unwrap()[..], b"Gus");
    }

    #[cfg(feature = "encryption")]
    #[test]
    fn an_encrypted_image_without_chunks_still_needs_its_key() {
        use grafeo_common::encryption::PageEncryptor;
        let alix = PageEncryptor::new(&[3u8; 32]);
        let gus = PageEncryptor::new(&[19u8; 32]);
        let dir = tempfile::tempdir().unwrap();
        let file = open(&dir);
        let writer =
            CheckpointWriter::new(&file, PageAllocator::from_used([]).unwrap(), Some(&alix));
        let (root, _) = writer.finish().unwrap();
        assert_eq!(
            ImageReader::open(&file, root, Some(&alix))
                .unwrap()
                .entries(),
            [],
            "the right key reads the empty directory"
        );
        let wrong = ImageReader::open(&file, root, Some(&gus))
            .map(|_| ())
            .unwrap_err()
            .to_string();
        assert!(wrong.contains("decrypt"), "{wrong}");
    }

    #[test]
    fn bytes_of_another_length_than_their_run_was_sized_for_are_refused() {
        check_stored_length("chunk of section Catalog", 12_288, 4 + 28, 32).unwrap();
        let error = check_stored_length("chunk of section Catalog", 12_288, 4097, 32)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Catalog")
                && error.contains("offset 12288")
                && error.contains("4097 bytes, expected 32"),
            "{error}"
        );
    }

    #[test]
    fn a_failed_write_names_its_offset() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x");
        std::fs::write(&path, [3u8; 8192]).unwrap();
        let read_only = std::fs::File::open(&path).unwrap();
        let error = write_at(&read_only, 4096, b"Paris")
            .unwrap_err()
            .to_string();
        assert!(error.contains("offset 4096"), "{error}");
    }
}
