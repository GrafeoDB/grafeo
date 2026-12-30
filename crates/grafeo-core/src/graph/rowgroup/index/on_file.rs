//! A vector index whose saved form stays in the database file until its first use (#713).
//!
//! An open gives a declared vector index (`slots`) the chunks its saved form (`saved`) is in, and
//! reads its list of rows alone. Until the index is in memory the writes note every row they
//! change with them ([`SavedForm`]): what the form holds of another row is what the rows hold. The
//! first use reads the form, takes the noted rows out of it, then enters them again from the
//! store, a hold of the lock at a time. The writes keep the index from the moment the last of
//! them is out: entered before that, a node could get a link to one the form only lists.
//!
//! A checkpoint meanwhile reads nothing of the form: it puts the same chunks in its image, with
//! the noted rows as their list, and the form is from then on the one of that image
//! ([`Inner::move_saved_forms`]). A copy into another file copies the chunks.
//!
//! The form goes, and the first use builds the index from the rows, when more rows changed than
//! that costs (`built_cheaper`) or when the file is damaged. A read of the file that fails
//! otherwise fails the search, and the form stays for the next. A list that does not read at the
//! open leaves the index without its form.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use grafeo_common::memory::buffer::MemoryGrant;
use grafeo_common::storage::catalog_record::IndexKindRecord;
use grafeo_common::storage::section::{ChunkMeta, ChunkPlace, SectionSource};
use grafeo_common::storage::{ChunkFetch, SectionType};
use grafeo_common::types::NodeId;
use grafeo_common::utils::error::{Error, Result};
use grafeo_common::utils::hash::FxHashSet;
use parking_lot::Mutex;

use super::super::part_load::MAX_MOVES;
use super::super::residency::{Missing, ResidencyCounters};
use super::super::versions::Versions;
use super::super::{Inner, RowGroupStore, Touched};
use super::key::search_key;
use super::saved::{
    SavedDefinition, SavedIndexMeta, VECTOR_INDEX_SECTION_VERSION, holds_scalar_codes, read_listed,
    read_vector_index_listing,
};
use super::slots::{IndexNotice, Kind, Slot, room_of};
use super::vector::{TakenVectorIndex, VectorEntry, built_cheaper};
use super::{EVERY_GROUP, Indexes, ROWS_PER_GROUP};
use crate::index::vector::VectorIndexKind;

/// A vector index's saved form in an image of the database file: its metadata, and where each of
/// its chunks is but those of its list.
pub(super) struct SavedImage {
    pub(super) meta: SavedIndexMeta,
    /// Its chunks in the order of their section, and the place of each.
    pub(super) chunks: Vec<ChunkMeta>,
    places: Vec<ChunkPlace>,
}

impl SavedImage {
    /// The form `meta` describes, in those of `chunks`, a section's, that are its own; `None` when
    /// one has no place to be read from later (an image in memory).
    fn new(
        meta: SavedIndexMeta,
        chunks: impl IntoIterator<Item = (ChunkMeta, Option<ChunkPlace>)>,
    ) -> Option<Self> {
        let (mut own, mut places) = (Vec::new(), Vec::new());
        for (chunk, place) in chunks {
            if meta.owns(&chunk) {
                own.push(chunk);
                places.push(place?);
            }
        }
        own.shrink_to_fit();
        places.shrink_to_fit();
        Some(Self {
            meta,
            chunks: own,
            places,
        })
    }

    /// The bytes it takes in memory.
    fn heap_bytes(&self) -> usize {
        let SavedDefinition::Index(definition) = &self.meta.definition;
        let names = match definition {
            IndexKindRecord::Vector {
                label, property, ..
            } => label.capacity() + property.capacity(),
            _ => 0,
        };
        std::mem::size_of::<Self>()
            + names
            + self.meta.groups.capacity() * std::mem::size_of::<(u64, u64)>()
            + self.chunks.capacity() * std::mem::size_of::<ChunkMeta>()
            + self.places.capacity() * std::mem::size_of::<ChunkPlace>()
    }

    /// Its chunks, read through `files`, each counted in `counters`.
    pub(super) fn source<'a>(
        &'a self,
        files: &'a dyn ChunkFetch,
        counters: &'a ResidencyCounters,
    ) -> FormSource<'a> {
        FormSource {
            image: self,
            files,
            counters,
        }
    }

    /// Where each of its chunks is among those of `previous`, the section of the image a
    /// checkpoint follows; `None` when one is not there.
    pub(super) fn positions_in(&self, previous: &dyn SectionSource) -> Option<Vec<usize>> {
        let theirs = previous.chunks();
        self.chunks
            .iter()
            .zip(&self.places)
            .map(|(chunk, place)| {
                (0..theirs.len())
                    .find(|&at| theirs[at] == *chunk && previous.place(at) == Some(*place))
            })
            .collect()
    }
}

/// The chunks of a [`SavedImage`], as the readers of the section take them.
pub(super) struct FormSource<'a> {
    image: &'a SavedImage,
    files: &'a dyn ChunkFetch,
    counters: &'a ResidencyCounters,
}

impl SectionSource for FormSource<'_> {
    fn chunks(&self) -> &[ChunkMeta] {
        &self.image.chunks
    }

    fn fetch(&self, index: usize) -> Result<Bytes> {
        let (Some(chunk), Some(place)) = (self.image.chunks.get(index), self.place(index)) else {
            return Err(no_chunk(index));
        };
        ResidencyCounters::add(&self.counters.chunks_fetched, 1);
        grafeo_common::testing::residency::run_instead_of_fetch()?;
        self.files.fetch(SectionType::VectorStore, chunk, place)
    }

    fn stored_length(&self, index: usize) -> Result<u64> {
        self.place(index)
            .map(|place| place.length)
            .ok_or_else(|| no_chunk(index))
    }

    fn section_version(&self) -> u8 {
        VECTOR_INDEX_SECTION_VERSION
    }

    fn place(&self, index: usize) -> Option<ChunkPlace> {
        self.image.places.get(index).copied()
    }
}

fn no_chunk(index: usize) -> Error {
    Error::Internal(format!("a saved vector index has no chunk {index}"))
}

/// The saved form of a vector index that waits for its first use, or is being restored, with the
/// rows the writes changed since its image.
pub(super) struct SavedForm {
    image: Arc<SavedImage>,
    /// The raw ids of the rows whose state for the index may be another than the form has: those
    /// its list had at the open, and those a write changed since.
    noted: Mutex<FxHashSet<u64>>,
    /// What `noted` takes in memory.
    noted_bytes: AtomicUsize,
    /// Whether so many rows changed that a build from the rows costs less: it is not used again,
    /// and notes nothing.
    outdated: AtomicBool,
}

impl SavedForm {
    /// The form in `image`, whose list has `listed`.
    pub(super) fn new(image: SavedImage, listed: &[NodeId]) -> Self {
        let form = Self {
            image: Arc::new(image),
            noted: Mutex::default(),
            noted_bytes: AtomicUsize::new(0),
            outdated: AtomicBool::new(false),
        };
        for id in listed {
            form.note(id.as_u64());
        }
        form
    }

    /// Notes that the rows may have another state of row `raw` for the index than the form.
    pub(super) fn note(&self, raw: u64) {
        if self.outdated.load(Ordering::Relaxed) {
            return;
        }
        let mut noted = self.noted.lock();
        if !noted.insert(raw) {
            return;
        }
        if built_cheaper(noted.len(), self.image.meta.members()) {
            self.outdated.store(true, Ordering::Relaxed);
            *noted = FxHashSet::default();
        }
        self.noted_bytes
            .store(noted_bytes(&noted), Ordering::Relaxed);
    }

    /// The rows noted, ascending.
    fn noted(&self) -> Vec<NodeId> {
        let mut noted: Vec<NodeId> = self.noted.lock().iter().copied().map(NodeId::new).collect();
        noted.sort_unstable();
        noted
    }

    /// Its image; `None` when it is not used again.
    fn image(&self) -> Option<&Arc<SavedImage>> {
        (!self.outdated.load(Ordering::Relaxed)).then_some(&self.image)
    }

    /// The members it holds; `None` when a row of it changed since.
    pub(super) fn members(&self) -> Option<usize> {
        let image = self.image().filter(|_| self.noted.lock().is_empty())?;
        usize::try_from(image.meta.members()).ok()
    }

    pub(super) fn counted_bytes(&self) -> usize {
        self.image.heap_bytes() + self.noted_bytes.load(Ordering::Relaxed)
    }

    /// [`counted_bytes`](Self::counted_bytes) by what it holds now: the oracle.
    pub(super) fn walk_bytes(&self) -> usize {
        self.image.heap_bytes() + noted_bytes(&self.noted.lock())
    }
}

/// About the heap bytes of `noted`: an id and a control byte per slot.
fn noted_bytes(noted: &FxHashSet<u64>) -> usize {
    noted.capacity() * (std::mem::size_of::<u64>() + 1)
}

/// The saved form of a vector index as a checkpoint or a copy took it while commits were held
/// off.
pub(super) struct TakenForm {
    pub(super) image: Arc<SavedImage>,
    /// What the new image lists, ascending: the rows noted by then, and those deleted whose data
    /// still waited to leave the store (the form may hold them, the rows of the new image do not).
    pub(super) listed: Vec<NodeId>,
    /// What the new image's metadata says of it, once its chunks are in that image.
    pub(super) written: OnceLock<SavedIndexMeta>,
}

/// A saved form read from the file, before the store has it.
struct ReadForm {
    index: VectorIndexKind,
    /// The rows noted before it was read.
    noted: Vec<NodeId>,
    /// What the index takes until the store counts it.
    room: Option<MemoryGrant>,
}

impl Indexes {
    /// The saved form the index of `slot` waits with, or is restored from; `None` when it has
    /// none that is used again.
    fn form_of(&self, slot: &Slot) -> Option<&SavedForm> {
        if !self.has_slot(slot) {
            return None;
        }
        let form = self.vector.get(&slot.search_key())?.saved.as_ref()?;
        form.image().is_some().then_some(form)
    }
}

impl Inner {
    /// Whether the saved form of `entry` may hold something of node `raw` that its rows do not say
    /// any more: the node has the label, or a part on file would have to tell. A label it lost was
    /// noted as it went.
    pub(super) fn form_may_hold(&self, raw: u64, entry: &VectorEntry) -> bool {
        let Some(label) = self.label_id(entry.on().0) else {
            return false;
        };
        match self.node_or_waiting(raw) {
            Ok(Some((group, row))) => group
                .label(label)
                .map_or(true, |rows| rows.is_some_and(|rows| rows.get(row))),
            Ok(None) | Err(_) => true,
        }
    }

    /// The saved form of `entry` as a checkpoint or a copy takes it while commits are held off;
    /// `None` without one that is used again.
    pub(super) fn taken_form(&self, entry: &VectorEntry) -> Option<TakenForm> {
        let form = entry.saved.as_ref()?;
        let image = Arc::clone(form.image()?);
        let mut listed = form.noted();
        // A delete notes its node once the node's data goes (`unindex_vectors`).
        for (number, group) in &self.nodes {
            let deleted = group
                .versions
                .get()
                .into_iter()
                .flat_map(Versions::deleted_rows);
            listed.extend(
                deleted
                    .map(|(row, _)| row)
                    .chain(group.dead.rows())
                    .map(|row| number * ROWS_PER_GROUP + row as u64)
                    .filter(|raw| self.form_may_hold(*raw, entry))
                    .map(NodeId::new),
            );
        }
        listed.sort_unstable();
        listed.dedup();
        Some(TakenForm {
            image,
            listed,
            written: OnceLock::new(),
        })
    }

    /// Reads the forms of `taken`, what a checkpoint took, from the image it made active from now
    /// on, whose `VectorStore` section has `chunks`. One the image does not hold goes: the first
    /// use of its index builds it from the rows.
    pub(in crate::graph::rowgroup) fn move_saved_forms(
        &mut self,
        taken: &[TakenVectorIndex],
        chunks: &[(ChunkMeta, ChunkPlace)],
    ) {
        if taken.iter().all(|one| one.on_file.is_none()) {
            return;
        }
        self.counting(Touched::none(), |inner| {
            for one in taken {
                let Some(form) = &one.on_file else {
                    continue;
                };
                let key = search_key(&one.label, &one.property);
                let Some(entry) = inner.indexes.vector.get_mut(&key) else {
                    continue;
                };
                // In memory by now, or of an index made again.
                let Some(held) = entry
                    .saved
                    .as_mut()
                    .filter(|held| Arc::ptr_eq(&held.image, &form.image))
                else {
                    continue;
                };
                let moved = form.written.get().and_then(|meta| {
                    let chunks = chunks.iter().map(|(chunk, place)| (*chunk, Some(*place)));
                    SavedImage::new(meta.clone(), chunks)
                });
                match moved {
                    Some(image) => held.image = Arc::new(image),
                    None => entry.saved = None,
                }
            }
        });
        self.settle();
    }
}

impl RowGroupStore {
    /// Holds a vector index as [`declare_vector_index`](Self::declare_vector_index) does, with the
    /// saved form `meta` describes in `source`, a section of the database file this store reads:
    /// its first use restores it from there. The rows it lists are read now, and nothing else.
    ///
    /// Gives `index` back, the store unchanged, when the form cannot be read later: a section of
    /// an image in memory, or a store without a file.
    ///
    /// # Errors
    ///
    /// The list does not read, for damage or another reason. The store is unchanged.
    pub fn declare_saved_vector_index(
        &self,
        label: &str,
        property: &str,
        index: VectorIndexKind,
        source: &dyn SectionSource,
        meta: &SavedIndexMeta,
    ) -> Result<Option<VectorIndexKind>> {
        let chunks = source.chunks().iter().enumerate();
        let image = SavedImage::new(
            meta.clone(),
            chunks.map(|(at, chunk)| (*chunk, source.place(at))),
        );
        let Some(image) = image.filter(|_| self.files().is_some()) else {
            return Ok(Some(index));
        };
        let listed = read_listed(source, meta, self.memory_manager())?;
        let form = SavedForm::new(image, &listed);
        self.declare_vector(label, property, index, Some(form));
        Ok(None)
    }

    /// Restores the index of `slot`, whose `building` the caller holds, from its saved form.
    /// Returns `false` when it has none, or one that is damaged or that a build from the rows
    /// costs less than: the index is then empty, without a form, and the caller builds it. The
    /// form stays with the index until the caller takes the slot out.
    ///
    /// # Errors
    ///
    /// A read of the file that fails for another reason than damage, or as
    /// [`in_hold`](Self::in_hold) for the rows. The form stays.
    pub(super) fn restore_declared(&self, slot: &Slot) -> Result<bool> {
        let Some(ReadForm {
            index,
            noted: mut leaving,
            room,
        }) = self.read_form(slot)?
        else {
            return Ok(false);
        };
        {
            let mut inner = self.inner.write();
            if inner.indexes.form_of(slot).is_none() {
                return Ok(false); // gone while it was read
            }
            // The store's own grant covers the index from here on.
            drop(room);
            inner.counting(Touched::none(), |inner| {
                if let Some(entry) = inner.indexes.vector.get_mut(&slot.search_key()) {
                    entry.put(index);
                }
            });
            inner.settle();
        }
        // Each noted node leaves the index before any comes back (see `restore_vector_index`),
        // and so does what the writes note meanwhile.
        let mut left_so_far: FxHashSet<NodeId> = FxHashSet::default();
        loop {
            let left = self.in_holds(slot, &leaving, |inner, entry, ids| {
                inner.take_listed_out(entry, ids);
                Ok(())
            })?;
            if !left {
                return Ok(true);
            }
            left_so_far.extend(leaving);
            let mut inner = self.inner.write();
            let Some(form) = inner.indexes.form_of(slot) else {
                // Dropped, or more rows changed by now than a restore takes cheaper than a build.
                let taken = inner.counting(Touched::none(), |inner| {
                    let indexes = &mut inner.indexes;
                    indexes.has_slot(slot).then(|| indexes.undo_build(slot))
                });
                inner.settle();
                drop(inner);
                drop(taken);
                return Ok(false);
            };
            leaving = form.noted();
            leaving.retain(|id| !left_so_far.contains(id));
            if leaving.is_empty() {
                if let Some(entry) = inner.indexes.vector.get_mut(&slot.search_key()) {
                    entry.waits = false;
                }
                break;
            }
        }
        let mut entering: Vec<NodeId> = left_so_far.into_iter().collect();
        entering.sort_unstable();
        self.in_holds(slot, &entering, Inner::enter_listed)?;
        Ok(true)
    }

    /// Runs `change` for the index of `slot` with the nodes of `ids`, as many in one hold of the
    /// lock as a build enters. Returns `false` when the index was dropped meanwhile.
    fn in_holds(
        &self,
        slot: &Slot,
        ids: &[NodeId],
        change: impl Fn(&Inner, &VectorEntry, &[NodeId]) -> std::result::Result<(), Missing>,
    ) -> Result<bool> {
        for ids in ids.chunks(Kind::Vector.rows_per_hold()) {
            let changed = self.in_hold(slot, EVERY_GROUP, &mut None, |inner| {
                if let Some(entry) = inner.indexes.vector.get(&slot.search_key()) {
                    change(inner, entry, ids).map_err(Missing::unexpected)?;
                }
                #[cfg(test)]
                super::slots::build_step(super::slots::Step::Filled(
                    ids[0].as_u64() / ROWS_PER_GROUP,
                ))?;
                Ok(())
            })?;
            if changed.is_none() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The saved form of the index of `slot`, read whole without a lock; `None` as
    /// `restore_declared` returns `false`.
    fn read_form(&self, slot: &Slot) -> Result<Option<ReadForm>> {
        let Some(files) = self.files() else {
            return Ok(None);
        };
        for _ in 0..MAX_MOVES {
            let found = {
                let inner = self.inner.read();
                let form = inner.indexes.form_of(slot);
                let entry = inner.indexes.vector.get(&slot.search_key());
                form.zip(entry).map(|(form, entry)| {
                    let image = Arc::clone(&form.image);
                    (image, form.noted(), entry.emptied(), entry.bytes_per_node())
                })
            };
            let Some((image, noted, index, per_node)) = found else {
                return Ok(None);
            };
            let error = match self.read_image(&image, noted, index, per_node, &**files) {
                Ok(form) => return Ok(Some(form)),
                Err(error) => error,
            };
            let moved = {
                let inner = self.inner.read();
                let now = inner.indexes.form_of(slot);
                now.is_none_or(|form| !Arc::ptr_eq(&form.image, &image))
            };
            if moved {
                // A checkpoint gave it other chunks while it was read.
                ResidencyCounters::add(&self.residency.moved_retries, 1);
                continue;
            }
            let error = files.in_file_remade(error);
            // Only a form that does not decode is damage: another error (a
            // read, a missing chunk) leaves it for the next use.
            if !matches!(error, Error::Corruption(_) | Error::Serialization(_)) {
                return Err(error);
            }
            self.notify(IndexNotice::Unusable {
                index: slot.to_string(),
                error: &error,
            });
            self.drop_form(slot, &image);
            return Ok(None);
        }
        Err(Error::Internal(format!(
            "checkpoints moved the saved vector index {slot} {MAX_MOVES} times while it loaded"
        )))
    }

    /// `image` read into `index`, an empty one of its definition whose nodes take about
    /// `per_node` bytes, with the rows `noted` so far.
    fn read_image(
        &self,
        image: &SavedImage,
        noted: Vec<NodeId>,
        index: VectorIndexKind,
        per_node: usize,
        files: &dyn ChunkFetch,
    ) -> Result<ReadForm> {
        let memory = self.memory_manager();
        let source = image.source(files, &self.residency);
        let members = usize::try_from(image.meta.members()).unwrap_or(usize::MAX);
        let room = memory
            .map(|manager| room_of(Kind::Vector, manager, members.saturating_mul(per_node)))
            .transpose()?;
        read_vector_index_listing(&source, &image.meta, &index, memory, &noted)?;
        grafeo_common::testing::residency::run_before_install();
        Ok(ReadForm { index, noted, room })
    }

    /// Lets go of the saved form of the index of `slot`, unless a checkpoint gave it another than
    /// `image` since.
    fn drop_form(&self, slot: &Slot, image: &Arc<SavedImage>) {
        let mut inner = self.inner.write();
        inner.counting(Touched::none(), |inner| {
            if let Some(entry) = inner.indexes.vector.get_mut(&slot.search_key()) {
                entry.saved.take_if(|form| Arc::ptr_eq(&form.image, image));
            }
        });
        inner.settle();
    }

    /// Restores each vector index on file, of this store and its named graphs, whose saved form
    /// may hold something of a node that is gone: it has rows noted, or it is a scalar index with
    /// what 0.6.4 learned from its vectors. The next checkpoint then writes it anew, as `compact()`
    /// promises of deleted data.
    ///
    /// # Errors
    ///
    /// As `restore_declared`.
    pub fn load_changed_vector_indexes(&self) -> Result<()> {
        // Each with its image when no row of it changed.
        let on_file: Vec<(String, String, Option<Arc<SavedImage>>)> = {
            let inner = self.inner.read();
            let entries = inner.indexes.vector.values();
            entries
                .filter_map(|entry| {
                    let form = entry.saved.as_ref()?;
                    let unchanged = form.noted.lock().is_empty();
                    let image = if unchanged {
                        Some(Arc::clone(form.image()?))
                    } else {
                        None
                    };
                    let (label, property) = entry.on();
                    Some((label.to_string(), property.to_string(), image))
                })
                .collect()
        };
        for (label, property, unchanged) in on_file {
            let load = match (unchanged, self.files()) {
                // The load tells what is wrong with one that does not read.
                (Some(image), Some(files)) => {
                    let source = image.source(&**files, &self.residency);
                    holds_scalar_codes(&source, &image.meta).unwrap_or(true)
                }
                _ => true,
            };
            if load {
                self.require_search(Kind::Vector, &label, &property)?;
            }
        }
        for name in self.graph_names() {
            if let Some(graph) = self.graph(&name) {
                graph.load_changed_vector_indexes()?;
            }
        }
        Ok(())
    }
}
