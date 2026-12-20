//! The `VectorStore` section a checkpoint, a full backup, a save and
//! `to_memory` write (#711): every vector index of every graph the
//! checkpoint took with its marks, written after commits go on (the parent
//! module has the format). A checkpoint reuses the pieces of each node row
//! group whose content for an index did not change since the image it
//! follows; a copy writes every piece. Of an index still to be restored from
//! its saved form (`on_file`) both write that form, a copy by copying its
//! pieces, with the rows the store changed since in its list.
//!
//! The pieces are read from the indexes while writes go on, so a written
//! piece may hold content past the checkpoint's epoch E. The list makes
//! that safe: it holds every row whose state for the index may differ from
//! its state at E, in written and reused groups alike, every node a write
//! changed in the index while it was written, and the listed rows of the
//! reused groups. A deleted node stays a member until its reclamation,
//! while the rows at E hold no deleted row, so it is listed until then; a
//! removed value or label leaves the index at its commit. An open derives
//! the listed rows again from the rows at E.

use std::sync::Arc;

use grafeo_common::storage::catalog_record::IndexKindRecord;
use grafeo_common::storage::section::{ChunkMeta, Section, SectionSink, SectionType};
use grafeo_common::storage::{ChunkCaps, ImageId};
use grafeo_common::utils::error::{Error, Result};

use super::{
    IndexColumns, Reusable, SAVED_META_LAYOUT, SavedDefinition, SavedIndexMeta, SavedMeta,
    VECTOR_INDEX_SECTION_VERSION, WrittenIndex, encode_meta, quantizer_kind, read_meta,
    reused_chunks, write_form, write_index,
};
use crate::graph::rowgroup::CheckpointSnapshot;
use crate::graph::rowgroup::checkpoint::SnapshotGraph;
use crate::graph::rowgroup::index::on_file::TakenForm;
use crate::graph::rowgroup::index::vector::built_cheaper;
use crate::graph::rowgroup::index::{IndexNotice, TakenVectorIndex};
use crate::index::vector::VectorIndexKind;

/// The catalog's record of the vector index on `label` and `property`:
/// the definition a saved index is tied to, as the catalog writes it, so an
/// open compares the two with the catalog's own equality.
pub type VectorIndexRecord =
    Arc<dyn Fn(&str, &str, &VectorIndexKind) -> Result<IndexKindRecord> + Send + Sync>;

/// The `VectorStore` section (version 4) of a checkpoint's snapshot.
pub struct VectorIndexSection {
    snapshot: Arc<CheckpointSnapshot>,
    record: VectorIndexRecord,
    caps: ChunkCaps,
}

impl VectorIndexSection {
    /// The section of `snapshot`'s vector indexes, each tied to the
    /// definition `record` gives it, in chunks of at most
    /// [`ChunkCaps::current`].
    #[must_use]
    pub fn from_snapshot(snapshot: Arc<CheckpointSnapshot>, record: VectorIndexRecord) -> Self {
        Self {
            snapshot,
            record,
            caps: ChunkCaps::current(),
        }
    }

    /// Chunks of at most `caps`.
    #[must_use]
    pub fn with_caps(mut self, caps: ChunkCaps) -> Self {
        self.caps = caps;
        self
    }

    /// The indexes to write with their definitions and columns: a column
    /// kept from the image followed for an index it holds with the same
    /// definition in the same graph (its position there), new ones from its
    /// next column. `None` when the column ids run out.
    fn plan<'s>(&'s self, previous: Option<&SavedMeta>) -> Result<Option<(Vec<Planned<'s>>, u32)>> {
        let mut next_column = previous.map_or(0, |meta| meta.next_column);
        let mut planned = Vec::new();
        for graph in &self.snapshot.graphs {
            for taken in &graph.marks.vectors {
                let definition = SavedDefinition::Index((self.record)(
                    &taken.label,
                    &taken.property,
                    &taken.index,
                )?);
                let quantized = quantizer_kind(&taken.index).is_some();
                let before = previous.and_then(|meta| {
                    meta.indexes.iter().position(|index| {
                        index.graph_id == graph.id
                            && index.definition == definition
                            && index.quantizer_column.is_some() == quantized
                    })
                });
                let columns = match before
                    .map(|at| &previous.expect("a position in it").indexes[at])
                {
                    Some(index) => IndexColumns {
                        graph_id: graph.id,
                        column: index.column,
                        quantizer_column: index.quantizer_column,
                    },
                    None => {
                        let column = next_column;
                        let Some(after) = next_column.checked_add(1 + u32::from(quantized)) else {
                            return Ok(None);
                        };
                        next_column = after;
                        IndexColumns {
                            graph_id: graph.id,
                            column,
                            quantizer_column: quantized.then(|| column + 1),
                        }
                    }
                };
                planned.push(Planned {
                    graph,
                    taken,
                    definition,
                    columns,
                    before,
                });
            }
        }
        Ok(Some((planned, next_column)))
    }

    /// Writes one planned index: with its saving list, begun at the snapshot
    /// (so every member a write changed after E is listed, the side effects
    /// of a write in other rows too), and the rows that changed after E,
    /// reusing what the image followed holds of it when the graph's chunks
    /// are that image's.
    fn write_one(
        &self,
        sink: &mut dyn SectionSink,
        planned: &Planned<'_>,
        followed: Option<(ImageId, &SavedMeta)>,
    ) -> Result<SavedIndexMeta> {
        let Planned {
            graph,
            taken,
            columns,
            before,
            ..
        } = planned;
        let index = &taken.index;
        let listed = graph.store.inner.read().rows_changed_after(
            &taken.property,
            self.snapshot.epoch().as_u64(),
            &|id| index.contains(id),
        );
        let marks = &graph.marks;
        // What the index holds of a group (its members' saved forms, links,
        // vector hashes and codes) changed since the image followed exactly
        // when a write to the index touched the group. Every write that
        // changes it records the groups it changed (`note_changed`), under
        // the topology's write lock: `HnswIndex::insert` (an alias, a first
        // node, a node with its relinked neighbours), `HnswIndex::remove` (an
        // alias, a promoted successor and its aliases, a node with its mended
        // neighbours), the quantized index's insert and remove through them
        // (a code changes only with its node), and a quantizer fit (every
        // member). The store writes the index only through these:
        // `sync_vector_entry` (a value, a
        // label or a created row, their rollback, and `reconcile_vectors`),
        // `unindex_vectors` (a collected delete, a rolled-back create), and
        // an index built again is a new index built by `insert`. The restore
        // functions (`restore_saved`, `restore_code`, `restore_quantizer`,
        // `begin_restore`, `restore_node`, `repick_entry_point`) run when an
        // index is loaded, before a checkpoint follows its image. A row, key, label or settle mark
        // without a touched group leaves the pieces as they were.
        let changed = |group: u64| taken.touched.contains(&group);
        let reusable = match (followed, before) {
            (Some((image, meta)), Some(at)) if marks.baseline == Some(image) => sink
                .previous()
                .and_then(|(_, source)| Reusable::of(source, &meta.indexes[*at])),
            _ => None,
        };
        let written = write_index(
            sink,
            *columns,
            index,
            listed,
            || graph.store.end_vector_save(&taken.saving),
            reusable.map(|reusable| (reusable, &changed as &dyn Fn(u64) -> bool)),
            self.caps,
        )?;
        Ok(planned.meta(written))
    }

    /// Writes one planned index as its saved `form` has it. `None`, with no
    /// chunk written, when so many rows changed that a build costs less, or
    /// when the form has to be copied and does not read, which the store is
    /// told of: an open of the image builds the index from the rows.
    fn write_saved(
        &self,
        sink: &mut dyn SectionSink,
        planned: &Planned<'_>,
        form: &TakenForm,
    ) -> Result<Option<SavedIndexMeta>> {
        let store = &planned.graph.store;
        let Some(files) = store.files() else {
            return Err(Error::Internal(
                "a saved vector index of a store without a file".to_string(),
            ));
        };
        if built_cheaper(form.listed.len(), form.image.meta.members()) {
            return Ok(None);
        }
        let source = form.image.source(&**files, &store.residency);
        let previous = sink.previous().map(|(_, previous)| previous);
        let columns = planned.columns;
        let reused = match reused_chunks(form, &source, columns, previous) {
            Ok(reused) => reused,
            Err(error) => {
                let taken = planned.taken;
                store.notify(IndexNotice::LeftOut {
                    index: format!(":{}({})", taken.label, taken.property),
                    error: &files.in_file_remade(error),
                });
                return Ok(None);
            }
        };
        let written = write_form(sink, form, &source, columns, reused.as_deref(), self.caps)?;
        let meta = planned.meta(written);
        // Written twice, a section writes the same.
        let _ = form.written.set(meta.clone());
        Ok(Some(meta))
    }
}

/// An index a section writes: its graph, the index as the checkpoint took
/// it, its definition, its columns, and its position in the metadata of the
/// image followed when that image holds it.
struct Planned<'s> {
    graph: &'s SnapshotGraph,
    taken: &'s TakenVectorIndex,
    definition: SavedDefinition,
    columns: IndexColumns,
    before: Option<usize>,
}

impl Planned<'_> {
    /// Its entry in the section's metadata, `written` as its columns.
    fn meta(&self, written: WrittenIndex) -> SavedIndexMeta {
        SavedIndexMeta {
            graph_id: self.columns.graph_id,
            column: self.columns.column,
            quantizer_column: self.columns.quantizer_column,
            definition: self.definition.clone(),
            groups: written.groups,
            entry: written.entry,
        }
    }
}

impl Section for VectorIndexSection {
    fn section_type(&self) -> SectionType {
        SectionType::VectorStore
    }

    fn version(&self) -> u8 {
        VECTOR_INDEX_SECTION_VERSION
    }

    /// Version 4 has no form as one blob: it is written as chunks.
    fn serialize(&self) -> Result<Vec<u8>> {
        Err(Error::Internal(
            "the VectorStore section (version 4) is written as chunks, not as one blob".to_string(),
        ))
    }

    fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
        Err(Error::Internal(
            "the VectorStore section (version 4) is read as chunks, not as one blob".to_string(),
        ))
    }

    /// Writes every vector index the snapshot took, in the order of its
    /// graphs and of label and key, then the metadata chunk with E. A
    /// previous section of another version, or one whose metadata does not
    /// read, is not reused; when the column ids run out every index is
    /// numbered from 0 again and written whole.
    fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
        let followed: Option<(ImageId, SavedMeta)> = sink.previous().and_then(|(image, source)| {
            (source.section_version() == VECTOR_INDEX_SECTION_VERSION)
                .then(|| read_meta(source).ok())
                .flatten()
                .map(|meta| (image, meta))
        });
        let (planned, next_column, followed) =
            match self.plan(followed.as_ref().map(|(_, meta)| meta))? {
                Some((planned, next_column)) => (planned, next_column, followed),
                None => {
                    let (planned, next_column) = self.plan(None)?.ok_or_else(|| {
                        Error::Internal("more vector indexes than column ids".to_string())
                    })?;
                    (planned, next_column, None)
                }
            };
        let mut indexes = Vec::with_capacity(planned.len());
        for one in &planned {
            let followed = followed.as_ref().map(|(image, meta)| (*image, meta));
            indexes.extend(match &one.taken.on_file {
                Some(form) => self.write_saved(sink, one, form)?,
                None => Some(self.write_one(sink, one, followed)?),
            });
        }
        indexes.sort_by_key(|index| (index.graph_id, index.column));
        let meta = SavedMeta {
            layout: SAVED_META_LAYOUT,
            epoch: self.snapshot.epoch().as_u64(),
            max_bytes: self.caps.max_bytes,
            next_column,
            indexes,
        };
        sink.write_chunk(ChunkMeta::meta(), &encode_meta(&meta)?)
    }

    /// An open reads the section's metadata with [`read_meta`] and each
    /// index with [`read_vector_index`](super::read_vector_index).
    fn read_from(&mut self, _source: &dyn grafeo_common::storage::SectionSource) -> Result<()> {
        Err(Error::Internal(
            "the VectorStore section is read index by index, not into a section".to_string(),
        ))
    }

    fn is_dirty(&self) -> bool {
        false
    }

    fn mark_clean(&self) {}

    /// The indexes' bytes are counted in the store's account.
    fn memory_usage(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests;
