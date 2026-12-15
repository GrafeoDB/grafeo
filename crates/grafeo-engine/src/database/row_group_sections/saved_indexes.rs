//! The saved index sections an open restores indexes from (#711): the `VectorStore` section
//! of the image, read when this build reads its version, its metadata reads and it is tied to
//! the image's LPG section. A vector index the section holds with its catalog definition is
//! restored from it, its listed nodes taken again from the rows: by its first use when the image
//! is a file's, at the open when it is one in memory. The first use of any other builds it from
//! the rows, with a warning at the open when the section was there but could not be used.

use std::path::Path;
use std::sync::Arc;

use grafeo_common::storage::{ImageSource, SectionSource, SectionType};
use grafeo_core::graph::rowgroup::RowGroupStore;
use grafeo_core::graph::rowgroup::saved::{self, SavedDefinition, SavedMeta};

use crate::database::catalog_section::VectorIndexDefinition;

/// The saved index sections of an image.
pub(in crate::database) struct SavedIndexes<'a> {
    /// The `VectorStore` section and its metadata.
    vector: Option<(Box<dyn SectionSource + 'a>, SavedMeta)>,
    /// The database file the image is of, which a warning names.
    file: Option<&'a Path>,
}

impl<'a> SavedIndexes<'a> {
    /// The saved index sections of `image`, the image of the database file `file`, whose
    /// LPG section was written at `lpg_epoch`. A `VectorStore` section of another version,
    /// with metadata that does not read, or of another epoch is left out with a warning, and
    /// the first use of each of its indexes builds it from the rows; an image without one gives
    /// none, silently.
    pub(in crate::database) fn read(
        image: &'a dyn ImageSource,
        file: Option<&'a Path>,
        lpg_epoch: Option<u64>,
    ) -> Self {
        Self {
            vector: read_vector(image, file, lpg_epoch),
            file,
        }
    }

    /// Leaves the vector index `def` defines in `target` for its first use to restore from the
    /// `VectorStore` section, when that holds the index with that definition; restores it now
    /// when the section is in memory. One it does not hold (no search built it before the
    /// checkpoint, say) or that cannot be restored (with a warning) is left for its first use to
    /// build from the rows.
    pub(in crate::database) fn restore_vector_index(
        &self,
        target: &RowGroupStore,
        def: &VectorIndexDefinition,
    ) {
        let Some((source, meta)) = &self.vector else {
            return;
        };
        let named = named_file(self.file);
        let Ok(record) = crate::database::catalog_records::vector_index_record(def) else {
            return;
        };
        let Some(index_meta) = target.saved_vector_index(meta, &SavedDefinition::Index(record))
        else {
            grafeo_common::grafeo_info!(
                "the VectorStore section{named} holds no vector index :{}({}) of its \
                 definition: its first use builds it from the data",
                def.label,
                def.property
            );
            return;
        };
        let members = index_meta.members();
        let index = crate::database::Open::build_vector_index(
            def.dimensions,
            def.metric,
            Some(def.m),
            Some(def.ef_construction),
            def.quantization
                .unwrap_or(grafeo_core::index::vector::QuantizationType::None),
            // No capacity: `members` is the file's count, unchecked until the pieces decode,
            // so the index grows as they do.
            0,
        );
        let (label, property) = (def.label.as_str(), def.property.as_str());
        let restored = match target
            .declare_saved_vector_index(label, property, index, &**source, index_meta)
        {
            Ok(None) => {
                grafeo_common::grafeo_info!(
                    "Vector index :{label}({property}) - {members} vectors, on file until its \
                         first use"
                );
                return;
            }
            Ok(Some(index)) => {
                let index = Arc::new(index);
                target.restore_vector_index(label, property, index, &**source, index_meta)
            }
            Err(err) => Err(err),
        };
        match restored {
            Ok(true) => {
                grafeo_common::grafeo_info!(
                    "Vector index restored: :{}({}) - {members} vectors",
                    def.label,
                    def.property
                );
            }
            Ok(false) => {
                grafeo_common::grafeo_info!(
                    "the saved vector index :{}({}) lists too many vectors written while it was \
                     saved to restore it cheaper than a build: its first use builds it from \
                     the data",
                    def.label,
                    def.property
                );
            }
            // A bug, not the section: reads as one.
            Err(err @ grafeo_common::utils::error::Error::Internal(_)) => {
                grafeo_common::grafeo_warn!(
                    "the saved vector index :{}({}) was not restored, an internal error \
                     ({err}): its first use builds it from the data",
                    def.label,
                    def.property
                );
            }
            Err(err) => {
                grafeo_common::grafeo_warn!(
                    "the saved vector index :{}({}) in the VectorStore section{named} cannot \
                     be used ({err}): its first use builds it from the data",
                    def.label,
                    def.property
                );
            }
        }
    }
}

/// The `VectorStore` section of `image` and its metadata, when it can be used (see
/// [`SavedIndexes::read`]).
fn read_vector<'a>(
    image: &'a dyn ImageSource,
    file: Option<&Path>,
    lpg_epoch: Option<u64>,
) -> Option<(Box<dyn SectionSource + 'a>, SavedMeta)> {
    let source = image.section_source(SectionType::VectorStore)?;
    let named = named_file(file);
    if source.section_version() != saved::VECTOR_INDEX_SECTION_VERSION {
        grafeo_common::grafeo_warn!(
            "the VectorStore section{named} is of version {}, not read: the first use of each \
             vector index builds it from the data",
            source.section_version()
        );
        return None;
    }
    let meta = match saved::read_meta(&*source) {
        Ok(meta) => meta,
        Err(err) => {
            grafeo_common::grafeo_warn!(
                "the VectorStore section{named} is damaged ({err}): the first use of each vector \
                 index builds it from the data"
            );
            return None;
        }
    };
    if Some(meta.epoch) != lpg_epoch {
        grafeo_common::grafeo_warn!(
            "the VectorStore section{named} is of epoch {}, the LPG section of {lpg_epoch:?}: \
             the first use of each vector index builds it from the data",
            meta.epoch
        );
        return None;
    }
    Some((source, meta))
}

/// ` of <file>` for a warning, or nothing without a file.
fn named_file(file: Option<&Path>) -> String {
    file.map_or_else(String::new, |file| format!(" of {}", file.display()))
}
