//! The saved index sections an open restores indexes from (#711): the `VectorStore` section
//! of the image, read when this build reads its version, its metadata reads and it is tied to
//! the image's LPG section. A vector index the section holds with its catalog definition is
//! restored from it, its listed nodes taken again from the rows; any other is built from the
//! rows, with a warning when the section was there but could not be used.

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
    /// No saved index: every index is built from the rows.
    pub(in crate::database) fn none() -> Self {
        Self {
            vector: None,
            file: None,
        }
    }

    /// The saved index sections of `image`, the image of the database file `file`, whose
    /// LPG section was written at `lpg_epoch`. A `VectorStore` section of another version,
    /// with metadata that does not read, or of another epoch is left out with a warning, and
    /// its indexes are built from the rows; an image without one gives none, silently.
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

    /// Restores the vector index `def` defines in `target` from the `VectorStore` section
    /// when it holds the index with that definition: `false` when it does not or the index
    /// cannot be restored (with a warning when the section was there), and the caller builds
    /// it from the rows.
    pub(in crate::database) fn restore_vector_index(
        &self,
        target: &RowGroupStore,
        def: &VectorIndexDefinition,
    ) -> bool {
        let Some((source, meta)) = &self.vector else {
            return false;
        };
        let named = named_file(self.file);
        let Ok(record) = crate::database::catalog_records::vector_index_record(def) else {
            return false;
        };
        let Some(index_meta) = target.saved_vector_index(meta, &SavedDefinition::Index(record))
        else {
            grafeo_common::grafeo_warn!(
                "the VectorStore section{named} holds no vector index :{}({}) of its \
                 definition: built from the data",
                def.label,
                def.property
            );
            return false;
        };
        let members = index_meta
            .groups
            .iter()
            .fold(0u64, |sum, (_, count)| sum.saturating_add(*count));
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
        match target.restore_vector_index(
            &def.label,
            &def.property,
            Arc::new(index),
            &**source,
            index_meta,
        ) {
            Ok(true) => {
                grafeo_common::grafeo_info!(
                    "Vector index restored: :{}({}) - {members} vectors",
                    def.label,
                    def.property
                );
                true
            }
            Ok(false) => {
                grafeo_common::grafeo_info!(
                    "the saved vector index :{}({}) lists too many vectors written while it was \
                     saved to restore it cheaper than a build: built from the data",
                    def.label,
                    def.property
                );
                false
            }
            // A bug, not the section: reads as one.
            Err(err @ grafeo_common::utils::error::Error::Internal(_)) => {
                grafeo_common::grafeo_warn!(
                    "the saved vector index :{}({}) was not restored, an internal error \
                     ({err}): built from the data",
                    def.label,
                    def.property
                );
                false
            }
            Err(err) => {
                grafeo_common::grafeo_warn!(
                    "the saved vector index :{}({}) in the VectorStore section{named} cannot \
                     be used ({err}): built from the data",
                    def.label,
                    def.property
                );
                false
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
            "the VectorStore section{named} is of version {}, not read: its vector indexes are \
             built from the data",
            source.section_version()
        );
        return None;
    }
    let meta = match saved::read_meta(&*source) {
        Ok(meta) => meta,
        Err(err) => {
            grafeo_common::grafeo_warn!(
                "the VectorStore section{named} is damaged ({err}): its vector indexes are built \
                 from the data"
            );
            return None;
        }
    };
    if Some(meta.epoch) != lpg_epoch {
        grafeo_common::grafeo_warn!(
            "the VectorStore section{named} is of epoch {}, the LPG section of {lpg_epoch:?}: \
             its vector indexes are built from the data",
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
