//! A database file checkpointed again with one section changed, chunk for chunk, for tests of
//! what an open makes of a damaged or crafted section.

use std::path::Path;

use grafeo_common::storage::{ChunkMeta, Section, SectionSink, SectionSource, SectionType};
use grafeo_common::utils::error::{Error, Result};
use grafeo_storage::file::{CheckpointHeader, GrafeoFileManager};

/// A section written back chunk for chunk, as it was read.
pub struct Replayed {
    /// The section's type.
    pub section_type: SectionType,
    /// Its version.
    pub version: u8,
    /// Its chunks, as read: metadata and bytes.
    pub chunks: Vec<(ChunkMeta, Vec<u8>)>,
}

impl Section for Replayed {
    fn section_type(&self) -> SectionType {
        self.section_type
    }

    fn version(&self) -> u8 {
        self.version
    }

    fn serialize(&self) -> Result<Vec<u8>> {
        Err(Error::Internal("a replayed section writes chunks".into()))
    }

    fn deserialize(&mut self, _data: &[u8]) -> Result<()> {
        Err(Error::Internal("a replayed section is not read".into()))
    }

    fn write_to(&self, sink: &mut dyn SectionSink) -> Result<()> {
        for (meta, bytes) in &self.chunks {
            sink.write_chunk(*meta, bytes)?;
        }
        Ok(())
    }

    fn read_from(&mut self, _source: &dyn SectionSource) -> Result<()> {
        Err(Error::Internal("a replayed section is not read".into()))
    }

    fn is_dirty(&self) -> bool {
        true
    }

    fn mark_clean(&self) {}

    fn memory_usage(&self) -> usize {
        0
    }
}

/// Checkpoints the file again with every section of its active image, chunk for chunk, `section`
/// changed by `edit`.
///
/// # Panics
///
/// If the file cannot be read or written, or holds no `section`.
pub fn rewrite_section(path: &Path, section: SectionType, edit: impl FnOnce(&mut Replayed)) {
    let manager = GrafeoFileManager::open(path, None).unwrap();
    let mut sections: Vec<Replayed> = manager
        .read_image(|image| {
            let mut sections = Vec::new();
            for section_type in (0..=u8::MAX).filter_map(SectionType::from_u8) {
                let Some(source) = image.section_source(section_type) else {
                    continue;
                };
                let chunks = (0..source.chunks().len())
                    .map(|at| Ok((source.chunks()[at], source.fetch(at)?.to_vec())))
                    .collect::<Result<Vec<_>>>()?;
                sections.push(Replayed {
                    section_type,
                    version: source.section_version(),
                    chunks,
                });
            }
            Ok(sections)
        })
        .unwrap();
    let target = sections
        .iter_mut()
        .find(|replayed| replayed.section_type == section)
        .unwrap();
    edit(target);
    let active = manager.active_header();
    let sections: Vec<&dyn Section> = sections.iter().map(|s| s as &dyn Section).collect();
    manager
        .write_checkpoint(
            &sections,
            &CheckpointHeader {
                checkpoint_lsn: active.checkpoint_lsn,
                epoch: active.epoch,
                last_transaction_id: active.last_transaction_id,
                node_count: active.node_count,
                edge_count: active.edge_count,
                format_revision: active.format_revision,
            },
        )
        .unwrap();
    manager.close().unwrap();
}
