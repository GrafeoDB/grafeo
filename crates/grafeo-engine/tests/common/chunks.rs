//! Where a chunk of a database file is, and damage to it on disk: for `lazy_indexes`, `lazy_open`
//! and `saved_vector_index_after_upgrade`.

use std::path::Path;

use grafeo_common::storage::{ChunkMeta, ChunkPlace};
use grafeo_common::types::{NodeId, ReadView};
use grafeo_core::graph::GraphStore;
use grafeo_engine::GrafeoDB;

/// Turns one byte in the middle of the stored chunk at `place`.
pub fn damage(path: &Path, place: ChunkPlace) {
    let mut bytes = std::fs::read(path).unwrap();
    let at = usize::try_from(place.offset + place.length / 2).unwrap();
    bytes[at] ^= 0xff;
    std::fs::write(path, bytes).unwrap();
}

/// The chunk of the active image that holds `property` of `node`, and where it is.
pub fn column_chunk(db: &GrafeoDB, node: NodeId, property: &str) -> (ChunkMeta, ChunkPlace) {
    let store = db.store().unwrap();
    store.drop_every_part();
    store
        .node_property(node, property, ReadView::latest())
        .unwrap()
        .expect("the node has the property");
    let column = store
        .part_refs()
        .into_iter()
        .find(|part| part.resident && part.part.starts_with("column "))
        .expect("the chunk that was read");
    column.refs[0]
}
