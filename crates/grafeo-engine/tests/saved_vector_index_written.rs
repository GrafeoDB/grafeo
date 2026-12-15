//! The `VectorStore` section (version 4) a checkpoint writes (#711): every
//! vector index of every graph, tied to the catalog's record of it, reusing
//! the pieces of an index that did not change, encrypted as every chunk, and
//! written by a save and a full backup too. The open restores the indexes
//! from it: `saved_vector_index_restored.rs`.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main saved_vector_index_written::
//! ```

#![cfg(all(feature = "grafeo-file", feature = "gql", feature = "vector-index"))]

use std::path::Path;

use grafeo_common::storage::catalog_record::{
    DistanceMetricRecord, IndexKindRecord, QuantizationRecord,
};
use grafeo_common::storage::{ChunkKind, SectionType};
use grafeo_core::graph::rowgroup::saved::{SavedDefinition, SavedMeta, read_meta};
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;

/// The metadata and the chunk kinds of the `VectorStore` section of `manager`'s active image,
/// `None` when it has none.
fn vector_section(manager: &GrafeoFileManager) -> Option<(SavedMeta, Vec<ChunkKind>)> {
    manager
        .read_image(|image| {
            let Some(source) = image.section_source(SectionType::VectorStore) else {
                return Ok(None);
            };
            assert_eq!(source.section_version(), 4);
            let kinds = source.chunks().iter().map(|chunk| chunk.kind).collect();
            Ok(Some((read_meta(source.as_ref())?, kinds)))
        })
        .unwrap()
}

/// The `VectorStore` section of the file at `path`.
fn vector_section_of(path: &Path) -> Option<(SavedMeta, Vec<ChunkKind>)> {
    let manager = GrafeoFileManager::open(path, None).unwrap();
    let section = vector_section(&manager);
    manager.close().unwrap();
    section
}

/// Docs with three-dimensional embeddings in the default graph and in graph
/// `trips`, each with a vector index on `emb`.
fn docs_in_two_graphs(db: &GrafeoDB) {
    db.execute(
        "INSERT (:Doc {title: 'Amsterdam', emb: vector([3.0, 19.0, 88.0])}), \
         (:Doc {title: 'Berlin', emb: vector([88.0, 19.0, 3.0])}), \
         (:Doc {title: 'Prague', emb: vector([19.0, 88.0, 3.0])})",
    )
    .unwrap();
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb)")
        .unwrap();
    db.create_graph("trips").unwrap();
    let trips = db.graph("trips").unwrap();
    trips
        .execute(
            "INSERT (:Doc {title: 'Paris', emb: vector([1.0, 2.0, 3.0])}), \
             (:Doc {title: 'Utrecht', emb: vector([3.0, 2.0, 1.0])})",
        )
        .unwrap();
    trips
        .execute("CREATE VECTOR INDEX trip_emb ON :Doc(emb)")
        .unwrap();
}

/// The catalog's record of a default vector index on `:Doc(emb)` of three
/// dimensions.
fn doc_emb() -> SavedDefinition {
    SavedDefinition::Index(IndexKindRecord::Vector {
        label: "Doc".to_string(),
        property: "emb".to_string(),
        dimensions: 3,
        metric: DistanceMetricRecord::Cosine,
        m: 16,
        ef_construction: 128,
        quantization: QuantizationRecord::None,
    })
}

/// A database's file holds every vector index of every graph after its
/// close, each with its graph, the catalog's definition and its members by
/// row group, and nothing listed; a file without a vector index has no such
/// section.
#[test]
fn a_checkpoint_writes_every_vector_index_of_every_graph() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    docs_in_two_graphs(&db);
    db.close().unwrap();
    let (meta, kinds) = vector_section_of(&path).expect("a VectorStore section");
    assert_eq!(meta.indexes.len(), 2, "{meta:?}");
    let (default, trips) = (&meta.indexes[0], &meta.indexes[1]);
    assert_eq!(default.graph_id, 0);
    assert_ne!(trips.graph_id, 0, "{meta:?}");
    assert_eq!(default.definition, doc_emb());
    assert_eq!(trips.definition, doc_emb());
    assert_eq!(default.groups, vec![(0, 3)]);
    assert_eq!(trips.groups, vec![(0, 2)]);
    assert_eq!(kinds.last(), Some(&ChunkKind::Meta));

    let plain = dir.path().join("plain.grafeo");
    let db = GrafeoDB::with_config(Config::persistent(&plain)).unwrap();
    db.execute("INSERT (:Doc {title: 'Amsterdam'})").unwrap();
    db.close().unwrap();
    assert!(
        vector_section_of(&plain).is_none(),
        "no vector index, no section"
    );
}

/// A checkpoint after which nothing changed reuses every piece of the
/// section and writes its list streams and metadata again; one doc set
/// writes the pieces of its index again, not those of the other graph.
#[test]
fn a_checkpoint_after_no_change_reuses_every_piece() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    docs_in_two_graphs(&db);
    db.wal_checkpoint().unwrap();
    let manager = db.file_manager().unwrap();
    let (_, kinds) = vector_section(&manager).unwrap();
    let pieces = kinds
        .iter()
        .filter(|kind| **kind == ChunkKind::Column)
        .count();
    assert!(pieces >= 2, "{kinds:?}");

    db.wal_checkpoint().unwrap();
    let stats = manager.last_checkpoint_stats().unwrap();
    // The LPG section's three streams of both graphs and its metadata, and
    // this section's two list streams and its metadata.
    assert_eq!(stats.chunks_written, 10, "{stats:?}");
    assert!(stats.chunks_reused >= pieces, "{stats:?}");

    db.execute("MATCH (d:Doc {title: 'Berlin'}) SET d.emb = vector([80.0, 20.0, 5.0])")
        .unwrap();
    db.wal_checkpoint().unwrap();
    let stats = manager.last_checkpoint_stats().unwrap();
    assert!(stats.chunks_written > 10, "{stats:?}");
    assert!(stats.chunks_reused > 0, "{stats:?}");
    db.close().unwrap();
}

/// A save and a full backup write the section, every piece anew.
#[test]
#[cfg(feature = "wal")]
fn a_save_and_a_full_backup_write_the_section() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    docs_in_two_graphs(&db);
    db.wal_checkpoint().unwrap();

    let saved = dir.path().join("saved.grafeo");
    db.save(&saved).unwrap();
    let (meta, _) = vector_section_of(&saved).expect("the save holds the section");
    assert_eq!(meta.indexes.len(), 2);

    let backups = dir.path().join("backups");
    let segment = db.backup_full(&backups).unwrap();
    let (meta, _) =
        vector_section_of(&backups.join(&segment.filename)).expect("the backup holds the section");
    assert_eq!(meta.indexes.len(), 2);
    db.close().unwrap();
}

/// Every chunk of the section is encrypted: no piece's bytes are in the
/// file in the clear, where an unencrypted twin holds them.
#[test]
#[cfg(all(feature = "encryption", not(miri)))]
fn no_piece_of_an_encrypted_file_is_in_the_clear() {
    use std::sync::Arc;

    use grafeo_common::encryption::KeyChain;
    use grafeo_engine::config::EncryptionConfig;

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }
    let chain = Arc::new(KeyChain::new([88; 32]));
    let dir = tempfile::tempdir().unwrap();
    let mut pieces_of = Vec::new();
    for (name, key) in [("plain.grafeo", None), ("encrypted.grafeo", Some(&chain))] {
        let path = dir.path().join(name);
        let config = Config::persistent(&path);
        let config = match key {
            Some(chain) => config.with_encryption(EncryptionConfig::new(Arc::clone(chain))),
            None => config,
        };
        let db = GrafeoDB::with_config(config).unwrap();
        docs_in_two_graphs(&db);
        db.wal_checkpoint().unwrap();
        let pieces: Vec<Vec<u8>> = db
            .file_manager()
            .unwrap()
            .read_image(|image| {
                let source = image
                    .section_source(SectionType::VectorStore)
                    .expect("a VectorStore section");
                (0..source.chunks().len())
                    .filter(|&at| source.chunks()[at].kind == ChunkKind::Column)
                    .map(|at| Ok(source.fetch(at)?.to_vec()))
                    .collect()
            })
            .unwrap();
        db.close().unwrap();
        // A piece of each graph's index at least.
        assert!(pieces.len() >= 2, "{} pieces", pieces.len());
        pieces_of.push((std::fs::read(&path).unwrap(), pieces));
    }
    let (plain_file, plain_pieces) = &pieces_of[0];
    let (encrypted_file, encrypted_pieces) = &pieces_of[1];
    assert!(
        plain_pieces.iter().all(|piece| contains(plain_file, piece)),
        "an unencrypted file holds its pieces as they decode"
    );
    assert!(
        encrypted_pieces
            .iter()
            .all(|piece| !contains(encrypted_file, piece)),
        "no piece of the encrypted file is in the clear"
    );
}
