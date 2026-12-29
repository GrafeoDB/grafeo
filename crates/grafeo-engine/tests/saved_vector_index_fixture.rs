//! The saved vector index fixture (#711): a database file whose `VectorStore` section (version
//! 4) holds a vector index of every quantization and one of a named graph, with writes after its
//! last checkpoint in its WAL (see `fixtures/saved-vector-indexes/README.md`). Its open restores
//! every index from the section at its first use, with the rows the WAL's writes changed taken out
//! and entered again, so each index equals the twin, the same steps run now in memory, and differs
//! from an index built from the rows. A file a release
//! before 0.6.4 wrote has its vector index built at its first use, and the next close saves it.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main saved_vector_index_fixture::
//! ```

#![cfg(all(
    feature = "grafeo-file",
    feature = "wal",
    feature = "gql",
    feature = "vector-index"
))]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use grafeo_common::storage::section::ChunkKind;
use grafeo_common::storage::{SectionType, read_stream};
use grafeo_core::graph::rowgroup::RowGroupStore;
use grafeo_core::graph::rowgroup::saved::{read_meta, read_vector_index};
use grafeo_core::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, SavedNode, VectorIndexKind,
};
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;

/// The fixture's directory, under the crate.
const FIXTURE_DIR: &str = "tests/fixtures/saved-vector-indexes/0.6.4";

/// The fixture's database file, in [`FIXTURE_DIR`], with its WAL beside it.
const FIXTURE_FILE: &str = "vectors.grafeo";

/// The database the published 0.6.4 wrote with a fitted scalar index, which no later one writes.
const SCALAR_DIR: &str = "tests/fixtures/saved-vector-indexes/0.6.4-scalar";

/// The released file with a vector index and no saved one: 0.6.0 saved no vector index.
const RELEASED: &str = "tests/fixtures/released/0.6.0/closed.grafeo";

/// The docs of the default graph, before the WAL's writes.
const DOCS: u64 = 64;

/// The stops of the named graph `trips`.
const STOPS: u64 = 20;

/// The default graph's indexes: one `:Doc` property per quantization.
const QUANTIZED: [(&str, Option<&str>); 4] = [
    ("emb_none", None),
    ("emb_scalar", Some("scalar")),
    ("emb_binary", Some("binary")),
    ("emb_product", Some("product")),
];

/// The values of a vector of `dimensions` for item `n` in `round`, in tenths: the same text,
/// so the same `f32` values, in every run.
fn vector_text(n: u64, round: u64, dimensions: u64) -> String {
    let values: Vec<String> = (0..dimensions)
        .map(|i| {
            let tenths = (n * 37 + i * 11 + round * 53) % 1_000;
            format!("{}.{}", tenths / 10, tenths % 10)
        })
        .collect();
    format!("vector([{}])", values.join(", "))
}

/// A `:Doc` insert of doc `n` in `round`, every indexed property set.
fn insert_doc(n: u64, round: u64) -> String {
    let properties: Vec<String> = QUANTIZED
        .iter()
        .map(|(property, _)| format!("{property}: {}", vector_text(n, round, 8)))
        .collect();
    format!("INSERT (:Doc {{n: {n}, {}}})", properties.join(", "))
}

/// A new vector for every indexed property of doc `n`, of `round`.
fn set_doc(n: u64, round: u64) -> String {
    let sets: Vec<String> = QUANTIZED
        .iter()
        .map(|(property, _)| format!("d.{property} = {}", vector_text(n, round, 8)))
        .collect();
    format!("MATCH (d:Doc {{n: {n}}}) SET {}", sets.join(", "))
}

/// The five vector indexes: one per quantization on `:Doc`, and `trips`'s on `:Stop`.
fn create_indexes(db: &GrafeoDB) {
    for (property, quantization) in QUANTIZED {
        db.create_vector_index(
            "Doc",
            property,
            Some(8),
            Some("euclidean"),
            None,
            None,
            quantization,
        )
        .unwrap();
    }
    db.graph("trips")
        .unwrap()
        .execute(
            "CREATE VECTOR INDEX stop_position ON :Stop(position) DIMENSION 4 METRIC 'euclidean'",
        )
        .unwrap();
}

/// The docs and stops, then new vectors for the first eight docs and the first four stops; with
/// `indexes_first`, the indexes come before the docs, so their lists are not the ones a build
/// from the rows makes.
fn checkpointed_steps(db: &GrafeoDB, indexes_first: bool) {
    db.execute("CREATE GRAPH trips").unwrap();
    if indexes_first {
        create_indexes(db);
    }
    for n in 0..DOCS {
        db.execute(&insert_doc(n, 0)).unwrap();
    }
    for n in 0..8 {
        db.execute(&set_doc(n, 1)).unwrap();
    }
    let trips = db.graph("trips").unwrap();
    for n in 0..STOPS {
        trips
            .execute(&format!(
                "INSERT (:Stop {{n: {n}, position: {}}})",
                vector_text(n, 0, 4)
            ))
            .unwrap();
    }
    for n in 0..4 {
        trips
            .execute(&format!(
                "MATCH (s:Stop {{n: {n}}}) SET s.position = {}",
                vector_text(n, 1, 4)
            ))
            .unwrap();
    }
}

/// The writes after the last checkpoint, in the WAL only: four new docs, new vectors for docs 10
/// and 11, doc 12 deleted, and a new stop.
fn wal_steps(db: &GrafeoDB) {
    for n in DOCS..DOCS + 4 {
        db.execute(&insert_doc(n, 0)).unwrap();
    }
    for n in [10, 11] {
        db.execute(&set_doc(n, 2)).unwrap();
    }
    db.execute("MATCH (d:Doc {n: 12}) DETACH DELETE d").unwrap();
    db.graph("trips")
        .unwrap()
        .execute(&format!(
            "INSERT (:Stop {{n: {STOPS}, position: {}}})",
            vector_text(STOPS, 0, 4)
        ))
        .unwrap();
}

/// Writes the fixture's database at `path`, as its README describes: the steps, a checkpoint,
/// the WAL's writes, and no close, so they stay in the WAL.
fn write_vectors(path: &Path) {
    let db = GrafeoDB::with_config(Config::persistent(path)).unwrap();
    checkpointed_steps(&db, true);
    db.wal_checkpoint().unwrap();
    wal_steps(&db);
    // No close: a close would checkpoint the WAL's writes into the file.
    std::mem::forget(db);
}

/// Writes the fixture again at the path `GRAFEO_WRITE_SAVED_VECTOR_INDEX_FIXTURE` names; a
/// no-op without it.
#[test]
fn write_the_fixture() {
    if let Some(path) = std::env::var_os("GRAFEO_WRITE_SAVED_VECTOR_INDEX_FIXTURE") {
        write_vectors(Path::new(&path));
    }
}

/// Copies the files and directories under `from` into `to`.
fn copy_files(from: &Path, to: &Path) {
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            std::fs::create_dir(&target).unwrap();
            copy_files(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A copy of the fixture (the file and its WAL), and the path of the copied file.
fn fixture() -> (tempfile::TempDir, PathBuf) {
    copy_of(FIXTURE_DIR)
}

/// A copy of the database in `fixture`, a directory under the crate.
fn copy_of(fixture: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    copy_files(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture),
        dir.path(),
    );
    let path = dir.path().join(FIXTURE_FILE);
    (dir, path)
}

/// Every member of the index on `label(property)` of `store` with its saved form.
fn forms_in(store: &RowGroupStore, label: &str, property: &str) -> BTreeMap<u64, SavedNode> {
    let index = store
        .get_vector_index(label, property)
        .unwrap_or_else(|| panic!("the index on :{label}({property})"));
    let hnsw = index.hnsw();
    assert_eq!(hnsw.first_unreachable(), None, ":{label}({property})");
    hnsw.member_ids()
        .into_iter()
        .map(|id| (id.as_u64(), hnsw.saved_form(id).expect("a member")))
        .collect()
}

/// The forms of every index of `db`: the four of `:Doc`, then `trips`'s.
fn all_forms(db: &GrafeoDB) -> Vec<BTreeMap<u64, SavedNode>> {
    let store = db.store().unwrap();
    let mut forms: Vec<_> = QUANTIZED
        .iter()
        .map(|(property, _)| forms_in(&store, "Doc", property))
        .collect();
    let trips = store.graph("trips").expect("the graph trips");
    forms.push(forms_in(&trips, "Stop", "position"));
    forms
}

/// The fixture is the database its README describes: its `VectorStore` section is of version 4
/// and holds the five indexes, and its WAL is there. A change of the format fails this test;
/// write the fixture again (see the README).
#[test]
fn the_fixture_holds_five_saved_vector_indexes_and_a_wal() {
    let (_dir, path) = fixture();
    assert!(
        path.with_extension("grafeo.wal").is_dir(),
        "the WAL beside the file"
    );
    let manager = GrafeoFileManager::open_read_only(&path, None).unwrap();
    let (version, indexes) = manager
        .read_image(|image| {
            let source = image
                .section_source(SectionType::VectorStore)
                .expect("a VectorStore section");
            Ok((
                source.section_version(),
                read_meta(source.as_ref())?.indexes.len(),
            ))
        })
        .unwrap();
    manager.close().unwrap();
    assert_eq!((version, indexes), (4, 5));
}

/// The rows [`wal_steps`] changes, in memory, in the order a first use enters them: all of them
/// leave the indexes, then they come back by id with their last vectors.
fn wal_steps_by_id(db: &GrafeoDB) {
    for n in [10, 11] {
        let removes: Vec<String> = QUANTIZED
            .iter()
            .map(|(property, _)| format!("d.{property}"))
            .collect();
        db.execute(&format!(
            "MATCH (d:Doc {{n: {n}}}) REMOVE {}",
            removes.join(", ")
        ))
        .unwrap();
    }
    db.execute("MATCH (d:Doc {n: 12}) DETACH DELETE d").unwrap();
    // The deleted row leaves the indexes here, before the others come back.
    db.gc();
    for n in [10, 11] {
        db.execute(&set_doc(n, 2)).unwrap();
    }
    for n in DOCS..DOCS + 4 {
        db.execute(&insert_doc(n, 0)).unwrap();
    }
    db.graph("trips")
        .unwrap()
        .execute(&format!(
            "INSERT (:Stop {{n: {STOPS}, position: {}}})",
            vector_text(STOPS, 0, 4)
        ))
        .unwrap();
}

/// The first use in the fixture restores every index from the section and enters the WAL's
/// writes on top: each equals the twin's, the same rows changed now in memory and collected (the
/// replayed delete leaves no version to collect), and differs from the twin built from the same
/// rows (collected, the indexes created last), so equal lists mean a restore.
#[test]
fn the_fixture_restores_every_vector_index_and_its_wal_writes() {
    let (_dir, path) = fixture();
    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    let opened = all_forms(&db);
    db.close().unwrap();

    let twin = GrafeoDB::new_in_memory();
    checkpointed_steps(&twin, true);
    wal_steps_by_id(&twin);
    twin.gc();
    assert_eq!(opened, all_forms(&twin));

    let built = GrafeoDB::new_in_memory();
    checkpointed_steps(&built, false);
    wal_steps(&built);
    built.gc();
    create_indexes(&built);
    let built = all_forms(&built);
    for (position, (opened, built)) in opened.iter().zip(&built).enumerate() {
        assert_eq!(
            opened.keys().collect::<Vec<_>>(),
            built.keys().collect::<Vec<_>>(),
            "index {position}: the same members"
        );
    }
    assert_ne!(
        opened[0], built[0],
        "the unquantized index has other lists when built from the rows"
    );
}

/// The forms the `VectorStore` section of the file at `path` holds for its index `position`,
/// read with every check of the format, the index of `dimensions`.
fn saved_forms(path: &Path, position: usize, dimensions: usize) -> BTreeMap<u64, SavedNode> {
    let manager = GrafeoFileManager::open(path, None).unwrap();
    let index = VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
        dimensions,
        DistanceMetric::Euclidean,
    )));
    manager
        .read_image(|image| {
            let source = image
                .section_source(SectionType::VectorStore)
                .expect("a VectorStore section");
            let meta = read_meta(source.as_ref())?;
            read_vector_index(source.as_ref(), &meta.indexes[position], &index, None)
        })
        .unwrap();
    manager.close().unwrap();
    let hnsw = index.hnsw();
    hnsw.member_ids()
        .into_iter()
        .map(|id| (id.as_u64(), hnsw.saved_form(id).expect("a member")))
        .collect()
}

/// A file 0.6.0 wrote holds a vector index and no saved one: its first use builds it from the
/// rows, the next read-write close saves it, though nothing else changed, and the reopen has
/// the same index, which the section holds.
#[test]
fn a_released_file_saves_its_vector_index_at_the_next_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("closed.grafeo");
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join(RELEASED), &path).unwrap();

    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    let built = forms_in(&db.store().unwrap(), "Document", "embedding");
    assert!(
        !built.is_empty(),
        "the released file's documents are indexed"
    );
    db.close().unwrap();

    assert_eq!(
        saved_forms(&path, 0, 3),
        built,
        "the checkpoint saved the index"
    );
    let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    assert_eq!(
        forms_in(&db.store().unwrap(), "Document", "embedding"),
        built
    );
    db.close().unwrap();
}

/// Whether the one saved index of the file at `path` has a fitted quantizer, and whether the file
/// holds the numbers of the doc 0.6.4 fitted it to and deleted, two of them side by side.
fn fitted_and_outlier(path: &Path) -> (bool, bool) {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let fitted = manager
        .read_image(|image| {
            let source = image
                .section_source(SectionType::VectorStore)
                .expect("a VectorStore section");
            let meta = read_meta(source.as_ref())?;
            let [index] = &meta.indexes[..] else {
                panic!("{meta:?}");
            };
            let column = index.quantizer_column.expect("a quantized index");
            let mut chunks = source.chunks().iter();
            assert!(chunks.any(|chunk| chunk.kind == ChunkKind::Column));
            let quantizer = read_stream(source.as_ref(), index.graph_id, column)?;
            Ok(quantizer[1] == 1)
        })
        .unwrap();
    manager.close().unwrap();
    let bytes = std::fs::read(path).unwrap();
    let outlier = [-50.123_f32, -50.5].map(f32::to_le_bytes).concat();
    (fitted, bytes.windows(8).any(|window| window == outlier))
}

/// The nearest five docs 0.6.4 found in the scalar fixture, its WAL replayed.
const SCALAR_ANSWERS: [([f32; 4], [u64; 5]); 6] = [
    ([0.0, 0.0, 0.0, 0.0], [186, 538, 619, 105, 861]),
    ([50.0, 50.0, 50.0, 50.0], [835, 565, 564, 78, 1078]),
    ([99.0, 1.0, 99.0, 1.0], [467, 765, 35, 1035, 657]),
    ([12.5, 80.0, 33.0, 61.0], [984, 334, 768, 822, 793]),
    ([70.0, 20.0, 20.0, 90.0], [207, 17, 1017, 233, 721]),
    ([5.0, 95.0, 40.0, 10.0], [15, 1015, 285, 907, 717]),
];

/// Asserts that `db` finds what 0.6.4 found, with a beam as narrow as the result too.
fn assert_scalar_answers(db: &GrafeoDB, case: &str) {
    for (query, want) in SCALAR_ANSWERS {
        for ef in [None, Some(5)] {
            let found = db.vector_search("Doc", "emb", &query, 5, ef, None).unwrap();
            let found: Vec<u64> = found.iter().map(|(id, _)| id.as_u64()).collect();
            assert_eq!(found, want, "{case}: {query:?}, beam {ef:?}");
        }
    }
}

/// A scalar index 0.6.4 fitted answers as it did there, the writes of the WAL among them. The
/// close after its first use writes it without codes and quantizer, and it answers the same.
#[test]
fn a_scalar_index_of_0_6_4_answers_the_same_and_is_saved_without_its_codes() {
    let (_dir, path) = copy_of(SCALAR_DIR);
    assert!(path.with_extension("grafeo.wal").is_dir());
    assert_eq!(fitted_and_outlier(&path), (true, true), "the fixture");
    let db = GrafeoDB::open(&path).unwrap();
    assert_scalar_answers(&db, "after the replay");
    db.close().unwrap();
    assert!(!fitted_and_outlier(&path).0);
    let db = GrafeoDB::open(&path).unwrap();
    assert_scalar_answers(&db, "saved anew");
    db.close().unwrap();
}

/// A copy and a backup of a database whose scalar index of 0.6.4 nothing used yet answer as it
/// does.
#[test]
fn copies_of_an_unused_scalar_index_of_0_6_4_answer_the_same() {
    let (dir, path) = copy_of(SCALAR_DIR);
    let db = GrafeoDB::open(&path).unwrap();
    let copy = dir.path().join("copy.grafeo");
    db.save(&copy).unwrap();
    let backups = dir.path().join("backups");
    let segment = db.backup_full(&backups).unwrap();
    db.close().unwrap();
    let restored = dir.path().join("restored.grafeo");
    GrafeoDB::restore_to_epoch(&backups, segment.end_epoch, &restored).unwrap();
    for path in [copy, restored] {
        let db = GrafeoDB::open(&path).unwrap();
        assert_scalar_answers(&db, &path.display().to_string());
        db.close().unwrap();
    }
}

/// What 0.6.4 learned from a vector deleted since is gone after the first `compact()`, though
/// nothing changed or searched the index. A close alone keeps it.
#[test]
fn compact_clears_what_a_scalar_index_of_0_6_4_learned() {
    let (_dir, path) = copy_of(SCALAR_DIR);
    // The checkpoint alone: the writes of the WAL would have the index loaded.
    std::fs::remove_dir_all(path.with_extension("grafeo.wal")).unwrap();
    let mut db = GrafeoDB::open(&path).unwrap();
    db.execute("INSERT (:Company {name: 'Pied Piper'})")
        .unwrap();
    db.close().unwrap();
    assert_eq!(fitted_and_outlier(&path), (true, true), "after a close");
    db = GrafeoDB::open(&path).unwrap();
    db.compact().unwrap();
    db.close().unwrap();
    assert_eq!(fitted_and_outlier(&path), (false, false), "after compact()");
}
