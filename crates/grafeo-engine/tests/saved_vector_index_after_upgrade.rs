//! A vector index its file did not give (#711) is built at its first use after the open (#713),
//! which counts as a change, so the next read-write close saves the index and the open after it
//! loads it. The file may come from 0.6.3 or earlier, or hold a saved index that is damaged, of
//! another epoch or of another definition. A close after no use of such an index, or after an
//! open whose indexes all loaded, writes nothing; a read-only open never writes, and neither
//! does an open that fails. Once a read meets damage in the rows, the close leaves the built
//! index unsaved; a write the user makes is saved as always.
//!
//! "Loaded" is observed through that rule: after the close that saved the index, a read-write
//! open, a search and a close leave the file byte for byte as it was, which a search that built
//! the index would not.
//!
//! `tests/fixtures/released/0.6.3/vectors.grafeo` was written by the 0.6.3 wheel from PyPI:
//!
//! ```python
//! db = grafeo.GrafeoDB(path)
//! for n in range(50):
//!     db.execute(f"INSERT (:Doc {{n: {n}, emb: vector([{n % 7}.0, {n % 11}.0, {n % 5}.0])}})")
//! db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 3 METRIC 'euclidean'")
//! db.close()
//! ```
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main saved_vector_index_after_upgrade::
//! ```

#![cfg(all(
    feature = "grafeo-file",
    feature = "wal",
    feature = "gql",
    feature = "vector-index"
))]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use grafeo_common::storage::SectionType;
use grafeo_common::storage::catalog_record::IndexKindRecord;
use grafeo_common::types::NodeId;
use grafeo_core::graph::rowgroup::saved::{
    SavedDefinition, SavedMeta, encode_meta, read_meta, read_vector_index,
};
use grafeo_core::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, SavedNode, VectorIndexKind,
};
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;
use grafeo_storage::file::v3::ImageReader;

#[cfg(feature = "testing-residency")]
use crate::common::chunks::{self, column_chunk};
use crate::common::rewrite::rewrite_section;

/// The file 0.6.3 wrote: 50 docs, and a vector index on `:Doc(emb)` of 3 dimensions.
const RELEASED: &str = "tests/fixtures/released/0.6.3/vectors.grafeo";

/// The docs of the files this test writes.
const DOCS: u64 = 50;

/// Doc `n`'s vector: the released file's, or the one set again (`round` 1).
fn vector(n: u64, round: u64) -> [u64; 3] {
    [(n + round) % 7, (n + 3 * round) % 11, n % 5]
}

fn vector_text(values: [u64; 3]) -> String {
    format!(
        "vector([{}.0, {}.0, {}.0])",
        values[0], values[1], values[2]
    )
}

fn open(path: &Path) -> GrafeoDB {
    GrafeoDB::with_config(Config::persistent(path)).unwrap()
}

/// A copy of the released file in a new folder.
fn released() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vectors.grafeo");
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join(RELEASED), &path).unwrap();
    (dir, path)
}

/// The five nearest docs of `:Doc(property)` to a few points, by the index.
fn searches(db: &GrafeoDB, property: &str) -> Vec<Vec<u64>> {
    [
        [3.0, 4.0, 2.0],
        [0.0, 0.0, 0.0],
        [6.0, 10.0, 4.0],
        [1.0, 7.0, 3.0],
    ]
    .iter()
    .map(|point| {
        db.vector_search("Doc", property, point, 5, None, None)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id.as_u64())
            .collect()
    })
    .collect()
}

/// A read-write open of `path`, the searches and a close: what the searches found.
fn read_write_round(path: &Path) -> Vec<Vec<u64>> {
    let db = open(path);
    let found = searches(&db, "emb");
    db.close().unwrap();
    found
}

/// The version of the `VectorStore` section of `manager`'s active image and the indexes its
/// metadata names, if it holds one this build reads.
fn section_of(manager: &GrafeoFileManager) -> Option<(u8, usize)> {
    manager
        .read_image(|image| {
            Ok(match image.section_source(SectionType::VectorStore) {
                Some(source) if source.section_version() == 4 => {
                    Some((4, read_meta(source.as_ref())?.indexes.len()))
                }
                Some(source) => Some((source.section_version(), 0)),
                None => None,
            })
        })
        .unwrap()
}

/// [`section_of`] the closed file at `path`.
fn saved_section(path: &Path) -> Option<(u8, usize)> {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let section = section_of(&manager);
    manager.close().unwrap();
    section
}

/// [`section_of`] the file of the open `db`.
#[cfg(feature = "testing-statement-injection")]
fn saved_in(db: &GrafeoDB) -> Option<(u8, usize)> {
    #[expect(deprecated, reason = "the image is the manager's alone")]
    let manager = db.file_manager().expect("a database with a file");
    section_of(&manager)
}

/// Asserts the file at `path` loads its vector indexes: a read-write open finds `found` and
/// its close leaves the file as it was.
fn assert_loads(path: &Path, found: &[Vec<u64>], case: &str) {
    let before = std::fs::read(path).unwrap();
    assert_eq!(read_write_round(path), found, "{case}: the searches");
    assert!(
        std::fs::read(path).unwrap() == before,
        "{case}: the close wrote, so the search built an index the file should have given"
    );
}

/// Every member of `:Doc(emb)` with its saved form.
fn forms(db: &GrafeoDB) -> BTreeMap<u64, SavedNode> {
    let index = db
        .store()
        .unwrap()
        .get_vector_index("Doc", "emb")
        .expect("the index on :Doc(emb)");
    let hnsw = index.hnsw();
    hnsw.member_ids()
        .into_iter()
        .map(|id| (id.as_u64(), hnsw.saved_form(id).expect("a member")))
        .collect()
}

/// The docs with their final vectors (docs 0 to 9 set again).
fn insert_docs(db: &GrafeoDB) {
    for n in 0..DOCS {
        db.execute(&format!(
            "INSERT (:Doc {{n: {n}, emb: {}, alt: {}}})",
            vector_text(vector(n, u64::from(n < 10))),
            vector_text(vector(n, 2))
        ))
        .unwrap();
    }
}

/// A closed file at `path` with the index on `:Doc(emb)` created before the docs and the
/// vectors of docs 0 to 9 set after them, so its lists are not the ones a build from the rows
/// makes; with `alt`, a second index on `:Doc(alt)`.
fn write_docs(path: &Path, alt: bool) {
    let db = open(path);
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 3 METRIC 'euclidean'")
        .unwrap();
    if alt {
        db.execute("CREATE VECTOR INDEX doc_alt ON :Doc(alt) DIMENSION 3 METRIC 'euclidean'")
            .unwrap();
    }
    for n in 0..DOCS {
        db.execute(&format!(
            "INSERT (:Doc {{n: {n}, emb: {}, alt: {}}})",
            vector_text(vector(n, 0)),
            vector_text(vector(n, 2))
        ))
        .unwrap();
    }
    for n in 0..10 {
        db.execute(&format!(
            "MATCH (d:Doc {{n: {n}}}) SET d.emb = {}",
            vector_text(vector(n, 1))
        ))
        .unwrap();
    }
    db.close().unwrap();
}

/// The forms of `:Doc(emb)` built from the rows [`write_docs`] leaves, as the first use builds
/// an index the open could not restore.
fn built_from_the_rows() -> BTreeMap<u64, SavedNode> {
    let built = GrafeoDB::new_in_memory();
    insert_docs(&built);
    built
        .execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 3 METRIC 'euclidean'")
        .unwrap();
    forms(&built)
}

/// The position in the `VectorStore` metadata of the file at `path` of the index on
/// `:Doc(property)`.
fn position_of(path: &Path, property: &str) -> usize {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let meta = manager
        .read_image(|image| {
            read_meta(
                image
                    .section_source(SectionType::VectorStore)
                    .expect("a VectorStore section")
                    .as_ref(),
            )
        })
        .unwrap();
    manager.close().unwrap();
    meta.indexes
        .iter()
        .position(|index| {
            matches!(
                &index.definition,
                SavedDefinition::Index(IndexKindRecord::Vector { property: p, .. }) if p == property
            )
        })
        .expect("the index in the metadata")
}

/// The forms the saved index at `position` of the file at `path` holds, and its links per
/// node, read with every check of the format.
fn saved_forms(path: &Path, position: usize) -> BTreeMap<u64, SavedNode> {
    read_saved(path, position).0
}

/// [`saved_forms`], of an index of 3 dimensions by euclidean distance, and the nodes the index
/// lists as no longer what their rows say.
pub(crate) fn read_saved(path: &Path, position: usize) -> (BTreeMap<u64, SavedNode>, Vec<NodeId>) {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let index = VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
        3,
        DistanceMetric::Euclidean,
    )));
    let listed = manager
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
    let forms = hnsw
        .member_ids()
        .into_iter()
        .map(|id| (id.as_u64(), hnsw.saved_form(id).expect("a member")))
        .collect();
    (forms, listed)
}

/// The `m` the saved definition at `position` of the file at `path` names.
fn saved_m(path: &Path, position: usize) -> u32 {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let meta = manager
        .read_image(|image| {
            read_meta(
                image
                    .section_source(SectionType::VectorStore)
                    .expect("a VectorStore section")
                    .as_ref(),
            )
        })
        .unwrap();
    manager.close().unwrap();
    let SavedDefinition::Index(IndexKindRecord::Vector { m, .. }) =
        &meta.indexes[position].definition
    else {
        panic!("a vector index record")
    };
    *m
}

/// Flips the middle byte of the first `VectorStore` chunk of the file at `path`, on disk,
/// where its checksum sees it.
fn damage_a_piece_on_disk(path: &Path) {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let root = manager.active_header().root;
    drop(manager);
    let file = std::fs::File::open(path).unwrap();
    let reader = ImageReader::open(&file, root, None).unwrap();
    let entry = reader
        .entries()
        .iter()
        .find(|entry| entry.section_type == SectionType::VectorStore)
        .copied()
        .expect("a VectorStore chunk");
    drop(reader);
    drop(file);
    let mut bytes = std::fs::read(path).unwrap();
    let at = usize::try_from(entry.offset + entry.length / 2).unwrap();
    bytes[at] ^= 0x5A;
    std::fs::write(path, bytes).unwrap();
}

/// Checkpoints the file at `path` again, its `VectorStore` metadata changed by `change`.
fn rewrite_vector_meta(path: &Path, change: impl FnOnce(&mut SavedMeta)) {
    let manager = GrafeoFileManager::open(path, None).unwrap();
    let mut meta = manager
        .read_image(|image| {
            read_meta(
                image
                    .section_source(SectionType::VectorStore)
                    .expect("a VectorStore section")
                    .as_ref(),
            )
        })
        .unwrap();
    manager.close().unwrap();
    change(&mut meta);
    let bytes = encode_meta(&meta).unwrap();
    rewrite_section(path, SectionType::VectorStore, |section| {
        section
            .chunks
            .last_mut()
            .expect("the metadata chunk, last")
            .1 = bytes;
    });
}

/// A read-write open and close of a file 0.6.3 wrote, with no use of its vector index, builds
/// nothing and writes nothing, also when its nodes are read.
#[test]
fn an_open_without_a_search_builds_and_writes_nothing() {
    let (_dir, path) = released();
    let before = std::fs::read(&path).unwrap();
    let db = open(&path);
    assert_eq!(
        db.execute("MATCH (d:Doc) RETURN count(d)").unwrap().rows()[0][0],
        grafeo_common::types::Value::Int64(50)
    );
    db.close().unwrap();
    assert!(std::fs::read(&path).unwrap() == before, "the close wrote");
}

/// A first use that builds the index while a checkpoint writes an image taken before it: the
/// checkpoint's file lacks the index, and the close after it saves it, as the only change left.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn an_index_built_while_a_checkpoint_runs_is_saved_by_the_close() {
    let (_dir, path) = released();
    let db = open(&path);
    db.execute("INSERT (:City {name: 'Prague'})").unwrap();
    let store = db.store().unwrap();
    let built = std::rc::Rc::new(std::cell::Cell::new(0));
    let members = std::rc::Rc::clone(&built);
    grafeo_common::testing::commit_hook::during_next_checkpoint(move || {
        let index = store.get_vector_index("Doc", "emb").expect("the index");
        members.set(index.len());
    });
    db.wal_checkpoint().unwrap();
    assert_eq!(built.get(), 50, "built inside the checkpoint");
    assert!(
        !matches!(saved_in(&db), Some((4, 1..))),
        "the image was taken before the build: {:?}",
        saved_in(&db)
    );
    let found = searches(&db, "emb");
    db.close().unwrap();
    assert_eq!(saved_section(&path), Some((4, 1)), "the close saved it");
    assert_loads(&path, &found, "after the close");
}

/// The first use in a file 0.6.3 wrote, which holds no saved index this build reads, builds the
/// index, and the close saves it with nothing else written; the open after that loads it.
#[test]
fn a_released_file_saves_its_vector_index_at_the_first_read_write_close() {
    let (_dir, path) = released();
    assert!(
        !matches!(saved_section(&path), Some((4, _))),
        "0.6.3 wrote no section of version 4"
    );
    let found = read_write_round(&path);
    assert!(found.iter().all(|hits| hits.len() == 5), "{found:?}");
    assert_eq!(
        saved_section(&path),
        Some((4, 1)),
        "the close saved the index"
    );
    assert_loads(&path, &found, "after the first close");
}

/// A search in a read-only open of a file 0.6.3 wrote builds its index, and nothing is written.
#[test]
fn a_read_only_open_of_a_released_file_writes_nothing() {
    let (dir, path) = released();
    let before = std::fs::read(&path).unwrap();
    let db = GrafeoDB::open_read_only(&path).unwrap();
    let found = searches(&db, "emb");
    db.close().unwrap();
    drop(db);
    assert!(found.iter().all(|hits| hits.len() == 5), "{found:?}");
    assert!(std::fs::read(&path).unwrap() == before, "the file changed");
    let names: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, ["vectors.grafeo"], "nothing beside the file");
}

/// A saved index the open could not use, damaged on disk or of another epoch, is built from
/// the rows (the damaged one's lists are a build's), and the close saves it again: the open
/// after that loads it.
#[test]
fn a_saved_index_the_open_could_not_use_is_saved_again_at_the_close() {
    let damages: [(&str, fn(&Path)); 2] = [
        ("a piece damaged on disk", damage_a_piece_on_disk),
        ("another epoch", |path| {
            rewrite_vector_meta(path, |meta| meta.epoch += 1);
        }),
    ];
    let built = built_from_the_rows();
    for (case, damage) in damages {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("docs.grafeo");
        write_docs(&path, false);
        let db = open(&path);
        let saved = forms(&db);
        let found = searches(&db, "emb");
        db.close().unwrap();
        assert_ne!(saved, built, "{case}: the saved lists are not a build's");
        damage(&path);
        let damaged = std::fs::read(&path).unwrap();

        let db = open(&path);
        assert_eq!(forms(&db), built, "{case}: built from the rows");
        assert_eq!(searches(&db, "emb"), found, "{case}: the searches");
        db.close().unwrap();
        assert!(
            std::fs::read(&path).unwrap() != damaged,
            "{case}: the close saved nothing"
        );
        assert_eq!(saved_section(&path), Some((4, 1)), "{case}: saved again");
        assert_eq!(saved_forms(&path, 0), built, "{case}: the build is saved");
        assert_loads(&path, &found, case);
    }
}

/// An open whose indexes all loaded writes nothing at its close.
#[test]
fn an_open_whose_vector_indexes_loaded_writes_nothing_at_its_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    write_docs(&path, true);
    let db = open(&path);
    let found = searches(&db, "emb");
    db.close().unwrap();
    assert_loads(&path, &found, "a file whose indexes loaded");
}

/// Of two indexes, one loaded and one built (its saved definition another), the close saves
/// the built one and keeps the loaded one as it was; the open after that loads both.
#[test]
fn a_close_saves_the_built_index_and_keeps_the_loaded_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    write_docs(&path, true);
    let alt = position_of(&path, "alt");
    let m = saved_m(&path, alt);
    rewrite_vector_meta(&path, |meta| {
        let SavedDefinition::Index(IndexKindRecord::Vector { m, .. }) =
            &mut meta.indexes[alt].definition
        else {
            panic!("a vector index record")
        };
        *m += 1;
    });
    let emb_before = saved_forms(&path, position_of(&path, "emb"));

    let db = open(&path);
    let found = (searches(&db, "emb"), searches(&db, "alt"));
    db.close().unwrap();
    assert_eq!(saved_section(&path), Some((4, 2)), "both saved");
    assert_eq!(
        saved_forms(&path, position_of(&path, "emb")),
        emb_before,
        "the loaded index is saved as it was"
    );
    assert_eq!(
        saved_m(&path, position_of(&path, "alt")),
        m,
        "the built index is saved with the catalog's definition"
    );

    let before = std::fs::read(&path).unwrap();
    let db = open(&path);
    assert_eq!((searches(&db, "emb"), searches(&db, "alt")), found);
    db.close().unwrap();
    assert!(
        std::fs::read(&path).unwrap() == before,
        "the close wrote: an index was built again"
    );
}

/// The entry of the file at `path` that lies last in it, the chunk an open reads late.
fn last_entry(path: &Path) -> grafeo_storage::file::v3::directory::DirectoryEntry {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let root = manager.active_header().root;
    drop(manager);
    let file = std::fs::File::open(path).unwrap();
    let reader = ImageReader::open(&file, root, None).unwrap();
    reader
        .entries()
        .iter()
        .max_by_key(|entry| entry.offset)
        .copied()
        .expect("a chunk")
}

/// A released file whose last chunk is damaged on disk is refused, read-only and read-write,
/// and neither open writes it.
#[test]
fn a_released_file_with_a_damaged_later_chunk_is_refused_and_left_as_it_was() {
    let (_dir, path) = released();
    let entry = last_entry(&path);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = usize::try_from(entry.offset + entry.length / 2).unwrap();
    bytes[at] ^= 0x5A;
    std::fs::write(&path, &bytes).unwrap();

    let error = GrafeoDB::open_read_only(&path).map(drop).unwrap_err();
    assert!(
        matches!(error, grafeo_common::utils::error::Error::Corruption(_)),
        "{error}"
    );
    assert!(
        std::fs::read(&path).unwrap() == bytes,
        "the read-only open wrote"
    );
    let error = GrafeoDB::with_config(Config::persistent(&path))
        .map(drop)
        .unwrap_err();
    assert!(
        matches!(error, grafeo_common::utils::error::Error::Corruption(_)),
        "{error}"
    );
    assert!(
        std::fs::read(&path).unwrap() == bytes,
        "the read-write open wrote"
    );
}

/// The two ways a read after the open meets damage in the rows. Both are refused as an
/// `Error::Corruption` naming the file, which keeps the close from saving the index a search
/// built.
#[cfg(feature = "testing-residency")]
#[derive(Clone, Copy, Debug)]
enum Damage {
    /// A column's chunk damaged on disk, which its checksum sees.
    OnDisk,
    /// A column's chunk cut to half and written again behind a recomputed checksum: it fetches, and
    /// the format's reader refuses its bytes.
    Undecodable,
}

#[cfg(feature = "testing-residency")]
const DAMAGES: [Damage; 2] = [Damage::OnDisk, Damage::Undecodable];

/// A file whose saved index is of another epoch, so the open reads only its metadata chunk and
/// the first use builds the index from the rows, holding `damage` in the values of `alt`, which
/// neither reads.
#[cfg(feature = "testing-residency")]
fn file_with(damage: Damage) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    write_docs(&path, false);
    rewrite_vector_meta(&path, |meta| meta.epoch += 1);
    let db = GrafeoDB::open_read_only(&path).unwrap();
    let (alt, place) = column_chunk(&db, NodeId::new(0), "alt");
    db.close().unwrap();
    match damage {
        Damage::OnDisk => chunks::damage(&path, place),
        Damage::Undecodable => rewrite_section(&path, SectionType::LpgStore, |section| {
            let mut chunks = section.chunks.iter_mut();
            let (_, values) = chunks.find(|(meta, _)| *meta == alt).expect("its chunk");
            values.truncate(values.len() / 2);
        }),
    }
    (dir, path)
}

/// Runs a query that meets `damage`: a corruption that names the file.
#[cfg(feature = "testing-residency")]
fn meet(db: &GrafeoDB, path: &Path, damage: Damage) {
    let error = db.execute("MATCH (d:Doc) RETURN d.alt").unwrap_err();
    let grafeo_common::utils::error::Error::Corruption(corruption) = &error else {
        panic!("{damage:?}: a corruption, not {error:?}")
    };
    assert_eq!(
        corruption.file.as_deref(),
        Some(path),
        "{damage:?}: it names the file"
    );
}

/// Damage met at a read after a search built the index, either way, keeps the close from saving
/// it, so the file stays byte for byte as it was.
#[cfg(feature = "testing-residency")]
#[test]
fn damage_met_at_a_read_keeps_the_close_from_saving_the_built_index() {
    let saved: Vec<Damage> = DAMAGES
        .into_iter()
        .filter(|&damage| {
            let (_dir, path) = file_with(damage);
            let before = std::fs::read(&path).unwrap();
            let db = open(&path);
            assert!(searches(&db, "emb").iter().all(|hits| hits.len() == 5));
            meet(&db, &path, damage);
            db.close().unwrap();
            drop(db);
            std::fs::read(&path).unwrap() != before
        })
        .collect();
    assert!(
        saved.is_empty(),
        "the close saved the index after the read met damage: {saved:?}"
    );
}

/// After a read meets damage, either way, a write the user makes still reaches the file at
/// the close, as any write does that leaves the damaged values alone.
#[cfg(feature = "testing-residency")]
#[test]
fn after_damage_a_write_still_reaches_the_file() {
    for damage in DAMAGES {
        let (_dir, path) = file_with(damage);
        let db = open(&path);
        meet(&db, &path, damage);
        db.execute("MATCH (d:Doc {n: 1}) SET d.n = 1000").unwrap();
        db.close().unwrap();
        drop(db);
        let reopened = GrafeoDB::open_read_only(&path).unwrap();
        assert_eq!(
            reopened
                .execute("MATCH (d:Doc {n: 1000}) RETURN count(d)")
                .unwrap()
                .rows()[0][0],
            grafeo_common::types::Value::Int64(1),
            "{damage:?}"
        );
    }
}

/// A new row beside damaged ones makes the close write their whole row group again, which it cannot
/// read: the close fails with the damage and keeps the image it found, never one without the
/// damaged values. The row stays in the WAL, and every open after it has it.
#[cfg(feature = "testing-residency")]
#[test]
fn a_new_row_beside_damaged_ones_stays_in_the_wal() {
    for damage in DAMAGES {
        let (_dir, path) = file_with(damage);
        let db = open(&path);
        let opened = iteration(&db);
        db.execute("INSERT (:Doc {n: 1000, emb: vector([1.0, 2.0, 3.0])})")
            .unwrap();
        let error = db
            .close()
            .expect_err("the damaged values cannot be written");
        assert_eq!(
            error.error_code(),
            grafeo_common::utils::error::ErrorCode::StorageCorrupted,
            "{damage:?}: {error}"
        );
        drop(db);
        for _ in 0..2 {
            let db = GrafeoDB::open_read_only(&path).unwrap();
            assert_eq!(iteration(&db), opened, "{damage:?}: the image");
            let found = db
                .execute("MATCH (d:Doc {n: 1000}) RETURN count(d)")
                .unwrap();
            assert_eq!(format!("{:?}", found.rows()), "[[Int64(1)]]", "{damage:?}");
            meet(&db, &path, damage);
            db.close().unwrap();
        }
    }
}

/// An open that fails, at any point failure injection reaches, leaves the file as it was.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn an_open_that_fails_anywhere_leaves_the_file_as_it_was() {
    use grafeo_common::testing::crash::{fired_failure, with_failure_at};

    let mut failed = Vec::new();
    for count in 1..=200 {
        let (_dir, path) = released();
        let before = std::fs::read(&path).unwrap();
        let opened = with_failure_at(count, || GrafeoDB::with_config(Config::persistent(&path)));
        let Some(point) = fired_failure() else {
            drop(opened);
            assert!(count > 1, "the open reaches an injected failure");
            println!("failing opens: {failed:?}");
            return;
        };
        match opened {
            // An open that completes may save its index: the next count copies a fresh file.
            Ok(db) => drop(db),
            Err(error) => {
                assert!(
                    std::fs::read(&path).unwrap() == before,
                    "the open that failed at {point} ({error}) wrote the file"
                );
                failed.push(point);
            }
        }
    }
    panic!("the open still reaches a failure point after 200");
}

/// A copy of `from`, a file or a directory with its files, at `to`.
fn copy_database(from: &Path, to: &Path) {
    if from.is_file() {
        std::fs::copy(from, to).unwrap();
        return;
    }
    std::fs::create_dir(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        copy_database(&entry.path(), &to.join(entry.file_name()));
    }
}

/// A database 0.5.44 wrote, a single file or a WAL directory, is migrated by its first
/// read-write open, and the first search builds its vector index from the rows; the close saves
/// the index, and the open after that loads it. The file keeps the index's Euclidean distance; a WAL record of
/// 0.5.x holds none, so the directory's index has the default, cosine.
#[test]
fn a_migrated_0_5_database_saves_its_vector_index_at_the_close() {
    for (name, euclidean) in [("vectors.grafeo", true), ("vectors-directory", false)] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        copy_database(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/released/0.5.44")
                .join(name),
            &path,
        );
        let db = open(&path);
        // By `n` and distance (the two databases number their nodes differently), against
        // the exact distances of the 50 docs (`n % 7`, `n % 11`, `n % 5`), ties in any order.
        let query = [1.0_f32, 2.0, 3.0];
        let distance = |n: i64| {
            #[expect(clippy::cast_precision_loss, reason = "n is below 50")]
            let doc = [(n % 7) as f32, (n % 11) as f32, (n % 5) as f32];
            let dot: f32 = doc.iter().zip(query).map(|(a, b)| a * b).sum();
            let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if euclidean {
                doc.iter()
                    .zip(query)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt()
            } else if norm(&doc) == 0.0 {
                1.0
            } else {
                1.0 - dot / (norm(&doc) * norm(&query))
            }
        };
        let mut exact: Vec<f32> = (0..50).map(distance).collect();
        exact.sort_by(f32::total_cmp);
        let nearest: Vec<(i64, f32)> = db
            .vector_search("Doc", "emb", &query, 3, None, None)
            .unwrap()
            .into_iter()
            .map(|(id, found)| {
                let node = db.get_node(id).unwrap().expect("a member");
                let Some(grafeo_common::types::Value::Int64(n)) = node.get_property("n") else {
                    panic!("{name}: a doc without n")
                };
                (*n, found)
            })
            .collect();
        assert_eq!(nearest.len(), 3, "{name}");
        for (rank, &(n, found)) in nearest.iter().enumerate() {
            assert!(
                (found - exact[rank]).abs() < 1e-5 && (distance(n) - found).abs() < 1e-5,
                "{name}: {nearest:?}, exact {:?}",
                &exact[..3]
            );
        }
        let found = searches(&db, "emb");
        db.close().unwrap();
        drop(db);
        assert_eq!(
            saved_section(&path),
            Some((4, 1)),
            "{name}: the close saved the index"
        );
        assert_loads(&path, &found, name);
    }
}

const INTERVAL_PATH: &str = "GRAFEO_SAVED_VECTOR_INDEX_INTERVAL_PATH";
const INTERVAL_WAL: &str = "GRAFEO_SAVED_VECTOR_INDEX_INTERVAL_WAL";

/// The interval child's exit code when no checkpoint came.
const NO_INTERVAL_CHECKPOINT: i32 = 4;

const INTERVAL: std::time::Duration = std::time::Duration::from_millis(50);

/// The two ways a database runs, for the interval cases.
const WITH_A_WAL: [bool; 2] = [false, true];

/// A read-write open of `path` with a short interval, with or without a WAL.
fn open_with_interval(path: &Path, wal: bool) -> GrafeoDB {
    let config = Config::persistent(path).with_checkpoint_interval(INTERVAL);
    GrafeoDB::with_config(if wal { config } else { config.without_wal() }).unwrap()
}

/// The checkpoints the file holds: its active header's iteration.
fn iteration(db: &GrafeoDB) -> u64 {
    #[expect(deprecated, reason = "the header is the manager's alone")]
    let manager = db.file_manager().expect("a database with a file");
    manager.active_header().iteration
}

/// Waits up to twenty seconds, polling (a loaded machine runs the checkpointer late).
fn wait_until(what: &str, condition: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !condition() {
        assert!(std::time::Instant::now() < deadline, "never: {what}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Opens the file at the path it is given with a short interval, with or without a WAL as it
/// is told, searches, makes no change, waits for a checkpoint and ends with no close, as a
/// crash does.
#[test]
fn interval_child() {
    let (Some(path), Some(wal)) = (
        std::env::var_os(INTERVAL_PATH),
        std::env::var_os(INTERVAL_WAL),
    ) else {
        return;
    };
    let db = open_with_interval(Path::new(&path), wal == "wal");
    let opened = iteration(&db);
    searches(&db, "emb");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while iteration(&db) == opened {
        if std::time::Instant::now() > deadline {
            std::process::exit(NO_INTERVAL_CHECKPOINT);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    std::process::exit(0);
}

/// With an interval, the index a search built from the rows is a change the next tick saves, as
/// it saves a commit's, with or without a WAL: after a crash with no write and no close, the
/// reopen loads it.
#[test]
fn an_interval_saves_the_index_a_search_built() {
    for wal in WITH_A_WAL {
        let (_dir, path) = released();
        let mut child = grafeo_common::child_test!("interval_child");
        child
            .env(INTERVAL_PATH, &path)
            .env(INTERVAL_WAL, if wal { "wal" } else { "none" });
        let status = grafeo_common::testing::child_process::run(&mut child).unwrap();
        match status.code() {
            Some(0) => {}
            Some(NO_INTERVAL_CHECKPOINT) => {
                panic!("WAL {wal}: no interval checkpoint within 20 s of the search")
            }
            _ => panic!("WAL {wal}: the child failed: {status}"),
        }
        assert_eq!(
            saved_section(&path),
            Some((4, 1)),
            "WAL {wal}: the tick saved the index"
        );
        let reader = GrafeoDB::open_read_only(&path).unwrap();
        let found = searches(&reader, "emb");
        drop(reader);
        assert_loads(&path, &found, &format!("WAL {wal}: after the crash"));
    }
}

/// An interval set after a search built the index saves it, with or without a WAL.
#[test]
fn an_interval_set_after_the_search_saves_the_index() {
    use grafeo_engine::admin::CheckpointTriggers;

    for wal in WITH_A_WAL {
        let (_dir, path) = released();
        let db = GrafeoDB::with_config(if wal {
            Config::persistent(&path)
        } else {
            Config::persistent(&path).without_wal()
        })
        .unwrap();
        let opened = iteration(&db);
        searches(&db, "emb");
        assert_eq!(iteration(&db), opened, "WAL {wal}: no interval yet");
        db.set_checkpoint_triggers(CheckpointTriggers::none().with_interval(INTERVAL))
            .unwrap();
        wait_until(&format!("WAL {wal}: a checkpoint"), || {
            iteration(&db) > opened
        });
        db.close().unwrap();
    }
}

/// After a read met damage, an interval whose only change to save is an index a search built
/// writes nothing, with or without a WAL, and the close saves nothing either.
#[cfg(all(feature = "testing-crash-injection", feature = "testing-residency"))]
#[test]
fn after_damage_an_interval_saves_nothing_a_search_built() {
    use grafeo_engine::admin::CheckpointTriggers;

    for wal in WITH_A_WAL {
        let (_dir, path) = file_with(Damage::OnDisk);
        let before = std::fs::read(&path).unwrap();
        let db = GrafeoDB::with_config(if wal {
            Config::persistent(&path)
        } else {
            Config::persistent(&path).without_wal()
        })
        .unwrap();
        searches(&db, "emb");
        meet(&db, &path, Damage::OnDisk);
        let opened = iteration(&db);
        db.set_checkpoint_triggers(CheckpointTriggers::none().with_interval(INTERVAL))
            .unwrap();
        if wal {
            // Nothing to save: the thread never starts.
            assert_eq!(db.checkpoint_thread_counts().starts, 0, "WAL {wal}");
        } else {
            wait_until("a tick", || db.checkpoint_thread_counts().wakes >= 1);
            assert_eq!(db.checkpoint_thread_counts().attempts, 0, "WAL {wal}");
        }
        assert_eq!(iteration(&db), opened, "WAL {wal}: no checkpoint");
        db.close().unwrap();
        drop(db);
        assert!(
            std::fs::read(&path).unwrap() == before,
            "WAL {wal}: the file changed"
        );
    }
}

/// After a read met damage, a write makes the next tick checkpoint, with or without a WAL.
#[cfg(feature = "testing-residency")]
#[test]
fn after_damage_a_write_makes_the_interval_checkpoint() {
    use grafeo_engine::admin::CheckpointTriggers;

    for wal in WITH_A_WAL {
        let (_dir, path) = file_with(Damage::OnDisk);
        let db = GrafeoDB::with_config(if wal {
            Config::persistent(&path)
        } else {
            Config::persistent(&path).without_wal()
        })
        .unwrap();
        meet(&db, &path, Damage::OnDisk);
        db.execute("MATCH (d:Doc {n: 1}) SET d.n = 1000").unwrap();
        let opened = iteration(&db);
        db.set_checkpoint_triggers(CheckpointTriggers::none().with_interval(INTERVAL))
            .unwrap();
        wait_until(&format!("WAL {wal}: a checkpoint"), || {
            iteration(&db) > opened
        });
        db.close().unwrap();
    }
}

#[cfg(feature = "testing-crash-injection")]
mod crash {
    use std::path::{Path, PathBuf};

    use grafeo_common::testing::child_process;
    use grafeo_common::testing::crash::{CrashResult, with_crash_at};

    use super::{assert_loads, open, read_write_round, released, saved_section, searches};

    const POINT_VAR: &str = "GRAFEO_VECTOR_AFTER_UPGRADE_POINT";
    const PATH_VAR: &str = "GRAFEO_VECTOR_AFTER_UPGRADE_PATH";

    /// The most crash points the sweep tries before it gives up on a close that completes.
    const LAST_POINT: u64 = 200;

    fn completed_file(path: &Path) -> PathBuf {
        path.with_extension("completed")
    }

    /// Child-process entry: a read-write open of the file, a search, and a close that crashes
    /// at the point the parent names. The database is built outside the crash, and the child
    /// exits without dropping it, so no `Drop` runs a clean close after the crash.
    #[test]
    fn crash_child() {
        let Ok(point) = std::env::var(POINT_VAR) else {
            return;
        };
        let point: u64 = point.parse().unwrap();
        let path = PathBuf::from(std::env::var_os(PATH_VAR).unwrap());
        let db = open(&path);
        searches(&db, "emb");
        let db_ref = std::panic::AssertUnwindSafe(&db);
        if let CrashResult::Completed(closed) = with_crash_at(point, move || db_ref.close()) {
            closed.unwrap();
            std::fs::write(completed_file(&path), "").unwrap();
        }
        std::process::exit(0);
    }

    /// A crash at any point of the close that saves a released file's index reopens one whole
    /// image, the old or the new, with the same search results; the next close saves the
    /// index, and the open after it loads it.
    #[test]
    fn a_crash_while_the_close_saves_a_released_files_index_reopens_whole() {
        let (_dir, expected_path) = released();
        let expected = read_write_round(&expected_path);
        for point in 1..=LAST_POINT {
            let (_dir, path) = released();
            let status = child_process::run(
                grafeo_common::child_test!("crash_child")
                    .env(POINT_VAR, point.to_string())
                    .env(PATH_VAR, &path),
            )
            .unwrap();
            assert!(status.success(), "the child at point {point} failed");
            let completed = completed_file(&path).exists();
            let section = saved_section(&path);
            assert!(
                matches!(section, None | Some((3, _)) | Some((4, 1))),
                "point {point}: {section:?}"
            );
            if completed {
                assert_eq!(section, Some((4, 1)), "point {point}: the close completed");
            }
            assert_eq!(read_write_round(&path), expected, "point {point}");
            assert_eq!(saved_section(&path), Some((4, 1)), "point {point}: saved");
            assert_loads(&path, &expected, &format!("point {point}"));
            if completed {
                return;
            }
        }
        panic!("a close crashed at each of the first {LAST_POINT} points: none completed");
    }
}
