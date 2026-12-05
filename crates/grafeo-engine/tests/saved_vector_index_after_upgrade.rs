//! An open that builds a vector index its file did not give (#711) counts the build as a
//! change, so the next read-write close saves the index and the open after it loads it. The
//! file may come from 0.6.3 or earlier, or hold a saved index that is damaged, of another epoch
//! or of another definition. An open whose indexes all loaded writes nothing at its close, a
//! read-only open never writes, and neither does an open that fails. Once a read meets damage in
//! the file, the close leaves the built index unsaved; a write the user makes is saved as always.
//!
//! "Loaded" is observed through that rule: after the close that saved the index, a read-write
//! open, a search and a close leave the file byte for byte as it was, which an open that built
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
use grafeo_core::graph::rowgroup::saved::{
    SavedDefinition, SavedMeta, encode_meta, read_meta, read_vector_index,
};
use grafeo_core::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, SavedNode, VectorIndexKind,
};
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;
use grafeo_storage::file::v3::ImageReader;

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

/// The version of the `VectorStore` section of the file at `path` and the indexes its
/// metadata names, if it holds one this build reads.
fn saved_section(path: &Path) -> Option<(u8, usize)> {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let section = manager
        .read_image(|image| {
            Ok(match image.section_source(SectionType::VectorStore) {
                Some(source) if source.section_version() == 4 => {
                    Some((4, read_meta(source.as_ref())?.indexes.len()))
                }
                Some(source) => Some((source.section_version(), 0)),
                None => None,
            })
        })
        .unwrap();
    manager.close().unwrap();
    section
}

/// Asserts the file at `path` loads its vector indexes: a read-write open finds `found` and
/// its close leaves the file as it was.
fn assert_loads(path: &Path, found: &[Vec<u64>], case: &str) {
    let before = std::fs::read(path).unwrap();
    assert_eq!(read_write_round(path), found, "{case}: the searches");
    assert!(
        std::fs::read(path).unwrap() == before,
        "{case}: the close wrote, so the open built an index the file should have given"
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

/// The forms of `:Doc(emb)` built from the rows [`write_docs`] leaves, as an open builds an
/// index it cannot restore.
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
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let index = VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
        3,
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

/// A file 0.6.3 wrote holds no saved index this build reads: the first read-write open builds
/// it, and its close saves it with nothing else written; the open after that loads it.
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

/// A read-only open of a file 0.6.3 wrote builds its index and writes nothing.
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
/// and neither open writes it: the read-write open built the index before it met the damage.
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

/// The two ways a read after the open meets damage in the saved index. Both are refused as an
/// `Error::Corruption` naming the file, which keeps the close from saving what the open built.
#[derive(Clone, Copy, Debug)]
enum Damage {
    /// A piece damaged on disk, which its checksum sees.
    OnDisk,
    /// A piece cut to half and written again behind a recomputed checksum: it fetches, and the
    /// format's reader refuses its bytes.
    Undecodable,
}

const DAMAGES: [Damage; 2] = [Damage::OnDisk, Damage::Undecodable];

/// A file whose saved index is of another epoch, so the open reads only its metadata chunk and
/// builds the index from the rows, holding `damage` in a piece of the saved index.
fn file_with(damage: Damage) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    write_docs(&path, false);
    rewrite_vector_meta(&path, |meta| meta.epoch += 1);
    match damage {
        Damage::OnDisk => damage_a_piece_on_disk(&path),
        Damage::Undecodable => rewrite_section(&path, SectionType::VectorStore, |section| {
            let piece = &mut section.chunks.first_mut().expect("a piece, first").1;
            piece.truncate(piece.len() / 2);
        }),
    }
    (dir, path)
}

/// Reads the saved index through the file's own read path after the open, with the format's
/// reader, and meets `damage`: a corruption that names the file.
fn meet(db: &GrafeoDB, path: &Path, damage: Damage) {
    #[expect(
        deprecated,
        reason = "the read path of the file is the manager's alone"
    )]
    let manager = db.file_manager().expect("a database with a file");
    let index = VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
        3,
        DistanceMetric::Euclidean,
    )));
    let error = manager
        .read_image(|image| {
            let source = image
                .section_source(SectionType::VectorStore)
                .expect("a VectorStore section");
            let meta = read_meta(source.as_ref())?;
            read_vector_index(source.as_ref(), &meta.indexes[0], &index, None)
        })
        .unwrap_err();
    let grafeo_common::utils::error::Error::Corruption(corruption) = &error else {
        panic!("{damage:?}: a corruption, not {error:?}")
    };
    assert_eq!(
        corruption.file.as_deref(),
        Some(path),
        "{damage:?}: it names the file"
    );
}

/// An open that builds the index; damage met at a read after the open, either way, keeps the
/// close from saving it, so the file stays byte for byte as it was.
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
/// the close, as any write does.
#[test]
fn after_damage_a_write_still_reaches_the_file() {
    for damage in DAMAGES {
        let (_dir, path) = file_with(damage);
        let db = open(&path);
        meet(&db, &path, damage);
        db.execute("INSERT (:Doc {n: 1000, emb: vector([1.0, 2.0, 3.0])})")
            .unwrap();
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

/// An open that fails, at any point failure injection reaches, leaves the file as it was,
/// although it may have built the index before it failed.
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
