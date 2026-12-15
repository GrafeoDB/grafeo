//! #713: the kept copy. The first checkpoint that writes version 5 over a file of 0.6.3 or earlier
//! keeps that file and its WAL, byte for byte as they were, as `<path>.pre-0.6.4`. No open, read
//! or second checkpoint makes one, except the open that retires the WAL.
//!
//! The oracle is the bytes of the file 0.6.3 wrote (`fixtures/released/write_before_lazy_open.py`).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main kept_copy::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "cypher",
    feature = "sql-pgq",
    feature = "wal",
    feature = "grafeo-file",
    feature = "text-index",
    feature = "vector-index",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams and the store's counts are on the raw store, which no session shows"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use grafeo_common::storage::SectionType;
use grafeo_common::types::{ReadView, Value};
use grafeo_core::graph::GraphStore;
use grafeo_engine::{Config, GrafeoDB};

use crate::lazy_indexes::{DECLARED, beside, copy_database, index_bytes, restoring, rows, wal_of};

/// What the store keeps counts of: the nodes, the edges, and each label's and edge type's.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) nodes: usize,
    pub(crate) edges: usize,
    pub(crate) labels: BTreeMap<String, usize>,
    pub(crate) types: BTreeMap<String, usize>,
}

/// The kept counts of the default graph and of `hooli`, read without a scan: labels and edge
/// types of no row are left out.
pub(crate) fn kept_counts(db: &GrafeoDB) -> [Counts; 2] {
    let root = db.store().unwrap();
    let named = root.graph("hooli").expect("the named graph");
    let view = ReadView::latest();
    [root, named].map(|store| {
        let statistics = store.statistics();
        Counts {
            nodes: store.node_count(view).unwrap(),
            edges: store.edge_count(view).unwrap(),
            labels: statistics
                .labels
                .keys()
                .map(|label| {
                    assert!(store.label_count_is_kept(label, view), "{label}");
                    let count = store.nodes_by_label_count(label, view).unwrap();
                    (label.clone(), count)
                })
                .filter(|(_, count)| *count > 0)
                .collect(),
            types: statistics
                .edge_types
                .iter()
                .map(|(name, kept)| (name.clone(), usize::try_from(kept.edge_count).unwrap()))
                .filter(|(_, count)| *count > 0)
                .collect(),
        }
    })
}

/// The same counts by reading every node and edge.
pub(crate) fn full_counts(db: &GrafeoDB) -> [Counts; 2] {
    ["", "USE hooli "].map(|graph| {
        let nodes = db
            .execute(&format!(
                "{graph}MATCH (n) RETURN labels(n) AS l, id(n) AS i"
            ))
            .unwrap();
        let edges = db
            .execute(&format!(
                "{graph}MATCH ()-[e]->() RETURN type(e) AS t, id(e) AS i"
            ))
            .unwrap();
        let mut counts = Counts {
            nodes: nodes.rows().len(),
            edges: edges.rows().len(),
            labels: BTreeMap::new(),
            types: BTreeMap::new(),
        };
        let text = |value: &Value| match value {
            Value::String(text) => text.to_string(),
            other => panic!("a name is {other:?}"),
        };
        for row in nodes.rows() {
            let Value::List(labels) = &row[0] else {
                panic!("labels(n) is {:?}", row[0]);
            };
            for label in labels.iter() {
                *counts.labels.entry(text(label)).or_default() += 1;
            }
        }
        for row in edges.rows() {
            *counts.types.entry(text(&row[0])).or_default() += 1;
        }
        counts
    })
}

/// Where the database at `path` is kept as it was before 0.6.4.
fn kept_of(path: &Path) -> PathBuf {
    beside(path, ".pre-0.6.4")
}

/// Every byte of a database: its file under an empty name, and each file of its WAL under its
/// own.
pub(crate) type Files = BTreeMap<String, Vec<u8>>;

/// The bytes of the database at `path`, none when there is no database.
fn files_of(path: &Path) -> Files {
    let mut files = Files::new();
    if path.exists() {
        files.insert(String::new(), std::fs::read(path).unwrap());
    }
    if wal_of(path).is_dir() {
        for segment in std::fs::read_dir(wal_of(path)).unwrap() {
            let segment = segment.unwrap();
            files.insert(
                segment.file_name().into_string().unwrap(),
                std::fs::read(segment.path()).unwrap(),
            );
        }
    }
    files
}

/// Compares two databases' bytes without printing them.
#[track_caller]
fn assert_same_files(found: &Files, want: &Files, what: &str) {
    let sizes = |files: &Files| -> Vec<(String, usize)> {
        files.iter().map(|(n, b)| (n.clone(), b.len())).collect()
    };
    assert_eq!(sizes(found), sizes(want), "{what}: names and sizes");
    assert!(found == want, "{what}: the same sizes, other bytes");
}

/// The names in `dir` of kept copies, whole or cut off.
fn kept_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.contains(".pre-") || name.contains(".partial"))
        .collect();
    names.sort();
    names
}

/// The file 0.6.3 wrote, whose WAL holds two sessions' writes, and its every byte.
pub(crate) fn released(dir: &Path) -> (PathBuf, Files) {
    let path = copy_database(
        Path::new("tests/fixtures/released/0.6.3/before-lazy-open.grafeo"),
        dir,
    );
    let files = files_of(&path);
    assert_eq!(files.len(), 2, "the file and one WAL segment");
    (path, files)
}

/// The nodes of the released file's default graph: 276 people and 4 products.
const RELEASED_NODES: usize = 280;

/// The version of the graph store's section in the active image.
fn section_version(db: &GrafeoDB) -> u8 {
    db.file_manager()
        .unwrap()
        .read_image(|image| {
            Ok(image
                .section_source(SectionType::LpgStore)
                .expect("the graph store's section")
                .section_version())
        })
        .unwrap()
}

/// Everything in the released file, and through its indexes.
pub(crate) fn released_answers(db: &GrafeoDB) -> Vec<String> {
    let mut found: Vec<String> = [
        "MATCH (n) RETURN id(n) AS i, labels(n) AS l, properties(n) AS p ORDER BY i",
        "MATCH (a)-[e]->(b) RETURN id(e) AS i, type(e) AS t, id(a) AS a, id(b) AS b, \
         properties(e) AS p ORDER BY i",
        "MATCH (p:Person {city: 'Amsterdam'}) RETURN p.name AS n ORDER BY n",
        "MATCH (p:Person {name: 'Dinesh'})-[:FUNDS]->(q) RETURN q.name AS n",
        "USE hooli MATCH (n) RETURN id(n) AS i, labels(n) AS l, properties(n) AS p ORDER BY i",
    ]
    .iter()
    .map(|statement| rows(db, "gql", statement))
    .collect();
    let near = db
        .vector_search("Person", "emb", &[0.2, 0.2, 0.2], 5, None, None)
        .unwrap();
    let text = db
        .text_search("Product", "pitch", "compression", 5, None)
        .unwrap();
    found.push(format!("{near:?} {text:?}"));
    found
}

/// A write after the open, which the kept copy must not hold.
pub(crate) const LATER: &str = "INSERT (:Product {name: 'Hooli Phone', pitch: 'catches fire'})";

/// A released file opens with the counts its rows give and reads as it does loaded whole, and a
/// read-only open leaves every byte as it was and keeps no copy.
#[test]
fn a_released_file_is_counted_at_its_open() {
    let dir = tempfile::tempdir().unwrap();
    let (path, files) = released(dir.path());
    let want = released_answers(&GrafeoDB::open_in_memory(&path).unwrap());
    let db = GrafeoDB::open_read_only(&path).unwrap();
    assert_eq!(section_version(&db), 4);
    let kept = kept_counts(&db);
    assert_eq!(kept, full_counts(&db));
    assert_eq!(kept[0].nodes, RELEASED_NODES);
    assert_eq!(kept[0].labels["Founder"], 28);
    assert_eq!(kept[0].types["FUNDS"], 2);
    assert_eq!(kept[1].nodes, 3);
    assert_eq!(released_answers(&db), want);
    db.close().unwrap();
    assert_same_files(&files_of(&path), &files, "after a read-only open");
    assert_eq!(kept_names(dir.path()), Vec::<String>::new());
}

/// The first checkpoint over a released file keeps it: the file and the WAL as the open found
/// them, without the write made since. The open keeps nothing yet, and the checkpoints after the
/// first leave the copy alone.
#[test]
fn the_first_checkpoint_over_a_released_file_keeps_it() {
    let dir = tempfile::tempdir().unwrap();
    let (path, files) = released(dir.path());
    let whole = GrafeoDB::open_in_memory(&path).unwrap();
    let before = released_answers(&whole);
    whole.execute(LATER).unwrap();
    let want = released_answers(&whole);

    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(released_answers(&db), before);
    db.execute(LATER).unwrap();
    assert_eq!(kept_names(dir.path()), Vec::<String>::new(), "no copy yet");
    db.wal_checkpoint().unwrap();
    assert_eq!(section_version(&db), 5);
    assert_same_files(&files_of(&kept_of(&path)), &files, "the first checkpoint");
    assert_eq!(released_answers(&db), want);
    db.execute("MATCH (p:Product {name: 'Not Hotdog'}) DELETE p")
        .unwrap();
    db.close().unwrap();
    assert_same_files(&files_of(&kept_of(&path)), &files, "the close");
    assert_eq!(
        kept_names(dir.path()),
        [
            "before-lazy-open.grafeo.pre-0.6.4",
            "before-lazy-open.grafeo.pre-0.6.4.wal"
        ]
    );

    // The copy opens on its own, with what the released file held.
    let kept = GrafeoDB::open_in_memory(kept_of(&path)).unwrap();
    assert_eq!(released_answers(&kept), before);
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(kept_counts(&db)[0].nodes, RELEASED_NODES);
    db.close().unwrap();
}

/// A copy that exists is not replaced, and a file this release made is never copied.
#[test]
fn a_copy_is_made_once_and_only_of_an_older_file() {
    let dir = tempfile::tempdir().unwrap();
    let (path, _) = released(dir.path());
    std::fs::write(kept_of(&path), b"an earlier copy").unwrap();
    std::fs::create_dir(wal_of(&kept_of(&path))).unwrap();
    let earlier = files_of(&kept_of(&path));
    let db = GrafeoDB::open(&path).unwrap();
    db.execute(LATER).unwrap();
    db.close().unwrap();
    assert_same_files(&files_of(&kept_of(&path)), &earlier, "the earlier copy");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("new.grafeo");
    for _ in 0..2 {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(LATER).unwrap();
        db.wal_checkpoint().unwrap();
        assert_eq!(section_version(&db), 5);
        db.close().unwrap();
    }
    assert_eq!(kept_names(dir.path()), Vec::<String>::new());
}

/// `<path>.pre-0.6.4.<n>`: a copy of another state of the database at `path`, or of another
/// database, keeps `.pre-0.6.4`.
fn numbered(path: &Path, n: usize) -> PathBuf {
    beside(path, &format!(".pre-0.6.4.{n}"))
}

/// Writes `files` (see [`Files`]) as the database at `path`.
fn put_files(path: &Path, files: &Files) {
    for (name, bytes) in files {
        if name.is_empty() {
            std::fs::write(path, bytes).unwrap();
        } else {
            std::fs::create_dir_all(wal_of(path)).unwrap();
            std::fs::write(wal_of(path).join(name), bytes).unwrap();
        }
    }
}

/// Writes the active header of the file at `path` again, one iteration on, into its other slot:
/// the file as a checkpoint of the older release leaves it, as far as a copy's state goes.
fn checkpoint_header_again(path: &Path) {
    use grafeo_storage::file::v3::header::{DbHeaderV3, HeaderSlot, slot_offset};
    let mut bytes = std::fs::read(path).unwrap();
    let slot = |index: u8| usize::try_from(slot_offset(index)).unwrap();
    let headers = [0, 1].map(|index| match DbHeaderV3::decode(&bytes[slot(index)..]) {
        HeaderSlot::Valid(header) => Some(header),
        _ => None,
    });
    let (active, mut header) = match headers {
        [Some(a), Some(b)] if b.iteration > a.iteration => (1, b),
        [Some(a), _] => (0, a),
        [None, Some(b)] => (1, b),
        [None, None] => panic!("no valid header in {}", path.display()),
    };
    header.iteration += 1;
    let other = slot(1 - active);
    let encoded = header.encode();
    bytes[other..other + encoded.len()].copy_from_slice(&encoded);
    std::fs::write(path, bytes).unwrap();
}

/// The files of a database other than the released one: the released file with vectors.
fn other_database() -> Files {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_database(
        Path::new("tests/fixtures/released/0.6.3/vectors.grafeo"),
        dir.path(),
    );
    files_of(&path)
}

/// A kept copy of this state is kept once, also when the first checkpoint ran again after one
/// that failed after the copy. A copy of another state is never replaced: the older release went
/// on after the copy (with a checkpoint, or with commits in its WAL only), or another database is
/// at the path; this one is kept at the first free numbered name, as the older release left it,
/// and opens with what it holds.
#[test]
fn a_copy_of_another_state_stays_and_this_one_is_numbered() {
    type Before = fn(&Path, &Files) -> Vec<Files>;
    let cases: [(&str, Before); 5] = [
        ("this state kept already", |path, files| {
            put_files(&kept_of(path), files);
            vec![files.clone()]
        }),
        ("the older release checkpointed since", |path, files| {
            put_files(&kept_of(path), files);
            checkpoint_header_again(path);
            vec![files.clone()]
        }),
        (
            "the older release committed since, in its WAL only",
            |path, files| {
                let mut shorter = files.clone();
                for (name, bytes) in shorter.iter_mut().filter(|(name, _)| !name.is_empty()) {
                    assert!(
                        bytes.len() > grafeo_storage::wal::SEGMENT_HEADER_BYTES,
                        "{name}: frames"
                    );
                    bytes.truncate(
                        grafeo_storage::wal::SEGMENT_HEADER_BYTES
                            + (bytes.len() - grafeo_storage::wal::SEGMENT_HEADER_BYTES) / 2,
                    );
                }
                put_files(&kept_of(path), &shorter);
                vec![shorter]
            },
        ),
        ("another database at the path", |path, _| {
            let other = other_database();
            put_files(&kept_of(path), &other);
            vec![other]
        }),
        (
            "another database at the path, its first numbered name taken",
            |path, _| {
                let other = other_database();
                put_files(&kept_of(path), &other);
                put_files(&numbered(path, 1), &other);
                vec![other.clone(), other]
            },
        ),
    ];
    for (what, before) in cases {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = released(dir.path());
        let earlier = before(&path, &files_of(&path));
        let state = files_of(&path);
        let nodes = GrafeoDB::open_in_memory(&path)
            .unwrap()
            .node_count()
            .unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(LATER).unwrap();
        db.wal_checkpoint().unwrap();
        assert_eq!(section_version(&db), 5, "{what}");
        db.close().unwrap();
        let kept: Vec<PathBuf> = (0..=earlier.len())
            .map(|n| {
                if n == 0 {
                    kept_of(&path)
                } else {
                    numbered(&path, n)
                }
            })
            .collect();
        for (n, files) in earlier.iter().enumerate() {
            assert_same_files(
                &files_of(&kept[n]),
                files,
                &format!("{what}: copy {n} stays"),
            );
        }
        let ours = &kept[earlier.len()];
        if what == "this state kept already" {
            assert!(!ours.exists(), "{what}: no second copy");
            continue;
        }
        assert_same_files(
            &files_of(ours),
            &state,
            &format!("{what}: this state, numbered"),
        );
        let copy = GrafeoDB::open_in_memory(ours).unwrap();
        assert_eq!(
            copy.node_count().unwrap(),
            nodes,
            "{what}: the numbered copy opens"
        );
        assert!(
            !numbered(&path, earlier.len() + 1).exists(),
            "{what}: one copy"
        );
    }
}

/// Every other way to the first checkpoint keeps the released file too: a restore over it, an
/// open without a WAL (which checkpoints the one it finds), a close after no write but the
/// replayed ones, and a setting stored in the file.
#[test]
fn every_first_checkpoint_keeps_the_released_file() {
    let ways: &[(&str, fn(&Path))] = &[
        ("a restore", |path| {
            let other = GrafeoDB::new_in_memory();
            other.execute(LATER).unwrap();
            let snapshot = other.export_snapshot().unwrap();
            let db = GrafeoDB::open(path).unwrap();
            db.restore_snapshot(&snapshot).unwrap();
            assert_eq!(db.node_count().unwrap(), 1);
            db.close().unwrap();
        }),
        ("an open without a WAL", |path| {
            let config = Config::persistent(path).without_wal();
            let db = GrafeoDB::with_config(config).unwrap();
            assert!(kept_of(path).exists(), "kept by the open");
            assert_eq!(db.node_count().unwrap(), RELEASED_NODES);
            db.close().unwrap();
        }),
        ("a close", |path| {
            GrafeoDB::open(path).unwrap().close().unwrap();
        }),
        ("a stored memory limit", |path| {
            let db = GrafeoDB::open(path).unwrap();
            db.set_stored_config(&Config::in_memory().with_memory_limit(48 * 1024 * 1024))
                .unwrap();
            assert!(kept_of(path).exists(), "kept by the call");
            db.execute(LATER).unwrap();
            db.close().unwrap();
        }),
        #[cfg(feature = "cdc")]
        ("change data capture", |path| {
            let db = GrafeoDB::open(path).unwrap();
            db.set_cdc(true).unwrap();
            assert!(kept_of(path).exists(), "kept by the call");
            db.execute(LATER).unwrap();
            db.close().unwrap();
        }),
    ];
    for &(way, checkpoint) in ways {
        let dir = tempfile::tempdir().unwrap();
        let (path, files) = released(dir.path());
        checkpoint(&path);
        assert_same_files(&files_of(&kept_of(&path)), &files, way);
    }
}

/// A released file whose vector index no checkpoint saved: an open and a close that never search
/// build nothing and leave every byte as it was. A search builds the index, and the close that
/// saves it keeps the released file first.
#[test]
fn a_vector_index_built_by_a_search_keeps_the_released_file_at_the_close() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_database(
        Path::new("tests/fixtures/released/0.6.3/vectors.grafeo"),
        dir.path(),
    );
    let files = files_of(&path);
    let near = |db: &GrafeoDB| {
        db.vector_search("Doc", "emb", &[3.1, 4.1, 2.1], 5, None, None)
            .unwrap()
    };
    let want = near(&GrafeoDB::open_in_memory(&path).unwrap());
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(db.node_count().unwrap(), 50);
    assert!(index_bytes(&db)[1] <= DECLARED, "{:?}", index_bytes(&db));
    db.close().unwrap();
    assert!(
        files_of(&path).get("") == files.get(""),
        "an open that never searched"
    );
    assert_eq!(kept_names(dir.path()), Vec::<String>::new());

    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(
        restoring(|| near(&db)),
        (want.clone(), 0),
        "built from rows"
    );
    db.close().unwrap();
    assert_same_files(&files_of(&kept_of(&path)), &files, "the released file");
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(section_version(&db), 5);
    let (found, pieces) = restoring(|| near(&db));
    assert_eq!(found, want);
    assert!(pieces > 0, "read from the file the close wrote");
    db.close().unwrap();
}

#[cfg(feature = "testing-crash-injection")]
mod injected {
    #[cfg(feature = "encryption")]
    use std::sync::Arc;

    #[cfg(feature = "encryption")]
    use grafeo_common::encryption::KeyChain;
    #[cfg(feature = "cdc")]
    use grafeo_common::storage::{LogRecord, read_log_records};
    use grafeo_common::testing::child_process;
    #[cfg(feature = "encryption")]
    use grafeo_engine::config::EncryptionConfig;
    use grafeo_storage::file::space::with_free_space_under;
    use grafeo_storage::wal::{
        SEGMENT_HEADER_BYTES, SegmentHeader, list_wal_directory, segment_file_name,
    };
    #[cfg(feature = "cdc")]
    use grafeo_storage::wal::{ScanOptions, WalScan};

    use super::*;

    const PATH_VAR: &str = "GRAFEO_KEPT_COPY_CRASH_PATH";
    const POINT_VAR: &str = "GRAFEO_KEPT_COPY_CRASH_POINT";
    /// The child's exit code when the checkpoint completed before the crash point.
    const COMPLETED: i32 = 10;

    /// The configuration that opens a released file: with its key, when it is the encrypted one.
    fn config(path: &Path) -> Config {
        let config = Config::persistent(path);
        #[cfg(feature = "encryption")]
        if path.file_name().unwrap() == "encrypted.grafeo" {
            return config.with_encryption(encryption());
        }
        config
    }

    /// The key of `0.6.3/encrypted.grafeo`.
    #[cfg(feature = "encryption")]
    fn encryption() -> EncryptionConfig {
        EncryptionConfig::new(Arc::new(KeyChain::new([0x63; 32])))
    }

    /// A disk without room for the copy, or with room for the copy and not for the checkpoint
    /// after it, refuses the checkpoint before anything is written; with room it goes through.
    #[test]
    fn a_first_checkpoint_without_room_for_the_copy_writes_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (path, files) = released(dir.path());
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(LATER).unwrap();
        let copy: usize = files.values().map(Vec::len).sum();
        for room in [0, copy + 4096] {
            let room = u64::try_from(room).unwrap();
            with_free_space_under(dir.path(), Some(room), || db.wal_checkpoint())
                .expect_err("no room");
            assert_eq!(section_version(&db), 4, "{room} bytes free");
            assert_eq!(kept_names(dir.path()), Vec::<String>::new());
        }
        db.wal_checkpoint().unwrap();
        assert_eq!(section_version(&db), 5);
        assert_same_files(&files_of(&kept_of(&path)), &files, "with room");
        db.close().unwrap();
    }

    /// Opens the database at `GRAFEO_KEPT_COPY_CRASH_PATH`, writes, and checkpoints, exiting at
    /// crash point `GRAFEO_KEPT_COPY_CRASH_POINT` with the database open; at point 0 it exits
    /// before the checkpoint.
    #[test]
    fn crash_child() {
        let Some(path) = std::env::var_os(PATH_VAR) else {
            return;
        };
        let point: u64 = std::env::var(POINT_VAR).unwrap().parse().unwrap();
        let db = GrafeoDB::with_config(config(Path::new(&path))).unwrap();
        db.execute(LATER).unwrap();
        if point == 0 {
            std::process::exit(0);
        }
        std::panic::set_hook(Box::new(|info| {
            eprintln!("{info}");
            std::process::exit(0);
        }));
        grafeo_common::testing::crash::enable_crash_at(point);
        db.wal_checkpoint().unwrap();
        grafeo_common::testing::crash::disable_crash();
        std::process::exit(COMPLETED);
    }

    /// Runs `crash_child` on the database at `path`: whether it crashed at `point`.
    fn crashed_at(path: &Path, point: u64) -> bool {
        let status = child_process::run(
            grafeo_common::child_test!("crash_child")
                .env(PATH_VAR, path)
                .env(POINT_VAR, point.to_string()),
        )
        .unwrap();
        match status.code() {
            Some(0) => true,
            Some(COMPLETED) => false,
            other => panic!("crash point {point}: the child failed with {other:?}"),
        }
    }

    /// A crash at any point of the first checkpoint over a released file leaves no copy or a
    /// whole one, never a file without its WAL. One of the points is between the two: the WAL is
    /// kept and the file is not. The next open reads every commit, and its checkpoint leaves the
    /// file and the WAL of the older release, without the write the crash left in the WAL.
    #[test]
    fn a_crash_at_any_point_of_the_first_checkpoint_leaves_a_whole_copy_or_none() {
        let want = {
            let dir = tempfile::tempdir().unwrap();
            let (path, _) = released(dir.path());
            let whole = GrafeoDB::open_in_memory(&path).unwrap();
            whole.execute(LATER).unwrap();
            released_answers(&whole)
        };
        let (mut crashes, mut between) = (0, 0);
        for point in 1..=64 {
            let dir = tempfile::tempdir().unwrap();
            let (path, files) = released(dir.path());
            if !crashed_at(&path, point) {
                break;
            }
            crashes += 1;
            let at = format!("crash point {point}");
            if kept_of(&path).exists() {
                assert_same_files(&files_of(&kept_of(&path)), &files, &at);
            } else if wal_of(&kept_of(&path)).exists() {
                between += 1;
            }
            let db = GrafeoDB::open(&path).unwrap();
            assert_eq!(released_answers(&db), want, "{at}");
            assert_eq!(kept_counts(&db), full_counts(&db), "{at}");
            db.wal_checkpoint().unwrap();
            assert_eq!(section_version(&db), 5, "{at}");
            db.close().unwrap();
            assert_same_files(&files_of(&kept_of(&path)), &files, &at);
            assert!(
                !numbered(&path, 1).exists(),
                "{at}: the retry makes no second copy"
            );
        }
        assert!(crashes >= 4, "only {crashes} crash points");
        assert!(between > 0, "a crash point between the kept WAL and file");
    }

    /// `files` without the WAL segments that hold no frame: an upgrade may put one of its own in the
    /// place of such a segment, and it says nothing of the database.
    fn with_frames(mut files: Files) -> Files {
        files.retain(|name, bytes| name.is_empty() || bytes.len() > SEGMENT_HEADER_BYTES);
        files
    }

    /// Adds a segment without frames after the last one, as a crash right after the older release
    /// began it leaves it.
    fn begin_a_segment(path: &Path) {
        let segments = list_wal_directory(&wal_of(path)).unwrap().segments;
        let (_, last) = segments.last().unwrap();
        let bytes = std::fs::read(last).unwrap();
        let mut header = SegmentHeader::decode(&bytes, last).unwrap();
        header.first_lsn += u64::try_from(bytes.len() - SEGMENT_HEADER_BYTES).unwrap();
        let next = wal_of(path).join(segment_file_name(header.first_lsn));
        std::fs::write(next, header.encode()).unwrap();
    }

    /// The WALs an older release leaves beside its file.
    const OLDER_WALS: [(&str, fn(&Path)); 3] = [
        ("a WAL", |_| ()),
        ("a WAL that ends in an empty segment", begin_a_segment),
        ("no WAL", |path| {
            std::fs::remove_dir_all(wal_of(path)).unwrap();
        }),
    ];

    /// Writes of this release that a crash left in the WAL before any checkpoint are not in the
    /// kept copy, after one crash or two: it holds what the older release wrote, and no record
    /// that release could refuse.
    #[test]
    fn a_crash_before_the_first_checkpoint_keeps_the_wal_as_the_older_release_left_it() {
        for (wal, older) in OLDER_WALS {
            for crashes in 1..=2 {
                let at = format!("{wal}, {crashes} crashes");
                let dir = tempfile::tempdir().unwrap();
                let (path, _) = released(dir.path());
                older(&path);
                let files = files_of(&path);
                let nodes = GrafeoDB::open_in_memory(&path)
                    .unwrap()
                    .node_count()
                    .unwrap();
                for _ in 0..crashes {
                    assert!(crashed_at(&path, 0));
                    assert_eq!(kept_names(dir.path()), Vec::<String>::new(), "{at}");
                }
                let db = GrafeoDB::open(&path).unwrap();
                assert_eq!(db.node_count().unwrap(), nodes + crashes, "{at}: committed");
                db.close().unwrap();
                let kept = kept_of(&path);
                assert_same_files(&with_frames(files_of(&kept)), &with_frames(files), &at);
                let kept = GrafeoDB::open_in_memory(&kept).unwrap();
                assert_eq!(
                    kept.node_count().unwrap(),
                    nodes,
                    "{at}: the kept copy opens"
                );
            }
        }
    }

    /// A kept WAL without its file is a copy a crash cut off: the next checkpoint makes both
    /// again, and nothing of the cut-off one stays.
    #[test]
    fn a_kept_wal_without_its_file_is_made_again() {
        let dir = tempfile::tempdir().unwrap();
        let (path, files) = released(dir.path());
        assert!(crashed_at(&path, 0));
        let cut_off = wal_of(&kept_of(&path));
        std::fs::create_dir(&cut_off).unwrap();
        for (name, bytes) in files.iter().filter(|(name, _)| !name.is_empty()) {
            std::fs::write(cut_off.join(name), &bytes[..bytes.len() / 2]).unwrap();
        }
        std::fs::write(cut_off.join(segment_file_name(1)), b"of an earlier try").unwrap();
        GrafeoDB::open(&path).unwrap().close().unwrap();
        assert_same_files(&files_of(&kept_of(&path)), &files, "made again");
    }

    /// Whether the WAL at `wal` holds a record that 0.6.3 refuses: one with the values before the
    /// write, which change data capture logs.
    #[cfg(feature = "cdc")]
    fn holds_values_before(wal: &Path) -> bool {
        let (_, first) = &list_wal_directory(wal).unwrap().segments[0];
        let header = SegmentHeader::decode(&std::fs::read(first).unwrap(), first).unwrap();
        let options = ScanOptions::new(header.database_id, header.first_lsn);
        let mut scan = WalScan::open(wal, options).unwrap();
        let mut found = false;
        while let Some(mut group) = scan.next_group().unwrap() {
            while let Some(payload) = group.next_payload().unwrap() {
                read_log_records(payload, &mut |record| {
                    found |= matches!(record, LogRecord::DataWithBefore { .. });
                    Ok(())
                })
                .unwrap();
            }
        }
        found
    }

    /// A point-in-time restore of a full backup of 0.6.3 and an increment of this release: its
    /// first checkpoint keeps the full backup alone, after a crash too. The WAL the restore wrote
    /// is this release's, with records 0.6.3 refuses, so no kept copy has it.
    #[cfg(feature = "cdc")]
    #[test]
    fn a_restored_increment_is_not_part_of_the_kept_copy() {
        let fixtures = Path::new("tests/fixtures/released/0.6.3");
        let chain = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixtures.join("backed-up-chain"));
        let city = "MATCH (p:Person {name: 'Richard'}) RETURN p.city AS c";
        for crashes in 0..=1 {
            let at = format!("{crashes} crashes");
            let dir = tempfile::tempdir().unwrap();
            let backups = dir.path().join("backups");
            std::fs::create_dir(&backups).unwrap();
            for file in std::fs::read_dir(&chain).unwrap() {
                let file = file.unwrap();
                std::fs::copy(file.path(), backups.join(file.file_name())).unwrap();
            }
            let source = copy_database(&fixtures.join("backed-up.grafeo"), dir.path());
            let db = GrafeoDB::with_config(Config::persistent(&source).with_cdc()).unwrap();
            let before = rows(&db, "gql", city);
            db.execute("MATCH (p:Person {name: 'Richard'}) SET p.city = 'Vienna'")
                .unwrap();
            let after = rows(&db, "gql", city);
            assert_ne!(after, before);
            let epoch = db.backup_incremental(&backups).unwrap().end_epoch;
            db.close().unwrap();

            let path = dir.path().join("restored.grafeo");
            GrafeoDB::restore_to_epoch(&backups, epoch, &path).unwrap();
            assert!(holds_values_before(&wal_of(&path)), "{at}: the increment");
            for _ in 0..crashes {
                assert!(crashed_at(&path, 0));
            }
            let db = GrafeoDB::open(&path).unwrap();
            assert_eq!(rows(&db, "gql", city), after, "{at}: restored");
            assert_eq!(db.node_count().unwrap(), 3 + crashes, "{at}");
            assert!(!kept_of(&path).exists(), "{at}: no copy yet");
            db.wal_checkpoint().unwrap();
            assert_eq!(section_version(&db), 5, "{at}");
            db.close().unwrap();

            let full = std::fs::read(backups.join("backup_full_0000.grafeo")).unwrap();
            let kept = kept_of(&path);
            assert_same_files(&files_of(&kept), &Files::from([(String::new(), full)]), &at);
            assert!(!wal_of(&kept).exists(), "{at}: a kept WAL");
            let kept = GrafeoDB::open_in_memory(&kept).unwrap();
            assert_eq!(rows(&kept, "gql", city), before, "{at}: the full backup");
        }
    }

    /// The kept copy of an encrypted file is the same bytes, after a crash too, and opens with
    /// the file's key.
    #[cfg(feature = "encryption")]
    #[test]
    fn an_encrypted_file_is_kept_as_the_older_release_left_it() {
        for crashes in 0..=2 {
            let at = format!("{crashes} crashes");
            let dir = tempfile::tempdir().unwrap();
            let path = copy_database(
                Path::new("tests/fixtures/released/0.6.3/encrypted.grafeo"),
                dir.path(),
            );
            let files = files_of(&path);
            assert_eq!(files.len(), 2, "the file and one WAL segment");
            for _ in 0..crashes {
                assert!(crashed_at(&path, 0));
            }
            let db = GrafeoDB::with_config(config(&path)).unwrap();
            assert_eq!(db.node_count().unwrap(), ENCRYPTED_NODES + crashes, "{at}");
            db.wal_checkpoint().unwrap();
            assert_eq!(section_version(&db), 5, "{at}");
            db.close().unwrap();
            assert_same_files(&files_of(&kept_of(&path)), &files, &at);
            let kept = Config::read_only(kept_of(&path)).with_encryption(encryption());
            let kept = GrafeoDB::with_config(kept).unwrap();
            assert_eq!(
                kept.node_count().unwrap(),
                ENCRYPTED_NODES,
                "{at}: the copy"
            );
            kept.close().unwrap();
        }
    }

    /// The nodes of `0.6.3/encrypted.grafeo`: 40 in its image and 2 in its WAL.
    #[cfg(feature = "encryption")]
    const ENCRYPTED_NODES: usize = 42;
}
