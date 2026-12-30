//! The open restores a vector index from the `VectorStore` section (#711) where it built it
//! from the rows: the index a checkpoint saved comes back as it was, every node listed taken
//! again from the rows, and the WAL's writes after the checkpoint reach it through replay. A
//! link to a listed node that is no member (an insert the checkpoint saw that never committed)
//! is dropped. `compact()` collects before it checkpoints, so its section holds no node the
//! collect took out. Crashes run in a child process that exits without `close()`.
//!
//! The scenarios with a transaction open while a checkpoint writes need the
//! `testing-statement-injection` hook `during_next_checkpoint_write`, a no-op without it.
//!
//! The oracle of "restored, not built": every member's lists equal the lists before the close.
//! A build from the rows gives other lists, because the vectors of some nodes changed after
//! the index was built ([`a_build_from_the_rows_gives_other_lists`]).
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main saved_vector_index_restored::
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
use grafeo_common::storage::catalog_record::{
    DistanceMetricRecord, IndexKindRecord, QuantizationRecord,
};
use grafeo_common::testing::child_process;
use grafeo_common::types::NodeId;
use grafeo_core::graph::rowgroup::saved::{
    SavedDefinition, SavedMeta, encode_meta, read_meta, read_vector_index,
};
use grafeo_core::index::vector::{
    DistanceMetric, HnswConfig, HnswIndex, SavedNode, VectorIndexKind,
};
use grafeo_engine::{Config, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;

use crate::common::rewrite::rewrite_section;

const SCENARIO_VAR: &str = "GRAFEO_SAVED_VECTOR_RESTORED_SCENARIO";
const PATH_VAR: &str = "GRAFEO_SAVED_VECTOR_RESTORED_PATH";
const DOCS: u64 = 60;

fn open(path: &Path) -> GrafeoDB {
    GrafeoDB::with_config(Config::persistent(path)).unwrap()
}

/// Doc `n`'s embedding, the same in every run (`round` 1 for the vectors set again).
fn embedding(n: u64, round: u64) -> [f64; 4] {
    let value = |j: u64| {
        let bits = grafeo_common::utils::random::splitmix64_at(11 + round, n * 4 + j);
        f64::from(u16::try_from(bits % 1000).expect("below 1,000")) / 10.0
    };
    [value(0), value(1), value(2), value(3)]
}

fn vector_text(values: [f64; 4]) -> String {
    format!(
        "vector([{:.1}, {:.1}, {:.1}, {:.1}])",
        values[0], values[1], values[2], values[3]
    )
}

/// The index on `:Doc(emb)` first, then `DOCS` docs, then new vectors for docs 0 to 9: the
/// index's lists are not the ones a build from the rows makes.
fn docs(db: &GrafeoDB) {
    db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 4 METRIC 'euclidean'")
        .unwrap();
    for n in 0..DOCS {
        db.execute(&format!(
            "INSERT (:Doc {{n: {n}, emb: {}}})",
            vector_text(embedding(n, 0))
        ))
        .unwrap();
    }
    for n in 0..10 {
        db.execute(&format!(
            "MATCH (d:Doc {{n: {n}}}) SET d.emb = {}",
            vector_text(embedding(n, 1))
        ))
        .unwrap();
    }
}

/// Every member of `:Doc(emb)` with its saved form (lists and hash, or its representative).
fn forms(db: &GrafeoDB) -> BTreeMap<u64, SavedNode> {
    let index = db
        .store()
        .unwrap()
        .get_vector_index("Doc", "emb")
        .expect("the index on :Doc(emb)");
    let hnsw = index.hnsw();
    assert_eq!(
        hnsw.first_unreachable(),
        None,
        "every graph node is reachable from the entry point"
    );
    hnsw.member_ids()
        .into_iter()
        .map(|id| (id.as_u64(), hnsw.saved_form(id).expect("a member")))
        .collect()
}

/// Every list of `forms` names a graph node with more levels than the list's: no link leads
/// to a node the index does not hold.
fn assert_links_whole(forms: &BTreeMap<u64, SavedNode>) {
    let levels = |id: &NodeId| match forms.get(&id.as_u64()) {
        Some(SavedNode::Graph { levels, .. }) => levels.len(),
        _ => 0,
    };
    for (id, form) in forms {
        if let SavedNode::Graph { levels: lists, .. } = form {
            for (level, list) in lists.iter().enumerate() {
                for neighbor in list {
                    assert!(
                        levels(neighbor) > level,
                        "node {id} lists {neighbor:?} at level {level}"
                    );
                }
            }
        }
    }
}

/// The five docs nearest to `embedding(n, 0)` for each `n` below `DOCS`, by a scan of every
/// doc's vector: what `nearest` finds where the index search is exact.
#[cfg(feature = "testing-statement-injection")]
fn exact_nearest(db: &GrafeoDB) -> Vec<Vec<u64>> {
    use grafeo_core::index::vector::compute_distance;

    let result = db.execute("MATCH (d:Doc) RETURN id(d), d.emb").unwrap();
    let docs: Vec<(u64, Vec<f32>)> = result
        .rows()
        .iter()
        .map(|row| match (&row[0], &row[1]) {
            (grafeo_common::types::Value::Int64(id), grafeo_common::types::Value::Vector(emb)) => {
                (u64::try_from(*id).unwrap(), emb.to_vec())
            }
            other => panic!("an id and a vector, not {other:?}"),
        })
        .collect();
    (0..DOCS)
        .map(|n| {
            let query = f32_vector(embedding(n, 0));
            let mut by_distance: Vec<(f32, u64)> = docs
                .iter()
                .map(|(id, emb)| {
                    (
                        compute_distance(&query, emb, DistanceMetric::Euclidean),
                        *id,
                    )
                })
                .collect();
            by_distance.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            by_distance.into_iter().take(5).map(|(_, id)| id).collect()
        })
        .collect()
}

/// The nodes the `VectorStore` section of the file at `path` lists, read with every check
/// of the format.
fn saved_listed(path: &Path) -> Vec<u64> {
    let manager = GrafeoFileManager::open(path, None).unwrap();
    let listed = manager
        .read_image(|image| {
            let source = image
                .section_source(SectionType::VectorStore)
                .expect("a VectorStore section");
            let meta = read_meta(source.as_ref())?;
            let index = VectorIndexKind::Hnsw(HnswIndex::new(HnswConfig::new(
                4,
                DistanceMetric::Euclidean,
            )));
            read_vector_index(source.as_ref(), &meta.indexes[0], &index, None)
        })
        .unwrap();
    manager.close().unwrap();
    listed.into_iter().map(|id| id.as_u64()).collect()
}

/// The docs `n` whose embedding the index finds nearest to doc `n`'s, for each `n` the rows
/// hold, by the vector search.
fn nearest(db: &GrafeoDB) -> Vec<Vec<u64>> {
    (0..DOCS)
        .map(|n| {
            db.vector_search("Doc", "emb", &f32_vector(embedding(n, 0)), 5, None, None)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id.as_u64())
                .collect()
        })
        .collect()
}

fn f32_vector(values: [f64; 4]) -> Vec<f32> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the values are tenths below 100, exact in an f32"
    )]
    values.iter().map(|&value| value as f32).collect()
}

/// The member counts the `VectorStore` section of the file at `path` holds, summed.
fn saved_members(path: &Path) -> u64 {
    let manager = GrafeoFileManager::open(path, None).unwrap();
    let members = manager
        .read_image(|image| {
            let source = image
                .section_source(SectionType::VectorStore)
                .expect("a VectorStore section");
            let meta = read_meta(source.as_ref())?;
            Ok(meta
                .indexes
                .iter()
                .flat_map(|index| index.groups.iter().map(|(_, count)| count))
                .sum())
        })
        .unwrap();
    manager.close().unwrap();
    members
}

/// Whether an open restores the index the file at `path` saved rather than building it from
/// the rows: its section lists at most 2 in 9 of its members.
fn restores(path: &Path) -> bool {
    let listed = u64::try_from(saved_listed(path).len()).unwrap();
    listed * 9 <= saved_members(path) * 2
}

/// The ids of the docs whose `n` is in `ns`.
fn ids_of(db: &GrafeoDB, ns: &[u64]) -> Vec<u64> {
    let list = ns
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let result = db
        .execute(&format!(
            "MATCH (d:Doc) WHERE d.n IN [{list}] RETURN id(d) ORDER BY d.n"
        ))
        .unwrap();
    result
        .rows()
        .iter()
        .map(|row| match &row[0] {
            grafeo_common::types::Value::Int64(id) => u64::try_from(*id).unwrap(),
            other => panic!("an id, not {other:?}"),
        })
        .collect()
}

/// Doc 100 inserted, doc 20's vector set again, doc 30 deleted and doc 40's label removed.
fn write_after_the_checkpoint(db: &GrafeoDB) {
    db.execute(&format!(
        "INSERT (:Doc {{n: 100, emb: {}}})",
        vector_text(embedding(100, 0))
    ))
    .unwrap();
    db.execute(&format!(
        "MATCH (d:Doc {{n: 20}}) SET d.emb = {}",
        vector_text(embedding(20, 1))
    ))
    .unwrap();
    db.execute("MATCH (d:Doc {n: 30}) DETACH DELETE d").unwrap();
    db.execute("MATCH (d:Doc {n: 40}) REMOVE d:Doc").unwrap();
}

/// The index after [`write_after_the_checkpoint`] and a reopen: the rows with the label and
/// a vector, every link to a member, doc 100 and doc 20 found by their vectors.
fn assert_writes_reached_the_index(db: &GrafeoDB, case: &str) {
    let forms = forms(db);
    assert_links_whole(&forms);
    let members: Vec<u64> = forms.keys().copied().collect();
    let mut expected = ids_of(db, &(0..DOCS).chain([100]).collect::<Vec<_>>());
    expected.sort_unstable();
    assert_eq!(
        members, expected,
        "{case}: the rows with the label and a vector"
    );
    for (n, round) in [(100, 0), (20, 1)] {
        let [id] = ids_of(db, &[n])[..] else {
            panic!("{case}: doc {n}")
        };
        let found = db
            .vector_search(
                "Doc",
                "emb",
                &f32_vector(embedding(n, round)),
                1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(found[0].0.as_u64(), id, "{case}: doc {n} found");
    }
}

/// Runs `scenario` in a child process that exits without closing the database, like a crash.
fn crash_after(scenario: &str, path: &Path) {
    let status = child_process::run(
        grafeo_common::child_test!("crash_child")
            .env(SCENARIO_VAR, scenario)
            .env(PATH_VAR, path),
    )
    .unwrap();
    assert!(status.success(), "scenario {scenario} failed");
}

/// Where a child writes the saved forms it saw.
#[cfg(feature = "testing-statement-injection")]
fn forms_file(path: &Path) -> PathBuf {
    path.with_extension("forms")
}

/// Child-process entry for [`crash_after`]; a no-op when run directly.
#[test]
fn crash_child() {
    let Ok(scenario) = std::env::var(SCENARIO_VAR) else {
        return;
    };
    let path = PathBuf::from(std::env::var_os(PATH_VAR).unwrap());
    let db = open(&path);
    docs(&db);
    db.wal_checkpoint().unwrap();
    match scenario.as_str() {
        // Writes after the checkpoint, in the WAL only.
        "writes_after_the_checkpoint" => write_after_the_checkpoint(&db),
        // The index dropped and created again with another metric after the checkpoint.
        "definition_changed" => {
            db.execute("DROP INDEX doc_emb").unwrap();
            db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 4 METRIC 'cosine'")
                .unwrap();
        }
        // An insert of doc 200, with a vector no doc has, in an open transaction while the
        // second checkpoint writes, rolled back (`rolled_back`) or committed (`committed`) after
        // it; doc 3's vector set before it, so the checkpoint writes the docs' row group with
        // the links to the insert. The forms the index held after the checkpoint go to the
        // forms file.
        #[cfg(feature = "testing-statement-injection")]
        "rolled_back" | "committed" => {
            db.execute(&format!(
                "MATCH (d:Doc {{n: 3}}) SET d.emb = {}",
                vector_text(embedding(3, 2))
            ))
            .unwrap();
            let session = std::rc::Rc::new(std::cell::RefCell::new(db.session()));
            let writer = std::rc::Rc::clone(&session);
            let insert = format!(
                "INSERT (:Doc {{n: 200, emb: {}}})",
                vector_text(embedding(200, 0))
            );
            grafeo_common::testing::commit_hook::during_next_checkpoint_write(move || {
                let mut writer = writer.borrow_mut();
                writer.begin_transaction().unwrap();
                writer.execute(&insert).unwrap();
            });
            db.wal_checkpoint().unwrap();
            let written: Vec<String> = forms(&db)
                .iter()
                .map(|(id, form)| format!("{id} {form:?}"))
                .collect();
            std::fs::write(forms_file(&path), written.join("\n")).unwrap();
            let mut session = session.borrow_mut();
            if scenario == "rolled_back" {
                session.rollback().unwrap();
            } else {
                session.commit().unwrap();
            }
        }
        // Doc 30 deleted while a reader holds back its collect, then the second checkpoint:
        // the index still holds doc 30 when the section is written.
        "deleted_while_read" => {
            let mut reader = db.session();
            reader.begin_transaction().unwrap();
            reader.execute("MATCH (d:Doc) RETURN count(d)").unwrap();
            db.execute("MATCH (d:Doc {n: 30}) DETACH DELETE d").unwrap();
            db.wal_checkpoint().unwrap();
            // Crash with the reader open: no close(), no destructors.
            std::process::exit(0);
        }
        // Doc 5's vector set in an open transaction while the second checkpoint writes,
        // rolled back after it.
        #[cfg(feature = "testing-statement-injection")]
        "set_rolled_back" => {
            let session = std::rc::Rc::new(std::cell::RefCell::new(db.session()));
            let writer = std::rc::Rc::clone(&session);
            let set = format!(
                "MATCH (d:Doc {{n: 5}}) SET d.emb = {}",
                vector_text(embedding(5, 2))
            );
            grafeo_common::testing::commit_hook::during_next_checkpoint_write(move || {
                let mut writer = writer.borrow_mut();
                writer.begin_transaction().unwrap();
                writer.execute(&set).unwrap();
            });
            db.wal_checkpoint().unwrap();
            session.borrow_mut().rollback().unwrap();
        }
        // The vectors of docs 0 to K - 1 set in an open transaction while the second
        // checkpoint writes, committed after it.
        #[cfg(feature = "testing-statement-injection")]
        other if other.starts_with("set_window:") => {
            let count: u64 = other["set_window:".len()..].parse().unwrap();
            let session = std::rc::Rc::new(std::cell::RefCell::new(db.session()));
            let writer = std::rc::Rc::clone(&session);
            let sets: Vec<String> = (0..count)
                .map(|n| {
                    format!(
                        "MATCH (d:Doc {{n: {n}}}) SET d.emb = {}",
                        vector_text(embedding(n, 3))
                    )
                })
                .collect();
            grafeo_common::testing::commit_hook::during_next_checkpoint_write(move || {
                let mut writer = writer.borrow_mut();
                writer.begin_transaction().unwrap();
                for set in &sets {
                    writer.execute(set).unwrap();
                }
            });
            db.wal_checkpoint().unwrap();
            session.borrow_mut().commit().unwrap();
        }
        // Writes after the checkpoint, then a crash at injection point N of the next one.
        #[cfg(feature = "testing-crash-injection")]
        other if other.starts_with("sweep:") => {
            let point: u64 = other["sweep:".len()..].parse().unwrap();
            write_after_the_checkpoint(&db);
            let db_ref = std::panic::AssertUnwindSafe(&db);
            let run = grafeo_common::testing::crash::with_crash_at(point, move || {
                let _ = db_ref.wal_checkpoint();
            });
            if matches!(
                run,
                grafeo_common::testing::crash::CrashResult::Completed(())
            ) {
                std::fs::write(completed_file(&path), "").unwrap();
            }
        }
        // Doc 1 deleted before the checkpoint and not collected (a collect is due at 32
        // entries), doc 2 between the checkpoint's first collect and its hold of the commits
        // and then collected (the 40 ticks, which touch no doc), doc 3 once it let commits go
        // on again; deleted rows wait under the default reclaim limit.
        #[cfg(feature = "testing-statement-injection")]
        "deleted_around_the_reclaims" => {
            const TICKS: &str = "UNWIND range(1, 40) AS i INSERT (:Tick {i: i})";
            db.execute("MATCH (d:Doc {n: 1}) DETACH DELETE d").unwrap();
            let in_gap = db.session();
            grafeo_common::testing::commit_hook::before_next_checkpoint_hold(move || {
                in_gap
                    .execute("MATCH (d:Doc {n: 2}) DETACH DELETE d")
                    .unwrap();
                in_gap.execute(TICKS).unwrap();
            });
            let after = db.session();
            grafeo_common::testing::commit_hook::during_next_checkpoint_write(move || {
                after
                    .execute("MATCH (d:Doc {n: 3}) DETACH DELETE d")
                    .unwrap();
            });
            db.wal_checkpoint().unwrap();
        }
        other => panic!("unknown scenario {other}"),
    }
    // Crash: no close(), no destructors.
    std::process::exit(0);
}

/// A closed and reopened index is the one the checkpoint saved, not one built from the rows:
/// the same lists for every member, the same answers.
#[test]
fn a_reopened_index_is_the_saved_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let (before, answers) = {
        let db = open(&path);
        docs(&db);
        let seen = (forms(&db), nearest(&db));
        db.close().unwrap();
        seen
    };
    assert_eq!(saved_members(&path), DOCS);
    let db = open(&path);
    assert_eq!(forms(&db), before);
    assert_eq!(nearest(&db), answers);
}

/// The oracle tells the two apart: a database built from the same rows, with the index
/// created after them, has other lists.
#[test]
fn a_build_from_the_rows_gives_other_lists() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let saved = {
        let db = open(&path);
        docs(&db);
        let saved = forms(&db);
        db.close().unwrap();
        saved
    };
    let built = built_from_the_rows();
    assert_ne!(built, saved);
    assert_eq!(built.len(), saved.len());
}

/// The WAL's writes after the checkpoint reach the restored index through replay: the
/// inserted doc is found, the moved one by its new vector, the deleted doc and the one that
/// lost its label are gone, and every link leads to a member.
#[test]
fn writes_after_the_checkpoint_reach_the_restored_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("writes_after_the_checkpoint", &path);
    let db = open(&path);
    assert_writes_reached_the_index(&db, "after a crash");
}

/// A crash at every injection point of a checkpoint that writes the section, after writes in
/// the WAL: the reopened index holds what the rows hold and every link leads to a member,
/// whichever image the crash left.
#[cfg(feature = "testing-crash-injection")]
#[test]
fn a_crash_at_every_step_of_a_checkpoint_reopens_the_whole_index() {
    // Up to the first point the checkpoint does not reach, which then completes.
    for point in 1..=LAST_SWEEP_POINT {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("docs.grafeo");
        crash_after(&format!("sweep:{point}"), &path);
        let completed = completed_file(&path).exists();
        let db = open(&path);
        assert_writes_reached_the_index(&db, &format!("crash point {point}"));
        if completed {
            return;
        }
    }
    panic!("a checkpoint crashed at each of the first {LAST_SWEEP_POINT} points: none completed");
}

/// The most crash points the sweep tries before it gives up on a checkpoint that completes.
#[cfg(feature = "testing-crash-injection")]
const LAST_SWEEP_POINT: u64 = 200;

/// The file a sweep child writes when its checkpoint completed, the crash point not reached.
#[cfg(feature = "testing-crash-injection")]
fn completed_file(path: &Path) -> PathBuf {
    path.with_extension("completed")
}

/// An index dropped and created again with another metric after the checkpoint is not
/// restored from the section: replay drops the restored one and builds the new one from the
/// rows.
#[test]
fn a_definition_changed_after_the_checkpoint_is_built_from_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("definition_changed", &path);
    let db = open(&path);
    let index = db.store().unwrap().get_vector_index("Doc", "emb").unwrap();
    assert_eq!(
        index.config().metric,
        grafeo_core::index::vector::DistanceMetric::Cosine
    );
    let forms = forms(&db);
    assert_eq!(forms.len(), usize::try_from(DOCS).unwrap());
    assert_links_whole(&forms);
}

/// The saved forms the child wrote: id and `SavedNode` debug text.
#[cfg(feature = "testing-statement-injection")]
fn written_forms(path: &Path) -> BTreeMap<u64, String> {
    std::fs::read_to_string(forms_file(path))
        .unwrap()
        .lines()
        .map(|line| {
            let (id, form) = line.split_once(' ').unwrap();
            (id.parse().unwrap(), form.to_string())
        })
        .collect()
}

/// Whether `text`, a saved form's debug text, names one of `ids`.
#[cfg(feature = "testing-statement-injection")]
fn names_any(text: &str, ids: &[u64]) -> bool {
    ids.iter().any(|id| text.contains(&format!("NodeId({id})")))
}

/// A copy of everything in `from` (a database and its WAL directory) in `to`.
#[cfg(feature = "testing-statement-injection")]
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

/// An insert a checkpoint saw while it wrote, rolled back after it, then a crash: the open
/// takes every listed node from the rows (the insert is gone, no link leads to it, every node
/// is reachable), keeps every other node with no listed neighbour as saved, and searches as
/// a scan of the rows does; the same file opened twice gives the same index; a checkpoint and
/// another open then restore that index again, not one built from the rows.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_rollback_during_a_checkpoint_leaves_no_link_to_its_insert() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("rolled_back", &path);
    assert!(restores(&path), "the open restores the saved index");
    let written = written_forms(&path);
    let listed = saved_listed(&path);
    let twin = tempfile::tempdir().unwrap();
    copy_files(dir.path(), twin.path());
    let first = {
        let db = open(&path);
        assert!(ids_of(&db, &[200]).is_empty(), "the insert rolled back");
        let docs = ids_of(&db, &(0..DOCS).collect::<Vec<_>>());
        let gone: Vec<u64> = written
            .keys()
            .copied()
            .filter(|id| !docs.contains(id))
            .collect();
        let [gone] = gone[..] else {
            panic!("the checkpoint saw the insert: {gone:?}")
        };
        assert!(
            written
                .values()
                .any(|text| text.contains(&format!("NodeId({gone})"))),
            "the saved index links to the insert"
        );
        assert!(listed.contains(&gone), "the insert is listed: {listed:?}");
        let restored = forms(&db);
        assert_links_whole(&restored);
        assert!(!restored.contains_key(&gone));
        for (id, text) in &written {
            let Some(form) = restored.get(id) else {
                continue;
            };
            let seen = format!("{form:?}");
            if !listed.contains(id) && !names_any(text, &listed) && !names_any(&seen, &listed) {
                assert_eq!(&seen, text, "node {id}, with no listed neighbour, as saved");
            }
        }
        assert_eq!(nearest(&db), exact_nearest(&db), "the searches are exact");
        assert!(nearest(&db).iter().all(|found| !found.contains(&gone)));
        let other = open(&twin.path().join("docs.grafeo"));
        assert_eq!(
            forms(&other),
            restored,
            "the same file opens to the same index"
        );
        drop(other);
        db.wal_checkpoint().unwrap();
        db.close().unwrap();
        restored
    };
    let db = open(&path);
    assert_eq!(forms(&db), first, "restored again, not built from the rows");
}

/// An insert a checkpoint saw while it wrote and that committed after it: replay inserts it,
/// so the reopened index holds it, finds it, and every link leads to a member.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn an_insert_committed_after_the_checkpoint_is_linked_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("committed", &path);
    assert!(restores(&path), "the open restores the saved index");
    let db = open(&path);
    let [inserted] = ids_of(&db, &[200])[..] else {
        panic!("doc 200 committed")
    };
    let forms = forms(&db);
    assert!(forms.contains_key(&inserted));
    assert_links_whole(&forms);
    let found = db
        .vector_search("Doc", "emb", &f32_vector(embedding(200, 0)), 2, None, None)
        .unwrap();
    assert!(found.iter().any(|(id, _)| id.as_u64() == inserted));
}

/// A doc deleted before a checkpoint while a reader held back its collect is still in the
/// index the checkpoint saves, and its row is not in the image: the reopened index holds no
/// such member, every link leads to a member, and no search returns it.
#[test]
fn a_doc_deleted_before_the_checkpoint_is_no_member_after_the_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("deleted_while_read", &path);
    assert!(restores(&path), "the open restores the saved index");
    let db = open(&path);
    assert!(ids_of(&db, &[30]).is_empty(), "doc 30 deleted");
    let saved = forms(&db);
    assert_links_whole(&saved);
    let members: Vec<u64> = saved.keys().copied().collect();
    let mut rows = ids_of(&db, &(0..DOCS).collect::<Vec<_>>());
    rows.sort_unstable();
    assert_eq!(members, rows, "the rows with the label and a vector");
    for found in nearest(&db) {
        assert!(found.iter().all(|id| rows.contains(id)), "{found:?}");
    }
    // The groups whose links to doc 30 the open dropped are written again: the next image
    // reads back whole once doc 30 is no longer listed.
    db.wal_checkpoint().unwrap();
    db.close().unwrap();
    drop(db);
    let db = open(&path);
    let again = forms(&db);
    assert_links_whole(&again);
    assert_eq!(again.keys().copied().collect::<Vec<u64>>(), rows);
}

/// `compact()` on quantized indexes past their training: the indexes in memory, and after the
/// reopen the indexes loaded from the file (so the close writes nothing), hold no deleted doc
/// as a member and no code of one, a search for a deleted doc's vector returns no deleted doc,
/// and the section counts no deleted doc.
#[test]
fn compact_leaves_no_deleted_vector_in_a_quantized_saved_index() {
    use grafeo_common::types::Value;
    use grafeo_core::index::vector::VectorIndexKind;

    // Past the training threshold of 1,000, where product quantization codes every member.
    const COUNT: u64 = 1_010;
    const QUANTIZED: [&str; 3] = ["scalar", "binary", "product"];
    let vector = |n: u64| -> Vec<f32> {
        let mut values = f32_vector(embedding(n, 0));
        values.extend(f32_vector(embedding(n, 2)));
        values
    };
    // Every quantized index of `db`: a live doc has a code but in the scalar one, which keeps none,
    // no deleted doc is a member or has a code, and a search for a deleted doc's vector returns no deleted doc.
    let no_deleted_doc = |db: &GrafeoDB, deleted: &[u64], when: &str| {
        let live = ids_of(db, &[6])[0];
        for quantization in QUANTIZED {
            let index = db
                .store()
                .unwrap()
                .get_vector_index("Doc", quantization)
                .expect("the quantized index");
            let VectorIndexKind::Quantized(quantized) = index.as_ref() else {
                panic!("{when}, {quantization}: a quantized index")
            };
            assert_eq!(
                quantized.code_of(NodeId::new(live)).is_some(),
                quantization != "scalar",
                "{when}, {quantization}: a live doc's code"
            );
            let members = quantized.hnsw().member_ids();
            for &id in deleted {
                assert!(
                    !members.contains(&NodeId::new(id)),
                    "{when}, {quantization}: deleted {id} is a member"
                );
                assert_eq!(
                    quantized.code_of(NodeId::new(id)),
                    None,
                    "{when}, {quantization}: deleted {id} has a code"
                );
            }
            for n in 1..=5 {
                let found = db
                    .vector_search("Doc", quantization, &vector(n), 5, None, None)
                    .unwrap();
                assert!(
                    found.iter().all(|(id, _)| !deleted.contains(&id.as_u64())),
                    "{when}, {quantization}: a search for doc {n} returned a deleted doc: {found:?}"
                );
            }
        }
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let deleted = {
        let mut db = open(&path);
        for quantization in QUANTIZED {
            db.create_vector_index(
                "Doc",
                quantization,
                Some(8),
                Some("euclidean"),
                None,
                None,
                Some(quantization),
            )
            .unwrap();
        }
        for n in 0..COUNT {
            let values = Value::Vector(vector(n).into());
            let params = QUANTIZED
                .iter()
                .map(|&name| (name.to_string(), values.clone()))
                .chain([("n".to_string(), Value::from(n.cast_signed()))])
                .collect();
            db.execute_with_params(
                "INSERT (:Doc {n: $n, scalar: $scalar, binary: $binary, product: $product})",
                params,
            )
            .unwrap();
        }
        db.wal_checkpoint().unwrap();
        let deleted = ids_of(&db, &[1, 2, 3, 4, 5]);
        db.execute("MATCH (d:Doc) WHERE d.n IN [1, 2, 3, 4, 5] DETACH DELETE d")
            .unwrap();
        db.compact().unwrap();
        no_deleted_doc(&db, &deleted, "after compact");
        db.close().unwrap();
        deleted
    };
    assert_eq!(saved_members(&path), 3 * (COUNT - 5));

    let before = std::fs::read(&path).unwrap();
    let db = open(&path);
    no_deleted_doc(&db, &deleted, "after the reopen");
    db.close().unwrap();
    assert!(
        std::fs::read(&path).unwrap() == before,
        "the close wrote, so the open built an index the file should have given"
    );
}

/// `compact()` collects before it checkpoints: the section it writes counts no deleted doc,
/// and the reopened index holds none.
#[test]
fn compact_leaves_no_deleted_vector_in_the_saved_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let deleted = {
        let mut db = open(&path);
        docs(&db);
        db.wal_checkpoint().unwrap();
        let deleted = ids_of(&db, &[1, 2, 3, 4, 5]);
        db.execute("MATCH (d:Doc) WHERE d.n IN [1, 2, 3, 4, 5] DETACH DELETE d")
            .unwrap();
        db.compact().unwrap();
        db.close().unwrap();
        deleted
    };
    assert_eq!(saved_members(&path), DOCS - 5);
    let db = open(&path);
    let forms = forms(&db);
    assert!(deleted.iter().all(|id| !forms.contains_key(id)));
    assert_links_whole(&forms);
}

/// A checkpoint saves no vector whose node was deleted before it (not collected yet) or between
/// its first collect and its hold of the commits, though deleted rows wait: the section
/// counts neither, so the open restores the index (no rebuild), and the delete after the hold
/// reaches it through the WAL. Every member is a live doc with whole links.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_checkpoint_saves_no_vector_deleted_before_or_between_its_reclaims() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("deleted_around_the_reclaims", &path);
    assert_eq!(
        saved_members(&path),
        DOCS - 2,
        "docs 1 and 2 are not saved; doc 3 was live at the snapshot"
    );
    assert!(restores(&path), "the open restores the saved index");
    let db = open(&path);
    let mut live = ids_of(&db, &(0..DOCS).collect::<Vec<_>>());
    live.sort_unstable();
    assert_eq!(live.len(), usize::try_from(DOCS).unwrap() - 3);
    let forms = forms(&db);
    assert_eq!(forms.keys().copied().collect::<Vec<_>>(), live);
    assert_links_whole(&forms);
}

/// A checkpoint that fails while it writes the image drops the image it followed, so the next
/// one writes every piece; the open restores that index, every member with the lists it had.
/// The failure is the first one at a checkpoint step (a WAL failure before it stops the WAL).
#[cfg(feature = "testing-crash-injection")]
#[test]
fn after_a_failed_checkpoint_the_next_one_reopens_as_saved() {
    use grafeo_common::testing::crash::{fired_failure, with_failure_at};
    for count in 1.. {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("docs.grafeo");
        let db = open(&path);
        docs(&db);
        db.wal_checkpoint().unwrap();
        write_after_the_checkpoint(&db);
        // Doc 30's delete collected: the live index then holds what a reopen restores.
        db.gc();
        let failed = with_failure_at(count, || db.wal_checkpoint());
        match fired_failure() {
            Some(point) if point.starts_with("checkpoint:") => {
                assert!(
                    failed.is_err(),
                    "the failure at {point} fails the checkpoint"
                );
            }
            Some(_) => continue,
            None => panic!("no failure at a checkpoint step"),
        }
        db.wal_checkpoint().unwrap();
        let before = forms(&db);
        db.close().unwrap();
        let db = open(&path);
        assert_eq!(forms(&db), before);
        assert_writes_reached_the_index(&db, "after a failed checkpoint");
        return;
    }
}

/// A vector set while a checkpoint wrote and rolled back after it: the saved index holds the
/// new vector's place, the rows the old vector, so the open takes the node again from the
/// rows and the index holds the old vector.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_vector_set_and_rolled_back_during_a_checkpoint_is_taken_from_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    crash_after("set_rolled_back", &path);
    assert!(restores(&path), "the open restores the saved index");
    let db = open(&path);
    let [id] = ids_of(&db, &[5])[..] else {
        panic!("doc 5")
    };
    let index = db.store().unwrap().get_vector_index("Doc", "emb").unwrap();
    let id = NodeId::new(id);
    assert!(index.hnsw().holds_vector(id, &f32_vector(embedding(5, 1))));
    assert!(!index.hnsw().holds_vector(id, &f32_vector(embedding(5, 2))));
    assert_links_whole(&forms(&db));
}

/// Checkpoints the file at `path` again, the `VectorStore` section's metadata changed by
/// `change`.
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

/// The forms of `:Doc(emb)` built from the rows `docs` leaves, in row order, as an open
/// builds an index it cannot restore.
fn built_from_the_rows() -> BTreeMap<u64, SavedNode> {
    let built = GrafeoDB::new_in_memory();
    for n in 0..DOCS {
        let round = u64::from(n < 10);
        built
            .execute(&format!(
                "INSERT (:Doc {{n: {n}, emb: {}}})",
                vector_text(embedding(n, round))
            ))
            .unwrap();
    }
    built
        .execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 4 METRIC 'euclidean'")
        .unwrap();
    forms(&built)
}

/// A closed database whose `VectorStore` metadata `change` alters, reopened: the forms it
/// had before the close and the forms after the reopen.
fn reopened_after(
    change: impl FnOnce(&mut SavedMeta),
) -> (BTreeMap<u64, SavedNode>, BTreeMap<u64, SavedNode>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    let saved = {
        let db = open(&path);
        docs(&db);
        let saved = forms(&db);
        db.close().unwrap();
        saved
    };
    rewrite_vector_meta(&path, change);
    let db = open(&path);
    (saved, forms(&db))
}

/// A `VectorStore` section of another epoch than the LPG section is not used: the index is
/// built from the rows.
#[test]
fn a_saved_index_of_another_epoch_is_built_from_the_rows() {
    let (saved, reopened) = reopened_after(|meta| meta.epoch += 1);
    assert_ne!(reopened, saved);
    assert_eq!(reopened, built_from_the_rows());
}

/// A saved index whose definition is not the catalog's is not used: the index is built from
/// the rows, whichever of the metric, `M`, `ef_construction` or quantization differs.
#[test]
fn a_saved_index_of_another_definition_is_built_from_the_rows() {
    let changes: [(&str, fn(&mut IndexKindRecord)); 4] = [
        ("metric", |record| {
            if let IndexKindRecord::Vector { metric, .. } = record {
                *metric = DistanceMetricRecord::Cosine;
            }
        }),
        ("M", |record| {
            if let IndexKindRecord::Vector { m, .. } = record {
                *m += 1;
            }
        }),
        ("ef_construction", |record| {
            if let IndexKindRecord::Vector {
                ef_construction, ..
            } = record
            {
                *ef_construction += 1;
            }
        }),
        ("quantization", |record| {
            if let IndexKindRecord::Vector { quantization, .. } = record {
                *quantization = QuantizationRecord::Scalar;
            }
        }),
    ];
    let built = built_from_the_rows();
    for (field, change) in changes {
        let (saved, reopened) = reopened_after(|meta| {
            let SavedDefinition::Index(record) = &mut meta.indexes[0].definition;
            let before = record.clone();
            change(record);
            assert_ne!(*record, before, "{field}: the saved definition changed");
        });
        assert_ne!(reopened, saved, "{field}: not the saved index");
        assert_eq!(reopened, built, "{field}: built from the rows");
    }
}

/// A file whose section lists up to 2 in 9 of its index's members opens with the index
/// restored, one that lists more with the index built from the rows. Of two checkpoints whose
/// windows set one vector apart, one is just below the share and one just above, and each
/// opens with every link leading to a member, every member reachable, the new vectors held,
/// the searches exact, and the same index as a copy of the file; after a checkpoint and a
/// reopen as well.
#[cfg(feature = "testing-statement-injection")]
#[test]
fn a_file_just_below_and_just_above_the_listed_share_opens_whole() {
    let window = |count: u64| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("docs.grafeo");
        crash_after(&format!("set_window:{count}"), &path);
        (dir, path)
    };
    let above = (1..=DOCS)
        .find(|&count| !restores(&window(count).1))
        .expect("a window past the share");
    assert!(above > 1, "a window below the share sets some vector");
    for (count, restored) in [(above - 1, true), (above, false)] {
        let (dir, path) = window(count);
        assert_eq!(restores(&path), restored, "{count} set");
        let twin = tempfile::tempdir().unwrap();
        copy_files(dir.path(), twin.path());
        let db = open(&path);
        let opened = forms(&db);
        assert_links_whole(&opened);
        let index = db.store().unwrap().get_vector_index("Doc", "emb").unwrap();
        for n in 0..count {
            let [id] = ids_of(&db, &[n])[..] else {
                panic!("doc {n}")
            };
            assert!(
                index
                    .hnsw()
                    .holds_vector(NodeId::new(id), &f32_vector(embedding(n, 3))),
                "doc {n} holds its new vector ({count} set)"
            );
        }
        assert_eq!(nearest(&db), exact_nearest(&db), "{count} set");
        let other = open(&twin.path().join("docs.grafeo"));
        assert_eq!(
            forms(&other),
            opened,
            "a copy opens to the same index ({count} set)"
        );
        drop(other);
        db.wal_checkpoint().unwrap();
        db.close().unwrap();
        drop(db);
        let db = open(&path);
        assert_links_whole(&forms(&db));
        assert_eq!(nearest(&db), exact_nearest(&db), "{count} set, reopened");
    }
}
