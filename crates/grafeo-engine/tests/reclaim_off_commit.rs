//! Reclaiming deleted rows off the commit path (#660). A commit stamps its deletes; the rows
//! wait, and are reclaimed past `Config::with_reclaim_limit` (a sixteenth of the memory budget,
//! 4 to 64 MiB, by default) at the commit, past half of it on the checkpoint thread or, without
//! one, a slice at a commit, at every checkpoint and on `gc()` and `compact()`.
//! Results never depend on when that happens: the oracle is the same workload with
//! `with_reclaim_limit(0)`, which reclaims at every collect as 0.6.2 did.
//!
//! The counters and the held rows are read through the `testing-reclaim` hooks.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main reclaim_off_commit::
//! ```

#![cfg(all(feature = "gql", feature = "cypher", feature = "sql-pgq"))]

use std::collections::HashMap;

use grafeo_common::types::Value;
use grafeo_engine::config::ReclaimLimit;
use grafeo_engine::{Config, GrafeoDB, Session};

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;
const GIB: usize = 1024 * MIB;

const NAMES: [&str; 8] = [
    "Alix", "Gus", "Vincent", "Jules", "Mia", "Butch", "Django", "Beatrix",
];
const CITIES: [&str; 4] = ["Amsterdam", "Utrecht", "Lyon", "Ghent"];

/// A small xorshift generator: the workload is the same on every run and in both arms.
struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % bound as u64).unwrap()
    }
}

fn name(i: usize) -> String {
    format!("{} {i}", NAMES[i % NAMES.len()])
}

fn params(pairs: &[(&str, Value)]) -> HashMap<String, Value> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_string(), value.clone()))
        .collect()
}

/// `count` people with a city, an age, a bio and a 2-value embedding, each knowing the next
/// three; a property index on the city, a text index on the bio, a vector index.
fn people(config: Config, count: usize) -> GrafeoDB {
    let db = GrafeoDB::with_config(config).unwrap();
    for i in 0..count {
        let bio = if i % 3 == 0 {
            "rides along canals"
        } else {
            "reads by the river"
        };
        // A point on the unit circle, by the person's place.
        let turn = f32::from(u16::try_from(i).unwrap()) / f32::from(u16::try_from(count).unwrap());
        let emb = vec![turn.cos(), turn.sin()];
        db.execute_with_params(
            "INSERT (:Person {i: $i, name: $name, city: $city, age: $age, bio: $bio, emb: $emb})",
            params(&[
                ("i", Value::Int64(i64::try_from(i).unwrap())),
                ("name", Value::from(name(i).as_str())),
                ("city", Value::from(CITIES[i % CITIES.len()])),
                ("age", Value::Int64(i64::try_from(20 + i % 60).unwrap())),
                ("bio", Value::from(bio)),
                ("emb", Value::Vector(emb.into())),
            ]),
        )
        .unwrap();
    }
    db.execute(&format!(
        "MATCH (a:Person), (b:Person) \
         WHERE b.i IN [(a.i + 1) % {count}, (a.i + 2) % {count}, (a.i + 3) % {count}] \
         INSERT (a)-[:KNOWS]->(b)"
    ))
    .unwrap();
    db.create_property_index("city").unwrap();
    db.create_text_index("Person", "bio").unwrap();
    db.create_vector_index("Person", "emb", Some(2), Some("cosine"), None, None, None)
        .unwrap();
    db
}

/// Every exact read the design lists, as sorted text: point and label scans, expands out, in
/// and both, degrees, counts, a property index lookup, ranges, Cypher and SQL/PGQ forms.
const READS: [(&str, &str); 10] = [
    ("gql", "MATCH (p:Person) RETURN p.name AS n"),
    ("gql", "MATCH (p:Person) RETURN count(p) AS c"),
    (
        "gql",
        "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS a, b.name AS b",
    ),
    (
        "gql",
        "MATCH (a:Person)<-[:KNOWS]-(b) RETURN a.name AS a, b.name AS b",
    ),
    (
        "gql",
        "MATCH (a:Person)-[:KNOWS]-(b) RETURN a.name AS a, count(b) AS d",
    ),
    (
        "gql",
        "MATCH (p:Person {city: 'Amsterdam'}) RETURN p.name AS n",
    ),
    (
        "gql",
        "MATCH (p:Person) WHERE p.age >= 30 AND p.age < 50 RETURN p.name AS n",
    ),
    (
        "gql",
        "MATCH (p:Person {name: 'Gus 1'})-[:KNOWS]->(q) RETURN q.name AS n",
    ),
    (
        "cypher",
        "MATCH (a:Person)-[:KNOWS]->(b) RETURN a.name AS a, b.city AS c",
    ),
    (
        "sql",
        "SELECT * FROM GRAPH_TABLE (MATCH (a:Person)-[:KNOWS]->(b:Person) \
         COLUMNS (a.name AS a, b.name AS b))",
    ),
];

fn sorted(result: grafeo_engine::database::QueryResult) -> Vec<String> {
    let mut rows: Vec<String> = result.rows().iter().map(|row| format!("{row:?}")).collect();
    rows.sort();
    rows
}

/// The reads of [`READS`] through `session`.
fn reads(session: &Session) -> Vec<Vec<String>> {
    READS
        .iter()
        .map(|(language, query)| {
            let result = match *language {
                "cypher" => session.execute_cypher(query),
                "sql" => session.execute_sql(query),
                _ => session.execute(query),
            };
            sorted(result.unwrap_or_else(|e| panic!("{query}: {e}")))
        })
        .collect()
}

/// The text hits (owners and score bits) and the exhaustive vector hits (owners).
fn searches(db: &GrafeoDB) -> (Vec<(String, u64)>, Vec<String>) {
    let owner = |node| {
        db.execute(&format!(
            "MATCH (p) WHERE id(p) = {} RETURN p.name AS n",
            node
        ))
        .unwrap()
        .rows()[0][0]
            .clone()
    };
    let text = db
        .text_search("Person", "bio", "canals", 1_000, None)
        .unwrap()
        .into_iter()
        .map(|(node, score)| (format!("{:?}", owner(node.as_u64())), score.to_bits()))
        .collect();
    let mut vector: Vec<String> = db
        .vector_search("Person", "emb", &[1.0, 0.0], 1_000, None, None)
        .unwrap()
        .into_iter()
        .map(|(node, _)| format!("{:?}", owner(node.as_u64())))
        .collect();
    vector.sort();
    (text, vector)
}

/// One step of the workload on `db`.
fn step(db: &GrafeoDB, random: &mut Random, count: usize, next: &mut usize) {
    let pick = random.below(count);
    match random.below(5) {
        0 => {
            db.execute_with_params(
                "MATCH (p:Person {name: $n}) DETACH DELETE p",
                params(&[("n", Value::from(name(pick).as_str()))]),
            )
            .unwrap();
        }
        1 => {
            db.execute_with_params(
                "MATCH (p:Person {name: $n})-[k:KNOWS]->() WITH k LIMIT 1 DELETE k",
                params(&[("n", Value::from(name(pick).as_str()))]),
            )
            .unwrap();
        }
        2 => {
            db.execute_with_params(
                "MATCH (p:Person {name: $n}) SET p.age = p.age + 1",
                params(&[("n", Value::from(name(pick).as_str()))]),
            )
            .unwrap();
        }
        3 => {
            let fresh = *next;
            *next += 1;
            db.execute_with_params(
                "MATCH (b:Person {name: $b}) \
                 INSERT (:Person {name: $n, city: 'Ghent', age: 41, bio: 'canals at night', \
                 emb: $emb})-[:KNOWS]->(b)",
                params(&[
                    ("n", Value::from(name(fresh).as_str())),
                    ("b", Value::from(name(pick).as_str())),
                    ("emb", Value::Vector(vec![0.6_f32, 0.8].into())),
                ]),
            )
            .unwrap();
        }
        _ => {
            db.execute_with_params(
                "MATCH (p:Person {name: $n}) DETACH DELETE p",
                params(&[("n", Value::from(name((pick + 7) % count).as_str()))]),
            )
            .unwrap();
        }
    }
}

/// Statement 1: the same workload, with the default bound (the rows wait) and with a bound of
/// 0 (reclaimed at every collect), reads alike after every step, through readers that hold
/// older snapshots for 30 rounds (collects run between them), and after `gc()`; text search
/// scores included, vector search as an exhaustive set.
#[test]
fn results_do_not_depend_on_when_reclamation_runs() {
    let (_, waited) = reads_as_with_no_bound(Config::in_memory());
    assert!(waited > 0, "rows wait under the default bound");
}

/// The same under a bound the workload passes half of, so commits take slices between the
/// steps, under the readers that hold older snapshots too.
#[cfg(feature = "testing-reclaim")]
#[test]
fn results_do_not_depend_on_the_slices_commits_take() {
    let (db, _) = reads_as_with_no_bound(Config::in_memory().with_reclaim_limit(16 * KIB));
    let counts = db.reclaim_counts();
    assert!(counts.task > 2, "commits took slices: {counts:?}");
}

/// Runs the workload on a database with `config` and on one that reclaims at every collect,
/// which read alike all along and after a `gc()`; returns the first, and the rows that waited
/// in it before its `gc()`.
fn reads_as_with_no_bound(config: Config) -> (GrafeoDB, usize) {
    const PEOPLE: usize = 120;
    let waiting = people(config, PEOPLE);
    let eager = people(Config::in_memory().with_reclaim_limit(0), PEOPLE);
    let (mut random_a, mut random_b) = (Random(0x05EE_D660), Random(0x05EE_D660));
    let (mut next_a, mut next_b) = (PEOPLE, PEOPLE);
    let mut held: Vec<(usize, Session, Session)> = Vec::new();
    for round in 0..300 {
        step(&waiting, &mut random_a, PEOPLE, &mut next_a);
        step(&eager, &mut random_b, PEOPLE, &mut next_b);
        if round % 60 == 0 {
            // A reader that keeps this snapshot for 30 rounds.
            let (mut a, mut b) = (waiting.session(), eager.session());
            a.begin_transaction().unwrap();
            b.begin_transaction().unwrap();
            assert_eq!(reads(&a), reads(&b), "round {round}: at its begin");
            held.push((round, a, b));
        }
        if round % 60 == 30 {
            for (begun, mut a, mut b) in held.drain(..) {
                assert_eq!(
                    reads(&a),
                    reads(&b),
                    "round {round}: reader of round {begun}"
                );
                a.commit().unwrap();
                b.commit().unwrap();
            }
        }
        if round % 10 == 0 {
            assert_eq!(
                reads(&waiting.session()),
                reads(&eager.session()),
                "round {round}"
            );
            for (begun, a, b) in &held {
                assert_eq!(reads(a), reads(b), "round {round}: reader of round {begun}");
            }
            assert_eq!(
                searches(&waiting),
                searches(&eager),
                "round {round}: search"
            );
        }
    }
    let waited = waiting.memory_usage().store.reclaimable_rows;
    waiting.gc();
    eager.gc();
    assert_eq!(waiting.memory_usage().store.reclaimable_rows, 0);
    assert_eq!(
        reads(&waiting.session()),
        reads(&eager.session()),
        "after gc"
    );
    assert_eq!(searches(&waiting), searches(&eager), "after gc: search");
    (waiting, waited)
}

/// Statement 3: the default is a sixteenth of the budget, from 4 to 64 MiB; an explicit bound
/// is never above the budget; 0 is kept. Read back through the report.
#[test]
fn the_reclaim_limit_follows_its_default_and_setting() {
    assert_eq!(Config::in_memory().reclaim_limit(), ReclaimLimit::Default);
    assert_eq!(
        Config::in_memory()
            .with_reclaim_limit(8 * MIB)
            .reclaim_limit(),
        ReclaimLimit::Bytes(8 * MIB)
    );
    for (case, config, bound) in [
        (
            "a sixteenth of 768 MiB",
            Config::in_memory().with_memory_limit(768 * MIB),
            48 * MIB,
        ),
        (
            "a sixteenth of 64 MiB",
            Config::in_memory().with_memory_limit(64 * MIB),
            4 * MIB,
        ),
        (
            "the floor under 16 MiB",
            Config::in_memory().with_memory_limit(16 * MIB),
            4 * MIB,
        ),
        (
            "the cap over 4 GiB",
            Config::in_memory().with_memory_limit(4 * GIB),
            64 * MIB,
        ),
        (
            "an explicit 8 MiB",
            Config::in_memory()
                .with_memory_limit(GIB)
                .with_reclaim_limit(8 * MIB),
            8 * MIB,
        ),
        (
            "an explicit bound above the budget",
            Config::in_memory()
                .with_memory_limit(32 * MIB)
                .with_reclaim_limit(GIB),
            32 * MIB,
        ),
        (
            "0: at every collect",
            Config::in_memory().with_reclaim_limit(0),
            0,
        ),
    ] {
        let db = GrafeoDB::with_config(config).unwrap();
        assert_eq!(db.memory_usage().reclaim_limit_bytes, bound, "{case}");
    }
}

/// Statement 5: deleting people with ten edges each, one autocommit statement at a time, keeps
/// the waiting estimate under the bound after every statement, and what a `gc()` frees with
/// more than a third of the bound waiting is at most the bound plus one grant step; at a
/// 64 MiB limit and at the detected default.
///
/// Each person's bio is sized so that the deletes free three times the bound: were nothing
/// reclaimed for the bound, the estimate would pass it. An adjacency merge reclaims too, but
/// only once half the edges are gone, so it cannot hide that.
#[test]
fn deleted_rows_stay_under_the_bound() {
    const PEOPLE: usize = 4_000;
    for config in [
        Config::in_memory().with_memory_limit(64 * MIB),
        Config::in_memory(),
    ] {
        let db = GrafeoDB::with_config(config).unwrap();
        let bound = db.memory_usage().reclaim_limit_bytes;
        let pad = Value::from("b".repeat(3 * bound / PEOPLE).as_str());
        for from in (0..PEOPLE).step_by(500) {
            db.execute_with_params(
                &format!(
                    "UNWIND range({from}, {}) AS i INSERT \
                     (:Person {{name: 'Person ' || toString(i), i: i, bio: $pad || toString(i)}})",
                    from + 499
                ),
                params(&[("pad", pad.clone())]),
            )
            .unwrap();
        }
        db.create_property_index("name").unwrap();
        db.create_property_index("i").unwrap();
        db.execute(&format!(
            "MATCH (a:Person) UNWIND range(1, 10) AS step \
             MATCH (b:Person {{i: (a.i + step) % {PEOPLE}}}) INSERT (a)-[:KNOWS]->(b)"
        ))
        .unwrap();
        // The grant step: a 64th of the budget, at most 1 MiB; 1 MiB for both budgets here.
        let step = MIB;
        let mut freed = None;
        for i in 0..PEOPLE {
            db.execute_with_params(
                "MATCH (p:Person {name: $n}) DETACH DELETE p",
                params(&[("n", Value::from(format!("Person {i}").as_str()))]),
            )
            .unwrap();
            let usage = db.memory_usage();
            let waiting = usage.store.reclaimable_bytes;
            assert!(
                waiting <= bound,
                "statement {i}: {waiting} bytes wait, over the bound of {bound}"
            );
            // In the second half, so the first half runs up to the bound without a `gc()`.
            if freed.is_none() && i > PEOPLE / 2 && waiting > bound / 3 {
                db.gc();
                freed = Some(
                    usage
                        .total_bytes
                        .saturating_sub(db.memory_usage().total_bytes),
                );
            }
        }
        let freed = freed.expect("more than a third of the bound waits in the second half");
        assert!(
            freed <= bound + step,
            "gc() freed {freed} bytes, over the bound {bound} and a step {step}"
        );
    }
}

/// Statements 7 and 8: a checkpoint, `gc()` and `compact()` reclaim every waiting row; the
/// file and a fresh open hold none.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn checkpoints_and_explicit_calls_reclaim_every_waiting_row() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.grafeo");
    let db = people(Config::persistent(&path), 60);
    db.execute("MATCH (p:Person) WHERE p.age < 40 DETACH DELETE p")
        .unwrap();
    let live = reads(&db.session());
    assert!(db.memory_usage().store.reclaimable_rows > 0, "rows wait");
    db.wal_checkpoint().unwrap();
    assert_eq!(
        db.memory_usage().store.reclaimable_rows,
        0,
        "the checkpoint"
    );
    db.execute("MATCH (p:Person) WHERE p.age >= 70 DETACH DELETE p")
        .unwrap();
    let live_after = reads(&db.session());
    db.close().unwrap();
    drop(db);
    let mut reopened = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    assert_eq!(
        reopened.memory_usage().store.reclaimable_rows,
        0,
        "a fresh open"
    );
    assert_eq!(reads(&reopened.session()), live_after);
    assert_ne!(live, live_after);
    reopened
        .execute("MATCH (p:Person) WHERE p.age = 50 DETACH DELETE p")
        .unwrap();
    reopened.compact().unwrap();
    assert_eq!(reopened.memory_usage().store.reclaimable_rows, 0, "compact");
    reopened
        .execute("MATCH (p:Person) WHERE p.age = 51 DETACH DELETE p")
        .unwrap();
    reopened.gc();
    assert_eq!(reopened.memory_usage().store.reclaimable_rows, 0, "gc");
}

/// Statement 7: with rows waiting under a large bound and the last deletes not collected yet
/// (fewer than 32 entries since the last collect), a checkpoint writes an image no chunk of
/// which holds a deleted name; a reopen reads the live people alone. The checkpoint runs in a
/// child that exits without `close()`, whose own checkpoint would collect as well.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn a_checkpoint_writes_no_deleted_row_to_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pied-piper.grafeo");
    let status = grafeo_common::testing::child_process::run(
        grafeo_common::child_test!("checkpoint_child").env(CHECKPOINT_PATH_VAR, &path),
    )
    .unwrap();
    assert!(status.success(), "the child failed");
    let chunks = active_chunks(&path);
    let holds = |needle: &[u8]| {
        chunks
            .iter()
            .any(|chunk| chunk.windows(needle.len()).any(|window| window == needle))
    };
    assert!(holds(b"Erlich Bachman"), "a live name is in a chunk");
    assert!(!holds(b"Russ Hanneman"), "no deleted name is in a chunk");
    let reopened = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
    assert_eq!(
        sorted(
            reopened
                .execute("MATCH (p:Person) RETURN p.name AS n")
                .unwrap()
        ),
        vec![format!("{:?}", vec![Value::from("Erlich Bachman")])]
    );
}

#[cfg(all(feature = "wal", feature = "grafeo-file"))]
const CHECKPOINT_PATH_VAR: &str = "GRAFEO_RECLAIM_CHECKPOINT_PATH";

/// The chunks of every section of the active image of the file at `path`, as read: the file
/// keeps the chunks of the image before it, which a checkpoint no longer writes.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
fn active_chunks(path: &std::path::Path) -> Vec<bytes::Bytes> {
    use grafeo_common::storage::SectionType;

    let manager = grafeo_storage::file::GrafeoFileManager::open(path, None).unwrap();
    let chunks = manager
        .read_image(|image| {
            let mut chunks = Vec::new();
            for section in [
                SectionType::Catalog,
                SectionType::LpgStore,
                SectionType::TimeIndex,
                SectionType::VectorStore,
                SectionType::TextIndex,
                SectionType::PropertyIndex,
            ] {
                if let Some(source) = image.section_source(section) {
                    for index in 0..source.chunks().len() {
                        chunks.push(source.fetch(index)?);
                    }
                }
            }
            Ok(chunks)
        })
        .unwrap();
    manager.close().unwrap();
    chunks
}

/// Child-process entry for the test above; a no-op when run directly.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn checkpoint_child() {
    let Some(path) = std::env::var_os(CHECKPOINT_PATH_VAR) else {
        return;
    };
    let db = GrafeoDB::with_config(
        Config::persistent(std::path::Path::new(&path)).with_reclaim_limit(64 * MIB),
    )
    .unwrap();
    let hanneman = |i: usize| format!("Russ Hanneman {i}");
    db.execute("INSERT (:Person {name: 'Erlich Bachman'})")
        .unwrap();
    for i in 0..40 {
        db.execute_with_params(
            "INSERT (:Person {name: $n})",
            params(&[("n", Value::from(hanneman(i).as_str()))]),
        )
        .unwrap();
    }
    db.wal_checkpoint().unwrap();
    for i in 0..40 {
        db.execute_with_params(
            "MATCH (p:Person {name: $n}) DELETE p",
            params(&[("n", Value::from(hanneman(i).as_str()))]),
        )
        .unwrap();
    }
    // A collect ran at the 32nd delete; the last 8 are not collected yet.
    assert_eq!(
        db.memory_usage().store.reclaimable_rows,
        32,
        "the collected rows wait"
    );
    db.wal_checkpoint().unwrap();
    assert_eq!(
        db.memory_usage().store.reclaimable_rows,
        0,
        "the checkpoint reclaimed"
    );
    // Exit without closing, as a crash does.
    std::process::exit(0);
}

/// Statement 10: with history kept, a read at an epoch before the delete returns the deleted
/// people before and after reclamation, a checkpoint and a reopen.
#[cfg(all(feature = "wal", feature = "grafeo-file"))]
#[test]
fn history_before_a_delete_survives_reclamation() {
    use grafeo_engine::config::HistoryRetention;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let config = || {
        Config::persistent(&path).with_history_retention(HistoryRetention::Duration(
            std::time::Duration::from_secs(3_600),
        ))
    };
    let db = people(config(), 30);
    let before = db.current_epoch();
    let then = |db: &GrafeoDB| {
        sorted(
            db.execute_at_epoch("MATCH (p:Person) RETURN p.name AS n", before)
                .unwrap(),
        )
    };
    let all = then(&db);
    db.execute("MATCH (p:Person) WHERE p.age < 35 DETACH DELETE p")
        .unwrap();
    assert_eq!(then(&db), all, "rows waiting");
    db.gc();
    assert_eq!(then(&db), all, "after gc");
    db.wal_checkpoint().unwrap();
    assert_eq!(then(&db), all, "after a checkpoint");
    db.close().unwrap();
    drop(db);
    let reopened = GrafeoDB::with_config(config()).unwrap();
    assert_eq!(then(&reopened), all, "after a reopen");
}

#[cfg(feature = "testing-reclaim")]
mod triggers {
    use std::sync::Arc;

    use super::*;

    /// Deletes the first `count` people in one statement.
    fn delete_first(db: &GrafeoDB, count: usize) {
        db.execute(&format!(
            "MATCH (p:Person) WHERE p.i < {count} DETACH DELETE p"
        ))
        .unwrap();
    }

    /// Statement 4: a statement whose deletes pass a 64 KiB bound reclaims every row inline.
    /// Under a large bound the same deletes wait, so nothing but the bound reclaims them.
    #[test]
    fn past_the_bound_the_commit_reclaims_inline() {
        let waits = people(Config::in_memory().with_reclaim_limit(64 * MIB), 400);
        delete_first(&waits, 300);
        let waiting = waits.memory_usage().store.reclaimable_bytes;
        assert!(waiting > 64 * KIB, "{waiting} bytes wait");
        assert_eq!(waits.reclaim_counts().bound, 0, "no merge is due");

        let db = people(Config::in_memory().with_reclaim_limit(64 * KIB), 400);
        delete_first(&db, 300);
        assert_eq!(db.memory_usage().store.reclaimable_rows, 0);
        let counts = db.reclaim_counts();
        assert_eq!((counts.bound, counts.task), (1, 0));
    }

    /// The checkpoints a configuration change writes (change capture turned on, a history
    /// retention stored) reclaim the waiting rows first, as every checkpoint does.
    #[cfg(all(feature = "cdc", feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn a_configuration_checkpoint_reclaims_every_waiting_row() {
        use grafeo_engine::HistoryRetention;

        let dir = tempfile::tempdir().unwrap();
        let db = people(
            Config::persistent(dir.path().join("config.grafeo")).with_reclaim_limit(64 * MIB),
            120,
        );
        let changes: [(&str, &dyn Fn(&GrafeoDB)); 2] = [
            ("change capture", &|db| db.set_cdc(true).unwrap()),
            ("history retention", &|db| {
                db.set_stored_config(
                    &Config::in_memory().with_history_retention(HistoryRetention::Off),
                )
                .unwrap();
            }),
        ];
        for (age, (what, change)) in [30, 50].into_iter().zip(changes) {
            db.execute(&format!(
                "MATCH (p:Person) WHERE p.age >= {age} AND p.age < {} DETACH DELETE p",
                age + 20
            ))
            .unwrap();
            assert!(
                db.memory_usage().store.reclaimable_rows > 0,
                "{what}: rows wait"
            );
            let before = db.reclaim_counts().checkpoint;
            change(&db);
            assert_eq!(db.memory_usage().store.reclaimable_rows, 0, "{what}");
            assert!(db.reclaim_counts().checkpoint > before, "{what}: reclaimed");
        }
    }

    /// A consumer at the operators' priority that counts the times the eviction cycle asks it
    /// to free memory, and frees nothing.
    struct OperatorProbe(std::sync::atomic::AtomicUsize);

    impl grafeo_common::memory::buffer::MemoryConsumer for OperatorProbe {
        fn name(&self) -> &str {
            "test:operator-probe"
        }

        fn memory_usage(&self) -> usize {
            GIB
        }

        fn eviction_priority(&self) -> u8 {
            grafeo_common::memory::buffer::priorities::EXECUTION_BUFFERS
        }

        fn region(&self) -> grafeo_common::memory::buffer::MemoryRegion {
            grafeo_common::memory::buffer::MemoryRegion::ExecutionBuffers
        }

        fn evict(&self, _target_bytes: usize) -> usize {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            0
        }

        fn can_evict(&self) -> bool {
            true
        }

        fn current_tier(&self) -> grafeo_common::memory::buffer::StorageTier {
            grafeo_common::memory::buffer::StorageTier::InMemory
        }
    }

    /// Statement 6: under memory pressure, waiting rows go first. A write they make room for
    /// succeeds, and no operator is asked to free memory for it; one larger than everything is
    /// refused and changes nothing.
    #[test]
    fn under_pressure_waiting_rows_go_first() {
        use grafeo_common::utils::error::ErrorCode;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // A quarter of the store stays under half this bound: no commit takes a slice.
        let db = GrafeoDB::with_config(
            Config::in_memory()
                .with_memory_limit(16 * MIB)
                .with_reclaim_limit(16 * MIB),
        )
        .unwrap();
        let batch = |round: usize| {
            format!(
                "UNWIND range(1, 500) AS i INSERT (:Fill {{round: {round}, text: '{}'}})",
                "x".repeat(400)
            )
        };
        let mut round = 0;
        let refused = loop {
            match db.execute(&batch(round)) {
                Ok(_) => round += 1,
                Err(error) => break error,
            }
            assert!(round < 10_000, "the limit never bound");
        };
        assert_eq!(refused.error_code(), ErrorCode::StorageFull, "{refused}");
        // A quarter of the rounds deleted: they wait, under half the bound, and hold more
        // than twice a round, so the first pass of the eviction cycle frees enough.
        db.execute(&format!(
            "MATCH (f:Fill) WHERE f.round < {} DELETE f",
            round / 4
        ))
        .unwrap();
        assert!(db.memory_usage().store.reclaimable_rows > 0, "rows wait");
        let probe = Arc::new(OperatorProbe(AtomicUsize::new(0)));
        db.buffer_manager().register_consumer(
            Arc::clone(&probe) as Arc<dyn grafeo_common::memory::buffer::MemoryConsumer>
        );
        let counts = db.reclaim_counts();
        assert_eq!((counts.task, counts.bound), (0, 0), "nothing reclaimed yet");
        let pressure = counts.pressure;
        db.execute(&batch(round)).expect("reclamation made room");
        assert!(
            db.reclaim_counts().pressure > pressure,
            "the pressure path ran"
        );
        assert_eq!(probe.0.load(Ordering::Relaxed), 0, "no operator was asked");
        let count = |db: &GrafeoDB| {
            db.execute("MATCH (f:Fill) RETURN count(f) AS c")
                .unwrap()
                .rows()[0][0]
                .clone()
        };
        let held = count(&db);
        let huge = format!(
            "UNWIND range(1, 100000) AS i INSERT (:Fill {{text: '{}'}})",
            "x".repeat(400)
        );
        let error = db.execute(&huge).expect_err("larger than all room");
        assert_eq!(error.error_code(), ErrorCode::StorageFull, "{error}");
        assert_eq!(count(&db), held, "the refused write changed nothing");
    }

    /// Past half the bound the commit itself takes a slice of the waiting rows, before a write
    /// needs the room: the refused batch then succeeds with no reclamation under pressure.
    #[test]
    fn a_commit_past_half_frees_a_slice_before_pressure_needs_it() {
        use grafeo_common::utils::error::ErrorCode;

        // A quarter of the store is past half this bound, and under it.
        let db = GrafeoDB::with_config(
            Config::in_memory()
                .with_memory_limit(16 * MIB)
                .with_reclaim_limit(6 * MIB),
        )
        .unwrap();
        let batch = |round: usize| {
            format!(
                "UNWIND range(1, 500) AS i INSERT (:Fill {{round: {round}, text: '{}'}})",
                "x".repeat(400)
            )
        };
        let mut round = 0;
        let refused = loop {
            match db.execute(&batch(round)) {
                Ok(_) => round += 1,
                Err(error) => break error,
            }
            assert!(round < 10_000, "the limit never bound");
        };
        assert_eq!(refused.error_code(), ErrorCode::StorageFull, "{refused}");
        db.execute(&format!(
            "MATCH (f:Fill) WHERE f.round < {} DELETE f",
            round / 4
        ))
        .unwrap();
        let counts = db.reclaim_counts();
        assert_eq!((counts.task, counts.bound), (1, 0), "one slice");
        let deleted = round / 4 * 500;
        assert_eq!(
            db.memory_usage().store.reclaimable_rows,
            deleted.saturating_sub(SLICE),
            "of {deleted} rows"
        );
        db.execute(&batch(round)).unwrap();
        assert_eq!(
            db.reclaim_counts().pressure,
            0,
            "no reclamation under pressure"
        );
    }

    /// The rows a commit reclaims past half the bound, at most.
    const SLICE: usize = 4_096;

    /// Counts the times the store wakes the checkpoint thread for a reclamation: a slice at a
    /// commit and that thread's reclamation both count as `task`.
    fn counting_wakes(db: &GrafeoDB) -> impl Fn() -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let wakes = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&wakes);
        db.set_reclaim_wake_hook(Some(Arc::new(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        })));
        move || wakes.load(Ordering::SeqCst)
    }

    /// Checkpoint triggers no test here reaches: the thread is armed, and takes no checkpoint.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    fn armed() -> grafeo_engine::admin::CheckpointTriggers {
        grafeo_engine::admin::CheckpointTriggers::none().with_wal_bytes(GIB as u64)
    }

    /// The people in a file under `dir`, with a 64 KiB bound and `triggers`.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    fn people_in_a_file(
        dir: &tempfile::TempDir,
        triggers: grafeo_engine::admin::CheckpointTriggers,
    ) -> GrafeoDB {
        let config = Config::persistent(dir.path().join("people.grafeo"));
        let db = people(config.with_reclaim_limit(64 * KIB), 400);
        db.set_checkpoint_triggers(triggers).unwrap();
        db
    }

    /// Deletes people one by one from `from` until more than half of a 64 KiB bound waits, or
    /// waited and was reclaimed before the next look (a slice at the commit, or in the
    /// background); returns the next index.
    fn delete_past_half(db: &GrafeoDB, from: usize) -> usize {
        let reclaimed = db.reclaim_counts().task;
        let mut i = from;
        // The bytes first: a reclamation counts itself before it takes a row.
        while db.memory_usage().store.reclaimable_bytes <= 32 * KIB
            && db.reclaim_counts().task == reclaimed
        {
            assert!(i < 400, "400 deletes stay under half the bound");
            delete(db, i);
            i += 1;
        }
        i
    }

    /// Waits until `done` holds, for at most 30 seconds.
    fn wait_for(what: &str, done: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !done() {
            assert!(
                std::time::Instant::now() < deadline,
                "waited 30 s for {what}"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// Statement 9 (Q22 A): in memory, below half the bound the deleted rows wait; the commit
    /// that passes it returns with a slice of them reclaimed, here all of them, and so does
    /// each later one that passes it again. No delete pays for the whole bound.
    #[test]
    fn past_half_the_bound_a_commit_reclaims_a_slice() {
        let db = people(Config::in_memory().with_reclaim_limit(64 * KIB), 400);
        // The collect runs every few commits: delete until a row waits.
        let mut i = 0;
        while db.memory_usage().store.reclaimable_rows == 0 {
            assert!(i < 100, "100 deletes left no row waiting");
            delete(&db, i);
            i += 1;
        }
        assert!(db.memory_usage().store.reclaimable_bytes <= 32 * KIB);
        assert_eq!(db.reclaim_counts().task, 0, "below half the bound");

        let next = delete_past_half(&db, i);
        assert_eq!(db.reclaim_counts().task, 1, "past half the bound");
        assert_eq!(db.memory_usage().store.reclaimable_rows, 0);

        // Up to 300 people: past them an adjacency merge reclaims.
        for i in next..300 {
            delete(&db, i);
            let waiting = db.memory_usage().store.reclaimable_bytes;
            assert!(waiting <= 32 * KIB, "statement {i}: {waiting} bytes wait");
        }
        let counts = db.reclaim_counts();
        assert!(counts.task > 1, "{counts:?}");
        assert_eq!(counts.bound, 0, "no reclamation of every row");
    }

    /// Deletes person `i` with their edges.
    fn delete(db: &GrafeoDB, i: usize) {
        db.execute_with_params(
            "MATCH (p:Person {name: $n}) DETACH DELETE p",
            params(&[("n", Value::from(name(i).as_str()))]),
        )
        .unwrap();
    }

    /// A file database reclaims on its checkpoint thread, and at no commit.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn a_file_database_reclaims_on_its_checkpoint_thread() {
        let dir = tempfile::tempdir().unwrap();
        let db = people(
            Config::persistent(dir.path().join("file.grafeo")).with_reclaim_limit(64 * KIB),
            400,
        );
        let wakes = counting_wakes(&db);
        delete_past_half(&db, 0);
        wait_for("the checkpoint thread to reclaim", || {
            db.reclaim_counts().task > 0
        });
        assert_eq!(wakes(), 1, "woken for it");
        let counts = db.reclaim_counts();
        assert_eq!((counts.task, counts.bound), (1, 0));
    }

    /// Who reclaims past half the bound when the checkpoint triggers of an open database
    /// change: without any a slice at the commit, with them the checkpoint thread.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn reclamation_follows_the_checkpoint_triggers() {
        use grafeo_engine::admin::CheckpointTriggers;

        let dir = tempfile::tempdir().unwrap();
        let db = people_in_a_file(&dir, CheckpointTriggers::none());
        let wakes = counting_wakes(&db);
        let next = delete_past_half(&db, 0);
        assert_eq!((db.reclaim_counts().task, wakes()), (1, 0), "at the commit");

        db.set_checkpoint_triggers(armed()).unwrap();
        let next = delete_past_half(&db, next);
        wait_for("the checkpoint thread to reclaim", || {
            db.memory_usage().store.reclaimable_rows == 0
        });
        assert_eq!((db.reclaim_counts().task, wakes()), (2, 1), "on the thread");

        db.set_checkpoint_triggers(CheckpointTriggers::none())
            .unwrap();
        delete_past_half(&db, next);
        assert_eq!((db.reclaim_counts().task, wakes()), (3, 1), "at the commit");
        assert_eq!(db.reclaim_counts().bound, 0);
    }

    /// Rows a large delete leaves past half the bound stay until a commit or a reclamation
    /// comes: the checkpoint triggers, turned on, hand them to the checkpoint thread with no
    /// further commit.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn rows_left_past_half_go_to_the_checkpoint_thread() {
        use grafeo_engine::admin::CheckpointTriggers;

        const DELETED: usize = 3 * SLICE;
        let dir = tempfile::tempdir().unwrap();
        let deleted = |file: &str, bound: usize| {
            let db = GrafeoDB::with_config(
                Config::persistent(dir.path().join(file)).with_reclaim_limit(bound),
            )
            .unwrap();
            db.set_checkpoint_triggers(CheckpointTriggers::none())
                .unwrap();
            db.execute(&format!(
                "UNWIND range(1, {DELETED}) AS i INSERT (:Employee {{i: i, company: 'Hooli'}})"
            ))
            .unwrap();
            db.execute("MATCH (e:Employee) DELETE e").unwrap();
            db
        };
        // What the rows hold by the estimate, read where no commit takes a slice.
        let waits = deleted("waits.grafeo", 64 * MIB);
        assert_eq!(waits.memory_usage().store.reclaimable_rows, DELETED);
        let held = waits.memory_usage().store.reclaimable_bytes;

        let db = deleted("slices.grafeo", held + 1);
        let wakes = counting_wakes(&db);
        assert_eq!(db.memory_usage().store.reclaimable_rows, DELETED - SLICE);
        assert_eq!(db.reclaim_counts().task, 1, "a slice at the delete");
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(
            db.memory_usage().store.reclaimable_rows,
            DELETED - SLICE,
            "no commit, no slice"
        );

        db.set_checkpoint_triggers(armed()).unwrap();
        wait_for("the checkpoint thread to take the rest", || {
            db.memory_usage().store.reclaimable_rows == 0
        });
        let counts = db.reclaim_counts();
        assert_eq!((counts.task, counts.bound, wakes()), (2, 0, 1));
    }

    /// The test's side of [`stop_once`].
    struct Stop {
        stopped: std::sync::mpsc::Receiver<()>,
        go: std::sync::mpsc::Sender<()>,
    }

    impl Stop {
        /// Waits until the hooked thread stopped, for at most 30 seconds.
        fn stopped(&self) {
            self.stopped
                .recv_timeout(std::time::Duration::from_secs(30))
                .expect("the hook ran within 30 s");
        }

        /// Lets the hooked thread go on.
        fn go(&self) {
            let _ = self.go.send(());
        }
    }

    /// A hook that stops its thread the first time it runs, until the test lets it go (or
    /// for 30 seconds, so a failed test never hangs).
    fn stop_once() -> (Arc<dyn Fn() + Send + Sync>, Stop) {
        let (stopped_tx, stopped) = std::sync::mpsc::channel();
        let (go, go_rx) = std::sync::mpsc::channel::<()>();
        let go_rx = std::sync::Mutex::new(go_rx);
        let once = std::sync::atomic::AtomicBool::new(false);
        let hook: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            if !once.swap(true, std::sync::atomic::Ordering::SeqCst) {
                let _ = stopped_tx.send(());
                let _ = go_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(std::time::Duration::from_secs(30));
            }
        });
        (hook, Stop { stopped, go })
    }

    /// A wake on its way to the checkpoint thread when other triggers replace it reaches a
    /// stopped thread and is lost: the restart asks the ledger again, and the new thread
    /// reclaims, before the late wake, which does nothing.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn a_wake_lost_to_a_trigger_change_goes_to_the_checkpoint_thread() {
        let dir = tempfile::tempdir().unwrap();
        let db = people_in_a_file(&dir, armed());
        let (hook, stop) = stop_once();
        db.set_reclaim_wake_hook(Some(hook));
        std::thread::scope(|scope| {
            let deleting = scope.spawn(|| delete_past_half(&db, 0));
            // The commit past half holds the old thread's waker, not yet called.
            stop.stopped();
            db.set_checkpoint_triggers(armed().with_wal_bytes(2 * GIB as u64))
                .unwrap();
            wait_for("the new checkpoint thread to reclaim", || {
                db.memory_usage().store.reclaimable_rows == 0
            });
            stop.go();
            deleting.join().unwrap();
        });
        db.set_reclaim_wake_hook(None);
        assert_eq!(db.memory_usage().store.reclaimable_rows, 0);
        assert_eq!(db.reclaim_counts().task, 1);
        assert_eq!(db.reclaim_counts().bound, 0, "no inline reclamation");
    }

    /// The same with the triggers turned off: the late wake does nothing, and the commit that
    /// made it, with no thread to leave its rows to any more, takes a slice itself.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn a_wake_lost_to_no_triggers_leaves_its_rows_to_the_commit() {
        use grafeo_engine::admin::CheckpointTriggers;

        let dir = tempfile::tempdir().unwrap();
        let db = people_in_a_file(&dir, armed());
        let (hook, stop) = stop_once();
        db.set_reclaim_wake_hook(Some(hook));
        std::thread::scope(|scope| {
            let deleting = scope.spawn(|| delete_past_half(&db, 0));
            stop.stopped();
            db.set_checkpoint_triggers(CheckpointTriggers::none())
                .unwrap();
            stop.go();
            deleting.join().unwrap();
        });
        db.set_reclaim_wake_hook(None);
        let counts = db.reclaim_counts();
        assert_eq!((counts.task, counts.bound), (1, 0), "a slice at the commit");
        assert_eq!(db.memory_usage().store.reclaimable_rows, 0);
    }

    /// Rows a collect leaves while the checkpoint thread reclaims find the gate shut: the
    /// reclamation, at its end, wakes the thread again for them, with no commit after.
    #[cfg(all(feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn rows_left_while_the_thread_reclaims_wake_it_again() {
        let dir = tempfile::tempdir().unwrap();
        let db = people_in_a_file(&dir, armed());
        let (hook, stop) = stop_once();
        db.set_reclaiming_hook(Some(hook));
        let next = delete_past_half(&db, 0);
        // The thread is in its reclamation, after its last slice.
        stop.stopped();
        delete_past_half(&db, next);
        stop.go();
        wait_for("the second reclamation", || {
            db.memory_usage().store.reclaimable_rows == 0
        });
        db.set_reclaiming_hook(None);
        assert_eq!(db.reclaim_counts().task, 2, "woken again");
        assert_eq!(db.reclaim_counts().bound, 0, "no inline reclamation");
    }

    /// Child-process entry: deletes past half the bound start no thread, in memory nor in a
    /// file without automatic checkpoints. A process of its own, so no other test's threads
    /// come and go; a no-op when run directly.
    #[cfg(all(target_os = "linux", feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn deletes_past_half_start_no_thread_child() {
        use grafeo_engine::admin::CheckpointTriggers;

        if std::env::var_os("GRAFEO_RECLAIM_THREADS").is_none() {
            return;
        }
        let threads = || {
            let mut names: Vec<String> = std::fs::read_dir("/proc/self/task")
                .unwrap()
                .map(|task| std::fs::read_to_string(task.unwrap().path().join("comm")).unwrap())
                .collect();
            names.sort();
            names
        };
        let dir = tempfile::tempdir().unwrap();
        for db in [
            people(Config::in_memory().with_reclaim_limit(64 * KIB), 400),
            people_in_a_file(&dir, CheckpointTriggers::none()),
        ] {
            let before = threads();
            delete_past_half(&db, 0);
            assert_eq!(db.reclaim_counts().task, 1, "past half");
            assert_eq!(threads(), before);
        }
    }

    /// No thread starts for the reclamation of a database without a checkpoint thread.
    #[cfg(all(target_os = "linux", feature = "wal", feature = "grafeo-file"))]
    #[test]
    fn deletes_past_half_start_no_thread() {
        let output = grafeo_common::testing::child_process::output(
            grafeo_common::child_test!("deletes_past_half_start_no_thread_child")
                .env("GRAFEO_RECLAIM_THREADS", "1"),
        )
        .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// The old versions a transaction held back go once its snapshot expires, with no commit
    /// after the one that expired it (#713 Q8 for versions in memory; its parts on file follow
    /// with eviction).
    #[test]
    fn the_commit_that_expires_a_snapshot_frees_what_it_held() {
        let db = people(
            Config::in_memory().with_snapshot_retention_limit(MIB as u64),
            400,
        );
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        reader.execute("MATCH (p:Person) RETURN count(p)").unwrap();
        // 400 distinct bios of 1,000 bytes replaced five times: past the 1 MiB the snapshot
        // may keep.
        for round in 0..5 {
            db.execute(&format!(
                "MATCH (p:Person) SET p.bio = toString(p.i) || '{}'",
                round.to_string().repeat(1000)
            ))
            .unwrap();
            if round == 1 {
                assert!(
                    db.memory_usage().mvcc.node_version_chains_bytes > 256 * KIB,
                    "kept for the reader"
                );
            }
        }
        // The collect of the commit that expired the snapshot freed them, on the committing
        // thread; what the store keeps with no old version is far below what the reader held.
        assert!(db.memory_usage().mvcc.node_version_chains_bytes <= 64 * KIB);
        assert!(
            reader.execute("MATCH (p:Person) RETURN count(p)").is_err(),
            "the snapshot expired"
        );
    }

    /// A checkpoint reclaims every waiting row before it holds commits off, with commits still
    /// going on, and under the hold only the rows that died in between: at the hold no row
    /// waits but the gap's, however many the first pass took, and both passes ran.
    #[cfg(all(
        feature = "testing-statement-injection",
        feature = "wal",
        feature = "grafeo-file"
    ))]
    #[test]
    fn a_checkpoint_reclaims_before_its_hold_and_under_it_only_the_gap() {
        use std::cell::Cell;
        use std::rc::Rc;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        let db = Rc::new(people(
            Config::persistent(&path).with_reclaim_limit(64 * MIB),
            400,
        ));
        // A third of the people: their edges are too few to let a merge run, so they wait.
        db.execute("MATCH (p:Person) WHERE p.age < 40 DETACH DELETE p")
            .unwrap();
        assert!(db.memory_usage().store.reclaimable_rows > 300, "rows wait");
        let before = db.reclaim_counts().checkpoint;
        // The rows waiting when the hook starts, and after its delete.
        let seen = Rc::new(Cell::new((usize::MAX, 0)));
        let (probe, waiting) = (Rc::clone(&db), Rc::clone(&seen));
        let gap = db.session();
        grafeo_common::testing::commit_hook::before_next_checkpoint_hold(move || {
            let at_start = probe.memory_usage().store.reclaimable_rows;
            gap.execute("MATCH (p:Person {i: 359}) DETACH DELETE p")
                .unwrap();
            // 40 entries: a collect is due (32), and it takes person 359 out.
            gap.execute("UNWIND range(1, 40) AS i INSERT (:Tick {i: i})")
                .unwrap();
            waiting.set((at_start, probe.memory_usage().store.reclaimable_rows));
        });
        db.wal_checkpoint().unwrap();
        let (at_start, after_gap) = seen.get();
        assert_eq!(at_start, 0, "the first pass reclaimed every waiting row");
        assert!(after_gap < 10, "the gap's rows alone wait: {after_gap}");
        assert_eq!(
            db.memory_usage().store.reclaimable_rows,
            0,
            "the second pass"
        );
        assert_eq!(db.reclaim_counts().checkpoint, before + 2, "two passes ran");
    }

    /// A group whose waiting rows are all parked (their values only in compressed columns) is
    /// evicted only once a checkpoint taken after the park has published: before it the group
    /// stays in memory, after it the group goes back to the file, and reading it back finds no
    /// parked row and the same people. The row is parked after the checkpoint that took its
    /// delete (a reader held the collect back), so nothing else keeps the group in memory.
    #[cfg(all(
        feature = "testing-residency",
        feature = "wal",
        feature = "grafeo-file"
    ))]
    #[test]
    fn a_group_with_parked_rows_is_evicted_once_a_later_checkpoint_published() {
        parked_group_is_evicted_once_a_later_checkpoint_published(
            "nodes",
            "MATCH (p:Person) WHERE p.age < 30 DETACH DELETE p",
        );
    }

    /// The same for an edge group: edges with a property, deleted without their ends.
    #[cfg(all(
        feature = "testing-residency",
        feature = "wal",
        feature = "grafeo-file"
    ))]
    #[test]
    fn an_edge_group_with_parked_rows_is_evicted_once_a_later_checkpoint_published() {
        parked_group_is_evicted_once_a_later_checkpoint_published(
            "edges",
            "MATCH ()-[k:KNOWS]->() WHERE k.since < 2020 DELETE k",
        );
    }

    /// The eviction check above, for the default graph's `table` and the rows `delete` takes.
    #[cfg(all(
        feature = "testing-residency",
        feature = "wal",
        feature = "grafeo-file"
    ))]
    fn parked_group_is_evicted_once_a_later_checkpoint_published(table: &str, delete: &str) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        let config = || Config::persistent(&path).with_reclaim_limit(64 * MIB);
        // Reopened: parts go back to the file only in a store read from it.
        let built = people(config(), 60);
        built
            .execute("MATCH (a:Person)-[k:KNOWS]->() SET k.since = 2000 + a.i")
            .unwrap();
        built.close().unwrap();
        let mut db = GrafeoDB::with_config(config()).unwrap();
        // Every column compressed: a reclaimed row's values stay in them, parked.
        db.compact().unwrap();
        #[expect(deprecated, reason = "only the store drops its parts to the file")]
        let store = db.store().unwrap();
        let resident = || {
            store
                .part_refs()
                .iter()
                .any(|part| part.graph.is_none() && part.table == table && part.resident)
        };
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        reader.execute("MATCH (p:Person) RETURN count(p)").unwrap();
        db.execute(delete).unwrap();
        // The checkpoint takes the delete's marks; the reader keeps the rows from its collect.
        db.wal_checkpoint().unwrap();
        reader.commit().unwrap();
        db.gc();
        assert!(db.parked_rows() > 0, "the reclaimed rows are parked");
        let live = reads(&db.session());

        store.drop_clean_parts();
        assert!(resident(), "no checkpoint published after the park");

        db.wal_checkpoint().unwrap();
        store.drop_clean_parts();
        assert!(!resident(), "the checkpoint after the park published");
        assert_eq!(db.parked_rows(), 0, "the evicted group parks nothing");
        assert_eq!(reads(&db.session()), live, "read back from the file");
        assert_eq!(db.parked_rows(), 0, "a reload parks nothing");
    }

    /// The live rows a store holds after `gc()` are exactly the live counts.
    #[test]
    fn after_gc_the_store_holds_only_live_rows() {
        let db = people(Config::in_memory(), 80);
        db.execute("MATCH (p:Person) WHERE p.age < 40 DETACH DELETE p")
            .unwrap();
        db.gc();
        let nodes = db.execute("MATCH (n) RETURN count(n) AS c").unwrap().rows()[0][0].clone();
        let edges = db
            .execute("MATCH ()-[e]->() RETURN count(e) AS c")
            .unwrap()
            .rows()[0][0]
            .clone();
        let (held_nodes, held_edges) = db.rows_held();
        assert_eq!(Value::Int64(i64::try_from(held_nodes).unwrap()), nodes);
        assert_eq!(Value::Int64(i64::try_from(held_edges).unwrap()), edges);
    }
}

/// Statement 11: a crash at each point of a reclamation (on the test's thread: `gc()`) and of
/// a checkpoint, with rows waiting: the reopened database has the deleted rows deleted, the
/// live rows intact and none waiting.
#[cfg(all(
    feature = "wal",
    feature = "grafeo-file",
    feature = "testing-crash-injection"
))]
mod crash {
    use std::path::Path;

    use grafeo_common::testing::child_process;
    use grafeo_common::testing::crash::{CrashResult, with_crash_at};

    use super::*;

    const PATH_VAR: &str = "GRAFEO_RECLAIM_CRASH_PATH";
    const COUNT_VAR: &str = "GRAFEO_RECLAIM_CRASH_COUNT";
    const CALL_VAR: &str = "GRAFEO_RECLAIM_CRASH_CALL";

    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_dir(&entry.path(), &target);
            } else {
                std::fs::copy(entry.path(), target).unwrap();
            }
        }
    }

    const DELETE: &str = "MATCH (p:Person) WHERE p.age < 40 DETACH DELETE p";

    #[test]
    fn a_crash_during_a_reclamation_or_a_checkpoint_loses_and_resurrects_nothing() {
        let base = tempfile::tempdir().unwrap();
        let path = base.path().join("people.grafeo");
        let want = {
            let db = people(Config::persistent(&path), 40);
            db.close().unwrap();
            drop(db);
            // The state the deletes leave, from a copy.
            let scratch = tempfile::tempdir().unwrap();
            copy_dir(base.path(), scratch.path());
            let copy =
                GrafeoDB::with_config(Config::persistent(scratch.path().join("people.grafeo")))
                    .unwrap();
            copy.execute(DELETE).unwrap();
            reads(&copy.session())
        };
        for call in ["gc", "checkpoint"] {
            let mut completed = false;
            let mut points = std::collections::BTreeSet::new();
            for count in 1..=256_u64 {
                let dir = tempfile::tempdir().unwrap();
                copy_dir(base.path(), dir.path());
                let copy = dir.path().join("people.grafeo");
                let output = child_process::output_with_deadline(
                    grafeo_common::child_test!("reclaim_child")
                        .env(PATH_VAR, &copy)
                        .env(COUNT_VAR, count.to_string())
                        .env(CALL_VAR, call),
                    std::time::Duration::from_secs(60),
                )
                .unwrap();
                assert!(output.status.success(), "{call} {count}: the child failed");
                let reopened = GrafeoDB::with_config(Config::persistent(&copy)).unwrap();
                assert_eq!(reads(&reopened.session()), want, "{call} {count}");
                assert_eq!(
                    reopened.memory_usage().store.reclaimable_rows,
                    0,
                    "{call} {count}: nothing waits after an open"
                );
                let stdout = String::from_utf8_lossy(&output.stdout);
                points.extend(
                    stdout
                        .lines()
                        .filter_map(|line| line.strip_prefix("POINT "))
                        .map(str::to_owned),
                );
                if stdout.contains("COMPLETED") {
                    completed = true;
                    break;
                }
            }
            assert!(completed, "{call} completes within 256 crash points");
            for point in ["reclaim:before_slice", "reclaim:after_unlink"] {
                assert!(points.contains(point), "{call} passes {point}: {points:?}");
            }
        }
    }

    /// Child-process entry for the test above; a no-op when run directly.
    #[test]
    fn reclaim_child() {
        let Some(path) = std::env::var_os(PATH_VAR) else {
            return;
        };
        let count: u64 = std::env::var(COUNT_VAR).unwrap().parse().unwrap();
        let call = std::env::var(CALL_VAR).unwrap();
        let db = GrafeoDB::with_config(Config::persistent(Path::new(&path))).unwrap();
        db.execute(DELETE).unwrap();
        assert!(db.memory_usage().store.reclaimable_rows > 0, "rows wait");
        // The database lives outside the closure: an injected crash does not close it.
        let db = std::panic::AssertUnwindSafe(&db);
        let _points =
            grafeo_common::testing::crash::at_each_point(|point| println!("POINT {point}"));
        let result = with_crash_at(count, || match call.as_str() {
            "gc" => {
                db.gc();
                Ok(())
            }
            _ => db.wal_checkpoint(),
        });
        if let CrashResult::Completed(result) = result {
            result.unwrap();
            println!("COMPLETED");
        }
        // Exit without closing, as a crash does.
        std::process::exit(0);
    }
}
