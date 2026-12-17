//! History turned on for a database file that an older reader held back.
//!
//! While a reader is open, a checkpoint leaves out what only that reader still needs: the file
//! holds the newest state, and the rows the reader sees stay in memory. History turned on at that
//! moment may start at the reader's epoch, before the image the file holds. The next checkpoint
//! writes only the row groups that changed, and what it keeps from the file must agree with them.
//!
//! Every case changes something beside an open reader, checkpoints, turns history on, writes
//! something else, checkpoints and opens the file again. The oracle is what a plain read gave
//! right after each commit: from the start of the history every epoch reads as it did then. An
//! epoch before that start reads the same or is refused, never anything else.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main history_turned_on::
//! ```

#![cfg(all(feature = "gql", feature = "wal", feature = "grafeo-file", not(miri)))]

use std::path::{Path, PathBuf};
use std::time::Duration;

use grafeo_common::types::EpochId;
use grafeo_engine::{Config, GrafeoDB, HistoryRetention, Session};

/// The nodes of one row group: the hubs 5 to 8 are in another group than the hubs 1 to 4.
const BETWEEN: usize = 65_536;

const A_DAY: HistoryRetention = HistoryRetention::Duration(Duration::from_hours(24));

/// What is committed beside the open reader, one commit per statement.
const BESIDE: [(&str, &[&str]); 9] = [
    (
        "an edge deleted",
        &["MATCH (:Hub {id: 3})-[r:ROAD]->() DELETE r"],
    ),
    (
        "a node deleted with its edge",
        &["MATCH (h:Hub {id: 3}) DETACH DELETE h"],
    ),
    (
        "a property replaced",
        &["MATCH (h:Hub {id: 3}) SET h.name = 'Utrecht Centraal'"],
    ),
    (
        "an edge's property replaced",
        &["MATCH (:Hub {id: 3})-[r:ROAD]->() SET r.km = 35"],
    ),
    (
        "a label replaced",
        &[
            "MATCH (h:Hub {id: 3}) SET h:Capital",
            "MATCH (h:Hub {id: 3}) REMOVE h:Port",
        ],
    ),
    ("an edge inserted", &[INSERT_EDGE]),
    ("a node inserted", &[INSERT_NODE]),
    (
        "an edge inserted and deleted",
        &[
            INSERT_EDGE,
            "MATCH (:Hub {id: 2})-[r:ROAD {km: 24}]->() DELETE r",
        ],
    ),
    (
        "a node inserted and deleted",
        &[INSERT_NODE, "MATCH (h:Hub {id: 9}) DELETE h"],
    ),
];

const INSERT_EDGE: &str = "MATCH (a:Hub {id: 2}), (b:Hub {id: 4}) INSERT (a)-[:ROAD {km: 24}]->(b)";
const INSERT_NODE: &str = "INSERT (:Hub:Port {id: 9, name: 'Delft'})";

/// What is written once history is on.
const THEN: [(&str, &[&str]); 8] = [
    ("nothing", &[]),
    (
        "an edge deleted in the other node group",
        &["MATCH (:Hub {id: 5})-[r:ROAD]->() DELETE r"],
    ),
    (
        "an edge created in the other node group",
        &["MATCH (a:Hub {id: 6}), (b:Hub {id: 8}) INSERT (a)-[:ROAD {km: 68}]->(b)"],
    ),
    (
        "an edge set in the other node group",
        &["MATCH (:Hub {id: 5})-[r:ROAD]->() SET r.km = 57"],
    ),
    (
        "an edge deleted in the same node group",
        &["MATCH (:Hub {id: 1})-[r:ROAD]->() DELETE r"],
    ),
    (
        "a node set in the same node group",
        &["MATCH (h:Hub {id: 1}) SET h.name = 'Amsterdam Zuid'"],
    ),
    (
        "a node set in the other node group",
        &["MATCH (h:Hub {id: 5}) SET h.name = 'Berlin Mitte'"],
    ),
    (
        "a node deleted with its edge in the other node group",
        &["MATCH (h:Hub {id: 7}) DETACH DELETE h"],
    ),
];

/// When the reader that was open before the change ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reader {
    Never,
    EndsBeforeHistory,
    EndsAfterHistory,
    EndsAfterWrite,
}

const READERS: [Reader; 4] = [
    Reader::Never,
    Reader::EndsBeforeHistory,
    Reader::EndsAfterHistory,
    Reader::EndsAfterWrite,
];

#[derive(Clone, Copy, Debug)]
struct History {
    retention: HistoryRetention,
    /// Turned on by the setting of an open, which holds for that open only, so every later one
    /// passes it again. Otherwise stored in the file, by the open database.
    by_reopen: bool,
    limit: Option<u64>,
}

const FOREVER: History = History {
    retention: HistoryRetention::Forever,
    by_reopen: false,
    limit: None,
};

#[derive(Clone, Copy, Debug)]
struct Case {
    graph: Option<&'static str>,
    beside: (&'static str, &'static [&'static str]),
    history: History,
    reader: Reader,
    then: (&'static str, &'static [&'static str]),
}

fn session(db: &GrafeoDB, graph: Option<&str>) -> Session {
    let session = db.session();
    if let Some(graph) = graph {
        execute(&session, &format!("USE GRAPH {graph}"));
    }
    session
}

fn execute(session: &Session, statement: &str) {
    session
        .execute(statement)
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
}

/// Eight hubs in two node row groups, with one road between every two, closed with history off.
fn base(dir: &Path, graph: Option<&str>) -> PathBuf {
    let path = dir.join(format!("base-{}.grafeo", graph.unwrap_or("default")));
    let db = GrafeoDB::open(&path).unwrap();
    if let Some(graph) = graph {
        db.execute(&format!("CREATE GRAPH {graph}")).unwrap();
    }
    let writer = session(&db, graph);
    let hub = |id: usize, name: &str| {
        execute(
            &writer,
            &format!("INSERT (:Hub:Port {{id: {id}, name: '{name}'}})"),
        );
    };
    for (id, name) in [
        (1, "Amsterdam"),
        (2, "Haarlem"),
        (3, "Utrecht"),
        (4, "Gouda"),
    ] {
        hub(id, name);
    }
    execute(
        &writer,
        &format!("UNWIND range(1, {BETWEEN}) AS i INSERT (:City)"),
    );
    for (id, name) in [
        (5, "Berlin"),
        (6, "Potsdam"),
        (7, "Paris"),
        (8, "Versailles"),
    ] {
        hub(id, name);
    }
    for from in [1, 3, 5, 7] {
        let to = from + 1;
        execute(
            &writer,
            &format!(
                "MATCH (a:Hub {{id: {from}}}), (b:Hub {{id: {to}}}) \
                 INSERT (a)-[:ROAD {{km: {from}}}]->(b)"
            ),
        );
    }
    drop(writer);
    db.close().unwrap();
    path
}

const READS: [&str; 6] = [
    "MATCH (h:Hub) RETURN h.id AS id, h.name AS name ORDER BY id",
    "MATCH (h:Port) RETURN h.id AS id ORDER BY id",
    "MATCH (h:Capital) RETURN h.id AS id ORDER BY id",
    "MATCH (a:Hub)-[r:ROAD]->(b) RETURN a.id AS a, r.km AS km, b.id AS b ORDER BY a, b",
    "MATCH (b:Hub)<-[r:ROAD]-(a) RETURN a.id AS a, r.km AS km, b.id AS b ORDER BY a, b",
    "MATCH (c:City) RETURN count(c) AS cities",
];

fn reads(session: &Session) -> Vec<String> {
    READS
        .iter()
        .map(|statement| {
            let result = session
                .execute(statement)
                .unwrap_or_else(|error| panic!("{statement}: {error}"));
            format!("{statement}: {:?}", result.rows())
        })
        .collect()
}

/// What a plain read gave right after each commit.
struct Commits {
    read: Vec<(EpochId, Vec<String>)>,
    /// The newest commit when history was turned on: every epoch from here on must be answered.
    start: EpochId,
}

impl Commits {
    fn run(&mut self, db: &GrafeoDB, graph: Option<&str>, statements: &[&str]) {
        let writer = session(db, graph);
        for statement in statements {
            execute(&writer, statement);
            self.read.push((db.current_epoch(), reads(&writer)));
        }
    }

    /// What `db` reads otherwise now than when it was committed.
    fn differences(&self, db: &GrafeoDB, case: &Case, when: &str) -> Vec<String> {
        let reader = session(db, case.graph);
        let mut wrong = Vec::new();
        let (_, newest) = self.read.last().unwrap();
        for (got, want) in reads(&reader).iter().zip(newest) {
            if got != want {
                wrong.push(format!("{when}, now:\n   got {got}\n  want {want}"));
            }
        }
        for (epoch, committed) in &self.read {
            let may_refuse = *epoch < self.start || case.history.limit == Some(1);
            for (statement, want) in READS.iter().zip(committed) {
                match reader.execute_at_epoch(statement, *epoch) {
                    Ok(result) => {
                        let got = format!("{statement}: {:?}", result.rows());
                        if got != *want {
                            wrong.push(format!(
                                "{when}, at epoch {epoch}:\n   got {got}\n  want {want}"
                            ));
                        }
                    }
                    Err(error) if may_refuse && error.to_string().contains("is not retained") => {}
                    Err(error) => {
                        wrong.push(format!("{when}, at epoch {epoch}: {statement}: {error}"));
                    }
                }
            }
        }
        wrong
    }
}

impl Case {
    fn config(&self, path: &Path, history_is_on: bool) -> Config {
        let mut config = Config::persistent(path);
        if history_is_on && self.history.by_reopen {
            config = config.with_history_retention(self.history.retention);
        }
        match self.history.limit {
            Some(bytes) => config.with_history_retention_limit(bytes),
            None => config,
        }
    }

    /// What went wrong, if anything.
    fn run(&self, base: &Path, path: &Path) -> Vec<String> {
        std::fs::copy(base, path).unwrap();
        let mut db = GrafeoDB::with_config(self.config(path, false)).unwrap();
        let mut older = session(&db, self.graph);
        if self.reader != Reader::Never {
            older.begin_transaction().unwrap();
        }
        let first = reads(&older);
        let mut commits = Commits {
            read: vec![(db.current_epoch(), first.clone())],
            start: EpochId::new(0),
        };
        let mut wrong = Vec::new();
        let mut end = |older: &mut Session, at: Reader| {
            if self.reader == at {
                if reads(older) != first {
                    wrong.push(format!("the older reader reads other rows, {at:?}"));
                }
                older.rollback().unwrap();
            }
        };

        commits.run(&db, self.graph, self.beside.1);
        db.wal_checkpoint().unwrap();
        end(&mut older, Reader::EndsBeforeHistory);
        if self.history.by_reopen {
            drop(older);
            db.close().unwrap();
            drop(db);
            db = match GrafeoDB::with_config(self.config(path, true)) {
                Ok(db) => db,
                Err(error) => return vec![format!("the open with history on: {error}")],
            };
            older = session(&db, self.graph);
        } else {
            db.set_stored_config(
                &Config::in_memory().with_history_retention(self.history.retention),
            )
            .unwrap();
        }
        commits.start = db.current_epoch();
        end(&mut older, Reader::EndsAfterHistory);
        commits.run(&db, self.graph, self.then.1);
        db.wal_checkpoint().unwrap();
        // The close writes an image of its own, so a copy keeps this one, without the WAL.
        let image = path.with_extension("grafeo.image.grafeo");
        db.file_manager().unwrap().copy_to(&image).unwrap();
        end(&mut older, Reader::EndsAfterWrite);
        match GrafeoDB::with_config(self.config(&image, true)) {
            Ok(image) => wrong.extend(commits.differences(&image, self, "the checkpoint's image")),
            Err(error) => wrong.push(format!("the checkpoint's image: {error}")),
        }
        drop(older);
        wrong.extend(commits.differences(&db, self, "before the close"));

        for open in ["the first open", "the second open"] {
            db.close().unwrap();
            drop(db);
            db = match GrafeoDB::with_config(self.config(path, true)) {
                Ok(db) => db,
                Err(error) => {
                    wrong.push(format!("{open}: {error}"));
                    return wrong;
                }
            };
            wrong.extend(commits.differences(&db, self, open));
            // The next close writes a part of the file again.
            commits.run(
                &db,
                self.graph,
                &["MATCH (h:Hub {id: 2}) SET h.seen = true"],
            );
        }
        wrong
    }
}

#[track_caller]
fn assert_none_failed(dir: &Path, cases: &[Case]) {
    let bases = [None, Some("cities")].map(|graph| {
        cases
            .iter()
            .any(|case| case.graph == graph)
            .then(|| base(dir, graph))
    });
    let path = dir.join("case.grafeo");
    let mut failed = Vec::new();
    for case in cases {
        let base = bases[usize::from(case.graph.is_some())].as_ref().unwrap();
        let wrong = case.run(base, &path);
        for entry in std::fs::read_dir(dir).unwrap() {
            let entry = entry.unwrap().path();
            let name = entry.file_name().unwrap().to_string_lossy().into_owned();
            if !name.starts_with("case.grafeo") {
                continue;
            }
            if entry.is_dir() {
                std::fs::remove_dir_all(entry).unwrap();
            } else {
                std::fs::remove_file(entry).unwrap();
            }
        }
        if !wrong.is_empty() {
            failed.push(format!(
                "{}, the reader {:?}, then {} ({:?}, graph {:?}):\n  {}",
                case.beside.0,
                case.reader,
                case.then.0,
                case.history,
                case.graph,
                wrong[..wrong.len().min(2)].join("\n  ")
            ));
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} cases:\n{}",
        failed.len(),
        cases.len(),
        failed.join("\n")
    );
}

/// Every write, by its place in [`THEN`].
const EVERY_WRITE: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];

/// Nothing, and one write to each node row group.
const A_FEW: &[usize] = &[0, 1, 5];

/// `BESIDE[beside]` against each write after it in `then`, with history turned on on the open
/// database.
#[track_caller]
fn assert_every_epoch_reads_as_committed(beside: usize, then: &[usize]) {
    let dir = tempfile::tempdir().unwrap();
    let mut cases = Vec::new();
    for then in then.iter().map(|&then| THEN[then]) {
        for reader in READERS {
            cases.push(Case {
                graph: None,
                beside: BESIDE[beside],
                history: FOREVER,
                reader,
                then,
            });
        }
    }
    assert_none_failed(dir.path(), &cases);
}

#[test]
fn history_turned_on_after_an_edge_was_deleted_beside_a_reader() {
    assert_every_epoch_reads_as_committed(0, EVERY_WRITE);
}

#[test]
fn history_turned_on_after_a_node_was_deleted_beside_a_reader() {
    assert_every_epoch_reads_as_committed(1, EVERY_WRITE);
}

#[test]
fn history_turned_on_after_a_property_was_replaced_beside_a_reader() {
    assert_every_epoch_reads_as_committed(2, A_FEW);
}

#[test]
fn history_turned_on_after_an_edges_property_was_replaced_beside_a_reader() {
    assert_every_epoch_reads_as_committed(3, A_FEW);
}

#[test]
fn history_turned_on_after_a_label_was_replaced_beside_a_reader() {
    assert_every_epoch_reads_as_committed(4, A_FEW);
}

#[test]
fn history_turned_on_after_an_edge_was_inserted_beside_a_reader() {
    assert_every_epoch_reads_as_committed(5, EVERY_WRITE);
}

#[test]
fn history_turned_on_after_a_node_was_inserted_beside_a_reader() {
    assert_every_epoch_reads_as_committed(6, EVERY_WRITE);
}

#[test]
fn history_turned_on_after_an_edge_was_inserted_and_deleted_beside_a_reader() {
    assert_every_epoch_reads_as_committed(7, EVERY_WRITE);
}

#[test]
fn history_turned_on_after_a_node_was_inserted_and_deleted_beside_a_reader() {
    assert_every_epoch_reads_as_committed(8, EVERY_WRITE);
}

/// The other ways to turn history on, its size limit, and a named graph.
#[test]
fn every_way_to_turn_history_on_beside_a_reader_keeps_what_was_committed() {
    let dir = tempfile::tempdir().unwrap();
    let forever = HistoryRetention::Forever;
    let history = |retention, by_reopen, limit| History {
        retention,
        by_reopen,
        limit,
    };
    let mut cases = Vec::new();
    for (graph, history) in [
        (None, history(A_DAY, false, None)),
        (None, history(forever, false, Some(1 << 30))),
        (None, history(forever, false, Some(1))),
        (None, history(forever, true, None)),
        (None, history(A_DAY, true, None)),
        (Some("cities"), history(forever, false, None)),
        (Some("cities"), history(forever, true, None)),
    ] {
        for beside in [BESIDE[0], BESIDE[1], BESIDE[2], BESIDE[5]] {
            for then in [THEN[1], THEN[6]] {
                for reader in READERS {
                    // No reader lives through a close.
                    if history.by_reopen
                        && !matches!(reader, Reader::Never | Reader::EndsBeforeHistory)
                    {
                        continue;
                    }
                    cases.push(Case {
                        graph,
                        beside,
                        history,
                        reader,
                        then,
                    });
                }
            }
        }
    }
    assert_none_failed(dir.path(), &cases);
}
