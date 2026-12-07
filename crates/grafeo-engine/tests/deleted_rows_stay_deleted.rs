//! Deleted rows stay deleted wherever their reclamation happens (#660): a reader that began
//! before a delete keeps reading what it began on, a crash right after the delete's commit
//! reopens without the deleted rows, and a checkpoint after deletes reopens without them.
//! Each case compares with a model of the graph, so the tests hold while rows are reclaimed at
//! commit and once they are reclaimed later, also when a whole block of rows is cleared between
//! live ones.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main deleted_rows_stay_deleted::
//! ```

#![cfg(all(feature = "gql", feature = "wal", feature = "grafeo-file"))]

use std::collections::BTreeSet;
use std::path::Path;

use grafeo_common::testing::child_process;
use grafeo_common::types::Value;
use grafeo_engine::GrafeoDB;
use grafeo_engine::database::QueryResult;

/// People in the small model graph; person `i` knows `i + 1` and `i + 2`.
const PEOPLE: usize = 120;
/// The rows of one block of the row-group store, which a clear frees once none is live.
const BLOCK: usize = 2048;
/// People one delete step removes.
const STEP: usize = 10;
/// The exit code of a child that committed its deletes and stopped.
const STOPPED: i32 = 3;
const DIR_VAR: &str = "GRAFEO_DELETED_ROWS_DIR";

/// The graph as a model: the people alive and the edges between them.
#[derive(Clone, Debug, PartialEq)]
struct Model {
    names: BTreeSet<String>,
    edges: BTreeSet<(String, String)>,
}

fn name(person: usize) -> String {
    format!("Pied Piper {person:03}")
}

impl Model {
    fn full(people: usize) -> Self {
        let names = (0..people).map(name).collect();
        let edges = (0..people)
            .flat_map(|person| [1, 2].map(|ahead| (person, person + ahead)))
            .filter(|&(_, to)| to < people)
            .map(|(from, to)| (name(from), name(to)))
            .collect();
        Self { names, edges }
    }

    /// Deletes the people from `first` up to `end` with their edges.
    fn delete_range(&mut self, first: usize, end: usize) {
        let gone: BTreeSet<String> = (first..end).map(name).collect();
        self.names.retain(|person| !gone.contains(person));
        self.edges
            .retain(|(from, to)| !gone.contains(from) && !gone.contains(to));
    }

    /// Deletes delete step `step`'s people with their edges.
    fn delete_step(&mut self, step: usize) {
        self.delete_range(step * STEP, (step + 1) * STEP);
    }
}

/// `people` people, in id order, each knowing the next two; returns their ids.
fn build(db: &GrafeoDB, people: usize) -> Vec<grafeo_common::types::NodeId> {
    let ids: Vec<_> = (0..people)
        .map(|person| {
            db.create_node_with_props(
                &["Person"],
                [
                    ("name", Value::from(name(person))),
                    ("n", Value::from(i64::try_from(person).unwrap())),
                ],
            )
            .unwrap()
        })
        .collect();
    for (from, &id) in ids.iter().enumerate() {
        for ahead in [1, 2] {
            if let Some(&to) = ids.get(from + ahead) {
                db.create_edge(id, to, "KNOWS").unwrap();
            }
        }
    }
    ids
}

/// Deletes the people from `first` up to `end` in one autocommit statement.
fn delete_range(db: &GrafeoDB, first: usize, end: usize) {
    db.execute(&format!(
        "MATCH (p:Person) WHERE p.n >= {first} AND p.n < {end} DETACH DELETE p"
    ))
    .unwrap();
}

/// Deletes step `step`'s people in one autocommit statement.
fn delete_step(db: &GrafeoDB, step: usize) {
    delete_range(db, step * STEP, (step + 1) * STEP);
}

fn strings(result: &QueryResult) -> Vec<String> {
    result
        .rows()
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| value.as_str().expect("a name").to_owned())
                .collect::<Vec<_>>()
                .join(" -> ")
        })
        .collect()
}

/// What `read` sees, as a model.
fn read(read: impl Fn(&str) -> QueryResult) -> Model {
    let names = strings(&read("MATCH (p:Person) RETURN p.name"));
    let edges = strings(&read(
        "MATCH (a:Person)-[:KNOWS]->(b:Person) RETURN a.name, b.name",
    ));
    Model {
        names: names.into_iter().collect(),
        edges: edges
            .into_iter()
            .map(|edge| {
                let (from, to) = edge.split_once(" -> ").expect("two names");
                (from.to_owned(), to.to_owned())
            })
            .collect(),
    }
}

fn read_db(db: &GrafeoDB) -> Model {
    read(|query| db.execute(query).unwrap())
}

/// A reader transaction begun before each delete step reads the graph it began on, through
/// every later delete and a collect, and once all have ended the database reads the last
/// state, again after a collect.
#[test]
fn a_reader_begun_before_a_delete_reads_what_it_began_on() {
    let db = GrafeoDB::new_in_memory();
    build(&db, PEOPLE);
    let mut model = Model::full(PEOPLE);
    let mut readers = Vec::new();
    for step in 0..PEOPLE / STEP {
        let mut session = db.session();
        session.begin_transaction().unwrap();
        assert_eq!(
            read(|query| session.execute(query).unwrap()),
            model,
            "step {step}, as it begins"
        );
        readers.push((step, session, model.clone()));
        delete_step(&db, step);
        model.delete_step(step);
        db.gc();
    }
    for (step, session, began_on) in &readers {
        assert_eq!(
            read(|query| session.execute(query).unwrap()),
            *began_on,
            "the reader of step {step}"
        );
    }
    for (_, mut session, _) in readers {
        session.commit().unwrap();
    }
    db.gc();
    assert_eq!(read_db(&db), model, "after every reader ended");
    assert!(model.names.is_empty() && model.edges.is_empty());
}

/// The child of [`a_crash_right_after_a_delete_commit_reopens_without_the_rows`]: builds,
/// checkpoints, deletes the first half in autocommit statements and stops at once, without a
/// close or a drop. Does nothing without the parent's folder.
#[test]
fn deleted_rows_crash_child() {
    let Some(directory) = std::env::var_os(DIR_VAR) else {
        return;
    };
    let db = GrafeoDB::open(Path::new(&directory).join("people.grafeo")).unwrap();
    build(&db, PEOPLE);
    db.wal_checkpoint().unwrap();
    for step in 0..PEOPLE / STEP / 2 {
        delete_step(&db, step);
    }
    std::process::exit(STOPPED);
}

/// A process that stops right after its delete commits, before any close or checkpoint,
/// reopens without the deleted rows and with every other row and edge.
#[test]
fn a_crash_right_after_a_delete_commit_reopens_without_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let status = child_process::run(
        grafeo_common::child_test!("deleted_rows_crash_child").env(DIR_VAR, dir.path()),
    )
    .unwrap();
    assert_eq!(
        status.code(),
        Some(STOPPED),
        "the child stopped after its deletes"
    );
    let mut model = Model::full(PEOPLE);
    for step in 0..PEOPLE / STEP / 2 {
        model.delete_step(step);
    }
    let db = GrafeoDB::open(dir.path().join("people.grafeo")).unwrap();
    assert_eq!(read_db(&db), model, "after the reopen");
    db.close().unwrap();
}

/// A checkpoint after deletes, then a reopen: the deleted rows are gone, the others and their
/// edges are there, and new rows can be written and read.
#[test]
fn a_checkpoint_after_deletes_reopens_without_them() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people.grafeo");
    let mut model = Model::full(PEOPLE);
    {
        let db = GrafeoDB::open(&path).unwrap();
        build(&db, PEOPLE);
        for step in [1, 3, 4] {
            delete_step(&db, step);
            model.delete_step(step);
        }
        db.wal_checkpoint().unwrap();
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(read_db(&db), model, "after the reopen");
    assert_eq!(db.node_count().unwrap(), model.names.len());
    assert_eq!(db.edge_count().unwrap(), model.edges.len());
    db.execute("INSERT (:Person {name: 'Richard', n: 1000})")
        .unwrap();
    model.names.insert("Richard".to_owned());
    assert_eq!(read_db(&db), model, "a write after the reopen");
    db.close().unwrap();
}

/// A whole block of rows deleted between two live ones, with a reader begun before the delete:
/// the reader reads the graph it began on, the database reads it without the block, rows written
/// after the reader ends read back, and a checkpoint and a reopen keep all of it.
#[test]
fn a_block_deleted_between_live_ones_reads_as_the_model() {
    const PEOPLE_IN_BLOCKS: usize = 3 * BLOCK + 100;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("blocks.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    let ids = build(&db, PEOPLE_IN_BLOCKS);
    // A row is its id within its group, so the deleted range is one whole block only while a
    // fresh database numbers its nodes from 0.
    assert_eq!(
        (ids[BLOCK].0, ids[2 * BLOCK - 1].0),
        (2048, 4095),
        "the deleted people fill one block"
    );
    let mut model = Model::full(PEOPLE_IN_BLOCKS);
    let began_on = model.clone();

    let mut reader = db.session();
    reader.begin_transaction().unwrap();
    assert_eq!(read(|query| reader.execute(query).unwrap()), began_on);
    delete_range(&db, BLOCK, 2 * BLOCK);
    model.delete_range(BLOCK, 2 * BLOCK);
    db.gc();
    assert_eq!(
        read(|query| reader.execute(query).unwrap()),
        began_on,
        "the reader begun before the delete"
    );
    assert_eq!(read_db(&db), model, "after the delete");
    reader.commit().unwrap();
    db.gc();
    assert_eq!(read_db(&db), model, "after the reader ended");

    for person in [PEOPLE_IN_BLOCKS, PEOPLE_IN_BLOCKS + 1] {
        db.execute(&format!(
            "INSERT (:Person {{name: '{}', n: {person}}})",
            name(person)
        ))
        .unwrap();
        model.names.insert(name(person));
    }
    assert_eq!(read_db(&db), model, "rows written after the clear");
    db.wal_checkpoint().unwrap();
    db.close().unwrap();
    drop(db);

    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(read_db(&db), model, "after the reopen");
    db.close().unwrap();
}
