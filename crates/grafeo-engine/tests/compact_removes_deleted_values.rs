//! After `compact()` the database file holds no deleted value that the history no longer keeps
//! (`docs/operate/security.md`, "Deleting Data").
//!
//! The oracle is a search of the file's bytes for the value, after `compact()` and a close. The
//! control is the same search before the delete, which finds it. A value the history still keeps has
//! to stay in the file.
//!
//! The search only finds a value that happens to be left, and it cannot see into an encrypted file.
//! So every page the image uses is also checked to be zero behind what is stored on it: a short
//! chunk on a page that once held a longer one otherwise leaves the end of the longer one there.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main compact_removes_deleted_values::
//! ```

#![cfg(all(feature = "gql", feature = "wal", feature = "grafeo-file"))]

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Duration;

use grafeo_common::storage::{ChunkKind, ChunkMeta, ChunkNamespace};
use grafeo_engine::{Config, GrafeoDB, HistoryRetention};
use grafeo_storage::file::v3::cipher::{ChunkCipher, ENCRYPTION_OVERHEAD};
use grafeo_storage::file::v3::header::{DbHeaderV3, active_header};
use grafeo_storage::file::v3::{ImageReader, directory::DirectoryEntry};

/// One word in lower case, so a text index keeps it as it is.
const SECRET: &str = "marsellusbriefcase6660420";

/// Long enough for one statement and a checkpoint, on a busy machine.
const WINDOW: Duration = Duration::from_secs(2);

const PAGE: usize = 4096;

/// Waits until every change so far is out of the window.
fn let_the_window_pass() {
    std::thread::sleep(WINDOW + Duration::from_millis(500));
}

fn open(path: &Path, history: HistoryRetention) -> GrafeoDB {
    GrafeoDB::with_config(Config::persistent(path).with_history_retention(history)).unwrap()
}

fn execute(db: &GrafeoDB, graph: Option<&str>, statement: &str) {
    match graph {
        None => db.execute(statement),
        Some(graph) => db.graph(graph).unwrap().execute(statement),
    }
    .unwrap_or_else(|error| panic!("{statement}: {error}"));
}

/// Every node and every edge, in both graphs.
fn reads(db: &GrafeoDB) -> Vec<String> {
    let queries = [
        "MATCH (p) RETURN labels(p) AS l, p.name AS name, p.note AS note, p.seen AS seen \
         ORDER BY name",
        "MATCH (a)-[k]->(b) RETURN a.name AS a, type(k) AS t, k.note AS note, b.name AS b \
         ORDER BY a, b",
    ];
    let rows = |result: grafeo_common::utils::error::Result<
        grafeo_engine::database::QueryResult,
    >| { format!("{:?}", result.unwrap().rows()) };
    let mut read: Vec<String> = queries.map(|query| rows(db.execute(query))).into();
    for graph in ["trips", "vault"] {
        let graph = db.graph(graph).unwrap();
        read.extend(queries.map(|query| rows(graph.execute(query))));
    }
    read
}

pub(crate) fn holds(bytes: &[u8], value: &[u8]) -> bool {
    bytes.windows(value.len()).any(|window| window == value)
}

/// The chunks of the file's active image, and where its directory is: offset and stored length.
fn image(path: &Path, cipher: Option<&ChunkCipher>) -> (Vec<DirectoryEntry>, (u64, u64)) {
    let bytes = std::fs::read(path).unwrap();
    let slots = [1, 2].map(|page| DbHeaderV3::decode(&bytes[page * PAGE..(page + 1) * PAGE]));
    let (_, header) = active_header(slots).unwrap().expect("a database");
    let file = File::open(path).unwrap();
    let reader = ImageReader::open(&file, header.root, cipher).unwrap();
    assert_eq!(reader.directory_runs().len(), 1, "the root is all of it");
    let extra = if cipher.is_some() {
        ENCRYPTION_OVERHEAD as u64
    } else {
        0
    };
    let root = (header.root.offset, u64::from(header.root.length) + extra);
    (reader.entries().to_vec(), root)
}

/// The bytes behind each stored block, up to the end of its page: where they start and end.
fn page_ends(path: &Path, cipher: Option<&ChunkCipher>) -> Vec<(String, std::ops::Range<usize>)> {
    let length = std::fs::metadata(path).unwrap().len();
    let (entries, (offset, stored)) = image(path, cipher);
    entries
        .iter()
        .map(|entry| {
            let what = format!("{:?} {:?}", entry.section_type, entry.meta.kind);
            (what, entry.offset, entry.length)
        })
        .chain([("directory".to_string(), offset, stored)])
        .filter_map(|(what, offset, stored)| {
            let end = offset + stored;
            // The file ends behind its last block.
            let page_end = end.next_multiple_of(PAGE as u64).min(length);
            (end < page_end).then(|| {
                let range = usize::try_from(end).unwrap()..usize::try_from(page_end).unwrap();
                (what, range)
            })
        })
        .collect()
}

/// The blocks with something else than zeros behind them: how many, and the first.
pub(crate) fn unclean_pages(path: &Path, cipher: Option<&ChunkCipher>) -> Option<String> {
    let bytes = std::fs::read(path).unwrap();
    let unclean: Vec<_> = page_ends(path, cipher)
        .into_iter()
        .filter(|(_, range)| bytes[range.clone()].iter().any(|&byte| byte != 0))
        .collect();
    let (what, range) = unclean.first()?;
    Some(format!(
        "{} pages not zero behind their block, the first has {what} at {}",
        unclean.len(),
        range.start
    ))
}

/// The chunks of the file that hold older versions.
fn history_chunks(path: &Path) -> Vec<ChunkMeta> {
    let (entries, _) = image(path, None);
    entries
        .iter()
        .map(|entry| entry.meta)
        .filter(|meta| meta.kind == ChunkKind::History)
        .collect()
}

/// The graphs in the order they are created: the default graph is 0.
const TRIPS: u32 = 1;

/// The column of a node row group that holds the nodes' labels.
const LABELS: u32 = 1;

/// One way to delete something.
#[derive(Clone, Copy)]
struct Change {
    name: &'static str,
    graph: Option<&'static str>,
    /// Where the value is: on Jules, on the edge to Jules, or in no property.
    on: On,
    /// Builds a property index and a text index on the value.
    indexed: bool,
    statement: &'static str,
}

#[derive(Clone, Copy, PartialEq)]
enum On {
    Node,
    Edge,
    /// The change is to a label: the file says so in its older versions only.
    Label,
}

const CHANGES: [Change; 10] = {
    const DELETE_NODE: &str = "MATCH (p:Person {name: 'Jules'}) DETACH DELETE p";
    const DELETE_EDGE: &str = "MATCH (:Person {name: 'Mia'})-[k:KNOWS]->() DELETE k";
    const fn change(name: &'static str, on: On, statement: &'static str) -> Change {
        Change {
            name,
            graph: None,
            on,
            indexed: false,
            statement,
        }
    }
    [
        change("node deleted", On::Node, DELETE_NODE),
        change(
            "node value removed",
            On::Node,
            "MATCH (p:Person {name: 'Jules'}) REMOVE p.note",
        ),
        change(
            "node value overwritten",
            On::Node,
            "MATCH (p:Person {name: 'Jules'}) SET p.note = 'none'",
        ),
        change("edge deleted", On::Edge, DELETE_EDGE),
        change("edge deleted with its node", On::Edge, DELETE_NODE),
        change(
            "edge value removed",
            On::Edge,
            "MATCH (:Person {name: 'Mia'})-[k:KNOWS]->() REMOVE k.note",
        ),
        change(
            "edge value overwritten",
            On::Edge,
            "MATCH (:Person {name: 'Mia'})-[k:KNOWS]->() SET k.note = 'none'",
        ),
        change(
            "label removed",
            On::Label,
            "MATCH (p:Person {name: 'Jules'}) REMOVE p:Hitman",
        ),
        Change {
            indexed: true,
            ..change("indexed node deleted", On::Node, DELETE_NODE)
        },
        Change {
            graph: Some("vault"),
            ..change("node deleted in a named graph", On::Node, DELETE_NODE)
        },
    ]
};

impl Change {
    /// Vincent knows Mia, and Mia knows Jules. The value is in one place only.
    fn create(&self, db: &GrafeoDB) {
        let on = |place| if self.on == place { SECRET } else { "other" };
        db.create_graph("trips").unwrap();
        db.create_graph("vault").unwrap();
        execute(
            db,
            self.graph,
            &format!(
                "INSERT (:Person {{name: 'Vincent'}})-[:KNOWS]->(:Person {{name: 'Mia'}})\
                 -[:KNOWS {{note: '{}'}}]->(:Person&Hitman {{name: 'Jules', note: '{}'}})",
                on(On::Edge),
                on(On::Node)
            ),
        );
        if self.indexed {
            db.create_property_index("note").unwrap();
            #[cfg(feature = "text-index")]
            db.create_text_index("Person", "note").unwrap();
        }
    }

    /// Whether the file at `path` still holds what was deleted.
    fn is_in(&self, path: &Path) -> bool {
        match self.on {
            On::Node | On::Edge => holds(&std::fs::read(path).unwrap(), SECRET.as_bytes()),
            On::Label => history_chunks(path).iter().any(|meta| {
                meta.graph_id == 0
                    && meta.namespace == ChunkNamespace::NodeStructure
                    && meta.column_id == LABELS
            }),
        }
    }
}

/// What happens between the moment the history lets the value go and `compact()`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Between {
    Nothing,
    Reopen,
    /// This many checkpoints, each after a small write to another graph. Their short chunks go on
    /// pages that are free.
    Checkpoints(usize),
}

const BETWEEN: [Between; 6] = [
    Between::Nothing,
    Between::Reopen,
    Between::Checkpoints(1),
    Between::Checkpoints(2),
    Between::Checkpoints(3),
    Between::Checkpoints(4),
];

/// Enough where the order of the checkpoints is not what the test is about.
const FEW: [Between; 3] = [Between::Nothing, Between::Reopen, Between::Checkpoints(2)];

fn write_elsewhere(db: &GrafeoDB) {
    execute(db, Some("trips"), "INSERT (:City {name: 'Paris'})");
    db.wal_checkpoint().unwrap();
}

/// A database whose value is deleted, as it is right before the history lets the value go or not.
struct Deleted {
    change: Change,
    between: Between,
    path: PathBuf,
    db: GrafeoDB,
}

/// One database for each change and each of `betweens`, checkpointed before and after the delete.
fn deleted(dir: &Path, betweens: &[Between], open: impl Fn(&Path) -> GrafeoDB) -> Vec<Deleted> {
    let mut cases = Vec::new();
    for change in CHANGES {
        for &between in betweens {
            let path = dir.join(format!("{}.grafeo", cases.len()));
            let db = open(&path);
            change.create(&db);
            db.wal_checkpoint().unwrap();
            execute(&db, change.graph, change.statement);
            db.wal_checkpoint().unwrap();
            cases.push(Deleted {
                change,
                between,
                path,
                db,
            });
        }
    }
    cases
}

/// Compacts and closes every database, and checks what its file holds then. `open` opens one again.
fn compact_and_check(cases: Vec<Deleted>, open: impl Fn(&Path) -> GrafeoDB, stays: bool) {
    let count = cases.len();
    let mut failed = Vec::new();
    for case in cases {
        let Deleted {
            change,
            between,
            path,
            mut db,
        } = case;
        let name = format!("{}, {between:?}", change.name);
        match between {
            Between::Nothing => {}
            Between::Reopen => {
                db.close().unwrap();
                drop(db);
                db = open(&path);
            }
            Between::Checkpoints(count) => {
                for _ in 0..count {
                    write_elsewhere(&db);
                }
            }
        }
        db.compact().unwrap();
        let want = reads(&db);
        if is_under(&sidecar_wal(&path)) {
            failed.push(format!("{name}: the log holds the value"));
        }
        db.close().unwrap();
        drop(db);
        if change.is_in(&path) != stays {
            failed.push(format!(
                "{name}: the value {} in the file",
                if stays { "is not" } else { "is still" }
            ));
        }
        // What was written to the other graph since has a history of its own.
        let older = history_chunks(&path)
            .iter()
            .filter(|meta| meta.graph_id != TRIPS)
            .count();
        if !stays && older > 0 {
            failed.push(format!("{name}: {older} chunks of older versions"));
        }
        if let Some(unclean) = unclean_pages(&path, None) {
            failed.push(format!("{name}: {unclean}"));
        }
        match GrafeoDB::open(&path) {
            Ok(db) => {
                if reads(&db) != want {
                    failed.push(format!("{name}: other rows after the open"));
                }
            }
            Err(error) => failed.push(format!("{name}: {error}")),
        }
    }
    assert!(
        failed.is_empty(),
        "{} failures in {count} cases:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

fn sidecar_wal(path: &Path) -> PathBuf {
    path.with_extension("grafeo.wal")
}

fn files_under(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flat_map(|entry| {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files_under(&path)
            } else {
                vec![path]
            }
        })
        .collect()
}

/// The control: the search finds every value before it is deleted. A label is found only after it
/// was removed, in the older versions.
#[test]
fn the_search_finds_the_value_before_the_delete() {
    let dir = tempfile::tempdir().unwrap();
    for change in CHANGES {
        let path = dir.path().join(format!("{}.grafeo", change.name));
        let mut db = open(&path, HistoryRetention::Forever);
        change.create(&db);
        if change.on == On::Label {
            db.close().unwrap();
            drop(db);
            assert!(!change.is_in(&path), "{}: before", change.name);
            db = GrafeoDB::open(&path).unwrap();
            execute(&db, change.graph, change.statement);
        }
        db.close().unwrap();
        drop(db);
        assert!(change.is_in(&path), "{}", change.name);
    }
}

#[test]
fn compact_removes_a_deleted_value_without_history() {
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| open(path, HistoryRetention::Off);
    compact_and_check(deleted(dir.path(), &BETWEEN, open), open, false);
}

#[test]
fn compact_removes_a_deleted_value_whose_window_passed() {
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| open(path, HistoryRetention::Duration(WINDOW));
    let cases = deleted(dir.path(), &BETWEEN, open);
    let_the_window_pass();
    compact_and_check(cases, open, false);
}

/// The window passes, and the checkpoint after it takes what a collect would tell `compact()`.
#[test]
fn a_second_compact_removes_what_an_earlier_checkpoint_reused() {
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| open(path, HistoryRetention::Duration(WINDOW));
    let mut cases = deleted(dir.path(), &FEW, open);
    let_the_window_pass();
    for case in &mut cases {
        write_elsewhere(&case.db);
        case.db.compact().unwrap();
    }
    compact_and_check(cases, open, false);
}

#[test]
fn compact_keeps_a_deleted_value_inside_the_window() {
    let dir = tempfile::tempdir().unwrap();
    let hour = HistoryRetention::Duration(Duration::from_secs(3600));
    let open = |path: &Path| open(path, hour);
    compact_and_check(deleted(dir.path(), &FEW, open), open, true);
}

#[test]
fn compact_keeps_a_deleted_value_with_history_forever() {
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| open(path, HistoryRetention::Forever);
    compact_and_check(deleted(dir.path(), &FEW, open), open, true);
}

#[test]
fn compact_removes_a_deleted_value_once_history_is_off() {
    let dir = tempfile::tempdir().unwrap();
    let before = |path: &Path| open(path, HistoryRetention::Forever);
    let after = |path: &Path| open(path, HistoryRetention::Off);
    let cases = deleted(dir.path(), &FEW, before)
        .into_iter()
        .map(|case| {
            case.db.close().unwrap();
            drop(case.db);
            Deleted {
                db: after(&case.path),
                ..case
            }
        })
        .collect();
    compact_and_check(cases, after, false);
}

/// Writes to another graph move the start of the history past the delete.
#[test]
fn compact_removes_a_deleted_value_past_the_history_limit() {
    let dir = tempfile::tempdir().unwrap();
    let open = |path: &Path| {
        GrafeoDB::with_config(
            Config::persistent(path)
                .with_history_retention(HistoryRetention::Forever)
                .with_history_retention_limit(64 << 10),
        )
        .unwrap()
    };
    let cases = deleted(dir.path(), &FEW, open);
    for case in &cases {
        let deleted_at = case.db.current_epoch();
        execute(&case.db, Some("trips"), "INSERT (:City {name: 'Lyon'})");
        let moved = (0..200).any(|round| {
            let text = format!("{round} ").repeat(1000);
            execute(
                &case.db,
                Some("trips"),
                &format!("MATCH (c:City {{name: 'Lyon'}}) SET c.note = '{text}'"),
            );
            case.db
                .execute_at_epoch("MATCH (p) RETURN count(p)", deleted_at)
                .is_err()
        });
        assert!(moved, "the history reached its limit");
    }
    let mut failed = Vec::new();
    for Deleted {
        change,
        between,
        path,
        mut db,
    } in cases
    {
        if let Between::Checkpoints(count) = between {
            for _ in 0..count {
                write_elsewhere(&db);
            }
        }
        db.compact().unwrap();
        db.close().unwrap();
        drop(db);
        if change.is_in(&path) {
            failed.push(format!("{}, {between:?}", change.name));
        }
    }
    assert!(failed.is_empty(), "still there:\n{}", failed.join("\n"));
}

/// One row group holds a value whose window passed and one whose window has not.
#[test]
fn compact_removes_the_older_of_two_values_in_one_group() {
    const NEWER: &str = "honeybunny3198819";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("two.grafeo");
    let mut db = open(&path, HistoryRetention::Duration(Duration::from_secs(10)));
    execute(
        &db,
        None,
        &format!("INSERT (:Person {{name: 'Jules', note: '{SECRET}', wallet: '{NEWER}'}})"),
    );
    db.wal_checkpoint().unwrap();
    execute(&db, None, "MATCH (p:Person) SET p.note = 'none'");
    db.wal_checkpoint().unwrap();
    std::thread::sleep(Duration::from_millis(10_500));
    let newer = db.current_epoch();
    execute(&db, None, "MATCH (p:Person) SET p.wallet = 'none'");
    db.wal_checkpoint().unwrap();
    db.compact().unwrap();
    db.close().unwrap();
    drop(db);
    let bytes = std::fs::read(&path).unwrap();
    let readable = GrafeoDB::open(&path)
        .unwrap()
        .execute_at_epoch("MATCH (p:Person) RETURN p.wallet", newer)
        .map(|result| format!("{:?}", result.rows()));
    assert!(!holds(&bytes, SECRET.as_bytes()), "its window passed");
    assert!(
        readable.is_ok_and(|rows| rows.contains(NEWER)) && holds(&bytes, NEWER.as_bytes()),
        "its window has not passed"
    );
}

/// A reader older than the delete keeps the value in memory. After it ends, `compact()` removes it.
#[test]
fn compact_removes_a_deleted_value_after_its_last_reader_ended() {
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for change in CHANGES {
        let path = dir.path().join(format!("{}.grafeo", change.name));
        let mut db = open(&path, HistoryRetention::Off);
        change.create(&db);
        db.wal_checkpoint().unwrap();
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        reader.execute("MATCH (p) RETURN p.note").unwrap();
        execute(&db, change.graph, change.statement);
        db.wal_checkpoint().unwrap();
        db.compact().unwrap();
        reader.rollback().unwrap();
        drop(reader);
        db.compact().unwrap();
        db.close().unwrap();
        drop(db);
        if change.is_in(&path) {
            failed.push(format!("{}: still there", change.name));
        }
        if let Some(unclean) = unclean_pages(&path, None) {
            failed.push(format!("{}: {unclean}", change.name));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Every order of up to four small writes, to the group of the deleted node and to another graph,
/// with a checkpoint after each. Each order puts other chunks on the pages that get free.
fn orders() -> Vec<String> {
    let mut orders = vec![String::new()];
    let mut from = 0;
    for _ in 0..4 {
        let to = orders.len();
        for at in from..to {
            for step in ["t", "u"] {
                orders.push(format!("{}{step}", orders[at]));
            }
        }
        from = to;
    }
    orders.split_off(1)
}

fn write_in_order(db: &GrafeoDB, order: &str) {
    for step in order.chars() {
        if step == 't' {
            execute(
                db,
                None,
                "MATCH (p:Person {name: 'Vincent'}) SET p.seen = 1",
            );
            db.wal_checkpoint().unwrap();
        } else {
            write_elsewhere(db);
        }
    }
}

#[test]
fn compact_leaves_nothing_behind_the_end_of_a_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for order in orders() {
        for reopen in [false, true] {
            let path = dir.path().join(format!("{order}-{reopen}.grafeo"));
            let mut db = open(&path, HistoryRetention::Off);
            CHANGES[0].create(&db);
            db.wal_checkpoint().unwrap();
            execute(&db, None, CHANGES[0].statement);
            db.wal_checkpoint().unwrap();
            write_in_order(&db, &order);
            if reopen {
                db.close().unwrap();
                drop(db);
                db = open(&path, HistoryRetention::Off);
            }
            db.compact().unwrap();
            db.close().unwrap();
            drop(db);
            let found = CHANGES[0].is_in(&path);
            let unclean = unclean_pages(&path, None);
            if found || unclean.is_some() {
                failed.push(format!(
                    "{order}, reopen {reopen}: value found {found}, {unclean:?}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Nothing can be searched for in an encrypted file, so this checks the ends of its pages only.
#[cfg(all(feature = "encryption", not(miri)))]
#[test]
fn compact_leaves_nothing_behind_the_end_of_an_encrypted_chunk() {
    use std::sync::Arc;

    use grafeo_common::encryption::KeyChain;
    use grafeo_engine::config::EncryptionConfig;
    use grafeo_storage::file::v3::header::FileHeaderV3;

    let dir = tempfile::tempdir().unwrap();
    let chain = Arc::new(KeyChain::new([88; 32]));
    let mut failed = Vec::new();
    for order in orders() {
        let path = dir.path().join(format!("{order}.grafeo"));
        let config =
            Config::persistent(&path).with_encryption(EncryptionConfig::new(Arc::clone(&chain)));
        let mut db = GrafeoDB::with_config(config).unwrap();
        CHANGES[0].create(&db);
        db.wal_checkpoint().unwrap();
        execute(&db, None, CHANGES[0].statement);
        db.wal_checkpoint().unwrap();
        write_in_order(&db, &order);
        db.compact().unwrap();
        db.close().unwrap();
        drop(db);
        let id = FileHeaderV3::decode(&std::fs::read(&path).unwrap()[..PAGE])
            .unwrap()
            .database_id;
        let cipher = chain.encryptor_for("grafeo-container", &id.to_le_bytes());
        if let Some(unclean) = unclean_pages(&path, Some(&cipher)) {
            failed.push(format!("{order}: {unclean}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// A deleted literal, which RDF keeps no history of.
#[cfg(feature = "sparql")]
#[test]
fn compact_removes_a_deleted_literal() {
    let dir = tempfile::tempdir().unwrap();
    let triple = format!("<http://example.org/jules> <http://example.org/note> \"{SECRET}\"");
    let mut failed = Vec::new();
    let mut count = 0;
    for change in [
        format!("DELETE DATA {{ {triple} }}"),
        "DELETE WHERE { <http://example.org/jules> ?p ?o }".to_string(),
        format!(
            "DELETE {{ {triple} }} INSERT {{ <http://example.org/jules> <http://example.org/note> \"none\" }} WHERE {{ {triple} }}"
        ),
    ] {
        for between in BETWEEN {
            let path = dir.path().join(format!("{count}.grafeo"));
            count += 1;
            let mut db = open(&path, HistoryRetention::Off);
            db.create_graph("trips").unwrap();
            db.execute_sparql(&format!(
                "INSERT DATA {{ {triple} . <http://example.org/mia> <http://example.org/note> \
                 \"other\" }}"
            ))
            .unwrap();
            db.close().unwrap();
            drop(db);
            assert!(
                holds(&std::fs::read(&path).unwrap(), SECRET.as_bytes()),
                "the control: the search finds the literal before the delete"
            );
            db = open(&path, HistoryRetention::Off);
            db.execute_sparql(&change).unwrap();
            db.wal_checkpoint().unwrap();
            match between {
                Between::Nothing => {}
                Between::Reopen => {
                    db.close().unwrap();
                    drop(db);
                    db = open(&path, HistoryRetention::Off);
                }
                Between::Checkpoints(count) => {
                    for _ in 0..count {
                        write_elsewhere(&db);
                    }
                }
            }
            db.compact().unwrap();
            db.close().unwrap();
            drop(db);
            let found = holds(&std::fs::read(&path).unwrap(), SECRET.as_bytes());
            let unclean = unclean_pages(&path, None);
            if found || unclean.is_some() {
                failed.push(format!(
                    "{change}, {between:?}: value found {found}, {unclean:?}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Two deleted vectors, whose numbers are outside the range of all others and of each other, with
/// each kind of index. With `scalar` and `product` quantization an index learns from its first
/// vectors, and keeps what it learned until it is built again.
///
/// A single number is four bytes, and other data of the file (the other vectors' numbers read
/// across their bounds, the index) holds any four bytes now and then, in some layouts. So a stored
/// copy is two adjacent numbers of one vector, which nothing else holds, numbers of both vectors,
/// which a chance match gives about once in a million cases, or a number outside the image's
/// chunks, directory and header pages, where compact leaves zeros, with none of its bytes in them.
/// A lone number inside them passes; each place goes to stderr, which a failing run shows.
#[cfg(feature = "vector-index")]
#[test]
fn compact_removes_a_deleted_vector() {
    use std::collections::HashMap;

    use grafeo_common::types::{PropertyKey, Value};

    const DIMENSIONS: u16 = 32;
    const FAR: usize = 500;
    const OTHER_FAR: usize = 900;
    let vector = |id: usize| -> Vec<f32> {
        (0..DIMENSIONS)
            .map(|at| {
                if id == FAR {
                    -50.123 - f32::from(at) * 0.377
                } else if id == OTHER_FAR {
                    7_013.417 + f32::from(at) * 1.371
                } else {
                    let number = (id * 7_919 + usize::from(at) * 10_473) % 65_521;
                    f32::from(u16::try_from(number).unwrap()) / 65_521.0
                }
            })
            .collect()
    };
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for (quantization, rebuilds) in [
        (None, &[false, true][..]),
        (Some("binary"), &[false, true]),
        (Some("scalar"), &[true]),
        (Some("product"), &[true]),
    ] {
        // Whether the vector is deleted, whether the index is built again, whether a checkpoint
        // wrote the vector before the delete.
        let cases = rebuilds
            .iter()
            .flat_map(|&rebuild| [(true, rebuild, false), (true, rebuild, true)])
            .chain([(false, false, false)]);
        for (delete, rebuild, written) in cases {
            let name = format!(
                "{quantization:?}, deleted {delete}, rebuilt {rebuild}, written before {written}"
            );
            let path = dir.path().join(format!(
                "{}-{delete}-{rebuild}-{written}.grafeo",
                quantization.unwrap_or("plain")
            ));
            let mut db = open(&path, HistoryRetention::Off);
            db.create_vector_index(
                "Scene",
                "look",
                Some(usize::from(DIMENSIONS)),
                Some("euclidean"),
                None,
                None,
                quantization,
            )
            .unwrap();
            let scene = |id: usize| {
                HashMap::from([
                    (
                        PropertyKey::from("id"),
                        Value::from(i64::try_from(id).unwrap()),
                    ),
                    (
                        PropertyKey::from("look"),
                        Value::from(vector(id).as_slice()),
                    ),
                ])
            };
            let scenes = db
                .batch_create_nodes_with_props("Scene", (0..1_200).map(scene).collect())
                .unwrap();
            if written {
                db.wal_checkpoint().unwrap();
            }
            if delete {
                for id in [FAR, OTHER_FAR] {
                    assert!(db.delete_node(scenes[id]).unwrap(), "{name}");
                }
            }
            if rebuild {
                db.rebuild_vector_index("Scene", "look").unwrap();
            }
            db.compact().unwrap();
            db.close().unwrap();
            drop(db);
            let bytes = std::fs::read(&path).unwrap();
            // Per vector: the numbers the file holds, and whether two adjacent ones are together.
            let held = |id: usize| {
                let numbers = vector(id);
                let found: Vec<usize> = (0..numbers.len())
                    .filter(|&at| holds(&bytes, &numbers[at].to_le_bytes()))
                    .collect();
                let adjacent = numbers.windows(2).any(|pair| {
                    let both = [pair[0].to_le_bytes(), pair[1].to_le_bytes()].concat();
                    holds(&bytes, &both)
                });
                (found, adjacent)
            };
            let (far, other) = (held(FAR), held(OTHER_FAR));
            let report = |places: &[(usize, Vec<Place>)]| {
                places
                    .iter()
                    .map(|(at, offsets)| {
                        let offsets: Vec<String> = offsets
                            .iter()
                            .map(|place| format!("{} ({})", place.offset, place.what))
                            .collect();
                        format!("number {at} at {}", offsets.join(", "))
                    })
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            let wrong = if delete {
                // A number outside the image's chunks, directory and header pages is a leftover:
                // compact leaves zeros there, so no chance match.
                let places = [(FAR, &far.0), (OTHER_FAR, &other.0)]
                    .map(|(id, found)| (id, where_numbers_are(&path, &bytes, &vector(id), found)));
                let outside = places
                    .iter()
                    .flat_map(|(_, numbers)| numbers.iter().flat_map(|(_, offsets)| offsets))
                    .any(|place| place.outside);
                let wrong =
                    far.1 || other.1 || (!far.0.is_empty() && !other.0.is_empty()) || outside;
                for (id, numbers) in places.iter().filter(|(_, numbers)| !numbers.is_empty()) {
                    // A lone number inside the image passes, as a chance match does. Its place goes to
                    // stderr, which shows when the test fails.
                    eprintln!(
                        "{name}: vector {id} has {} numbers in the file: {}",
                        numbers.len(),
                        report(numbers)
                    );
                }
                wrong
            } else {
                // The stored copies hold every number, two adjacent ones together among them.
                far.0.len() != usize::from(DIMENSIONS)
                    || other.0.len() != usize::from(DIMENSIONS)
                    || !far.1
                    || !other.1
            };
            if wrong {
                let places = if delete {
                    " (each place is on stderr)"
                } else {
                    ""
                };
                failed.push(format!(
                    "{name}: vector {FAR}: {} of its numbers, adjacent ones {}; vector {OTHER_FAR}: \
                     {} of its numbers, adjacent ones {}{places}",
                    far.0.len(),
                    far.1,
                    other.0.len(),
                    other.1
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Where a number lies in a file: its offset, the area its bytes meet (a chunk of the active image,
/// the directory, the header pages) and whether they meet none.
#[cfg(feature = "vector-index")]
struct Place {
    offset: u64,
    what: String,
    outside: bool,
}

/// Where the file at `path` (its `bytes`) holds the numbers of `vector` at the positions `found`:
/// per number, each place.
#[cfg(feature = "vector-index")]
fn where_numbers_are(
    path: &Path,
    bytes: &[u8],
    vector: &[f32],
    found: &[usize],
) -> Vec<(usize, Vec<Place>)> {
    if found.is_empty() {
        return Vec::new();
    }
    let areas = areas(path);
    found
        .iter()
        .map(|&at| {
            let needle = vector[at].to_le_bytes();
            let places = bytes
                .windows(needle.len())
                .enumerate()
                .filter(|(_, window)| *window == needle)
                .map(|(offset, _)| {
                    let offset = u64::try_from(offset).unwrap();
                    let what = area_of(&areas, offset, u64::try_from(needle.len()).unwrap());
                    Place {
                        offset,
                        outside: what.is_none(),
                        what: what.unwrap_or("outside the image").to_string(),
                    }
                })
                .collect();
            (at, places)
        })
        .collect()
}

/// The areas of the file at `path` that hold data: each chunk of its active image, its directory and
/// the header pages, with what each is.
#[cfg(feature = "vector-index")]
fn areas(path: &Path) -> Vec<(std::ops::Range<u64>, String)> {
    let (entries, (root, stored)) = image(path, None);
    entries
        .iter()
        .map(|entry| {
            let what = format!("{:?} {:?}", entry.section_type, entry.meta.kind);
            (entry.offset..entry.offset + entry.length, what)
        })
        .chain([
            (root..root + stored, "directory".to_string()),
            (0..u64::try_from(3 * PAGE).unwrap(), "header".to_string()),
        ])
        .collect()
}

/// The area that any of the `length` bytes at `offset` meet, or `None` when all of them lie outside
/// every area.
#[cfg(feature = "vector-index")]
fn area_of(areas: &[(std::ops::Range<u64>, String)], offset: u64, length: u64) -> Option<&str> {
    areas
        .iter()
        .find(|(range, _)| range.start < offset + length && offset < range.end)
        .map(|(_, what)| what.as_str())
}

/// The outside rule of `compact_removes_a_deleted_vector`: a match is outside only when none of its
/// bytes meets an area, so four bytes that straddle a zero gap and an area's edge are inside.
#[cfg(feature = "vector-index")]
#[test]
fn a_match_is_outside_only_when_none_of_its_bytes_meets_an_area() {
    let areas = [
        (100..200, "chunk".to_string()),
        (300..310, "directory".to_string()),
    ];
    for (offset, want, case) in [
        (250, None, "in the gap"),
        (96, None, "ends right before the chunk"),
        (97, Some("chunk"), "its last byte is the chunk's first"),
        (199, Some("chunk"), "its first byte is the chunk's last"),
        (200, None, "starts right behind the chunk"),
        (298, Some("directory"), "straddles the directory's start"),
        (308, Some("directory"), "straddles the directory's end"),
    ] {
        assert_eq!(area_of(&areas, offset, 4), want, "{case}");
    }
}

/// Puts the value behind the end of every chunk of the closed file at `path`, as a checkpoint of a
/// version that left those bytes does, and returns the chunks that have it.
fn put_behind_every_chunk(path: &Path) -> Vec<DirectoryEntry> {
    let mut bytes = std::fs::read(path).unwrap();
    let (entries, _) = image(path, None);
    let mut with_it = Vec::new();
    for entry in entries {
        let end = usize::try_from(entry.offset + entry.length).unwrap();
        // The last page of the file may be short. This leaves its last chunk alone.
        let page_end = end.next_multiple_of(PAGE).min(bytes.len());
        if page_end - end >= SECRET.len() {
            bytes[end..end + SECRET.len()].copy_from_slice(SECRET.as_bytes());
            with_it.push(entry);
        }
    }
    std::fs::write(path, bytes).unwrap();
    with_it
}

/// A file with Vincent, Mia and Jules, and the value behind every chunk.
fn file_with_the_value_behind_its_chunks(path: &Path) -> Vec<DirectoryEntry> {
    let db = open(path, HistoryRetention::Off);
    CHANGES[0].create(&db);
    execute(&db, None, "MATCH (p:Person {name: 'Jules'}) REMOVE p.note");
    db.close().unwrap();
    drop(db);
    let with_it = put_behind_every_chunk(path);
    assert_ne!(with_it.len(), 0, "a chunk ends inside its last page");
    with_it
}

/// An earlier version left the bytes, in pages of chunks that did not change since. Such a chunk
/// moves: a page that the last image uses is never written, as a crash could damage it.
#[test]
fn compact_cleans_pages_an_earlier_version_left_unclean() {
    let dir = tempfile::tempdir().unwrap();
    for (name, between) in [
        ("compact", Between::Nothing),
        ("write, then compact", Between::Checkpoints(1)),
    ] {
        let path = dir.path().join(format!("{name}.grafeo"));
        let with_it = file_with_the_value_behind_its_chunks(&path);
        let mut db = GrafeoDB::open(&path).unwrap();
        if between != Between::Nothing {
            write_elsewhere(&db);
        }
        let want = reads(&db);
        db.compact().unwrap();
        assert_eq!(reads(&db), want, "{name}");
        db.close().unwrap();
        drop(db);
        assert!(
            !holds(&std::fs::read(&path).unwrap(), SECRET.as_bytes()),
            "{name}: the value is still behind {:?}",
            unclean_pages(&path, None)
        );
        assert_eq!(unclean_pages(&path, None), None, "{name}");
        if between == Between::Nothing {
            let (entries, _) = image(&path, None);
            let in_place: Vec<_> = with_it
                .iter()
                .filter(|old| entries.iter().any(|new| new == *old))
                .collect();
            assert!(in_place.is_empty(), "cleaned in place: {in_place:?}");
        }
        assert_eq!(reads(&GrafeoDB::open(&path).unwrap()), want, "{name}");
    }
}

/// Whether a file under `dir` holds the value.
fn is_under(dir: &Path) -> bool {
    files_under(dir)
        .iter()
        .any(|file| holds(&std::fs::read(file).unwrap(), SECRET.as_bytes()))
}

/// A backup cursor and the change feed need the log, so `compact()` leaves a deleted value in it.
/// Once they no longer do, the next `compact()` takes it out of the log. The database file is clean
/// after the first one already.
#[test]
fn a_deleted_value_stays_in_the_log_while_something_needs_it() {
    type Step = fn(&GrafeoDB, &Path);
    let full: Step = |db, backups| drop(db.backup_full(backups).unwrap());
    let incremental: Step = |db, backups| {
        drop(db.backup_incremental(backups).unwrap());
        assert!(is_under(backups), "the incremental backup copies the log");
    };
    let release: Step = |db, _| assert!(db.release_backup_cursor().unwrap());
    #[cfg(feature = "cdc")]
    let (on, acknowledge, off): (Step, Step, Step) = (
        |db, _| db.set_cdc(true).unwrap(),
        |db, _| {
            let batches = db.read_cdc_feed(std::num::NonZeroUsize::MAX).unwrap();
            db.acknowledge_cdc_feed(batches.last().unwrap().position)
                .unwrap();
        },
        |db, _| db.set_cdc(false).unwrap(),
    );
    // What needs the log, and the steps that let it go: the log keeps the value until the last.
    let cases: Vec<(&str, Vec<Step>, Vec<Step>)> = vec![
        ("a full backup, then a full one", vec![full], vec![full]),
        (
            "a full backup, then an incremental one",
            vec![full],
            vec![incremental],
        ),
        (
            "a full backup, then its cursor released",
            vec![full],
            vec![release],
        ),
    ];
    #[cfg(feature = "cdc")]
    let cases = [
        cases,
        vec![
            (
                "the change feed, then acknowledged",
                vec![on],
                vec![acknowledge],
            ),
            ("the change feed, then off", vec![on], vec![off]),
            (
                "both, then the feed acknowledged and the cursor released",
                vec![full, on],
                vec![acknowledge, release],
            ),
            (
                "both, then the cursor released and the feed acknowledged",
                vec![full, on],
                vec![release, acknowledge],
            ),
        ],
    ]
    .concat();
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    for (index, (what, needs, lets_go)) in cases.iter().enumerate() {
        for reopen in [false, true] {
            let name = format!("{what}, reopen {reopen}");
            let path = dir.path().join(format!("{index}-{reopen}.grafeo"));
            let backups = dir.path().join(format!("{index}-{reopen}-backups"));
            let wal = sidecar_wal(&path);
            let mut db = open(&path, HistoryRetention::Off);
            execute(&db, None, "INSERT (:Person {name: 'Mia'})");
            for needs in needs {
                needs(&db, &backups);
            }
            CHANGES[0].create(&db);
            db.wal_checkpoint().unwrap();
            execute(&db, None, CHANGES[0].statement);
            let want = reads(&db);
            let mut compacted = |db: &mut GrafeoDB, in_the_log: bool, when: &str| {
                db.compact().unwrap();
                let copy = dir.path().join("copy.grafeo");
                db.file_manager().unwrap().copy_to(&copy).unwrap();
                if CHANGES[0].is_in(&copy) {
                    failed.push(format!("{name}, {when}: the value is in the file"));
                }
                std::fs::remove_file(&copy).unwrap();
                if is_under(&wal) != in_the_log {
                    failed.push(format!(
                        "{name}, {when}: the value {} in the log",
                        if in_the_log { "is not" } else { "is still" }
                    ));
                }
                if reads(db) != want {
                    failed.push(format!("{name}, {when}: other rows"));
                }
            };
            compacted(&mut db, true, "while the log is needed");
            if reopen {
                db.close().unwrap();
                drop(db);
                db = GrafeoDB::open(&path).unwrap();
                compacted(&mut db, true, "while the log is needed, reopened");
            }
            for (step, let_go) in lets_go.iter().enumerate() {
                let_go(&db, &backups);
                let last = step + 1 == lets_go.len();
                compacted(&mut db, !last, &format!("after step {}", step + 1));
            }
            db.close().unwrap();
            drop(db);
            let left = CHANGES[0].is_in(&path) || is_under(&wal);
            assert!(!left, "{name}: the value is back after the close");
            assert_eq!(reads(&GrafeoDB::open(&path).unwrap()), want, "{name}");
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Past the WAL retention limit a checkpoint drops the segments a backup cursor holds: the deleted
/// value leaves the log with them, and the next incremental backup fails with `GRAFEO-S005`.
#[test]
fn a_deleted_value_leaves_the_log_past_the_retention_limit() {
    const LIMIT: u64 = 256 * 1024;
    let dir = tempfile::tempdir().unwrap();
    for reopen in [false, true] {
        let name = format!("reopen {reopen}");
        let path = dir.path().join(format!("{reopen}.grafeo"));
        let backups = dir.path().join(format!("{reopen}-backups"));
        let wal = sidecar_wal(&path);
        let open = || {
            let config = Config::persistent(&path).with_history_retention(HistoryRetention::Off);
            GrafeoDB::with_config(config.with_wal_retention_limit(LIMIT)).unwrap()
        };
        let mut db = open();
        execute(&db, None, "INSERT (:Person {name: 'Mia'})");
        db.backup_full(&backups).unwrap();
        CHANGES[0].create(&db);
        db.wal_checkpoint().unwrap();
        execute(&db, None, CHANGES[0].statement);
        db.compact().unwrap();
        assert!(
            is_under(&wal),
            "{name}: the cursor keeps the value in the log"
        );
        if reopen {
            db.close().unwrap();
            drop(db);
            db = open();
        }
        // About 1 MiB of log, four times the limit, with a checkpoint after every 32 KiB.
        for round in 0..30 {
            execute(
                &db,
                None,
                &format!(
                    "UNWIND range(1, 100) AS i INSERT (:Filler {{round: {round}, note: '{}'}})",
                    "x".repeat(300)
                ),
            );
            db.wal_checkpoint().unwrap();
        }
        let want = reads(&db);
        db.compact().unwrap();
        assert!(!is_under(&wal), "{name}: the value is still in the log");
        let copy = dir.path().join("copy.grafeo");
        db.file_manager().unwrap().copy_to(&copy).unwrap();
        assert!(!CHANGES[0].is_in(&copy), "{name}: the value is in the file");
        std::fs::remove_file(&copy).unwrap();
        assert_eq!(reads(&db), want, "{name}: other rows");
        let error = db.backup_incremental(&backups).unwrap_err();
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-S005",
            "{name}: {error}"
        );
        // The limit cut the log, not a lost cursor, which also gives S005.
        assert!(
            error.to_string().contains(&LIMIT.to_string()),
            "{name}: names the limit: {error}"
        );
        db.close().unwrap();
    }
}

#[cfg(feature = "testing-crash-injection")]
mod crash {
    use super::*;

    use grafeo_common::testing::child_process;
    use grafeo_common::testing::crash::{CrashResult, with_crash_at};

    const PATH_VAR: &str = "GRAFEO_COMPACT_REMOVES_PATH";
    const POINT_VAR: &str = "GRAFEO_COMPACT_REMOVES_POINT";
    /// Exit code of a child that crashed at its point.
    const CRASHED: i32 = 19;

    /// Child of the test below, a no-op when run directly: opens the database, writes one city and
    /// crashes at a point inside `compact()`.
    #[test]
    fn compact_removes_crash_child() {
        let (Some(path), Ok(point)) = (std::env::var_os(PATH_VAR), std::env::var(POINT_VAR)) else {
            return;
        };
        let mut db = GrafeoDB::open(&path).unwrap();
        execute(&db, Some("trips"), "INSERT (:City {name: 'Paris'})");
        // The child ends inside the panic, before the database is dropped: a drop closes it, and
        // the parent would find a clean close.
        std::panic::set_hook(Box::new(|info| {
            eprintln!("{info}");
            std::process::exit(CRASHED);
        }));
        let target = std::panic::AssertUnwindSafe(&mut db);
        let result = with_crash_at(point.parse().unwrap(), move || {
            let target = target;
            target.0.compact().map(|_| ())
        });
        let CrashResult::Completed(done) = result else {
            unreachable!("a crash ends the child")
        };
        done.unwrap();
        std::process::exit(0);
    }

    /// At every point where the checkpoint and the zeroing can stop, the next open has every row,
    /// and the next `compact()` removes the value.
    #[test]
    fn a_crash_inside_compact_loses_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let passed = dir.path().join("passed.grafeo");
        let window = HistoryRetention::Duration(WINDOW);
        let db = open(&passed, window);
        CHANGES[2].create(&db);
        db.wal_checkpoint().unwrap();
        execute(&db, None, CHANGES[2].statement);
        db.close().unwrap();
        drop(db);
        let_the_window_pass();
        let left = dir.path().join("left.grafeo");
        file_with_the_value_behind_its_chunks(&left);

        for from in [passed, left] {
            let name = from.file_stem().unwrap().to_string_lossy().into_owned();
            let want = {
                let control = dir.path().join(format!("{name}-control.grafeo"));
                std::fs::copy(&from, &control).unwrap();
                let db = GrafeoDB::open(&control).unwrap();
                execute(&db, Some("trips"), "INSERT (:City {name: 'Paris'})");
                reads(&db)
            };
            let mut reached = Vec::new();
            for point in 1..=60 {
                let path = dir.path().join(format!("{name}-{point}.grafeo"));
                std::fs::copy(&from, &path).unwrap();
                let output = child_process::output(
                    grafeo_common::child_test!("compact_removes_crash_child")
                        .env(PATH_VAR, &path)
                        .env(POINT_VAR, point.to_string()),
                )
                .unwrap();
                let stderr = String::from_utf8_lossy(&output.stderr);
                let at = stderr
                    .lines()
                    .find_map(|line| line.split_once("crash injection at: "))
                    .map(|(_, at)| at.trim().to_string());
                let what = format!("{name}, crash at {at:?}");
                match output.status.code() {
                    Some(0) => assert!(at.is_none(), "{what}"),
                    Some(CRASHED) => assert!(at.is_some(), "{what}:\n{stderr}"),
                    other => panic!("{what}: the child ended with {other:?}:\n{stderr}"),
                }
                let mut db =
                    GrafeoDB::open(&path).unwrap_or_else(|error| panic!("{what}: {error}"));
                assert_eq!(reads(&db), want, "{what}");
                db.compact().unwrap();
                db.close().unwrap();
                drop(db);
                assert!(
                    !holds(&std::fs::read(&path).unwrap(), SECRET.as_bytes()),
                    "{what}: the value is still there after another compact()"
                );
                assert_eq!(reads(&GrafeoDB::open(&path).unwrap()), want, "{what}");
                let Some(at) = at else { break };
                reached.push(at);
            }
            for point in [
                "checkpoint:after_chunks",
                "checkpoint:after_header",
                "zero_unused:after_header_sync",
                "zero_unused:after_write",
                "zero_unused:after_sync",
            ] {
                assert!(
                    reached.iter().any(|at| at == point),
                    "{name}: no crash at {point}: {reached:?}"
                );
            }
        }
    }
}
