//! Files that 0.6.0 to 0.6.3 wrote and refuse to open hold all their data, and open here.
//!
//! A deleted edge that history keeps is in three places of a file: its own row group and the edge
//! lists of its two ends. When the start of the history moved past the delete, those releases wrote
//! only the row groups that had changed, so the edge is left over in one or two of the places. An
//! open leaves it out there and warns. When history was turned on beside an older reader, 0.6.3
//! could also lose from a list an edge deleted inside the history: an open puts it back.
//!
//! The files under `fixtures/refused-history/` were made with the release they are named after, by
//! the script beside them, each with the content the open database had just before its close.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main refused_history_files::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "wal",
    feature = "grafeo-file",
    feature = "vector-index",
    feature = "text-index"
))]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use grafeo_common::types::{EpochId, Value};
use grafeo_engine::database::QueryResult;
use grafeo_engine::{Config, GrafeoDB, HistoryRetention, Session};

const EDGE_ROWS: &str = "RETURN type(x) AS t, x.id AS x, x.stars AS s, x.note AS note, \
     labels(a)[0] AS la, a.id AS a, labels(b)[0] AS lb, b.id AS b ORDER BY t, x";

/// The reads of the script, under the names its files give them.
fn read(name: &str) -> String {
    match name {
        "nodes" => "MATCH (n) RETURN labels(n)[0] AS l, n.id AS id, n.name AS name, \
             n.about AS about, n.score AS score, n.open AS open, n.tags AS tags, \
             CAST(n.since AS STRING) AS since ORDER BY l, id"
            .to_string(),
        "edges" => format!("MATCH (a)-[x]->(b) {EDGE_ROWS}"),
        "backwards" => format!("MATCH (b)<-[x]-(a) {EDGE_ROWS}"),
        "by value" => "MATCH (d:Dev) WHERE d.name IN ['dev 10', 'dev 11'] \
             RETURN d.id AS id ORDER BY id"
            .to_string(),
        "by text" => "MATCH (p:Project) WHERE text_score(p.about, 'hotdog') > 0.0 \
             RETURN p.id AS id ORDER BY id"
            .to_string(),
        "by vector" => "MATCH (d:Dev) \
             WHERE euclidean_distance(d.taste, vector([10.0, 1.0])) < 1.5 \
             RETURN d.id AS id ORDER BY id"
            .to_string(),
        // The files written with history turned on beside an older reader.
        "hubs" => "MATCH (h:Hub) RETURN h.id AS id, h.name AS name ORDER BY id".to_string(),
        "ports" => "MATCH (h:Port) RETURN h.id AS id ORDER BY id".to_string(),
        "capitals" => "MATCH (h:Capital) RETURN h.id AS id ORDER BY id".to_string(),
        "roads" => "MATCH (a:Hub)-[r:ROAD]->(b) RETURN a.id AS a, r.km AS km, b.id AS b \
             ORDER BY a, b"
            .to_string(),
        "roads backwards" => "MATCH (b:Hub)<-[r:ROAD]-(a) RETURN a.id AS a, r.km AS km, \
             b.id AS b ORDER BY a, b"
            .to_string(),
        "cities" => "MATCH (c:City) RETURN count(c) AS cities".to_string(),
        other => panic!("no read named {other}"),
    }
}

/// A value as the script writes it.
fn text(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(value) => value.to_string(),
        Value::Int64(value) => value.to_string(),
        Value::String(value) => value.to_string(),
        Value::Decimal(value) => value.to_string(),
        Value::List(values) => {
            format!(
                "[{}]",
                values.iter().map(text).collect::<Vec<_>>().join(", ")
            )
        }
        other => panic!("the files hold no {other:?}"),
    }
}

fn add_rows(to: &mut String, result: &QueryResult) {
    for row in result.rows() {
        let row: Vec<String> = row.iter().map(text).collect();
        writeln!(to, "{}", row.join("|")).unwrap();
    }
}

/// One fixture: the file, and the content written down beside it, the part at an earlier epoch on
/// its own.
struct Refused {
    name: String,
    path: PathBuf,
    content: String,
    earlier: Option<(EpochId, String)>,
}

fn fixtures() -> Vec<Refused> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/refused-history");
    let mut found = Vec::new();
    for release in std::fs::read_dir(root).unwrap() {
        let release = release.unwrap().path();
        if !release.is_dir() {
            continue; // the script and its notes
        }
        for file in std::fs::read_dir(release).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|kind| kind != "grafeo") {
                continue;
            }
            let content = std::fs::read_to_string(path.with_extension("txt"))
                .unwrap()
                .replace("\r\n", "\n");
            let (content, earlier) = match content.split_once("# epoch ") {
                Some((content, earlier)) => {
                    let (epoch, rows) = earlier.split_once('\n').unwrap();
                    let epoch = EpochId::new(epoch.parse().unwrap());
                    (content.to_string(), Some((epoch, rows.to_string())))
                }
                None => (content, None),
            };
            let release = path.parent().unwrap().file_name().unwrap();
            found.push(Refused {
                name: format!(
                    "{}/{}",
                    release.to_string_lossy(),
                    path.file_stem().unwrap().to_string_lossy()
                ),
                path,
                content,
                earlier,
            });
        }
    }
    assert!(found.len() >= 23, "{} fixtures", found.len());
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

impl Refused {
    /// The one warning an open gives: how many edge rows it left out because a list or the node
    /// table lacks the edge, how many list entries (one a direction) because the edge table does,
    /// and how many list entries it put back for an edge deleted inside the history.
    fn warning(&self) -> String {
        let (edges, entries, restored) = match self.name.split_once('/').unwrap().1 {
            // The deleted edge is in the edge table and missing from the lists of both its ends.
            "edge-deleted-refused" => (0, 0, 2),
            // Its start node is missing too: the edge row is left out; neither list held it, and the
            // file keeps no rows before the delete.
            "node-deleted-refused" => (1, 0, 0),
            "edge-left-over"
            | "end-node-edges-left-over"
            | "self-loop-edge-left-over"
            | "new-edge-left-over"
            | "forever-then-a-duration"
            | "two-node-groups-end-entry-and-edge-left-over" => (1, 0, 0),
            "entries-left-over"
            | "self-loop-entries-left-over"
            | "forever-then-off"
            | "indexed-entries-left-over"
            | "two-edge-groups-one-left-over" => (0, 2, 0),
            "two-node-groups-end-entry-left-over" => (0, 1, 0),
            "every-edge-left-over" => (50, 0, 0),
            // To a project, to and from a developer, and to itself.
            "start-node-edges-left-over"
            | "named-graph-edge-left-over"
            | "indexed-edges-left-over" => (4, 0, 0),
            "start-node-entries-left-over" | "named-graph-entries-left-over" => (0, 8, 0),
            other => panic!("no counts for {other}"),
        };
        format!(
            "[DeletedEdgesLeftOut {{ edges: {edges}, entries: {entries}, restored: {restored} }}]"
        )
    }

    /// Whether the file holds the hubs and roads, not the developers and projects of the script.
    fn has_roads(&self) -> bool {
        self.content.lines().any(|line| line == "# roads")
    }

    /// The rows of `heading` in the content.
    fn rows(&self, heading: &str) -> Vec<String> {
        self.content
            .lines()
            .skip_while(|line| *line != heading)
            .skip(1)
            .take_while(|line| !line.starts_with("# "))
            .map(str::to_string)
            .collect()
    }

    /// A session on the graph the data is in.
    fn session(&self, db: &GrafeoDB) -> Session {
        let session = db.session();
        if self.name.contains("named-graph") {
            session.execute("USE GRAPH museums").unwrap();
        }
        session
    }

    /// A copy to open, so the fixture stays as the release wrote it.
    fn copy(&self, dir: &Path) -> PathBuf {
        let path = dir.join(format!("{}.grafeo", self.name.replace('/', "-")));
        std::fs::copy(&self.path, &path).unwrap();
        path
    }

    /// What `db` holds, as the script writes it.
    fn read(&self, db: &GrafeoDB) -> String {
        let session = self.session(db);
        let mut content = String::new();
        for line in self.content.lines().filter(|line| line.starts_with("# ")) {
            writeln!(content, "{line}").unwrap();
            let name = &line[2..];
            if name == "counts" {
                let count =
                    |statement: &str| text(&session.execute(statement).unwrap().rows()[0][0]);
                let nodes = count("MATCH (n) RETURN count(n) AS c");
                let edges = count("MATCH ()-[x]->() RETURN count(x) AS c");
                if !self.name.contains("named-graph") {
                    // What the store counts, not what a read finds.
                    assert_eq!(
                        (
                            db.node_count().unwrap().to_string(),
                            db.edge_count().unwrap().to_string()
                        ),
                        (nodes.clone(), edges.clone()),
                        "{}: the counts",
                        self.name
                    );
                }
                writeln!(content, "{nodes}|{edges}").unwrap();
            } else {
                let result = session
                    .execute(&read(name))
                    .unwrap_or_else(|error| panic!("{}, {name}: {error}", self.name));
                add_rows(&mut content, &result);
            }
        }
        content
    }

    #[track_caller]
    fn assert_content(&self, db: &GrafeoDB, when: &str) {
        let got = self.read(db);
        for (got, want) in got.lines().zip(self.content.lines()) {
            assert_eq!(got, want, "{}, {when}", self.name);
        }
        assert_eq!(
            got.lines().count(),
            self.content.lines().count(),
            "{}, {when}: rows",
            self.name
        );
    }
}

/// Runs `check` on every fixture and fails with each one that failed.
fn every(check: impl Fn(&Refused, &Path)) {
    let dir = tempfile::tempdir().unwrap();
    let mut failed = Vec::new();
    let fixtures = fixtures();
    for refused in &fixtures {
        let path = refused.copy(dir.path());
        let checked = std::panic::AssertUnwindSafe(|| check(refused, &path));
        if let Err(reason) = std::panic::catch_unwind(checked) {
            let reason = reason.downcast_ref::<String>().cloned().unwrap_or_default();
            let reason: String = reason.chars().take(400).collect();
            failed.push(format!("{}: {reason}", refused.name));
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} files:\n{}",
        failed.len(),
        fixtures.len(),
        failed.join("\n")
    );
}

/// An open warns once and reads every row. The next checkpoint writes a file that opens without a
/// warning, with the same rows and the same statistics.
#[test]
fn a_refused_file_opens_with_all_its_content() {
    every(|refused, path| {
        let db = GrafeoDB::open(path).unwrap_or_else(|error| panic!("the open: {error}"));
        assert_eq!(format!("{:?}", db.open_warnings()), refused.warning());
        refused.assert_content(&db, "after the open");
        let statistics = |db: &GrafeoDB| {
            let stats = db.detailed_stats().unwrap();
            (
                stats.node_count,
                stats.edge_count,
                stats.label_count,
                stats.edge_type_count,
                stats.property_key_count,
                stats.index_count,
            )
        };
        let before = statistics(&db);
        db.wal_checkpoint().unwrap();
        refused.assert_content(&db, "after a checkpoint");
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::open(path).unwrap_or_else(|error| panic!("the next open: {error}"));
        assert!(db.open_warnings().is_empty(), "{:?}", db.open_warnings());
        refused.assert_content(&db, "after the next open");
        assert_eq!(statistics(&db), before, "the statistics");
        db.close().unwrap();
    });
}

/// Nothing but the open happened: the close alone leaves a file that opens without a warning.
#[test]
fn a_close_alone_writes_the_file_clean() {
    every(|refused, path| {
        let db = GrafeoDB::open(path).unwrap_or_else(|error| panic!("the open: {error}"));
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::open(path).unwrap_or_else(|error| panic!("the next open: {error}"));
        assert!(db.open_warnings().is_empty(), "{:?}", db.open_warnings());
        refused.assert_content(&db, "after the next open");
        db.close().unwrap();
    });
}

/// A read-only open and a load into memory read the same, warn the same, and leave every byte of
/// the file as it was.
#[test]
fn a_refused_file_is_read_without_a_change_to_it() {
    every(|refused, path| {
        let bytes = std::fs::read(path).unwrap();
        for (name, db) in [
            ("read-only", GrafeoDB::open_read_only(path)),
            ("in memory", GrafeoDB::open_in_memory(path)),
        ] {
            let db = db.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                format!("{:?}", db.open_warnings()),
                refused.warning(),
                "{name}"
            );
            refused.assert_content(&db, name);
            db.close().unwrap();
            drop(db);
            assert!(std::fs::read(path).unwrap() == bytes, "{name}: the file");
        }
    });
}

/// The history the file still has is answered as before: the rows at the epoch right after the
/// delete, before the write that followed it.
#[test]
fn an_earlier_epoch_reads_as_it_was() {
    every(|refused, path| {
        let open = || {
            let config = Config::persistent(path).with_history_retention(HistoryRetention::Forever);
            GrafeoDB::with_config(config).unwrap_or_else(|error| panic!("the open: {error}"))
        };
        let assert_earlier = |db: &GrafeoDB, when: &str| {
            let Some((epoch, want)) = &refused.earlier else {
                return;
            };
            if refused.name.contains("named-graph") {
                return; // a read at an epoch is on the default graph
            }
            let mut got = String::new();
            let names = if refused.has_roads() {
                ["hubs", "roads"]
            } else {
                ["nodes", "edges"]
            };
            for name in names {
                let result = db
                    .execute_at_epoch(&read(name), *epoch)
                    .unwrap_or_else(|error| panic!("{name} at {epoch:?}, {when}: {error}"));
                add_rows(&mut got, &result);
            }
            assert_eq!(got, *want, "at {epoch:?}, {when}");
        };
        let db = open();
        assert_earlier(&db, "after the open");
        db.close().unwrap();
        drop(db);
        // The history stays, so no checkpoint leaves a row out because it is too old: what the
        // open repaired has to be written.
        let db = open();
        assert!(db.open_warnings().is_empty(), "{:?}", db.open_warnings());
        refused.assert_content(&db, "after the next open");
        assert_earlier(&db, "after the next open");
        db.close().unwrap();
    });
}

/// Writes at the nodes whose lists were repaired: an edge between two of them, and a node deleted
/// with its edges. Read from both ends at once, after a checkpoint and after a reopen.
#[test]
fn the_repaired_nodes_take_writes() {
    every(|refused, path| {
        let (statements, directions, mut want) = if refused.has_roads() {
            // The roads in the file, without those of hub 7, and a new one from hub 4.
            let mut want: Vec<String> = refused
                .rows("# roads")
                .into_iter()
                .filter(|row| !row.starts_with("7|") && !row.ends_with("|7"))
                .collect();
            want.push("4|42|2".to_string());
            let statements: &[&str] = &[
                "MATCH (a:Hub {id: 4}), (b:Hub {id: 2}) INSERT (a)-[:ROAD {km: 42}]->(b)",
                "MATCH (h:Hub {id: 7}) DETACH DELETE h",
            ];
            (statements, ["roads", "roads backwards"], want)
        } else {
            let has = |label: &str| {
                let start = format!("{label}|10|");
                refused
                    .rows("# nodes")
                    .iter()
                    .any(|row| row.starts_with(&start))
            };
            // The edges in the file, without those of developer 11, and the two new ones.
            let mut want: Vec<String> = refused
                .rows("# edges")
                .into_iter()
                .filter(|row| !row.contains("Dev|11|") && !row.ends_with("Dev|11"))
                .collect();
            want.push("FOLLOWS|71|null|null|Dev|9|Dev|12".to_string());
            if has("Dev") && has("Project") {
                want.push("STARRED|70|null|null|Dev|10|Project|10".to_string());
            }
            let statements: &[&str] = &[
                "MATCH (d:Dev {id: 10}), (p:Project {id: 10}) INSERT (d)-[:STARRED {id: 70}]->(p)",
                "MATCH (a:Dev {id: 9}), (b:Dev {id: 12}) INSERT (a)-[:FOLLOWS {id: 71}]->(b)",
                "MATCH (d:Dev {id: 11}) DETACH DELETE d",
            ];
            (statements, ["edges", "backwards"], want)
        };
        want.sort();
        let check = |db: &GrafeoDB, when: &str| {
            for direction in directions {
                let result = refused.session(db).execute(&read(direction)).unwrap();
                let mut got = String::new();
                add_rows(&mut got, &result);
                let mut got: Vec<&str> = got.lines().collect();
                got.sort_unstable();
                assert_eq!(got, want, "{direction}, {when}");
            }
        };
        let db = GrafeoDB::open(path).unwrap_or_else(|error| panic!("the open: {error}"));
        let session = refused.session(&db);
        for statement in statements {
            session
                .execute(statement)
                .unwrap_or_else(|error| panic!("{statement}: {error}"));
        }
        drop(session);
        check(&db, "after the writes");
        db.wal_checkpoint().unwrap();
        check(&db, "after a checkpoint");
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::open(path).unwrap_or_else(|error| panic!("the next open: {error}"));
        assert!(db.open_warnings().is_empty(), "{:?}", db.open_warnings());
        check(&db, "after the next open");
        db.close().unwrap();
    });
}
