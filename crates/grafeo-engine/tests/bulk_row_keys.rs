//! The rows of a bulk write store exactly the properties they were given, whatever keys each row
//! has and in whatever order: the batch calls and the CSV loads, nodes and edges, over more than
//! one chunk, and after a reopen that replays the WAL.
//!
//! The rows mix key sets, a key that starts another (`name`, `names`), keys that are not ASCII,
//! a key of more than 256 bytes, a null (no property), a row with no properties and a row of
//! only a null.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main bulk_row_keys::
//! ```

#![cfg(all(feature = "gql", feature = "cypher"))]

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;

use grafeo_common::types::{EdgeId, NodeId, PropertyKey, Value};
use grafeo_engine::GrafeoDB;
use grafeo_engine::database::BatchEdge;
use grafeo_engine::loader::{Column, ColumnKind, EdgeLoad, EndKey, NodeLoad};

/// Rows past one bulk chunk, so a call's keys span chunks.
const ROWS: usize = 3_000;

/// A key past the 256 bytes below which a row's key is counted per row.
const LONG_KEY: &str = concat!(
    "weissman_score_of_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_",
    "middle_out_"
);

/// The properties of row `row`, nulls included, cycling through the shapes.
fn shape(row: usize) -> Vec<(&'static str, Value)> {
    match row % 6 {
        0 => vec![
            ("name", Value::from("Richard Hendricks")),
            ("names", Value::from("Richard")),
            ("straße", Value::from("Palo Alto")),
            ("role", Value::Null),
        ],
        1 => vec![
            ("straße", Value::from("Palo Alto")),
            ("name", Value::from("Jared Dunn")),
        ],
        2 => vec![],
        3 => vec![
            ("names", Value::from("Gilfoyle")),
            ("日付", Value::Int64(2014)),
        ],
        4 => vec![("role", Value::Null)],
        _ => vec![
            ("company", Value::from("Hooli")),
            ("日付", Value::Int64(1998)),
            ("names", Value::from("Gavin")),
            ("name", Value::from("Gavin Belson")),
            ("straße", Value::from("Mountain View")),
            (LONG_KEY, Value::Int64(52)),
        ],
    }
}

fn as_input(row: usize) -> HashMap<PropertyKey, Value> {
    shape(row)
        .into_iter()
        .map(|(key, value)| (PropertyKey::new(key), value))
        .collect()
}

/// What row `row` stores: its properties without the nulls.
fn stored(row: usize) -> BTreeMap<PropertyKey, Value> {
    shape(row)
        .into_iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| (PropertyKey::new(key), value))
        .collect()
}

fn node_properties(db: &GrafeoDB, id: NodeId) -> BTreeMap<PropertyKey, Value> {
    db.get_node(id)
        .unwrap()
        .unwrap_or_else(|| panic!("node {id:?}"))
        .properties
        .to_btree_map()
}

fn edge_properties(db: &GrafeoDB, id: EdgeId) -> BTreeMap<PropertyKey, Value> {
    db.get_edge(id)
        .unwrap()
        .unwrap_or_else(|| panic!("edge {id:?}"))
        .properties
        .to_btree_map()
}

/// Writes the batch rows: `ROWS` nodes, and an edge per node to the next one.
fn write_batches(db: &GrafeoDB) -> (Vec<NodeId>, Vec<EdgeId>) {
    let nodes = db
        .batch_create_nodes_with_props("Row", (0..ROWS).map(as_input).collect())
        .unwrap();
    let edges = db
        .batch_create_edges(
            (0..ROWS)
                .map(|row| BatchEdge {
                    properties: as_input(row),
                    ..BatchEdge::new(nodes[row], nodes[(row + 1) % ROWS], "NEXT")
                })
                .collect(),
        )
        .unwrap();
    (nodes, edges)
}

fn check_batches(db: &GrafeoDB, nodes: &[NodeId], edges: &[EdgeId]) {
    for row in 0..ROWS {
        assert_eq!(
            node_properties(db, nodes[row]),
            stored(row),
            "node row {row}"
        );
        assert_eq!(
            edge_properties(db, edges[row]),
            stored(row),
            "edge row {row}"
        );
    }
}

/// The CSV columns, after the key `id`; an empty field is no property.
const FIELDS: [&str; 6] = ["name", "names", "straße", "日付", "company", LONG_KEY];

/// The CSV text of the shapes, the key `id` first: every column for each row, empty where the
/// row has no value.
fn csv(first_columns: &str, ends: impl Fn(usize) -> String) -> String {
    let mut text = format!("{first_columns},{}\n", FIELDS.join(","));
    for row in 0..ROWS {
        let values: HashMap<&str, Value> = shape(row).into_iter().collect();
        let fields: Vec<String> = FIELDS
            .iter()
            .map(|field| match values.get(field) {
                Some(Value::String(text)) => text.to_string(),
                Some(Value::Int64(number)) => number.to_string(),
                _ => String::new(),
            })
            .collect();
        writeln!(text, "{},{}", ends(row), fields.join(",")).unwrap();
    }
    text
}

fn int64_columns(names: &[&str]) -> Vec<Column> {
    names
        .iter()
        .map(|name| Column {
            name: (*name).to_string(),
            kind: ColumnKind::Int64,
        })
        .collect()
}

/// The columns that are not strings.
fn kinds() -> Vec<Column> {
    int64_columns(&["id", "日付", LONG_KEY])
}

/// What CSV row `row` stores: its key and its properties without the nulls.
fn stored_with_id(row: usize) -> BTreeMap<PropertyKey, Value> {
    let mut properties = stored(row);
    properties.insert(
        PropertyKey::new("id"),
        Value::Int64(i64::try_from(row).unwrap()),
    );
    properties
}

/// Loads the CSV rows: `ROWS` nodes with the key `id`, and an edge per node to the next one.
fn load_csv(db: &GrafeoDB, dir: &Path) {
    let nodes = dir.join("rows.csv");
    std::fs::write(&nodes, csv("id", |row| row.to_string())).unwrap();
    let spec = NodeLoad {
        labels: vec!["Loaded".to_string()],
        key: Some("id".to_string()),
        columns: kinds(),
        ..NodeLoad::default()
    };
    db.load_nodes_csv(&nodes, &spec).unwrap();

    let edges = dir.join("next.csv");
    let text = csv("src,dst,id", |row| {
        format!("{row},{},{row}", (row + 1) % ROWS)
    });
    std::fs::write(&edges, text).unwrap();
    let end = |column: &str| EndKey {
        label: "Loaded".to_string(),
        property: "id".to_string(),
        column: column.to_string(),
    };
    let spec = EdgeLoad {
        edge_type: "LOADED_NEXT".to_string(),
        source: end("src"),
        target: end("dst"),
        columns: [kinds(), int64_columns(&["src", "dst"])].concat(),
        ..EdgeLoad::default()
    };
    db.load_edges_csv(&edges, &spec).unwrap();
}

/// The ids of what `query` returns, by the row each holds in its `id`.
fn ids_by_row(db: &GrafeoDB, query: &str) -> Vec<u64> {
    let mut ids = vec![u64::MAX; ROWS];
    for row in db.execute_cypher(query).unwrap().rows() {
        match (&row[0], &row[1]) {
            (Value::Int64(id), Value::Int64(at)) => {
                ids[usize::try_from(*at).unwrap()] = u64::try_from(*id).unwrap();
            }
            other => panic!("{query}: {other:?}"),
        }
    }
    assert!(ids.iter().all(|id| *id != u64::MAX), "{query}: every row");
    ids
}

fn check_csv(db: &GrafeoDB) {
    let nodes = ids_by_row(db, "MATCH (n:Loaded) RETURN id(n), n.id");
    let edges = ids_by_row(db, "MATCH ()-[r:LOADED_NEXT]->() RETURN id(r), r.id");
    for row in 0..ROWS {
        assert_eq!(
            node_properties(db, NodeId::new(nodes[row])),
            stored_with_id(row),
            "loaded node row {row}"
        );
        assert_eq!(
            edge_properties(db, EdgeId::new(edges[row])),
            stored_with_id(row),
            "loaded edge row {row}"
        );
    }
}

#[test]
fn bulk_rows_store_the_properties_they_were_given() {
    let db = GrafeoDB::new_in_memory();
    let (nodes, edges) = write_batches(&db);
    check_batches(&db, &nodes, &edges);

    let dir = tempfile::tempdir().unwrap();
    load_csv(&db, dir.path());
    check_csv(&db);
}

#[cfg(all(feature = "wal", feature = "grafeo-file"))]
mod replayed {
    use std::path::PathBuf;

    use grafeo_common::testing::child_process;
    use grafeo_common::types::{EdgeId, NodeId};
    use grafeo_engine::GrafeoDB;

    use super::{check_batches, check_csv, load_csv, write_batches};

    /// Tells the child process where its database is.
    const PATH_VAR: &str = "GRAFEO_BULK_ROW_KEYS_PATH";

    /// Child-process entry: writes the rows and exits without closing, so the reopen replays
    /// them from the WAL. A no-op when run directly.
    #[test]
    fn write_and_crash_child() {
        let Some(path) = std::env::var_os(PATH_VAR) else {
            return;
        };
        let path = PathBuf::from(path);
        let db = GrafeoDB::open(&path).unwrap();
        let (nodes, edges) = write_batches(&db);
        let ids: Vec<String> = nodes
            .iter()
            .map(|id| id.as_u64().to_string())
            .chain(edges.iter().map(|id| id.as_u64().to_string()))
            .collect();
        std::fs::write(path.with_extension("ids"), ids.join("\n")).unwrap();
        load_csv(&db, path.parent().unwrap());
        // Crash: no close, no checkpoint.
        std::process::exit(0);
    }

    #[test]
    fn bulk_rows_store_the_same_properties_after_a_replay() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hooli.grafeo");
        let status = child_process::run(
            grafeo_common::child_test!("write_and_crash_child").env(PATH_VAR, &path),
        )
        .unwrap();
        assert!(status.success(), "the child process failed");
        let mut wal = path.as_os_str().to_owned();
        wal.push(".wal");
        assert!(
            PathBuf::from(wal).exists(),
            "the crash left the WAL for the reopen to replay"
        );

        let ids: Vec<u64> = std::fs::read_to_string(path.with_extension("ids"))
            .unwrap()
            .lines()
            .map(|line| line.parse().unwrap())
            .collect();
        let (nodes, edges) = ids.split_at(super::ROWS);
        let nodes: Vec<NodeId> = nodes.iter().copied().map(NodeId::new).collect();
        let edges: Vec<EdgeId> = edges.iter().copied().map(EdgeId::new).collect();

        let db = GrafeoDB::open(&path).unwrap();
        check_batches(&db, &nodes, &edges);
        check_csv(&db);
    }
}
