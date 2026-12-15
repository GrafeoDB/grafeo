//! `GrafeoDB::validate()` reads the whole database file and checks it, every part on its own and
//! against the others, as an open of 0.6.3 did. An open does not read the rows, so a file whose
//! parts disagree can open: a value, a label or a list of edges for a node that does not exist
//! shows in no query, and `validate()` refuses the file.
//!
//! The disagreeing files are put together from two that this build wrote: one with a node, and the
//! same one after the node was deleted. Every chunk is one a checkpoint wrote, behind its own
//! checksum, so only the checks between parts can see what is wrong.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main validate_reads_the_file::
//! ```

#![cfg(all(feature = "grafeo-file", feature = "wal", feature = "gql"))]

use std::path::{Path, PathBuf};

use grafeo_common::storage::{ChunkKind, ChunkMeta, ChunkNamespace, SectionType};
use grafeo_common::utils::error::{Error, ErrorCode};
use grafeo_engine::{Config, GrafeoDB};

use crate::common::rewrite::rewrite_section;

/// What the file says of a node that does not exist.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Leftover {
    /// A value, of a property with an index.
    Value,
    /// A label.
    Label,
    /// The list of its outgoing edges.
    Adjacency,
    /// An edge that ends at it, also in the list of the node the edge starts at.
    Edge,
}

impl Leftover {
    /// What the node has before it is deleted.
    fn node(self) -> &'static str {
        match self {
            Self::Value => "INSERT ({stars: 8})",
            Self::Label => "INSERT (:Repository:Fork)",
            Self::Adjacency => {
                "MATCH (r:Repository {name: 'Nucleus'}) INSERT ({name: 'PiperNet'})-[:DEPENDS_ON]->(r)"
            }
            Self::Edge => {
                "MATCH (r:Repository {name: 'Nucleus'}) INSERT (r)-[:DEPENDS_ON]->({name: 'PiperNet'})"
            }
        }
    }

    /// Whether the chunk holds what stays in the file.
    fn holds(self, chunk: &ChunkMeta) -> bool {
        match self {
            Self::Value => {
                chunk.kind == ChunkKind::Column && chunk.namespace == ChunkNamespace::NodeProperties
            }
            Self::Label => chunk.namespace == ChunkNamespace::NodeLabels,
            Self::Adjacency => chunk.namespace == ChunkNamespace::OutgoingAdjacency,
            Self::Edge => matches!(
                chunk.namespace,
                ChunkNamespace::EdgeStructure | ChunkNamespace::OutgoingAdjacency
            ),
        }
    }
}

/// The chunks of the rows in the file at `path`.
fn row_chunks(path: &Path) -> Vec<(ChunkMeta, Vec<u8>)> {
    let mut chunks = Vec::new();
    rewrite_section(path, SectionType::LpgStore, |section| {
        chunks.clone_from(&section.chunks);
    });
    chunks
}

/// Two files in `dir`: one without the node of `leftover`, and the same one with what `leftover`
/// says of it.
fn sound_and_disagreeing(dir: &Path, leftover: Leftover) -> (PathBuf, PathBuf) {
    let (sound, with_node) = (dir.join("sound.grafeo"), dir.join("with-node.grafeo"));
    let db = GrafeoDB::open(&sound).unwrap();
    db.create_property_index("stars").unwrap();
    db.execute(
        "INSERT (:Repository {name: 'Nucleus', stars: 7})-[:DEPENDS_ON {since: 2014}]->\
         (:Repository:Fork {name: 'Middle-Out', stars: 9})",
    )
    .unwrap();
    db.execute(leftover.node()).unwrap();
    db.close().unwrap();
    std::fs::copy(&sound, &with_node).unwrap();
    let db = GrafeoDB::open(&sound).unwrap();
    db.execute("MATCH (n) WHERE n.name IS NULL OR n.name = 'PiperNet' DETACH DELETE n")
        .unwrap();
    let left = db.execute("MATCH (n) RETURN count(n)").unwrap();
    assert_eq!(format!("{:?}", left.rows()), "[[Int64(2)]]", "{leftover:?}");
    db.close().unwrap();

    let kept: Vec<_> = row_chunks(&with_node)
        .into_iter()
        .filter(|(meta, _)| leftover.holds(meta))
        .collect();
    let disagreeing = dir.join("disagreeing.grafeo");
    std::fs::copy(&sound, &disagreeing).unwrap();
    let mut replaced = 0;
    rewrite_section(&disagreeing, SectionType::LpgStore, |section| {
        for (meta, bytes) in &kept {
            let same = |other: &ChunkMeta| {
                (other.kind, other.namespace, other.graph_id, other.column_id)
                    == (meta.kind, meta.namespace, meta.graph_id, meta.column_id)
            };
            let chunk = section
                .chunks
                .iter_mut()
                .find(|(other, _)| same(other))
                .unwrap_or_else(|| panic!("{leftover:?}: the sound file has no {meta:?}"));
            replaced += usize::from(chunk.1 != *bytes);
            *chunk = (*meta, bytes.clone());
        }
    });
    assert!(replaced > 0, "{leftover:?}: the chunks say nothing more");
    (sound, disagreeing)
}

/// What queries say of every part, in each way a plan can read it.
fn answers(db: &GrafeoDB) -> Vec<String> {
    [
        "MATCH (n) RETURN id(n), labels(n), properties(n) ORDER BY id(n)",
        "MATCH (n) RETURN count(n), count(n.stars), sum(n.stars), min(n.name), max(n.name)",
        "MATCH (n:Fork) RETURN n.name ORDER BY n.name",
        "MATCH (n:Repository) RETURN count(n)",
        "MATCH (n) WHERE n.stars = 8 RETURN id(n)",
        "MATCH (n) WHERE n.stars = 9 RETURN n.name",
        "MATCH (n) WHERE n.stars > 7 RETURN n.name ORDER BY n.name",
        "MATCH (a)-[e]->(b) RETURN id(a), type(e), properties(e), id(b) ORDER BY id(e)",
        "MATCH (a)<-[e]-(b) RETURN id(a), id(b) ORDER BY id(e)",
        "MATCH (a)-[:DEPENDS_ON]-(b) RETURN count(*)",
        "MATCH ()-[e:DEPENDS_ON]->() RETURN count(e)",
    ]
    .iter()
    .map(|query| {
        let result = db
            .execute(query)
            .unwrap_or_else(|error| panic!("{query}: {error}"));
        format!("{query}: {:?}", result.rows())
    })
    .collect()
}

/// Damage of the file at `path`, which the error names.
fn assert_refused(error: &Error, path: &Path, what: &str) {
    let code = error.error_code();
    assert_eq!(code, ErrorCode::StorageCorrupted, "{what}: {error:?}");
    let text = error.to_string();
    assert!(text.contains(&*path.to_string_lossy()), "{what}: {text}");
}

/// A file in which a value, a label or a list of edges is there for a node that is not, or an edge
/// ends at one, is refused by the open or by `validate()`. One that opens answers every query as if
/// the first three were not there.
#[test]
fn parts_that_disagree_are_refused() {
    for leftover in [
        Leftover::Value,
        Leftover::Label,
        Leftover::Adjacency,
        Leftover::Edge,
    ] {
        let dir = tempfile::tempdir().unwrap();
        let (sound, disagreeing) = sound_and_disagreeing(dir.path(), leftover);
        let db = GrafeoDB::open_read_only(&sound).unwrap();
        let found = db.validate().unwrap();
        assert!(found.errors.is_empty(), "{leftover:?}: {:?}", found.errors);
        let want = answers(&db);
        db.close().unwrap();

        for read_only in [true, false] {
            let what = format!("{leftover:?}, read-only: {read_only}");
            let opened = if read_only {
                GrafeoDB::open_read_only(&disagreeing)
            } else {
                GrafeoDB::open(&disagreeing)
            };
            let db = match opened {
                Ok(db) => db,
                Err(error) => {
                    assert_refused(&error, &disagreeing, &format!("{what}, the open"));
                    continue;
                }
            };
            if leftover != Leftover::Edge {
                assert_eq!(answers(&db), want, "{what}");
            }
            let error = db.validate().expect_err(&what);
            assert_refused(&error, &disagreeing, &format!("{what}, validate()"));
            db.close().unwrap();
        }
    }
}

/// A copy of `file` at `to` whose chunk of which rows are nodes is the one of `other`.
fn with_the_nodes_of(file: &Path, other: &Path, to: &Path) {
    let is_nodes = |meta: &ChunkMeta| meta.namespace == ChunkNamespace::NodeStructure;
    let nodes = row_chunks(other)
        .into_iter()
        .find(|(meta, _)| is_nodes(meta))
        .expect("the chunk of the nodes");
    std::fs::copy(file, to).unwrap();
    rewrite_section(to, SectionType::LpgStore, |section| {
        let chunks = &mut section.chunks;
        let chunk = chunks.iter_mut().find(|(meta, _)| is_nodes(meta));
        let chunk = chunk.expect("the chunk of the nodes");
        assert!(*chunk != nodes, "the same nodes");
        *chunk = nodes;
    });
}

/// A file that has more or fewer nodes than it says is refused by the open or by the first read of
/// them. One with another node in the place of one keeps the number, so a query can answer, and
/// `validate()` refuses it: the values of the lost one are of no node.
#[test]
fn other_nodes_than_the_file_says_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let [all, first_and_last, first_two, mixed] = ["all", "first-and-last", "first-two", "mixed"]
        .map(|name| dir.path().join(format!("{name}.grafeo")));
    let db = GrafeoDB::open(&all).unwrap();
    for name in ["Nucleus", "Middle-Out", "PiperNet"] {
        db.execute(&format!("INSERT (:Repository {{name: '{name}'}})"))
            .unwrap();
    }
    db.close().unwrap();
    for (path, deleted) in [(&first_and_last, "Middle-Out"), (&first_two, "PiperNet")] {
        std::fs::copy(&all, path).unwrap();
        let db = GrafeoDB::open(path).unwrap();
        db.execute(&format!(
            "MATCH (r:Repository {{name: '{deleted}'}}) DELETE r"
        ))
        .unwrap();
        db.close().unwrap();
    }

    for (what, file, nodes, same_number) in [
        ("one too few", &all, &first_two, false),
        ("one too many", &first_two, &all, false),
        ("another one", &first_and_last, &first_two, true),
    ] {
        with_the_nodes_of(file, nodes, &mixed);
        let db = match GrafeoDB::open_read_only(&mixed) {
            Ok(db) => db,
            Err(error) => {
                assert_refused(&error, &mixed, &format!("{what}, the open"));
                continue;
            }
        };
        if !same_number {
            for query in [
                "MATCH (r:Repository) RETURN r.name",
                "MATCH (n) RETURN id(n), labels(n)",
            ] {
                let what = format!("{what}, {query}");
                let error = db.execute(query).expect_err(&what);
                assert_refused(&error, &mixed, &what);
            }
        }
        let error = db.validate().expect_err(what);
        assert_refused(&error, &mixed, &format!("{what}, validate()"));
        db.close().unwrap();
    }
}

/// The streams of each graph that say something of its rows: how many there are, the range of the
/// values in each chunk, and how long the lists of edges are. An open trusts them unread.
const STATISTICS: [(&str, u32); 3] = [("the counts", 1), ("the ranges", 2), ("the lists", 3)];

/// The chunks of `stream` in the section's `chunks`, one per graph in a small file.
fn stream_chunks(
    chunks: &mut [(ChunkMeta, Vec<u8>)],
    stream: u32,
) -> impl Iterator<Item = &mut (ChunkMeta, Vec<u8>)> {
    chunks
        .iter_mut()
        .filter(move |(meta, _)| meta.kind == ChunkKind::Stream && meta.column_id == stream)
}

/// Statistics that read, but are those of the rows before a change, are refused as damage of the
/// file: a query could give a wrong answer from the counts and the ranges, and a slow plan from the
/// lengths of the lists.
#[test]
fn statistics_of_other_rows_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let [before, after, mixed] =
        ["before", "after", "mixed"].map(|name| dir.path().join(format!("{name}.grafeo")));
    let db = GrafeoDB::open(&after).unwrap();
    db.execute(
        "INSERT (:Repository:Fork {name: 'Nucleus', stars: 7})-[:DEPENDS_ON]->\
         (:Repository {name: 'Middle-Out', stars: 9})",
    )
    .unwrap();
    db.close().unwrap();
    std::fs::copy(&after, &before).unwrap();
    let db = GrafeoDB::open(&after).unwrap();
    for change in [
        "MATCH (r:Repository {name: 'Nucleus'}) REMOVE r:Fork",
        "MATCH (r:Repository {name: 'Middle-Out'}) SET r.stars = 90",
        "MATCH (a:Repository {name: 'Nucleus'}), (b:Repository {name: 'Middle-Out'}) \
         INSERT (a)-[:DEPENDS_ON]->(b)",
    ] {
        db.execute(change).unwrap();
    }
    db.close().unwrap();
    let mut old = row_chunks(&before);

    for (what, stream) in STATISTICS {
        std::fs::copy(&after, &mixed).unwrap();
        rewrite_section(&mixed, SectionType::LpgStore, |section| {
            let (_, bytes) = stream_chunks(&mut section.chunks, stream)
                .next()
                .expect(what);
            let (_, old) = stream_chunks(&mut old, stream).next().expect(what);
            assert!(bytes != old, "{what}: the change shows in them");
            bytes.clone_from(old);
        });
        let db = GrafeoDB::open_read_only(&mixed).unwrap();
        let error = db.validate().expect_err(what);
        assert_refused(&error, &mixed, what);
        db.close().unwrap();
    }
}

/// Statistics that do not read, or that the file lacks, are a warning for each graph, with the text
/// of the open's, and no error: the rows are whole. A checkpoint writes them again, and the file has
/// no warning left, in this database and in the next open.
#[test]
fn damaged_statistics_are_a_warning() {
    let lists = &STATISTICS[2..];
    for (missing, streams) in [(false, &STATISTICS[..]), (false, lists), (true, lists)] {
        let names: Vec<&str> = streams.iter().map(|(name, _)| *name).collect();
        println!("{names:?}, missing: {missing}");
        assert_a_warning(missing, streams);
    }
}

/// [`damaged_statistics_are_a_warning`] for the `streams` of both graphs, cut or left out.
fn assert_a_warning(missing: bool, streams: &[(&str, u32)]) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repositories.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    let session = db.session();
    for statement in [
        "INSERT (:Repository {name: 'Nucleus', stars: 7})-[:DEPENDS_ON]->(:Repository)",
        "CREATE GRAPH hooli",
        "USE GRAPH hooli",
        "INSERT (:Product {name: 'Hooli Box'})-[:REPLACES]->(:Product)",
    ] {
        session.execute(statement).unwrap();
    }
    drop(session);
    db.close().unwrap();
    rewrite_section(&path, SectionType::LpgStore, |section| {
        for (what, stream) in streams {
            let mut cut = 0;
            for (_, bytes) in stream_chunks(&mut section.chunks, *stream) {
                bytes.truncate(bytes.len() / 2);
                cut += 1;
            }
            assert_eq!(cut, 2, "{what} of two graphs");
            if missing {
                section.chunks.retain(|(meta, _)| {
                    meta.kind != ChunkKind::Stream || meta.column_id != *stream
                });
            }
        }
    });

    /// The texts of the warnings of damaged counts and ranges that `validate()` gives.
    fn warned(db: &GrafeoDB) -> Vec<String> {
        let found = db.validate().unwrap();
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        let mut texts: Vec<String> = found
            .warnings
            .into_iter()
            .filter(|warning| warning.code == "DAMAGED_STATISTICS")
            .map(|warning| warning.message)
            .collect();
        texts.sort();
        texts
    }
    for read_only in [true, false] {
        let db = if read_only {
            GrafeoDB::open_read_only(&path).unwrap()
        } else {
            GrafeoDB::open(&path).unwrap()
        };
        let mut told: Vec<String> = db.open_warnings().iter().map(ToString::to_string).collect();
        told.sort();
        assert_eq!(told.len(), 2, "one for each graph: {told:?}");
        let named = told.iter().filter(|text| text.contains("hooli"));
        assert_eq!(named.count(), 1, "{told:?}");
        for _ in 0..2 {
            assert_eq!(warned(&db), told, "read-only: {read_only}");
        }
        if !read_only {
            db.wal_checkpoint().unwrap();
            assert_eq!(warned(&db), [""; 0], "after the checkpoint");
        }
        db.close().unwrap();
    }
    let db = GrafeoDB::open_read_only(&path).unwrap();
    assert_eq!(db.open_warnings().len(), 0, "reopened");
    assert_eq!(warned(&db), [""; 0], "reopened");
    db.close().unwrap();
}

/// `validate()` reads a file larger than the memory limit without refusing it, again when asked
/// again, and finds nothing in a sound one.
#[test]
fn a_sound_file_larger_than_the_memory_limit_is_valid() {
    const LIMIT: usize = 16 * 1024 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("commits.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    // Text that does not compress, so the file is as large as it looks.
    db.execute(
        "UNWIND range(1, 60000) AS id INSERT (:Commit {id: id, digest: \
         toString(rand()) + toString(rand()) + toString(rand()) + toString(rand()) + \
         toString(rand()) + toString(rand()) + toString(rand()) + toString(rand()) + \
         toString(rand()) + toString(rand()) + toString(rand()) + toString(rand()) + \
         toString(rand()) + toString(rand()) + toString(rand()) + toString(rand()) + \
         toString(rand()) + toString(rand()) + toString(rand()) + toString(rand())})",
    )
    .unwrap();
    db.close().unwrap();
    let length = std::fs::metadata(&path).unwrap().len();
    assert!(length > LIMIT as u64, "the file takes {length} bytes");

    let config = Config::persistent(&path).with_memory_limit(LIMIT);
    let db = GrafeoDB::with_config(config).unwrap();
    for time in 1..=2 {
        let found = db.validate().unwrap_or_else(|error| panic!("{error}"));
        assert!(found.errors.is_empty(), "time {time}: {:?}", found.errors);
    }
    let count = db.execute("MATCH (c:Commit) RETURN count(c)").unwrap();
    assert_eq!(format!("{:?}", count.rows()), "[[Int64(60000)]]");
    db.close().unwrap();
}

/// `validate()` finds nothing in a sound database whose last changes no checkpoint has written:
/// rows the file has and the database no longer, and the other way round. Nor in one without a
/// file.
#[test]
fn changes_not_in_the_file_yet_are_valid() {
    let write = |db: &GrafeoDB| {
        db.execute(
            "INSERT (:Repository {name: 'Nucleus'})-[:DEPENDS_ON]->(:Repository {name: 'Middle-Out'})",
        )
        .unwrap();
    };
    let change = |db: &GrafeoDB| {
        for statement in [
            "MATCH (r:Repository {name: 'Middle-Out'}) DETACH DELETE r",
            "MATCH (r:Repository {name: 'Nucleus'}) SET r:Fork, r.stars = 7 \
             INSERT (r)-[:DEPENDS_ON]->(:Repository {name: 'PiperNet'})",
        ] {
            db.execute(statement).unwrap();
        }
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("repositories.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    write(&db);
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    change(&db);
    let before = answers(&db);
    for time in 1..=2 {
        let found = db.validate().unwrap();
        assert!(found.errors.is_empty(), "time {time}: {:?}", found.errors);
    }
    assert_eq!(answers(&db), before, "validate() changes nothing");
    db.close().unwrap();

    let db = GrafeoDB::new_in_memory();
    write(&db);
    change(&db);
    let found = db.validate().unwrap();
    assert!(found.errors.is_empty(), "in memory: {:?}", found.errors);
}
