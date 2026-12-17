//! Class test 1, the database file (class-tests design, 2026-11-05): damaged data is refused with
//! a named error, never a panic and never a silent default.
//!
//! The files hold every section of the catalogue (`tests/catalogue/section_type.txt`): three this
//! build writes (an LPG database with indexes and history, one compacted and then changed, an RDF
//! database with its ring) and released files for the sections only older releases wrote (the
//! compacted store, the search index sections). Every chunk of every section is damaged in turn,
//! and each damaged copy is opened read-only and read-write and read whole (every node, edge and
//! triple, the index lookups, the history):
//!
//! - **On disk**, which the chunk's checksum sees: a byte flipped at the chunk's first, middle and
//!   last byte, its first page zeroed, the file cut where it starts. The open, or a read after it,
//!   must fail with `Error::Corruption` naming the file, or read exactly what the undamaged file
//!   reads (a reader that rebuilds a derived section loses nothing). Damage to the data itself (the
//!   catalog, the nodes and edges, the triples) is refused by the open or by `validate()`, also
//!   where no read of the test meets it.
//! - **Behind a valid checksum** (the chunk written again, damaged, by a checkpoint): emptied, cut
//!   to half, given trailing bytes, a byte flipped, zeroed. Such a chunk can be a valid encoding
//!   (no records, or another value), so a reader cannot always tell; the rule is no panic and no
//!   internal error. An error that names the section (`Serialization`, "written by another
//!   version") is a refusal: the reader cannot tell damage from a newer release's bytes.
//!
//! What may write the file: a read-only open never does, and neither does an open that fails or a
//! read-write open whose read or `validate()` is refused (`Error::Corruption`, or `Serialization`
//! from a section).
//! A read-write open that succeeds and meets no refusal may save what it rebuilt (a vector index
//! the file did not hold) at its close, also when a read fails otherwise (a catalog decoded
//! behind a valid checksum that lost an index fails with `InvalidValue`). Each open is compared
//! with the bytes it found.
//! - **In 0.5.x bytes**, which every build still reads: a catalog held as one raw chunk, and a
//!   0.5.x WAL beside its file, with a string length past their data behind a valid checksum. The
//!   open must fail with `Error::Corruption` before allocating for the length, and leave the file
//!   and the WAL as they were.
//!
//! Every damage of every chunk runs, in CI too: the whole sweep takes seconds.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main damaged_files_refused::
//! ```

#![cfg(all(
    feature = "grafeo-file",
    feature = "gql",
    feature = "sparql",
    feature = "ring-index",
    feature = "vector-index",
    feature = "text-index"
))]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use grafeo_common::storage::{ChunkKind, ChunkMeta, SectionType};
use grafeo_common::testing::lengths;
use grafeo_common::types::EpochId;
use grafeo_common::utils::error::{Error, Result};
use grafeo_engine::{Config, GrafeoDB, GraphModel, HistoryRetention, OpenWarning};
use grafeo_storage::file::legacy::{LegacyContents, LegacyFile};
use grafeo_storage::file::v3::ImageReader;

use crate::common::rewrite::rewrite_section;
use grafeo_storage::file::GrafeoFileManager;

const SECTIONS: &str = include_str!("../../../tests/catalogue/section_type.txt");

fn names(file: &'static str) -> Vec<&'static str> {
    file.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect()
}

/// The files the test damages.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// Data, a property index, a vector and a text index, and history.
    Lpg,
    /// Compacted, then a node deleted and one added.
    Compacted,
    /// Triples, with the ring index.
    Rdf,
    /// A released LPG file of `tests/fixtures`.
    ReleasedLpg(&'static str),
}

const KINDS: [Kind; 6] = [
    Kind::Lpg,
    Kind::Compacted,
    Kind::Rdf,
    // The compacted store and its deletions, which 0.5 wrote.
    Kind::ReleasedLpg("released/0.5.44/compacted.grafeo"),
    // The vector and text index sections, which 0.6.0 development builds wrote.
    Kind::ReleasedLpg("search-indexes/0.6.0-dev/documents.grafeo"),
    // A vector index without its saved section, which its first use builds and the read-write
    // close saves.
    Kind::ReleasedLpg("released/0.6.3/vectors.grafeo"),
];

fn config(kind: Kind, path: &Path) -> Config {
    let config = Config::persistent(path);
    match kind {
        Kind::Lpg => config.with_history_retention(HistoryRetention::Forever),
        Kind::Compacted | Kind::ReleasedLpg(_) => config,
        Kind::Rdf => config.with_graph_model(GraphModel::Rdf),
    }
}

/// Builds the file of `kind` at `path`, and returns the epoch whose view the history read uses.
fn build(kind: Kind, path: &Path) -> EpochId {
    if let Kind::ReleasedLpg(fixture) = kind {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(fixture);
        std::fs::copy(source, path).unwrap();
        return EpochId::new(0);
    }
    let mut db = GrafeoDB::with_config(config(kind, path)).unwrap();
    let mut early = EpochId::new(0);
    match kind {
        Kind::Lpg => {
            db.execute(
                "INSERT (:Person {name: 'Vincent', age: 40})-[:KNOWS {since: 1994}]->\
                 (:Person {name: 'Jules', age: 38}), \
                 (:Doc {title: 'graphs', body: 'graph database engine', emb: vector([1.0, 0.0])}), \
                 (:Doc {title: 'web', body: 'python web framework', emb: vector([0.0, 1.0])})",
            )
            .unwrap();
            db.create_property_index("name").unwrap();
            db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb)")
                .unwrap();
            db.execute("CREATE INDEX doc_body FOR (n:Doc) ON (n.body) USING TEXT")
                .unwrap();
            early = db.current_epoch();
            db.execute("MATCH (n:Person {name: 'Jules'}) SET n.age = 39")
                .unwrap();
        }
        Kind::Compacted => {
            db.execute(
                "INSERT (:Person {name: 'Mia', age: 26})-[:KNOWS]->(:Person {name: 'Butch', age: 33}), \
                 (:Person {name: 'Marcus', age: 50})",
            )
            .unwrap();
            db.compact().unwrap();
            db.execute("MATCH (n:Person {name: 'Marcus'}) DETACH DELETE n")
                .unwrap();
            db.execute("INSERT (:Person {name: 'Django', age: 30})")
                .unwrap();
        }
        Kind::Rdf => {
            db.execute_sparql(
                "INSERT DATA { <urn:vincent> <urn:knows> <urn:jules> . \
                 <urn:vincent> <urn:name> \"Vincent\" . <urn:jules> <urn:age> 38 }",
            )
            .unwrap();
            db.rdf_store().rebuild_ring();
        }
        Kind::ReleasedLpg(_) => unreachable!("copied above"),
    }
    db.close().unwrap();
    early
}

/// Everything a reader of `kind` can read, written out: a damaged file that opens must read it
/// all the same, or fail with a corruption.
fn read_whole(db: &GrafeoDB, kind: Kind, early: EpochId) -> Result<Vec<String>> {
    let rows = |result: grafeo_engine::database::QueryResult| format!("{:?}", result.rows());
    let mut read = Vec::new();
    match kind {
        Kind::Lpg | Kind::Compacted | Kind::ReleasedLpg(_) => {
            for query in [
                "MATCH (n) RETURN labels(n), properties(n) ORDER BY id(n)",
                "MATCH (a)-[e]->(b) RETURN id(a), type(e), properties(e), id(b) ORDER BY id(e)",
                "MATCH (n:Person) WHERE n.name = 'Jules' RETURN n.age",
            ] {
                read.push(rows(db.execute(query)?));
            }
            if kind == Kind::Lpg {
                let near = db.vector_search("Doc", "emb", &[1.0, 0.1], 1, None, None)?;
                read.push(format!(
                    "{:?}",
                    near.iter().map(|hit| hit.0).collect::<Vec<_>>()
                ));
                let found = db.text_search("Doc", "body", "graph", 5, None)?;
                read.push(format!(
                    "{:?}",
                    found.iter().map(|hit| hit.0).collect::<Vec<_>>()
                ));
                let session = db.session();
                session.set_viewing_epoch(early);
                read.push(rows(session.execute(
                    "MATCH (n:Person) RETURN n.name, n.age ORDER BY n.name",
                )?));
            }
            if kind == Kind::ReleasedLpg("search-indexes/0.6.0-dev/documents.grafeo") {
                let near =
                    db.vector_search("Document", "embedding", &[3.0, 19.0, 88.0], 1, None, None)?;
                read.push(format!(
                    "{:?}",
                    near.iter().map(|hit| hit.0).collect::<Vec<_>>()
                ));
                let found = db.text_search("Document", "content", "canals", 5, None)?;
                read.push(format!(
                    "{:?}",
                    found.iter().map(|hit| hit.0).collect::<Vec<_>>()
                ));
            }
        }
        Kind::Rdf => {
            read.push(rows(db.execute_sparql(
                "SELECT ?s ?p ?o WHERE { ?s ?p ?o } ORDER BY ?s ?p ?o",
            )?));
        }
    }
    Ok(read)
}

/// One chunk of the file: its section, its index among the section's chunks, and where it is.
#[derive(Clone, Copy, Debug)]
struct Chunk {
    section: SectionType,
    kind: ChunkKind,
    index: usize,
    of: usize,
    offset: u64,
    length: u64,
    /// In a file 0.5 wrote, which this build reads but cannot write: damaged on disk only.
    legacy: bool,
}

/// The sections of a file 0.5 wrote, each one blob, found in the file by its bytes.
fn legacy_chunks(path: &Path) -> Vec<Chunk> {
    let LegacyContents::Sections(sections) =
        LegacyFile::open(path, None).unwrap().contents().unwrap()
    else {
        panic!("{}: a 0.5 file with sections", path.display());
    };
    let bytes = std::fs::read(path).unwrap();
    sections
        .into_iter()
        .filter(|(_, data)| !data.is_empty())
        .map(|(section, data)| {
            let at = bytes
                .windows(data.len())
                .position(|window| window == data.as_slice())
                .expect("a 0.5 section is stored as it reads");
            Chunk {
                section,
                kind: ChunkKind::Raw,
                index: 0,
                of: 1,
                offset: u64::try_from(at).unwrap(),
                length: u64::try_from(data.len()).unwrap(),
                legacy: true,
            }
        })
        .collect()
}

impl Chunk {
    /// Whether it holds data no other part of the file has. The streams of the node and edge
    /// section (counts and zones) are made again from the rows, as the index sections are.
    fn is_data(self) -> bool {
        match self.section {
            SectionType::Catalog
            | SectionType::RdfStore
            | SectionType::CompactStore
            | SectionType::OverlayDeletions => true,
            SectionType::LpgStore => self.kind != ChunkKind::Stream,
            _ => false,
        }
    }
}

fn chunks(path: &Path) -> Vec<Chunk> {
    let Ok(manager) = GrafeoFileManager::open_read_only(path, None) else {
        return legacy_chunks(path);
    };
    let root = manager.active_header().root;
    drop(manager);
    let file = std::fs::File::open(path).unwrap();
    let reader = ImageReader::open(&file, root, None).unwrap();
    let mut seen: Vec<(SectionType, usize)> = Vec::new();
    let mut found = Vec::new();
    for entry in reader.entries() {
        let index = match seen.iter_mut().find(|(s, _)| *s == entry.section_type) {
            Some((_, count)) => {
                *count += 1;
                *count - 1
            }
            None => {
                seen.push((entry.section_type, 1));
                0
            }
        };
        found.push(Chunk {
            section: entry.section_type,
            kind: entry.meta.kind,
            index,
            of: 0,
            offset: entry.offset,
            length: entry.length,
            legacy: false,
        });
    }
    for chunk in &mut found {
        chunk.of = seen.iter().find(|(s, _)| *s == chunk.section).unwrap().1;
    }
    found
}

/// Damage on disk, which the chunk's checksum sees.
#[derive(Clone, Copy, Debug)]
enum OnDisk {
    FlipFirst,
    FlipMiddle,
    FlipLast,
    ZeroFirstPage,
    CutHere,
}

/// Damage behind a valid checksum, written by a checkpoint.
#[derive(Clone, Copy, Debug)]
enum Decoded {
    Empty,
    Half,
    Trailing,
    FlipFirst,
    FlipMiddle,
    FlipLast,
    Zeros,
}

impl Decoded {
    fn apply(self, bytes: &mut Vec<u8>) {
        let flip = |bytes: &mut Vec<u8>, at: usize| {
            if let Some(byte) = bytes.get_mut(at) {
                *byte ^= 0x5A;
            }
        };
        let last = bytes.len().saturating_sub(1);
        match self {
            Decoded::Empty => bytes.clear(),
            Decoded::Half => bytes.truncate(bytes.len() / 2),
            Decoded::Trailing => bytes.extend_from_slice(&[0xFF; 8]),
            Decoded::FlipFirst => flip(bytes, 0),
            Decoded::FlipMiddle => flip(bytes, bytes.len() / 2),
            Decoded::FlipLast => flip(bytes, last),
            Decoded::Zeros => bytes.iter_mut().for_each(|byte| *byte = 0),
        }
    }
}

fn damage_on_disk(path: &Path, chunk: Chunk, damage: OnDisk) {
    let mut bytes = std::fs::read(path).unwrap();
    let start = usize::try_from(chunk.offset).unwrap();
    let length = usize::try_from(chunk.length).unwrap();
    match damage {
        OnDisk::FlipFirst => bytes[start] ^= 0x5A,
        OnDisk::FlipMiddle => bytes[start + length / 2] ^= 0x5A,
        OnDisk::FlipLast => bytes[start + length - 1] ^= 0x5A,
        OnDisk::ZeroFirstPage => {
            let end = (start + 4096).min(bytes.len());
            bytes[start..end].iter_mut().for_each(|byte| *byte = 0);
        }
        OnDisk::CutHere => bytes.truncate(start),
    }
    std::fs::write(path, bytes).unwrap();
}

/// Checkpoints the file again with every section of its active image, chunk for chunk, the
/// `index`th chunk of `section` damaged by `damage`.
fn damage_decoded(path: &Path, section: SectionType, index: usize, damage: Decoded) {
    rewrite_section(path, section, |target| {
        damage.apply(&mut target.chunks[index].1);
    });
}

/// What opening and reading a damaged copy gave.
enum Found {
    /// It read what the undamaged file reads.
    Same,
    /// A corruption naming the file.
    Refused,
    /// It read something else.
    Other(Vec<String>),
    /// Another error.
    Failed(Error),
    Panicked(String),
}

impl Found {
    fn show(&self) -> String {
        match self {
            Found::Same => "read the same".to_string(),
            Found::Refused => "refused as a corruption of the file".to_string(),
            Found::Other(read) => format!("read something else: {read:?}"),
            Found::Failed(error) => format!("failed: {error:?}"),
            Found::Panicked(message) => format!("panicked: {message}"),
        }
    }
}

/// One open of a damaged copy.
struct Opened {
    mode: &'static str,
    found: Found,
    /// Whether the open or `validate()` refused the file.
    refused: bool,
    /// Whether it changed the file where it must not (see the module docs).
    wrote: bool,
}

/// Opens `path` read-only, then read-write, reads it whole each time and validates it.
fn open_and_read(path: &Path, kind: Kind, early: EpochId, whole: &[String]) -> Vec<Opened> {
    let mut found = Vec::new();
    for mode in ["read-only", "read-write"] {
        let before = std::fs::read(path).unwrap();
        let mut opened = false;
        let mut refused = true;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let db = match mode {
                "read-only" => GrafeoDB::open_read_only(path)?,
                _ => GrafeoDB::with_config(config(kind, path))?,
            };
            opened = true;
            let read = read_whole(&db, kind, early);
            refused = matches!(db.validate(), Err(Error::Corruption(_)));
            read
        }));
        let found_here = match outcome {
            Ok(Ok(read)) if read == whole => Found::Same,
            Ok(Ok(read)) => Found::Other(read),
            Ok(Err(Error::Corruption(corruption))) if corruption.file.as_deref() == Some(path) => {
                Found::Refused
            }
            Ok(Err(error)) => Found::Failed(error),
            Err(panic) => Found::Panicked(
                panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
                    .unwrap_or_default(),
            ),
        };
        // A refusal: a corruption, or a section's bytes that do not decode
        // (`Serialization`), which a reader cannot tell from a newer release's.
        let kept = mode == "read-only"
            || !opened
            || refused
            || matches!(
                found_here,
                Found::Refused | Found::Failed(Error::Serialization(_))
            );
        let wrote = kept && std::fs::read(path).unwrap() != before;
        found.push(Opened {
            mode,
            found: found_here,
            refused,
            wrote,
        });
    }
    found
}

struct Built {
    kind: Kind,
    path: PathBuf,
    early: EpochId,
    whole: Vec<String>,
}

fn built(dir: &Path) -> Vec<Built> {
    KINDS
        .iter()
        .enumerate()
        .map(|(n, &kind)| {
            let path = dir.join(format!("file-{n}.grafeo"));
            let early = build(kind, &path);
            let db = GrafeoDB::open_read_only(&path).unwrap();
            let whole = read_whole(&db, kind, early).unwrap();
            drop(db);
            Built {
                kind,
                path,
                early,
                whole,
            }
        })
        .collect()
}

/// Sections no file of this test holds, with the reason.
const NOT_WRITTEN: &[(&str, &str)] = &[(
    "PropertyIndex",
    "no release writes it: property indexes are built from the rows at load, and the type is      named for memory tiering (`Config::with_section_tier`) only",
)];

#[test]
fn every_section_of_the_catalogue_is_in_a_file() {
    let dir = tempfile::tempdir().unwrap();
    let mut written = Vec::new();
    for file in built(dir.path()) {
        written.extend(
            chunks(&file.path)
                .iter()
                .map(|chunk| format!("{:?}", chunk.section)),
        );
    }
    let missing: Vec<&str> = names(SECTIONS)
        .into_iter()
        .filter(|name| !written.iter().any(|w| w == name))
        .filter(|name| !NOT_WRITTEN.iter().any(|(n, _)| n == name))
        .collect();
    assert!(
        missing.is_empty(),
        "sections no file holds: {missing:?}; build them, or list them in NOT_WRITTEN with the reason"
    );
}

#[test]
fn a_damaged_file_is_refused_or_reads_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    let mut checked = 0;
    for file in built(dir.path()) {
        let pristine = std::fs::read(&file.path).unwrap();
        let copy = dir.path().join("damaged.grafeo");
        for chunk in chunks(&file.path) {
            let at = format!(
                "{:?} {:?} chunk {} of {}",
                file.kind,
                chunk.section,
                chunk.index + 1,
                chunk.of
            );
            for damage in [
                OnDisk::FlipFirst,
                OnDisk::FlipMiddle,
                OnDisk::FlipLast,
                OnDisk::ZeroFirstPage,
                OnDisk::CutHere,
            ] {
                std::fs::write(&copy, &pristine).unwrap();
                damage_on_disk(&copy, chunk, damage);
                for opened in open_and_read(&copy, file.kind, file.early, &file.whole) {
                    let Opened {
                        mode,
                        found,
                        refused,
                        wrote,
                    } = opened;
                    checked += 1;
                    if wrote {
                        wrong.push(format!(
                            "{at}, {damage:?} on disk, {mode}: {}, and the file changed",
                            found.show()
                        ));
                    }
                    if chunk.is_data() && !refused {
                        wrong.push(format!(
                            "{at}, {damage:?} on disk, {mode}: neither the open nor validate() refused it"
                        ));
                    }
                    if !matches!(found, Found::Same | Found::Refused) {
                        wrong.push(format!(
                            "{at}, {damage:?} on disk, {mode}: {}",
                            found.show()
                        ));
                    }
                }
            }
            for damage in [
                Decoded::Empty,
                Decoded::Half,
                Decoded::Trailing,
                Decoded::FlipFirst,
                Decoded::FlipMiddle,
                Decoded::FlipLast,
                Decoded::Zeros,
            ] {
                if chunk.legacy {
                    continue;
                }
                std::fs::write(&copy, &pristine).unwrap();
                damage_decoded(&copy, chunk.section, chunk.index, damage);
                for opened in open_and_read(&copy, file.kind, file.early, &file.whole) {
                    let Opened {
                        mode, found, wrote, ..
                    } = opened;
                    if wrote {
                        wrong.push(format!(
                            "{at}, {damage:?} behind its checksum, {mode}: {}, and the file changed",
                            found.show()
                        ));
                    }
                    checked += 1;
                    let holds = match &found {
                        Found::Panicked(_) | Found::Failed(Error::Internal(_)) => false,
                        Found::Same | Found::Refused | Found::Other(_) | Found::Failed(_) => true,
                    };
                    if !holds {
                        wrong.push(format!(
                            "{at}, {damage:?} behind its checksum, {mode}: {}",
                            found.show()
                        ));
                    }
                }
            }
        }
    }
    assert!(checked > 100, "{checked} checked");
    assert!(
        wrong.is_empty(),
        "{} of {checked} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The counts and value ranges of a graph only speed things up. An open that finds them damaged
/// reads every row, says which graph's they are (read-only and in memory too, which leave the file
/// as it was), and the next read-write close writes them again, without a change of the user's.
#[test]
fn damaged_statistics_are_told_and_written_again() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pied-piper.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    db.execute("INSERT (:Dev {name: 'Jared'}), (:Dev {name: 'Gilfoyle'})")
        .unwrap();
    db.execute("CREATE GRAPH hooli").unwrap();
    let session = db.session();
    session.execute("USE GRAPH hooli").unwrap();
    session.execute("INSERT (:Dev {name: 'Gavin'})").unwrap();
    drop(session);
    db.close().unwrap();
    drop(db);
    let pristine = std::fs::read(&path).unwrap();

    let warned = |db: &GrafeoDB| -> Vec<(String, String)> {
        let warnings = db.open_warnings().iter();
        warnings
            .map(|warning| match warning {
                OpenWarning::DamagedStatistics { graph, .. } => {
                    assert_eq!(warning.code(), "DAMAGED_STATISTICS");
                    (graph.clone(), warning.to_string())
                }
                other => panic!("{other:?}"),
            })
            .collect()
    };
    let names = |db: &GrafeoDB, when: &str| {
        for (graph, want) in [(None, "Gilfoyle Jared"), (Some("hooli"), "Gavin")] {
            let session = db.session();
            if let Some(graph) = graph {
                session.execute(&format!("USE GRAPH {graph}")).unwrap();
            }
            let result = session
                .execute("MATCH (d:Dev) RETURN d.name ORDER BY d.name")
                .unwrap();
            let names: Vec<&str> = result
                .rows()
                .iter()
                .map(|row| row[0].as_str().unwrap())
                .collect();
            assert_eq!(names.join(" "), want, "{graph:?}, {when}");
        }
    };

    let streams: Vec<(u32, Chunk)> = {
        let manager = GrafeoFileManager::open_read_only(&path, None).unwrap();
        let root = manager.active_header().root;
        drop(manager);
        let file = std::fs::File::open(&path).unwrap();
        let reader = ImageReader::open(&file, root, None).unwrap();
        let entries = reader.entries().iter().map(|entry| entry.meta);
        entries
            .zip(chunks(&path))
            .filter(|(meta, chunk)| {
                chunk.section == SectionType::LpgStore && meta.kind == ChunkKind::Stream
            })
            .map(|(meta, chunk)| (meta.graph_id, chunk))
            .collect()
    };
    assert_eq!(streams.len(), 6, "the three streams of two graphs");
    for (graph, chunk) in streams {
        let (graph, named) = if graph == 0 {
            ("", "the default graph")
        } else {
            ("hooli", "graph \"hooli\"")
        };
        std::fs::write(&path, &pristine).unwrap();
        damage_on_disk(&path, chunk, OnDisk::FlipMiddle);
        let damaged = std::fs::read(&path).unwrap();
        for mode in ["read-only", "in memory", "read-write"] {
            let db = match mode {
                "read-only" => GrafeoDB::open_read_only(&path),
                "in memory" => GrafeoDB::open_in_memory(&path),
                _ => GrafeoDB::open(&path),
            }
            .unwrap();
            let when = format!("{chunk:?}, {mode}");
            let warnings = warned(&db);
            assert_eq!(warnings.len(), 1, "{when}: {warnings:?}");
            assert_eq!(warnings[0].0, graph, "{when}");
            assert!(warnings[0].1.contains(named), "{when}: {}", warnings[0].1);
            let mut found = db.validate().unwrap().warnings;
            found.retain(|warning| warning.code == "DAMAGED_STATISTICS");
            let found: Vec<_> = found.into_iter().map(|warning| warning.message).collect();
            // In memory there is no file to check.
            let told = warnings.iter().map(|(_, text)| text.clone());
            let want: Vec<_> = told.filter(|_| mode != "in memory").collect();
            assert_eq!(found, want, "{when}: validate()");
            names(&db, &when);
            db.close().unwrap();
            drop(db);
            let kept = std::fs::read(&path).unwrap() == damaged;
            assert_eq!(kept, mode != "read-write", "{when}: the file");
        }
        let db = GrafeoDB::open(&path).unwrap();
        assert_eq!(warned(&db), [], "{chunk:?}: written again");
        names(&db, "after the close");
        db.close().unwrap();
    }
}

/// The catalog of a released 0.5.44 file with the most strings: one blob, as 0.5.x wrote every
/// section.
fn released_catalog() -> Vec<u8> {
    ["closed.grafeo", "compacted.grafeo", "unflushed.grafeo"]
        .into_iter()
        .filter_map(|name| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/released/0.5.44")
                .join(name);
            let LegacyContents::Sections(sections) =
                LegacyFile::open(&path, None).unwrap().contents().unwrap()
            else {
                return None;
            };
            sections
                .into_iter()
                .find(|(section, _)| *section == SectionType::Catalog)
                .map(|(_, data)| data)
        })
        .max_by_key(|data| lengths::string_lengths(data).len())
        .expect("a released 0.5.44 file with a catalog")
}

/// A current file can hold a section as 0.5.x wrote it, one raw chunk, which every build still
/// reads. A string length in the catalog's past its data is refused as a corruption of the file
/// before anything is allocated for it (a decode that allocated first would abort the process),
/// and the file is left as it was; the chunk as written opens.
#[test]
fn a_string_length_past_the_data_of_a_raw_catalog_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("raw-catalog.grafeo");
    let early = build(Kind::Lpg, &path);
    let pristine = std::fs::read(&path).unwrap();
    let catalog = released_catalog();
    let strings = lengths::string_lengths(&catalog);
    assert!(!strings.is_empty(), "the released catalog names something");
    let damaged = lengths::with_huge_length(&catalog, strings[0]).unwrap();
    for (blob, is_damaged) in [(catalog, false), (damaged, true)] {
        std::fs::write(&path, &pristine).unwrap();
        rewrite_section(&path, SectionType::Catalog, |target| {
            target.chunks = vec![(ChunkMeta::raw(), blob)];
        });
        for opened in open_and_read(&path, Kind::Lpg, early, &[]) {
            let Opened {
                mode, found, wrote, ..
            } = opened;
            if is_damaged {
                assert!(matches!(found, Found::Refused), "{mode}: {}", found.show());
                assert!(!wrote, "{mode}: the file changed");
            } else {
                assert!(
                    !matches!(
                        found,
                        Found::Panicked(_) | Found::Failed(Error::Internal(_))
                    ),
                    "{mode}, as written: {}",
                    found.show()
                );
            }
        }
    }
}

/// A WAL as 0.5.x wrote it beside its file is replayed at the open. A string length in one of its
/// records past the data, behind a valid checksum, fails the open with a corruption, before
/// anything is allocated for it, and leaves the file and the WAL as they were.
#[test]
fn a_string_length_past_the_data_of_a_released_wal_record_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let released = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/released/0.5.44");
    let path = dir.path().join("unflushed.grafeo");
    std::fs::copy(released.join("unflushed.grafeo"), &path).unwrap();
    let wal = dir.path().join("unflushed.grafeo.wal");
    std::fs::create_dir(&wal).unwrap();
    let segment = wal.join("wal_00000000.log");
    let bytes = std::fs::read(released.join("unflushed.grafeo.wal/wal_00000000.log")).unwrap();

    // Frames: a length, the record, its CRC-32. The first record that holds a string gets a
    // length of 2^60 bytes for it, and a checksum that matches.
    let mut at = 0;
    let crafted = loop {
        let len =
            usize::try_from(u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())).unwrap();
        let record = &bytes[at + 4..at + 4 + len];
        if let Some(&string) = lengths::string_lengths(record).first() {
            let damaged = lengths::with_huge_length(record, string).unwrap();
            let mut frame = u32::try_from(damaged.len()).unwrap().to_le_bytes().to_vec();
            frame.extend_from_slice(&damaged);
            frame.extend_from_slice(&crc32fast::hash(&damaged).to_le_bytes());
            break [&bytes[..at], &frame[..], &bytes[at + 4 + len + 4..]].concat();
        }
        at += 4 + len + 4;
    };
    std::fs::write(&segment, &crafted).unwrap();
    let file = std::fs::read(&path).unwrap();

    for mode in ["read-only", "read-write"] {
        let outcome = catch_unwind(AssertUnwindSafe(|| match mode {
            "read-only" => GrafeoDB::open_read_only(&path).map(drop),
            _ => GrafeoDB::open(&path).map(drop),
        }));
        assert!(
            matches!(outcome, Ok(Err(Error::Corruption(_)))),
            "{mode}: {:?}",
            outcome.map(|result| result.map_err(|error| error.to_string()))
        );
        assert!(
            std::fs::read(&path).unwrap() == file,
            "{mode}: the file changed"
        );
        assert!(
            std::fs::read(&segment).unwrap() == crafted,
            "{mode}: the WAL changed"
        );
    }
}
