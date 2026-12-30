//! A checkpoint and an open hold memory that does not grow with the database
//! (#429).
//!
//! Each section streams its chunks: a checkpoint writes them into the file as
//! the section produces them, and an open reads them one at a time. What the
//! two hold beyond the database is then a few chunks, plus the exceptions the
//! container format's "Memory" section documents (sorted ids and references,
//! 8 or 16 bytes per entity, and the 48-byte directory entry of each chunk).
//! A checkpoint that held a whole section, or an open that read one whole,
//! would hold as much again as that section.
//!
//! The global allocator of this test binary counts the bytes it hands out,
//! the highest count since a reset and the largest single request, and
//! forwards every call to the system allocator. Each test builds a database
//! twice, at two sizes ten times apart, and measures:
//!
//! - `close()`, which writes the final checkpoint: the peak above what was
//!   held before it (the database);
//! - the open of the file: the peak above what the open leaves held (the
//!   database it built).
//!
//! From the smaller to the larger database, that extra peak may grow by
//! twice what the documented exceptions grow by (a vector grown one push at
//! a time holds up to twice its length), plus a slack of four chunks (see
//! [`Scale`]); the open's also by a sixteenth of what it keeps more, for the
//! maps it builds (see [`MAP_GROWTH_DIVISOR`]). Measured on Windows with all
//! features and with the shipped set (`full` and `arrow-export`), the
//! checkpoint's extra peak grew by 0.20 to 0.40 MiB, at most 47 bytes for
//! each person added (a node and an edge with four values, for which the
//! Memory section allows 48), and the open's not at all; a section held
//! whole made it grow by 2.5 MiB (the vector topology) to 37 MiB (the RDF
//! triples).
//!
//! The tests write with chunk caps of 1,024 rows and 64 KiB ([`SCALE`]), so
//! each smaller database already spans tens of chunks, and each test runs
//! in a few seconds in a debug build. The default caps
//! allow 65,536 rows a chunk, and a chunk being written holds its rows as
//! values until it is encoded: for a column of small values, such as the
//! node labels, that is several MiB, bounded by the row cap and not by the
//! database (the checkpoint of the smaller database of the test at the
//! default caps holds 14 MiB above it). That test ([`DEFAULT_SCALE`]) needs
//! databases of a million rows to see past it, so it runs in release builds
//! only, before a release.
//!
//! The counters count every thread, so each test holds its turn for its
//! whole body, building included: a test that builds while another measures
//! adds its bytes to that measurement (`every_test_takes_its_turn_first`
//! checks it). nextest runs each test in a process of its own anyway.
//!
//! The tests build their databases in batches of 1,000 entities ([`BATCH`]),
//! one commit each: what a checkpoint and an open hold does not depend on
//! how many commits built the database (see [`BATCH`]).
//!
//! A CSV load (#450) holds the file's text and a chunk of parsed rows, not
//! every row: `a_csv_edge_load_holds_a_chunk_of_rows_not_the_file` loads
//! edge files four times apart and bounds the growth of the load's extra
//! peak by the growth of the text.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test peak_memory -- --nocapture
//! ```

#![cfg(all(feature = "grafeo-file", feature = "wal"))]
#![expect(
    unsafe_code,
    reason = "GlobalAlloc is an unsafe trait; this only forwards to System"
)]
#![allow(
    deprecated,
    reason = "the test reaches the row-group store and the RDF store themselves, which only the deprecated GrafeoDB::store() and GrafeoDB::rdf_store() give, until 0.7.0 makes them crate-private"
)]

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Mutex, MutexGuard, PoisonError};

use grafeo_common::storage::ChunkCaps;
use grafeo_common::testing::chunk_caps::with_chunk_caps;
use grafeo_common::types::{NodeId, PropertyKey, Value};
use grafeo_engine::database::BatchEdge;
use grafeo_engine::loader::{Column, ColumnKind, EdgeLoad, EndKey, LOAD_CHUNK_ROWS, NodeLoad};
use grafeo_engine::{Config, DurabilityMode, GrafeoDB};
use grafeo_storage::file::GrafeoFileManager;

#[cfg(feature = "vector-index")]
#[path = "common/rewrite.rs"]
mod rewrite;

// --- Counting ---------------------------------------------------------------------

/// Counts the bytes held through the global allocator, the most held since
/// the last [`reset`](counting::reset), and the largest single request.
mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static CURRENT: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    static LARGEST: AtomicUsize = AtomicUsize::new(0);

    /// Forwards every call to [`System`] and counts what it hands out.
    pub struct Counting;

    fn requested(size: usize) {
        LARGEST.fetch_max(size, Ordering::Relaxed);
    }

    fn grew(by: usize) {
        let now = CURRENT.fetch_add(by, Ordering::Relaxed).wrapping_add(by);
        PEAK.fetch_max(now, Ordering::Relaxed);
    }

    fn shrank(by: usize) {
        CURRENT.fetch_sub(by, Ordering::Relaxed);
    }

    // SAFETY: every method passes its arguments unchanged to `System`, which
    // meets the trait's contract, and returns what `System` returned. The
    // counting touches atomics only and allocates nothing.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            requested(layout.size());
            // SAFETY: the caller meets `alloc`'s contract, which is `System`'s.
            let block = unsafe { System.alloc(layout) };
            if !block.is_null() {
                grew(layout.size());
            }
            block
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            requested(layout.size());
            // SAFETY: as in `alloc`.
            let block = unsafe { System.alloc_zeroed(layout) };
            if !block.is_null() {
                grew(layout.size());
            }
            block
        }

        unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
            // SAFETY: `block` was handed out by this allocator, so by
            // `System`, with `layout`.
            unsafe { System.dealloc(block, layout) };
            shrank(layout.size());
        }

        unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            requested(new_size);
            // SAFETY: as in `dealloc`, and the caller meets `realloc`'s
            // contract for `new_size`.
            let moved = unsafe { System.realloc(block, layout, new_size) };
            if !moved.is_null() {
                if new_size >= layout.size() {
                    grew(new_size - layout.size());
                } else {
                    shrank(layout.size() - new_size);
                }
            }
            moved
        }
    }

    /// The bytes held now.
    pub fn current() -> usize {
        CURRENT.load(Ordering::Relaxed)
    }

    /// The most bytes held since the last [`reset`].
    pub fn peak() -> usize {
        PEAK.load(Ordering::Relaxed)
    }

    /// The largest single request since the last [`reset`].
    pub fn largest() -> usize {
        LARGEST.load(Ordering::Relaxed)
    }

    /// Starts a measurement: the peak from what is held now, the largest
    /// request from 0.
    pub fn reset() {
        PEAK.store(current(), Ordering::Relaxed);
        LARGEST.store(0, Ordering::Relaxed);
    }
}

#[global_allocator]
static COUNTING: counting::Counting = counting::Counting;

/// The counters count every thread: each test holds its turn from its first
/// statement to its end.
static MEASURING: Mutex<()> = Mutex::new(());

fn measuring() -> MutexGuard<'static, ()> {
    MEASURING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a call held, in bytes.
#[derive(Debug, Clone, Copy)]
struct Measured {
    before: usize,
    after: usize,
    peak: usize,
    largest: usize,
}

impl Measured {
    /// The most the call held beyond what was held before it.
    fn above_before(&self) -> usize {
        self.peak.saturating_sub(self.before)
    }

    /// The most the call held beyond what it left held.
    fn above_after(&self) -> usize {
        self.peak.saturating_sub(self.after)
    }

    /// What the call left held.
    fn kept(&self) -> usize {
        self.after.saturating_sub(self.before)
    }
}

/// Runs `call` and measures what it held.
fn measure<T>(call: impl FnOnce() -> T) -> (T, Measured) {
    let before = counting::current();
    counting::reset();
    let result = call();
    let measured = Measured {
        before,
        after: counting::current(),
        peak: counting::peak(),
        largest: counting::largest(),
    };
    (result, measured)
}

fn mib(bytes: usize) -> String {
    format!("{:.2} MiB", bytes as f64 / f64::from(1 << 20))
}

// --- The bound --------------------------------------------------------------------

/// The chunk caps a test writes with and the sizes of its two databases.
#[derive(Debug, Clone, Copy)]
struct Scale {
    caps: ChunkCaps,
    /// The entities of the smaller database; the larger holds ten times as
    /// many.
    smaller: usize,
    /// What the extra peak may grow by besides the documented exceptions:
    /// four chunks of the byte cap. The chunks being written or read are
    /// bounded by the caps, but their high-water mark differs between two
    /// databases.
    slack: usize,
}

/// Caps of 1,024 rows and 64 KiB, and 2,000 entities against 20,000: the
/// smaller database spans two row groups and tens of chunks.
const SCALE: Scale = Scale {
    caps: ChunkCaps {
        max_rows: 1_024,
        max_bytes: 64 << 10,
    },
    smaller: 2_000,
    slack: 4 * (64 << 10),
};

/// The default caps (65,536 rows and 1 MiB), and two row groups against
/// twenty.
const DEFAULT_SCALE: Scale = Scale {
    caps: ChunkCaps::DEFAULT,
    smaller: 2 * 65_536,
    slack: 4 << 20,
};

/// The bytes the directory holds for each chunk (the Memory section names
/// them for a checkpoint; an open reads the same directory).
const DIRECTORY_ENTRY: usize = 48;

/// The bytes per entity of a test database that the container format's
/// Memory section lets each step hold, besides the chunks and the directory.
#[derive(Debug, Clone, Copy)]
struct Documented {
    checkpoint: usize,
    open: usize,
}

/// One database, built, checkpointed by `close()` and opened again.
#[derive(Debug)]
struct Run {
    entities: usize,
    /// Chunks of the image `close()` wrote.
    chunks: usize,
    file: u64,
    close: Measured,
    open: Measured,
}

impl Run {
    /// What the documented exceptions hold for this database, at `per_entity`
    /// bytes per entity.
    fn documented(&self, per_entity: usize) -> usize {
        per_entity * self.entities + DIRECTORY_ENTRY * self.chunks
    }

    fn describe(&self) -> String {
        format!(
            "{} entities, {} chunks, file {}: close held {} above the database \
             (largest request {}); open kept {} and held {} above it (largest request {})",
            self.entities,
            self.chunks,
            mib(usize::try_from(self.file).unwrap_or(usize::MAX)),
            mib(self.close.above_before()),
            mib(self.close.largest),
            mib(self.open.kept()),
            mib(self.open.above_after()),
            mib(self.open.largest),
        )
    }
}

/// Builds a database of `entities` entities with `build`, checkpoints it
/// with `close()` under `caps`, opens it again and hands it to `check`,
/// measuring the close and the open.
fn run(
    caps: ChunkCaps,
    entities: usize,
    build: &dyn Fn(&GrafeoDB, usize),
    check: &dyn Fn(&GrafeoDB, usize),
) -> Run {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("peak.grafeo");
    let config = || Config::persistent(&path).with_wal_durability(DurabilityMode::NoSync);

    let db = GrafeoDB::with_config(config()).unwrap();
    build(&db, entities);
    // `close()` builds and writes the sections on this thread, so with the
    // caps of this thread.
    let (closed, close) = with_chunk_caps(caps, || measure(|| db.close()));
    closed.unwrap();
    drop(db);

    let file = std::fs::metadata(&path).unwrap().len();
    let chunks = chunk_count(&path);
    let (db, open) = measure(|| GrafeoDB::with_config(config()).unwrap());
    check(&db, entities);
    db.close().unwrap();

    Run {
        entities,
        chunks,
        file,
        close,
        open,
    }
}

/// The chunks of the active image of the file at `path`.
fn chunk_count(path: &Path) -> usize {
    let manager = GrafeoFileManager::open_read_only(path, None).unwrap();
    let chunks = manager.image_stats().unwrap().chunks;
    manager.close().unwrap();
    chunks
}

/// The part of what an open keeps more that its extra peak may grow by:
/// a sixteenth. An open builds the store's maps as it reads, and a map that
/// grows holds its old table (half the new one) until it has moved: a
/// sawtooth in the database's size. With people of 200-byte biographies at
/// the test caps it measured 0, 3.5, 0, 3.4, 0 and 11.6 MiB at 20,000,
/// 60,000, 100,000, 140,000, 200,000 and 260,000 people, at most 2.3% of
/// what the open kept.
const MAP_GROWTH_DIVISOR: usize = 16;

/// Builds and measures a database of `scale.smaller` entities and one of ten
/// times as many, and asserts that the extra peak of the close and of the
/// open grows by at most twice what the `documented` exceptions grow by,
/// plus `scale.slack`, and for the open also [`MAP_GROWTH_DIVISOR`]'s part
/// of what it keeps more.
fn assert_flat(
    what: &str,
    scale: Scale,
    documented: Documented,
    build: &dyn Fn(&GrafeoDB, usize),
    check: &dyn Fn(&GrafeoDB, usize),
) {
    let _measuring = measuring();
    let small = run(scale.caps, scale.smaller, build, check);
    let large = run(scale.caps, 10 * scale.smaller, build, check);
    let report = format!(
        "{what}\n  smaller: {}\n  larger:  {}",
        small.describe(),
        large.describe()
    );
    eprintln!("{report}");

    let allowed = |per_entity: usize| {
        2 * large
            .documented(per_entity)
            .saturating_sub(small.documented(per_entity))
            + scale.slack
    };
    let close_growth = large
        .close
        .above_before()
        .saturating_sub(small.close.above_before());
    let close_allowed = allowed(documented.checkpoint);
    assert!(
        close_growth <= close_allowed,
        "the checkpoint of {what} held {} more above the database at ten times the size, \
         more than the {} the documented exceptions allow\n{report}",
        mib(close_growth),
        mib(close_allowed),
    );
    let open_growth = large
        .open
        .above_after()
        .saturating_sub(small.open.above_after());
    let open_allowed = allowed(documented.open)
        + large.open.kept().saturating_sub(small.open.kept()) / MAP_GROWTH_DIVISOR;
    assert!(
        open_growth <= open_allowed,
        "the open of {what} held {} more above the database at ten times the size, more \
         than the {} the documented exceptions and growing maps allow\n{report}",
        mib(open_growth),
        mib(open_allowed),
    );
}

// --- Data -------------------------------------------------------------------------

const PEOPLE: [&str; 5] = ["Alix", "Gus", "Vincent", "Mia", "Jules"];
const CITIES: [&str; 4] = ["Amsterdam", "Berlin", "Paris", "Prague"];

/// The entities a test adds per commit. The batches date from grafeo-core's
/// `tiered-storage` store (gone since 0.6.0), which gave every commit's epoch
/// an arena of 1 MiB for the life of the database (#433); they stay, as what
/// a checkpoint and an open hold does not depend on the commits.
const BATCH: usize = 1_000;

/// Hands `items` to `add` in batches of [`BATCH`].
fn in_batches<T>(items: impl Iterator<Item = T>, mut add: impl FnMut(Vec<T>)) {
    let mut items = items.peekable();
    while items.peek().is_some() {
        add(items.by_ref().take(BATCH).collect());
    }
}

/// A text of `length` bytes that no other `index` gives.
fn text_of(index: usize, length: usize) -> String {
    let mut text = format!(
        "{} {index} lives in {}. ",
        PEOPLE[index % PEOPLE.len()],
        CITIES[index % CITIES.len()]
    );
    while text.len() < length {
        text.push_str("Alix and Gus walk from Amsterdam to Berlin, Paris and Prague. ");
    }
    text.truncate(length);
    text
}

/// The next number of a fixed sequence (a linear congruential generator).
#[cfg(any(feature = "vector-index", feature = "text-index"))]
fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

/// The bytes of a literal of the RDF test: the data dominates the triples.
#[cfg(feature = "triple-store")]
const LITERAL: usize = 2_048;

/// 1,000 people against 10,000, with biographies of [`BIO`] bytes: 4 and 40
/// MiB of them. Fewer entities than the other tests, a bound from
/// grafeo-core's `tiered-storage` store (gone since 0.6.0), whose open put
/// every record into one arena chunk of 1 MiB (#433).
const PEOPLE_SCALE: Scale = Scale {
    smaller: 1_000,
    ..SCALE
};

/// The bytes of a biography: the data dominates the people.
const BIO: usize = 4_096;

/// Per person, a node with three values and an edge with one: the sorted ids
/// of each table (8 bytes per node or edge) and of each property column (8
/// bytes per value). An open holds what it builds.
const PERSON: Documented = Documented {
    checkpoint: 8 + 8 + 4 * 8,
    open: 0,
};

/// Adds `people` people with a name, an age and a biography of `bio` bytes,
/// each knowing the one before.
fn add_people(db: &GrafeoDB, people: usize, bio: usize) {
    let mut persons: Vec<NodeId> = Vec::with_capacity(people);
    in_batches(
        (0..people).map(|index| {
            HashMap::from([
                (
                    PropertyKey::from("name"),
                    Value::from(PEOPLE[index % PEOPLE.len()]),
                ),
                (
                    PropertyKey::from("age"),
                    Value::from(i64::try_from(19 + index % 88).unwrap()),
                ),
                (PropertyKey::from("bio"), Value::from(text_of(index, bio))),
            ])
        }),
        |batch| persons.extend(db.batch_create_nodes_with_props("Person", batch).unwrap()),
    );
    in_batches(
        persons.windows(2).map(|pair| {
            BatchEdge::new(pair[0], pair[1], "KNOWS").with_properties([("since", 1988_i64)])
        }),
        |batch| {
            db.batch_create_edges(batch).unwrap();
        },
    );
}

/// Checks that the people [`add_people`] added came back.
fn check_people(db: &GrafeoDB, people: usize, bio: usize) {
    assert_eq!(db.node_count().unwrap(), people, "every person came back");
    assert_eq!(
        db.edge_count().unwrap(),
        people - 1,
        "every KNOWS edge came back"
    );
    let last = NodeId::new(u64::try_from(people - 1).unwrap());
    assert_eq!(
        db.get_node(last)
            .unwrap()
            .and_then(|node| node.get_property("bio").cloned()),
        Some(Value::from(text_of(people - 1, bio))),
        "the last biography came back"
    );
}

// --- Tests ------------------------------------------------------------------------

/// People with a biography of [`BIO`] bytes (see [`PEOPLE_SCALE`]).
#[test]
fn checkpoint_and_open_memory_does_not_grow_with_the_lpg_store() {
    assert_flat(
        "the LPG store",
        PEOPLE_SCALE,
        PERSON,
        &|db, people| add_people(db, people, BIO),
        &|db, people| check_people(db, people, BIO),
    );
}

/// A full backup gathers a row group a batch of rows at a time: of four times
/// the people, all in one row group at the default caps, it holds less than half
/// of the biographies that come with them. What grows is the ids, the adjacency
/// and the open chunk of the edges, whose values are small. It held the values
/// of the whole row group.
#[test]
fn a_full_backup_holds_a_batch_of_a_row_group() {
    let _turn = measuring();
    let held = |people: usize| {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("peak.grafeo");
        let config = || Config::persistent(&path).with_wal_durability(DurabilityMode::NoSync);
        let db = GrafeoDB::with_config(config()).unwrap();
        add_people(&db, people, 1_024);
        db.close().unwrap();
        drop(db);
        let db = GrafeoDB::with_config(config()).unwrap();
        // The first one reads the database from its file.
        db.backup_full(&dir.path().join("first")).unwrap();
        let (backup, held) = measure(|| db.backup_full(&dir.path().join("second")));
        backup.unwrap();
        db.close().unwrap();
        held.above_before()
    };
    let (small, large) = (held(10_000), held(40_000));
    eprintln!(
        "a full backup of 10,000 people held {}, of 40,000 {}",
        mib(small),
        mib(large)
    );
    assert!(
        large.saturating_sub(small) < 30_000 * 1_024 / 2,
        "a full backup of 40,000 people held {}, of 10,000 {}",
        mib(large),
        mib(small)
    );
}

/// The same with the default chunk caps: 131,072 people against 1,310,720,
/// with biographies of 200 bytes (a row group of 65,536 people is then about
/// 13 MiB of biographies, 13 chunks of the byte cap). The larger database
/// holds about 2 GiB and the test writes about 1 GiB, so it is ignored in
/// normal runs; in a release build it takes a minute and a half. Run it
/// before a release, with the shipped features:
///
/// ```bash
/// cargo test --release -p grafeo-engine --features full,arrow-export \
///     --test peak_memory -- --ignored --nocapture
/// ```
#[test]
#[ignore = "release only: about 2 GiB of memory and 90 seconds in a release build"]
fn checkpoint_and_open_memory_does_not_grow_with_the_lpg_store_at_the_default_caps() {
    assert_flat(
        "the LPG store at the default caps",
        DEFAULT_SCALE,
        PERSON,
        &|db, people| add_people(db, people, 200),
        &|db, people| check_people(db, people, 200),
    );
}

/// Documents with an embedding of 16 dimensions, under an HNSW index whose
/// topology (up to 32 neighbors a node) outweighs the embeddings.
#[cfg(feature = "vector-index")]
#[test]
fn checkpoint_and_open_memory_does_not_grow_with_a_vector_index() {
    assert_flat(
        "a vector index",
        SCALE,
        // A sorted reference to each node of the topology (16 bytes), and
        // the LPG section's sorted ids of the nodes and of the embedding
        // column (8 bytes each).
        Documented {
            checkpoint: 16 + 8 + 8,
            open: 0,
        },
        &|db, documents| {
            let mut state = 88;
            in_batches(
                (0..documents).map(|_| {
                    (0..16)
                        .map(|_| (next(&mut state) % 1_000) as f32 / 1_000.0)
                        .collect()
                }),
                |batch| {
                    db.batch_create_nodes("Doc", "embedding", batch).unwrap();
                },
            );
            db.create_vector_index(
                "Doc",
                "embedding",
                Some(16),
                Some("euclidean"),
                Some(16),
                Some(32),
                None,
            )
            .unwrap();
        },
        &|db, documents| {
            let index = db
                .store()
                .unwrap()
                .get_vector_index("Doc", "embedding")
                .expect("the vector index came back");
            assert_eq!(index.len(), documents, "every node is in the index");
        },
    );
}

/// Documents of 40 words from a vocabulary of 1,024, under a text index
/// whose posting lists outweigh the texts.
#[cfg(feature = "text-index")]
#[test]
fn checkpoint_and_open_memory_does_not_grow_with_a_text_index() {
    assert_flat(
        "a text index",
        SCALE,
        // Writing: a copy of the document lengths (16 bytes a document), a
        // sorted copy of the posting list being written (16 bytes a posting,
        // at most one per document), and the LPG section's sorted ids of the
        // nodes and of the text column (8 bytes each); the references to the
        // terms (16 bytes a term) stay the same, as the vocabulary does.
        // Reading: each document's length and what is left of it to cover
        // (16 bytes a document).
        Documented {
            checkpoint: 16 + 16 + 8 + 8,
            open: 16,
        },
        &|db, documents| {
            let mut state = 19;
            in_batches(
                (0..documents).map(|_| {
                    let mut body = String::new();
                    for _ in 0..40 {
                        let term = usize::try_from(next(&mut state) % 1_024).unwrap();
                        let city = CITIES[term % CITIES.len()].to_lowercase();
                        write!(body, "{city}{term} ").unwrap();
                    }
                    HashMap::from([(PropertyKey::from("body"), Value::from(body))])
                }),
                |batch| {
                    db.batch_create_nodes_with_props("Doc", batch).unwrap();
                },
            );
            db.create_text_index("Doc", "body").unwrap();
        },
        &|db, documents| {
            assert_eq!(
                db.node_count().unwrap(),
                documents,
                "every document came back"
            );
            let found = db
                .text_search("Doc", "body", "amsterdam88", 3, None)
                .unwrap();
            assert_eq!(found.len(), 3, "the text index came back: {found:?}");
        },
    );
}

/// Triples whose objects are literals of [`LITERAL`] bytes.
#[cfg(feature = "triple-store")]
#[test]
fn checkpoint_and_open_memory_does_not_grow_with_rdf_triples() {
    use grafeo_core::graph::rdf::{Term, Triple};

    assert_flat(
        "RDF triples",
        SCALE,
        // A reference to every triple, sorted (8 bytes a triple), and the
        // file number of every dictionary term (4 bytes a term: a subject and
        // a literal a triple here, the predicate is one term).
        Documented {
            checkpoint: 8 + 2 * 4,
            open: 0,
        },
        &|db, triples| {
            let batch = (0..triples).map(|index| {
                Triple::new(
                    Term::iri(format!("http://grafeo.dev/person/{index}")),
                    Term::iri("http://grafeo.dev/bio"),
                    Term::literal(text_of(index, LITERAL)),
                )
            });
            assert_eq!(db.batch_insert_rdf(batch).unwrap(), triples);
        },
        &|db, triples| {
            assert_eq!(db.rdf_store().len(), triples, "every triple came back");
        },
    );
}

/// A text index stream that claims far more than it holds allocates only
/// for what it holds: a reader that trusted a count with an allocation
/// would ask for 256 MiB here, which a machine that commits memory lazily
/// grants without a sign.
#[cfg(feature = "text-index")]
#[test]
fn a_text_index_stream_that_claims_huge_counts_allocates_only_for_what_it_holds() {
    use std::sync::Arc;

    use grafeo_common::storage::{
        ChunkMeta, ImageSource, MemoryImage, Section, SectionSink, SectionType,
    };
    use grafeo_core::index::text::{BM25Config, InvertedIndex, TextIndexSection};
    use parking_lot::RwLock;

    /// 2^24 documents or postings of 16 bytes each, or a term of 2^28
    /// bytes: 256 MiB if allocated up front.
    const HUGE_COUNT: u64 = 1 << 24;
    const HUGE_LENGTH: u32 = 1 << 28;
    /// Far below the 256 MiB, far above what reading the few bytes present
    /// needs.
    const BOUND: usize = 1 << 20;

    fn index(text: &str) -> Arc<RwLock<InvertedIndex>> {
        let mut index = InvertedIndex::new(BM25Config::default());
        if !text.is_empty() {
            index.insert(NodeId::new(3), text);
        }
        Arc::new(RwLock::new(index))
    }

    /// The stream header: BM25 parameters, the total length, the document
    /// count and the term count.
    fn header(total_length: u64, documents: u64, terms: u64) -> Vec<u8> {
        let mut stream = Vec::new();
        stream.extend_from_slice(&1.2_f64.to_le_bytes());
        stream.extend_from_slice(&0.75_f64.to_le_bytes());
        stream.extend_from_slice(&total_length.to_le_bytes());
        stream.extend_from_slice(&documents.to_le_bytes());
        stream.extend_from_slice(&terms.to_le_bytes());
        stream
    }

    /// Node 3 as the one document, of length 3.
    fn one_document(stream: &mut Vec<u8>) {
        stream.extend_from_slice(&3_u64.to_le_bytes());
        stream.extend_from_slice(&3_u32.to_le_bytes());
    }

    let _turn = measuring();
    // The metadata chunk a checkpoint writes for an index on `Doc.body`.
    let written = TextIndexSection::new(vec![("Doc:body".to_string(), index("Paris"))]);
    let image = MemoryImage::from_sections(&[&written as &dyn Section]).unwrap();
    let meta = image
        .section_source(SectionType::TextIndex)
        .expect("the image holds the text index section")
        .fetch(0)
        .unwrap();

    let mut documents = header(3, HUGE_COUNT, 1);
    one_document(&mut documents);

    let mut postings = header(3, 1, 1);
    one_document(&mut postings);
    postings.extend_from_slice(&5_u32.to_le_bytes());
    postings.extend_from_slice(b"paris");
    postings.extend_from_slice(&HUGE_COUNT.to_le_bytes());
    postings.extend_from_slice(&3_u64.to_le_bytes());
    postings.extend_from_slice(&3_u32.to_le_bytes());

    let mut term = header(3, 1, 1);
    one_document(&mut term);
    term.extend_from_slice(&HUGE_LENGTH.to_le_bytes());
    term.extend_from_slice(b"paris");

    for (what, claimed, stream) in [
        ("a document count", HUGE_COUNT, documents),
        ("a posting count", HUGE_COUNT, postings),
        ("a term length", u64::from(HUGE_LENGTH), term),
    ] {
        let mut image = MemoryImage::new();
        image
            .begin_section(SectionType::TextIndex, written.version())
            .unwrap();
        image.write_chunk(ChunkMeta::meta(), &meta).unwrap();
        image
            .write_chunk(ChunkMeta::stream_piece(0, 0, 0), &stream)
            .unwrap();
        let source = image.section_source(SectionType::TextIndex).unwrap();
        let mut section = TextIndexSection::new(vec![("Doc:body".to_string(), index(""))]);

        let (read, measured) = measure(|| section.read_from(&*source));
        eprintln!("{what}: largest request {} bytes", measured.largest);
        let error = read
            .expect_err("the stream ends before what it claims")
            .to_string();
        assert!(
            error.contains("ends before"),
            "{what}: the read fails where the stream ends: {error}"
        );
        assert!(
            measured.largest < BOUND,
            "{what} of {claimed}: the read asked for {} bytes at once",
            measured.largest
        );
    }
}

/// A snapshot whose label claims 256 MiB allocates only for what it holds:
/// an import that trusted the length would ask for the 256 MiB at once,
/// which a machine that commits memory lazily grants without a sign.
#[test]
fn a_snapshot_that_claims_a_huge_string_allocates_only_for_what_it_holds() {
    const CLAIMED: u64 = 1 << 28;
    const BOUND: usize = 1 << 20;
    fn encode<T: serde::Serialize + ?Sized>(value: &T) -> Vec<u8> {
        bincode::serde::encode_to_vec(value, bincode::config::standard()).unwrap()
    }

    let _turn = measuring();
    let db = GrafeoDB::new_in_memory();
    db.create_node(&["Hooli"]).unwrap();
    let snapshot = db.export_snapshot().unwrap();
    let label = encode("Hooli");
    let at = snapshot
        .windows(label.len())
        .position(|window| window == label)
        .expect("the label is in the snapshot");
    let crafted = [&snapshot[..at], &encode(&CLAIMED)[..], &snapshot[at + 1..]].concat();

    let (imported, measured) = measure(|| GrafeoDB::import_snapshot(&crafted));
    eprintln!(
        "a label of {CLAIMED} bytes: largest request {} bytes",
        measured.largest
    );
    assert!(imported.is_err(), "the label ends before what it claims");
    assert!(
        measured.largest < BOUND,
        "the import asked for {} bytes at once",
        measured.largest
    );
}

/// The same crafted snapshot given to `restore_snapshot`: refused with a serialization error
/// before allocating for the claimed string, and the database keeps what it held.
#[test]
fn a_restore_of_a_snapshot_that_claims_a_huge_string_allocates_only_for_what_it_holds() {
    const CLAIMED: u64 = 1 << 28;
    const BOUND: usize = 1 << 20;
    fn encode<T: serde::Serialize + ?Sized>(value: &T) -> Vec<u8> {
        bincode::serde::encode_to_vec(value, bincode::config::standard()).unwrap()
    }

    let _turn = measuring();
    let source = GrafeoDB::new_in_memory();
    source.create_node(&["Hooli"]).unwrap();
    let snapshot = source.export_snapshot().unwrap();
    let label = encode("Hooli");
    let at = snapshot
        .windows(label.len())
        .position(|window| window == label)
        .expect("the label is in the snapshot");
    let crafted = [&snapshot[..at], &encode(&CLAIMED)[..], &snapshot[at + 1..]].concat();

    let db = GrafeoDB::new_in_memory();
    db.create_node(&["PiedPiper"]).unwrap();
    db.create_node(&["PiedPiper"]).unwrap();
    let (restored, measured) = measure(|| db.restore_snapshot(&crafted));
    assert!(
        matches!(
            restored,
            Err(grafeo_common::utils::error::Error::Serialization(_))
        ),
        "a serialization error: {restored:?}"
    );
    assert!(
        measured.largest < BOUND,
        "the restore asked for {} bytes at once",
        measured.largest
    );
    assert_eq!(
        db.node_count().unwrap(),
        2,
        "the refused restore changed nothing"
    );
}

/// A vector index topology whose node claims `u32::MAX` levels is refused
/// as truncated, reserving only for the level headers it holds: a decode that
/// trusted the count would ask for about 100 GB at once, which a machine with
/// a large page file can grant.
#[cfg(feature = "vector-index")]
#[test]
fn a_topology_that_claims_every_level_allocates_only_for_what_it_holds() {
    use grafeo_core::index::vector::paged_topology::{deserialize_topology, serialize_topology};
    let _turn = measuring();
    let mut bytes = serialize_topology(None, 0, &[(NodeId::new(1), vec![vec![]])]);
    // The node's level count: after the 32-byte header and its 16-byte index entry.
    bytes[48..52].copy_from_slice(&u32::MAX.to_le_bytes());

    let (decoded, measured) = measure(|| deserialize_topology(bytes::Bytes::from(bytes)));
    assert!(decoded.is_err(), "the levels end before what it claims");
    assert!(
        measured.largest < 1 << 20,
        "the decode asked for {} bytes at once",
        measured.largest
    );
}

/// A saved vector index whose metadata claims 64 full row groups (4,194,304 members) allocates
/// only for what the file holds, and the index is built from the rows: an open that sized
/// the index by the claimed count would ask for hundreds of MiB at once, before any piece is
/// checked and outside the memory account.
#[cfg(feature = "vector-index")]
#[test]
fn a_saved_vector_index_that_claims_huge_groups_allocates_only_for_what_it_holds() {
    use grafeo_common::storage::SectionType;
    use grafeo_core::graph::rowgroup::ROWS_PER_GROUP;
    use grafeo_core::graph::rowgroup::saved::{encode_meta, read_meta};

    const BOUND: usize = 16 << 20;

    let _turn = measuring();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.grafeo");
    {
        let db = GrafeoDB::with_config(Config::persistent(&path)).unwrap();
        for (name, emb) in [("Gilfoyle", "[1.0, 0.0]"), ("Dinesh", "[0.0, 1.0]")] {
            db.execute(&format!(
                "INSERT (:Doc {{name: '{name}', emb: vector({emb})}})"
            ))
            .unwrap();
        }
        db.execute("CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'euclidean'")
            .unwrap();
        db.close().unwrap();
    }
    let manager = GrafeoFileManager::open(&path, None).unwrap();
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
    meta.indexes[0].groups = (0..64).map(|group| (group, ROWS_PER_GROUP)).collect();
    let bytes = encode_meta(&meta).unwrap();
    rewrite::rewrite_section(&path, SectionType::VectorStore, |section| {
        section
            .chunks
            .last_mut()
            .expect("the metadata chunk, last")
            .1 = bytes;
    });

    let (db, measured) = measure(|| GrafeoDB::with_config(Config::persistent(&path)).unwrap());
    eprintln!("largest request {} bytes", measured.largest);
    assert!(
        measured.largest < BOUND,
        "the open asked for {} at once",
        mib(measured.largest)
    );
    let index = db
        .store()
        .unwrap()
        .get_vector_index("Doc", "emb")
        .expect("the vector index, built from the rows");
    assert_eq!(index.len(), 2, "both docs are in the index");
    db.close().unwrap();
}

/// What an import holds at its peak beyond the snapshot it is given: the
/// database it builds and, while it builds it, the decoded snapshot, at most
/// twice the snapshot's size (the WebAssembly reference states it). Two
/// shapes: a graph of people, and a snapshot past 128 MiB of long texts.
/// Measured on Windows with all features: a snapshot of 11.13 MiB built a
/// database of 14.44 MiB and held 12.28 MiB more at its peak; one of
/// 136 MiB, a database of 136.05 MiB and 0.02 MiB more (its texts move
/// into the database).
#[test]
fn an_import_holds_the_snapshot_and_the_database_it_builds() {
    fn measured_import(snapshot: &[u8]) -> (GrafeoDB, Measured) {
        let (imported, measured) = measure(|| GrafeoDB::import_snapshot(snapshot).unwrap());
        eprintln!(
            "snapshot {}, database {}, peak above the snapshot {}, above the database {}",
            mib(snapshot.len()),
            mib(measured.kept()),
            mib(measured.above_before()),
            mib(measured.above_after()),
        );
        assert!(
            measured.above_after() <= 2 * snapshot.len(),
            "beyond the database it built, the import held {} for a snapshot of {}",
            mib(measured.above_after()),
            mib(snapshot.len())
        );
        (imported, measured)
    }

    let _turn = measuring();
    let db = GrafeoDB::new_in_memory();
    add_people(&db, 20_000, 512);
    let snapshot = db.export_snapshot().unwrap();
    drop(db);
    let (imported, _) = measured_import(&snapshot);
    check_people(&imported, 20_000, 512);
    drop(imported);

    let db = GrafeoDB::new_in_memory();
    for index in 0..136 {
        let text = format!("{index:08}{}", "x".repeat((1 << 20) - 8));
        let node = db.create_node(&["Blob"]).unwrap();
        db.set_node_property(node, "text", Value::from(text))
            .unwrap();
    }
    let snapshot = db.export_snapshot().unwrap();
    drop(db);
    assert!(snapshot.len() > 128 << 20);
    let (imported, _) = measured_import(&snapshot);
    assert_eq!(imported.node_count().unwrap(), 136);
}

/// An incremental backup and a restore read the log in pieces: ten times the log is no more memory,
/// in one incremental backup or spread over four, up to the end of the chain or to a commit inside
/// it (#673). The log is the changes of one text, so the database stays as small as it was, and the
/// growth may be one WAL segment, 1 MiB here; one that held an increment whole would grow by 36 MiB.
#[test]
fn backup_and_restore_memory_does_not_grow_with_the_log() {
    const SEGMENT: u64 = 1 << 20;
    const CALLS: &[&str] = &[
        "backup_incremental",
        "restore to the end",
        "restore to the middle",
    ];

    /// The most each of [`CALLS`] held, after `texts` changes of 64 KiB in `increments` backups.
    fn measured(texts: usize, increments: usize) -> [usize; 3] {
        let dir = tempfile::tempdir().unwrap();
        let backups = dir.path().join("backups");
        let config = Config::persistent(dir.path().join("live.grafeo"))
            .with_wal_durability(DurabilityMode::NoSync)
            .with_wal_segment_size(SEGMENT)
            .with_history_retention(grafeo_engine::HistoryRetention::Off);
        let db = GrafeoDB::with_config(config).unwrap();
        let node = db.create_node(&["Blob"]).unwrap();
        db.backup_full(&backups).unwrap();
        let text = |index: usize| Value::from(text_of(index, 64 << 10));
        let (mut held, mut middle) = (0, db.current_epoch());
        for index in 0..texts {
            db.set_node_property(node, "text", text(index)).unwrap();
            if index == texts / 2 {
                middle = db.current_epoch();
            }
            if (index + 1) % (texts / increments) == 0 {
                let (backup, taken) = measure(|| db.backup_incremental(&backups));
                backup.unwrap();
                held = held.max(taken.above_before());
            }
        }
        let end = db.current_epoch();
        db.close().unwrap();
        drop(db);
        let [to_the_end, to_the_middle] =
            [(end, texts - 1), (middle, texts / 2)].map(|(epoch, last)| {
                let path = dir.path().join(format!("restored{last}.grafeo"));
                let (restored, taken) =
                    measure(|| GrafeoDB::restore_to_epoch(&backups, epoch, &path));
                restored.unwrap();
                let db = GrafeoDB::open(&path).unwrap();
                let found = db.get_node(node).unwrap().unwrap();
                assert_eq!(found.get_property("text"), Some(&text(last)), "{last}");
                db.close().unwrap();
                taken.above_before()
            });
        [held, to_the_end, to_the_middle]
    }

    let _turn = measuring();
    for increments in [1, 4] {
        let [small, large] = [64, 640].map(|texts| measured(texts, increments));
        for ((call, small), large) in CALLS.iter().zip(small).zip(large) {
            eprintln!(
                "{increments} increments, {call}: {} for a log of 4 MiB, {} for one of 40 MiB",
                mib(small),
                mib(large)
            );
            assert!(
                large.saturating_sub(small) <= usize::try_from(SEGMENT).unwrap(),
                "{increments} increments, {call} held {} for a log of 40 MiB, {} for one of 4 MiB",
                mib(large),
                mib(small)
            );
        }
    }
}

/// The size of one transaction does not matter either. A restore copies it a frame at a time, so one
/// of 40 MiB is no more memory than one of 4 MiB. An incremental backup holds a transaction of up to
/// 8 MiB whole, as an open does, and reads a larger one in pieces.
#[test]
fn backup_and_restore_memory_does_not_grow_with_one_transaction() {
    let _turn = measuring();
    let [small, large] = [64, 640].map(|texts| {
        let dir = tempfile::tempdir().unwrap();
        let backups = dir.path().join("backups");
        let config = Config::persistent(dir.path().join("live.grafeo"))
            .with_wal_durability(DurabilityMode::NoSync)
            .with_history_retention(grafeo_engine::HistoryRetention::Off);
        let db = GrafeoDB::with_config(config).unwrap();
        db.create_node(&["Blob"]).unwrap();
        db.backup_full(&backups).unwrap();
        let text = |index: usize| Value::from(text_of(index, 64 << 10));
        let mut session = db.session();
        session.begin_transaction().unwrap();
        let mut last = None;
        for index in 0..texts {
            let node = session
                .create_node_with_props(&["Blob"], [("text", text(index))])
                .unwrap();
            last = Some(node);
        }
        session.commit().unwrap();
        drop(session);
        let (backup, taken) = measure(|| db.backup_incremental(&backups));
        backup.unwrap();
        let epoch = db.current_epoch();
        db.close().unwrap();
        drop(db);
        let path = dir.path().join("restored.grafeo");
        let (restored, restoring) = measure(|| GrafeoDB::restore_to_epoch(&backups, epoch, &path));
        restored.unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        assert_eq!(db.node_count().unwrap(), texts + 1);
        let found = db.get_node(last.unwrap()).unwrap().unwrap();
        assert_eq!(found.get_property("text"), Some(&text(texts - 1)));
        db.close().unwrap();
        eprintln!(
            "a commit of {} MiB: the backup held {}, the restore {}",
            texts / 16,
            mib(taken.above_before()),
            mib(restoring.above_before())
        );
        [taken.above_before(), restoring.above_before()]
    });
    let [backup, restore] = large;
    assert!(
        backup <= 9 << 20,
        "the backup held {} for a commit of 40 MiB",
        mib(backup)
    );
    assert!(
        restore.saturating_sub(small[1]) <= 1 << 20,
        "the restore held {} for a commit of 40 MiB, {} for one of 4 MiB",
        mib(restore),
        mib(small[1])
    );
}

/// A full backup writes its image a chunk at a time, as a checkpoint does, and a restore copies it
/// in pieces: ten times the database is no more memory than the container format's Memory section
/// allows a checkpoint.
#[test]
fn full_backup_and_restore_memory_does_not_grow_with_the_database() {
    let _turn = measuring();
    let Scale {
        caps,
        smaller,
        slack,
    } = PEOPLE_SCALE;
    let [small, large] = [smaller, 10 * smaller].map(|people| {
        let dir = tempfile::tempdir().unwrap();
        let backups = dir.path().join("backups");
        let config = Config::persistent(dir.path().join("live.grafeo"))
            .with_wal_durability(DurabilityMode::NoSync);
        let db = GrafeoDB::with_config(config).unwrap();
        add_people(&db, people, BIO);
        let epoch = db.current_epoch();
        let (backup, taken) = with_chunk_caps(caps, || measure(|| db.backup_full(&backups)));
        let image = backups.join(backup.unwrap().filename);
        db.close().unwrap();
        drop(db);
        let path = dir.path().join("restored.grafeo");
        let (restored, restoring) = measure(|| GrafeoDB::restore_to_epoch(&backups, epoch, &path));
        restored.unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        check_people(&db, people, BIO);
        db.close().unwrap();
        let documented = PERSON.checkpoint * people + DIRECTORY_ENTRY * chunk_count(&image);
        eprintln!(
            "{people} people: the backup held {}, the restore {}",
            mib(taken.above_before()),
            mib(restoring.above_before())
        );
        (taken.above_before(), restoring.above_before(), documented)
    });
    let grown = large.0.saturating_sub(small.0);
    let allowed = 2 * (large.2 - small.2) + slack;
    assert!(
        grown <= allowed,
        "the full backup held {} more, {} are allowed",
        mib(grown),
        mib(allowed)
    );
    let grown = large.1.saturating_sub(small.1);
    assert!(grown <= slack, "the restore held {} more", mib(grown));
}

/// `body` past its leading items and comments (`use`, `const`, `fn`).
fn first_statement(mut body: &str) -> &str {
    loop {
        body = body.trim_start();
        let end = if body.starts_with("//") {
            body.find('\n').unwrap()
        } else if body.starts_with("use ") || body.starts_with("const ") {
            body.find(';').unwrap()
        } else if body.starts_with("fn ") {
            let mut depth = 0;
            body.char_indices()
                .find(|&(_, c)| {
                    depth += match c {
                        '{' => 1,
                        '}' => -1,
                        _ => 0,
                    };
                    c == '}' && depth == 0
                })
                .unwrap()
                .0
        } else {
            return body;
        };
        body = &body[end + 1..];
    }
}

// --- Rows held before a write -----------------------------------------------------

/// Writes that hold their rows, which come one at a time from a lookup.
const HELD: [&str; 2] = [
    "UNWIND range(1, ROWS) AS i MATCH (n:W {i: i}) MERGE (:W {i: i + ROWS})",
    "UNWIND range(1, ROWS) AS i MATCH (n:W {i: i}) SET n.v = i WITH n, i WHERE n.v > 0 \
     MERGE (:Y {i: i})",
];

/// Runs `query` over `rows` indexed nodes and measures it.
fn write_of_held_rows(
    query: &str,
    rows: usize,
    config: Config,
) -> (Result<(), grafeo_common::utils::error::Error>, Measured) {
    let db = GrafeoDB::with_config(config).unwrap();
    db.execute(&format!(
        "UNWIND range(1, {rows}) AS i INSERT (:W {{i: i, v: 1}})"
    ))
    .unwrap();
    db.create_property_index("i").unwrap();
    let query = query.replace("ROWS", &rows.to_string());
    let (result, measured) = measure(|| db.execute(&query).map(drop));
    eprintln!(
        "{rows} rows held, `{query}`: extra peak {}",
        mib(measured.above_before())
    );
    (result, measured)
}

/// A held row costs its values, not the room of the chunk it came in: a lookup
/// gives a chunk per row, and one with room for 2,048 rows takes 170 KiB. With
/// what the write itself makes, 700 to 900 bytes a row were measured.
#[test]
fn rows_held_before_a_write_cost_their_values() {
    let _turn = measuring();
    for query in HELD {
        let peak = |rows| {
            let (result, measured) = write_of_held_rows(query, rows, Config::in_memory());
            result.unwrap_or_else(|error| panic!("{query}: {error}"));
            measured.above_before()
        };
        let (few, many) = (peak(2_000), peak(20_000));
        assert!(
            many.saturating_sub(few) <= 18_000 * 1_536,
            "{query}: from {} to {}",
            mib(few),
            mib(many)
        );
    }
}

/// The query memory limit stops such a statement near the limit: what it counts
/// for a held row is what the row takes, a list of 10,000 values included.
#[test]
fn rows_held_before_a_write_stop_at_the_query_limit() {
    let _turn = measuring();
    const KIB: usize = 1024;
    const LARGE_VALUES: &str = "UNWIND range(1, ROWS) AS i MATCH (n:W {i: i}) \
         WITH n, i, range(1, 10000 + i) AS big SET n.v = i \
         WITH n, i, big WHERE n.v > 0 MERGE (:Y {i: i, s: size(big)})";
    for (query, rows, limit, allowed) in [
        (HELD[0], 20_000, 256 * KIB, 1024 * KIB),
        (HELD[1], 20_000, 256 * KIB, 1024 * KIB),
        (LARGE_VALUES, 2_000, 16 * 1024 * KIB, 32 * 1024 * KIB),
    ] {
        let config = Config::in_memory().with_query_memory_limit(limit);
        let (result, measured) = write_of_held_rows(query, rows, config);
        let error = result.expect_err(query);
        assert_eq!(
            error.error_code().as_str(),
            "GRAFEO-S001",
            "{query}: {error}"
        );
        assert!(
            measured.above_before() <= allowed,
            "{query}: {} against a limit of {}",
            mib(measured.above_before()),
            mib(limit)
        );
    }
}

// --- The CSV loader (#450) -------------------------------------------------------

/// One edge load into an in-memory database of 2,000 people: its peak above
/// what it leaves held grows with the file's text and not with its rows,
/// which it parses and writes a chunk at a time. From three chunks of rows
/// to twelve, the extra peak may grow by the text's growth plus a slack of
/// 4 MiB; all rows held at once would hold about 100 bytes more per row,
/// 14 MiB more for the larger file.
#[test]
fn a_csv_edge_load_holds_a_chunk_of_rows_not_the_file() {
    let _turn = measuring();
    csv_edge_load_peaks(false).assert_bounded();
}

/// The same into a database file, with its write-ahead log: each chunk's
/// writes are kept for the log until the commit, so the load still holds
/// every row, as writes, until then.
#[test]
fn a_csv_edge_load_into_a_file_holds_a_chunk_of_rows() {
    let _turn = measuring();
    // Measured outside the mark, so only the bound may be the expected failure.
    let peaks = csv_edge_load_peaks(true);
    xfail(
        "a CSV load into a database with a write-ahead log holds a chunk of rows (#450)",
        "fix in 0.6.5",
        || peaks.assert_bounded(),
    );
}

/// A strict expected failure: `body` must panic (the behavior `spec` names is
/// not there yet, `issue` tracks it); if it passes, the test fails so the mark
/// is removed.
fn xfail(spec: &str, issue: &str, body: impl FnOnce()) {
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).is_err();
    assert!(
        failed,
        "XPASS: {spec} ({issue}) holds now; remove the xfail"
    );
}

/// The extra peaks of edge loads of three and of twelve chunks of rows into a
/// database of 2,000 people, and their files' sizes.
#[derive(Debug, Clone, Copy)]
struct CsvPeaks {
    in_file: bool,
    small: usize,
    small_text: usize,
    large: usize,
    large_text: usize,
}

impl CsvPeaks {
    /// The larger load's extra peak is at most the smaller's, plus the text's
    /// growth and 4 MiB.
    fn assert_bounded(self) {
        let allowed = self.small + (self.large_text - self.small_text) + (4 << 20);
        eprintln!(
            "CSV edge load (in a file: {}): extra peak {} for {} of text, {} for {}; allowed {}",
            self.in_file,
            mib(self.small),
            mib(self.small_text),
            mib(self.large),
            mib(self.large_text),
            mib(allowed)
        );
        assert!(
            self.large <= allowed,
            "the load's extra peak grew from {} to {}, past {}",
            mib(self.small),
            mib(self.large),
            mib(allowed)
        );
    }
}

/// [`CsvPeaks`] of loads into an in-memory database or into a file (`in_file`).
fn csv_edge_load_peaks(in_file: bool) -> CsvPeaks {
    let people_count = 2_000;
    let int = |name: &str| Column {
        name: name.to_string(),
        kind: ColumnKind::Int64,
    };
    let end = |column: &str| EndKey {
        label: "Person".to_string(),
        property: "id".to_string(),
        column: column.to_string(),
    };
    let people = NodeLoad {
        labels: vec!["Person".to_string()],
        columns: vec![int("id")],
        ..NodeLoad::default()
    };
    let links = EdgeLoad {
        edge_type: "LINKS".to_string(),
        source: end("src"),
        target: end("dst"),
        columns: vec![int("src"), int("dst"), int("w")],
        ..EdgeLoad::default()
    };
    // The extra peak of one load of `rows` edges, and the file's size.
    let extra = |rows: usize| {
        let dir = tempfile::tempdir().unwrap();
        let mut text = String::from("id\n");
        for id in 0..people_count {
            writeln!(text, "{id}").unwrap();
        }
        let people_path = dir.path().join("people.csv");
        std::fs::write(&people_path, &text).unwrap();
        let mut text = String::from("src,dst,w\n");
        for i in 0..rows {
            writeln!(
                text,
                "{},{},{i}",
                i % people_count,
                (7 * i + 1) % people_count
            )
            .unwrap();
        }
        let links_path = dir.path().join("links.csv");
        std::fs::write(&links_path, &text).unwrap();
        let db = if in_file {
            GrafeoDB::open(dir.path().join("loaded.grafeo")).unwrap()
        } else {
            GrafeoDB::new_in_memory()
        };
        db.load_nodes_csv(&people_path, &people).unwrap();
        let (report, measured) = measure(|| db.load_edges_csv(&links_path, &links).unwrap());
        assert_eq!(report.created, rows as u64);
        db.close().unwrap();
        (measured.above_after(), text.len())
    };
    let (small, small_text) = extra(3 * LOAD_CHUNK_ROWS);
    let (large, large_text) = extra(12 * LOAD_CHUNK_ROWS);
    CsvPeaks {
        in_file,
        small,
        small_text,
        large,
        large_text,
    }
}

/// Every test takes its turn in its first statement (through [`assert_flat`]
/// or [`measuring`]) and holds it to its end. The counters count every
/// thread, so a test that builds before its turn adds its bytes to the
/// measurement of whichever test holds it: an import test that built its
/// snapshots first made the smaller RDF database's open keep 24 MiB instead
/// of 6, and the RDF bound fail.
#[test]
fn every_test_takes_its_turn_first() {
    let _turn = measuring();
    let source = include_str!("peak_memory.rs");
    let mut tests = 0;
    let mut late = Vec::new();
    // Split on the attribute without writing it whole, so this test's own
    // text does not split.
    for test in source.split(concat!("#[", "test]")).skip(1) {
        let signature = &test[test.find("fn ").unwrap() + 3..];
        let name = &signature[..signature.find('(').unwrap()];
        let body = first_statement(&signature[signature.find('{').unwrap() + 1..]);
        tests += 1;
        if !(body.starts_with("let _turn = measuring();") || body.starts_with("assert_flat(")) {
            late.push(name);
        }
    }
    assert!(tests >= 10, "found {tests} tests in the source");
    assert!(
        late.is_empty(),
        "tests that allocate before their turn: {late:?}"
    );
}
