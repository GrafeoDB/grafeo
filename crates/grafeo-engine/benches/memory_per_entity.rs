//! Memory per node, per edge and per property value (#431), to measure the store step by step.
//!
//! The workload is the issue's: 100,000 nodes with one label and three integer properties, and
//! 300,000 edges, written through the direct API into an in-memory database, in three phases
//! (the nodes, then their properties, then the edges). Each phase is measured two ways:
//!
//! - **allocated**: the bytes the process holds after it, less before it, counted by a global
//!   allocator that forwards to the system's (exact, and the same on every platform);
//! - **reported**: what `GrafeoDB::memory_usage()` says, its total and its parts.
//!
//! Each is divided by what the phase wrote: bytes per node, per property value, per edge. The
//! bench prints them as a table next to the issue's targets for the compact store (64 B per
//! node, 96 B per edge, 16 B per integer property), which are shown, not checked.
//!
//! Built with `triple-store`, the bench also loads 100,000 N-Triples into a database of their own
//! (20,000 subjects with five predicates each: three link to other subjects, two hold integer
//! literals) and reports the bytes per triple the same two ways. CI checks that build; write the
//! baseline with `--features triple-store`, since a build without it skips the RDF counts.
//!
//! 1,000 named graphs of two nodes and an edge are measured the same two ways, in bytes per graph.
//!
//! File size and whole-database RAM (#709): built with `wal` (and `triple-store`, `vector-index`,
//! `text-index`), the bench also opens a file-backed database for LPG (many edge types), RDF, and a
//! 4,000 by 384 vector workload (once without indexes, once with a vector and a text index). For
//! each it reports, in megabytes, the heap held and `memory_usage()` after the load and after a
//! reopen that reads the data; the file's bytes after the first checkpoint, over 40 small
//! checkpointed changes (new rows and spread updates), after a `save()` copy, after `compact()`
//! and after a close; the bytes the last checkpoint wrote, reused and moved; the peak heap held
//! during a full backup (LPG and vector); and, for the indexes, the peak held during a vector and a
//! text index rebuild against their steady bytes. The run also prints the section-7 acceptance
//! ratios to the `save()` copy, which `--check-acceptance` turns into failures.
//!
//! ```bash
//! FEATURES="--no-default-features --features wal,mmap,regex,triple-store,vector-index,text-index"
//! cargo bench -p grafeo-engine $FEATURES --bench memory_per_entity                      # the table
//! cargo bench -p grafeo-engine $FEATURES --bench memory_per_entity -- --check           # fail on a rise
//! cargo bench -p grafeo-engine $FEATURES --bench memory_per_entity -- --check-acceptance # fail over a size limit
//! cargo bench -p grafeo-engine $FEATURES --bench memory_per_entity -- --update-baseline # write baseline
//! ```
//!
//! `--check` fails when a count moved more than 5% (and half a byte) from
//! `benches/memory_per_entity.baseline.json`, up or down, or when a count is in one and not the
//! other. A change that lowers memory updates the baseline in the same commit, so the drop shows
//! in review and a later rise back to the old figure cannot pass. `--out <path>` also writes the
//! counts as JSON.

#![expect(
    unsafe_code,
    reason = "GlobalAlloc is an unsafe trait; this one forwards every call to System"
)]
#![cfg_attr(
    feature = "wal",
    expect(
        deprecated,
        reason = "the only 0.6.x public path to a checkpoint's CheckpointStats is \
                  file_manager().last_checkpoint_stats(); it is deprecated for users and removed \
                  in 0.7.0, like the engine tests that read the file directly"
    )
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use grafeo_common::types::{NodeId, Value};
use grafeo_engine::GrafeoDB;

/// The nodes of the workload.
const NODES: usize = 100_000;
/// The edges of each node: 300,000 in all.
const EDGES_PER_NODE: usize = 3;
/// The integer properties of each node.
const PROPERTIES: [&str; 3] = ["id", "age", "score"];
/// The triples of the RDF workload.
#[cfg(feature = "triple-store")]
const TRIPLES: usize = 100_000;
/// The predicates of each RDF subject: 20,000 subjects in all.
#[cfg(feature = "triple-store")]
const PREDICATES: usize = 5;
/// The named graphs, each of two nodes and an edge.
const SMALL_GRAPHS: usize = 1_000;
/// How far a count may move from the baseline, up or down, before `--check` fails, in percent.
const MAX_CHANGE_PERCENT: f64 = 5.0;
/// A change this small (in bytes per entity) never fails: rounding, not memory.
const MIN_CHANGE_BYTES: f64 = 0.5;
/// The same floor for the whole-database and file rows, whose unit is MB (`unit(name) == "MB"`):
/// 0.02 MB is two steps of the hundredth-MB rounding. Half a byte would be half a megabyte here,
/// so without this floor a small MB row (an index of under 1 MB) could move far more than 5% unseen.
const MIN_CHANGE_MB: f64 = 0.02;
/// The feature set that produces the full row list (the file and whole-database rows need these). A
/// lesser build measures fewer rows, so the baseline must be written and checked with these.
const CI_FEATURES: &str =
    "--no-default-features --features wal,mmap,regex,triple-store,vector-index,text-index";

// ── The counting allocator ──────────────────────────────────────────

/// Every byte allocated and every byte freed, since the start of the process: the bytes held
/// are their difference.
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);

/// Forwards to [`System`] and counts the bytes of each call.
struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments, so `System`'s
// guarantees are this allocator's; the counters are only read for the report.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc`, passed on.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed);
            #[cfg(feature = "wal")]
            note_peak();
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc_zeroed`, passed on.
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            ALLOCATED.fetch_add(layout.size(), Ordering::Relaxed);
            #[cfg(feature = "wal")]
            note_peak();
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract for `dealloc`, passed on.
        unsafe { System.dealloc(pointer, layout) };
        FREED.fetch_add(layout.size(), Ordering::Relaxed);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract for `realloc`, passed on.
        let moved = unsafe { System.realloc(pointer, layout, new_size) };
        if !moved.is_null() {
            ALLOCATED.fetch_add(new_size, Ordering::Relaxed);
            FREED.fetch_add(layout.size(), Ordering::Relaxed);
            #[cfg(feature = "wal")]
            note_peak();
        }
        moved
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The bytes the process holds now.
fn held() -> usize {
    ALLOCATED
        .load(Ordering::Relaxed)
        .wrapping_sub(FREED.load(Ordering::Relaxed))
}

/// While true, every allocation raises [`PEAK`] to the high-water mark of [`held`], so a step (a
/// full backup, or a vector or text index rebuild) reports the most it holds at once, not only its
/// steady end. The build of an HNSW index is single-threaded (`HnswIndex::insert` takes `&self` and
/// inserts serially; the `std::thread::scope` in the index is the batch-search path), and the job
/// has no `parallel`. The large backup peaks repeat exactly; the vector index rebuild's sub-1 MB
/// peak still varies a little (incidental allocations in its small window), so that one row is
/// reported but kept out of the gate (see `is_gated`). A rebuild on more threads is not measured.
#[cfg(feature = "wal")]
static TRACK_PEAK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The high-water mark of [`held`] while [`TRACK_PEAK`] is set.
#[cfg(feature = "wal")]
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Raises [`PEAK`] to the current `held()` when tracking is on. Called from every allocation.
#[cfg(feature = "wal")]
fn note_peak() {
    if TRACK_PEAK.load(Ordering::Relaxed) {
        PEAK.fetch_max(held(), Ordering::Relaxed);
    }
}

/// Start tracking the peak of `held()`, from the current value.
#[cfg(feature = "wal")]
fn peak_begin() {
    PEAK.store(held(), Ordering::Relaxed);
    TRACK_PEAK.store(true, Ordering::Relaxed);
}

/// Stop tracking and return the highest `held()` seen since [`peak_begin`].
#[cfg(feature = "wal")]
fn peak_end() -> usize {
    TRACK_PEAK.store(false, Ordering::Relaxed);
    PEAK.load(Ordering::Relaxed)
}

// ── The workload ────────────────────────────────────────────────────

/// What the database holds after a phase: by the allocator, and as it reports it.
struct Measure {
    held: usize,
    usage: grafeo_engine::memory_usage::MemoryUsage,
}

fn measure(db: &GrafeoDB) -> Measure {
    // The report allocates: read it first, so the count after it holds only the database.
    let usage = db.memory_usage();
    Measure {
        held: held(),
        usage,
    }
}

/// The three phases, each measured after it: the nodes, their properties, the edges.
fn run() -> [Measure; 4] {
    let db = GrafeoDB::new_in_memory();
    // The ids' vector is the bench's, not the database's: reserved whole before the first
    // measurement, so no phase's difference holds it (its 8 bytes per node were once counted as
    // the nodes').
    let mut nodes: Vec<NodeId> = Vec::with_capacity(NODES);
    let empty = measure(&db);

    nodes.extend((0..NODES).map(|_| db.create_node(&["Person"]).expect("create a node")));
    assert_eq!(nodes.capacity(), NODES, "the reserved vector never grew");
    let with_nodes = measure(&db);

    for (index, &node) in nodes.iter().enumerate() {
        let index = i64::try_from(index).expect("an index fits an i64");
        for (key, value) in PROPERTIES
            .iter()
            .zip([index, index % 90, (index * 31) % 1000])
        {
            db.set_node_property(node, key, Value::Int64(value))
                .expect("set a property");
        }
    }
    let with_properties = measure(&db);

    for index in 0..NODES {
        for k in 0..EDGES_PER_NODE {
            let target = (index * 7 + k * 13 + 1) % NODES;
            db.create_edge(nodes[index], nodes[target], "KNOWS")
                .expect("create an edge");
        }
    }
    let with_edges = measure(&db);
    drop(nodes);
    [empty, with_nodes, with_properties, with_edges]
}

/// Many small graphs in one database, in bytes per graph: what each graph and each table of it
/// takes before it holds much.
fn small_graph_counts() -> [(&'static str, f64); 2] {
    let db = GrafeoDB::new_in_memory();
    let fill = |graph: usize| {
        let name = format!("graph{graph}");
        db.create_graph(&name).expect("create a graph");
        db.set_current_graph(Some(&name)).expect("use the graph");
        let [mia, butch] = [1, 2].map(|k| {
            let node = db.create_node(&["Person"]).expect("create a node");
            db.set_node_property(node, "k", Value::Int64(k))
                .expect("set a property");
            node
        });
        db.create_edge(mia, butch, "KNOWS").expect("create an edge");
    };
    fill(0);
    let one = measure(&db);
    (1..=SMALL_GRAPHS).for_each(fill);
    let many = measure(&db);
    let reported = many.usage.total_bytes.saturating_sub(one.usage.total_bytes);
    [
        (
            "allocated per small graph",
            per(many.held.saturating_sub(one.held), SMALL_GRAPHS),
        ),
        ("reported per small graph", per(reported, SMALL_GRAPHS)),
    ]
}

/// The RDF workload as N-Triples: each subject links to three others and holds two integers.
#[cfg(feature = "triple-store")]
fn triples_text() -> String {
    let subjects = TRIPLES / PREDICATES;
    let mut text = String::new();
    for index in 0..TRIPLES {
        let (subject, predicate) = (index / PREDICATES, index % PREDICATES);
        let object = if predicate < 3 {
            format!(
                "<http://ex.org/s{}>",
                (subject * 7 + predicate * 13 + 1) % subjects
            )
        } else {
            format!(
                "\"{}\"^^<http://www.w3.org/2001/XMLSchema#integer>",
                (index * 31) % 1000
            )
        };
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "<http://ex.org/s{subject}> <http://ex.org/p{predicate}> {object} ."
        );
    }
    text
}

/// The RDF database before and after the load.
#[cfg(feature = "triple-store")]
fn run_rdf() -> [Measure; 2] {
    let db = GrafeoDB::new_in_memory();
    // Built before the first measurement and dropped after the last, so no difference holds it.
    let text = triples_text();
    let empty = measure(&db);
    let loaded = db
        .load_rdf_text(&text, grafeo_engine::RdfFormat::NTriples, None)
        .expect("load the triples");
    assert_eq!(loaded, TRIPLES, "every triple is new");
    let with_triples = measure(&db);
    drop(text);
    [empty, with_triples]
}

/// The RDF counts, each in bytes per triple.
#[cfg(feature = "triple-store")]
fn rdf_counts(phases: &[Measure; 2]) -> BTreeMap<&'static str, f64> {
    let [empty, loaded] = phases;
    let rdf = &loaded.usage.rdf;
    BTreeMap::from([
        (
            "allocated per triple",
            per(loaded.held.saturating_sub(empty.held), TRIPLES),
        ),
        (
            "reported per triple",
            per(
                loaded
                    .usage
                    .total_bytes
                    .saturating_sub(empty.usage.total_bytes),
                TRIPLES,
            ),
        ),
        (
            "triples and indexes",
            per(rdf.triples_and_indexes_bytes, TRIPLES),
        ),
        ("term dictionary", per(rdf.term_dictionary_bytes, TRIPLES)),
    ])
}

/// `bytes` per one of `count`, rounded to a tenth of a byte.
fn per(bytes: usize, count: usize) -> f64 {
    let tenths = (bytes * 10 + count / 2) / count;
    f64::from(u32::try_from(tenths).unwrap_or(u32::MAX)) / 10.0
}

/// `bytes` as megabytes (1,000,000 bytes), rounded to a hundredth, for the whole-database and file
/// counts, which are far too large to read per entity.
#[cfg(feature = "wal")]
fn mb(bytes: usize) -> f64 {
    let hundredths = (bytes + 5_000) / 10_000;
    f64::from(u32::try_from(hundredths).unwrap_or(u32::MAX)) / 100.0
}

// ── File size and whole-database RAM across a lifecycle (#709) ───────
//
// A file-backed database for each model (LPG with many edge types; RDF with `triple-store`; a
// vector workload with `vector-index`, once without indexes and once with a vector and a text
// index), measured whole, not per entity:
//
// - **RAM**: the bytes the process holds (heap only; a memory-mapped file-backed page does not pass
//   the global allocator, so `allocated after reopen` is the heap a reopened database keeps, not its
//   mapped pages) and what `memory_usage()` reports, after the load and after a reopen that reads
//   the data back.
// - **Disk**: the `.grafeo` file's own bytes after the first checkpoint, the highest and the last
//   over 40 small changes that each end in a checkpoint (new rows, and property updates spread over
//   the whole table, as a running server makes), after a `save()` copy (the dense baseline the
//   limits are ratios to), after `compact()`, and after a close that wrote.
// - **Checkpoint**: the bytes the last small checkpoint wrote, reused and moved (`CheckpointStats`).
// - **Vector only**: the peak heap held while an index is rebuilt, against the steady index bytes:
//   #709 asks whether a rebuild holds the old and the new index at once (peak extra near the index
//   bytes = yes, near zero = no).
//
// Checkpoints are explicit (the config turns off the size and interval triggers), the vector build
// is single-threaded with a fixed seed, so every gated count is the same on each run. The one
// exception, the vector index rebuild's peak, is reported but not gated (see `is_gated`). All in
// megabytes.
#[cfg(feature = "wal")]
mod file_regression {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use grafeo_common::types::{NodeId, Value};
    use grafeo_engine::{Config, GrafeoDB};

    use super::{held, mb, measure};

    const LPG_NODES: usize = 20_000;
    const LPG_EDGES_PER_NODE: usize = 3;
    /// Edge types spread over the edges (#709 has about 3,000), to see per-type growth.
    const EDGE_TYPES: usize = 3_000;
    /// Small changes in the series, each ending in a checkpoint.
    const SERIES_STEPS: usize = 40;
    /// New nodes added per step.
    const SERIES_NEW_NODES: usize = 5;
    /// Property updates spread over the whole table per step (they rewrite many row groups).
    const SERIES_SPREAD_SETS: usize = 50;
    #[cfg(feature = "vector-index")]
    const VEC_NODES: usize = 4_000;
    #[cfg(feature = "vector-index")]
    const VEC_DIM: usize = 384;

    /// A fresh, empty directory under the system temp dir for one workload's files.
    fn fresh_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("grafeo-mpe-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create a temp dir");
        dir
    }

    /// The file's bytes, or 0 if it is not there.
    fn file_len(path: &Path) -> usize {
        std::fs::metadata(path).map_or(0, |meta| usize::try_from(meta.len()).unwrap_or(usize::MAX))
    }

    /// A persistent database whose checkpoints only run when `wal_checkpoint()` is called, so the
    /// counts do not depend on timing: the size trigger off, the interval far beyond any run.
    fn config(path: &Path) -> Config {
        Config::persistent(path)
            .without_checkpoint_wal_size()
            .with_checkpoint_interval(Duration::from_secs(1_000_000_000))
    }

    /// The bytes the last checkpoint wrote, reused and moved, read right after it (the next one
    /// replaces them). Empty if no file manager or no checkpoint yet.
    fn push_last_checkpoint(prefix: &str, db: &GrafeoDB, out: &mut Vec<(String, f64)>) {
        if let Some(stats) = db.file_manager().and_then(|fm| fm.last_checkpoint_stats()) {
            let bytes = |value: u64| mb(usize::try_from(value).unwrap_or(usize::MAX));
            out.push((
                format!("{prefix} last checkpoint written"),
                bytes(stats.bytes_written),
            ));
            out.push((
                format!("{prefix} last checkpoint reused"),
                bytes(stats.bytes_reused),
            ));
            out.push((
                format!("{prefix} last checkpoint moved"),
                bytes(stats.bytes_moved),
            ));
        }
    }

    /// The bytes the last checkpoint wrote, 0 before the first.
    fn last_written(db: &GrafeoDB) -> usize {
        db.file_manager()
            .and_then(|fm| fm.last_checkpoint_stats())
            .map_or(0, |stats| {
                usize::try_from(stats.bytes_written).unwrap_or(usize::MAX)
            })
    }

    /// Reads every node and edge back, to fault the data a reopen loads lazily: the nodes, and the
    /// edges with their adjacency and 3,000 types, which are the heart of #709's regrowth.
    fn read_graph(db: &GrafeoDB) {
        let mut seen = 0usize;
        for node in db.iter_nodes().expect("iterate the nodes") {
            std::hint::black_box(&node);
            seen += 1;
        }
        for edge in db.iter_edges().expect("iterate the edges") {
            std::hint::black_box(&edge);
            seen += 1;
        }
        std::hint::black_box(seen);
    }

    /// Sets a scalar property on `count` nodes spread evenly over the table, shifting each step, so
    /// the updates rewrite many row groups rather than only the last.
    fn spread_set(db: &GrafeoDB, ids: &[NodeId], key: &str, step: usize) {
        let len = ids.len();
        if len == 0 {
            return;
        }
        for j in 0..SERIES_SPREAD_SETS {
            let pos = (j * len / SERIES_SPREAD_SETS + step) % len;
            let value = i64::try_from(step * 101 + j).expect("fits an i64");
            db.set_node_property(ids[pos], key, Value::Int64(value))
                .expect("set a spread property");
        }
    }

    /// The peak heap held during a full backup, beside the index rebuild peak: #709 asks whether a
    /// backup gathers the whole database at once (a later change batches it). Measured on the database
    /// after the series.
    fn backup_peak(prefix: &str, db: &GrafeoDB, dir: &Path, out: &mut Vec<(String, f64)>) {
        let before = held();
        super::peak_begin();
        let segment = db.backup_full(&dir.join("backup")).expect("a full backup");
        let peak = super::peak_end();
        std::hint::black_box(&segment);
        out.push((
            format!("{prefix} backup peak extra"),
            mb(peak.saturating_sub(before)),
        ));
    }

    /// The tail shared by every model: the `save()` baseline, `compact()`, a write then a close,
    /// and a reopen that reads the data. `db` is positioned after the series.
    fn finish(
        prefix: &str,
        dir: &Path,
        mut db: GrafeoDB,
        small_write: impl Fn(&GrafeoDB),
        read_all: impl Fn(&GrafeoDB),
        mut out: Vec<(String, f64)>,
    ) -> Vec<(String, f64)> {
        let path = dir.join("db.grafeo");
        let copy = dir.join("copy.grafeo");
        db.save(&copy).expect("save a dense copy");
        out.push((format!("{prefix} save copy"), mb(file_len(&copy))));
        db.compact().expect("compact");
        out.push((format!("{prefix} file after compact"), mb(file_len(&path))));
        // A write, so the close has something to pack.
        small_write(&db);
        db.close().expect("close");
        out.push((format!("{prefix} file after close"), mb(file_len(&path))));
        drop(db);

        let base = held();
        let reopened = GrafeoDB::open(&path).expect("reopen");
        read_all(&reopened);
        let after = measure(&reopened);
        out.push((
            format!("{prefix} allocated after reopen"),
            mb(after.held.saturating_sub(base)),
        ));
        out.push((
            format!("{prefix} reported after reopen"),
            mb(after.usage.total_bytes),
        ));
        drop(reopened);
        let _ = std::fs::remove_dir_all(dir);
        out
    }

    /// The LPG workload: 20,000 nodes of three integer properties, 60,000 edges over 3,000 types,
    /// then the series of new nodes and spread updates.
    fn lpg() -> Vec<(String, f64)> {
        let dir = fresh_dir("lpg");
        let path = dir.join("db.grafeo");
        let base = held();
        let db = GrafeoDB::with_config(config(&path)).expect("open an LPG database");
        let mut ids: Vec<NodeId> = Vec::with_capacity(LPG_NODES);
        for i in 0..LPG_NODES {
            let id = db.create_node(&["Person"]).expect("create a node");
            let value = i64::try_from(i).expect("fits an i64");
            db.set_node_property(id, "id", Value::Int64(value))
                .expect("set id");
            db.set_node_property(id, "age", Value::Int64(value % 90))
                .expect("set age");
            db.set_node_property(id, "score", Value::Int64((value * 31) % 1000))
                .expect("set score");
            ids.push(id);
        }
        let mut edge = 0usize;
        for i in 0..LPG_NODES {
            for k in 0..LPG_EDGES_PER_NODE {
                let target = (i * 7 + k * 13 + 1) % LPG_NODES;
                db.create_edge(ids[i], ids[target], &format!("T{}", edge % EDGE_TYPES))
                    .expect("create an edge");
                edge += 1;
            }
        }
        let mut out = Vec::new();
        let loaded = measure(&db);
        out.push((
            "lpg allocated after load".to_string(),
            mb(loaded.held.saturating_sub(base)),
        ));
        out.push((
            "lpg reported after load".to_string(),
            mb(loaded.usage.total_bytes),
        ));
        db.wal_checkpoint().expect("the first checkpoint");
        out.push((
            "lpg file after first checkpoint".to_string(),
            mb(file_len(&path)),
        ));
        let (mut high, mut most_written) = (0usize, 0usize);
        for step in 0..SERIES_STEPS {
            for n in 0..SERIES_NEW_NODES {
                let id = db.create_node(&["Person"]).expect("create a node");
                let value = i64::try_from(LPG_NODES + step * SERIES_NEW_NODES + n).expect("fits");
                db.set_node_property(id, "id", Value::Int64(value))
                    .expect("set id");
                let target = ids[(step * SERIES_NEW_NODES + n) % ids.len()];
                db.create_edge(id, target, &format!("T{}", edge % EDGE_TYPES))
                    .expect("edge");
                edge += 1;
                ids.push(id);
            }
            spread_set(&db, &ids, "score", step);
            db.wal_checkpoint().expect("a series checkpoint");
            high = high.max(file_len(&path));
            most_written = most_written.max(last_written(&db));
        }
        out.push(("lpg file high in series".to_string(), mb(high)));
        out.push((
            "lpg file most written in series".to_string(),
            mb(most_written),
        ));
        out.push(("lpg file after series".to_string(), mb(file_len(&path))));
        push_last_checkpoint("lpg", &db, &mut out);
        backup_peak("lpg", &db, &dir, &mut out);
        finish(
            "lpg",
            &dir,
            db,
            |db| {
                db.create_node(&["Person"]).expect("a closing write");
            },
            read_graph,
            out,
        )
    }

    /// A deterministic 384-value vector for node `i`, with no allocator-visible randomness. The base
    /// pattern repeats every 1,000 nodes, so the first component encodes `i` to make every vector
    /// distinct (a repeated vector would flatter the index-size rows). `i` stays well under 2^24, so
    /// the `f32` is exact.
    #[cfg(feature = "vector-index")]
    fn vector_for(i: usize) -> std::sync::Arc<[f32]> {
        let mut values: Vec<f32> = (0..VEC_DIM)
            .map(|j| {
                let n = u16::try_from((i * 31 + j * 7) % 1000).expect("under 1000");
                f32::from(n) / 1000.0
            })
            .collect();
        values[0] = f32::from(u16::try_from(i).expect("node index under 65536")) / 1_000_000.0;
        values.into()
    }

    /// The vector workload: 4,000 nodes of a 384-value vector, run once with no indexes and once
    /// with a vector and a text index (their limits differ). With indexes it also reports the peak
    /// held during a rebuild and the steady index bytes.
    #[cfg(feature = "vector-index")]
    fn vectors(with_indexes: bool) -> Vec<(String, f64)> {
        let prefix = if with_indexes { "vector+idx" } else { "vector" };
        let dir = fresh_dir(if with_indexes { "vecidx" } else { "vec" });
        let path = dir.join("db.grafeo");
        let base = held();
        let db = GrafeoDB::with_config(config(&path)).expect("open a vector database");
        let mut ids: Vec<NodeId> = Vec::with_capacity(VEC_NODES);
        for i in 0..VEC_NODES {
            let id = db.create_node(&["Doc"]).expect("create a node");
            db.set_node_property(id, "embedding", Value::Vector(vector_for(i)))
                .expect("set vector");
            if with_indexes {
                db.set_node_property(
                    id,
                    "text",
                    Value::String(format!("doc {i} topic {}", i % 50).into()),
                )
                .expect("set text");
            }
            ids.push(id);
        }
        let mut out = Vec::new();
        if with_indexes {
            db.create_vector_index("Doc", "embedding", Some(VEC_DIM), None, None, None, None)
                .expect("create the vector index");
            #[cfg(feature = "text-index")]
            db.create_text_index("Doc", "text")
                .expect("create the text index");
            let before = held();
            super::peak_begin();
            db.rebuild_vector_index("Doc", "embedding")
                .expect("rebuild the vector index");
            let peak = super::peak_end();
            out.push((
                format!("{prefix} rebuild peak extra"),
                mb(peak.saturating_sub(before)),
            ));
            #[cfg(feature = "text-index")]
            {
                let before = held();
                super::peak_begin();
                db.rebuild_text_index("Doc", "text")
                    .expect("rebuild the text index");
                let peak = super::peak_end();
                out.push((
                    format!("{prefix} text rebuild peak extra"),
                    mb(peak.saturating_sub(before)),
                ));
            }
            let usage = db.memory_usage();
            if let Some(index) = usage.indexes.vector_indexes.first() {
                out.push((format!("{prefix} vector index bytes"), mb(index.bytes)));
            }
            #[cfg(feature = "text-index")]
            if let Some(index) = usage.indexes.text_indexes.first() {
                out.push((format!("{prefix} text index bytes"), mb(index.bytes)));
            }
        }
        let loaded = measure(&db);
        out.push((
            format!("{prefix} allocated after load"),
            mb(loaded.held.saturating_sub(base)),
        ));
        out.push((
            format!("{prefix} reported after load"),
            mb(loaded.usage.total_bytes),
        ));
        db.wal_checkpoint().expect("the first checkpoint");
        out.push((
            format!("{prefix} file after first checkpoint"),
            mb(file_len(&path)),
        ));
        let (mut high, mut most_written) = (0usize, 0usize);
        for step in 0..SERIES_STEPS {
            for n in 0..SERIES_NEW_NODES {
                let i = VEC_NODES + step * SERIES_NEW_NODES + n;
                let id = db.create_node(&["Doc"]).expect("create a node");
                db.set_node_property(id, "embedding", Value::Vector(vector_for(i)))
                    .expect("set vector");
                if with_indexes {
                    db.set_node_property(id, "text", Value::String(format!("doc {i}").into()))
                        .expect("set text");
                }
                ids.push(id);
            }
            spread_set(&db, &ids, "tag", step);
            db.wal_checkpoint().expect("a series checkpoint");
            high = high.max(file_len(&path));
            most_written = most_written.max(last_written(&db));
        }
        out.push((format!("{prefix} file high in series"), mb(high)));
        out.push((
            format!("{prefix} file most written in series"),
            mb(most_written),
        ));
        out.push((format!("{prefix} file after series"), mb(file_len(&path))));
        push_last_checkpoint(prefix, &db, &mut out);
        backup_peak(prefix, &db, &dir, &mut out);
        finish(
            prefix,
            &dir,
            db,
            |db| {
                let id = db.create_node(&["Doc"]).expect("a closing write");
                db.set_node_property(id, "embedding", Value::Vector(vector_for(0)))
                    .expect("set vector");
            },
            |db| {
                read_graph(db);
                // With indexes, run one search of each so the reopen faults the index pages too;
                // #709 is about memory with the indexes in use, also for an index restored from the file.
                if with_indexes {
                    let query = vector_for(0);
                    let hits = db
                        .vector_search("Doc", "embedding", &query, 10, None, None)
                        .expect("a vector search after reopen");
                    std::hint::black_box(hits);
                    #[cfg(feature = "text-index")]
                    {
                        let hits = db
                            .text_search("Doc", "text", "topic", 10, None)
                            .expect("a text search after reopen");
                        std::hint::black_box(hits);
                    }
                }
            },
            out,
        )
    }

    /// Five fresh triples for a series step.
    #[cfg(feature = "triple-store")]
    fn rdf_step_text(step: usize) -> String {
        use std::fmt::Write as _;
        let mut text = String::new();
        for n in 0..SERIES_NEW_NODES {
            let subject = super::TRIPLES + step * SERIES_NEW_NODES + n;
            let _ = writeln!(
                text,
                "<http://ex.org/n{subject}> <http://ex.org/p0> \"{}\"^^<http://www.w3.org/2001/XMLSchema#integer> .",
                subject % 1000
            );
        }
        text
    }

    /// The RDF workload: the issue's 100,000 N-Triples, then a series of small triple batches. RDF
    /// has no node to set a property on, so its series only adds.
    #[cfg(feature = "triple-store")]
    fn rdf() -> Vec<(String, f64)> {
        let dir = fresh_dir("rdf");
        let path = dir.join("db.grafeo");
        let base = held();
        let db = GrafeoDB::with_config(config(&path)).expect("open an RDF database");
        db.load_rdf_text(
            &super::triples_text(),
            grafeo_engine::RdfFormat::NTriples,
            None,
        )
        .expect("load the triples");
        let mut out = Vec::new();
        let loaded = measure(&db);
        out.push((
            "rdf allocated after load".to_string(),
            mb(loaded.held.saturating_sub(base)),
        ));
        out.push((
            "rdf reported after load".to_string(),
            mb(loaded.usage.total_bytes),
        ));
        db.wal_checkpoint().expect("the first checkpoint");
        out.push((
            "rdf file after first checkpoint".to_string(),
            mb(file_len(&path)),
        ));
        let (mut high, mut most_written) = (0usize, 0usize);
        for step in 0..SERIES_STEPS {
            db.load_rdf_text(
                &rdf_step_text(step),
                grafeo_engine::RdfFormat::NTriples,
                None,
            )
            .expect("load a step");
            db.wal_checkpoint().expect("a series checkpoint");
            high = high.max(file_len(&path));
            most_written = most_written.max(last_written(&db));
        }
        out.push(("rdf file high in series".to_string(), mb(high)));
        out.push((
            "rdf file most written in series".to_string(),
            mb(most_written),
        ));
        out.push(("rdf file after series".to_string(), mb(file_len(&path))));
        push_last_checkpoint("rdf", &db, &mut out);
        finish(
            "rdf",
            &dir,
            db,
            |db| {
                db.load_rdf_text(
                    "<http://ex.org/z> <http://ex.org/p0> <http://ex.org/y> .\n",
                    grafeo_engine::RdfFormat::NTriples,
                    None,
                )
                .expect("a closing write");
            },
            // The RDF store loads fully on open (reopen 58.3 MB against 60.4 after the load), so
            // there is nothing extra to fault; the empty reader is deliberate.
            |_| {},
            out,
        )
    }

    /// Every file and whole-database count the build's features can measure.
    pub(super) fn counts() -> Vec<(String, f64)> {
        #[cfg_attr(
            not(any(feature = "vector-index", feature = "triple-store")),
            expect(unused_mut, reason = "only vectors or RDF extend the list")
        )]
        let mut out = lpg();
        #[cfg(feature = "vector-index")]
        {
            out.extend(vectors(false));
            out.extend(vectors(true));
        }
        #[cfg(feature = "triple-store")]
        out.extend(rdf());
        out
    }
}

/// The counts the bench reports, by name, each in bytes per entity.
fn counts(phases: &[Measure; 4]) -> BTreeMap<&'static str, f64> {
    let [empty, nodes, properties, edges] = phases;
    let values = NODES * PROPERTIES.len();
    let edge_count = NODES * EDGES_PER_NODE;
    let usage = &edges.usage;
    let total = |measure: &Measure| measure.usage.total_bytes;
    BTreeMap::from([
        (
            "allocated per node",
            per(nodes.held.saturating_sub(empty.held), NODES),
        ),
        (
            "allocated per property value",
            per(properties.held.saturating_sub(nodes.held), values),
        ),
        (
            "allocated per edge",
            per(edges.held.saturating_sub(properties.held), edge_count),
        ),
        (
            "reported per node",
            per(total(nodes).saturating_sub(total(empty)), NODES),
        ),
        (
            "reported per property value",
            per(total(properties).saturating_sub(total(nodes)), values),
        ),
        (
            "reported per edge",
            per(total(edges).saturating_sub(total(properties)), edge_count),
        ),
        ("node records", per(usage.store.nodes_bytes, NODES)),
        (
            "node version chains",
            per(usage.mvcc.node_version_chains_bytes, NODES),
        ),
        ("node labels", per(usage.indexes.node_labels_bytes, NODES)),
        ("label index", per(usage.indexes.label_index_bytes, NODES)),
        (
            "node properties",
            per(usage.store.node_properties_bytes, values),
        ),
        ("edge records", per(usage.store.edges_bytes, edge_count)),
        (
            "edge version chains",
            per(usage.mvcc.edge_version_chains_bytes, edge_count),
        ),
        (
            "forward adjacency",
            per(usage.indexes.forward_adjacency_bytes, edge_count),
        ),
        (
            "backward adjacency",
            per(usage.indexes.backward_adjacency_bytes, edge_count),
        ),
    ])
}

/// The unit of a count, as the table prints it.
fn unit(name: &str) -> &'static str {
    // The whole-database and file counts (#709) are megabytes; they are named with one of these
    // phrases, which no per-entity count uses, so they are told apart first.
    if name.contains("after load")
        || name.contains("after reopen")
        || name.contains("file")
        || name.contains("save copy")
        || name.contains("checkpoint")
        || name.contains("index bytes")
        || name.contains("peak")
    {
        "MB"
    } else if name.contains("graph") {
        "B/graph"
    } else if name.contains("triple") || name.contains("term") {
        "B/triple"
    } else if name.contains("property") || name.contains("properties") {
        "B/value"
    } else if name.contains("edge") || name.contains("adjacency") {
        "B/edge"
    } else {
        "B/node"
    }
}

/// The compact store's target for a count (#431), shown beside it.
fn target(name: &str) -> &'static str {
    match name {
        "allocated per node" | "reported per node" => "64",
        "allocated per edge" | "reported per edge" => "96",
        "allocated per property value" | "reported per property value" => "16",
        _ => "",
    }
}

// ── The baseline ────────────────────────────────────────────────────

fn baseline_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benches/memory_per_entity.baseline.json")
}

/// A count measured and printed, but kept out of the baseline and the 5% `--check`: it is not
/// deterministic enough to gate. `vector+idx rebuild peak extra` is the HNSW rebuild's transient
/// heap peak (under 1 MB); across three otherwise bit-identical runs it moved about 9% (0.71 to
/// 0.78 MB), since the peak is the whole process's live heap and the rebuild's small window catches
/// incidental allocations. The large backup peaks (3.5 to 18 MB) are stable to three figures and
/// stay gated. The row still shows in the table and `--out`, as a diagnostic for the #709 patches.
fn is_gated(name: &str) -> bool {
    name != "vector+idx rebuild peak extra"
}

fn to_json(counts: &BTreeMap<String, f64>) -> String {
    let workload = serde_json::json!({
        "nodes": NODES,
        "edges": NODES * EDGES_PER_NODE,
        "properties per node": PROPERTIES.len(),
        "units": "per-entity rows are bytes; file and whole-database rows (unit MB) are megabytes",
    });
    let document = serde_json::json!({ "workload": workload, "bytes per entity": counts });
    serde_json::to_string_pretty(&document).expect("the counts serialize") + "\n"
}

/// The counts of the baseline file, or why it cannot be read.
fn read_baseline() -> Result<BTreeMap<String, f64>, String> {
    let path = baseline_path();
    let text =
        std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let document: serde_json::Value =
        serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    let counts = document
        .get("bytes per entity")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| format!("{}: no \"bytes per entity\" object", path.display()))?;
    counts
        .iter()
        .map(|(name, value)| {
            value
                .as_f64()
                .map(|value| (name.clone(), value))
                .ok_or_else(|| format!("{}: \"{name}\" is not a number", path.display()))
        })
        .collect()
}

/// Each count that moved more than the margin from the baseline, up or down, that the baseline
/// lacks, and each count of the baseline the run did not measure, as a line. A drop fails too, so
/// the baseline always holds what the store costs now: a later rise back cannot pass unseen.
fn differences(counts: &BTreeMap<String, f64>, baseline: &BTreeMap<String, f64>) -> Vec<String> {
    let mut found = Vec::new();
    for (name, &now) in counts {
        match baseline.get(name) {
            None => found.push(format!("{name}: {now}, not in the baseline")),
            Some(&before) => {
                // The rounding floor is in the row's own unit: half a byte for a per-entity count,
                // 0.02 MB for a file or whole-database row.
                let floor = if unit(name) == "MB" {
                    MIN_CHANGE_MB
                } else {
                    MIN_CHANGE_BYTES
                };
                if (now - before).abs() >= floor {
                    let change = if before > 0.0 {
                        (now / before - 1.0) * 100.0
                    } else {
                        f64::INFINITY
                    };
                    if change.abs() > MAX_CHANGE_PERCENT {
                        let way = if now > before { "up" } else { "down" };
                        found.push(format!(
                            "{name}: {now}, {way} from {before} ({change:+.1}%)"
                        ));
                    }
                }
            }
        }
    }
    for name in baseline.keys() {
        if !counts.contains_key(name.as_str()) {
            found.push(format!("{name}: in the baseline, not measured any more"));
        }
    }
    found
}

/// The comparison `--check` applies, on fixed counts: checked before every check, as a bench
/// target runs no `#[test]`.
fn assert_the_comparison_holds() {
    let counts: BTreeMap<String, f64> = [
        ("risen", 110.0),
        ("dropped", 90.0),
        ("within", 102.0),
        ("rounding", 1.4),
        ("new", 1.0),
        // MB rows (the name holds "file", so `unit` is MB and the floor is 0.02 MB).
        ("file fail", 0.47),   // halved, far over 5%: fails
        ("file within", 0.57), // +1.8%, under 5%: passes
        ("file round", 0.11),  // +10% but 0.01 MB, under the floor: passes
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), value))
    .collect();
    let baseline: BTreeMap<String, f64> = [
        ("risen", 100.0),
        ("dropped", 100.0),
        ("within", 100.0),
        ("rounding", 1.0),
        ("gone", 5.0),
        ("file fail", 0.93),
        ("file within", 0.56),
        ("file round", 0.10),
    ]
    .into_iter()
    .map(|(name, value)| (name.to_string(), value))
    .collect();
    let found = differences(&counts, &baseline);
    let named = |name: &str| found.iter().filter(|line| line.starts_with(name)).count();
    assert_eq!(named("risen:"), 1, "a rise over 5% fails: {found:?}");
    assert_eq!(named("dropped:"), 1, "a drop over 5% fails: {found:?}");
    assert_eq!(
        named("new:"),
        1,
        "a count the baseline lacks fails: {found:?}"
    );
    assert_eq!(
        named("gone:"),
        1,
        "a count no longer measured fails: {found:?}"
    );
    assert_eq!(named("within:"), 0, "2% passes: {found:?}");
    assert_eq!(named("rounding:"), 0, "under half a byte passes: {found:?}");
    assert_eq!(named("file fail:"), 1, "an MB row over 5% fails: {found:?}");
    assert_eq!(
        named("file within:"),
        0,
        "an MB row under 5% passes: {found:?}"
    );
    assert_eq!(
        named("file round:"),
        0,
        "an MB row under 0.02 MB passes though over 5%: {found:?}"
    );
    assert_eq!(found.len(), 5, "{found:?}");
}

fn table(counts: &BTreeMap<String, f64>, baseline: Option<&BTreeMap<String, f64>>) -> String {
    let mut out =
        String::from("| Count | Bytes | Baseline | Target |\n| --- | --- | --- | --- |\n");
    for (name, value) in counts {
        let before = baseline
            .and_then(|baseline| baseline.get(name))
            .map_or_else(String::new, |before| format!("{before} {}", unit(name)));
        let target = match target(name) {
            "" => String::new(),
            target => format!("{target} {}", unit(name)),
        };
        let unit = unit(name);
        // Writing to a String cannot fail.
        let _ = writeln!(out, "| {name} | {value} {unit} | {before} | {target} |");
    }
    out
}

/// The section-7 acceptance limits for #709, each a ratio to the model's `save()` copy: always
/// reported, and they fail the run under `--check-acceptance`, never the 5% gate.
#[cfg(feature = "wal")]
fn acceptance(counts: &BTreeMap<String, f64>) -> Vec<(String, bool, String)> {
    let get = |name: &str| counts.get(name).copied();
    let mut lines = Vec::new();
    for prefix in ["lpg", "rdf", "vector", "vector+idx"] {
        let Some(copy) = get(&format!("{prefix} save copy")) else {
            continue;
        };
        if copy <= 0.0 {
            continue;
        }
        let mut check = |label: &str, value: Option<f64>, limit: f64| {
            if let Some(value) = value {
                lines.push((
                    format!("{prefix} {label}"),
                    value <= limit,
                    format!("{value} MB <= {limit:.2} MB"),
                ));
            }
        };
        // Section 7: at most 1.10 times the copy, or at most 256 KiB (0.262144 MB) above it, since a
        // small store packs to little less than its copy. The larger of the two is the limit.
        check(
            "compact <= max(1.10x copy, copy + 256 KiB)",
            get(&format!("{prefix} file after compact")),
            (copy * 1.10).max(copy + 0.262_144),
        );
        check(
            "close <= 1.35x copy",
            get(&format!("{prefix} file after close")),
            copy * 1.35,
        );
        // The copy, plus a quarter of it, plus the most one checkpoint of the series wrote: a
        // checkpoint writes beside the image before it, so the file has to hold both at the step
        // that writes most, which need not be the last. That figure is a row of the baseline, so a
        // step that writes more fails there instead of raising its own limit. The 4,000 vector case
        // without indexes is held to 1.35 times the copy instead.
        let limit = if prefix == "vector" {
            copy * 1.35
        } else {
            get(&format!("{prefix} file most written in series"))
                .map_or(copy * 1.35, |written| copy * 1.25 + written)
        };
        check(
            "series high within limit",
            get(&format!("{prefix} file high in series")),
            limit,
        );
    }
    lines
}

fn main() {
    // `cargo bench` passes `--bench`; the bench's own flags follow `--`.
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = args.iter().any(|arg| arg == "--check");
    #[cfg(feature = "wal")]
    let check_acceptance = args.iter().any(|arg| arg == "--check-acceptance");
    let update = args.iter().any(|arg| arg == "--update-baseline");
    let out = args
        .iter()
        .position(|arg| arg == "--out")
        .and_then(|at| args.get(at + 1))
        .map(PathBuf::from);

    #[cfg_attr(
        not(any(feature = "wal", feature = "triple-store")),
        expect(unused_mut, reason = "only file or RDF counts extend it")
    )]
    let mut counts: BTreeMap<String, f64> = counts(&run())
        .into_iter()
        .chain(small_graph_counts())
        .map(|(name, value)| (name.to_string(), value))
        .collect();
    #[cfg(feature = "triple-store")]
    counts.extend(
        rdf_counts(&run_rdf())
            .into_iter()
            .map(|(name, value)| (name.to_string(), value)),
    );
    #[cfg(feature = "wal")]
    counts.extend(file_regression::counts());

    // A build measures only the counts its features produce. Drop the baseline's others so
    // `--check` on a lesser build does not flag them as gone; CI builds the full set.
    #[cfg_attr(
        all(
            feature = "triple-store",
            feature = "wal",
            feature = "vector-index",
            feature = "text-index"
        ),
        expect(unused_mut, reason = "only a lesser build drops baseline counts")
    )]
    let mut baseline = read_baseline();
    #[cfg(not(feature = "triple-store"))]
    if let Ok(baseline) = baseline.as_mut() {
        baseline.retain(|name, _| unit(name) != "B/triple" && !name.starts_with("rdf"));
    }
    #[cfg(not(feature = "wal"))]
    if let Ok(baseline) = baseline.as_mut() {
        baseline.retain(|name, _| unit(name) != "MB");
    }
    #[cfg(not(feature = "vector-index"))]
    if let Ok(baseline) = baseline.as_mut() {
        baseline.retain(|name, _| !name.starts_with("vector"));
    }
    #[cfg(not(feature = "text-index"))]
    if let Ok(baseline) = baseline.as_mut() {
        baseline.retain(|name, _| !name.contains("text "));
    }
    let table = table(&counts, baseline.as_ref().ok());
    println!(
        "Memory per entity: {NODES} nodes, {} properties each, {} edges\n\n{table}",
        PROPERTIES.len(),
        NODES * EDGES_PER_NODE
    );
    if let Ok(summary) = std::env::var("GITHUB_STEP_SUMMARY") {
        let text = format!("## Memory per entity (#431)\n\n{table}\n");
        if let Err(error) = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&summary)
            .and_then(|mut file| std::io::Write::write_all(&mut file, text.as_bytes()))
        {
            eprintln!("could not write the step summary {summary}: {error}");
        }
    }
    #[cfg(feature = "wal")]
    let within_limits = {
        let lines = acceptance(&counts);
        if !lines.is_empty() {
            let header = "Acceptance for #709 (limits as ratios to the save() copy, beside the \
                          5% gate):";
            println!("\n{header}");
            for (name, pass, detail) in &lines {
                println!(
                    "  [{}] {name}: {detail}",
                    if *pass { "PASS" } else { "FAIL" }
                );
            }
            if let Ok(summary) = std::env::var("GITHUB_STEP_SUMMARY") {
                use std::fmt::Write as _;
                let mut text = format!("\n### {header}\n\n");
                for (name, pass, detail) in &lines {
                    let mark = if *pass { "PASS" } else { "FAIL" };
                    let _ = writeln!(text, "- **{mark}** {name}: {detail}");
                }
                if let Err(error) = std::fs::OpenOptions::new()
                    .append(true)
                    .create(true)
                    .open(&summary)
                    .and_then(|mut file| std::io::Write::write_all(&mut file, text.as_bytes()))
                {
                    eprintln!("could not write the step summary {summary}: {error}");
                }
            }
        }
        lines.iter().all(|(_, pass, _)| *pass)
    };
    // The full counts go to the table and `--out`; the baseline and the check see only the gated
    // ones, so a non-deterministic row is reported without flaking CI.
    let gated: BTreeMap<String, f64> = counts
        .iter()
        .filter(|(name, _)| is_gated(name))
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    let json = to_json(&counts);
    if let Some(out) = out {
        std::fs::write(&out, &json).unwrap_or_else(|error| panic!("{}: {error}", out.display()));
    }
    if update {
        let path = baseline_path();
        let baseline_json = to_json(&gated);
        std::fs::write(&path, &baseline_json)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        println!(
            "Baseline written to {} (from this build's rows; write it with {CI_FEATURES} so it \
             holds the file and whole-database rows).",
            path.display()
        );
    }
    if check {
        let baseline = baseline.unwrap_or_else(|error| {
            eprintln!("no baseline to check against: {error}");
            std::process::exit(2)
        });
        assert_the_comparison_holds();
        let differences = differences(&gated, &baseline);
        if !differences.is_empty() {
            eprintln!(
                "Memory per entity moved more than {MAX_CHANGE_PERCENT}% from the baseline:\n  {}\n\
                 For a change that is intended (a drop too), run with --update-baseline and commit \
                 the baseline. Use the full feature set so every row is measured: \
                 cargo bench -p grafeo-engine {CI_FEATURES} --bench memory_per_entity -- --check.",
                differences.join("\n  ")
            );
            std::process::exit(1);
        }
        println!("No count moved more than {MAX_CHANGE_PERCENT}% from the baseline.");
    }
    #[cfg(feature = "wal")]
    if check_acceptance && !within_limits {
        eprintln!("A file is larger than its acceptance limit: see the [FAIL] lines above.");
        std::process::exit(3);
    }
}
