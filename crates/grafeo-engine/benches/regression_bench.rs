//! Targeted regression benchmarks for documented performance vectors.
//!
//! These benchmarks cover the three regression categories identified in
//! performance-degradation.md (50-120% multi-hop regression between v0.5.6
//! and v0.5.21):
//!
//! 1. Multi-hop traversal: vtable dispatch + MVCC compounding at depth
//! 2. Repeated execution: parser overhead compounding across many queries
//! 3. Edge type filtering: MVCC edge_type_versioned lookup overhead
//!
//! 4. Open: a database file with a vector index opened, and its first search,
//!    with the index restored from the file and built from the vectors (#711)
//!
//! A case that times a path another case already times is left out (one-hop
//! and two-hop patterns: query_bench; the same paths at larger sizes or
//! counts), which keeps CodSpeed's run short.
//!
//! Run with: cargo bench -p grafeo-engine --bench regression_bench
//! All features: cargo bench --all-features --bench regression_bench
// reason: criterion_group! expansion from codspeed-criterion-compat does not
// carry doc comments on the generated wrapper functions.
#![allow(missing_docs)]

use std::hint::black_box;
use std::time::Duration;

#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
use criterion::BatchSize;
use criterion::{Criterion, criterion_group, criterion_main};

use grafeo_engine::GrafeoDB;

#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
mod support;

#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
#[path = "../tests/common/rewrite.rs"]
mod rewrite;

// ============================================================================
// Setup helpers
// ============================================================================

/// Sets up a social graph with Person nodes and KNOWS edges.
fn setup_social_graph(node_count: usize, edge_multiplier: usize) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();

    for i in 0..node_count {
        let query = format!(
            "INSERT (:Person {{id: {}, name: 'User{}', age: {}}})",
            i,
            i,
            20 + (i % 50)
        );
        session.execute(&query).unwrap();
    }

    let edge_count = node_count * edge_multiplier;
    for i in 0..edge_count {
        let src = i % node_count;
        let dst = (i * 7 + 13) % node_count;
        if src != dst {
            let query = format!(
                "MATCH (a:Person {{id: {}}}), (b:Person {{id: {}}}) CREATE (a)-[:KNOWS]->(b)",
                src, dst
            );
            let _ = session.execute(&query);
        }
    }

    db
}

/// Sets up a graph with multiple edge types for filtering benchmarks.
/// Creates KNOWS, FOLLOWS, and LIKES edges between Person nodes.
fn setup_multi_type_graph(node_count: usize) -> GrafeoDB {
    let db = GrafeoDB::new_in_memory();
    let session = db.session();

    for i in 0..node_count {
        let query = format!("INSERT (:Person {{id: {}, name: 'User{}'}})", i, i);
        session.execute(&query).unwrap();
    }

    let types = ["KNOWS", "FOLLOWS", "LIKES"];
    let edges_per_type = node_count * 3;
    for (type_idx, edge_type) in types.iter().enumerate() {
        for i in 0..edges_per_type {
            let src = i % node_count;
            let dst = (i * (type_idx + 3) + 7) % node_count;
            if src != dst {
                let query = format!(
                    "MATCH (a:Person {{id: {}}}), (b:Person {{id: {}}}) CREATE (a)-[:{}]->(b)",
                    src, dst, edge_type
                );
                let _ = session.execute(&query);
            }
        }
    }

    db
}

// ============================================================================
// Multi-hop traversal benchmarks
// ============================================================================

fn bench_3hop_1k(c: &mut Criterion) {
    let db = setup_social_graph(1_000, 5);
    let session = db.session();

    let mut group = c.benchmark_group("multihop");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));

    group.bench_function("regression_3hop_1k", |b| {
        b.iter(|| {
            let result = session
                .execute(
                    "MATCH (a:Person {id: 0})-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(d) \
                     RETURN DISTINCT d.id LIMIT 5000",
                )
                .unwrap();
            black_box(result)
        });
    });

    group.finish();
}

// ============================================================================
// Repeated execution benchmarks
// ============================================================================

fn bench_repeat_unique_100(c: &mut Criterion) {
    let db = setup_social_graph(1_000, 5);
    let session = db.session();

    let mut group = c.benchmark_group("repeated");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));

    group.bench_function("regression_repeat_unique_100", |b| {
        b.iter(|| {
            for i in 0..100 {
                let query = format!("MATCH (n:Person {{id: {}}}) RETURN n.name", i);
                let result = session.execute(&query).unwrap();
                black_box(result);
            }
        });
    });

    group.finish();
}

fn bench_repeat_cached_500(c: &mut Criterion) {
    let db = setup_social_graph(1_000, 5);
    let session = db.session();

    let mut group = c.benchmark_group("repeated");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));

    group.bench_function("regression_repeat_cached_500", |b| {
        b.iter(|| {
            for _ in 0..500 {
                let result = session
                    .execute("MATCH (n:Person {id: 42}) RETURN n.name")
                    .unwrap();
                black_box(result);
            }
        });
    });

    group.finish();
}

// ============================================================================
// Edge type filtering benchmarks
// ============================================================================

fn bench_edge_filter_single(c: &mut Criterion) {
    let db = setup_multi_type_graph(2_000);
    let session = db.session();

    let mut group = c.benchmark_group("edge_filter");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));

    group.bench_function("regression_edge_filter_single", |b| {
        b.iter(|| {
            let result = session
                .execute("MATCH (a:Person {id: 0})-[:KNOWS]->(b) RETURN b.id")
                .unwrap();
            black_box(result)
        });
    });

    group.finish();
}

fn bench_edge_filter_follows(c: &mut Criterion) {
    let db = setup_multi_type_graph(2_000);
    let session = db.session();

    let mut group = c.benchmark_group("edge_filter");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));

    // Second edge type filter: tests MVCC edge_type_versioned with a
    // different type in the same graph (compare against single/KNOWS).
    group.bench_function("regression_edge_filter_follows", |b| {
        b.iter(|| {
            let result = session
                .execute("MATCH (a:Person {id: 0})-[:FOLLOWS]->(b) RETURN b.id")
                .unwrap();
            black_box(result)
        });
    });

    group.finish();
}

fn bench_edge_filter_any(c: &mut Criterion) {
    let db = setup_multi_type_graph(2_000);
    let session = db.session();

    let mut group = c.benchmark_group("edge_filter");
    group.measurement_time(Duration::from_secs(10));
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(3));

    group.bench_function("regression_edge_filter_any", |b| {
        b.iter(|| {
            let result = session
                .execute("MATCH (a:Person {id: 0})-->(b) RETURN b.id")
                .unwrap();
            black_box(result)
        });
    });

    group.finish();
}

// ============================================================================
// Open benchmarks
// ============================================================================

/// The nodes of the open benchmarks' file. The release notes' figure is measured once, natively,
/// with this set to 100,000 (`cargo bench --all-features -p grafeo-engine --bench
/// regression_bench -- regression_open_`); CI keeps 2,000, where a build from the vectors still
/// stands out against the open and CodSpeed's run stays short.
#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
const OPEN_NODES: usize = 2_000;

/// The dimensions of each vector of the open benchmarks.
#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
const OPEN_DIMENSIONS: usize = 128;

/// A database file at `path` of [`OPEN_NODES`] `:Doc` nodes with seeded vectors under a vector
/// index, closed, so its last checkpoint saved the index.
#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
fn write_vector_file(path: &std::path::Path) {
    let db = GrafeoDB::open(path).unwrap();
    let mut random = support::Xorshift::new(0x0BE7_5EED_0711);
    let vectors: Vec<Vec<f32>> = (0..OPEN_NODES)
        .map(|_| {
            (0..OPEN_DIMENSIONS)
                .map(|_| {
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "a value below 2^24 is exact in an f32"
                    )]
                    let value = random.below(1 << 24) as f32 / 16_777_216.0;
                    value
                })
                .collect()
        })
        .collect();
    db.batch_create_nodes("Doc", "embedding", vectors).unwrap();
    db.create_vector_index(
        "Doc",
        "embedding",
        Some(OPEN_DIMENSIONS),
        Some("euclidean"),
        None,
        None,
        None,
    )
    .unwrap();
    db.close().unwrap();
}

/// Moves the saved vector index of the file at `path` to another epoch, so an open builds the
/// index from the vectors instead of restoring it.
#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
fn unsave_vector_index(path: &std::path::Path) {
    use grafeo_common::storage::SectionType;
    use grafeo_core::graph::rowgroup::saved::{encode_meta, read_meta};

    let manager = grafeo_storage::file::GrafeoFileManager::open(path, None).unwrap();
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
    meta.epoch += 1;
    let bytes = encode_meta(&meta).unwrap();
    rewrite::rewrite_section(path, SectionType::VectorStore, |section| {
        section
            .chunks
            .last_mut()
            .expect("the metadata chunk, last")
            .1 = bytes;
    });
}

/// A read-only open of the file at `path` and its first search; read-only, so no iteration
/// writes the file.
#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
fn open_and_search(path: &std::path::Path, query: &[f32]) -> GrafeoDB {
    let db = GrafeoDB::open_read_only(path).unwrap();
    black_box(
        db.vector_search("Doc", "embedding", query, 10, None, None)
            .unwrap(),
    );
    db
}

#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
fn bench_open_vector_index(c: &mut Criterion) {
    let dir = tempfile::tempdir().unwrap();
    let saved = dir.path().join("saved.grafeo");
    let rebuilt = dir.path().join("rebuilt.grafeo");
    write_vector_file(&saved);
    std::fs::copy(&saved, &rebuilt).unwrap();
    unsave_vector_index(&rebuilt);
    let query = vec![0.5_f32; OPEN_DIMENSIONS];

    let mut group = c.benchmark_group("open");
    group.sample_size(10);
    group.bench_function("regression_open_saved_vector_index_2k", |b| {
        b.iter_batched(
            || (),
            |()| open_and_search(&saved, &query),
            BatchSize::PerIteration,
        );
    });
    group.bench_function("regression_open_rebuilt_vector_index_2k", |b| {
        b.iter_batched(
            || (),
            |()| open_and_search(&rebuilt, &query),
            BatchSize::PerIteration,
        );
    });
    group.finish();
}

// ============================================================================
// Groups and main
// ============================================================================

criterion_group!(multihop_benches, bench_3hop_1k);

criterion_group!(
    repeated_benches,
    bench_repeat_unique_100,
    bench_repeat_cached_500,
);

criterion_group!(
    edge_filter_benches,
    bench_edge_filter_single,
    bench_edge_filter_follows,
    bench_edge_filter_any,
);

#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
criterion_group!(open_benches, bench_open_vector_index);

#[cfg(all(feature = "vector-index", feature = "grafeo-file"))]
criterion_main!(
    multihop_benches,
    repeated_benches,
    edge_filter_benches,
    open_benches
);
#[cfg(not(all(feature = "vector-index", feature = "grafeo-file")))]
criterion_main!(multihop_benches, repeated_benches, edge_filter_benches);
