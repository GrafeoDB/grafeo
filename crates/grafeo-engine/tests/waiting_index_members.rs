//! `memory_usage()` gives a text or vector index that waits for its first use the number of items
//! it has after that use, and the index still waits. The number is counted once: a later write
//! reaches it with the first use.
//!
//! The oracle is the same number after a search has built or restored the index. Each case checks
//! it for a text index, a vector index restored from its saved form, and one built from the rows.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main waiting_index_members::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "wal",
    feature = "grafeo-file",
    feature = "text-index",
    feature = "vector-index",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams are on the raw store, which no session shows"
)]

use std::path::{Path, PathBuf};

use grafeo_common::testing::residency::instead_of_next_fetch;
use grafeo_common::types::Value;
use grafeo_engine::config::HistoryRetention;
use grafeo_engine::{Config, GrafeoDB};

/// Documents past one store row group (65,536 rows).
const DOCS: i64 = 66_000;

fn run(db: &GrafeoDB, statement: &str) {
    db.execute(statement)
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
}

/// The items of the text index on `:Doc(body)` and of the vector index on `:Doc(emb)`.
fn items(db: &GrafeoDB) -> [usize; 2] {
    let indexes = db.memory_usage().indexes;
    [
        indexes.text_indexes[0].item_count,
        indexes.vector_indexes[0].item_count,
    ]
}

/// How many first uses began a build or a restore.
fn builds(db: &GrafeoDB) -> u64 {
    db.store().unwrap().residency_counts().index_builds
}

fn fetched(db: &GrafeoDB) -> u64 {
    db.store().unwrap().residency_counts().chunks_fetched
}

/// Uses both indexes.
fn search(db: &GrafeoDB) {
    db.text_search("Doc", "body", "garage", 1, None).unwrap();
    db.vector_search("Doc", "emb", &[1.0, 0.0], 1, None, None)
        .unwrap();
}

/// The number while both indexes wait is `wanted`, builds none, and is the one after a search.
#[track_caller]
fn assert_items(db: &GrafeoDB, wanted: [usize; 2], what: &str) {
    let before = builds(db);
    assert_eq!(items(db), wanted, "{what}: while they wait");
    assert_eq!(items(db), wanted, "{what}: asked again");
    assert_eq!(builds(db), before, "{what}: the indexes still wait");
    search(db);
    assert_eq!(builds(db), before + 2, "{what}: the search builds both");
    assert_eq!(items(db), wanted, "{what}: after their first use");
}

#[track_caller]
fn assert_items_now(db: &GrafeoDB, wanted: [usize; 2]) {
    assert_eq!(items(db), wanted);
}

/// A closed file of ten documents: five with a text and five with a vector the index takes.
fn small(dir: &Path) -> PathBuf {
    let path = dir.join("docs.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    for statement in [
        "CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'euclidean'",
        "CREATE INDEX doc_body FOR (d:Doc) ON (d.body) USING TEXT",
        "INSERT (:Doc {n: 1, body: 'the garage in Palo Alto', emb: vector([1.0, 0.0])})",
        "INSERT (:Doc {n: 2, body: 'servers in Prague', emb: vector([0.0, 1.0])})",
        // The same vector as the first: an exact duplicate counts.
        "INSERT (:Doc {n: 3, body: 'the garage', emb: vector([1.0, 0.0])})",
        // No text, no vector.
        "INSERT (:Doc {n: 4})",
        // A number where a text belongs.
        "INSERT (:Doc {n: 5, body: 5})",
        // Texts without a word that the index keeps.
        "INSERT (:Doc {n: 6, body: '', emb: vector([2.0, 2.0])})",
        "INSERT (:Doc {n: 11, body: 'the'})",
        // Another label is in neither.
        "INSERT (:Draft {n: 7, body: 'a draft', emb: vector([3.0, 3.0])})",
        "INSERT (:Doc:Draft {n: 8, body: 'both labels', emb: vector([4.0, 4.0])})",
        "INSERT (:Doc {n: 9, body: 'a text alone'})",
    ] {
        run(&db, statement);
    }
    db.close().unwrap();
    path
}

/// The numbers of [`small`].
const SMALL: [usize; 2] = [5, 5];

#[test]
fn an_index_that_waits_has_the_items_of_its_first_use() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(small(dir.path())).unwrap();
    assert_items(&db, SMALL, "after a reopen");
}

/// Each write before the first call is in the number: of the rows of a saved form it changed too.
#[test]
fn the_number_has_the_writes_before_it() {
    let cases: &[(&str, [usize; 2])] = &[
        (
            "INSERT (:Doc {n: 10, body: 'new', emb: vector([5.0, 5.0])})",
            [6, 6],
        ),
        ("MATCH (d:Doc {n: 1}) SET d.body = 1", [4, 5]),
        ("MATCH (d:Doc {n: 1}) SET d.body = 'the'", [4, 5]),
        ("MATCH (d:Doc {n: 1}) REMOVE d.emb", [5, 4]),
        ("MATCH (d:Doc {n: 4}) SET d.body = 'now a text'", [6, 5]),
        ("MATCH (d:Doc {n: 6}) SET d.body = 'garage'", [6, 5]),
        (
            "MATCH (d:Doc {n: 5}) SET d.emb = vector([1.0, 1.0])",
            [5, 6],
        ),
        ("MATCH (d:Doc {n: 1}) REMOVE d:Doc", [4, 4]),
        ("MATCH (d:Draft {n: 7}) SET d:Doc", [6, 6]),
        ("MATCH (d:Draft {n: 7}) SET d.body = 2", [5, 5]),
        ("MATCH (d:Doc {n: 9}) SET d.n = 90", [5, 5]),
        (
            "MATCH (d:Doc {n: 2}) SET d.emb = vector([9.0, 9.0])",
            [5, 5],
        ),
    ];
    for (statement, wanted) in cases {
        let dir = tempfile::tempdir().unwrap();
        let db = GrafeoDB::open(small(dir.path())).unwrap();
        run(&db, statement);
        assert_items(&db, *wanted, statement);
    }
}

/// A text without a term of the index's tokenizer is in neither number. Each text has a label and
/// an index of its own.
#[test]
fn a_text_counts_when_the_tokenizer_finds_a_term() {
    // The text, and whether it counts with each of `OPTIONS`.
    const TEXTS: [(&str, [bool; 6]); 11] = [
        ("", [false; 6]),
        (" \t\n\u{3000} ", [false; 6]),
        ("... - !?", [false; 6]),
        ("the", [false, false, true, false, true, false]),
        ("the, and THE", [false, false, true, false, true, false]),
        ("the graph", [true; 6]),
        ("the - graph", [true; 6]),
        ("x", [false, false, true, true, true, true]),
        ("x yz", [true; 6]),
        ("住在柏林", [true; 6]),
        ("住在", [true, false, true, false, true, false]),
    ];
    const OPTIONS: [&str; 6] = [
        "{tokenizer: 'simple'}",
        "{tokenizer: 'simple', stop_words: ['the', 'and', '住在']}",
        "{tokenizer: 'standard'}",
        "{tokenizer: 'standard', stop_words: ['the', 'and', '住在']}",
        "{tokenizer: 'cjk_bigram'}",
        "{tokenizer: 'cjk_bigram', stop_words: ['the', 'and', '住在']}",
    ];
    for (at, options) in OPTIONS.iter().enumerate() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("texts.grafeo");
        let db = GrafeoDB::open(&path).unwrap();
        for (number, (text, _)) in TEXTS.iter().enumerate() {
            let label = format!("T{number:02}");
            run(
                &db,
                &format!(
                    "CREATE INDEX {label}_body FOR (d:{label}) ON (d.body) USING TEXT \
                     {options}"
                ),
            );
            let session = db.session();
            let text = [("text".to_string(), Value::from(*text))];
            session
                .execute_with_params(
                    &format!("INSERT (:{label} {{body: $text}})"),
                    text.into_iter().collect(),
                )
                .unwrap();
        }
        db.close().unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        let counts = || {
            let mut indexes = db.memory_usage().indexes.text_indexes;
            indexes.sort_by(|a, b| a.name.cmp(&b.name));
            let counts: Vec<usize> = indexes.iter().map(|index| index.item_count).collect();
            counts
        };
        let wanted: Vec<usize> = TEXTS.iter().map(|(_, taken)| taken[at].into()).collect();
        let before = builds(&db);
        assert_eq!(counts(), wanted, "{options}: while they wait");
        assert_eq!(builds(&db), before, "{options}: the indexes still wait");
        for number in 0..TEXTS.len() {
            db.text_search(&format!("T{number:02}"), "body", "graph", 1, None)
                .unwrap();
        }
        assert_eq!(counts(), wanted, "{options}: after their first use");
    }
}

/// A deleted node that a collect took out is not counted, as a built index has it no more.
#[test]
fn a_deleted_node_is_not_counted() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(small(dir.path())).unwrap();
    run(&db, "MATCH (d:Doc {n: 1}) DELETE d");
    // A later commit, so that no reader is left that sees the node.
    run(&db, "INSERT (:Tick)");
    db.gc();
    assert_items(&db, [4, 4], "after the delete");
}

/// The number is counted once: asking again reads nothing, also after a commit, and leaves it as it
/// was. The first search gives the number of now.
#[test]
fn a_number_is_kept_until_the_first_use() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(small(dir.path())).unwrap();
    assert_eq!(items(&db), SMALL);
    run(
        &db,
        "INSERT (:Doc {n: 10, body: 'new', emb: vector([5.0, 5.0])})",
    );
    let read = fetched(&db);
    assert_eq!(items(&db), SMALL);
    assert_eq!(fetched(&db), read, "nothing is read again");
    search(&db);
    assert_items_now(&db, [6, 6]);
    run(&db, "MATCH (d:Doc {n: 10}) REMOVE d:Doc");
    assert_items_now(&db, SMALL);
}

/// An index of a named graph is counted as one of the default graph.
#[test]
fn an_index_of_a_named_graph_is_counted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("graphs.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    run(&db, "CREATE GRAPH notes");
    {
        let session = db.session();
        for statement in [
            "USE GRAPH notes",
            "CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'euclidean'",
            "CREATE INDEX doc_body FOR (d:Doc) ON (d.body) USING TEXT",
            "INSERT (:Doc {body: 'the garage', emb: vector([1.0, 0.0])}), (:Doc {body: 'servers'})",
        ] {
            session
                .execute(statement)
                .unwrap_or_else(|error| panic!("{statement}: {error}"));
        }
    }
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    assert_items_now(&db, [2, 1]);
}

/// A database that keeps its history counts the newest state alone.
#[test]
fn kept_history_counts_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let open = || {
        GrafeoDB::with_config(
            Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
        )
        .unwrap()
    };
    let db = open();
    for statement in [
        "CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'euclidean'",
        "CREATE INDEX doc_body FOR (d:Doc) ON (d.body) USING TEXT",
        "INSERT (:Doc {n: 1, body: 'first', emb: vector([1.0, 0.0])})",
        "INSERT (:Doc {n: 2, body: 'second', emb: vector([0.0, 1.0])})",
        "MATCH (d:Doc {n: 1}) SET d.body = 'again', d.emb = vector([3.0, 3.0])",
        "MATCH (d:Doc {n: 2}) SET d.body = 2, d.emb = null",
    ] {
        run(&db, statement);
    }
    db.close().unwrap();
    assert_items(&open(), [1, 1], "with history");
}

/// More rows than a row group and than one hold of the lock takes. The vectors of a saved form
/// without a changed row are counted from that alone: their column stays on file.
#[test]
fn a_count_goes_over_every_row_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("large.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    for statement in [
        "CREATE VECTOR INDEX doc_emb ON :Doc(emb) DIMENSION 2 METRIC 'euclidean'",
        &format!("UNWIND range(1, {DOCS}) AS i INSERT (:Doc {{n: i}})"),
        "MATCH (d:Doc) WHERE d.n % 1000 = 1 \
         SET d.emb = vector([CAST(d.n AS FLOAT), 1.0])",
    ] {
        run(&db, statement);
    }
    db.close().unwrap();

    let vectors = |db: &GrafeoDB| db.memory_usage().indexes.vector_indexes[0].item_count;
    let db = GrafeoDB::open(&path).unwrap();
    let read = fetched(&db);
    assert_eq!(vectors(&db), 66);
    assert_eq!(fetched(&db), read, "counted from the saved form");
    drop(db);

    let db = GrafeoDB::open(&path).unwrap();
    for statement in [
        "INSERT (:Doc {n: 0, emb: vector([0.0, 0.0])})",
        "CREATE INDEX doc_body FOR (d:Doc) ON (d.body) USING TEXT",
        "MATCH (d:Doc) SET d.body = 'doc ' || CAST(d.n AS STRING)",
    ] {
        run(&db, statement);
    }
    db.close().unwrap();
    let docs = usize::try_from(DOCS).unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    run(&db, "MATCH (d:Doc {n: 1}) REMOVE d.emb");
    assert_items(&db, [docs + 1, 66], "two row groups, a row changed");
}

/// `detailed_stats()` gives bytes alone, so it reads no row for them.
#[test]
fn detailed_stats_count_no_items() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(small(dir.path())).unwrap();
    let stats = db.detailed_stats().unwrap();
    let read = fetched(&db);
    assert_eq!(
        db.detailed_stats().unwrap().memory_bytes,
        stats.memory_bytes
    );
    assert_eq!(fetched(&db), read);
    // The items are still to be counted.
    assert_eq!(items(&db), SMALL);
    assert!(fetched(&db) > read);
}

/// A read of the file that fails gives 0 for that index and is not remembered.
#[test]
fn a_failed_read_gives_no_items_and_is_tried_again() {
    let dir = tempfile::tempdir().unwrap();
    let db = GrafeoDB::open(small(dir.path())).unwrap();
    instead_of_next_fetch(0, || {});
    let first = items(&db);
    assert!(first.contains(&0), "{first:?}");
    assert_items(&db, SMALL, "once the file reads again");
}

/// A vector index of a 0.5 file: its number is right as soon as the file is migrated, and when
/// it is opened again. The vectors of this file are in the spill directory beside it.
#[test]
fn an_index_of_a_migrated_file_has_its_items_before_its_first_use() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/closed-while-spilled/0.5.44");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("spilled.grafeo");
    std::fs::copy(fixture.join("spilled.grafeo"), &path).unwrap();
    let spill = dir.path().join("spilled.grafeo.spill");
    std::fs::create_dir(&spill).unwrap();
    for file in std::fs::read_dir(fixture.join("spilled.grafeo.spill")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), spill.join(file.file_name())).unwrap();
    }
    let count = |db: &GrafeoDB| db.memory_usage().indexes.vector_indexes[0].item_count;
    for open in ["migrated", "opened again"] {
        let db = GrafeoDB::open(&path).unwrap();
        assert_eq!(count(&db), 3, "{open}: before the first use");
        db.vector_search("Item", "embedding", &[3.0, 19.0, 88.0], 1, None, None)
            .unwrap();
        assert_eq!(count(&db), 3, "{open}: after it");
        db.close().unwrap();
    }
}
