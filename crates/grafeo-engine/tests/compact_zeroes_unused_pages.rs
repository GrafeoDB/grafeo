//! `compact()` overwrites the pages of the file that its new image does not
//! use, and keeps every page the image reaches: what a database returns
//! before `compact()` it returns after a reopen, and the reopen rebuilds
//! nothing (its close leaves the file as it was).
//!
//! - A file with many kinds of section.
//! - A file whose image keeps chunks an earlier checkpoint wrote.
//! - A database that keeps history, whose removed value is still returned at
//!   its epoch.
//!
//! The bytes `compact()` writes for its checkpoint and for the zeroing are
//! reported, not checked.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main compact_zeroes_unused_pages:: -- --nocapture
//! ```

#![cfg(all(feature = "gql", feature = "grafeo-file"))]

use std::fmt::Debug;
use std::path::Path;

use grafeo_common::types::Value;
use grafeo_engine::config::HistoryRetention;
use grafeo_engine::{Config, GrafeoDB};

fn rows(db: &GrafeoDB, query: &str) -> Vec<Vec<Value>> {
    db.execute(query)
        .unwrap_or_else(|error| panic!("{query}: {error}"))
        .rows()
        .to_vec()
}

/// People with a name and a city, and a large previous image: 3,000 fillers
/// written and checkpointed, then deleted.
fn people_over_a_large_previous_image(db: &GrafeoDB) {
    db.execute(
        "INSERT (a:Person {name: 'Alix', city: 'Amsterdam'})-[:KNOWS {since: 2019}]->\
         (:Person {name: 'Gus', city: 'Utrecht'}), (:Person {name: 'Mia', city: 'Prague'})",
    )
    .unwrap();
    db.execute(
        "UNWIND range(1, 3000) AS i INSERT (:Filler {i: i, text: 'Hans Landa ' + toString(i)})",
    )
    .unwrap();
    db.wal_checkpoint().unwrap();
    db.execute("MATCH (f:Filler) DETACH DELETE f").unwrap();
}

/// What the database returns: people, who knows whom, the fillers left.
fn people(db: &GrafeoDB) -> Vec<Vec<Vec<Value>>> {
    vec![
        rows(
            db,
            "MATCH (p:Person) WHERE p.name IS NOT NULL RETURN p.name AS name, p.city \
             ORDER BY name",
        ),
        rows(
            db,
            "MATCH (a:Person)-[k:KNOWS]->(b:Person) RETURN a.name, b.name, k.since",
        ),
        rows(db, "MATCH (f:Filler) RETURN count(f)"),
    ]
}

/// Search hits as rows of node ids.
fn hits<S>(found: Vec<(grafeo_common::types::NodeId, S)>) -> Vec<Vec<Value>> {
    found
        .into_iter()
        .map(|(id, _)| vec![Value::from(i64::try_from(id.as_u64()).unwrap())])
        .collect()
}

/// Compacts `db`, which returns what `dump` returned before; returns that.
fn compact<T: PartialEq + Debug>(db: &mut GrafeoDB, dump: impl Fn(&GrafeoDB) -> T) -> T {
    let before = dump(db);
    db.compact().unwrap();
    assert_eq!(dump(db), before, "after compact()");
    before
}

/// Closes `db` and reopens the file read-write: the reopened database
/// returns `before`, and its close leaves the file's bytes as they were.
fn reopen<T: PartialEq + Debug>(
    db: GrafeoDB,
    path: &Path,
    before: &T,
    dump: impl Fn(&GrafeoDB) -> T,
) {
    db.close().unwrap();
    drop(db);
    let compacted = std::fs::read(path).unwrap();

    let reopened = GrafeoDB::open(path).unwrap();
    assert_eq!(&dump(&reopened), before, "after the reopen");
    reopened.close().unwrap();
    drop(reopened);
    assert!(
        std::fs::read(path).unwrap() == compacted,
        "the reopen rebuilt something, and its close saved it"
    );
}

#[test]
fn compact_keeps_every_section_the_image_reaches() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("every.grafeo");
    let mut db = GrafeoDB::open(&path).unwrap();
    db.execute("CREATE CONSTRAINT person_name FOR (p:Person) ON (p.name) UNIQUE")
        .unwrap();
    people_over_a_large_previous_image(&db);
    db.create_property_index("city").unwrap();
    db.create_graph("trips").unwrap();
    db.graph("trips")
        .unwrap()
        .execute("INSERT (:City {name: 'Paris'})-[:ROUTE {km: 1030}]->(:City {name: 'Prague'})")
        .unwrap();
    #[cfg(feature = "text-index")]
    {
        db.execute(
            "MATCH (p:Person {name: 'Alix'}) SET p.bio = 'canals and bicycles in Amsterdam'",
        )
        .unwrap();
        db.create_text_index("Person", "bio").unwrap();
    }
    #[cfg(feature = "vector-index")]
    {
        db.execute(
            "MATCH (p:Person) SET p.embedding = CASE p.name \
             WHEN 'Alix' THEN vector([3.0, 19.0, 88.0]) \
             WHEN 'Gus' THEN vector([88.0, 19.0, 3.0]) \
             ELSE vector([19.0, 88.0, 3.0]) END",
        )
        .unwrap();
        db.create_vector_index("Person", "embedding", None, None, None, None, None)
            .unwrap();
    }
    #[cfg(feature = "sparql")]
    db.execute_sparql(
        "INSERT DATA { <http://example.org/alix> <http://example.org/knows> \
         <http://example.org/gus> }",
    )
    .unwrap();

    let every = |db: &GrafeoDB| {
        let mut dump = people(db);
        dump.push(
            db.graph("trips")
                .unwrap()
                .execute("MATCH (a:City)-[r:ROUTE]->(b:City) RETURN a.name, b.name, r.km")
                .unwrap()
                .rows()
                .to_vec(),
        );
        dump.push(rows(db, "MATCH (p:Person {city: 'Prague'}) RETURN p.name"));
        #[cfg(feature = "text-index")]
        dump.push(hits(
            db.text_search("Person", "bio", "canals", 3, None).unwrap(),
        ));
        #[cfg(feature = "vector-index")]
        dump.push(hits(
            db.vector_search("Person", "embedding", &[3.0, 19.0, 80.0], 3, None, None)
                .unwrap(),
        ));
        #[cfg(feature = "sparql")]
        dump.push(
            db.execute_sparql("SELECT ?s ?o WHERE { ?s <http://example.org/knows> ?o }")
                .unwrap()
                .rows()
                .to_vec(),
        );
        dump
    };
    let before = compact(&mut db, every);
    reopen(db, &path, &before, every);
}

#[test]
fn compact_keeps_chunks_an_earlier_checkpoint_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("earlier.grafeo");
    let mut db = GrafeoDB::open(&path).unwrap();
    db.execute("UNWIND range(1, 20000) AS i INSERT (:Person {i: i, city: 'Berlin'})")
        .unwrap();
    db.wal_checkpoint().unwrap();
    db.execute("MATCH (p:Person {i: 19000}) SET p.city = 'Prague'")
        .unwrap();
    db.wal_checkpoint().unwrap();
    people_over_a_large_previous_image(&db);

    let dump = |db: &GrafeoDB| {
        let mut dump = people(db);
        dump.push(rows(
            db,
            "MATCH (p:Person) WHERE p.i IS NOT NULL \
             RETURN p.city AS city, count(p), min(p.i), max(p.i) ORDER BY city",
        ));
        dump
    };
    let before = compact(&mut db, dump);
    #[expect(deprecated, reason = "the chunk counts are the file manager's alone")]
    let stats = db.file_manager().unwrap().last_checkpoint_stats();
    let stats = stats.expect("compact() checkpointed");
    assert!(
        stats.chunks_reused > 0,
        "compact()'s image keeps chunks written before it: {stats:?}"
    );
    reopen(db, &path, &before, dump);
}

#[test]
fn compact_keeps_a_removed_value_the_history_retains() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("history.grafeo");
    let mut db = GrafeoDB::with_config(
        Config::persistent(&path).with_history_retention(HistoryRetention::Forever),
    )
    .unwrap();
    let vincent = db.create_node(&["Person"]).unwrap();
    db.set_node_property(vincent, "city", Value::from("Amsterdam"))
        .unwrap();
    let amsterdam = db.current_epoch();
    db.wal_checkpoint().unwrap();
    db.execute("MATCH (p:Person) REMOVE p.city").unwrap();
    people_over_a_large_previous_image(&db);

    let dump = |db: &GrafeoDB| {
        (
            people(db),
            db.get_node_property_at_epoch(vincent, "city", amsterdam)
                .unwrap(),
        )
    };
    let before = compact(&mut db, dump);
    assert_eq!(
        before.1,
        Some(Value::from("Amsterdam")),
        "the removed city at its epoch"
    );
    reopen(db, &path, &before, dump);
}

/// Reports what `compact()` writes on a file with a large previous image:
/// its checkpoint, and the zeroed pages (the file's length less the header
/// pages and the image's pages). Not checked: run with `--nocapture`.
#[test]
fn compact_reports_the_bytes_it_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("report.grafeo");
    let mut db = GrafeoDB::open(&path).unwrap();
    people_over_a_large_previous_image(&db);
    db.compact().unwrap();
    #[expect(deprecated, reason = "the byte counts are the file manager's alone")]
    let file = db.file_manager().unwrap();
    let checkpoint = file
        .last_checkpoint_stats()
        .expect("compact() checkpointed");
    let image = file.image_stats().unwrap();
    let length = file.file_size().unwrap();
    let zeroed = length - (3 + image.pages) * 4096;
    println!(
        "compact() on a file of {length} bytes: its checkpoint wrote {} bytes, the zeroing \
         {zeroed} bytes",
        checkpoint.bytes_written
    );
    assert!(zeroed > 0, "the previous image left pages to zero");
}
