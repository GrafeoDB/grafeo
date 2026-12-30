//! #713: indexes built at their first use. An open declares every index of the file and of the WAL
//! and builds none; the first statement that uses one builds it.
//!
//! - **The first use** is a lookup, a unique check, a vector or a text search. Plans, `SHOW INDEXES`,
//!   `DROP INDEX`, a checkpoint and a close build none.
//! - **A build that fails** leaves the index declared, and the next use builds it. A lookup reads
//!   without the index and says so in one warning; a write whose unique check needs the index
//!   fails; a search builds past the memory limit, and fails only where a read does.
//! - **Beside a build** other transactions begin and commit, and a timeout of the statement that began
//!   it does not stop it.
//! - **The definition** stays whole whether the index was built or not: through checkpoints, a
//!   close, `compact()`, a backup, `save()` and a snapshot.
//!
//! The oracle of a lookup or search is the row whose values it asks for; of a definition, the same
//! file with every index built.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main lazy_indexes::
//! ```

#![cfg(all(
    feature = "gql",
    feature = "cypher",
    feature = "sql-pgq",
    feature = "wal",
    feature = "grafeo-file",
    feature = "text-index",
    feature = "vector-index",
    feature = "testing-residency"
))]
#![allow(
    deprecated,
    reason = "the residency seams and the store's counts are on the raw store, which no session shows"
)]

use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Barrier, LazyLock, mpsc};
use std::time::Duration;

use grafeo_common::memory::buffer::{MemoryGrant, MemoryRegion};
use grafeo_common::testing::child_process;
use grafeo_common::testing::residency::{
    before_next_install, disarm_while_restores_decode, instead_of_next_fetch, run_before_install,
    run_instead_of_fetch, while_restores_decode,
};
use grafeo_common::types::{NodeId, PropertyKey, ReadView, Value};
use grafeo_common::utils::error::{ErrorCode, Result};
use grafeo_core::graph::GraphStore;
use grafeo_engine::session::Session;
use grafeo_engine::{Config, GrafeoDB, TextIndexOptions, TokenizerKind};

use crate::common::chunks::{column_chunk, damage};
use crate::common::replay::reopened_after_crash;

/// The first-use builds the default graph's store began, and those of them that failed.
fn builds(db: &GrafeoDB) -> [u64; 2] {
    let counts = db.store().unwrap().residency_counts();
    [counts.index_builds, counts.index_builds_failed]
}

/// The commits in the default graph: two store row groups (65,536 rows each).
pub(crate) const COMMITS: i64 = 70_000;

/// What the fixture holds: commits by a hundred authors with an index on the author, eight people
/// with a unique name, a vector and a text index, edges from people in the second row group to
/// commits in both, and a named graph with labels of its own.
pub(crate) fn write_fixture(db: &GrafeoDB) {
    let people = [
        ("Richard", "Palo Alto", "compression first"),
        ("Dinesh", "Amsterdam", "java and gold chains"),
        ("Gilfoyle", "Prague", "servers in the garage"),
        ("Jared", "Vienna", "the business of compression"),
        ("Erlich", "Palo Alto", "the incubator"),
        ("Monica", "Berlin", "compression pays"),
        ("Nelson", "Berlin", "the garage and the roof"),
        ("Laurie", "Vienna", "returns"),
    ];
    let run = |statement: &str| {
        db.execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    };
    run("CREATE CONSTRAINT person_name FOR (p:Person) ON (p.name) UNIQUE");
    run("CREATE INDEX commit_author FOR (c:Commit) ON (c.author)");
    run(&format!(
        "UNWIND range(1, {COMMITS}) AS i INSERT (:Commit {{id: i, \
         author: 'person ' || CAST(i % 100 AS STRING), size: CAST(i AS FLOAT) / 4.0, \
         tag: CASE WHEN i % 2 = 0 THEN 'even' ELSE i END}})"
    ));
    for (n, (name, city, motto)) in people.into_iter().enumerate() {
        run(&format!(
            "INSERT (:Person {{name: '{name}', city: '{city}', motto: '{motto}', \
             emb: vector([{}.0, {n}.0, 1.0])}})",
            n % 3
        ));
    }
    for statement in [
        "CREATE VECTOR INDEX person_emb ON :Person(emb) DIMENSION 3 METRIC 'euclidean'",
        "CREATE INDEX person_motto FOR (p:Person) ON (p.motto) USING TEXT",
        "UNWIND [['Richard', 3], ['Dinesh', 69000], ['Gilfoyle', 12], ['Jared', 69500]] AS w \
         MATCH (p:Person {name: w[0]}), (c:Commit {id: w[1]}) INSERT (p)-[:WROTE {at: w[1]}]->(c)",
        "MATCH (a:Person {name: 'Richard'}), (b:Person) WHERE b.name <> 'Richard' \
         INSERT (a)-[:KNOWS]->(b)",
        "MATCH (c:Commit) WHERE c.id % 1000 = 7 DELETE c",
        "CREATE GRAPH hooli",
        "USE hooli INSERT (:Executive {name: 'Gavin'})-[:OWNS]->(:Product {name: 'Nucleus'})",
    ] {
        run(statement);
    }
}

/// A closed file of the fixture.
pub(crate) fn fixture(dir: &Path) -> PathBuf {
    let path = dir.join("fixture.grafeo");
    let db = GrafeoDB::open(&path).unwrap();
    write_fixture(&db);
    db.close().unwrap();
    path
}

/// The rows of a statement, as text.
pub(crate) fn rows(db: &GrafeoDB, language: &str, statement: &str) -> String {
    let result = db
        .session()
        .execute_language(statement, language, None)
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
    format!("{:?}", result.rows())
}

/// The people nearest to two points, and those whose motto is about compression, by the indexes.
pub(crate) fn searches(db: &GrafeoDB) -> String {
    let near = |point: &[f32]| {
        db.vector_search("Person", "emb", point, 3, None, None)
            .unwrap()
    };
    let text = db
        .text_search("Person", "motto", "compression garage", 10, None)
        .unwrap();
    format!(
        "{:?} {:?} {text:?}",
        near(&[0.1, 2.9, 1.0]),
        near(&[2.0, 7.0, 0.5])
    )
}

/// Statements that meet every kind of part, through each property index and none.
pub(crate) const READS: &[(&str, &str)] = &[
    (
        "gql",
        "MATCH (c:Commit {author: 'person 42'}) WHERE c.id < 2000 RETURN c.id AS id ORDER BY id",
    ),
    (
        "cypher",
        "MATCH (c:Commit) WHERE c.size >= 16200.0 AND c.size < 16203.0 RETURN c.id AS id ORDER BY id",
    ),
    (
        "sql",
        "SELECT id, tag FROM GRAPH_TABLE (MATCH (c:Commit) WHERE c.id > 69980 \
         COLUMNS (c.id AS id, c.tag AS tag)) ORDER BY id",
    ),
    // Strings and integers in one column: only the integers compare.
    (
        "cypher",
        "MATCH (c:Commit) WHERE c.tag > 69980 RETURN c.id AS id ORDER BY id",
    ),
    ("gql", "MATCH (c:Commit) RETURN count(c) AS n"),
    (
        "gql",
        "MATCH (p:Person {name: 'Dinesh'})-[w:WROTE]->(c:Commit) RETURN c.id AS id, w.at AS at",
    ),
    (
        "cypher",
        "MATCH (p:Person)<-[:KNOWS]-(q:Person) RETURN p.name AS p, q.name AS q ORDER BY p",
    ),
    (
        "gql",
        "MATCH (p:Person) RETURN p.name AS n, p.city AS c, p.motto AS m, p.emb AS e ORDER BY n",
    ),
    (
        "gql",
        "USE hooli MATCH (e:Executive)-[:OWNS]->(p:Product) RETURN e.name AS e, p.name AS p",
    ),
];

pub(crate) fn answers(db: &GrafeoDB) -> Vec<String> {
    let mut answers: Vec<String> = READS
        .iter()
        .map(|(language, statement)| rows(db, language, statement))
        .collect();
    answers.push(searches(db));
    answers
}

/// The account against the walk: each component `memory_usage` reports equals the walk.
#[track_caller]
pub(crate) fn assert_account_matches_walk(db: &GrafeoDB, what: &str) {
    // First: it reads the rows of a text or vector index that waits, to count its items.
    let usage = db.memory_usage();
    let (store, indexes, mvcc, strings) = db.store().unwrap().memory_breakdown();
    assert_eq!(
        [
            usage.store.total_bytes,
            usage.indexes.total_bytes,
            usage.mvcc.total_bytes,
            usage.string_pool.total_bytes
        ],
        [
            store.total_bytes,
            indexes.total_bytes,
            mvcc.total_bytes,
            strings.total_bytes
        ],
        "{what}: store, indexes, versions, string pool; the indexes counted {:?}, walked {indexes:?}",
        usage.indexes
    );
}

/// What the property, the vector and the text indexes hold in memory, by the store's account:
/// `memory_usage` reads rows to count the items of an index that waits.
pub(crate) fn index_bytes(db: &GrafeoDB) -> [usize; 3] {
    let (_, indexes, ..) = db.store().unwrap().counted_breakdown();
    [
        indexes.property_index_bytes,
        indexes.vector_indexes.iter().map(|index| index.bytes).sum(),
        indexes.text_indexes.iter().map(|index| index.bytes).sum(),
    ]
}

/// What an index may hold before it is built: its declaration.
pub(crate) const DECLARED: usize = 4 * 1024;

/// `path` with `suffix` after its whole name.
pub(crate) fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().unwrap().to_os_string();
    name.push(suffix);
    path.with_file_name(name)
}

/// The sidecar WAL of the database at `path`.
pub(crate) fn wal_of(path: &Path) -> PathBuf {
    beside(path, ".wal")
}

/// A copy in `dir` of a database of this crate's fixtures, with its WAL when it has one.
pub(crate) fn copy_database(fixture: &Path, dir: &Path) -> PathBuf {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join(fixture);
    let to = dir.join(from.file_name().unwrap());
    std::fs::copy(&from, &to).unwrap();
    if wal_of(&from).is_dir() {
        std::fs::create_dir(wal_of(&to)).unwrap();
        for segment in std::fs::read_dir(wal_of(&from)).unwrap() {
            let segment = segment.unwrap();
            std::fs::copy(segment.path(), wal_of(&to).join(segment.file_name())).unwrap();
        }
    }
    to
}

// ---------------------------------------------------------------------------
// The first use
// ---------------------------------------------------------------------------

const BY_AUTHOR: &str =
    "MATCH (c:Commit {author: 'person 42'}) RETURN c.id AS id, c.size AS s ORDER BY id";

/// An open builds no index. The first use of each kind builds that one: a lookup, a vector
/// search, a text search.
#[test]
fn each_index_is_built_by_its_first_use() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let whole = GrafeoDB::open_in_memory(&path).unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    let opened = index_bytes(&db);
    assert!(
        opened.iter().all(|bytes| *bytes <= DECLARED),
        "after the open: {opened:?}"
    );
    assert_eq!(rows(&db, "gql", BY_AUTHOR), rows(&whole, "gql", BY_AUTHOR));
    let [property, vector, text] = index_bytes(&db);
    assert!(property > opened[0] + 64 * 1024, "{property} bytes");
    assert_eq!([vector, text], opened[1..], "the search indexes wait");
    assert_eq!(searches(&db), searches(&whole));
    let [again, vector, text] = index_bytes(&db);
    assert_eq!(again, property, "built once");
    assert!(
        vector > opened[1] && text > opened[2],
        "{vector} and {text} bytes"
    );
    assert_account_matches_walk(&db, "with every index built");
    db.close().unwrap();
}

/// Writes that came before the first lookup are in the index it builds: a changed, a new and a
/// deleted row, committed or the transaction's own. A rollback takes the transaction's out.
#[test]
fn an_index_built_late_holds_the_writes_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let whole = GrafeoDB::open_in_memory(&path).unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    for statement in [
        "MATCH (c:Commit {id: 42}) SET c.author = 'person 43'",
        "MATCH (c:Commit {id: 41}) SET c.author = 'person 42'",
        "MATCH (c:Commit {id: 142}) DELETE c",
        "INSERT (:Commit {id: 90001, author: 'person 42', size: 1.5})",
    ] {
        db.execute(statement).unwrap();
        whole.execute(statement).unwrap();
    }
    // Built by a lookup inside a transaction, beside its own writes.
    let mut own = db.session();
    let mut reference = whole.session();
    for session in [&mut own, &mut reference] {
        session.begin_transaction().unwrap();
        for statement in [
            "INSERT (:Commit {id: 90002, author: 'person 42', size: 2.5})",
            "MATCH (c:Commit {id: 242}) SET c.author = 'person 44'",
        ] {
            session.execute(statement).unwrap();
        }
    }
    let read = |session: &Session| format!("{:?}", session.execute(BY_AUTHOR).unwrap().rows());
    let committed = rows(&whole, "gql", BY_AUTHOR);
    assert_eq!(read(&own), read(&reference), "its own writes");
    assert_ne!(read(&own), committed);
    assert_eq!(rows(&db, "gql", BY_AUTHOR), committed, "beside it");
    own.rollback().unwrap();
    assert_eq!(rows(&db, "gql", BY_AUTHOR), committed, "after the rollback");
    drop(own);
    db.close().unwrap();
}

/// The first write after an open is checked against a unique constraint whose index nothing has
/// used yet.
#[test]
fn the_first_write_after_an_open_is_checked_for_uniqueness() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let people = "MATCH (p:Person) RETURN p.name AS n, p.city AS c ORDER BY n, c";
    let want = rows(&GrafeoDB::open_in_memory(&path).unwrap(), "gql", people);
    for statement in [
        "INSERT (:Person {name: 'Dinesh'})",
        "MATCH (p:Person) WHERE p.city = 'Prague' SET p.name = 'Dinesh'",
        "MATCH (c:Commit {id: 3}) SET c.name = 'Dinesh', c:Person",
    ] {
        let db = GrafeoDB::open(&path).unwrap();
        db.execute(statement).expect_err(statement);
        assert_eq!(rows(&db, "gql", people), want, "{statement}");
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    let insert = "INSERT (:Person {name: 'Russ'})";
    db.execute(insert).expect("a name nobody has");
    db.execute(insert).expect_err("a name just taken");
    db.close().unwrap();
}

/// Lookups that start together on an index nobody built answer alike beside a writer, and leave
/// one index, about as large as a single lookup leaves.
#[test]
fn first_lookups_at_once_leave_one_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let db = GrafeoDB::open(&path).unwrap();
    let want = rows(&db, "gql", BY_AUTHOR);
    let alone = index_bytes(&db)[0];
    db.close().unwrap();

    let db = GrafeoDB::open(&path).unwrap();
    let start = Barrier::new(5);
    std::thread::scope(|scope| {
        for reader in 0..4 {
            let (db, want, start) = (&db, &want, &start);
            scope.spawn(move || {
                start.wait();
                assert_eq!(&rows(db, "gql", BY_AUTHOR), want, "reader {reader}");
            });
        }
        scope.spawn(|| {
            start.wait();
            for id in 0..50 {
                db.execute(&format!(
                    "INSERT (:Commit {{id: {}, author: 'person new'}})",
                    200_000 + id
                ))
                .unwrap();
            }
        });
    });
    assert_eq!(rows(&db, "gql", BY_AUTHOR), want);
    assert_eq!(
        db.execute("MATCH (c:Commit {author: 'person new'}) RETURN c.id AS id")
            .unwrap()
            .rows()
            .len(),
        50,
        "the writes beside the build are in the index"
    );
    let together = index_bytes(&db)[0];
    assert!(
        together < alone * 3 / 2,
        "{together} bytes after four lookups at once, {alone} after one"
    );
    assert_eq!(builds(&db), [1, 0], "four first lookups");
    assert_account_matches_walk(&db, "after the lookups");
    db.close().unwrap();
}

/// An index nothing used is dropped without being built, and stays gone.
#[test]
fn an_unbuilt_index_is_dropped_without_a_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let want = answers(&GrafeoDB::open_in_memory(&path).unwrap());
    let db = GrafeoDB::open(&path).unwrap();
    db.execute("DROP INDEX commit_author").unwrap();
    assert_eq!(builds(&db), [0, 0], "the drop");
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    let left: Vec<String> = db.list_indexes().into_iter().map(|i| i.name).collect();
    assert_eq!(left.len(), 3, "{left:?}");
    assert!(!left.contains(&"commit_author".to_string()), "{left:?}");
    assert_eq!(answers(&db), want, "by scans");
    db.close().unwrap();
}

/// A text or vector index on a property no node of its label holds, never written or written only
/// by another label, builds empty at its first use after a reopen: the search answers nothing, and
/// the index then takes a write.
#[test]
fn an_index_of_a_property_no_node_holds_builds_empty() {
    for other_label_writes_it in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("hooli.grafeo");
        let db = GrafeoDB::open(&path).unwrap();
        db.execute("INSERT (:Person {name: 'Richard'}), (:Person {name: 'Dinesh'})")
            .unwrap();
        if other_label_writes_it {
            db.execute(
                "INSERT (:Company {name: 'Hooli', bio: 'the box', vec: vector([1.0, 0.0, 0.0])})",
            )
            .unwrap();
        }
        db.create_text_index("Person", "bio").unwrap();
        db.create_vector_index("Person", "vec", Some(3), None, None, None, None)
            .unwrap();
        db.close().unwrap();

        let db = GrafeoDB::open(&path).unwrap();
        let case = format!("another label writes it: {other_label_writes_it}");
        assert_eq!(
            db.text_search("Person", "bio", "box", 10, None).unwrap(),
            Vec::new(),
            "{case}"
        );
        assert_eq!(
            db.vector_search("Person", "vec", &[1.0, 0.0, 0.0], 10, None, None)
                .unwrap(),
            Vec::new(),
            "{case}"
        );
        assert_eq!(builds(&db)[1], 0, "no build failed; {case}");
        db.execute(
            "INSERT (:Person {name: 'Gilfoyle', bio: 'the box', vec: vector([1.0, 0.0, 0.0])})",
        )
        .unwrap();
        let named = |ids: Vec<NodeId>| -> Vec<Value> {
            ids.into_iter()
                .map(|id| {
                    db.get_node(id)
                        .unwrap()
                        .unwrap()
                        .get_property("name")
                        .cloned()
                        .unwrap()
                })
                .collect()
        };
        let gilfoyle = vec![Value::from("Gilfoyle")];
        let found = db.text_search("Person", "bio", "box", 10, None).unwrap();
        assert_eq!(
            named(found.into_iter().map(|(id, _)| id).collect()),
            gilfoyle,
            "{case}"
        );
        let found = db
            .vector_search("Person", "vec", &[1.0, 0.0, 0.0], 10, None, None)
            .unwrap();
        assert_eq!(
            named(found.into_iter().map(|(id, _)| id).collect()),
            gilfoyle,
            "{case}"
        );
        db.close().unwrap();
    }
}

/// The writes a WAL holds for saved vector indexes reach them although the rows they touch are on
/// file: searches of every quantization answer as the file loaded whole does, before and after
/// the next close.
#[test]
fn saved_vector_indexes_take_the_replayed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let path = copy_database(
        Path::new("tests/fixtures/saved-vector-indexes/0.6.4/vectors.grafeo"),
        dir.path(),
    );
    let near = |db: &GrafeoDB| -> Vec<String> {
        ["emb_none", "emb_scalar", "emb_binary", "emb_product"]
            .iter()
            .map(|property| {
                let found = db
                    .vector_search("Doc", property, &[0.5; 8], 10, None, None)
                    .unwrap();
                assert_eq!(found.len(), 10, "{property}");
                format!("{property}: {found:?}")
            })
            .collect()
    };
    let want = near(&GrafeoDB::open_in_memory(&path).unwrap());
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(near(&db), want, "after the replay");
    db.close().unwrap();
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(near(&db), want, "after the next close");
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Each kind of index
// ---------------------------------------------------------------------------

const MIB: usize = 1024 * 1024;

/// The repositories, and the owners: enough that each index is far larger than [`ROOM`].
const REPOSITORIES: i64 = 20_000;

/// The four kinds of index, one of each on `Repository`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// On `stars`, of every label.
    Property,
    /// On `slug`.
    Label,
    /// On `look`.
    Vector,
    /// On `readme`.
    Text,
}

const KINDS: [Kind; 4] = [Kind::Property, Kind::Label, Kind::Vector, Kind::Text];

impl Kind {
    fn property(self) -> &'static str {
        match self {
            Self::Property => "stars",
            Self::Label => "slug",
            Self::Vector => "look",
            Self::Text => "readme",
        }
    }
}

/// Eight numbers of its own for each repository, far from every other's.
fn look(id: i64) -> Vec<f32> {
    let mut state = u64::try_from(id).unwrap();
    (0..8)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut mixed = state;
            mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            mixed ^= mixed >> 31;
            f32::from(u16::try_from(mixed >> 48).unwrap()) / 65_536.0
        })
        .collect()
}

fn repository(id: i64) -> HashMap<PropertyKey, Value> {
    HashMap::from([
        ("id".into(), Value::from(id)),
        ("stars".into(), Value::from(2 * id)),
        (
            "slug".into(),
            Value::from(format!("pied-piper/repo-{id}").as_str()),
        ),
        ("look".into(), Value::from(look(id).as_slice())),
        (
            "readme".into(),
            Value::from(format!("the compiler of sprint{id} for nucleus").as_str()),
        ),
    ])
}

/// The address of owner `id`.
fn email(id: i64) -> String {
    format!("owner-{id}@hooli.com")
}

/// Repositories with an index of each kind, none with its default parameters, owners with a unique
/// address, and a graph `hooli` with an index of its own.
fn write_repositories(db: &GrafeoDB) {
    db.batch_create_nodes_with_props("Repository", (0..REPOSITORIES).map(repository).collect())
        .unwrap();
    let owners = (0..REPOSITORIES)
        .map(|id| HashMap::from([("email".into(), Value::from(email(id).as_str()))]))
        .collect();
    db.batch_create_nodes_with_props("Owner", owners).unwrap();
    db.create_property_index("stars").unwrap();
    db.create_vector_index(
        "Repository",
        "look",
        Some(8),
        Some("euclidean"),
        Some(12),
        Some(90),
        Some("scalar"),
    )
    .unwrap();
    let options = TextIndexOptions::new()
        .with_k1(1.6)
        .with_b(0.3)
        .with_tokenizer(TokenizerKind::Standard)
        .with_stop_words(["the", "nucleus"]);
    db.create_text_index_with("Repository", "readme", options)
        .unwrap();
    let session = db.session();
    for statement in [
        "CREATE INDEX repository_slug FOR (r:Repository) ON (r.slug)",
        "CREATE CONSTRAINT owner_email FOR (o:Owner) ON (o.email) UNIQUE",
        "CREATE GRAPH hooli",
        "USE GRAPH hooli",
        "INSERT (:Product {name: 'Nucleus'})",
        "CREATE INDEX product_name FOR (p:Product) ON (p.name)",
    ] {
        session
            .execute(statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
}

/// The name of the file of repositories that has a key.
const ENCRYPTED: &str = "encrypted.grafeo";

/// `config` of the database at `path`, with its key when it has one.
fn keyed(config: Config, path: &Path) -> Config {
    #[cfg(feature = "encryption")]
    if path.ends_with(ENCRYPTED) {
        use grafeo_common::encryption::KeyChain;
        use grafeo_engine::config::EncryptionConfig;

        return config.with_encryption(EncryptionConfig::new(Arc::new(KeyChain::new([0x64; 32]))));
    }
    assert!(!path.ends_with(ENCRYPTED));
    config
}

/// The bytes of a closed file of the repositories, written under `name`.
fn repositories_as(name: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    let db = GrafeoDB::with_config(keyed(Config::persistent(&path), &path)).unwrap();
    write_repositories(&db);
    db.close().unwrap();
    std::fs::read(&path).unwrap()
}

/// A closed file of the repositories in `dir`. One is built for all tests, each copies it.
fn repositories(dir: &Path) -> PathBuf {
    static FILE: LazyLock<Vec<u8>> = LazyLock::new(|| repositories_as("repositories.grafeo"));
    let path = dir.join("repositories.grafeo");
    std::fs::write(&path, &*FILE).unwrap();
    path
}

/// [`repositories`] and, with encryption, an encrypted file of them beside it.
fn plain_and_encrypted(dir: &Path) -> Vec<PathBuf> {
    static FILE: LazyLock<Vec<u8>> = LazyLock::new(|| repositories_as(ENCRYPTED));
    let plain = repositories(dir);
    if cfg!(not(feature = "encryption")) {
        return vec![plain];
    }
    let encrypted = dir.join(ENCRYPTED);
    std::fs::write(&encrypted, &*FILE).unwrap();
    vec![plain, encrypted]
}

fn open(path: &Path) -> GrafeoDB {
    let config = Config::persistent(path).with_memory_limit(64 * MIB);
    GrafeoDB::with_config(keyed(config, path)).unwrap()
}

fn open_read_only(path: &Path) -> GrafeoDB {
    GrafeoDB::with_config(keyed(Config::read_only(path), path)).unwrap()
}

/// What a lookup or a search found, and what its result warns of.
#[derive(Debug, PartialEq, Eq)]
struct Found {
    ids: Vec<i64>,
    warnings: Vec<String>,
}

impl Found {
    /// Only the repository `id`, without a word.
    fn only(id: i64) -> Self {
        Self {
            ids: vec![id],
            warnings: Vec::new(),
        }
    }

    fn nothing() -> Self {
        Self {
            ids: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

fn id_of(value: &Value) -> i64 {
    match value {
        Value::Int64(id) => *id,
        other => panic!("an id is {other:?}"),
    }
}

/// The repositories with the values [`repository`] gives `id`, by the index of `kind`.
fn find(db: &GrafeoDB, kind: Kind, id: i64) -> Result<Found> {
    let lookup = |filter: String| -> Result<Found> {
        let result = db.execute(&format!(
            "MATCH (r:Repository) WHERE {filter} RETURN r.id AS id"
        ))?;
        Ok(Found {
            ids: result.rows().iter().map(|row| id_of(&row[0])).collect(),
            warnings: result.warnings().iter().map(ToString::to_string).collect(),
        })
    };
    let found: Vec<NodeId> = match kind {
        Kind::Property => return lookup(format!("r.stars = {}", 2 * id)),
        Kind::Label => return lookup(format!("r.slug = 'pied-piper/repo-{id}'")),
        // Its own vector is at 0 but for the quantization; the nearest other is far beyond.
        Kind::Vector => db
            .vector_search("Repository", "look", &look(id), 3, None, None)?
            .into_iter()
            .filter(|(_, distance)| *distance < 0.05)
            .map(|(node, _)| node)
            .collect(),
        Kind::Text => db
            .text_search("Repository", "readme", &format!("sprint{id}"), 3, None)?
            .into_iter()
            .map(|(node, _)| node)
            .collect(),
    };
    let store = db.store().unwrap();
    let mut ids = Vec::new();
    for node in found {
        let id = store.node_property(node, "id", ReadView::latest())?;
        ids.push(id_of(&id.expect("every repository has an id")));
    }
    Ok(Found {
        ids,
        warnings: Vec::new(),
    })
}

/// Every index answers, for repositories from the first to the last.
#[track_caller]
fn assert_every_index_answers(db: &GrafeoDB, what: &str) {
    for kind in KINDS {
        for id in [0, 4_321, REPOSITORIES - 1] {
            assert_eq!(
                find(db, kind, id).unwrap(),
                Found::only(id),
                "{what}: {kind:?}"
            );
        }
    }
}

/// What the database says of its indexes and constraints, in both graphs, without using one.
fn definitions(db: &GrafeoDB) -> Vec<String> {
    let session = db.session();
    let mut listed = Vec::new();
    for graph in ["default", "hooli"] {
        if graph != "default" {
            session.execute(&format!("USE GRAPH {graph}")).unwrap();
        }
        for statement in ["SHOW INDEXES", "SHOW CONSTRAINTS"] {
            let mut rows: Vec<String> = session
                .execute(statement)
                .unwrap()
                .rows()
                .iter()
                .map(|row| format!("{graph}: {row:?}"))
                .collect();
            rows.sort();
            listed.append(&mut rows);
        }
    }
    listed.push(format!(
        "{:?}",
        db.text_index_options("Repository", "readme")
    ));
    listed
}

/// The parameters of the vector and the text index once they are built, and a text score, which
/// depends on the options.
fn parameters(db: &GrafeoDB) -> String {
    let vector: Vec<String> = db
        .store()
        .unwrap()
        .vector_index_entries()
        .iter()
        .map(|(label, property, index)| {
            let config = index.config();
            format!(
                "{label}.{property}: {} {:?} {} {} {:?}",
                config.dimensions,
                config.metric,
                config.m,
                config.ef_construction,
                index.quantization_type()
            )
        })
        .collect();
    let scores: Vec<f64> = db
        .text_search("Repository", "readme", "compiler sprint77", 1, None)
        .unwrap()
        .into_iter()
        .map(|(_, score)| score)
        .collect();
    format!(
        "{vector:?} {:?} {scores:?}",
        db.text_index_options("Repository", "readme")
    )
}

/// The definitions and parameters of a database whose every index is built and answers.
#[track_caller]
fn whole(db: &GrafeoDB, what: &str) -> (Vec<String>, String) {
    assert_every_index_answers(db, what);
    (definitions(db), parameters(db))
}

/// The first use of each kind builds that index and no other, once, also by four first users at the
/// same time and in a read-only open.
#[test]
fn the_first_use_of_each_kind_builds_it_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    for kind in KINDS {
        for read_only in [false, true] {
            let db = if read_only {
                GrafeoDB::open_read_only(&path).unwrap()
            } else {
                open(&path)
            };
            assert_eq!(builds(&db), [0, 0], "{kind:?}: the open");
            let start = Barrier::new(4);
            std::thread::scope(|scope| {
                for id in [0, 7, 4_321, REPOSITORIES - 1] {
                    let (db, start) = (&db, &start);
                    scope.spawn(move || {
                        start.wait();
                        assert_eq!(find(db, kind, id).unwrap(), Found::only(id), "{kind:?}");
                    });
                }
            });
            assert_eq!(builds(&db), [1, 0], "{kind:?}, read-only: {read_only}");
            db.close().unwrap();
        }
    }
}

/// Plans, lists of indexes, statistics, an unrelated write, a checkpoint and a close build no index.
#[test]
fn what_uses_no_index_builds_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    let db = open(&path);
    let listed = definitions(&db);
    assert_eq!(db.list_indexes().len(), 5, "{:?}", db.list_indexes());
    assert!(db.has_property_index("stars") && db.has_property_index("slug"));
    for statement in [
        "EXPLAIN MATCH (r:Repository) WHERE r.slug = 'pied-piper/repo-7' RETURN r.id AS id",
        "EXPLAIN MATCH (r:Repository) WHERE r.stars = 14 RETURN r.id AS id",
        "EXPLAIN INSERT (:Owner {email: 'owner-7@hooli.com'})",
        "MATCH (r:Repository) WHERE r.id = 7 RETURN r.slug AS slug",
        "INSERT (:Note {text: 'a change'})",
    ] {
        db.execute(statement).unwrap();
        assert_eq!(builds(&db), [0, 0], "{statement}");
    }
    db.detailed_stats().unwrap();
    db.schema().unwrap();
    db.wal_checkpoint().unwrap();
    assert_eq!(
        builds(&db),
        [0, 0],
        "statistics, the schema and a checkpoint"
    );
    assert_eq!(definitions(&db), listed);
    db.close().unwrap();
}

/// A vector of another length than a waiting index takes is refused on every way in, as with the
/// index built: the length is the definition's, so the check builds nothing. One that fits goes in,
/// and the first search finds it.
#[test]
fn a_vector_of_the_wrong_length_is_refused_before_the_build() {
    /// Gives the repository `id` a `look`.
    type Write = fn(&GrafeoDB, i64, &[f32]) -> Result<()>;
    let writes: [(&str, Write); 6] = [
        ("an INSERT", |db, id, look| {
            db.execute(&format!(
                "INSERT (:Repository {{id: {id}, look: {look:?}}})"
            ))
            .map(drop)
        }),
        ("a CREATE in Cypher", |db, id, look| {
            db.execute_cypher(&format!(
                "CREATE (:Repository {{id: {id}, look: {look:?}}})"
            ))
            .map(drop)
        }),
        ("a SET", |db, id, look| {
            db.execute(&format!(
                "MATCH (r:Repository {{id: {id}}}) SET r.look = {look:?}"
            ))
            .map(drop)
        }),
        ("a label", |db, id, look| {
            // No index takes the look of a guest.
            db.execute(&format!(
                "MATCH (g:Guest) SET g.id = {id}, g.look = {look:?}"
            ))
            .unwrap();
            db.execute("MATCH (g:Guest) SET g:Repository").map(drop)
        }),
        ("a direct write", |db, id, look| {
            let found = db
                .execute_cypher(&format!("MATCH (r:Repository {{id: {id}}}) RETURN id(r)"))
                .unwrap();
            let node = NodeId::new(u64::try_from(id_of(&found.rows()[0][0])).unwrap());
            db.set_node_property(node, "look", Value::from(look))
        }),
        ("a direct batch", |db, id, look| {
            let fits = HashMap::from([("id".into(), Value::from(-id))]);
            let repository = HashMap::from([
                ("id".into(), Value::from(id)),
                ("look".into(), Value::from(look)),
            ]);
            db.batch_create_nodes_with_props("Repository", vec![fits, repository])
                .map(drop)
        }),
    ];
    let dir = tempfile::tempdir().unwrap();
    let db = open(&repositories(dir.path()));
    db.execute("INSERT (:Guest {name: 'Russ'})").unwrap();
    let writes: Vec<_> = (REPOSITORIES..).zip(writes).collect();
    for (id, (what, _)) in &writes {
        if matches!(*what, "a SET" | "a direct write") {
            db.execute(&format!("INSERT (:Repository {{id: {id}}})"))
                .unwrap();
        }
    }
    let there = || {
        let looks = "MATCH (r:Repository) WHERE r.look IS NOT NULL RETURN count(r) AS n";
        let looks = id_of(&db.execute(looks).unwrap().rows()[0][0]);
        (count(&db, "(n:Repository)"), looks)
    };
    assert_eq!(there(), (REPOSITORIES + 2, REPOSITORIES));

    for (id, (what, write)) in &writes {
        let error = write(&db, *id, &look(*id)[..3])
            .expect_err(what)
            .to_string();
        assert!(error.contains("GRAFEO-V001"), "{what}: {error}");
        assert!(
            error.contains("has a vector index of 8 dimensions, got a vector of 3"),
            "{what}: {error}"
        );
        assert_eq!(there(), (REPOSITORIES + 2, REPOSITORIES), "{what}");
        assert_eq!(builds(&db), [0, 0], "{what}: the check");
    }
    for (id, (what, write)) in &writes {
        write(&db, *id, &look(*id)).unwrap_or_else(|error| panic!("{what}: {error}"));
        assert_eq!(builds(&db), [0, 0], "{what}: a vector that fits");
    }
    for (id, (what, _)) in &writes {
        let found = find(&db, Kind::Vector, *id).unwrap();
        assert_eq!(found, Found::only(*id), "{what}");
    }
    assert_eq!(builds(&db), [1, 0], "the first search");
    db.close().unwrap();
}

/// An index of each kind that only the WAL holds is declared by the open too, with its parameters.
#[test]
fn indexes_from_the_wal_are_declared() {
    let (_dir, db) = reopened_after_crash(
        &grafeo_common::test_path!("indexes_from_the_wal_are_declared"),
        open,
        write_repositories,
    );
    let dir = tempfile::tempdir().unwrap();
    let file = open(&repositories(dir.path()));
    let want = whole(&file, "from the file");
    file.close().unwrap();
    assert_eq!(builds(&db), [0, 0], "the replay");
    assert_eq!(definitions(&db), want.0, "before the first use");
    assert_eq!(whole(&db, "from the WAL"), want);
    db.close().unwrap();
}

/// Runs `call`, and counts the pieces of saved vector indexes it read from the file: none when it
/// built its index from the rows.
pub(crate) fn restoring<T>(call: impl FnOnce() -> T) -> (T, usize) {
    let pieces = Rc::new(Cell::new(0));
    let counted = Rc::clone(&pieces);
    while_restores_decode(move |_| counted.set(counted.get() + 1));
    let result = call();
    disarm_while_restores_decode();
    (result, pieces.get())
}

/// The database [`logged_writes_child`] writes to.
const PATH_VAR: &str = "GRAFEO_LAZY_INDEXES_PATH";

/// Changes the saved vectors of the database at [`PATH_VAR`] in every way a statement can, and
/// exits with the writes in its WAL alone.
#[test]
fn logged_writes_child() {
    let Some(path) = std::env::var_os(PATH_VAR) else {
        return;
    };
    let [inserted, set, labelled] = [0, 1, 2].map(|more| look(REPOSITORIES + more));
    let guest = REPOSITORIES + 2;
    let db = open(Path::new(&path));
    for statement in [
        format!("INSERT (:Repository {{id: {REPOSITORIES}, look: {inserted:?}}})"),
        format!("MATCH (r:Repository {{id: 10}}) SET r.look = {set:?}"),
        "MATCH (r:Repository {id: 11}) REMOVE r.look".to_string(),
        "MATCH (r:Repository {id: 12}) DELETE r".to_string(),
        "MATCH (r:Repository {id: 13}) REMOVE r:Repository".to_string(),
        format!("INSERT (:Guest {{id: {guest}, look: {labelled:?}}})"),
        "MATCH (g:Guest) SET g:Repository".to_string(),
    ] {
        db.execute(&statement)
            .unwrap_or_else(|error| panic!("{statement}: {error}"));
    }
    assert_eq!(builds(&db), [0, 0], "the writes");
    // No close, so no checkpoint.
    std::process::exit(0);
}

/// The first search of a saved vector index holds the writes only the WAL has, in a plain and an
/// encrypted file, in a read-only open, and after a checkpoint that came before the search. The next
/// open finds the same.
#[test]
fn the_first_search_holds_the_writes_of_the_log() {
    // Whose vector it is by [`look`], and the repository that has it.
    let found = [
        (0, Some(0)),
        (10, None),
        (11, None),
        (12, None),
        (13, None),
        (4_321, Some(4_321)),
        (REPOSITORIES - 1, Some(REPOSITORIES - 1)),
        (REPOSITORIES, Some(REPOSITORIES)),
        (REPOSITORIES + 1, Some(10)),
        (REPOSITORIES + 2, Some(REPOSITORIES + 2)),
    ];
    let assert_found = |db: &GrafeoDB, what: &str| {
        let ((), pieces) = restoring(|| {
            for (vector, id) in found {
                let want = id.map_or_else(Found::nothing, Found::only);
                assert_eq!(
                    find(db, Kind::Vector, vector).unwrap(),
                    want,
                    "{what}: the vector of {vector}"
                );
            }
        });
        assert_eq!(builds(db), [1, 0], "{what}: the first search");
        assert!(pieces > 0, "{what}: restored from the saved index");
    };
    let dir = tempfile::tempdir().unwrap();
    for file in plain_and_encrypted(dir.path()) {
        let status = child_process::run(
            grafeo_common::child_test!("logged_writes_child").env(PATH_VAR, &file),
        )
        .unwrap();
        assert!(status.success(), "{}", file.display());
        for (read_only, checkpoint) in [(true, false), (false, false), (false, true)] {
            let name = file.file_name().unwrap().display();
            let what = format!("{name}, read-only: {read_only}, a checkpoint first: {checkpoint}");
            let dir = tempfile::tempdir().unwrap();
            let path = copy_database(&file, dir.path());
            let reopen = || {
                if read_only {
                    open_read_only(&path)
                } else {
                    open(&path)
                }
            };
            let db = reopen();
            if checkpoint {
                db.wal_checkpoint().unwrap();
            }
            assert_eq!(builds(&db), [0, 0], "{what}: before the search");
            assert_found(&db, &what);
            db.close().unwrap();
            let db = reopen();
            assert_found(&db, &format!("{what}, the next open"));
            db.close().unwrap();
        }
    }
}

/// A vector index from the WAL whose vectors the open moves to disk is built from them there by its
/// first search, and they stay on disk.
#[cfg(feature = "mmap")]
#[test]
fn the_first_search_builds_from_vectors_on_disk() {
    use grafeo_common::memory::buffer::StorageTier;
    use grafeo_common::storage::{SectionType, TierOverride};

    let on_disk = |path: &Path| {
        let config = Config::persistent(path)
            .with_section_tier(SectionType::VectorStore, TierOverride::ForceDisk);
        GrafeoDB::with_config(config).unwrap()
    };
    let (_dir, db) = reopened_after_crash(
        &grafeo_common::test_path!("the_first_search_builds_from_vectors_on_disk"),
        on_disk,
        write_repositories,
    );
    let tier = || db.storage_tiers().get(&SectionType::VectorStore).copied();
    assert_eq!(tier(), Some(StorageTier::OnDisk), "after the open");
    assert_eq!(builds(&db), [0, 0], "the open and the spill");
    for id in [0, 4_321, REPOSITORIES - 1] {
        assert_eq!(find(&db, Kind::Vector, id).unwrap(), Found::only(id));
    }
    assert_eq!(builds(&db), [1, 0], "the first search");
    assert_eq!(tier(), Some(StorageTier::OnDisk), "after the searches");
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// A build that fails
// ---------------------------------------------------------------------------

/// What a build meets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fault {
    /// One read of the file fails, the first.
    OneRead,
    /// Every read of the file fails.
    EveryRead,
    /// The memory limit has [`ROOM`] left.
    Limit,
}

/// The room a statement has at the limit: enough for its own rows, not for an index.
const ROOM: usize = 64 * 1024;

/// Takes what the memory limit has left, but for [`ROOM`], until the grant is dropped.
fn leave_room(db: &GrafeoDB) -> MemoryGrant {
    let manager = db.buffer_manager();
    let taken = manager.available().checked_sub(ROOM).unwrap();
    manager.reserve_forced(taken, MemoryRegion::ExecutionBuffers)
}

/// Fails the next `left` reads of the file on this thread, and counts them in `failed`.
fn fail_reads(left: u64, failed: Rc<Cell<u64>>) {
    if left > 0 {
        instead_of_next_fetch(0, move || {
            failed.set(failed.get() + 1);
            fail_reads(left - 1, failed);
        });
    }
}

/// Runs `call` while its next `left` reads of the file fail, and counts those that did.
fn failing_reads<T>(left: u64, call: impl FnOnce() -> T) -> (T, u64) {
    let failed = Rc::new(Cell::new(0));
    fail_reads(left, Rc::clone(&failed));
    let result = call();
    // Takes the hook that waits, if any.
    instead_of_next_fetch(0, || ());
    assert!(run_instead_of_fetch().is_err());
    (result, failed.get())
}

/// Reads every row of both graphs into memory: a fault meets nothing but an index then.
fn load_rows(db: &GrafeoDB) {
    let read = || {
        let session = db.session();
        for statement in [
            "MATCH (n) RETURN labels(n), n.id, n.stars, n.slug, n.look, n.readme, n.email, n.text",
            "USE GRAPH hooli",
            "MATCH (n) RETURN labels(n), n.name",
        ] {
            session.execute(statement).unwrap();
        }
    };
    read();
    let ((), failed) = failing_reads(u64::MAX, read);
    assert_eq!(failed, 0, "the rows are in memory");
}

/// Runs `statement` while builds meet `fault`, with every part on file before it: a build reads
/// the file, and has nothing to let go of for more room.
fn under<T>(db: &GrafeoDB, fault: Fault, statement: impl FnOnce() -> T) -> T {
    db.store().unwrap().drop_clean_parts();
    if fault == Fault::Limit {
        let _taken = leave_room(db);
        return statement();
    }
    let left = if fault == Fault::OneRead { 1 } else { u64::MAX };
    let (result, failed) = failing_reads(left, statement);
    assert!(failed > 0, "{fault:?}: no read of the file met it");
    result
}

/// What a first use gives whose build fails, by kind: a lookup goes on without the index unless it
/// needs what cannot be read; a search fails with the read, and is never refused memory.
const FAULTS: [(Kind, Fault, bool); 12] = [
    (Kind::Property, Fault::OneRead, true),
    (Kind::Property, Fault::EveryRead, false),
    (Kind::Property, Fault::Limit, true),
    (Kind::Label, Fault::OneRead, true),
    (Kind::Label, Fault::EveryRead, false),
    (Kind::Label, Fault::Limit, true),
    (Kind::Vector, Fault::OneRead, false),
    (Kind::Vector, Fault::EveryRead, false),
    (Kind::Vector, Fault::Limit, true),
    (Kind::Text, Fault::OneRead, false),
    (Kind::Text, Fault::EveryRead, false),
    (Kind::Text, Fault::Limit, true),
];

/// The first use of the index of `kind` while its build meets `fault`.
#[track_caller]
fn assert_first_use_under(db: &GrafeoDB, (kind, fault, answers): (Kind, Fault, bool)) {
    let what = format!("{kind:?}, {fault:?}");
    let found = under(db, fault, || find(db, kind, 4_321));
    if !answers {
        found.expect_err(&what);
        assert_eq!(builds(db), [1, 1], "{what}");
        return;
    }
    let found = found.unwrap_or_else(|error| panic!("{what}: {error}"));
    assert_eq!(found.ids, [4_321], "{what}");
    if matches!(kind, Kind::Vector | Kind::Text) {
        assert_eq!(builds(db), [1, 0], "{what}: built past the limit");
        return;
    }
    assert_eq!(builds(db), [1, 1], "{what}");
    assert_eq!(found.warnings.len(), 1, "{what}: {:?}", found.warnings);
    let warning = &found.warnings[0];
    assert!(warning.starts_with("01Y03: "), "{what}: {warning}");
    let label = if kind == Kind::Label {
        ":Repository"
    } else {
        ""
    };
    let named = format!("{label}({})", kind.property());
    assert!(warning.contains(&named), "{what}: {warning}");
    if fault == Fault::Limit {
        assert!(warning.contains("memory"), "{what}: {warning}");
    }
}

/// A build that fails at its first use takes nothing of the index from the file: after a checkpoint
/// that writes the catalog, a close and a reopen, every definition is as in a database where no build
/// failed, and every index builds and answers.
#[test]
fn a_failed_build_keeps_the_definition() {
    // Writes the catalog too, with an index more.
    let change = |db: &GrafeoDB| {
        db.execute("INSERT (:Note {text: 'a change'})").unwrap();
        db.execute("CREATE INDEX note_text FOR (n:Note) ON (n.text)")
            .unwrap();
    };
    let dir = tempfile::tempdir().unwrap();
    let db = open(&repositories(dir.path()));
    change(&db);
    let want = whole(&db, "no build failed");
    db.close().unwrap();

    for case in FAULTS {
        let dir = tempfile::tempdir().unwrap();
        let path = repositories(dir.path());
        let db = open(&path);
        assert_first_use_under(&db, case);
        change(&db);
        db.wal_checkpoint().unwrap();
        assert_eq!(definitions(&db), want.0, "{case:?}: after the checkpoint");
        db.close().unwrap();
        for read_only in [true, false] {
            let what = format!("{case:?}, reopened, read-only: {read_only}");
            let db = if read_only {
                GrafeoDB::open_read_only(&path).unwrap()
            } else {
                open(&path)
            };
            assert_eq!(builds(&db), [0, 0], "{what}");
            assert_eq!(definitions(&db), want.0, "{what}");
            assert_eq!(whole(&db, &what), want, "{what}");
            db.close().unwrap();
        }
    }
}

/// The next use after a failed build builds the index, and one after it finds it built.
#[test]
fn the_use_after_a_failed_build_builds_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    for case @ (kind, _, _) in FAULTS {
        let db = open(&path);
        assert_first_use_under(&db, case);
        let [began, failed] = builds(&db);
        // Where `index_bytes` has the kind.
        let slot = match kind {
            Kind::Property | Kind::Label => 0,
            Kind::Vector => 1,
            Kind::Text => 2,
        };
        if failed > 0 {
            let left = index_bytes(&db)[slot];
            assert!(left <= DECLARED, "{case:?}: {left} bytes of no index");
        }
        for id in [4_321, 0] {
            assert_eq!(find(&db, kind, id).unwrap(), Found::only(id), "{case:?}");
            assert_eq!(builds(&db), [began + failed, failed], "{case:?}");
        }
        let built = index_bytes(&db)[slot];
        assert!(
            built > 2 * ROOM,
            "{case:?}: {built} bytes, too small an index for the limit to refuse"
        );
        assert_account_matches_walk(&db, &format!("{case:?}"));
        db.close().unwrap();
    }
}

/// A checkpoint before the first search reads nothing of the saved vector index, so one whose reads
/// fail stops no checkpoint. The graph stays with the new image, the changed rows listed: the first
/// search restores it, in this database and in the next open.
#[test]
fn a_checkpoint_before_the_first_search_reads_nothing_of_the_index() {
    for reopened in [false, true] {
        let what = format!("reopened: {reopened}");
        let dir = tempfile::tempdir().unwrap();
        let path = repositories(dir.path());
        let mut db = open(&path);
        load_rows(&db);
        let change = format!(
            "MATCH (r:Repository {{id: 10}}) SET r.look = {:?}",
            look(REPOSITORIES)
        );
        db.execute(&change).unwrap();
        let (saved, failed) = failing_reads(u64::MAX, || db.wal_checkpoint());
        saved.unwrap_or_else(|error| panic!("{what}: {error}"));
        assert_eq!(failed, 0, "{what}: reads of the checkpoint");
        assert_eq!(builds(&db), [0, 0], "{what}: the checkpoint");
        if reopened {
            db.close().unwrap();
            db = open(&path);
        }
        let (found, pieces) = restoring(|| find(&db, Kind::Vector, REPOSITORIES));
        assert_eq!(found.unwrap(), Found::only(10), "{what}: its new vector");
        assert!(pieces > 0, "{what}: restored from the saved index");
        let old = find(&db, Kind::Vector, 10).unwrap();
        assert_eq!(old, Found::nothing(), "{what}: its old vector");
        assert_eq!(builds(&db), [1, 0], "{what}: the first search");
        db.close().unwrap();
    }
}

/// A saved vector index whose reads fail for good fails every search, and a rebuild is the way out:
/// it reads the rows alone and keeps the parameters. The search after it answers, and the close
/// saves the new index.
#[test]
fn a_rebuild_replaces_a_saved_index_that_cannot_be_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    let db = GrafeoDB::open_read_only(&path).unwrap();
    let want = whole(&db, "before");
    db.close().unwrap();

    let db = open(&path);
    load_rows(&db);
    let ((), failed) = failing_reads(u64::MAX, || {
        for failures in 1..=2 {
            find(&db, Kind::Vector, 4_321).expect_err("the index does not read");
            assert_eq!(builds(&db), [failures, failures]);
        }
        db.rebuild_vector_index("Repository", "look").unwrap();
        let found = find(&db, Kind::Vector, 4_321).unwrap();
        assert_eq!(found, Found::only(4_321), "after the rebuild");
    });
    assert_eq!(failed, 2, "one read for each search, none for the rebuild");
    assert_eq!(whole(&db, "rebuilt"), want);
    db.close().unwrap();

    let db = open(&path);
    let (found, pieces) = restoring(|| find(&db, Kind::Vector, 4_321));
    assert_eq!(found.unwrap(), Found::only(4_321), "reopened");
    assert!(pieces > 0, "the close saved the new index");
    assert_eq!(whole(&db, "reopened"), want);
    db.close().unwrap();
}

/// A search of a text and a vector index, one built and one whose build fails, gives the error and
/// never what the built one finds alone: directly, and in a query that takes either or both. The
/// next search builds the missing one and answers with both.
#[cfg(feature = "hybrid-search")]
#[test]
fn a_hybrid_search_with_half_its_indexes_fails() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    let hybrid = |db: &GrafeoDB| {
        let query = look(4_321);
        db.hybrid_search(
            "Repository",
            "readme",
            "look",
            "sprint4321",
            Some(&query),
            3,
            None,
            None,
        )
    };
    let query = |db: &GrafeoDB, both: &str| {
        db.execute(&format!(
            "MATCH (r:Repository) WHERE euclidean_distance(r.look, {:?}) < 0.05 \
             {both} text_match(r.readme, 'sprint4321') RETURN r.id AS id",
            look(4_321)
        ))
        .map(|result| {
            result
                .rows()
                .iter()
                .map(|row| id_of(&row[0]))
                .collect::<Vec<_>>()
        })
    };
    for built in [Kind::Vector, Kind::Text] {
        let db = open(&path);
        // Only what this search reads is in memory.
        db.store().unwrap().drop_clean_parts();
        assert_eq!(find(&db, built, 4_321).unwrap(), Found::only(4_321));
        assert_eq!(builds(&db), [1, 0], "{built:?}");
        let (alone, _) = failing_reads(u64::MAX, || find(&db, built, 4_321));
        assert_eq!(
            alone.unwrap(),
            Found::only(4_321),
            "{built:?} needs no read"
        );

        let (found, _) = failing_reads(u64::MAX, || hybrid(&db));
        found.expect_err("a direct search with half its indexes");
        assert_eq!(builds(&db), [2, 1], "{built:?}: the other's build");
        for both in ["OR", "AND"] {
            let (found, _) = failing_reads(u64::MAX, || query(&db, both));
            found.expect_err(both);
            let [began, failed] = builds(&db);
            assert_eq!(began - failed, 1, "{built:?}, {both}");
        }

        let [_, failed] = builds(&db);
        let found = hybrid(&db).unwrap();
        let first = db.get_node(found[0].0).unwrap().unwrap();
        let first = id_of(first.get_property("id").unwrap());
        assert_eq!(first, 4_321, "{built:?}: both halves rank it first");
        for both in ["OR", "AND"] {
            assert_eq!(query(&db, both).unwrap(), [4_321], "{built:?}, {both}");
        }
        assert_eq!(builds(&db), [2 + failed, failed], "{built:?}: both built");
        db.close().unwrap();
    }
}

/// A warning another thread logged first is seen on this one all the same.
#[cfg(feature = "tracing")]
#[test]
fn logged_warnings_sees_what_another_thread_logged_first() {
    fn warn() {
        tracing::warn!("Anton");
    }
    let ((), logged) = logged_warnings(|| {
        std::thread::spawn(warn).join().unwrap();
        warn();
    });
    assert_eq!(logged, ["Anton"]);
}

/// The warnings `call` logs on this thread.
#[cfg(feature = "tracing")]
pub(crate) fn logged_warnings<T>(call: impl FnOnce() -> T) -> (T, Vec<String>) {
    use std::sync::{Mutex, OnceLock};

    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    struct Message(String);
    impl Visit for Message {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }

    struct Warnings(Arc<Mutex<Vec<String>>>);
    impl Subscriber for Warnings {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event() && *metadata.level() == Level::WARN
        }
        fn event(&self, event: &Event<'_>) {
            let mut message = Message(String::new());
            event.record(&mut message);
            self.0.lock().unwrap().push(message.0);
        }
        fn new_span(&self, _span: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }
        fn record(&self, _span: &Id, _values: &Record<'_>) {}
        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}
        fn enter(&self, _span: &Id) {}
        fn exit(&self, _span: &Id) {}
    }

    // With one subscriber registered, `tracing` asks the thread that first logs an event whether
    // anyone listens, and keeps the answer: another test's thread says no. With two it asks both.
    static SECOND: OnceLock<tracing::Dispatch> = OnceLock::new();
    SECOND.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));

    let warnings = Arc::new(Mutex::new(Vec::new()));
    let result = tracing::subscriber::with_default(Warnings(Arc::clone(&warnings)), call);
    let logged = std::mem::take(&mut *warnings.lock().unwrap());
    (result, logged)
}

/// A piece of the saved vector index that changed on disk fails no search: the first one builds the
/// index from the rows and answers, with one warning that names the file, the section and the index.
/// The close, with another change or none, saves the built index, and the open after it finds it
/// whole; a read-only one leaves the damaged file as it was.
#[cfg(feature = "tracing")]
#[test]
fn a_damaged_piece_of_a_saved_index_is_rebuilt_from_the_rows() {
    use grafeo_common::storage::SectionType;

    let dir = tempfile::tempdir().unwrap();
    for path in plain_and_encrypted(dir.path()) {
        let name = path.file_name().unwrap().to_str().unwrap();
        let mut want = None;
        for (open_as, damaged) in [
            ("read-only", true),
            ("unchanged", true),
            ("read-only", false),
            ("changed", true),
            ("read-only", false),
        ] {
            // The file is whole before the first open and the one that changes it.
            if open_as == "changed" || want.is_none() {
                let db = open_read_only(&path);
                let pieces = db.active_section_chunks(SectionType::VectorStore);
                let found = whole(&db, "before the damage");
                assert_eq!(*want.get_or_insert_with(|| found.clone()), found);
                db.close().unwrap();
                assert!(pieces.len() > 1, "the metadata, last, and what it lists");
                let (_, piece) = &pieces[0];
                damage(&path, *piece);
            }
            let what = format!("{name}, {open_as}, damaged: {damaged}");
            let (db, logged) = logged_warnings(|| {
                if open_as == "read-only" {
                    open_read_only(&path)
                } else {
                    open(&path)
                }
            });
            assert_eq!(logged, [""; 0], "{what}: the open reads no piece");
            let (found, logged) = logged_warnings(|| find(&db, Kind::Vector, 4_321));
            assert_eq!(found.unwrap(), Found::only(4_321), "{what}");
            assert_eq!(logged.len(), usize::from(damaged), "{what}: {logged:?}");
            assert_eq!(builds(&db), [1, 0], "{what}: one attempt");
            for warning in logged {
                for part in [name, "VectorStore", ":Repository(look)"] {
                    assert!(warning.contains(part), "{what}: {part} in {warning}");
                }
            }
            let (again, logged) = logged_warnings(|| whole(&db, &what));
            assert_eq!(Some(again), want, "{what}");
            assert_eq!(logged, [""; 0], "{what}: the index is built");
            if open_as == "changed" {
                db.execute("INSERT (:Note {text: 'a change'})").unwrap();
            }
            db.close().unwrap();
        }
    }
}

/// Each chunk of a saved vector index, damaged: its list and the section's metadata are told of at the
/// open, which reads them, a piece and its quantizer at the first search. Each is told once, and that
/// search builds the index from the rows. A read-only open leaves the damage, the close of another
/// saves the built index in its place, and the open after that loads it.
#[cfg(feature = "tracing")]
#[test]
fn a_damaged_chunk_of_a_saved_index_is_told_where_it_is_read() {
    use grafeo_common::storage::{ChunkKind, SectionType};

    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    let whole_file = std::fs::read(&path).unwrap();
    let db = open_read_only(&path);
    let chunks = db.active_section_chunks(SectionType::VectorStore);
    let want = whole(&db, "before the damage");
    db.close().unwrap();
    let (first, piece) = &chunks[0];
    assert_eq!(first.kind, ChunkKind::Column, "a piece comes first");
    let stream = |of_the_pieces: bool| {
        let found = chunks.iter().find(|(chunk, _)| {
            chunk.kind == ChunkKind::Stream && (chunk.column_id == first.column_id) == of_the_pieces
        });
        found
            .expect("a scalar quantized index has a list and a quantizer")
            .1
    };
    let metadata = chunks.last().unwrap().1;
    let index = ":Repository(look)";
    // The restore that meets the damaged piece has read the quantizer before it.
    for (what, place, at_the_open, begun, named) in [
        ("a piece", *piece, false, 1, index),
        ("the list", stream(true), true, 0, index),
        ("the quantizer", stream(false), false, 0, index),
        ("the metadata", metadata, true, 0, "VectorStore"),
    ] {
        std::fs::write(&path, &whole_file).unwrap();
        damage(&path, place);
        let damaged = std::fs::read(&path).unwrap();
        for read_only in [true, false] {
            let what = format!("{what}, read-only: {read_only}");
            let open_as = if read_only { open_read_only } else { open };
            let (db, opened) = logged_warnings(|| open_as(&path));
            assert_eq!(opened.len(), usize::from(at_the_open), "{what}: {opened:?}");
            let ((found, pieces), searched) =
                logged_warnings(|| restoring(|| find(&db, Kind::Vector, 4_321)));
            assert_eq!(found.unwrap(), Found::only(4_321), "{what}");
            assert_eq!(pieces, begun, "{what}: built from the rows");
            assert_eq!(
                searched.len(),
                usize::from(!at_the_open),
                "{what}: {searched:?}"
            );
            assert_eq!(builds(&db), [1, 0], "{what}");
            for warning in opened.iter().chain(&searched) {
                for part in ["repositories.grafeo", "VectorStore", named] {
                    assert!(warning.contains(part), "{what}: {part} in {warning}");
                }
            }
            db.close().unwrap();
            let unchanged = std::fs::read(&path).unwrap() == damaged;
            assert_eq!(unchanged, read_only, "{what}: the file after the close");
        }

        let ((db, pieces), logged) = logged_warnings(|| {
            let db = open_read_only(&path);
            let (found, pieces) = restoring(|| find(&db, Kind::Vector, 4_321));
            assert_eq!(found.unwrap(), Found::only(4_321), "{what}, saved again");
            (db, pieces)
        });
        assert_eq!(logged, [""; 0], "{what}: the close saved a whole index");
        assert!(pieces > 0, "{what}: the close saved no index");
        assert_eq!(whole(&db, what), want, "{what}");
        db.close().unwrap();
    }
}

/// The node of repository `id`.
fn node_of(db: &GrafeoDB, id: i64) -> NodeId {
    let nodes = db
        .store()
        .unwrap()
        .nodes_by_label("Repository", ReadView::latest())
        .unwrap();
    nodes[usize::try_from(id).unwrap()]
}

/// The repositories in `dir`, with the rows of `property` that repository 4,321 is in and a piece of
/// the saved vector index damaged; and the node of that repository.
fn damaged_rows_and_piece(dir: &Path, property: &str) -> (PathBuf, NodeId) {
    use grafeo_common::storage::SectionType;

    let path = repositories(dir);
    let db = open_read_only(&path);
    let node = node_of(&db, 4_321);
    let (_, rows) = column_chunk(&db, node, property);
    let (_, piece) = db.active_section_chunks(SectionType::VectorStore)[0];
    db.close().unwrap();
    damage(&path, rows);
    damage(&path, piece);
    (path, node)
}

/// Damaged rows keep the close from saving an index a search built in place of a damaged one, met
/// before the search or after it: the file stays byte for byte as it was. Without the damaged rows
/// the close saves it (`a_damaged_chunk_of_a_saved_index_is_told_where_it_is_read`).
#[test]
fn damaged_rows_keep_a_rebuilt_index_out_of_the_file() {
    for rows_first in [true, false] {
        let what = format!("the damaged rows first: {rows_first}");
        let dir = tempfile::tempdir().unwrap();
        let (path, node) = damaged_rows_and_piece(dir.path(), "stars");
        let before = std::fs::read(&path).unwrap();
        let db = open(&path);
        let meet_rows = || {
            let error = db
                .store()
                .unwrap()
                .node_property(node, "stars", ReadView::latest())
                .expect_err("the rows are damaged");
            assert_eq!(error.error_code(), ErrorCode::StorageCorrupted, "{what}");
        };
        if rows_first {
            meet_rows();
        }
        let (found, pieces) = restoring(|| find(&db, Kind::Vector, 4_321));
        assert_eq!(found.unwrap(), Found::only(4_321), "{what}");
        assert_eq!(pieces, 1, "{what}: the quantizer, then the damaged piece");
        assert_eq!(builds(&db), [1, 0], "{what}");
        if !rows_first {
            meet_rows();
        }
        db.close().unwrap();
        let unchanged = std::fs::read(&path).unwrap() == before;
        assert!(unchanged, "{what}: the close wrote the file");
    }
}

/// A build that meets damaged rows fails the search or the lookup with `GRAFEO-S002`, each time, and
/// the close leaves the file as it was.
#[test]
fn a_build_that_meets_damaged_rows_fails_its_use() {
    for kind in KINDS {
        let dir = tempfile::tempdir().unwrap();
        let (path, _) = damaged_rows_and_piece(dir.path(), kind.property());
        let before = std::fs::read(&path).unwrap();
        let db = open(&path);
        for time in 1..=2 {
            let error = find(&db, kind, 4_321).expect_err("the rows are damaged");
            let code = error.error_code();
            assert_eq!(code, ErrorCode::StorageCorrupted, "{kind:?}: {error}");
            assert_eq!(builds(&db), [time, time], "{kind:?}: {error}");
        }
        db.close().unwrap();
        let unchanged = std::fs::read(&path).unwrap() == before;
        assert!(unchanged, "{kind:?}: the close wrote the file");
    }
}

/// A backup and a `save()` are whole although the saved vector index does not read, for an I/O error
/// or for damage: the copy has the index's definition and builds it from its rows, and one warning
/// says so. After an I/O error the database itself still has the graph.
#[cfg(feature = "tracing")]
#[test]
fn a_copy_is_written_without_a_saved_index_that_does_not_read() {
    use grafeo_common::storage::SectionType;
    use grafeo_common::types::EpochId;

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Unreadable {
        Nothing,
        Reads,
        APiece,
    }
    type Write = fn(&GrafeoDB, &Path) -> Result<EpochId>;
    type Reopen = fn(&Path, EpochId) -> GrafeoDB;
    let copies: [(&str, Write, Reopen); 2] = [
        (
            "a backup",
            |db, dir| Ok(db.backup_full(&dir.join("backups"))?.end_epoch),
            |dir, epoch| {
                let path = dir.join("restored.grafeo");
                GrafeoDB::restore_to_epoch(&dir.join("backups"), epoch, &path).unwrap();
                open(&path)
            },
        ),
        (
            "save()",
            |db, dir| {
                db.save(dir.join("saved.grafeo"))
                    .map(|()| db.current_epoch())
            },
            |dir, _| open(&dir.join("saved.grafeo")),
        ),
    ];
    for (way, write, reopen) in copies {
        let mut want = Vec::new();
        for unreadable in [Unreadable::Nothing, Unreadable::Reads, Unreadable::APiece] {
            let what = format!("{way}, unreadable: {unreadable:?}");
            let dir = tempfile::tempdir().unwrap();
            let path = repositories(dir.path());
            if unreadable == Unreadable::APiece {
                let db = GrafeoDB::open_read_only(&path).unwrap();
                let pieces = db.active_section_chunks(SectionType::VectorStore);
                db.close().unwrap();
                damage(&path, pieces[0].1);
            }
            let db = open(&path);
            load_rows(&db);
            let left = if unreadable == Unreadable::Reads {
                u64::MAX
            } else {
                0
            };
            let ((written, failed), logged) =
                logged_warnings(|| failing_reads(left, || write(&db, dir.path())));
            let epoch = written.unwrap_or_else(|error| panic!("{what}: {error}"));
            let left_out = unreadable != Unreadable::Nothing;
            assert_eq!(failed > 0, left > 0, "{what}: {failed} reads failed");
            assert_eq!(logged.len(), usize::from(left_out), "{what}: {logged:?}");
            for warning in logged {
                for part in [":Repository(look)", "cannot be copied"] {
                    assert!(warning.contains(part), "{what}: {part} in {warning}");
                }
            }
            assert_eq!(builds(&db), [0, 0], "{what}: the copy");

            let (copy, logged) = logged_warnings(|| reopen(dir.path(), epoch));
            assert_eq!(logged, [""; 0], "{what}: the open of the copy");
            if want.is_empty() {
                want = definitions(&copy);
            }
            assert_eq!(definitions(&copy), want, "{what}");
            let (found, pieces) = restoring(|| find(&copy, Kind::Vector, 4_321));
            assert_eq!(found.unwrap(), Found::only(4_321), "{what}");
            assert_eq!(pieces == 0, left_out, "{what}: {pieces} pieces read");
            assert_eq!(builds(&copy), [1, 0], "{what}");
            copy.close().unwrap();

            if unreadable == Unreadable::Reads {
                let (found, pieces) = restoring(|| find(&db, Kind::Vector, 4_321));
                assert_eq!(found.unwrap(), Found::only(4_321), "{what}: the original");
                assert!(pieces > 0, "{what}: the original keeps its graph");
                assert_eq!(builds(&db), [1, 0], "{what}: the original");
            }
            db.close().unwrap();
        }
    }
}

/// At the limit every way to look a row up gives its rows, as with the index, and one warning, in
/// every language; the direct API gives the same nodes. No statement sorts: the parts a scan loads
/// may leave a sort no room at the limit.
#[test]
fn lookups_at_the_limit_answer_without_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    for (language, statement) in [
        (
            "gql",
            "MATCH (r:Repository {slug: 'pied-piper/repo-4321'}) RETURN r.id AS id",
        ),
        (
            "gql",
            "MATCH (r:Repository) WHERE r.slug IN ['pied-piper/repo-7', 'pied-piper/none', \
             'pied-piper/repo-4321'] RETURN count(r) AS n, sum(r.id) AS s",
        ),
        (
            "cypher",
            "MATCH (r:Repository) WHERE r.stars = 8642 RETURN r.slug AS slug",
        ),
        (
            "cypher",
            "MATCH (r:Repository {slug: 'pied-piper/repo-4321b'}) RETURN r.id AS id",
        ),
        (
            "sql",
            "SELECT id FROM GRAPH_TABLE (MATCH (r:Repository) WHERE r.slug = 'pied-piper/repo-7' \
             COLUMNS (r.id AS id))",
        ),
    ] {
        let db = open(&path);
        let want = rows(&db, language, statement);
        assert_eq!(builds(&db), [1, 0], "{statement}: it looks up by an index");
        db.close().unwrap();

        let db = open(&path);
        let result = under(&db, Fault::Limit, || {
            db.session().execute_language(statement, language, None)
        })
        .unwrap_or_else(|error| panic!("{statement}: {error}"));
        assert_eq!(format!("{:?}", result.rows()), want, "{statement}");
        assert_eq!(
            result.warnings().len(),
            1,
            "{statement}: {:?}",
            result.warnings()
        );
        assert_eq!(builds(&db), [1, 1], "{statement}");
        db.close().unwrap();
    }

    let stars = Value::from(8_642_i64);
    let db = open(&path);
    let want = db.find_nodes_by_property("stars", &stars).unwrap();
    assert_eq!((want.len(), builds(&db)), (1, [1, 0]));
    db.close().unwrap();
    let db = open(&path);
    let found = under(&db, Fault::Limit, || {
        db.find_nodes_by_property("stars", &stars)
    });
    assert_eq!(found.unwrap(), want);
    db.close().unwrap();
}

/// A statement that looks up per input row tries the build once, not once per row, and warns once.
#[test]
fn a_lookup_per_row_at_the_limit_tries_one_build() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    // Few rows: at the limit each row scans every repository.
    const LOOKUPS: i64 = 20;
    let slugs: Vec<Value> = (0..LOOKUPS)
        .map(|n| Value::from(format!("pied-piper/repo-{}", n * 100).as_str()))
        .collect();
    let run = |db: &GrafeoDB| {
        let slugs = HashMap::from([("slugs".to_string(), Value::List(slugs.clone().into()))]);
        db.session()
            .execute_language(
                "UNWIND $slugs AS slug MATCH (r:Repository {slug: slug}) \
                 RETURN count(r) AS n, sum(r.id) AS s",
                "gql",
                Some(slugs),
            )
            .unwrap()
    };
    let sum = 100 * (0..LOOKUPS).sum::<i64>();
    let want = [vec![Value::from(LOOKUPS), Value::from(sum)]];
    let db = open(&path);
    assert_eq!(run(&db).rows(), want);
    assert_eq!(builds(&db), [1, 0], "it looks up by the index");
    db.close().unwrap();
    let db = open(&path);
    let result = under(&db, Fault::Limit, || run(&db));
    assert_eq!(result.rows(), want, "at the limit");
    assert_eq!(result.warnings().len(), 1, "{:?}", result.warnings());
    assert_eq!(builds(&db), [1, 1]);
    db.close().unwrap();
}

/// A unique address is never given twice, whatever the build of its index meets: the write fails
/// with what the build met, and nothing of it stays. A new address fails too, as it cannot be
/// checked. With room, the same write is refused by the constraint, and a new address goes in.
#[test]
fn a_unique_check_that_cannot_build_its_index_refuses_the_write() {
    type Write = fn(&GrafeoDB) -> Result<()>;
    let twice: [(&str, Write); 5] = [
        ("an INSERT", |db| {
            db.execute("INSERT (:Owner {email: 'owner-77@hooli.com'})")
                .map(drop)
        }),
        ("a CREATE in Cypher", |db| {
            db.execute_cypher("CREATE (:Owner {email: 'owner-77@hooli.com'})")
                .map(drop)
        }),
        ("a SET", |db| {
            db.execute("MATCH (o:Owner {nick: 'Big Head'}) SET o.email = 'owner-77@hooli.com'")
                .map(drop)
        }),
        ("a label", |db| {
            db.execute("MATCH (g:Guest) SET g:Owner").map(drop)
        }),
        ("the direct API", |db| {
            let owner = HashMap::from([("email".into(), Value::from(email(77).as_str()))]);
            db.batch_create_nodes_with_props("Owner", vec![owner])
                .map(drop)
        }),
    ];
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    let db = open(&path);
    // A guest with the address of an owner, and an owner without one.
    db.execute("INSERT (:Guest {email: 'owner-77@hooli.com'}), (:Owner {nick: 'Big Head'})")
        .unwrap();
    db.close().unwrap();
    let owners = |db: &GrafeoDB, address: &str| {
        let statement = format!("MATCH (o:Owner {{email: '{address}'}}) RETURN count(o) AS n");
        id_of(&db.execute(&statement).unwrap().rows()[0][0])
    };
    let mut failures = Vec::new();
    for (what, write) in twice {
        for fault in [Fault::EveryRead, Fault::Limit] {
            let what = format!("{what}, {fault:?}");
            let db = open(&path);
            let error = under(&db, fault, || write(&db)).expect_err(&what);
            if fault == Fault::Limit {
                let error = error.to_string();
                assert!(error.contains("memory limit"), "{what}: {error}");
                assert_eq!(builds(&db), [1, 1], "{what}");
            }
            assert_eq!(owners(&db, &email(77)), 1, "{what}");
            let error = write(&db).expect_err(&what).to_string();
            if !error.contains("Constraint violation") {
                failures.push(format!("{what}, with room: {error}"));
            }
            assert_eq!(owners(&db, &email(77)), 1, "{what}, with room");
            if let Err(error) = db.close() {
                failures.push(format!("{what}, close: {error}"));
            }
        }
    }

    assert!(failures.is_empty(), "{}", failures.join("\n"));

    let db = open(&path);
    let new = "INSERT (:Owner {email: 'russ@hooli.com'})";
    let error = under(&db, Fault::Limit, || db.execute(new)).expect_err("it cannot be checked");
    assert!(error.to_string().contains("memory limit"), "{error}");
    // A MERGE of an address that is there may find it without the index, or fail. It adds none.
    let _ = under(&db, Fault::Limit, || {
        db.execute_cypher("MERGE (o:Owner {email: 'owner-77@hooli.com'})")
    });
    assert_eq!(owners(&db, "russ@hooli.com"), 0);
    assert_eq!(owners(&db, &email(77)), 1);
    db.execute(new).unwrap();
    db.execute(new).expect_err("just taken");
    assert_eq!(owners(&db, "russ@hooli.com"), 1);
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// Beside a build
// ---------------------------------------------------------------------------

/// Runs `call` once on this thread, inside the first index build it begins on `db`, while the build
/// loads a part.
fn inside_the_next_build(db: Arc<GrafeoDB>, call: impl FnOnce() + 'static) {
    before_next_install(move || {
        // A load before the build: wait for the next.
        if builds(&db)[0] == 0 {
            inside_the_next_build(db, call);
        } else {
            call();
        }
    });
}

/// Runs `statement`, the first use of an index, and lets another thread begin and commit a
/// transaction while the build loads a part. The commit ends before the build goes on.
#[track_caller]
fn beside_a_commit<T>(db: &Arc<GrafeoDB>, what: &str, statement: impl FnOnce() -> T) -> T {
    db.store().unwrap().drop_clean_parts();
    let ended = Rc::new(Cell::new(None));
    let (database, told) = (Arc::clone(db), Rc::clone(&ended));
    inside_the_next_build(Arc::clone(db), move || {
        let (tell, done) = mpsc::channel();
        std::thread::spawn(move || {
            let mut session = database.session();
            session.begin_transaction().unwrap();
            session
                .execute("INSERT (:Note {text: 'beside a build'})")
                .unwrap();
            session.commit().unwrap();
            drop(session);
            drop(database);
            let _ = tell.send(());
        });
        // Bounded: a commit that waits for the build would never end in here.
        told.set(Some(done.recv_timeout(Duration::from_secs(20)).is_ok()));
    });
    let result = statement();
    // Takes the hook that waits, if any.
    before_next_install(|| ());
    run_before_install();
    assert_eq!(
        ended.get(),
        Some(true),
        "{what}: whether the commit ended inside the build (None: no build loaded a part)"
    );
    result
}

/// How many nodes `pattern` finds.
fn count(db: &GrafeoDB, pattern: &str) -> i64 {
    let found = db
        .execute(&format!("MATCH {pattern} RETURN count(n) AS n"))
        .unwrap();
    id_of(&found.rows()[0][0])
}

/// The first write after an open, a single direct call under a uniqueness rule, builds the rule's
/// index without holding another transaction off. A value that is there is refused, a new one goes
/// in.
#[test]
fn a_direct_write_that_builds_its_index_holds_no_commit_off() {
    let dir = tempfile::tempdir().unwrap();
    for (address, refused) in [(email(77), true), ("russ@hooli.com".to_string(), false)] {
        let db = Arc::new(open(&repositories(dir.path())));
        let written = beside_a_commit(&db, &address, || {
            db.create_node_with_props(&["Owner"], [("email", address.as_str())])
        });
        assert_eq!(written.is_err(), refused, "{address}: {written:?}");
        if let Err(error) = written {
            let error = error.to_string();
            assert!(error.contains("GRAFEO-V001"), "{error}");
        }
        assert_eq!(builds(&db), [1, 0], "{address}");
        assert_eq!(count(&db, &format!("(n:Owner {{email: '{address}'}})")), 1);
        assert_eq!(count(&db, "(n:Note)"), 1, "{address}");
        db.close().unwrap();
    }
}

/// A commit whose writes are checked against a rule another session added meanwhile builds the index
/// the check looks up, on every label or on the rule's, without holding another transaction off. A
/// value that is there is refused, a new one commits.
#[test]
fn a_commit_that_builds_an_index_for_a_new_rule_holds_no_commit_off() {
    let dir = tempfile::tempdir().unwrap();
    let commits = fixture(dir.path());
    for on_label in [false, true] {
        let path = dir.path().join(format!("on-label-{on_label}.grafeo"));
        std::fs::copy(&commits, &path).unwrap();
        let db = GrafeoDB::open(&path).unwrap();
        if on_label {
            db.execute("CREATE INDEX commit_id FOR (c:Commit) ON (c.id)")
                .unwrap();
        } else {
            db.create_property_index("id").unwrap();
        }
        db.close().unwrap();
        // The refused one first: it leaves the commits as they were.
        for (id, refused) in [(42, true), (500_000, false)] {
            let what = format!("on the label: {on_label}, id {id}");
            let db = Arc::new(GrafeoDB::open(&path).unwrap());
            let notes = count(&db, "(n:Note)");
            let mut writer = db.session();
            writer.begin_transaction().unwrap();
            // In the second row group of the nodes: the build loads the first from the file.
            writer
                .execute(&format!("INSERT (:Commit {{id: {id}}})"))
                .unwrap();
            db.execute("CREATE CONSTRAINT one_id FOR (c:Commit) ON (c.id) UNIQUE")
                .unwrap();
            assert_eq!(builds(&db), [0, 0], "{what}: before the commit");
            let committed = beside_a_commit(&db, &what, || writer.commit());
            assert_eq!(committed.is_err(), refused, "{what}: {committed:?}");
            if let Err(error) = committed {
                let error = error.to_string();
                assert!(error.contains("GRAFEO-V001"), "{what}: {error}");
            }
            drop(writer);
            assert_eq!(builds(&db), [1, 0], "{what}");
            assert_eq!(count(&db, &format!("(n:Commit {{id: {id}}})")), 1, "{what}");
            assert_eq!(count(&db, "(n:Note)"), notes + 1, "{what}");
            // Takes the rule away again, for the other commit to meet it as a new one.
            db.execute("DROP CONSTRAINT one_id").unwrap();
            db.close().unwrap();
        }
    }
}

/// At the memory limit, a lookup builds an index, a commit checked against a new rule needs the same
/// index, and a third commit needs none. All three end: when the change log, the deleted rows and the
/// vectors make room for the index, and when nothing can. Then the commit fails with the limit's
/// error and leaves nothing, and the index stays declared.
#[cfg(feature = "cdc")]
#[test]
fn commits_that_meet_a_build_at_the_limit_end() {
    use std::sync::Mutex;

    use grafeo_common::memory::buffer::{MemoryConsumer, StorageTier, priorities};
    use grafeo_common::utils::error::Error;

    /// Asked for room before the other consumers: starts the commits, once, and gives them time to
    /// reach the build.
    struct Asked(Mutex<Option<Box<dyn FnOnce() + Send>>>);
    impl MemoryConsumer for Asked {
        fn name(&self) -> &str {
            "test:asked"
        }
        fn memory_usage(&self) -> usize {
            1024
        }
        fn eviction_priority(&self) -> u8 {
            priorities::DEAD_ROWS - 1
        }
        fn region(&self) -> MemoryRegion {
            MemoryRegion::ExecutionBuffers
        }
        fn can_evict(&self) -> bool {
            true
        }
        fn evict(&self, _target_bytes: usize) -> usize {
            let start = self.0.lock().unwrap().take();
            if let Some(start) = start {
                start();
                std::thread::sleep(Duration::from_millis(200));
            }
            0
        }
        fn current_tier(&self) -> StorageTier {
            StorageTier::InMemory
        }
    }

    /// Runs `call` on a thread of its own. Not joined: one that never ends must not hang the test.
    fn begin<T: Send + 'static>(call: impl FnOnce() -> T + Send + 'static, tell: mpsc::Sender<T>) {
        std::thread::spawn(move || {
            let result = call();
            let _ = tell.send(result);
        });
    }

    #[track_caller]
    fn ended<T>(told: &mpsc::Receiver<T>, what: &str) -> T {
        told.recv_timeout(Duration::from_mins(1))
            .unwrap_or_else(|error| panic!("{what} did not end: {error}"))
    }

    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("commits.grafeo");
    let db = GrafeoDB::open(&file).unwrap();
    let with_look = |id: i64| {
        HashMap::from([
            ("id".into(), Value::from(id)),
            ("look".into(), Value::from(look(id).as_slice())),
        ])
    };
    let commits = db
        .batch_create_nodes_with_props("Commit", (0..COMMITS).map(with_look).collect())
        .unwrap();
    // An index on eight vectors makes the column, the commits' too, one the limit can spill.
    db.batch_create_nodes_with_props("Readme", (0..8).map(with_look).collect())
        .unwrap();
    db.execute("CREATE VECTOR INDEX readme_look ON :Readme(look) DIMENSION 8 METRIC 'euclidean'")
        .unwrap();
    db.execute("CREATE INDEX commit_id FOR (c:Commit) ON (c.id)")
        .unwrap();
    db.close().unwrap();

    for room in [true, false] {
        let what = format!("room can be made: {room}");
        let path = dir.path().join(format!("room-{room}.grafeo"));
        std::fs::copy(&file, &path).unwrap();
        let config = Config::persistent(&path)
            .with_memory_limit(256 * MIB)
            .with_cdc()
            .with_cdc_memory_limit(32 * MIB);
        let db = Arc::new(GrafeoDB::with_config(config).unwrap());

        // What can make room: 8 MiB of changes in the log, as much of deleted rows, and the vectors
        // of the first row group, in memory because one of them changes.
        for batch in 0..8 {
            let note = |n: i64| {
                let text = format!("{:2048}", batch * 512 + n);
                HashMap::from([("text".into(), Value::from(text.as_str()))])
            };
            db.batch_create_nodes_with_props("Note", (0..512).map(note).collect())
                .unwrap();
        }
        // Keeps the deleted rows until the build asks for room.
        let mut reader = db.session();
        reader.begin_transaction().unwrap();
        db.execute("MATCH (n:Note) DELETE n").unwrap();
        db.set_node_property(commits[9], "look", Value::from(look(10).as_slice()))
            .unwrap();

        let mut ruled = db.session();
        ruled.begin_transaction().unwrap();
        ruled.execute("INSERT (:Commit {id: 500000})").unwrap();
        db.execute("CREATE CONSTRAINT one_id FOR (c:Commit) ON (c.id) UNIQUE")
            .unwrap();
        let mut unrelated = db.session();
        unrelated.begin_transaction().unwrap();
        unrelated
            .execute("INSERT (:Note {text: 'meanwhile'})")
            .unwrap();
        assert_eq!(builds(&db), [0, 0], "{what}: before the lookup");
        let held = |name: &str| {
            let stats = db.buffer_manager().consumer_stats();
            let consumer = stats.iter().find(|consumer| consumer.name == name);
            consumer.map_or(0, |consumer| consumer.usage_bytes)
        };
        // The log alone holds more than a build asks for: 64 bytes a node.
        assert!(held("cdc_log") > 5 * MIB, "{what}: {}", held("cdc_log"));
        assert!(held("section:VectorStore") > 0, "{what}");

        let taken = if room {
            leave_room(&db)
        } else {
            // Past the limit by more than the database holds.
            let manager = db.buffer_manager();
            manager.reserve_forced(manager.hard_limit(), MemoryRegion::ExecutionBuffers)
        };
        let (tell_reader, told_reader) = mpsc::channel();
        let (tell_ruled, told_ruled) = mpsc::channel();
        let (tell_unrelated, told_unrelated) = mpsc::channel();
        let (tell_lookup, told_lookup) = mpsc::channel();
        let asked = Arc::new(Asked(Mutex::new(Some(Box::new(move || {
            // The sessions end with the calls.
            begin(move || reader.rollback(), tell_reader);
            begin(move || ruled.commit(), tell_ruled);
            begin(move || unrelated.commit(), tell_unrelated);
        })))));
        // The manager holds it weakly.
        db.buffer_manager()
            .register_consumer(Arc::clone(&asked) as Arc<dyn MemoryConsumer>);
        let database = Arc::clone(&db);
        begin(
            move || {
                let result = database.execute("MATCH (c:Commit {id: 42}) RETURN c.id AS id")?;
                let ids: Vec<i64> = result.rows().iter().map(|row| id_of(&row[0])).collect();
                Ok::<_, Error>((ids, result.warnings().len()))
            },
            tell_lookup,
        );
        let found = ended(&told_lookup, &format!("{what}: the lookup"));
        assert!(
            asked.0.lock().unwrap().is_none(),
            "{what}: the build asked for no room"
        );
        ended(&told_reader, &format!("{what}: the reader")).unwrap();
        let ruled = ended(&told_ruled, &format!("{what}: the commit under the rule"));
        let unrelated = ended(&told_unrelated, &format!("{what}: the unrelated commit"));
        drop(taken);

        let [began, failed] = builds(&db);
        if room {
            assert_eq!(found.unwrap(), (vec![42], 0), "{what}");
            ruled.unwrap_or_else(|error| panic!("{what}: {error}"));
            assert!(unrelated.is_ok(), "{what}: {unrelated:?}");
            assert_eq!([began, failed], [1, 0], "{what}");
        } else {
            // It answers by the rows, or has no room for its result either.
            match found {
                Ok(found) => assert_eq!(found, (vec![42], 1), "{what}"),
                Err(error) => assert!(error.to_string().contains("memory limit"), "{error}"),
            }
            if let Err(error) = &unrelated {
                assert!(error.to_string().contains("memory limit"), "{error}");
            }
            let error = ruled.expect_err(&what).to_string();
            assert!(error.contains("memory limit"), "{what}: {error}");
            assert!(began >= 2 && began == failed, "{what}: {began}, {failed}");
        }
        // The lookup builds the index that stayed declared, and finds the commit or nothing of it.
        assert_eq!(
            count(&db, "(n:Commit {id: 500000})"),
            i64::from(room),
            "{what}"
        );
        assert_eq!(builds(&db), [failed + 1, failed], "{what}");
        assert_eq!(
            count(&db, "(n:Commit)"),
            COMMITS + i64::from(room),
            "{what}"
        );
        assert_eq!(
            count(&db, "(n:Note)"),
            i64::from(unrelated.is_ok()),
            "{what}"
        );
        db.close().unwrap();
    }
}

/// A build does not stop at the timeout of its statement, which may pass it once: the statement
/// answers or fails with the timeout. The build ends either way: the next lookup answers through
/// the index, and builds none.
#[test]
fn a_build_outlives_the_timeout_of_its_statement() {
    const TIMEOUT: Duration = Duration::from_secs(2);
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    for (kind, filter) in [
        (Kind::Property, "r.stars = 8642"),
        (Kind::Label, "r.slug = 'pied-piper/repo-4321'"),
    ] {
        let db = Arc::new(open(&path));
        db.store().unwrap().drop_clean_parts();
        inside_the_next_build(Arc::clone(&db), || std::thread::sleep(TIMEOUT));
        let result = db.execute_language_with_timeout(
            &format!("MATCH (r:Repository) WHERE {filter} RETURN r.id AS id"),
            "gql",
            None,
            Some(TIMEOUT),
        );
        match result {
            Ok(found) => assert_eq!(found.rows(), [vec![Value::from(4_321_i64)]], "{kind:?}"),
            Err(error) => assert_eq!(
                error.error_code(),
                ErrorCode::QueryTimeout,
                "{kind:?}: {error}"
            ),
        }
        assert_eq!(builds(&db), [1, 0], "{kind:?}: the build ended");
        assert_eq!(find(&db, kind, 4_321).unwrap(), Found::only(4_321));
        assert_eq!(builds(&db), [1, 0], "{kind:?}: no second build");
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// The definition of an index nobody used
// ---------------------------------------------------------------------------

/// Indexes nobody used between two checkpoints keep their definitions, and hold every write made
/// meanwhile once they are built: new, changed and deleted rows, before and after a checkpoint, and
/// with `compact()` after them.
#[test]
fn unused_indexes_outlive_checkpoints_and_hold_their_writes() {
    for compact in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = repositories(dir.path());
        let db = open(&path);
        let want = whole(&db, "before the writes").0;
        db.close().unwrap();

        let mut db = open(&path);
        for round in 0..2 {
            let (new, gone, moved) = (REPOSITORIES + round, 7 + round, 4_321 + round);
            db.batch_create_nodes_with_props("Repository", vec![repository(new)])
                .unwrap();
            let node = {
                let found = db
                    .execute(&format!(
                        "MATCH (r:Repository) WHERE r.id = {moved} RETURN id(r) AS i"
                    ))
                    .unwrap();
                NodeId::new(u64::try_from(id_of(&found.rows()[0][0])).unwrap())
            };
            // All it had, but for its id, becomes what a repository far past the last would have.
            for (key, value) in repository(moved + 10 * REPOSITORIES) {
                if key.as_str() != "id" {
                    db.set_node_property(node, key.as_str(), value).unwrap();
                }
            }
            db.execute(&format!(
                "MATCH (r:Repository) WHERE r.id = {gone} DETACH DELETE r"
            ))
            .unwrap();
            db.wal_checkpoint().unwrap();
        }
        assert_eq!(definitions(&db), want, "after the checkpoints");
        assert_eq!(builds(&db), [0, 0], "no write and no checkpoint builds one");
        if compact {
            db.compact().unwrap();
            assert_eq!(definitions(&db), want, "after compact()");
        }
        db.close().unwrap();

        let db = open(&path);
        assert_eq!(builds(&db), [0, 0]);
        assert_eq!(definitions(&db), want, "after the reopen");
        for kind in KINDS {
            for round in 0..2 {
                let what = format!("{kind:?}, round {round}, compact {compact}");
                let find = |id| find(&db, kind, id).unwrap();
                let (new, gone, moved) = (REPOSITORIES + round, 7 + round, 4_321 + round);
                assert_eq!(find(new), Found::only(new), "{what}: new");
                assert_eq!(find(gone), Found::nothing(), "{what}: deleted");
                assert_eq!(find(moved), Found::nothing(), "{what}: its old values");
                assert_eq!(
                    find(moved + 10 * REPOSITORIES),
                    Found::only(moved),
                    "{what}: its new values"
                );
                assert_eq!(find(9_999), Found::only(9_999), "{what}: unchanged");
            }
        }
        db.close().unwrap();
    }
}

/// A backup, `save()` and a snapshot of a database whose indexes nobody used hold the definitions
/// and the parameters they hold when every index was built, and the indexes of the copy answer.
#[test]
fn copies_of_a_database_with_unused_indexes_hold_their_definitions() {
    type Way = fn(&GrafeoDB, &Path) -> GrafeoDB;
    let copies: [(&str, Way); 4] = [
        ("a backup", |db, dir| {
            let (backups, path) = (dir.join("backups"), dir.join("restored.grafeo"));
            let epoch = db.backup_full(&backups).unwrap().end_epoch;
            GrafeoDB::restore_to_epoch(&backups, epoch, &path).unwrap();
            open(&path)
        }),
        ("save()", |db, dir| {
            let path = dir.join("saved.grafeo");
            db.save(&path).unwrap();
            open(&path)
        }),
        ("a snapshot", |db, _| {
            GrafeoDB::import_snapshot(&db.export_snapshot().unwrap()).unwrap()
        }),
        ("a restored snapshot", |db, dir| {
            let path = dir.join("other.grafeo");
            let other = open(&path);
            other.execute("INSERT (:Note {text: 'gone'})").unwrap();
            other
                .restore_snapshot(&db.export_snapshot().unwrap())
                .unwrap();
            other.close().unwrap();
            open(&path)
        }),
    ];
    for (what, copy) in copies {
        let dir = tempfile::tempdir().unwrap();
        let path = repositories(dir.path());
        let db = open(&path);
        let source = whole(&db, what);
        let copied = copy(&db, dir.path());
        let want = whole(&copied, what);
        copied.close().unwrap();
        db.close().unwrap();

        let dir = tempfile::tempdir().unwrap();
        let path = repositories(dir.path());
        let db = open(&path);
        let copied = copy(&db, dir.path());
        assert_eq!(definitions(&copied), want.0, "{what}: before the first use");
        assert_eq!(whole(&copied, what), want, "{what}");
        copied.close().unwrap();
        assert_eq!(whole(&db, what), source, "{what}: the database itself");
        db.close().unwrap();
    }
}

/// A rebuild of an index nobody used keeps its parameters, and a drop takes only that index, for
/// good. Neither needs a first use.
#[test]
fn an_unused_index_is_rebuilt_and_dropped_by_its_definition() {
    let dir = tempfile::tempdir().unwrap();
    let path = repositories(dir.path());
    let db = open(&path);
    let want = whole(&db, "before");
    db.close().unwrap();
    let db = open(&path);
    db.rebuild_vector_index("Repository", "look").unwrap();
    db.rebuild_text_index("Repository", "readme").unwrap();
    assert_eq!(whole(&db, "rebuilt"), want);
    db.close().unwrap();
    let db = open(&path);
    assert_eq!(whole(&db, "rebuilt and reopened"), want);
    db.close().unwrap();

    for kind in KINDS {
        let dir = tempfile::tempdir().unwrap();
        let path = repositories(dir.path());
        let db = open(&path);
        match kind {
            Kind::Property => assert!(db.drop_property_index("stars").unwrap()),
            Kind::Label => drop(db.execute("DROP INDEX repository_slug").unwrap()),
            Kind::Vector => assert!(db.drop_vector_index("Repository", "look").unwrap()),
            Kind::Text => assert!(db.drop_text_index("Repository", "readme").unwrap()),
        }
        assert_eq!(builds(&db), [0, 0], "{kind:?}: the drop");
        let left = definitions(&db);
        db.close().unwrap();
        let db = open(&path);
        assert_eq!(definitions(&db), left, "{kind:?}: after the reopen");
        assert_eq!(db.list_indexes().len(), 4, "{kind:?}");
        for other in KINDS {
            if other != kind {
                assert_eq!(find(&db, other, 7).unwrap(), Found::only(7), "{other:?}");
            }
        }
        db.close().unwrap();
    }
}
