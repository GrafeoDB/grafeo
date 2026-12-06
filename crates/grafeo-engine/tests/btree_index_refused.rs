//! `USING BTREE` is refused until the ordered index exists (#715): GQL and Cypher fail with the
//! not-supported error and create nothing, in a transaction too, where 0.6.3 built a
//! hash index and listed it as `BTree`. A 0.6.3 file that declares such an index opens and
//! answers as it did. Once the ordered index works, the expected failure below starts passing
//! and the refusals go.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main btree_index_refused::
//! ```

#![cfg(all(feature = "gql", feature = "cypher", feature = "grafeo-file"))]

use grafeo_common::types::Value;
use grafeo_common::utils::error::ErrorCode;
use grafeo_engine::GrafeoDB;

/// The same ordered index in each language's form. SQL/PGQ has no `CREATE INDEX`.
const CREATES: [(&str, &str); 2] = [
    (
        "gql",
        "CREATE INDEX doc_rank FOR (d:Doc) ON (d.rank) USING BTREE",
    ),
    (
        "cypher",
        "CREATE INDEX doc_rank FOR (d:Doc) ON (d.rank) USING BTREE",
    ),
];

fn docs(db: &GrafeoDB) {
    for (rank, name) in ["Richard", "Dinesh", "Gilfoyle", "Jared", "Monica"]
        .into_iter()
        .enumerate()
    {
        db.execute(&format!("INSERT (:Doc {{name: '{name}', rank: {rank}}})"))
            .unwrap();
    }
}

fn names(db: &GrafeoDB, query: &str) -> Vec<String> {
    db.execute(query)
        .unwrap()
        .rows()
        .iter()
        .map(|row| match &row[0] {
            Value::String(name) => name.to_string(),
            other => panic!("a name, not {other:?}"),
        })
        .collect()
}

fn index_rows(db: &GrafeoDB) -> usize {
    db.execute("SHOW INDEXES").unwrap().row_count()
}

/// Each language refuses `USING BTREE` with the not-supported error, and no index is made.
#[test]
fn each_language_refuses_using_btree_and_creates_nothing() {
    for (language, create) in CREATES {
        let db = GrafeoDB::new_in_memory();
        docs(&db);
        let error = db
            .execute_language(create, language, None)
            .expect_err(language);
        assert_eq!(
            error.error_code(),
            ErrorCode::QueryUnsupported,
            "{language}: {error}"
        );
        assert!(!db.has_property_index("rank"), "{language}");
        assert_eq!(index_rows(&db), 0, "{language}: SHOW INDEXES lists nothing");
    }
}

/// In a transaction the refusal creates nothing either, whether the transaction then commits
/// or rolls back, and the transaction's other writes keep their outcome.
#[test]
fn a_refusal_in_a_transaction_creates_nothing() {
    for commit in [true, false] {
        let db = GrafeoDB::new_in_memory();
        docs(&db);
        let mut session = db.session();
        session.begin_transaction().unwrap();
        session
            .execute("INSERT (:Doc {name: 'Erlich', rank: 9})")
            .unwrap();
        let refused = session.execute(CREATES[0].1);
        assert_eq!(
            refused.map(|_| ()).map_err(|error| error.error_code()),
            Err(ErrorCode::QueryUnsupported)
        );
        if commit {
            session.commit().unwrap();
        } else {
            session.rollback().unwrap();
        }
        assert!(!db.has_property_index("rank"), "commit {commit}");
        assert_eq!(index_rows(&db), 0, "commit {commit}");
        let expected = if commit { 6 } else { 5 };
        assert_eq!(db.node_count().unwrap(), expected, "commit {commit}");
    }
}

/// A 0.6.3 file with a `USING BTREE` index on `:Doc(rank)` (made with the 0.6.3 wheel: five
/// `:Doc` nodes, Richard to Monica, ranks 0 to 4, then the index, then a close) opens, lists
/// its index as 0.6.3 did, answers a range on it, and stays writable across a reopen.
#[test]
fn a_released_file_with_a_btree_index_opens_and_answers() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/released/0.6.3/btree-index.grafeo");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree-index.grafeo");
    std::fs::copy(&fixture, &path).unwrap();
    let range = "MATCH (d:Doc) WHERE d.rank >= 2 RETURN d.name ORDER BY d.rank";
    {
        let db = GrafeoDB::open(&path).unwrap();
        let shown = db.execute("SHOW INDEXES").unwrap();
        assert_eq!(
            format!("{:?}", shown.rows()),
            format!(
                "{:?}",
                [[
                    Value::from("doc_rank"),
                    Value::from("BTree"),
                    Value::from("Doc"),
                    Value::from("rank")
                ]]
            ),
            "the declared index"
        );
        assert_eq!(names(&db, range), ["Gilfoyle", "Jared", "Monica"]);
        db.execute("INSERT (:Doc {name: 'Erlich', rank: 7})")
            .unwrap();
        db.close().unwrap();
    }
    let db = GrafeoDB::open(&path).unwrap();
    assert_eq!(names(&db, range), ["Gilfoyle", "Jared", "Monica", "Erlich"]);
    db.close().unwrap();
}

/// The same in a 0.6.3 file that stopped before its checkpoint (made with the 0.6.3 wheel: the
/// five `:Doc` nodes and the index, then `os._exit`, so the nodes and the index are only in
/// `btree-index-unflushed.grafeo.wal`): the replay makes the index, SHOW lists it as `BTree`,
/// a range answers, and a new `USING BTREE` is still refused.
#[test]
#[cfg(feature = "wal")]
fn a_released_wal_with_a_btree_index_replays_it() {
    let released =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/released/0.6.3");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("btree-index-unflushed.grafeo");
    std::fs::copy(released.join("btree-index-unflushed.grafeo"), &path).unwrap();
    let wal = dir.path().join("btree-index-unflushed.grafeo.wal");
    std::fs::create_dir(&wal).unwrap();
    for entry in std::fs::read_dir(released.join("btree-index-unflushed.grafeo.wal")).unwrap() {
        let entry = entry.unwrap();
        std::fs::copy(entry.path(), wal.join(entry.file_name())).unwrap();
    }

    let db = GrafeoDB::open(&path).unwrap();
    let shown = db.execute("SHOW INDEXES").unwrap();
    assert_eq!(
        format!("{:?}", shown.rows()),
        format!(
            "{:?}",
            [[
                Value::from("doc_rank"),
                Value::from("BTree"),
                Value::from("Doc"),
                Value::from("rank")
            ]]
        ),
        "the replayed index"
    );
    assert_eq!(
        names(
            &db,
            "MATCH (d:Doc) WHERE d.rank >= 2 RETURN d.name ORDER BY d.rank"
        ),
        ["Gilfoyle", "Jared", "Monica"]
    );
    let refused = db.execute("CREATE INDEX doc_name FOR (d:Doc) ON (d.name) USING BTREE");
    assert_eq!(
        refused.map(|_| ()).map_err(|error| error.error_code()),
        Err(ErrorCode::QueryUnsupported)
    );
    db.close().unwrap();
}

/// An ordered index answers a range, BETWEEN and a top-k as the scan with the same condition,
/// over a column of mixed kinds, after updates and deletes. Strict: it fails while `USING
/// BTREE` is refused, and fails as XPASS once the index makes it hold.
#[test]
fn an_ordered_index_answers_as_the_scan() {
    let scanned = GrafeoDB::new_in_memory();
    let indexed = GrafeoDB::new_in_memory();
    for db in [&scanned, &indexed] {
        docs(db);
        db.execute("INSERT (:Doc {name: 'Erlich', rank: 'seven'})")
            .unwrap();
        db.execute("INSERT (:Doc {name: 'Laurie', rank: 2.5})")
            .unwrap();
        db.execute("MATCH (d:Doc {name: 'Jared'}) SET d.rank = 10")
            .unwrap();
        db.execute("MATCH (d:Doc {name: 'Dinesh'}) DELETE d")
            .unwrap();
    }
    let created = indexed.execute(CREATES[0].1).map(|_| ());
    let queries = [
        "MATCH (d:Doc) WHERE d.rank > 1 RETURN d.name ORDER BY d.name",
        "MATCH (d:Doc) WHERE d.rank >= 2 AND d.rank <= 4 RETURN d.name ORDER BY d.name",
        "MATCH (d:Doc) RETURN d.name ORDER BY d.rank DESC LIMIT 2",
    ];
    let answers = |db: &GrafeoDB| -> Vec<Vec<String>> {
        queries.iter().map(|query| names(db, query)).collect()
    };
    let right: Result<Vec<Vec<String>>, ErrorCode> = Ok(answers(&scanned));
    let observed = match created {
        Ok(()) => Ok(answers(&indexed)),
        Err(error) => Err(error.error_code()),
    };
    xfail(
        "#715: an index range returns exactly what a scan with the same condition returns",
        "#715",
        observed,
        right,
        Err(ErrorCode::QueryUnsupported),
    );
}

/// A strict expected failure: the right outcome fails it as XPASS, and so does any outcome
/// but the known wrong one.
fn xfail<T: PartialEq + std::fmt::Debug>(spec: &str, issue: &str, observed: T, right: T, wrong: T) {
    assert_ne!(
        observed, right,
        "XPASS: {spec} ({issue}) holds now; remove the xfail"
    );
    assert_eq!(
        observed, wrong,
        "{spec} ({issue}): neither the known outcome nor the right one"
    );
}
