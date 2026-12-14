//! `Session::insert_triples` and `Session::delete_triples` (#834) write RDF triples by value, as
//! a SPARQL `INSERT DATA` or `DELETE DATA` writes them: in the session's open transaction, or in
//! one of their own when none is open, one call as one statement.
//!
//! - **As SPARQL:** typed writes of IRI and literal triples, in the default graph and a named
//!   graph, commit the data, the WAL groups and the net change events the same SPARQL updates
//!   commit; each commit is one WAL group.
//! - **Blank nodes:** a supplied label is kept, so a later transaction deletes the triple by
//!   value. A duplicate insert and a missing delete count zero.
//! - **Pending writes:** only the writing session reads them; a rollback and a rollback to a
//!   savepoint drop them; a checkpoint writes the committed triples and none pending.
//! - **Validation:** a batch with a triple that is no RDF triple (a literal subject) fails whole,
//!   and the open transaction keeps its earlier statements.
//! - **After a graph operation:** a typed insert after a SPARQL `COPY` in one transaction is read
//!   through SPARQL before the commit.
//! - **Write checks:** a read-only role writes nothing.
//!
//! ```bash
//! cargo test -p grafeo-engine --all-features --test main rdf_typed_triple_writes::
//! ```

#![cfg(all(feature = "sparql", feature = "triple-store"))]

use std::collections::BTreeSet;

use grafeo_core::graph::rdf::{LatestUse, RdfView, Term, Triple};
use grafeo_engine::session::Session;
use grafeo_engine::{Config, GrafeoDB};

const EX: &str = "http://ex.org/";
const PEOPLE: &str = "http://ex.org/people";
const XSD_INTEGER: &str = "http://www.w3.org/2001/XMLSchema#integer";
const PREFIXES: &str =
    "PREFIX ex: <http://ex.org/> PREFIX xsd: <http://www.w3.org/2001/XMLSchema#> ";

fn iri(local: &str) -> Term {
    Term::iri(format!("{EX}{local}"))
}

fn triple(subject: &str, predicate: &str, object: Term) -> Triple {
    Triple::new(iri(subject), iri(predicate), object)
}

fn alix_knows_gus() -> Triple {
    triple("alix", "knows", iri("gus"))
}

fn mia_knows_alix() -> Triple {
    triple("mia", "knows", iri("alix"))
}

/// Every triple of every graph, as `graph triple`, `-` for the default graph.
fn held(db: &GrafeoDB) -> BTreeSet<String> {
    let store = db.rdf_store();
    let view = RdfView::latest(LatestUse::Test);
    let mut held: BTreeSet<String> = store
        .triples(&view)
        .iter()
        .map(|triple| format!("- {triple}"))
        .collect();
    for name in store.graph_names(&view) {
        let graph = store.graph_latest(&name).unwrap();
        held.extend(
            graph
                .triples(&view)
                .iter()
                .map(|triple| format!("{name} {triple}")),
        );
    }
    held
}

/// The answer of the SPARQL `ASK` query `ask` in `session`.
fn asks(session: &Session, ask: &str) -> bool {
    let result = session
        .execute_sparql(&format!("{PREFIXES}{ask}"))
        .unwrap_or_else(|error| panic!("{ask}: {error}"));
    match result.rows() {
        [row] => row[0] == grafeo_common::types::Value::Bool(true),
        rows => panic!("ASK answers with one row: {rows:?}"),
    }
}

fn sparql(session: &Session, update: &str) {
    session
        .execute_sparql(&format!("{PREFIXES}{update}"))
        .unwrap_or_else(|error| panic!("{update}: {error}"));
}

/// The same writes as typed calls and as SPARQL updates: two writes that commit on their own,
/// then a transaction with a duplicate insert, a delete in a named graph, a missing delete, an
/// insert into the named graph, and a triple inserted and deleted again. Each workload returns
/// the counts the typed calls gave (none for SPARQL).
mod workload {
    use super::*;

    fn literals() -> Vec<Triple> {
        vec![
            alix_knows_gus(),
            triple("alix", "name", Term::literal("Alix")),
            triple("gus", "age", Term::typed_literal("28", XSD_INTEGER)),
            triple("gus", "motto", Term::lang_literal("chat", "fr")),
        ]
    }

    pub(super) fn typed(db: &GrafeoDB) -> Vec<usize> {
        let mut counts = Vec::new();
        let mut session = db.session();
        counts.push(session.insert_triples(None, literals()).unwrap());
        counts.push(
            session
                .insert_triples(Some(PEOPLE), vec![mia_knows_alix()])
                .unwrap(),
        );
        session.begin_transaction().unwrap();
        counts.push(
            session
                .insert_triples(
                    None,
                    vec![alix_knows_gus(), triple("vincent", "knows", iri("mia"))],
                )
                .unwrap(),
        );
        counts.push(
            session
                .delete_triples(Some(PEOPLE), &[mia_knows_alix()])
                .unwrap(),
        );
        counts.push(
            session
                .delete_triples(None, &[triple("nobody", "knows", iri("gus"))])
                .unwrap(),
        );
        counts.push(
            session
                .insert_triples(Some(PEOPLE), vec![triple("jules", "knows", iri("mia"))])
                .unwrap(),
        );
        let brief = triple("butch", "knows", iri("jules"));
        counts.push(session.insert_triples(None, vec![brief.clone()]).unwrap());
        counts.push(session.delete_triples(None, &[brief]).unwrap());
        session.commit().unwrap();
        counts
    }

    pub(super) fn sparql_updates(db: &GrafeoDB) {
        let mut session = db.session();
        sparql(
            &session,
            r#"INSERT DATA { ex:alix ex:knows ex:gus . ex:alix ex:name "Alix" .
                ex:gus ex:age "28"^^xsd:integer . ex:gus ex:motto "chat"@fr . }"#,
        );
        sparql(
            &session,
            "INSERT DATA { GRAPH ex:people { ex:mia ex:knows ex:alix } }",
        );
        session.begin_transaction().unwrap();
        sparql(
            &session,
            "INSERT DATA { ex:alix ex:knows ex:gus . ex:vincent ex:knows ex:mia }",
        );
        sparql(
            &session,
            "DELETE DATA { GRAPH ex:people { ex:mia ex:knows ex:alix } }",
        );
        sparql(&session, "DELETE DATA { ex:nobody ex:knows ex:gus }");
        sparql(
            &session,
            "INSERT DATA { GRAPH ex:people { ex:jules ex:knows ex:mia } }",
        );
        sparql(&session, "INSERT DATA { ex:butch ex:knows ex:jules }");
        sparql(&session, "DELETE DATA { ex:butch ex:knows ex:jules }");
        session.commit().unwrap();
    }

    /// The counts of [`typed`]: new or deleted triples only.
    pub(super) const COUNTS: [usize; 8] = [4, 1, 1, 1, 0, 1, 1, 1];
}

#[test]
fn typed_writes_commit_what_the_same_sparql_updates_commit() {
    let typed = GrafeoDB::new_in_memory();
    assert_eq!(workload::typed(&typed), workload::COUNTS);
    let by_sparql = GrafeoDB::new_in_memory();
    workload::sparql_updates(&by_sparql);
    assert_eq!(held(&typed), held(&by_sparql));
    assert_eq!(
        held(&typed),
        [
            format!("- <{EX}alix> <{EX}knows> <{EX}gus> ."),
            format!("- <{EX}alix> <{EX}name> \"Alix\" ."),
            format!("- <{EX}gus> <{EX}age> \"28\"^^<{XSD_INTEGER}> ."),
            format!("- <{EX}gus> <{EX}motto> \"chat\"@fr ."),
            format!("- <{EX}vincent> <{EX}knows> <{EX}mia> ."),
            format!("{PEOPLE} <{EX}jules> <{EX}knows> <{EX}mia> ."),
        ]
        .into_iter()
        .collect::<BTreeSet<_>>()
    );
}

#[cfg(feature = "cdc")]
mod change_events {
    use super::*;
    use grafeo_common::types::EpochId;
    use grafeo_engine::cdc::ChangeEvent;

    /// The triple events of the commits, without their clock timestamps.
    fn triple_events(db: &GrafeoDB) -> Vec<String> {
        db.changes_between(EpochId::new(0), db.current_epoch())
            .unwrap()
            .into_iter()
            .filter(|event| event.entity_id.is_triple())
            .map(|event: ChangeEvent| {
                format!(
                    "{:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                    event.kind,
                    event.entity_id,
                    event.epoch,
                    event.triple_subject,
                    event.triple_predicate,
                    event.triple_object,
                    event.triple_graph
                )
            })
            .collect()
    }

    /// With change data capture on, typed writes report the events the same SPARQL updates
    /// report: one per triple a commit changed, none for the duplicate, the missing delete or the
    /// triple inserted and deleted in one transaction.
    #[test]
    fn typed_writes_report_the_net_events_sparql_reports() {
        let typed = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
        workload::typed(&typed);
        let by_sparql = GrafeoDB::with_config(Config::in_memory().with_cdc()).unwrap();
        workload::sparql_updates(&by_sparql);
        let events = triple_events(&typed);
        assert_eq!(events, triple_events(&by_sparql));
        // 4 + 1 inserts on their own, then the transaction's two inserts and one delete.
        assert_eq!(events.len(), 8, "{events:#?}");
    }
}

#[cfg(all(feature = "wal", feature = "grafeo-file"))]
mod wal_groups {
    use super::*;
    use std::path::{Path, PathBuf};

    use grafeo_common::storage::log_record::{LogRecord, read_log_records};
    use grafeo_engine::config::DurabilityMode;
    use grafeo_storage::file::v3::header::FileHeaderV3;
    use grafeo_storage::wal::{ScanOptions, WalScan, list_wal_directory};

    fn wal_dir(path: &Path) -> PathBuf {
        let mut sidecar = path.as_os_str().to_owned();
        sidecar.push(".wal");
        PathBuf::from(sidecar)
    }

    /// The triple records of each WAL group of the open database file at `path` that has any.
    fn triple_groups(path: &Path) -> Vec<Vec<LogRecord>> {
        let page = std::fs::read(path).unwrap();
        let database_id = FileHeaderV3::decode(&page[..4096]).unwrap().database_id;
        let listing = list_wal_directory(&wal_dir(path)).unwrap();
        let first_lsn = listing.segments.first().expect("a segment").0;
        let mut scan =
            WalScan::open(wal_dir(path), ScanOptions::new(database_id, first_lsn)).unwrap();
        let mut groups = Vec::new();
        while let Some(mut group) = scan.next_group().unwrap() {
            let mut records = Vec::new();
            while let Some(payload) = group.next_payload().unwrap() {
                read_log_records(payload, &mut |record| {
                    if matches!(record.kind(), 64 | 65) {
                        records.push(record);
                    }
                    Ok(())
                })
                .unwrap();
            }
            if !records.is_empty() {
                groups.push(records);
            }
        }
        groups
    }

    fn open(path: &Path) -> GrafeoDB {
        GrafeoDB::with_config(Config::persistent(path).with_wal_durability(DurabilityMode::Sync))
            .unwrap()
    }

    /// Each typed commit is one WAL group, and the groups hold the records the same SPARQL
    /// updates log, in the same order.
    #[test]
    fn each_typed_commit_logs_the_group_sparql_logs() {
        let dir = tempfile::tempdir().unwrap();
        let typed_path = dir.path().join("typed.grafeo");
        let sparql_path = dir.path().join("sparql.grafeo");
        let typed = open(&typed_path);
        workload::typed(&typed);
        let by_sparql = open(&sparql_path);
        workload::sparql_updates(&by_sparql);

        let groups = triple_groups(&typed_path);
        assert_eq!(groups, triple_groups(&sparql_path));
        // The two writes on their own and the transaction, one group each. The transaction's
        // group logs each recorded write, the triple inserted and deleted again included: 2
        // inserts, 1 delete, 1 insert, then that insert and its delete.
        assert_eq!(
            groups.iter().map(Vec::len).collect::<Vec<_>>(),
            [4, 1, 5],
            "{groups:#?}"
        );
        typed.close().unwrap();
        by_sparql.close().unwrap();
    }

    /// A checkpoint while a typed insert is pending writes the committed triples and not the
    /// pending one; after the commit, the next checkpoint writes both.
    #[test]
    fn a_checkpoint_writes_committed_triples_and_no_pending_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("people.grafeo");
        let db = open(&path);
        let mut session = db.session();
        assert_eq!(
            session
                .insert_triples(None, vec![alix_knows_gus()])
                .unwrap(),
            1
        );
        session.begin_transaction().unwrap();
        assert_eq!(
            session
                .insert_triples(None, vec![mia_knows_alix()])
                .unwrap(),
            1
        );

        // The image alone, without the sidecar WAL: what the checkpoint wrote.
        let image = |name: &str| {
            db.wal_checkpoint().unwrap();
            let copy = dir.path().join(name);
            std::fs::copy(&path, &copy).unwrap();
            GrafeoDB::open_in_memory(&copy).unwrap()
        };
        let committed = format!("- <{EX}alix> <{EX}knows> <{EX}gus> .");
        let pending = format!("- <{EX}mia> <{EX}knows> <{EX}alix> .");

        assert_eq!(
            held(&image("open.grafeo")),
            BTreeSet::from([committed.clone()])
        );
        session.commit().unwrap();
        assert_eq!(
            held(&image("committed.grafeo")),
            BTreeSet::from([committed, pending])
        );
        db.close().unwrap();
    }
}

/// A supplied blank-node label is kept: the triple commits with it, and a delete of the same
/// value in a new transaction finds it. A duplicate insert and a missing delete count zero.
#[test]
fn a_blank_node_triple_is_deleted_by_value_in_a_new_transaction() {
    let db = GrafeoDB::new_in_memory();
    let blank = Triple::new(Term::blank("b1"), iri("knows"), iri("gus"));
    let mut session = db.session();

    session.begin_transaction().unwrap();
    assert_eq!(
        session
            .insert_triples(None, vec![blank.clone(), blank.clone()])
            .unwrap(),
        1,
        "the second copy in the batch is a duplicate"
    );
    assert_eq!(
        session.insert_triples(None, vec![blank.clone()]).unwrap(),
        0
    );
    session.commit().unwrap();
    let stored = db.rdf_store().triples(&RdfView::latest(LatestUse::Test));
    assert_eq!(stored.len(), 1);
    assert_eq!(*stored[0], blank, "the label is kept");

    session.begin_transaction().unwrap();
    assert_eq!(
        session
            .delete_triples(None, std::slice::from_ref(&blank))
            .unwrap(),
        1
    );
    assert_eq!(
        session
            .delete_triples(None, std::slice::from_ref(&blank))
            .unwrap(),
        0,
        "already deleted in this transaction"
    );
    session.commit().unwrap();
    assert!(held(&db).is_empty());
    assert_eq!(
        db.session().delete_triples(None, &[blank]).unwrap(),
        0,
        "a missing triple"
    );
}

/// The issue's example: a delete and a named-graph insert in one transaction.
#[test]
fn the_calls_join_the_open_transaction() {
    let db = GrafeoDB::new_in_memory();
    let old = alix_knows_gus();
    db.session()
        .insert_triples(None, vec![old.clone()])
        .unwrap();
    let first = mia_knows_alix();
    let second = triple("mia", "name", Term::literal("Mia"));

    let mut session = db.session();
    session.begin_transaction().unwrap();
    let removed = session.delete_triples(None, &[old]).unwrap();
    let graph = PEOPLE;
    let added = session
        .insert_triples(Some(graph), vec![first, second])
        .unwrap();
    assert_eq!((removed, added), (1, 2));
    assert_eq!(held(&db).len(), 1, "nothing is applied before the commit");
    session.commit().unwrap();
    assert_eq!(
        held(&db),
        BTreeSet::from([
            format!("{PEOPLE} <{EX}mia> <{EX}knows> <{EX}alix> ."),
            format!("{PEOPLE} <{EX}mia> <{EX}name> \"Mia\" ."),
        ])
    );
}

/// Only the writing session reads its pending writes, and a rollback drops them.
#[test]
fn pending_writes_are_read_by_their_session_only_until_the_rollback() {
    let db = GrafeoDB::new_in_memory();
    db.session()
        .insert_triples(None, vec![mia_knows_alix()])
        .unwrap();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .insert_triples(None, vec![alix_knows_gus()])
        .unwrap();
    session.delete_triples(None, &[mia_knows_alix()]).unwrap();

    let other = db.session();
    assert!(asks(&session, "ASK { ex:alix ex:knows ex:gus }"));
    assert!(!asks(&session, "ASK { ex:mia ex:knows ex:alix }"));
    assert!(!asks(&other, "ASK { ex:alix ex:knows ex:gus }"));
    assert!(asks(&other, "ASK { ex:mia ex:knows ex:alix }"));

    session.rollback().unwrap();
    assert!(!asks(&session, "ASK { ex:alix ex:knows ex:gus }"));
    assert!(asks(&session, "ASK { ex:mia ex:knows ex:alix }"));
    assert_eq!(
        held(&db),
        BTreeSet::from([format!("- <{EX}mia> <{EX}knows> <{EX}alix> .")])
    );
}

/// A rollback to a savepoint drops the typed writes after it and keeps those before it.
#[test]
fn a_rollback_to_a_savepoint_drops_the_typed_writes_after_it() {
    let db = GrafeoDB::new_in_memory();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    session
        .insert_triples(None, vec![alix_knows_gus()])
        .unwrap();
    session.savepoint("sp").unwrap();
    session
        .insert_triples(Some(PEOPLE), vec![mia_knows_alix()])
        .unwrap();
    session.delete_triples(None, &[alix_knows_gus()]).unwrap();
    session.rollback_to_savepoint("sp").unwrap();

    assert!(asks(&session, "ASK { ex:alix ex:knows ex:gus }"));
    assert!(!asks(
        &session,
        "ASK { GRAPH ex:people { ex:mia ex:knows ex:alix } }"
    ));
    assert_eq!(
        session
            .insert_triples(Some(PEOPLE), vec![mia_knows_alix()])
            .unwrap(),
        1,
        "new again after the rollback to the savepoint"
    );
    session.commit().unwrap();
    assert_eq!(
        held(&db),
        BTreeSet::from([
            format!("- <{EX}alix> <{EX}knows> <{EX}gus> ."),
            format!("{PEOPLE} <{EX}mia> <{EX}knows> <{EX}alix> ."),
        ])
    );
}

/// A batch with a literal subject after a valid triple fails whole, outside and inside a
/// transaction; the open transaction keeps its earlier statements and goes on.
#[test]
fn a_batch_with_a_literal_subject_records_nothing() {
    let db = GrafeoDB::new_in_memory();
    let literal_subject = Triple::new_unchecked(Term::literal("Alix"), iri("knows"), iri("gus"));
    let batch = || vec![alix_knows_gus(), literal_subject.clone()];

    let mut session = db.session();
    assert!(session.insert_triples(None, batch()).is_err());
    assert!(session.insert_triples(Some(PEOPLE), batch()).is_err());
    assert!(held(&db).is_empty(), "nothing of the batch is recorded");

    session.begin_transaction().unwrap();
    assert_eq!(
        session
            .insert_triples(None, vec![mia_knows_alix()])
            .unwrap(),
        1
    );
    assert!(session.insert_triples(None, batch()).is_err());
    assert!(session.delete_triples(None, &batch()).is_err());
    assert!(!asks(&session, "ASK { ex:alix ex:knows ex:gus }"));
    assert!(
        asks(&session, "ASK { ex:mia ex:knows ex:alix }"),
        "the earlier statement stays"
    );
    session.commit().unwrap();
    assert_eq!(
        held(&db),
        BTreeSet::from([format!("- <{EX}mia> <{EX}knows> <{EX}alix> .")])
    );
}

/// After a SPARQL graph operation in the transaction, a typed insert into the graph it wrote is
/// read through SPARQL before the commit, beside what the operation copied.
#[test]
fn a_typed_insert_after_a_graph_operation_is_read_through_sparql() {
    let db = GrafeoDB::new_in_memory();
    db.session()
        .insert_triples(None, vec![alix_knows_gus()])
        .unwrap();
    let mut session = db.session();
    session.begin_transaction().unwrap();
    sparql(&session, "COPY DEFAULT TO ex:people");
    assert_eq!(
        session
            .insert_triples(Some(PEOPLE), vec![mia_knows_alix()])
            .unwrap(),
        1
    );
    assert_eq!(
        session
            .insert_triples(Some(PEOPLE), vec![alix_knows_gus()])
            .unwrap(),
        0,
        "the copy wrote it"
    );
    assert!(asks(
        &session,
        "ASK { GRAPH ex:people { ex:mia ex:knows ex:alix } }"
    ));
    assert!(asks(
        &session,
        "ASK { GRAPH ex:people { ex:alix ex:knows ex:gus } }"
    ));
    assert!(!asks(&db.session(), "ASK { GRAPH ex:people { ?s ?p ?o } }"));
    session.commit().unwrap();
    assert_eq!(
        held(&db),
        BTreeSet::from([
            format!("- <{EX}alix> <{EX}knows> <{EX}gus> ."),
            format!("{PEOPLE} <{EX}alix> <{EX}knows> <{EX}gus> ."),
            format!("{PEOPLE} <{EX}mia> <{EX}knows> <{EX}alix> ."),
        ])
    );
}

/// The calls pass the session's write checks: a read-only role writes nothing.
#[test]
fn a_read_only_role_writes_no_triple() {
    let db = GrafeoDB::new_in_memory();
    db.session()
        .insert_triples(None, vec![alix_knows_gus()])
        .unwrap();
    let reader = db.session_with_role(grafeo_engine::auth::Role::ReadOnly);
    assert!(reader.insert_triples(None, vec![mia_knows_alix()]).is_err());
    assert!(reader.delete_triples(None, &[alix_knows_gus()]).is_err());
    assert_eq!(
        held(&db),
        BTreeSet::from([format!("- <{EX}alix> <{EX}knows> <{EX}gus> .")])
    );
}
